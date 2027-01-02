"""Accesso ai video e diagnostica pubblica senza credenziali né file multimediali."""
from __future__ import annotations

import argparse
import importlib.metadata
import re
import shutil
import subprocess
from pathlib import Path

FORMAT = "bv*[height<=720][vcodec^=avc1]/bv*[height<=720]/b[height<=720]/bv*/b"


class Blocked(Exception):
    """Il player non è disponibile. Sospendi le richieste alla fonte interessata."""


def provider_unavailable(message):
    text = message.lower()
    return ("sign in to confirm" in text or ("confirm you" in text and "bot" in text)
            or "failed to extract any player response" in text
            or "http error 429" in text or "too many requests" in text)


class _Quiet:
    # I messaggi dell'estrattore possono contenere URL firmati o dati di sessione.
    def debug(self, msg):
        pass

    warning = error = debug


def _options(cookies=None):
    opts = {"quiet": True, "logger": _Quiet(), "no_warnings": True, "noplaylist": True,
            "format": FORMAT, "noprogress": True, "socket_timeout": 25, "cachedir": False,
            "extractor_retries": 0, "retries": 1, "fragment_retries": 1,
            "concurrent_fragment_downloads": 1, "skip_unavailable_fragments": False}
    if cookies:
        opts["cookiefile"] = cookies
    return opts


def _raise_source_error(exc):
    text = str(exc).lower()
    if provider_unavailable(text):
        if "player response" in text:
            raise Blocked("risposta del player assente") from None
        if "429" in text or "too many requests" in text:
            raise Blocked("limite richieste HTTP 429") from None
        raise Blocked("il player richiede una verifica di accesso") from None
    if "403" in text or "forbidden" in text:
        raise Blocked("accesso al contenuto rifiutato (HTTP 403)") from None
    for marker, reason in (("private video", "video privato"), ("video unavailable", "video non disponibile"),
                           ("requested format", "formato non disponibile"), ("cookie", "errore della sessione"),
                           ("timed out", "timeout di rete")):
        if marker in text:
            raise RuntimeError(reason) from None
    raise RuntimeError(f"Lettura video non riuscita ({type(exc).__name__})") from None


def stream_info(url, cookies=None):
    """Un'unica lettura del player. Il risultato completo resta solo in memoria."""
    if "://" not in url and Path(url).is_file():
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "default=nw=1:nk=1", url], capture_output=True, text=True,
                               timeout=30, check=True)
        return {"src": url, "headers": {}, "duration": float(probe.stdout or 0), "title": Path(url).stem,
                "channel": "", "live": False, "date": "", "start": None}
    import yt_dlp
    try:
        with yt_dlp.YoutubeDL(_options(cookies)) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        _raise_source_error(exc)
    if not info or info.get("_type", "video") != "video":
        raise RuntimeError("Il collegamento non identifica un singolo video")
    live = info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming", "post_live")
    start = info.get("release_timestamp") if info.get("live_status") == "was_live" or info.get("was_live") else None
    src = info.get("url")
    if not src and info.get("requested_formats"):
        src = info["requested_formats"][0].get("url")
    return {"src": src, "headers": info.get("http_headers") or {}, "duration": float(info.get("duration") or 0),
            "title": info.get("title") or "", "channel": info.get("channel") or info.get("uploader") or "",
            "live": bool(live), "date": info.get("upload_date") or "", "description": info.get("description") or "",
            "start": int(start) if start else None, "_media": info}


def download_video(info, cookies, workdir):
    """Riusa il risultato già selezionato. Rifiuta file incompleti o esterni alla directory temporanea."""
    if "_media" not in info:
        if info.get("src") and "://" not in info["src"] and Path(info["src"]).is_file():
            return info["src"]
        raise RuntimeError("Metadati del video mancanti")
    import yt_dlp
    root = Path(workdir).resolve()
    opts = dict(_options(cookies), outtmpl=str(root / "recording.%(ext)s"))
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            result = ydl.process_ie_result(info.pop("_media"), download=True)
    except Exception as exc:
        _raise_source_error(exc)
    for record in (result or {}).get("requested_downloads") or []:
        if not record.get("filepath"):
            continue
        path = Path(record["filepath"]).resolve()
        if path.parent == root and path.stem == "recording" and path.suffix not in {".part", ".ytdl", ".tmp"}:
            if path.is_file() and path.stat().st_size:
                return str(path)
    raise RuntimeError("Nessun file video completo")


def diagnose(video_id):
    """Solo metadati pubblici. Non usa le chiavi del bot, la cache o i cookie."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id):
        print("Indicare l'ID YouTube di 11 caratteri.")
        return 2
    for package in ("yt-dlp", "yt-dlp-ejs"):
        try:
            print(package, importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:
            print(package, "assente")
            return 2
    if not shutil.which("deno"):
        print("Deno assente")
        return 2
    print(subprocess.check_output(["deno", "--version"], text=True, timeout=10).splitlines()[0])
    try:
        info = stream_info(f"https://www.youtube.com/watch?v={video_id}")
    except Blocked as err:
        print(f"Accesso al player sospeso: {err}")
        return 3
    except RuntimeError as err:
        print(err)
        return 1
    print(f"Metadati letti. Durata {int(info['duration'])} s. Diretta: {info['live']}.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnosi del player pubblico, senza scaricare il video")
    parser.add_argument("--check-youtube", required=True, metavar="VIDEO_ID")
    raise SystemExit(diagnose(parser.parse_args().check_youtube))
