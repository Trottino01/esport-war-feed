#!/usr/bin/env python3
"""
Esports War Feed
================
Inoltra in un canale Discord i video YouTube delle guerre di Clash of Clans
giocate in modalità Esports (World Championship, Monthly Final, Town Hall Cup,
scrim, ecc.), così puoi analizzarle senza perderne nessuna.

Fonti:
  1. Feed RSS dei canali e delle playlist elencati in config.toml
     (gratis, nessuna chiave necessaria).
  2. Feed RSS dei canali scoperti da soli: chi ha già trasmesso una war esports
     viene seguito per un mese (auto_follow), anche se la ricerca non lo trova più.
  3. Ricerca su tutto YouTube con la YouTube Data API v3 (serve YOUTUBE_API_KEY):
     ogni query ha il suo intervallo e la quota del giorno è tenuta sotto controllo.
  I video scartati degli ultimi giorni sono elencati in scartati.md.

Uso:
  python bot.py              un controllo e poi esce (GitHub Actions, cron)
  python bot.py --loop 15    resta acceso e controlla ogni 15 minuti
  python bot.py --dry-run    mostra cosa pubblicherebbe, senza inviare né salvare
  python bot.py --test       invia un messaggio di prova nel canale

Richiede Python 3.11 o successivo. Nessuna libreria da installare.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    sys.exit("Serve Python 3.11 o successivo (manca il modulo tomllib).")

BASE_DIR = Path(__file__).resolve().parent
FEED = "https://www.youtube.com/feeds/videos.xml"
API = "https://www.googleapis.com/youtube/v3"
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
DISCORD_UA = "DiscordBot (https://github.com, 1.0) EsportsWarFeed"
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "yt": "http://www.youtube.com/xml/schemas/2015",
    "media": "http://search.yahoo.com/mrss/",
}
SEEN_RETENTION_DAYS = 400   # dopo quanto dimenticare un video già visto
HEARTBEAT_DAYS = 7          # aggiorna lo stato almeno ogni tanto (tiene vivo il cron di GitHub)
REJECTS_DAYS = 7            # per quanti giorni scartati.md elenca i video scartati
SEARCH_COST, VIDEOS_COST = 100, 1   # unità di quota YouTube: una pagina di ricerca / 50 video
CHANNEL_INFO_DAYS = 30      # ogni quanto si riguarda la descrizione di un canale (è di Clash of Clans?)
# Livello del municipio scritto nel titolo ("TH14", "Town Hall 17", "HDV 19", "19本"...)
TH_LEVEL_RE = re.compile(
    r"(?<![A-Za-zÀ-ÿА-Яа-я])(?:th|town\s*hall|hdv|h[oô]tel\s*de\s*ville|ayuntamiento|rathaus|cv|centro\s*de\s*vila"
    r"|belediye\s*binas[ıi]|тх|ратуша|タウンホール|大本[营營])\s*[-:]?\s*(1\d|20)(?!\d)"
    r"|(?<!\d)(1\d|20)\s*(?:本|홀|레벨)", re.I)
# Quanti giocatori per squadra, scritto nel titolo: "15v15", "10 vs 10", "30x30", "1VS1" (stesso numero
# dai due lati; "3 vs 2" può essere un punteggio e non conta). Le war esports sono 5 contro 5.
TEAM_SIZE_RE = re.compile(
    r"(?<![\d.:/])(\d{1,2})\s*(?:vs\.?|v|x|×|🆚|on|contro|contra|contre|gegen|lawan|対|대|对)\s*(\d{1,2})(?![\d.:/%])", re.I)
# Da sole non bastano ("40 vs 40 clan war", "Super Bowler vs Super Yeti"): serve anche il TH19 scritto
DEFAULT_WEAK_WORDS = ["vs", "versus", "🆚"]
# Il gioco nominato da qualche parte (titolo, descrizione, tag o nome del canale)
DEFAULT_GAME_WORDS = ["clash of clans", "clashofclans", "clash of clan", "coc", "#coc", "クラクラ",
                      "クラッシュオブクラン", "部落冲突", "部落衝突", "클래시 오브 클랜", "클래시오브클랜", "클오클",
                      "клеш оф кланс", "клэш оф кланс"]

VERBOSE = False


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def debug(msg: str) -> None:
    if VERBOSE:
        log(msg)


# ───────────────────────────── utilità ─────────────────────────────

def parse_dt(s) -> datetime:
    if not s:
        return datetime.now(timezone.utc)
    dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def norm(s: str) -> str:
    """Testo confrontabile: caratteri a larghezza piena come normali (ＴＨ１９ → TH19, ｸﾗｸﾗ → クラクラ)."""
    return unicodedata.normalize("NFKC", s or "")


class Quota:
    """Unità della YouTube API spese oggi (il limite si azzera a mezzanotte, ora del Pacifico)."""

    def __init__(self, state: dict, limit: int):
        day = (datetime.now(timezone.utc) - timedelta(hours=8)).date().isoformat()
        q = state.get("quota") or {}
        if q.get("day") != day:
            q = {"day": day, "used": 0}
        state["quota"] = q
        self.q, self.limit = q, limit

    def can(self, units: int) -> bool:
        return self.q["used"] + units <= self.limit

    def spend(self, units: int) -> None:
        self.q["used"] += units

    def exhausted(self) -> None:          # la API dice che è finita: niente altre chiamate fino a domani
        self.q["used"] = max(self.q["used"], self.limit)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_duration_seconds(s: str | None) -> int | None:
    m = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?", s or "")
    if not m:
        return None
    d, h, mi, se = (int(x) if x else 0 for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + se


def env_value(name: str) -> str:
    """Legge una variabile d'ambiente, oppure il file .env accanto a bot.py."""
    v = os.environ.get(name, "").strip()
    if v:
        return v
    p = BASE_DIR / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, val = line.split("=", 1)
            if k.strip() == name:
                return val.strip().strip('"').strip("'")
    return ""


def http_get(url: str, *, retries: int = 3, timeout: int = 20) -> bytes:
    headers = {
        "User-Agent": BROWSER_UA,
        "Accept-Language": "en-US,en;q=0.9",
        "Cookie": "CONSENT=YES+1; SOCS=CAI",   # evita la pagina dei cookie di YouTube
    }
    last: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (400, 401, 403):       # inutile riprovare
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
        if attempt < retries - 1:
            time.sleep(2 * (attempt + 1))
    assert last is not None
    raise last


def api_get(endpoint: str, params: dict, key: str) -> dict:
    q = dict(params)
    q["key"] = key
    url = f"{API}/{endpoint}?{urllib.parse.urlencode(q)}"
    try:
        return json.loads(http_get(url, retries=2))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        reason = ""
        try:
            reason = json.loads(body)["error"]["errors"][0]["reason"]
        except Exception:
            pass
        hint = " (quota giornaliera esaurita: riprova domani o riduci le query)" \
            if reason in ("quotaExceeded", "dailyLimitExceeded") else ""
        raise RuntimeError(f"YouTube API '{endpoint}': HTTP {e.code} {reason}{hint}") from None


# ───────────────────────────── modello ─────────────────────────────

@dataclass
class Video:
    id: str
    title: str
    description: str
    channel: str
    channel_id: str
    published: datetime
    source: str
    trusted_clash: bool = False     # canale dedicato a CoC: non serve la parola "clash"
    forward_all: bool = False       # inoltra tutto da questa fonte
    live: str = ""                  # "live" / "upcoming" / "" (noto solo con la API)
    duration: int | None = None     # secondi (noto solo con la API)
    tags: list[str] = field(default_factory=list)
    matched: list[str] = field(default_factory=list)
    was_live: bool = False          # è (o è stata) una diretta
    coc_channel: bool = False       # il canale parla di Clash of Clans (descrizione del canale)
    esports_channel: bool = False   # canale scoperto: ha già trasmesso war esports di CoC

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.id}"

    def to_pending(self) -> dict:
        return {
            "id": self.id, "title": self.title, "channel": self.channel,
            "published": iso(self.published), "matched": self.matched,
            "live": self.live, "source": self.source,
            "was_live": self.was_live or bool(self.live),
        }


# ───────────────────────────── fonti ─────────────────────────────

def parse_feed(xml_bytes: bytes, source: str, trusted: bool = False,
               forward_all: bool = False) -> list[Video]:
    root = ET.fromstring(xml_bytes)
    feed_author = root.findtext("atom:author/atom:name", "", NS)
    out = []
    for e in root.findall("atom:entry", NS):
        vid = e.findtext("yt:videoId", "", NS)
        if not vid:
            continue
        out.append(Video(
            id=vid,
            title=(e.findtext("atom:title", "", NS) or "").strip(),
            description=e.findtext("media:group/media:description", "", NS) or "",
            channel=e.findtext("atom:author/atom:name", "", NS) or feed_author,
            channel_id=e.findtext("yt:channelId", "", NS) or "",
            published=parse_dt(e.findtext("atom:published", "", NS)),
            source=source,
            trusted_clash=trusted,
            forward_all=forward_all,
        ))
    return out


def resolve_handle(handle: str, state: dict, api_key: str) -> str | None:
    """Trasforma @nomecanale nell'ID del canale (UC...), con cache in state.json."""
    handle = handle.strip()
    if not handle.startswith("@"):
        handle = "@" + handle
    cache = state.setdefault("channel_ids", {})
    if handle.lower() in cache:
        return cache[handle.lower()]
    cid = None
    if api_key:
        try:
            data = api_get("channels", {"part": "id", "forHandle": handle}, api_key)
            if data.get("items"):
                cid = data["items"][0]["id"]
        except Exception as e:
            debug(f"API forHandle fallita per {handle}: {e}")
    if not cid:
        try:
            page = http_get(f"https://www.youtube.com/{urllib.parse.quote(handle)}").decode("utf-8", "replace")
            for pat in (r'"externalId":"(UC[\w-]{22})"',
                        r'<link rel="canonical" href="https://www\.youtube\.com/channel/(UC[\w-]{22})"',
                        r'feeds/videos\.xml\?channel_id=(UC[\w-]{22})'):
                m = re.search(pat, page)
                if m:
                    cid = m.group(1)
                    break
        except Exception as e:
            debug(f"Pagina del canale {handle} non raggiungibile: {e}")
    if cid:
        cache[handle.lower()] = cid
    return cid


def read_channel(cid: str, src: str, trusted: bool, fwd: bool, skip_shorts: bool,
                 full: bool = True) -> tuple[dict[str, Video], set[str], str | None]:
    """Video recenti di un canale dai feed RSS (gratis): feed principale, dirette (UULV), video lunghi (UULF)."""
    got: dict[str, Video] = {}
    shorts: set[str] = set()
    err = None
    if full:
        try:
            for v in parse_feed(http_get(f"{FEED}?channel_id={cid}", retries=2, timeout=15), src, trusted, fwd):
                got[v.id] = v
        except Exception as e:
            err = str(e)
    if cid.startswith("UC"):
        # Video lunghi (UULF) e dirette (UULV): allargano la copertura oltre gli ultimi
        # 15 caricamenti del canale, che spesso sono quasi tutti Shorts
        for prefix in ("UULV", "UULF"):
            try:
                for v in parse_feed(http_get(f"{FEED}?playlist_id={prefix}{cid[2:]}", retries=1, timeout=15),
                                    src, trusted, fwd):
                    v = got.setdefault(v.id, v)
                    if prefix == "UULV":
                        v.was_live = True
            except Exception:
                pass
        if skip_shorts and full:
            try:
                shorts |= {v.id for v in parse_feed(
                    http_get(f"{FEED}?playlist_id=UUSH{cid[2:]}", retries=1, timeout=15), src)}
            except Exception:
                pass
    return got, shorts, err


def collect_rss(cfg: dict, state: dict, api_key: str, skip_shorts: bool):
    videos: list[Video] = []
    shorts: set[str] = set()
    flags: dict[str, tuple[bool, bool]] = {}   # channel_id -> (clash_only, forward_all)
    jobs = []                                   # (cid, nome, fonte, trusted, forward_all, feed completo)

    for ch in cfg.get("channels", []):
        name = ch.get("name") or ch.get("handle") or ch.get("id") or "?"
        cid = ch.get("id") or (resolve_handle(ch["handle"], state, api_key) if ch.get("handle") else None)
        if not cid:
            log(f"⚠️  Canale '{name}': non trovo l'ID, lo salto. Controlla 'handle' o metti 'id' in config.toml")
            continue
        trusted = bool(ch.get("clash_only", True))
        fwd = bool(ch.get("forward_all", False))
        flags[cid] = (trusted, fwd)
        jobs.append((cid, name, f"canale {name}", trusted, fwd, True))

    # Canali scoperti da soli: hanno già trasmesso una war esports, quindi si guardano le loro
    # dirette e i video lunghi a ogni giro (gratis), anche se la ricerca non li trova più.
    # Il filtro vale come per la ricerca (non sono "canali solo CoC").
    if cfg.get("behavior", {}).get("auto_follow", True):
        for cid, info in sorted((state.get("auto_channels") or {}).items()):
            if cid not in flags:
                name = info.get("name") or cid
                jobs.append((cid, name, f"canale scoperto {name}", False, False, False))

    def run(job):
        cid, name, src, trusted, fwd, full = job
        return job, read_channel(cid, src, trusted, fwd, skip_shorts, full)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for (cid, name, src, trusted, fwd, full), (got, sh, err) in ex.map(run, jobs):
            if err and not got:
                log(f"⚠️  Feed di '{name}' non raggiungibile ({err}); riprovo al prossimo giro")
            videos.extend(got.values())
            shorts |= sh
            debug(f"📡 {name}: {len(got)} video nei feed")
    n_auto = sum(1 for j in jobs if not j[5])
    if n_auto:
        log(f"📡 Feed letti: {len(jobs) - n_auto} canali in config.toml + {n_auto} scoperti da soli")

    for pl in cfg.get("playlists", []):
        pid = pl.get("id", "").strip()
        if not pid:
            continue
        name = pl.get("name") or pid
        try:
            videos.extend(parse_feed(
                http_get(f"{FEED}?playlist_id={pid}"), f"playlist {name}",
                bool(pl.get("clash_only", True)), bool(pl.get("forward_all", True))))
        except Exception as e:
            log(f"⚠️  Playlist '{name}' non raggiungibile ({e})")

    return videos, shorts, flags


def remember_channel(state: dict, v: Video, configured: set[str], today: str) -> bool:
    """Un video accettato da un canale nuovo: da ora quel canale si segue anche dai feed RSS."""
    if not v.channel_id.startswith("UC") or v.channel_id in configured:
        return False
    auto = state.setdefault("auto_channels", {})
    info = auto.get(v.channel_id)
    auto[v.channel_id] = {"name": v.channel or (info or {}).get("name", ""),
                          "added": (info or {}).get("added", today), "last": today,
                          "title": v.title, "published": iso(v.published)}   # la war che l'ha fatto seguire
    return info is None


def revalidate_channels(state: dict, matcher: "Matcher") -> None:
    """Filtro cambiato: si tengono solo i canali scoperti con una war che passa anche il filtro nuovo."""
    auto = state.get("auto_channels") or {}
    for cid, info in list(auto.items()):
        ok = False
        if info.get("title"):
            # la war che lo ha fatto seguire, giudicata col filtro nuovo (solo il titolo è salvato)
            v = Video(id="", title=info["title"], description="", channel=info.get("name", ""), channel_id=cid,
                      published=parse_dt(info.get("published") or info.get("last")), source="", coc_channel=True)
            ok = matcher.check(v)[0]
        if not ok:
            del auto[cid]


def prune_channels(state: dict, now: datetime, days: float, limit: int) -> None:
    auto = state.get("auto_channels") or {}
    cutoff = (now - timedelta(days=days)).date().isoformat()
    for cid in [c for c, i in auto.items() if i.get("last", "") < cutoff]:
        log(f"📡 Smetto di seguire '{auto[cid].get('name', cid)}': nessuna war da {days:g} giorni")
        del auto[cid]
    if len(auto) > limit:
        for cid in sorted(auto, key=lambda c: auto[c].get("last", ""))[:len(auto) - limit]:
            del auto[cid]


def query_entries(s: dict) -> list[dict]:
    """Le ricerche di config.toml, con i valori di base per ciò che non è scritto."""
    out = []
    every = float(s.get("every_hours", 3))
    for entry in s.get("queries", []):
        # Una query può essere una stringa oppure {q = "...", event = "completed"|"live", pages = 2,
        # every_hours = 6, lookback_hours = 72}
        e = entry if isinstance(entry, dict) else {"q": str(entry)}
        q = str(e.get("q", "")).strip()
        if not q:
            continue
        event = str(e.get("event", "") or "")
        out.append({"q": q, "event": event, "pages": max(1, int(e.get("pages", 1))),
                    "every": timedelta(hours=float(e.get("every_hours", every))),
                    "lookback": timedelta(hours=float(e.get("lookback_hours", 6))),
                    "key": f"{q}|{event}"})
    return out


def search_api(cfg: dict, state: dict, api_key: str, now: datetime, max_age: timedelta,
               quota: Quota) -> list[Video]:
    """Ricerca su tutto YouTube. Ogni query ha il suo intervallo e la sua finestra: riparte da dove
    era arrivata l'ultima volta (meno lookback_hours, per le dirette che compaiono in ritardo)."""
    s = cfg.get("search", {})
    if not api_key or not s.get("enabled", True):
        return []
    runs: dict = state.setdefault("query_runs", {})
    legacy = state.pop("last_search", None)           # versione vecchia: un solo orario per tutte
    out: list[Video] = []
    event_names = {"completed": "dirette concluse", "live": "dirette in corso", "upcoming": "dirette programmate"}
    items_all = []
    done = skipped = 0
    for e in query_entries(s):
        last = runs.get(e["key"]) or legacy
        if last and now - parse_dt(last) < e["every"] - timedelta(minutes=5):
            continue
        label = f"'{e['q']}'" + (f" ({event_names.get(e['event'], e['event'])})" if e["event"] else "")
        if not quota.can(SEARCH_COST):
            skipped += 1
            continue
        since = max(parse_dt(last) - e["lookback"], now - max_age) if last else now - max_age
        params = {"part": "snippet", "q": e["q"], "type": "video", "order": "date",
                  "maxResults": 50, "publishedAfter": iso(since)}
        if e["event"]:
            params["eventType"] = e["event"]
        if s.get("relevance_language"):
            params["relevanceLanguage"] = s["relevance_language"]
        n_before, ok = len(items_all), True
        for _ in range(e["pages"]):
            if not quota.can(SEARCH_COST):
                ok = False
                break
            quota.spend(SEARCH_COST)
            try:
                data = api_get("search", params, api_key)
            except Exception as err:
                log(f"⚠️  Ricerca {label} non riuscita: {err}")
                if "quota" in str(err).lower():
                    quota.exhausted()
                ok = False
                break
            items_all += [(it, label, e["event"]) for it in data.get("items", [])]
            if not data.get("nextPageToken"):
                break
            params["pageToken"] = data["nextPageToken"]
        if ok:
            runs[e["key"]] = iso(now)   # se qualcosa va storto la finestra resta aperta e si recupera dopo
        done += 1
        log(f"🔎 {label}: {len(items_all) - n_before} risultati (dal {since.strftime('%d/%m %H:%M')} UTC)")
    for it, label, event in items_all:
        vid = (it.get("id") or {}).get("videoId")
        sn = it.get("snippet") or {}
        if not vid:
            continue
        live = sn.get("liveBroadcastContent", "none")
        out.append(Video(
            id=vid,
            title=html.unescape(sn.get("title", "")),
            description=html.unescape(sn.get("description", "")),
            channel=html.unescape(sn.get("channelTitle", "")),
            channel_id=sn.get("channelId", ""),
            published=parse_dt(sn.get("publishedAt")),
            source=f"ricerca {label}",
            was_live=bool(event) or live in ("live", "upcoming"),
            live="" if live == "none" else live,
        ))
    if done or skipped:
        log(f"🔎 Ricerca YouTube: {done} query, {len(out)} risultati"
            + (f"; {skipped} rimandate (quota del giorno quasi finita: {quota.q['used']}/{quota.limit})"
               if skipped else f" · quota usata oggi ≈ {quota.q['used']}/{quota.limit}"))
    return out


def api_videos(ids: list[str], api_key: str, quota: Quota) -> dict[str, dict]:
    """Dettagli dei video dalla API (1 unità di quota ogni 50 video)."""
    info = {}
    for i in range(0, len(ids), 50):
        if not quota.can(VIDEOS_COST):
            break
        quota.spend(VIDEOS_COST)
        data = api_get("videos", {"part": "snippet,contentDetails,liveStreamingDetails",
                                  "id": ",".join(ids[i:i + 50]), "maxResults": 50}, api_key)
        for it in data.get("items", []):
            info[it["id"]] = it
    return info


def apply_api_info(v: Video, it: dict) -> None:
    sn = it.get("snippet") or {}
    v.title = sn.get("title", v.title)
    v.description = sn.get("description", v.description)
    v.channel = sn.get("channelTitle", v.channel) or v.channel
    v.channel_id = sn.get("channelId", v.channel_id) or v.channel_id
    v.tags = sn.get("tags", []) or []
    live = sn.get("liveBroadcastContent", "none")
    v.live = "" if live == "none" else live
    v.duration = iso_duration_seconds((it.get("contentDetails") or {}).get("duration"))
    lsd = it.get("liveStreamingDetails") or {}
    if lsd:
        v.was_live = True
        # per le dirette conta quando sono andate in onda, non quando sono state programmate
        start = lsd.get("actualStartTime") or lsd.get("scheduledStartTime")
        if start:
            v.published = max(v.published, parse_dt(start))


def enrich_with_api(videos: list[Video], api_key: str, quota: Quota) -> None:
    """Descrizione completa, tag, durata e stato live."""
    info = api_videos([v.id for v in videos], api_key, quota)
    for v in videos:
        if v.id in info:
            apply_api_info(v, info[v.id])


def recheck_skipped(state: dict, seen: dict, api_key: str, now: datetime, quota: Quota,
                    every_hours: float, days: float) -> list[Video]:
    """I titoli cambiano (le dirette partono spesso con un titolo generico e lo cambiano dopo):
    i video scartati negli ultimi giorni si riguardano un paio di volte. Costa pochissima quota."""
    if not api_key or every_hours <= 0:
        return []
    last = state.get("last_recheck")
    if last and now - parse_dt(last) < timedelta(hours=every_hours) - timedelta(minutes=5):
        return []
    cutoff = (now - timedelta(days=days)).date().isoformat()
    ids = [k for k, val in seen.items() if isinstance(val, list) and val and val[0] == "skip"
           and len(val) > 1 and val[1] >= cutoff and (len(val) < 3 or int(val[2]) < 2)]
    state["last_recheck"] = iso(now)
    if not ids:
        return []
    try:
        info = api_videos(ids, api_key, quota)
    except Exception as e:
        log(f"⚠️  Ricontrollo degli scartati non riuscito: {e}")
        return []
    out = []
    for k in ids:
        val = seen[k]
        seen[k] = [val[0], val[1], (int(val[2]) if len(val) > 2 else 0) + 1]
        it = info.get(k)
        if not it:
            continue
        sn = it.get("snippet") or {}
        v = Video(id=k, title="", description="", channel="", channel_id="",
                  published=parse_dt(sn.get("publishedAt")), source="ricontrollo di un video scartato")
        apply_api_info(v, it)
        out.append(v)
    log(f"🔁 Ricontrollati {len(ids)} video scartati negli ultimi {days:g} giorni (titoli cambiati?)")
    return out


def coc_channels(state: dict, cids: set[str], api_key: str, quota: Quota, matcher: "Matcher",
                 now: datetime) -> set[str]:
    """Quali di questi canali parlano di Clash of Clans nella loro descrizione o nelle parole chiave
    (es. Kenn G: titoli come "TRIPLE ZEUS CUP MATCHES" senza nominare il gioco). 1 unità ogni 50 canali,
    risposta tenuta in state.json per un mese."""
    cache: dict = state.setdefault("channel_game", {})
    cutoff = (now - timedelta(days=CHANNEL_INFO_DAYS)).date().isoformat()
    todo = [c for c in cids if c.startswith("UC") and (c not in cache or cache[c][1] < cutoff)]
    for i in range(0, len(todo), 50):
        if not api_key or not quota.can(VIDEOS_COST):
            break
        quota.spend(VIDEOS_COST)
        try:
            data = api_get("channels", {"part": "snippet,brandingSettings", "id": ",".join(todo[i:i + 50]),
                                        "maxResults": 50}, api_key)
        except Exception as e:
            log(f"⚠️  Descrizioni dei canali non disponibili: {e}")
            break
        found = {}
        for it in data.get("items", []):
            sn, br = it.get("snippet") or {}, (it.get("brandingSettings") or {}).get("channel") or {}
            text = norm("\n".join([sn.get("title", ""), sn.get("description", ""), br.get("keywords", ""),
                                    br.get("description", "")]))
            found[it["id"]] = any(p.search(text) for _, p in matcher.game)
        for c in todo[i:i + 50]:
            cache[c] = [bool(found.get(c)), now.date().isoformat()]
    for c in [c for c, v in cache.items() if v[1] < cutoff]:
        del cache[c]
    return {c for c in cids if cache.get(c, [False])[0]}


def merge(videos: list[Video]) -> list[Video]:
    by_id: dict[str, Video] = {}
    for v in videos:
        o = by_id.get(v.id)
        if o is None:
            by_id[v.id] = v
            continue
        o.trusted_clash |= v.trusted_clash
        o.forward_all |= v.forward_all
        o.live = o.live or v.live
        o.was_live |= v.was_live
        if len(v.description) > len(o.description):
            o.description = v.description
    return list(by_id.values())


# ───────────────────────────── filtro ─────────────────────────────

def compile_keywords(words) -> list[tuple[str, re.Pattern]]:
    out, done = [], set()
    for w in words or []:
        w = norm(str(w)).strip().lower()
        if w and w not in done:
            done.add(w)
            # Parola intera per gli alfabeti con spazi (latino, cirillico); nessun confine per
            # cinese/giapponese/coreano, dove le parole sono attaccate (es. "クラクラTH19").
            b = "0-9a-z\u00c0-\u024f\u0400-\u04ff"
            pre = f"(?<![{b}])" if re.match(f"[{b}]", w[0]) else ""
            post = f"(?![{b}])" if re.match(f"[{b}]", w[-1]) else ""
            out.append((w, re.compile(pre + re.escape(w) + post, re.IGNORECASE)))
    return out


class Matcher:
    def __init__(self, fcfg: dict, match_description: bool, esports_in_title_only: bool = True):
        self.esports = compile_keywords(fcfg.get("esports_keywords"))
        self.clash = compile_keywords(fcfg.get("clash_keywords"))
        self.exclude = compile_keywords(fcfg.get("exclude_in_title"))
        self.game = compile_keywords(fcfg.get("game_keywords") or DEFAULT_GAME_WORDS)
        self.weak = {w for w, _ in compile_keywords(fcfg.get("weak_keywords", DEFAULT_WEAK_WORDS))}
        self.town_hall = int(fcfg.get("town_hall", 19))
        self.team_size = int(fcfg.get("team_size", 5))
        since = fcfg.get("th19_since")
        self.since = parse_dt(since) if since else None
        self.match_description = match_description
        self.esports_in_title_only = esports_in_title_only

    def check(self, v: Video) -> tuple[bool, list[str], str]:
        title = norm(v.title)
        parts = [title, norm(" ".join(v.tags))]
        if self.match_description:
            parts.append(norm(v.description))
        text = "\n".join(parts)
        # Le parole esports nelle descrizioni e nei tag sono spesso hashtag messi a caso
        # (#esports #th19 #clashofclans...): in modalità severa contano solo nel titolo.
        esports_text = title if self.esports_in_title_only else text
        bad = [w for w, p in self.exclude if p.search(title)]
        if bad:
            return False, [], f"escluso da '{bad[0]}'"
        sizes = sorted({int(a) for a, b in TEAM_SIZE_RE.findall(title) if a == b and int(a) != self.team_size})
        if sizes:
            return False, [], f"war {sizes[0]}v{sizes[0]}, non {self.team_size}v{self.team_size}"
        hits = [w for w, p in self.esports if p.search(esports_text)]
        hits = [h for h in hits if not any(h != o and h in o for o in hits)]  # niente doppioni
        if v.forward_all:
            return True, hits, ""
        if not hits:
            where = "nel titolo" if self.esports_in_title_only else ""
            return False, [], f"nessuna parola esports {where}".strip()
        # Municipio nel titolo: deve essere solo il TH19 ("TH14 vs TH14 tournament", "Town Hall 17 vs 19" no)
        levels = sorted({int(a or b) for a, b in TH_LEVEL_RE.findall(title)})
        if levels and levels != [self.town_hall]:
            return False, hits, "nel titolo c'è " + " e ".join(f"TH{x}" for x in levels)
        th_written = any(p.search(text) for _, p in self.clash)
        if v.trusted_clash or th_written:
            return True, hits, ""
        # "vs" da solo non basta senza TH19 scritto: "40 vs 40 clan war", "Super Bowler vs Super Yeti".
        # Vale invece per i canali che hanno già trasmesso war esports ("Team Diablo 🆚 July Gaming"), ma solo
        # se Clash of Clans è scritto nel video stesso o nel nome del canale: molti canali trasmettono anche
        # altro (es. incontri di kickboxing "A vs B").
        if all(h in self.weak for h in hits):
            if not v.esports_channel:
                return False, hits, "solo 'vs' nel titolo e nessun TH19 scritto"
            if not any(p.search(text + "\n" + norm(v.channel)) for _, p in self.game):
                return False, hits, "solo 'vs' nel titolo e il video non parla di Clash of Clans"
        # Dal lancio del TH19 la modalità esports si gioca solo col TH19: molte partite di tornei
        # ("Angel vs TEAM FLEX 🏆 Zeus Cup") non lo scrivono. Basta che sia Clash of Clans
        # (scritto nel video o nel nome del canale, o canale che parla di Clash of Clans).
        if self.since and v.published >= self.since:
            if v.coc_channel or v.esports_channel or any(p.search(text + "\n" + norm(v.channel)) for _, p in self.game):
                return True, hits, ""
            return False, hits, "non è Clash of Clans"
        return False, hits, "non è TH19 / Clash of Clans"


# ───────────────────────────── Discord ─────────────────────────────

def safe(s: str) -> str:
    s = re.sub(r"([*_~|`>\\])", r"\\\1", s)
    return s.replace("@", "@​")   # niente ping involontari dai titoli


def discord_send(webhook: str, payload: dict, retries: int = 4) -> None:
    url = webhook + ("&" if "?" in webhook else "?") + "wait=true"
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, method="POST", headers={
            "Content-Type": "application/json", "User-Agent": DISCORD_UA})
        try:
            with urllib.request.urlopen(req, timeout=20):
                return
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            if e.code == 429:
                try:
                    wait = float(json.loads(body).get("retry_after", 2))
                except Exception:
                    wait = 2.0
                time.sleep(min(wait, 60) + 0.5)
                continue
            if e.code >= 500:
                time.sleep(3 * (attempt + 1))
                continue
            hint = ""
            if e.code == 404:
                hint = " → il webhook non esiste più: creane uno nuovo e aggiorna DISCORD_WEBHOOK_URL"
            elif "thread_name" in body or "forum" in body.lower():
                hint = " → il canale è un Forum: metti forum_mode = true in config.toml"
            raise RuntimeError(f"Discord HTTP {e.code}: {body[:300]}{hint}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("Discord non risponde dopo vari tentativi")


def fetch_forum_tags(channel_id: str, bot_token: str) -> dict[str, str]:
    """Legge i tag del canale Forum (nome → ID). Serve un bot Discord con il permesso di vedere il canale."""
    req = urllib.request.Request(f"https://discord.com/api/v10/channels/{channel_id}", headers={
        "Authorization": f"Bot {bot_token}", "User-Agent": DISCORD_UA})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        hint = {401: "token del bot sbagliato (DISCORD_BOT_TOKEN)",
                403: "il bot non vede il canale: aggiungilo al server e dagli accesso al forum",
                404: "forum_channel_id sbagliato"}.get(e.code, e.read().decode("utf-8", "replace")[:200])
        raise RuntimeError(f"Discord HTTP {e.code}: {hint}") from None
    if data.get("type") != 15:
        raise RuntimeError("forum_channel_id non è un canale Forum")
    return {t["name"].strip().lower(): t["id"] for t in data.get("available_tags", [])}


class AutoTagger:
    """Sceglie i tag del post in base al titolo. Parole speciali: "@sempre", "@live"."""
    def __init__(self, rules: dict, available: dict[str, str]):
        self.available = available
        self.rules = []
        missing = []
        for name, words in (rules or {}).items():
            tag_id = available.get(str(name).strip().lower())
            if not tag_id:
                missing.append(name)
                continue
            words = [str(w) for w in (words or [])]
            special = {w.lower() for w in words if w.startswith("@")}
            self.rules.append((name, tag_id, special,
                               compile_keywords([w for w in words if not w.startswith("@")])))
        if missing:
            log(f"⚠️  Tag non trovati nel forum (controlla i nomi): {', '.join(missing)}")

    def pick(self, item: dict) -> tuple[list[str], list[str]]:
        ids, names = [], []
        for name, tag_id, special, pats in self.rules:
            if ("@sempre" in special
                    or ("@live" in special and item.get("was_live"))
                    or any(p.search(item.get("title", "")) for _, p in pats)):
                if tag_id not in ids:
                    ids.append(tag_id)
                    names.append(name)
        return ids[:5], names[:5]   # Discord accetta al massimo 5 tag per post


def build_payload(item: dict, dcfg: dict, tag_ids: list[str] | None = None) -> dict:
    ts = int(parse_dt(item["published"]).timestamp())
    live = {"live": "  🔴 IN DIRETTA", "upcoming": "  ⏰ diretta programmata"}.get(item.get("live", ""), "")
    lines = []
    mention = (dcfg.get("mention") or "").strip()
    if mention:
        lines.append(mention)
    if dcfg.get("forum_mode"):
        if live:
            lines.append(live.strip())   # il titolo è già il nome del post
    else:
        lines.append(f"🎥 **{safe(item['title'])}**{live}")
    lines.append(f"📺 {safe(item['channel'])} · 🗓️ <t:{ts}:f>")
    if item.get("matched"):
        lines.append("🏷️ " + ", ".join(item["matched"][:5]))
    lines.append(f"https://www.youtube.com/watch?v={item['id']}")
    payload = {
        "content": "\n".join(lines)[:2000],
        "allowed_mentions": {"parse": ["roles", "users", "everyone"]} if mention else {"parse": []},
    }
    if dcfg.get("username"):
        payload["username"] = str(dcfg["username"])[:80]
    if dcfg.get("avatar_url"):
        payload["avatar_url"] = dcfg["avatar_url"]
    if dcfg.get("forum_mode"):
        payload["thread_name"] = (item["title"] or item["id"])[:100]
        if tag_ids:
            payload["applied_tags"] = tag_ids
    return payload


# ───────────────────────────── stato ─────────────────────────────

def load_state(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            log("⚠️  state.json illeggibile: riparto da zero")
    return {"seen": {}, "pending": {}, "channel_ids": {}}


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# ───────────────────────────── ciclo principale ─────────────────────────────

def write_rejects(path: Path, state: dict, now: datetime) -> None:
    """scartati.md: i video scartati negli ultimi giorni, per controllare a occhio che non manchi niente."""
    rej: dict = state.setdefault("rejected", {})
    cutoff = (now - timedelta(days=REJECTS_DAYS)).date().isoformat()
    for k in [k for k, r in rej.items() if not isinstance(r, list) or r[0] < cutoff]:
        del rej[k]

    def cell(s: str) -> str:
        return re.sub(r"\s+", " ", str(s)).replace("|", "/").replace("[", "(").replace("]", ")").strip()

    near = [(k, r) for k, r in rej.items() if not r[3].startswith(("nessuna", "escluso"))]
    excl = [(k, r) for k, r in rej.items() if r[3].startswith("escluso")]
    rest = [(k, r) for k, r in rej.items() if r[3].startswith("nessuna")]
    lines = [f"# Video scartati dal feed (ultimi {REJECTS_DAYS} giorni)", "",
             "Se qui sotto c'è una war esports, manca una parola in `config.toml`: aggiungila a "
             "`esports_keywords` (o togli quella che l'ha esclusa) e al giro dopo il bot la ripesca da solo.", ""]
    for title, group in (("Parole esports nel titolo, ma scartati per altro", near),
                         ("Esclusi da una parola di exclude_in_title", excl),
                         ("Nessuna parola esports nel titolo", rest)):
        lines += [f"## {title} ({len(group)})", ""]
        if not group:
            lines += ["_nessuno_", ""]
            continue
        lines += ["| Giorno | Video | Canale | Motivo |", "|---|---|---|---|"]
        for k, r in sorted(group, key=lambda kr: (kr[1][0], kr[1][1]), reverse=True):
            day = f"{r[0][8:10]}/{r[0][5:7]}"
            lines.append(f"| {day} | [{cell(r[1]) or k}](https://youtu.be/{k}) | {cell(r[2])} | {cell(r[3])} |")
        lines.append("")
    text = "\n".join(lines)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def run_once(cfg: dict, state_path: Path, dry_run: bool = False) -> int:
    now = datetime.now(timezone.utc)
    today = now.date().isoformat()
    state = load_state(state_path)
    seen: dict = state.setdefault("seen", {})
    pending: dict = state.setdefault("pending", {})
    rejected: dict = state.setdefault("rejected", {})
    beh = cfg.get("behavior", {})
    dcfg = cfg.get("discord", {})
    scfg = cfg.get("search", {})
    max_age = timedelta(days=float(beh.get("max_age_days", 14)))
    max_posts = int(beh.get("max_posts_per_run", 25))
    skip_shorts = bool(beh.get("skip_shorts", True))
    min_dur = int(float(beh.get("min_duration_minutes", 4)) * 60)
    auto_follow = bool(beh.get("auto_follow", True))
    matcher = Matcher(cfg.get("filter", {}), bool(beh.get("match_description", True)),
                      bool(beh.get("esports_words_in_title_only", True)))
    quota = Quota(state, int(scfg.get("daily_quota", 9000)))

    # Se filtro o ricerche sono cambiati, rivaluta i video scartati prima e rifà la ricerca da capo
    fhash = hashlib.sha1(json.dumps([cfg.get("filter", {}), scfg, beh], sort_keys=True,
                                    default=str).encode()).hexdigest()[:12]
    if state.get("filter_hash") != fhash:
        dropped = [k for k, val in seen.items() if isinstance(val, list) and val[0] in ("skip", "old")]
        for k in dropped:
            del seen[k]
        had_search = bool(state.pop("last_search", None)) | bool(state.pop("query_runs", None))
        rejected.clear()
        n_auto = len(state.get("auto_channels") or {})
        revalidate_channels(state, matcher)
        if n_auto != len(state.get("auto_channels") or {}):
            log(f"📡 Canali scoperti: ne restano {len(state.get('auto_channels') or {})} di {n_auto} "
                f"(gli altri si riprendono se la ricerca ritrova una loro war)")
        if pending:   # la coda va rifatta con il nuovo filtro
            log(f"♻️  Svuoto la coda ({len(pending)} video): verranno ricontrollati con il nuovo filtro")
            pending.clear()
        if dropped or had_search:
            log(f"♻️  Configurazione cambiata: rifaccio la ricerca e ricontrollo {len(dropped)} video scartati prima")
        state["filter_hash"] = fhash

    api_key = env_value("YOUTUBE_API_KEY")
    webhook = env_value("DISCORD_WEBHOOK_URL")
    if not webhook and not dry_run:
        log("❌ Manca DISCORD_WEBHOOK_URL (segreto su GitHub oppure file .env). Mi fermo.")
        return 2

    # 1) raccolta
    found, shorts, flags = collect_rss(cfg, state, api_key, skip_shorts)
    try:
        found += search_api(cfg, state, api_key, now, max_age, quota)
    except Exception as e:
        log(f"⚠️  Ricerca YouTube saltata: {e}")
    for v in found:
        if v.channel_id in flags:
            t, f = flags[v.channel_id]
            v.trusted_clash |= t
            v.forward_all |= f
    videos = merge(found)

    # 2) scarta già visti, troppo vecchi, Shorts
    def mark(v: Video, status: str) -> None:
        seen[v.id] = [status, today]

    fresh = []
    for v in videos:
        if v.id in seen or v.id in pending:
            continue
        if now - v.published > max_age + timedelta(days=7):
            mark(v, "old")            # di sicuro vecchio (le dirette programmate si guardano meglio dopo)
        elif skip_shorts and v.id in shorts:
            mark(v, "short")
        else:
            fresh.append(v)

    if api_key and fresh:
        try:
            enrich_with_api(fresh, api_key, quota)
        except Exception as e:
            log(f"⚠️  Dettagli video dalla API non disponibili: {e}")
    still = []
    for v in fresh:
        if now - v.published > max_age:
            mark(v, "old")
        else:
            still.append(v)
    fresh = still

    # video scartati di recente che forse hanno cambiato titolo
    rechecked = recheck_skipped(state, seen, api_key, now, quota,
                                float(beh.get("recheck_hours", 6)), float(beh.get("recheck_days", 2)))
    rechecked = [v for v in rechecked if v.id not in pending and now - v.published <= max_age]
    for v in rechecked:
        if v.channel_id in flags:
            t, f = flags[v.channel_id]
            v.trusted_clash |= t
            v.forward_all |= f

    # 3) filtro esports
    accepted, new_channels = 0, []
    again_ids = {v.id for v in rechecked}
    known = set(state.get("auto_channels") or {})            # hanno già trasmesso war esports di CoC
    todo = []
    for v in fresh + rechecked:
        if (v.duration is not None and v.live not in ("live", "upcoming")
                and v.duration < min_dur):
            if v.id not in again_ids:
                mark(v, "short")
                log(f"   scartato (sotto {min_dur // 60} min): {v.title}  [{v.channel}]")
            continue
        v.esports_channel |= v.channel_id in known
        todo.append((v, *matcher.check(v)))
    # chi è scartato solo perché il gioco non è nominato: si guarda la descrizione del canale
    ask = {v.channel_id for v, ok, _, why in todo if not ok and why == "non è Clash of Clans"}
    if ask:
        coc = coc_channels(state, ask, api_key, quota, matcher, now)
        for i, (v, ok, hits, why) in enumerate(todo):
            if not ok and why == "non è Clash of Clans" and v.channel_id in coc:
                v.coc_channel = True
                todo[i] = (v, *matcher.check(v))
    for v, ok, hits, why in todo:
        again = v.id in again_ids
        if ok:
            v.matched = hits
            pending[v.id] = v.to_pending()
            seen.pop(v.id, None)
            rejected.pop(v.id, None)
            accepted += 1
            log(f"✅ {v.title}  [{v.channel}]  ← {', '.join(hits) or 'fonte sempre inoltrata'}"
                + ("  (titolo cambiato dopo lo scarto)" if again else ""))
            if auto_follow and remember_channel(state, v, set(flags), today):
                new_channels.append(v.channel or v.channel_id)
        elif not again:
            mark(v, "skip")
            rejected[v.id] = [today, v.title, v.channel, why]
            log(f"   scartato ({why}): {v.title}  [{v.channel}]")
        else:
            rejected[v.id] = [rejected.get(v.id, [today])[0], v.title, v.channel, why]
    if new_channels:
        log(f"📡 Nuovi canali da seguire (hanno trasmesso una war esports): {', '.join(sorted(set(new_channels)))}")

    # 4) invio (dal più vecchio al più recente)
    queue = sorted(pending.values(), key=lambda d: d["published"])
    tagger = None
    rules = dcfg.get("auto_tags") or {}
    if queue and dcfg.get("forum_mode") and rules:
        token = env_value("DISCORD_BOT_TOKEN")
        fid = str(dcfg.get("forum_channel_id", "")).strip()
        if not token or not fid:
            log("ℹ️  Tag automatici spenti: servono il segreto DISCORD_BOT_TOKEN e forum_channel_id in config.toml")
        else:
            try:
                tagger = AutoTagger(rules, fetch_forum_tags(fid, token))
            except Exception as e:
                log(f"⚠️  Tag automatici non disponibili: {e}")
    posted, failed = 0, False
    for item in queue[:max_posts]:
        if dry_run:
            tags = f"  [tag: {', '.join(tagger.pick(item)[1])}]" if tagger else ""
            log(f"[prova] pubblicherei: {item['title']} — https://youtu.be/{item['id']}{tags}")
            posted += 1
            continue
        try:
            tag_ids, tag_names = tagger.pick(item) if tagger else ([], [])
            discord_send(webhook, build_payload(item, dcfg, tag_ids))
            if tag_names:
                log(f"   🏷️  tag: {', '.join(tag_names)}")
        except Exception as e:
            log(f"❌ Invio a Discord non riuscito: {e}")
            failed = True
            break
        pending.pop(item["id"], None)
        seen[item["id"]] = ["posted", today]
        posted += 1
        save_state(state_path, state)   # salva subito: niente doppioni se qualcosa si interrompe
        time.sleep(1.2)

    # 5) pulizia e salvataggio
    cutoff = (now - timedelta(days=SEEN_RETENTION_DAYS)).date().isoformat()
    for vid in [k for k, val in seen.items() if isinstance(val, list) and len(val) > 1 and val[1] < cutoff]:
        del seen[vid]
    if auto_follow:
        prune_channels(state, now, float(beh.get("auto_follow_days", 30)), int(beh.get("auto_follow_max", 80)))
    hb = state.get("heartbeat")
    if not hb or hb < (now - timedelta(days=HEARTBEAT_DAYS)).date().isoformat():
        state["heartbeat"] = today
    if not dry_run:
        write_rejects(state_path.with_name("scartati.md"), state, now)
        save_state(state_path, state)

    left = max(0, len(queue) - posted)
    log(f"Fatto: {len(videos)} video controllati, {accepted} nuovi esports, "
        f"{posted} {'da pubblicare' if dry_run else 'pubblicati'}"
        + (f", {left} in coda per il prossimo giro" if left else "")
        + (f" · {len(state.get('auto_channels') or {})} canali scoperti seguiti" if auto_follow else "")
        + ("" if api_key else " (ricerca globale spenta: nessuna YOUTUBE_API_KEY)"))
    return 1 if failed else 0


def send_test(cfg: dict) -> int:
    webhook = env_value("DISCORD_WEBHOOK_URL")
    if not webhook:
        log("❌ Manca DISCORD_WEBHOOK_URL")
        return 2
    dcfg = cfg.get("discord", {})
    payload = {"content": "✅ **Esports War Feed** è collegato a questo canale. "
                          "Qui arriveranno i video delle guerre in modalità Esports.",
               "allowed_mentions": {"parse": []}}
    if dcfg.get("username"):
        payload["username"] = dcfg["username"]
    if dcfg.get("avatar_url"):
        payload["avatar_url"] = dcfg["avatar_url"]
    if dcfg.get("forum_mode"):
        payload["thread_name"] = "Test Esports War Feed"
    discord_send(webhook, payload)
    log("Messaggio di prova inviato.")
    return 0


def repost(cfg: dict, state_path: Path, days: float, dry_run: bool = False) -> int:
    """Rimanda nel canale di adesso le war già pubblicate uscite negli ultimi `days` giorni (dopo un cambio
    di canale o di server). Ogni video ripassa il filtro di adesso: quelli che oggi verrebbero scartati non si
    rimandano. Lo stato non cambia: il feed poi continua come prima. Con dry_run fa solo l'elenco."""
    webhook = env_value("DISCORD_WEBHOOK_URL")
    api_key = env_value("YOUTUBE_API_KEY")
    if not webhook and not dry_run:
        log("❌ Manca DISCORD_WEBHOOK_URL")
        return 2
    if not api_key:
        log("❌ Serve YOUTUBE_API_KEY per rileggere titolo e canale dei video")
        return 2
    state = load_state(state_path)
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    # pubblicati dal bot in questo periodo o dopo (un video uscito in questi giorni non può essere stato
    # pubblicato prima); poi conta la data del video
    since = cutoff.date().isoformat()
    ids = [k for k, val in (state.get("seen") or {}).items()
           if isinstance(val, list) and len(val) > 1 and val[0] == "posted" and val[1] >= since]
    # i video segnati come "non war" per le statistiche (pubblicati per sbaglio) non si rimandano
    skip = set()
    try:
        with open(BASE_DIR / "cerca_attacchi.toml", "rb") as f:
            for x in (tomllib.load(f).get("attacchi") or {}).get("exclude_videos", []):
                m = re.search(r"(?:v=|youtu\.be/|^)([\w-]{11})(?![\w-])", str(x).strip())
                if m:
                    skip.add(m.group(1))
    except (OSError, tomllib.TOMLDecodeError):
        pass
    ids = [k for k in ids if k not in skip]
    if not ids:
        log(f"Nessuna war da rimandare uscita dopo il {since}.")
        return 0
    beh = cfg.get("behavior", {})
    matcher = Matcher(cfg.get("filter", {}), bool(beh.get("match_description", True)),
                      bool(beh.get("esports_words_in_title_only", True)))
    flags = {}
    for ch in cfg.get("channels", []):
        cid = ch.get("id") or (resolve_handle(ch["handle"], state, api_key) if ch.get("handle") else None)
        if cid:
            flags[cid] = (bool(ch.get("clash_only", True)), bool(ch.get("forward_all", False)))
    known = set(state.get("auto_channels") or {})
    game = state.get("channel_game") or {}
    info = api_videos(ids, api_key, Quota(state, int(cfg.get("search", {}).get("daily_quota", 9000))))
    items = []
    for k in ids:
        it = info.get(k)
        if not it:
            log(f"   salto https://youtu.be/{k}: il video non è più disponibile")
            continue
        v = Video(id=k, title="", description="", channel="", channel_id="",
                  published=parse_dt((it.get("snippet") or {}).get("publishedAt") or now.isoformat()),
                  source="repost")
        apply_api_info(v, it)
        if v.published < cutoff:
            continue                                  # uscito prima del periodo scelto
        v.trusted_clash, v.forward_all = flags.get(v.channel_id, (False, False))
        v.esports_channel = v.channel_id in known
        v.coc_channel = bool((game.get(v.channel_id) or [False])[0])
        ok, hits, why = matcher.check(v)
        if not ok:
            log(f"   salto ({why}): {v.title}  [{v.channel}]")
            continue
        v.matched = hits
        items.append(v.to_pending())
    items.sort(key=lambda d: d["published"])
    dcfg = cfg.get("discord", {})
    log(f"🔁 {'Rimanderei' if dry_run else 'Rimando'} {len(items)} war uscite dopo il "
        f"{cutoff.astimezone().strftime('%d/%m %H:%M')}")
    for i, item in enumerate(items):
        when = parse_dt(item["published"]).astimezone().strftime("%d/%m %H:%M")
        if dry_run:
            log(f"   • {when}  {item['title']}  [{item['channel']}]  https://youtu.be/{item['id']}")
            continue
        try:
            discord_send(webhook, build_payload(item, dcfg))
        except Exception as e:
            log(f"❌ Invio a Discord non riuscito: {e} (mandate {i} di {len(items)})")
            return 1
        log(f"   ✅ {when}  {item['title']}  [{item['channel']}]")
        time.sleep(2.1)                 # massimo 30 messaggi al minuto per webhook
    if dry_run and items:
        log("ℹ️  Solo elenco: non ho mandato niente. Per mandarle rilancia togliendo la spunta \"solo elenco\".")
    return 0


def load_config(path: Path) -> dict:
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        sys.exit(f"Non trovo {path}")
    except tomllib.TOMLDecodeError as e:
        sys.exit(f"Errore in {path.name}: {e}")


def main() -> int:
    global VERBOSE
    ap = argparse.ArgumentParser(description="Inoltra su Discord i video YouTube delle guerre CoC in modalità Esports")
    ap.add_argument("--config", default=str(BASE_DIR / "config.toml"))
    ap.add_argument("--state", default=str(BASE_DIR / "state.json"))
    ap.add_argument("--loop", type=float, metavar="MINUTI", help="resta acceso e controlla ogni N minuti")
    ap.add_argument("--dry-run", action="store_true", help="mostra cosa farebbe, senza inviare né salvare")
    ap.add_argument("--test", action="store_true", help="invia un messaggio di prova al canale")
    ap.add_argument("-v", "--verbose", action="store_true", help="spiega anche perché un video è stato scartato")
    ap.add_argument("--repost", type=float, metavar="GIORNI",
                    help="rimanda nel canale le war già pubblicate negli ultimi N giorni (es. dopo un cambio di server)")
    args = ap.parse_args()
    VERBOSE = args.verbose

    cfg_path, state_path = Path(args.config), Path(args.state)
    if args.test:
        return send_test(load_config(cfg_path))
    if args.repost:
        return repost(load_config(cfg_path), state_path, args.repost, args.dry_run)
    if not args.loop:
        return run_once(load_config(cfg_path), state_path, args.dry_run)

    log(f"Modalità continua: controllo ogni {args.loop:g} minuti (Ctrl+C per fermare)")
    while True:
        try:
            run_once(load_config(cfg_path), state_path, args.dry_run)   # rilegge la config a ogni giro
        except KeyboardInterrupt:
            raise
        except Exception as e:
            log(f"❌ Errore imprevisto: {e}")
        time.sleep(args.loop * 60)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nFermato.")
