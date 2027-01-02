#!/usr/bin/env python3
"""
Cerca Attacchi — trova nei video delle guerre (VOD esports) i momenti in cui
compare una base, partendo da uno screenshot.

Come funziona
  1. Raccolta (--index, avviata da GitHub Actions ogni ora):
     • prende i video pubblicati dal bot delle guerre (state.json) e quelli
       elencati in cerca_attacchi.toml (anche VOD di Twitch);
     • per ogni video guarda un fotogramma ogni N secondi (senza
       necessità di conservarlo dopo l'analisi con yt-dlp e ffmpeg);
     • raggruppa i fotogrammi consecutivi che mostrano la stessa base in un
       "momento" (scouting o attacco) e salva l'immagine e le feature della base.
  2. Ricerca (/findattacks su Discord → Worker → GitHub Actions --interaction):
     confronta lo screenshot con tutte le basi viste nei video e risponde con i
     video e i minuti in cui compare quella base.

Usa lo stesso confronto di cerca_base.py (rotazioni, scenari, percentuale).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import cerca_base as cb
from video_source import Blocked, download_video, provider_unavailable, stream_info
from war_settings import load_war_settings
from youtube_api import Quota, YouTubeError

BASE_DIR = Path(__file__).resolve().parent
log = cb.log

SEG_FEATURES = 1500          # feature salvate per ogni base vista in un video (bastano: lo screenshot ne ha 3000)
SAME_BASE = 30               # punteggio oltre il quale due fotogrammi vicini mostrano la stessa base
MIN_AREA = 0.12              # l'area di gioco deve occupare almeno il 12% del fotogramma
FRAME_H = 720                # altezza dei fotogrammi analizzati
STEP_BACK = 10               # il link apre il video qualche secondo prima che la base compaia


# ═════════════════════════════ Archivio dei video ═════════════════════════════

class AttackIndex:
    """attack_index/meta.json  → video e momenti
       attack_index/feats/*.npz → feature delle basi viste
       attack_index/thumbs/*.jpg → immagine della base (per la risposta su Discord)"""

    def __init__(self, root: Path):
        self.root = root
        (root / "feats").mkdir(parents=True, exist_ok=True)
        (root / "thumbs").mkdir(parents=True, exist_ok=True)
        p = root / "meta.json"
        self.meta = json.loads(p.read_text()) if p.exists() else {"version": 4, "videos": {}, "segments": {}}
        self.changed = False
        if self.meta.get("version", 1) > 4:
            raise ValueError("Versione dell'archivio attacchi non supportata")
        if self.meta.get("version", 1) < 4:          # versioni vecchie: altre regole per le guerre, si rifà
            for f in list((root / "feats").glob("*.npz")) + list((root / "thumbs").glob("*.jpg")) + list((root / "armies").glob("*")):
                f.unlink()
            self.meta["segments"] = {}
            for v in self.meta["videos"].values():
                if v.get("status") in ("done", "partial", "error"):
                    v.update(status="todo", pos=0, segments=0, dropped=0, tries=0)
            self.meta["version"] = 4
            self.changed = True
        (root / "CHANGED").unlink(missing_ok=True)

    def save(self):
        tmp = self.root / "meta.json.tmp"
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False))
        tmp.replace(self.root / "meta.json")
        if self.changed:
            (self.root / "CHANGED").write_text("1")

    def add_segment(self, vkey, t0, t1, n_frames, f, thumb_jpg, area):
        skey = f"{vkey}__{int(t0)}"
        np.savez_compressed(self.root / "feats" / f"{skey}.npz", p=f[0], d=f[1], s=f[2].astype(np.float16))
        if thumb_jpg:
            (self.root / "thumbs" / f"{skey}.jpg").write_bytes(thumb_jpg)
        self.meta["segments"][skey] = {"video": vkey, "t0": int(t0), "t1": int(t1), "n": n_frames, "area": area}
        self.changed = True
        return skey

    def drop_video(self, vkey):
        for skey in [k for k, s in self.meta["segments"].items() if s["video"] == vkey]:
            (self.root / "feats" / f"{skey}.npz").unlink(missing_ok=True)
            (self.root / "thumbs" / f"{skey}.jpg").unlink(missing_ok=True)
            _unlink_army(self.root, skey)
            del self.meta["segments"][skey]
        self.meta["videos"].pop(vkey, None)
        self.changed = True

    def load_feats(self):
        out = {}
        for skey in self.meta["segments"]:
            f = self.root / "feats" / f"{skey}.npz"
            if f.exists():
                with np.load(f, allow_pickle=False) as z:
                    out[skey] = (z["p"], z["d"], z["s"].astype(np.float32))
        return out


# ═════════════════════════════ Video: indirizzi e fotogrammi ═════════════════════════════

YT_ID_RE = re.compile(r"(?:v=|youtu\.be/|/live/|/shorts/|/embed/)([A-Za-z0-9_-]{11})")
TW_ID_RE = re.compile(r"twitch\.tv/videos/(\d+)")


def _unlink_army(root, skey):
    """Esercito e risultato salvati da statistiche.py per questo attacco."""
    (root / "armies" / f"{skey}.jpg").unlink(missing_ok=True)
    (root / "armies" / f"{skey}_end.jpg").unlink(missing_ok=True)
    for f in (root / "armies").glob(f"{skey}_bar*.jpg"):
        f.unlink(missing_ok=True)


def video_key(s):
    """Chiave stabile di un video da un link o da un ID YouTube."""
    s = str(s).strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return f"yt_{s}"
    m = YT_ID_RE.search(s)
    if m:
        return f"yt_{m.group(1)}"
    m = TW_ID_RE.search(s)
    if m:
        return f"tw_{m.group(1)}"
    if os.path.exists(s):                                 # prova locale con un file
        return "file_" + re.sub(r"[^A-Za-z0-9]", "_", Path(s).stem)[:40]
    return "url_" + re.sub(r"[^A-Za-z0-9]", "_", s)[-40:]


def video_url(vkey, v=None):
    if vkey.startswith("yt_"):
        return f"https://www.youtube.com/watch?v={vkey[3:]}"
    if vkey.startswith("tw_"):
        return f"https://www.twitch.tv/videos/{vkey[3:]}"
    return (v or {}).get("url", "")


def hms(t):
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def jump_url(vkey, v, t):
    t = max(0, int(t))
    if vkey.startswith("yt_"):
        return f"https://www.youtube.com/watch?v={vkey[3:]}&t={t}s"
    if vkey.startswith("tw_"):
        return f"https://www.twitch.tv/videos/{vkey[3:]}?t={t // 3600}h{t // 60 % 60}m{t % 60}s"
    return (v or {}).get("url", "")


def grab(src, t, headers=None):
    """Un fotogramma al secondo t (ffmpeg salta lì: scarica solo un pezzetto del video)."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{t:.2f}"]
    if headers:
        cmd += ["-headers", "".join(f"{k}: {v}\r\n" for k, v in headers.items())]
    cmd += ["-i", src, "-frames:v", "1", "-vf", f"scale=-2:'min({FRAME_H},ih)'",
            "-f", "image2pipe", "-vcodec", "bmp", "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=90)
    except subprocess.TimeoutExpired:
        grab.last_err = "ffmpeg: tempo scaduto"
        return None
    if not r.stdout:
        grab.last_err = (r.stderr.decode("utf-8", "replace").strip().splitlines() or ["nessun fotogramma"])[-1][:160]
        return None
    return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)


grab.last_err = ""


# ═════════════════════════════ Solo le guerre ═════════════════════════════
# Durante le live lo streamer può fare altro (attacchi normali, il suo villaggio, base del
# costruttore...). Nelle guerre, in basso a sinistra c'è sempre il pulsante "Mappa di guerra"
# (pergamena con i puntini rossi), in qualsiasi lingua: il bot tiene solo i momenti in cui c'è.

_WAR_TPL_B64 = [
    (
    "iVBORw0KGgoAAAANSUhEUgAAAFoAAAA+CAIAAAAkr5sZAAAgAElEQVR42pV7WXMc15Vm3puZlbWiNuwkwZ0QCYKkdomyVtvqtmy3"
    "FW27Yzqmo7tj2r1O9DzML5l500xEv/ZD98Q8aTztGcuSKJsUKVLgCojEDhIrsaNQS253vnNuZlWBID12qURsWZk3zz3nO9/5zklx"
    "8/o/G4YyBP4JFb6h7wxBP+JltL/Enm+Fodp/VvsOpFMY+06A/8NQhWFg2nYikfS9oFav4Ue8lRHir9IUUhoS3/NpBH0RvDAlWieP"
    "v6cvSh8mhNS/Dmnt/BH8SJ8X+kh9omfcUXTjVhjUmuvWV9W3RyuTQp8GVyLbROahL6q5vPhkv+NL0ZJo7VixH3ihUqYpeSsCug+h"
    "6A9GIATeoRR7lhxtQ/NEvDL+QdLfVKgPMPGtFGR0nDEUymiakU0rhBGbJ/5ba/2WEK3f0CbzPWNNWIrkE9A1FZubjgxxQBgdtM/a"
    "v4t1lAxDSUZRyve8RCJlmmalUkknU4Hv4Te2KXBDdCFhPGmNaLfI73jZau8FRfw26QtcTEm9wbxcxWaT0Rn2nrz5jYUbNyJXVCI6"
    "2iC3w9dAmyfyRrKDNpXRHkbqqeZQLUvtjRr+sBC2kKbvG/PzC0tLS7VqNZdJDxweSDsObQlcBdshmqsS+66gz67ir2HktAabwQil"
    "NMml9Sm0V2jX0KdSregQe28D5ghiv1eG2LPq9hsN4XwqMs3+/Xryl8LYe2Qr8vF7SSslBKlUaleuXC0Wy2fOnPvl//35nTujP/rh"
    "Dy1bkntgXw0peDfFU0wfbTh/iX4pog2gSwCc9NFhDD/xEWFkFNUKOiXag4XM0XYNwdvf3H+15/rtG9U8i9jrceopFlJCI4YhAl/Z"
    "CTuVyo6NTYyM3D127NR3P/iTUrnXsjP/8s//9G//55MPf/RHyZTdcHcNYIfBTqJCfdvR+vQWCO2zeufD9i2P4ZX+kfGmCu3WLYiM"
    "jhKi+Rt6mX/3sx/sDVF9m+rJOBD793//S+gVspuZ8TveG/qTDALDNBMLCyuXPr/S3XPwRz/6acoBWgR9fV19vf0ff/xzPwjOnBmq"
    "Vqu+HwBnDWXCj4LQ8H38S4bBxuON8wT8+yBQ+gBFQUZeTCDKeUWH5T4Qfsa6Ner83V9/n9dP75YPqTA2Sts7QtN2WzxxjEZXwVBP"
    "W6u/odhgr/G8IJPJrqxs/OIXn5w4OfSTn/5ZqViicyLLBrBI/8DAwMcf/8J16/19/ZaZDNjXcQINRdEq6RvJho4iSfueiqJd0OqA"
    "G1Hm+e3miOFJaWRR5t//1Q/EvqOl0Jl8/0vGROCZVhYc920WB4+Q5O6hKBbKszPzn/zq88Hnzv/43/1tNttR29myLdN2EsgvyF7d"
    "vX29vd23bo5sbe309x/EKkLKuwb/S2ZVEZgLvYz96UwnHBGlUzKUjPB43+4alHjis0QBYYnfhzU8lVk9cUAzMvUPWFdAuyydZPLm"
    "zXtjYw8uXHj5/e//ab4jt7v12LIsAk5eMLgY7vjVV1/LZNL/+j/+ZWn549cvvtZZLurdkZKpIUVK0Ar6yBPDOHFoU4V708Lv8TL/"
    "/mc/fIoTRKG+/90ywtPcT7SxT04QvKVC4K4TkxPTDx5MvfGtt9985zvFUil0K5adZIMhVny6U4A63YyRLxZz2dzszOzE+PjubrVY"
    "KGYyGbiX6/nkZIgssAMZoSSbyWAfErFPRwEd34swnvHe/yfzH/76B087UD3zDBosRZP07vOX6MNYpmlbCUCglNbo6Nhnn33x4Y9/"
    "8sabb6WcpOG7uK3QcwMgJ/8fKrpVvtsQ0DowcPj88LnNzY1rV6+Njn7jeb5pyd7+ftuyOKwUMQvtivQSMesULVbJq/g9zWGI219+"
    "9DQMCJ8ZLZztwlY47Gci2DcZhAL5tFjoevRo4eate5cvX/7H//Qfh4fPmRT/ggoURTya80Io9mIRcRMiaV6lsruzU/ni8pVLn1+y"
    "Tbfc2XX69MlDB/uKJUSQYduUtjzPbRpCEoTi9Di7j1sg2sK/fFbgyH0wAXP8t6ehR2ioZ0EKXTB85l+BmgI3KWUCb2QHOMXk1Myf"
    "/OmfXTj7HHInAILcR59eNFOZaiPaBjkLbERhIBLJtJN0VteWVtZWx+9P3R65srW1ViwWksnEkSNHDh8+bEqgkoMzIzerMEgkUBqi"
    "DFRCUhEoRVRnPAsHxV6QEbeufLTfHL/FOzSdCZ8OqIItLqnCQWlmOteujVy5cu0f/vE/P//iC/WdjXq9TvfJeCfpP8k+r9FcW1jG"
    "DDhUunCRpmMjRITbqFmOI530zOTo/MPp5eXlycnJ7Z3t/v7+o0ePdHTkbTpMmqYwTcOSXLPIiKpyXbHfkZlbqBZvZ3Nc/kjt9VXO"
    "w+H+dBLXbe0JZk+OVvqjFA4If3tmdn5k5M4H3//J6dODpnBp91oJEqZAKYv/LKZtVPPzJmpzwBjYWxzBBR2gGH+yqEpt+MgrCAR4"
    "QWJre/ve3buP19eq1crG+kaj0UD4dOQy5VKx3FlKp5O4FPZERkw/Yu7aEzVbN1rbGkbOees3H+2pP0T7QXvswdaV7XHRdBadSjQX"
    "klYi21G4N/rg6pc33njjreHhYSeZwGoQJyJKNOQREreJ+8VuUsgo0ZQ2uDiicDNNCwWMMmzkP5vOgBLYD33DMoVFPoDjYTOc1g/8"
    "7c2Nx8vLa6urM9NT1eputVatN+q+7/f19fV0dxeQ1bNpU4pUyvED13NrhH4MLqIFCqE2RxM7wqYLPelX6gkT6PW3zMHpkjYcuRAL"
    "mZ57ODX9sK/30LvvfrujIwdzoHinwo08wtLmwJZLfkXih0ZDGAIw4EIJCXD2hAlzsP1SKXJ9fX3LNGyLI4FTIESTIKAIAVoEaqdS"
    "2VhdmX/0aGllZWJiYnX1MZAoadkwSE9PZ6mcL+TTlq2SSVNRwQ6jS13c6YxktRWFqlWB/3YqptqrNfKIkDZT1hvevbuj41NTUHVO"
    "DQ69+OIr2VyOcChUpkUiF0WHtHU40k+CfJm1A80USGUSHhhJbefxelhrSM45IC2pUjHb1SmzaXi/YcqIfbFbEbck3IWdIRqIfCGT"
    "S3f0dB9Qwq7WdudmZubn55fm53crldm5lUtfXMmkrb6+8ssvn+vv7/bJ9h5XibFIdPPXHz3pHb+NpsomXiC6sfgwqhMsuODdu/d+"
    "9cmnZ4bPf/+PPjx+fBA6X7VWo0KAEY4JKD4lFUMYPgLbCO0hsc/iN0G1sTo5tzQ67q7vSB/2EKaTsAodxy8MJw/0GckEiTs4mGgN"
    "Aw3nakFAZJFxKHg84jFU7sGUiDKjUa/XKIR2798fHb03cuf2dcsKhs8/d+7ccCaT4iAN9I3H3rEHIp9AVrGXg1N4c1UmtMSCF2jS"
    "rZu35hcW/v2f/+Xrb77pub6LXwWupHBNSVKnQMC5ctEQpLRmil+FiiuhqBgD14SdlFGUjicagfJw254SWzvb27sVJ/CFshDyIcGQ"
    "JXRlZfB9E1MNNPwwfMqYmJEOBPKL/Sj39h46fuzi2xcnRm/euXN9ZORqZ2d5cPBkOzJYbbW8eqq6RbkiVgeiv9GuQrkIseFA66mp"
    "6c2NLTDrb//B93oPDHAFLrBBlOkE2JRvkmPDmUKucZslgLal3Juy+aBkwuos2Nm08qlw9yygsyXSCRAairyQKzpYJGQdiQMGXs8o"
    "ROCMuIGFOGGBddMqpJUyk2nDr+HwlC0LpTyOQmICrHDAhc2Uaf0uVVtAtIn92uKkIC3cc6GYGx+fvnt3tFarv/DCSxfffDeT7ahX"
    "d1mYMBilBDEBC07hc+LU4S51yGuLyKgSipV73JUpEsUcbXHAXEQpTxpmKulkM6EN7YMiAbHA1mQkluSbdbeBkzsO8q+Dj2p6xT7C"
    "xiMvsQ2gyfb6+urS5Pj4yMjXA/zCuVhMlBoRLV1A74kU0RS+Ig2JiyYqTBOmlevIwziLiyuXLl1eW9vM5fLvvvf+8AsXk7ZZq+wK"
    "Lqmwd8JUFtUXFlejpohU8lj5FjHDFy11iO7c9WBomXRyTioWBrmYwSabZsP367Vaw3MtSsG2LlBwyobbqDdcLNTzkplMmHAcHMCO"
    "EzLiUvEXuLVQWmtrq1cu/2Zk5Nra2vpLL3+7s7Nzd3dLMpbGwaJikaCNhRlNqVVp/YZSvuf7yVRye6v+yS8v3b5z+/DhA++//wen"
    "Tp8tFrssJxPUayADyBfkSAGtFOaQcRHVvKJoJ3CiTQwgz/DBMuu1ejadsTM5ln/JIqYKdakb1N2d3QpqXKRoOjnFImUn7DCAHH4C"
    "KwWMrIbZFIPIS4CoG8tLDx/OjY+PffqrT5aXH7300oV8Pg9EsqjwCduwY5/Mp2IBSFelOF0imSgUMvML819+ef3mzbF0OvMffvZX"
    "J44eLXeWTStBia5RQ4SYtCd039w6klKfw6BconNzqJodjOiyRPcV4QXFoGnC9TK5HIU9UCmKJMlqF0kh6XRKys5kYnt7e6tW2+Xg"
    "paSFjyO/mAmUSJLckcV43mKhGRFy0Pb25heXPv366+tw1PPnzw0OngKp16ynHTAt3TpQRsSfNQOgdbPmnEymeMPlrTt3pqenAVE/"
    "/ekfD509C3KFSxOaA/cJjkmijAzJ/hntjaZ0YVxOt8mwXEWEWskOZaR0Mde0qQBD/EutehmSxT/cKCyWtCzPrYcbPuKDOh/MYYGd"
    "qNtgN99HSmuYdCE72tGAToX1b2ysLS7OrzxefunF8wMDhyCgWJyYn2h9ROZgQU3GaoqFpblu4CRSXV29UBy++OLXuVzunffePX/h"
    "+aTtgPAowjMOM8qVrc6g1FRVRDyJbxhs3GTPCKKuCBbJNTFYN9EKk9YfBF693tjY2gZVyeayPb29VIhx/wHX4qIUjMLdWV1bXFhY"
    "W18PKHkg44bM/YVlW3bVaYBdVNJYarGzrLiJGPqBCKA2BBsbq8gm6bRz8uTx7q5yMmkDcyN4bBklzizsCorFAZMbgzKVTG1uVj77"
    "9F8fzc8//8JLb3/ng3K5gMAAffbdIJIX2ipaBueoncJ7hiTga0sLLsOE1K0Fytso4KEPA//AVhF6oKwwB5QLkoJ81200AsICzcFJ"
    "Jic3dEMUgasbqxvbmw2vDiPCIyzbIUEA2EJ5BN/45CCBC6hDdBGQUuUjK5tb8CYgTDGf7+7sKhRy8GzL1Lk4VG21qRXxH5LkiSdi"
    "q92Gu7G+fePGLVCdAwcGfnzxzbPDw6l0znOrwCjqKYfiSdFWQ7z2CN1QjKgK90j8oEEuhG0OkRES2QzuGTUo6gsIqLDR+hrV/sgW"
    "gPre7k6Lo9qk/iCHnCWok0CiYGA7VrFcKBh5J+Gk0+mEk2D3DLWQBrMj08JRNCQxNNC2AGg93wUhgJgEcSSVTnleXXsyw1qrjmNi"
    "a8RbaiIVrc/OzMEWQ0PnXn/tzTNnhhNYMTkFEofQF25hAN87eVVI/Chq1RGQBXEbVEm+Ht6IAlSc2K98EXVFDquGhAOQxnUrFWD8"
    "Nu4kl82mU6moS6udTKvGFnXkUHnlLJkr5HWIgWIkLEvETUJi60S7TKKIEF/ZYUHPsKmg59BHFhcXTp44lkolQwAeSwhKasRt68JF"
    "jT3u1NTr1fn5Rw/G73/vgw9eef1bKdtBwFd3t6KtF6zZCNkSJnVVC4BAiCIT71arWzukgIIY+Z7gIgQwaTi2mU4lMqlsocNK2Nli"
    "J+4jkU2XWAUKPP/UmWHKjgr8lcp+XaEiWGANj4QxH3eGrz4u5pDcpfs3JgtIjNXs7UylFG+P5NIdP9Yb8Mv6yvLyysrKTmV3aOiM"
    "67qEygRKe/oj+ntLRWkBxMmYmZn53z//X6+8+tr580O+V6149YTtMtSFsWJjaYuIKE9EnAFu7O3uzI8+mB65bVMlSnuVTCaLXZ3J"
    "UiF1qC/TWTTSuJWcZD0GVVYUYYFhcVbhskVvteDlBHRSXhmAATIHjRTYtAqmkLwTQvcaDC2sa1qn/xj5aEiAPzU1dfvmrccraydP"
    "Dvb19oEbcvUUcA0qoiQYoynoNiAbnkMbgnyOMCvkC1yV+9wbC5NJkDxTCF2pUJHF2kkk2Sjd4zFVdXd7Z31V7VbMmmu6PqDSwrRC"
    "wikVi+lM1spm/FTCh04hSLEJub8YzVhQJ8aL5I6YrcPb4RPUa0JQ2NzGllJnQNr5kGQFBgZWntva0hGpYbWd4FAIhAlqSwgf7733"
    "DngaZHvh67toDc+0l3DNgp1wAKCjLY1RC/QQwYYSDioP22RdU0cmy/9RWzvUcYPbhFaTgnhuow2LyE9BNbbtTDab7ekxOzsNPgco"
    "hdKYEHB3XXMdpURr2kJHmJSRyGlQQYa14XiPSQYVvZzaqb/GYRKqSBmK5I+ocwrUQIqam5t78ODB0uJCT093b28vIsW2qBiO61Yl"
    "9oo7FtNokxV5daD/kGOn7ty5N3R2uFgq24R2SQe7Y1k8haAzky4BVZvoTveV7SwcOHnEqFWtnaqouynLBijm+/rNA71GNmVEWU1F"
    "tAwcREMxzdVErUwWQWKVkJVfcs5ao16t1itVuFvo+eAXEuwTYlYyiVRp6EIORItOI6JGFNdXqG7g7GNjY48ePoTNTp8Z5DSkiOUS"
    "Z42IsQ6VtnEXEbJTGaTbYUtTmbt37l07du073/3uoYHDuhtCHqmHA5QuwuLkotUoFrlk0i4P9OUz6erjNW9nN5PLOtmszGaNTNaw"
    "QxaH+VIUKT6TETYLhXG8NEZB5hF6tMtwa/Xq+tb20srC1DTKFVRiAlQy6Qy+cKF4sE8pW1BOje0aLY9QGKeuVLbAyRYW5nYqGz14"
    "9XYmEgS2nMRVRIL2DCowDZPR7gp4QaGQP3v2uc8+Xf3441+CEWQyue7uPhX6PCcW+a+eaWNANbRdBd8qXB/Kpl3Od+SzuyuP1zc3"
    "3M1qUfp5lKauCcJBLhjyvQIpeDVUe/OkADkeVeUGFe6KChCQVkTr+vLj+fHp9fFpe3U7i9yN/CXMHSN0e3pFbxfqa0WIyB4XcPQy"
    "tcHmwq8ru9ufff7p/QejaIcfPtyfTSdMGWhhSHKVq+J0Itr0Y4tvlQPGktlM+tzw2fX1jctXbnx5+XJvd98bb+QcB8qrzScIdd+Y"
    "6AXrrlHAh1ok4rAl/zVSpVzdr3nVXZKBSK+gvTMVlfnEipTPZVuTvioqf1jMIaUrIGzH/tqBD8XZCjxHBVkpSuhjCepFJXzP8klA"
    "CRhwSe9RMp4ejHqUGA1ZW10ZfzC2s7154vjRnu4SXAPwyn4RNkfLYmdvJVwrmnEQtCe4Qi6TuXBuuFarLS0uf3nlyuFDR48eO1aD"
    "Dk4sT3CHlEtTSgyhNoE0ImMrLsoY81WhmIczbKytbW1tdnR25jvLOsTQmbNpUiXUuBg3nOh82DbKEqiM8cXzwGWwmHKxEJa30Iuj"
    "hAAzAcUAN4UsDcLwEBmfwWRAUqyGkRevr62Pj49vbG5AxD9woJ8KTtPQK2+bDxJtE5RtmYXyJOQGjwoq+AL6Wm+/+dYnn3w6/2j+"
    "0qVLYJPgMD1oExw6ACcEkAHacat6ZkqPcOoZCqwISIDkoagfgndQ2dkhVRMcrJ6Gjmg7gZl04IYyYBChkTitCWEF3JsLuMWCZFir"
    "o9BAj8Kwzc7jR2Qk9uFcZgJSYbmoiK5w6R23eZSeIaFq2Lp+48bNWzdrteqZM2fOnh0C/UWJtEfTaVczVBuUaiLCURewqgKKkEWF"
    "cuH552/dun3t2tXp6SmkuLfefvvgwX54Z7XmghlT7y/6XKgTXNTMZ/6DGwaMFEpFEGoEGATf7a0tr+4iHaeyWSefS6bSVPwoaWmh"
    "jSVD5k4ByZ40uEC0B1kF+amrt8dKOsj/gY4Wg3HQ4GafqfUlFtVYWG+4dUvZDx58s7K8CE8ZOHQQ/W0kp/1TKBq0nvi91eIiTCeI"
    "5IBZ++GB/n7cw9cjt0bHvmk06hCdTz93CqdGTKFmTDgW2QNUyYgyZTTCyXirp08kdY0ceLNXQ5r0qmubwc5u3bQ6CgVVLKFskRib"
    "NEU0EkAuEaB6NFhzBpcv9nXnersht0LMgEF57JbVaMrA3LliAFIy0u5IcVDoITQmJx5MjD/AMMQrr7wETwckww+bSk/7IJ14IlQi"
    "XswMLdQ8hoES95zOJI8eO4ICfHFh8fbt0fW1x9VKpZDPQ37Ski/YCHWnIfbzJGhz+JWaFgGrQdQEcQNKHgYoGb6rb1S8zZ1K8BAa"
    "dvlgf/pgn93X7Rv+FhpEHnhFaDnQzzOoVmk0BC804+kqNB+R5G4cKypmc2AYZtFNZ5lwUCvBFpvraze++gpduM5y4cK58+lUEk0W"
    "xV7V3qwX4ukzDu1duJaKAzEhk0aCNtEHhn3u3P1mfHzi6rWrr7/2OvJouVwEgqA/DLM1sJmaPDFV1FAAkVBnEwP9OBRhiDHX23y8"
    "uj0zJzYqiYYHV1pbWEzNdfWdPpXsKq7BD91GYElMD8I3UKpxHwUw5Jt+ICO/5nqf3FlGEoIho7rZtHCRRnV3ZWllcnJqfn5xfqH2"
    "4Yc/6Owqk2zIFbUucP7/w1B/8xd/GI9+xjoW74NJm0M7hDoaZffubgXFLpSoza0tuG0ulyWtBZWrF+jOE7c24oFctijOVNutbW1t"
    "VUAr6+7jmUfB2pbTCBOEvAoeXPU8qEylnp5cudRRLqXzHQ5AlzoDluACiWgKTz/51JvgKSFmGCoWXAPNHoR6NDt74/q1r776amJi"
    "fOybe29867XhodMoEfgToRGP+BlP8472qS7rKW03ThJcHQoIbfhm8NQp1NUgvGPfjC4tL6ytLS8szHd1Y2ygVMwXUL1rcA8jAFJe"
    "o07FpO+vLC6tr6+bCadcLMHfZDJt1qs0f22ZbkIGaSdTKtrZjJl2Ai7HIurOmjCzdsK8JknV82qmjLaO4BYygmWiPJ6YeHD16tVb"
    "N2+DCuBWT586it40LMsDRujCmm0qoPpdvCPOydFjACquhijZgCZBa0U5Vqlso0BcWlpGcxwVAY5IOg5L0mY0aqWfmpCk8dM4gmVC"
    "aYFu1d3bg6ThNzza8ISlMkk/k0x0lXqOH7HyucCWDbYFTIAPAjdo7sOU8TC50M1/fubDwdAyt7sFj7ZIdD83NtZv3bx55/ZtSDuQ"
    "tS9efAPJEcN2Ggb1pJGUsu35j2d6h7j+q//a1qmWvMm6UaYnFaiwQJ8b7Q80fREgC4uLE+MT6FmgYuzqLB87egxtzq7OboxRlPKF"
    "LEb8jJCKaN0rRRME2pNPxaitiD4alo3aFIxKV19gVT49u2JETTruR+gSae+DMrQviJ+Ek4SxWG9CI6mOntr8wuIoue03kI27ursw"
    "IXXo4CFQX0iHPEJBMxLcuzal0WqwRZOQxt4RWdXs0bZRFDac1JQ3ZIUH+097k7AbjVpvTw+Qv7u7a3JyfB1hs7R8587tcrlzCDri"
    "0NDAwUNoTQFmUQkTeya9AnW9dnKTmproleK+qfoQujqwRMxn9ZaAELoNph6qbefIdNGWhgp3jusuLi7ev/9gfHJiY3MzYSfQ9EHH"
    "AIV8Kp3UaZV7HbpRK/Y23mP33zu9IThY3o8TitT97vbRUa1/R6wkzkG41VIJCNiDCALOrULsX1x+ODcHDW5zc7PWcBP8opEdFKCs"
    "tAQs22AyBQKit7sb1usSYe+5ynUNzw3dBg1oA5ZBZ3mKtjk6Ft0YAyohqgrhp6AVt2/fvnfvHnZidGwUlXt/fx8G5+AaHaAz/FhS"
    "tLHMeRWTI7Ene+pJgvCJOWTzb/7ye0Zzspabp2rvlIf+kRqApABYGFCAHzqOA1vk80gInejugbyjnzj38OH0zOzy4xV0SR0oBZks"
    "enRBEM14spYO92DphMtwAss9j7m0ZjWjBxTix2mwzxjRwCXwINDi4tKNGzfu3rs3Mz29s7OVzmQGBwcPHx7AFGE2m5E0PdEcrtei"
    "tYpklLb7an+oaQ+I3Pj0v7Qjq04QUZWqxN4BqOgZkpArQewWqBPlWnSS63XoTpMTk7Ozs6DJx48fO3wYU45HTg6ePn78OPJIyFUA"
    "Vzc8Q6aHqjXnY0mGOzFtTfJoEkRnGroW5g/wINDq47XZubmRr0cAZF2U2zBr2lUoYoq5BIrY3EjZsq+Sex+E0RDJ1wqfmPnabw5y"
    "kLBV2rRmA6NCqc3CLGmCDABnfVbR8R8EqO2NzfX797/Z2dkp5EtHjhw/MzR0eujMkWPH/Uad5GuC1cDkREHaCZXqAVP6eHhbxQUQ"
    "24I+4QfbO5WlpcXxiYnZ2bmxsSlg2aGDXV1siI58Ht2ZdCZtUpMxjJ/Warmb1MLS3mfq9GDIfu+w9k2Wq7an3J54iEXpvofGe116"
    "Yedha9wi7i+JB9rSqc6uEsDs4cP5xYXle6NjMzNzaO6+8847/Qf6Uo6jXS5gJKDJJbamJvlRtzhK8PB50kT1/Oz45BSagZD58LBY"
    "OmVhkBQTgblcB/JFoVBIUSvb3Dc2Kp4xwGTEo7dq/6N2+83RjLL9A/gan1W7AI01UNsc3UEAGqlEwnXNvr6DuSyaCr3Ly6tra2tX"
    "r14DbXv11ZdPnDjR192bTqaZHCHQGlyW60GuUCd1neABU4p1SXQu0QkbGxtFEsERCD2UkVDcePA4hWSXxLCV7lIZT1HG2wZe2xJo"
    "3I94Cg37W0BpywpxaDefPVCREBEpG/odN/o1PdTqNsGnk5RCxwExpXQaSloKxgJPh4NMTU96DQ9PvqXwS5qSoy4XGlTMj0L9IJOI"
    "O6Q8bI5JIAttxMmpyRsEFtWDBw8eO3a0G3OieKQhB1k2g0YyiVytFhhzQN0bi8bW4kFgJdse5TWacwvtb51Z/tCIHh4yOXaaD21J"
    "GqQjCdwioCO53+S2l6knH8PowUktRlNHCi0R2lXOGwkHDyZggjOB+CnSMynG7NzDpaUVt0HQS6pKNk1gzDobdapZ+NDZhBtkAoCE"
    "Pu70zMztO3fgIMii0OVyHR1wB1CbFDdoWadVccHVfDqu+Uihbtfp7RStPKBal4pH96I0ZnmkJPCDor9MxK8AAALnSURBVAHtMVo8"
    "Ic2WkPoImPOoQpOcPYgREOSZKJwg8EOsgJrpMQcmFYJn6nleB7qEZfJ4YZjEEA96yx0gzdlCsQwVdmp6dmn58enFpZdeuFAu5Ax6"
    "Ok4LpqzAsoGRnhF9uOD8IsHn9Mwj0IoTp04Vi0WAKMxBpIZGznRPOGjind4cfiIO7WabCRjTFi6qQaOj5yg5b0oZzxsYkUiAD1vV"
    "hkuNnEBAHK3VfDSRdYiB8/f09EHhQ39zY30TfLQBymSgEYXPQv6Rzz13AjPNUGy0+ckcPLgIz+BHb6AUB46gJ7ssmjwgTS9XXF98"
    "tLi+tfX5b77c2Ni+cO7s4YED2XQSFkYbBbjKxZ0NFWO7Ut/c3MIo3qP5ZYx0D597HrkU9A8lEqvhUfOcW3kBd510n0U/+GXXXO/+"
    "7W+8wCBEQyGHrRZGd1cxm0vzbKKIJCr9MHYYaEeH81vrG5W5h5OY2EtnCplUMZHK8RM34cit8QvPZzHxMvtw7fSZoQOHDloc8fAL"
    "1939xb/9z/vjs+fPnw14olME5BckodKgeYKbSUbCFgmOaiRdUO5MvpDOISn2raysXf/q+q+/HKnWw91q0FkGCjiSB8x55ifcrmwj"
    "g2xtbz2YeIgoOnPmdLmzJwOnwAwcjS5SXkJfnPobUiOinkfV8zWEXbD/8uONF1+6WOrsx6rnZicv//rz9959C42aqJlocoeV9Gua"
    "iAlJGCXQwWwR5jbtd7793Z4Dp5LJAuzmNRrY0n/67x/t7LhWKVcsdb988S0AWFT0KERQ7eq1K8LwMbqoRT0SdFmxDz1SJvTwhc6o"
    "tXqjVOquu24qbRNE+BYGEgYHzz569Ghi6tHG+k6plD/93GB3V5eVcNAH3a1uIqXOzM7CypW6T9VA3wDehGSWBQWYSrKwQZND3OLg"
    "Ik1LQSCkpk+TIKJe948eOfHGxbdSmSIc9NDAwNdff51Md0DBcd0qRjSAXDA+4Mklr6y6tQrmgYSQ/w+XTSVhzlV4TQAAAABJRU5E"
    "rkJggg=="
    ),
    (
    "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"
    ),
]
_WAR_TPL = None


def _war_templates():
    global _WAR_TPL
    if _WAR_TPL is None:
        import base64
        _WAR_TPL = [cv2.cvtColor(cv2.imdecode(np.frombuffer(base64.b64decode(b), np.uint8), cv2.IMREAD_COLOR),
                                 cv2.COLOR_BGR2GRAY) for b in _WAR_TPL_B64]
    return _WAR_TPL


def is_war_frame(img):
    """C'è il pulsante "Mappa di guerra" in basso a sinistra? (forma + puntini rossi + pergamena chiara)"""
    h, w = img.shape[:2]
    im = cv2.resize(img, (1280, round(h * 1280 / w)), interpolation=cv2.INTER_AREA)
    H = im.shape[0]
    reg = im[int(H * 0.50):, :int(1280 * 0.32)]
    g = cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY)
    best = (-1.0, None, None)
    for t in _war_templates():
        for sc in np.linspace(0.55, 1.7, 14):
            tt = cv2.resize(t, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            if tt.shape[0] >= g.shape[0] or tt.shape[1] >= g.shape[1]:
                continue
            _, mv, _, ml = cv2.minMaxLoc(cv2.matchTemplate(g, tt, cv2.TM_CCOEFF_NORMED))
            if mv > best[0]:
                best = (mv, ml, tt.shape)
    mv, ml, sh = best
    if ml is None or mv < 0.6:
        return False
    win = reg[ml[1]:ml[1] + sh[0], ml[0]:ml[0] + sh[1]]
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    red = (((hsv[..., 0] < 10) | (hsv[..., 0] > 165)) & (hsv[..., 1] > 90) & (hsv[..., 2] > 120)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(red, 8)
    a = win.shape[0] * win.shape[1]
    dots = sum(1 for i in range(1, n) if a * 0.002 < st[i][4] < a * 0.06)
    paper = float(((hsv[..., 1] < 70) & (hsv[..., 2] > 120)).mean())
    return dots >= 2 and paper >= 0.3


def has_replay_controls(im):
    """Pulsanti verdi ▶/❚❚ e "1x" in basso a destra: c'è solo nelle repliche VECCHIE (non in diretta)."""
    H, W = im.shape[:2]
    y0, x0 = int(H * 0.62), int(W * 0.55)
    hsv = cv2.cvtColor(im[y0:, x0:], cv2.COLOR_BGR2HSV)
    g = ((hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] >= 120) & (hsv[..., 2] >= 140)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(g, 8)
    sq = [st[i] for i in range(1, n)
          if H * 0.04 <= st[i][3] <= H * 0.14 and 0.6 <= st[i][2] / st[i][3] <= 1.4 and st[i][4] >= 0.45 * st[i][2] * st[i][3]]
    for i in range(len(sq)):
        for j in range(i + 1, len(sq)):
            a, b = sq[i], sq[j]
            if abs(a[1] - b[1]) <= 0.3 * a[3] and abs(a[3] - b[3]) <= 0.3 * a[3] and abs(a[0] - b[0]) <= 3 * a[2]:
                return True                              # due pulsanti uguali uno accanto all'altro
    return False


def live_label_box(im):
    """Riquadro (x, y, larghezza, altezza) della scritta rossa "Live Replay" in un fotogramma largo 1280, o None."""
    H = im.shape[0]
    ry, rx = int(H * 0.55), int(1280 * 0.40)
    hsv = cv2.cvtColor(im[ry:int(H * 0.95), rx:int(1280 * 0.90)], cv2.COLOR_BGR2HSV)
    # il rosso vivo della scritta
    red = (((hsv[..., 0] <= 8) | (hsv[..., 0] >= 168)) & (hsv[..., 1] >= 100) & (hsv[..., 2] >= 100)).astype(np.uint8)
    # parole vicine unite in una riga (anche con lo spazio tra le parole)
    line = cv2.morphologyEx(red, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(line, 8)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if bw < 1280 * 0.04:                          # anche scritte corte, tipo "实时回放"
            continue
        if y == 0 or y + bh >= red.shape[0]:           # tagliata dal bordo della zona: è un oggetto, non la scritta
            continue
        box = red[y:y + bh, x:x + bw]
        top = 0
        if H * 0.008 <= bh <= H * 0.045:
            band = box
        else:
            # macchia troppo alta (truppe vicine attaccate alla scritta): tengo la fascia di righe più piena
            rows = box.mean(1)
            core = np.where(rows >= 0.2 * rows.max())[0]
            if len(core) == 0:
                continue
            band = box[core.min():core.max() + 1]
            top = int(core.min())
        th = band.shape[0]
        if not (H * 0.008 <= th <= H * 0.045 and bw / max(th, 1) >= 3.5):
            continue
        fill = band.mean()
        letters = cv2.connectedComponents(band, 8)[0] - 1
        if 0.2 <= fill <= 0.8 and letters >= 4:      # una riga di lettere, non una macchia rossa
            return (int(x + rx), int(y + ry + top), int(bw), int(th))
    return None


def is_live_frame(img):
    """C'è la scritta rossa "Replica in diretta" ("Live Replay", "Repetición en directo", "ライブリプレイ"...)
    in basso a destra del gioco? Vuol dire che si sta guardando un attacco di guerra MENTRE avviene:
    non un attacco dello streamer, non una replica vecchia."""
    h, w = img.shape[:2]
    im = cv2.resize(img, (1280, round(h * 1280 / w)), interpolation=cv2.INTER_AREA) if w != 1280 else img
    if live_label_box(im) is None:
        return False
    return not has_replay_controls(im)               # "Replay" con i pulsanti = replica vecchia


# ═════════════════════════════ Dai fotogrammi ai "momenti" ═════════════════════════════

def base_box(img):
    """Riquadro dell'area di gioco se il fotogramma mostra un villaggio (non telecronisti, punteggi...)."""
    box = cb.play_area_box(img)
    if not box:
        return None
    x0, y0, x1, y1 = box
    if (x1 - x0) * (y1 - y0) < MIN_AREA * img.shape[0] * img.shape[1]:
        return None
    return box


def same_base(a, b):
    if a is None or b is None or len(a[0]) < 30 or len(b[0]) < 30:
        return False
    s, _ = cb.score(a, b, fast=True)
    return s >= SAME_BASE


MERGE_GAP = 60               # due pezzi della stessa base a meno di 60 s = stesso attacco
MIN_LIVE_FRAMES = 3          # fotogrammi "in diretta" minimi per contare un attacco


class Segmenter:
    """Riceve i fotogrammi in ordine e salva un "momento" per ogni attacco.
    In modalità diretta (predefinita): un attacco = tratto continuo con la scritta "Replica in diretta";
    dentro il tratto si cambia attacco solo quando compare con sicurezza un'altra base
    (zoom, truppe e incantesimi non bastano a spezzarlo)."""

    SAME = 20                    # punteggio oltre cui due fotogrammi mostrano la stessa base
    DIFFERENT = 12               # sotto questo, probabilmente un'altra base (le basi diverse stanno sotto 12)
    MAX_ATTACK = 225             # un attacco in diretta dura al massimo 3:30 (30 s di ricognizione + 3 min)

    def __init__(self, ai: AttackIndex, vkey, step, only_war=False, require_live=True):
        self.ai, self.vkey, self.step = ai, vkey, step
        self.only_war, self.require_live = only_war, require_live
        self.cur = self.pending = None
        self.saved = self.dropped = 0
        self.debug = {"kept": [], "dropped": []}        # campioni per il controllo (report scaricabile)
        self.gap = 0                                    # fotogrammi di fila senza scritta/base

    @staticmethod
    def _whole(box, img):
        """La base si vede tutta (il rombo non tocca i bordi): buona come immagine dell'attacco."""
        H, W = img.shape[:2]
        x0, y0, x1, y1 = box
        a = (x1 - x0) * (y1 - y0) / float(W * H)
        return x0 > W * 0.02 and x1 < W * 0.98 and y0 > H * 0.02 and y1 < H * 0.98 and 0.15 <= a <= 0.85

    def _new(self, t, f, img, box, war, live):
        whole = self._whole(box, img)
        return {"t0": t, "t1": t, "n": 1, "last": f, "anchors": [f], "rep": f, "img": img, "box": box,
                "rep_whole": whole, "war": int(war), "live": int(live), "pieces": 1, "unsure": []}

    def _add(self, c, t, f, img, box, war, live):
        c["t1"], c["n"], c["last"] = t, c["n"] + 1, f
        c["war"] += war
        c["live"] += live
        c["anchors"] = (c["anchors"] + [f])[-4:]
        if not c["rep_whole"] and t - c["t0"] <= 60 and self._whole(box, img):
            c.update(rep=f, img=img, box=box, rep_whole=True)     # prima immagine con la base intera

    def _best(self, c, f):
        return max(cb.score(a, f, fast=True)[0] for a in c["anchors"] + [c["rep"]])

    def feed(self, t, img):
        box = base_box(img) if img is not None else None
        f = cb.feats(img, n=SEG_FEATURES) if box is not None else None
        if f is None or len(f[0]) < 80:
            self._miss()
            return
        war, live = is_war_frame(img), is_live_frame(img)
        if not self.require_live:
            return self._feed_simple(t, img, f, box, war, live)
        if not live:
            # per il report: un esempio al minuto di ciò che viene saltato (attacchi suoi, repliche, mappa...)
            if t - getattr(self, "_last_skip", -999) >= 60:
                self._last_skip = t
                self.dropped += 1
                self._sample("dropped", img, f"{hms(t)} saltato: non in diretta"
                             + (" (pulsante guerra si)" if war else ""))
            self._miss()
            return
        c = self.cur
        # pausa lunga: 2+ fotogrammi senza scritta, oppure un buco di tempo (fotogrammi non letti);
        # pausa corta (1 fotogramma, magari la scritta coperta da un effetto): conta solo se il confronto
        # è affidabile, cioè base intera in entrambe le immagini
        long_pause = self.gap >= 2 or bool(c and t - c["t1"] > 2.5 * self.step)
        short_pause = self.gap == 1
        self.gap = 0
        if not c:
            self.cur = self._new(t, f, img, box, war, live)
            return
        s = self._best(c, f)
        if ((long_pause and s < self.DIFFERENT)
                or (short_pause and s < self.DIFFERENT and c["rep_whole"] and self._whole(box, img))
                or (t - c["t0"] > self.MAX_ATTACK and s < self.SAME)):
            # dopo una pausa (mappa, telecronisti) con un'altra base, o attacco già troppo lungo: nuovo attacco
            for x in c["unsure"]:
                self._add(c, *x)
            c["unsure"] = []
            self.close()
            self.cur = self._new(t, f, img, box, war, live)
            return
        # stesso tratto continuo "in diretta", senza pause: è lo stesso attacco anche se la base sembra
        # diversa (zoom forti, truppe e incantesimi). Si divide solo dopo una pausa o se dura troppo (sopra).
        self._add(c, t, f, img, box, war, live)

    def _miss(self):
        """Fotogramma senza scritta o senza base: una pausa breve non chiude l'attacco."""
        self.gap += 1
        if self.gap >= 2 or not self.require_live:
            if self.cur:
                for x in self.cur["unsure"]:
                    self._add(self.cur, *x)
                self.cur["unsure"] = []
            self.close()

    def _feed_simple(self, t, img, f, box, war, live):
        """Modalità senza scritta "in diretta" (catena di fotogrammi simili)."""
        c = self.cur
        if c and t - c["t1"] <= self.step * 2.5 and same_base(c["last"], f):
            self._add(c, t, f, img, box, war, live)
            return
        self.close()
        self.cur = self._new(t, f, img, box, war, live)

    def close(self):
        """Fine di un tratto: se è la stessa base del tratto appena prima (telecamera, zoom, distruzione
        l'avevano spezzato), si unisce a quello; altrimenti il tratto precedente è un attacco finito."""
        c, self.cur = self.cur, None
        if not c:
            return
        for x in c.get("unsure", []):                    # i dubbi rimasti in coda appartengono a questo attacco
            self._add(c, *x)
        c["unsure"] = []
        p = self.pending
        lone = p and (p["n"] == 1 or c["n"] == 1) and c["t0"] - p["t1"] <= 2 * self.step
        if p and (lone or (c["t0"] - p["t1"] <= MERGE_GAP and (cb.score(p["rep"], c["rep"])[0] >= Segmenter.SAME
                                                               or cb.score(p["last"], c["rep"])[0] >= Segmenter.SAME))):
            p["t1"], p["last"] = c["t1"], c["last"]
            for k in ("n", "war", "live", "pieces"):
                p[k] += c[k]
            return
        self.flush()
        self.pending = c

    def _sample(self, kind, img, label):
        lst = self.debug[kind]
        if len(lst) < 24:
            lst.append((cv2.resize(img, (480, round(img.shape[0] * 480 / img.shape[1])), interpolation=cv2.INTER_AREA), label))

    def flush(self):
        c, self.pending = self.pending, None
        if not c:
            return
        label = (f"{hms(c['t0'])}-{hms(c['t1'])} guerra {c['war']}/{c['n']} diretta {c['live']}/{c['n']}"
                 + (f" ({c['pieces']} pezzi)" if c["pieces"] > 1 else ""))
        # guerra se il pulsante "Mappa di guerra" si vede in almeno un quarto dei fotogrammi,
        # in diretta se c'è la scritta "Replica in diretta" in almeno un quarto
        ok_war = c["war"] >= 1 and c["war"] >= 0.25 * c["n"]
        # in diretta: la scritta in almeno 3 fotogrammi (un attacco dura ~3 minuti = una dozzina di fotogrammi;
        # un fotogramma isolato "in diretta" in mezzo ad altro è un falso allarme)
        ok_live = c["live"] >= MIN_LIVE_FRAMES and c["live"] >= 0.25 * c["n"]
        if (self.only_war and not ok_war) or (self.require_live and not ok_live):
            self.dropped += 1
            self._sample("dropped", c["img"], label)
            return
        self._sample("kept", c["img"], label)
        thumb = None
        try:
            x0, y0, x1, y1 = c["box"]
            h, w = c["img"].shape[:2]
            mx, my = (x1 - x0) * 0.03, (y1 - y0) * 0.05
            crop = c["img"][int(max(0, y0 - my)):int(min(h, y1 + my)), int(max(0, x0 - mx)):int(min(w, x1 + mx))]
            if crop.shape[1] > 720:
                crop = cv2.resize(crop, (720, int(crop.shape[0] * 720 / crop.shape[1])), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            thumb = buf.tobytes() if ok else None
        except Exception:
            pass
        skey = self.ai.add_segment(self.vkey, c["t0"], c["t1"], c["n"], c["rep"], thumb, c["box"])
        self.ai.meta["segments"][skey].update(war=round(c["war"] / c["n"], 2), live=round(c["live"] / c["n"], 2))
        self.saved += 1


DEBUG_DIR = BASE_DIR / "attack_debug"


def write_debug(vkey, title, seg):
    """Fogli di controllo: i momenti tenuti e quelli scartati, con orario e quante volte si è visto il pulsante."""
    DEBUG_DIR.mkdir(exist_ok=True)
    for kind, lst in seg.debug.items():
        if not lst:
            continue
        tiles = []
        for img, label in lst:
            t = cv2.copyMakeBorder(img, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            cv2.putText(t, label, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(cv2.resize(t, (480, 304)))
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        head = np.zeros((44, sheet.shape[1], 3), np.uint8)
        name = {"kept": "TENUTI (guerre)", "dropped": "SCARTATI (non guerre)"}[kind]
        cv2.putText(head, f"{name} - {re.sub(r'[^ -~]', '', title)[:90]}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(DEBUG_DIR / f"{vkey}_{kind}.jpg"), np.vstack([head, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 80])


def index_video(ai: AttackIndex, vkey, v, info, step, deadline, workers=4, only_war=False, require_live=True):
    """Analizza un video dal punto in cui si era fermato. Ritorna True se l'ha finito."""
    dur = info["duration"]
    pos = float(v.get("pos", 0))
    seg = Segmenter(ai, vkey, step, only_war, require_live)
    times = list(np.arange(pos, max(dur - 1, 0), step))
    misses = read = 0
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(times), workers * 3):
            if time.time() > deadline:
                seg.close()
                seg.flush()
                v["pos"] = float(times[i])
                v["segments"] = v.get("segments", 0) + seg.saved
                v["dropped"] = v.get("dropped", 0) + seg.dropped
                ai.changed = True
                return False
            batch = times[i:i + workers * 3]
            frames = list(ex.map(lambda t: grab(info["src"], t, info["headers"]), batch))
            for t, img in zip(batch, frames):
                misses = misses + 1 if img is None else 0
                read += img is not None
                seg.feed(float(t), img)
            if misses >= 40:                              # l'indirizzo è scaduto o il video non si legge più
                seg.close()
                seg.flush()
                v["pos"] = float(batch[-1])
                v["segments"] = v.get("segments", 0) + seg.saved
                v["dropped"] = v.get("dropped", 0) + seg.dropped
                raise RuntimeError(f"troppi fotogrammi non letti: {grab.last_err}")
    seg.close()
    seg.flush()
    try:
        write_debug(vkey, info.get("title", ""), seg)
    except Exception as e:
        log(f"⚠️  report di controllo non scritto: {e}")
    if times and not read:
        raise RuntimeError(f"nessun fotogramma letto: {grab.last_err}")
    v["pos"] = dur
    v["segments"] = v.get("segments", 0) + seg.saved
    v["dropped"] = v.get("dropped", 0) + seg.dropped
    ai.changed = True
    return True


# ═════════════════════════════ Raccolta dei video ═════════════════════════════

# ── Quali video tenere ───────────────────────────────────────────────
# Il livello del municipio scritto nel titolo (o, se il titolo non lo dice, nella descrizione):
# "TH18", "TH 19", "Town Hall 18", "AYUNTAMIENTO 18", "HDV 18", "Rathaus 18", "ТХ18", "19本", "19홀"...
TH_LEVEL_RE = re.compile(
    r"(?<![A-Za-zÀ-ÿА-Яа-я])(?:th|town\s*hall|hdv|h[oô]tel\s*de\s*ville|ayuntamiento|rathaus|cv|centro\s*de\s*vila"
    r"|belediye\s*binas[ıi]|тх|ратуша|タウンホール|大本[营營])\s*[-:]?\s*(1\d|20)(?!\d)"
    r"|(?<!\d)(1\d|20)\s*(?:本|홀|레벨)", re.I)

# Parole che nel TITOLO indicano che non è una guerra (allenamenti per conto proprio, leghe...).
# Non contano se il titolo dice anche che c'è un avversario o una guerra (WAR_HINTS).
DEFAULT_NOT_WAR = [
    "practice", "práctica", "practica", "pratica", "entrenamiento", "allenamento", "training", "treino",
    "entraînement", "entrainement", "тренировка", "練習", "연습", "antrenman", "latihan",
    "friendly challenge", "desafío amistoso", "desafio amistoso", "sfida amichevole", "défi amical",
    "legend league", "legends league", "liga de leyendas", "lega leggende", "ranked", "trophy push",
]
WAR_HINTS = re.compile(r"\bvs\b|\bv\.?s\.?\b|🆚|versus|\bwar\b|\bwars\b|guerra|guerre|krieg|война|savaş|perang"
                       r"|scrim|скрим|試合|対戦|クラン戦|전쟁|스크림|部落战|部落戰", re.I)


def th_levels(text):
    return sorted({int(a or b) for a, b in TH_LEVEL_RE.findall(text or "")})


# Quanti giocatori per squadra, scritto nel titolo ("15v15", "10 vs 10", "1VS1"): le war esports sono 5 contro 5.
# Come in bot.py: conta solo lo stesso numero dai due lati ("3 vs 2" può essere un punteggio).
TEAM_SIZE_RE = re.compile(
    r"(?<![\d.:/])(\d{1,2})\s*(?:vs\.?|v|x|×|🆚|on|contro|contra|contre|gegen|lawan|対|대|对)\s*(\d{1,2})(?![\d.:/%])", re.I)


def not_wanted(v, th, not_war, team_size=5):
    """Motivo per non analizzare il video (None = va bene). v = voce dell'archivio con title e desc_th."""
    title = v.get("title") or ""
    low = title.lower()
    sizes = sorted({int(a) for a, b in TEAM_SIZE_RE.findall(title) if a == b and int(a) != team_size})
    if sizes:
        return f"war {sizes[0]}v{sizes[0]}, non {team_size}v{team_size}"
    for w in not_war:
        w = w.lower()
        if re.search(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", w):
            hit = w in low                                # cinese/giapponese/coreano: parole attaccate
        else:
            hit = re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", low)
        if hit and not WAR_HINTS.search(title):
            return f"non è una guerra: nel titolo c'è “{w}”"
    lv = th_levels(title) or v.get("desc_th") or []
    if lv and th not in lv:
        return f"è TH{max(lv)}, non TH{th}"
    return None


def clear_segments(ai, vkey):
    for skey in [s for s, sg in ai.meta["segments"].items() if sg["video"] == vkey]:
        (ai.root / "feats" / f"{skey}.npz").unlink(missing_ok=True)
        (ai.root / "thumbs" / f"{skey}.jpg").unlink(missing_ok=True)
        _unlink_army(ai.root, skey)
        del ai.meta["segments"][skey]


def apply_filters(ai, acfg):
    """Toglie dall'archivio i video che non vanno (TH sbagliato, non guerre, esclusi a mano) e
    rimette in coda quelli esclusi prima se le regole sono cambiate."""
    th = int(acfg.get("town_hall", 19))
    not_war = acfg.get("not_war_words", DEFAULT_NOT_WAR)
    manual = {video_key(x) for x in acfg.get("exclude_videos", []) if str(x).strip()}
    team_size = int(acfg.get("team_size", 5))
    n_out = 0
    for k, v in ai.meta["videos"].items():
        why = "escluso a mano in cerca_attacchi.toml" if k in manual else not_wanted(v, th, not_war, team_size)
        if why and v.pop("redo_pending", False):
            ai.changed = True
        if why and v.get("status") != "excluded":
            clear_segments(ai, k)
            v.update(status="excluded", why=why, segments=0, pos=0, dropped=0)
            ai.changed = True
            n_out += 1
            log(f"🚫 {v.get('title') or v['url']}: tolto dall'archivio ({why})")
        elif not why and v.get("status") == "excluded":
            v.update(status="todo", pos=0, tries=0)
            v.pop("why", None)
            ai.changed = True
            log(f"↩️  {v.get('title') or v['url']}: di nuovo in coda (le regole sono cambiate)")
    return n_out


def war_feed_videos(state_path: Path):
    """Video pubblicati dal bot delle guerre (state.json, nello stesso repository)."""
    st = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(st.get("seen"), dict):
        raise ValueError("Stato del feed non valido")
    out = []
    for vid, val in (st.get("seen") or {}).items():
        if isinstance(val, list) and val and val[0] == "posted":
            out.append((vid, val[1] if len(val) > 1 else ""))
    return [v for v, _ in sorted(out, key=lambda x: x[1], reverse=True)]


def backfill_starts(ai: AttackIndex, cookies, days, deadline, limit=30):
    """Ora d'inizio delle dirette già analizzate prima che il bot la salvasse (solo le informazioni del video,
    niente download): serve a riconoscere lo stesso attacco trasmesso da più canali."""
    import statistiche as st
    vids = ai.meta["videos"]
    todo = [k for k, v in vids.items() if not k.startswith("yt_") and v.get("status") == "done"
            and "start" not in v and st.video_recent(v, days)]
    n = 0
    for k in todo[:limit]:
        if time.time() > deadline:
            break
        try:
            vids[k]["start"] = stream_info(vids[k]["url"], cookies).get("start")
        except Blocked:
            raise
        except Exception:
            continue
        ai.changed = True
        n += 1
    if n:
        log(f"🕒 Ora d'inizio letta per {n} dirette già in archivio ({max(0, len(todo) - n)} restano)")


def collect(ai: AttackIndex, acfg, state_path: Path):
    """Aggiunge alla coda i video nuovi."""
    vids = ai.meta["videos"]
    added = 0
    sources = []
    if acfg.get("from_war_feed", True):
        sources += [(f"https://www.youtube.com/watch?v={v}", "war-feed") for v in war_feed_videos(state_path)]
    sources += [(u, "list") for u in acfg.get("extra_videos", [])]
    for url, src in sources:
        k = video_key(url)
        if k not in vids:
            vids[k] = {"url": url, "status": "todo", "from": src, "added": time.time(), "tries": 0}
            added += 1
            ai.changed = True
    return added


def redo_videos(ai: AttackIndex, spec):
    """Rianalizza da capo i video indicati ("all" = tutti; oppure link o ID separati da virgole/spazi)."""
    spec = (spec or "").strip()
    if not spec:
        return 0
    keys = list(ai.meta["videos"]) if spec.lower() == "all" else [video_key(x) for x in re.split(r"[,\s]+", spec) if x]
    n = 0
    for k in keys:
        v = ai.meta["videos"].get(k)
        if not v or v.get("status") == "excluded":
            continue
        # L'indice corrente resta leggibile fino alla disponibilità del nuovo file.
        v["redo_pending"] = True
        n += 1
    ai.changed = ai.changed or bool(n)
    log(f"🔁 Da rianalizzare da capo: {n} video")
    return n


def _youtube_metadata(ai, order, api_key, days, max_duration):
    """Una videos.list per giro. Non usa il player per dirette o orari mancanti."""
    if not api_key:
        return set()
    vids = ai.meta["videos"]
    missing = []
    if days:
        import statistiche as st
        missing = [k for k, v in vids.items() if v["status"] == "done" and "start" not in v
                   and st.video_recent(v, days)]
    keys = list(dict.fromkeys(k for k in order + missing if re.fullmatch(r"yt_[a-zA-Z0-9_-]{11}", k)))[:50]
    if not keys:
        return set()
    quota = Quota(ai.meta, 48, field="metadata_quota", per_run=1)
    if not quota.can("videos"):
        return set()
    ai.changed = True
    try:
        data = quota.call("videos", {
            "part": "snippet,contentDetails,liveStreamingDetails", "id": ",".join(k[3:] for k in keys),
            "fields": "items(id,snippet/liveBroadcastContent,contentDetails/duration,liveStreamingDetails/actualStartTime)"
        }, api_key)
    except YouTubeError as err:
        log(f"⚠️  Precontrollo facoltativo non disponibile ({err})")
        return set()
    deferred = set()
    for item in data["items"]:
        k = "yt_" + item.get("id", "")
        if k not in keys:
            continue
        v = vids[k]
        live = (item.get("snippet") or {}).get("liveBroadcastContent")
        if live in ("upcoming", "live"):
            deferred.add(k)
            if v.get("status") in ("todo", "retry"):
                v["status"] = "live"
            continue
        if live != "none":
            continue
        if "start" not in v:
            stamp = (item.get("liveStreamingDetails") or {}).get("actualStartTime")
            if not stamp:
                v["start"] = None
            else:
                try:
                    v["start"] = int(datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp())
                except ValueError:
                    pass
        duration = cb.iso_duration_seconds((item.get("contentDetails") or {}).get("duration"))
        if duration and duration > max_duration and v["status"] in ("todo", "live", "retry") and not v.get("redo_pending"):
            v.update(status="skipped", duration=duration)
            deferred.add(k)
    log(f"ℹ️  YouTube Data API: {len(data['items'])} metadati, {len(deferred)} video da non aprire ora")
    return deferred


def _report_waiting(vids, reason):
    pending = [k[3:] for k, v in vids.items() if re.fullmatch(r"yt_[a-zA-Z0-9_-]{11}", k)
               and (v["status"] in ("todo", "partial", "retry", "live") or v.get("redo_pending"))]
    log(f"📋 {reason}. Video YouTube in attesa: {len(pending)}")
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as file:
            print(f"### Archivio attacchi\n\n{reason}. Video YouTube in attesa: {len(pending)}.\n", file=file)
            for video_id in pending[:25]:
                print(f"- [{video_id}](https://www.youtube.com/watch?v={video_id})", file=file)


def run_index(acfg, ai: AttackIndex, state_path: Path, minutes):
    # La directory privata viene rimossa anche in caso di errore o uscita anticipata.
    with tempfile.TemporaryDirectory(prefix="war-feed-") as directory:
        cookies = None
        if os.environ.get("YT_COOKIES", "").strip():
            cookies = str(Path(directory) / "cookies.txt")
            Path(cookies).write_text(os.environ["YT_COOKIES"], encoding="utf-8")
        try:
            return _run_index(acfg, ai, state_path, minutes, cookies)
        except Blocked as exc:
            ai.save()
            Path("more_work.txt").unlink(missing_ok=True)
            reason = f"Accesso al player sospeso ({exc}). Coda conservata."
            log("⛔ " + reason)
            if os.environ.get("GITHUB_ACTIONS") == "true":
                print("::error::" + reason)
            return 3


def _run_index(acfg, ai, state_path, minutes, cookies):
    t_end = time.time() + minutes * 60
    n_new = collect(ai, acfg, state_path)
    redo_videos(ai, os.environ.get("REDO", ""))
    apply_filters(ai, acfg)
    th = int(acfg.get("town_hall", 19))
    not_war = acfg.get("not_war_words", DEFAULT_NOT_WAR)
    step = float(acfg.get("step_seconds", 15))
    max_min = float(acfg.get("max_video_minutes", 480))
    vids = ai.meta["videos"]
    # Recupera le vecchie letture del player finite per errore fra gli scarti.
    for v in vids.values():
        if v.get("status") == "error" and provider_unavailable(v.get("error", "")):
            v.update(status="retry", tries=0)
            v.pop("error", None)
            ai.changed = True
    order = sorted([k for k, v in vids.items() if v.get("redo_pending") or v["status"] in ("todo", "partial", "live", "retry")],
                   key=lambda k: (vids[k]["status"] != "partial", -vids[k].get("added", 0)))
    log(f"⚔️  Video delle guerre: {len(vids)} in archivio, {n_new} nuovi, {len(order)} da analizzare")
    # statistiche degli eserciti: anche i video già analizzati prima che ci fossero
    stats_on = acfg.get("_stats", {}).get("enabled", True)
    st = None
    if stats_on:
        try:
            import statistiche as st
            if not shutil.which("tesseract"):
                log("⚠️  Manca tesseract: le percentuali degli attacchi non si possono leggere")
        except Exception as e:
            log(f"⚠️  Statistiche degli eserciti non disponibili: {e}")
            st = None
    refreshed = refresh_left = 0
    stats_days = None
    if st:
        try:                                              # nuove carte di riferimento: si rileggono le barre salvate
            refreshed = st.refresh_cards(ai, deadline=time.time() + 12 * 60)
            refresh_left = st.refresh_pending(ai)
            if refresh_left:
                log(f"🔄 Restano {refresh_left} attacchi da rileggere con le carte nuove (giro dopo)")
        except Exception as e:
            log(f"⚠️  Carte non riconosciute di nuovo: {e}")
        stats_days = float(acfg.get("_stats", {}).get("days", 30)) + 7
        todo_stats = sorted([k for k, v in vids.items() if v["status"] == "done" and v.get("segments")
                             and not v.get("redo_pending") and v.get("stats") != st.STATS_VERSION and st.video_recent(v, stats_days)],
                            key=lambda k: -vids[k].get("added", 0))
        if todo_stats:
            log(f"📊 Eserciti da leggere nei video già analizzati: {len(todo_stats)}")
        order += todo_stats
    retry = ai.meta.get("youtube_retry", {})
    cooling = retry.get("until", 0) > time.time()
    # I metadati sono facoltativi. Una pausa del player non deve consumare altra quota.
    deferred = set() if cooling else _youtube_metadata(
        ai, order, os.environ.get("YOUTUBE_API_KEY", "").strip(), stats_days, max_min * 60)
    blocked = None
    provider = None
    last_request = 0.0
    done = started = 0
    for k in order:
        if time.time() > t_end - 6 * 60:
            break
        youtube = k.startswith("yt_")
        if k in deferred or (youtube and (cooling or blocked)) or (not youtube and provider):
            continue
        v = vids[k]
        stats_only = v["status"] == "done" and not v.get("redo_pending")
        if youtube and last_request:
            time.sleep(max(0, 6 - (time.monotonic() - last_request)))
        try:
            if youtube:
                last_request = time.monotonic()
            info = stream_info(v["url"], cookies if youtube else None)
        except Blocked as exc:
            if youtube:
                blocked = exc
            else:
                provider = exc
            continue
        except Exception as e:
            if stats_only or v.get("redo_pending"):
                log(f"⚠️  Metadati per le statistiche non disponibili per {k}. Attacchi conservati.")
                continue
            v["tries"] = v.get("tries", 0) + 1
            v["status"] = "error" if v["tries"] >= 3 else "retry"
            v["error"] = str(e)[:200]
            ai.changed = True
            log(f"⚠️  {v['url']}: non leggibile ({str(e)[:120]})")
            continue
        v.update(title=info["title"] or v.get("title", ""), channel=info["channel"], duration=info["duration"],
                 date=info["date"], desc_th=th_levels(info.get("description", "")),
                 start=info.get("start") or v.get("start"))
        why = not_wanted(v, th, not_war, int(acfg.get("team_size", 5)))
        if why:                                           # TH sbagliato o non è una guerra: niente download
            v.pop("redo_pending", None)
            clear_segments(ai, k)
            v.update(status="excluded", why=why, segments=0, pos=0, dropped=0)
            ai.changed = True
            log(f"🚫 {v['title'] or v['url']}: saltato ({why})")
            continue
        if info["live"]:
            v["status"] = "live"                          # diretta in corso: si analizza quando è finita
            ai.changed = True
            continue
        if info["duration"] <= 0 or info["duration"] > max_min * 60:
            v.pop("redo_pending", None)
            if not v.get("segments"):
                v["status"] = "skipped"
            ai.changed = True
            continue
        # tempo stimato: ~4 min di download + ~100 s di analisi per ogni ora di video (+ eserciti: ~10 s ad attacco).
        # Se non basta, lo lascio al prossimo giro invece di scaricarlo per niente
        # (il primo video del giro parte comunque, sennò un video lunghissimo non partirebbe mai)
        n_att = v.get("segments") or info["duration"] / 3600 * 8
        need = 240 + (0 if stats_only else info["duration"] / 3600 * 100) + (n_att * 16 if st else 0)
        if started and t_end - time.time() < need:
            log(f"⏭️  {info['title'][:60]}: non c'è abbastanza tempo in questo giro, lo faccio al prossimo")
            break
        started += 1
        t0 = time.time()
        workdir = tempfile.mkdtemp(prefix="vod_")
        try:
            if acfg.get("download", True) or not info["src"] or v.get("redo_pending"):
                info["src"], info["headers"] = download_video(info, cookies if youtube else None, workdir), {}
                log(f"⬇️  {info['title'][:60]}: scaricato in {time.time() - t0:.0f}s")
            if v.get("redo_pending") and v.get("segments") and grab(info["src"], 0) is None:
                raise RuntimeError("Il nuovo video non ha un primo fotogramma leggibile")
            if youtube and ai.meta.pop("youtube_retry", None):
                ai.changed = True
                retry = {}
            if v.pop("redo_pending", False):
                clear_segments(ai, k)
                v.pop("stats", None)
                v.update(status="todo", pos=0, segments=0, dropped=0, tries=0)
                ai.changed = True
            if stats_only:
                st.analyze_video(ai, k, v, info["src"], info["headers"], deadline=t_end - 30)
                shutil.rmtree(workdir, ignore_errors=True)
                ai.save()
                continue
            finished = index_video(ai, k, v, info, step, t_end - 30, only_war=acfg.get("only_war", False),
                                   require_live=acfg.get("require_live", True))
            if finished and st:
                try:                                      # eserciti e risultati, finché il video è sul disco
                    st.analyze_video(ai, k, v, info["src"], info["headers"], deadline=t_end - 30)
                except Exception as e:
                    log(f"⚠️  {info['title'][:60]}: eserciti non letti ({e})")
        except Blocked as exc:
            shutil.rmtree(workdir, ignore_errors=True)
            if youtube:
                blocked = exc
            else:
                provider = exc
            continue
        except Exception as e:
            shutil.rmtree(workdir, ignore_errors=True)
            if v.get("redo_pending"):
                log(f"⚠️  Nuovo file non disponibile per {k}. Indice precedente conservato.")
                continue
            if stats_only:                                # gli attacchi restano: si riprova solo la lettura degli eserciti
                v["stats_tries"] = v.get("stats_tries", 0) + 1
                if v["stats_tries"] >= 3 and st:
                    v["stats"] = st.STATS_VERSION
                ai.changed = True
                log(f"⚠️  {info['title'][:60]}: eserciti non letti ({e})")
                continue
            v["tries"] = v.get("tries", 0) + 1
            v["status"] = "error" if v["tries"] >= 3 else "partial"
            v["error"] = str(e)[:200]
            ai.changed = True
            ai.save()
            log(f"⚠️  {info['title'][:60]}: interrotto ({e})")
            continue
        shutil.rmtree(workdir, ignore_errors=True)
        v["status"] = "done" if finished else "partial"
        ai.save()
        done += finished
        log(f"🎬 {info['title'][:70]} ({hms(info['duration'])}): {v.get('segments', 0)} attacchi di guerra in diretta"
            + (f", {v['dropped']} momenti scartati (non guerra o non in diretta)" if v.get("dropped") else "")
            + ("" if finished else f", continuo da {hms(v['pos'])} al prossimo giro")
            + f" [{time.time() - t0:.0f}s]")
    if blocked:
        failures = min(int(retry.get("failures", 0)) + 1, 4)
        minutes = 45 * 2 ** (failures - 1)
        ai.meta["youtube_retry"] = {"failures": failures, "until": int(time.time()) + minutes * 60}
        ai.changed = True
        _report_waiting(vids, f"Player YouTube sospeso per {minutes} minuti")
        raise blocked
    if cooling:
        _report_waiting(vids, "Pausa del player YouTube ancora attiva")
    if provider:
        raise provider
    if st and time.time() < t_end - 60:
        backfill_starts(ai, None, stats_days, min(t_end - 30, time.time() + 180))
    # pulizia: i video più vecchi di keep_days escono dall'archivio
    keep = float(acfg.get("keep_days", 180)) * 86400
    for k in [k for k, v in vids.items() if not v.get("redo_pending") and v["status"] not in ("todo", "partial", "retry")
              and time.time() - v.get("added", time.time()) > keep]:
        ai.drop_video(k)
    ai.save()
    n_seg = len(ai.meta["segments"])
    n_done = sum(1 for v in vids.values() if v["status"] == "done")
    n_excl = sum(1 for v in vids.values() if v["status"] == "excluded")
    log(f"📚 Archivio attacchi: {n_done} video analizzati, {n_seg} basi viste (+{done} video finiti in questo giro)"
        + (f", {n_excl} video esclusi (non TH{th} o non guerre)" if n_excl else ""))
    # ancora lavoro da fare? Il workflow fa partire subito il giro dopo, senza aspettare l'orario
    # (GitHub a volte salta per ore i giri programmati). Solo se questo giro ha fatto qualcosa.
    left = sum(1 for v in vids.values() if v["status"] in ("todo", "partial", "retry") or v.get("redo_pending"))
    if st:
        left += sum(1 for v in vids.values() if v["status"] == "done" and v.get("segments")
                    and v.get("stats") != st.STATS_VERSION and st.video_recent(v, stats_days))
    more = Path("more_work.txt")
    if not cooling and ((left and done) or (refresh_left and refreshed)):
        more.write_text(f"{left + refresh_left}\n")
        log(f"⏩ Restano {left} video e {refresh_left} attacchi da rileggere: parte subito un altro giro")
    else:
        more.unlink(missing_ok=True)
    return 0


# ═════════════════════════════ Ricerca ═════════════════════════════

MIN_MATCH = 40                 # sotto questa percentuale la base trovata è quasi sempre un'altra


def find_attacks(ai: AttackIndex, qf, top=10, min_match=MIN_MATCH):
    """Tutti gli attacchi a questa base nei video delle guerre (non solo i migliori): video, minuti, risultato."""
    feats_all = ai.load_feats()
    keys = list(feats_all)
    if not keys:
        return [], 0
    scores = cb._score_all(qf, feats_all, keys)
    segs = ai.meta["segments"]
    by_video = {}
    for k in keys:
        s, how = scores[k]
        by_video.setdefault(segs[k]["video"], []).append((s, how, k))
    best = sorted(((max(x[0] for x in lst), v) for v, lst in by_video.items()), reverse=True)
    all_best = [s for s, _ in best]
    results = []
    for s, vkey in best[:top]:
        # percentuale: quanto spicca rispetto ai video che NON mostrano questa base
        bg = [x for x in all_best if x < 0.5 * s]
        pct = cb.match_percent(sorted([s] + bg, reverse=True), 0) if s > 0 else 0
        if pct < min_match:
            continue
        lst = sorted(by_video[vkey], key=lambda x: -x[0])
        # sempre almeno il momento migliore (anche quando la somiglianza è bassa, come nei "possibili")
        hits = sorted([x for x in lst if x[0] >= max(25, 0.5 * s)] or lst[:1], key=lambda x: segs[x[2]]["t0"])
        attacks = []
        for sc_, how, k in hits:                         # momenti vicini (stesso attacco spezzato) = uno solo
            t = segs[k]["t0"]
            if not attacks or t - attacks[-1]["t"] > 90:
                attacks.append({"t": t, "seg": k, "url": None})
        v = ai.meta["videos"].get(vkey, {})
        for a in attacks:
            a["url"] = jump_url(vkey, v, a["t"] - STEP_BACK)
            sg = segs[a["seg"]]
            a["stars"], a["pct"] = sg.get("stars"), sg.get("pct")     # risultato, se letto dal video
        results.append({"video": vkey, "title": v.get("title") or vkey, "channel": v.get("channel", ""),
                        "pct": pct, "score": s, "how": lst[0][1], "best_seg": lst[0][2], "attacks": attacks[:8],
                        "times": [(a["t"], a["url"]) for a in attacks[:8]]})
    return results, len(keys)


def result_text(a):
    """⭐⭐☆ 87% se il risultato dell'attacco è stato letto dal video, altrimenti niente."""
    st, pc = a.get("stars"), a.get("pct")
    if st is None and pc is None:
        return ""
    out = ("⭐" * st + "☆" * (3 - st)) if st is not None else ""
    return out + (f" {pc}%" if pc is not None else "")


def build_reply(ai: AttackIndex, results, n_seg, n_videos):
    """Testo con TUTTI gli attacchi e i loro link (cliccabili anche da telefono), pulsanti, anteprime."""
    foot = f"-# Archive: {n_videos} war videos, {n_seg} bases seen"
    if not results:
        return ("⚪ **I couldn't find this base in the war videos yet.**\n" + foot, [], [], [])
    n_att = sum(len(r["attacks"]) for r in results)
    p = results[0]["pct"]
    if p >= 50:
        head = (f"⚔️ **{n_att} attack{'s' if n_att != 1 else ''} on this base** in "
                f"{len(results)} video{'s' if len(results) != 1 else ''}")
    else:
        head = "🟠 **Possible matches**: compare the picture before trusting them"
    lines, buttons, n = [head], [], 0
    for i, r in enumerate(results, 1):
        kind = {"A": "", "M": " · mirrored"}.get(r["how"], " · rotated/mirrored")
        lines.append(f"**{i}. {r['title'][:70]}**" + (f" · {r['channel'][:30]}" if r["channel"] else "")
                     + f" · {r['pct']}% match{kind}")
        for a in r["attacks"]:
            n += 1
            res = result_text(a)
            lines.append(f"> ▶️ [Watch at {hms(a['t'])}](<{a['url']}>)" + (f" · {res}" if res else ""))
            if len(buttons) < 20 and a["url"]:
                buttons.append({"type": 2, "style": 5, "url": a["url"],
                                "label": (f"{n}. {hms(a['t'])}" + (f" {res}" if res else ""))[:80]})
    lines.append(foot)
    content = ""
    for ln in lines:                                     # Discord: massimo 2000 caratteri
        if len(content) + len(ln) + 1 > 1950:
            content += "\n…"
            break
        content += ("\n" if content else "") + ln
    embeds, files = [], []
    for i, r in enumerate(results[:4]):                 # anteprime delle basi (le prime 4)
        emb = {"title": f"{i + 1}. {r['title']}"[:250], "color": cb.COLORS[cb.level(r["pct"])]}
        if r["attacks"] and r["attacks"][0]["url"]:
            emb["url"] = r["attacks"][0]["url"]
        thumb = ai.root / "thumbs" / f"{r['best_seg']}.jpg"
        if thumb.exists():
            name = f"attack_{i + 1}.jpg"
            files.append((name, thumb.read_bytes()))
            emb["image"] = {"url": f"attachment://{name}"}
        embeds.append(emb)
    rows = [{"type": 1, "components": buttons[j:j + 5]} for j in range(0, len(buttons), 5)]
    return content, embeds, files, rows


def reply_with_buttons(app_id, token, content, embeds, files, rows):
    url = f"https://discord.com/api/v10/webhooks/{app_id}/{token}/messages/@original"
    payload = {"content": content, "embeds": embeds, "components": rows, "allowed_mentions": {"parse": []}}
    try:
        cb.discord_multipart("PATCH", url, payload, list(files))
    except cb.DiscordError:                              # se i pulsanti danno problemi, almeno il testo con i link
        payload.pop("components")
        cb.discord_multipart("PATCH", url, payload, list(files))


def run_interaction(ai: AttackIndex, acfg=None):
    app_id = os.environ.get("INTERACTION_APP_ID", "").strip()
    token = os.environ.get("INTERACTION_TOKEN", "").strip()
    try:
        urls = json.loads(os.environ.get("INTERACTION_IMAGES", "[]"))
    except json.JSONDecodeError:
        urls = []
    try:
        apply_filters(ai, acfg or {})                  # video TH sbagliati o non guerre: mai nei risultati
        n_videos = sum(1 for v in ai.meta["videos"].values() if v.get("segments") and v.get("status") != "excluded")
        if not ai.meta["segments"]:
            cb.interaction_reply(app_id, token, "⏳ The war-video archive is still being built. "
                                                "Please try again later.", [])
            return 0
        img = None
        for u in urls[:1]:
            try:
                img = cb.decode_image(cb.download(u))
            except Exception:
                img = None
        if img is None:
            cb.interaction_reply(app_id, token, "⚠️ I couldn't open that picture.", [])
            return 0
        t = time.time()
        res, n_seg = find_attacks(ai, cb.feats(img), min_match=int((acfg or {}).get("min_match", MIN_MATCH)))
        log("🔎 /findattacks: " + ", ".join(f"{r['pct']}% {r['video']}" for r in res) + f" in {time.time() - t:.0f}s")
        content, embeds, files, rows = build_reply(ai, res, n_seg, n_videos)
        reply_with_buttons(app_id, token, content, embeds, files, rows)
    except Exception as e:
        log(f"❌ Errore: {e}")
        try:
            cb.interaction_reply(app_id, token, "⚠️ Something went wrong while searching. Please try again in a minute.", [])
        except Exception:
            pass
        return 1
    return 0


# ═════════════════════════════ Avvio ═════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Trova i momenti dei video delle guerre in cui compare una base")
    ap.add_argument("--config", default=str(BASE_DIR / "cerca_attacchi.toml"))
    ap.add_argument("--archive", default=str(BASE_DIR / "attack_index"))
    ap.add_argument("--state", default=str(BASE_DIR / "state.json"), help="stato del bot delle guerre")
    ap.add_argument("--index", action="store_true", help="raccolta e analisi dei video (GitHub Actions, ogni ora)")
    ap.add_argument("--max-minutes", type=float, default=40)
    ap.add_argument("--interaction", action="store_true", help="risponde a /findattacks (avviato dal Worker)")
    ap.add_argument("--video", help="prova: analizza un solo video (link o file)")
    ap.add_argument("--image", help="prova: cerca uno screenshot nell'archivio e stampa i risultati")
    args = ap.parse_args()
    acfg, stats = load_war_settings(args.config)
    if not acfg["enabled"]:
        log("ℹ️  Archivio video e Find Attacks in pausa")
        if args.interaction:
            # Un comando già registrato può restare nel menu Discord durante la pausa.
            app_id = os.environ.get("INTERACTION_APP_ID", "").strip()
            token = os.environ.get("INTERACTION_TOKEN", "").strip()
            if not app_id or not token:
                return 2
            try:
                cb.interaction_reply(app_id, token, "Find Attacks is paused. Base search is available with /findbase.", [])
            except Exception:
                log("⚠️  Impossibile comunicare la pausa a Discord")
                return 1
        return 0
    acfg["_stats"] = stats
    ai = AttackIndex(Path(args.archive))
    if args.interaction:
        return run_interaction(ai, acfg)
    if args.video:
        k = video_key(args.video)
        v = ai.meta["videos"].setdefault(k, {"url": args.video, "status": "todo", "added": time.time(), "tries": 0})
        info = stream_info(args.video)
        v.update(title=info["title"], duration=info["duration"])
        finished = index_video(ai, k, v, info, float(acfg.get("step_seconds", 15)), time.time() + args.max_minutes * 60)
        v["status"] = "done" if finished else "partial"
        ai.save()
        log(f"🎬 {info['title']}: {v.get('segments', 0)} basi viste")
        return 0
    if args.image:
        res, n = find_attacks(ai, cb.feats(cv2.imread(args.image)))
        print(f"Basi viste nei video: {n}")
        for r in res:
            print(f"  {r['pct']:3d}%  {r['title']}  " + ", ".join(hms(a["t"]) + " " + result_text(a) for a in r["attacks"]))
        return 0
    if args.index:
        if not shutil.which("ffmpeg"):
            log("❌ Manca ffmpeg")
            return 2
        return run_index(acfg, ai, Path(args.state), args.max_minutes)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
