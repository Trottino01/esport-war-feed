#!/usr/bin/env python3
"""
Cerca Base — trova il link di una base di Clash of Clans partendo da uno screenshot.

Come funziona:
  1. Legge i canali "archivio" del server Discord (messaggi o post del forum con
     screenshot + link della base) e ne costruisce un indice.
  2. Quando qualcuno posta uno screenshot nel canale di ricerca, lo confronta con
     tutte le basi dell'archivio e risponde con le più simili e il loro link.

Il confronto guarda la DISPOSIZIONE degli edifici, quindi funziona anche se:
  • lo screenshot ha zoom, taglio, scenario o grafica di una live diversi;
  • la base è leggermente modificata (alcuni edifici spostati);
  • la base è ruotata di 90/180/270 gradi o specchiata.

Uso:
  python cerca_base.py                    aggiorna l'archivio e risponde alle richieste
  python cerca_base.py --image foto.png   prova locale sull'archivio già costruito

Richiede: Python 3.11+, opencv-python-headless, numpy.
"""
from __future__ import annotations

import argparse
import html
import json
import tempfile
import os
import re
import shutil
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from youtube_api import Quota, YouTubeError

BASE_DIR = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ═════════════════════════════ Confronto immagini ═════════════════════════════
LONG = 1200
RATIOS = (0.70, 0.75, 0.80)        # rapporto altezza/larghezza di un riquadro isometrico


def prep(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = LONG / max(g.shape)
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


FEATURE_VERSION = 2          # cambia quando cambia il modo di estrarre le feature: l'archivio si ricostruisce


def play_area(img):
    """Contorno dell'area di gioco (il rombo d'erba della base), oppure None se non si trova.
    Serve a ignorare scenario, webcam, punteggi, barra delle truppe e scritte."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grass = ((h >= 18) & (h <= 50) & (sat >= 50) & (val >= 70)).astype(np.uint8)
    k = max(3, min(img.shape[:2]) // 80)
    m = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k * 3, k * 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    c = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    hull = cv2.convexHull(cv2.findNonZero((lab == c).astype(np.uint8)))
    frac = cv2.contourArea(hull) / float(img.shape[0] * img.shape[1])
    if frac < 0.06 or frac > 0.95:                    # niente rombo riconoscibile: non filtrare
        return None
    return hull


def play_area_box(img):
    hull = play_area(img)
    if hull is None:
        return None
    x, y, w, h = cv2.boundingRect(hull)
    return [int(x), int(y), int(x + w), int(y + h)]


def feats(img, n=3000):
    if img.ndim == 3:
        sc = LONG / max(img.shape[:2])
        small = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask = None
        hull = play_area(small)
        if hull is not None:
            # solo DENTRO l'area di gioco, senza la fascia del bordo: il contorno del rombo e lo
            # scenario attorno sono uguali in tutte le basi e farebbero sembrare simili basi diverse
            mask = np.zeros(g.shape, np.uint8)
            cv2.fillConvexPoly(mask, hull, 255)
            r = max(8, LONG // 50)
            mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    else:
        g, mask = prep(img), None
    kp, d = cv2.SIFT_create(nfeatures=n).detectAndCompute(g, mask)
    if d is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8), np.zeros(0, np.float32)
    return (np.float32([k.pt for k in kp]), np.clip(d, 0, 255).astype(np.uint8),
            np.float32([k.size for k in kp]))


def _matches(q, b, k=3):
    (qp, qd, qs), (bp, bd, bs) = q, b
    if len(qd) < 10 or len(bd) < 10:
        return None
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(qd.astype(np.float32), bd.astype(np.float32), k=k)
    qi, bi, rk = [], [], []
    for row in m:
        for r, mm in enumerate(row):
            qi.append(mm.queryIdx); bi.append(mm.trainIdx); rk.append(r)
    qi = np.array(qi); bi = np.array(bi); rk = np.array(rk)
    return qp[qi], bp[bi], bi, qs[qi] / np.maximum(bs[bi], 1e-3), rk


def _scale(ratio):
    r = np.log(ratio[(ratio > 0.2) & (ratio < 5)])
    if len(r) < 30:
        return None
    hist, edges = np.histogram(r, bins=120, range=(np.log(0.2), np.log(5)))
    k = int(hist.argmax())
    sel = r[(r >= edges[max(0, k - 1)]) & (r <= edges[min(len(edges) - 1, k + 2)])]
    return float(np.exp(np.median(sel))) if len(sel) else None


def _count_cells(pts, cell=22.0):
    return len({(int(x // cell), int(y // cell)) for x, y in pts})


def _spread_ok(P, shrink=0.55, min_inner=0.12):
    """I punti allineati devono stare anche DENTRO la base, non solo attorno.
    Le scritte e i pulsanti del gioco (nomi dei giocatori, barra delle truppe, "Mappa di guerra",
    timer...) stanno sui bordi dello schermo e sono uguali in tutte le repliche: se combaciano
    solo quelli, è la stessa interfaccia, non la stessa base."""
    if P is None or len(P) < 12:
        return True
    P = np.asarray(P, np.float32)
    hull = cv2.convexHull(P).reshape(-1, 2)
    c = P.mean(0)
    inner = ((hull - c) * shrink + c).astype(np.float32)
    inside = sum(cv2.pointPolygonTest(inner, (float(x), float(y)), False) >= 0 for x, y in P)
    return inside / len(P) >= min_inner


# ───────── Metodo A ─────────
def _score_affine(Q, B, rk, s):
    sel = rk < 2
    if sel.sum() < 8:
        return 0
    M, inl = cv2.estimateAffine2D(B[sel], Q[sel], method=cv2.RANSAC,
                                  ransacReprojThreshold=6.0 * max(s, 0.5), maxIters=4000, confidence=0.995)
    if M is None:
        return 0
    lin = M[:, :2]
    sv = np.linalg.svd(lin, compute_uv=False)
    if sv[1] < 1e-6 or sv[0] / sv[1] > 1.6:           # deve essere quasi una similitudine
        return 0
    _score_affine.mirrored = bool(np.linalg.det(lin) < 0)
    keep = inl.ravel().astype(bool)
    if not _spread_ok(Q[sel][keep]):                  # combaciano solo scritte e pulsanti sui bordi
        return 0
    _score_affine.pts = B[sel][keep]
    return _count_cells(_score_affine.pts)


# ───────── Metodo B ─────────
def _instances(Q, B, bidx, s, vtol=4.0, rad=40.0):
    V = Q - s * B
    cells = {}
    for i, v in enumerate(V):
        cells.setdefault((int(v[0] // vtol), int(v[1] // vtol)), []).append(i)
    out = []
    done = set()
    for key in list(cells):
        if key in done:
            continue
        done.add(key)
        group = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                group += cells.get((key[0] + dx, key[1] + dy), [])
        if len(group) < 3:
            continue
        group = np.array(sorted(set(group)))
        pts = B[group]
        lab = -np.ones(len(group), int); c = 0
        for a in range(len(group)):
            if lab[a] >= 0:
                continue
            stack = [a]; lab[a] = c
            while stack:
                u = stack.pop()
                near = np.where((np.abs(pts[:, 0] - pts[u, 0]) < rad) & (np.abs(pts[:, 1] - pts[u, 1]) < rad) & (lab < 0))[0]
                lab[near] = c; stack.extend(near.tolist())
            c += 1
        for cc in range(c):
            mem = group[lab == cc]
            if len(set(bidx[mem].tolist())) < 3:
                continue
            bm = B[mem]
            w = max(float(np.ptp(bm[:, 0])), 8.0)
            low = mem[np.argmax(bm[:, 1])]
            out.append((B[low], Q[low], w, bm.mean(0)))
    # elimina doppioni (stessa coppia trovata da celle vicine)
    uniq = {}
    for bpt, qpt, w, cen in out:
        key = (round(bpt[0] / 3), round(bpt[1] / 3), round(qpt[0] / 3), round(qpt[1] / 3))
        uniq.setdefault(key, (bpt, qpt, w, cen))
    return list(uniq.values())


def _sym_mats(r):
    P = np.array([[1.0, -1.0], [r, r]]); Pi = np.linalg.inv(P)
    mats = []
    for mirror in (False, True):
        for rot in range(4):
            if not mirror and rot == 0:
                continue                     # identità: metodo A
            S = np.eye(2)
            if mirror:
                S = np.array([[0.0, 1.0], [1.0, 0.0]]) @ S
            for _ in range(rot):
                S = np.array([[0.0, 1.0], [-1.0, 0.0]]) @ S
            mats.append(P @ S @ Pi)
    return mats


def _score_symmetric(inst, s, max_hyp=400, rng=None, ratios=None):
    if len(inst) < 6:
        return 0
    cb = np.float32([i[0] for i in inst]); cq = np.float32([i[1] for i in inst])
    w = np.float32([i[2] for i in inst]); cen = np.float32([i[3] for i in inst])
    n = len(inst)
    hyp = np.arange(n) if n <= max_hyp else (rng or np.random.default_rng(0)).choice(n, max_hyp, replace=False)
    best = 0
    tol = 5.0
    for r in (ratios or RATIOS):
        for L in _sym_mats(r):
            A = np.eye(2) - L
            U, S, Vt = np.linalg.svd(A)
            # ipotesi di traslazione: ogni edificio con offset tipico d0 = (0, 0.25 w)
            d0 = np.stack([np.zeros(n), 0.25 * w], 1)
            T = cq[hyp] - s * (cb[hyp] @ L.T) - s * (d0[hyp] @ A.T)          # (h,2)
            # e = (cq - t)/s - L cb    per tutte le coppie ipotesi×istanze
            E = (cq[None, :, :] - T[:, None, :]) / s - (cb @ L.T)[None, :, :]  # (h,n,2)
            Eu = E @ U                                                        # componenti nei vettori singolari
            if S[1] > 0.3:
                D = (Eu / S) @ Vt                                             # d = A^-1 e
                ok = ((np.abs(D[..., 0]) <= 0.4 * w + tol) &
                      (D[..., 1] >= -0.15 * w - tol) & (D[..., 1] <= 0.6 * w + tol))
            else:                                                             # riflessione: A di rango 1
                tight = np.abs(Eu[..., 1]) <= 2.0 * tol
                base_d = (Eu[..., :1] / S[0]) * Vt[0]                          # (h,n,2)
                nv = Vt[1]
                # esiste lambda con base_d + lambda*nv dentro la scatola?
                lo = np.full(E.shape[:2], -1e9); hi = np.full(E.shape[:2], 1e9)
                bounds = [(-0.4 * w - tol, 0.4 * w + tol), (-0.15 * w - tol, 0.6 * w + tol)]
                for ax in (0, 1):
                    a_lo, a_hi = bounds[ax]
                    if abs(nv[ax]) < 1e-6:
                        inside = (base_d[..., ax] >= a_lo) & (base_d[..., ax] <= a_hi)
                        lo = np.where(inside, lo, 1e9)
                    else:
                        l1 = (a_lo - base_d[..., ax]) / nv[ax]; l2 = (a_hi - base_d[..., ax]) / nv[ax]
                        lo = np.maximum(lo, np.minimum(l1, l2)); hi = np.minimum(hi, np.maximum(l1, l2))
                ok = tight & (lo <= hi)
            counts = ok.sum(1)
            h = int(counts.argmax())
            if counts[h] <= best:
                continue
            c = _count_cells(cen[ok[h]])
            if c > best and _spread_ok(cen[ok[h]]):
                best = c
                _score_symmetric.pts = cen[ok[h]]
    return best


def score(q, b, fast=False):
    """Punteggio di somiglianza (edifici allineati) e metodo: "A" stesso orientamento, "B" ruotata/specchiata."""
    m = _matches(q, b)
    if m is None:
        return 0, "A"
    Q, B, bidx, ratio, rk = m
    s = _scale(ratio)
    if s is None:
        return 0, "A"
    if s > 1.8:                      # base molto piccola nell'immagine d'archivio: lavora alla scala dello screenshot
        B, s = B * s, 1.0
    _score_affine.mirrored = False
    a = _score_affine(Q, B, rk, s)
    ka = "M" if _score_affine.mirrored else "A"
    if a >= 60:                      # già evidente: inutile provare le rotazioni
        return a, ka
    bsc = _score_symmetric(_instances(Q, B, bidx, s), s, max_hyp=150 if fast else 400,
                           ratios=(0.75,) if fast else None)
    return (a, ka) if a >= bsc else (bsc, "B")


def match_region(q, b):
    """Zona (x0, y0, x1, y1) dell'immagine d'archivio che corrisponde allo screenshot,
    in coordinate normalizzate (lato lungo = LONG). None se non si riesce a stimarla."""
    m = _matches(q, b)
    if m is None:
        return None
    Q, B, bidx, ratio, rk = m
    s = _scale(ratio)
    if s is None:
        return None
    k = 1.0
    if s > 1.8:
        k, B, s = s, B * s, 1.0
    _score_affine.pts = None
    _score_symmetric.pts = None
    a = _score_affine(Q, B, rk, s)
    pts = _score_affine.pts
    if a < 60:
        bsc = _score_symmetric(_instances(Q, B, bidx, s), s)
        if bsc > a and _score_symmetric.pts is not None:
            pts = _score_symmetric.pts
    if pts is None or len(pts) < 4:
        return None
    pts = np.asarray(pts) / k
    x0, y0 = np.percentile(pts, 2, axis=0)
    x1, y1 = np.percentile(pts, 98, axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def _run(frac, center, rel=0.2):
    """Tratto continuo di valori alti (>= rel * massimo) che contiene 'center'."""
    if frac.max() <= 0:
        return None
    on = frac >= rel * frac.max()
    c = int(min(max(center, 0), len(frac) - 1))
    if not on[c]:
        idxs = np.where(on)[0]
        c = int(idxs[np.argmin(np.abs(idxs - c))])
    a = c
    while a > 0 and on[a - 1]:
        a -= 1
    b = c
    while b < len(on) - 1 and on[b + 1]:
        b += 1
    return a, b + 1


def _sharp_box(img, near):
    """Riquadro della zona nitida (la base) attorno a 'near': esclude bande nere e copie
    sfocate ai lati, tipiche delle miniature degli Shorts."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    cell = max(8, min(img.shape[:2]) // 60)
    E = cv2.resize(cv2.blur(lap * lap, (cell, cell)), (img.shape[1] // cell, img.shape[0] // cell),
                   interpolation=cv2.INTER_AREA)
    sharp = (E > max(10.0, 0.04 * float(np.percentile(E, 95)))).astype(np.float32)
    cols = _run(sharp.mean(0), near[0] / cell)
    if not cols:
        return None
    rows = _run(sharp[:, cols[0]:cols[1]].mean(1), near[1] / cell)
    if not rows:
        return None
    # quanto è "piatto" (nero o sfocato) tutto ciò che sta fuori dal riquadro?
    flat = E < max(4.0, 0.004 * float(np.percentile(E, 95)))
    out = np.ones_like(flat, bool)
    out[rows[0]:rows[1], cols[0]:cols[1]] = False
    flat_out = float(flat[out].mean()) if out.any() else 0.0
    return cols[0] * cell, rows[0] * cell, cols[1] * cell, rows[1] * cell, flat_out


def base_crop(img, region, out_w=1000, area=None):
    """Ritaglia la base dall'immagine d'archivio e la rende più grande e nitida."""
    h, w = img.shape[:2]
    if area:                                          # rombo dell'area di gioco già noto: ritaglio esatto
        x0, y0, x1, y1 = area
        mx, my = (x1 - x0) * 0.02, (y1 - y0) * 0.04   # poco margine (gli edifici in alto sporgono un po')
        X0, Y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
        X1, Y1 = int(min(w, x1 + mx)), int(min(h, y1 + my * 0.5))
        if X1 - X0 > 40 and Y1 - Y0 > 40:
            return _finish_crop(img[Y0:Y1, X0:X1], out_w)
    k = LONG / max(h, w)                              # le coordinate delle feature sono riscalate
    if region:
        x0, y0, x1, y1 = (v / k for v in region)
    else:
        x0, y0, x1, y1 = w * 0.25, h * 0.25, w * 0.75, h * 0.75
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sb = _sharp_box(img, (cx, cy))
    if sb and sb[4] >= 0.6:
        ex0, ey0, ex1, ey1 = sb[:4]                   # miniatura "a pannello" (bande nere / lati sfocati)
        mx, my = (ex1 - ex0) * 0.06, (ey1 - ey0) * 0.06  # piccolo margine: non tagliare le punte del rombo
        ex0, ey0, ex1, ey1 = ex0 - mx, ey0 - my, ex1 + mx, ey1 + my
    else:
        ex0, ey0, ex1, ey1 = 0, 0, w, h               # base a tutto schermo: meglio intera che tagliata
    X0, Y0 = int(max(0, ex0)), int(max(0, ey0))
    X1, Y1 = int(min(w, ex1)), int(min(h, ey1))
    crop = img[Y0:Y1, X0:X1] if (X1 - X0) > 20 and (Y1 - Y0) > 20 else img
    return _finish_crop(crop, out_w)


def _finish_crop(crop, out_w):
    ch, cw = crop.shape[:2]
    if cw < out_w:
        crop = cv2.resize(crop, (out_w, int(ch * out_w / cw)), interpolation=cv2.INTER_LANCZOS4)
        blur = cv2.GaussianBlur(crop, (0, 0), 1.2)
        crop = cv2.addWeighted(crop, 1.5, blur, -0.5, 0)   # leggera nitidezza
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes() if ok else None


# ═════════════════════════════ Discord ═════════════════════════════

DISCORD_API = "https://discord.com/api/v10"
UA = "DiscordBot (https://github.com, 1.0) CercaBase"
LINK_RE = re.compile(r"https?://link\.clashofclans\.com/[^\s<>()\[\]\"']*OpenLayout[^\s<>()\[\]\"']*", re.I)
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")
TEXT_TYPES = (0, 5)          # testo, annunci
THREAD_PARENT_TYPES = (15, 16)   # forum, media


class DiscordError(Exception):
    def __init__(self, code, body):
        super().__init__(f"Discord HTTP {code}: {body[:200]}")
        self.code = code


def dapi(method, path, token, body=None, query=None, retries=6):
    url = DISCORD_API + path + ("?" + urllib.parse.urlencode(query) if query else "")
    data = json.dumps(body).encode() if body is not None else None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": f"Bot {token}", "User-Agent": UA, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")
            if e.code == 429:
                try:
                    wait = float(json.loads(txt).get("retry_after", 2))
                except Exception:
                    wait = 2.0
                time.sleep(min(wait, 60) + 0.3)
                continue
            if e.code >= 500 and attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise DiscordError(e.code, txt) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise DiscordError(429, "troppi tentativi")


MAX_DOWNLOAD = 24 * 1024 * 1024


def _read_limited(response):
    body = response.read(MAX_DOWNLOAD + 1)
    if len(body) > MAX_DOWNLOAD:
        raise ValueError("File troppo grande")
    return body


def _https_only(url):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Indirizzo HTTPS non valido")


def _manual_photo(url):
    if not re.fullmatch(r"file:added_bases/[a-zA-Z0-9_-]+\.jpg", url):
        return None
    path = (BASE_DIR / url[5:]).resolve()
    if path.parent != BASE_DIR / "added_bases":
        return None
    return cv2.imread(str(path))


def download(url, retries=3):
    _https_only(url)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return _read_limited(r)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2)


def decode_image(data):
    if not data:
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < 200:
        return None
    return img


def message_images(m):
    out = []
    for a in m.get("attachments", []):
        ct = (a.get("content_type") or "").lower()
        if ct.startswith("image/") or a.get("filename", "").lower().endswith(IMG_EXT):
            out.append((f"{m['id']}_{a['id']}", a["url"]))
    for k, e in enumerate(m.get("embeds", [])):
        for key in ("image", "thumbnail"):
            u = (e.get(key) or {}).get("url")
            if u and e.get("type") in ("image", "rich", "article") and u.lower().split("?")[0].endswith(IMG_EXT):
                out.append((f"{m['id']}_e{k}", u))
                break
    return out


def clean_layout(link):
    """Ripara solo separatori HTML e caratteri invisibili finali, senza tagliare ID validi."""
    return re.sub(r"&(?:amp;)+(?=(?:id|action)=)", "&", link, flags=re.I).rstrip("\u2060\u200b\ufeff")


def message_links(m):
    text = m.get("content", "") + " " + " ".join(
        (e.get("url") or "") + " " + (e.get("description") or "") for e in m.get("embeds", []))
    seen, out = set(), []
    for l in LINK_RE.findall(text):
        l = clean_layout(l.rstrip(".,;:!*~|"))
        if l not in seen:
            seen.add(l); out.append(l)
    return out


def th_of(link):
    m = re.match(r"([TB]H)(\d+)[:_-]", layout_id(link) or "", re.I)
    return f"{m.group(1).upper()}{m.group(2)}" if m else None


def snowflake_time(sid):
    return ((int(sid) >> 22) + 1420070400000) / 1000.0


# ═════════════════════════════ Archivio ═════════════════════════════

class Index:
    def __init__(self, root: Path):
        self.root = root
        self.fdir = root / "feats"
        self.fdir.mkdir(parents=True, exist_ok=True)
        p = root / "meta.json"
        self.meta = json.loads(p.read_text()) if p.exists() else {"version": 1, "entries": {}, "channels": {}}
        if self.meta.get("version") != 1 or not isinstance(self.meta.get("entries"), dict):
            raise ValueError("Indice basi non compatibile, non verrà sovrascritto")
        self.changed = False
        for entry in self.meta["entries"].values():
            if entry.get("link"):
                fixed = clean_layout(entry["link"])
                if fixed != entry["link"]:
                    entry["link"] = fixed
                    self.changed = True
            if entry.get("links"):
                fixed_links = [clean_layout(l) for l in entry["links"]]
                if fixed_links != entry["links"]:
                    entry["links"] = fixed_links
                    self.changed = True
        self.partial = False                 # True se il giro si è fermato prima di aver visto tutte le immagini
        self._cache = None
        self.outdated = bool(self.meta["entries"]) and self.meta.get("fv") != FEATURE_VERSION
        if not self.meta["entries"]:
            self.meta["fv"] = FEATURE_VERSION

    def reset(self):
        """Svuota l'archivio (le basi verranno rianalizzate con il metodo nuovo)."""
        for f in self.fdir.glob("*.npz"):
            f.unlink()
        self.meta = {"version": 1, "entries": {}, "channels": {}, "fv": FEATURE_VERSION}
        self.outdated = False
        self.changed = True
        self._cache = None

    def save(self):
        tmp = self.root / "meta.json.tmp"
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False))
        tmp.replace(self.root / "meta.json")
        if self.changed:
            (self.root / "CHANGED").write_text("1")

    def add(self, key, img, link, jump, ts, img_url=None):
        if key in self.meta["entries"]:
            return False
        pts, desc, sizes = feats(img)
        if len(pts) < 50:
            return False
        np.savez_compressed(self.fdir / f"{key}.npz", p=pts, d=desc, s=sizes.astype(np.float16))
        self.meta["entries"][key] = {"link": link, "th": th_of(link), "jump": jump, "ts": ts}
        if img_url:
            self.meta["entries"][key]["img"] = img_url
        area = play_area_box(img)
        if area:
            self.meta["entries"][key]["area"] = area
        self.changed = True
        self._cache = None
        return True

    def load_all(self):
        if self._cache is None:
            self._cache = {}
            for key in self.meta["entries"]:
                f = self.fdir / f"{key}.npz"
                if f.exists():
                    with np.load(f, allow_pickle=False) as z:
                        self._cache[key] = (z["p"], z["d"], z["s"].astype(np.float32))
        return self._cache


def harvest(msgs, guild_id, channel_id, pending, single_link=None):
    """Da una lista di messaggi (in ordine) ricava le coppie immagine → link."""
    out = []
    for m in msgs:
        imgs, links = message_images(m), message_links(m)
        author = (m.get("author") or {}).get("id", "?")
        ts = snowflake_time(m["id"])
        jump = f"https://discord.com/channels/{guild_id}/{channel_id}/{m['id']}"
        if imgs and links:
            for k, (key, url) in enumerate(imgs):
                out.append((key, url, links[k] if len(links) == len(imgs) else links[0], jump))
        elif imgs:
            if single_link:
                out += [(key, url, single_link, jump) for key, url in imgs]
            else:
                pending[author] = {"ts": ts, "jump": jump, "imgs": imgs}
        elif links:
            p = pending.pop(author, None)
            if p and ts - p["ts"] <= 20 * 60:
                out += [(key, url, links[0], p["jump"]) for key, url in p["imgs"]]
    for a in [a for a, p in pending.items() if time.time() - p["ts"] > 3600]:
        del pending[a]
    return out


def fetch_after(token, channel_id, after=None, cap=20000):
    """Messaggi in ordine cronologico, dopo 'after' (o tutta la storia)."""
    msgs = []
    if after:
        cur = after
        while len(msgs) < cap:
            page = dapi("GET", f"/channels/{channel_id}/messages", token, query={"after": cur, "limit": 100})
            if not page:
                break
            page.sort(key=lambda m: int(m["id"]))
            msgs += page
            cur = page[-1]["id"]
            if len(page) < 100:
                break
    else:
        cur = None
        while len(msgs) < cap:
            q = {"limit": 100}
            if cur:
                q["before"] = cur
            page = dapi("GET", f"/channels/{channel_id}/messages", token, query=q)
            if not page:
                break
            msgs += page
            cur = min(page, key=lambda m: int(m["id"]))["id"]
            if len(page) < 100:
                break
        msgs.sort(key=lambda m: int(m["id"]))
    return msgs


def list_threads(token, guild_id, parent_id):
    threads = {}
    try:
        act = dapi("GET", f"/guilds/{guild_id}/threads/active", token) or {}
        for t in act.get("threads", []):
            if t.get("parent_id") == parent_id:
                threads[t["id"]] = t
    except DiscordError as e:
        log(f"⚠️  Thread attivi non leggibili: {e}")
    before = None
    for _ in range(200):
        q = {"limit": 100}
        if before:
            q["before"] = before
        page = dapi("GET", f"/channels/{parent_id}/threads/archived/public", token, query=q) or {}
        ts = page.get("threads", [])
        for t in ts:
            threads.setdefault(t["id"], t)
        if not page.get("has_more") or not ts:
            break
        before = ts[-1].get("thread_metadata", {}).get("archive_timestamp")
    return list(threads.values())


def update_index(idx: Index, token, archive_ids, deadline):
    added = 0
    for cid in archive_ids:
        cid = str(cid)
        try:
            ch = dapi("GET", f"/channels/{cid}", token)
        except DiscordError as e:
            log(f"⚠️  Canale archivio {cid} non leggibile ({e}). Il bot è nel server e vede il canale?")
            continue
        st = idx.meta["channels"].setdefault(cid, {"last_id": None, "threads": {}, "pending": {}})
        gid = ch.get("guild_id")
        name = ch.get("name", cid)
        containers = []
        if ch.get("type") in THREAD_PARENT_TYPES:
            for t in list_threads(token, gid, cid):
                last = t.get("last_message_id")
                done = st["threads"].get(t["id"])
                if done and last and int(last) <= int(done):
                    continue
                containers.append((t["id"], done, True))
        else:
            containers.append((cid, st["last_id"], False))
        for cont_id, after, is_thread in containers:
            if time.time() > deadline:
                log("⏱️  Tempo quasi finito: continuo l'archivio al prossimo giro")
                idx.partial = True
                return added
            try:
                msgs = fetch_after(token, cont_id, after)
            except DiscordError as e:
                log(f"⚠️  Messaggi di {cont_id} non leggibili ({e})")
                continue
            if not msgs:
                continue
            single = None
            if is_thread:
                all_links = {l for m in msgs for l in message_links(m)}
                single = next(iter(all_links)) if len(all_links) == 1 else None
            pending = st["pending"] if not is_thread else {}
            pairs = harvest(msgs, gid, cont_id, pending, single)
            for key, url, link, jump in pairs:
                if key in idx.meta["entries"]:
                    continue
                try:
                    img = decode_image(download(url))
                except Exception as e:
                    log(f"⚠️  Immagine non scaricabile ({e})")
                    continue
                if img is not None and idx.add(key, img, link, jump, snowflake_time(key.split("_")[0])):
                    added += 1
            last = msgs[-1]["id"]
            if is_thread:
                st["threads"][cont_id] = last
            else:
                st["last_id"] = last
            idx.changed = True
            idx.save()
        log(f"📚 #{name}: archivio aggiornato")
    return added



# ═════════════════════════════ Fonte YouTube ═════════════════════════════
# Molti creator mettono il link della base nella descrizione del video (o in un
# commento del canale stesso) e mostrano la base nella miniatura: il bot li usa
# per riempire l'archivio da solo.

def layout_id(link):
    q = urllib.parse.parse_qsl(urllib.parse.urlparse(clean_layout(link)).query, keep_blank_values=True)
    ids = [v for k, v in q if k.lower() == "id"]
    actions = [v.lower() for k, v in q if k.lower() == "action"]
    return ids[0] if len(ids) == 1 and actions == ["openlayout"] else None


class Catalog:
    """Elenco persistente dei video YouTube esaminati e dei creator di basi (non si rifà ogni settimana)."""
    VERSION = 2

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        p = root / "catalog.json"
        self.data = json.loads(p.read_text()) if p.exists() else {"items": {}, "seen": {}, "last_run": None}
        self.changed = False
        (root / "CHANGED").unlink(missing_ok=True)
        if (self.data.get("v", 1) not in (1, self.VERSION)
                or not all(isinstance(self.data.get(k), dict) for k in ("items", "seen"))):
            raise ValueError("Catalogo non compatibile, non verrà sovrascritto")
        self._migrate()

    def _migrate(self):
        d = self.data
        d.setdefault("creators", {})
        d.setdefault("recheck", [])
        d.setdefault("queries_done", [])
        d.setdefault("tg", {})
        d.setdefault("tg_items", {})
        d.setdefault("x_items", {})
        if d.get("v", 1) < 2:
            if d.get("last_run"):                           # ricerche della prima versione: già fatte
                d["queries_done"] = ["th19 base link", "th19 war base link", "town hall 19 base link",
                                     "th19 anti 3 star base", "th19 base"]
            for it in d["items"].values():                  # vecchio formato: un solo link per video
                if "link" in it and "links" not in it:
                    it["links"] = [[it.pop("link"), None]]
            # i video con più basi prima venivano saltati: ora vanno riesaminati
            d["recheck"] = sorted({v for v, st in d["seen"].items() if st == "multi"} | set(d["recheck"]))
            d["v"] = 2
            self.changed = True
        for section in ("items", "tg_items", "x_items", "m_items"):
            for record in d.get(section, {}).values():
                links = record.get("links", [])
                fixed = ([[clean_layout(l), t] for l, t in links] if section == "items"
                         else [clean_layout(l) for l in links])
                if links != fixed:
                    record["links"] = fixed
                    self.changed = True

    def save(self):
        (self.root / "catalog.json.tmp").write_text(json.dumps(self.data, ensure_ascii=False))
        (self.root / "catalog.json.tmp").replace(self.root / "catalog.json")
        if self.changed:
            (self.root / "CHANGED").write_text("1")


def best_thumb(thumbs):
    for k in ("maxres", "standard", "high", "medium", "default"):
        if (thumbs or {}).get(k, {}).get("url"):
            return thumbs[k]["url"]
    return None


TS_RE = re.compile(r"(?<![\d:])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?![\d:])")


def _secs(m):
    h, mi, s = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(s)


def links_with_times(text):
    """Link di basi nell'ordine in cui compaiono, con il minuto del video se scritto
    sulla stessa riga o nelle 2 righe precedenti (es. "1:20 Base 2 → link")."""
    out, seen = [], set()
    last_ts, last_line = None, -10
    for n, line in enumerate(text.splitlines()):
        tss = list(TS_RE.finditer(line))
        if tss:
            last_ts, last_line = _secs(tss[0]), n
        for l in LINK_RE.findall(line):
            l = clean_layout(l.rstrip(".,;:!*~|"))
            lid = layout_id(l)
            if not lid or lid in seen:
                continue
            seen.add(lid)
            out.append([l, last_ts if n - last_line <= 2 else None])
    return out


def _video_record(vid, sn, extra_links=()):
    text = sn.get("title", "") + "\n" + sn.get("description", "")
    links = links_with_times(text)
    have = {layout_id(l) for l, _ in links}
    for l in extra_links:                                   # link trovati nei commenti del creator
        l = clean_layout(l.rstrip(".,;:!*~|"))
        if layout_id(l) and layout_id(l) not in have:
            have.add(layout_id(l)); links.append([l, None])
    thumb = best_thumb(sn.get("thumbnails"))
    return {"links": links, "thumb": thumb, "title": sn.get("title", ""), "channel": sn.get("channelTitle", ""),
            "channel_id": sn.get("channelId") or sn.get("videoOwnerChannelId", ""), "ts": sn.get("publishedAt", "")}


TH19_TITLE_RE = re.compile(r"(?:\bth|\bcv|\bhdv|тх|town\s*hall|ayuntamiento|rathaus|h[oô]tel\s*de\s*ville)\s*-?\s*19(?!\d)"
                           r"|19\s*(?:本|홀|級|级)", re.I)


def _creator_comment_links(vid, channel_id, call):
    """Link di basi scritti dal creator nei commenti (spesso nel commento fissato). Costa 1 unità."""
    out = []
    cm = call("commentThreads", part="snippet", videoId=vid, maxResults=20,
              order="relevance", textFormat="plainText")
    for c in cm.get("items", []):
        top = ((c.get("snippet") or {}).get("topLevelComment") or {}).get("snippet") or {}
        if (top.get("authorChannelId") or {}).get("value") == channel_id:
            out += LINK_RE.findall(top.get("textDisplay", "") + " " + top.get("textOriginal", ""))
    return out


def _accept(cat, vid, rec, th_ok):
    """Salva il video se ha almeno un link del municipio giusto."""
    seen, items = cat.data["seen"], cat.data["items"]
    if not rec["links"]:
        seen[vid] = "none"
        return False
    if th_ok and not any(th_of(l) in th_ok for l, _ in rec["links"]):
        seen[vid] = "th"
        return False
    if not rec["thumb"]:
        seen[vid] = "skip"
        return False
    seen[vid] = "ok" if len(rec["links"]) == 1 else "multi_ok"
    items[vid] = rec
    return True


def youtube_collect(ycfg: dict, cat: Catalog, key: str, deadline=None):
    """Aggiorna il catalogo. Avanza i cursori solo dopo una risposta valida."""
    if not ycfg.get("enabled", True):
        return 0
    if not key:
        log("ℹ️  Raccolta da YouTube spenta: manca YOUTUBE_API_KEY_BASI (o YOUTUBE_API_KEY)")
        return 0
    now, d = time.time(), cat.data
    seen, items, creators = d["seen"], d["items"], d["creators"]
    th_ok = {t.upper() for t in ycfg.get("town_halls", ["TH19"])}
    check_cm = ycfg.get("check_creator_comments", True)
    quota = Quota(d, int(ycfg.get("daily_quota", 9500)), int(ycfg.get("max_searches_per_day", 90)),
                  field="quota_day", per_run=int(ycfg.get("max_quota_per_run", 8000)))
    qd = quota.q
    last = d.get("last_run") or 0
    interval = float(ycfg.get("every_hours", 24)) * 3600 - 300
    done = set(d["queries_done"])
    runs = d.setdefault("query_runs", {q: last for q in done})
    due = [q for q in dict.fromkeys(ycfg.get("queries", []))
           if q not in done or now - runs.get(q, 0) >= interval]
    # Se il limite interrompe un giro, le ricerche più arretrate hanno la precedenza.
    due.sort(key=lambda q: runs.get(q, 0))
    do_creators = now - (d.get("last_creators") or 0) >= float(ycfg.get("creators_every_hours", 3)) * 3600 - 300
    pending = dict.fromkeys(d.get("recheck", []))
    if not (pending or do_creators or (due and quota.can("search"))):
        return 0

    def available(endpoint):
        return quota.can(endpoint) and (deadline is None or time.time() < deadline)

    def call(endpoint, **params):
        cat.changed = True
        return quota.call(endpoint, params, key)

    def stamp(t):
        return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    added = 0
    first = stamp(now - float(ycfg.get("backfill_days", 365)) * 86400)
    for q in due:
        if not available("search") or not available("videos"):
            break
        fresh = q not in done
        pages = max(1, int(ycfg.get("backfill_pages" if fresh else "pages", 1)))
        ok = True
        for order in (["date", "relevance"] if fresh else ["date"]):
            params = dict(part="snippet", q=q, type="video", order=order, maxResults=50,
                          fields="nextPageToken,items(id/videoId)")
            if order == "date":
                params["publishedAfter"] = first if fresh else stamp((runs.get(q) or now) - 2 * 86400)
            for _ in range(pages):
                if not available("search"):
                    ok = False
                    break
                try:
                    data = call("search", **params)
                except YouTubeError as err:
                    log(f"⚠️  Ricerca '{q}' rimandata: {err}")
                    ok = False
                    break
                for it in data["items"]:
                    vid = (it.get("id") or {}).get("videoId")
                    if vid and vid not in seen:
                        pending[vid] = None
                if not data.get("nextPageToken"):
                    break
                params["pageToken"] = data["nextPageToken"]
            if not ok:
                break
        if ok:
            done.add(q)
            runs[q] = d["last_run"] = now
            do_creators = True
        else:
            break
    d["queries_done"] = sorted(done)

    def take(vid, sn, cid, *, from_search=False):
        nonlocal added
        extra = []
        text = sn.get("title", "") + " " + sn.get("description", "")
        if (check_cm and cid and not LINK_RE.search(text)
                and (from_search or TH19_TITLE_RE.search(sn.get("title", "")))):
            if not available("commentThreads"):
                pending[vid] = None
                return
            try:
                extra = _creator_comment_links(vid, cid, call)
            except YouTubeError as err:
                if err.reason not in ("commentsDisabled", "videoNotFound"):
                    pending[vid] = None
                    if err.daily or quota.stopped:
                        log(f"⚠️  Commenti rimandati: {err}")
                    return
        rec = _video_record(vid, sn, extra)
        if _accept(cat, vid, rec, th_ok):
            added += 1
            if cid:
                creator = creators.setdefault(cid, {"name": rec["channel"], "hits": 0})
                creator["hits"] = creator.get("hits", 0) + 1
                creator["name"] = creator.get("name") or rec["channel"] or cid
        pending.pop(vid, None)

    # Una pagina fallita rimane nella coda. Solo una risposta valida dimostra
    # che un ID assente non è pubblico. Nessuno "skip" per gli ID non richiesti.
    ids = list(pending)
    for i in range(0, len(ids), 50):
        if not available("videos"):
            break
        batch = ids[i:i + 50]
        try:
            data = call("videos", part="snippet", id=",".join(batch))
        except YouTubeError as err:
            log(f"⚠️  Dettagli video rimandati: {err}")
            break
        by_id = {v["id"]: v for v in data["items"]}
        for vid in batch:
            if vid not in by_id:
                seen.setdefault(vid, "skip")
                pending.pop(vid, None)
                continue
            sn = by_id[vid].get("snippet")
            if sn:
                take(vid, sn, sn.get("channelId"), from_search=True)

    min_hits = int(ycfg.get("creator_min_videos", 2))
    pages_left = int(ycfg.get("creator_pages_per_run", 120))
    checked = 0

    def playlist(cid, c, token=None):
        pid = c.get("uploads") or "UU" + cid[2:]
        params = dict(part="snippet", playlistId=pid, maxResults=50)
        if token:
            params["pageToken"] = token
        try:
            return call("playlistItems", **params)
        except YouTubeError as err:
            if err.code != 404 or not available("channels"):
                raise
            # Non tutti i canali hanno una playlist pubblica ricavabile dall'ID.
            channels = call("channels", part="contentDetails", id=cid)["items"]
            uploads = (channels[0].get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
                       if channels else None)
            if not uploads or uploads == pid or not available("playlistItems"):
                raise
            c["uploads"] = uploads
            c.pop("next", None)
            return call("playlistItems", part="snippet", playlistId=uploads, maxResults=50)

    def crawl(cid, c, probe=False):
        nonlocal pages_left, checked
        token = c.get("next")
        while available("playlistItems") and (probe or pages_left > 0):
            if not probe:
                pages_left -= 1
            try:
                data = playlist(cid, c, token)
            except YouTubeError as err:
                if err.code == 404:
                    c["retry_after"] = now + 86400
                elif err.reason == "invalidPageToken":
                    c.pop("next", None)
                log(f"⚠️  Archivio del canale {c.get('name') or cid} rimandato: {err}")
                return
            checked += 1
            c.pop("retry_after", None)
            c["checked"] = now
            if probe:
                c["probed"] = True
            fresh = False
            for it in data["items"]:
                sn = it.get("snippet") or {}
                vid = (sn.get("resourceId") or {}).get("videoId")
                if vid and vid not in seen and vid not in pending:
                    fresh = True
                    take(vid, sn, cid)
            token = data.get("nextPageToken")
            if not token or (c.get("done") and not fresh):
                c.update(done=True, next=None)
                return
            c["next"] = token
            if probe:
                return

    if do_creators:
        for cid, c in sorted(creators.items(), key=lambda pair: pair[1].get("checked", 0)):
            if not available("playlistItems") or pages_left <= 0:
                break
            if cid.startswith("UC") and c.get("hits", 0) >= min_hits and c.get("retry_after", 0) <= now:
                crawl(cid, c)
        if checked:
            d["last_creators"] = now

    if ycfg.get("discover_featured", True) and do_creators:
        for cid, c in list(creators.items()):
            if not available("channelSections"):
                break
            if c.get("hits", 0) < min_hits or not cid.startswith("UC") or c.get("fc"):
                continue
            try:
                data = call("channelSections", part="contentDetails", channelId=cid)
            except YouTubeError:
                continue
            c["fc"] = True
            for sec in data["items"]:
                for ch in ((sec.get("contentDetails") or {}).get("channels") or []):
                    if isinstance(ch, str) and ch.startswith("UC") and ch not in creators:
                        creators[ch] = {"name": None, "hits": 0, "cand": True, "via": cid}
        probes = int(ycfg.get("candidate_probes_per_run", 200))
        for cid, c in list(creators.items()):
            if probes <= 0 or not available("playlistItems"):
                break
            if c.get("cand") and not c.get("probed") and c.get("retry_after", 0) <= now:
                probes -= 1
                crawl(cid, c, probe=True)

    d["recheck"] = list(pending)
    need = [v for v, it in items.items() if len(it["links"]) > 1 and "dur" not in it]
    for i in range(0, len(need), 50):
        if not available("videos"):
            break
        try:
            data = call("videos", part="contentDetails", id=",".join(need[i:i + 50]))
        except YouTubeError as err:
            log(f"⚠️  Durate video rimandate: {err}")
            break
        for v in data["items"]:
            items[v["id"]]["dur"] = iso_duration_seconds((v.get("contentDetails") or {}).get("duration"))
    log(f"▶️  YouTube: {added} video con link aggiunti, {len(pending)} da riprovare, "
        f"{checked} pagine dei creator. Oggi {qd['searches']}/{quota.search_limit} ricerche, "
        f"{qd['used']}/{quota.limit} altre unità")
    return added


def iso_duration_seconds(s):
    m = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?", s or "")
    if not m:
        return None
    d, h, mi, se = (int(x) if x else 0 for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + se


def frame_urls(vid, n):
    """Fotogrammi automatici di YouTube (n = 1, 2, 3 → circa 25%, 50%, 75% del video)."""
    return [f"https://i.ytimg.com/vi/{vid}/{p}{n}.jpg" for p in ("maxres", "sd", "hq")]


def _pick_link(links, frac, dur):
    """Quale link corrisponde al fotogramma a 'frac' del video."""
    timed = [(t, l) for l, t in links if t is not None]
    if dur and len(timed) == len(links) and len({t for t, _ in timed}) == len(links):
        t_f = frac * dur
        best = None
        for t, l in sorted(timed):
            if t <= t_f + 3:
                best = l
        return (best or sorted(timed)[0][1]), int(t_f), best is None
    idx = min(len(links) - 1, int(frac * len(links)))  # niente minuti: si stima dall'ordine
    return links[idx][0], (int(frac * dur) if dur else None), True


def index_youtube(idx: Index, cat: Catalog, deadline, th_ok=("TH19",)):
    added = 0
    th_ok = {t.upper() for t in th_ok}
    failed = idx.meta.setdefault("failed", {})
    retry = idx.meta.setdefault("retry_images", {})
    for vid, it in cat.data["items"].items():
        links = it.get("links") or ([[it["link"], None]] if it.get("link") else [])
        if not links:
            continue
        ok_links = [l for l, _ in links if not th_ok or th_of(l) in th_ok]
        if not ok_links:
            continue
        watch = f"https://www.youtube.com/watch?v={vid}"
        jobs = []
        if len(links) == 1:
            jobs.append((f"yt_{vid}", it["thumb"], links[0][0], watch, None, False, False))
        else:
            jobs.append((f"yt_{vid}_t", it["thumb"], None, watch, ok_links, True, False))
            for n, frac in ((1, 0.25), (2, 0.5), (3, 0.75)):
                link, t, guess = _pick_link(links, frac, it.get("dur"))
                if link not in ok_links:
                    continue
                jump = watch + (f"&t={t}s" if t else "")
                jobs.append((f"yt_{vid}_f{n}", frame_urls(vid, n), link, jump, ok_links, guess, True))
        for key, url, link, jump, all_links, guess, need_area in jobs:
            existing = idx.meta["entries"].get(key)
            if existing is not None:
                # Ripristina la segnalazione di incertezza anche nei vecchi indici.
                if all_links and (guess or link is None) and not existing.get("guess"):
                    existing.update(links=all_links, guess=True)
                    if link is None:
                        existing["video_only"] = True
                    idx.changed = True
                continue
            if key in failed or retry.get(key, 0) > time.time():
                continue
            if time.time() > deadline:
                log("⏱️  Tempo quasi finito: continuo con le immagini al prossimo giro")
                idx.partial = True
                return added
            img, used, transient = None, None, False
            for u in (url if isinstance(url, list) else [url]):
                try:
                    img = decode_image(download(u, retries=1))
                except urllib.error.HTTPError as err:
                    transient |= err.code in (408, 429) or err.code >= 500
                except (OSError, TimeoutError):
                    transient = True
                except (ValueError, cv2.error):
                    img = None
                if img is not None:
                    used = u
                    break
            if img is None and transient:
                retry[key] = int(time.time()) + 1800
                idx.changed = True
                continue
            retry.pop(key, None)
            # un fotogramma senza area di gioco (intro, facecam...) non è una base
            if img is None or (need_area and play_area_box(img) is None) or not idx.add(
                    key, img, link or all_links[0], jump, time.time(), img_url=used):
                failed[key] = 1
                idx.changed = True
                continue
            e = idx.meta["entries"][key]
            if all_links:
                e["links"] = all_links
                e["guess"] = bool(guess)
                if link is None:
                    e["video_only"] = True                 # miniatura di un video con più basi
            added += 1
            if added % 25 == 0:
                idx.save()
    return added

# ═════════════════════════════ Telegram ═════════════════════════════
# I canali Telegram PUBBLICI hanno una versione web (t.me/s/<canale>) leggibile
# senza login: il bot legge tutti i post (foto + link della base) e li aggiunge
# all'archivio. Nessuna chiave necessaria.

TG_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
         "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
TG_POST_RE = re.compile(r'data-post="([A-Za-z0-9_]+)/(\d+)"')
TG_TAG_RE = re.compile(r"<(?:a|i|div)\s[^>]*>", re.I)
TG_BG_RE = re.compile(r"background-image:\s*url\(\s*['\"]?([^'\")]+)['\"]?\s*\)")
TG_HREF_RE = re.compile(r'href="([^"]+)"')
TG_TIME_RE = re.compile(r'<time[^>]*datetime="([^"]+)"')


def tg_get(url, retries=2):
    _https_only(url)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": TG_UA, "Accept-Language": "en"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return _read_limited(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 or attempt == retries - 1:
                raise
            time.sleep(3)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3)


def tg_channel_name(s):
    s = str(s).strip()
    m = re.search(r"(?:t\.me|telegram\.me)/(?:s/)?([A-Za-z0-9_]{4,})", s)
    if m:
        return m.group(1)
    s = s.lstrip("@")
    return s if re.fullmatch(r"[A-Za-z0-9_]{4,}", s) else None


def tg_parse(page):
    """Post di una pagina web di Telegram (t.me/s/... o un singolo post ?embed=1):
    numero del post, foto (in ordine), link delle basi, data."""
    if isinstance(page, bytes):
        page = page.decode("utf-8", "replace")
    posts = []
    starts = [m for m in TG_POST_RE.finditer(page)]
    for i, m in enumerate(starts):
        block = page[m.start(): starts[i + 1].start() if i + 1 < len(starts) else len(page)]
        head = page[page.rfind("<", 0, m.start()): m.start()]        # il tag del messaggio stesso
        if "service_message" in head:
            continue
        photos = []
        for tag in TG_TAG_RE.findall(block):
            video = "message_video_thumb" in tag
            if "message_photo_wrap" not in tag and not video:
                continue
            if "link_preview" in tag:
                continue
            bg = TG_BG_RE.search(tag)
            if not bg:
                continue
            href = TG_HREF_RE.search(tag)
            pid = re.search(r"/(\d+)(?:\?|$)", href.group(1)) if href else None
            photos.append([int(pid.group(1)) if pid else int(m.group(2)), html.unescape(bg.group(1)), video])
        text = html.unescape(block)
        links, have = [], set()
        for l in LINK_RE.findall(text):
            l = clean_layout(l.rstrip(".,;:!*~|"))
            lid = layout_id(l) or l
            if lid not in have:
                have.add(lid); links.append(l)
        t = TG_TIME_RE.search(block)
        try:
            ts = datetime.fromisoformat(t.group(1)).timestamp() if t else time.time()
        except ValueError:
            ts = time.time()
        posts.append({"chan": m.group(1), "id": int(m.group(2)), "photos": photos, "links": links, "ts": ts})
    return posts


def tg_post_photos(chan, post):
    """Indirizzi aggiornati delle foto di un post (quelli vecchi scadono dopo un po')."""
    try:
        for p in tg_parse(tg_get(f"https://t.me/{chan}/{post}?embed=1&mode=tme")):
            if p["id"] == int(post) and p["photos"]:
                return p["photos"]
    except Exception:
        pass
    return None


def telegram_collect(tcfg: dict, cat: Catalog, th_ok=("TH19",)):
    """Legge i canali Telegram pubblici: al primo avvio tutto lo storico, poi solo i post nuovi.
    Tiene solo i post con almeno un link dei municipi scelti (gli altri vengono ignorati)."""
    if not tcfg or not tcfg.get("enabled", True):
        return
    chans = [c for c in (tg_channel_name(x) for x in tcfg.get("channels", [])) if c]
    if not chans:
        return
    states, items = cat.data.setdefault("tg", {}), cat.data.setdefault("tg_items", {})
    every = float(tcfg.get("every_hours", 3)) * 3600
    max_pages = int(tcfg.get("max_pages_per_run", 150))
    t_end = time.time() + float(tcfg.get("max_minutes", 10)) * 60    # tempo massimo per tutti i canali
    th_ok = {t.upper() for t in th_ok}
    for chan in chans:
        cl = chan.lower()
        st = states.setdefault(cl, {"newest": 0, "oldest": None, "done": False, "last_run": None})
        if st["last_run"] and time.time() - st["last_run"] < every - 300 and st["done"]:
            continue
        got, pages, blocked, dry_stop = {}, 0, None, False
        dry_limit = int(tcfg.get("stop_after_pages_without_bases", 15))

        def walk(before, stop_at):
            """Pagine all'indietro da 'before'. Ritorna (id più basso visto, storico finito?)."""
            nonlocal pages, blocked, dry_stop
            low, dry = None, 0
            while pages < max_pages and time.time() < t_end:
                url = f"https://t.me/s/{chan}" + (f"?before={before}" if before else "")
                try:
                    posts = [p for p in tg_parse(tg_get(url)) if p["chan"].lower() == cl]
                except Exception as e:
                    blocked = str(e)
                    return low, False
                pages += 1
                if not posts:
                    return low, True
                for p in posts:
                    got[p["id"]] = p
                lo = min(p["id"] for p in posts)
                # storico: dopo tante pagine di fila senza basi del municipio giusto, i post più
                # vecchi sono di municipi precedenti (TH19 è recente): inutile andare oltre
                if not th_ok or any(th_of(l) in th_ok for p in posts for l in p["links"]):
                    dry = 0
                else:
                    dry += 1
                if stop_at == 0 and dry >= dry_limit:
                    dry_stop = True
                    return min(lo, low or lo), True
                if (before is not None and lo >= before) or lo <= 1:
                    return min(lo, low or lo), True
                low = lo if low is None else min(low, lo)
                if lo <= stop_at:
                    return low, False
                before = lo
                time.sleep(0.8)
            return low, False

        # 1) i post nuovi (fino a quelli già letti)
        low, end = walk(None, st["newest"])
        if st["newest"] == 0:                       # primo avvio: questo giro è anche lo storico
            st["oldest"], st["done"] = low, end
        elif end:
            st["done"] = True
        # 2) lo storico non ancora letto (se il primo avvio non è bastato)
        if not st["done"] and st["oldest"] and not blocked and pages < max_pages:
            low2, end2 = walk(st["oldest"], 0)
            if low2:
                st["oldest"] = min(st["oldest"], low2)
            st["done"] = end2
        if got:
            st["newest"] = max(st["newest"], max(got))
        if not blocked:
            st["last_run"] = time.time()
        # foto + link nello stesso post, oppure foto e subito dopo un post con il link
        n_new = n_link_only = n_other = 0
        pending = None
        for pid in sorted(got):
            p = got[pid]
            photos, links, src = p["photos"], p["links"], p
            if photos and not links:
                pending = p
                continue
            if links and not photos:
                last_photo = max([pending["id"]] + [ph[0] for ph in pending["photos"]]) if pending else 0
                if pending and p["id"] - last_photo <= 3 and abs(p["ts"] - pending["ts"]) < 3600:
                    photos, src = pending["photos"], pending
                else:
                    n_link_only += 1
            pending = None
            if not photos or not links:
                continue
            if th_ok and not any(th_of(l) in th_ok for l in links):
                n_other += 1                              # base di un altro municipio
                continue
            key = f"{cl}-{src['id']}"
            if key not in items:
                items[key] = {"bastion_same_post": src is p, "chan": chan, "post": src["id"], "photos": photos, "links": links, "ts": src["ts"]}
                n_new += 1
        if got or n_new:
            cat.changed = True
        log(f"✈️  Telegram {chan}: {len(got)} post letti in {pages} pagine, +{n_new} con foto e link"
            + (f", {n_other} di altri municipi ignorati" if n_other else "")
            + (f", {n_link_only} con il link ma senza foto" if n_link_only else "")
            + (" (storico finito: i post più vecchi sono di altri municipi)" if dry_stop
               else "" if st["done"] else " (storico non ancora finito: continuo al prossimo giro)")
            + (f" ⚠️ interrotto: {blocked}" if blocked else ""))


def _tg_refresh(cat, chan, post, done):
    """Rinnova in un colpo solo gli indirizzi delle foto di ~20 post (quelli vecchi scadono).
    Ritorna False se Telegram non risponde."""
    cl = chan.lower()
    if (cl, post) in done:
        return done[(cl, post)]
    try:
        posts = tg_parse(tg_get(f"https://t.me/s/{chan}?before={post + 1}"))
    except Exception as e:
        log(f"⚠️  Telegram non risponde ({e}): continuo con le sue immagini al prossimo giro")
        done[(cl, post)] = False
        return False
    items = cat.data.get("tg_items", {})
    for p in posts:
        done[(cl, p["id"])] = True
        it = items.get(f"{cl}-{p['id']}")
        if it and p["photos"] and len(p["photos"]) == len(it["photos"]) and p["photos"] != it["photos"]:
            it["photos"] = p["photos"]
            cat.changed = True
    done.setdefault((cl, post), True)
    time.sleep(0.5)
    return True


# ═════════════════════════════ X (Twitter) ═════════════════════════════
# X non lascia leggere i post gratis in automatico, ma un singolo post di cui si
# ha il link si legge con lo stesso servizio che X usa per mostrare i post
# incorporati nei siti (gratis). Chi posta il link di X nel canale di ricerca
# aggiunge all'archivio le basi di quel post.

X_STATUS_RE = re.compile(r"https?://(?:www\.|mobile\.)?(?:x|twitter|fxtwitter|vxtwitter|fixupx|fixvx)\.com/"
                         r"(?:[A-Za-z0-9_]+|i(?:/web)?)/status(?:es)?/(\d{5,25})", re.I)


class XError(Exception):
    pass


def x_get(url, retries=2):
    return tg_get(url, retries)


def _js_base36(value):
    """Come Number.prototype.toString(36) di JavaScript (V8) per numeri positivi."""
    import math
    chars = "0123456789abcdefghijklmnopqrstuvwxyz"
    integer = math.floor(value)
    fraction = value - integer
    delta = max(0.5 * (math.nextafter(value, math.inf) - value), math.nextafter(0.0, 1.0))
    frac = []
    if fraction >= delta:
        while True:
            fraction *= 36
            delta *= 36
            digit = int(fraction)
            frac.append(digit)
            fraction -= digit
            if fraction > 0.5 or (fraction == 0.5 and (digit & 1)):
                if fraction + delta > 1:
                    while True:                      # riporto sulle cifre già scritte
                        if not frac:
                            integer += 1
                            break
                        d = frac.pop()
                        if d + 1 < 36:
                            frac.append(d + 1)
                            break
                    break
            if fraction < delta:
                break
    ip, n = "", int(integer)
    while True:
        ip = chars[n % 36] + ip
        n //= 36
        if n == 0:
            break
    return ip + ("." + "".join(chars[d] for d in frac) if frac else "")


def x_token(tid):
    import math
    return re.sub(r"0+|\.", "", _js_base36(int(tid) / 1e15 * math.pi))


def _strings(o, skip=()):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for k, v in o.items():
            if k not in skip:
                yield from _strings(v, skip)
    elif isinstance(o, list):
        for v in o:
            yield from _strings(v, skip)


def _links_in(texts):
    out, have = [], set()
    for t in texts:
        for l in LINK_RE.findall(html.unescape(t)):
            l = clean_layout(l.rstrip(".,;:!*~|"))
            lid = layout_id(l) or l
            if lid not in have:
                have.add(lid); out.append(l)
    return out


def _large(u):
    if "pbs.twimg.com/media/" in u and "name=" not in u:
        return u + ("&" if "?" in u else "?") + "name=large"
    return u


def x_fetch(tid):
    """Foto, link delle basi, autore e data di un post di X."""
    errors = []
    try:
        raw = x_get("https://cdn.syndication.twimg.com/tweet-result?" + urllib.parse.urlencode(
            {"id": tid, "lang": "en", "token": x_token(tid)}))
        d = json.loads(raw or b"{}")
        if d.get("__typename") == "TweetTombstone" or not d.get("id_str"):
            raise XError("post not available (deleted, private or age-restricted)")
        photos = [m["media_url_https"] for m in d.get("mediaDetails", [])
                  if m.get("type") == "photo" and m.get("media_url_https")]
        if not photos:
            photos = [p["url"] for p in d.get("photos", []) if p.get("url")]
        try:
            ts = datetime.strptime(d.get("created_at", "")[:19], "%Y-%m-%dT%H:%M:%S").replace(
                tzinfo=timezone.utc).timestamp()
        except ValueError:
            ts = time.time()
        return {"id": str(tid), "author": (d.get("user") or {}).get("screen_name") or "i",
                "photos": [_large(u) for u in photos],
                "links": _links_in(_strings(d, skip=("quoted_tweet", "parent", "user"))), "ts": ts}
    except Exception as e:
        errors.append(str(e))
    try:                                             # riserva: il servizio pubblico FxTwitter
        d = json.loads(x_get(f"https://api.fxtwitter.com/status/{tid}"))
        t = d.get("tweet") or {}
        if not t:
            raise XError(d.get("message") or "post not found")
        photos = [p["url"] for p in (t.get("media") or {}).get("photos", []) if p.get("url")]
        return {"id": str(tid), "author": (t.get("author") or {}).get("screen_name") or "i",
                "photos": [_large(u) for u in photos],
                "links": _links_in(_strings(t, skip=("quote", "author"))),
                "ts": float(t.get("created_timestamp") or time.time())}
    except Exception as e:
        errors.append(str(e))
    if any("404" in e or "not found" in e.lower() or "not available" in e for e in errors):
        raise XError("not found: the post was deleted, is private or the link is wrong")
    raise XError("X isn't answering right now, try again in a few minutes")


def _cap(t):
    return t[:1].upper() + t[1:]


def x_check(tid, extra_links=(), th_ok=("TH19",)):
    """Legge un post di X e controlla che abbia foto e link TH19.
    Ritorna {"item": dati da salvare o None, "msg": avviso, "who": autore, "url": link del post}."""
    th_ok = {t.upper() for t in th_ok}
    try:
        post = x_fetch(tid)
    except Exception as e:
        return {"item": None, "msg": f"⚠️ Couldn't read that X post ({e})."}
    who = f"@{post['author']}'s post" if post["author"] != "i" else "the post"
    url = f"https://x.com/{post['author']}/status/{tid}"
    ref = f"[{_cap(who)}](<{url}>)"
    links = post["links"] or list(extra_links)
    if not post["photos"]:
        return {"item": None, "msg": f"⚠️ {ref} has no pictures, so there's nothing to match."}
    if not links:
        return {"item": None, "msg": f"⚠️ {ref} has {len(post['photos'])} picture(s) but no base link. "
                                     "If the link is in a reply, add it next to the X link."}
    if not any(th_of(l) in th_ok for l in links):
        ths = sorted({th_of(l) or "?" for l in links})
        return {"item": None, "msg": f"⚠️ {ref} has no TH19 base (found: {', '.join(ths)})."}
    item = {"bastion_same_post": bool(post["links"]), "chan": post["author"], "post": str(tid), "url": url, "ts": post["ts"], "links": links,
            "photos": [[n, u, False] for n, u in enumerate(post["photos"])]}
    return {"item": item, "msg": "", "who": who, "url": url}


def x_added_text(chk, n, report=()):
    it, who, url = chk["item"], chk["who"], chk["url"]
    why = {"download": "couldn't download it", "no_village": "it doesn't look like a village"}
    skipped = [f"picture {k + 1} ({'its link is ' + st[3:] if st.startswith('th:') else why.get(st, st)})"
               for k, st in sorted(report) if st != "ok"]
    if n == 0:
        return (f"⚠️ Couldn't use the pictures of [{who}](<{url}>)"
                + (": " + ", ".join(skipped) if skipped else "") + ".")
    note = (" Skipped: " + ", ".join(skipped) + ".") if skipped else ""
    if len(it["photos"]) > 1 and len(it["links"]) > 1:
        note = (" Pictures and links were matched in order." if len(it["photos"]) == len(it["links"])
                else " It shows several bases, so a match will list all its links.") + note
    return f"✅ Added **{n} TH19 base{'s' if n != 1 else ''}** from [{who}](<{url}>).{note}"


def x_add_from_message(m, idx: Index, cat: Catalog, th_ok=("TH19",)):
    """Messaggio con uno o più link di X: aggiunge le basi di quei post. Ritorna il testo di risposta."""
    ids = list(dict.fromkeys(X_STATUS_RE.findall(m.get("content", ""))))[:5]
    extra = _links_in([m.get("content", "")])          # link della base scritti nel messaggio
    items = cat.data.setdefault("x_items", {})
    lines, total = [], 0
    for tid in ids:
        if tid in items and any(k.startswith(f"x_{tid}-") for k in idx.meta["entries"]):
            lines.append(f"ℹ️ [That post](<{items[tid]['url']}>) is already in the archive.")
            continue
        chk = x_check(tid, extra if len(ids) == 1 else [], th_ok)
        if chk["item"] is None:
            lines.append(chk["msg"])
            continue
        items[tid] = chk["item"]
        cat.changed = True
        for k in [k for k in idx.meta.get("failed", {}) if k.startswith(f"x_{tid}-")]:
            del idx.meta["failed"][k]                   # nuovo tentativo (es. link aggiunto dopo)
        rep_ = []
        n = index_posts(idx, cat, "x", time.time() + 120, th_ok, only={tid}, report=rep_)
        total += n
        lines.append(x_added_text(chk, n, rep_))
    if total:
        lines.append(f"Archive: {len(idx.meta['entries'])} TH19 bases")
    return "\n".join(lines)[:1990] or "⚠️ I couldn't find an X post link in your message.", total


# ═════════════════════════════ /addbase ═════════════════════════════
# Le basi aggiunte con il comando /addbase (link di un post di X, oppure screenshot + link)
# vengono salvate NEL REPOSITORY (added_bases.json e cartella added_bases/): così sono
# subito cercabili e nessun giro del bot può perderle.

ADDED_FILE = BASE_DIR / "added_bases.json"
ADDED_DIR = BASE_DIR / "added_bases"


class MemCatalog:
    """Catalogo solo in memoria (per indicizzare al volo le basi aggiunte)."""
    def __init__(self, data):
        self.data, self.changed = data, False


def load_added():
    d = json.loads(ADDED_FILE.read_text(encoding="utf-8")) if ADDED_FILE.exists() else {}
    if not isinstance(d, dict) or any(not isinstance(d.get(k, {}), dict) for k in ("x", "manual")):
        raise ValueError("added_bases.json non valido, salvataggio annullato")
    d.setdefault("x", {})
    d.setdefault("manual", {})
    return d


def save_added(d):
    tmp = ADDED_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(ADDED_FILE)


def sync_added(cat):
    """Copia nel catalogo le basi aggiunte con /addbase."""
    d = load_added()
    for src, name in (("x", "x"), ("manual", "m")):
        items = cat.data.setdefault(f"{name}_items", {})
        for k, it in d[src].items():
            if k not in items:
                items[k] = it
                cat.changed = True
    return d


def index_added(idx: Index, deadline, th_ok=("TH19",)):
    """Rende cercabili subito le basi aggiunte con /addbase (anche se il giro normale non è ancora passato)."""
    mem = MemCatalog({})
    sync_added(mem)
    return (index_posts(idx, mem, "x", deadline, th_ok) + index_posts(idx, mem, "m", deadline, th_ok))


def run_add(ycfg):
    """Comando /addbase (avviato dal Worker): prepara l'aggiunta. La risposta parte con --add-reply,
    dopo che il workflow ha salvato i file nel repository."""
    th_ok = {t.upper() for t in ycfg.get("town_halls", ["TH19"])}
    post = os.environ.get("ADD_POST", "").strip()
    link_in = os.environ.get("ADD_LINK", "").strip()
    image = os.environ.get("ADD_IMAGE", "").strip()
    added = load_added()
    lines, ok_any = [], False
    tids = list(dict.fromkeys(X_STATUS_RE.findall(post)))[:5]
    given = _links_in([link_in, post])
    try:
        if tids:
            for tid in tids:
                if tid in added["x"]:
                    lines.append(f"ℹ️ [That post](<{added['x'][tid]['url']}>) is already in the archive.")
                    continue
                chk = x_check(tid, given if len(tids) == 1 else [], th_ok)
                if chk["item"] is None:
                    lines.append(chk["msg"])
                    continue
                tmp_idx = Index(Path(tempfile.mkdtemp()))          # prova: quante foto sono basi vere
                rep_ = []
                n = index_posts(tmp_idx, MemCatalog({"x_items": {tid: chk["item"]}}), "x",
                                time.time() + 180, th_ok, report=rep_)
                lines.append(x_added_text(chk, n, rep_))
                if n:
                    added["x"][tid] = chk["item"]
                    ok_any = True
        elif image:
            if not given:
                lines.append("⚠️ Add the base link too: `/addbase screenshot:… link:https://link.clashofclans.com/…`")
            elif th_of(given[0]) not in th_ok:
                lines.append(f"⚠️ That link is for {th_of(given[0]) or 'another Town Hall'}: "
                             "the archive only keeps TH19 bases.")
            elif any(layout_id(given[0]) in {layout_id(l) for l in it["links"]} for it in added["manual"].values()):
                lines.append("ℹ️ That base is already in the archive.")
            else:
                try:
                    img = decode_image(download(image))
                except Exception:
                    img = None
                if img is None:
                    lines.append("⚠️ I couldn't open that picture. Try a normal PNG or JPG screenshot.")
                else:
                    h, w = img.shape[:2]
                    if max(h, w) > 2000:                         # file più leggero, stessa qualità per il confronto
                        f = 2000 / max(h, w)
                        img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
                    mid = f"m{int(time.time() * 1000)}"
                    ADDED_DIR.mkdir(exist_ok=True)
                    cv2.imwrite(str(ADDED_DIR / f"{mid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    added["manual"][mid] = {"chan": "manual", "post": mid, "url": "", "ts": time.time(),
                                            "links": [given[0]], "photos": [[0, f"file:added_bases/{mid}.jpg", False]]}
                    lines.append("✅ Added **1 TH19 base** to the archive"
                                 + ("" if play_area_box(img) is not None
                                    else " (tip: a full screenshot of the village works best)") + ".")
                    ok_any = True
        else:
            lines.append("ℹ️ How to use `/addbase`:\n• `post:` the link of an X post with base pictures and links\n"
                         "• or `screenshot:` a picture of the base + `link:` its base link")
    except Exception as e:
        log(f"❌ Errore: {e}")
        lines.append("⚠️ Something went wrong. Please try again in a minute.")
    if ok_any:
        save_added(added)
        lines.append("You can find it with `/findbase` right away.")
    (BASE_DIR / "add_reply.json").write_text(json.dumps({"content": "\n".join(lines)[:1990], "ok": ok_any}))
    log("\n".join(lines))
    return 0


def run_add_reply():
    app_id = os.environ.get("INTERACTION_APP_ID", "").strip()
    token = os.environ.get("INTERACTION_TOKEN", "").strip()
    try:
        r = json.loads((BASE_DIR / "add_reply.json").read_text())
    except Exception:
        r = {"content": "⚠️ Something went wrong. Please try again in a minute.", "ok": False}
    if r.get("ok") and os.environ.get("SAVE_OK", "success") != "success":
        r["content"] = "⚠️ I couldn't save the base right now. Please try again in a minute."
    interaction_reply(app_id, token, r["content"], [])
    return 0


def index_telegram(idx: Index, cat: Catalog, deadline, th_ok=("TH19",)):
    return index_posts(idx, cat, "tg", deadline, th_ok)


def _bastion_capture(idx, source, it, e, img, used):
    """Optional public, same-post TH19 still. Never hold up normal indexing on errors."""
    try:
        if (source not in ("tg", "x") or not it.get("bastion_same_post")
                or len(it["photos"]) != 1 or len(it["links"]) != 1
                or it["photos"][0][2] or e.get("th") != "TH19"
                or it["links"][0] != e.get("link") or not used.startswith("https://")
                or e.get("guess") or e.get("video_only") or not e.get("area")):
            return
        import hashlib
        folder = idx.root / "bastion_frames"
        if folder.is_symlink():
            return
        folder.mkdir(exist_ok=True)
        x0, y0, x1, y1 = e["area"]
        if x1 - x0 < 640 or y1 - y0 < 420:
            return
        # Preserve the bot's own crop and avoid artificial upscaling.
        jpeg = base_crop(img, None, out_w=0, area=e["area"])
        if not jpeg or len(jpeg) > 1024 * 1024:
            return
        digest = hashlib.sha256(jpeg).hexdigest()
        target = folder / (digest + ".jpg")
        if not target.exists():
            if sum(p.stat().st_size for p in folder.glob("*.jpg")) + len(jpeg) > 36 * 1024 * 1024:
                return
            with target.open("xb") as f:
                f.write(jpeg)
        e["bastion_sha"] = digest
        e["bastion_time"] = int(time.time())
        idx.changed = True
    except Exception as exc:
        print("Bastion skipped one capture:", type(exc).__name__)


def index_posts(idx: Index, cat: Catalog, source, deadline, th_ok=("TH19",), only=None, report=None):
    """Aggiunge all'archivio le foto dei post (Telegram "tg" o X "x") salvati nel catalogo."""
    added = 0
    th_ok = {t.upper() for t in th_ok}
    failed = idx.meta.setdefault("failed", {})
    refreshed = {}
    get = tg_get if source == "tg" else x_get

    def fetch(url):
        try:
            if url.startswith("file:"):                  # immagine salvata nel repository (/addbase)
                img = _manual_photo(url)
                return (img if img is not None and min(img.shape[:2]) >= 200 else None), True
            return decode_image(get(url, retries=1)), True
        except Exception:
            return None, False                       # non scaricata (indirizzo scaduto o rete)

    for key, it in cat.data.get(f"{source}_items", {}).items():
        if only is not None and key not in only:
            continue
        links = it["links"]
        ok_links = [l for l in links if not th_ok or th_of(l) in th_ok]
        if not ok_links:
            continue
        jump = f"https://t.me/{it['chan']}/{it['post']}" if source == "tg" else it.get("url", "")
        for n in range(len(it["photos"])):
            photos = it["photos"]
            if len(links) == 1:
                link, all_links, guess, vonly = links[0], None, False, False
            elif len(photos) == len(links):           # album: foto e link nello stesso ordine
                link, all_links, guess, vonly = links[n], ok_links, True, False
            else:                                     # una foto, più link: non si sa quale sia
                link, all_links, guess, vonly = None, ok_links, False, True
            if link is not None and link not in ok_links:
                if report is not None:
                    report.append((n, "th:" + (th_of(link) or "?")))
                continue
            ekey = f"{source}_{key}-{n}"
            existing = idx.meta["entries"].get(ekey)
            if existing is not None:
                if all_links and (guess or vonly) and not (existing.get("guess") or existing.get("video_only")):
                    existing.update(links=all_links, guess=guess, video_only=vonly)
                    idx.changed = True
                continue
            if ekey in failed:
                continue
            if time.time() > deadline:
                log("⏱️  Tempo quasi finito: continuo con le immagini di Telegram al prossimo giro")
                idx.partial = True
                return added
            used = photos[n][1]
            img, got = fetch(used)
            if not got and source == "tg":
                if not _tg_refresh(cat, it["chan"], it["post"], refreshed):
                    idx.partial = True
                    return added                       # Telegram non risponde: niente scarti, si riprova dopo
                if it["photos"][n][1] != used:
                    used = it["photos"][n][1]
                    img, got = fetch(used)
            # una foto per link (o un link per tante basi): sono basi, qualunque sia lo scenario.
            # Solo le foto IN PIÙ rispetto ai link (statistiche, grafiche...) e i video devono
            # mostrare un villaggio riconoscibile.
            need_area = photos[n][2] or len(photos) > len(links)
            why = ("download" if img is None else
                   "no_village" if need_area and play_area_box(img) is None else None)
            if why or not idx.add(ekey, img, link or all_links[0], jump, it["ts"], img_url=used):
                failed[ekey] = 1
                idx.changed = True
                if report is not None:
                    report.append((n, why or "no_village"))
                continue
            if report is not None:
                report.append((n, "ok"))
            e = idx.meta["entries"][ekey]
            _bastion_capture(idx, source, it, e, img, used)
            if source == "tg":
                e["tg"] = [it["chan"], it["post"], n]
            if all_links:
                e["links"] = all_links
                e["guess"] = bool(guess)
                if vonly:
                    e["video_only"] = True
            added += 1
            if added % 25 == 0:
                idx.save()
    return added

# ═════════════════════ Ricostruzione settimanale ═════════════════════

def this_week():
    """Settimana corrente, scritta come nel nome della cache (cerca-base.yml)."""
    return datetime.now(timezone.utc).strftime("%G-%V")


def weekly_rebuild(idx: Index, build, deadline):
    """Una volta a settimana rifà l'archivio da zero, così le basi cancellate spariscono.
    La copia nuova cresce in base_index/next, anche in più giri: finché non è completa resta in uso
    quella vecchia, intera (per /findbase, per il canale di ricerca e per Bastion).
    Ritorna l'archivio da usare da qui in poi."""
    week, new_root = this_week(), idx.root / "next"
    if "week" not in idx.meta:
        idx.meta["week"] = week
        idx.changed = True
    if idx.meta["week"] == week:
        shutil.rmtree(new_root, ignore_errors=True)
        return idx
    if time.time() > deadline:
        return idx
    new = Index(new_root)
    if new.outdated:
        new.reset()
    new.meta.setdefault("week", week)
    new.meta["post_rules"] = 2
    build(new)
    new.save()
    idx.changed = idx.changed or new.changed              # salva anche la copia a metà
    n_old, n_new = len(idx.meta["entries"]), len(new.meta["entries"])
    if new.partial:
        log(f"♻️  Ricostruzione settimanale: {n_new} basi pronte, continuo al prossimo giro. "
            f"Intanto resta in uso l'archivio completo ({n_old} basi)")
        return idx
    if n_new < n_old * 0.9:                                # es. YouTube non dava le miniature: meglio non fidarsi
        log(f"⚠️  Ricostruzione settimanale scartata: solo {n_new} basi contro {n_old}. Tengo l'archivio che c'è")
        idx.meta["week"] = new.meta["week"]
        idx.changed = True
        shutil.rmtree(new_root, ignore_errors=True)
        return idx
    for name in ("feats", "bastion_frames"):
        shutil.rmtree(idx.root / name, ignore_errors=True)
        if (new_root / name).exists():
            (new_root / name).rename(idx.root / name)
    (new_root / "meta.json").replace(idx.root / "meta.json")
    shutil.rmtree(new_root, ignore_errors=True)
    log(f"♻️  Ricostruzione settimanale finita: {n_new} basi (prima {n_old})")
    new = Index(idx.root)
    new.changed = True
    return new


# ═════════════════════════════ Ricerca ═════════════════════════════

def source_of(key):
    """Video o post da cui viene un'immagine dell'archivio (più immagini possono venire dallo stesso)."""
    if key.startswith("yt_"):
        return "yt:" + key[3:14]                   # gli ID dei video YouTube sono lunghi 11 caratteri
    if key.startswith("tg_"):
        return "tg:" + key[3:].rsplit("-", 1)[0]
    if key.startswith("x_"):
        return "x:" + key[2:].rsplit("-", 1)[0]
    if key.startswith("m_"):
        return "m:" + key[2:].rsplit("-", 1)[0]
    return key


def entry_image(key, e):
    if e.get("img"):
        return e["img"]
    if key.startswith("yt_"):
        return f"https://i.ytimg.com/vi/{key[3:]}/hqdefault.jpg"
    return None


def match_percent(scores, k):
    """Quanto il risultato k spicca su tutte le altre basi dell'archivio (0-99%).

    Si confronta il punteggio con quello "di fondo" delle basi non correlate
    (mediana e dispersione) e con il risultato successivo: una base giusta
    stacca nettamente sia il resto dell'archivio sia la seconda classificata.
    """
    s = scores
    bg = s[3:] if len(s) >= 8 else s[1:]
    med = float(np.median(bg)) if len(bg) else 8.0
    mad = float(np.median(np.abs(np.asarray(bg) - med))) * 1.4826 if len(bg) else 1.5
    sd = max(mad, 1.0, 0.08 * med)
    z = (s[k] - med) / sd
    gap = (s[k] - (s[k + 1] if k + 1 < len(s) else med)) / sd
    e = 0.5 * z + 0.5 * gap
    pct = 100.0 / (1.0 + np.exp(-(e - 4.5) * 1.2))
    # tetto in base al numero di edifici allineati: pochi edifici = mai una percentuale alta
    cap = 100.0 / (1.0 + np.exp(-(s[k] - 22.0) / 5.0))
    return int(max(0, min(99, round(min(pct, cap)))))


_POOL_DATA = {}


def _score_worker(key):
    return key, score(_POOL_DATA["q"], _POOL_DATA["feats"][key], fast=_POOL_DATA.get("fast", False))


def _score_pass(qf, feats_all, keys, fast):
    workers = min(os.cpu_count() or 1, 8)
    if workers > 1 and len(keys) >= 24:
        import multiprocessing as mp
        try:
            _POOL_DATA.update(q=qf, feats=feats_all, fast=fast)
            with mp.get_context("fork").Pool(workers) as pool:
                return dict(pool.map(_score_worker, keys, chunksize=max(1, len(keys) // (workers * 4))))
        except Exception as e:
            log(f"⚠️  Confronto parallelo non riuscito ({e}), procedo in sequenza")
        finally:
            _POOL_DATA.clear()
    return {k: score(qf, feats_all[k], fast=fast) for k in keys}


FULL_CHECK = 80          # quante basi ricontrollare con il confronto completo


def _score_all(qf, feats_all, keys):
    """Confronta lo screenshot con tutte le basi: prima un passaggio veloce su tutto l'archivio,
    poi il confronto completo (tutte le rotazioni) sulle più promettenti."""
    if len(keys) <= FULL_CHECK * 2:
        return _score_pass(qf, feats_all, keys, fast=False)
    first = _score_pass(qf, feats_all, keys, fast=True)
    top = sorted(keys, key=lambda k: -first[k][0])[:FULL_CHECK]
    first.update(_score_pass(qf, feats_all, top, fast=False))
    return first


def search(idx: Index, qf, th=None, top=3):
    feats_all = idx.load_all()
    best_by_link = {}
    keys = [k for k in feats_all
            if not (th and idx.meta["entries"][k].get("th") and idx.meta["entries"][k]["th"] != th)]
    all_scores = _score_all(qf, feats_all, keys)
    for key in keys:
        e = idx.meta["entries"][key]
        sc, how = all_scores[key]
        # stessa base = stesso ID nel link (anche se cambia la lingua: /it?, /en?...)
        group = ("src:" + source_of(key)) if e.get("video_only") else (layout_id(e["link"]) or e["link"])
        cur = best_by_link.get(group)
        if cur is None or sc > cur[0]:
            best_by_link[group] = (sc, how, e, key)
    ranked = sorted(best_by_link.values(), key=lambda x: -x[0])

    results = []
    for k, (sc, how, e, key) in enumerate(ranked[:top]):
        # le altre immagini dello STESSO video (miniatura, altri fotogrammi) non sono concorrenti
        same = source_of(key)
        scores = [r[0] for i, r in enumerate(ranked) if i == k or source_of(r[3]) != same]
        kk = scores.index(sc) if sc in scores else 0
        results.append({"score": sc, "pct": match_percent(scores, kk), "how": how,
                        "link": e["link"], "th": e.get("th"), "jump": e["jump"], "img": entry_image(key, e),
                        "key": key, "img_exact": bool(e.get("img")), "area": e.get("area"),
                        "links": e.get("links"), "guess": e.get("guess", False), "video_only": e.get("video_only", False),
                        "tg": e.get("tg")})
    if results:                       # immagine pulita della base trovata (solo per la prima)
        results[0]["crop"] = card_image(qf, feats_all.get(results[0]["key"]), results[0])
    return results, len(feats_all)


def confidence(results, cfg):
    if not results:
        return "none"
    p = results[0]["pct"]
    if p >= 80:
        return "high"
    if p >= 50:
        return "mid"
    if p >= 25:
        return "low"
    return "none"


COLORS = {"high": 0x2ECC71, "mid": 0xF1C40F, "low": 0xE67E22, "none": 0x95A5A6}


def level(p):
    return "high" if p >= 80 else "mid" if p >= 50 else "low" if p >= 25 else "none"


def card_image(qf, bf, r):
    """Scarica l'immagine d'archivio della base trovata e ne ritaglia solo la base, ingrandita."""
    if not r.get("img") or bf is None:
        return None
    try:
        if r["img"].startswith("file:"):
            img = _manual_photo(r["img"])
        else:
            img = decode_image(download(r["img"]))
    except Exception:
        img = None
    if img is None and r.get("tg"):                  # indirizzo Telegram scaduto: ne chiedo uno nuovo
        fresh = tg_post_photos(r["tg"][0], r["tg"][1])
        if fresh and len(fresh) > r["tg"][2]:
            r["img"] = fresh[r["tg"][2]][1]
            try:
                img = decode_image(tg_get(r["img"], retries=1))
            except Exception:
                img = None
    if img is None:
        return None
    try:
        if r.get("img_exact") and r.get("area"):
            return base_crop(img, None, area=r["area"])
        region = match_region(qf, bf) if r.get("img_exact") else None
        return base_crop(img, region)
    except Exception as e:
        log(f"⚠️  Ritaglio non riuscito ({e})")
        return None


def build_reply(per_image, n_archive, cfg):
    """Testo in alto + UNA scheda con la base trovata: immagine pulita, percentuale, link cliccabile.
    Restituisce (testo, schede, file da allegare)."""
    heads, embeds, files = [], [], []
    alt = bool(cfg.get("show_alternatives", False))
    for k, (results, conf) in enumerate(per_image):
        pre = f"**Image {k + 1}:** " if len(per_image) > 1 else ""
        best = f" ({results[0]['pct']}%)" if results else ""
        heads.append(pre + {"high": "🟢 **Match found**" + best,
                            "mid": "🟡 **Likely match**" + best,
                            "low": "🟠 **Possible match**" + best + ": compare the picture before using it",
                            "none": "⚪ **No similar base** in the archive"}[conf])
        if not results or (conf == "none" and not cfg.get("show_nearest_when_none", True)):
            continue
        r = results[0]
        kind = {"A": "same orientation", "M": "mirrored"}.get(r["how"], "rotated/mirrored")
        yt = "youtube.com" in r["jump"]
        what = "video" if yt else "post"
        src = ("▶️ Source video" if yt else "✈️ Telegram post" if "t.me/" in r["jump"]
               else "𝕏 X post" if re.search(r"//(?:x|twitter)\.com/", r["jump"]) else "💬 Original post")
        desc = (f"**[📋 Copy base in game]({r['link']})**\n"
                + (f"[{src}]({r['jump']}) · {kind}" if r["jump"] else f"➕ Added with /addbase · {kind}"))
        many = [l for l in (r.get("links") or []) if l]
        if (r.get("video_only") or r.get("guess")) and len(many) == 1:
            desc = (f"⚠️ This {what} has several layouts. The TH19 link is a candidate only.\n"
                    + f"[Compare the source]({r['jump']}) · [TH19 candidate]({many[0]})")
        elif r.get("video_only") and len(many) > 1:
            # miniatura di un video con più basi: non si sa quale sia, mostra tutti i link
            desc = (f"This {what} shows **{len(many)} bases** and the picture matches one of them:\n"
                    + " · ".join(f"[Base {i}]({l})" for i, l in enumerate(many[:12], 1))
                    + f"\n[{src}]({r['jump']}) · {kind}")
        elif len(many) > 1:
            others = [l for l in many if l != r["link"]][:10]
            note = f" (guessed from the order of the {what})" if r.get("guess") else ""
            desc += (f"\nThis {what} has {len(many)} bases{note}. Not this one? "
                     + " · ".join(f"[{i}]({l})" for i, l in enumerate(others, 2)))
        if alt and len(results) > 1:
            desc += "\n\nOther candidates: " + " · ".join(
                f"[{x['pct']}%]({x['link']})" for x in results[1:])
        title = f"{r['pct']}% match" + (f" · {r['th']}" if r.get("th") else "")
        title += " · pick the base below" if (r.get("video_only") and len(many) > 1) else " · tap to copy"
        if (r.get("video_only") or r.get("guess")) and len(many) == 1:
            title = f"{r['pct']}% match · verify the source"
        emb = {"title": title, "url": r["jump"] if (r.get("video_only") or r.get("guess")) else r["link"],
               "description": desc[:4000], "color": COLORS[level(r["pct"])]}
        if r.get("crop"):
            name = f"base_{k + 1}.jpg"
            files.append((name, r["crop"]))
            emb["image"] = {"url": f"attachment://{name}"}
        elif (r.get("img") or "").startswith("http"):
            emb["image"] = {"url": r["img"]}
        embeds.append(emb)
    if embeds:
        embeds[-1]["footer"] = {"text": f"Archive: {n_archive} TH19 bases"}
    return "\n".join(heads)[:1990], embeds, files


def discord_multipart(method, url, payload, files, headers=None, retries=4):
    """Invia un messaggio con allegati (immagini) a Discord."""
    boundary = "----BaseFinder" + os.urandom(8).hex()
    if files:
        payload = dict(payload)
        payload["attachments"] = [{"id": i, "filename": n} for i, (n, _) in enumerate(files)]
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="payload_json"\r\n'
             f'Content-Type: application/json\r\n\r\n'.encode() + json.dumps(payload).encode() + b"\r\n"]
    for i, (name, data) in enumerate(files):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="files[{i}]"; filename="{name}"\r\n'
                     f'Content-Type: image/jpeg\r\n\r\n'.encode() + data + b"\r\n")
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    h = {"Content-Type": f"multipart/form-data; boundary={boundary}", "User-Agent": UA}
    h.update(headers or {})
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")
            if e.code == 429:
                time.sleep(2)
                continue
            if e.code >= 500 and attempt < retries - 1:
                time.sleep(2)
                continue
            raise DiscordError(e.code, txt) from None


def answer_queries(idx: Index, token, search_ids, cfg, deadline, cat=None, th_ok=("TH19",)):
    me = dapi("GET", "/users/@me", token)
    done_emoji = "✅"
    answered = 0
    for cid in search_ids:
        cid = str(cid)
        try:
            msgs = dapi("GET", f"/channels/{cid}/messages", token, query={"limit": 50}) or []
        except DiscordError as e:
            log(f"⚠️  Canale di ricerca {cid} non leggibile ({e})")
            continue
        for m in sorted(msgs, key=lambda m: int(m["id"])):
            if time.time() > deadline:
                return answered
            author = m.get("author") or {}
            if author.get("id") == me["id"] or author.get("bot"):
                continue
            if time.time() - snowflake_time(m["id"]) > 48 * 3600:
                continue
            if any(r.get("me") and (r.get("emoji") or {}).get("name") in (done_emoji, "⚠️") for r in m.get("reactions", [])):
                continue
            if cat is not None and X_STATUS_RE.search(m.get("content", "")):
                # link di un post di X: le sue basi entrano nell'archivio
                try:
                    content, n_x = x_add_from_message(m, idx, cat, th_ok)
                except Exception as e:
                    content, n_x = f"⚠️ Something went wrong while reading the X post ({e}).", 0
                log(f"𝕏  link di X {m['id']}: +{n_x} basi")
                idx.save()
                cat.save()
                dapi("POST", f"/channels/{cid}/messages", token, body={
                    "content": content, "flags": 4,                 # niente anteprime dei link
                    "message_reference": {"message_id": m["id"], "fail_if_not_exists": False},
                    "allowed_mentions": {"parse": [], "replied_user": False}})
                try:
                    dapi("PUT", f"/channels/{cid}/messages/{m['id']}/reactions/"
                         f"{urllib.parse.quote(done_emoji if n_x else '⚠️')}/@me", token)
                except DiscordError:
                    pass
                answered += 1
                continue
            imgs = message_images(m)
            if not imgs:
                continue
            emoji_path = f"/channels/{cid}/messages/{m['id']}/reactions/{urllib.parse.quote('🔍')}/@me"
            try:
                dapi("PUT", emoji_path, token)
            except DiscordError:
                pass
            th = None                       # l'archivio contiene solo basi TH19
            per_image = []
            n_arch = 0
            for key, url in imgs[:3]:
                try:
                    img = decode_image(download(url))
                except Exception:
                    img = None
                if img is None:
                    per_image.append(([], "none"))
                    continue
                qf = feats(img)
                results, n_arch = search(idx, qf, th, int(cfg.get("max_results", 3)))
                per_image.append((results, confidence(results, cfg)))
                log(f"🔎 richiesta {m['id']}: " + ", ".join(f"{r['score']}{r['how']}={r['pct']}%" for r in results))
            if not idx.meta["entries"]:
                content, embeds, files = "⚠️ The base archive is still empty: wait for the first YouTube collection.", [], []
            else:
                content, embeds, files = build_reply(per_image, n_arch or len(idx.meta["entries"]), cfg)
            if not idx.meta["entries"]:
                files = []
            discord_multipart("POST", f"{DISCORD_API}/channels/{cid}/messages", {
                "content": content,
                "embeds": embeds,
                "message_reference": {"message_id": m["id"], "fail_if_not_exists": False},
                "allowed_mentions": {"parse": [], "replied_user": False},
            }, files, headers={"Authorization": f"Bot {token}"})
            try:
                dapi("PUT", f"/channels/{cid}/messages/{m['id']}/reactions/{urllib.parse.quote(done_emoji)}/@me", token)
                dapi("DELETE", emoji_path, token)
            except DiscordError:
                pass
            answered += 1
    return answered


def interaction_reply(app_id, token, content, embeds, files=()):
    url = f"https://discord.com/api/v10/webhooks/{app_id}/{token}/messages/@original"
    discord_multipart("PATCH", url, {"content": content, "embeds": embeds, "allowed_mentions": {"parse": []}},
                      list(files))


def run_interaction(idx: Index, cfg):
    app_id = os.environ.get("INTERACTION_APP_ID", "").strip()
    token = os.environ.get("INTERACTION_TOKEN", "").strip()
    try:
        urls = json.loads(os.environ.get("INTERACTION_IMAGES", "[]"))
    except json.JSONDecodeError:
        urls = []
    m = re.search(r"(\d{1,2})", os.environ.get("INTERACTION_TH", ""))
    th = f"TH{m.group(1)}" if m else None
    if not app_id or not token:
        log("❌ Mancano i dati del comando Discord")
        return 2
    try:
        if not idx.meta["entries"] or idx.outdated:
            interaction_reply(app_id, token, "⏳ The base archive is being updated. Please try again in a few minutes.", [])
            return 0
        try:                                          # basi appena aggiunte con /addbase: subito cercabili
            n_new = index_added(idx, time.time() + 90)
            if n_new:
                log(f"➕ {n_new} basi aggiunte con /addbase incluse nella ricerca")
        except Exception as e:
            log(f"⚠️  Basi aggiunte non incluse: {e}")
        per_image, n_arch = [], len(idx.meta["entries"])
        for url in urls[:3]:
            try:
                img = decode_image(download(url))
            except Exception:
                img = None
            if img is None:
                per_image.append(([], "none"))
                continue
            t = time.time()
            results, n_arch = search(idx, feats(img), th, int(cfg.get("max_results", 3)))
            per_image.append((results, confidence(results, cfg)))
            log("🔎 /findbase: " + ", ".join(f"{r['pct']}%" for r in results) + f" in {time.time() - t:.0f}s")
        content, embeds, files = build_reply(per_image, n_arch, cfg)
        interaction_reply(app_id, token, content, embeds, files)
    except Exception as e:
        log(f"❌ Errore: {e}")
        try:
            interaction_reply(app_id, token, "⚠️ Something went wrong while searching. Please try again in a minute.", [])
        except Exception:
            pass
        return 1
    return 0


def register_commands(token):
    from war_settings import load_war_settings
    attacks, _ = load_war_settings()
    app = dapi("GET", "/oauth2/applications/@me", token)
    path = f"/applications/{app['id']}/commands"
    cmds = [
        {"name": "findbase", "type": 1,
         "description": "Find the link of a Clash of Clans base from a screenshot",
         "options": [
             {"type": 11, "name": "screenshot", "description": "Screenshot of the base", "required": True},
         ],
         "integration_types": [0], "contexts": [0]},
        {"name": "Find base link", "type": 3, "integration_types": [0], "contexts": [0]},
        {"name": "addbase", "type": 1,
         "description": "Add a base to the archive: an X post link, or a screenshot + base link",
         "options": [
             {"type": 3, "name": "post", "description": "Link of an X (Twitter) post with base pictures and links",
              "required": False},
             {"type": 3, "name": "link", "description": "Base link (link.clashofclans.com/…)", "required": False},
             {"type": 11, "name": "screenshot", "description": "Picture of the base (use it together with link)",
              "required": False},
         ],
         "integration_types": [0], "contexts": [0]},
        {"name": "Add to base archive", "type": 3, "integration_types": [0], "contexts": [0]},
    ]
    video_cmds = [
        {"name": "findattacks", "type": 1,
         "description": "Find the war videos where this base was attacked",
         "options": [
             {"type": 11, "name": "screenshot", "description": "Screenshot of the base", "required": True},
         ],
         "integration_types": [0], "contexts": [0]},
        {"name": "Find attacks on this base", "type": 3, "integration_types": [0], "contexts": [0]},
    ]
    # Discord aggiorna per coppia nome/tipo. Evita la sostituzione globale
    # della lista, che può cancellare i comandi di altre funzioni.
    if attacks["enabled"]:
        cmds.extend(video_cmds)
    for cmd in cmds:
        dapi("POST", path, token, body=cmd)
    if not attacks["enabled"]:
        paused = {(cmd["type"], cmd["name"]) for cmd in video_cmds}
        for cmd in dapi("GET", path, token):
            if (cmd["type"], cmd["name"]) in paused:
                dapi("DELETE", f"{path}/{cmd['id']}", token)
    log("✅ Comandi registrati per " + str(app.get("name", app["id"])) + " — "
        + ", ".join(cmd["name"] for cmd in cmds))
    return 0


def main():
    ap = argparse.ArgumentParser(description="Cerca il link di una base da uno screenshot")
    ap.add_argument("--config", default=str(BASE_DIR / "cerca_base.toml"))
    ap.add_argument("--index", default=str(BASE_DIR / "base_index"))
    ap.add_argument("--catalog", default=str(BASE_DIR / "yt_catalog"))
    ap.add_argument("--rebuild", action="store_true", help="ricostruisce mantenendo attivo il vecchio indice")
    ap.add_argument("--max-minutes", type=float, default=45)
    ap.add_argument("--image", help="prova locale: confronta un'immagine con l'archivio e stampa i risultati")
    ap.add_argument("--interaction", action="store_true", help="risponde a un comando /findbase (avviato dal Worker)")
    ap.add_argument("--register-commands", action="store_true", help="registra /findbase su Discord (una volta)")
    ap.add_argument("--add", action="store_true", help="comando /addbase (avviato dal Worker)")
    ap.add_argument("--add-reply", action="store_true", help="risposta al comando /addbase")
    args = ap.parse_args()
    t0 = time.time()
    deadline = t0 + args.max_minutes * 60
    with open(args.config, "rb") as f:
        full_cfg = tomllib.load(f)
    cfg = full_cfg.get("cerca_base", {})
    ycfg = full_cfg.get("youtube", {})
    if args.register_commands:
        return register_commands(os.environ.get("DISCORD_BOT_TOKEN", "").strip())
    if args.add:
        return run_add(ycfg)
    if args.add_reply:
        return run_add_reply()
    idx = Index(Path(args.index))
    (idx.root / "CHANGED").unlink(missing_ok=True)
    if args.interaction:
        return run_interaction(idx, cfg)
    if args.image:
        img = cv2.imread(args.image)
        res, n = search(idx, feats(img), None, int(cfg.get("max_results", 3)))
        print(f"Archivio: {n} basi — affidabilità: {confidence(res, cfg)}")
        for r in res:
            print(f"  {r['pct']:3d}%  ({r['score']} {r['how']})  {r.get('th')}  {r['link']}")
        return 0

    token = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
    if not token:
        log("❌ Manca il segreto DISCORD_BOT_TOKEN")
        return 2
    archive = [str(c).strip() for c in cfg.get("archive_channels", []) if str(c).strip().isdigit()]
    searchc = [str(c).strip() for c in cfg.get("search_channels", []) if str(c).strip().isdigit()]
    if not searchc:
        log("❌ Metti l'ID del canale di ricerca in search_channels (cerca_base.toml)")
        return 2
    idx_deadline = t0 + args.max_minutes * 60 * 0.8
    added = update_index(idx, token, archive, idx_deadline) if archive else 0
    if any(k.startswith(("yt_", "tg_", "x_")) for k in idx.meta["entries"]) and not (Path(args.catalog) / "catalog.json").is_file():
        raise RuntimeError("Catalogo mancante con indice esistente. Ripristinare la cache yt-catalog-v1 prima di procedere.")
    cat = Catalog(Path(args.catalog))
    for section, count in idx.meta.get("catalog_counts", {}).items():
        if len(cat.data.get(section, {})) < count:
            raise RuntimeError(f"Catalogo più vecchio dell'indice ({section}), aggiornamento annullato")
    feed_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    ykey = os.environ.get("YOUTUBE_API_KEY_BASI", "").strip() or feed_key
    if ykey and ykey == feed_key:
        # Il feed usa fino a 90 pagine e 9000 letture, gli attacchi fino a 48 letture.
        log("⚠️  Chiave YouTube condivisa con il feed. Per le basi riservo 10 ricerche e 950 unità.")
        ycfg = dict(ycfg, max_searches_per_day=min(10, int(ycfg.get("max_searches_per_day", 90))),
                    daily_quota=min(950, int(ycfg.get("daily_quota", 9500))))
    youtube_collect(ycfg, cat, ykey, deadline=t0 + args.max_minutes * 30)
    cat.save()
    tcfg = full_cfg.get("telegram", {})
    try:
        telegram_collect(tcfg, cat, tcfg.get("town_halls", ycfg.get("town_halls", ["TH19"])))
    except Exception as e:
        log(f"⚠️  Telegram non letto: {e}")
    sync_added(cat)                                   # basi aggiunte con /addbase
    cat.save()
    for key, e in idx.meta["entries"].items():
        if key.startswith("yt_") and not e.get("img") and key[3:] in cat.data["items"]:
            e["img"] = cat.data["items"][key[3:]]["thumb"]
            idx.changed = True
    th_ok = ycfg.get("town_halls", ["TH19"])
    if idx.meta.get("post_rules") != 2:                # regola nuova sugli scenari: riprova le foto scartate
        for k in [k for k in idx.meta.get("failed", {}) if k.startswith(("tg_", "x_"))]:
            del idx.meta["failed"][k]
        idx.meta["post_rules"] = 2
        idx.changed = True

    def fill(target):
        n = index_telegram(target, cat, idx_deadline, tcfg.get("town_halls", th_ok))
        n += index_posts(target, cat, "x", idx_deadline, th_ok)       # basi da X
        n += index_posts(target, cat, "m", idx_deadline, th_ok)       # screenshot + link aggiunti con /addbase
        return n + index_youtube(target, cat, idx_deadline, th_ok)

    def rebuild(target):
        if archive:
            update_index(target, token, archive, idx_deadline)
        fill(target)

    if (args.rebuild and idx.meta["entries"] and not idx.meta.get("building")) or idx.outdated:
        # Come il rinnovo settimanale, anche quello manuale mantiene attivo il vecchio indice.
        if args.rebuild and (idx.root / "next").is_dir():
            shutil.rmtree(idx.root / "next")
        if idx.meta.get("week") != "rebuild":
            idx.meta["week"] = "rebuild"
            idx.changed = True
    initial_build = not (idx.root / "meta.json").exists() or idx.meta.get("building")
    if not idx.outdated:
        added += fill(idx)
    # Dopo un avvio a freddo il primo archivio parziale serve a riprendere
    # l'indicizzazione. Bastion aspetta il completamento.
    if idx.partial and initial_build:
        idx.meta["building"] = True
        idx.changed = True
    elif not idx.partial and idx.meta.pop("building", None):
        idx.changed = True
    cat.save()
    idx.save()
    n_yt = sum(1 for k in idx.meta["entries"] if k.startswith("yt_"))
    n_tg = sum(1 for k in idx.meta["entries"] if k.startswith("tg_"))
    n_x = sum(1 for k in idx.meta["entries"] if k.startswith(("x_", "m_")))
    log(f"📚 Archivio: {len(idx.meta['entries'])} basi ({n_yt} da YouTube, {n_tg} da Telegram, "
        f"{n_x} da X o /addbase, +{added} nuove)")
    n = answer_queries(idx, token, searchc, cfg, deadline, cat, th_ok)
    if not idx.meta.get("building") and not idx.partial:
        idx = weekly_rebuild(idx, rebuild, idx_deadline)   # dopo le risposte, così nessuno aspetta
    if idx.changed or "catalog_counts" not in idx.meta:
        idx.changed = True
        idx.meta["catalog_counts"] = {k: len(cat.data[k]) for k in ("items", "tg_items", "x_items", "m_items")
                                      if k in cat.data}
    idx.save()
    cat.save()
    log(f"Fatto: {n} richieste risposte in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
