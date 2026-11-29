#!/usr/bin/env python3
"""
Statistiche degli eserciti — dai video delle guerre (TH19 esports)
══════════════════════════════════════════════════════════════════
Per ogni attacco in diretta trovato da cerca_attacchi.py:
  • ESERCITO: all'inizio dell'attacco, le carte della barra in basso ("Truppe disponibili"):
    la barra si trova a partire dal pulsante "Mappa di guerra", che c'è sempre nelle guerre.
  • RISULTATO: alla fine, il riquadro "Danno totale" sopra la scritta "Live Replay":
    percentuale (letta con tesseract) e stelle (forme bianche accanto alla percentuale).

Le carte non hanno un nome: il bot raggruppa da solo le carte uguali di tutti gli attacchi
(stesso disegno = stessa truppa/incantesimo) e nella tabella le mostra come immagini.

Comandi:
  python statistiche.py --post       tabella generale nel canale di Discord (GitHub Actions, ogni giorno)
  python statistiche.py --preview    scrive solo l'immagine army_stats.png (prova)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import cerca_attacchi as ca
import cerca_base as cb

BASE_DIR = Path(__file__).resolve().parent
STATS_VERSION = 4
COUNT_READER = 2               # cambia quando cambia il modo di leggere le quantità
CARD_W, CARD_H = 33, 42          # carta a scala 1 (pulsante "Mappa di guerra" largo 90 px su 1280)
NCOL = 24                        # carte per riga guardate al massimo
log = cb.log


# ═════════════════════════════ Esercito: le carte della barra ═════════════════════════════

def norm(img):
    h, w = img.shape[:2]
    return cv2.resize(img, (1280, round(h * 1280 / w)), interpolation=cv2.INTER_AREA) if w != 1280 else img


def war_button(im):
    """Pulsante "Mappa di guerra": (x, y, scala, somiglianza) in un fotogramma largo 1280, o None."""
    H = im.shape[0]
    ry = int(H * 0.50)
    g = cv2.cvtColor(im[ry:, :int(1280 * 0.32)], cv2.COLOR_BGR2GRAY)
    best = (-1.0, None, None)
    for t in ca._war_templates():
        for sc in np.linspace(0.55, 1.7, 24):
            tt = cv2.resize(t, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            if tt.shape[0] >= g.shape[0] or tt.shape[1] >= g.shape[1]:
                continue
            _, mv, _, ml = cv2.minMaxLoc(cv2.matchTemplate(g, tt, cv2.TM_CCOEFF_NORMED))
            if mv > best[0]:
                best = (mv, ml, tt.shape)
    mv, ml, sh = best
    if ml is None or mv < 0.6:
        return None
    return ml[0], ml[1] + ry, sh[1] / 90.0, float(mv)


def _top(gy, x, y, w):
    r = max(2, int(w * 0.2))
    if y - 1 < 0 or y + 1 >= gy.shape[0] or x + w >= gy.shape[1]:
        return 0.0
    return max(gy[y + d, x + r:x + w - r].mean() for d in (-1, 0, 1)) / 40.0


def _side(gx, gy, x, y, w, h):
    r = max(2, int(w * 0.2))
    H, W = gx.shape
    if x - 2 < 0 or y - 2 < 0 or x + w + 2 >= W or y + h + 2 >= H:
        return 0.0
    lb = max(gx[y + r:y + h - r, x + d].mean() for d in (-1, 0, 1))
    rb = max(gx[y + r:y + h - r, x + w + d].mean() for d in (-1, 0, 1))
    tb = max(gy[y + d, x + r:x + w - r].mean() for d in (-1, 0, 1))
    bb = max(gy[y + h + d, x + r:x + w - r].mean() for d in (-1, 0, 1))
    return min(lb, rb, tb, bb) / 40.0


def _side_map(gx, gy, w, h):
    """Per ogni punto (angolo in alto a sinistra): forza del lato più debole di un rettangolo w x h."""
    r = max(2, int(w * 0.2))
    vlen, hlen = h - 2 * r, w - 2 * r
    V = cv2.boxFilter(gx, -1, (3, vlen), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)
    Hm = cv2.boxFilter(gy, -1, (hlen, 3), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT)
    H, W = gx.shape
    out = np.zeros((H, W), np.float32)
    ys, xs = H - h - 2, W - w - 2
    if ys <= 2 or xs <= 2:
        return out
    left = V[r:r + ys - 1, 0:xs - 1]
    right = V[r:r + ys - 1, w - 1:w - 1 + xs - 1]
    top = Hm[0:ys - 1, r:r + xs - 1]
    bot = Hm[h - 1:h - 1 + ys - 1, r:r + xs - 1]
    out[1:ys, 1:xs] = np.minimum(np.minimum(left, right), np.minimum(top, bot)) / 40.0
    return out


def bar_from_label(im, lb):
    """Quando il pulsante "Mappa di guerra" è coperto (loghi dello streamer): la fila di carte sta poco sotto
    la scritta "Live Replay", a sinistra. Si cerca la fila di 8 carte uguali a passo regolare più netta.
    Ritorna (x, y, scala, punteggio) come war_button, o None."""
    x, y, bw, th = lb
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    best = None
    for sc in np.arange(0.6, 1.31, 0.05):
        w, h = int(round(CARD_W * sc)), int(round(CARD_H * sc))
        M = _side_map(gx, gy, w, h)
        y_exp = int(round(y + 38 * sc))
        for yy in range(max(0, y_exp - 5), min(M.shape[0] - 1, y_exp + 6)):
            row = M[yy]
            for p in np.arange(35.0, 38.01, 0.5) * sc:
                n = int(x + bw - 8 * p)                  # le carte iniziano a sinistra della scritta
                if n <= 0:
                    continue
                tot = np.zeros(n, np.float32)
                for k in range(8):
                    off = int(round(k * p))
                    seg = row[off:off + n]
                    tot[:len(seg)] += seg
                j = int(tot.argmax())
                if tot[j] / 8 < 0.8:
                    continue
                # la fila si allunga a sinistra e a destra finché ci sono carte (un buco al massimo)
                lim = max(0.5, 0.6 * float(tot[j]) / 8)
                cells, miss, k = [], 0, 0
                while True:
                    xx = int(round(j + k * p))
                    if xx < 0 or miss > 1:
                        break
                    v = float(row[xx])
                    if v >= lim:
                        cells.append((xx, v)); miss = 0
                    else:
                        miss += 1
                    k -= 1
                # inizio della fila: la carta più a sinistra prima di un buco
                xs_ = sorted(c[0] for c in cells if c[0] <= j)
                first = j
                for xx in reversed(xs_):
                    if first - xx <= 1.6 * p:
                        first = xx
                    else:
                        break
                miss, k = 0, 1
                while miss <= 1:
                    xx = int(round(j + k * p))
                    if xx >= len(row):
                        break
                    v = float(row[xx])
                    if v >= lim:
                        cells.append((xx, v)); miss = 0
                    else:
                        miss += 1
                    k += 1
                val = sum(v for _, v in cells)
                if best is None or val > best[0]:
                    best = (val, first, yy, sc, len(cells))
    if best is None or best[4] < 6:                      # niente fila di carte chiara
        return None
    val, x0, y0, sc, n = best
    return x0 - 113 * sc, y0 - 18 * sc, sc, val / n


def find_bar(im):
    """Ancora per la barra delle truppe: il pulsante "Mappa di guerra" o, se non c'è, la scritta "Live Replay"."""
    btn = war_button(im)
    if btn is not None:
        return btn + ("pulsante",)
    lb = ca.live_label_box(im)
    alt = bar_from_label(im, lb) if lb else None
    return alt + ("scritta",) if alt else None


# ═════════════════════════════ Riconoscimento delle carte ═════════════════════════════
# Le carte di riferimento sono ritagli della barra in battaglia presi da screenshot nitidi (cartella
# carte_barra/, file "<Nome>__<n>.png"). Ogni carta di riferimento si cerca nella zona della barra del
# fotogramma, alla misura giusta: niente griglia da indovinare, e la carta trovata ha già il suo nome.

REF_DIR = BASE_DIR / "carte_barra"   # carte della barra: "<Nome>__<n>.png" (ritagli veri) o "<Nome>__p.png" (dal profilo)
ICON_DIR = BASE_DIR / "icone"        # icone quadrate tutte con lo stesso sfondo, per la tabella
ART_Y0, ART_Y1, ART_X0, ART_X1 = 0.26, 0.72, 0.06, 0.96     # disegno della carta (senza "x3" e bordi)
MIN_CARD_SCORE = 0.75          # somiglianza minima per riconoscere una carta
STRONG_CARD = 0.85             # carte sicure: servono a trovare le righe della barra
HEROES = {"Barbarian King", "Archer Queen", "Grand Warden", "Royal Champion", "Minion Prince", "Dragon Duke"}
PETS = {"Lassi", "Electro Owl", "Mighty Yak", "Unicorn", "Frosty", "Diggy", "Poison Lizard", "Phoenix", "Spirit Fox",
        "Angry Jelly", "Sneezy", "Greedy Raven"}
SIEGES = {"Wall Wrecker", "Battle Blimp", "Stone Slammer", "Siege Barracks", "Log Launcher", "Flame Flinger",
          "Battle Drill", "Troop Launcher", "Sky Wagon"}
_REFS = None
_TPL_CACHE = {}


def card_kind(name):
    if name.endswith(" Spell"):
        return "spell"
    if name in HEROES or name.startswith("Unknown Hero"):
        return "hero"
    if name in PETS:
        return "pet"
    if name in SIEGES or name.startswith("Unknown Siege"):
        return "siege"
    return "troop"


def load_refs():
    global _REFS
    if _REFS is None:
        _REFS = {}
        for f in sorted(REF_DIR.glob("*.png")):
            img = cv2.imread(str(f))
            if img is not None:
                _REFS.setdefault(f.stem.split("__")[0], []).append(img)
    return _REFS


def ref_icon(name):
    """Immagine nitida della carta per la tabella: l'icona del profilo (stesso sfondo per tutte) o, se manca,
    il ritaglio della barra."""
    p = ICON_DIR / f"{name}.png"
    if p.exists():
        img = cv2.imread(str(p))
        if img is not None:
            return img
    lst = load_refs().get(name)
    return lst[0] if lst else None


def _templates(scale):
    """Disegni delle carte di riferimento alla misura della barra (in cache per scala)."""
    key = round(scale, 2)
    if key not in _TPL_CACHE:
        out = []
        for name, imgs in load_refs().items():
            for img in imgs:
                for k in (0.97, 1.03):
                    w = int(round(CARD_W * scale * k))
                    h = int(round(CARD_H * scale * k * img.shape[0] / 101.0))
                    c = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                    t = c[int(h * ART_Y0):int(h * ART_Y1), int(w * ART_X0):int(w * ART_X1)].astype(np.float32)
                    out.append((name, t, w, h))
        _TPL_CACHE.clear()
        _TPL_CACHE[key] = out
    return _TPL_CACHE[key]


def detect_cards(im, anchor):
    """Carte riconosciute nella barra: [{"name", "score", "x", "y", "w", "h"}], ordinate per riga e colonna.
    Le posizioni sono relative all'ancora (pulsante "Mappa di guerra" o scritta), così si possono confrontare
    tra fotogrammi diversi dello stesso attacco."""
    bx, by, s = anchor[:3]
    x0, y0 = max(0, int(bx + 95 * s)), max(0, int(by + 6 * s))
    x1 = int(min(im.shape[1], bx + 113 * s + 26 * 37 * s))
    y1 = int(min(im.shape[0], by + 18 * s + 2 * 48 * s + 8 * s))
    reg = im[y0:y1, x0:x1].astype(np.float32)
    if reg.shape[0] < 20 or reg.shape[1] < 60 or not load_refs():
        return []
    hits = []
    for name, t, w, h in _templates(s):
        if t.shape[0] >= reg.shape[0] or t.shape[1] >= reg.shape[1]:
            continue
        sc = cv2.matchTemplate(reg, t, cv2.TM_CCOEFF_NORMED)
        mx = cv2.dilate(sc, np.ones((5, 5), np.uint8))
        ys, xs = np.where((sc >= mx) & (sc >= MIN_CARD_SCORE))
        for yy, xx in zip(ys, xs):
            hits.append((float(sc[yy, xx]), name, x0 + xx - int(w * ART_X0), y0 + yy - int(h * ART_Y0), w, h))
    hits.sort(key=lambda z: -z[0])
    keep = []
    for hh in hits:                                       # una carta per posto
        if all(abs(hh[2] - k[2]) > 0.6 * k[4] or abs((hh[3] + hh[5]) - (k[3] + k[5])) > 0.5 * k[5] for k in keep):
            keep.append(hh)
    # righe: il fondo delle carte è allineato. Le righe si prendono dalle carte sicure;
    # quello che non sta su una riga (sfondo, sottotitoli) si scarta
    ch = CARD_H * s
    bottoms = sorted(k[3] + k[5] for k in keep if k[0] >= STRONG_CARD)
    rows = []
    for b in bottoms:
        if rows and b - rows[-1][-1] <= 0.3 * ch:
            rows[-1].append(b)
        else:
            rows.append([b])
    base = [float(np.median(r)) for r in rows] or [by + 18 * s + ch, by + 18 * s + 48 * s + ch]
    pitch = 36.4 * s
    out = []
    for b in base:
        row = sorted((k for k in keep if abs(k[3] + k[5] - b) <= 0.2 * ch), key=lambda k: k[2])
        # in mezzo alla barra possono esserci carte non riconosciute (buchi): si tiene tutto fino all'ultima
        # carta sicura; dopo, solo carte attaccate alle precedenti (più in là c'è lo sfondo)
        strong = [i for i, k in enumerate(row) if k[0] >= STRONG_CARD]
        last = strong[-1] if strong else -1
        good = list(row[:last + 1])
        for k in row[last + 1:]:
            if good and k[2] - good[-1][2] > 2.4 * pitch and k[0] < 0.9:
                break
            good.append(k)
        out += good
    return [{"name": n, "score": round(sc_, 3), "x": x - bx, "y": y - by, "w": w, "h": h}
            for sc_, n, x, y, w, h in out]


# ── Quantità ("x3") ──────────────────────────────────────────────────────────────
# In alto a sinistra di ogni carta di truppa, incantesimo o macchina d'assedio c'è la scritta rosa "x<n>".
# Il bot cerca la "x" e poi riconosce le cifre confrontandole con le cifre del gioco (cartella cifre/),
# rimpicciolite alla misura della carta nel video.
DIGIT_DIR = BASE_DIR / "cifre"
BASE_DX = 20                   # dove inizia la cifra nell'intestazione di base ("x1" nitido, largo 70 px)
MAX_COUNT = 60
TWO_DIGIT_MARGIN = 0.06        # seconda cifra solo se somiglia quasi quanto la prima
MIN_COUNT_SCORE = 0.45
_DIGITS = None
_COUNT_TPL = {}


def _digits():
    global _DIGITS
    if _DIGITS is None:
        d = {c: cv2.imread(str(DIGIT_DIR / f"{c}.png")) for c in "0123456789"}
        base = cv2.imread(str(DIGIT_DIR / "base.png"))
        _DIGITS = (d, base) if base is not None and all(v is not None for v in d.values()) else ({}, None)
    return _DIGITS


def _count_parts(key):
    """La "x" e le cifre 0-9 alla misura delle carte nel video (carta larga 76*key px)."""
    if key not in _COUNT_TPL:
        digits, base = _digits()
        size = lambda im: cv2.resize(im, (max(2, int(round(im.shape[1] * key))), max(2, int(round(im.shape[0] * key)))),
                                     interpolation=cv2.INTER_AREA).astype(np.float32)
        _COUNT_TPL[key] = (size(base[0:26, 0:BASE_DX - 1]), {c: size(g) for c, g in digits.items()})
    return _COUNT_TPL[key]


def read_count(im, d, bx, by):
    """Quantità scritta sulla carta trovata (d, posizione relativa all'ancora bx, by): (n, somiglianza).
    Prima si trova la "x" rosa, poi si riconosce la cifra subito dopo (e la seconda, se c'è)."""
    digits, base = _digits()
    if base is None:
        return None, 0.0
    x, y, w, h = int(round(d["x"] + bx)), int(round(d["y"] + by)), d["w"], d["h"]
    T = im[max(0, y - 3):max(0, y) + int(h * 0.36), max(0, x - 3):max(0, x) + int(w * 1.0)].astype(np.float32)
    key = round(w / 76.0, 2)
    xg, dg = _count_parts(key)
    if xg.shape[0] > T.shape[0] or xg.shape[1] > T.shape[1] * 0.6:
        return None, 0.0
    r = cv2.matchTemplate(T[:, :int(T.shape[1] * 0.6)], xg, cv2.TM_CCOEFF_NORMED)
    _, xv, _, (px, py) = cv2.minMaxLoc(r)
    if xv < MIN_COUNT_SCORE:                             # niente "x": carta senza quantità (o coperta)
        return None, 0.0

    def best_digit(x0):
        best = (-2.0, None, 0)
        for c, g in dg.items():
            R = T[max(0, py - 2):min(T.shape[0], py + g.shape[0] + 2), max(0, x0 - 2):min(T.shape[1], x0 + g.shape[1] + 2)]
            if R.shape[0] < g.shape[0] or R.shape[1] < g.shape[1]:
                continue
            v = float(cv2.matchTemplate(R, g, cv2.TM_CCOEFF_NORMED).max())
            if v > best[0]:
                best = (v, c, g.shape[1])
        return best
    dx0 = px + xg.shape[1] - int(round(key))             # la cifra parte subito dopo la "x"
    v1, c1, w1 = best_digit(dx0)
    if c1 is None or c1 == "0" or v1 < MIN_COUNT_SCORE:
        return None, 0.0
    v2, c2, _ = best_digit(dx0 + w1 - int(round(2 * key)))
    if c2 is not None and v2 > max(0.55, v1 - TWO_DIGIT_MARGIN):
        n = int(c1 + c2)
        if n <= MAX_COUNT:
            return n, (v1 + v2) / 2
    return int(c1), v1


def merge_detections(dets_list, scale):
    """Stesso attacco, fotogrammi diversi: per ogni posto la carta riconosciuta meglio
    (una truppa già usata o un animale morto diventano grigi e si riconoscono peggio)."""
    best = []
    for dets in dets_list:
        for d in dets:
            for b in best:
                if abs(d["x"] - b["x"]) <= 0.5 * d["w"] and abs((d["y"] + d["h"]) - (b["y"] + b["h"])) <= 0.4 * d["h"]:
                    reads = b.get("counts", []) + d.get("counts", [])
                    if d["score"] > b["score"]:
                        b.update(d)
                    b["counts"] = reads
                    break
            else:
                best.append(dict(d))
    ch = CARD_H * scale
    best.sort(key=lambda d: (round((d["y"] + d["h"]) / (0.5 * ch)), d["x"]))
    return best


def best_count(reads):
    """Quantità di una carta dalle letture dei vari fotogrammi [(n, somiglianza)]: quella con più somiglianza
    in totale (prima dell'attacco le quantità non cambiano; dopo possono solo scendere)."""
    tot = {}
    for n, v in reads:
        if n is not None:
            tot[n] = tot.get(n, 0.0) + v
    return max(tot, key=tot.get) if tot else None


def unknown_slots(cards, scale):
    """Buchi tra due carte riconosciute nella stessa riga: carte che non sono tra quelle di riferimento."""
    pitch = 36.4 * scale
    n, prev = 0, None
    for d in cards:
        if prev is not None and abs((d["y"] + d["h"]) - (prev["y"] + prev["h"])) <= 0.3 * d["h"]:
            gap = d["x"] - prev["x"]
            if gap > 1.75 * pitch:
                n += int(round(gap / pitch)) - 1
        prev = d
    return n


# ═════════════════════════════ Risultato: percentuale e stelle ═════════════════════════════

def _tess(img):
    ok, buf = cv2.imencode(".png", img)
    try:
        r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "7", "-c",
                            "tessedit_char_whitelist=0123456789%"], input=buf.tobytes(), capture_output=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout.decode("utf-8", "replace").strip()


def read_result(im):
    """Riquadro "Danno totale" sopra la scritta "Live Replay": {"pct", "stars", "crop"} o None."""
    lb = ca.live_label_box(im)
    if lb is None:
        return None
    x, y, bw, th = lb
    xr = x + bw
    x0, x1 = max(0, int(xr - 9.0 * th)), min(im.shape[1], int(xr + 0.5 * th))
    y0, y1 = max(0, int(y - 2.3 * th)), max(0, int(y - 0.25 * th))
    reg = im[y0:y1, x0:x1]
    if reg.size == 0:
        return None
    hsv = cv2.cvtColor(reg, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] < 80) & (hsv[..., 2] > 170)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, 8)
    comps = [st[i] for i in range(1, n) if st[i][3] >= 0.45 * th and st[i][4] >= 0.08 * th * th]
    if not comps:
        return None
    # cifre e "%": dal bordo destro del gruppo più a destra, verso sinistra finché c'è un vuoto largo
    r0 = max(comps, key=lambda c: c[0] + c[2])
    gy0, gy1 = max(0, int(r0[1] - 0.15 * th)), min(white.shape[0], int(r0[1] + r0[3] + 0.15 * th))
    cols = white[gy0:gy1].sum(0)
    gx1 = int(r0[0] + r0[2])
    gx0, gap = gx1, 0
    for xx in range(gx1 - 1, -1, -1):
        if cols[xx] > 0:
            gx0, gap = xx, 0
        else:
            gap += 1
            if gap > 0.55 * th:
                break
    pct = None
    for thr in (160, 130, 190):                          # se non torna con le stelle, riprova con un'altra soglia
        crop = reg[max(0, gy0 - 3):gy1 + 3, max(0, gx0 - 3):gx1 + 3]
        big = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        hb = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
        bw_ = np.where((hb[..., 1] < 90) & (hb[..., 2] > thr), 0, 255).astype(np.uint8)
        bw_ = cv2.copyMakeBorder(bw_, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        m = re.search(r"(\d{1,3})", _tess(bw_))
        pct = int(m.group(1)) if m and int(m.group(1)) <= 100 else None
        stars = sum(1 for c in comps if c[0] + c[2] < gx0 - 0.3 * th and 0.6 <= c[2] / c[3] <= 1.6 and c[3] >= 0.6 * th)
        stars = min(stars, 3)
        # 2 stelle vogliono almeno il 50%, 3 stelle il 100%
        if pct is not None and not (stars >= 2 and pct < 50) and not (stars == 3 and pct < 100):
            break
    else:
        pct = None
    return {"pct": pct, "stars": stars, "crop": reg}


def end_screen_triple(im):
    """Schermata di fine attacco della replica in diretta ("Total damage 100%" in verde con le stelle sopra):
    True se mostra tre stelle bianche. Serve per i tripli: a 100% l'attacco finisce subito e il riquadro
    "Danno totale" in basso sparisce prima di arrivare a 100."""
    H, W = im.shape[:2]
    y0, y1, x0, x1 = int(H * 0.12), int(H * 0.72), int(W * 0.10), int(W * 0.85)
    hsv = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] >= 38) & (hsv[..., 0] <= 75) & (hsv[..., 1] >= 85) & (hsv[..., 2] >= 140)).astype(np.uint8)
    white = ((hsv[..., 1] <= 80) & (hsv[..., 2] >= 150)).astype(np.uint8)
    lines = cv2.morphologyEx(green, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)))
    n, _, st, _ = cv2.connectedComponentsWithStats(lines, 8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if not (H * 0.010 <= h <= H * 0.06 and 1.5 <= w / h <= 6 and 0.25 <= green[y:y + h, x:x + w].mean() <= 0.8):
            continue
        # tre stelle bianche, uguali e in fila, poco sopra la scritta verde
        cx = x + w / 2
        sy0, sy1 = max(0, int(y - 7 * h)), max(0, int(y - 0.6 * h))
        sx0, sx1 = max(0, int(cx - 5 * h)), min(white.shape[1], int(cx + 5 * h))
        reg = white[sy0:sy1, sx0:sx1]
        if reg.size == 0:
            continue
        m, _, ss, cc = cv2.connectedComponentsWithStats(reg, 8)
        stars = [(ss[j], cc[j]) for j in range(1, m)
                 if 0.9 * h <= ss[j][3] <= 3.2 * h and 0.75 <= ss[j][2] / ss[j][3] <= 1.5
                 and 0.35 <= ss[j][4] / (ss[j][2] * ss[j][3]) <= 0.75]
        if len(stars) < 3:
            continue
        # le tre più grandi: stessa misura, quasi sulla stessa riga (quella in mezzo un po' più in alto),
        # a distanze uguali e centrate sopra la percentuale
        big = sorted(sorted(stars, key=lambda z: -z[0][4])[:3], key=lambda z: z[1][0])
        hs = [z[0][3] for z in big]
        xs = [z[1][0] + sx0 for z in big]
        ys = [z[1][1] for z in big]
        gaps = (xs[1] - xs[0], xs[2] - xs[1])
        if (max(hs) <= 1.4 * min(hs) and max(ys) - min(ys) <= 1.2 * h and min(gaps) > 0.6 * max(hs)
                and abs(gaps[0] - gaps[1]) <= 0.25 * max(gaps) and abs(xs[1] - cx) <= 1.2 * h):
            return True
    return False


# ═════════════════════════════ Analisi degli attacchi di un video ═════════════════════════════

def _grab_all(src, headers, times):
    with ThreadPoolExecutor(4) as ex:
        frames = list(ex.map(lambda t: ca.grab(src, t, headers), times))
    return [(t, norm(f)) for t, f in zip(times, frames) if f is not None]


def _colorfulness(im, anchor):
    """Quanto è colorata la prima riga di carte (le truppe già usate diventano grigie)."""
    bx, by, sc = anchor[:3]
    x0, y0 = int(bx + 113 * sc), int(by + 18 * sc)
    band = im[max(0, y0):int(y0 + 42 * sc), max(0, x0):min(im.shape[1], int(x0 + 20 * 36.4 * sc))]
    if band.size == 0:
        return 0.0
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    m = hsv[..., 2] > 60
    return float(hsv[..., 1][m].mean()) if m.any() else 0.0


MIN_CARDS = 6           # carte riconosciute minime per fidarsi dell'esercito
ARMY_FRAMES = 3         # fotogrammi della barra confrontati per ogni attacco
MIN_FINAL_PCT = 15      # sotto il 15% finale un attacco di guerra esports non finisce mai: lettura sbagliata


def best_result(reads):
    """Percentuale finale: la più alta letta durante l'attacco, se confermata da un'altra lettura vicina
    (o 100% con tre stelle). Una lettura isolata molto più alta delle altre è quasi sempre un errore."""
    vals = sorted((r["pct"] for _, r in reads if r["pct"] is not None and r["pct"] >= MIN_FINAL_PCT), reverse=True)
    if not vals:
        return None, max((r["stars"] for _, r in reads), default=None)
    stars_at = {}
    for _, r in reads:
        if r["pct"] is not None:
            stars_at.setdefault(r["pct"], []).append(r["stars"])
    pct = None
    for v in vals:
        if v == 100 and any(s == 3 for s in stars_at.get(100, [])):
            pct = 100
            break
        if sum(1 for w in vals if v - 3 <= w <= v) >= 2:
            pct = v
            break
    if pct is None:
        pct = vals[0] if len(vals) == 1 else vals[1]
    stars = max((r["stars"] for _, r in reads if r["pct"] is not None and r["pct"] <= pct + 2), default=0)
    if pct == 100:
        stars = 3
    return pct, min(stars, 3)


def refs_version():
    """Cambia quando cambiano le carte di riferimento, le icone o le cifre (nuovi screenshot)
    o il modo di leggere le quantità: allora gli attacchi già letti vengono riletti dalle barre salvate."""
    import hashlib
    h = hashlib.sha1(f"conteggi{COUNT_READER};".encode())
    for d in (REF_DIR, DIGIT_DIR):
        for f in sorted(d.glob("*.png")):
            h.update(f"{d.name}/{f.name}:{f.stat().st_size};".encode())
    return h.hexdigest()[:10]


def bar_crop(im, anchor):
    """Ritaglio della zona della barra e posizione dell'ancora dentro il ritaglio."""
    bx, by, s = anchor[:3]
    x0, y0 = max(0, int(bx + 88 * s)), max(0, int(by + 2 * s))
    x1 = int(min(im.shape[1], bx + 113 * s + 27 * 37 * s))
    y1 = int(min(im.shape[0], by + 126 * s))
    return im[y0:y1, x0:x1].copy(), (bx - x0, by - y0, s, anchor[-1])


def recognise(ai, skey, bars):
    """Carte dell'esercito dalle barre ritagliate [(ritaglio, ancora)]: salva nomi, buchi e il foglio di controllo."""
    sg = ai.meta["segments"][skey]
    if not bars:
        return
    dets = [detect_cards(crop, an) for crop, an in bars]
    for (crop, an), ds in zip(bars, dets):               # quantità lette in ogni fotogramma
        for d in ds:
            d["counts"] = [read_count(crop, d, an[0], an[1])] if card_kind(d["name"]) not in ("hero", "pet") else []
    s = bars[0][1][2]
    cards = merge_detections(dets, s)
    sg["refs"] = refs_version()
    if len(cards) < MIN_CARDS:
        sg["cards"], sg["unknown"], sg["counts"] = None, None, None
    else:
        sg["cards"] = [d["name"] for d in cards]
        sg["unknown"] = unknown_slots(cards, s)
        sg["counts"] = [best_count(d.get("counts", [])) for d in cards]
    # foglio di controllo: la barra con le carte riconosciute
    crop, (bx, by, sc, _) = bars[0]
    vis = cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    for d, n in zip(cards, sg.get("counts") or [None] * len(cards)):
        X, Y = int((d["x"] + bx) * 1.5), int((d["y"] + by) * 1.5)
        cv2.rectangle(vis, (X, Y), (X + int(d["w"] * 1.5), Y + int(d["h"] * 1.5)), (0, 255, 0), 1)
        cv2.putText(vis, d["name"].replace(" Spell", "")[:9], (X, Y + int(d["h"] * 1.5) + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1, cv2.LINE_AA)
        if n is not None:
            cv2.putText(vis, f"x{n}", (X + 2, Y + int(d["h"] * 1.5) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, f"x{n}", (X + 2, Y + int(d["h"] * 1.5) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    vis = cv2.copyMakeBorder(vis, 0, 14, 0, 0, cv2.BORDER_CONSTANT)
    (ai.root / "armies").mkdir(exist_ok=True)
    cv2.imwrite(str(ai.root / "armies" / f"{skey}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    ai.changed = True


def refresh_cards(ai, deadline=None):
    """Riconosce di nuovo le carte degli attacchi già letti quando le carte di riferimento sono cambiate
    (dalle barre salvate, senza riscaricare i video). Ritorna quanti attacchi ha aggiornato."""
    ver = refs_version()
    todo = [k for k, sg in ai.meta["segments"].items() if sg.get("bars") and sg.get("refs") != ver]
    done = 0
    for k in todo:
        if deadline and time.time() > deadline:
            break
        sg = ai.meta["segments"][k]
        bars = []
        for i, an in enumerate(sg["bars"]):
            img = cv2.imread(str(ai.root / "armies" / f"{k}_bar{i}.jpg"))
            if img is not None:
                bars.append((img, tuple(an)))
        if bars:
            recognise(ai, k, bars)
            done += 1
        else:
            sg["refs"] = ver
    if done:
        log(f"🔄 Carte riconosciute di nuovo in {done} attacchi (carte di riferimento cambiate)")
    return done


def analyze_segment(ai, skey, src, headers=None, prev_t1=None, next_t0=None):
    """Esercito all'inizio e risultato alla fine di un attacco; salva in attack_index/armies."""
    sg = ai.meta["segments"][skey]
    t0, t1 = sg["t0"], sg["t1"]
    info = {"army_t": None, "pct": None, "stars": None, "cards": None, "unknown": None, "bars": None}
    lo = (prev_t1 + 3) if prev_t1 is not None else -1
    hi = (next_t0 - 3) if next_t0 is not None else t1 + 30
    # esercito: i fotogrammi in diretta intorno all'inizio dell'attacco. Si riconoscono le carte nei
    # fotogrammi più colorati (prima che le truppe vengano usate) e per ogni posto si tiene la carta
    # riconosciuta meglio: così incantesimi già usati e animali morti (grigi) si prendono da un altro fotogramma.
    cand = []
    for t, im in _grab_all(src, headers, [t for t in (t0 + d for d in range(-30, 9, 3)) if lo < t < hi and t >= 0]):
        if ca.live_label_box(im) is None:
            continue
        anchor = find_bar(im)
        if anchor is None:
            continue
        cand.append((_colorfulness(im, anchor), t, im, anchor))
    if cand:
        cand.sort(key=lambda c: (-c[0], c[1]))
        anchor = cand[0][3]
        bars = []
        for _, t, im, an in cand[:ARMY_FRAMES]:
            if abs(an[2] - anchor[2]) <= 0.03:           # stessa inquadratura della barra
                bars.append(bar_crop(im, an))
        # le barre si tengono nell'archivio: con nuove carte di riferimento si riconoscono di nuovo
        # senza riscaricare il video
        (ai.root / "armies").mkdir(exist_ok=True)
        for i, (crop, an) in enumerate(bars):
            cv2.imwrite(str(ai.root / "armies" / f"{skey}_bar{i}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        info["bars"] = [list(an) for _, an in bars]
        info["army_t"] = int(cand[0][1])
        info["army_how"] = anchor[-1]
        sg.update(info)
        recognise(ai, skey, bars)
        info = {k: sg.get(k) for k in ("army_t", "army_how", "bars", "cards", "unknown", "refs", "pct", "stars")}
        info["pct"] = info["stars"] = None
    # risultato: la percentuale più alta letta durante tutto l'attacco (non scende mai), fino a poco
    # prima dell'attacco successivo
    # ogni 5 s durante l'attacco, ogni 2 s dopo la fine (la schermata finale con le stelle dura poco)
    start = int(t0 + min(10, max(0, t1 - t0) / 2))
    end = int(min(t1 + 24, hi))
    times = sorted({t for t in list(range(start, int(t1) - 2, 5)) + list(range(int(t1) - 3, end + 1, 2)) if t > lo and t <= end})
    reads, triple_t = [], None
    for t, im in _grab_all(src, headers, times):
        r = read_result(im)
        if r and (r["pct"] is not None or r["stars"]):
            reads.append((t, r))
        elif triple_t is None and end_screen_triple(im):
            triple_t = t
    if triple_t is not None:                             # schermata finale con tre stelle: triplo
        info["pct"], info["stars"], info["triple_screen"] = 100, 3, int(triple_t)
        reads.append((triple_t, {"pct": 100, "stars": 3, "crop": None}))
    if reads:
        if triple_t is None:
            info["pct"], info["stars"] = best_result(reads)
        cand_r = [x for x in reads if x[1]["pct"] == info["pct"] and x[1].get("crop") is not None] or \
            [x for x in reads if x[1].get("crop") is not None]
        if cand_r:
            tbest, rbest = max(cand_r, key=lambda x: x[0])
            (ai.root / "armies").mkdir(exist_ok=True)
            cv2.imwrite(str(ai.root / "armies" / f"{skey}_end.jpg"), rbest["crop"], [cv2.IMWRITE_JPEG_QUALITY, 85])
            info["res_t"] = int(tbest)
        info["reads"] = [r["pct"] for _, r in reads if r["pct"] is not None][-12:]
    sg.update(info)
    ai.changed = True
    return info


def analyze_video(ai, vkey, v, src, headers=None, deadline=None):
    """Tutti gli attacchi del video (con il file già scaricato). Ritorna True se ha finito."""
    keys = sorted((k for k, s in ai.meta["segments"].items() if s["video"] == vkey), key=lambda k: ai.meta["segments"][k]["t0"])
    done = 0
    for i, k in enumerate(keys):
        if ai.meta["segments"][k].get("stats_v") == STATS_VERSION:
            continue
        if deadline and time.time() > deadline:
            return False
        prev_t1 = ai.meta["segments"][keys[i - 1]]["t1"] if i else None
        next_t0 = ai.meta["segments"][keys[i + 1]]["t0"] if i + 1 < len(keys) else None
        try:
            analyze_segment(ai, k, src, headers, prev_t1, next_t0)
        except Exception as e:
            log(f"⚠️  statistiche di {k}: {e}")
        ai.meta["segments"][k]["stats_v"] = STATS_VERSION
        done += 1
    v["stats"] = STATS_VERSION
    ai.changed = True
    segs = [ai.meta["segments"][k] for k in keys]
    n_army = sum(1 for s in segs if s.get("cards"))
    n_res = sum(1 for s in segs if s.get("pct") is not None)
    log(f"📊 {v.get('title', vkey)[:60]}: esercito letto in {n_army}/{len(segs)} attacchi, risultato in {n_res}/{len(segs)}")
    try:
        write_army_debug(ai, vkey, v.get("title", ""), keys)
    except Exception as e:
        log(f"⚠️  foglio di controllo degli eserciti non scritto: {e}")
    return True


def write_army_debug(ai, vkey, title, keys):
    """Foglio di controllo: per ogni attacco le carte lette e il riquadro del risultato."""
    rows = []
    for k in keys:
        sg = ai.meta["segments"][k]
        p = ai.root / "armies" / f"{k}.jpg"
        army = cv2.imread(str(p)) if p.exists() else np.zeros((150, 300, 3), np.uint8)
        e = ai.root / "armies" / f"{k}_end.jpg"
        end = cv2.imread(str(e)) if e.exists() else np.zeros((60, 200, 3), np.uint8)
        end = cv2.resize(end, (int(end.shape[1] * army.shape[0] / end.shape[0]), army.shape[0]))
        res = ("?" if sg.get("pct") is None else f"{sg['pct']}%") + " " + ("*" * (sg.get("stars") or 0))
        if sg.get("cards") is not None:
            res += f"   carte riconosciute {len(sg['cards'])}" + (f", non riconosciute {sg['unknown']}" if sg.get("unknown") else "")
        head = np.zeros((26, army.shape[1] + end.shape[1] + 10, 3), np.uint8)
        cv2.putText(head, f"{ca.hms(sg['t0'])}  -> {res}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        body = np.hstack([army, np.zeros((army.shape[0], 10, 3), np.uint8), end])
        rows.append(np.vstack([head, body]))
    if not rows:
        return
    W = min(1920, max(r.shape[1] for r in rows))
    rows = [cv2.copyMakeBorder(r[:, :W], 0, 6, 0, W - r[:, :W].shape[1], cv2.BORDER_CONSTANT) for r in rows]
    top = np.zeros((44, W, 3), np.uint8)
    cv2.putText(top, f"ESERCITI E RISULTATI - {re.sub(r'[^ -~]', '', title)[:90]}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2, cv2.LINE_AA)
    ca.DEBUG_DIR.mkdir(exist_ok=True)
    cv2.imwrite(str(ca.DEBUG_DIR / f"{vkey}_armies.jpg"), np.vstack([top] + rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


# ═════════════════════════════ Tabella ═════════════════════════════

def collect_attacks(ai, days):
    """Attacchi con esercito (carte riconosciute) e risultato letti, degli ultimi `days` giorni."""
    now = time.time()
    out = []
    for k, sg in ai.meta["segments"].items():
        v = ai.meta["videos"].get(sg["video"], {})
        if v.get("status") == "excluded" or sg.get("pct") is None or not sg.get("cards"):
            continue
        if sg["pct"] < MIN_FINAL_PCT or len(sg["cards"]) < MIN_CARDS:
            continue                                     # risultato o barra non credibili
        when = v.get("added", now)
        if v.get("date"):
            try:
                when = time.mktime(time.strptime(v["date"], "%Y%m%d"))
            except ValueError:
                pass
        if days and now - when > days * 86400:
            continue
        counts = {}
        for c, n in zip(sg["cards"], sg.get("counts") or [None] * len(sg["cards"])):
            if c not in counts or counts[c] is None:
                counts[c] = n
        cards = list(counts)                             # senza doppioni, nell'ordine della barra
        out.append({"key": k, "video": sg["video"], "pct": sg["pct"], "stars": sg.get("stars"), "cards": cards,
                    "counts": counts, "unknown": sg.get("unknown") or 0})
    return out


KIND_ORDER = {"troop": 0, "siege": 1, "hero": 2, "pet": 2, "spell": 3}
MAX_COUNT_DIFF = 2      # quantità diverse tollerate tra due attacchi dello stesso esercito (letture sbagliate)


def build_table(ai, cfg):
    """Un esercito per riga: stesse identiche carte (truppe, macchina d'assedio, eroi, animali, incantesimi).
    Gli attacchi con carte non riconosciute restano fuori: il loro esercito non si conosce per intero."""
    days = float(cfg.get("days", 30))
    min_att = int(cfg.get("min_attacks", 3))
    atts = collect_attacks(ai, days)
    if not atts:
        return None, "nessun attacco con esercito e risultato letti"
    full = [a for a in atts if a["unknown"] == 0]
    by_cards = {}
    for a in full:
        by_cards.setdefault(frozenset(a["cards"]), []).append(a)
    # stesse carte: poi stesse quantità. Una quantità letta male non deve creare un esercito nuovo, quindi
    # due attacchi sono lo stesso esercito se le quantità lette sono diverse al massimo su una carta
    by_army = {}
    for cards, A in by_cards.items():
        clusters = []
        for a in A:
            for cl in clusters:
                ref = cl["counts"]
                diff = sum(1 for c in cards if a["counts"].get(c) is not None and ref.get(c) is not None
                           and a["counts"][c] != ref[c])
                if diff <= MAX_COUNT_DIFF:
                    cl["atts"].append(a)
                    break
            else:
                clusters.append({"counts": dict(a["counts"]), "atts": [a]})
        for i, cl in enumerate(clusters):
            by_army[(cards, i)] = cl["atts"]
    groups = []
    for (cards, _), A in by_army.items():
        if len(A) < min_att:
            continue
        pos = {}
        for a in A:                                      # ordine della barra (quello più frequente)
            for i, c in enumerate(a["cards"]):
                pos.setdefault(c, []).append(i)
        shown = sorted(cards, key=lambda c: float(np.median(pos[c])))
        nums = {}
        for c in shown:                                  # quantità: la più frequente tra gli attacchi
            vals = [a["counts"].get(c) for a in A if a["counts"].get(c) is not None]
            nums[c] = max(set(vals), key=vals.count) if vals else None
        withst = [a["stars"] for a in A if a["stars"] is not None]
        groups.append({"shown": shown, "nums": nums, "n": len(A), "atts": A,
                       "triple": 100 * sum(1 for a in A if a["pct"] == 100) / len(A),
                       "avg": sum(a["pct"] for a in A) / len(A),
                       "avg_stars": sum(withst) / len(withst) if withst else 0,
                       "videos": len({a["video"] for a in A})})
    groups.sort(key=lambda g: (-g["n"], -g["triple"]))
    groups = groups[:int(cfg.get("max_rows", 10))]
    return {"groups": groups, "n_att": len(full), "n_vid": len({a["video"] for a in full}), "days": days,
            "n_partial": len(atts) - len(full)}, None


def _font(size, bold=False):
    from PIL import ImageFont
    for p in (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else []) + [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _icon(name, w, h):
    from PIL import Image
    img = ref_icon(name)
    if img is None:
        img = np.full((101, 101, 3), 60, np.uint8)
    if img.shape[0] > img.shape[1] * 1.15:              # ritaglio della barra: si toglie la striscia del "x3"
        img = img[int(img.shape[0] * 0.25):]
    side = min(img.shape[:2])
    y0, x0 = (img.shape[0] - side) // 2, (img.shape[1] - side) // 2
    img = cv2.resize(img[y0:y0 + side, x0:x0 + side], (w, h), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def render_table(tab, th=19):
    """Immagine PNG della tabella: un esercito per riga, con le carte e i numeri."""
    from PIL import Image, ImageDraw
    groups = tab["groups"]
    cw, chh = 62, 62
    per_row = 13
    army_w = per_row * (cw + 4)
    cols = [("Attacks", 110), ("3★", 110), ("Avg %", 110), ("Avg ★", 100)]
    W = 60 + army_w + 30 + sum(w for _, w in cols) + 20
    heights = []
    for g in groups:
        lines = max(1, (len(g["shown"]) + per_row - 1) // per_row)
        heights.append(lines * (chh + 6) + 22)
    H = 130 + sum(heights) + 56
    img = Image.new("RGB", (W, H), (24, 26, 33))
    d = ImageDraw.Draw(img)
    d.text((24, 18), f"TH{th} esports war armies", font=_font(34, True), fill=(255, 255, 255))
    d.text((24, 62), f"Last {int(tab['days'])} days · {tab['n_att']} live war attacks from {tab['n_vid']} "
                     f"video{'s' if tab['n_vid'] != 1 else ''} · 3★ = 100% destruction", font=_font(19), fill=(170, 176, 190))
    x_cols = 60 + army_w + 30
    y = 104
    cx = x_cols
    for name, w in cols:
        d.text((cx + w - 10 - d.textlength(name, font=_font(18, True)), y), name, font=_font(18, True), fill=(200, 205, 215))
        cx += w
    y += 30
    for gi, (g, hh) in enumerate(zip(groups, heights)):
        if gi % 2 == 0:
            d.rectangle([10, y - 6, W - 10, y + hh - 12], fill=(31, 34, 43))
        d.text((20, y + 14), f"{gi + 1}", font=_font(26, True), fill=(255, 210, 80))
        for j, c in enumerate(g["shown"]):
            r, k = divmod(j, per_row)
            X, Y = 60 + k * (cw + 4), y + r * (chh + 6)
            img.paste(_icon(c, cw, chh), (X, Y))
            n = g["nums"].get(c)
            if n is not None and card_kind(c) not in ("hero", "pet"):
                f = _font(17, True)
                d.text((X + 3, Y + 1), f"x{n}", font=f, fill=(255, 120, 150), stroke_width=2, stroke_fill=(40, 20, 30))
        vals = [str(g["n"]), f"{g['triple']:.0f}%", f"{g['avg']:.0f}%", f"{g['avg_stars']:.1f}"]
        cx = x_cols
        for (name, w), val in zip(cols, vals):
            col = (255, 255, 255)
            if name == "3★":
                col = (90, 220, 120) if g["triple"] >= 60 else (240, 200, 80) if g["triple"] >= 35 else (240, 110, 90)
            f = _font(26, True)
            d.text((cx + w - 10 - d.textlength(val, font=f), y + 12), val, font=f, fill=col)
            cx += w
        y += hh
    note = ("Each row is one complete army (same troops, siege machine, heroes, pets and spells), "
            "read from the troop bar at the start of each live war attack.")
    d.text((24, H - 44), note, font=_font(14), fill=(120, 126, 140))
    if tab.get("n_partial"):
        d.text((24, H - 24), f"{tab['n_partial']} attacks left out because some of their cards are not recognised yet.",
               font=_font(14), fill=(120, 126, 140))
    return img


def post_table(token, channel_id, png_bytes, content):
    url = f"https://discord.com/api/v10/channels/{channel_id}/messages"
    payload = {"content": content, "allowed_mentions": {"parse": []}}
    return cb.discord_multipart("POST", url, payload, [("army_stats.png", png_bytes)],
                                headers={"Authorization": f"Bot {token}"})


def run_stats(acfg, scfg, ai, post=True, out="army_stats.png"):
    tab, why = build_table(ai, scfg)
    th = int(acfg.get("town_hall", 19))
    if not tab or not tab["groups"]:
        log(f"ℹ️  Tabella degli eserciti non ancora possibile: {why or 'pochi attacchi con esercito e risultato letti'}")
        return 0
    img = render_table(tab, th)
    img.save(out)
    log(f"🖼️  Tabella: {len(tab['groups'])} eserciti da {tab['n_att']} attacchi → {out}")
    if not post:
        return 0
    token = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
    channel = str(scfg.get("channel_id", "")).strip()
    if not token or not channel:
        log("❌ Mancano DISCORD_BOT_TOKEN o channel_id ([statistiche] in cerca_attacchi.toml)")
        return 2
    content = (f"📊 **TH{th} esports war armies** · last {int(tab['days'])} days · "
               f"{tab['n_att']} live war attacks from {tab['n_vid']} video{'s' if tab['n_vid'] != 1 else ''}")
    try:
        post_table(token, channel, Path(out).read_bytes(), content)
    except cb.DiscordError as e:
        log(f"❌ Discord non accetta il messaggio ({e}). Il bot deve poter scrivere e allegare file in quel canale.")
        return 1
    log("✅ Tabella inviata su Discord")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Statistiche degli eserciti dai video delle guerre")
    ap.add_argument("--config", default=str(BASE_DIR / "cerca_attacchi.toml"))
    ap.add_argument("--archive", default=str(BASE_DIR / "attack_index"))
    ap.add_argument("--post", action="store_true", help="invia la tabella su Discord")
    ap.add_argument("--preview", action="store_true", help="scrive solo army_stats.png")
    args = ap.parse_args()
    cfg = {}
    if Path(args.config).exists():
        with open(args.config, "rb") as f:
            cfg = tomllib.load(f)
    acfg, scfg = cfg.get("attacchi", {}), cfg.get("statistiche", {})
    ai = ca.AttackIndex(Path(args.archive))
    if args.post:
        if not scfg.get("enabled", True):
            log("ℹ️  Statistiche spente in cerca_attacchi.toml")
            return 0
        return run_stats(acfg, scfg, ai, post=True)
    if args.preview:
        return run_stats(acfg, scfg, ai, post=False)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
