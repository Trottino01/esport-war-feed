#!/usr/bin/env python3
"""
Statistiche degli eserciti — dai video delle guerre (TH19 esports)
══════════════════════════════════════════════════════════════════
Per ogni attacco in diretta trovato da cerca_attacchi.py:
  • ESERCITO: all'inizio dell'attacco, le carte della barra in basso ("Truppe disponibili"), trovata a
    partire dal pulsante "Mappa di guerra". Ogni carta si riconosce confrontandola con le carte di
    riferimento (cartella carte_barra/) e se ne legge la quantità "x3" (cifre del gioco in cifre/).
  • EQUIPAGGIAMENTI: quando nella live si tocca la "i" di un eroe si apre un riquadro con i suoi due
    equipaggiamenti; si riconoscono con le icone della cartella equipaggiamenti/.
  • RISULTATO: alla fine, il riquadro "Danno totale" sopra la scritta "Live Replay":
    percentuale (letta con tesseract) e stelle (forme bianche accanto alla percentuale).

Nella tabella ogni riga è un esercito: quelli quasi uguali stanno insieme, eroi o equipaggiamenti
diversi fanno righe diverse ([statistiche.raggruppamento] in cerca_attacchi.toml).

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
STATS_VERSION = 7                # 7: fotogrammi senza sottotitoli sopra la barra, finestra più lunga, motivi
COUNT_READER = 9               # cambia quando cambia il modo di leggere le barre salvate (si rileggono)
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


RENAMED = {"Unknown Siege C": "Log Launcher"}   # carte che prima non avevano un nome


def load_refs():
    global _REFS
    if _REFS is None:
        _REFS = {}
        for f in sorted(REF_DIR.glob("*.png")):
            img = cv2.imread(str(f))
            if img is not None:
                name = f.stem.split("__")[0]
                _REFS.setdefault(RENAMED.get(name, name), []).append(img)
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
MAX_COUNT = 99                 # due cifre (es. "x69" Barbari nei Barch); le quantità impossibili le toglie checked_count
TWO_DIGIT_MARGIN = 0.06        # seconda cifra solo se somiglia quasi quanto la prima
MIN_COUNT_SCORE = 0.45
DIGIT_INK_TOL = 60             # differenza di colore massima tra le due cifre di "x12"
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


def x_score(im, d, bx, by):
    """Quanto in alto a sinistra della carta c'è la "x" rosa delle quantità (0-1): c'è su tutte le carte di
    truppe, incantesimi e macchine d'assedio, anche grigie ("x0"), e mai sullo sfondo."""
    digits, base = _digits()
    if base is None:
        return 0.0
    x, y, w, h = int(round(d["x"] + bx)), int(round(d["y"] + by)), d["w"], d["h"]
    T = im[max(0, y - 3):max(0, y) + int(h * 0.36), max(0, x - 3):max(0, x) + int(w * 1.0)].astype(np.float32)
    xg, _ = _count_parts(round(w / 76.0, 2))
    if T.shape[0] < xg.shape[0] or T.shape[1] * 0.6 < xg.shape[1]:
        return 0.0
    return float(cv2.matchTemplate(T[:, :int(T.shape[1] * 0.6)], xg, cv2.TM_CCOEFF_NORMED).max())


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
        best = (-2.0, None, 0, None)
        for c, g in dg.items():
            ry, rx = max(0, py - 2), max(0, x0 - 2)
            R = T[ry:min(T.shape[0], py + g.shape[0] + 2), rx:min(T.shape[1], x0 + g.shape[1] + 2)]
            if R.shape[0] < g.shape[0] or R.shape[1] < g.shape[1]:
                continue
            _, v, _, (lx, ly) = cv2.minMaxLoc(cv2.matchTemplate(R, g, cv2.TM_CCOEFF_NORMED))
            if v > best[0]:
                best = (float(v), c, g.shape[1], (rx + lx, ry + ly, g))
        return best

    def ink(at):
        """Colore medio dei tratti della cifra trovata (le cifre del gioco sono tutte dello stesso colore)."""
        lx, ly, g = at
        gg = g.mean(axis=2)
        m = gg > gg.min() + 0.6 * (gg.max() - gg.min())
        return T[ly:ly + g.shape[0], lx:lx + g.shape[1]][m].mean(axis=0)
    dx0 = px + xg.shape[1] - int(round(key))             # la cifra parte subito dopo la "x"
    v1, c1, w1, at1 = best_digit(dx0)
    if c1 is None or c1 == "0" or v1 < MIN_COUNT_SCORE:
        return None, 0.0
    v2, c2, _, at2 = best_digit(dx0 + w1 - int(round(2 * key)))
    if c2 is not None and v2 > max(0.55, v1 - TWO_DIGIT_MARGIN) \
            and np.linalg.norm(ink(at1) - ink(at2)) < DIGIT_INK_TOL:   # non un pezzo del disegno della carta
        n = int(c1 + c2)
        if n <= MAX_COUNT:
            return n, (v1 + v2) / 2
    return int(c1), v1


def card_rows(cards, scale):
    """Carte divise per riga (fondo allineato), ogni riga da sinistra a destra, righe dall'alto in basso."""
    ch = CARD_H * scale
    rows = []
    for d in sorted(cards, key=lambda d: d["y"] + d["h"]):
        b = d["y"] + d["h"]
        if rows and abs(b - float(np.median([c["y"] + c["h"] for c in rows[-1]]))) <= 0.3 * ch:
            rows[-1].append(d)
        else:
            rows.append([d])
    return [sorted(r, key=lambda d: d["x"]) for r in rows]


def order_cards(cards, scale):
    return [d for r in card_rows(cards, scale) for d in r]


def same_layout(base, other):
    """Quanto le carte di un fotogramma stanno negli stessi posti del fotogramma di base (0-1)."""
    common = [d for d in other if any(b["name"] == d["name"] for b in base)]
    if not common:
        return 0.0
    ok = sum(1 for d in common if any(b["name"] == d["name"] and abs(b["x"] - d["x"]) <= 0.5 * d["w"]
                                      and abs((b["y"] + b["h"]) - (d["y"] + d["h"])) <= 0.4 * d["h"] for b in base))
    return ok / len(common)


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
    return order_cards(best, scale)


def checked_count(name, n):
    """Quantità impossibile per lo spazio dell'esercito ("x12" su una truppa da 55 posti): era "x1"."""
    if n is None or n < 10:
        return n
    k = card_kind(name)
    space = HOUSING.get(name, 1 if k == "spell" else 5)
    if (k == "spell" and n * space > MAX_SPELL_SPACE) or (k == "troop" and n * space > MAX_ARMY_SPACE) or k == "siege":
        return int(str(n)[0])
    return n


def best_count(reads):
    """Quantità di una carta dalle letture dei vari fotogrammi [(n, somiglianza)]: quella con più somiglianza
    in totale (prima dell'attacco le quantità non cambiano; dopo possono solo scendere)."""
    tot = {}
    for n, v in reads:
        if n is not None:
            tot[n] = tot.get(n, 0.0) + v
    return max(tot, key=tot.get) if tot else None


def unknown_positions(cards, scale):
    """Buchi tra due carte riconosciute nella stessa riga: carte che non sono tra quelle di riferimento.
    Ritorna la posizione di ognuna [x, y, w, h] (rispetto all'ancora, come le carte riconosciute)."""
    pitch = 36.4 * scale
    out = []
    for row in card_rows(cards, scale):
        for prev, d in zip(row, row[1:]):
            gap = d["x"] - prev["x"]
            if gap > 1.75 * pitch:
                m = int(round(gap / pitch)) - 1
                for k in range(1, m + 1):
                    x = prev["x"] + k * gap / (m + 1)
                    if any(abs(c["x"] - x) < 0.5 * c["w"] for c in row):
                        continue                         # lì c'è già una carta
                    out.append([round(float(x), 1), round(float(prev["y"]), 1), int(prev["w"]), int(prev["h"])])
    return out


def unknown_slots(cards, scale):
    return len(unknown_positions(cards, scale))


# Buchi tra le carte riconosciute: possono essere
#  • carte già usate (grigie, "x0") o eroi già schierati: si riconoscono in bianco e nero;
#  • carte vere che il bot non conosce ancora: hanno la "x" delle quantità (o sembrano un eroe/animale);
#  • niente: sfondo, sottotitoli, scritte della diretta tra due carte trovate. Non contano come carte.
GREY_SAT = 45                  # sotto questa saturazione la carta è grigia (già usata)
GREY_MIN, GREY_MARGIN = 0.75, 0.05
HERO_MIN, HERO_MARGIN = 0.66, 0.08
CARD_X_MIN = 0.62              # "x" trovata: è una carta (sullo sfondo e sui sottotitoli arriva al massimo a 0,55)
SECOND_MIN, SECOND_MARGIN = 0.60, 0.08   # carta sicuramente presente (c'è la "x"): basta meno somiglianza,
                                         # purché la prima carta stacchi bene la seconda
_GRAY_CACHE = {}


def _gray_templates(scale):
    key = round(scale, 2)
    if key not in _GRAY_CACHE:
        _GRAY_CACHE.clear()
        _GRAY_CACHE[key] = [(n, cv2.cvtColor(t.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32), w, h)
                            for n, t, w, h in _templates(scale)]
    return _GRAY_CACHE[key]


def classify_slot(bars, pos, raw=None):
    """Buco in posizione pos ([x, y, w, h] rispetto all'ancora): ("card", nome, somiglianza) se è una carta
    grigia riconosciuta, ("unknown",) se è una carta sconosciuta, ("none",) se non è una carta."""
    best, cbest, xs, sats = {}, {}, 0.0, []
    for i, (crop, an) in enumerate(bars):
        bx, by, s = an[:3]
        d = {"x": pos[0], "y": pos[1], "w": int(pos[2]), "h": int(pos[3])}
        xs = max(xs, x_score(raw[i][0] if raw else crop, d, bx, by))   # la "x" sull'immagine originale
        x, y, w, h = int(round(pos[0] + bx)), int(round(pos[1] + by)), int(pos[2]), int(pos[3])
        art = crop[max(0, y + int(h * ART_Y0)):max(0, y + int(h * ART_Y1)), max(0, x + int(w * ART_X0)):max(0, x + int(w * ART_X1))]
        if art.size:
            sats.append(float(cv2.cvtColor(art, cv2.COLOR_BGR2HSV)[..., 1].mean()))
        R = crop[max(0, y - int(0.25 * h)):y + int(1.25 * h), max(0, x - int(0.3 * w)):x + int(1.3 * w)]
        if R.size == 0:
            continue
        G = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY).astype(np.float32)
        for name, t, tw, th in _gray_templates(s):
            if t.shape[0] >= G.shape[0] or t.shape[1] >= G.shape[1]:
                continue
            v = float(cv2.matchTemplate(G, t, cv2.TM_CCOEFF_NORMED).max())
            if v > best.get(name, -1):
                best[name] = v
        C = R.astype(np.float32)
        for name, t, tw, th in _templates(s):
            if t.shape[0] >= C.shape[0] or t.shape[1] >= C.shape[1]:
                continue
            v = float(cv2.matchTemplate(C, t, cv2.TM_CCOEFF_NORMED).max())
            if v > cbest.get(name, -1):
                cbest[name] = v
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    grey = bool(sats) and float(np.mean(sats)) < GREY_SAT
    cr = sorted(cbest.items(), key=lambda kv: -kv[1])
    if xs >= CARD_X_MIN and cr and not grey:             # c'è una carta: seconda possibilità a colori
        (n1, v1), v2 = cr[0], (cr[1][1] if len(cr) > 1 else -1)
        if v1 >= SECOND_MIN and v1 - v2 >= SECOND_MARGIN:
            return ("card", n1, v1)
    if ranked and grey:
        (n1, v1), v2 = ranked[0], (ranked[1][1] if len(ranked) > 1 else -1)
        hp = card_kind(n1) in ("hero", "pet")
        if (hp and v1 >= HERO_MIN and v1 - v2 >= HERO_MARGIN) or (not hp and v1 >= GREY_MIN and v1 - v2 >= GREY_MARGIN):
            return ("card", n1, v1)
    if xs >= CARD_X_MIN:
        return ("unknown",)
    return ("none",)                                     # sfondo, scritte della diretta, sottotitoli


def check_unknowns(bars, cards, scale, raw=None):
    """Controlla i buchi tra le carte: aggiunge le carte grigie riconosciute e ritorna (carte, buchi veri)."""
    # la stessa carta può comparire al massimo due volte: la propria e quella del Castello del clan
    # (truppe e incantesimi donati hanno una carta a parte, uguale). Una terza è sicuramente sbagliata.
    seen, cards2 = {}, []
    for d in sorted(cards, key=lambda d: -d["score"]):
        if seen.get(d["name"], 0) < MAX_SAME_CARD:
            seen[d["name"]] = seen.get(d["name"], 0) + 1
            cards2.append(d)
    cards2 = order_cards(cards2, scale)
    holes, found = [], []
    for pos in unknown_positions(cards2, scale):
        r = classify_slot(bars, pos, raw)
        if r[0] == "card" and seen.get(r[1], 0) < MAX_SAME_CARD:
            seen[r[1]] = seen.get(r[1], 0) + 1
            found.append({"name": r[1], "score": round(r[2], 3), "x": pos[0], "y": pos[1], "w": int(pos[2]),
                          "h": int(pos[3]), "counts": [], "grey": True})
        elif r[0] != "none":
            holes.append(pos)
    return order_cards(cards2 + found, scale), holes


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


MIN_CARDS = 12          # carte riconosciute minime per fidarsi dell'esercito (un esercito TH19 ne ha 20-30)
MIN_TROOPS = 3          # truppe minime: una barra con soli incantesimi o eroi è letta male
LAYOUT_AGREE = 0.7      # fotogrammi dello stesso attacco: almeno il 70% delle carte comuni nello stesso posto
MAX_ARMY_SPACE = 400    # una quantità che supera lo spazio dell'esercito è letta male (es. "x12" invece di "x1")
MAX_SPELL_SPACE = 14
SUB_INPAINT = 0.01      # scritte su più dell'1% della barra: si tolgono prima di riconoscere le carte
SUB_STEP = 0.004        # differenza di copertura delle scritte che conta (0,4% della barra)
SUB_SPACING = 6         # secondi tra i fotogrammi scelti: le scritte della diretta cambiano
MAX_SAME_CARD = 2       # la stessa carta due volte: propria + del Castello del clan
LATE_MATCH = 0.75       # barra vista tardi: almeno il 75% delle truppe uguali a quelle di una riga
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
    h = hashlib.sha1(f"conteggi{COUNT_READER};equip{EQUIP_READER};".encode())
    for d in (REF_DIR, DIGIT_DIR, EQUIP_DIR):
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


def subtitle_cover(im, anchor):
    """Quanta parte della barra è coperta da scritte della diretta (sottotitoli bianchi bordati di rosa/rosso,
    come nelle live di PLACEBO): pixel bianchi vicini a pixel rosa. Serve solo a confrontare i fotogrammi
    dello stesso attacco (le carte sono le stesse, cambiano solo le scritte)."""
    crop, _ = bar_crop(im, anchor)
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    pink = (((h >= 140) | (h <= 6)) & (sat > 80) & (v > 150)).astype(np.uint8)
    white = (sat < 45) & (v > 225)
    near_pink = cv2.dilate(pink, np.ones((5, 5), np.uint8)) > 0
    return float((white & near_pink).mean())


def remove_subtitles(crop):
    """Toglie dalla barra le scritte della diretta (bianche bordate di rosa) ricostruendo lo sfondo intorno:
    le carte sotto le scritte tornano riconoscibili. La "x" delle quantità (rosa senza bianco) resta."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    pink = (((h >= 140) | (h <= 6)) & (sat > 80) & (v > 120)).astype(np.uint8)
    white = ((sat < 60) & (v > 200)).astype(np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    m = ((white & cv2.dilate(pink, k5)) | (pink & cv2.dilate(white, k5))).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    if m.mean() < SUB_INPAINT:
        return crop
    return cv2.inpaint(crop, m, 3, cv2.INPAINT_TELEA)


def pick_army_frames(cand, n):
    """I fotogrammi migliori per leggere l'esercito: prima quelli con meno scritte sopra la barra, poi i più
    colorati (truppe non ancora usate), ad almeno SUB_SPACING secondi l'uno dall'altro (le scritte cambiano)."""
    if not cand:
        return []
    low = min(c[4] for c in cand)
    ranked = sorted(cand, key=lambda c: (round((c[4] - low) / SUB_STEP), -c[0], c[1]))
    out = []
    for c in ranked:
        if all(abs(c[1] - o[1]) >= SUB_SPACING for o in out):
            out.append(c)
        if len(out) == n:
            break
    for c in ranked:                                     # pochi fotogrammi: si accettano anche quelli vicini
        if len(out) == n:
            break
        if c not in out:
            out.append(c)
    return out


GREY_GAP = 15                  # una carta grigia non è la carta colorata più simile (es. letta come Heal Spell)
_REF_SAT = {}


def _art_sat(img, d, bx, by):
    """Saturazione media del disegno della carta d (posizione relativa all'ancora bx, by)."""
    x, y, w, h = int(round(d["x"] + bx)), int(round(d["y"] + by)), d["w"], d["h"]
    art = img[max(0, y + int(h * ART_Y0)):max(0, y + int(h * ART_Y1)), max(0, x + int(w * ART_X0)):max(0, x + int(w * ART_X1))]
    return float(cv2.cvtColor(art, cv2.COLOR_BGR2HSV)[..., 1].mean()) if art.size else 0.0


def _ref_sat(name):
    """Saturazione del disegno della carta di riferimento meno colorata con quel nome."""
    if name not in _REF_SAT:
        vals = []
        for img in load_refs().get(name, []):
            h, w = img.shape[:2]
            vals.append(_art_sat(img, {"x": 0, "y": 0, "w": w, "h": h}, 0, 0))
        _REF_SAT[name] = min(vals) if vals else 0.0
    return _REF_SAT[name]


def drop_unavailable(raw, clean, cards):
    """Toglie le carte grigie senza la "x" della quantità (truppe o incantesimi che in quell'attacco non si
    possono usare, es. la carta grigia in fondo agli incantesimi negli eserciti di Super Bowler): il disegno
    colorato più simile non è quello giusto, e quella carta non fa parte dell'esercito."""
    out = []
    for d in cards:
        if card_kind(d["name"]) not in ("hero", "pet"):
            sat = max((_art_sat(c, d, an[0], an[1]) for c, an in clean), default=255.0)
            xs = max((x_score(c, d, an[0], an[1]) for c, an in raw), default=1.0)
            if sat < GREY_SAT and _ref_sat(d["name"]) - sat > GREY_GAP and xs < CARD_X_MIN:
                continue
        out.append(d)
    return out


def recognise(ai, skey, bars):
    """Carte dell'esercito dalle barre ritagliate [(ritaglio, ancora)]: salva nomi, buchi e il foglio di controllo."""
    sg = ai.meta["segments"][skey]
    if not bars:
        return
    clean = [(remove_subtitles(crop), an) for crop, an in bars]   # senza sottotitoli sopra le carte
    dets = [detect_cards(crop, an) for crop, an in clean]
    # la barra può essere disposta diversamente nei vari fotogrammi (carte su una o due righe, spostate):
    # si parte dal fotogramma con più carte e si uniscono solo quelli con la stessa disposizione
    base = max(range(len(dets)), key=lambda i: (len(dets[i]), -i))
    keep = [base] + [i for i in range(len(dets)) if i != base and same_layout(dets[base], dets[i]) >= LAYOUT_AGREE]
    bars, clean, dets = [bars[i] for i in keep], [clean[i] for i in keep], [dets[i] for i in keep]
    sg["base_bar"] = base
    for (crop, an), ds in zip(bars, dets):               # quantità lette in ogni fotogramma
        for d in ds:
            d["counts"] = [read_count(crop, d, an[0], an[1])] if card_kind(d["name"]) not in ("hero", "pet") else []
    s = bars[0][1][2]
    cards = drop_unavailable(bars, clean, merge_detections(dets, s))
    sg["refs"] = refs_version()
    cards, holes = check_unknowns(clean, cards, s, raw=bars) if len(cards) >= MIN_CARDS else (cards, [])
    n_troops = sum(1 for d in cards if card_kind(d["name"]) == "troop")
    n_heroes = sum(1 for d in cards if card_kind(d["name"]) == "hero")
    if len(cards) < MIN_CARDS or n_troops < MIN_TROOPS or n_heroes < 1:
        sg["cards"], sg["unknown"], sg["counts"], sg["unk_at"] = None, None, None, []
    else:
        sg["cards"] = [d["name"] for d in cards]
        sg["unk_at"] = holes
        sg["unknown"] = len(holes)
        sg["counts"] = [checked_count(d["name"], best_count(d.get("counts", []))) for d in cards]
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
    for ux, uy, uw, uh in sg.get("unk_at") or []:      # carte non riconosciute: riquadro rosso
        X, Y = int((ux + bx) * 1.5), int((uy + by) * 1.5)
        cv2.rectangle(vis, (X, Y), (X + int(uw * 1.5), Y + int(uh * 1.5)), (0, 0, 255), 2)
        cv2.putText(vis, "?", (X + 4, Y + int(uh * 1.5) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    vis = cv2.copyMakeBorder(vis, 0, 14, 0, 0, cv2.BORDER_CONSTANT)
    (ai.root / "armies").mkdir(exist_ok=True)
    cv2.imwrite(str(ai.root / "armies" / f"{skey}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    ai.changed = True


def refresh_pending(ai, days=None):
    """Attacchi con la barra salvata non ancora riletti con le carte di riferimento attuali
    (solo quelli degli ultimi `days` giorni, se indicato)."""
    ver = refs_version()
    vids = ai.meta["videos"]
    return sum(1 for sg in ai.meta["segments"].values() if sg.get("bars") and sg.get("refs") != ver
               and (not days or video_recent(vids.get(sg.get("video"), {}), days)))


def refresh_cards(ai, deadline=None):
    """Riconosce di nuovo le carte degli attacchi già letti quando le carte di riferimento sono cambiate
    (dalle barre salvate, senza riscaricare i video). Ritorna quanti attacchi ha aggiornato."""
    ver = refs_version()
    vids = ai.meta["videos"]
    todo = sorted((k for k, sg in ai.meta["segments"].items() if sg.get("bars") and sg.get("refs") != ver),
                  key=lambda k: -video_date(vids.get(ai.meta["segments"][k].get("video"), {})))   # i più recenti prima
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
        if sg.get("eq_strips"):
            recognise_equip(ai, k)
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
    cand, n_live, sample = [], 0, None
    for t, im in _grab_all(src, headers, [t for t in (t0 + d for d in range(-45, 9, 3)) if lo < t < hi and t >= 0]):
        if sample is None or t <= t0:
            sample = im                                  # per il foglio di controllo se la barra non si trova
        if ca.live_label_box(im) is None:
            continue
        n_live += 1
        sample = im
        anchor = find_bar(im)
        if anchor is None:
            continue
        cand.append((_colorfulness(im, anchor), t, im, anchor, subtitle_cover(im, anchor)))
    if not cand:
        info["army_why"] = "no live frame" if n_live == 0 else "bar not found"
        if sample is not None:
            (ai.root / "armies").mkdir(exist_ok=True)
            small = cv2.resize(sample, (640, int(sample.shape[0] * 640 / sample.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(ai.root / "armies" / f"{skey}_nobar.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if cand:
        # l'ancora giusta è quella trovata più volte (un riquadro aperto sopra il pulsante "Mappa di guerra"
        # può far trovare un'ancora sbagliata in qualche fotogramma); a parità, la più somigliante
        same = lambda a, b: abs(a[2] - b[2]) <= 0.03 and abs(a[0] - b[0]) <= 6 * a[2] and abs(a[1] - b[1]) <= 6 * a[2]
        anchor = max((c[3] for c in cand), key=lambda a: (sum(1 for c in cand if same(a, c[3])), a[3]))
        cand = [c for c in cand if same(anchor, c[3])]
        cand = pick_army_frames(cand, ARMY_FRAMES)       # pochi sottotitoli, colori pieni, momenti diversi
        bars = []
        for _, t, im, an, _ in cand:                     # stessa inquadratura della barra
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
        # equipaggiamenti: il riquadro che si apre toccando la "i" di un eroe, durante la ricognizione
        try:
            scan_equipment(ai, skey, src, headers, max(lo + 1, t0 - 30, 0), min(hi, t0 + 40), anchor)
        except Exception as e:
            log(f"⚠️  equipaggiamenti di {skey}: {e}")
        if not sg.get("cards"):
            sg["army_why"] = "too few cards"
        info = {k: sg.get(k) for k in ("army_t", "army_how", "bars", "cards", "unknown", "refs", "counts", "unk_at",
                                       "base_bar", "army_why", "eq_strips", "equip", "pct", "stars")}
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


def _equip_panel(ai, skey):
    """Riquadri degli equipaggiamenti visti nell'attacco, con i nomi riconosciuti (per il foglio di controllo)."""
    sg = ai.meta["segments"][skey]
    rows = []
    for i in range(len(sg.get("eq_strips") or [])):
        strip = cv2.imread(str(ai.root / "armies" / f"{skey}_eq{i}.jpg"))
        if strip is None:
            continue
        S = strip.shape[0]
        hero, found, vals = read_popup(strip)
        hero = hero or "?"
        names = [f"{e} {v:.2f}" for e, v in zip(found, vals)]
        lab = np.zeros((S, 230, 3), np.uint8)
        cv2.putText(lab, hero[:22], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        for j, n in enumerate(names):
            cv2.putText(lab, n[:26], (6, 40 + 20 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        rows.append(np.hstack([strip, lab]))
    if not rows:
        return None
    H = max(r.shape[0] for r in rows)                    # gli eroi uno accanto all'altro
    return np.hstack([cv2.copyMakeBorder(r, 0, H - r.shape[0], 0, 8, cv2.BORDER_CONSTANT) for r in rows])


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
        body = np.hstack([army, np.zeros((army.shape[0], 10, 3), np.uint8), end])
        eqp = _equip_panel(ai, k)                        # sotto: gli equipaggiamenti visti
        if eqp is not None:
            W0 = max(body.shape[1], eqp.shape[1])
            body = np.vstack([cv2.copyMakeBorder(body, 0, 4, 0, W0 - body.shape[1], cv2.BORDER_CONSTANT),
                              cv2.copyMakeBorder(eqp, 0, 0, 0, W0 - eqp.shape[1], cv2.BORDER_CONSTANT)])
        head = np.zeros((26, body.shape[1], 3), np.uint8)
        cv2.putText(head, f"{ca.hms(sg['t0'])}  -> {res}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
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


# ═════════════════════════════ Equipaggiamenti degli eroi ═════════════════════════════
# Nella barra non si vedono. Si vedono solo quando chi guarda la guerra tocca la "i" di un eroe (di solito
# durante i 30 secondi di ricognizione): sopra la carta si apre un riquadro bianco con le due icone degli
# equipaggiamenti. Il bot guarda i fotogrammi prima dell'attacco 8 volte al secondo, cerca quel riquadro e
# confronta le icone con quelle della cartella equipaggiamenti/:
#  • "<Eroe>__<Equipaggiamento>.png": il disegno del fan kit di Supercell, con lo sfondo trasparente.
#    Nel gioco lo stesso disegno sta su un quadrato viola (epico) o azzurro (comune), più piccolo e spesso
#    inclinato: il bot lo prova in 3 grandezze e 3 inclinazioni, sopra il colore di sfondo dell'icona vista.
#  • "<Eroe>__<Equipaggiamento>__live.png" (facoltativo): un'icona ritagliata da una diretta, così com'è.
#    Serve quando il disegno del fan kit è diverso da quello del gioco (es. Magic Mirror).
# Le due icone di un riquadro sono dello stesso eroe: si sceglie l'eroe che spiega meglio tutte e due.
# Gli attacchi in cui nessuno ha toccato la "i" restano con l'equipaggiamento sconosciuto.

EQUIP_DIR = BASE_DIR / "equipaggiamenti"
POP_W, POP_H = 200, 123          # riquadro bianco con la punta, a scala 1 (fotogramma largo 1280)
EQ_SLOTS = ((21.5, 20.0), (103.5, 20.0))   # angolo in alto a sinistra delle due icone nel riquadro
EQ_SIZE = 76                     # lato delle icone nel riquadro
EQ_PAD = 4                       # margine intorno all'icona ritagliata (l'icona può essere spostata di poco)
EQUIP_FPS = 8                    # fotogrammi al secondo guardati: il riquadro a volte resta aperto solo 1/4 di secondo
EQ_W = 56                        # lato a cui si riporta l'icona per il confronto (più piccolo = più veloce)
EQ_BADGE = (0.04, 0.68, 0.33, 0.94)   # dove sta il numero del livello nell'icona (x0, y0, x1, y1 in frazioni)
EQ_SCALES = (0.8, 0.9, 1.0)      # grandezze del disegno provate, rispetto al lato dell'icona
EQ_ANGLES = (-30, 0, 30)         # inclinazioni del disegno provate (gradi)
MIN_EQUIP_SCORE = 0.50           # somiglianza minima per riconoscere un'icona
EQUIP_MARGIN = 0.05              # distacco minimo dal secondo equipaggiamento più simile (dello stesso eroe)
EQUIP_READER = 2                 # cambia quando cambia il modo di riconoscere le icone: si rileggono le strisce salvate
EQ_TILE = (70, 56, 52)           # sfondo (BGR) dei disegni nella tabella
_EQUIPS = None
_EQ_TPL = None


def load_equips():
    """[(eroe, equipaggiamento, immagine)] dalla cartella equipaggiamenti/: disegni con trasparenza (4 canali)
    o icone prese dalle dirette (3 canali)."""
    global _EQUIPS
    if _EQUIPS is None:
        _EQUIPS = []
        if EQUIP_DIR.exists():
            for f in sorted(EQUIP_DIR.glob("*.png")):
                parts = f.stem.split("__")
                img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
                if len(parts) < 2 or img is None:
                    continue
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                if img.shape[2] == 4 and img[..., 3].min() == 255:
                    img = img[..., :3]                       # "trasparenza" tutta piena: è un'icona normale
                _EQUIPS.append((parts[0], parts[1], img))
    return _EQUIPS


def equip_icon(hero, equip):
    """Icona per la tabella: il disegno del fan kit su un quadrato scuro, o se manca l'icona presa da una diretta."""
    live = None
    for h, e, img in load_equips():
        if h != hero or e != equip:
            continue
        if img.shape[2] == 3:
            live = img
            continue
        side = 101
        tile = np.full((side, side, 3), EQ_TILE, np.float32)
        f = 0.86 * side / max(img.shape[:2])
        a = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32)
        y, x = (side - a.shape[0]) // 2, (side - a.shape[1]) // 2
        al = a[..., 3:] / 255.0
        tile[y:y + a.shape[0], x:x + a.shape[1]] = a[..., :3] * al + tile[y:y + a.shape[0], x:x + a.shape[1]] * (1 - al)
        return tile.astype(np.uint8)
    return live


def find_popups(im, anchor):
    """Riquadri bianchi degli equipaggiamenti vicino alla barra: [(x, y, k, area)], k = scala del riquadro.
    Il riquadro può essere scurito in basso dalla fascia scura dietro la barra: basta la parte alta bianca."""
    bx, by, s = anchor[:3]
    y0 = max(0, int(by - 260 * s))
    y1 = min(im.shape[0], int(by + 90 * s))
    if y1 - y0 < 40:
        return []
    hsv = cv2.cvtColor(im[y0:y1], cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < 30) & (hsv[..., 2] > 215)).astype(np.uint8)
    n, lab, stt, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for k in range(1, n):
        x, y, w, h, a = (int(v) for v in stt[k])
        if not (0.85 * POP_W * s <= w <= 1.15 * POP_W * s and 0.45 * POP_H * s <= h <= 1.15 * POP_H * s):
            continue
        if a < 0.3 * w * h:
            continue
        top = (lab[y + 2, x:x + w] == k).mean()          # bordo in alto dritto e pieno
        if top < 0.75:
            continue
        out.append((x, y0 + y, w / POP_W, a))
    return out


def equip_crops(im, pop):
    """Le due icone del riquadro (con EQ_PAD px di margine)."""
    x, y, k = pop[:3]
    out = []
    for ox, oy in EQ_SLOTS:
        X, Y = int(round(x + ox * k)) - EQ_PAD, int(round(y + oy * k)) - EQ_PAD
        S = int(round(EQ_SIZE * k)) + 2 * EQ_PAD
        if X < 0 or Y < 0 or X + S > im.shape[1] or Y + S > im.shape[0]:
            continue
        out.append(im[Y:Y + S, X:X + S].copy())
    return out


def _rotate(img, ang):
    """Disegno (con trasparenza) inclinato di `ang` gradi, ritagliato attorno al disegno."""
    if ang:
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        M[0, 2] += nw / 2 - w / 2
        M[1, 2] += nh / 2 - h / 2
        img = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    ys, xs = np.nonzero(img[..., 3] > 30)
    if not len(ys):
        return img
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _eq_prep(crop, pad):
    """Icona riportata a EQ_W px di lato (più il margine), colore di sfondo stimato dagli angoli,
    numero del livello coperto con lo sfondo (non deve contare nel confronto)."""
    S = crop.shape[0] - 2 * pad
    k = EQ_W / S
    c = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32)
    p = (c.shape[0] - EQ_W) / 2

    def box(x0, y0, x1, y1):
        return int(p + y0 * EQ_W), int(p + y1 * EQ_W), int(p + x0 * EQ_W), int(p + x1 * EQ_W)

    pts = []
    for r in ((0.08, 0.08, 0.2, 0.2), (0.8, 0.08, 0.92, 0.2), (0.8, 0.8, 0.92, 0.92), (0.4, 0.84, 0.6, 0.92)):
        y0, y1, x0, x1 = box(*r)
        pts.append(np.median(c[y0:y1, x0:x1].reshape(-1, 3), axis=0))
    bg = np.median(np.array(pts), axis=0).astype(np.float32)   # il disegno può coprire un angolo, non tre
    y0, y1, x0, x1 = box(*EQ_BADGE)
    c[y0:y1, x0:x1] = bg
    return c, bg


def _equip_templates():
    """[(eroe, equipaggiamento, colori, trasparenza o None)] pronti per il confronto."""
    global _EQ_TPL
    if _EQ_TPL is None:
        out = []
        for hero, eq, img in load_equips():
            if img.shape[2] == 4:                            # disegno: varie grandezze e inclinazioni
                for ang in EQ_ANGLES:
                    r = _rotate(img, ang)
                    for sc in EQ_SCALES:
                        f = sc * EQ_W / max(r.shape[:2])
                        t = cv2.resize(r, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32)
                        out.append((hero, eq, t[..., :3], t[..., 3:] / 255.0))
            else:                                            # icona da una diretta: senza il bordo, può scorrere un po'
                c, _ = _eq_prep(img, 0)
                m = max(1, int(round(EQ_W * 0.05)))
                out.append((hero, eq, np.ascontiguousarray(c[m:-m, m:-m]), None))
        _EQ_TPL = out
    return _EQ_TPL


def equip_scores(crop):
    """Somiglianza dell'icona ritagliata (con EQ_PAD di margine) con ogni equipaggiamento: {(eroe, equip): valore}."""
    if crop.shape[0] - 2 * EQ_PAD < 12 or not load_equips():
        return {}
    c, bg = _eq_prep(crop, EQ_PAD)
    best = {}
    for hero, eq, rgb, a in _equip_templates():
        t = rgb if a is None else rgb * a + bg * (1 - a)       # il disegno sopra lo sfondo dell'icona vista
        if t.shape[0] > c.shape[0] or t.shape[1] > c.shape[1]:
            continue
        r = cv2.matchTemplate(c, t.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        v = float(np.nan_to_num(r, nan=-1.0, posinf=-1.0, neginf=-1.0).max())
        if v > best.get((hero, eq), -2.0):
            best[(hero, eq)] = v
    return best


def read_popup(strip):
    """Le icone di un riquadro, tutte dello stesso eroe: (eroe o None, [equipaggiamento o "?"], [somiglianza])."""
    S = strip.shape[0]
    n = strip.shape[1] // S if S else 0
    scores = [equip_scores(strip[:, j * S:(j + 1) * S]) for j in range(n)]
    names, vals = ["?"] * n, [0.0] * n

    def best_of(sc, hero):
        return max((v for (h, _), v in sc.items() if h == hero), default=0.0)

    heroes = sorted({h for sc in scores for h, _ in sc}, key=lambda h: -sum(best_of(sc, h) for sc in scores))
    if not heroes:
        return None, names, vals
    hero = heroes[0]
    lead = sum(best_of(sc, hero) for sc in scores) - (sum(best_of(sc, heroes[1]) for sc in scores) if len(heroes) > 1 else 0)
    if max(best_of(sc, hero) for sc in scores) < MIN_EQUIP_SCORE or lead < EQUIP_MARGIN:
        return None, names, [max(sc.values(), default=0.0) for sc in scores]
    used = set()
    for j in sorted(range(n), key=lambda j: -best_of(scores[j], hero)):   # prima l'icona più sicura
        cand = sorted(((v, e) for (h, e), v in scores[j].items() if h == hero and e not in used), reverse=True)
        if not cand:
            continue
        v1, e1 = cand[0]
        v2 = cand[1][0] if len(cand) > 1 else -1.0
        vals[j] = v1
        if v1 >= MIN_EQUIP_SCORE and v1 - v2 >= EQUIP_MARGIN:
            names[j] = e1
            used.add(e1)                                     # due icone dello stesso eroe non sono mai uguali
    return hero, names, vals


def match_equip(crop):
    """(eroe, equipaggiamento, somiglianza) per un'icona da sola, o (None, None, somiglianza) se incerta."""
    hero, names, vals = read_popup(crop)
    if hero and names and names[0] != "?":
        return hero, names[0], vals[0]
    return None, None, (vals[0] if vals else 0.0)


def _grab_span(src, headers, ta, tb, fps):
    """Fotogrammi da ta a tb, `fps` al secondo, con un solo ffmpeg (più veloce di un salto per fotogramma)."""
    if tb <= ta:
        return
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{max(0.0, ta):.2f}"]
    if headers:
        cmd += ["-headers", "".join(f"{k}: {v}\r\n" for k, v in headers.items())]
    cmd += ["-i", src, "-t", f"{tb - max(0.0, ta):.2f}", "-vf", f"fps={fps},scale=-2:'min({ca.FRAME_H},ih)'",
            "-f", "image2pipe", "-vcodec", "bmp", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    i = 0
    try:
        while True:
            head = p.stdout.read(6)
            if len(head) < 6 or head[:2] != b"BM":
                break
            size = int.from_bytes(head[2:6], "little")
            rest = p.stdout.read(size - 6)
            if len(rest) < size - 6:
                break
            img = cv2.imdecode(np.frombuffer(head + rest, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                yield max(0.0, ta) + i / fps, norm(img)
            i += 1
    finally:
        p.kill()
        p.wait()


def scan_equipment(ai, skey, src, headers, ta, tb, anchor):
    """Cerca i riquadri degli equipaggiamenti tra ta e tb e salva le icone (una striscia per eroe)."""
    seen = {}                                            # posizione del riquadro -> (area, icone)
    for t, im in _grab_span(src, headers, ta, tb, EQUIP_FPS):
        for pop in find_popups(im, anchor):
            crops = equip_crops(im, pop)
            if not crops:
                continue
            key = int(round((pop[0] + POP_W * pop[2] / 2) / (20 * anchor[2])))   # carta sotto la punta
            if key not in seen or pop[3] > seen[key][0]:  # il fotogramma col riquadro più bianco (non a metà)
                seen[key] = (pop[3], crops, t)
    sg = ai.meta["segments"][skey]
    (ai.root / "armies").mkdir(exist_ok=True)
    strips = []
    for i, (key, (_, crops, t)) in enumerate(sorted(seen.items())):
        S = max(c.shape[0] for c in crops)
        strip = np.hstack([cv2.resize(c, (S, S)) for c in crops])
        cv2.imwrite(str(ai.root / "armies" / f"{skey}_eq{i}.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 92])
        strips.append(int(t))
    sg["eq_strips"] = strips
    recognise_equip(ai, skey)


def recognise_equip(ai, skey):
    """Equipaggiamenti dalle strisce salvate: sg["equip"] = {eroe: [equipaggiamento, ...]}."""
    sg = ai.meta["segments"][skey]
    equip = {}
    for i in range(len(sg.get("eq_strips") or [])):
        strip = cv2.imread(str(ai.root / "armies" / f"{skey}_eq{i}.jpg"))
        if strip is None:
            continue
        hero, names, _ = read_popup(strip)
        if hero:
            equip[hero] = sorted(names)                      # "?" = icona non riconosciuta
    sg["equip"] = equip
    ai.changed = True


# ═════════════════════════════ Tabella ═════════════════════════════

def video_date(v):
    """Data del video (quella di YouTube se c'è, altrimenti quando è entrato nell'archivio)."""
    when = v.get("added", time.time())
    if v.get("date"):
        try:
            when = time.mktime(time.strptime(v["date"], "%Y%m%d"))
        except ValueError:
            pass
    return when


def video_recent(v, days):
    """Video degli ultimi `days` giorni: solo questi vale la pena di riscaricare per rileggere gli eserciti."""
    return not days or time.time() - video_date(v) <= days * 86400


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
        if not video_recent(v, days):
            continue
        counts = {}
        for c, n in zip(sg["cards"], sg.get("counts") or [None] * len(sg["cards"])):
            if c not in counts:
                counts[c] = n
            elif n is not None:                          # stessa carta del Castello del clan: si somma
                counts[c] = (counts[c] or 0) + n
        cards = list(counts)                             # senza doppioni, nell'ordine della barra
        troops = [c for c in cards if card_kind(c) == "troop"]
        late = bool(troops) and sum(1 for c in troops if counts[c] is None) >= 0.5 * len(troops)
        heroes = {c for c in cards if card_kind(c) == "hero"}
        equip = {h: e for h, e in (sg.get("equip") or {}).items() if h in heroes}
        out.append({"key": k, "video": sg["video"], "pct": sg["pct"], "stars": sg.get("stars"), "cards": cards,
                    "counts": counts, "unknown": sg.get("unknown") or 0, "equip": equip, "late": late})
    return out


# ── Lo stesso attacco in più dirette ──
# Una partita di torneo la trasmettono spesso più canali (caster in lingue diverse). Due attacchi sono lo
# stesso se hanno lo stesso risultato (stelle e %), quasi le stesse carte e la stessa base sotto attacco, e:
#  • se di tutte e due le dirette si sa quando sono iniziate: sono avvenuti alla stessa ora (al massimo
#    DUP_WINDOW di differenza, per i ritardi delle dirette). Qui le carte possono differire di DUP_CARDS
#    (una carta letta male in una delle due dirette);
#  • se no: video a non più di DUP_DAYS giorni di distanza e carte identiche. Se uno dei due è un video
#    montato e caricato dopo (non una diretta, es. Lexnos o Ace), la distanza può arrivare a DUP_DAYS_UPLOAD.
# Resta l'attacco letto meglio, gli altri si tolgono.
DUP_DAYS = 3                 # video della stessa guerra: al massimo a tanti giorni di distanza
DUP_DAYS_UPLOAD = 21         # ...se uno dei due è un video montato e caricato dopo la partita
DUP_BASE = 25                # somiglianza minima delle basi (cerca_base.score) per dire "stessa base"
DUP_WINDOW = 20 * 60         # secondi: lo stesso attacco visto in due dirette, a quest'ora di distanza al massimo
DUP_CARDS = 2                # carte diverse ammesse tra le due letture dello stesso attacco (con l'ora nota)
_dup_scores = {}             # punteggi già calcolati (la tabella si costruisce più volte nello stesso giro)


def _seg_feats(ai, skey, cache):
    if skey not in cache:
        cache[skey] = None
        p = ai.root / "feats" / f"{skey}.npz"
        if p.exists():
            try:
                z = np.load(p)
                cache[skey] = (z["p"], z["d"], z["s"].astype(np.float32))
            except Exception:
                pass
    return cache[skey]


def _attack_clock(ai, a):
    """Ora vera dell'attacco (inizio della diretta + minuto del video), o None se non si sa."""
    start = ai.meta["videos"].get(a["video"], {}).get("start")
    t0 = ai.meta["segments"].get(a["key"], {}).get("t0")
    return start + t0 if start and t0 is not None else None


def drop_duplicates(ai, atts):
    """Toglie gli attacchi visti in più dirette. Restituisce (attacchi, quanti tolti)."""
    vids = ai.meta["videos"]
    groups = {}
    for a in atts:
        groups.setdefault((a["stars"], a["pct"]), []).append(a)
    cache, drop = {}, set()
    for G in groups.values():
        if len(G) < 2:
            continue
        # resta il più completo: barra vista in tempo, nessuna carta sconosciuta, più quantità lette
        G.sort(key=lambda a: (a["late"], a["unknown"], -sum(1 for n in a["counts"].values() if n is not None)))
        kept = []
        for a in G:
            ca, da = _attack_clock(ai, a), video_date(vids.get(a["video"], {}))
            for b in kept:
                if a["video"] == b["video"]:
                    continue                             # nella stessa diretta lo stesso attacco non torna
                cb_ = _attack_clock(ai, b)
                diff = len(set(a["cards"]) ^ set(b["cards"]))
                if ca is not None and cb_ is not None:
                    if abs(ca - cb_) > DUP_WINDOW or diff > DUP_CARDS:
                        continue
                else:
                    vb = vids.get(b["video"], {})
                    upload = vids.get(a["video"], {}).get("start", "?") is None or vb.get("start", "?") is None
                    if diff or abs(da - video_date(vb)) > (DUP_DAYS_UPLOAD if upload else DUP_DAYS) * 86400:
                        continue
                pair = (a["key"], b["key"]) if a["key"] < b["key"] else (b["key"], a["key"])
                if pair not in _dup_scores:
                    fa, fb = _seg_feats(ai, a["key"], cache), _seg_feats(ai, b["key"], cache)
                    try:
                        _dup_scores[pair] = cb.score(fa, fb, fast=True)[0] if fa is not None and fb is not None else 0
                    except Exception:
                        _dup_scores[pair] = 0
                if _dup_scores[pair] >= DUP_BASE:
                    drop.add(a["key"])
                    break
            else:
                kept.append(a)
    return [a for a in atts if a["key"] not in drop], len(drop)


def funnel(ai, days):
    """Quanti attacchi in diretta degli ultimi giorni arrivano a ogni passo, in tutto e per video."""
    tot, per = {}, {}
    steps = ("live attacks", "army read", "result read", "army and result")
    for k, sg in ai.meta["segments"].items():
        v = ai.meta["videos"].get(sg.get("video"), {})
        if v.get("status") != "done" or not video_recent(v, days):
            continue
        army = bool(sg.get("cards")) and len(sg["cards"]) >= MIN_CARDS
        res = sg.get("pct") is not None and sg["pct"] >= MIN_FINAL_PCT
        row = per.setdefault(sg["video"], dict.fromkeys(steps, 0))
        for name, ok in zip(steps, (True, army, res, army and res)):
            if ok:
                row[name] += 1
                tot[name] = tot.get(name, 0) + 1
    return tot, per


KIND_ORDER = {"troop": 0, "siege": 1, "hero": 2, "pet": 2, "spell": 3}

# ── Eserciti quasi uguali nella stessa riga ──
# Ogni differenza tra due eserciti vale dei punti; da 1 punto in su sono eserciti diversi.
#  • truppe: quanto spazio dell'esercito cambia (un arciere in più non conta quasi niente, cinque super
#    bowler sì); • incantesimi: quanto spazio degli incantesimi cambia; • macchina d'assedio e animali:
#    punti fissi; • eroi: punti per ogni eroe diverso; • equipaggiamenti: punti per ognuno
#    diverso (di base 1 = sempre eserciti diversi). Tutto si può cambiare in [statistiche.raggruppamento].
GROUPING = {"truppe": 0.10, "incantesimi": 0.25, "assedio": 0.6, "animali": 0.3, "eroi": 0.8, "equipaggiamento": 1.0,
            "quota_principale": 0.12, "principali": 0.35}
GROUPING_MODE = "principali"   # "principali": truppe principali + eroi; "esercito": tutto l'esercito
# Truppe di supporto: accompagnano l'esercito (curano, aprono, proteggono) ma non dicono che esercito è.
# Non contano per le truppe principali (peso 0), salvo un peso diverso in [statistiche.raggruppamento.peso].
SUPPORT_TROOPS = {"Healer": 0.0, "Healer Squad": 0.0, "Apprentice Warden": 0.0, "Headhunter": 0.0, "Ice Golem": 0.0}
MAIN_AGREE = 0.6               # una riga vale se almeno una truppa principale c'è nel 60% dei suoi attacchi
HOUSING = {                      # spazio nell'esercito (TH19, novembre 2026)
    "Barbarian": 1, "Archer": 1, "Giant": 5, "Goblin": 1, "Wall Breaker": 2, "Balloon": 5, "Wizard": 4,
    "Healer": 14, "Dragon": 20, "P.E.K.K.A": 25, "Baby Dragon": 10, "Miner": 6, "Electro Dragon": 30, "Yeti": 18,
    "Dragon Rider": 25, "Electro Titan": 32, "Root Rider": 20, "Throwers": 16, "Meteor Golem": 40, "Ruin Witch": 26,
    "Minion": 2, "Hog Rider": 5, "Valkyrie": 8, "Golem": 30, "Witch": 12, "Lava Hound": 30, "Bowler": 6,
    "Ice Golem": 15, "Headhunter": 6, "Apprentice Warden": 20, "Druid": 16, "Furnace": 18,
    "Super Barbarian": 5, "Super Archer": 12, "Super Giant": 10, "Sneaky Goblin": 3, "Super Wall Breaker": 8,
    "Rocket Balloon": 8, "Super Wizard": 10, "Super Dragon": 40, "Inferno Dragon": 15, "Super Minion": 12,
    "Super Valkyrie": 20, "Super Witch": 40, "Ice Hound": 40, "Super Bowler": 30, "Super Miner": 24,
    "Super Hog Rider": 12, "Super Yeti": 35,
    "Barch Squad": 15, "Giant Wizard Squad": 25, "Wall Breaker Squad": 8, "Minion Squad": 12, "Balloon Squad": 16,
    "Golem Witch Squad": 55, "Hog Rider Squad": 30, "Miner Squad": 48, "Healer Squad": 70, "Pekka Titan Squad": 46,
    "Dragons Squad": 85, "Baby Dragon Squad": 26,
    "Lightning Spell": 1, "Heal Spell": 2, "Rage Spell": 2, "Jump Spell": 2, "Freeze Spell": 1, "Clone Spell": 3,
    "Invisibility Spell": 1, "Recall Spell": 2, "Revive Spell": 2, "Overgrowth Spell": 2, "Totem Spell": 1,
    "Heroic Spell": 2, "Poison Spell": 1, "Earthquake Spell": 1, "Haste Spell": 1, "Skeleton Spell": 1,
    "Bat Spell": 1, "Ice Block Spell": 1, "Angry Spell": 1,
}


def grouping_cfg(cfg):
    g = dict(GROUPING)
    r = cfg.get("raggruppamento", {}) or {}
    for k in GROUPING:
        if k in r:
            g[k] = float(r[k])
    g["peso"] = dict(SUPPORT_TROOPS, **{str(k): float(v) for k, v in (r.get("peso", {}) or {}).items()})
    g["spazio"] = {str(k): float(v) for k, v in (r.get("spazio", {}) or {}).items()}
    g["modo"] = str(r.get("modo", GROUPING_MODE)).strip().lower()
    return g


def troop_shares(a, g):
    """Parte dello spazio delle truppe occupata da ogni truppa (quantità non letta = 1)."""
    sp = {c: (n or 1) * _space(c, g) * g["peso"].get(c, 1.0) for c, n in a["counts"].items() if card_kind(c) == "troop"}
    tot = sum(sp.values()) or 1.0
    return {c: v / tot for c, v in sp.items()}


def main_troops(a, g):
    """Truppe principali: quelle che occupano almeno quota_principale dello spazio delle truppe."""
    sh = troop_shares(a, g)
    return {c for c, v in sh.items() if v >= g["quota_principale"]}


def _space(name, g):
    if name in g["spazio"]:
        return g["spazio"][name]
    return HOUSING.get(name, 1 if card_kind(name) == "spell" else 5)


def _part_points(a, b, kind, g):
    """Spazio cambiato (pesato) diviso lo spazio medio dei due eserciti, per truppe o incantesimi."""
    na = {c: n for c, n in a["counts"].items() if card_kind(c) == kind}
    nb = {c: n for c, n in b["counts"].items() if card_kind(c) == kind}
    tot = lambda d: sum((n or 1) * _space(c, g) for c, n in d.items())
    avg = max(1.0, (tot(na) + tot(nb)) / 2)
    diff = 0.0
    for c in set(na) | set(nb):
        if c in na and c in nb and (na[c] is None or nb[c] is None):
            continue                                     # quantità non letta: la carta c'è in tutti e due, uguale
        x = (na[c] if na[c] is not None else 1) if c in na else 0
        y = (nb[c] if nb[c] is not None else 1) if c in nb else 0
        diff += abs(x - y) * _space(c, g) * g["peso"].get(c, 1.0)
    return diff / avg


def _hero_diff(ha, hb):
    """Eroi diversi tra due eserciti. In guerra si portano sempre 4 eroi: se ne è stato letto uno in meno
    (carta non vista), quello mancante non conta come diverso; un eroe scambiato con un altro sì."""
    missing = max(0, MAX_HEROES - len(ha)) + max(0, MAX_HEROES - len(hb))
    return max(0, len(ha ^ hb) - missing)


def points_detail(a, b, g):
    """Punti di differenza tra due eserciti, per voce."""
    kinds = lambda x, k: {c for c in x["counts"] if card_kind(c) == k}
    if g.get("modo", GROUPING_MODE) == "principali":
        # solo le truppe principali (di tutti e due) e gli eroi: incantesimi, truppe piccole, assedio e
        # animali non separano. 1 punto quando cambia "principali" (35%) dello spazio
        sa, sb = troop_shares(a, g), troop_shares(b, g)
        main = main_troops(a, g) | main_troops(b, g)
        diff = sum(abs(sa.get(c, 0.0) - sb.get(c, 0.0)) for c in main)
        return {"eroi": g["eroi"] * _hero_diff(kinds(a, "hero"), kinds(b, "hero")),
                "truppe principali": diff / max(g["principali"], 1e-6)}
    out = {"eroi": g["eroi"] * _hero_diff(kinds(a, "hero"), kinds(b, "hero")),
           "truppe": _part_points(a, b, "troop", g) / max(g["truppe"], 1e-6),
           "incantesimi": _part_points(a, b, "spell", g) / max(g["incantesimi"], 1e-6)}
    for k, w, lab in (("siege", g["assedio"], "assedio"), ("pet", g["animali"], "animali")):
        d = kinds(a, k) ^ kinds(b, k)
        out[lab] = w * max(g["peso"].get(c, 1.0) for c in d) * ((len(d) + 1) // 2) if d else 0.0
    return out


def army_points(a, b, g):
    """Punti di differenza tra due eserciti (senza equipaggiamenti)."""
    return sum(points_detail(a, b, g).values())


def equip_points(ea, eb, g):
    """Punti per gli equipaggiamenti diversi, solo per gli eroi visti in tutti e due gli attacchi."""
    p = 0.0
    for hero in set(ea) & set(eb):
        x = {e for e in ea[hero] if e != "?"}
        y = {e for e in eb[hero] if e != "?"}
        if len(x) < len(ea[hero]) or len(y) < len(eb[hero]):   # un'icona non riconosciuta: si confronta il resto
            if not (x - y) and not (y - x):
                continue
        for e in (x ^ y):
            p += g["equipaggiamento"] * g["peso"].get(e, 1.0) / 2
    return p


def _army_key(a):
    return tuple(sorted(a["counts"].items(), key=lambda kv: (kv[0], kv[1] if kv[1] is not None else -1)))


def _cluster(items, dist, key):
    """Raggruppamento semplice: dagli elementi più frequenti; ognuno va nel gruppo più vicino sotto 1 punto."""
    by_key = {}
    for it in items:
        by_key.setdefault(key(it), []).append(it)
    clusters = []
    for k, lst in sorted(by_key.items(), key=lambda kv: -len(kv[1])):
        best, bd = None, 1.0
        for cl in clusters:
            d = dist(cl["rep"], lst[0])
            if d < bd:
                best, bd = cl, d
        if best is None:
            clusters.append({"rep": lst[0], "items": list(lst)})
        else:
            best["items"] += lst
    return clusters


# Esercito mostrato in una riga: le carte presenti in almeno REP_SHARE degli attacchi della riga.
# Eroi e animali a volte non si leggono (carta coperta o grigia): bastano meno attacchi, fino a 4 ciascuno.
REP_SHARE = 0.5
REP_HERO_SHARE = 0.25
REP_PET_SHARE = 0.35
MAX_HEROES = 4


def _consensus(A):
    """Esercito "medio" degli attacchi A: {carta: quantità più frequente}, nell'ordine della barra."""
    n = len(A)
    pres, pos = {}, {}
    for a in A:
        for c in a["counts"]:
            pres[c] = pres.get(c, 0) + 1
        for i, c in enumerate(a["cards"]):
            pos.setdefault(c, []).append(i)
    by_freq = lambda kind, share: sorted((c for c in pres if card_kind(c) == kind and pres[c] >= share * n),
                                         key=lambda c: -pres[c])
    cards = set(by_freq("hero", REP_HERO_SHARE)[:MAX_HEROES]) | set(by_freq("pet", REP_PET_SHARE)[:MAX_HEROES])
    cards |= {c for c in pres if card_kind(c) not in ("hero", "pet") and pres[c] >= REP_SHARE * n}
    out = {}
    for c in sorted(cards, key=lambda c: float(np.median(pos[c])) if c in pos else 99):
        vals = [a["counts"].get(c) for a in A if a["counts"].get(c) is not None]   # la più frequente
        out[c] = max(set(vals), key=vals.count) if vals else None
    return out


def _cluster_avg(items, g):
    """Raggruppa gli eserciti: due gruppi si uniscono se, in media, i loro attacchi distano meno di 1 punto
    (legame medio). Così un gruppo non si allarga a catena con eserciti diversi tra loro (es. Super Bowler,
    Valchirie e Barch nella stessa riga perché ognuno somiglia un po' al vicino)."""
    by_key = {}
    for it in items:
        by_key.setdefault(_army_key(it), []).append(it)
    groups = sorted(by_key.values(), key=len, reverse=True)
    m = len(groups)
    if m == 0:
        return []
    w = np.array([len(gr) for gr in groups], dtype=np.float64)
    D = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            D[i, j] = D[j, i] = army_points(groups[i][0], groups[j][0], g)
    S = D * np.outer(w, w)                              # somma delle distanze tra tutte le coppie di attacchi
    alive = np.ones(m, bool)
    members = [[i] for i in range(m)]
    while True:
        A = np.where(np.outer(alive, alive), S / np.outer(w, w), np.inf)
        np.fill_diagonal(A, np.inf)
        i, j = np.unravel_index(np.argmin(A), A.shape)
        if not np.isfinite(A[i, j]) or A[i, j] >= 1.0:
            break
        S[i, :] += S[j, :]
        S[:, i] = S[i, :]
        S[i, i] = 0.0
        w[i] += w[j]
        members[i] += members[j]
        alive[j] = False
    out = []
    for i in np.where(alive)[0]:
        its = [it for k in members[i] for it in groups[k]]
        out.append({"rep": groups[members[i][0]][0], "items": its})
    return out


def _equip_consensus(A, heroes):
    """Per ogni eroe, i due equipaggiamenti più usati negli attacchi A in cui la diretta li ha mostrati."""
    out = {}
    for h in heroes:
        cnt = {}
        for a in A:
            for e in (a.get("equip") or {}).get(h, []):
                if e != "?":
                    cnt[e] = cnt.get(e, 0) + 1
        top = sorted(cnt, key=lambda e: (-cnt[e], e))[:2]
        out[h] = top + ["?"] * (2 - len(top))
    return out


def _row(A, equip, label=None, g=None):
    """Una riga della tabella dagli attacchi A: l'esercito "medio" (_consensus), quantità più frequenti, risultati."""
    if equip:
        equip = _equip_consensus(A, set(equip) | {h for a in A for h in (a.get("equip") or {})})
    keys = {}
    for a in A:
        keys.setdefault(_army_key(a), []).append(a)
    nums = _consensus(A)
    shown = list(nums)
    withst = [a["stars"] for a in A if a["stars"] is not None]
    main_set = set()
    if g is not None and g.get("modo", GROUPING_MODE) == "principali":
        main_set = main_troops({"counts": {c: nums.get(c) for c in shown}}, g)
    return {"shown": shown, "nums": nums, "n": len(A), "atts": A, "equip": equip, "label": label, "main": main_set,
            "eq_seen": sum(1 for a in A if a["equip"]), "variants": len(keys),
            "triple": 100 * sum(1 for a in A if a["pct"] == 100) / len(A),
            "avg": sum(a["pct"] for a in A) / len(A),
            "avg_stars": sum(withst) / len(withst) if withst else 0,
            "videos": len({a["video"] for a in A})}


def _equip_seen(a):
    """L'attacco ha almeno un equipaggiamento riconosciuto (la diretta ha aperto il riquadro di un eroe)."""
    return any(e != "?" for es in (a.get("equip") or {}).values() for e in es)


def build_table(ai, cfg):
    """Un esercito per riga. Eserciti quasi uguali (un arciere in più, un incantesimo diverso...) stanno
    nella stessa riga; equipaggiamenti diversi fanno righe diverse. Gli attacchi con carte non riconosciute
    restano fuori: il loro esercito non si conosce per intero."""
    days = float(cfg.get("days", 30))
    min_att = int(cfg.get("min_attacks", 3))
    g = grouping_cfg(cfg)
    atts, n_dup = drop_duplicates(ai, collect_attacks(ai, days))
    if not atts:
        return None, f"no attack with both army and result read in the last {int(days)} days yet"
    # solo gli attacchi in cui la diretta ha mostrato gli equipaggiamenti (solo_con_equipaggiamento = false
    # in [statistiche] per contare anche gli altri)
    only_eq = bool(cfg.get("solo_con_equipaggiamento", True))
    n_noeq = 0
    if only_eq:
        seen = [a for a in atts if _equip_seen(a)]
        n_noeq = len(atts) - len(seen)
        atts = seen
        if not atts:
            return None, (f"no attack with hero equipment seen in the last {int(days)} days yet "
                          f"({n_noeq} attacks with army and result read, but no equipment shown)")
    late = [a for a in atts if a["late"]]               # barra vista solo dopo aver schierato le truppe
    full = [a for a in atts if a["unknown"] == 0 and not a["late"]]
    groups = []
    for cl in _cluster_avg(full, g):
        A = cl["items"]
        known = [a for a in A if a["equip"]]
        # equipaggiamenti visti: varianti con gli stessi equipaggiamenti (gli eroi non visti non contano)
        variants = []
        for a in sorted(known, key=lambda a: -len(a["equip"])):
            for v in variants:
                if equip_points(v["equip"], a["equip"], g) < 1:
                    v["atts"].append(a)
                    for h, e in a["equip"].items():      # si completano gli eroi visti
                        if h not in v["equip"] or "?" in v["equip"][h]:
                            v["equip"][h] = e
                    break
            else:
                variants.append({"equip": {h: list(e) for h, e in a["equip"].items()}, "atts": [a]})
        if len(variants) <= 1:                           # un solo modo di equipaggiare: una riga
            groups.append(_row(A, variants[0]["equip"] if variants else {}, g=g))
        else:                                            # più modi: una riga ciascuno, più quelli non visti
            for v in variants:
                groups.append(_row(v["atts"], v["equip"], g=g))
            rest = [a for a in A if not a["equip"]]
            if rest:
                groups.append(_row(rest, {}, label="equipment not seen", g=g))
    # attacchi con la barra vista solo dopo aver schierato le truppe: le quantità non si leggono più, ma le
    # carte sì. Vanno nella riga con gli stessi eroi e quasi le stesse truppe, se ce n'è una chiara
    placed = 0
    troopset = lambda a: {c for c in a["counts"] if card_kind(c) in ("troop", "siege")}
    heroset = lambda a: {c for c in a["counts"] if card_kind(c) == "hero"}
    for a in late:
        if a["unknown"]:
            continue
        best, bj = None, LATE_MATCH
        for r in groups:
            if r.get("label"):
                continue
            ref = r["atts"][0]
            if len(heroset(a) ^ heroset(ref)) > 1:
                continue
            ta, tr = troopset(a), {c for c in r["shown"] if card_kind(c) in ("troop", "siege")}
            j = len(ta & tr) / max(1, len(ta | tr))
            if j > bj and all(c in ta for c in r.get("main", ())):   # le truppe principali ci devono essere
                best, bj = r, j
        if best is not None:
            best["atts"].append(a)
            best["late_in"] = best.get("late_in", 0) + 1
            placed += 1
    for r in groups:                                     # risultati ricalcolati con gli attacchi aggiunti
        if r.get("late_in"):
            A = r["atts"]
            withst = [a["stars"] for a in A if a["stars"] is not None]
            r.update(n=len(A), triple=100 * sum(1 for a in A if a["pct"] == 100) / len(A),
                     avg=sum(a["pct"] for a in A) / len(A), avg_stars=sum(withst) / len(withst) if withst else 0,
                     videos=len({a["video"] for a in A}))
    n_rows = len(groups)
    groups = [r for r in groups if r["n"] >= min_att]
    # una riga deve avere una truppa principale comune (es. Super Bowler): senza, gli attacchi sono eserciti
    # diversi messi insieme per errore (barra tagliata, quantità lette male) e la riga non direbbe niente
    n_unclear = 0
    if g.get("modo", GROUPING_MODE) == "principali":
        keep = []
        for r in groups:
            mains = [main_troops(a, g) for a in r["atts"]]
            best = max((sum(1 for m in mains if c in m) for c in set().union(*mains)), default=0)
            if best >= MAIN_AGREE * len(r["atts"]):
                keep.append(r)
            else:
                n_unclear += r["n"]
        groups = keep
    if not groups:
        return None, (f"{len(atts)} attacks with army and result in the last {int(days)} days, "
                      f"{sum(1 for a in atts if a['unknown'] and not a['late'])} of them with cards not recognised yet, "
                      f"{len(late)} seen only after the troops were deployed; "
                      f"{n_rows} different armies, none used at least {min_att} times yet")
    groups.sort(key=lambda r: (-r["n"], -r["triple"]))          # gli eserciti più usati...
    groups = groups[:int(cfg.get("max_rows", 10))]
    if str(cfg.get("ordine", "triple")).strip().lower() == "triple":
        groups.sort(key=lambda r: (-r["triple"], -r["avg"], -r["n"]))   # ...in ordine di % di triple
    tot, _ = funnel(ai, days)
    return {"groups": groups, "n_att": len(full) + placed, "n_vid": len({a["video"] for a in full}), "days": days,
            "n_partial": sum(1 for a in atts if a["unknown"] and not a["late"]), "n_late": len(late) - placed,
            "n_placed": placed, "n_shown": sum(r["n"] for r in groups), "n_live": tot.get("live attacks", 0),
            "n_both": tot.get("army and result", 0), "min_att": min_att, "mode": g["modo"], "quota": g["quota_principale"],
            "n_dup": n_dup, "n_noeq": n_noeq, "only_eq": only_eq, "n_unclear": n_unclear}, None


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


def _equip_img(hero, eq, side):
    from PIL import Image
    img = equip_icon(hero, eq) if eq != "?" else None
    if img is None:
        img = np.full((side, side, 3), 70, np.uint8)
        cv2.putText(img, "?", (side // 3, int(side * 0.75)), cv2.FONT_HERSHEY_SIMPLEX, side / 40, (200, 200, 200), 2)
    m = min(img.shape[:2])
    y0, x0 = (img.shape[0] - m) // 2, (img.shape[1] - m) // 2
    img = cv2.resize(img[y0:y0 + m, x0:x0 + m], (side, side), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _footer_lines(tab):
    """Righe del piè di pagina: [(testo, colore)]. Prima l'avviso se le barre salvate non sono ancora state rilette."""
    warn = []
    if tab.get("pending"):
        warn.append((f"Note: {tab['pending']} attacks of these days are not re-read yet with the new card pictures, so some "
                     "cards can still be wrong: run War Video Archive until it has re-read them all, then Army Stats again.",
                     (255, 170, 80)))
    if tab.get("mode") == "principali":
        lines_txt = [f"Attacks are grouped by heroes and main troops (gold line: attacking troops filling at least "
                     f"{tab.get('quota', 0.12) * 100:.0f}% of the army space, healers and other support troops not counted); "
                     "the cards shown are those used in most attacks of the group.",
                     "Spells, small troops, siege and pets can differ inside a row; different hero equipment makes a "
                     "different row. Equipment is known only when the stream opens it."]
    else:
        lines_txt = ["Each row is one army read from the troop bar at the start of each live war attack. Attacks with small "
                     "differences (a few troops, one spell) are counted together;",
                     "different heroes or different hero equipment make a different row. Equipment is known only when "
                     "the stream opens a hero's equipment."]
    if tab.get("only_eq"):                               # si contano solo gli attacchi con l'equipaggiamento visto
        lines_txt[-1] = lines_txt[-1].replace("Equipment is known only when the stream opens it.",
                                              "Only attacks where the stream opened the hero equipment are counted.")
        lines_txt[-1] = lines_txt[-1].replace("Equipment is known only when the stream opens a hero's equipment.",
                                              "Only attacks where the stream opened the hero equipment are counted.")
    if tab.get("n_live"):
        lines_txt.append(f"{tab['n_shown']} of the {tab['n_live']} live attacks of the last {int(tab['days'])} days are in these rows: "
                         f"{tab['n_both']} with army and result read, {tab['n_att']} complete, the others in armies used "
                         f"fewer than {tab.get('min_att', 3)} times.")
    left = []
    if tab.get("n_noeq"):
        left.append(f"{tab['n_noeq']} because the stream never opened their hero equipment")
    if tab.get("n_unclear"):
        left.append(f"{tab['n_unclear']} in groups of different armies with no main troop in common")
    if tab.get("n_partial"):
        left.append(f"{tab['n_partial']} because some of their cards are not recognised yet")
    if tab.get("n_late"):
        left.append(f"{tab['n_late']} because the stream showed the troop bar only after the troops were deployed")
    if left:
        lines_txt.append("Attacks left out: " + "; ".join(left) + ".")
    if tab.get("n_dup"):
        lines_txt.append(f"{tab['n_dup']} attacks were shown by more than one stream of the same war "
                         f"(same base, army and result): each is counted once.")
    return warn + [(t, (120, 126, 140)) for t in lines_txt]


def _wrap_footer(items, width):
    """Va a capo tra le parole quando il testo è più largo di `width` pixel."""
    from PIL import Image, ImageDraw
    d, f = ImageDraw.Draw(Image.new("RGB", (8, 8))), _font(13)
    out = []
    for t, col in items:
        cur = ""
        for w in t.split(" "):
            if cur and d.textlength(cur + " " + w, font=f) > width:
                out.append((cur, col))
                cur = w
            else:
                cur = (cur + " " + w) if cur else w
        if cur:
            out.append((cur, col))
    return out

def render_table(tab, th=19):
    """Immagine PNG della tabella: un esercito per riga, con le carte, i numeri e gli equipaggiamenti visti."""
    from PIL import Image, ImageDraw
    groups = tab["groups"]
    cw, chh, gap = 62, 62, 4
    eqs = (chh - 2) // 2                                 # icone degli equipaggiamenti: due, una sopra l'altra
    army_w = 13 * (cw + gap)
    cols = [("Attacks", 110), ("3★", 110), ("Avg %", 110), ("Avg ★", 100)]
    W = 60 + army_w + 30 + sum(w for _, w in cols) + 20

    def layout(g):
        """Posizione di ogni carta (x, riga) andando a capo quando la riga è piena."""
        out, x, r = [], 0, 0
        for c in g["shown"]:
            w = cw + ((gap + eqs) if card_kind(c) == "hero" and c in g["equip"] else 0)
            if x + w > army_w:
                x, r = 0, r + 1
            out.append((c, x, r))
            x += w + gap
        return out, r + 1

    def note(g):
        bits = []
        if g.get("label"):
            bits.append(g["label"].capitalize())
        elif any(card_kind(c) == "hero" for c in g["shown"]):
            if g["eq_seen"] == 0:
                bits.append("Equipment not seen yet")
            elif g["eq_seen"] < g["n"]:
                bits.append(f"Equipment seen in {g['eq_seen']} of {g['n']} attacks")
        if g["variants"] > 1:
            bits.append(f"{g['variants']} armies with the same main troops counted together" if tab.get("mode") == "principali"
                        else f"{g['variants']} slightly different armies counted together")
        if g.get("late_in"):
            bits.append(f"{g['late_in']} of them matched by cards only (bar seen late)")
        return " · ".join(bits)

    plans = [layout(g) for g in groups]
    heights = [lines * (chh + 6) + 22 + (20 if note(g) else 0) for g, (_, lines) in zip(groups, plans)]
    foot = _wrap_footer(_footer_lines(tab), W - 48)       # piè di pagina, a capo quando la riga è più larga dell'immagine
    foot_h = 16 + 18 * len(foot)
    H = 130 + sum(heights) + foot_h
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
    for gi, (g, hh, (plan, lines)) in enumerate(zip(groups, heights, plans)):
        if gi % 2 == 0:
            d.rectangle([10, y - 6, W - 10, y + hh - 12], fill=(31, 34, 43))
        d.text((20, y + 14), f"{gi + 1}", font=_font(26, True), fill=(255, 210, 80))
        for c, x, r in plan:
            X, Y = 60 + x, y + r * (chh + 6)
            img.paste(_icon(c, cw, chh), (X, Y))
            if c in g.get("main", ()):                    # truppa principale: riga dorata sotto la carta
                d.rectangle([X + 2, Y + chh + 1, X + cw - 3, Y + chh + 4], fill=(255, 196, 60))
            n = g["nums"].get(c)
            if n is not None and card_kind(c) not in ("hero", "pet"):
                d.text((X + 3, Y + 1), f"x{n}", font=_font(17, True), fill=(255, 120, 150), stroke_width=2,
                       stroke_fill=(40, 20, 30))
            if card_kind(c) == "hero" and c in g["equip"]:
                for j, e in enumerate((g["equip"][c] + ["?", "?"])[:2]):
                    img.paste(_equip_img(c, e, eqs), (X + cw + gap, Y + j * (eqs + 2)))
        if note(g):
            d.text((60, y + lines * (chh + 6) - 2), note(g), font=_font(14), fill=(150, 156, 170))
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
    for j, (t, col) in enumerate(foot):
        d.text((24, H - foot_h + 8 + j * 18), t, font=_font(13), fill=col)
    return img


def post_table(token, channel_id, png_bytes, content):
    url = f"https://discord.com/api/v10/channels/{channel_id}/messages"
    payload = {"content": content, "allowed_mentions": {"parse": []}}
    return cb.discord_multipart("POST", url, payload, [("army_stats.png", png_bytes)],
                                headers={"Authorization": f"Bot {token}"})


DEBUG_OUT = BASE_DIR / "army_debug"     # fogli di controllo di Army Stats (caricati come artifact)


def unknown_sheet(ai, days, out):
    """Tutte le carte non riconosciute degli ultimi giorni, raggruppate quando sono la stessa carta:
    ogni riquadro ha un numero e quanti attacchi la contengono. Serve per aggiungere le carte che mancano."""
    tiles = []                                           # (ritaglio, chiave dell'attacco)
    ver = refs_version()
    for k, sg in ai.meta["segments"].items():
        v = ai.meta["videos"].get(sg.get("video"), {})
        if not sg.get("unk_at") or not sg.get("bars") or not video_recent(v, days) or sg.get("refs") != ver:
            continue
        b0 = sg.get("base_bar", 0) if sg.get("base_bar", 0) < len(sg["bars"]) else 0
        bar = cv2.imread(str(ai.root / "armies" / f"{k}_bar{b0}.jpg"))
        if bar is None:
            continue
        bx, by = sg["bars"][b0][0], sg["bars"][b0][1]
        for ux, uy, uw, uh in sg["unk_at"]:
            x0, y0 = int(round(ux + bx)), int(round(uy + by))
            c = bar[max(0, y0):y0 + int(uh), max(0, x0):x0 + int(uw)]
            if c.shape[0] >= uh * 0.8 and c.shape[1] >= uw * 0.8:
                tiles.append((cv2.resize(c, (66, 84), interpolation=cv2.INTER_CUBIC), k))
    if not tiles:
        return 0
    groups = []                                          # stessa carta: disegno molto simile
    for img, k in tiles:
        art = img[22:80, 4:62].astype(np.float32)
        for g in groups:
            if float(cv2.matchTemplate(g["art"], art[3:-3, 3:-3], cv2.TM_CCOEFF_NORMED).max()) > 0.72:
                g["keys"].add(k)
                g["n"] += 1
                break
        else:
            groups.append({"img": img, "art": art, "keys": {k}, "n": 1})
    groups.sort(key=lambda g: -len(g["keys"]))
    groups = groups[:80]
    per_row = 10
    W, H = 66 * 2 + 12, 84 * 2 + 30
    sheet = np.full((H * ((len(groups) + per_row - 1) // per_row) + 40, per_row * W, 3), 30, np.uint8)
    cv2.putText(sheet, f"Unrecognised cards, last {int(days)} days: {len(tiles)} cards in "
                       f"{len({k for _, k in tiles})} attacks", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    lines = []
    for i, g in enumerate(groups):
        r, c = divmod(i, per_row)
        X, Y = c * W + 6, 40 + r * H
        sheet[Y:Y + 168, X:X + 132] = cv2.resize(g["img"], (132, 168), interpolation=cv2.INTER_CUBIC)
        cv2.putText(sheet, f"{i + 1}) in {len(g['keys'])}", (X, Y + 188), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        ex = sorted(g["keys"])[:3]
        lines.append(f"{i + 1}) {len(g['keys'])} attacks, e.g. " + ", ".join(
            f"{ai.meta['videos'].get(ai.meta['segments'][k]['video'], {}).get('url', k)} at {ca.hms(ai.meta['segments'][k]['t0'])}"
            for k in ex))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(groups)


def write_debug(ai, acfg, scfg):
    """Fogli di controllo: carte non riconosciute e tutti gli eserciti letti (anche quelli usati una volta)."""
    try:
        DEBUG_OUT.mkdir(parents=True, exist_ok=True)
        days = float(scfg.get("days", 30))
        n = unknown_sheet(ai, days, DEBUG_OUT / "carte_sconosciute.jpg")
        log(f"🔎 Carte non riconosciute: {n} diverse → {DEBUG_OUT / 'carte_sconosciute.jpg'}")
        # le barre (con le carte trovate in verde e i buchi in rosso) degli attacchi con più buchi
        bdir = DEBUG_OUT / "barre"
        bdir.mkdir(exist_ok=True)
        ver = refs_version()
        worst = sorted(((sg.get("unknown") or 0, k) for k, sg in ai.meta["segments"].items()
                        if sg.get("unknown") and sg.get("refs") == ver
                        and video_recent(ai.meta["videos"].get(sg.get("video"), {}), days)), reverse=True)[:30]
        for u, k in worst:
            src = ai.root / "armies" / f"{k}.jpg"
            if src.exists():
                shutil.copy(src, bdir / f"{u:02d}buchi_{k}.jpg")
        tot, per = funnel(ai, days)
        tab3, why3 = build_table(ai, scfg)
        lines = [f"Last {int(days)} days, {len(per)} videos"]
        lines += [f"  {k}: {v}" for k, v in tot.items()]
        pend = refresh_pending(ai, days)
        if pend:
            lines.append(f"  NOT RE-READ YET with the new card pictures (War Video Archive does it): {pend}")
        if tab3:
            lines += [f"  complete armies (all cards known, bar seen in time): {tab3['n_att'] - tab3['n_placed']}",
                      f"  bar seen late, matched to a row by cards: {tab3['n_placed']}",
                      f"  left out, cards not recognised: {tab3['n_partial']}",
                      f"  left out, bar seen late and no matching row: {tab3['n_late']}",
                      f"  left out, same attack already counted from another stream: {tab3.get('n_dup', 0)}",
                      f"  left out, hero equipment never shown: {tab3.get('n_noeq', 0)}",
                      f"  left out, group with no main troop in common: {tab3.get('n_unclear', 0)}",
                      f"  in the table rows: {tab3['n_shown']}"]
        elif why3:
            lines.append("  " + why3)
        why = {}
        ndir = DEBUG_OUT / "senza_esercito"
        ndir.mkdir(exist_ok=True)
        shown = 0
        for k, sg in sorted(ai.meta["segments"].items()):
            v = ai.meta["videos"].get(sg.get("video"), {})
            if v.get("status") != "done" or not video_recent(v, days) or (sg.get("cards") and len(sg["cards"]) >= MIN_CARDS):
                continue
            r = sg.get("army_why") or ("too few cards" if sg.get("bars") else "not analysed again yet")
            why[r] = why.get(r, 0) + 1
            for src_name in (f"{k}_nobar.jpg", f"{k}.jpg"):
                src = ai.root / "armies" / src_name
                if src.exists() and shown < 40:
                    shutil.copy(src, ndir / f"{r.replace(' ', '_')}__{k}.jpg")
                    shown += 1
                    break
        if why:
            lines += ["", "army not read, why:"] + [f"  {r}: {n}" for r, n in sorted(why.items(), key=lambda kv: -kv[1])]
        # equipaggiamenti: in quanti attacchi la live ha aperto il riquadro di un eroe, e quali riquadri
        strips, n_eq, n_scan = [], 0, 0
        for k, sg in sorted(ai.meta["segments"].items()):
            v = ai.meta["videos"].get(sg.get("video"), {})
            if v.get("status") != "done" or not video_recent(v, days) or "eq_strips" not in sg:
                continue
            n_scan += 1
            if sg["eq_strips"]:
                n_eq += 1
            for i in range(len(sg["eq_strips"])):
                im = cv2.imread(str(ai.root / "armies" / f"{k}_eq{i}.jpg"))
                if im is not None and len(strips) < 80:
                    strips.append(cv2.resize(im, (int(im.shape[1] * 64 / im.shape[0]), 64)))
        lines += ["", f"hero equipment: popup seen in {n_eq} of {n_scan} attacks searched"]
        if strips:
            W = max(x.shape[1] for x in strips) + 6
            ncol = 8
            sheet = np.full((((len(strips) + ncol - 1) // ncol) * 70, ncol * W, 3), 30, np.uint8)
            for i, x in enumerate(strips):
                r, c = divmod(i, ncol)
                sheet[r * 70 + 3:r * 70 + 67, c * W + 3:c * W + 3 + x.shape[1]] = x
            cv2.imwrite(str(DEBUG_OUT / "equipaggiamenti_visti.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        lines += ["", "per video: live attacks / army read / result read / both"]
        for vk, row in sorted(per.items(), key=lambda kv: -kv[1]["live attacks"]):
            v = ai.meta["videos"].get(vk, {})
            lines.append(f"  {row['live attacks']:3d} {row['army read']:3d} {row['result read']:3d} {row['army and result']:3d}  "
                         f"{v.get('url', vk)}  {v.get('title', '')[:60]}")
        (DEBUG_OUT / "riepilogo.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        tab, _ = build_table(ai, dict(scfg, min_attacks=1, max_rows=60))
        if tab and tab["groups"]:
            render_table(tab, int(acfg.get("town_hall", 19))).save(DEBUG_OUT / "eserciti_letti.png")
            # per ogni esercito, il più simile tra gli altri e perché sono diversi (per regolare i punti)
            g = grouping_cfg(scfg)
            reps = [r["atts"][0] for r in tab["groups"]]
            lines = []
            for i, a in enumerate(reps):
                near = sorted(((sum(points_detail(a, b, g).values()), j, points_detail(a, b, g))
                               for j, b in enumerate(reps) if j != i), key=lambda z: z[0])
                if near:
                    tot, j, det = near[0]
                    lines.append(f"{i + 1} -> {j + 1}: {tot:.2f} points (" +
                                 ", ".join(f"{k} {v:.2f}" for k, v in det.items() if v) + ")")
            (DEBUG_OUT / "eserciti_vicini.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception as e:
        log(f"⚠️  Fogli di controllo non creati: {e}")


def write_rows_debug(ai, tab):
    """army_debug/righe/: per ogni riga della tabella, le barre lette (carte in verde) di alcuni attacchi e,
    in righe.txt, in quanti attacchi della riga c'è ogni carta. Serve a capire una carta strana in una riga."""
    rdir = DEBUG_OUT / "righe"
    shutil.rmtree(rdir, ignore_errors=True)
    rdir.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, r in enumerate(tab["groups"], 1):
        A = r["atts"]
        pres = {}
        for a in A:
            for c in a["counts"]:
                pres[c] = pres.get(c, 0) + 1
        lines.append(f"Row {i}: {r['n']} attacks, 3-star {r['triple']:.0f}%")
        for c, n in sorted(pres.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"   {n:3d}/{len(A)}  {c}{'' if c in r['shown'] else '   (not shown)'}")
        for a in A[:8]:
            v = ai.meta["videos"].get(a["video"], {})
            sg = ai.meta["segments"].get(a["key"], {})
            lines.append(f"     {v.get('url', a['video'])} at {ca.hms(sg.get('t0', 0))}  [{a['key']}]")
            src = ai.root / "armies" / f"{a['key']}.jpg"
            if src.exists():
                shutil.copy(src, rdir / f"riga{i:02d}_{a['key']}.jpg")
        lines.append("")
    (rdir / "righe.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_stats(acfg, scfg, ai, post=True, out="army_stats.png"):
    # le barre salvate si rileggono in War Video Archive (ci vuole tempo): qui si dice solo se ne mancano
    pending = refresh_pending(ai, float(scfg.get("days", 30)))
    if pending:
        log(f"🔄 {pending} attacchi non ancora riletti con le carte nuove (lo fa War Video Archive)")
    write_debug(ai, acfg, scfg)
    tab, why = build_table(ai, scfg)
    if tab:
        tab["pending"] = pending
    if pending and why:
        why += f"; {pending} attacks still waiting to be re-read with the new cards"
    th = int(acfg.get("town_hall", 19))
    if not tab or not tab["groups"]:
        why = why or "not enough attacks with army and result yet"
        log(f"ℹ️  Tabella degli eserciti non ancora possibile: {why}")
        # avviato a mano (Run workflow): si risponde comunque nel canale, così si sa perché manca la tabella
        if post and os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
            token = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
            channel = str(scfg.get("channel_id", "")).strip()
            if token and channel:
                try:
                    cb.discord_multipart("POST", f"https://discord.com/api/v10/channels/{channel}/messages",
                                         {"content": f"📊 No army table yet: {why}.", "allowed_mentions": {"parse": []}},
                                         [], headers={"Authorization": f"Bot {token}"})
                except Exception as e:
                    log(f"❌ Discord non accetta il messaggio ({e})")
        return 0
    try:
        write_rows_debug(ai, tab)
    except Exception as e:
        log(f"⚠️  Fogli delle righe non creati: {e}")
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
    if pending:
        content += f" · ⚠️ {pending} attacks not re-read yet with the new card pictures"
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
