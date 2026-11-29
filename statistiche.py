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
STATS_VERSION = 3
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


PET_H = 0.76            # la carta dell'animale è più bassa (allineata in basso) e dopo c'è uno spazio in più


def bar_boxes(im, btn):
    """Riquadri delle carte della barra, riga per riga: [[(x, y, w, h), ...], [...]].
    Le truppe sono a passo fisso; con eroi e animali il passo cambia (animale più basso, spazio dopo la coppia),
    quindi ogni carta si cerca a partire dalla fine della precedente."""
    bx, by, s = btn[:3]
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    H, W = g.shape
    w, h = int(round(CARD_W * s)), int(round(CARD_H * s))
    hp = int(round(h * PET_H))
    x0, y0 = bx + 113 * s, by + 18 * s
    best = (-1.0, 0, 36.4 * s, 0)
    for dy in range(-3, 4):
        for dx in range(-6, 7):
            for p in np.arange(35.0, 38.01, 0.2) * s:
                sc = sum(_side(gx, gy, int(round(x0 + dx + k * p)), int(round(y0 + dy)), w, h) for k in range(8))
                if sc > best[0]:
                    best = (sc, dx, p, dy)
    ref, dx, pitch, dy = best
    ref /= 8

    def low_sides(x, y):
        """Bordi sinistro, destro e in basso della parte bassa della carta: vanno bene anche per gli animali,
        che hanno la carta più bassa (sopra c'è lo sfondo)."""
        r_ = max(2, int(w * 0.2))
        if x - 2 < 0 or y + h + 2 >= H or x + w + 2 >= W or y + h - hp < 0:
            return 0.0
        ys = slice(y + h - hp + r_, y + h - r_)
        lb = max(gx[ys, x + d].mean() for d in (-1, 0, 1))
        rb = max(gx[ys, x + w + d].mean() for d in (-1, 0, 1))
        bb = max(gy[y + h + d, x + r_:x + w - r_].mean() for d in (-1, 0, 1))
        return min(lb, rb, bb) / 40.0

    def search(x, y_row, regular):
        """La carta che inizia vicino a x: (punteggio, x, y). Truppe: 4 bordi, griglia quasi fissa.
        Eroi, animali e incantesimi: bordi laterali e in basso, e la carta può essere un po' più a destra
        (dopo la coppia eroe-animale c'è uno spazio in più)."""
        cand = None
        # (anche tra le truppe una carta può essere un po' spostata: quella selezionata è più grande)
        exs = range(-3, int(0.3 * w) + 1) if regular else range(-2, int(0.45 * w) + 1)
        for ex in exs:
            xx = int(round(x + ex))
            for ddy in (-2, -1, 0, 1, 2):
                yy = int(round(y_row + ddy))
                sc = (_side(gx, gy, xx, yy, w, h) if regular else low_sides(xx, yy)) - 0.03 * abs(ex)
                if cand is None or sc > cand[0]:
                    cand = (sc, xx, yy)
        return cand

    rows = []
    for r in range(2):
        y_row = y0 + dy + r * 48 * s
        boxes, x, weak, regular = [], x0 + dx, 0, True
        for k in range(NCOL):
            if x + w >= W - 3 or y_row + h >= H - 3:
                break
            # prima le truppe a passo fisso; quando la griglia non torna più (eroi e animali) si cerca carta per carta
            cand = search(x, y_row, regular)
            if regular and cand[0] < 0.5 * ref:
                regular = False
                cand = search(x, y_row, False)
            sc, xx, yy = cand
            if sc < 0.35 * ref:                          # nessun bordo chiaro: casella prevista, senza spostamenti
                weak += 1
                if weak >= 2:
                    break
                xx, yy = int(round(x)), int(round(y_row))
            else:
                weak = 0
            boxes.append((xx, yy, w, h))
            x = xx + pitch                                # la prossima parte da dove è finita questa
        rows.append(boxes)
    return rows


def crop_boxes(im, rows):
    """Le carte ritagliate (None = casella vuota). Le carte basse (animali) vengono stirate come le altre."""
    out = []
    for boxes in rows:
        row, empty = [], 0
        for x, y, w, h in boxes:
            c = im[max(0, y):y + h, max(0, x):x + w]
            if c.size == 0:
                row.append(None)
                continue
            crop = cv2.resize(c, (CARD_W, CARD_H), interpolation=cv2.INTER_AREA)
            if cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() < 24:     # sfondo uniforme: niente carta
                empty += 1
                if empty >= 2:
                    break
                row.append(None)
                continue
            empty = 0
            row.append(crop)
        while row and row[-1] is None:
            row.pop()
        out.append(row)
    return out


def _crop(im, box):
    """Una carta ritagliata e portata alla misura standard (None se fuori dal fotogramma o vuota)."""
    x, y, w, h = box
    c = im[max(0, y):y + h, max(0, x):x + w]
    if c.size == 0 or c.shape[0] < h * 0.8 or c.shape[1] < w * 0.8:
        return None
    crop = cv2.resize(c, (CARD_W, CARD_H), interpolation=cv2.INTER_AREA)
    return None if cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() < 24 else crop


def _saturation(c):
    return float(cv2.cvtColor(_art(c, (24, 19)), cv2.COLOR_BGR2HSV)[..., 1].mean())


def army_cells(im, btn):
    """Le carte delle due righe della barra: [[carta, ...], [...]]."""
    return crop_boxes(im, bar_boxes(im, btn))


def cells_image(rows):
    """Le carte in un'immagine (2 righe; i buchi restano neri)."""
    n = max(1, max(len(r) for r in rows))
    img = np.zeros((CARD_H * 2, CARD_W * n, 3), np.uint8)
    for r, row in enumerate(rows):
        for k, c in enumerate(row):
            if c is not None:
                img[r * CARD_H:(r + 1) * CARD_H, k * CARD_W:(k + 1) * CARD_W] = c
    return img


def split_cells(img):
    """L'inverso di cells_image: [(riga, colonna, carta)] senza i buchi."""
    out = []
    for r in range(img.shape[0] // CARD_H):
        for k in range(img.shape[1] // CARD_W):
            c = img[r * CARD_H:(r + 1) * CARD_H, k * CARD_W:(k + 1) * CARD_W]
            if c.mean() > 12:                            # le caselle vuote sono nere
                out.append((r, k, c))
    return out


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


MIN_ROW_CARDS = 8       # carte minime nella prima riga della barra per fidarsi dell'esercito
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


def analyze_segment(ai, skey, src, headers=None, prev_t1=None, next_t0=None):
    """Esercito all'inizio e risultato alla fine di un attacco; salva in attack_index/armies."""
    sg = ai.meta["segments"][skey]
    t0, t1 = sg["t0"], sg["t1"]
    info = {"army_t": None, "pct": None, "stars": None}
    lo = (prev_t1 + 3) if prev_t1 is not None else -1
    hi = (next_t0 - 3) if next_t0 is not None else t1 + 30
    # esercito: i fotogrammi in diretta intorno all'inizio dell'attacco. Le caselle si trovano una volta
    # (sul fotogramma più colorato), poi per ogni casella si prende la versione più colorata tra tutti i
    # fotogrammi: così gli incantesimi già usati e gli animali morti (grigi) tornano a colori.
    cand = []
    for t, im in _grab_all(src, headers, [t for t in (t0 + d for d in range(-30, 9, 3)) if lo < t < hi and t >= 0]):
        if ca.live_label_box(im) is None:
            continue
        anchor = find_bar(im)
        if anchor is None:
            continue
        cand.append((_colorfulness(im, anchor), t, im, anchor))
    if cand:
        col, t_ref, im_ref, anchor = max(cand, key=lambda c: (c[0], -c[1]))
        boxes = bar_boxes(im_ref, anchor)
        rows = crop_boxes(im_ref, boxes)
        # una barra vera ha tante carte nella prima riga (truppe, eroi, incantesimi): con poche carte è
        # un'inquadratura ingrandita o un'altra schermata
        if sum(c is not None for c in rows[0]) >= MIN_ROW_CARDS:
            ref_feats = [card_feat(c) for c in rows[0][:8] if c is not None]
            for _, t, im, an in cand:
                if t == t_ref or abs(an[2] - anchor[2]) > 0.03:      # stessa inquadratura della barra
                    continue
                other = [[_crop(im, b) for b in row] for row in boxes]
                # stesso esercito? le prime carte devono avere la stessa forma
                sims = [max(float((f[0][4][None, :] * card_feat(o)[0]).sum(1).max()), 0)
                        for f, o in zip(ref_feats, [c for c in other[0][:8]]) if o is not None]
                if not sims or np.median(sims) < 0.55:
                    continue
                for r, row in enumerate(rows):
                    for k in range(len(row)):
                        o = other[r][k] if k < len(other[r]) else None
                        if o is not None and row[k] is not None and _saturation(o) > _saturation(row[k]) + 8:
                            row[k] = o
            (ai.root / "armies").mkdir(exist_ok=True)
            cv2.imwrite(str(ai.root / "armies" / f"{skey}.jpg"), cells_image(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
            info["army_t"] = int(t_ref)
            info["army_how"] = anchor[-1]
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
    n_army = sum(1 for s in segs if s.get("army_t") is not None)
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
        army = cv2.imread(str(p)) if p.exists() else np.zeros((CARD_H * 2, CARD_W * 4, 3), np.uint8)
        army = cv2.resize(army, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        e = ai.root / "armies" / f"{k}_end.jpg"
        end = cv2.imread(str(e)) if e.exists() else np.zeros((60, 200, 3), np.uint8)
        end = cv2.resize(end, (int(end.shape[1] * army.shape[0] / end.shape[0]), army.shape[0]))
        res = ("?" if sg.get("pct") is None else f"{sg['pct']}%") + " " + ("*" * (sg.get("stars") or 0))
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


# ═════════════════════════════ Carte uguali → stessa truppa ═════════════════════════════

def _art(c, size):
    h, w = c.shape[:2]
    return cv2.resize(c[int(h * 0.20):int(h * 0.72), int(w * 0.08):int(w * 0.96)], size, interpolation=cv2.INTER_AREA)


def _hue_hist(hsv):
    sat = (hsv[..., 1] > 90) & (hsv[..., 2] > 80)
    hue = np.bincount((hsv[..., 0][sat] // 10).astype(int), minlength=18).astype(np.float32)[:18]
    if hue.sum():
        hue = cv2.GaussianBlur(hue.reshape(1, -1), (3, 1), 0).ravel()
    return hue / (np.linalg.norm(hue) + 1e-6), float(sat.mean())


def card_feat(c):
    """Forma (gradienti, 9 piccoli spostamenti) + colore (istogramma tinta/saturazione, tinta dei punti
    ben colorati nel disegno e in basso a destra: negli incantesimi il liquido sta in fondo alla bottiglia)."""
    a = _art(c, (24, 19))
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    G = np.dstack([cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)])
    sh = []
    for dy in (0, 2, 4):
        for dx in (0, 2, 4):
            v = G[dy:dy + 15, dx:dx + 20].ravel().copy()
            sh.append(v / (np.linalg.norm(v) + 1e-6))
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    hst = cv2.calcHist([hsv], [0, 1], None, [18, 4], [0, 180, 40, 256]).ravel()
    hst = hst - hst.mean()
    hst /= (np.linalg.norm(hst) + 1e-6)
    grey = bool(hsv[..., 1].mean() < 45)               # truppa già usata ("x0"): carta grigia
    h, w = c.shape[:2]
    low = cv2.cvtColor(c[int(h * 0.62):int(h * 0.92), int(w * 0.45):int(w * 0.95)], cv2.COLOR_BGR2HSV)
    hue_a, sat_a = _hue_hist(hsv)
    hue_b, _ = _hue_hist(low)
    col = np.concatenate([hst * np.sqrt(1 / 3), hue_a * np.sqrt(1 / 3), hue_b * np.sqrt(1 / 3)])
    return np.array(sh, np.float32), col.astype(np.float32), grey, sat_a


def card_sim(fa, fb):
    """Somiglianza tra due carte: forma + colore; se una delle due è grigia conta solo la forma."""
    shape = max(float((fa[0][4][None, :] * fb[0]).sum(1).max()), float((fb[0][4][None, :] * fa[0]).sum(1).max()))
    if fa[2] or fb[2]:
        return shape
    colr = float(fa[1] @ fb[1])
    if colr < SAME_COLOR:
        return -1.0
    return 0.5 * shape + 0.5 * colr - 0.6 * max(0.0, abs(fa[3] - fb[3]) - 0.12)


SAME_CARD = 0.62


SAME_COLOR = 0.55       # somiglianza minima dei colori tra due carte colorate
MAX_EXAMPLES = 4
SAME_GREY = 0.72        # carta grigia (truppa già usata): conta solo la forma, quindi serve più somiglianza


def group_cards(cards):
    """cards: [(id, img)]. Raggruppa le carte uguali. Ritorna {id: tipo} e {tipo: immagine}.
    Ogni tipo tiene fino a 4 esempi (la stessa carta può apparire un po' diversa da uno stream all'altro).
    Le carte grigie si confrontano solo per forma e non fanno da esempio ai tipi colorati
    (sennò due incantesimi diversi, che hanno la stessa bottiglia, finirebbero insieme)."""
    ex_shift, ex_center, ex_hist, ex_grey, ex_type, ex_sat = [], [], [], [], [], []
    rep_img, rep_grey, rep_feat, n_ex = [], [], [], []
    out = {}
    for cid, img in cards:
        sh, hs, grey, satf = card_feat(img)
        t, best = None, -1.0
        if ex_center:
            C = np.array(ex_center)                      # (E, D)
            S = np.array(ex_shift)                       # (E, 9, D)
            Hh = np.array(ex_hist)
            G = np.array(ex_grey)
            shape = np.maximum((S @ sh[4]).max(1), (sh @ C.T).max(0))
            if grey:
                sim = shape                              # grigia: contro tutti, solo forma
                thr = SAME_GREY
            else:
                pen = 0.6 * np.maximum(0.0, np.abs(np.array(ex_sat) - satf) - 0.12)   # una molto più colorata dell'altra
                colr = Hh @ hs
                # colorata: solo contro esempi colorati, e i colori devono somigliare (gli incantesimi hanno
                # tutti la stessa bottiglia: li distingue solo il colore)
                sim = np.where(G | (colr < SAME_COLOR), -1.0, 0.5 * shape + 0.5 * colr - pen)
                thr = SAME_CARD
            j = int(sim.argmax())
            best = float(sim[j])
            if best >= thr:
                t = ex_type[j]
        if t is None:
            t = len(rep_img)
            rep_img.append(img)
            rep_grey.append(grey)
            rep_feat.append((sh, hs, grey, satf))
            n_ex.append(0)
        # nuovo esempio per il tipo solo se somiglia bene anche al primo (sennò il tipo "scivola" da una carta all'altra)
        if (n_ex[t] < MAX_EXAMPLES and grey == rep_grey[t] and best < (SAME_GREY if grey else SAME_CARD) + 0.12
                and (n_ex[t] == 0 or card_sim((sh, hs, grey, satf), rep_feat[t]) >= (SAME_GREY if grey else SAME_CARD) + 0.04)):
            ex_shift.append(sh); ex_center.append(sh[4]); ex_hist.append(hs); ex_grey.append(grey); ex_type.append(t)
            ex_sat.append(satf)
            n_ex[t] += 1
        out[cid] = t
    return out, dict(enumerate(rep_img))


def merge_split_types(types, rep):
    """La stessa carta a volte finisce in due tipi (compressione diversa). Due tipi che non sono mai
    nello stesso attacco, stanno di solito nella stessa casella e si somigliano abbastanza = stesso tipo."""
    by_att, pos = {}, {}
    for (i, r, k), t in types.items():
        by_att.setdefault(i, set()).add(t)
        pos.setdefault(t, {}).setdefault((r, k), 0)
        pos[t][(r, k)] += 1
    together = set()
    for ts in by_att.values():
        for a in ts:
            for b in ts:
                if a < b:
                    together.add((a, b))
    modal = {t: max(p, key=p.get) for t, p in pos.items()}
    feats = {}
    parent = {t: t for t in pos}

    def root(t):
        while parent[t] != t:
            t = parent[t]
        return t
    ts = sorted(pos, key=lambda t: -sum(pos[t].values()))
    for x in range(len(ts)):
        for y in range(x + 1, len(ts)):
            a, b = ts[x], ts[y]
            if (min(a, b), max(a, b)) in together or modal[a] != modal[b]:
                continue
            fa = feats.setdefault(a, card_feat(rep[a]))
            fb = feats.setdefault(b, card_feat(rep[b]))
            if card_sim(fa, fb) >= ((SAME_GREY + 0.03) if (fa[2] or fb[2]) else SAME_CARD - 0.03):
                parent[root(b)] = root(a)
    return {cid: root(t) for cid, t in types.items()}


# ═════════════════════════════ Tabella ═════════════════════════════

def collect_attacks(ai, days):
    """Attacchi con esercito e risultato letti, degli ultimi `days` giorni."""
    now = time.time()
    out = []
    for k, sg in ai.meta["segments"].items():
        v = ai.meta["videos"].get(sg["video"], {})
        if v.get("status") == "excluded":
            continue
        p = ai.root / "armies" / f"{k}.jpg"
        if sg.get("pct") is None or not p.exists():
            continue
        when = v.get("added", now)
        if v.get("date"):
            try:
                when = time.mktime(time.strptime(v["date"], "%Y%m%d"))
            except ValueError:
                pass
        if days and now - when > days * 86400:
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        if sg["pct"] < MIN_FINAL_PCT or sum(1 for r, _, _ in split_cells(img) if r == 0) < MIN_ROW_CARDS:
            continue                                     # risultato o barra non credibili
        out.append({"key": k, "video": sg["video"], "pct": sg["pct"], "stars": sg.get("stars"), "img": img})
    return out


SAME_ARMY = 0.5         # due eserciti con almeno metà delle truppe principali in comune = stesso tipo di esercito
MAIN_CARDS = 8          # le prime 8 carte della barra: sempre truppe (eroi e incantesimi vengono dopo)


def build_table(ai, cfg):
    days = float(cfg.get("days", 30))
    min_att = int(cfg.get("min_attacks", 3))
    atts = collect_attacks(ai, days)
    if not atts:
        return None, "nessun attacco con esercito e risultato letti"
    cards = []
    for i, a in enumerate(atts):
        a["cells"] = {}
        for r, k, c in split_cells(a["img"]):
            cards.append(((i, r, k), c))
            a["cells"][(r, k)] = c
    types, rep = group_cards(cards)
    types = merge_split_types(types, rep)
    # un tipo vale se compare in almeno 3 attacchi (lo sfondo dietro le caselle vuote e le scritte
    # dello streamer cambiano sempre: restano tipi da 1-2 volte e non contano)
    seen = {}
    for (i, r, k), t in types.items():
        seen.setdefault(t, set()).add(i)
    valid = {t for t, occ in seen.items() if len(occ) >= 3}
    for i, a in enumerate(atts):
        a["types"] = {t for (j, r, k), t in types.items() if j == i and t in valid}
        # truppe principali: le prime carte della prima riga (gli eroi e gli incantesimi vengono dopo)
        a["main"] = {t for (j, r, k), t in types.items() if j == i and r == 0 and k < MAIN_CARDS and t in valid}
        a["order"], a["shown"] = [], []                 # carte da mostrare: quelle vere dell'attacco, senza doppioni
        for (j, r, k), t in sorted(types.items(), key=lambda x: (x[0][1], x[0][2])):
            if j == i and t in valid and t not in a["order"]:
                a["order"].append(t)
                c = a["cells"][(r, k)]
                a["shown"].append(rep[t] if card_feat(c)[2] else c)     # se è grigia, la versione colorata
    # eserciti simili (≥ 60% di carte in comune) → stesso tipo di esercito
    def jacc(a, b):
        return len(a & b) / max(1, len(a | b))
    # stesso tipo di esercito = stesse truppe principali (eroi con skin diverse e incantesimi diventano varianti)
    groups = []
    for a in sorted(atts, key=lambda a: -len(a["main"])):
        if len(a["main"]) < 3:
            continue
        for g in groups:
            if jacc(a["main"], g["core_main"]) >= SAME_ARMY:
                g["atts"].append(a)
                break
        else:
            groups.append({"core_main": set(a["main"]), "atts": [a]})
    for g in groups:                                     # il "cuore" del gruppo: le carte che usano quasi tutti
        cnt = {}
        for a in g["atts"]:
            for t in a["types"]:
                cnt[t] = cnt.get(t, 0) + 1
        g["core"] = {t for t, c in cnt.items() if c >= 0.6 * len(g["atts"])}
        g["count"] = cnt
    groups = [g for g in groups if len(g["atts"]) >= min_att]
    groups.sort(key=lambda g: -len(g["atts"]))
    groups = groups[:int(cfg.get("max_rows", 10))]
    for g in groups:
        A = g["atts"]
        g["n"] = len(A)
        g["triple"] = 100 * sum(1 for a in A if a["pct"] == 100) / len(A)
        g["avg"] = sum(a["pct"] for a in A) / len(A)
        withst = [a["stars"] for a in A if a["stars"] is not None]
        g["avg_stars"] = sum(withst) / len(withst) if withst else 0
        # esempio: l'attacco più simile a tutti gli altri del gruppo
        g["example"] = max(A, key=lambda a: sum(jacc(a["main"], b["main"]) + 0.5 * jacc(a["types"], b["types"]) for b in A))
        # varianti: carte usate solo da una parte del gruppo (es. con o senza un incantesimo)
        var = []
        for t, c in g["count"].items():
            if 0.2 * len(A) <= c <= 0.8 * len(A) and c >= 3 and len(A) - c >= 3:
                w = [a for a in A if t in a["types"]]
                wo = [a for a in A if t not in a["types"]]
                tw = 100 * sum(a["pct"] == 100 for a in w) / len(w)
                two = 100 * sum(a["pct"] == 100 for a in wo) / len(wo)
                aw = sum(a["pct"] for a in w) / len(w)
                awo = sum(a["pct"] for a in wo) / len(wo)
                if abs(tw - two) < 10 and abs(aw - awo) < 5:   # nessuna differenza: non interessa
                    continue
                var.append((abs(tw - two) + abs(aw - awo), t, len(w), tw, len(wo), two, frozenset(a["key"] for a in w), aw, awo))
        # due carte che si escludono a vicenda e si somigliano: è la stessa carta letta in due modi, non una variante
        keys_all = frozenset(a["key"] for a in A)
        drop = set()
        for x in var:
            for y in var:
                if x[1] < y[1] and x[6] == keys_all - y[6]:
                    if card_sim(card_feat(rep[x[1]]), card_feat(rep[y[1]])) >= 0.4:
                        drop.update((x[1], y[1]))
                    else:
                        drop.add(y[1])                     # scambio di una carta con un'altra: basta mostrarlo una volta
        out_v, seen_sets = [], set()
        for v in sorted(var, key=lambda v: -v[0]):
            if v[1] in drop or v[6] in seen_sets:          # stessa divisione degli attacchi = stessa variante
                continue
            seen_sets.add(v[6])
            out_v.append(v[:6] + v[7:9])
        g["variants"] = out_v[:2]
    return {"groups": groups, "rep": rep, "n_att": len(atts), "n_vid": len({a["video"] for a in atts}), "days": days}, None


def _font(size, bold=False):
    from PIL import ImageFont
    for p in (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else []) + [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_table(tab, th=19):
    """Immagine PNG della tabella: un esercito per riga, con le carte vere prese dai video."""
    from PIL import Image, ImageDraw
    groups, rep = tab["groups"], tab["rep"]
    S = 1.6                                              # ingrandimento delle carte
    cw, chh = int(CARD_W * S), int(CARD_H * S)
    max_cards = max([len(g["example"]["order"]) for g in groups] + [6])
    per_row = min(14, max_cards)
    army_w = per_row * (cw + 3)
    cols = [("Attacks", 110), ("3★", 110), ("Avg %", 110), ("Avg ★", 100)]
    W = 60 + army_w + 30 + sum(w for _, w in cols) + 20
    heights = []
    for g in groups:
        lines = (len(g["example"]["order"]) + per_row - 1) // per_row
        heights.append(max(1, lines) * (chh + 4) + (chh // 2 + 16 if g["variants"] else 0) + 26)
    H = 120 + sum(heights) + 50
    img = Image.new("RGB", (W, H), (24, 26, 33))
    d = ImageDraw.Draw(img)
    d.text((24, 18), f"TH{th} esports war armies", font=_font(34, True), fill=(255, 255, 255))
    d.text((24, 62), f"Last {int(tab['days'])} days · {tab['n_att']} live war attacks from {tab['n_vid']} "
                     f"video{'s' if tab['n_vid'] != 1 else ''}"
                     f" · 3★ = 100% destruction", font=_font(19), fill=(170, 176, 190))
    x_cols = 60 + army_w + 30
    y = 100
    cx = x_cols
    for name, w in cols:
        d.text((cx + w - 10 - d.textlength(name, font=_font(18, True)), y), name, font=_font(18, True), fill=(200, 205, 215))
        cx += w
    y += 30
    for gi, (g, hh) in enumerate(zip(groups, heights)):
        if gi % 2 == 0:
            d.rectangle([10, y - 4, W - 10, y + hh - 10], fill=(31, 34, 43))
        d.text((20, y + 10), f"{gi + 1}", font=_font(26, True), fill=(255, 210, 80))
        for j, c in enumerate(g["example"]["shown"]):
            r, k = divmod(j, per_row)
            card = cv2.cvtColor(cv2.resize(c, (cw, chh), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
            img.paste(Image.fromarray(card), (60 + k * (cw + 3), y + r * (chh + 4)))
        vals = [str(g["n"]), f"{g['triple']:.0f}%", f"{g['avg']:.0f}%", f"{g['avg_stars']:.1f}"]
        cx = x_cols
        for (name, w), val in zip(cols, vals):
            col = (255, 255, 255)
            if name == "3★":
                col = (90, 220, 120) if g["triple"] >= 60 else (240, 200, 80) if g["triple"] >= 35 else (240, 110, 90)
            f = _font(26, True)
            d.text((cx + w - 10 - d.textlength(val, font=f), y + 8), val, font=f, fill=col)
            cx += w
        if g["variants"]:
            vy = y + ((len(g["example"]["order"]) + per_row - 1) // per_row) * (chh + 4) + 4
            vx = 60
            sc = 0.75
            for diff, t, nw, tw, nwo, two, aw, awo in g["variants"]:
                small = cv2.cvtColor(cv2.resize(rep[t], (int(cw * sc), int(chh * sc))), cv2.COLOR_BGR2RGB)
                txt_w = f"with ({nw}): 3★ {tw:.0f}%, avg {aw:.0f}%"
                txt_wo = f"   without ({nwo}): 3★ {two:.0f}%, avg {awo:.0f}%"
                img.paste(Image.fromarray(small), (vx, vy))
                vx += int(cw * sc) + 6
                d.text((vx, vy + 4), txt_w + txt_wo, font=_font(16), fill=(185, 190, 205))
                vx += int(d.textlength(txt_w + txt_wo, font=_font(16))) + 30
        y += hh
    d.text((24, H - 36), "Cards are read from the troop bar at the start of each live war attack. "
                         "Same card = same troop/spell; heroes and pets with different skins may count as different cards.",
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
