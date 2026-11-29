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
STATS_VERSION = 1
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


def army_cells(im, btn):
    """Le carte delle due righe della barra. La griglia parte dal pulsante; passo e inizio si regolano
    sui bordi delle prime carte (le truppe, una attaccata all'altra). Ritorna [[carta, ...], [...]]."""
    bx, by, s, _ = btn
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    w, h = int(round(CARD_W * s)), int(round(CARD_H * s))
    x0, y0 = bx + 113 * s, by + 18 * s
    best = (-1.0, 0, 36.4 * s, 0)
    for dy in range(-3, 4):
        for dx in range(-6, 7):
            for p in np.arange(35.0, 38.01, 0.2) * s:
                sc = sum(_side(gx, gy, int(round(x0 + dx + k * p)), int(round(y0 + dy)), w, h) for k in range(8))
                if sc > best[0]:
                    best = (sc, dx, p, dy)
    _, dx, pitch, dy = best
    rows = []
    for r in range(2):
        row, empty = [], 0
        for k in range(NCOL):
            ex, ey = x0 + dx + k * pitch, y0 + dy + r * 48 * s
            if ex + w >= im.shape[1] - 3 or ey + h >= im.shape[0] - 3:
                break
            gxs, gys = int(round(ex)), int(round(ey))
            base = _side(gx, gy, gxs, gys, w, h)
            cand = (base, gxs, gys)
            for ddx in (-3, -2, -1, 1, 2, 3):              # eroi e animali a volte un po' spostati
                for ddy in (-1, 0, 1):
                    sc = _side(gx, gy, gxs + ddx, gys + ddy, w, h)
                    if sc > cand[0] * 1.3:
                        cand = (sc, gxs + ddx, gys + ddy)
            _, x, y = cand
            crop = cv2.resize(im[y:y + h, x:x + w], (CARD_W, CARD_H), interpolation=cv2.INTER_AREA)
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
        rows.append(row)
    return rows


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


# ═════════════════════════════ Analisi degli attacchi di un video ═════════════════════════════

def _grab_all(src, headers, times):
    with ThreadPoolExecutor(4) as ex:
        frames = list(ex.map(lambda t: ca.grab(src, t, headers), times))
    return [(t, norm(f)) for t, f in zip(times, frames) if f is not None]


def analyze_segment(ai, skey, src, headers=None, prev_t1=None, next_t0=None):
    """Esercito all'inizio e risultato alla fine di un attacco; salva in attack_index/armies."""
    sg = ai.meta["segments"][skey]
    t0, t1 = sg["t0"], sg["t1"]
    info = {"army_t": None, "pct": None, "stars": None}
    # esercito: il primo fotogramma in diretta con il pulsante e la barra (prima che le truppe si consumino)
    times = [t for t in (t0 + d for d in (-12, -8, -4, 0, 4, 8)) if t >= 0 and (prev_t1 is None or t > prev_t1 + 3)]
    for t, im in _grab_all(src, headers, times):
        btn = war_button(im)
        if btn is None or ca.live_label_box(im) is None:
            continue
        rows = army_cells(im, btn)
        if sum(c is not None for r in rows for c in r) >= 4:
            (ai.root / "armies").mkdir(exist_ok=True)
            cv2.imwrite(str(ai.root / "armies" / f"{skey}.jpg"), cells_image(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
            info["army_t"] = int(t)
            break
    # risultato: alla fine dell'attacco (prima che inizi il successivo) la percentuale è la più alta:
    # si guarda dall'ultimo fotogramma all'indietro e ci si ferma alla prima lettura buona
    times = [t for t in (t1 + d for d in range(-6, 24, 3)) if next_t0 is None or t < next_t0 - 3]
    reads = []
    for t, im in sorted(_grab_all(src, headers, times), key=lambda x: -x[0]):
        r = read_result(im)
        if r and (r["pct"] is not None or r["stars"]):
            reads.append((t, r))
            if r["pct"] is not None:
                break
    if reads:
        pcts = [r["pct"] for _, r in reads if r["pct"] is not None]
        info["pct"] = max(pcts) if pcts else None
        info["stars"] = max(r["stars"] for _, r in reads)
        if info["pct"] == 100:
            info["stars"] = 3
        elif info["stars"] == 3 and info["pct"] is None:
            info["pct"] = 100
        tbest, rbest = max(reads, key=lambda x: (x[1]["pct"] or -1, x[1]["stars"]))
        (ai.root / "armies").mkdir(exist_ok=True)
        cv2.imwrite(str(ai.root / "armies" / f"{skey}_end.jpg"), rbest["crop"], [cv2.IMWRITE_JPEG_QUALITY, 85])
        info["res_t"] = int(tbest)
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


def card_feat(c):
    """Forma (gradienti, 9 piccoli spostamenti) + colore (istogramma tinta/saturazione)."""
    a = _art(c, (24, 19))
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    G = np.dstack([cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)])
    sh = []
    for dy in (0, 2, 4):
        for dx in (0, 2, 4):
            v = G[dy:dy + 15, dx:dx + 20].ravel().copy()
            sh.append(v / (np.linalg.norm(v) + 1e-6))
    hst = cv2.calcHist([cv2.cvtColor(a, cv2.COLOR_BGR2HSV)], [0, 1], None, [18, 4], [0, 180, 40, 256]).ravel()
    hst = hst - hst.mean()
    hst /= (np.linalg.norm(hst) + 1e-6)
    return np.array(sh, np.float32), hst.astype(np.float32)


SAME_CARD = 0.62


def group_cards(cards):
    """cards: [(id, img)]. Raggruppa le carte uguali. Ritorna {id: tipo} e {tipo: immagine}.
    Ogni tipo tiene fino a 4 esempi (la stessa carta può apparire un po' diversa da uno stream all'altro)."""
    ex_shift, ex_center, ex_hist, ex_type = [], [], [], []
    rep_img, n_ex = [], []
    out = {}
    for cid, img in cards:
        sh, hs = card_feat(img)
        t, best = None, -1.0
        if ex_center:
            C = np.array(ex_center)                      # (E, D)
            S = np.array(ex_shift)                       # (E, 9, D)
            Hh = np.array(ex_hist)
            s1 = (S @ sh[4]).max(1)                      # carta (centro) contro gli esempi spostati
            s2 = (sh @ C.T).max(0)                       # carta spostata contro gli esempi (centro)
            sim = 0.5 * np.maximum(s1, s2) + 0.5 * (Hh @ hs)
            j = int(sim.argmax())
            best = float(sim[j])
            if best >= SAME_CARD:
                t = ex_type[j]
        if t is None:
            t = len(rep_img)
            rep_img.append(img)
            n_ex.append(0)
        if (best < SAME_CARD + 0.12) and n_ex[t] < 4:   # esempio nuovo per questo tipo
            ex_shift.append(sh); ex_center.append(sh[4]); ex_hist.append(hs); ex_type.append(t)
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
            shape = max(float((fa[0][4][None, :] * fb[0]).sum(1).max()), float((fb[0][4][None, :] * fa[0]).sum(1).max()))
            if 0.5 * shape + 0.5 * float(fa[1] @ fb[1]) >= SAME_CARD - 0.12:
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
        out.append({"key": k, "video": sg["video"], "pct": sg["pct"], "stars": sg.get("stars"), "img": img})
    return out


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
        a["order"], a["shown"] = [], []                 # carte da mostrare: quelle vere dell'attacco, senza doppioni
        for (j, r, k), t in sorted(types.items(), key=lambda x: (x[0][1], x[0][2])):
            if j == i and t in valid and t not in a["order"]:
                a["order"].append(t)
                a["shown"].append(a["cells"][(r, k)])
    # eserciti simili (≥ 60% di carte in comune) → stesso tipo di esercito
    def jacc(a, b):
        return len(a & b) / max(1, len(a | b))
    groups = []
    for a in sorted(atts, key=lambda a: -len(a["types"])):
        if len(a["types"]) < 3:
            continue
        for g in groups:
            if jacc(a["types"], g["core"]) >= 0.6:
                g["atts"].append(a)
                break
        else:
            groups.append({"core": set(a["types"]), "atts": [a]})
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
        g["example"] = max(A, key=lambda a: sum(jacc(a["types"], b["types"]) for b in A))
        # varianti: carte usate solo da una parte del gruppo (es. con o senza un incantesimo)
        var = []
        for t, c in g["count"].items():
            if 0.2 * len(A) <= c <= 0.8 * len(A) and c >= 2 and len(A) - c >= 2:
                w = [a for a in A if t in a["types"]]
                wo = [a for a in A if t not in a["types"]]
                tw = 100 * sum(a["pct"] == 100 for a in w) / len(w)
                two = 100 * sum(a["pct"] == 100 for a in wo) / len(wo)
                var.append((abs(tw - two), t, len(w), tw, len(wo), two, frozenset(a["key"] for a in w)))
        # due carte che si escludono a vicenda e si somigliano: è la stessa carta letta in due modi, non una variante
        keys_all = frozenset(a["key"] for a in A)
        drop = set()
        for x in var:
            for y in var:
                if x[1] < y[1] and x[6] == keys_all - y[6]:
                    fa, fb = card_feat(rep[x[1]]), card_feat(rep[y[1]])
                    shape = max(float((fa[0][4][None, :] * fb[0]).sum(1).max()), float((fb[0][4][None, :] * fa[0]).sum(1).max()))
                    if 0.5 * shape + 0.5 * float(fa[1] @ fb[1]) >= 0.4:
                        drop.update((x[1], y[1]))
        g["variants"] = [v[:6] for v in sorted(var, key=lambda v: -v[0]) if v[1] not in drop][:2]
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
    d.text((24, 62), f"Last {int(tab['days'])} days · {tab['n_att']} live war attacks from {tab['n_vid']} videos"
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
            for diff, t, nw, tw, nwo, two in g["variants"]:
                small = cv2.cvtColor(cv2.resize(rep[t], (int(cw * sc), int(chh * sc))), cv2.COLOR_BGR2RGB)
                txt_w = f"with  → 3★ {tw:.0f}% ({nw})"
                txt_wo = f"   without → 3★ {two:.0f}% ({nwo})"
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
               f"{tab['n_att']} live war attacks from {tab['n_vid']} videos")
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
