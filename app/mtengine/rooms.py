"""
mtengine.rooms  -  which closed room is a speech bubble
=======================================================
The user's line method (see.py) finds the rooms: places a line can not leave. This decides which of
them are bubbles, where two bubbles are joined, and which text stands free. Our own code, no trained
file; it took the place of two borrowed models on 2026-12-26 (user: "there is no point in keeping
the borrowed ones anymore").

  1. does it look like a bubble? Seven measures of outline, paper and ink. For each stands in TABLE
     how much more usual a value is among bubbles than among other rooms, counted on 26 pages of
     two books (app/parity/rooms); they are added up
  2. is it the panel itself?
  3. do letters stand in it (piles.py)? Without, it has to look much more like a bubble

A line leaves through any gap, so the walls are tried with a longer reach as well (WAYS): over the
small gaps of a sketched outline, and from tip to tip of a ring of rays. A panel's edge is a wall,
too: a caption in its corner has no line of its own there. Such a room needs letters in it.

find(rgb) -> dict(bubbles=[(score, mask, x0, y0, box)], lobes=[box], text=[box], free=[box])
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

WITH, WITHOUT, DARK = 3.0, 7.0, 4.0
FAR = 5.5                                         # found with a longer reach only
SURE = 10.0                                       # the same without letters seen in it: large ones are not always known as letters
AGAIN = 7.0                                       # letters hang on its line: tried with the outline cleaned
PANEL = 0.7                                       # of its panel: it is the panel
LEAST, MOST = 0.0003, 0.30                         # share of the page
SIDE = 120                                        # the shorter side of a room when it is measured
BRIDGES = (1, 0, True)                             # with the loose ends of lines joined
WAYS = ((1, 0), (2, 0), (1, 2, False), (2, 1), (1, 4), (1, 8), BRIDGES)   # (page enlarged, how far a wall reaches, for a page 1600 high)
# False: the edges of the panels are no walls. They cut a bubble in two that lies across two panels
GAP = 9                                            # a loose end of a line reaches over a gap of this many pixels
FREE = 0.15                                        # share of ink just outside: the balloon 0.01, faces 0.43 and 0.49
SILENT = -2.0                                      # evidence for letters in it: less, and no marks either, is no bubble
SMALL = 0.006                                     # share of the page: what is looked for on the enlarged one
NAMES = ("round", "even paper", "fills its hull", "pieces of ink", "ink in the middle", "share of ink", "white paper")
_TABLE = None


def table():
    global _TABLE
    if _TABLE is None:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rooms.json"), encoding="utf-8") as f:
            _TABLE = [(np.array(q["cuts"]), np.array(q["worth"])) for q in json.load(f)["measures"]]
    return _TABLE


def whole(m):
    """The room without the notches that letters touching its line cut into it"""
    k = max(3, int(0.16 * min(m.shape))) | 1
    k = min(k, 41)
    pad = np.pad(m, k).astype(np.uint8)
    shut = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[k:-k, k:-k]
    return shut > 0


def white_of(gray):
    return max(200.0, float(np.percentile(gray[::4, ::4], 98)))


def measures(gray, m, x, y, white=None):
    """The seven numbers of one room (mask m at x, y), every room at the same size: in a bubble of
    40 pixels one pixel more or less decided. Paper against the page's own white, and coarse: a scan
    with a white of 254 instead of 255 is no other kind of bubble (that cost 11 on one page)"""
    white = white or white_of(gray)
    c = gray[y:y + m.shape[0], x:x + m.shape[1]]
    k = SIDE / float(min(m.shape))
    size = (max(8, int(round(m.shape[1] * k))), max(8, int(round(m.shape[0] * k))))
    c = cv2.resize(c, size, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    m = cv2.resize(m.astype(np.uint8) * 255, size, interpolation=cv2.INTER_LINEAR if k > 1 else cv2.INTER_AREA) > 127
    if not m.any():                                  # threads one point wide are gone at that size: no room for a word
        return None                                  # (this ended the search for the whole page: 16 of 422, 2026-12-28)
    area = float(m.sum())
    pad = np.pad(m, 2).astype(np.uint8)
    deep = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[2:-2, 2:-2]
    dark = (c < 128) & m
    ink = dark & (deep > 2)
    edge = max(cv2.findContours(pad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    way = cv2.arcLength(cv2.approxPolyDP(edge, 1.5, True), True)
    paper = c[m & (cv2.dilate(dark.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0) & (deep > 3)]
    tone = float(np.median(paper)) if paper.size else 0.0
    pieces = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)[2][1:, cv2.CC_STAT_AREA]
    pieces = pieces[pieces >= 6]
    return (4 * np.pi * area / max(1.0, way) ** 2, -float((np.abs(paper - tone) > 24).mean()) if paper.size else -1.0,
            area / max(1.0, cv2.contourArea(cv2.convexHull(edge))), len(pieces), float(np.median(deep[ink]) / deep.max()) if ink.any() else 0.0,
            ink.sum() / area, min(1.0, round(tone / white * 10) / 10))


def score(values):
    if values is None:
        return -99.0
    return float(sum(worth[int(np.digitize(v, cuts))] for v, (cuts, worth) in zip(values, table())))


def letters(gray):
    """Companies of letters, as the line method sorts them: [dict(box, things, sure, tidy)]"""
    from . import piles, see
    own = piles.Piles(gray.shape)
    own.kind[:] = piles.DRAWING
    piles._letters(see.Seen(gray), own, None)
    return own.letters


def _in(box, m, x, y):
    """share of a box that lies in the room"""
    x1, y1, x2, y2 = (int(v) for v in box)
    a, b, c, d = max(x1, x), max(y1, y), min(x2, x + m.shape[1]), min(y2, y + m.shape[0])
    return float(m[b - y:d - y, a - x:c - x].sum()) / max(1, (x2 - x1) * (y2 - y1)) if c > a and d > b else 0.0


def _a_letter(ink, box):
    """A room of a letter's shape with a sign of its own size right above, below or beside it and white
    along that row: no bubble but a letter with a box in it, as in "country" or "day" (outside a bubble
    those were taken for bubbles). In a letter stand one or two pieces; with more it takes neighbours on
    three sides: without that three real bubbles of 227 went"""
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = x2 - x1, y2 - y1
    s, r = max(w, h), 0.62 * max(w, h)
    if s > 1.5 * min(w, h) or s > 0.12 * ink.shape[0]:
        return False
    middle = ink[y1 + h // 6:y2 - h // 6, x1 + w // 6:x2 - w // 6].astype(np.uint8)
    need = 3 if (cv2.connectedComponentsWithStats(middle)[2][1:, cv2.CC_STAT_AREA] > 6).sum() > 2 else 1
    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        for pitch in (1.0, 1.1, 1.2, 1.35, 1.5):
            x, y = (x1 + x2) / 2 + dx * pitch * s, (y1 + y2) / 2 + dy * pitch * s
            a, b, c, d = int(x - r), int(y - r), int(x + r), int(y + r)
            if a < 0 or b < 0 or c >= ink.shape[1] or d >= ink.shape[0]:
                continue
            m = ink[b:d, a:c]
            ys, xs = np.nonzero(m)
            if not 0.06 * s * s <= len(xs) or m.mean() >= 0.5 or max(np.ptp(xs), np.ptp(ys)) + 1 < 0.55 * s:
                continue
            if not (m[:, 0].any() or m[:, -1].any() if dy else m[0].any() or m[-1].any()):
                need -= 1
                break
        if need == 0:
            return True
    return False


def _around(ink, m, x, y):
    """Share of ink in a band just outside a room. A sketched balloon stands on empty paper; a face,
    closed by a bridge as well, has hair and clothes round it"""
    a, b = max(0, x - 12), max(0, y - 12)
    part = ink[b:y + m.shape[0] + 12, a:x + m.shape[1] + 12]
    room = np.zeros(part.shape, np.uint8)
    room[y - b:y - b + m.shape[0], x - a:x - a + m.shape[1]] = m
    grow = lambda n: cv2.dilate(room, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))) > 0
    band = grow(12) & ~grow(5)
    return float(part[band].mean()) if band.any() else 1.0


def _of_panel(box, panels):
    x1, y1, x2, y2 = box
    return max([max(0, min(px + pw, x2) - max(px, x1)) * max(0, min(py + ph, y2) - max(py, y1)) / float(max(1, pw * ph)) for px, py, pw, ph in panels] or [0.0])


def lobes(m, x, y, texts):
    """Joined bubbles: a neck between two wide parts, and a text in each. -> [box] or []"""
    if len(texts) < 2:
        return []
    deep = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    most = float(deep.max())
    for t in np.linspace(0.2, 0.92, 25) * most:
        n, lab = cv2.connectedComponents((deep > t).astype(np.uint8), connectivity=4)
        if n < 3:
            continue
        held = {}
        for q in texts:                            # each text to the part nearest its middle
            cx, cy = (q[0] + q[2]) / 2 - x, (q[1] + q[3]) / 2 - y
            ys, xs = np.nonzero(lab)
            k = int(lab[ys, xs][np.argmin((ys - cy) ** 2 + (xs - cx) ** 2)])
            held.setdefault(k, []).append(q)
        wide = {k: float(deep[lab == k].max()) for k in held}
        parts = [k for k in held if t < 0.95 * wide[k]]          # the neck is narrower than the part
        if len(parts) < 2:
            continue
        far = np.stack([cv2.distanceTransform((lab != k).astype(np.uint8), cv2.DIST_L2, 5) for k in parts])
        own = far.argmin(0)
        out = []
        for i in range(len(parts)):
            ys, xs = np.nonzero(m & (own == i))
            out.append((x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1))
        return out
    return []


def _marks(gray, m, x, y):
    """The groups of ink in a room, as boxes: what can be a text of its own"""
    c = gray[y:y + m.shape[0], x:x + m.shape[1]]
    deep = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ink = ((c < 128) & m & (deep > 3)).astype(np.uint8)
    n, _lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink, np.ones((13, 13), np.uint8)), connectivity=8)
    return [(x + int(q[0]) + 6, y + int(q[1]) + 6, x + int(q[0] + q[2]) - 6, y + int(q[1] + q[3]) - 6) for q in st[1:] if q[2] > 14 and q[3] > 14]


def _drawn(gray, fine=None):
    """Where something is drawn, as in lines.something; on the enlarged page with the paper of the page"""
    from . import see
    if fine is None:
        return see.something(gray)
    paper = cv2.morphologyEx(cv2.GaussianBlur(gray, (3, 3), 0), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    paper = cv2.resize(paper, (fine.shape[1], fine.shape[0]), interpolation=cv2.INTER_LINEAR)
    return (cv2.subtract(paper, fine) > 60) | (fine < 100)


def _tips(ink, r=6):
    """The loose ends of lines: (x, y, direction). On a small ring round an end the line is met once"""
    turn = np.arange(24) * 2 * np.pi / 24
    h, w = ink.shape
    # how much of its ring is ink, for all points at once; only where it is little can a line end
    round_ = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    for a in turn:
        round_[r + int(round(r * np.sin(a))), r + int(round(r * np.cos(a)))] += 1
    much = cv2.filter2D(ink.astype(np.uint8), cv2.CV_8U, round_, borderType=cv2.BORDER_CONSTANT)
    ys, xs = np.nonzero(ink & (much > 0) & (much <= 7))
    k = (xs > r) & (ys > r) & (xs < w - r - 1) & (ys < h - r - 1)
    xs, ys = xs[k], ys[k]
    ring = np.stack([ink[ys + int(round(r * np.sin(a))), xs + int(round(r * np.cos(a)))] for a in turn], 1)
    end = ((ring & ~np.roll(ring, 1, 1)).sum(1) == 1) & (ring.sum(1) <= 7)
    xs, ys, ring = xs[end], ys[end], ring[end]
    if not len(xs):
        return []
    m = np.zeros(ink.shape, np.uint8)
    m[ys, xs] = 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    lab = lab[ys, xs]
    u, v = np.bincount(lab, -(ring @ np.cos(turn)), n), np.bincount(lab, -(ring @ np.sin(turn)), n)
    size = np.hypot(u, v) + 1e-6
    u, v = u / size, v / size
    order = np.lexsort((xs * u[lab] + ys * v[lab], lab))         # the farthest pixel of each is its tip
    last = order[np.r_[np.nonzero(np.diff(lab[order]))[0], len(order) - 1]]
    return [(int(xs[i]), int(ys[i]), float(u[lab[i]]), float(v[lab[i]])) for i in last if st[lab[i], cv2.CC_STAT_AREA] <= 60]


def _bridged(ink, far=GAP):
    """The page with short bridges: from each loose end straight ahead until something is met (the line
    method). Closes the gaps of a sketched outline and makes no letter thicker"""
    h, w = ink.shape
    out = ink.astype(np.uint8)
    tips = _tips(ink)
    if not tips:
        return out > 0
    x, y, u, v = (np.array(q)[:, None] for q in zip(*tips))      # all ends and all eleven directions at once
    a = np.deg2rad(np.arange(-50, 51, 10))[None]
    du, dv = u * np.cos(a) - v * np.sin(a), u * np.sin(a) + v * np.cos(a)
    goes, left = np.ones(du.shape, bool), np.zeros(du.shape, bool)
    met = np.full(du.shape, 99)
    for d in range(1, far + 1):
        px, py = np.round(x + d * du).astype(int), np.round(y + d * dv).astype(int)
        goes &= (px >= 0) & (px < w) & (py >= 0) & (py < h)
        there = goes & ink[py.clip(0, h - 1), px.clip(0, w - 1)]
        met[there & left & (d > 2)] = d
        goes &= ~(there & (left | (d > 4)))
        left |= goes & ~there
    first = met.argmin(1)
    for i in np.flatnonzero(met.min(1) < 99):
        k, d = first[i], met[i, first[i]]
        cv2.line(out, (int(x[i, 0]), int(y[i, 0])), (int(round(x[i, 0] + d * du[i, k])), int(round(y[i, 0] + d * dv[i, k]))), 1, 2)
    return out > 0


def _rooms(some, panels, reach, least, most):
    """The closed rooms of a size that counts, back at the drawn line: (mask, x, y).
    reach: how far the walls reach"""
    h, w = some.shape
    if reach:
        some = some.astype(np.uint8)
        for px, py, pw, ph in panels:
            cv2.rectangle(some, (int(px), int(py)), (int(px + pw), int(py + ph)), 1, 3)
        some = cv2.dilate(some, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))) > 0
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 3, 2 * reach + 3))
    empty = cv2.erode((~some).astype(np.uint8), np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(empty, connectivity=4)
    side = st[1:, cv2.CC_STAT_WIDTH] * st[1:, cv2.CC_STAT_HEIGHT]
    for k in np.flatnonzero((side >= 0.5 * least) & (st[1:, cv2.CC_STAT_AREA] <= most) & (st[1:, cv2.CC_STAT_AREA] >= 0.25 * least)
                            & (np.minimum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= 12)) + 1:
        x, y, bw, bh = (int(v) for v in st[k][:4])
        m = np.pad((lab[y:y + bh, x:x + bw] == k).astype(np.uint8), reach + 1)
        edge = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        cv2.drawContours(m, [edge], -1, 1, -1)          # with what stands in it
        m = cv2.dilate(m, grow) > 0
        x, y = x - reach - 1, y - reach - 1
        a, b = max(0, -x), max(0, -y)
        yield m[b:min(m.shape[0], h - y), a:min(m.shape[1], w - x)], x + a, y + b


def _smaller(m, x, y, z):
    """A room found on the page enlarged z times -> on the page"""
    x0, y0, x1, y1 = x // z, y // z, -(-(x + m.shape[1]) // z), -(-(y + m.shape[0]) // z)
    big = np.zeros(((y1 - y0) * z, (x1 - x0) * z), np.uint8)
    big[y - y0 * z:y - y0 * z + m.shape[0], x - x0 * z:x - x0 * z + m.shape[1]] = m
    return cv2.resize(big * 255, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) > 127, x0, y0


def _light(gray, words, panels, need, need_without, ways=WAYS):
    h, w = gray.shape
    out = []
    fine = small = None
    drawn = _drawn(gray)
    inks = (drawn, _drawn(255 - gray))              # black letters on white, white ones on black
    white = white_of(gray)
    for z, reach, *edges in ways:
        walls = panels if edges != [False] else ()
        step = int(round(reach * z * h / 1600.0))
        if z == 1:
            joined = _bridged(drawn) if edges == [True] else None
            found = _rooms(drawn if joined is None else joined, walls, step, LEAST * h * w, MOST * h * w)
        else:                                       # small ones: letters and line are a pixel apart there
            if fine is None:
                fine = cv2.resize(gray, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
                small = _drawn(gray, fine)
            found = _rooms(small, [tuple(v * z for v in q) for q in walls], step, LEAST * h * w * z * z, SMALL * h * w * z * z)
        for m, x, y in found:
            here, bx, by = (m, x, y) if z == 1 else _smaller(m, x, y, z)
            box = (bx, by, bx + here.shape[1], by + here.shape[0])
            if not LEAST * h * w <= here.sum() <= (MOST if z == 1 else SMALL) * h * w or min(here.shape) < 12 or _of_panel(box, panels) >= PANEL:
                continue
            if edges == [True]:                     # only what a bridge has closed, on empty paper
                near = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                if not ((joined & ~drawn)[y:y + m.shape[0], x:x + m.shape[1]] & near).any() or _around(drawn, m, x, y) > FREE:
                    continue
            if edges == [False] and max([_in(box, np.ones((ph, pw), bool), px, py) for px, py, pw, ph in ((int(v) for v in q) for q in panels)] or [1.0]) > 0.95:
                continue                            # lies in one panel: the other searches are for that
            inside = [q["box"] for q in words if _in(q["box"], here, bx, by) > 0.8]
            if (reach or z > 1 or edges) and any(_in(q[4], here, bx, by) > 0.5 or _in(box, q[1], q[2], q[3]) > 0.5 for q in out):
                continue
            core = cv2.erode(np.pad(m, 1).astype(np.uint8), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0       # a step off the line, as counted
            if not core.any():
                continue
            page = gray if z == 1 else fine
            s = score(measures(page, core, x, y, white))
            good = s > (max(need, FAR) if reach and inside else SURE if reach and z == 1 else FAR + 2 if reach or edges == [True] else need if inside else need_without)
            if not good and s > -8 and (inside or z > 1 or edges == [True]):       # letters hang on its line: with the outline cleaned
                s = score(measures(page, whole(core), x, y, white))
                good = s > AGAIN
                if good:
                    m = whole(m)
                    here, bx, by = (m, x, y) if z == 1 else _smaller(m, x, y, z)
                    box = (bx, by, bx + here.shape[1], by + here.shape[0])
            if good and not any(_a_letter(k, box) for k in inks):
                out.append((s, here, bx, by, box, _marks(gray, here, bx, by) or inside, reach))
    return out


def silent(gray, m, x, y):
    """Is there perhaps no character in it: a face, a frame, a hand? Only a doubt. Letters written by
    hand look as strange as a face, so the reader has the last word (mt_bubbles.heard)"""
    from . import texts
    best, marks = texts.speaks(gray, np.asarray(m) > 0, int(x), int(y))
    return not marks and best <= SILENT


def find(rgb):
    from . import ours
    gray = ours._gray(rgb)
    other = 255 - gray                              # the other way round: white letters in a black bubble
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as side:              # neither waits for the other
        words, pale = side.submit(letters, gray), side.submit(letters, other)
        panels = [a[:4] for a in ours.Panels().find(rgb)]
        words, pale = words.result(), [q for q in pale.result() if q["tidy"]]
        black = side.submit(lambda: _light(other, pale, panels, DARK, 1e9, ((1, 0),)))
        found = _light(gray, words, panels, WITH, WITHOUT)
        black = black.result()
    found += [q for q in black if not any(_in(q[4], o[1], o[2], o[3]) > 0.5 or _in(o[4], q[1], q[2], q[3]) > 0.5 for o in found)]
    # a room round a bubble (the panel's rest) is none itself, unless it has a text of its own
    keep = []
    for q in sorted(found, key=lambda q: int(q[1].sum())):
        held = [o for o in keep if _in(o[4], q[1], q[2], q[3]) > 0.7]
        if held and not any(all(_in(t, o[1], o[2], o[3]) < 0.5 for o in held) for t in q[5]):
            continue
        keep.append(q)
    out = dict(bubbles=[q[:5] for q in keep], lobes=[], text=[], free=[])
    for q in keep:
        out["lobes"] += lobes(q[1], q[2], q[3], q[5])
        out["text"] += q[5]
    out["free"] = [q["box"] for q in words if q["tidy"] and not any(_in(q["box"], o[1], o[2], o[3]) > 0.5 for o in keep)]
    return out
