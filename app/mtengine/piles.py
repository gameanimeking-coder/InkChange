"""
mtengine.piles  -  sorting what the lines have seen
===================================================
The app uses it for bubbles and for website names on single pages. see.py adds and judges nothing; here everything gets its pile:

    page = panels (frames) + bubbles + letters + drawing + paper

Every point of the page lies on exactly one pile, so nothing can get lost: a thing only moves from one
pile to another. A letter is on the letter pile as
    READ    the reader has found it already
    SURE    it looks like a letter in every measure
    MAYBE   it could be one. A false one does no harm, the reader sends it back (user, 2026-12-25);
            one that is dropped here nobody gets back
Only READ may be erased or painted.

sections(seen, speeches, gaps) -> Piles with panels and bubbles, for see.inside()
sort(seen, piles, speeches)    -> the same with every point on its pile
"""
from __future__ import annotations

import cv2
import numpy as np

from . import frames, lines
from .see import _grow

PAPER, FRAME, BUBBLE, READ, SURE, MAYBE, DRAWING = range(7)
NAMES = ("paper", "panels", "bubbles", "letters read", "letters sure", "letters maybe", "drawing")


class Piles:
    def __init__(self, shape):
        self.within = np.zeros(shape, np.uint8)      # 1.. panels, 100.. bubbles, 0 outside
        self.kind = np.zeros(shape, np.uint8)        # the pile of every point
        self.panels, self.bubbles, self.letters = [], [], []


def sections(seen, speeches=(), gaps=(0, 0)):
    h, w = seen.gray.shape
    p = Piles((h, w))
    size = {}
    for i, (_x1, _y1, _x2, _y2, own) in enumerate(lines.find(seen.gray, speeches, gaps)):
        m = cv2.resize(own.astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
        p.within[m > 0] = i + 1
        size[i + 1] = int(m.sum())
        edge, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        p.panels.append(max(edge, key=len))
    p.bubbles = [_with(r, dark) for dark, found in ((False, seen.rooms), (True, seen.dark_rooms)) for r in found
                 if _bubble(r, dark, p.within, size, speeches)]
    for i, b in enumerate(p.bubbles[:150]):
        x, y, bw, bh = b["box"]
        m = np.pad(b["mask"], 3)
        b["edge"], _ = cv2.findContours(cv2.dilate(m, np.ones((3, 3), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(x - 3, y - 3))
        cv2.drawContours(p.within, b["edge"], -1, 100 + i, -1)
    return p


def _with(room, dark):
    room["dark"] = dark
    return room


def _bubble(room, dark, within, size, speeches):
    """A closed room smaller than half its panel with a text lying IN it, or a round one with a few
    small marks in the middle ("?", "......")."""
    x, y, bw, bh = room["box"]
    m = room["mask"] > 0
    area = int(m.sum())
    home = np.bincount(within[y:y + bh, x:x + bw][m], minlength=256)
    home[0] = 0
    if home.any() and area >= 0.5 * size.get(int(home.argmax()), 1e9) or not home.any() and room["page"] > 0.25:
        return False
    text = 0
    for q in speeches:
        a, b, c, d = (int(v) for v in q)
        z = m[max(0, b - y):max(0, d - y), max(0, a - x):max(0, c - x)]
        if z.sum() >= 0.7 * max(1, (c - a) * (d - b)):
            text += int(z.sum())
    if text >= (0.15 if not dark else 0.12) * area:
        return not dark or room["solid"] > 0.75
    marks = [q for q in room["marks"] if q[2] * q[3] >= 9]
    if dark or room["kind"] != "circle" or room["fit"] < 0.86 or room["solid"] < 0.9 or not 1 <= len(marks) <= 14 or not 0.01 < room["ink"] < 0.3:
        return False
    if not 0.0008 < area / within.size < 0.06:
        return False
    a, b = min(q[0] for q in marks), max(q[0] + q[2] for q in marks)
    c, d = min(q[1] for q in marks), max(q[1] + q[3] for q in marks)
    return a > 0.1 * bw and b < 0.9 * bw and c > 0.06 * bh and d < 0.94 * bh and abs((a + b) / 2 - bw / 2) < 0.16 * bw and abs((c + d) / 2 - bh / 2) < 0.16 * bh


def sort(seen, p, speeches=()):
    gray = seen.gray
    h, w = gray.shape
    kind = p.kind
    bright = cv2.morphologyEx(cv2.GaussianBlur(gray, (3, 3), 0), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)).astype(np.int16)
    kind[:] = np.where((p.within == 0) & (gray > 235), PAPER, DRAWING)

    strip = np.zeros((h, w), np.uint8)               # frames: long straight thin ink along a panel's edge
    for edge in p.panels:
        cv2.drawContours(strip, [edge], -1, 1, 21)
    kind[_frame(gray) & (strip > 0)] = FRAME

    marks = np.zeros((h, w), bool)
    for b in p.bubbles:                              # a bubble: its room and its outline; what differs in it is letters
        z = np.zeros((h, w), np.uint8)
        cv2.drawContours(z, b["edge"], -1, 1, -1)
        core = cv2.erode(z, np.ones((7, 7), np.uint8)) > 0
        ring = _grow(z, 9)
        ring &= (kind != FRAME) & ((gray < 170) | (z > 0) if not b["dark"] else (z > 0) | (gray > 90))
        kind[ring] = BUBBLE
        if core.any():
            b["tone"] = int(np.median(gray[core]))
            differs = core & (np.abs(gray.astype(int) - b["tone"]) > 40)
            if b["dark"]:                            # black hangs together with black clothes: only at the text
                differs &= _boxes(speeches, (h, w), 14)
            marks |= differs
    kind[_grow(marks, 3) & (kind == BUBBLE)] = READ

    box = _boxes(speeches, (h, w), 3)
    letters = ((bright - gray) > 40) & box
    deep = cv2.morphologyEx(cv2.GaussianBlur(gray, (3, 3), 0), cv2.MORPH_OPEN, np.ones((41, 41), np.uint8)).astype(np.int16)
    for q in speeches:                               # white letters on black: the white is the letter
        a, b, c, d = (max(0, int(v)) for v in q)
        part = gray[b:d, a:c]
        if part.size and np.median(part) < 110:
            letters[max(0, b - 3):d + 4, max(0, a - 3):c + 4] = (gray.astype(np.int16) - deep)[max(0, b - 3):d + 4, max(0, a - 3):c + 4] > 60
    kind[_grow(letters, 3) & (kind == DRAWING)] = READ

    _letters(seen, p, box)
    return p


def _boxes(speeches, shape, more):
    box = np.zeros(shape, bool)
    for q in speeches:
        a, b, c, d = (int(v) for v in q)
        box[max(0, b - more):d + more + 1, max(0, a - more):c + more + 1] = True
    return box


def _frame(gray):
    ink = (gray < 130).astype(np.uint8)
    out = np.zeros(gray.shape, np.uint8)
    for long, across in (((1, 41), (9, 1)), ((41, 1), (1, 9))):
        line = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(long, np.uint8))
        fat = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(across, np.uint8))
        cross = fat & (1 - cv2.morphologyEx(fat, cv2.MORPH_OPEN, np.ones(long, np.uint8)))    # a letter that runs over it stays
        out |= line & (1 - cv2.dilate(cross, np.ones((3, 3), np.uint8)))
    return out > 0


def _gap(a, b):
    return float(np.hypot(max(0, max(a[0], b[0]) - min(a[2], b[2])), max(0, max(a[1], b[1]) - min(a[3], b[3]))))


def _letters(seen, p, box):
    """The drawing pile again: what in it could be a letter goes over to the letter pile."""
    h, w = seen.gray.shape
    kind = p.kind
    # the frame out first: a letter that touches it is a thing of its own then
    gray = np.where(kind == FRAME, 255, seen.gray).astype(np.uint8)
    gray[(kind == BUBBLE) | (kind == READ)] = 255
    from .see import things
    lab, found = things(gray, 14, 8)                 # what is smaller stays out below anyway
    p.lab, p.found = lab, found
    could = []
    for t in found:
        width = t["body"] if t["hollow"] > 0.35 else t["thick"]
        t["width"] = width
        if t["size"] < 8 or t["area"] < 14 or t["size"] > 0.22 * h or t["mid"][1] > 0.955 * h:
            continue                                 # specks, whole figures, the page's foot: they stay on the drawing pile
        t["sure"] = (t["size"] >= 12 and width >= 3 and t["even"] <= 0.62 and t["blank"] >= 0.9 and t["area"] >= 60 and t["holes"] <= 4
                     and t["hollow"] <= 0.35)
        # no more conditions: too many is fine, too few is not
        t["bent"] = t["hollow"] > 0.35 or t["area"] < 0.55 * (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1])
        t["alone"] = t["size"] >= 16 and t["bent"] and t["blank"] >= 0.4 and t["even"] <= 0.9 and t["holes"] <= 12
        t["tidy"] = t["sure"] or t["even"] <= 0.75 and t["holes"] <= 5 and (
            t["blank"] >= 0.8 or width >= 3 and t["blank"] >= 0.55 or t["hollow"] > 0.35)
        if t["sure"] or t["blank"] >= 0.4 and t["even"] <= 0.9:
            could.append(t)
    # the reader needs words, no heaps: first what is tidy, by itself, then all that is left over
    taken = _company(p, lab, [t for t in could if t["tidy"]], True)
    _company(p, lab, [t for t in could if t["k"] not in taken], False)


def _company(p, lab, could, tidy):
    kind = p.kind
    taken = set()
    group = [-1] * len(could)
    if could:                                        # letters come in company: near each other, about as big, about as thick
        x1, y1, x2, y2 = np.array([t["box"] for t in could], np.int32).T
        size, width = np.array([t["size"] for t in could], float), np.array([t["width"] for t in could], float)
        for i in range(len(could)):
            if group[i] >= 0:
                continue
            group[i], new = i, [i]
            while new:
                k = new.pop()
                gap = np.hypot(np.maximum(0, np.maximum(x1, x1[k]) - np.minimum(x2, x2[k])), np.maximum(0, np.maximum(y1, y1[k]) - np.minimum(y2, y2[k])))
                big, small = np.maximum(size, size[k]), np.minimum(size, size[k])
                near = (gap < 0.55 * big) & (big < 4 * small) & (np.maximum(width, width[k]) < 2.2 * np.minimum(width, width[k]))
                for j in np.flatnonzero(near):
                    if group[j] < 0:
                        group[j] = i
                        new.append(int(j))
    company = {}
    for i, t in enumerate(could):
        company.setdefault(group[i], []).append(t)
    for g in company.values():
        area = sum(t["area"] / max(0.05, 1 - t["hollow"]) for t in g)
        size = max(t["size"] for t in g)
        many = len(g)
        if many < 2 and (tidy or not g[0]["alone"]) or tidy and many > 40 or size < 14 or area < 90:
            continue
        sure = sum(t["sure"] for t in g) >= max(2, 0.6 * many) and size >= 26 and area >= 500
        if not sure and np.median([t["width"] for t in g]) < 3 and sum(t["bent"] for t in g) < 0.25 * many:
            continue                                 # only straight thin strokes side by side: hatching
        taken.update(t["k"] for t in g)
        p.letters.append(dict(sure=sure, tidy=tidy, box=(min(t["box"][0] for t in g), min(t["box"][1] for t in g), max(t["box"][2] for t in g), max(t["box"][3] for t in g)), things=many, parts=[(t["k"], t["box"]) for t in g]))
        # only the part of the page the group stands on
        a, b, c, d = max(0, p.letters[-1]["box"][0] - 2), max(0, p.letters[-1]["box"][1] - 2), p.letters[-1]["box"][2] + 2, p.letters[-1]["box"][3] + 2
        m = np.isin(lab[b:d, a:c], [t["k"] for t in g])
        for t in g:
            if t["hollow"] > 0.35:                   # an outlined letter with what it holds
                x1, y1, x2, y2 = t["box"]
                q = np.pad((lab[y1:y2, x1:x2] == t["k"]).astype(np.uint8), 1)
                edge, _ = cv2.findContours(q, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(q, edge, -1, 1, -1)
                m[y1 - b:y2 - b, x1 - a:x2 - a] |= q[1:-1, 1:-1] > 0
        m = _grow(m, 3) & (kind[b:d, a:c] == DRAWING)
        kind[b:d, a:c][m] = SURE if sure else MAYBE
    return taken


def layer(seen, p, *which):
    """The page with only these piles on it."""
    source = seen.gray if seen.redrawn is None else seen.redrawn
    return np.where(np.isin(p.kind, which), source, 255).astype(np.uint8)


def without_letters(seen, p):
    """Panels + bubbles + drawing. Only READ letters are taken off: in a bubble its own paper comes in
    their place, on the drawing it is closed from the edges inward."""
    source = seen.gray if seen.redrawn is None else seen.redrawn
    out = source.copy()
    read = p.kind == READ
    left = read.copy()
    for i, b in enumerate(p.bubbles[:150]):
        z = np.zeros(out.shape, np.uint8)
        cv2.drawContours(z, b["edge"], -1, 1, -1)
        core = cv2.erode(z, np.ones((5, 5), np.uint8)) > 0
        spot = _grow(read & core, 7) & core
        paper = core & ~spot
        if paper.any():
            out[spot] = int(np.median(source[paper]))
        left &= ~core
    if left.any():
        out = cv2.inpaint(out, _grow(left, 3).astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return out
