"""
mtengine.ours  -  the panels, and one of the three opinions on the bubbles, by our own code
========================================================================================
Until 2026-12-25 a panel model did both jobs; its licence did not allow it to be passed on. Here
lines.py, see.py and piles.py do them, without any trained file.

meet(image)            in the first round every page of the book tells the distance between its panels
new_book()             the next book starts from nothing
Panels().find(...)     the panels in reading order, with their real shape
bubbles(image, texts)  closed rooms with a text lying in them -> [(score, mask, x0, y0, box)]
"""
from __future__ import annotations

import cv2
import numpy as np

SCORE = 0.3               # "perhaps" (mt_bubbles.MAYBE to SURE). This code sees closed rooms and hands them over;
                          # whether one is a bubble the second look decides. As "sure" the white behind a
                          # drawn sound, closed off by the frame and by hair, became speech (new manga 51)


_votes = []


def new_book():
    _votes.clear()


def meet(image):
    from . import frames
    _votes.append(frames.gap_votes(image))


def gaps():
    from . import frames
    return frames.usual_gaps(_votes)


def _gray(image):
    return cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[..., :3]), cv2.COLOR_RGB2GRAY)


class Area(tuple):
    """(x, y, w, h) as before, and the panel in its real shape: .panel"""


class Panels:
    def find(self, image, right_to_left=True, texts=()):
        from . import frames, lines
        from .panels import reading_order

        gray = _gray(image)
        f = lines.HIGH / gray.shape[0]
        found = [frames.Panel(own, tuple(int(round(v * f)) for v in (x1, y1, x2, y2)), f)
                 for x1, y1, x2, y2, own in lines.find(gray, texts, gaps())]
        order = reading_order([p.core for p in found], right_to_left)
        out = []
        for p in sorted(found, key=lambda p: order.index(p.core)):
            x1, y1, x2, y2 = p.box
            area = Area((int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
            area.panel = p
            out.append(area)
        return out


def _body(m, x, y, texts):
    """The room round its text, without what only hangs on to it by something thin. A black bubble
    touched the frame line of its panel and was as tall as the page (new manga 50)."""
    side = max(5, int(0.12 * min(m.shape))) | 1
    round_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    pad = np.pad(m.astype(np.uint8), side)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(pad, cv2.MORPH_OPEN, round_), connectivity=4)
    if n < 3 and st[1:, 4].sum() > 0.9 * m.sum():
        return m
    held = set()
    for q in texts:                                  # bubbles grown together: every part that holds a text
        a, b, c, d = (int(v) + side for v in (q[0] - x, q[1] - y, q[2] - x, q[3] - y))
        inside = np.bincount(lab[max(0, b):max(0, d), max(0, a):max(0, c)].ravel(), minlength=n)
        inside[0] = 0
        if inside.any():
            held.add(int(inside.argmax()))
    if not held:
        return m
    body = cv2.dilate(np.isin(lab, list(held)).astype(np.uint8), round_) & pad
    return body[side:-side, side:-side] > 0


def bubbles(image, texts=()):
    from . import piles, see

    found = piles.sections(see.first(_gray(image)), texts, gaps()).bubbles
    out = []
    for b in found:
        x, y, w, h = b["box"]
        m = _body(b["mask"] > 0, x, y, texts)
        ys, xs = np.nonzero(m)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        m = cv2.dilate(m[y1:y2, x1:x2].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        out.append((SCORE, m, x + x1, y + y1, (x + x1, y + y1, x + x2, y + y2)))
    return out
