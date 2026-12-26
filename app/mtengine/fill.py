"""
mtengine.fill  -  our own eraser, for paper and soft shading
============================================================
The user's line method: from every erased point lines go out in all directions until they meet the page
again. The tone found there, the nearer the more it counts, is the tone of the point.

Letter by letter, and only where that is right: all round the letter there is paper or slowly changing
tone, no line, no dots, no drawing. Measured on clean artwork with letters of ours over it
(app/parity/erase): there it is nearer to the original than the borrowed painter, which leaves specks
on plain paper. Where a line or a pattern has to be drawn on, the painter (inpaint.py) does it.

fill(image, hole) -> (the page, the holes that are left for the painter)
"""
from __future__ import annotations

import cv2
import numpy as np

WAYS = 16                                          # directions
REACH = 90                                         # so far a line goes at most
RING = 9                                           # so wide is what is looked at round a letter
EDGE, EDGES = 26, 0.004                            # a step in tone that is a line; so few of them are none
GRAIN = 1.3                                        # dots or grain: how much a point differs from what is round it


def easy(gray, hole):
    """The erased points of the letters with nothing but paper or soft shading round them"""
    out = np.zeros(hole.shape, bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
    if n < 2:
        return out
    h, w = hole.shape
    far = cv2.distanceTransform(np.pad(hole, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    known = (~hole).astype(np.float32)
    # the page's own detail, the erased points left out of every sum
    part = cv2.GaussianBlur(known, (0, 0), 2)
    soft = cv2.GaussianBlur(gray.astype(np.float32) * known, (0, 0), 2) / np.maximum(part, 1e-3)
    fine = np.abs(gray.astype(np.float32) - soft)
    inner = cv2.erode(known.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=1) > 0
    step = (cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > EDGE) & inner
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RING + 1, 2 * RING + 1))
    for i in range(1, n):
        x, y, bw, bh = (int(v) for v in st[i][:4])
        at = np.s_[max(0, y - RING):min(h, y + bh + RING), max(0, x - RING):min(w, x + bw + RING)]
        own = lab[at] == i
        ring = (cv2.dilate(own.astype(np.uint8), kernel) > 0) & ~hole[at]
        if ring.sum() < 40 or far[at][own].max() > 0.5 * REACH:        # as deep as a line can go; how long does not matter
            continue
        if step[at][ring].mean() <= EDGES and fine[at][ring & inner[at]].mean() <= GRAIN:
            out[at] |= own
    return out


def by_lines(image, hole, todo):
    """The points `todo` of the holes, worked out by the lines"""
    h, w = hole.shape
    ys, xs = np.nonzero(todo)
    out = image.copy()
    if not len(ys):
        return out
    # what a line meets is taken from a small mean of the page, so that no single speck counts
    known = (~hole).astype(np.float32)
    share = cv2.blur(known, (3, 3))
    page = cv2.blur(image.astype(np.float32) * known[..., None], (3, 3)) / np.maximum(share, 1e-3)[..., None]
    total, weight = np.zeros((len(ys), image.shape[2])), np.zeros(len(ys))
    for k in range(WAYS):
        a = 2 * np.pi * k / WAYS
        dx, dy = np.cos(a), np.sin(a)
        left = np.arange(len(ys))
        for d in range(1, REACH):
            px, py = np.round(xs[left] + d * dx).astype(int), np.round(ys[left] + d * dy).astype(int)
            on = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            left, px, py = left[on], px[on], py[on]
            met = ~hole[py, px]
            if met.any():
                i, much = left[met], 1.0 / (d * d)
                total[i] += much * page[py[met], px[met]]
                weight[i] += much
                left = left[~met]
            if not len(left):
                break
    good = weight > 0
    out[ys[good], xs[good]] = np.clip(np.round(total[good] / weight[good][:, None]), 0, 255).astype(image.dtype)
    return out


def fill(image, hole):
    hole = np.array(hole, copy=False, subok=False) > 0
    todo = easy(cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_RGB2GRAY), hole)
    return by_lines(image, hole, todo), hole & ~todo
