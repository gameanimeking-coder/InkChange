"""
mt_colours.py  -  text and background colour of a text line, measured
=====================================================================
Replaces the engine's 48px "colour model" (a PyTorch network, the last piece
that needed ROCm). That model guessed colours and got them wrong often enough
that mt_typeset grew four separate corrections, each falling back to
measuring the ink on the page (pink read as black, grey for black, a
washed-out tint, white for thin black handwriting). This measures directly.

line_colours(crop) -> (fg, bg) RGB tuples, for one straightened line crop:
  split the pixels into ink and paper by brightness (Otsu); the ink is the
  smaller group (strokes cover well under half a line box); paper colour is
  its group's median, ink colour the median of the stroke core (the ink
  pixels furthest from the paper, so thin anti-aliased edges don't grey it). Low contrast -> black on white (nothing to measure).
A few milliseconds per line.
"""
from __future__ import annotations

import numpy as np


def paper_around(image, box, ring=6):
    """The page's colour just outside a text box (x, y, w, h)."""
    x, y, w, h = (int(v) for v in box)
    H, W = image.shape[:2]
    x1, y1, x2, y2 = max(0, x - ring), max(0, y - ring), min(W, x + w + ring), min(H, y + h + ring)
    part = np.asarray(image)[y1:y2, x1:x2, :3]
    if part.size == 0:
        return None
    edge = np.ones(part.shape[:2], bool)
    edge[max(0, y - y1):max(0, y + h - y1), max(0, x - x1):max(0, x + w - x1)] = False
    return tuple(int(v) for v in np.median(part[edge], axis=0)) if edge.any() else None


def _own_ground(crop, bg, paper):
    """Is `bg` the ground the letters stand on, rather than an outline round
    them? A ground runs out over the long sides of the line; an outline stops
    short of them and leaves the paper there."""
    c = np.asarray(crop)[..., :3].astype(np.float32)
    if min(c.shape[:2]) < 6:
        return False
    if c.shape[0] > c.shape[1]:
        c = c.transpose(1, 0, 2)
    side = np.concatenate([c[:2].reshape(-1, 3), c[-2:].reshape(-1, 3)])
    like = lambda k: float((np.linalg.norm(side - np.array(k, np.float32), axis=1) < 60).mean())
    return like(bg) > like(paper)


def right_way_round(fg, bg, paper, crop=None):
    """White letters with a pink outline on white paper: some columns are
    measured white on pink, others pink on white, and their average is a pale
    pink on pale pink (2026-12-21, 9 speeches in one book). Letters are never
    the colour of the paper they stand on: then the outline is the ink.
    `crop` (the line itself) tells a thin black banner on a white page from an
    outline: there `paper` is the page beyond the banner, and the white
    letters came out black on black (2026-12-23)."""
    if paper is None:
        return fg, bg
    far = lambda a, b: float(np.linalg.norm(np.subtract(a, b, dtype=np.float64)))
    if far(fg, paper) >= 60 or far(bg, paper) <= 120 or (crop is not None and _own_ground(crop, bg, paper)):
        return fg, bg
    return bg, paper


def main_colour(pairs, weights):
    """One (letters, paper) pair for several lines: the colour most of the
    lettering has. An average of pink and black is a purple nobody drew."""
    pairs = [(np.asarray(f, np.float64), np.asarray(b, np.float64)) for f, b in pairs]
    weights = [max(float(w), 1e-6) for w in weights]
    best = None
    for f, _b in pairs:
        same = [k for k, (g, _p) in enumerate(pairs) if np.linalg.norm(f - g) < 90]
        total = sum(weights[k] for k in same)
        if best is None or total > best[0]:
            best = (total, same)
    w = [weights[k] for k in best[1]]
    return tuple(np.rint(np.average([pairs[k][n] for k in best[1]], axis=0, weights=w)) for n in (0, 1))


def recolour(regions, units):
    """Blocks split over several bubbles keep the whole block's colour: give
    each its own lines' colour again."""
    for r in regions:
        x1, y1, x2, y2 = (float(v) for v in r.xyxy)
        own, share = [], []
        for u in units:
            for m in getattr(u, "members", None) or [u]:
                e, f, g, h = (float(v) for v in m.xyxy)
                part = max(0.0, min(x2, g) - max(x1, e)) * max(0.0, min(y2, h) - max(y1, f))
                if part > 0.5 * max(1.0, (g - e) * (h - f)):
                    own.append((m.fg_colors, m.bg_colors))
                    share.append(part)
        if own:
            r.fg_colors, r.bg_colors = main_colour(own, share)


def line_colours(crop):
    import cv2
    c = np.ascontiguousarray(np.asarray(crop)[..., :3].astype(np.uint8))
    if c.size == 0:
        return (0, 0, 0), (255, 255, 255)
    g = cv2.cvtColor(c, cv2.COLOR_RGB2GRAY)
    if int(g.max()) - int(g.min()) < 40:
        return (0, 0, 0), (255, 255, 255)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    light = m > 0
    ink = ~light if light.sum() >= (~light).sum() else light
    px = c.reshape(-1, 3).astype(np.float32)
    bg = np.median(px[~ink.reshape(-1)], axis=0)
    ip = px[ink.reshape(-1)]
    # the STROKE CORE: the ink pixels furthest from the paper. A thin
    # stroke's anti-aliased edge is half paper, and on small black labels
    # it pulled the median to mid-grey (57-60 for black "６０歳").
    d = np.linalg.norm(ip - bg, axis=1)
    core = ip[d >= np.median(d)] if len(ip) >= 8 else ip
    fg = np.median(core, axis=0)
    return tuple(int(v) for v in fg), tuple(int(v) for v in bg)
