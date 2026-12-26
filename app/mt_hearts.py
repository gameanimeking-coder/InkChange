"""Black hearts in black-and-white manga, told from letters by their shape.

Coloured hearts are found by mt_typeset.find_hearts. Black ones counted as
letters: of 83 in the bubbles of 10 pages 8 were left (2026-12-22).
"""
from __future__ import annotations

import cv2
import numpy as np


def _notch(top):
    """How deep the outline from above dips between two bumps, in pixels. Both
    sides must rise again: the arm of a cross is no notch."""
    w = len(top)
    left = np.minimum.accumulate(top)
    right = np.minimum.accumulate(top[::-1])[::-1]
    a, b = max(1, int(0.2 * w)), min(w - 1, int(np.ceil(0.8 * w)))
    return int((top - np.maximum(left, right))[a:b].max()) if b > a else 0


def is_heart(stroke):
    """One stroke (bool mask): two bumps on top, a notch between, a point below.
    Hearts are solid, 0.80 and more of their hull; せ and ュ, the letters nearest
    in shape, 0.66, or thin in the middle (2026-12-22, 74 bubbles)."""
    h, w = stroke.shape
    area = int(stroke.sum())
    if w < 7 or h < 5 or area < 25 or not 0.6 * h <= w <= 2.2 * h or not 0.42 <= area / float(w * h) <= 0.78:
        return False
    padded = np.pad(stroke, 1).astype(np.uint8)
    hull = cv2.convexHull(np.vstack(cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]))
    if area < 0.8 * max(1.0, cv2.contourArea(hull)) or cv2.connectedComponents(1 - padded, connectivity=4)[0] > 2:
        return False
    top = np.where(stroke.any(axis=0), stroke.argmax(axis=0), h)
    low = np.where(stroke.any(axis=0), h - 1 - stroke[::-1].argmax(axis=0), -1)
    left, right = top[:max(1, int(0.42 * w))].min(), top[int(np.ceil(0.58 * w)):].min()
    notch = _notch(top)
    point = np.flatnonzero(low >= h - 1 - max(1, 0.08 * h)).mean() / max(1, w - 1)

    def row(k):
        on = np.flatnonzero(stroke[min(h - 1, int(k * h))])
        return ((on[-1] - on[0] + 1) / float(w), int((np.diff(on) > 1).sum()) + 1) if len(on) else (0.0, 0)
    wide, middle, end = row(0.3), row(0.6), row(0.9)
    return bool(notch >= 0.09 * h and max(left, right) <= 0.4 * h and 0.28 <= point <= 0.8
                and max(wide[0], middle[0]) >= 0.72 and middle[0] >= 0.45 and end[0] <= 0.65
                and row(0.75)[1] == 1 and end[1] == 1)


def is_kept(stroke):
    """Sure enough to stay on the page and stand under the English? A piece of a
    letter kept by mistake is Japanese left in the bubble, so this is stricter.

    A printed heart is the same left and right; a drawn one has a deep notch and
    is wider than tall. Pieces of letters (of ko, ta, kanji) passed is_heart 11
    times on 20 pages without a single heart, and none of them passes here."""
    if not is_heart(stroke):
        return False
    h, w = stroke.shape
    if w > 2 * h:
        return False
    other = stroke[:, ::-1]
    if (stroke & other).sum() >= 0.8 * (stroke | other).sum() and w <= 1.9 * h:
        return True
    top = np.where(stroke.any(axis=0), stroke.argmax(axis=0), h)
    notch = _notch(top)
    return bool(notch >= 0.22 * h and w >= h)


def of_a_letter(i, stats):
    """Is this "heart" the left stroke of a printed fu, bu or pu? Of all kana and 150 kanji in six
    fonts only these three have a stroke that passes is_kept (2026-12-26), and it stayed in the
    bubble. A stroke alone can not be told from a small heart, not by size, thickness or symmetry;
    but the letter's others stand round it: a big one beside it, one of its own size beyond that,
    one above. stats: connectedComponentsWithStats; measured in widths of the stroke."""
    x, y, w, h = (stats[:, k].astype(float) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    unit = max(1.0, w[i])
    dx, dy = ((x + w / 2) - (x[i] + w[i] / 2)) / unit, ((y + h / 2) - (y[i] + h[i] / 2)) / unit
    size = np.maximum(w, h) / unit
    size[0] = 0                                        # the paper
    size[i] = 0

    def there(x1, x2, y1, y2, least, most):
        return bool(((dx >= x1) & (dx <= x2) & (dy >= y1) & (dy <= y2) & (size >= least) & (size <= most)).any())
    # Printed from 16 to 88 px they stand within 0.4 of each other. Wider limits took one of 410
    # real pieces for a letter, a heart with three strokes near it by chance.
    return (there(0.9, 1.6, -0.75, -0.2, 1.7, 2.7) and there(2.0, 3.0, -0.75, -0.1, 0.75, 1.35)
            and there(0.9, 1.6, -2.5, -1.6, 0.75, 1.35))


def find(rgb):
    """The black hearts on a piece of a page -> [(x1, y1, x2, y2, mask)]"""
    dark = (cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2GRAY) < 110).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < 25 or x == 0 or y == 0 or x + w >= dark.shape[1] or y + h >= dark.shape[0]:
            continue
        stroke = lab[y:y + h, x:x + w] == i
        if is_kept(stroke) and not of_a_letter(i, st):
            mask = np.zeros(dark.shape, bool)
            mask[y:y + h, x:x + w] = stroke
            out.append((x, y, x + w, y + h, mask))
    return out
