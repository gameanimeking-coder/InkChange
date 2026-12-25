"""
mtengine.panels  -  the reading order of a page's panels
========================================================
Written for InkChange. The panels themselves are found by our own code (ours.py, lines.py).

The page is cut again and again where a clean cut goes right through it: across first (top part, then
bottom part), else down (right part, then left part). Stacked panels beside a tall one come out the way
they are read, which sorting by rows gets wrong.
"""
from __future__ import annotations

CUT_OVERLAP = 0.12        # how far panels may reach over a cut (slanted borders)


def _cut(boxes, axis):
    """Best clean cut along an axis -> (first part, second part) or None.
    A cut is clean when no panel reaches over it by more than a little."""
    lo, hi = axis, axis + 2
    order = sorted(boxes, key=lambda b: (b[lo] + b[hi]) / 2)
    best = None
    for k in range(1, len(order)):
        a, b = order[:k], order[k:]
        end, start = max(q[hi] for q in a), min(q[lo] for q in b)
        reach = end - start
        shortest = min(min(q[hi] - q[lo] for q in a if q[hi] > start) if reach > 0 else 1e9,
                       min(q[hi] - q[lo] for q in b if q[lo] < end) if reach > 0 else 1e9)
        share = reach / shortest if reach > 0 else 0.0
        if share <= CUT_OVERLAP and (best is None or reach < best[0]):
            best = (reach, a, b)
    return best and best[1:]


def reading_order(boxes, right_to_left=True):
    """[(x1, y1, x2, y2)] in the order they are read."""
    boxes = list(boxes)
    if len(boxes) < 2:
        return boxes
    parts = _cut(boxes, 1)
    if parts is None:
        parts = _cut(boxes, 0)
        if parts and right_to_left:
            parts = parts[::-1]
    if parts is None:                 # overlapping (an inset): the one nearer the
        side = -1 if right_to_left else 1             # corner where reading starts
        first = min(boxes, key=lambda b: (b[1] + b[3]) + side * (b[0] + b[2]))
        rest = [b for b in boxes if b is not first]
        return [first] + reading_order(rest, right_to_left)
    return reading_order(parts[0], right_to_left) + reading_order(parts[1], right_to_left)
