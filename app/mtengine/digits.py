"""
mtengine.digits  -  1000 squeezed into one square of vertical text
==================================================================
Written for InkChange. The reader sees every text as a 224 px square, where
the zeros of such a number melt together: it read 1000 as 100, twice in one book
(2026-12-22). Here the zeros are counted in the page itself. Only a number the
reader gave as 1 and zeros is touched, and only when the page shows as many such
numbers as the text has.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

_ROUND = re.compile(r"(?<![0-9０-９.,．，])[1１][0０]+(?![0-9０-９.,．，])")
SCALE = 4


def zeros_in(image, box):
    """Zeros of each 1000-like number in one vertical line, top to bottom."""
    x1, y1, x2, y2 = (int(v) for v in box)
    x1, y1 = max(0, x1 - 2), max(0, y1 - 2)
    part = np.ascontiguousarray(image[y1:y2 + 2, x1:x2 + 2])
    wide = part.shape[1] if part.size else 0
    if wide < 12 or part.shape[0] < wide:
        return []
    gray = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    level, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    # only the core of the strokes: neighbouring zeros touch in a grey blur
    ink = gray < 0.55 * level if np.median(gray) > level else gray > level + 0.45 * (255 - level)
    outlines, tree = cv2.findContours(ink.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return []
    cell = wide * SCALE
    slim = []
    for i, c in enumerate(outlines):
        if tree[0][i][3] >= 0:                      # a hole, not a stroke
            continue
        x, y, w, h = cv2.boundingRect(c)
        if 0.4 * cell <= h <= 1.1 * cell and w <= 0.55 * h:
            holes, j = 0, tree[0][i][2]
            while j >= 0:
                holes += cv2.boundingRect(outlines[j])[3] >= 0.35 * h
                j = tree[0][j][0]
            slim.append((x, y, w, h, holes))
    found, used = [], set()
    for one in sorted(slim, key=lambda s: (s[1], s[0])):
        if one[4] or one in used:
            continue
        row = sorted(s for s in slim if s[0] > one[0] and abs(s[1] - one[1]) < 0.15 * one[3]
                     and abs(s[3] - one[3]) < 0.2 * one[3])
        count, right = 0, one[0] + one[2]
        for s in row:
            if s[4] != 1 or s[0] - right > 0.3 * one[3]:
                break
            count, right = count + 1, s[0] + s[2]
            used.add(s)
        if count:
            found.append(count)
    return found


def fix(text, image, boxes):
    """text with its round numbers as long as the page shows them. boxes: the
    vertical lines in reading order."""
    runs = list(_ROUND.finditer(text or ""))
    if not runs:
        return text
    seen = [n for b in boxes for n in zeros_in(image, b)]
    if len(seen) != len(runs):
        return text
    for m, n in reversed(list(zip(runs, seen))):
        if n > len(m.group()) - 1:
            text = text[:m.start()] + m.group()[0] + m.group()[1] * n + text[m.end():]
    return text
