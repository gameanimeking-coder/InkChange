"""
mtengine.lines  -  panels by straight lines from A to B
=======================================================
The user's method (2026-12-25), plain code, no trained file. The app finds its panels with it (ours.py).

Put a point A anywhere and draw a straight line. It goes on until it meets something, or until the
page ends: that is B. A line that runs free from one border of the page to the other is outside the
panels. A line that runs free between two places that are outside is outside too. What is left, with
something drawn in it, is a panel, with a frame or without one. Nothing here knows what a frame, a
wall or a gap is.

A bubble is something: the line stops there. Where one lies across a gap, the gap sticks into the
panel from both sides; frames._expected goes straight on from one end to the other.

something(gray) -> where something is drawn, thin grey strokes of letters too (full-size page)
outside(some)   -> what the free lines reach
find(gray, speeches, gaps) -> [(x1, y1, x2, y2, shape)], shape in the page 800 high;
    gaps: frames.spacing() of the book
"""
from __future__ import annotations

import cv2
import numpy as np

from . import frames

import os
SECOND = os.environ.get('SECOND', '1') == '1'
HIGH = 800
ANGLES = sorted({0.0, 90.0} | {float(a) for a in range(-15, 16)} | {90.0 + a for a in range(-15, 16)}
                | {float(a) for a in range(-75, 76, 15)})


def something(gray):
    """Clearly darker than the paper round it, or black. With a fixed grey 29% of the letters'
    strokes were lost, and on a smaller page close strokes ran together."""
    paper = cv2.morphologyEx(cv2.GaussianBlur(gray, (3, 3), 0), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    return ((paper.astype(np.int16) - gray) > 60) | (gray < 100)


def _rows(mask):
    """Every row as one number, a bit for each point: a whole row goes on in one step."""
    return [int.from_bytes(q.tobytes(), "little") for q in np.packbits(mask, axis=1, bitorder="little")]


def _mask(rows, width):
    size = (width + 7) // 8
    raw = np.frombuffer(b"".join(q.to_bytes(size, "little") for q in rows), np.uint8).reshape(len(rows), size)
    return np.unpackbits(raw, axis=1, bitorder="little")[:, :width].astype(bool)


def _free(empty, out, steps, width, found):
    """The points on lines in one direction that come out at both ends: at the page's border or at a
    place that is outside already. empty, out: rows as numbers; found: they are added here."""
    full = (1 << width) - 1
    edge = 1 << (width - 1)
    n = len(empty)
    down, row = [0] * n, full
    for y in range(n):
        step = steps[y]                              # the border of the page comes in from the side
        if step > 0:
            row = (row << 1 | 1) & full
        elif step < 0:
            row = row >> 1 | edge
        row = row & empty[y] | out[y]
        down[y] = row
    row = full
    for y in range(n - 1, -1, -1):
        step = steps[y + 1] if y + 1 < n else 0
        if step > 0:
            row = row >> 1 | edge
        elif step < 0:
            row = (row << 1 | 1) & full
        row = row & empty[y] | out[y]
        found[y] |= row & down[y] & empty[y]


_known = {}


def outside(some, turns=4):
    key = some.shape, some.tobytes()
    if key in _known:                                # the panels and the bubbles ask for the same page
        return _known[key].copy()
    h, w = some.shape
    ways = []
    for angle in ANGLES:
        flat = abs(np.cos(np.radians(angle))) >= abs(np.sin(np.radians(angle)))
        slope = np.tan(np.radians(angle)) if flat else 1 / np.tan(np.radians(angle))
        shift = np.round(np.arange(w if flat else h) * slope).astype(int)
        ways.append((flat, [0] + np.diff(shift).tolist()))
    upright, lying = _rows(~some), _rows(~some.T)
    out = np.zeros_like(some)
    for _ in range(turns):
        o_up, o_ly = _rows(out), _rows(out.T)
        n_up, n_ly = [0] * h, [0] * w
        for flat, steps in ways:
            if flat:
                _free(lying, o_ly, steps, h, n_ly)
            else:
                _free(upright, o_up, steps, w, n_up)
        new = out | _mask(n_up, w) | _mask(n_ly, h).T
        if (new != out).sum() < 20:
            break
        out = new
    if len(_known) > 3:
        _known.clear()
    _known[key] = out.copy()
    return out


def _narrow(empty, gap):
    """Empty places that are just as wide across (up and down) as the gaps of this book."""
    h, w = empty.shape
    ok = np.zeros((h, w), bool)
    if gap:
        at, start, far = frames._runs(empty.T)
        # the drawn lines are up to 1.3 thicker on each side in the small page
        fits = (far >= gap - max(2.6, 0.15 * gap)) & (far <= gap + max(1.6, 0.15 * gap))
        for x, y, n in zip(at[fits], start[fits], far[fits]):
            ok[y:y + n, x] = True
    return ok


def _shut(dark, hidden, end, flat, inward):
    """Is the panel's own frame closed where this line ends? Then the line is part of the drawing. From
    outside inward: the first thing met is the frame; where nothing is met at that depth it is open.
    What a bubble or a caption covers says nothing. -> True closed, False open, None unknown"""
    x, y = end
    page, hid = (dark, hidden) if flat else (dark.T, hidden.T)
    along, across = (y, x) if flat else (x, y)       # along the frame, across the line's direction
    h, w = page.shape
    lo, hi = max(0, along - 16), min(h, along + 17)
    steps = np.arange(-1, 13) * inward + across      # not further out: there stands the neighbour's frame
    steps = steps[(steps >= 0) & (steps < w)]
    if hi - lo < 20 or len(steps) < 8:
        return None
    if hid[max(0, along - 3):along + 4, np.clip(across + 3 * inward, 0, w - 1)].mean() > 0.5:
        return None
    met = page[lo:hi][:, steps] < 130
    first = np.where(met.any(axis=1), met.argmax(axis=1), 99)
    if (first < 99).mean() < 0.35:
        return None                                  # no frame drawn here at all
    depth = int(np.bincount(first[first < 99]).argmax())
    drawn = np.abs(first - depth) <= 2
    if drawn.mean() < 0.35:
        return None
    gap = longest = 0
    for v in drawn[max(0, along - lo - 9):along - lo + 10]:
        gap = 0 if v else gap + 1
        longest = max(longest, gap)
    return longest < 2                               # a gap of 4 leaves an opening of 2 in the small page


def _through(lab, small, dark, hidden, gaps, notes=None):
    """A figure, a sound or a bubble stands on a gap: the line stops there, and two panels stayed one.
    So go on, B is the next A: straight through and out on the other side. It is a gap when most of
    what can be seen of the way was free, and as wide as this book's gaps. The opposite is a border
    too: something drawn under the line the whole way from outside to outside."""
    h, w = lab.shape
    least = 0.07 * w
    empty = (small > 215) & (dark > 110)             # as frames.spacing() measured the gaps
    todo = [k for k in range(1, int(lab.max()) + 1) if (lab == k).any()]
    maps = []
    for flat, gap in ((True, gaps[0]), (False, gaps[1])):
        e, d, hid = (empty, dark, hidden) if flat else (empty.T, dark.T, hidden.T)
        ink = d < 130
        thin = ink & ~cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 1), np.uint8)).astype(bool)
        maps.append((_narrow(e, gap), cv2.dilate(thin.astype(np.uint8), np.ones((3, 1), np.uint8)) > 0, hid, d))
    while todo:
        k = todo.pop()
        best = None
        for flat, (free, drawn, hid, d) in zip((True, False), maps):
            own = lab == k if flat else (lab == k).T
            n, m = own.shape
            cols = np.flatnonzero(own.any(axis=0))
            rows = np.flatnonzero(own.any(axis=1))
            if len(rows) < 2 * least or len(cols) < least:
                continue
            inner = cv2.erode(own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            for kind, seen, enough, angles in (("gap", free & own, 0.5, np.arange(-15, 15.1, 0.5)),
                                               ("line", drawn & inner, 0.95, np.arange(-15, 15.1, 0.5))):
                ys, xs = np.nonzero(seen)
                if len(ys) < 20:
                    continue
                tries = []
                for angle in angles:
                    lean = np.tan(np.radians(angle))
                    row = np.rint(ys - lean * xs).astype(np.int32)
                    low = int(row.min())
                    count = np.bincount(row - low)
                    if count.max() < 0.2 * least:
                        continue                     # too few for any border, whatever else is said
                    for q in np.argsort(-count)[:4]:
                        tries.append((int(count[q]), lean, int(q + low)))
                tries.sort(reverse=True)
                for _c, lean, q in tries[:40]:
                    x = np.arange(cols[0], cols[-1] + 1)
                    y = np.round(q + lean * x).astype(int)
                    ok = (y >= 0) & (y < n)
                    x, y = x[ok], y[ok]
                    ok = own[y, x]
                    if ok.sum() < least:
                        continue
                    a, b = np.flatnonzero(ok)[[0, -1]]
                    x, y = x[a:b + 1], y[a:b + 1]
                    there = np.zeros(len(x), bool)
                    for off in (-1, 0, 1):
                        there |= seen[np.clip(y + off, 0, n - 1), x]
                    if kind == "gap":                # in long pieces; between strands of hair it is crumbs
                        _r, at, far = frames._runs(there[None])
                        there = np.zeros(len(x), bool)
                        for i, c in zip(at, far):
                            if c >= 20:
                                there[i:i + c] = True
                    known = there | ~hid[y, x]
                    share = float(there.sum() / max(1, known.sum()))
                    if share < enough or there.sum() < (0.35 if kind == "gap" else 0.6) * len(x):
                        continue
                    # both sides have to be panels, not a strip cut off
                    side = [(own & (np.arange(n)[:, None] * way > (q + lean * np.arange(m))[None] * way)) for way in (1, -1)]
                    if min(v.any(axis=1).sum() for v in side) < least * (1 if kind == "gap" else 2) or min(v.sum() for v in side) < 0.012 * n * m:
                        continue
                    # where the frame runs on past the end without a break, the line is inside a panel
                    ends = [((int(x[i]), int(y[i])) if flat else (int(y[i]), int(x[i]))) for i in (0, -1)]
                    past = [_shut(dark, hidden, end, flat, way) for end, way in zip(ends, (1, -1))]
                    if notes is not None:
                        notes.append((kind, tuple(ends), len(x), int(there.sum()), int((~known).sum()), round(share, 2), past))
                    if True in past or kind == "gap" and False not in past and share < 0.8:
                        continue
                    if best is None or share * len(x) > best[0]:
                        best = (share * len(x), flat, lean, q)
        if best is None:
            continue
        _s, flat, lean, q = best
        view = lab if flat else lab.T
        yy, xx = np.nonzero(view == k)
        off = yy - (q + lean * xx)
        new = int(lab.max()) + 1
        view[yy[off > 1], xx[off > 1]] = new
        view[yy[np.abs(off) <= 1], xx[np.abs(off) <= 1]] = 0
        todo += [k, new]
    return lab


def _covered(small, dark, speeches, lab):
    """What the bubbles and captions cover, with their outline. A bubble is a closed shape with a text
    lying IN it, and smaller than half the panel it is in: a pale panel with a text on it is none
    (new manga 17 and 128, magic manga 77: the whole panel counted as covered)."""
    h, w = small.shape
    size = np.bincount(lab.ravel(), minlength=int(lab.max()) + 1)
    out = np.zeros((h, w), np.uint8)
    boxes = [[int(v) for v in q] for q in speeches]
    for kind, m, x, y in frames._shapes(small, dark):
        a, b, c, d = max(0, x), max(0, y), min(w, x + m.shape[1]), min(h, y + m.shape[0])
        part = m[b - y:d - y, a - x:c - x]
        area = int(part.sum())
        home = np.bincount(lab[b:d, a:c][part > 0], minlength=len(size))
        home[0] = 0
        if not area or home.any() and area > 0.5 * size[int(home.argmax())]:
            continue
        text = 0
        for x1, y1, x2, y2 in boxes:
            z = m[max(0, y1 - y):max(0, y2 - y), max(0, x1 - x):max(0, x2 - x)]
            if z.sum() >= 0.7 * max(1, (x2 - x1) * (y2 - y1)):
                text += int(z.sum())
        if text >= 0.12 * area or kind == "circle" and area > 0.004 * h * w:
            out[b:d, a:c] |= part
    near = cv2.dilate(out, np.ones((21, 21), np.uint8)) & (dark < 130)      # the outline, however thick
    return (cv2.dilate(out, np.ones((7, 7), np.uint8)) | near) > 0


def _framed(own, some, others):
    """How much of the edge of a piece is drawn. Round a drawing without a frame it runs over blank paper."""
    edge = own & ~(cv2.erode(own.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=1) > 0)
    near = cv2.dilate(some.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    near |= cv2.dilate(others.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0      # cut there: a border
    return float(near[edge].mean()) if edge.any() else 1.0


def _together(lab, some, speeches, gaps):
    """Pieces of a drawing without a frame, and texts that stand beside it: when a straight line from
    one to the other meets no other panel, they are one."""
    h, w = lab.shape
    size = np.bincount(lab.ravel(), minlength=int(lab.max()) + 1)
    half, wide = [], 2 * int(max(*gaps, 4) + 4) + 1
    loose, fixed = [], np.zeros((h, w), bool)
    for k in range(1, len(size)):
        if size[k] < 0.0012 * h * w:
            continue
        own = lab == k
        drawn = _framed(own, some, (lab > 0) & ~own)
        if drawn < 0.9:
            loose.append([k, own])
            half.append(drawn >= 0.72)               # framed for the most part: others may join it
        if drawn >= 0.9 and size[k] >= 0.01 * h * w:
            fixed |= own
    big = [q for q in loose if q[1].sum() >= 0.02 * h * w]
    if not big:
        return lab
    for x1, y1, x2, y2 in speeches:                  # a text on blank paper
        a, b, c, d = (int(np.clip(v, 0, m)) for v, m in zip((x1, y1, x2, y2), (w, h, w, h)))
        if (c - a) * (d - b) > 0 and (lab[b:d, a:c] > 0).mean() < 0.3:
            own = np.zeros((h, w), bool)
            own[b:d, a:c] = True
            loose.append([0, own])
            half.append(False)
    mid = lambda own: [float(v.mean()) for v in np.nonzero(own)][::-1]
    group = list(range(len(loose)))
    divided, pairs = set(), []
    for i, (k, one) in enumerate(loose):
        reach = cv2.dilate(one.astype(np.uint8), np.ones((wide, wide), np.uint8))
        for j in range(i):
            m, two = loose[j]
            if k and m and min(one.sum(), two.sum()) > 0.02 * h * w and (reach & two).sum() > 0.2 * w:
                divided.add((j, i))                  # side by side along a border
                continue
            a, b = mid(one), mid(two)
            n = int(max(abs(a[0] - b[0]), abs(a[1] - b[1]))) + 1
            x, y = np.linspace(a[0], b[0], n).astype(int), np.linspace(a[1], b[1], n).astype(int)
            between = int((~(one | two))[y, x].sum())
            if between <= 0.3 * w and not fixed[y, x].any() and not (half[i] and half[j]):
                pairs.append((between, j, i))
    for _d, j, i in sorted(pairs):                   # the nearest first; what a border divides no third piece joins
        one = [q for q in range(len(loose)) if group[q] == group[i]]
        two = [q for q in range(len(loose)) if group[q] == group[j]]
        if not any((min(u, v), max(u, v)) in divided for u in one for v in two):
            for q in one:
                group[q] = group[j]
    for g in set(group):
        parts = [loose[i] for i in range(len(loose)) if group[i] == g]
        if len(parts) < 2 or not any(q[1].sum() >= 0.02 * h * w for q in parts):
            continue
        whole = np.zeros((h, w), np.uint8)
        for _k, own in parts:
            whole |= own.astype(np.uint8)
        hull = cv2.convexHull(cv2.findNonZero(whole))
        cv2.fillPoly(whole, [hull], 1)
        keep = max(parts, key=lambda q: q[1].sum())[0]
        for k, _own in parts:
            if k:
                lab[lab == k] = 0
        lab[(whole > 0) & ~fixed] = keep
    return lab


def _closed(own, near, i, j, dark, hidden):
    """Does the border between two parts end at a frame that runs on? Then it is part of the drawing."""
    one = cv2.dilate((own & (near == i)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ys, xs = np.nonzero(one & own & (near == j))
    if len(xs) < 20:
        return False
    flat = np.ptp(xs) >= np.ptp(ys)
    order = np.argsort(xs if flat else ys)
    inside = cv2.erode(own.astype(np.uint8), np.ones((13, 13), np.uint8), borderValue=1) > 0
    said = []
    for q, way in ((order[0], 1), (order[-1], -1)):
        end = int(xs[q]), int(ys[q])
        if not inside[end[1], end[0]]:
            said.append(_shut(dark, hidden, end, flat, way))
    return True in said


def _second(lab, gray, dark, hidden, speeches, gaps):
    """The second witness: frames.py looks for borders, this file for free space. Where the lines see one
    panel and frames.py several clean ones that fill it, a border was covered: it is divided."""
    h, w = lab.shape
    others = [cv2.resize(p.shape.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
              for p in frames.find(np.dstack([gray] * 3), speeches, gaps=gaps)]
    for k in range(1, int(lab.max()) + 1):
        own = lab == k
        area = int(own.sum())
        if area < 0.02 * h * w:
            continue
        parts = [q & own for q in others if (q & own).sum() >= 0.85 * q.sum() and q.sum() >= 0.012 * h * w]
        if len(parts) < 2 or np.any(parts, axis=0).sum() < 0.75 * area:
            continue
        clean = True
        for q in parts:
            _four, full = frames._four_sided(q)
            ys, xs = np.nonzero(q)
            clean &= q.sum() >= 0.8 * max(full, 1) and min(np.ptp(xs), np.ptp(ys)) >= 0.07 * w
        if not clean:
            continue
        # every point goes to the nearest of the parts
        far = np.stack([cv2.distanceTransform((~q).astype(np.uint8), cv2.DIST_L2, 3) for q in parts])
        near = far.argmin(axis=0)
        for i in range(len(parts)):                  # only the border that is none goes, not all of them
            for j in range(i):
                if _closed(own, near, i, j, dark, hidden):
                    near[near == i] = j
                    break
        top = int(lab.max())
        for i in range(len(parts)):
            if (near == i).any():
                lab[own & (near == i)] = top + 1 + i
    return lab


def find(gray, speeches=(), gaps=(0, 0), notes=None):
    f = HIGH / gray.shape[0]
    w = round(gray.shape[1] * f)
    some = cv2.resize(something(gray).astype(np.uint8) * 255, (w, HIGH), interpolation=cv2.INTER_AREA) > 40
    out = outside(some)
    n, lab, st, _ = cv2.connectedComponentsWithStats((~out).astype(np.uint8), connectivity=4)
    lab = lab.astype(np.int32)
    for k in range(1, n):
        if st[k][4] < 0.0012 * HIGH * w:
            lab[lab == k] = 0
    small, dark, _r = frames._small(np.dstack([gray] * 3))
    small, dark = (cv2.resize(q, (w, HIGH), interpolation=cv2.INTER_NEAREST) for q in (small, dark))
    hidden = _covered(small, dark, [[v * f for v in q] for q in speeches], lab)
    lab = frames._expected(lab, small, dark, hidden, out)
    if gaps[0] or gaps[1]:
        lab = _through(lab, small, dark, hidden, gaps, notes)
        if SECOND:
            lab = _second(lab, gray, dark, hidden, speeches, gaps)
    # last: now that all borders are found
    lab = _together(lab, some, [[v * f for v in q] for q in speeches], gaps)
    size = np.bincount(lab.ravel(), minlength=1)
    for k in range(1, len(size)):
        if 0 < size[k] < 0.01 * HIGH * w:
            lab[lab == k] = 0
    found = []
    for k in range(1, int(lab.max()) + 1):
        own = lab == k
        ys, xs = np.nonzero(own)
        if len(ys) < 50:
            continue
        x, y, bw, bh = int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
        if bw * bh < 0.012 * HIGH * w or min(bw, bh) < 0.07 * w or len(ys) < 0.3 * bw * bh:
            continue
        if (some & own).sum() >= 0.02 * len(ys):
            found.append((x / f, y / f, (x + bw) / f, (y + bh) / f, own))
    return found
