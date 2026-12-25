"""
mtengine.frames  -  the page's panels, found by plain code
==========================================================
Written for InkChange. No trained file: every step can be read here.

  1. straight lines and edges, across, down or a little slanted
  2. a line is a border when an even strip runs along it: the gutter. Pages where the art runs
     off the paper have often none; there a line drawn nearly all the way will do
  3. pieces of one border are joined over bubbles and figures, and each border goes on until it
     meets the next. It counts when enough of it is really drawn
  4. what the borders close in is a panel, in its real shape

Learned from Kumiko (njean42, AGPL-3.0): how much of a border has to be drawn, and edges instead
of lines. From Panelizer (Matthias Humt, MIT): a gutter is even, not always white. The code is
our own.

find(image) -> [Panel] in reading order; owner(box, found) -> the panel of a speech.
"""
from __future__ import annotations

import cv2
import numpy as np

HIGH = 800                # the page is looked at this high: lines stay, dots of a tone melt
MIN_SHARE = 0.012         # of the page; smaller is not a panel
THIN = 3                  # the narrowest gutter, in pixels of the small page
SIZE = HIGH
SHORT = 0.08              # shortest edge that counts, in parts of the page's shorter side
DRAWN = 0.35              # of a frame line has to be seen, the rest may be under bubbles and figures
EVEN = 14                  # how much a gutter that is not white may vary, in grey steps
SPLIT = 0.1               # so much gutter along a border, and it does divide a clean piece
WHITE = 0.2               # of a border on a template page has to run beside a gutter
CLEAN = 0.96              # of a four-sided figure has to be filled, to be one panel for sure
FAT = 0.09                # thinner than this is margin, in parts of the page's shorter side
STRICT = 0.62              # on a template page: one line, with a drawing without a frame below it
ALONE = 0.55               # the same without a white gutter beside it
UPRIGHT = 0.03            # how far such a line may lean
REACH = 0.6              # so far a frame line may go on under a bubble, in parts of the page
LIT = 0.34                # the same for a beam of light, of what no bubble covers
SEEN = 0.2                # of a border at least has to be seen, however much is covered
KNOWN = 0.6               # of the part of a border that no bubble hides has to be a gutter
FAR = 40                  # the widest gap between two panels that is looked for
MIN_SIDE = 0.07           # of the page's shorter side


def _small(image):
    """The page smaller, twice: as it looks, and with every thin dark line kept."""
    gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[..., :3]), cv2.COLOR_RGB2GRAY)
    r = min(1.0, HIGH / gray.shape[0])
    size = (max(1, round(gray.shape[1] * r)), max(1, round(gray.shape[0] * r)))
    k = max(1, int(np.ceil(1 / r)) - 1)
    dark = cv2.erode(gray, np.ones((k + 1, k + 1), np.uint8)) if k > 0 and r < 1 else gray
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA), cv2.resize(dark, size, interpolation=cv2.INTER_NEAREST), r


def _tight(mask, box):
    """The frame inside `box`: rows and columns that are filled well, without what hangs out."""
    x1, y1, x2, y2 = box
    part = mask[y1:y2, x1:x2]
    for _ in range(3):
        if part.size == 0:
            return None
        cols, rows = part.mean(axis=0), part.mean(axis=1)
        a, b = np.flatnonzero(cols >= 0.45), np.flatnonzero(rows >= 0.45)
        if not len(a) or not len(b):
            return None
        q = (x1 + int(a[0]), y1 + int(b[0]), x1 + int(a[-1]) + 1, y1 + int(b[-1]) + 1)
        if q == (x1, y1, x2, y2):
            break
        x1, y1, x2, y2 = q
        part = mask[y1:y2, x1:x2]
    return x1, y1, x2, y2


def _segments(gray):
    """Straight edges, across or down, also a little slanted -> [(x1, y1, x2, y2)]. Edges, not
    lines: a drawing often stands against the gutter without a frame line (LSD, as in Kumiko)."""
    h, w = gray.shape
    got = cv2.createLineSegmentDetector(0).detect(gray)[0]
    out = []
    for x1, y1, x2, y2 in (got.reshape(-1, 4) if got is not None else ()):
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        if max(dx, dy) >= SHORT * min(h, w) and min(dx, dy) <= 0.27 * max(dx, dy):
            q = [int(round(float(v))) for v in (x1, y1, x2, y2)]
            out.append(tuple(q) if (x1 <= x2 if dx >= dy else y1 <= y2) else (q[2], q[3], q[0], q[1]))
    return out


def _ruled(dark):
    """Long straight dark lines, across or down, also a little slanted -> [(x1, y1, x2, y2)]"""
    h, w = dark.shape
    ink = (dark < 100).astype(np.uint8)
    solid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    ink[cv2.dilate(solid, np.ones((3, 3), np.uint8)) > 0] = 0
    # the edge of a black panel is a frame line too
    ink |= cv2.morphologyEx(solid, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) & solid
    got = cv2.HoughLinesP(ink * 255, 1, np.pi / 360, 50, minLineLength=int(0.09 * min(h, w)), maxLineGap=4)
    out = []
    for x1, y1, x2, y2 in (got.reshape(-1, 4) if got is not None else ()):
        dx, dy = abs(int(x2) - int(x1)), abs(int(y2) - int(y1))
        if min(dx, dy) <= 0.27 * max(dx, dy):
            out.append((int(x1), int(y1), int(x2), int(y2)) if (x1 <= x2 if dx >= dy else y1 <= y2) else (int(x2), int(y2), int(x1), int(y1)))
    return out


def _stubs(dark, lines):
    """What a bubble leaves of a frame line: a short piece at each corner. Each alone is too short
    to be a line, and was thrown away before anybody added them up: 33 and 21 pixels of a side of
    107, where 50 were asked for (new manga, page 168). So: join first, judge then. Two pieces on
    one row, each beginning at a corner, where a line across ends or passes. -> the pieces"""
    h, w = dark.shape
    out = []
    ink = dark < 130
    for flat in (True, False):
        page = ink if flat else ink.T
        n, m = page.shape
        cross = [((q[0] + q[2]) / 2, min(q[1], q[3]), max(q[1], q[3])) if flat else ((q[1] + q[3]) / 2, min(q[0], q[2]), max(q[0], q[2]))
                 for q in lines if (abs(q[2] - q[0]) < abs(q[3] - q[1])) == flat]
        at = {}
        for x, lo, hi in cross:                      # the ends of the lines across: corners
            for y in (lo, hi):
                at.setdefault(int(round(y)), []).append(x)
        for y in sorted(at):
            for row in range(max(1, y - 4), min(n - 1, y + 5)):
                # the row itself is drawn, the rows beside it are not: a line, no dark area
                line = page[row] & ~(page[max(0, row - 5)] & page[min(n - 1, row + 5)])
                ends = np.flatnonzero(np.diff(np.r_[0, line.astype(np.int8), 0]))
                runs = [(int(a), int(b)) for a, b in zip(ends[::2], ends[1::2]) if b - a >= 14]
                for i, one in enumerate(runs):
                    for two in runs[i + 1:]:
                        side = two[1] - one[0]
                        drawn = one[1] - one[0] + two[1] - two[0]
                        if side < MIN_SIDE * min(h, w) or side > 0.95 * m or drawn < DRAWN * side:
                            continue
                        left = any(abs(x - one[0]) <= 7 and lo - 6 <= row <= hi + 6 for x, lo, hi in cross)
                        right = any(abs(x - two[1]) <= 7 and lo - 6 <= row <= hi + 6 for x, lo, hi in cross)
                        if left and right:
                            for a, b in (one, two):
                                out.append((a, row, b, row) if flat else (row, a, row, b))
    return sorted(set(out))


def _until(m, start):
    """In every column: how many points from its start on until one is not set. start -1: none."""
    high = m.shape[0]
    rest = m | (np.arange(high)[:, None] < start)
    end = np.where(rest.all(axis=0), high, rest.argmin(axis=0))
    return np.where(start < 0, 0, end - start)


def _beside(gray, seg, any_tone=False):
    """Does an even, narrow strip of paper run along this line? Then it is a frame: the gutter
    is as wide at one end as at the other. -> share of the line, on its better side
    any_tone: the strip may be grey or black, as long as it is even (hummat's Panelizer checks
    a gutter that way: github.com/hummat/panelizer, MIT)."""
    x1, y1, x2, y2 = seg
    n = max(abs(x2 - x1), abs(y2 - y1)) + 1
    t = np.linspace(0, 1, n)
    xs, ys = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
    flat = abs(x2 - x1) >= abs(y2 - y1)
    h, w = gray.shape
    best = 0.0
    for way in (-1, 1):
        rows = []
        for off in range(0, 26):
            x = np.clip(np.round(xs + (0 if flat else way * off)).astype(int), 0, w - 1)
            y = np.clip(np.round(ys + (way * off if flat else 0)).astype(int), 0, h - 1)
            rows.append(gray[y, x])
        m = np.array(rows).astype(np.int16)      # offset x place along the line
        tone = float(np.median(m[3:7]))
        if any_tone and tone <= 225:
            if np.abs(m[3:7] - tone).mean() > EVEN:
                continue
            m = np.abs(m - tone) <= 2 * EVEN
        else:
            m = m > 225
        start = np.where(m[:6].any(0), m[:6].argmax(0), 99)
        run = _until(m, np.where(start > 5, -1, start))
        # to the page's edge it is the margin; else as wide as most of it, and no wider than a gutter
        x_, y_ = (x1 + x2) / 2, (y1 + y2) / 2
        margin = (y_ if flat else x_) if way < 0 else ((h - y_) if flat else (w - x_))
        ok = run[run >= THIN]
        if not len(ok):
            continue
        usual = float(np.median(ok))
        even = np.abs(run - usual) <= 2
        if usual >= 22 and margin > 0.13 * (h if flat else w):
            continue                             # a white area, not a strip
        best = max(best, float(even.mean()) if usual < 22 else float((run >= 20).mean()))
    return best


def _across(gray, seg):
    """How far it is from this line to the next panel: the width of the white strip beside it, and
    how much of the line has just that width. -> (width, share), (0, 0.0) without a strip"""
    x1, y1, x2, y2 = seg
    n = max(abs(x2 - x1), abs(y2 - y1)) + 1
    xs, ys = np.linspace(x1, x2, n), np.linspace(y1, y2, n)
    flat = abs(x2 - x1) >= abs(y2 - y1)
    h, w = gray.shape
    best = (0, 0.0)
    for way in (-1, 1):
        off = np.arange(FAR)[:, None] * way
        x = np.clip(np.round(xs + (0 * off if flat else off)).astype(int), 0, w - 1)
        y = np.clip(np.round(ys + (off if flat else 0 * off)).astype(int), 0, h - 1)
        m = gray[y, x] > 215
        first = np.where(m[:6].any(axis=0), m[:6].argmax(axis=0), -1)
        run = _until(m, first)
        ok = run[run >= THIN]
        if len(ok) < 0.4 * n:
            continue
        usual = int(np.median(ok))
        share = float((np.abs(run - usual) <= 1).mean())
        if usual < FAR - 6 and share > best[1]:
            best = (usual, share)
    return best


def gap_votes(image):
    """What one page says about the distance between its panels -> (between rows, side by side)"""
    gray, dark, _r = _small(image)
    page = np.zeros((2, FAR))
    for q in _ruled(dark):
        wide, share = _across(gray, q)
        if share >= 0.7:
            page[0 if abs(q[2] - q[0]) >= abs(q[3] - q[1]) else 1, wide] += max(abs(q[2] - q[0]), abs(q[3] - q[1]))
    for k in (0, 1):                                 # every page one vote
        page[k] = page[k] / page[k].sum() if page[k].sum() > 100 else 0
    return page


def usual_gaps(pages):
    """The distance between two panels is one habit of the artist and the same through a book:
    between rows 17, side by side 4 in one, 11 and 4 in another (83 to 98% of all gaps, also in
    books drawn without a template). -> (between rows, side by side), 0 where a book has no habit"""
    count = sum(pages, np.zeros((2, FAR)))
    out = []
    for votes in count:
        if votes.sum() < 3:
            out.append(0)
            continue
        three = np.convolve(votes, [1, 1, 1], "same")
        at = int(three.argmax())
        near = np.arange(max(0, at - 1), min(FAR, at + 2))
        out.append(float((near * votes[near]).sum() / votes[near].sum()) if three[at] >= 0.6 * votes.sum() else 0)
    return tuple(out)


def spacing(images):
    return usual_gaps([gap_votes(image) for image in images])


def _runs(m):
    """Every free stretch from left to right -> (row, start, length)"""
    h, w = m.shape
    wide = np.zeros((h, w + 2), bool)
    wide[:, 1:-1] = m
    r = wide.ravel()
    ends = np.flatnonzero(r[1:] != r[:-1]) + 1
    a, b = ends[::2], ends[1::2]
    return a // (w + 2), a % (w + 2) - 1, b - a


def _stretches(rows, xs, short):
    """Points one after the other in a row, at least so many -> [(row, first x, how many)]"""
    if not len(xs):
        return []
    order = np.lexsort((xs, rows))
    r, x = rows[order], xs[order]
    first = np.flatnonzero(np.r_[True, (np.diff(r) != 0) | (np.diff(x) != 1)])
    many = np.diff(np.r_[first, len(x)])
    keep = many >= short
    return list(zip(r[first][keep].tolist(), x[first][keep].tolist(), many[keep].tolist()))


def _light(gray, dark, gaps, hid):
    """From a point A in the white shine a light: it goes on until something stands in its way or
    the page ends, and that is point B (the user's picture, 2026-12-25). In the space between two
    panels it goes far along, and across it stops at the book's own distance. A bubble only stops
    it; from the other side it shines again. What stopped it tells what it is: a gap ends at the
    edge of the page, in the next gap or at a bubble, the space between two strands of hair at a
    drawing. -> (beams that end so on both sides, the other long ones), each in the middle of its gap"""
    free = (gray > 215) & (dark > 110)
    short = SHORT * min(gray.shape)
    out, loose = [], []
    for turn, gap in ((False, gaps[0]), (True, gaps[1])):
        f = free.T if turn else free
        h, w = f.shape
        if not gap:
            continue
        covered = hid.T if turn else hid
        ok = np.zeros((h, w), bool)
        at, start, far = _runs(f.T)
        open_ = np.zeros((h, w), bool)               # white, and much wider than a gap: the next gap, seen along
        wide = far > max(2 * gap, gap + 12)
        for x, y, n in zip(at[wide], start[wide], far[wide]):
            open_[y:y + n, x] = True
        fits = np.abs(far - gap) <= max(1.6, 0.15 * gap)
        for x, y, n in zip(at[fits], start[fits], far[fits]):
            ok[y:y + n, x] = True
        ok = (cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8)) > 0) & f
        ys, xs = np.nonzero(ok)
        beams = []
        for angle in np.arange(-15, 15.1, 1.5):
            lean = float(np.tan(np.radians(angle)))
            shift = np.round(lean * np.arange(w)).astype(int)
            for q, a, n in _stretches(ys + shift[xs], xs, short):
                beams.append((n * (1 - abs(lean) / 2), lean, q, a, a + n - 1))
        used = np.zeros((h, w), bool)
        for _n, lean, q, a, b in sorted(beams, reverse=True):
            x = np.arange(a, b + 1)
            y = np.clip(np.round(q - lean * x).astype(int), 0, h - 1)
            if used[y, x].mean() > 0.3:
                continue
            for off in range(-int(gap) - 1, int(gap) + 2):
                used[np.clip(y + off, 0, h - 1), x] = True
            ends = []
            for way in (-1, 1):                      # from the beam to the wall on each side
                ends.append(float(np.median([next((o for o in range(30) if not 0 <= v + way * o < h or not f[v + way * o, u]), 30)
                                             for u, v in zip(x[::9], y[::9])])))
            mid = (ends[1] - ends[0]) / 2
            p = (a, int(round(q - lean * a + mid)), b, int(round(q - lean * b + mid)))
            p = tuple(int(np.clip(v, 0, (w if k % 2 == 0 else h) - 1)) for k, v in enumerate(p))
            free_end = []
            for x_, y_, way in ((p[0], p[1], -1), (p[2], p[3], 1)):
                xs_ = x_ + way * np.arange(1, 11)
                if xs_[-1] < 0 or xs_[-1] >= w:
                    free_end.append(True)            # the edge of the page
                    continue
                ys_ = np.clip(np.round(y_ - lean * way * np.arange(1, 11)).astype(int), 0, h - 1)
                free_end.append(bool(open_[ys_, xs_].sum() >= 3 or covered[ys_, xs_].sum() >= 3))
            (out if all(free_end) else loose).append((p[1], p[0], p[3], p[2]) if turn else p)
    return out, loose


def _joined(sure):
    """Pieces of one line, on both sides of a bubble or a figure, as one -> [(line, drawn length)]"""
    left, out = sorted(sure, key=lambda q: -max(abs(q[2] - q[0]), abs(q[3] - q[1]))), []
    while left:
        a = left.pop(0)
        flat = abs(a[2] - a[0]) >= abs(a[3] - a[1])
        k, o = (0, 1) if flat else (1, 0)
        parts, more = [(a[k], a[k + 2])], True
        while more:
            more = False
            for b in list(left):
                if (abs(b[2] - b[0]) >= abs(b[3] - b[1])) != flat:
                    continue
                lean = (a[o + 2] - a[o]) / max(1, a[k + 2] - a[k])
                at = lambda v: a[o] + lean * (v - a[k])
                far = max(0, b[k] - a[k + 2], a[k] - b[k + 2])
                off = 3 + 0.02 * far
                if abs(at(b[k]) - b[o]) <= off and abs(at(b[k + 2]) - b[o + 2]) <= off and far <= 0.5 * SIZE:
                    parts.append((b[k], b[k + 2]))
                    left.remove(b)
                    ends = sorted([(a[k], a[o]), (a[k + 2], a[o + 2]), (b[k], b[o]), (b[k + 2], b[o + 2])])
                    a = (ends[0][0], ends[0][1], ends[-1][0], ends[-1][1]) if flat else (ends[0][1], ends[0][0], ends[-1][1], ends[-1][0])
                    more = True
        parts.sort()
        drawn, end = 0, -1
        for u, v in parts:
            drawn += max(0, v - max(u, end))
            end = max(end, v)
        out.append((a, drawn))
    return out


def _runs_on(dark, end, flat):
    """Does the frame run on, unbroken, past this end of a line? At a gutter it is interrupted:
    the gap comes out there. Past a tree, a door or the horizon it goes straight on, and the
    line is part of the drawing. -> True, False, or None when nothing is drawn there at all"""
    h, w = dark.shape
    x, y = end
    a, b = (y, h) if flat else (x, w)                # along the frame, across the line's direction
    lo, hi = max(0, a - 16), min(b, a + 17)
    side = max(0, (x if flat else y) - 5), (x if flat else y) + 6
    part = dark[lo:hi, side[0]:side[1]] if flat else dark[side[0]:side[1], lo:hi].T
    if part.size == 0 or hi - lo < 20:
        return None
    ink = (part < 130)
    column = int(ink.mean(axis=0).argmax())
    drawn = ink[:, max(0, column - 1):column + 2].any(axis=1)
    if drawn.mean() < 0.35:
        return None
    gap = longest = 0
    for v in drawn:
        gap = 0 if v else gap + 1
        longest = max(longest, gap)
    return longest < 3


def _four_sided(shape):
    """The largest four-sided figure in a shape: the corners of its hull that lie farthest out in
    each quarter, moved until the area is largest (Pang et al. 2014) -> (4 points, area)"""
    contours, _ = cv2.findContours(shape.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea)).reshape(-1, 2).astype(float)
    mid = hull.mean(axis=0)
    corners = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        part = hull[((hull[:, 0] - mid[0]) * sx >= 0) & ((hull[:, 1] - mid[1]) * sy >= 0)]
        if not len(part):
            return None, 0.0
        corners.append(part[np.argmax(((part - mid) ** 2).sum(axis=1))])
    area = lambda q: abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(q, q[1:] + q[:1]))) / 2
    for _ in range(2):
        for k in range(4):
            near = hull[((hull - corners[k]) ** 2).sum(axis=1) <= 14 ** 2]
            corners[k] = max(near, key=lambda v: area(corners[:k] + [v] + corners[k + 1:]))
    return corners, area(corners)


def _gutter(gray, dark):
    """The white that hangs together with the edge of the page, through openings wider than a gap
    in a hand-drawn frame."""
    h, w = gray.shape
    page = np.ones((h + 2, w + 2), np.uint8)
    page[1:-1, 1:-1] = gray > 215
    wide = cv2.morphologyEx(page, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    wide[[0, -1], :] = wide[:, [0, -1]] = 1
    _n, lab = cv2.connectedComponents(wide, connectivity=4)
    return (lab == lab[0, 0])[1:-1, 1:-1]


def _white(gutter, a, b):
    """Pang's confidence of a cut: how much of its length runs in the gutter, 0..1. Looked for a
    few pixels to both sides, for our line is the frame and the gutter is beside it."""
    h, w = gutter.shape
    n = max(abs(b[0] - a[0]), abs(b[1] - a[1])) + 1
    xs, ys = np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)
    flat = abs(b[0] - a[0]) >= abs(b[1] - a[1])
    best = 0.0
    for off in range(-7, 8):
        x = np.clip(np.round(xs + (0 if flat else off)).astype(int), 0, w - 1)
        y = np.clip(np.round(ys + (off if flat else 0)).astype(int), 0, h - 1)
        best = max(best, float(gutter[y, x].mean()))
    return best


def _divided(own, borders, gutter):
    """Does a border with some gutter beside it run right through this piece?"""
    if gutter is None:
        return False
    h, w = own.shape
    ys, xs = np.nonzero(own)
    bw, bh = np.ptp(xs) + 1, np.ptp(ys) + 1
    for _a, _drawn, need, (p, q) in borders:
        if need == LIT:
            p, q = _a[:2], _a[2:]                    # light in it: also when it ends at another border (T)
        flat = abs(q[0] - p[0]) >= abs(q[1] - p[1])
        n = max(abs(q[0] - p[0]), abs(q[1] - p[1])) + 1
        x = np.clip(np.round(np.linspace(p[0], q[0], n)).astype(int), 0, w - 1)
        y = np.clip(np.round(np.linspace(p[1], q[1], n)).astype(int), 0, h - 1)
        in_ = own[y, x] | (need == LIT)              # light runs in the gap, so only its sides count
        # not its own edge: some of it lies on both sides
        d = max(14 if need == LIT else 8, int(0.06 * (bh if flat else bw)))
        both = in_ & own[np.clip(y - (d if flat else 0), 0, h - 1), np.clip(x - (0 if flat else d), 0, w - 1)] & own[
            np.clip(y + (d if flat else 0), 0, h - 1), np.clip(x + (0 if flat else d), 0, w - 1)]
        if need == LIT and both.sum() > max(0.7 * n, 0.2 * (bw if flat else bh)):
            return True
        if both.sum() > 0.7 * (bw if flat else bh):
            at = np.flatnonzero(both)
            if need < 1 and _white(gutter, (x[at[0]], y[at[0]]), (x[at[-1]], y[at[-1]])) >= SPLIT:
                return True
    return False


def _islands(gray, dark, gutter):
    """Pieces the gutter goes all the way round, that are a clean four-sided figure: each is one
    panel, whatever lines there are in it. The gutter is found as in Pang et al. 2014, "A Robust
    Panel Extraction Method for Manga": the white that hangs together with the page's edge."""
    h, w = gray.shape
    block = (~gutter).astype(np.uint8)
    # what is thin hangs out of a panel (a tail, a drawn sound), or is a page number
    body = cv2.morphologyEx(block, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(body, connectivity=4)
    out = []
    for k in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[k])
        if bw * bh < MIN_SHARE * h * w or min(bw, bh) < MIN_SIDE * min(h, w) or bw * bh > 0.85 * h * w:
            continue
        own = lab == k
        _c, four = _four_sided(own)
        hull = cv2.contourArea(cv2.convexHull(cv2.findNonZero(own.astype(np.uint8))))
        if four and area >= CLEAN * four and four >= CLEAN * hull:
            out.append(own)
    return out


def _shapes(gray, dark):
    """Every closed white shape by its basic form: circle, square or triangle, whichever covers it
    best, or mixed. -> [(kind, filled shape, x, y)]. Bubbles are the circles of a page, and they
    stand on its borders."""
    h, w = gray.shape
    out = []
    n, lab, st, _ = cv2.connectedComponentsWithStats(((gray > 215) & (dark > 110)).astype(np.uint8), connectivity=4)
    for k in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[k])
        if area < 250 or min(bw, bh) < 14 or bw * bh > 0.35 * h * w:
            continue
        q = max(5, int(0.12 * min(bw, bh))) | 1
        m = np.zeros((bh + 2 * q, bw + 2 * q), np.uint8)
        m[q:-q, q:-q] = lab[y:y + bh, x:x + bw] == k
        edge, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(m, edge, -1, 1, -1)         # the text in it is part of the shape
        body = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (q, q)))
        edge, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        edge = max(edge, key=cv2.contourArea) if edge else None
        if edge is None or len(edge) < 12 or cv2.contourArea(edge) < 200:
            continue
        # the circle with the same middle, spread and lean (moments); the smallest square and triangle
        mo = cv2.moments(edge)
        val, vec = np.linalg.eigh(np.array([[mo["mu20"], mo["mu11"]], [mo["mu11"], mo["mu02"]]]) / mo["m00"])
        round_ = ((mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]), (4 * np.sqrt(max(val[1], 1)), 4 * np.sqrt(max(val[0], 1))),
                  float(np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))))
        fits = {}
        for kind in ("circle", "square", "triangle"):
            z = np.zeros_like(body)
            if kind == "circle":
                cv2.ellipse(z, round_, 1, -1)
            else:
                pts = cv2.boxPoints(cv2.minAreaRect(edge)) if kind == "square" else cv2.minEnclosingTriangle(edge)[1]
                if pts is None:
                    continue
                cv2.fillPoly(z, [np.round(pts).astype(np.int32)], 1)
            fits[kind] = float((z & body).sum() / max(1, (z | body).sum()))
        kind = max(fits, key=fits.get)
        out.append((kind if fits[kind] >= 0.86 else "mixed", m, x - q, y - q))
    return out


def _hidden(gray, dark, spoken):
    """Where a speech lies: the closed shape round its text, with its outline, however thick that
    is drawn. What is behind it nobody can know, so it speaks neither for a border nor against."""
    h, w = gray.shape
    out = np.zeros((h, w), np.uint8)
    said = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in spoken:
        said[max(0, int(y1)):int(y2) + 1, max(0, int(x1)):int(x2) + 1] = 1
    for kind, m, x, y in _shapes(gray, dark):
        a, b, c, d = max(0, x), max(0, y), min(w, x + m.shape[1]), min(h, y + m.shape[0])
        part = m[b - y:d - y, a - x:c - x]
        area = int(part.sum())
        text = int((part & said[b:d, a:c]).sum())
        if text > 0.12 * area or kind == "circle" and area > 0.004 * h * w:
            out[b:d, a:c] |= part
    out |= said
    near = cv2.dilate(out, np.ones((29, 29), np.uint8)) & (dark < 130)     # its outline
    return (cv2.dilate(out, np.ones((9, 9), np.uint8)) | near) > 0


def _strips(gray, dark):
    """Places in a narrow white strip with a straight line or edge along both its sides: what a
    gutter looks like, however short the piece. -> (strips across, strips down)"""
    out = []
    for turn in (False, True):
        g, d = (gray.T, dark.T) if turn else (gray, dark)
        h, w = g.shape
        ink = cv2.dilate((d < 130).astype(np.uint8), np.ones((3, 1), np.uint8))
        line = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 13), np.uint8)) > 0
        pad = np.zeros((1, w), bool)
        white = np.vstack([pad, (g > 215) & (d > 130), pad]).T    # column by column
        ends = np.flatnonzero(np.diff(white.astype(np.int8).ravel()))
        m = np.zeros((h, w), bool)
        a, b = ends[::2], ends[1::2]
        fits = (b - a >= THIN) & (b - a <= 24)
        a, b = a[fits], b[fits]
        x, y = np.divmod(a + 1, h + 2)
        y = y - 1
        e = y + b - a                                # white from y up to e
        inside = (y >= 1) & (e < h)
        x, y, e = x[inside], y[inside], e[inside]
        more = np.vstack([np.zeros((3, w), bool), line, np.zeros((3, w), bool)])      # a line within 3 points of both ends?
        above = np.any([more[y + 3 - k, x] for k in range(4)], axis=0)
        below = np.any([more[e + 3 + k, x] for k in (-1, 0, 1, 2)], axis=0)
        for x_, y_, e_ in zip(x[above & below], y[above & below], e[above & below]):
            m[y_:e_, x_] = True
        out.append(m.T if turn else m)
    return out


def _narrow(mask):
    """Of the white that hangs together with the page's edge only what is as narrow as a gutter:
    white also runs out through a frame that a drawn sound breaks (new manga, page 17).
    -> (narrow from top to bottom, narrow from left to right)"""
    out = []
    for m in (mask, mask.T):
        h, w = m.shape
        pad = np.zeros((1, w), bool)
        ends = np.flatnonzero(np.diff(np.vstack([pad, m, pad]).T.astype(np.int8).ravel()))
        keep = np.zeros((h, w), bool)
        for a, b in zip(ends[::2], ends[1::2]):
            if 2 <= b - a <= 24:
                x, y = divmod(int(a), h + 2)
                keep[y:y + int(b - a), x] = True
        out.append(keep)
    return out[0], out[1].T


def _expected(lab, gray, dark, hid, gutter, notes=None):
    """Rough shape first, then look where a border has to be. A bubble on a border leaves two
    notches of the gutter, one at each side of the panel. By itself each is too short to count,
    and the bubble's part was counted as not drawn (new manga 100, magic manga 77, 92, 140). An
    eye joins the two notches. So: from a notch in one side to a notch in the side across, and
    only what is not hidden is judged. notes gets the numbers of every border tried."""
    strips = _strips(gray, dark)
    gaps = _narrow(gutter)
    h, w = lab.shape
    todo = [k for k in range(1, int(lab.max()) + 1) if (lab == k).sum() > 2 * MIN_SHARE * h * w]
    while todo:
        k = todo.pop()
        own = lab == k
        four, _area = _four_sided(own)
        if four is None:
            continue
        whole = own.astype(np.uint8)
        cv2.fillPoly(whole, [np.array(four, np.int32)], 1)
        best = None
        for turn in (False, True):                   # borders down, borders across
            m, area, hide = (strips[1], whole, hid) if not turn else (strips[0].T, whole.T, hid.T)
            cols = np.flatnonzero(area.any(axis=0))
            top = area.argmax(axis=0)
            low = area.shape[0] - 1 - area[::-1].argmax(axis=0)
            side = MIN_SIDE * min(h, w)
            cols = cols[(cols > cols[0] + side) & (cols < cols[-1] - side)]
            ends = []
            open_ = gaps[0].T if turn else gaps[1]
            ink = dark.T if turn else dark
            for way in (0, 1):
                hit = []
                for x in cols:
                    piece = m[top[x] + 4:top[x] + 26, x] if way == 0 else m[low[x] - 25:low[x] - 3, x]
                    # a notch: the gutter comes in through a gap in the frame, however short it is.
                    # Between hair or speed lines there is white too, but there the frame is closed
                    lo, hi = (top[x] - 5, top[x] + 8) if way == 0 else (low[x] - 7, low[x] + 6)
                    frame = (top[x] - 5, top[x] + 3) if way == 0 else (low[x] - 2, low[x] + 6)
                    if (ink[max(0, frame[0]):frame[1], x] < 130).any():
                        continue
                    into = open_[max(0, lo):hi, x]
                    if piece.size and piece.mean() > 0.6 or into.sum() >= 5:
                        hit.append(int(x))
                groups = np.split(np.array(hit, int), np.flatnonzero(np.diff(hit) > 2) + 1) if hit else []
                ends.append([float(q.mean()) for q in groups if 2 <= len(q) <= 24])
            for a in ends[0]:
                for c in ends[1]:
                    y1, y2 = int(top[int(a)]), int(low[int(c)])
                    n = y2 - y1 + 1
                    if n < side or abs(c - a) > 0.27 * n:
                        continue
                    y = np.arange(y1, y2 + 1)
                    x = np.linspace(a, c, n)
                    seen = np.zeros(n, bool)
                    behind = hide[y, np.round(x).astype(int)]
                    for off in (-1, 0, 1):
                        at = np.clip(np.round(x + off).astype(int), 0, m.shape[1] - 1)
                        seen |= m[y, at]
                        if behind.mean() > 0.2:      # under a bubble the rest is short: the bare gap will do
                            seen |= open_[y, at]
                    known = seen | ~behind
                    share = float(seen.sum() / max(1, known.sum()))
                    line = ((a, y1), (c, y2)) if not turn else ((y1, a), (y2, c))
                    if notes is not None:
                        notes.append((tuple(tuple(int(v) for v in q) for q in line), n, int(seen.sum()), int((~known).sum()), round(share, 2)))
                    if share >= KNOWN and seen.sum() >= 12 and (best is None or share * n > best[0]):
                        best = (share * n, turn, line)
        if best is None:
            continue
        _s, turn, ((ax, ay), (bx, by)) = best
        yy, xx = np.nonzero(own)
        off = (xx - (ax + (yy - ay) * (bx - ax) / max(1, by - ay))) if not turn else (yy - (ay + (xx - ax) * (by - ay) / max(1, bx - ax)))
        new = int(lab.max()) + 1
        lab[yy[off > 1], xx[off > 1]] = new
        lab[yy[np.abs(off) <= 1], xx[np.abs(off) <= 1]] = 0
        todo += [q for q in (k, new) if (lab == q).sum() > 2 * MIN_SHARE * h * w]
    return lab


def _compact(lab, spoken):
    """A panel is a compact area. The white margin round the page is a thin ring: a drawing without
    a frame hangs together with it, and what stood at the bottom of the page was read as if it began
    at the top (new manga, pages 13, 151, 162, 172). The thin parts go, each body is one area."""
    h, w = lab.shape
    k = max(5, int(FAT * min(h, w)))
    out = np.zeros_like(lab)
    new = 0
    for n in range(1, int(lab.max()) + 1):
        own = (lab == n).astype(np.uint8)
        ys, xs = np.nonzero(own)
        if not len(ys):
            continue
        x, y, bw, bh = xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1
        whole = [own]
        if len(ys) < 0.8 * bw * bh and bw > 0.8 * w:     # only what goes round something
            # the paper beyond the edge counts as area, or a panel at the edge gets thinner
            big = cv2.copyMakeBorder(own, k, k, k, k, cv2.BORDER_CONSTANT, value=0)
            body = cv2.morphologyEx(big, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))[k:-k, k:-k]
            m, parts, st, _ = cv2.connectedComponentsWithStats(body, connectivity=4)
            fat = [(parts == i).astype(np.uint8) for i in range(1, m) if st[i][4] >= MIN_SHARE * h * w]
            whole = fat or whole
        for q in whole:
            new += 1
            out[q > 0] = new
    return out


def _corners(lab, dark):
    """A side hidden by a bubble, and the panel ran out to the edge of the page (page 168). But the
    two sides beside it are drawn, and both begin at the same height: there are its corners."""
    h, w = lab.shape
    for k in range(1, int(lab.max()) + 1):
        ys, xs = np.nonzero(lab == k)
        if not len(ys):
            continue
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        for turn in range(4):                        # top, bottom, left, right
            a, b, c, d = (x1, y1, x2, y2) if turn < 2 else (y1, x1, y2, x2)
            page = dark if turn < 2 else dark.T
            size = page.shape[0]
            far = turn % 2
            if (d < size - 3) if far else (b > 2):
                continue                             # it ends before the edge of the page
            starts = []
            for lo, hi in ((a + 1, a + 14), (c - 14, c)):    # its own line, not the neighbour's
                strip = (page[b:d, max(0, lo):hi] < 130)
                if strip.size == 0:
                    break
                col = int(strip.mean(axis=0).argmax())
                line = strip[:, max(0, col - 1):col + 2].any(axis=1)
                line = line[::-1] if far else line
                run = np.convolve(line, np.ones(40), "valid") >= 36
                if not run.any():
                    break
                starts.append(int(run.argmax()) + int(line[int(run.argmax()):].argmax()))
            if len(starts) == 2 and abs(starts[0] - starts[1]) <= 6 and 10 < min(starts) < 0.25 * (d - b):
                cut = min(starts)
                own = lab == k
                out = np.zeros_like(own)
                if turn == 0:
                    out[:y1 + cut] = True
                elif turn == 1:
                    out[y2 - cut:] = True
                elif turn == 2:
                    out[:, :x1 + cut] = True
                else:
                    out[:, x2 - cut:] = True
                lab[own & out] = 0
    return lab


def _captions(lab, st, n, spoken, gray):
    """A white box with nothing but a text in it has straight borders too, and is no panel: read
    as one, the narration of a panel came out of turn (new manga, pages 6, 23, 36)."""
    out = []
    h, w = lab.shape
    for k in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[k])
        if area < 60 or bw * bh > 0.12 * h * w or gray is None:
            continue
        own = lab[y:y + bh, x:x + bw] == k
        rest = own.copy()
        text = 0
        for x1, y1, x2, y2 in spoken:
            a, b, c, d = int(x1) - x - 3, int(y1) - y - 3, int(x2) - x + 3, int(y2) - y + 3
            if c <= 0 or d <= 0 or a >= bw or b >= bh:
                continue
            part = np.s_[max(0, b):d, max(0, a):c]
            text += int(own[part].sum())
            rest[part] = False
        if text > 0.15 * area and (not rest.any() or (np.abs(gray[y:y + bh, x:x + bw][rest].astype(int)
                                   - int(np.median(gray[y:y + bh, x:x + bw][rest]))) > 40).mean() < 0.06):
            out.append(k)
    return out


def _cells(sure, shape, maybe=(), alone=0.55, spoken=(), gray=None, dark=None, islands=(), gutter=None, page=None, notes=None, hid=None, beams=()):
    """Every frame line goes on until it meets one that crosses it; what they close in is a panel.
    Unlike a cut this also takes layouts where the rows of one side do not go on on the other.
    A line counts when enough of it is really drawn, once it has reached its ends (Kumiko's rule)."""
    h, w = shape
    lines = _joined(sure)
    lines = [(a, d, DRAWN) for a, d in lines] + [(a, d, LIT) for a, d in _joined(beams)]
    # without a white gutter (one line between two panels, or a grey page) it has to be drawn
    # nearly all the way from border to border, and straight up or across
    lines += [(a, d, alone) for a, d in _joined(maybe) if d >= 0.12 * min(h, w)
              and min(abs(a[2] - a[0]), abs(a[3] - a[1])) <= UPRIGHT * max(abs(a[2] - a[0]), abs(a[3] - a[1]))]
    for _turn in range(4):
        crossing = {}
        for way in (True, False):
            m = np.zeros((h, w), np.uint8)
            for a, _d, _n in lines:
                if (abs(a[2] - a[0]) >= abs(a[3] - a[1])) == way:
                    cv2.line(m, a[:2], a[2:], 1, 3)
            crossing[not way] = m
        full = []
        for a, drawn, need in lines:
            flat = abs(a[2] - a[0]) >= abs(a[3] - a[1])
            k = 0 if flat else 1
            n = max(1, a[k + 2] - a[k])
            dx, dy = (a[2] - a[0]) / n, (a[3] - a[1]) / n
            ends = []
            for x, y, way in ((a[0], a[1], -1), (a[2], a[3], 1)):
                stop = (x, y)
                near = crossing[flat][max(0, y - 4):y + 5, max(0, x - 4):x + 5].any()
                for step in range(1, 0 if near else int(REACH * (w if flat else h))):
                    p, q = int(round(x + way * dx * step)), int(round(y + way * dy * step))
                    if not (0 <= p < w and 0 <= q < h) or crossing[flat][q, p]:
                        stop = (min(w - 1, max(0, p)), min(h - 1, max(0, q)))
                        break
                ends.append(stop)
            long = max(abs(ends[1][0] - ends[0][0]), abs(ends[1][1] - ends[0][1]), 1)
            if dark is not None:
                past = [_runs_on(dark, e, flat) for e in ends]
                if True in past and False not in past:
                    continue                         # inside a panel
            if gutter is not None and need == DRAWN and _white(gutter, *ends) < WHITE:
                continue                             # well drawn, but no gutter: a tree, a door
            known = long
            if hid is not None and need == LIT and drawn >= SEEN * long:
                # what a bubble or a caption covers nobody can know: only the rest is asked about
                xs = np.clip(np.round(np.linspace(ends[0][0], ends[1][0], long)).astype(int), 0, w - 1)
                ys = np.clip(np.round(np.linspace(ends[0][1], ends[1][1], long)).astype(int), 0, h - 1)
                known = max(drawn, long - int(hid[ys, xs].sum()))
            if drawn >= need * known:
                full.append((a, drawn, need, ends))
        if len(full) == len(lines):
            break
        lines = [q[:3] for q in full]        # without the wrong ones the others end elsewhere
    out = np.zeros((h, w), np.uint8)
    for _a, _d, _n, ends in full:
        cv2.line(out, ends[0], ends[1], 1, 3)
    _n, lab, _st, _ = cv2.connectedComponentsWithStats((out == 0).astype(np.uint8), connectivity=4)
    islands = [own for own in islands if not _divided(own, full, gutter)]
    for own in islands:                              # over what the lines made of it
        lab[own] = lab.max() + 1
    lab = _compact(lab, spoken)
    if dark is not None:
        lab = _corners(lab, dark)
    if islands:                                      # slivers the lines left round an island
        for own in islands:
            ring = cv2.dilate(own.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
            for k in np.unique(lab[ring]):
                part = lab == k
                if k and part.sum() < 1.5 * (part & ring).sum() and not (part & own).any():
                    lab[part] = 0
    if page is not None:
        lab = _expected(lab, gray, page, hid, gutter if gutter is not None else _gutter(gray, page), notes)
    n = int(lab.max()) + 1
    st = np.zeros((n, 5), int)
    for k in range(1, n):
        ys, xs = np.nonzero(lab == k)
        if not len(ys):
            continue                                 # an island took all of it
        st[k] = xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1, len(ys)
    boxes = []
    said = set()
    for x1, y1, x2, y2 in spoken:
        part = lab[max(0, int(y1)):int(y2) + 1, max(0, int(x1)):int(x2) + 1]
        many = np.bincount(part.ravel(), minlength=n)
        many[0] = 0
        if many.any() and many.max() > 0.5 * part.size:
            said.add(int(many.argmax()))
    for k in _captions(lab, st, n, spoken, gray):
        said.discard(k)
        st[k][4] = 0                                 # no panel, but a piece of the one round it
        x, y, bw, bh = (int(v) for v in st[k][:4])
        own = lab == k
        ring = cv2.dilate(own.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        near = np.bincount(lab[ring & ~own], minlength=n)
        near[0] = near[k] = 0
        if near.any():
            to = int(near.argmax())
            box = np.zeros((h, w), bool)             # with the line between them
            box[max(0, y - 6):y + bh + 6, max(0, x - 6):x + bw + 6] = True
            whole = cv2.morphologyEx(((lab == to) | own).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
            lab[own | whole & box & (lab == 0)] = to
            ys, xs = np.nonzero(lab == to)
            st[to] = xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1, len(ys)
    for k in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[k])
        if not area:
            continue
        # an area somebody speaks in is no margin and not too small, whatever it looks like
        if k in said and area > 0.3 * bw * bh:
            boxes.append((x, y, x + bw, y + bh, k))
            continue
        if bw * bh < MIN_SHARE * h * w or min(bw, bh) < MIN_SIDE * min(h, w) or area < 0.5 * bw * bh:
            continue
        edge = (x <= 2) + (y <= 2) + (x + bw >= w - 2) + (y + bh >= h - 2)
        if edge and min(bw / w, bh / h) < 0.13:
            continue                                 # the margin
        boxes.append((x, y, x + bw, y + bh, k))
    return boxes, lab


class Panel:
    """A panel as it is drawn: its shape, not only the rectangle round it. Two slanted panels
    lie side by side while their rectangles overlap; a speech in such a corner went to the
    wrong one (145 of 221 overlapping pairs of the panel model were that, 2026-12-25)."""

    def __init__(self, shape, box, scale):
        self.shape, self.scale = shape, scale        # bool, in the small page
        self.box = tuple(v / scale for v in box)
        core = _tight(shape, box) or box             # without the corners: for the reading order
        self.core = tuple(v / scale for v in core)
        self._far = None

    def holds(self, x, y):
        h, w = self.shape.shape
        return bool(self.shape[min(h - 1, max(0, int(y * self.scale))), min(w - 1, max(0, int(x * self.scale)))])

    def share(self, box):
        """How much of a box on the page lies in this panel, 0..1"""
        x1, y1, x2, y2 = (int(v * self.scale) for v in box)
        part = self.shape[max(0, y1):y2 + 1, max(0, x1):x2 + 1]
        return float(part.mean()) if part.size else 0.0

    def distance(self, x, y):
        if self._far is None:
            self._far = cv2.distanceTransform((~self.shape).astype(np.uint8), cv2.DIST_L2, 3)
        h, w = self.shape.shape
        return float(self._far[min(h - 1, max(0, int(y * self.scale))), min(w - 1, max(0, int(x * self.scale)))]) / self.scale


def owner(box, found):
    """The number of the panel a speech belongs to: the one most of it lies in, or, when it lies
    in none, the nearest. None without panels."""
    if not found:
        return None
    share = [p.share(box) for p in found]
    if max(share) > 0:
        return int(np.argmax(share))
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return int(np.argmin([p.distance(x, y) for p in found]))


def find(image, speeches=(), notes=None, gaps=(0, 0)):
    """-> [Panel] in reading order. speeches: the boxes of the texts, when they are known already;
    gaps: spacing() of the book"""
    from .panels import reading_order

    gray, dark, r = _small(image)
    # a page drawn on a template has a white margin all round and white gutters: there a line
    # without one is a window or a wall. Where the art runs off the page (doujinshi mostly)
    # the artist divides as they like, often by a single line
    sides = [gray[2:8], gray[-8:-2], gray[:, 2:8], gray[:, -8:-2]]
    custom = sum(float((q > 235).mean()) > 0.8 for q in sides) <= 2
    gutter = _gutter(gray, dark)
    every = _segments(gray) if custom else _ruled(dark)
    sure = [q for q in every if _beside(gray, q, custom) >= 0.6]
    hid = _hidden(gray, dark, [[v * r for v in q] for q in speeches])
    beams = []
    if gaps[0] or gaps[1]:
        beams, loose = _light(gray, dark, gaps, hid)
        if not custom:
            # from a gap the light finds its way out to the edge of the page; from a white pillar, a
            # line in a menu or the strip beside a caption it does not (new manga 20, 122, 146)
            inside = [q for q in beams if _white(gutter, q[:2], q[2:]) < 0.5]
            beams = [q for q in beams if q not in inside]
            loose = [q for q in loose if _white(gutter, q[:2], q[2:]) >= 0.5]
        sure = sure + loose
    if not custom:
        sure += _stubs(dark, every)
    boxes, lab = _cells(sure, gray.shape, [q for q in every if q not in sure], ALONE if custom else STRICT, gray=gray, dark=None if custom else dark,
                        islands=_islands(gray, dark, gutter), gutter=None if custom else gutter, page=dark, notes=notes,
                        beams=beams, hid=hid,
                        spoken=[[v * r for v in q] for q in speeches])
    out = [Panel(lab == k, (a, b, c, d), r) for a, b, c, d, k in boxes if (gray[b:d, a:c][lab[b:d, a:c] == k] < 225).mean() > 0.04]
    order = reading_order([p.core for p in out])
    return sorted(out, key=lambda p: order.index(p.core))


def panels(image):
    """The same as rectangles: [(x1, y1, x2, y2)]"""
    return [p.box for p in find(image)]
