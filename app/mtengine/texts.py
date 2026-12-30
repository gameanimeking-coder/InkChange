"""
mtengine.texts  -  where text stands, by the line method
========================================================
Our own text finder (2026-12-26), no trained file. The user's process: redraw, separate, sort out; then
again with what is left, closer, where it is hard.

    0. redraw     the page from the lines alone (redrawn); everything below looks at that page only
    1. separate   the panels (ours.py) and the speech bubbles (rooms.py)
    2. subtract   frames and the outlines of the bubbles: what is left IN a bubble is its text
    3. sort       outside, the eyes (eye.py) show the spots where writing may be, and in each spot the things on the
                  redrawn page are sorted: black letters, white ones, on grey, coloured; the best way of looking counts
    4. rebirth    a bubble nobody found is born again from the text in it
    5. divide     letters into columns (or rows), small reading aids beside them into their own

redrawn(gray) -> the page drawn anew from the lines only: along each line one tone from stop to stop
find(rgb) -> dict(lines=[Line], mask=the letters' own points, 255 = a letter)
Line: box, size (of a letter), upright (a column), where ("bubble", "free", "reborn"), sure
"""
from __future__ import annotations

import cv2
import numpy as np

DIFFERS = 40                                       # grey steps between a letter and the paper of its bubble
GOOD = 1.0                                         # evidence for letters: plainly
SPECK = 5                                          # points: less is dust


class Line(dict):
    __getattr__ = dict.__getitem__


# ---------------------------------------------------------------- 5. letters into columns

def _runs(filled, least=1):
    """(from, to) of every stretch that is filled; gaps smaller than `least` do not count"""
    edge = np.flatnonzero(np.diff(np.r_[0, filled.astype(np.int8), 0]))
    out = []
    for a, b in zip(edge[::2], edge[1::2]):
        if out and a - out[-1][1] < least:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def _letter_size(boxes):
    """How large a whole letter is here: pieces that lie on or right beside each other are one letter"""
    if not len(boxes):
        return 0.0
    side = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    big = np.sort(side)[::-1]
    return float(np.median(big[:max(1, int(np.ceil(len(big) * 0.4)))]))


def _blocks(boxes, reach):
    """Pieces nearer than `reach` belong together -> list of index lists"""
    n = len(boxes)
    x1, y1, x2, y2 = (boxes[:, i].astype(float) for i in range(4))
    dx = np.maximum(0, np.maximum(x1[:, None], x1[None]) - np.minimum(x2[:, None], x2[None]))
    dy = np.maximum(0, np.maximum(y1[:, None], y1[None]) - np.minimum(y2[:, None], y2[None]))
    near = np.maximum(dx, dy) < reach
    left, out = set(range(n)), []
    while left:
        group, new = set(), {left.pop()}
        while new:
            group |= new
            new = {int(j) for i in new for j in np.flatnonzero(near[i])} & left
            left -= new
        out.append(sorted(group))
    return out


def _bands(ink, size):
    """Columns of a block of upright text: (x1, x2). ink: its points only"""
    across = ink.sum(0)
    runs = _runs(across > 0, 1)
    out = []
    for a, b in runs:                              # columns that touch: cut where least is drawn
        parts = [(a, b)]
        while parts:
            c, d = parts.pop()
            n = int(round((d - c) / (1.25 * size)))
            if d - c < 1.7 * size or n < 2:
                out.append([c, d])
                continue
            near = int(0.6 * size)
            cut = c + near + int(np.argmin(across[c + near:d - near])) if d - c > 2 * near + 1 else 0
            if not cut or across[cut] > 0.25 * np.median(across[c:d]) + 1:
                out.append([c, d])
                continue
            parts += [(c, cut), (cut, d)]
    out.sort()
    done = []
    for a, b in out:                               # halves of one letter side by side
        if done and a - done[-1][1] < 0.3 * size and max(b - a, done[-1][1] - done[-1][0]) < 0.62 * size and b - done[-1][0] <= 1.15 * size:
            done[-1][1] = b
        else:
            done.append([a, b])
    return done


def _upright(boxes, size, sign=None):
    """Columns or rows? In a line the letters stand closer than the lines do. sign: the ink of writing that leaned. It is
    a sign more often than a speech, and short: there the stripes decide that showed how it leans (2026-12-28, d 122)"""
    x1, y1, x2, y2 = (boxes[:, i].astype(float) for i in range(4))
    wide, high = x2.max() - x1.min(), y2.max() - y1.min()
    if wide < 1.5 * size:
        return True
    if high < 1.5 * size:
        return wide < 2.2 * size
    if sign is not None and max(wide, high) > 1.8 * min(wide, high):
        return bool(high > wide)
    if sign is not None:
        z = sign[int(y1.min()):int(y2.max()), int(x1.min()):int(x2.max())]
        columns, rows = (float((s.astype(float) ** 2).mean() / max(1e-6, s.mean() ** 2)) for s in (z.sum(0), z.sum(1)))
        return columns > rows
    if wide < 4 * size and high > 0.6 * wide:        # a short block: manga is written downwards
        return True
    # letters of one line stand closer together than the lines do: which neighbour is the nearer one, the
    # one beside or the one below? Without the reading aids, which fill the gaps between columns
    big = np.maximum(x2 - x1, y2 - y1) > 0.55 * size
    a1, b1, a2, b2 = x1[big], y1[big], x2[big], y2[big]
    beside, below = [], []
    for i in range(len(a1)):
        level = np.minimum(b2, b2[i]) - np.maximum(b1, b1[i]) > 0.5 * np.minimum(b2 - b1, b2[i] - b1[i])
        over = np.minimum(a2, a2[i]) - np.maximum(a1, a1[i]) > 0.5 * np.minimum(a2 - a1, a2[i] - a1[i])
        g = a1[level & (a1 >= a2[i] - 1)] - a2[i]
        beside += [float(g.min())] if len(g) else []
        g = b1[over & (b1 >= b2[i] - 1)] - b2[i]
        below += [float(g.min())] if len(g) else []
    return not (len(beside) >= 3 and (len(below) < 0.4 * len(beside) or np.median(beside) < 0.7 * np.median(below)))


def _aids(lines):
    """Small reading aids: a line much smaller than its neighbour, to the right of it (or above a row)"""
    for a in lines:
        for b in lines:
            # the letters are compared, not the columns: one that hangs together with its own aids is wide,
            # and a whole column beside it was taken for an aid
            if a is b or a.upright != b.upright or a.size > 0.66 * b.size or a.em > 0.66 * b.em:
                continue
            i, j = (0, 1) if a.upright else (1, 0)
            gap = max(a.box[i] - b.box[i + 2], b.box[i] - a.box[i + 2])
            side = min(a.box[j + 2], b.box[j + 2]) - max(a.box[j], b.box[j])
            # right of its column, or above its row: never on the other side
            there = a.box[0] + a.box[2] > b.box[0] + b.box[2] if a.upright else a.box[1] + a.box[3] < b.box[1] + b.box[3]
            if there and gap < 0.45 * b.size and side > 0.5 * (a.box[j + 2] - a.box[j]):
                a["aid"] = True
                break
    return lines


def lines_of(ink, boxes, x0, y0, where, sure, group=0, straight=False, way=None):
    """ink: points of the letters (cut out at x0, y0); boxes: their pieces in it -> [Line]
    way: True columns, False rows, when that is known already"""
    out = []
    boxes = np.asarray(boxes, int).reshape(-1, 4)
    if not len(boxes):
        return out
    whole = _letter_size(boxes)
    for ids in _blocks(boxes, max(6.0, 1.15 * whole)):
        part = boxes[ids]
        size = _letter_size(part)
        if size < 5:
            continue
        x1, y1 = part[:, 0].min(), part[:, 1].min()
        x2, y2 = part[:, 2].max(), part[:, 3].max()
        tilt = 0 if straight else _tilt(ink[y1:y2, x1:x2], part, size)
        if tilt:
            out += _turned(ink[y1:y2, x1:x2], part - [x1, y1, x1, y1], tilt, int(x1 + x0), int(y1 + y0), where, sure, group)
            continue
        up = _upright(part, size, ink if straight else None) if way is None else way
        # u goes across the lines, v along them. The columns are made by the large letters alone; what is
        # small and stands in one belongs to it (dots, small kana), the rest are reading aids: those beside
        # a column filled the gap to the next, and two columns were one
        at = part - [x1, y1, x1, y1]
        cut = [ink[q[1]:q[3], q[0]:q[2]].astype(np.uint8) for q in part]
        if not up:
            at, cut = at[:, [1, 0, 3, 2]], [q.T for q in cut]
        wide, long = int(at[:, 2].max()), int(at[:, 3].max())

        def sheet(which):
            z = np.zeros((long, wide), np.uint8)
            for i in which:
                z[at[i, 1]:at[i, 3], at[i, 0]:at[i, 2]] |= cut[i]
            return z
        side = np.maximum(at[:, 2] - at[:, 0], at[:, 3] - at[:, 1])
        large = np.flatnonzero(side > 0.55 * size)
        bands = _bands(sheet(large), size)
        mid = (at[:, 0] + at[:, 2]) / 2
        home = np.full(len(at), -1)
        for k, (a, b) in enumerate(bands):
            home[(mid >= a - 0.08 * size) & (mid <= b + 0.08 * size) & (home < 0)] = k
        rest = np.flatnonzero(home < 0)
        for k in range(len(bands) + 1):
            aid = k == len(bands)
            own = rest if aid else np.flatnonzero(home == k)
            if not len(own):
                continue
            z = sheet(own)
            for a, b in _bands(z, max(5.0, _letter_size(at[own]))) if aid else [(int(at[own, 0].min()), int(at[own, 2].max()))]:
                strip = z[:, a:b]
                for c, d in _runs(strip.any(1), max(3, int((1.3 if up else 0.5) * size))):      # words of a row stand apart
                    if strip[c:d].sum() < SPECK * 2:
                        continue
                    u = np.flatnonzero(strip[c:d].any(0))
                    a2, b2 = a + int(u[0]), a + int(u[-1]) + 1
                    box = (x1 + a2, y1 + c, x1 + b2, y1 + d) if up else (x1 + c, y1 + a2, x1 + d, y1 + b2)
                    here = own[(at[own, 1] >= c - 1) & (at[own, 3] <= d + 1) & (at[own, 0] >= a2 - 1) & (at[own, 2] <= b2 + 1)]
                    out.append(Line(box=(int(box[0] + x0), int(box[1] + y0), int(box[2] + x0), int(box[3] + y0)), size=float(b2 - a2),
                                    em=_letter_size(at[here]) or float(b2 - a2), upright=bool(up), where=where, sure=bool(sure), group=group, aid=False))
    return _aids(out)


TILTS = (-36, -30, -24, -19, -15, -12, -9, 9, 12, 15, 19, 24, 30, 36)


def _tilt(ink, boxes, size):
    """Does this writing climb or fall? Degrees to turn it by, 0 = it stands straight. Along the lines the ink lies
    in stripes with gaps between them; turned rightly the stripes are the sharpest"""
    large = [b for b in boxes if max(b[2] - b[0], b[3] - b[1]) > 0.55 * size]
    if len(large) < 4:
        return 0
    f = min(1.0, 10.0 / size)
    z = cv2.resize(ink.astype(np.uint8) * 255, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32)
    side = int(np.ceil(np.hypot(*z.shape))) + 2

    def sharp(turn):
        m = cv2.getRotationMatrix2D((z.shape[1] / 2, z.shape[0] / 2), turn, 1.0)
        m[:, 2] += side / 2 - z.shape[1] / 2, side / 2 - z.shape[0] / 2
        t = cv2.warpAffine(z, m, (side, side), flags=cv2.INTER_LINEAR)
        return max(float((t.sum(k) ** 2).sum()) for k in (0, 1))
    flat = sharp(0)
    best = max((sharp(t), t) for t in TILTS)
    return best[1] if best[0] > 1.3 * flat else 0


def _turned(ink, boxes, tilt, x0, y0, where, sure, group):
    """The lines of writing that climbs or falls: found with the page turned straight, given back with their corners"""
    h, w = ink.shape
    side = int(np.ceil(np.hypot(h, w))) + 4
    m = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1.0)
    m[:, 2] += side / 2 - w / 2, side / 2 - h / 2
    z = np.zeros(ink.shape, np.uint8)
    for a, b, c, d in boxes:
        z[b:d, a:c] |= ink[b:d, a:c].astype(np.uint8)
    t = (cv2.warpAffine(z * 255, m, (side, side), flags=cv2.INTER_LINEAR) > 127).astype(np.uint8)
    n, _lab, st, _ = cv2.connectedComponentsWithStats(t, connectivity=8)
    parts = [(x, y, x + a, y + b) for x, y, a, b, area in st[1:] if area >= SPECK]
    back = cv2.invertAffineTransform(m)
    out = lines_of(t > 0, parts, 0, 0, where, sure, group, straight=True)
    for q in out:
        a, b, c, d = q.box
        p = (np.array([[a, b], [c, b], [c, d], [a, d]], float) @ back[:, :2].T + back[:, 2] + [x0, y0]).round().astype(int)
        x1, y1, x2, y2 = (*p.min(0), *p.max(0))
        q["corners"], q["box"] = p.tolist(), (max(int(x1), x0), max(int(y1), y0), min(int(x2), x0 + w), min(int(y2), y0 + h))
    return [q for q in out if q.box[2] > q.box[0] and q.box[3] > q.box[1]]


# ---------------------------------------------------------------- 3. does it look like letters?

NAMES = ("filled cells", "share of ink", "stroke to size", "even strokes", "pieces a letter", "crossings", "longest piece", "both ways", "white round it", "letters")


def measures(gray, ink, q):
    """Ten numbers of one line q. ink: the letters' points of the page. Rows are laid upright, all at one
    size (a letter = 32), so that small and large ones can be compared"""
    if q.get("corners"):                             # writing that climbs: laid straight first
        c, p = np.float32(q["corners"]), 12
        w, h = int(max(4, np.linalg.norm(c[1] - c[0]))), int(max(4, np.linalg.norm(c[3] - c[0])))
        m = cv2.getAffineTransform(c[[0, 1, 3]], np.float32([[p, p], [p + w, p], [p, p + h]]))
        to = (w + 2 * p, h + 2 * p)
        q = Line(box=(p, p, p + w, p + h), upright=q.upright)
        gray, ink = cv2.warpAffine(gray, m, to, borderValue=255), cv2.warpAffine(ink.astype(np.uint8) * 255, m, to) > 127
    x1, y1, x2, y2 = q.box
    z = ink[y1:y2, x1:x2].astype(np.uint8)
    if not q.upright:
        z = z.T
    size = max(6.0, float(z.shape[1]))
    f = 32.0 / size
    z = cv2.resize(z * 255, (32, max(8, int(round(z.shape[0] * f)))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR) > 127
    if z.sum() < 8:
        return None
    n = max(1, int(round(z.shape[0] / 32.0)))
    cell = [float(c.mean()) for c in np.array_split(z, n)]
    far = cv2.distanceTransform(np.pad(z, 1).astype(np.uint8), cv2.DIST_L2, 5)
    ridge = far[(far > 0) & (far >= cv2.dilate(far, np.ones((3, 3), np.uint8)) - 1e-6)]
    many, _, st, _ = cv2.connectedComponentsWithStats(z.astype(np.uint8), connectivity=8)
    st = st[1:]
    pieces = int((st[:, 4] > 6).sum())
    across = (np.diff(z.astype(np.int8), axis=1) == 1).sum(1) + z[:, 0]
    down = (np.diff(z.astype(np.int8), axis=0) == 1).sum() / 32.0 / n
    gx, gy = cv2.Sobel(z.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(z.astype(np.float32), cv2.CV_32F, 0, 1)
    sx, sy = float(np.abs(gx).sum()), float(np.abs(gy).sum())
    p = max(3, int(0.25 * size))
    a, b, c, d = max(0, x1 - p), max(0, y1 - p), min(gray.shape[1], x2 + p), min(gray.shape[0], y2 + p)
    on = ink[b:d, a:c]
    ring = ~(cv2.dilate(on.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    paper = gray[b:d, a:c][ring]
    even = float((np.abs(paper.astype(np.float32) - np.median(paper)) < 25).mean()) if paper.size > 10 else 0.0
    return (float(np.mean([0.08 < v < 0.6 for v in cell])), float(z.mean()), 2 * float(np.median(ridge)) / 32, float(np.std(ridge) / max(1e-6, np.mean(ridge))),
            pieces / n, float(across[across > 0].mean()) + down, float(max(st[:, 2].max(), st[:, 3].max())) / 32, min(sx, sy) / max(1e-6, max(sx, sy)), even, float(min(n, 6)))


_TABLE = None


def table():
    global _TABLE
    if _TABLE is None:
        import json
        import os
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "texts.json"), encoding="utf-8") as f:
            _TABLE = {k: [(q["cuts"], q["worth"]) for q in t] for k, t in json.load(f)["tables"].items()}
    return _TABLE


def score(values, inside, counted=None):
    """Evidence for letters. Inside a bubble and outside are counted each for itself"""
    return sum(w[int(np.digitize(v, c))] for v, (c, w) in zip(values, counted or table()["inside" if inside else "outside"]))


# ---------------------------------------------------------------- 2. what stands in a bubble

def _in_bubble(gray, m):
    """Points of the letters in a bubble (its mask, same cut-out), and their pieces"""
    core = cv2.erode(np.pad(m, 1).astype(np.uint8), np.ones((5, 5), np.uint8))[1:-1, 1:-1] > 0
    if core.sum() < 60:
        return None, []
    tone = float(np.median(gray[core]))
    ink = (np.abs(gray.astype(np.float32) - tone) > DIFFERS) & (m > 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    far = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    deep = np.zeros(n)
    np.maximum.at(deep, lab.ravel(), far.ravel())
    edge = np.bincount(lab[(far > 0) & (far <= 2.5)], minlength=n)
    keep = np.zeros(n, bool)
    for k in range(1, n):
        x, y, w, h, area = st[k]
        if area < SPECK:
            continue
        if edge[k] and deep[k] < max(6.0, 0.35 * max(w, h)):
            continue                               # the outline itself, or what comes in from outside
        keep[k] = True
    ink = keep[lab]
    return ink, [(x, y, x + w, y + h) for x, y, w, h, _a in st[1:][keep[1:]]]


def speaks(gray, m, x, y):
    """Does a text stand in this bubble (its mask at x, y)? (evidence, marks): the best of its lines, and
    whether what stands in it are marks only ("!", "......", a heart). A face has neither (the user:
    "if something is mistaken as bubble and there is no character found then you can sort it out")"""
    part = gray[y:y + m.shape[0], x:x + m.shape[1]]
    ink, pieces = _in_bubble(part, m[:part.shape[0], :part.shape[1]])
    if ink is None or not pieces:
        return -99.0, False
    def bar(b):                                      # the long stroke of a cry: a mark, no letter
        ys, xs = np.nonzero(ink[b[1]:b[3], b[0]:b[2]])
        if len(xs) < 12:
            return False
        w, h = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))[1]
        return max(w, h) > 6 * (min(w, h) + 1)
    best = -99.0
    letters = [b for b in pieces if not bar(b)]
    for some in (pieces, letters) if 0 < len(letters) < len(pieces) else (pieces,):
        on = ink if some is pieces else np.zeros_like(ink)
        if some is not pieces:
            for a, b, c, d in some:
                on[b:d, a:c] = ink[b:d, a:c]
        for q in lines_of(on, some, 0, 0, "bubble", True):
            v = measures(part, on, q)
            if v is not None:
                best = max(best, float(score(v, True)))
    large = [b for b in pieces if max(b[2] - b[0], b[3] - b[1]) >= 4]
    known = [b for b in large if _mark(ink[b[1]:b[3], b[0]:b[2]]) > 0.86]
    return best, bool(large) and len(large) <= 14 and len(known) >= 0.75 * len(large)


# ---------------------------------------------------------------- 4. the section is reborn from its text

def _sections(gray, taken):
    """What a line can not leave, wherever it starts: (labels of the closed sections, their sizes)"""
    from . import rooms
    ink = rooms._bridged(rooms._drawn(gray))
    ink[taken > 0] = True
    n, lab, st, _ = cv2.connectedComponentsWithStats((~ink).astype(np.uint8), connectivity=4)
    return lab, st


def _holds(m, x, y, ink, x0, y0):
    """Share of the letters (cut out at x0, y0) that lie in m (cut out at x, y)"""
    a, b = max(x, x0), max(y, y0)
    c, d = min(x + m.shape[1], x0 + ink.shape[1]), min(y + m.shape[0], y0 + ink.shape[0])
    if c <= a or d <= b:
        return 0.0
    return float((m[b - y:d - y, a - x:c - x] & ink[b - y0:d - y0, a - x0:c - x0]).sum()) / max(1, int(ink.sum()))


def _reborn(gray, ink, box, sections, most):
    """Start between the letters and go on till something is met: the closed section round a text. All
    that stands in it without touching its border is text, small strokes too. -> (mask, x, y) or None"""
    lab, st = sections
    x1, y1, x2, y2 = box
    free = lab[y1:y2, x1:x2][~cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)]
    free = free[free > 0]
    if not len(free):
        return None
    k = int(np.bincount(free).argmax())
    x, y, w, h, area = (int(v) for v in st[k])
    if (free == k).mean() < 0.6 or not area <= most or w >= 0.97 * gray.shape[1] or h >= 0.97 * gray.shape[0]:
        return None
    m = np.pad((lab[y:y + h, x:x + w] == k).astype(np.uint8), 1)
    edge = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    cv2.drawContours(m, [edge], -1, 1, -1)
    m = m[1:-1, 1:-1] > 0
    # the letters fill a good part of a bubble; in a panel they are lost
    if (x2 - x1) * (y2 - y1) < 0.12 * m.sum():
        return None
    return m, x, y


MARKS = "！？!?♡♥…・ー〜～。、っッ"                  # characters too, only drawn more freely
_SHAPES = None


def _shape(m):
    """One thing at one size, 24 x 24, its sides kept (a bar stays a bar)"""
    h, w = m.shape
    f = 24.0 / max(h, w)
    z = cv2.resize(m.astype(np.uint8) * 255, (max(2, int(round(w * f))), max(2, int(round(h * f)))), interpolation=cv2.INTER_AREA)
    out = np.zeros((24, 24), np.float32)
    y, x = (24 - z.shape[0]) // 2, (24 - z.shape[1]) // 2
    out[y:y + z.shape[0], x:x + z.shape[1]] = z / 255.0
    return cv2.GaussianBlur(out, (0, 0), 1.0)


def _shapes():
    """The marks as our own fonts draw them, upright and as in a column, whole and in their pieces"""
    global _SHAPES
    if _SHAPES is None:
        import os
        import glob
        from PIL import Image, ImageDraw, ImageFont
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "fonts")
        out = []
        for name in sorted(n for n in glob.glob(os.path.join(here, "Noto*CJK*")) if n.lower().endswith((".ttc", ".ttf", ".otf"))):
            font = ImageFont.truetype(name, 80)
            for c in MARKS:
                im = Image.new("L", (130, 130), 0)
                ImageDraw.Draw(im).text((20, 0), c, font=font, fill=255)
                z = np.asarray(im) > 127
                if not z.any():
                    continue
                for turned in (z, np.rot90(z, -1)) if c in "…ー〜～" else (z,):
                    n, lab, st, _ = cv2.connectedComponentsWithStats(turned.astype(np.uint8), connectivity=8)
                    for k in range(1, n):
                        x, y, w, h, area = st[k]
                        if area > 20:
                            out.append(_shape(lab[y:y + h, x:x + w] == k))
                            if c in "♡":             # hollow in the font, often filled or thick by hand
                                q = (lab[y:y + h, x:x + w] == k).astype(np.uint8)
                                edge, _ = cv2.findContours(q, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                                cv2.drawContours(q, edge, -1, 1, -1)
                                out.append(_shape(q))
        _SHAPES = np.stack(out).reshape(len(out), -1) if out else np.zeros((0, 576), np.float32)
        _SHAPES = _SHAPES / np.maximum(np.linalg.norm(_SHAPES, axis=1, keepdims=True), 1e-6)
    return _SHAPES


def _mark(m):
    """How much a thing looks like one of the marks, 0 to 1"""
    known = _shapes()
    if not len(known):
        return 0.0
    v = _shape(m).ravel()
    best = float((known @ (v / max(1e-6, np.linalg.norm(v)))).max())
    q = m.astype(np.uint8)                          # the same with its inside filled: an outlined heart
    edge, _ = cv2.findContours(np.pad(q, 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    full = np.pad(q, 1)
    cv2.drawContours(full, edge, -1, 1, -1)
    if full.sum() > 1.15 * q.sum():
        v = _shape(full[1:-1, 1:-1]).ravel()
        best = max(best, float((known @ (v / max(1e-6, np.linalg.norm(v)))).max()))
    return best


def redrawn(gray, turns=16, tone=24, soft_step=10, workers=8):
    """The page as the lines saw it: along each line one tone from stop to stop, the middle of all
    directions. see.py does it line by line (40 s a page); here all lines of a direction at once"""
    from concurrent.futures import ThreadPoolExecutor
    h, w = gray.shape
    side = int(np.ceil(np.hypot(h, w))) + 4
    at = np.arange(side + 1, dtype=np.int32)
    base = (np.arange(side, dtype=np.int32) * (side + 1))[:, None]
    def one(k):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 180.0 * k / turns, 1.0)
        m[:, 2] += side / 2 - w / 2, side / 2 - h / 2
        on = cv2.warpAffine(gray, m, (side, side), flags=cv2.INTER_LINEAR, borderValue=255)
        soft = np.round(cv2.GaussianBlur(on.astype(np.float32), (0, 0), 3) / soft_step).astype(np.uint8)
        stop = np.ones((side, side + 1), bool)
        stop[:, 1:-1] = (cv2.absdiff(on[:, 1:], on[:, :-1]) > tone) | (soft[:, 1:] != soft[:, :-1])
        first = np.maximum.accumulate(np.where(stop[:, :-1], at[:-1], 0), axis=1)
        last = np.minimum.accumulate(np.where(stop[:, 1:], at[1:], side)[:, ::-1], axis=1)[:, ::-1]
        total = np.zeros((side, side + 1), np.int32)
        np.cumsum(on, axis=1, dtype=np.int32, out=total[:, 1:])
        mean = np.take(total, last + base)
        mean -= np.take(total, first + base)
        mean = mean.astype(np.float32) / np.maximum(1, last - first).astype(np.float32)
        return cv2.warpAffine(mean, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    out = np.zeros((h, w), np.float32)
    with ThreadPoolExecutor(workers) as z:           # no direction needs another
        for part in z.map(one, range(turns)):
            out += part
    return (out / turns).clip(0, 255).astype(np.uint8)


def _joined(lines, owner):
    """Outside the bubbles a line is found in pieces when the eyes see its end less: "......" and "!!" stand behind
    it, or a letter in the middle is missing in one way of looking. What goes on in the same band belongs to it"""
    out = [q for q in lines if q.aid or q.where != "free" or q.get("corners")]
    rest = sorted((q for q in lines if not any(q is o for o in out)), key=lambda q: -q.em * (q.box[3] - q.box[1] + q.box[2] - q.box[0]))
    done = []
    for a in rest:
        if a.get("gone"):
            continue
        grew = True
        while grew:
            grew = False
            for b in rest:
                if b is a or b.get("gone") or any(b is d for d in done):
                    continue
                long = max(b.box[2] - b.box[0], b.box[3] - b.box[1])
                if b.upright != a.upright and long > 1.5 * b.em:
                    continue
                i, j = (0, 1) if a.upright else (1, 0)
                give = 0.25 * a.em
                if b.box[i] < a.box[i] - give or b.box[i + 2] > a.box[i + 2] + give:
                    continue
                gap = max(b.box[j] - a.box[j + 2], a.box[j] - b.box[j + 2])
                small = b.box[i + 2] - b.box[i] < 0.62 * a.em and b.em < 0.62 * a.em
                if not (gap < 1.1 * a.em if small else gap < 0.6 * a.em and 0.6 * a.em < b.em < 1.5 * a.em):
                    continue
                x1, y1, x2, y2 = b.box
                part = owner[y1:y2, x1:x2]
                if small:                            # a small column under a large sound is a text of its own
                    n, lab, st, _ = cv2.connectedComponentsWithStats((part == b.group).astype(np.uint8), connectivity=8)
                    marks = [_mark(lab[v:v + q, u:u + p] == k) > 0.86 for k, (u, v, p, q, area) in enumerate(st) if k and area >= SPECK]
                    if not marks or sum(marks) < 0.75 * len(marks):
                        continue
                part[part == b.group] = a.group
                a["box"] = (min(a.box[0], x1), min(a.box[1], y1), max(a.box[2], x2), max(a.box[3], y2))
                a["score"], b["gone"], grew = max(a["score"], b["score"]), True, True
        done.append(a)
    return out + done


def _once(lines):
    """No place twice: of two lines on the same spot the better one stays, whole columns before pieces"""
    rank = {"bubble": 2, "reborn": 1}
    out = []
    for q in sorted(lines, key=lambda q: (-rank.get(q.where, 0), q["score"] <= GOOD, -(q.box[2] - q.box[0]) * (q.box[3] - q.box[1]) if q["score"] > GOOD else 0, -q["score"])):
        a, b, c, d = q.box
        mine = max(1, (c - a) * (d - b))
        if q.get("corners"):                         # stands aslant: its box holds much that is not its own
            out.append(q)
            continue
        for o in out:
            x1, y1, x2, y2 = o.box
            both = max(0, min(c, x2) - max(a, x1)) * max(0, min(d, y2) - max(b, y1))
            if both > 0.6 * mine and not o.get("corners") and not (q.aid and not o.aid and o.where == q.where):
                break
        else:
            out.append(q)
    return out


# ---------------------------------------------------------------- 3. outside the bubbles: the eyes say where, the lines what

HOT, CLEAR = 0.0, 1.5                              # eye.Page.letters: from here on perhaps writing; a spot without this much is none
LARGEST = 0.25                                     # of the page's height: no letter is larger


class _Look:
    """The page in one way of looking (_pages): all its things, and how much of each lies where the eyes see writing"""
    colour = cut = False

    def __init__(self, page, light, hot):
        self.light, self.high = light, page.shape[0]
        ink = (page < 130).astype(np.uint8)
        n, self.lab, self.st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        self.share = np.bincount(self.lab[hot], minlength=n) / np.maximum(1, self.st[:, 4])
        self.share[0] = 0
        self.fits = np.maximum(self.st[:, 2], self.st[:, 3]) <= LARGEST * self.high
        from . import piles
        # long straight thin lines: letters may hang on them. Black ones only: turned about it cuts the paper to pieces
        self.ruled = piles._frame(page) if not light else np.zeros(page.shape, bool)
        on = np.bincount(self.lab[self.ruled], minlength=n) / np.maximum(1, self.st[:, 4])
        self.pattern = _repeats(self.st)
        self.framed = (on > 0.2) & (np.maximum(self.st[:, 2], self.st[:, 3]) > 0.08 * self.high)      # longer than a stroke of a drawn sound


def _repeats(st, twins=6):
    """A pattern repeats, letters do not: dots, the holes of a net or the gaps of hatching have things of the same size and
    fullness all round them. Sorted in with the letters on it they broke its columns (2026-12-27) -> True for each such thing"""
    out = np.zeros(len(st), bool)
    w, h, area = st[:, 2].astype(np.float32), st[:, 3].astype(np.float32), st[:, 4].astype(np.float32)
    some = np.flatnonzero((area >= SPECK) & (np.maximum(w, h) < 60))
    some = some[some > 0]
    if len(some) < 3 * twins:
        return out
    x, y = st[some, 0] + w[some] / 2, st[some, 1] + h[some] / 2
    look = np.c_[w[some], h[some], area[some]]
    cell = 48                                        # looked up by neighbourhood, not everyone with everyone
    where = {}
    for i, (a, b) in enumerate(zip((x // cell).astype(int), (y // cell).astype(int))):
        where.setdefault((a, b), []).append(i)
    for (a, b), own in where.items():
        near = np.array([i for u in (-1, 0, 1) for v in (-1, 0, 1) for i in where.get((a + u, b + v), ())])
        if len(near) < twins:
            continue
        own = np.array(own)
        p, q = look[own][:, None], look[near][None]
        alike = (np.abs(p[..., 0] - q[..., 0]) <= 1 + 0.08 * p[..., 0]) & (np.abs(p[..., 1] - q[..., 1]) <= 1 + 0.08 * p[..., 1]) & (np.abs(p[..., 2] - q[..., 2]) <= 3 + 0.15 * p[..., 2])
        dx, dy = x[near][None] - x[own][:, None], y[near][None] - y[own][:, None]
        reach = np.maximum(24, 4 * np.maximum(p[..., 0], p[..., 1]))
        alike &= (np.abs(dx) < reach) & (np.abs(dy) < reach) & (np.abs(dx) + np.abs(dy) > 0)
        side = np.maximum(p[..., 0], p[..., 1]) * 0.6                           # on more than one line: …… has twins too, all in its column
        out[some[own]] = (alike.sum(1) >= twins) & ((alike & (np.abs(dx) > side)).sum(1) >= 2) & ((alike & (np.abs(dy) > side)).sum(1) >= 2)
    return out


def _things_at(look, spot, box):
    """What this way of looking finds in one spot -> (labels cut out, {label: (box, how much of it the eyes see as writing)}).
    A thing that runs on into the drawing is cut off at the spot's border"""
    x1, y1, x2, y2 = box
    lab = look.lab[y1:y2, x1:x2]
    here = np.bincount(lab[spot], minlength=1)
    out, parts = np.zeros(lab.shape, np.int32), {}
    for i in np.flatnonzero(here):
        x, y, w, h, area = (int(v) for v in look.st[i])
        if not i or area < SPECK or look.pattern[i]:
            continue
        if look.fits[i] and not look.framed[i] and look.share[i] >= 0.3 and x >= x1 and y >= y1 and x + w <= x2 and y + h <= y2:
            if max(w, h) > 60 and area < 0.35 * w * h + 12 * max(w, h) and _line(look.lab[y:y + h, x:x + w] == i):
                continue
            k = len(parts) + 1
            out[lab == i] = k
            parts[k] = ((x - x1, y - y1, x - x1 + w, y - y1 + h), float(look.share[i]))
            continue
        if look.share[i] >= 0.65 and not look.framed[i]:                    # all of it writing, and larger than any letter
            continue
        rest = ((lab == i) & spot).astype(np.uint8)
        if look.framed[i]:                           # letters on a frame; not the straight edge of something black
            rest[look.ruled[y1:y2, x1:x2]] = 0
        whole = (lab == i).astype(np.uint8)
        line = cv2.dilate(whole & look.ruled[y1:y2, x1:x2].astype(np.uint8), np.ones((3, 3), np.uint8)) & rest if look.framed[i] else None
        gone = cv2.dilate(whole & (1 - spot.astype(np.uint8)), np.ones((3, 3), np.uint8)) & rest      # where it was cut
        n, own, st, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
        for j in range(1, n):
            x, y, w, h, area = (int(v) for v in st[j])
            if area < 3 * SPECK or max(w, h) > LARGEST * look.high:
                continue
            m = np.pad((own[y:y + h, x:x + w] == j).astype(np.uint8), 1)
            rim = m & (1 - cv2.erode(m, np.ones((3, 3), np.uint8)))
            # paper and hair end at the border of the spot because we end there; a letter ends by itself
            if (gone[y:y + h, x:x + w] & m[1:-1, 1:-1]).sum() > 0.12 * rim.sum():
                continue
            # a letter touches the line it hangs on; a slice of something black lies along it (b 040)
            if line is not None and (line[y:y + h, x:x + w] & m[1:-1, 1:-1]).sum() > 0.3 * rim.sum():
                continue
            if max(w, h) > 60 and _line(m):
                continue
            k = len(parts) + 1
            out[y:y + h, x:x + w][m[1:-1, 1:-1] > 0] = k
            parts[k] = ((x, y, x + w, y + h), 0.5)
    return out, parts


def _of_one_hand(lab, parts, gentle=False, light=False):
    """Letters beside each other are about as thick and as large; a blot or a line of the drawing is not.
    gentle: only the ground goes (again())"""
    if not parts:
        return parts
    far = cv2.distanceTransform(np.pad(lab > 0, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    thick = np.zeros(int(lab.max()) + 1, np.float32)
    np.maximum.at(thick, lab.ravel(), far.ravel())
    # a letter is made of strokes. A large full thing is the ground round letters, seen the wrong way about
    parts = {k: v for k, v in parts.items() if max(v[0][2] - v[0][0], v[0][3] - v[0][1]) < 40 or thick[k] <= 0.17 * max(v[0][2] - v[0][0], v[0][3] - v[0][1])}
    if len(parts) < 3 or gentle:
        return parts
    ids = list(parts)
    b = np.array([parts[k][0] for k in ids], float)
    size = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    own, seen = np.array([thick[k] for k in ids]), np.array([parts[k][1] for k in ids])
    keep = {}
    # small print falls into crumbs, and beside crumbs a letter is large (a 28): what is usual in the whole spot counts too
    usual = float(np.percentile(size[seen >= 0.65], 75)) if (seen >= 0.65).any() else 0.0
    # and by their ink, not by their number: beside the dots of a pattern a large 開 was too large, and half of it stayed (d 082)
    much = np.bincount(lab.ravel(), minlength=max(ids) + 1)[ids].astype(float) * (seen >= 0.65)
    main_size = main_thick = 0.0
    if much.sum():
        order = np.argsort(size)
        m = order[np.searchsorted(np.cumsum(much[order]), 0.5 * much.sum())]
        main_size, main_thick = float(size[m]), float(own[m])
    for i, k in enumerate(ids):
        gap = np.maximum(np.maximum(b[:, 0], b[i, 0]) - np.minimum(b[:, 2], b[i, 2]), np.maximum(b[:, 1], b[i, 1]) - np.minimum(b[:, 3], b[i, 3]))
        near = (gap < 1.5 * np.maximum(size, size[i])) & (seen >= 0.65)
        near[i] = False
        if near.sum() >= 2:
            near &= size >= 0.5 * np.percentile(size[near], 80)
            t, s = float(np.median(own[near])), max(float(np.median(size[near])), usual)
            if not light and near.sum() >= 5 and s < 0.3 * main_size and size[i] < 1.6 * main_size and own[i] < 1.6 * main_thick:
                keep[k] = parts[k]                   # only the dots of a pattern round it, and it is like most of the ink here
                continue
            if own[i] > 2.2 * t + 1 or size[i] > 2.6 * s or seen[i] < 0.65 and own[i] < 0.45 * t:
                continue
            thin = min(b[i, 2] - b[i, 0], b[i, 3] - b[i, 1])
            if size[i] > 1.5 * s and thin < 0.4 * size[i] and (lab == k).sum() > 0.8 * thin * size[i]:
                continue                             # a straight bar longer than a letter: a frame
        keep[k] = parts[k]
    return keep


def _stroke(q):
    """Nothing but one long stroke (ーっ at the end of a cry is more): half the outline of a bubble was a column of its own, was joined to the text beside
    it, and went with it when that was erased (2026-12-28, d 044)"""
    a, b = sorted((q.box[2] - q.box[0], q.box[3] - q.box[1]))
    return q.em > 3.5 * a and q.em >= 0.95 * b


def _line(m):
    """A stroke of a pen along a ruler: a panel's frame, no letter"""
    ys, xs = np.nonzero(m)
    w, h = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))[1]
    return max(w, h) > 12 * (min(w, h) + 1)


def _same_ground(gray, lab, parts):
    """Letters of one text stand on the same ground, often a white edge drawn round each of them. Where nearly all
    do, a thing that borders on something else is a scrap of the drawing between them (b 040: smoke)"""
    if len(parts) < 6:
        return parts
    ink = cv2.dilate((lab > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    rings = {}
    for k, ((a, b, c, d), _s) in parts.items():
        at = np.s_[max(0, b - 5):d + 5, max(0, a - 5):c + 5]
        m = (lab[at] == k).astype(np.uint8)
        ring = (cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0) & ~ink[at]
        rings[k] = gray[at][ring].astype(np.int16)
    large = sorted(parts, key=lambda k: -(parts[k][0][2] - parts[k][0][0]) * (parts[k][0][3] - parts[k][0][1]))[:max(4, len(parts) // 2)]
    tone = float(np.median([np.median(rings[k]) for k in large if len(rings[k])] or [255]))
    off = {k: float((np.abs(v - tone) > 22).mean()) if len(v) else 0.0 for k, v in rings.items()}
    if np.percentile([off[k] for k in large], 60) > 0.04:
        return parts                                 # the ground changes from letter to letter: nothing to tell by
    return {k: v for k, v in parts.items() if off[k] <= 0.35}


def _between(new, before, ink, x0, y0):
    """A blot between two columns that reaches into both of them is none of their letters; nor is the ground
    round letters that are sorted already"""
    out = []
    for q in new:
        a, b, c, d = q.box
        if any(max(0, min(c, o.box[2]) - max(a, o.box[0])) * max(0, min(d, o.box[3]) - max(b, o.box[1])) > 0.5 * (o.box[2] - o.box[0]) * (o.box[3] - o.box[1])
               and q.em > 1.5 * o.em for o in before):
            ink[b - y0:d - y0, a - x0:c - x0] = False
            continue
        beside = [o for o in [*before, *new] if o is not q and not o.aid and not q.aid and o.upright and q.upright and not q.get("corners") and not o.get("corners")
                  and o.box[3] - o.box[1] > 2 * (d - b) and min(d, o.box[3]) - max(b, o.box[1]) > 0.8 * (d - b)]
        if any(o.box[0] < a < o.box[2] < c for o in beside) and any(a < o.box[0] < c < o.box[2] for o in beside):
            z = ink[b - y0:d - y0, a - x0:c - x0]
            n, lab, st, _ = cv2.connectedComponentsWithStats(z.astype(np.uint8), connectivity=8)
            k = 1 + int(st[1:, 4].argmax())          # the blot; the letters' own edges in its box stay
            z[lab == k] = False
            continue
        out.append(q)
    return out


def _warm(sees, lab, parts):
    """What the eyes hardly see as writing beside pieces they plainly see: a face under a sound, not the sound"""
    if len(parts) < 2:
        return parts
    n = np.bincount(lab.ravel())
    warm = np.bincount(lab.ravel(), weights=sees.ravel()) / np.maximum(1, n)
    most = max(warm[k] for k in parts)
    if most < 2:                                     # pale all over (a stamp): nothing to compare with
        return parts
    good = {k: v for k, v in parts.items() if warm[k] >= min(1.2, 0.35 * most)}
    if len(good) == len(parts):
        return good
    far = cv2.distanceTransform(np.pad(lab > 0, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    thick = np.zeros(int(lab.max()) + 1, np.float32)
    np.maximum.at(thick, lab.ravel(), far.ravel())
    b = np.array([v[0] for v in good.values()], float)
    size, t = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]), np.array([thick[k] for k in good])
    for k, v in parts.items():                       # a stroke of a letter at the border of what they see
        if k in good or warm[k] < 0.5 or v[1] < 0.65:
            continue
        x1, y1, x2, y2 = v[0]
        own = max(x2 - x1, y2 - y1)
        gap = np.maximum(np.maximum(b[:, 0], x1) - np.minimum(b[:, 2], x2), np.maximum(b[:, 1], y1) - np.minimum(b[:, 3], y2))
        if ((gap < 0.5 * size) & (own > 0.4 * size) & (own < 1.2 * size) & (thick[k] < 1.5 * t) & (thick[k] > 0.67 * t)).any():
            good[k] = v
    return good


def _without_drawing(ink, parts, sees):
    """In a bubble all is text, but some let the drawing show through (d 008). What the eyes hardly see as writing
    goes, unless it stands in a line of the text and is as large as its letters: digits look less like writing to them"""
    if len(parts) < 2:
        return ink, parts
    warm = [float(sees[b:d, a:c][ink[b:d, a:c]].mean()) for a, b, c, d in parts]
    cold = [q for q, v in zip(parts, warm) if v < 0.25 * max(warm)]
    if max(warm) < 3 or not cold:
        return ink, parts
    good = [q for q in parts if q not in cold]
    z = np.zeros_like(ink)
    for a, b, c, d in good:
        z[b:d, a:c] = ink[b:d, a:c]
    for q in lines_of(z, good, 0, 0, "bubble", True):
        i, j = (0, 1) if q.upright else (1, 0)
        for t in list(cold):
            size = max(t[2] - t[0], t[3] - t[1])
            if not q.aid and 0.5 * q.em < size < 1.5 * q.em and q.box[i] - 0.2 * q.em <= t[i] and t[i + 2] <= q.box[i + 2] + 0.2 * q.em:
                cold.remove(t)
    if not cold:
        return ink, parts
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    cold = {tuple(int(v) for v in q) for q in cold}
    out = [k for k in range(1, n) if (int(st[k][0]), int(st[k][1]), int(st[k][0] + st[k][2]), int(st[k][1] + st[k][3])) in cold]
    return ink & ~np.isin(lab, out), [q for q in parts if tuple(int(v) for v in q) not in cold]


def _no_ground(sees, lab, parts):
    """The patch of paper or skin round a text looks like one large white letter, with the real letters as holes in it.
    The eyes see far more in those holes than in the patch (c 19)"""
    out = {}
    for k, v in parts.items():
        a, b, c, d = v[0]
        size = max(c - a, d - b)
        if size >= 60:
            m = np.pad((lab[b:d, a:c] == k).astype(np.uint8), 1)
            full = np.zeros_like(m)
            cv2.drawContours(full, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
            see, m = sees[b:d, a:c], m[1:-1, 1:-1] > 0
            n, _lab, st, _ = cv2.connectedComponentsWithStats(((full[1:-1, 1:-1] > 0) & ~m).astype(np.uint8), connectivity=8)
            held = [i for i in range(1, n) if st[i][4] >= 3 * SPECK and 8 <= max(st[i][2], st[i][3]) <= 0.4 * size]
            if len(held) >= 2 and float(see[np.isin(_lab, held)].mean()) > 1.35 * max(0.5, float(see[m].mean())):
                continue
        out[k] = v
    return out


def _inside_the_rim(best, tried, x0, y0):
    """The rims of outlined letters hang together to one large thing, and that covers more than the letters in it: three
    columns were one letter of 209 points (2026-12-27). Where another way of looking shows letters of one size in the
    holes of such a thing, those are the lines. The rim goes with them when they are erased"""
    n, lab, st, _ = cv2.connectedComponentsWithStats(best[1].astype(np.uint8), connectivity=8)
    lines, ink, covers = best[2], best[1], best[4]
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in st[k])
        if max(w, h) < 45 or not any(q.em > 0.7 * max(w, h) or q.em > 45 for q in lines if _cover(q.box, (x + x0, y + y0, x + w + x0, y + h + y0)) > 0.5):
            continue
        m = np.pad((lab[y:y + h, x:x + w] == k).astype(np.uint8), 1)
        full = np.zeros_like(m)
        cv2.drawContours(full, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
        hole = (full[1:-1, 1:-1] > 0) & (m[1:-1, 1:-1] == 0)
        held = None
        for t in tried:
            if t is best:
                continue
            z = t[1][y:y + h, x:x + w]
            c, own, s, _ = cv2.connectedComponentsWithStats(z.astype(np.uint8), connectivity=8)
            into = np.bincount(own[hole], minlength=c) / np.maximum(1, s[:, 4])
            good = [i for i in range(1, c) if into[i] > 0.85 and s[i][4] >= 2 * SPECK]
            side = np.array([max(s[i][2], s[i][3]) for i in good], float)
            if len(good) < 3 or np.percentile(side, 75) < 8 or max(w, h) < 1.8 * np.percentile(side, 75):
                continue
            z = np.isin(own, good)
            seen = float(z.sum())
            if held is None or seen > held[0]:
                held = (seen, z, [(int(s[i][0]), int(s[i][1]), int(s[i][0] + s[i][2]), int(s[i][1] + s[i][3])) for i in good], t)
        if held is None or held[0] < 0.12 * hole.sum():
            continue
        new = lines_of(held[1], held[2], x + x0, y + y0, "free", True)
        if not any(not q.aid for q in new):
            continue
        lines = [q for q in lines if _cover(q.box, (x + x0, y + y0, x + w + x0, y + h + y0)) < 0.6] + new
        ink = ink.copy()
        ink[y:y + h, x:x + w] |= held[1]
        covers = covers.copy()
        covers[y:y + h, x:x + w] |= full[1:-1, 1:-1]
    return best if lines is best[2] else (best[0], ink, lines, best[3], covers, best[5])


def _place_by_place(best, tried, warm, see, x0, y0):
    """A large spot may hold two texts, black on paper and white in the dark. One way of looking won for all of it, and
    the other text was lost with it (2026-12-27). Where another way sees more, and nothing of the winner's worth
    keeping stands, that place is given to it"""
    lines, ink, covers = best[2], best[1], best[4]
    for t in sorted((t for t in tried if t is not best), key=lambda t: -t[0]):
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(t[4], np.ones((5, 5), np.uint8)), connectivity=8)
        for k in range(1, n):
            x, y, w, h = (int(v) for v in st[k][:4])
            at, here = np.s_[y:y + h, x:x + w], lab[y:y + h, x:x + w] == k
            box = (x + x0, y + y0, x + w + x0, y + h + y0)
            mine = [q for q in t[2] if _cover(q.box, box) > 0.9 and here[min(h - 1, max(0, (q.box[1] + q.box[3]) // 2 - y - y0)), min(w - 1, max(0, (q.box[0] + q.box[2]) // 2 - x - x0))]]
            main = [q for q in mine if not q.aid]
            theirs = [q for q in lines if _cover(q.box, box) > 0.5]
            if not main or all(q.aid for q in theirs) or any(not q.aid and _cover(q.box, box) <= 0.5 and _cover(box, q.box) > 0.1 for q in lines):
                continue
            w_, a = warm[at] * here, float((warm[at] * here).sum())
            if a < 1:
                continue

            def worth(which, points):
                which = [q for q in which if not q.aid]
                if not which:
                    return -99.0, 0.0
                z = np.zeros((h, w), bool)
                for q in which:
                    z[max(0, q.box[1] - y - y0):max(0, q.box[3] - y - y0), max(0, q.box[0] - x - x0):max(0, q.box[2] - x - x0)] = True
                size = np.array([(q.box[2] - q.box[0]) * (q.box[3] - q.box[1]) for q in which], float)
                p = points[at] & here & z
                share = float(w_[z].sum() / a)
                return float(np.clip([q["score"] for q in which], -8, 8) @ size / size.sum()) + 10 * share + 5 * float(see[at][p].mean() if p.any() else -9), share
            (u, us), (v, vs) = worth(main, t[1]), worth(theirs, ink)
            if u <= v or us < 1.2 * vs:                  # better, and it explains more of what is seen there
                continue
            # what plainly is writing goes only for something that stands there too and is as good (a line of eleven letters was lost)
            if any(not q.aid and q["score"] > GOOD and not any(_cover(q.box, o.box) > 0.6 and o["score"] >= q["score"] for o in main) for q in theirs):
                continue
            lines = [q for q in lines if not any(q is o for o in theirs)] + mine
            ink, covers = ink.copy(), covers.copy()
            ink[at] = np.where(here, t[1][at], ink[at])
            covers[at] = np.where(here, t[4][at], covers[at])
    return best if lines is best[2] else (best[0], ink, lines, best[3], covers, best[5])


def _cover(a, b):
    """How much of box a lies in box b"""
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def _with_hearts(rgb, cut):
    """です♥: the cutter knows letters only. A black heart beside letters belongs to their text; without it the column was
    too short for the one beside it and came as a text of its own (2026-12-29)"""
    from mt_hearts import is_heart, of_a_letter
    out = cut.copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats((cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2GRAY) < 110).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < 60 or not 10 <= max(w, h) <= 80:
            continue
        g = max(w, h)
        near = cut[max(0, y - g):y + h + g, max(0, x - g):x + w + g]
        if near.sum() < 0.4 * area:                  # thin handwriting beside a full heart
            continue
        heart = lab[y:y + h, x:x + w] == i
        if cut[y:y + h, x:x + w][heart].mean() < 0.5 and is_heart(heart) and not of_a_letter(i, st):
            out[y:y + h, x:x + w] |= heart
    return out


def _to_letters(q, cut, mask, owner, eyes):
    """A line's box drawn in to its letters: beams or hair that hung on 古い約束が眠っている made it twice as long. Then
    its letters seemed large, the column beside it did not fit to it, and one speech came as two (2026-12-29)"""
    if q.where != "free" or q.aid or q.get("corners"):
        return
    a, b, c, d = q.box
    own = cut[b:d, a:c].astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(own, np.ones((3, 3), np.uint8)), connectivity=8)
    if n < 2:
        return
    ink = np.bincount(lab[own > 0], minlength=n)
    keep = [k for k in range(1, n) if ink[k] >= max(6, 0.02 * ink.sum())]      # not a speck far off
    if not keep:
        return
    x1, y1 = min(st[k][0] for k in keep), min(st[k][1] for k in keep)
    x2, y2 = max(st[k][0] + st[k][2] for k in keep), max(st[k][1] + st[k][3] for k in keep)
    old, new = (c - a) * (d - b), (x2 - x1) * (y2 - y1)
    if new > 0.8 * old or max(x2 - x1, y2 - y1) < 1.5 * min(x2 - x1, y2 - y1):
        return
    if min(x2 - x1, y2 - y1) < 8:
        return
    out = mask[b:d, a:c] & (owner[b:d, a:c] == q.group)
    out[y1:y2, x1:x2] = False
    # The cutter does not know every letter, those of a title least. What goes must look like drawing to the eyes too: beams,
    # nets and hair 0.3 to 3.6, the letters beside them 3.1 to 6; what was wrongly cut off 開拓ライフ or トカゲを 4.7 to 6.5
    if out.any() and float(eyes[b:d, a:c][out].mean()) > min(4.0, float(eyes[b:d, a:c][own > 0].mean()) - 1.0):
        return
    if min(x2 - x1, y2 - y1) < 0.8 * min(c - a, d - b):
        q["em"] = q["size"] = float(min(x2 - x1, y2 - y1))
    q["box"] = int(a + x1), int(b + y1), int(a + x2), int(b + y2)
    mask[b:d, a:c] &= ~out                           # what hung on it is drawing: it is not erased either


def _on_top(q, clean, ink, letters, x, y):
    """Is this line only what was left of the drawing round a text that is cut out already?"""
    a, b, c, d = q.box
    at = np.s_[max(0, b - y):d - y, max(0, a - x):c - x]
    own = ink[at]
    return clean[at].size > 0 and clean[at].mean() > 0.25 and (own & letters[at]).sum() < 0.2 * max(1, own.sum())


def _outside(gray, looks, sees, taken, judged, cut=None):
    """Spot by spot where the eyes see writing: every way of looking, the best one counts.
    -> [(x, y, ink cut out, its lines, white on black?)]"""
    free = cv2.dilate(taken, np.ones((7, 7), np.uint8)) == 0
    h, w = taken.shape
    near = cv2.dilate(((sees > HOT) & free).astype(np.uint8), np.ones((9, 9), np.uint8))
    if len(looks) > 5:                               # a stamp in colour hangs together, though the eyes see only a part of it
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((looks[5][0] < 130).astype(np.uint8), np.ones((5, 21), np.uint8)), connectivity=8)
        touched = np.unique(lab[near > 0])
        near[np.isin(lab, [k for k in touched if k and max(st[k][2], st[k][3]) < LARGEST * h])] = 1
    near[~free] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
    peak = np.full(n, -99.0, np.float32)
    np.maximum.at(peak, lab.ravel(), sees.ravel())
    looks = [_Look(p, light, near > 0) for p, light in looks]
    for look in looks[5:]:
        look.colour = True                           # set apart by its colour already: no need to see all of it as writing
    if cut is not None:                              # the letters alone, point by point (cutter.py): nothing left to sort
        looks.append(_Look(np.where(cut, 0, 255).astype(np.uint8), False, near > 0))
        looks[-1].cut = True
        letters = cv2.dilate(cut.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    out = []
    for k in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[k])
        if peak[k] < CLEAR or area < 150:
            continue
        p = 40                                       # a letter may reach out of the spot
        x1, y1, x2, y2 = max(0, x - p), max(0, y - p), min(w, x + bw + p), min(h, y + bh + p)
        spot = lab[y1:y2, x1:x2] == k
        warm = np.maximum(0, sees[y1:y2, x1:x2]) * spot
        all_, left, sorted_ = float(warm.sum()), spot.copy(), []
        clean = np.zeros(spot.shape, bool)           # where a text is cut out already, whole and with nothing else on it
        for _again in range(4):                      # what is sorted goes off, the rest is looked at again
            tried = []
            for look in looks:
                own, parts = _things_at(look, left, (x1, y1, x2, y2))
                if look.cut:
                    pass
                elif not look.colour:
                    parts = _warm(sees[y1:y2, x1:x2], own, parts)
                if not look.cut:
                    parts = _same_ground(gray[y1:y2, x1:x2], own, _of_one_hand(own, _no_ground(sees[y1:y2, x1:x2], own, parts), light=look.light))
                if not parts:
                    continue
                ink = np.isin(own, list(parts))
                new = _between(lines_of(ink, [b for b, _s in parts.values()], x1, y1, "free", True), sorted_, ink, x1, y1)
                judged(new, ink, x1, y1)
                main = [q for q in new if not q.aid]
                if not main:
                    continue
                size = np.array([(q.box[2] - q.box[0]) * (q.box[3] - q.box[1]) for q in main], float)
                covers = np.zeros(spot.shape, np.uint8)
                for q in main:
                    if q.get("corners"):
                        cv2.fillPoly(covers, [np.int32(q["corners"]) - [x1, y1]], 1)
                    else:
                        covers[q.box[1] - y1:q.box[3] - y1, q.box[0] - x1:q.box[2] - x1] = 1
                cover = float(warm[(covers > 0) & left].sum() / max(1e-6, warm[left].sum()))
                # the letters themselves lie where the eyes see the most; the ground round them, less
                good = float(np.clip([q["score"] for q in main], -8, 8) @ size / size.sum()) + 10 * cover + 5 * float(sees[y1:y2, x1:x2][ink].mean() if ink.any() else -9)
                if cut is not None and (cut[y1:y2, x1:x2] & left).any():     # what it holds besides letters is drawing: a large dirty piece covers much
                    good -= 10 * float((ink & ~letters[y1:y2, x1:x2]).sum() / max(1, ink.sum()))
                tried.append((good, ink, new, look.light, covers, cover))
            # a gap inside a letter lies where they see the most of all, and explains next to nothing (b 106)
            most = max((t[5] for t in tried), default=0)
            best = max((t for t in tried if t[5] >= 0.2 * most), key=lambda t: t[0], default=None)
            if best is None:
                break
            best = _place_by_place(best, [t for t in tried if t[5] >= 0.2 * most], warm * left, sees[y1:y2, x1:x2], x1, y1)
            best = _inside_the_rim(best, tried, x1, y1)
            judged([q for q in best[2] if q.get("score") is None], best[1], x1, y1)
            if cut is not None:
                own = letters[y1:y2, x1:x2]
                over = [q for q in best[2] if _on_top(q, clean, best[1], own, x1, y1)]
                if over:                             # a pile of books behind 魔法研究が好きだ was read as 好きだ once more
                    for q in over:
                        a, b, c, d = q.box
                        best[1][max(0, b - y1):d - y1, max(0, a - x1):c - x1] = False
                    best = (*best[:2], [q for q in best[2] if not any(q is o for o in over)], *best[3:])
                if best[1].any() and (best[1] & own).sum() > 0.8 * best[1].sum():
                    clean |= best[4] > 0
            out.append((x1, y1, *best[1:4]))
            sorted_ += [q for q in best[2] if not q.aid]
            left &= cv2.dilate(best[4] | best[1].astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
            if left.sum() < 150 or warm[left].max(initial=0) < CLEAR or warm[left].sum() < 0.05 * all_:
                break
    return out


# ---------------------------------------------------------------- all of it

def _pages(gray):
    """The page as a thing is looked for on it: black letters; white ones on black; on grey, where only
    what is really white (or really black) may count, or letters and pattern hang together"""
    g = gray.astype(np.int16)
    white = np.clip(130 + (200 - g) * 4, 0, 255).astype(np.uint8)
    black = np.clip(130 + (g - 80) * 4, 0, 255).astype(np.uint8)
    # thin grey strokes on grey paper: darker than the paper right round them, whatever that is. By one limit for all they
    # fell to crumbs, and a whole clear sentence stayed Japanese (d 158)
    # (closed, not only widened: else a dark halo stood round white letters in the black)
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))).astype(np.int16)
    soft = np.minimum(gray, np.clip(130 + (g - paper + 55) * 4, 0, 255).astype(np.uint8))       # and all that is dark anyhow: thick strokes
    return ((gray, False), (white, True), (255 - gray, True), (black, False), (soft, False))


DRAWN = 0.03                                         # so much of a room may be drawing. 54 bubbles: at most 0.009 (2026-12-27)


def only_bubbles(found, gray, sees):
    """In a bubble stands nothing but writing. A panel with a text on white, a sheet of paper or an eye was taken for one too:
    then white letters in a black bubble inside it were not looked for, and half of the speed lines round a sound were erased.
    What the eyes do not see as writing is drawing -> found without the rooms that hold more than a little of it"""
    import mt_bubbles
    gone = []
    for i, q in enumerate((found or {}).get("bubbles", ())):
        m, x, y = np.asarray(q[0]) > 0, int(q[1]), int(q[2])
        g, see = gray[y:y + m.shape[0], x:x + m.shape[1]], sees[y:y + m.shape[0], x:x + m.shape[1]]
        if g.shape != m.shape or not m.any():
            continue
        deep = cv2.erode(np.pad(m, 1).astype(np.uint8), np.ones((7, 7), np.uint8))[1:-1, 1:-1] > 0
        ink = (g < 100 if np.median(g[m]) > 128 else g > 155) & deep
        cold = ink & (cv2.dilate((see > HOT).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
        if cold.sum() > DRAWN * m.sum() and not _drawn_out(cold):
            gone.append(i)
    return mt_bubbles.without(found, gone)


def _drawn_out(cold):
    """わーーッ, ピューー: in a long narrow bubble stands one long stroke or two, along it. The eyes see no writing in that"""
    h, w = cold.shape
    if max(h, w) < 2.2 * min(h, w):
        return False
    n, _lab, st, _ = cv2.connectedComponentsWithStats(cold.astype(np.uint8), connectivity=8)
    large = [q for q in st[1:] if q[4] > 0.1 * cold.sum()]
    long, thick = (lambda q: q[3], lambda q: q[2]) if h > w else (lambda q: q[2], lambda q: q[3])
    return 0 < len(large) <= 2 and all(long(q) > 4 * thick(q) for q in large)


def find(rgb, found=None, drawn=None, sees=None):
    import mt_bubbles
    from . import eye, ours

    gray = redrawn(ours._gray(rgb)) if drawn is None else drawn     # the user's method: only what the lines saw
    h, w = gray.shape
    found = mt_bubbles.detect(rgb) if found is None else found
    sees = eye.Page(rgb).letters(rgb.shape) if sees is None else sees() if callable(sees) else sees
    from . import cutter
    sheets, cut, eyes = cutter.page(rgb), None, sees
    if sheets is not None:
        cut = _with_hearts(rgb, sheets[0] > 0.5)
        sure = cv2.GaussianBlur(cut.astype(np.float32), (0, 0), 4) > 0.12
        sees = np.where(sure, np.maximum(sees, CLEAR + 1.5), sees).astype(np.float32)
    mask = np.zeros((h, w), bool)
    owner = np.zeros((h, w), np.int32)               # which group a point of a letter belongs to
    taken = np.zeros((h, w), np.uint8)              # what is sorted already
    lines, group = [], 0

    def judged(new, inside):
        best = -99.0
        for q in new:
            v = measures(gray, mask_ if inside is None else mask, q)
            q["score"] = -99.0 if v is None else float(score(v, bool(inside)))
            q["values"] = v
            best = max(best, q["score"])
        return best

    for q in (found or {}).get("bubbles", ()):
        group += 1
        m, x, y = np.asarray(q[0]) > 0, int(q[1]), int(q[2])
        ink, parts = _in_bubble(gray[y:y + m.shape[0], x:x + m.shape[1]], m)
        if ink is None:
            continue
        ink, parts = _without_drawing(ink, parts, sees[y:y + m.shape[0], x:x + m.shape[1]])
        mask[y:y + m.shape[0], x:x + m.shape[1]] |= ink
        owner[y:y + m.shape[0], x:x + m.shape[1]][ink] = group
        new = lines_of(ink, parts, x, y, "bubble", True, group)
        best = judged(new, True)
        if best > GOOD:                              # next to real text: bits of the outline at a waist or a corner
            main = max(q.size for q in new if q["score"] > GOOD)
            for q in [q for q in new if q["score"] < -2.0 and not q.aid and q.box[3] - q.box[1] < 1.2 * main and q.box[2] - q.box[0] < 1.2 * main]:
                a, b, c, d = q.box
                far = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1][max(0, b - y):d - y, max(0, a - x):c - x]
                piece = mask[b:d, a:c]
                if far.size and piece.shape == far.shape and piece.any() and float(far[piece].min()) < 6 and _mark(piece) < 0.86:
                    new.remove(q)
                    mask[b:d, a:c] = False
        lines += new
        taken[y:y + m.shape[0], x:x + m.shape[1]] |= m
    looks = list(_pages(gray))
    colour = rgb[..., :3].max(axis=2).astype(np.int16) - rgb[..., :3].min(axis=2)
    if 0.0003 < (colour > 60).mean() < 0.05:         # a page without colour with something coloured on it, pale to the eye: a stamp
        looks.append((np.where(colour > 45, np.clip(rgb[..., :3].min(axis=2).astype(np.int16) - 60, 0, 255), 255).astype(np.uint8), False))

    def weighed(new, ink, x, y):
        nonlocal mask_
        mask_ = np.zeros((h, w), bool)
        mask_[y:y + ink.shape[0], x:x + ink.shape[1]] = ink
        return judged(new, None)
    mask_, sections = None, None
    for x1, y1, ink, new, light in _outside(gray, looks, sees, taken, weighed, cut):
        if not ink.any() or not new:                 # all of it was given back in the end
            continue
        group += 1
        y2, x2 = y1 + ink.shape[0], x1 + ink.shape[1]
        if not light:                                # a bubble nobody found, reborn from the text in it
            sections = _sections(gray, taken) if sections is None else sections
            ys, xs = np.nonzero(ink)
            a, b, c, d = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            room = _reborn(gray, ink[b:d, a:c], (x1 + a, y1 + b, x1 + c, y1 + d), sections, 0.2 * h * w)
            if room is not None:
                m, x, y = room
                more, pieces = _in_bubble(gray[y:y + m.shape[0], x:x + m.shape[1]], m)
                there = sees[y:y + m.shape[0], x:x + m.shape[1]] > HOT
                # all that stands in a bubble is writing; a panel with a text in it holds people too
                if more is not None and _holds(more, x, y, ink, x1, y1) > 0.95 and (more & there).sum() > 0.8 * more.sum():
                    mask[y:y + m.shape[0], x:x + m.shape[1]] |= more
                    more, pieces = _without_drawing(more, pieces, sees[y:y + m.shape[0], x:x + m.shape[1]])
                    known = {q.upright for q in new if not q.aid and not q.get("corners") and max(q.box[2] - q.box[0], q.box[3] - q.box[1]) > 1.8 * q.em}
                    # columns or rows: seen better before the scraps of the outline came along (c 28)
                    again = lines_of(more, pieces, x, y, "reborn", True, group, way=known.pop() if len(known) == 1 else None)
                    if judged(again, True) > GOOD:
                        lines += again
                        owner[y:y + m.shape[0], x:x + m.shape[1]][more] = group
                        taken[y:y + m.shape[0], x:x + m.shape[1]] |= m
                        continue
                    mask[y:y + m.shape[0], x:x + m.shape[1]] &= ~more
        for q in new:
            q["group"] = group
        mask[y1:y2, x1:x2] |= ink
        owner[y1:y2, x1:x2][ink] = group
        lines += new
    # a stroke is no letter: a panel's line, one point wide
    lines = [q for q in lines if q.aid or q.where == "bubble" or min(q.box[2] - q.box[0], q.box[3] - q.box[1]) >= 5 or q.get("corners")]
    lines = [q for q in _joined(lines, owner) if q.aid or q.where == "bubble" or not _stroke(q)]      # joined first: ー and its っ
    usual = [q.em for q in lines if not q.aid and q["score"] > GOOD]
    if len(usual) >= 3:                              # small beside a cry, but as large as the page's speech: a speech, too
        for q in lines:
            if q.aid and q.em >= 0.8 * float(np.median(usual)):
                q["aid"] = False
    if cut is not None:
        for q in lines:
            _to_letters(q, cut, mask, owner, eyes)
    for q in lines:                                  # what the eyes make of each: the mean over its ink
        a, b, c, d = q.box
        ink = mask[b:d, a:c] & (owner[b:d, a:c] == q.group)
        q["seen"] = float(sees[b:d, a:c][ink].mean()) if ink.any() else -9.0
        q["cut"] = float(sheets[0][b:d, a:c][ink].mean()) if sheets is not None and ink.any() else 0.0      # and what the cutter does
    return dict(lines=_once(lines), mask=mask.astype(np.uint8) * 255, owner=owner, drawn=gray, sees=sees, cut=None if sheets is None else sheets[0], bubbles=(found or {}).get("bubbles", ()))


def again(got, kept):
    """The second round, once QIC has spoken: only where the eyes still see writing and nothing was kept. Letters on hair or
    where paper turns to black were taken apart in the first round by the rule that letters beside each other are alike;
    here they may differ. kept: the lines that stay -> more lines, their points in got["owner"]; QIC judges them as well.
    Found on pages of our own (2026-12-27): all but a few of the texts missing there were seen, and sorted out"""
    gray, sees, owner = got["drawn"], got["sees"], got["owner"]
    h, w = gray.shape
    free = np.ones((h, w), np.uint8)
    for q in got["bubbles"]:
        m, x, y = np.asarray(q[0]) > 0, int(q[1]), int(q[2])
        free[y:y + m.shape[0], x:x + m.shape[1]][m] = 0
    for q in kept:
        e = int(max(5, 0.45 * q.em))
        a, b, c, d = q.box
        free[max(0, b - e):d + e, max(0, a - e):c + e] = 0
    near = cv2.dilate(((sees > HOT) & (free > 0)).astype(np.uint8), np.ones((7, 7), np.uint8)) & free
    n, lab, st, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
    spots = []
    for k in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[k])
        at = np.s_[y:y + bh, x:x + bw]
        clear = (sees[at] > CLEAR) & (lab[at] == k)
        if min(bw, bh) < 10 or clear.sum() < 200:
            continue
        g = gray[at][clear]
        if min((g < 110).mean(), (g > 150).mean()) < 0.06:           # an empty strip beside a text, warm from its neighbour
            continue
        spots.append(k)
    if not spots:
        return []
    looks = [_Look(p, light, near > 0) for p, light in _pages(gray)]
    out, group = [], int(owner.max())
    for k in spots:
        x, y, bw, bh, _area = (int(v) for v in st[k])
        x1, y1, x2, y2 = max(0, x - 30), max(0, y - 30), min(w, x + bw + 30), min(h, y + bh + 30)
        spot, best = lab[y1:y2, x1:x2] == k, None
        see = sees[y1:y2, x1:x2]
        warm = np.maximum(0, see) * spot
        for look in looks:
            own, parts = _things_at(look, spot, (x1, y1, x2, y2))
            parts = _same_ground(gray[y1:y2, x1:x2], own, _of_one_hand(own, _no_ground(see, own, _warm(see, own, parts)), gentle=True))
            if not parts:
                continue
            ink = np.isin(own, list(parts))
            new = [q for q in lines_of(ink, [b for b, _s in parts.values()], x1, y1, "free", True) if not q.aid]
            if not new:
                continue
            covers = np.zeros(spot.shape, bool)
            for q in new:
                covers[q.box[1] - y1:q.box[3] - y1, q.box[0] - x1:q.box[2] - x1] = True
            good = 10 * float(warm[covers].sum() / max(1e-6, warm.sum())) + 5 * float(see[ink].mean())
            if best is None or good > best[0]:
                best = (good, ink, new)
        if best is None:
            continue
        group += 1
        _good, ink, new = best
        page = np.zeros((h, w), bool)
        page[y1:y2, x1:x2] = ink
        owner[y1:y2, x1:x2][ink] = group
        for q in new:
            a, b, c, d = q.box
            if min(c - a, d - b) < 6 or max(c - a, d - b) < 12 or _stroke(q):
                continue
            v = measures(gray, page, q)
            own = page[b:d, a:c]
            q["group"], q["values"], q["score"] = group, v, -99.0 if v is None else float(score(v, False))
            q["seen"], q["again"] = float(sees[b:d, a:c][own].mean()) if own.any() else -9.0, True
            out.append(q)
    return out


def for_reader(lines, shape):
    """Our lines as the reader wants them: with a little paper round them, the small reading aids left out"""
    from .types import TextLine
    h, w = shape[:2]
    out = []
    for q in lines:
        if q.aid:
            continue
        p = max(2, int(round(0.14 * q.size)))
        if q.get("corners"):
            pts = np.array(q["corners"], float)
            c = pts.mean(0)
            pts = c + (pts - c) * (1 + p / max(1.0, float(np.abs(pts - c).max())))
        else:
            x1, y1, x2, y2 = q.box
            pts = np.array([[x1 - p, y1 - p], [x2 + p, y1 - p], [x2 + p, y2 + p], [x1 - p, y2 + p]], float)
        pts[:, 0], pts[:, 1] = pts[:, 0].clip(0, w), pts[:, 1].clip(0, h)
        out.append(TextLine(pts.round().astype(np.int64), prob=0.9 if q.where in ("bubble", "reborn") else 0.7))
        out[-1]._mt_again = bool(q.get("again"))
        out[-1]._mt_seen = float(q.get("seen", 9.0)) if not q.get("corners") else None
        out[-1]._mt_free = q.where == "free"
    return out
