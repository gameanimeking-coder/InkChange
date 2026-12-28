"""
mtengine.group  -  which text lines belong together
===================================================
Written for InkChange. The rules reproduce the reference engine's
behaviour (so results can be checked against it) and are the starting point
for measured improvements.

can_join(a, b)      could two lines be part of the same text?
groups(n, pairs)    linked groups, in order of their first member
split(lines, ids)   cut a linked group where the spacing jumps
majority(lines)     reading direction of a group
"""
from __future__ import annotations

import itertools
from collections import Counter

import numpy as np


def can_join(a, b, ratio=1.9, gap_limit=2.0, char_gap=0.6, char_gap2=1.5,
             size_tol=1.5, aspect_tol=2.0):
    """Two lines close enough, similar enough in size and orientation, and
    lined up the way text lines in one block are."""
    x1, y1, w1, h1 = a.aabb
    x2, y2, w2, h2 = b.aabb
    char = min(a.font_size, b.font_size)
    gap = a.gap_to(b)
    if gap > gap_limit * char:
        return False
    if max(a.font_size, b.font_size) / char > size_tol:
        return False
    if a.aspect_ratio > aspect_tol and b.aspect_ratio < 1.0 / aspect_tol:
        return False
    if b.aspect_ratio > aspect_tol and a.aspect_ratio < 1.0 / aspect_tol:
        return False
    if a.roughly_axis_aligned and b.roughly_axis_aligned:
        if gap >= char * char_gap:
            return False
        if abs(x1 + w1 // 2 - (x2 + w2 // 2)) < char_gap2:
            return True
        if w1 > h1 * ratio and h2 > w2 * ratio:
            return False
        if w2 > h2 * ratio and h1 > w1 * ratio:
            return False
        if w1 > h1 * ratio or w2 > h2 * ratio:            # rows: a shared edge
            return abs(x1 - x2) < char * char_gap2 or abs(x1 + w1 - (x2 + w2)) < char * char_gap2
        if h1 > w1 * ratio or h2 > w2 * ratio:            # columns: a shared edge
            return abs(y1 - y2) < char * char_gap2 or abs(y1 + h1 - (y2 + h2)) < char * char_gap2
        return False
    # slanted lines: same angle, close, same size
    if abs(a.angle - b.angle) < 15 * np.pi / 180:
        fs = min(a.font_size, b.font_size)
        if gap > fs * char_gap2:
            return False
        if abs(a.font_size - b.font_size) / fs > 0.25:
            return False
        return True
    return False


class _Sets:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[rb] = ra
        return True


def groups(items, pairs):
    """Linked groups of `items` (list of ids) given joined `pairs`,
    ordered by where their first member appears in `items`."""
    s = _Sets(items)
    for a, b in pairs:
        s.join(a, b)
    out, seen = [], {}
    for i in items:
        r = s.find(i)
        if r not in seen:
            seen[r] = len(out)
            out.append(set())
        out[seen[r]].add(i)
    return out


def linked(lines, ids, home=None, **rule):
    """home: fields(image) of the page. What stands in a frame of its own belongs to nothing outside it"""
    ids = list(ids)
    own = {i: home(lines[i]) for i in ids} if home else {}
    return groups(ids, [(u, v) for u, v in itertools.combinations(ids, 2)
                        if not (home and apart(own[u], own[v])) and can_join(lines[u], lines[v], **rule)])


def _drawing_beside(a, b):
    """Outside the bubbles: the eyes see plain writing in one, and hardly half as much in the other. Hair and the edges of
    books stood beside a column, were joined to it, moved its English away and were erased with it (2026-12-28, b 016 and
    b 027). read.py leaves it as drawn"""
    p, q = getattr(a, "_mt_seen", None), getattr(b, "_mt_seen", None)
    if p is None or q is None or max(p, q) < 4:
        return False
    weak, strong = (a, b) if p < q else (b, a)
    if not getattr(weak, "_mt_free", True):          # what stands in a bubble is writing
        return False
    # beside speech in a bubble it is the bubble's own outline (Z 099); a small aside there is seen better than that
    return min(p, q) < (0.58 * max(p, q) if getattr(strong, "_mt_free", True) else 1.5)


def beside_text(lines):
    """The numbers of the lines that are a piece of the drawing right beside plain writing. What stands between two
    columns of it is the long stroke of a cry (いうことをきけーっ, d 090): the drawing begins at the outside"""
    out = set()
    for a, b in itertools.combinations(range(len(lines)), 2):
        if _drawing_beside(lines[a], lines[b]) and lines[a].gap_to(lines[b]) < 0.6 * min(lines[a].font_size, lines[b].font_size):
            out.add(a if lines[a]._mt_seen < lines[b]._mt_seen else b)
    for i in list(out):
        x, y, w, h = lines[i].aabb
        near = [q.aabb for k, q in enumerate(lines) if k not in out and (getattr(q, "_mt_seen", None) or 0) >= 3 and lines[i].gap_to(q) < 0.6 * q.font_size
                and min(y + h, q.aabb[1] + q.aabb[3]) > max(y, q.aabb[1])]
        if any(q[0] + q[2] / 2 < x + 0.2 * w for q in near) and any(q[0] + q[2] / 2 > x + 0.8 * w for q in near):
            out.discard(i)
    return out


def apart(a, b):
    """Two texts on two pieces of paper, one of them a frame. On the same paper they are never parted: a bubble is one"""
    return a is not None and b is not None and a[0] != b[0] and (a[1] or b[1])


def fields(image):
    """-> what tells for a line (the piece of paper it stands on, is that a frame?, is it hardly larger than the line: a
    sign?), or None. The button of a menu, a name on a map: three lines of a menu were one text, and its translation lay
    across all of them (2026-12-27, d 120)"""
    import cv2
    gray = np.asarray(image)
    gray = gray if gray.ndim == 2 else cv2.cvtColor(gray[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
    n, lab, st, _ = cv2.connectedComponentsWithStats((gray > 150).astype(np.uint8), connectivity=4)
    smooth = {}

    def even(k):
        """A frame has a smooth outline; the white rim of an outlined word follows its letters"""
        if k not in smooth:
            x, y, w, h = (int(v) for v in st[k][:4])
            edge, _ = cv2.findContours((lab[y:y + h, x:x + w] == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            edge = max(edge, key=cv2.contourArea)
            smooth[k] = cv2.contourArea(edge) / max(1.0, cv2.contourArea(cv2.convexHull(edge)))
        return smooth[k] >= 0.93

    def home(line):
        x1, y1, x2, y2 = (int(round(v)) for v in line.xyxy)
        x1, y1 = max(0, x1), max(0, y1)
        part = lab[y1:y2, x1:x2]
        if not part.size:
            return None
        seen = np.bincount(part.ravel())
        seen[0] = 0
        k = int(seen.argmax())
        if seen[k] < 0.3 * part.size:
            return None
        x, y, w, h = (int(v) for v in st[k][:4])
        em = min(line.font_size, 0.8 * max(x2 - x1, y2 - y1)) if len(getattr(line, "members", ())) < 2 else line.members[0].font_size
        room = (x1 - x, y1 - y, x + w - x2, y + h - y2)
        # paper all round, and not half a panel; a frame is filled with paper, the paper between hair is none
        if min(room) < -0.1 * em or w * h > 9 * (x2 - x1) * (y2 - y1) + 40 * em * em or int(st[k][4]) < 0.45 * w * h:
            return k, False, False
        if max(min(room[0], room[2]), min(room[1], room[3])) < 0.3 * em and not even(k):
            return k, False, False
        return k, True, w * h < 5 * (x2 - x1) * (y2 - y1)

    def shape(k):
        """The frame's inside, letters and all -> (mask, x, y, box) like a bubble of mt_bubbles"""
        x, y, w, h = (int(v) for v in st[k][:4])
        edge, _ = cv2.findContours((lab[y:y + h, x:x + w] == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        inside = np.zeros((h, w), np.uint8)
        cv2.drawContours(inside, [max(edge, key=cv2.contourArea)], -1, 1, -1)
        return inside > 0, x, y, (x, y, x + w, y + h)
    home.shape = shape
    return home

def lean(gray, box):
    """How far a sideways line leans, in degrees, by its ink alone: turned upright its rows are sharpest. Of 490 sideways
    lines of a book the tilted signs were 3.8 times as sharp and more, sounds and scraps of drawing below 3 (2026-12-27)"""
    import cv2
    x1, y1, x2, y2 = (int(v) for v in box)
    part = gray[max(0, y1):y2, max(0, x1):x2]
    if min(part.shape[:2]) < 10:
        return 0.0
    z = min(1.0, 160 / max(part.shape))
    part = cv2.resize(part, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
    ink = part <= cv2.threshold(part, 0, 255, cv2.THRESH_OTSU)[0]
    ys, xs = np.nonzero(~ink if ink.mean() > 0.5 else ink)
    if not len(ys):
        return 0.0
    sharp = {}
    for a in range(-24, 25, 2):
        row = ys * np.cos(np.radians(a)) - xs * np.sin(np.radians(a))
        # rows one pixel high, smoothed: with rows of 1.5 the whole numbers of an upright line fell in ones and twos, and
        # every line looked upright
        rows = np.convolve(np.bincount(np.round(row - row.min()).astype(int)), (0.25, 0.5, 0.25))
        sharp[a] = float((np.diff(rows, prepend=0, append=0) ** 2).sum())
    best = max(sharp, key=sharp.get)
    return float(best) if sharp[best] > 3 * sharp[0] else 0.0


def split(lines, ids, gamma=0.5, sigma=2.0):
    """Cut a linked group where one gap stands out from the others.

    Two lines: kept together if close (anchor distance under 1.5x the font
    size) and at similar angles. More: the spanning tree of anchor
    distances; if its longest link is unusual (beyond mean + 2 std, and
    beyond 1.5x the font size, or the links vary a lot) that link is cut
    and both halves are checked again.
    """
    ids = list(ids)
    if len(ids) == 1:
        return [set(ids)]
    if len(ids) == 2:
        a, b = lines[ids[0]], lines[ids[1]]
        fs = max(a.font_size, b.font_size)
        if a.anchor_distance(b) < (1 + gamma) * fs and abs(a.angle - b.angle) < 0.2 * np.pi:
            return [set(ids)]
        return [{ids[0]}, {ids[1]}]

    edges = [(u, v, lines[u].anchor_distance(lines[v])) for u, v in itertools.combinations(ids, 2)]
    s = _Sets(ids)
    tree = [e for e in sorted(edges, key=lambda e: e[2]) if s.join(e[0], e[1])]
    tree = sorted(tree, key=lambda e: e[2], reverse=True)
    dist = [e[2] for e in tree]
    fontsize = np.mean([lines[i].font_size for i in ids])
    std, mean = np.std(dist), np.mean(dist)
    std_limit = max(0.3 * fontsize + 5, 5)
    b1, b2 = lines[tree[0][0]], lines[tree[0][1]]
    touching = b1.gap_to(b2) == 0
    aligned = min(abs(b1.centroid[0] - b2.centroid[0]), abs(b1.centroid[1] - b2.centroid[1])) < 5
    if ((dist[0] <= mean + std * sigma or dist[0] <= fontsize * (1 + gamma))
            and (std < std_limit or (touching and aligned))):
        return [set(ids)]
    parts = groups(ids, [(u, v) for u, v, _ in tree[1:]])
    out = []
    for p in parts:
        out.extend(split(lines, p, gamma, sigma))
    return out


def majority(lines, ids, break_ties_by_shape=False):
    """The group's reading direction by vote. On a tie: the reference engine
    either takes the first seen, or (break_ties_by_shape) the direction of
    the most elongated line."""
    dirs = [lines[i].direction for i in ids]
    top = Counter(dirs).most_common(2)
    if break_ties_by_shape and len(top) == 2 and top[0][1] == top[1][1]:
        best, out = -100.0, top[0][0]
        for i in ids:
            ar = lines[i].aspect_ratio
            if ar > best:
                best, out = ar, lines[i].direction
            if 1.0 / ar > best:
                best, out = 1.0 / ar, lines[i].direction
        return out
    return top[0][0]


def reading_sorted(lines, ids, direction):
    """Rows top to bottom, columns right to left (by centre); two pieces of one column from its top, two of one row from its left."""
    if direction == "h":
        out = []
        for i in sorted(ids, key=lambda i: lines[i].centroid[1]):
            at = len(out)
            while at and _before(lines[i], lines[out[at - 1]]):
                at -= 1
            out.insert(at, i)
        return out
    out = []
    for i in sorted(ids, key=lambda i: -lines[i].centroid[0]):
        at = len(out)
        while at and _above(lines[i], lines[out[at - 1]]):
            at -= 1
        out.insert(at, i)
    return out


def _before(a, b):
    """a stands left of b in the same row: on a tilted button （小） stands a little higher and came before 民家"""
    (x1, y1, x2, y2), (u1, v1, u2, v2) = a.xyxy, b.xyxy
    return min(y2, v2) - max(y1, v1) > 0.4 * min(y2 - y1, v2 - v1) and x2 <= u1 + 0.3 * min(a.font_size, b.font_size)


def _above(a, b):
    """a stands over b in the same column: 地下３階 came before 大図書館 because it stood a hair further right"""
    return abs(a.centroid[0] - b.centroid[0]) < 0.4 * min(a.font_size, b.font_size) and a.xyxy[3] <= b.xyxy[1] + 0.3 * min(a.font_size, b.font_size)
