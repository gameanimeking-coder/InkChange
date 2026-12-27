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


def linked(lines, ids, **rule):
    ids = list(ids)
    return groups(ids, [(u, v) for u, v in itertools.combinations(ids, 2)
                        if can_join(lines[u], lines[v], **rule)])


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
    """Rows top to bottom, columns right to left (by centre); two pieces of one column from its top."""
    if direction == "h":
        return sorted(ids, key=lambda i: lines[i].centroid[1])
    out = []
    for i in sorted(ids, key=lambda i: -lines[i].centroid[0]):
        at = len(out)
        while at and _above(lines[i], lines[out[at - 1]]):
            at -= 1
        out.insert(at, i)
    return out


def _above(a, b):
    """a stands over b in the same column: 地下３階 came before 大図書館 because it stood a hair further right"""
    return abs(a.centroid[0] - b.centroid[0]) < 0.4 * min(a.font_size, b.font_size) and a.xyxy[3] <= b.xyxy[1] + 0.3 * min(a.font_size, b.font_size)
