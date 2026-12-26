"""
mtengine.see  -  the lines: what is met where on a page
=======================================================
The user's method (2026-12-25). Plain code, no trained file. The app uses it for bubbles (ours.py)
and for the names of web sites on single pages (stamps.py).

One question, asked again and again: start at a point A, go straight; where is something met? That is
B. From there the line goes on, or bounces off like a ball and goes on. It notes where it goes into
something, where it comes out again, and how dark it was in between.

This file only ADDS. It reports everything it met, with its measures, and judges nothing: "too thin"
or "too small" does not exist here. What a thing is, is decided in piles.py.

first(gray)          -> Seen: what is drawn, every closed room, every single thing with its measures
inside(seen, within) -> the lines again inside each section: stops, and the page redrawn from them
"""
from __future__ import annotations

import cv2
import numpy as np

from .lines import something

STEP = 16                 # points A this far apart
TONE = 24                 # so much lighter or darker from one point to the next is a stop
SOFT = 10                 # slow changes of the light are stops too, in steps of this size


class Seen:
    def __init__(self, gray):
        self.gray = gray
        self.some = something(gray)                  # with the thin grey strokes of letters
        self.solid = gray < 128
        self.rooms = rooms(self.some)                # closed light rooms
        self.dark_rooms = rooms(~(gray < 90))        # the other way round: closed dark rooms
        self.stops = self.redrawn = None


    @property
    def things(self):
        """(labels, every single thing with its measures)"""
        if not hasattr(self, "_things"):
            self._things = things(self.gray)
        return self._things


def first(gray):
    return Seen(gray)


def _grow(mask, size):
    return cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0


# ---------------------------------------------------------------- rooms: the stops close in an area

class Room(dict):
    """Its basic shape is only measured when somebody asks for it."""

    def __missing__(self, name):
        if name not in ("kind", "fit", "solid"):
            raise KeyError(name)
        self.update(kind="mixed", fit=0.0, solid=0.0)
        _x, _y, w, h = self["box"]
        self.update(_shape(np.pad(self["mask"], 1), w, h))
        return self[name]


def rooms(some):
    """Every closed empty area, with the basic shape that covers it best (circle, square, triangle),
    and the marks that stand free in it."""
    h, w = some.shape
    empty = cv2.erode((~some).astype(np.uint8), np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(empty, connectivity=4)
    out = []
    for k in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[k])
        if area < 500 or min(bw, bh) < 22:           # no room for a letter in it
            continue
        m = np.pad((lab[y:y + bh, x:x + bw] == k).astype(np.uint8), 1)
        edges, tree = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        outer = max((i for i in range(len(edges)) if tree[0][i][3] < 0), key=lambda i: len(edges[i]))
        full = np.zeros_like(m)
        cv2.drawContours(full, edges, outer, 1, -1)
        room = Room(box=(x, y, bw, bh), mask=full[1:-1, 1:-1], ink=float((full & ~m & 1).sum() / max(1, full.sum())),
                    marks=[cv2.boundingRect(edges[i]) for i in range(len(edges)) if tree[0][i][3] >= 0],
                    page=bw * bh / (h * w))
        out.append(room)
    return out


def _shape(full, bw, bh):
    q = max(5, int(0.1 * min(bw, bh))) | 1           # without the tail
    body = cv2.morphologyEx(np.pad(full, q), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (q, q)))[q:-q, q:-q]
    edges, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    edge = max(edges, key=cv2.contourArea) if edges else None
    if edge is None or len(edge) < 20 or cv2.contourArea(edge) < 450:
        return {}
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
    return dict(kind=kind, fit=fits[kind], solid=cv2.contourArea(edge) / max(1, cv2.contourArea(cv2.convexHull(edge))))


# ---------------------------------------------------------------- things: what one line after the other runs into

def things(gray, least=8, side=0):
    """Every single dark thing on the page with its measures, whatever it is and however small.
    thick: from going in to coming out. body: the same when a hollow thing counts as filled (a white
    or grey letter is only an outline). blank: how much of the first step outward is paper.
    least, side: smaller ones are named, not measured."""
    h, w = gray.shape
    n, lab, st, mid = cv2.connectedComponentsWithStats((gray < 130).astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[k])
        thing = dict(k=k, box=(x, y, x + bw, y + bh), mid=(float(mid[k][0]), float(mid[k][1])), size=max(bw, bh), area=area,
                     thick=1.0, body=1.0, even=1.0, blank=0.0, hollow=0.0, holes=0)
        if least <= area and side <= max(bw, bh) < 0.4 * h:
            p = 6
            x0, y0, x1, y1 = max(0, x - p), max(0, y - p), min(w, x + bw + p), min(h, y + bh + p)
            m = np.pad((lab[y0:y1, x0:x1] == k).astype(np.uint8), 1)
            edges, tree = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            full = np.zeros_like(m)
            cv2.drawContours(full, edges, -1, 1, -1)
            for i in range(len(edges)):
                if tree[0][i][3] < 0:
                    cv2.drawContours(full, edges, i, 1, -1)
            far = cv2.distanceTransform(1 - full, cv2.DIST_L2, 5)[1:-1, 1:-1]
            ring = (far > 2) & (far <= 4.5)
            thing["thick"], thing["even"] = _width(m)
            thing["body"], even = _width(full)
            thing["hollow"] = 1 - area / max(1, int(full.sum()))
            thing["holes"] = int((tree[0][:, 3] >= 0).sum())
            if thing["hollow"] > 0.35:
                thing["even"] = even
            thing["blank"] = float((gray[y0:y1, x0:x1][ring] > 190).mean()) if ring.any() else 0.0
        out.append(thing)
    return lab, out


def _width(m):
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    ridge = d[(d > 0) & (d >= cv2.dilate(d, np.ones((3, 3), np.uint8)) - 1e-6)]
    return 2 * float(np.median(ridge)), float(np.std(ridge) / max(1e-6, np.mean(ridge)))


# ---------------------------------------------------------------- the lines inside each section

def inside(seen, within, some=None):
    """The lines again, each inside its own section of `within`. -> seen.stops, seen.redrawn"""
    some = seen.solid if some is None else some
    stops, redrawn = _straight(seen.gray, some, within)
    seen.stops = stops | _bounce(some, within)
    seen.redrawn = redrawn
    return seen


def _straight(gray, some, within, step=STEP):
    """From every A in 32 directions, on through everything to the edge of its section."""
    h, w = gray.shape
    hit = np.zeros((h, w), bool)
    acc, cnt = np.zeros(h * w), np.zeros(h * w)
    tone = gray.astype(np.float32)
    soft = np.round(cv2.GaussianBlur(tone, (0, 0), 3) / SOFT).astype(int)
    t = np.arange(0, 2 * max(h, w))
    for d in range(32):
        a = 2 * np.pi * d / 32
        dx, dy = np.round(t * np.cos(a)).astype(int), np.round(t * np.sin(a)).astype(int)
        for y in range(step // 2, h, step):
            for x in range(step // 2, w, step):
                px, py = x + dx, y + dy
                off = (px < 0) | (px >= w) | (py < 0) | (py >= h)
                m = int(off.argmax()) if off.any() else len(t)
                px, py = px[:m], py[:m]
                other = within[py, px] != within[y, x]
                if other.any():
                    m = min(m, int(other.argmax()) + 9)
                    px, py = px[:m], py[:m]
                s = some[py, px]
                go_in = np.flatnonzero(s[1:] & ~s[:-1]) + 1
                come_out = np.flatnonzero(s[:-1] & ~s[1:])
                hit[py[go_in], px[go_in]] = True
                hit[py[come_out], px[come_out]] = True
                v = tone[py, px]
                b = np.zeros(m, int)
                b[1:] = (np.abs(np.diff(v)) > TONE) | (np.diff(soft[py, px]) != 0)
                k = np.cumsum(b)
                mean = np.bincount(k, v) / np.bincount(k)
                i = py * w + px
                acc[i] += mean[k]                    # one tone from stop to stop
                cnt[i] += 1
    out = (acc / np.maximum(cnt, 1)).reshape(h, w)
    seen = (cnt > 0).reshape(h, w)
    k = seen.astype(np.float32)                      # a spot no line crossed: like the lines right beside it
    gap = cv2.blur(out.astype(np.float32) * k, (3, 3)) / np.maximum(cv2.blur(k, (3, 3)), 1e-6)
    return hit, np.where(seen, out, gap).clip(0, 255).astype(np.uint8)


def _bounce(some, within, most=8, step=STEP):
    """From every A to the first B, and there off again like a ball."""
    h, w = some.shape
    rng = np.random.default_rng(2)
    out = np.zeros((h, w), bool)
    soft = cv2.GaussianBlur(some.astype(np.float32), (0, 0), 1.6)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    ys, xs = (v.ravel() for v in np.mgrid[step // 2:h:step, step // 2:w:step])
    turn = np.arange(32) * 2 * np.pi / 32
    for k in np.unique(within):
        stop = some | ~_grow(within == k, 19)
        far = cv2.distanceTransform(np.pad((~stop).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        q = (within[ys, xs] == k) & ~some[ys, xs]
        p = np.repeat(np.stack([xs[q], ys[q]], 1).astype(np.float32), 32, 0)
        a = np.tile(turn, int(q.sum()))
        d = np.stack([np.cos(a), np.sin(a)], 1).astype(np.float32)
        alive = np.ones(len(p), bool)
        for _b in range(most + 1):
            run, at = alive.copy(), np.full(len(p), -1)
            for _ in range(600):
                i = np.flatnonzero(run)
                if not len(i):
                    break
                f = far[p[i, 1].round().astype(int), p[i, 0].round().astype(int)]
                new = p[i] + d[i] * np.maximum(f - 1, 0.7)[:, None]
                x, y = new[:, 0].round().astype(int), new[:, 1].round().astype(int)
                off = (x < 0) | (x >= w) | (y < 0) | (y >= h)
                x, y = x.clip(0, w - 1), y.clip(0, h - 1)
                met = stop[y, x] & ~off
                at[i[met]] = y[met] * w + x[met]
                ok = ~met & ~off
                p[i[ok]] = new[ok]
                run[i[~ok]] = False
                alive[i[off]] = False
            m = at >= 0
            y, x = at[m] // w, at[m] % w
            real = some[y, x]
            out[y[real], x[real]] = True
            alive &= m
            y, x = at.clip(0) // w, at.clip(0) % w
            n = np.stack([gx[y, x], gy[y, x]], 1)
            size = np.linalg.norm(n, axis=1)
            n /= np.maximum(size, 1e-6)[:, None]
            r = d - 2 * (d * n).sum(1)[:, None] * n
            any_way = rng.random(len(p)) * 2 * np.pi
            weak = size < 1e-3
            r[weak] = np.stack([np.cos(any_way), np.sin(any_way)], 1)[weak]
            d = (r / np.maximum(np.linalg.norm(r, axis=1), 1e-6)[:, None]).astype(np.float32)
    return out
