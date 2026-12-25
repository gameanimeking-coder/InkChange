"""
mtengine.types  -  the two things the whole engine passes around
================================================================
TextLine    one line (or column) of text found on the page
TextRegion  one speech: the lines that belong together, plus their reading,
            translation and colours. This is what mt_typeset letters.

Written for InkChange. The attribute names are the ones mt_typeset
reads (text, lines, texts, xyxy, xywh, translation, font_size, angle,
vertical, prob, get_font_colors(), fg_colors, bg_colors), so the typesetter
works on our regions unchanged.
"""
from __future__ import annotations

import functools

import numpy as np


def _order_corners(pts):
    """Corner order and reading direction of a 4-point line.

    Direction comes from the two LONG sides (their mean vector): more
    vertical than horizontal -> a column. Corners are then numbered
    top-left, top-right, bottom-right, bottom-left - for a column by
    height first, for a row by x first, which keeps the numbering stable
    for slanted lines (the same convention the reference engine used,
    so results stay comparable).
    """
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    vec = (p[:, None] - p[None]).reshape(16, 2)
    longest = np.argsort(np.linalg.norm(vec, axis=1))[[8, 10]]
    v = vec[longest].copy()
    if (v[0] * v[1]).sum() < 0:
        v[0] = -v[0]
    m = np.abs(v.mean(axis=0))
    vertical = bool(m[0] <= m[1])
    if vertical:
        p = p[np.argsort(p[:, 1])]
        top = p[:2][np.argsort(p[:2, 0])]
        bot = p[2:][np.argsort(p[2:, 0])[::-1]]
        return np.concatenate([top, bot]), vertical
    p = p[np.argsort(p[:, 0])]
    out = np.zeros_like(p)
    left = sorted(p[[0, 1]].tolist(), key=lambda q: q[1])
    right = sorted(p[[2, 3]].tolist(), key=lambda q: q[1])
    out[[0, 3]] = left
    out[[1, 2]] = right
    return out, vertical


class TextLine:
    """One detected line (or column) of text: a 4-point outline plus what was
    read in it. Also used for a group of lines read as one unit."""

    def __init__(self, pts, text="", prob=1.0, fg=(0, 0, 0), bg=(255, 255, 255)):
        given = np.asarray(pts)
        pts, self._vertical = _order_corners(given)
        # keep the number type it came with: whole pixels from the detector,
        # exact decimals for an outline drawn around several lines
        self.pts = pts.astype(given.dtype) if np.issubdtype(given.dtype, np.integer) else pts
        self.text = text
        self.prob = float(prob)
        self.fg_r, self.fg_g, self.fg_b = (int(v) for v in fg)
        self.bg_r, self.bg_g, self.bg_b = (int(v) for v in bg)
        self.crop_direction = None     # direction it was last cropped in

    # geometry -------------------------------------------------------------
    @property
    def vertical(self):
        return self._vertical

    @property
    def direction(self):
        return "v" if self._vertical else "h"

    @functools.cached_property
    def structure(self):
        """Midpoints of the four sides: top, bottom, right, left."""
        p = self.pts
        return [((p[0] + p[1]) / 2).astype(int), ((p[2] + p[3]) / 2).astype(int),
                ((p[1] + p[2]) / 2).astype(int), ((p[3] + p[0]) / 2).astype(int)]

    def _axes(self):
        a, b, c, d = (x.astype(np.float32) for x in self.structure)
        return b - a, d - c          # top->bottom, right->left

    @functools.cached_property
    def aspect_ratio(self):
        """width / height, measured through the line's middle."""
        v1, v2 = self._axes()
        return float(np.linalg.norm(v2) / np.linalg.norm(v1))

    @functools.cached_property
    def font_size(self):
        """The line's thickness: the shorter middle axis."""
        v1, v2 = self._axes()
        return float(min(np.linalg.norm(v1), np.linalg.norm(v2)))

    @functools.cached_property
    def angle(self):
        v1, _ = self._axes()
        cos = float(np.dot(v1 / np.linalg.norm(v1), np.array([1.0, 0.0])))
        return float(np.fmod(np.arccos(cos) + np.pi, np.pi))

    @functools.cached_property
    def roughly_axis_aligned(self):
        """Either middle axis within ~3 degrees of the page axes."""
        for v in self._axes():
            u = v / np.linalg.norm(v)
            if abs(u[1]) < 0.05 or abs(u[0]) < 0.05:
                return True
        return False

    @functools.cached_property
    def polygon(self):
        from shapely.geometry import MultiPoint
        return MultiPoint([tuple(q) for q in self.pts]).convex_hull

    @property
    def area(self):
        return float(self.polygon.area)

    @property
    def xyxy(self):
        x, y = self.pts[:, 0], self.pts[:, 1]
        return x.min(), y.min(), x.max(), y.max()

    @property
    def aabb(self):
        """(x, y, w, h) - unrounded, like the corners."""
        x1, y1, x2, y2 = self.xyxy
        return x1, y1, x2 - x1, y2 - y1

    @functools.cached_property
    def centroid(self):
        return np.average(self.pts, axis=0)

    @property
    def fg_colors(self):
        return np.array([self.fg_r, self.fg_g, self.fg_b])

    @property
    def bg_colors(self):
        return np.array([self.bg_r, self.bg_g, self.bg_b])

    def gap_to(self, other):
        """Shortest distance between the two outlines (0 if they touch)."""
        return float(self.polygon.distance(other.polygon))

    def anchor_distance(self, other, rho=0.5):
        """How far apart two lines sit along their reading layout.

        Rows are compared at whichever edge they line up on (left, right or
        centre), columns at their top or bottom - the distance between the
        matching corner points. Which formula applies depends on the
        direction the line was last cropped in (crop_direction).
        """
        def hull_area(pts):
            from shapely.geometry import MultiPoint
            return MultiPoint([tuple(q) for q in pts]).convex_hull.area

        def d(a, b):
            return float(np.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))

        fs = max(self.font_size, other.font_size)
        a, b = self.pts, other.pts
        if self.crop_direction == "h":
            sa, sb = self.structure, other.structure
            d1 = hull_area([a[0], a[3], b[0], b[3]]) / fs
            d2 = hull_area([a[2], a[1], b[2], b[1]]) / fs
            d3 = hull_area([sa[0], sa[1], sb[0], sb[1]]) / fs
            pattern = "left"
            if d1 < fs * rho:
                pattern = "left"
            if d2 < fs * rho and d2 < d1:
                pattern = "right"
            if d3 < fs * rho and d3 < d1 and d3 < d2:
                pattern = "middle"
            if pattern == "left":
                return d(a[0], b[0])
            if pattern == "right":
                return d(a[1], b[1])
            return d(sa[0], sb[0])
        d1 = hull_area([a[0], a[1], b[0], b[1]]) / fs
        d2 = hull_area([a[2], a[3], b[2], b[3]]) / fs
        pattern = "top"
        if d1 < fs * rho:
            pattern = "top"
        if d2 < fs * rho and d2 < d1:
            pattern = "bottom"
        return d(a[0], b[0]) if pattern == "top" else d(a[2], b[2])

    def crop(self, image, direction, text_height):
        """The line warped into an upright strip.

        direction "h": a strip text_height tall, as wide as the line's
        proportions; "v": text_height wide, then turned 90 degrees so the
        column reads left to right. Remembers the direction (crop_direction).
        """
        import cv2
        v1, v2 = self._axes()
        ratio = float(np.linalg.norm(v1) / np.linalg.norm(v2))
        src = self.pts.astype(np.int64).copy()
        ih, iw = image.shape[:2]
        x1, y1 = int(np.clip(src[:, 0].min(), 0, iw)), int(np.clip(src[:, 1].min(), 0, ih))
        x2, y2 = int(np.clip(src[:, 0].max(), 0, iw)), int(np.clip(src[:, 1].max(), 0, ih))
        part = image[y1:y2, x1:x2]
        src[:, 0] -= x1
        src[:, 1] -= y1
        self.crop_direction = direction
        if direction == "h":
            h = max(int(text_height), 2)
            w = max(int(round(text_height / ratio)), 2)
        else:
            w = max(int(text_height), 2)
            h = max(int(round(text_height * ratio)), 2)
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        m = cv2.getPerspectiveTransform(src.astype(np.float32), dst)
        out = cv2.warpPerspective(part, m, (w, h))
        return cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE) if direction == "v" else out


class TextRegion:
    """One speech made of lines. Geometry is cached and dropped when the
    lines change (mt_typeset._set_lines clears the cached properties)."""

    def __init__(self, lines, texts, font_size=-1, angle=0, prob=1.0,
                 fg_color=(0, 0, 0), bg_color=(255, 255, 255), translation="", vertical=None):
        self.lines = np.asarray(lines, dtype=np.int64).reshape(-1, 4, 2)
        self.texts = list(texts)
        self.font_size = font_size
        self.angle = angle
        self.prob = float(prob)
        self.fg_colors = np.asarray(fg_color, dtype=np.float64)
        self.bg_colors = np.asarray(bg_color, dtype=np.float64)
        self.translation = translation
        self._vertical = vertical
        self.text_raw = self.text

    @property
    def text(self):
        return "".join(self.texts)

    @text.setter
    def text(self, value):
        self.texts = [value]

    @functools.cached_property
    def xyxy(self):
        p = self.lines.reshape(-1, 2)
        return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])

    @functools.cached_property
    def xywh(self):
        x1, y1, x2, y2 = self.xyxy
        return np.array([x1, y1, x2 - x1, y2 - y1])

    @functools.cached_property
    def center(self):
        x1, y1, x2, y2 = self.xyxy
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])

    @property
    def vertical(self):
        if self._vertical is not None:
            return bool(self._vertical)
        x1, y1, x2, y2 = self.xyxy
        return (y2 - y1) > (x2 - x1)

    @vertical.setter
    def vertical(self, value):
        self._vertical = value

    @property
    def direction(self):
        return "v" if self.vertical else "h"

    def get_font_colors(self, bgr=False):
        fg = np.clip(np.round(self.fg_colors), 0, 255).astype(np.int64)
        bg = np.clip(np.round(self.bg_colors), 0, 255).astype(np.int64)
        return (fg[::-1], bg[::-1]) if bgr else (fg, bg)
