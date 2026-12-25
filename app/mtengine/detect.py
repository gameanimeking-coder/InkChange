"""
mtengine.detect  -  find the text lines on a page
=================================================
Model: DBNet (ResNet-34 backbone, weights detect-20241225), exported to ONNX
by Tools/dev/converters/convert_dbnet_to_onnx.py and run on the GPU through Vulkan.

From the network's text-probability map to lines, the DB method (Liao et
al., "Real-time Scene Text Detection with Differentiable Binarization",
AAAI 2020), written here from the paper:
  1. binary map: probability > text_threshold
  2. each connected blob's outline -> smallest rotated rectangle
  3. drop rectangles thinner than MIN_SIDE px
  4. score = mean probability inside the blob's own outline (not its
     rectangle, whose empty corners would understate ragged blobs);
     drop if < box_threshold
  5. grow the rectangle by D = area * unclip_ratio / perimeter (the shrink the
     model was trained with is undone this way), fit a rectangle again
  6. drop if still thinner than MIN_SIDE + 2; scale back to the page

Before the network the page is smoothed (bilateral filter, on the GPU via
OpenCL) and scaled so its long side is `size`, padded to a multiple of 256.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from .types import TextLine

MIN_SIDE = 3
MAX_BLOBS = 1000
PAD_MULTIPLE = 256


def model_path():
    from . import paths
    return paths.model("detection", "detect-20241225.onnx")


def _smooth(image):
    """Edge-preserving smoothing before detection; GPU through OpenCL."""
    if cv2.ocl.haveOpenCL():
        cv2.ocl.setUseOpenCL(True)
        return cv2.bilateralFilter(cv2.UMat(image), 17, 80, 80).get()
    return cv2.bilateralFilter(image, 17, 80, 80)


def _fit_canvas(image, size):
    """Scale long side to `size`, pad right/bottom to a multiple of 256."""
    h, w = image.shape[:2]
    ratio = size / max(h, w)
    th, tw = int(round(h * ratio)), int(round(w * ratio))
    scaled = cv2.resize(image, (tw, th), interpolation=cv2.INTER_LINEAR)
    ch = -(-th // PAD_MULTIPLE) * PAD_MULTIPLE
    cw = -(-tw // PAD_MULTIPLE) * PAD_MULTIPLE
    canvas = np.zeros((ch, cw, 3), np.uint8)
    canvas[:th, :tw] = scaled
    return canvas, ratio, (th, tw)


def _rect_points(contour_or_pts):
    rect = cv2.minAreaRect(np.asarray(contour_or_pts, dtype=np.float32).reshape(-1, 2))
    pts = cv2.boxPoints(rect)
    return pts, min(rect[1])


def _mean_inside(prob, pts):
    """Mean probability inside a polygon (evaluated on its bounding box)."""
    h, w = prob.shape
    x1 = int(np.clip(np.floor(pts[:, 0].min()), 0, w - 1))
    x2 = int(np.clip(np.ceil(pts[:, 0].max()), 0, w - 1))
    y1 = int(np.clip(np.floor(pts[:, 1].min()), 0, h - 1))
    y2 = int(np.clip(np.ceil(pts[:, 1].max()), 0, h - 1))
    mask = np.zeros((y2 - y1 + 1, x2 - x1 + 1), np.uint8)
    cv2.fillPoly(mask, [np.round(pts - [x1, y1]).astype(np.int32)], 1)
    return float(cv2.mean(prob[y1:y2 + 1, x1:x2 + 1], mask)[0])


def _grow(pts, ratio):
    """Offset the polygon outward by area * ratio / perimeter."""
    import pyclipper
    p = np.asarray(pts, dtype=np.float64)
    x, y = p[:, 0], p[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    perim = float(np.sum(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)))
    if perim <= 0:
        return None
    off = pyclipper.PyclipperOffset()
    # the polygon library works in whole pixels; it truncates the corners
    off.AddPath(np.trunc(p).astype(np.int64).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    out = off.Execute(area * ratio / perim)
    if not out:
        return None
    # every point of the result (a grown blob can come back in pieces)
    return np.concatenate([np.asarray(o, dtype=np.float64) for o in out], axis=0)


def lines_from_map(prob, text_threshold, box_threshold, unclip_ratio):
    """DB post-processing on a probability map -> list of (4x2 points, score)."""
    binary = (prob > text_threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours[:MAX_BLOBS]:
        pts, short = _rect_points(c)
        if short < MIN_SIDE:
            continue
        score = _mean_inside(prob, c.reshape(-1, 2).astype(np.float64))
        if score < box_threshold:
            continue
        grown = _grow(pts, unclip_ratio)
        if grown is None:
            continue
        pts2, short2 = _rect_points(grown)
        if short2 < MIN_SIDE + 2:
            continue
        found.append((pts2, score))
    return found


class Detector:
    def __init__(self):
        if not os.path.isfile(model_path()):
            raise FileNotFoundError("text detector model missing: %s (made by "
                                    "Tools\\dev\\converters\\convert_dbnet_to_onnx.py)" % model_path())
        self._sessions = {}

    def _session(self, h, w):
        import mt_vulkan
        key = (h, w)
        s = self._sessions.pop(key, None)
        if s is None:
            if len(self._sessions) >= 3:
                self._sessions.pop(next(iter(self._sessions)))
            s = mt_vulkan.session(model_path(), "text detector %dx%d" % (w, h),
                                  dims={"batch": 1, "h": h, "w": w})
        self._sessions[key] = s
        return s

    def _network(self, canvas):
        x = (canvas.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        x = np.ascontiguousarray(x)
        db, mask = self._session(x.shape[2], x.shape[3]).run(None, {"image": x})
        return 1.0 / (1.0 + np.exp(-db[0, 0])), mask[0, 0]

    @staticmethod
    def _lines(prob, ratio, page, text_threshold, box_threshold, unclip_ratio):
        lines = []
        (h, w), (ch, cw) = page, prob.shape
        for pts, score in lines_from_map(prob, text_threshold, box_threshold, unclip_ratio):
            # whole pixels on the canvas first, then back to the page
            pts = np.round(pts)
            pts[:, 0] = np.clip(pts[:, 0], 0, cw)
            pts[:, 1] = np.clip(pts[:, 1], 0, ch)
            pts = np.trunc(pts / ratio)
            pts[:, 0] = np.clip(pts[:, 0], 0, w)
            pts[:, 1] = np.clip(pts[:, 1], 0, h)
            ln = TextLine(pts.astype(np.int64), prob=score)
            if ln.area > 16:
                lines.append(ln)
        return lines

    def detect(self, image, size=2048, text_threshold=0.3, box_threshold=0.4, unclip_ratio=2.6,
               loose=None, faint=()):
        """-> (list of TextLine, raw text mask uint8 at page size). loose: other
        thresholds; their lines go to self.loose_lines (same network pass). faint: more of
        them, each to its own list in self.faint_lines."""
        h, w = image.shape[:2]
        canvas, ratio, (th, tw) = _fit_canvas(_smooth(image), size)
        prob, mask = self._network(canvas)
        lines = self._lines(prob, ratio, (h, w), text_threshold, box_threshold, unclip_ratio)
        self.loose_lines = self._lines(prob, ratio, (h, w), loose["text_threshold"], loose["box_threshold"],
                                       unclip_ratio) if loose else []
        self.faint_lines = [self._lines(prob, ratio, (h, w), f["text_threshold"], f["box_threshold"],
                                        unclip_ratio) for f in faint]
        # the mask head works at half resolution
        m = cv2.resize(mask, (mask.shape[1] * 2, mask.shape[0] * 2), interpolation=cv2.INTER_LINEAR)
        m = cv2.resize(m[:th, :tw], (w, h), interpolation=cv2.INTER_LINEAR)
        raw = np.clip(m * 255, 0, 255).astype(np.uint8)
        return lines, raw
