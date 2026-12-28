"""
mtengine.inpaint  -  redraw the page where the Japanese was
===========================================================
Paper and soft shading are filled by our own line method first (fill.py, 2026-12-26); the rest here.
Written for InkChange. Manga LaMa (Big-LaMa fine-tuned on manga) as ONNX
on the GPU through Vulkan. Only the masked pixels are taken from the result,
everything else stays exactly the original.

A page larger than `size` is not shrunk for it: each place is painted at the page's
own size, in a window round it (2026-12-25). Shrunk to 1024 and enlarged again, dotted
grey became a smooth patch and lines went soft. Letter-shaped holes on artwork without
text, against the real artwork, nine pages of three books: 61 -> 87% of the fine detail,
wrong by 24.7 -> 20.7 grey steps, about 2 s more a page in the
low memory mode (274 pages; the model is opened once for each window size), no more memory (no
window is larger than the shrunk page was). MT_WINDOWS=0 = the page shrunk, as before.
"""
from __future__ import annotations

import os

import numpy as np

from .paths import model

STEP = 8                  # the network needs sides divisible by this


def model_path():
    """LaMa trained further by us (parity/paint/train.py, 2026-12-27) where it is there, else as it was borrowed"""
    ours = model("inpainting", "lama-ink.onnx")
    return ours if os.path.isfile(ours) and os.environ.get("MT_LAMA") != "borrowed" else model("inpainting", "lama-manga-dynamic.onnx")


WINDOWS = (512, 768, 1024)
ROOM = 0.62               # a place fills this much of its window at most


def windows(mask, size):
    """-> ([(x, y, side, side, places)], labels, places too large for any window)
    places: the numbers in labels that are painted in this window. Neighbours share one."""
    import cv2
    height, width = mask.shape
    near = cv2.dilate((mask > 0).astype(np.uint8), np.ones((25, 25), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
    left = sorted(range(1, count), key=lambda i: -max(stats[i][2], stats[i][3]))
    sides = [s for s in WINDOWS if s <= size] or [size // STEP * STEP]
    out, large = [], []
    while left:
        x, y, w, h = (int(v) for v in stats[left[0]][:4])
        side = next((s for s in sides if max(w, h) <= s * ROOM), None)
        if side is None:
            large.append(left.pop(0))
            continue
        sw, sh = min(side, width // STEP * STEP), min(side, height // STEP * STEP)
        x0 = min(max(0, x + w // 2 - sw // 2), width - sw)
        y0 = min(max(0, y + h // 2 - sh // 2), height - sh)
        edge = side // 8                             # what stands at the rim sees too little round it

        def inside(i):
            a, b, c, d = (int(v) for v in stats[i][:4])
            return ((a >= x0 + edge or x0 == 0) and (b >= y0 + edge or y0 == 0)
                    and (a + c <= x0 + sw - edge or x0 + sw >= width - STEP)
                    and (b + d <= y0 + sh - edge or y0 + sh >= height - STEP)
                    and a >= x0 and b >= y0 and a + c <= x0 + sw and b + d <= y0 + sh)
        mine = [left[0]] + [i for i in left[1:] if inside(i)]
        left = [i for i in left if i not in mine]
        out.append((x0, y0, sw, sh, mine))
    return sorted(out, key=lambda q: q[2:4]), labels, large


def _working_size(h, w, size):
    if max(h, w) > size:
        r = size / max(h, w)
        h, w = round(h * r), round(w * r)
    return -(-h // STEP) * STEP, -(-w // STEP) * STEP, h, w


class Inpainter:
    def __init__(self):
        if not os.path.isfile(model_path()):
            raise FileNotFoundError("inpainting model missing: %s" % model_path())
        self._sessions = {}

    def _session(self, h, w):
        """One session per page size (fixed sizes run faster); as many are kept as the memory allows (mt_perf.py)."""
        import mt_vulkan
        s = self._sessions.pop((h, w), None)
        if s is None:
            if len(self._sessions) >= max(1, int(os.environ.get("MT_PAINTER_SIZES") or 2)):
                self._sessions.pop(next(iter(self._sessions)))
            from . import onnxfile
            s = mt_vulkan.session(onnxfile.straight(model_path(), w), "inpainting (manga LaMa) %dx%d" % (w, h),
                                  dims={"batch": 1, "h": h, "w": w})
        self._sessions[(h, w)] = s
        return s

    def warm(self):
        """Its usual sizes, loaded ahead"""
        for s in WINDOWS[:max(1, int(os.environ.get("MT_PAINTER_SIZES") or 2))]:
            self._session(s, s)

    def fill(self, image, mask, size=2048, log=None):
        """-> the page with the masked pixels redrawn (new array)."""
        mask = np.array(mask, copy=False, subok=False)      # sounds.py hands over a kind of its own
        hole = mask >= 127
        if not hole.any():
            return image.copy()
        if os.environ.get("MT_OWN_ERASER", "1") != "0":     # paper and soft shading: our own lines, nearer to the original
            from . import fill
            image, left = fill.fill(image, hole)
            if log:
                log("Inpainting by our own lines: %d%%" % round(100 * (1 - float(left.sum()) / float(hole.sum()))))
            if not left.any():
                return image
            hole, mask = left, left.astype(np.uint8) * 255
        if max(image.shape[:2]) <= size or min(image.shape[:2]) < STEP or os.environ.get("MT_WINDOWS", "1") == "0":
            return self._whole(image, mask, size, log)
        places, labels, large = windows(hole, size)
        if log:
            log("Inpainting at the page's own size: %d windows (Vulkan)" % len(places))
        out = image.copy()
        if large:                                    # half a page: only shrunk does it fit
            small = self._whole(image, mask, size, log)
            own = hole & np.isin(labels, large)
            out[own] = small[own]
        for x, y, w, h, mine in places:
            at = np.s_[y:y + h, x:x + w]
            own = hole[at] & np.isin(labels[at], mine)
            out[at][own] = self._whole(np.ascontiguousarray(image[at]), np.ascontiguousarray(mask[at]), max(w, h))[own]
        return out

    def _whole(self, image, mask, size, log=None):
        import cv2
        hole = mask >= 127
        h, w = image.shape[:2]
        nh, nw, th, tw = _working_size(h, w, size)
        small, small_mask = image, mask
        if (th, tw) != (h, w):
            small = cv2.resize(small, (tw, th), interpolation=cv2.INTER_LINEAR_EXACT)
            small_mask = cv2.resize(small_mask, (tw, th), interpolation=cv2.INTER_LINEAR_EXACT)
        if (nh, nw) != (th, tw):
            small = cv2.resize(small, (nw, nh), interpolation=cv2.INTER_LINEAR)
            small_mask = cv2.resize(small_mask, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if log:
            log("Inpainting resolution: %dx%d (Vulkan)" % (nw, nh))
        x = small.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        m = (small_mask.astype(np.float32) / 255.0 >= 0.5).astype(np.float32)[None, None]
        x *= 1.0 - m
        out = self._session(nh, nw).run(None, {"image": x, "mask": m})[0][0]
        out = (np.clip(out.transpose(1, 2, 0), 0.0, 1.0) * 255.0).astype(np.uint8)
        if (nh, nw) != (h, w):
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.where(hole[:, :, None], out, image)
