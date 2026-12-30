"""
mtengine.cutter  -  which points of a page are letters
======================================================
Our own model (user, 2026-12-29), trained from nothing on pages invented by us, where every point of every letter is known
(app\\parity\\letters). The finder cut letters out as loose things; one grown together with a hair, a flame or a beam of the same
tone is no loose thing and was lost. This looks at the page as a whole and says for every point: speech, drawn sound, or neither.

page(rgb)   -> two sheets 0..1, as large as the page. None when the model is not there or switched off (MT_CUTTER=0)
"""
from __future__ import annotations

import os
import threading

import cv2
import numpy as np

OVER = 96
_NET, _ONE = None, threading.Lock()


def _file():
    from .paths import model
    return os.environ.get("MT_CUTTER_FILE") or model("letters", "letters.onnx")


def on():
    return os.environ.get("MT_CUTTER", "1") != "0" and os.path.isfile(_file())


def let_go():
    global _NET
    _NET = None


def _steps(length, side):
    if length <= side:
        return [0]
    n = int(np.ceil((length - OVER) / (side - OVER)))
    return [int(v) for v in np.linspace(0, length - side, n).round()]


def page(rgb):
    global _NET
    if not on():
        return None
    SIDE = int(os.environ.get("MT_CUTTER_SIDE") or 768)      # 512 when less than 4 GB of the card may be used (run.py)
    with _ONE:
        if _NET is None or _NET[0] != SIDE:
            import mt_vulkan
            _NET = None
            _NET = SIDE, mt_vulkan.session(_file(), "letters (our own)", dims={"h": SIDE, "w": SIDE})
        net = _NET[1]
    H, W = rgb.shape[:2]
    gray = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2GRAY)
    f = 1.0 if 1100 <= H <= 1900 else 1500.0 / H              # letters as large as those it learned from
    if f != 1.0:
        gray = cv2.resize(gray, (int(round(W * f)), int(round(H * f))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    h, w = gray.shape
    wide = np.full((max(h, SIDE), max(w, SIDE)), 255, np.uint8)
    wide[:h, :w] = gray
    out, much = np.zeros((2,) + wide.shape, np.float32), np.zeros(wide.shape, np.float32)
    g = np.minimum(np.arange(SIDE) + 1, SIDE - np.arange(SIDE)).clip(1, OVER).astype(np.float32)
    says = np.minimum(g[:, None], g[None])                    # near the rim of a square it sees less: the neighbour counts more there
    for y in _steps(wide.shape[0], SIDE):
        for x in _steps(wide.shape[1], SIDE):
            at = np.s_[y:y + SIDE, x:x + SIDE]
            out[:, at[0], at[1]] += net.run(None, {"page": wide[at][None, None].astype(np.float32) / 255})[0][0] * says
            much[at] += says
    out = (out / much)[:, :h, :w]
    return out if f == 1.0 else np.stack([cv2.resize(q, (W, H), interpolation=cv2.INTER_LINEAR) for q in out])
