"""
mtengine.ours  -  the panels, by our own code
=============================================
Until 2026-12-25 a borrowed panel model did it; its licence did not allow it to be passed on. Here
lines.py does it, without any trained file. The bubbles: rooms.py.

meet(image)            in the first round every page of the book tells the distance between its panels
new_book()             the next book starts from nothing
Panels().find(...)     the panels in reading order, with their real shape
"""
from __future__ import annotations

import cv2
import numpy as np

_votes = []


def new_book():
    _votes.clear()


def meet(image):
    from . import frames
    _votes.append(frames.gap_votes(image))


def gaps():
    from . import frames
    return frames.usual_gaps(_votes)


def _gray(image):
    return cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[..., :3]), cv2.COLOR_RGB2GRAY)


class Area(tuple):
    """(x, y, w, h) as before, and the panel in its real shape: .panel"""


class Panels:
    def find(self, image, right_to_left=True, texts=()):
        from . import frames, lines
        from .panels import reading_order

        gray = _gray(image)
        f = lines.HIGH / gray.shape[0]
        found = [frames.Panel(own, tuple(int(round(v * f)) for v in (x1, y1, x2, y2)), f)
                 for x1, y1, x2, y2, own in lines.find(gray, texts, gaps())]
        order = reading_order([p.core for p in found], right_to_left)
        out = []
        for p in sorted(found, key=lambda p: order.index(p.core)):
            x1, y1, x2, y2 = p.box
            area = Area((int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
            area.panel = p
            out.append(area)
        return out
