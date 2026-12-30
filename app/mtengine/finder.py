"""
mtengine.finder  -  our own text finder
=========================================================================
texts.py finds places by the line method on the redrawn page, eye.py says which of them are letters and
what lies behind them. Here both answer in the way the app has always asked:

    detect(image, ...) -> (lines, letters)
        lines     types.TextLine, columns and rows for the reader
        letters   the map for the eraser: 255 = a point of a letter. Exact points, with the small reading
                  aids beside a column; nothing of what the judge called a drawing
    .loose_lines, .faint_lines    doubtful places, offered like the old one's more sensitive passes
    .over         [(box, {"person", "scenery"})] for all writing outside bubbles, the set empty over paper
"""
from __future__ import annotations

import mt_trouble
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import eye, ours, texts

FILES = ("qic.gguf", "qic_eyes.gguf", "qic_page.onnx")


def missing():
    """The files of the judge QIC that are not there"""
    from . import paths
    return [n for n in FILES if not os.path.isfile(paths.model("judge", n))]


SEEN = 2.3                                           # texts.again: the eyes must see that much on the letters themselves
NEAR = -2.0                                          # so little below the limit: offered as faint


class Finder:
    def __init__(self, log=lambda s: None):
        gone = missing()
        if gone:
            raise FileNotFoundError("the text finder's files are missing in models\\judge: %s. Please install InkChange again, with its models." % ", ".join(gone))
        self.judge, self.log = eye.Judge(), log
        self.loose_lines, self.faint_lines, self.over, self.cut = [], [], [], None
        self.next = None                             # gives the page after this one (rounds.py), or None
        self._ready = None                           # (its key, what was worked out for it ahead)
        self._side = ThreadPoolExecutor(1)

    @staticmethod
    def _by_lines(rgb):
        """All but the judge's last word: the bubbles, the page redrawn from its lines, what the eyes see on it, and
        the places. None of the first three waits for another"""
        import mt_bubbles
        with ThreadPoolExecutor(2) as z:
            drawn = z.submit(lambda: texts.redrawn(ours._gray(rgb)))
            page = z.submit(eye.Page, rgb)
            found = mt_bubbles.detect(rgb)
            page = page.result()
            sees = page.letters(rgb.shape)
            found = texts.only_bubbles(found, ours._gray(rgb), sees)
            return found, page, texts.find(rgb, found, drawn.result(), sees)

    def _look_ahead(self):
        """While QIC judges this page, the next one is made ready for it"""
        give, self.next = self.next, None
        if give is None:
            return

        def work():
            rgb = give()
            if rgb is None:
                return None
            rgb = np.ascontiguousarray(np.asarray(rgb)[..., :3].astype(np.uint8))
            ours.meet(rgb)
            import mt_bubbles
            return mt_bubbles._key(rgb), self._by_lines(rgb)
        self._ready = self._side.submit(work)

    def prepared(self, rgb):
        """What was worked out ahead for this page, or None"""
        if self._ready is None:
            return None
        import mt_bubbles
        try:
            got = self._ready.result()
        except Exception:                            # its turn comes, and then it is said what is wrong
            mt_trouble.note()
            got = None
        if got is None or got[0] != mt_bubbles._key(rgb):
            return None
        return got[1]

    def rest(self):
        """The book's pages are found: the judge's helper goes (1 GB on the card) and the letter cutter (0.8 GB, back in a
        second), all else stays for the next book"""
        from . import cutter
        cutter.let_go()
        twin, self.judge.twin = self.judge.twin, None
        if twin:
            twin.stop()

    def close(self):
        self.next = None
        self._side.shutdown(wait=True)
        self.judge.stop()
        eye.let_go()
        from . import cutter
        cutter.let_go()

    def _ahead(self):
        try:
            self.judge.start()
        except Exception:                            # said when its turn comes
            mt_trouble.note()
            pass

    def detect(self, image, size=0, text_threshold=0, box_threshold=0, unclip_ratio=0, loose=None, faint=()):
        import mt_bubbles
        rgb = np.ascontiguousarray(np.asarray(image)[..., :3].astype(np.uint8))
        with ThreadPoolExecutor(1) as z:             # meanwhile QIC starts
            z.submit(self._ahead)
            found, page, got = self.prepared(rgb) or self._by_lines(rgb)
        mt_bubbles.recall(rgb, found)
        self._look_ahead()
        main, aids = [q for q in got["lines"] if not q.aid], [q for q in got["lines"] if q.aid]
        kept = eye.sort(self.judge, rgb, main, sure=lambda q: q.where == "bubble" and q["score"] > 3 and q["seen"] > 0, log=self.log, page=page, cut=got.get("cut"))
        if os.environ.get("MT_AGAIN", "1") != "0":   # where the eyes still see writing, once more
            more = [q for q in texts.again(got, kept) if q["seen"] >= SEEN]       # scraps beside letters are only warm from them
            kept = kept + [q for q in eye.sort(self.judge, rgb, more, log=self.log, page=page) if q["letters"] >= 1]
            main = main + more
        self.judge.pages += 1
        ids = {id(q) for q in kept}
        near = [q for q in main if id(q) not in ids and q.get("letters", -99) > NEAR]
        self.over = [(q.box, q["over"]) for q in kept if q.get("over") is not None]
        self.loose_lines, self.cut = [], got.get("cut")
        self.faint_lines = [texts.for_reader(near, rgb.shape) for _ in faint]
        return texts.for_reader(kept, rgb.shape), self._letters(got["owner"], kept, aids, rgb)

    @staticmethod
    def _letters(owner, kept, aids, rgb):
        """The points of the letters that are kept, with the reading aids that stand beside them. Each line
        brings only its own: a wedge of paper beside it, taken for a white letter and thrown out by the
        judge, took a bubble's outline and the panel's frame with it"""
        z = np.zeros(owner.shape, np.uint8)
        on = np.zeros(owner.shape, bool)
        for q in kept:
            p = max(2, int(0.2 * q.size))
            x1, y1, x2, y2 = q.box
            at = np.s_[max(0, y1 - p):y2 + p, max(0, x1 - p):x2 + p]
            z[at] = 1
            own = owner[at] == q.group
            on[at] |= own
            if q.where == "free" and not q.get("corners"):
                on[at] |= _on_plain_ground(rgb[at], own)
        for a in aids:
            x1, y1, x2, y2 = a.box
            g = int(max(4, 1.2 * a.size))
            if z[max(0, y1 - 2):y2 + 2, max(0, x1 - g):x2 + g].any():
                at = np.s_[max(0, y1 - 2):y2 + 2, max(0, x1 - 2):x2 + 2]
                on[at] |= owner[at] == a.group
        # the soft edge of a letter belongs to it
        return cv2.dilate(on.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))


def _on_plain_ground(part, own):
    """Beside a text outside the bubbles the redrawn page loses a stroke here and there. Where the ground is one
    even tone, all that differs from it and touches or is as near as a stroke of the letters found is letter too"""
    if own.sum() < 20:
        return own
    near = cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ground = part[~near].reshape(-1, 3).astype(np.int16)
    if len(ground) < 50:
        return own
    tone = np.median(ground, axis=0)
    ink = np.median(part[own].reshape(-1, 3).astype(np.int16), axis=0)
    far = np.abs(part.astype(np.int16) - tone).max(axis=2)
    if np.abs(ink - tone).max() < 80 or (np.abs(ground - tone).max(axis=1) < 30).mean() < 0.6:
        return own
    like = (far > 60) & (np.abs(part.astype(np.int16) - ink).max(axis=2) < 110)
    n, lab, st, _ = cv2.connectedComponentsWithStats(like.astype(np.uint8), connectivity=8)
    h, w = own.shape
    edge = np.zeros(n, bool)                         # what goes on out of the column is no letter of it
    for line in (lab[0], lab[-1], lab[:, 0], lab[:, -1]):
        edge[line] = True
    edge[0] = True
    size = np.maximum(st[:, 2], st[:, 3])
    return own | (~edge & (size <= 1.4 * min(h, w)))[lab]
