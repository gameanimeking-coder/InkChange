"""The fault list of one book: what cannot be right in what was read (the user's idea, 2026-12-25).

It lives beside the book's memory and only there: rounds.py asks it twice for every page, after
the whole book has been read and before anything is translated.

  before the lines are joined    stamps     the same print at the same place on page after page
                                 unread     a bubble whose text was given up: column by column
                                 word       one small letter in a bubble of its own that is a word
  after they are joined          aids       a reading aid that passes for a speech of its own
                                 inside     a text that lies in another text
                                 chorus     one word drawn all over a picture, read here and not there
                                 lone       a single letter in the artwork, a piece of a sound or a title
                                 dots       the dots of a speech that stayed beside it
                                 rest       a column of a bubble that the finder passed by
                                 slant      a word on a tilted sign that is not one clear row of letters

Each fault gets one remedy. What the remedy cannot settle stays as it is drawn: a guess that is
printed over the artwork is worse than Japanese. Every rule here says something that cannot be so
in print, none asks how sure is sure enough. A page keeps its list (Page.faults), so nothing is
lost in a power cut, and with the book it is gone.
"""
from __future__ import annotations

import mt_trouble
import collections
import re

import cv2
import numpy as np
from PIL import Image

from . import group
from .tails import _core, _join, _pieces

_KANA = re.compile("[ぁ-ゖァ-ヺー]+")
SAYS = {"stamp": "stamps of a web site or running titles", "unread": "bubbles read column by column",
        "aid": "reading aids", "inside": "texts inside another one", "chorus": "words drawn all over a picture", "slant": "words on tilted signs",
        "lone": "single letters of a sound or a title", "dots": "speeches that got their dots back", "word": "words of one letter",
        "rest": "speeches that got their last column back"}


def _box(r):
    return tuple(int(v) for v in r.xyxy)


def _letter(text, b):
    """How large its letters are, from the room they take."""
    return ((b[2] - b[0]) * (b[3] - b[1]) / max(1, len(re.sub(r"\s", "", text or "")))) ** 0.5


def _within(a, b):
    """How much of box a lies in box b, 0..1"""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def _size(b):
    return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


class Faults:
    def __init__(self):
        self.stamps = []                                   # boxes, in parts of the page
        self.found = collections.Counter()
        self._seen, self._pages = [], 0

    # -- the whole book -------------------------------------------------------

    def meet(self, page):
        """One page of the book, read: remember where its texts stand."""
        if page.raw_mask is None:
            return
        h, w = page.raw_mask.shape[:2]
        self._pages += 1
        self._seen += [(self._pages, tuple(v / s for v, s in zip(_box(u), (w, h, w, h)))) for u in page.units]

    def know_stamps(self):
        """What stands at the same place, in the same size, on every fourth page or more is no
        speech: the name of the site a book comes from, the title at the edge."""
        need, near = max(5, self._pages / 4.0), lambda a, b: max(abs(p - q) for p, q in zip(a, b)) < 0.012
        left = list(self._seen)
        self._seen = []
        while left:
            box = left[0][1]
            same = [q for q in left if near(q[1], box)]
            left = [q for q in left if not near(q[1], box)]
            if len({n for n, _b in same}) >= need:
                self.stamps.append(tuple(float(np.median([b[k] for _n, b in same])) for k in range(4)))

    def say(self, log):
        if self.found:
            log("The book's fault list: " + ", ".join("%d %s" % (n, SAYS[k]) for k, n in self.found.most_common()))

    def _note(self, page, kind, what, log):
        page.faults.append((kind, what))
        log("fault list: %s: %s" % (SAYS[kind], what))

    # -- before the lines are joined ------------------------------------------

    def units(self, image, page, reader, log=lambda s: None):
        import mt_bubbles

        mt_bubbles.recall(image, page.bubbles)
        h, w = image.shape[:2]
        stamps = [tuple(v * s for v, s in zip(b, (w, h, w, h))) for b in self.stamps]
        keep = []
        for u in page.units:
            b = _box(u)
            # a large sign behind the stamp is no stamp: it went with it (2026-12-27)
            if any(_within(b, s) > 0.7 or _within(s, b) > 0.7 and _size(b) < 4 * _size(s) for s in stamps):
                self._note(page, "stamp", " ".join(u.text.split()), log)
            else:
                keep.append(u)
        page.units[:] = keep
        self._unread(image, page, reader, log)
        self._word(image, page, reader, log)

    def _unread(self, image, page, reader, log):
        """A bubble was read as a whole, unsurely, and left in Japanese. The reader sees every
        cut-out as a small square: 14 letters in three columns with reading aids between them are
        too much at once (magic: 0.54, column by column 0.9)."""
        import mt_bubbles

        from . import bubbletext, ruby
        from .read import no_text_of

        det = mt_bubbles.detect(image)
        jobs = []
        for d in list(page.drawn):
            if not isinstance(d, dict) or len(re.findall("[一-龯]", str(d.get("text") or ""))) < 2:
                continue
            b = tuple(int(v) for v in d["box"])
            place = next((q for q in (det or {}).get("units", ()) if q is not None
                          and _within(b, (q[1], q[2], q[1] + q[0].shape[1], q[2] + q[0].shape[0])) > 0.9), None)
            if place is None or any(_within(_box(u), b) > 0.5 for u in page.units):
                continue
            got = bubbletext._whole(image, place)
            if got is None:
                continue
            box, ink = got
            _crop, small = ruby.hide(image, box, ink)
            strokes = np.asarray(ink[0], bool) & ~(np.zeros(ink[0].shape, bool) if small is None else np.asarray(small, bool))
            alone = np.full(image.shape[:2] + (3,), 255, np.uint8)
            part = cv2.dilate(strokes.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            at = np.s_[ink[2]:ink[2] + part.shape[0], ink[1]:ink[1] + part.shape[1]]
            alone[at][part] = image[at][..., :3][part]
            rows = _columns(strokes, ruby.columns(strokes, True))
            cuts = [_pieces(alone, (q[0] + ink[1] - 2, q[1] + ink[2] - 2, q[2] + ink[1] + 2, q[3] + ink[2] + 2)) for q in rows]
            if cuts and all(cuts):
                jobs.append((d, box, ink, [p for c in cuts for p in c]))
        for d, box, ink, crops in jobs:
            text, sure = [], []
            for k in range(0, len(crops), 8):
                t, c = reader.baberu.read_batch([Image.fromarray(np.ascontiguousarray(p)) for p in crops[k:k + 8]], with_confidence=True)
                text += [x.strip() for x in t]
                sure += [float(x) for x in c]
            said = "".join(text)
            import difflib
            like = difflib.SequenceMatcher(None, _core(said), _core(d["text"])).ratio()
            # two different looks that say the same are a reading, however unsure each of them
            # was: scribbles say something else every time (tails.verdict)
            twice = _core(said) == _core(d["text"]) and len(_core(said)) >= 3
            if no_text_of(said) or not (twice or min(sure) >= 0.85 or min(sure) >= 0.6 and like >= 0.6):
                log("fault list: still unread: %s (%.2f)" % (said, min(sure)))
                continue
            u = bubbletext._unit(image, box, said, ink)
            u.prob = max(0.8, min(sure))
            page.units.append(u)
            page.whole.append((box, said, ink))
            page.drawn[:] = [x for x in page.drawn if x is not d]
            self._note(page, "unread", "%s -> %s (%.2f)" % (d["text"], said, min(sure)), log)

    def _word(self, image, page, reader, log):
        """で (so) alone in a small bubble: too little ink to be looked at, so it stayed Japanese."""
        import mt_bubbles

        from . import bubbletext

        det = mt_bubbles.detect(image)
        homes = [_letter(u.text, _box(u)) for u in page.units if det and mt_bubbles.unit_of(_box(u), det) is not None]
        if not homes:
            return
        usual, jobs = float(np.median(homes)), []
        busy = {mt_bubbles.unit_of(_box(u), det) for u in page.units}
        for k, place in enumerate(det["units"]):
            if place is None or k in busy:
                continue
            ink, x0, y0, _inside = bubbletext._ink(image, place)
            ys, xs = np.nonzero(ink)
            if len(ys) < 25:
                continue
            b = (x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1)
            if 0.5 * usual < max(b[2] - b[0], b[3] - b[1]) < 1.7 * usual and not any(_within(b, _box(u)) > 0.3 for u in page.units):
                jobs.append((b, (ink, x0, y0)))
        if not jobs:
            return
        h, w = image.shape[:2]
        views = [Image.fromarray(np.ascontiguousarray(image[max(0, b[1] - p):min(h, b[3] + p), max(0, b[0] - p):min(w, b[2] + p), :3]))
                 for b, _i in jobs for p in (5, 9, 14)]
        texts, sure = reader.baberu.read_batch(views, with_confidence=True)
        for k, (b, ink) in enumerate(jobs):
            said = {t.strip() for t in texts[3 * k:3 * k + 3]}
            if len(said) == 1 and said <= _WORDS and min(float(c) for c in sure[3 * k:3 * k + 3]) >= 0.8:
                text = said.pop()
                page.units.append(bubbletext._unit(image, b, text, ink))
                page.whole.append((b, text, ink))
                self._note(page, "word", text, log)

    # -- after they are joined ------------------------------------------------

    def regions(self, image, page, log=lambda s: None, reader=None):
        import mt_bubbles
        import mt_slant

        from . import sounds

        det = mt_bubbles.detect(image)
        home = {id(r): mt_bubbles.bubble_of(_box(r), det) if det else None for r in page.regions}
        gone = set()

        def leave(r, kind, what, drawn=True):
            if id(r) not in gone:
                gone.add(id(r))
                self._note(page, kind, what, log)
                if drawn:
                    sounds.note(page.drawn, r)
        sure = lambda r: float(getattr(r, "_mt_prob", 1.0))
        regions = [r for r in page.regions if _core(r.text)]
        for r in regions:
            b, text = _box(r), r.text.strip()
            for q in regions:
                e = _box(q)
                if q is r or id(q) in gone:
                    continue
                # てんしゃ right beside 転写 where no bubble was found: one narrow column that touches it (2026-12-28)
                a, t = _letter(text, b), _letter(q.text, e)
                if (home[id(r)] is None or home[id(q)] is None) and (
                        len(text) >= 2 and _KANA.fullmatch(text) and re.search("[一-龯]", q.text) and a < 0.5 * t and b[2] - b[0] < 0.75 * t
                        and b[3] - b[1] > b[2] - b[0] and b[1] > e[1] - 0.3 * t and b[3] < e[3] + 0.3 * t
                        and b[2] > e[0] and b[0] < e[2] + 0.35 * t):
                    q._mt_ruby = [*getattr(q, "_mt_ruby", ()), *r.lines]
                    leave(r, "aid", "%s of %s" % (text, q.text), drawn=False)
                    break
                # the same above a row: だい over 第69話
                if (len(text) >= 2 and _KANA.fullmatch(text) and re.search("[一-龯]", q.text) and e[2] - e[0] > 1.3 * (e[3] - e[1]) and a < 0.5 * t
                        and b[3] - b[1] < 0.6 * t and b[0] > e[0] - 0.3 * t and b[2] < e[2] + 0.3 * t and b[1] < e[1] + 0.2 * t and b[3] > e[1] - 0.5 * t):
                    q._mt_ruby = [*getattr(q, "_mt_ruby", ()), *r.lines]
                    leave(r, "aid", "%s of %s" % (text, q.text), drawn=False)
                    break
                if home[id(r)] is not None and home[id(r)] == home[id(q)]:
                    # テ, イ, ム beside 契約: letters a quarter as large, along the same column
                    a, t = _letter(text, b), _letter(q.text, e)
                    if (_KANA.fullmatch(text) and re.search("[一-龯]", q.text) and a < 0.62 * t and b[1] > e[1] - 0.5 * t
                            and b[3] < e[3] + 0.5 * t and e[0] < (b[0] + b[2]) / 2 < e[2] + t):
                        q._mt_ruby = [*getattr(q, "_mt_ruby", ()), *r.lines]
                        leave(r, "aid", "%s of %s" % (text, q.text), drawn=False)
                        break
                    if sure(q) < 0.6 and _letter("", e) > _letter("", b) and _within(b, e) > 0.95:
                        if sure(r) >= 0.9 and len(_core(text)) > len(_core(q.text)):      # レ (0.5) threw out two speeches
                            leave(q, "inside", q.text)
                            continue
                        leave(r, "inside", "%s of %s" % (text, q.text))      # that one stays as drawn, and this is a piece of it
                        break
                elif home[id(r)] is None and home[id(q)] is None and _letter("", e) > _letter("", b) and _within(b, e) > 0.6:
                    if _core(text) in _core(q.text):
                        leave(r, "inside", "%s of %s" % (text, q.text), drawn=False)
                        break
                    if sure(q) < 0.9:              # two texts jumbled in one box, or a drawing
                        leave(q, "inside", q.text)
                        if sure(q) < 0.6 and not (sure(r) >= 0.9 and len(_core(text)) >= 4):
                            leave(r, "inside", text)
                            break
        free = [r for r in regions if home[id(r)] is None and id(r) not in gone]
        same = collections.defaultdict(list)
        for r in free:
            same[_word(r.text)].append(r)
        for word, those in same.items():
            left = [r for r in page.regions if id(r) in gone and _word(r.text) == word] + [r for r in those if sure(r) < 0.6]
            if word and len(those) + len(left) >= 4 and left:
                for r in those:
                    leave(r, "chorus", r.text)
        for r in self._all_round(free, page):
            leave(r, "chorus", r.text)
        for r in free:
            b, size = _box(r), 1.5 * _letter(r.text, _box(r))
            wide = (b[0] - size, b[1] - size, b[2] + size, b[3] + size)
            if len(r.text.strip()) == 1 and (_KANA.fullmatch(r.text.strip()) or any(      # 本 of a title that stays
                    q is not r and sure(q) < 0.6 and home[id(q)] is None and min(wide[2], _box(q)[2]) > max(wide[0], _box(q)[0])
                    and min(wide[3], _box(q)[3]) > max(wide[1], _box(q)[1]) for q in page.regions)):
                leave(r, "lone", r.text)
        # straight letters across a tilted button took its frame with them (d 120): these are written aslant (mt_slant)
        columns = [u for u in page.units if len(getattr(u, "members", None) or ()) > 1
                   and sum(_size(_box(m)) for m in u.members if _box(m)[3] - _box(m)[1] > 1.5 * (_box(m)[2] - _box(m)[0]))
                   > 0.8 * sum(_size(_box(m)) for m in u.members)]
        gray = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_RGB2GRAY)
        for r in regions:
            b = _box(r)
            if home[id(r)] is not None and not mt_bubbles.is_sign(home[id(r)], det):       # a speech is never left
                continue
            if any(_within(_box(u), b) > 0.8 for u in columns):
                continue                             # three columns are wider than tall too, and no sideways line
            if b[2] - b[0] > 1.1 * (b[3] - b[1]) > 20 and len(_core(r.text)) <= 24:
                lean = group.lean(gray, b)
                if abs(lean) >= 5 and mt_slant.look(image, b, lean) is not None:
                    r._mt_slant = lean
                elif abs(lean) >= 5 and len(_core(r.text)) <= 10:
                    leave(r, "slant", r.text)
        # the reading aids of what stays Japanese stay with it (283: ぶんたん over 家事分担)
        stays = [(d.get("text") or "", tuple(int(v) for v in d["box"])) for d in page.drawn if isinstance(d, dict) and d.get("box") is not None]
        for r in regions:
            b, text = _box(r), r.text.strip()
            if id(r) not in gone and home[id(r)] is None and len(text) >= 2 and _KANA.fullmatch(text) and any(
                    re.search("[一-龯]", t) and len(_core(t)) >= 4 and _within(b, e) > 0.8 and _letter(text, b) < 0.6 * _letter(t, e) for t, e in stays):
                leave(r, "aid", text)
        page.regions[:] = [r for r in page.regions if id(r) not in gone]
        if det:
            self._dots(image, page, det, log)
            if reader is not None:
                self._rest(image, page, det, reader, log)

    @staticmethod
    def _all_round(free, page):
        """お肉 and にく a dozen times round a face: joined by chance to お肉にく and おにく they were no longer one word, and
        their English lay across the face (d 132). -> texts made of nothing but short words that are drawn again and again"""
        text = {id(r): _core(r.text) for r in free}
        short = [r for r in free if 2 <= len(text[id(r)]) <= 8]
        every = [text[id(r)] for r in short] + [_core(str(d.get("text") if isinstance(d, dict) else d)) for d in page.drawn]
        count = collections.Counter(w for t in every for k in (2, 3) for w in {t[i:i + k] for i in range(len(t) - k + 1)} for _n in range(t.count(w)))
        often = [w for w, n in count.items() if n >= 3]
        if not often:
            return []

        def covered(t):
            on = np.zeros(len(t), bool)
            for w in often:
                i = t.find(w)
                while i >= 0:
                    on[i:i + len(w)] = True
                    i = t.find(w, i + 1)
            return on.mean() >= 0.6
        those = [r for r in short if covered(text[id(r)])]
        return those if len(those) >= 3 and sum(len(text[id(r)]) for r in those) >= 8 else []

    def _dots(self, image, page, det, log):
        """……よかった: the finder marks letters, not the dots beside them. They stayed, and the
        English was written across them."""
        import mt_bubbles

        from . import bubbletext

        home = {id(r): mt_bubbles.unit_of(_box(r), det) for r in page.regions}
        gray = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_RGB2GRAY)
        for r in page.regions:
            place = home.get(id(r))
            if place is None or not _core(r.text) or re.search("[．…・.]{2}", r.text):
                continue
            if sum(home.get(id(q)) == place for q in page.regions) != 1:
                continue
            b = _box(r)
            ink, x0, y0, _inside = bubbletext._ink(image, det["units"][place])
            letter = _letter(r.text, b)
            n, _lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
            rest = sorted(((int(x) + x0, int(y) + y0, int(x + w) + x0, int(y + h) + y0, int(a)) for x, y, w, h, a in st[1:n] if a >= 4),
                          key=lambda q: q[1])
            rest = [q for q in rest if _within(q, (b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3)) < 0.5]
            if not _is_ellipsis(rest, letter) or not (-0.3 * letter < rest[0][0] - b[2] < letter
                                                       or -0.3 * letter < b[0] - rest[0][2] < letter):
                continue
            first = rest[0][0] > (b[0] + b[2]) / 2                       # to the right = said before it
            rest = [q[:4] for q in rest]
            _join(r, rest, gray < 130, page.raw_mask)
            r.text = "．．．" + r.text.strip() if first else r.text.strip() + "．．．"
            self._note(page, "dots", r.text, log)


    def _rest(self, image, page, det, reader, log):
        """叶えてあげたい / けど……: the finder passed the last column by, and it stayed beside the
        English. Only what no text of the page covers is read, alone, as one column. (The bubble
        read as a whole brought scraps of the one beside it in nine of ten places.)"""
        import mt_bubbles

        from . import bubbletext
        from .read import no_text_of

        home = {id(r): mt_bubbles.unit_of(_box(r), det) for r in page.regions}
        jobs = []
        for r in page.regions:
            place, b, size = home[id(r)], _box(r), _letter(r.text, _box(r))
            if place is None or len(_core(r.text)) < 3 or sum(h == place for h in home.values()) != 1:
                continue
            ink, x0, y0, _inside = bubbletext._ink(image, det["units"][place])
            left = np.array(ink, bool)
            for q in page.regions:                         # with the reading aids at its right
                e, a = _box(q), 0.6 * _letter(q.text, _box(q))
                left[max(0, int(e[1] - 4) - y0):max(0, e[3] + 4 - y0), max(0, e[0] - 4 - x0):max(0, int(e[2] + a) - x0)] = False
            n, lab, st, _ = cv2.connectedComponentsWithStats(left.astype(np.uint8), connectivity=8)
            good = [k for k in range(1, n) if 0.03 * size < max(st[k][2], st[k][3]) < 1.4 * size and st[k][4] >= 4]
            large = [k for k in good if max(st[k][2], st[k][3]) > 0.4 * size]
            if not large:
                continue
            x1 = min(int(st[k][0]) for k in large) - 3
            x2 = max(int(st[k][0] + st[k][2]) for k in large) + 3
            col = [k for k in good if x1 <= st[k][0] and st[k][0] + st[k][2] <= x2]
            y1, y2 = min(int(st[k][1]) for k in col), max(int(st[k][1] + st[k][3]) for k in col)
            own = max(max(st[k][2], st[k][3]) for k in large)      # its own letters: a shout beside it is larger
            if x2 - x1 > 1.7 * size or y2 - y1 < 1.6 * own:
                continue                                   # no column of two letters or more
            c = (x1 + x0, y1 + y0, x2 + x0, y2 + y0)
            if not (0 <= b[0] - c[2] + 0.4 * size < 1.6 * size or 0 <= c[0] - b[2] + 0.4 * size < 1.6 * size):
                continue
            full = np.zeros(image.shape[:2], bool)
            full[y0:y0 + left.shape[0], x0:x0 + left.shape[1]] = np.isin(lab, col)
            jobs.append((r, c, full))
        for r, c, full in jobs:
            views = []
            for p in (6, 12):
                q = (max(0, c[0] - p), max(0, c[1] - p), min(image.shape[1], c[2] + p), min(image.shape[0], c[3] + p))
                alone = np.full((q[3] - q[1], q[2] - q[0], 3), 255, np.uint8)
                near = cv2.dilate(full[q[1]:q[3], q[0]:q[2]].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                alone[near] = image[q[1]:q[3], q[0]:q[2], :3][near]
                views.append(Image.fromarray(alone))
            texts, sure = reader.baberu.read_batch(views, with_confidence=True)
            text = texts[0].strip()
            if _core(texts[0]) != _core(texts[1]) or len(_core(text)) < 2 or min(float(v) for v in sure) < 0.85 or no_text_of(text):
                continue
            b = _box(r)
            self._note(page, "rest", "%s + %s (%.2f)" % (r.text, text, min(float(v) for v in sure)), log)
            _join(r, [tuple(int(v) for v in c)], full, page.raw_mask)
            page.raw_mask[full] = 255
            r.text = r.text.strip() + text if c[0] < b[0] else text + r.text.strip()


# What one letter in a bubble of its own can say. Any other is a sound or cut off.
_WORDS = {"で"}


def _columns(ink, found):
    """The columns of a bubble from right to left, each from its first letter to its last. The
    layout of the reading aids is careful and leaves letters out: only its left and right count."""
    spans = []
    for x1, _t, x2, _b, *_ in sorted(found):
        if spans and x1 < spans[-1][1] - 0.3 * min(x2 - x1, spans[-1][1] - spans[-1][0]):
            spans[-1][1] = max(x2, spans[-1][1])
        else:
            spans.append([x1, x2])
    out = []
    for x1, x2 in reversed(spans):
        rows = np.flatnonzero(ink[:, max(0, x1):x2].any(axis=1))
        if len(rows):
            out.append((x1, int(rows[0]), x2, int(rows[-1]) + 1))
    return out


def _is_ellipsis(dots, letter):
    """Three round dots or more, alike, one under the other, closer than letters stand. Not the
    dotted outline of a thought (13) and not crumbs of reading aids (107)."""
    if len(dots) < 3:
        return False
    w, h, area = (np.array(v, float) for v in zip(*((q[2] - q[0], q[3] - q[1], q[4]) for q in dots)))
    mid, step = np.array([(q[0] + q[2]) / 2 for q in dots]), np.diff([(q[1] + q[3]) / 2 for q in dots])
    return bool(max(w.max(), h.max()) <= 0.3 * letter and max(w.max(), h.max()) <= 1.7 * min(w.min(), h.min())
                and (area >= 0.55 * w * h).all() and np.ptp(mid) <= 0.12 * letter
                and 0 < step.min() and step.max() <= min(0.6 * letter, 1.5 * step.min()))


def _word(text):
    """The word that is said over and over: にく, お肉, にく肉 and お肉お肉 are all にく."""
    try:
        import mt_context
        said = "".join((getattr(w.feature, "kana", None) or w.surface) for w in mt_context._tag(_core(text)))
    except Exception:
        mt_trouble.note()
        return ""
    said = "".join(chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c for c in said)
    m = re.fullmatch(r"(?:お?(.{2,4}?))(?:お?\1)*", said)
    return m[1] if m else ""
