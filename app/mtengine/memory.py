"""The memory of one book: what was read surely, to settle what was not.

The whole book is found and read first (round 1). Only sure readings get in here. Then what
stayed unclear is read again with more room and held against the memory (round 2), and again
while that settles something. Only then are lines joined to speeches, and only then does
anything go to the translator (the user's order, 2026-12-24).

A mistake in here would spread over the whole book, so the door is narrow: a text gets in
when the reader was sure of it (0.9), a word counts when two different texts say it.

Store keeps each page on disk after every round: after a power cut, or a stop, the book goes
on where it was.
"""
from __future__ import annotations

import mt_trouble
import collections
import hashlib
import os
import pickle
import re
import time
import zlib
from pathlib import Path

from .tails import _core, agreed

SURE = 0.9
UNCLEAR = 0.6            # below this a text would stay Japanese (mt_typeset.uncertain_region)
ROUNDS = 3
_TERM = re.compile(r"[一-龯々]{2,}|[ァ-ヺ][ァ-ヺー]{2,}")
_KANJI = re.compile(r"[一-龯々]")


def terms_of(text):
    """The words of a text worth remembering: names, places, titles. No sounds."""
    import mt_context
    return {t for t in _TERM.findall(text or "") if _KANJI.match(t) or not mt_context._just_sound(t, [text])}


def telling(text):
    """Letters enough that it cannot be a drawn sound that looks like something said elsewhere."""
    core = _core(text)
    return len(core) >= 3 and (len(_KANJI.findall(core)) >= 2 or bool(re.search("[ァ-ヺー]{4,}", core)))


class Memory:
    def __init__(self):
        self.terms = collections.Counter()       # word -> how many different texts say it
        self.said = {}                           # letters of a sure text -> the text

    def learn(self, text, sure):
        """A reading. Taken only when it is sure."""
        core = _core(text)
        if sure < SURE or len(core) < 2 or core in self.said:
            return False
        self.said[core] = text
        self.terms.update(terms_of(text))
        return True

    def knows(self, text):
        """Is every name and title in this text one the book surely has?"""
        words = terms_of(text)
        return bool(words) and all(self.terms[w] >= 2 for w in words)

    def is_term(self, text):
        """Nothing but a word the book surely has, with a small word after it at most. In 前田あい only
        the name was known: the rest was a heart the reader took for letters (book A, page 55)."""
        core = _core(text)
        return any(core == _core(w) or (core[:-1] == _core(w) and core[-1] in "のはがをもにとへや")
                   for w in terms_of(text) if self.terms[w] >= 2)

    def said_before(self, text):
        core = _core(text)
        return telling(text) and any(core in other for other in self.said)

    def settle(self, text, sure, again):
        """An unclear text and [(text, confidence)] of the second look -> (text, confidence) or None."""
        got = agreed(text, again)
        if got:
            return got
        every = [(text, sure), *again]
        for t, c in sorted(every, key=lambda q: -q[1]):
            if self.said_before(t):
                return t.strip(), max(0.8, c)
            same = [q for s, q in every if _core(s) == _core(t)]
            if len(same) >= 2 and (self.is_term(t) if c < UNCLEAR + 0.15 else self.knows(t)) and c >= 0.45:
                return t.strip(), max(0.75, c)
        return None

    def names(self):
        """The people of the book: their names on a sign are no sounds."""
        import mt_context
        lines = list(self.said.values())
        called = set(re.findall("([ァ-ヺー]{2,})(?:%s)" % mt_context.HONORIFICS, "\n".join(lines)))
        # of two letters (ネム) it is no term: called by it in three texts at least (2026-12-28, b 063)
        often = lambda n: len(n) == 2 and sum(bool(re.search("(?<![ァ-ヺー])%s(?![ァ-ヺー])" % n, t)) for t in lines) >= 3
        return {n for n in mt_context.page_names(lines)
                if self.terms[n] >= 2 or n in called or often(n) or not re.fullmatch("[ァ-ヺー]+", n)}

    def lines(self):
        """Every sure text that holds a word the book uses more than once, for the translator."""
        return [t for t in self.said.values() if any(self.terms[w] >= 2 for w in terms_of(t))]


def _version():
    """Changes with the program: pages read by an older one are read again."""
    here = Path(__file__).resolve().parent
    sums = hashlib.sha1()
    for path in sorted([*here.glob("*.py"), *here.parent.glob("mt_*.py")]):
        sums.update(path.name.encode())
        sums.update(path.read_bytes())
    return sums.digest()


class Store:
    """One small file for each page read, in cache/reading. Kept for 14 days, and never more
    than KEEP bytes of them (188 pages were 12 MB)."""

    KEEP = 400e6

    def __init__(self, settings, folder=None):
        root = Path(__file__).resolve().parents[2]
        self.folder = Path(folder or os.environ.get("MT_READ_DIR") or root / "cache" / "reading")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.salt = _version() + repr(settings).encode("utf-8")
        self.salt += b"our own panels"                    # what was read with the old panel model is read again
        have, room = [], self.KEEP
        for old in self.folder.glob("*.page*"):
            try:
                have.append((old.stat().st_mtime, old.stat().st_size, old))
            except OSError:
                pass
        for when, size, old in sorted(have, key=lambda x: -x[0]):
            room -= size
            if room < 0 or time.time() - when > 14 * 86400:
                try:
                    old.unlink()
                except OSError:
                    pass

    def key(self, rgb, name=""):
        """name: two empty pages look the same, and each has its own file."""
        sums = hashlib.sha1(self.salt + str(name).encode("utf-8", "replace"))
        sums.update(repr(rgb.shape).encode())
        sums.update(memoryview(rgb).cast("B") if rgb.flags["C_CONTIGUOUS"] else rgb.tobytes())
        return sums.hexdigest()

    def _path(self, key):
        return self.folder / (key + ".page")

    def save(self, key, page):
        path = self._path(key)
        new = path.with_suffix(".page%d" % os.getpid())
        new.write_bytes(zlib.compress(pickle.dumps(page, protocol=5), 1))
        os.replace(new, path)

    def load(self, key):
        try:
            return pickle.loads(zlib.decompress(self._path(key).read_bytes()))
        except FileNotFoundError:
            return None
        except Exception:                        # cut off by a power cut: read the page again
            mt_trouble.note()
            self.drop(key)
            return None

    def drop(self, key):
        try:
            self._path(key).unlink(missing_ok=True)
        except OSError:
            pass


class Page:
    """What is known of one page so far. step: found, read, joined; failed = the old way, page by page."""

    def __init__(self):
        self.step = "new"
        self.lines, self.added, self.faint, self.raw_mask = [], [], None, None
        self.units, self.whole, self.drawn, self.sounds = [], [], [], []
        self.again = {}                          # unit number -> its readings of the second look
        self.bubbles = None
        self.cut = None                          # alone.py: the letters alone on white, packed
        self.over = []                           # finder.py: (box, {"person", "scenery"}) of writing outside bubbles
        self.regions = []
        self.written = []                        # written.py: (text, box) of the user's own watermark
        self.faults = []                         # faults.py: (kind, what), what was put right here


def missing(units, regions, share=0.75):
    """Sure texts that got lost while lines were joined and split (page 43, 2026-12-24)."""
    lost = []
    boxes = [(tuple(int(v) for v in r.xyxy), collections.Counter(_core(r.text))) for r in regions]
    for u in units:
        core = collections.Counter(_core(u.text))
        if u.prob < 0.8 or sum(core.values()) < 3:
            continue
        x1, y1, x2, y2 = (int(v) for v in u.xyxy)
        have = collections.Counter()
        for (a, b, c, d), letters in boxes:
            if min(x2, c) > max(x1, a) and min(y2, d) > max(y1, b):
                have += letters
        if sum((core & have).values()) < share * sum(core.values()):
            lost.append(u)
    return lost


if __name__ == "__main__":
    from types import SimpleNamespace as NS
    import tempfile

    import numpy as np
    m = Memory()
    for t, c in (("実家に龍脈柱もあったしな", .97), ("龍脈柱は危険なものだ", .95), ("ネイトンは龍脈を知っているな", .99),
                 ("ネイトン？", .98), ("魔法帥団", .7), ("はぁはぁ", .99)):
        m.learn(t, c)
    ok = {"a text the reader was not sure of stays out": "魔法帥団" not in m.terms and len(m.said) == 5,
          "a word counts when two texts say it": m.terms["龍脈柱"] == 2 and m.terms["実家"] == 1,
          "a label the book says elsewhere": (m.settle("龍脈柱", .53, []) or ("",))[0] == "龍脈柱",
          "a name read twice, unsure, that the book knows": (m.settle("ネイトソ", .4, [("ネイトン", .5), ("ネイトン", .55)]) or ("",))[0] == "ネイトン",
          "...but not a word the book does not have": m.settle("ズイトン", .4, [("ズイトン", .5), ("ズイトン", .55)]) is None,
          "...and not what stands beside a known name": m.settle("ネイトンぁ", .3, [("ネイトンあい", .6), ("ネイトンあい", .55)]) is None,
          "a drawn sound is settled by nothing": m.settle("はぁ", .4, [("はぁ", .5), ("はあ", .4)]) is None,
          "the people of the book": m.names() == {"ネイトン"}}
    unit = lambda t, p, b: NS(text=t, prob=p, xyxy=b)
    ok["a line lost while joining is noticed"] = (
        [u.text for u in missing([unit("うちのお店で待ってて", .99, (0, 0, 50, 90)), unit("また明日ね", .9, (200, 0, 250, 90))],
                                 [unit("うちの", .9, (0, 0, 50, 30)), unit("また明日．．．", .9, (200, 0, 250, 90))])] == ["うちのお店で待ってて"])
    with tempfile.TemporaryDirectory() as folder:
        s = Store({"a": 1}, folder)
        rgb = np.zeros((8, 9, 3), np.uint8)
        k, page = s.key(rgb), Page()
        page.step = "read"
        s.save(k, page)
        ok["a page is there again after a restart"] = Store({"a": 1}, folder).load(k).step == "read"
        ok["other settings read it again"] = Store({"a": 2}, folder).key(rgb) != k
        s._path(k).write_bytes(b"cut off")
        ok["a page cut off by a power cut is read again"] = s.load(k) is None and not s._path(k).exists()
    for name, fine in ok.items():
        print("  PASS " if fine else "  FAIL ", name)
    print("ALL PASS" if all(ok.values()) else "FAILURES")
    raise SystemExit(0 if all(ok.values()) else 1)
