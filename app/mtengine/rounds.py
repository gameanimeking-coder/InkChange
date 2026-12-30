"""The whole book is read before anything is translated (the user's order, 2026-12-24).

  1. find     the text on every page
     read     it; what is sure goes into the book's memory (memory.py)
  2. again    what stayed unclear is read again with more room and held against the memory,
              for as long as that settles something, three rounds at most
  3. join     the lines to speeches, now that the reading is settled, and look that
              no sure line got lost on the way. Before and after it the fault list
              (faults.py) looks for what cannot be right, and puts it right
  then run.py translates, erases and letters page by page.

Each kind of model is loaded once for a round instead of once for every page. Every page is
kept on disk after each round (memory.Store), so nothing is read twice after a power cut.
"""
from __future__ import annotations

import os

import mt_trouble

from . import tails
from .faults import Faults
from .memory import ROUNDS, UNCLEAR, Memory, Page, Store


def settings(engine):
    """What a reading depends on: other settings read the book again."""
    skip = {"MT_STOP_FILE", "MT_RESULT_DIR", "MT_PERF", "MT_PERF_GB", "MT_PERF_RAM", "MT_PAINTER_SIZES", "MT_JUDGE_TWIN", "MT_OCR_BATCH", "MT_READ_DIR", "MT_TS_DUMP", "MT_TS_DUMP_GOES_ON",
            # only how the English is drawn and saved: a new letter size read the whole book again
            "MT_FILL", "MT_MIN_FONT", "MT_TS_UPPER", "MT_TS_SCALE", "MT_TS_MIN_FONT", "MT_TS_FIXED", "MT_TS_OFFSET",
            "MT_TS_SHRINK", "MT_TS_GROW", "MT_TS_NOWM", "MT_TYPESET", "MT_LOSSLESS_WEBP", "MT_CARD"}
    import mt_baberu
    ours = "our finder, our reader" if mt_baberu.MODEL_DIR == mt_baberu.OURS else "our finder"
    return (engine.config["detector"], ours, engine.target_lang, bool(os.environ.get("MT_TS_DUMP", "").strip()),
            sorted((k, v) for k, v in os.environ.items() if k.startswith("MT_") and k not in skip))


def name_of(job):
    return getattr(getattr(job, "source", None), "name", "") or str(job)


def unclear(units):
    """The numbers of the texts to read once more."""
    return [i for i, u in enumerate(units) if u.prob < UNCLEAR and len(tails._core(u.text)) >= 2]


class Book:
    def __init__(self, engine, load, store=None):
        self.engine, self.load = engine, load              # load(job) -> the picture, or None
        self.store = store or Store(settings(engine))
        self.memory = Memory()
        self.faults = Faults()                             # this book's, like the memory
        self.ready = set()                                 # pages finished and saved
        self.english = {}                                  # file of a page -> its texts, translated (translate())
        self.keys, self.better = {}, {}                    # job -> its file; file -> {unit: (text, prob)}
        self.people = set()
        self.marks = []                                    # stamps.py: names of web sites on the pages
        self.now = None                                    # the file of the page being worked on

    def _each(self, jobs, name, step, work):
        """work(picture, page) for each page that stands at `step`; the page is saved after it."""
        engine = self.engine
        for n, job in enumerate(jobs, 1):
            page = self.store.load(self.keys[job]) if job in self.keys else None
            if job in self.keys and (page is None or page.step != step):
                continue
            picture = self.load(job)
            if picture is None:
                continue                                   # unreadable: said when its turn comes
            if job not in self.keys:
                self.keys[job] = self.store.key(picture, name_of(job))
                page = self.store.load(self.keys[job])
                if page is not None:
                    continue                               # read before the power went out
                page = Page()
            engine.log.info("Reading the book (%s): %d of %d" % (name, n, len(jobs)))
            self.now = self.keys[job]
            mt_trouble.PAGE = str(name_of(job))
            if step == "new":
                after = jobs[n] if n < len(jobs) else None
                engine.next_picture = (lambda j: lambda: self.load(j))(after) if after is not None and after not in self.keys else None
            if not engine.guarded(lambda: work(picture, page)):
                page = Page()                              # this one goes the old way, by itself
                page.step = "failed"
                if engine.gpu_broken and engine.pages_read:
                    raise engine.reset                     # a fresh start may well manage it
            self.store.save(self.keys[job], page)
            if engine.gpu_broken:
                raise engine.reset
            engine.pages_read += 1

    def _pages(self, jobs):
        for job in jobs:
            page = self.store.load(self.keys[job]) if job in self.keys else None
            if page is not None and page.step != "failed":
                yield job, page

    def read(self, jobs, done=()):
        """Everything before the translation. -> self, with the memory filled.
        done: pages finished before the power went out. They are not read again, but what
        they said is still in the memory, or the rest of the book would know less."""
        from . import ours

        engine = self.engine
        ours.new_book()
        jobs = list(jobs)
        for job in done if jobs else ():
            picture = self.load(job)
            key = None if picture is None else self.store.key(picture, name_of(job))
            page = self.store.load(key) if key else None
            if page is not None and page.step != "failed":
                self.keys[job] = key
                self.ready.add(job)
        engine.keep = {"detector"}
        engine.release("inpainter")                        # of the book before this one
        self._each(jobs, "finding the text", "new", engine.find_text)
        engine.keep = {"reader", "panel_finder"}
        engine.release("detector")
        if hasattr(engine.__dict__.get("detector"), "rest"):
            engine.detector.rest()
        self._each(jobs, "reading it", "found", engine.read_text)
        self._second(jobs)
        self._each(jobs, "joining the lines", "read", self._join)
        for _job, page in self._pages(jobs):
            self.faults.found.update(kind for kind, _what in page.faults)
        self.faults.say(engine.log.info)
        engine.keep = set()
        engine.release("reader", "panel_finder", "detector")
        return self

    def _read_line(self, picture):
        """What the reader makes of one clean line of print."""
        import numpy as np

        from .types import TextLine

        h, w = picture.shape[:2]
        g = h // 4
        units = self.engine.reader.read(picture, [TextLine(np.array([[g, g], [w - g, g], [w - g, h - g], [g, h - g]], np.int64), "", 1.0)]) or []
        return " ".join(u.text for u in units)

    def _stamps(self, jobs):
        """The name of a web site, printed on page after page."""
        from . import stamps

        seen = [(job, page.raw_mask.shape[1::-1], getattr(page, "prints", ()))
                for job, page in self._pages([*self.ready, *jobs]) if page.raw_mask is not None]
        try:
            self.marks = stamps.find(seen, self.load, self.engine.log.info, self._read_line)
        except Exception as error:                           # noqa: BLE001 - never worth a book
            self.engine.log.info("The names of web sites could not be looked for (%s)" % error)

    def _second(self, jobs):
        """Round 2: only what stayed unclear, with the memory of the whole book."""
        import mt_words

        engine, todo = self.engine, []
        for job, page in self._pages([*self.ready, *jobs]):
            self.faults.meet(page)
            for u in page.units:
                self.memory.learn(u.text, u.prob)
                mt_words.met(u.text, u.prob)
            if page.step == "read" and job not in self.ready:
                todo += [(job, n) for n in unclear(page.units)]
        self.people = self.memory.names()
        self.faults.know_stamps()
        self._stamps(jobs)
        if todo:
            engine.log.info("The book's memory: %d sure texts, %d words. %d unclear texts are read again."
                            % (len(self.memory.said), len(self.memory.terms), len(todo)))
        asked = [job for job in jobs if any(j is job for j, _n in todo)]
        waiting = []
        for n, job in enumerate(asked, 1):
            page = self.store.load(self.keys[job])
            engine.log.info("Reading the book (unclear texts): %d of %d" % (n, len(asked)))
            if any(k not in page.again for k in unclear(page.units)):
                picture = self.load(job)
                if picture is None or not engine.guarded(lambda: self._look(picture, page)):
                    if engine.gpu_broken:
                        raise engine.reset
                    continue
                self.store.save(self.keys[job], page)
            waiting += [(self.keys[job], k, page.units[k].text, page.units[k].prob, page.again[k])
                        for k in unclear(page.units)]
        for turn in range(ROUNDS):
            left = []
            for key, k, text, sure, again in waiting:
                got = self.memory.settle(text, sure, again)
                if got is None:
                    left.append((key, k, text, sure, again))
                    continue
                engine.log.info("unclear, settled: %s (%.2f) -> %s (%.2f)" % (text, sure, *got))
                self.better.setdefault(key, {})[k] = got
                self.memory.learn(*got)
            if len(left) == len(waiting):
                break
            waiting = left
        if waiting:
            engine.log.info("%d texts stay unclear and are left as drawn." % len(waiting))

    def _look(self, picture, page):
        numbers = unclear(page.units)
        found = tails.readings(picture, [page.units[k].xyxy for k in numbers], self.engine.reader)
        page.again.update(zip(numbers, found))

    def _join(self, picture, page):
        import mt_moans

        for k, (text, sure) in self.better.get(self.now, {}).items():
            u = page.units[k]
            u.text, u.prob = text, sure
            for m in u.members:
                m.prob = sure
        for u, entry in page.sounds:                       # a name on a sign is no sound
            if u.prob >= 0.8 and mt_moans.bare(u.text) in self.people:
                self.engine.log.info("a name of the book, no sound: %s" % u.text)
                page.units.append(u)
                page.drawn = [d for d in page.drawn if d is not entry]
        page.sounds = []
        check = os.environ.get("MT_FAULTS", "1") != "0"
        if check:
            self.faults.units(picture, page, self.engine.reader, self.engine.log.info)
        self.engine.join_lines(picture, page, self.memory)
        if check:
            self.faults.regions(picture, page, self.engine.log.info, self.engine.reader)

    def translate(self, jobs):
        """The whole book in one go: the built-in translator is loaded once and has the memory to itself; after it the
        painter. Page by page both changed places every time (2026-12-28). Kept only for this run: another translator
        next time starts afresh."""
        import pickle
        engine = self.engine
        engine.release("detector", "reader", "panel_finder", "inpainter")
        for n, job in enumerate(jobs, 1):
            page = self.page(job)
            if page is None or not page.regions:
                continue
            engine.log.info("Translating the book: %d of %d" % (n, len(jobs)))
            mt_trouble.PAGE = str(name_of(job))
            done = []
            if engine.guarded(lambda: done.append(engine._translate(page.regions))):      # one that fails is asked again when its turn comes
                self.english[self.keys[job]] = pickle.dumps(done[0], protocol=5)
        engine.close()

    def page(self, job):
        """The page as read, fresh from disk (a failed translation may have changed the last one)."""
        page = self.store.load(self.keys[job]) if job in self.keys else None
        if page is None or page.step != "joined":
            return None
        page.marks = [m for m in self.marks if m.only is None or m.only is job or m.only == job]
        if self.keys[job] in self.english:
            import pickle
            page.regions, page.english = pickle.loads(self.english[self.keys[job]]), True
        return page

    def finished(self, job):
        """The files stay for a while (memory.Store): the same book again, with other letters or
        another translator, need not be read again. That is almost half the time (2026-12-26)."""
        self.ready.add(job)


if __name__ == "__main__":
    import tempfile
    from types import SimpleNamespace as NS

    import numpy as np

    class Reset(Exception):
        pass

    class Fake:
        """An engine whose pages say what WORDS has for them."""
        WORDS = {1: [("龍脈柱", .5)], 2: [("実家に龍脈柱もあったしな", .97), ("ぐしゃ", .4)], 3: [("ネイトンさん", .98)],
                 4: [("ネイトン", .95)]}

        def __init__(self, broken=()):
            self.config, self.target_lang, self.keep = {"detector": {}}, "ENG", set()
            self.gpu_broken, self.pages_read, self.reset = False, 0, Reset
            self.did, self.said, self.broken = [], [], set(broken)
            self.log = NS(info=self.said.append)
            self.reader = NS(baberu=NS(read_batch=lambda crops, with_confidence=True: (["?%d" % k for k in range(len(crops))], [.3] * len(crops))))

        def release(self, *names):
            pass

        def guarded(self, work):
            try:
                work()
                return True
            except ValueError:
                return False

        def step(self, name, rgb, page, to):
            n = int(rgb[0, 0, 0])
            self.did.append((name, n))
            if (name, n) in self.broken:
                raise ValueError(n)
            if name == "stop":
                raise KeyboardInterrupt
            page.step = to
            return n

        def find_text(self, rgb, page):
            self.step("find", rgb, page, "found")

        def read_text(self, rgb, page):
            for text, sure in self.WORDS[self.step("read", rgb, page, "read")]:
                u = NS(text=text, prob=sure, xyxy=(5, 5, 20, 30), members=[NS(prob=sure)])
                if text == "ネイトン":
                    page.drawn.append({"text": text})
                    page.sounds.append((u, page.drawn[-1]))
                else:
                    page.units.append(u)

        def join_lines(self, rgb, page, memory):
            self.step("join", rgb, page, "joined")
            page.regions = [NS(text=u.text, xyxy=u.xyxy, _mt_prob=round(u.prob, 2)) for u in page.units]

    said = lambda page: [(r.text, r._mt_prob) for r in page.regions]
    load = lambda n: np.full((40, 40, 3), n, np.uint8)
    ok = {}
    with tempfile.TemporaryDirectory() as folder:
        fake = Fake()
        shelf = Store(("t",), folder)
        book = Book(fake, load, shelf).read([1, 2, 3, 4])
        ok["the whole book is found, then read, then joined"] = fake.did == [(s, n) for s in ("find", "read", "join") for n in (1, 2, 3, 4)]
        ok["page 1 is settled by what page 2 says"] = said(book.page(1)) == [("龍脈柱", .8)]
        ok["a scribble stays unclear"] = ("ぐしゃ", .4) in said(book.page(2))
        ok["a name on a sign is no sound, once the book knows it"] = said(book.page(4)) == [("ネイトン", .95)] and not book.page(4).drawn
        again = Fake()
        Book(again, load, Store(("t",), folder)).read([1, 2, 3, 4])
        ok["nothing is done twice after a restart"] = again.did == []
        book.finished(2)                                   # and then the power goes out
        later = Fake()
        rest = Book(later, load, Store(("t",), folder)).read([1, 3, 4], done=[2])
        ok["a finished page is still known after a power cut, and not read again"] = (
            later.did == [] and "実家に龍脈柱もあったしな" in rest.memory.said.values()
            and set(rest.memory.said) >= set(book.memory.said))
        for n in (1, 3):
            rest.finished(n)
        rest.finished(4)
        fresh = Fake()
        Book(fresh, load, Store(("t",), folder)).read([1, 2, 3, 4])
        ok["a finished book translated once more is not read again"] = fresh.did == []
        other = Fake()
        Book(other, load, Store(("other settings",), folder)).read([1, 2, 3, 4])
        ok["...with other settings for reading it is"] = len(other.did) == 12
        one = next(iter(shelf.folder.glob("*.page")))
        os.utime(one, (0, 0))
        Store(("t",), folder)
        ok["what is older than 14 days goes"] = not one.exists()
        small = type("Small", (Store,), {"KEEP": 1})(("t",), folder)
        ok["...and there are never too many"] = not list(small.folder.glob("*.page"))
    with tempfile.TemporaryDirectory() as folder:
        fake = Fake(broken=[("read", 3)])
        book = Book(fake, load, Store(("t",), folder)).read([1, 2, 3, 4])
        ok["a page that fails goes the old way, the others go on"] = book.page(3) is None and ("join", 4) in fake.did and ("join", 3) not in fake.did
    with tempfile.TemporaryDirectory() as folder:
        shelf = Store(("t",), folder)

        class Cut(Fake):
            def read_text(self, rgb, page):
                if int(rgb[0, 0, 0]) == 3:
                    raise KeyboardInterrupt        # the power goes out in the middle of round 1
                Fake.read_text(self, rgb, page)
        try:
            Book(Cut(), load, shelf).read([1, 2, 3, 4])
        except KeyboardInterrupt:
            pass
        after = Fake()
        book = Book(after, load, shelf).read([1, 2, 3, 4])
        ok["after a power cut the book goes on at that page"] = (
            after.did == [("read", 3), ("read", 4), ("join", 1), ("join", 2), ("join", 3), ("join", 4)] and said(book.page(1)) == [("龍脈柱", .8)])
    for name, fine in ok.items():
        print("  PASS " if fine else "  FAIL ", name)
    print("ALL PASS" if all(ok.values()) else "FAILURES")
    raise SystemExit(0 if all(ok.values()) else 1)
