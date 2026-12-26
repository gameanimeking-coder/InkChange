"""
mt_pace.py  -  how far a run is and how long it still takes
===========================================================
The user, 2026-12-26: "the estimated time and time remaining are lying to me". They did: the share of a
page was fixed, 45% after reading, and stood still till the page was finished, so the time left grew
while the app worked. Starting and loading were in no number at all.

Here a run is what it is: steps that take seconds.
    start   the engine starts and loads what finds and reads the text
    find, read, unclear, join    each page, while the book is read
    load    the built-in translator is loaded (none with an AI elsewhere)
    page    translate, erase, repaint, letter, save: each page
How long each takes on THIS PC is learned from every run (learned() -> settings) and, during a run,
from the pages done so far. Time left = what these steps still need. Percent = time gone / all of it.
"""
from __future__ import annotations

import time

# seconds, measured on 2026-12-26 with a Radeon RX 6800 XT in low-memory mode; only till a PC has its own
USUAL = {"start": 3.5, "find": 2.0, "read": 8.0, "unclear": 1.5, "join": 2.5, "load": 6.0, "page": 14.0}
SAID = {"finding the text": "find", "reading it": "read", "unclear texts": "unclear", "joining the lines": "join"}
ORDER = ("find", "read", "unclear", "join")


class Pace:
    def __init__(self, sizes, known=None, loads=True, now=time.time):
        self.now = now
        self.sizes = [max(0, int(s)) for s in sizes] or [1]
        self.total = max(1, sum(self.sizes))
        self.known = {k: float((known or {}).get(k) or v) for k, v in USUAL.items()}
        self.seen = {k: [] for k in USUAL}
        self.books = [{"find": s, "read": s, "unclear": 0, "join": s} for s in self.sizes]
        self.at = self.done = self.begun = 0
        self.loads = "todo" if loads else "none"     # todo, now, done, none
        self.began = now()
        self.unit, self.since = "start", self.began  # what is being worked on, and since when
        self.load_since = None
        self.took = {}                               # seconds each step took in all, for the list
        self.best = 0.0

    # ---- what happens ----
    def _next(self, unit):
        t = self.now()
        if self.unit:
            spent = max(0.0, t - self.since)
            self.seen[self.unit].append(spent)
            self.took[self.unit] = self.took.get(self.unit, 0.0) + spent
        self.unit, self.since = unit, t

    def reading(self, step, n, of):
        kind = SAID.get(step)
        if kind is None:
            return
        self._next(kind)
        book = self.books[min(self.at, len(self.books) - 1)]
        for k in ORDER[:ORDER.index(kind)]:
            book[k] = 0
        book[kind] = max(0, of - n)                  # without the one in work

    def book_read(self):
        self._next(None)
        if self.at < len(self.books):
            self.books[self.at] = dict.fromkeys(ORDER, 0)
        self.at += 1

    def again(self):
        """The engine was started anew and goes through the books from the first; what was read is kept."""
        self.at = 0
        self.unit, self.since = "start", self.now()

    def loading(self):
        self.loads, self.load_since = "now", self.now()

    def loaded(self):
        if self.loads == "now":
            spent = self.now() - self.load_since
            self.seen["load"].append(spent)
            self.took["load"] = spent
            if self.unit == "page":                 # the page could not begin before
                self.since = self.now()
        self.loads = "done"

    def translating(self):
        self._next("page")
        self.begun = min(self.total, max(self.begun, self.done) + 1)
        for k in range(min(self.at, len(self.books))):
            self.books[k] = dict.fromkeys(ORDER, 0)

    def pages(self, done):
        self.done = max(self.done, min(done, self.total))
        if self.done >= self.total and self.unit == "page":
            self._next(None)
        left = self.done
        for k, size in enumerate(self.sizes):        # what is translated has been read
            if left >= size:
                self.books[k] = dict.fromkeys(ORDER, 0)
            left -= size

    def paused(self, seconds):
        """That long nothing happened."""
        self.began += seconds
        self.since += seconds
        if self.load_since is not None:
            self.load_since += seconds

    # ---- what it means ----
    def each(self, kind):
        """Seconds one takes: what is known of this PC, and more and more what this run shows."""
        s = self.seen[kind]
        if kind == "start" or not s:
            return self.known[kind]
        return (2 * self.known[kind] + sum(s)) / (2 + len(s))

    def _rest(self, kind, since):
        """Of a step in work. Longer than usual: nobody knows, so a part of what it took already."""
        spent, usual = self.now() - since, self.each(kind)
        return max(usual - spent, 0.1 * usual, 0.15 * spent)

    def left(self):
        if self.done >= self.total:
            return 0.0
        now = self._rest(self.unit, self.since) if self.unit else 0.0
        reading = sum(self.each(k) * b[k] for b in self.books for k in ORDER)
        pages = self.each("page") * (self.total - max(self.done, self.begun))
        load = self.each("load") if self.loads == "todo" else 0.0
        if self.loads == "now":                      # it loads while the book is still being read
            load = self._rest("load", self.load_since)
            before = reading + (now if self.unit != "page" else 0.0)
            if self.unit == "page":
                now = self.each("page")
            else:
                load = max(0.0, load - before)
        return now + reading + pages + load

    def share(self):
        if self.done >= self.total:
            self.best = 1.0
        else:
            gone = max(0.0, self.now() - self.began)
            self.best = max(self.best, min(0.99, gone / max(1e-6, gone + self.left())))
        return self.best

    def learned(self):
        """This PC's seconds for the next time."""
        out = dict(self.known)
        for k, s in self.seen.items():
            if s:
                s = sorted(s)
                middle = s[len(s) // 2] if len(s) > 4 else sum(s) / len(s)
                out[k] = round(0.4 * self.known[k] + 0.6 * middle, 2)
        return out

    def steps(self):
        """The list for the window: [(name, state, seconds or None, n, of)]. state: done, now, todo"""
        reads = {"find", "read", "unclear", "join"}
        out = [("start", "now" if self.unit == "start" else "done", self.took.get("start"), 0, 0)]
        rest = sum(b["read"] for b in self.books)
        done = self.unit not in reads and not any(b[k] for b in self.books for k in ORDER)
        n = min(self.total, self.total - rest)
        out.append(("read", "done" if done else "now" if self.unit in reads else "todo", sum(self.took.get(k, 0.0) for k in reads) if done else None, n, self.total))
        if self.loads != "none":
            out.append(("load", self.loads, self.took.get("load"), 0, 0))
        busy = self.unit == "page" and self.loads != "now"
        out.append(("page", "done" if self.done >= self.total else "now" if busy else "todo", self.took.get("page") if self.done >= self.total else None,
                    max(self.begun, self.done), self.total))
        return out
