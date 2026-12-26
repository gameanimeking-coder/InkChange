"""
mtengine.stamps  -  the name of a website printed on every page
==============================================================
A site that passes pages on prints its name on them ("Some-Raw.Se"). The reader
read it, the next step said "no text the reader knows, left as drawn", and so the switch
"Leave Out the Names of Websites" never got to see one.

It is found from the whole book, before page 1 is translated:
  1. Latin letters near the edge that look like an address, or stand at the same place on
     page after page
  2. the same place on up to 24 pages, laid over each other: what is there every time is the
     stamp, to the pixel. The artwork is different each time and falls out
  3. on each page only these letters are painted over, also where a drawing nearly hides them
One or two pages cannot be laid over each other. There the line method (see.py, piles.py) picks
the letters out of the drawing: 14 of 16 hard places against 8 with a plain comparison. It takes
some drawing along, which is painted anew; a letter left standing would be worse.
What the artist wrote is not touched: a page number changes, a title is not near the edge.
"""
from __future__ import annotations

import re
import unicodedata

import cv2
import numpy as np

_JAPANESE = re.compile(r"[぀-ヿ㐀-鿿ｦ-ﾟ]")
_ADDRESS = re.compile(r"(?i)[a-z0-9][a-z0-9-]{1,}\s?[.,・·]\s?(com|net|org|se|to|io|cc|me|info|xyz|tv|site|club|co|ru|top|vip|app|fun|online|moe|la|ink|is|in|gg|su)\b")
SAMPLE = 24                  # pages laid over each other
EDGE = 0.12                  # a stamp stands in this part of the page's height or width at the edge
STEP = 26                    # so far a letter differs from its ground (0..255)


def plain(text):
    """The reader writes print that looks Japanese to it in wide letters: Ｓｏｍｅ－Ｒａｗ．Ｓｅ"""
    return " ".join(unicodedata.normalize("NFKC", text or "").split())


def latin(text):
    """Words in Latin letters, at least four of them."""
    text = plain(text)
    return not _JAPANESE.search(text) and len(re.findall(r"[A-Za-z]", text)) >= 4


def known(text):
    """An address, or what the user wrote down"""
    from . import written
    return bool(_ADDRESS.search(text)) or written.hit(text)


def prints(units):
    """[(text, box)] of what may be a stamp: called with everything that was read."""
    out = []
    from . import written
    for u in units:
        if latin(u.text) or written.hit(u.text):
            q = np.concatenate([np.asarray(m.pts).reshape(-1, 2) for m in getattr(u, "members", None) or [u]]) if hasattr(u, "pts") else None
            box = tuple(int(v) for v in (u.xyxy if q is None else (*q.min(axis=0), *q.max(axis=0))))
            out.append((plain(u.text), box))
    return out


class Mark:
    """One stamp: where it stands, from the nearest corner, and the shape of its letters."""

    def __init__(self, text, right, low, x, y, letters):
        self.text, self.right, self.low, self.x, self.y, self.letters = text, right, low, x, y, letters
        self.always = False                          # on nearly every page: then also where one cannot tell
        self.only = None                             # the one page this shape was taken from
        self.sizes = ()                              # sizes of the pages it was read on: those of its manga

    def at(self, w, h):
        return (w - self.x if self.right else self.x), (h - self.y if self.low else self.y)


def _patch(image, x, y, w, h):
    """A cut-out that may reach over the edge -> (pixels, how much of it is on the page)"""
    H, W = image.shape[:2]
    a, b, c, d = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if c - a < 4 or d - b < 4:
        return None
    return cv2.copyMakeBorder(image[b:d, a:c, :3], b - y, y + h - d, a - x, x + w - c, cv2.BORDER_REPLICATE)


def _differs(part):
    """How far each point is from its ground."""
    k = max(9, int(1.1 * part.shape[0])) | 1
    ground = cv2.medianBlur(part, min(k, 99))
    return np.abs(part.astype(np.int16) - ground).max(axis=2)


def _place(box, w, h):
    x1, y1, x2, y2 = box
    if x2 - x1 > 0.5 * w or y2 - y1 > 0.07 * h or min(x1 / w, y1 / h, (w - x2) / w, (h - y2) / h) > EDGE:
        return None
    right, low = (x1 + x2) / 2 > w / 2, (y1 + y2) / 2 > h / 2
    return right, low, (w - x1 if right else x1), (h - y1 if low else y1), x2 - x1, y2 - y1


def _always(pages, load):
    """What is printed the same at the upper or lower edge of page after page, read or not:
    [(box, a clean picture of it, (width, height))]. Needs five pages of one size."""
    sizes = [s for _j, s, _p in pages]
    if len(sizes) < 5:
        return []
    size = max(set(sizes), key=sizes.count)
    same = [j for j, s, _p in pages if s == size]
    if len(same) < 5:
        return []
    w, h = size
    deep = int(EDGE * h)
    stacks = ([], [])
    for job in same[::max(1, len(same) // SAMPLE)][:SAMPLE]:
        image = load(job)
        if image is not None and image.shape[:2] == (h, w):
            stacks[0].append(image[:deep, :, :3].copy())
            stacks[1].append(image[h - deep:, :, :3].copy())
    out = []
    for top, stack in ((0, stacks[0]), (h - deep, stacks[1])):
        if len(stack) < 5:
            continue
        ink = np.stack([_differs_small(p) for p in stack]) > STEP
        there = (ink.mean(axis=0) >= 0.6).astype(np.uint8)
        n, lab, st, _c = cv2.connectedComponentsWithStats(there, connectivity=8)
        for i in range(1, n):
            if st[i, 2] > 0.15 * w or st[i, 3] > 0.05 * h or st[i, 4] < 4:       # frame lines, dust
                there[lab == i] = 0
        k = max(9, h // 90)
        lines = cv2.morphologyEx(there, cv2.MORPH_CLOSE, np.ones((max(3, k // 3), 2 * k), np.uint8))
        n, lab, st, _c = cv2.connectedComponentsWithStats(lines, connectivity=8)
        clean = np.median(np.stack(stack), axis=0).astype(np.uint8)
        for i in range(1, n):
            x, y, bw, bh = (int(v) for v in st[i, :4])
            if bw < 2.5 * bh or bw > 0.5 * w or bh < 0.005 * h or cv2.connectedComponents((there * (lab == i)).astype(np.uint8))[0] < 4:
                continue
            g = bh
            part = _patch(clean, x - g, y - g, bw + 2 * g, bh + 2 * g)
            out.append(((x, top + y, x + bw, top + y + bh), part, size))
    return out


def _differs_small(part):
    ground = cv2.medianBlur(part, 31)
    return np.abs(part.astype(np.int16) - ground).max(axis=2)


def find(pages, load, log=lambda s: None, read=None):
    """pages: [(job, (width, height), prints)] of the whole book, load(job) -> its picture. -> [Mark]
    read(picture) -> text: for what is on every page and was read on none."""
    places = []                                      # [right, low, x, y, w, h, texts, jobs]
    for job, (w, h), seen in pages:
        for text, box in seen:
            p = _place(box, w, h)
            if p is None:
                continue
            for q in places:
                if q[:2] == list(p[:2]) and abs(q[2] - p[2]) < 0.6 * max(p[4], q[4]) and abs(q[3] - p[3]) < 0.7 * max(p[5], q[5]):
                    if p[4] > q[4]:
                        q[2:6] = p[2:6]
                    q[6].append(text)
                    q[7].append(job)
                    break
            else:
                places.append([*p, [text], [job]])
    marks, held = [], {}
    for box, picture, (w, h) in _always(pages, load) if read else ():
        p = _place(box, w, h)
        if p is None or any(q[:2] == list(p[:2]) and abs(q[2] - p[2]) < max(p[4], q[4]) and abs(q[3] - p[3]) < max(p[5], q[5]) for q in places):
            continue
        text = plain(read(cv2.resize(picture, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)))
        if latin(text):                              # a title in Japanese is the artist's
            every = [j for j, s, _p in pages if s == (w, h)]
            places.append([*p, [text], every])
    if not places:
        return marks

    def one_by_one(place):
        """Each page where it was read, by the line method."""
        right, low, x, y, w, h, texts, jobs = place
        for job in dict.fromkeys(jobs):
            image = load(job)
            if image is None:
                continue
            H, W = image.shape[:2]
            x1, y1 = (W - x if right else x), (H - y if low else y)
            letters = _by_lines(image, (x1, y1, x1 + w, y1 + h))
            if letters is not None:
                mark = Mark(texts[0], False, False, 0, 0, letters)
                mark.only = job
                marks.append(mark)
                log("On the page: %s. It is left out." % texts[0])

    if len(pages) < 3:
        for place in places:
            if any(known(t) for t in place[6]):
                one_by_one(place)
        return marks
    for right, low, x, y, w, h, texts, jobs in places:
        # a stamp belongs to one manga, and its pages have one size; others in the same heap
        # have no say in it (five mixed pages, 2026-12-26)
        sizes = {s for j, s, _p in pages if j in jobs}
        same = [q for q in pages if q[1] in sizes]
        step = max(1, len(same) // SAMPLE)
        address = any(known(t) for t in texts)
        if not address and len(set(map(str, jobs))) < max(3, 0.1 * len(same)):
            continue                                 # once or twice, and no address: something in the story
        parts, read_there = [], 0
        g = int(0.9 * h)
        rest = [j for j, _s, _p in same[::step] if j not in jobs]
        for job in list(dict.fromkeys(jobs))[:SAMPLE // 2] + rest[:SAMPLE]:
            if job not in held:
                held[job] = load(job)
            image = held[job]
            if image is None:
                continue
            H, W = image.shape[:2]
            part = _patch(image, (W - x if right else x) - g, (H - y if low else y) - g, w + 2 * g, h + 2 * g)
            if part is not None:
                parts.append(part)
                read_there += job in jobs            # these come first
            if len(held) > SAMPLE + 6:
                held.pop(next(iter(held)))
        letters = _letters(parts, g, h)
        if letters is None or not _whole(parts[:read_there], letters, g):
            if not address:
                continue
            # too few pages to lay over each other. One of them on empty paper shows the whole shape
            clean = [_letters([p], g, h) for p in parts[:read_there] if _empty_paper(p, g)]
            clean = [c for c in clean if c is not None]
            if clean and len(sizes) == 1:
                mark = Mark(texts[0], right, low, x + g if right else x - g, y + g if low else y - g, clean[0])
                mark.always, mark.sizes = True, sizes
                marks.append(mark)
                log("On the pages of this size: %s. It is left out." % texts[0])
            else:
                one_by_one((right, low, x, y, w, h, texts, jobs))
            continue
        text = max(set(texts), key=texts.count)
        mark = Mark(text, right, low, x + g if right else x - g, y + g if low else y - g, letters)
        mark.sizes = sizes
        sure = [_seen(p, letters) for p in parts]
        mark.always = len(parts) >= (2 if address else 5) and sum(s is True for s in sure) >= 0.8 * max(1, sum(s is not None for s in sure))
        marks.append(mark)
        log("On %s: %s. It is left out." % ("every page" if len(parts) > 2 else "the page", text))
    return marks


def _letters(parts, top, high):
    """What is the same in all the cut-outs -> its shape, or None. top, high: the stamp's line."""
    if not parts:
        return None
    far = np.stack([_differs(p) for p in parts])
    ring = np.ones(far.shape[1:], bool)
    k = max(3, far.shape[1] // 6)
    ring[k:-k, k:-k] = False
    plain = [i for i in range(len(parts)) if (far[i][ring] > STEP).mean() < 0.02]      # empty paper round it
    if len(plain) >= 2 or len(parts) < 3:
        use = far[plain] if plain else far
        ink = use > STEP
        first = ink.mean(axis=0) >= 0.5
        if len(use) > 2 and first.any():             # a cover without the stamp has no say in its shape
            have = [i for i in range(len(ink)) if ink[i][first].mean() > 0.6]
            ink = ink[have] if len(have) >= 2 else ink
        there = ink.mean(axis=0) >= (0.85 if len(ink) > 2 else 0.99)      # a page number changes
    else:                                            # never on empty paper: what is there nearly every time
        there = (far > STEP).mean(axis=0) >= 0.7
    there = cv2.morphologyEx(there.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _c = cv2.connectedComponentsWithStats(there, connectivity=8)
    H, W = there.shape
    for i in range(1, n):
        x, y, w, h, a = st[i]
        middle = y + h / 2 - top                     # beside the line stands something else
        if a < 5 or w > 0.6 * W or h > 0.8 * H or not -0.15 * high < middle < 1.15 * high:      # dust, a frame line
            there[lab == i] = 0
    if not 0.02 < there.mean() < 0.5 or cv2.connectedComponents(there)[0] < 4:
        return None
    return there


def _empty_paper(part, g):
    """Nothing but the stamp on this cut-out."""
    far = _differs(part) > STEP
    line = np.zeros(far.shape, bool)
    line[g // 2:-(g // 2), g // 2:-(g // 2)] = True
    return far[~line].mean() < 0.02 and 0.03 < far[g:-g, g:-g].mean() < 0.45


def _whole(parts, letters, g):
    """Is that shape all of what was read there? Where the paper is empty, nearly all ink of the
    line must lie in it; a shape taken from pages without the stamp has holes."""
    wide = cv2.dilate(letters, np.ones((5, 5), np.uint8)) > 0
    held = []
    for part in parts:
        ink = (_differs(part) > STEP)[g:-g, g:-g]
        if 0.03 < ink.mean() < 0.45:
            held.append((ink & wide[g:-g, g:-g]).sum() / ink.sum())
    return not held or float(np.median(held)) >= 0.75


def _by_lines(image, box):
    """The letters in this box of one page, as a mask of the whole page."""
    from . import piles, see

    H, W = image.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    x, y = max(0, x1 - 60), max(0, y1 - 60)
    part = image[y:min(H, y2 + 60), x:min(W, x2 + 60), :3]
    dark = np.median(image[max(0, y1):y2, max(0, x1):x2, :3]) < 100
    gray = np.ascontiguousarray(255 - part.max(axis=2) if dark else part.min(axis=2))
    around = [(x1 - x - 3, y1 - y - 3, x2 - x + 3, y2 - y + 3)]
    seen = see.first(gray)
    p = piles.sections(seen, around)
    piles.sort(seen, p, around)
    got = np.isin(p.kind, (piles.READ, piles.SURE, piles.MAYBE))
    out = np.zeros((H, W), np.uint8)
    a, b, c, d = max(0, x1 - 10), max(0, y1 - 1), min(W, x2 + 10), min(H, y2 + 4)      # a page number stands close above
    out[b:d, a:c] = got[b - y:d - y, a - x:c - x]
    return cv2.dilate(out, np.ones((3, 3), np.uint8)) if int(out.sum()) >= 40 else None


def _seen(part, letters):
    """Do these letters stand on the cut-out? None: the drawing there is too busy to tell."""
    far, on = _differs(part), letters > 0
    close = (cv2.dilate(letters, np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate(letters, np.ones((3, 3), np.uint8)) == 0)
    if far[on].mean() - far[close].mean() >= 7:
        return True
    return None if far[close].mean() > 3 or cv2.medianBlur(part, 9)[on].mean() < 100 else False


def mask(image, marks):
    """The stamps that stand on this page, as a mask to paint over; None without one."""
    out = None
    H, W = image.shape[:2]
    for m in marks or ():
        h, w = m.letters.shape
        x, y = m.at(W, H)
        part = _patch(image, x, y, w, h)
        if part is None:
            continue
        there = True if m.only is not None else _seen(part, m.letters)
        if m.only is None and (W, H) not in m.sizes:  # perhaps another manga: only when it plainly stands there
            far = _differs(part) > STEP
            near = cv2.dilate(m.letters, np.ones((9, 9), np.uint8)) > 0
            there = bool(far[m.letters > 0].mean() > 0.75 and far[near & (cv2.dilate(m.letters, np.ones((5, 5), np.uint8)) == 0)].mean() < 0.35)
        if there is False or there is None and not m.always:
            continue
        if out is None:
            out = np.zeros((H, W), np.uint8)
        a, b, c, d = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        wide = cv2.dilate(m.letters, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) * 255
        np.maximum(out[b:d, a:c], wide[b - y:d - y, a - x:c - x], out=out[b:d, a:c])
    return out


if __name__ == "__main__":
    ok = {}
    rng = np.random.default_rng(1)
    word = np.zeros((40, 200), np.uint8)
    cv2.putText(word, "Some-Raw.Se", (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)

    def sheet(kind, stamped=True):
        im = np.full((800, 560, 3), 255, np.uint8)
        if kind == "black":
            im[:] = 5
        if kind == "busy":
            im[:] = cv2.resize(rng.integers(0, 255, (100, 70, 3), dtype=np.uint8), (560, 800), interpolation=cv2.INTER_CUBIC)
        cv2.putText(im, str(int(rng.integers(10, 99))), (500, 740), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        clean = im.copy()
        if stamped:
            a = word.astype(np.float32)[..., None] / 255 * 0.55
            at = im[748:788, 340:540]
            at[:] = (at * (1 - a) + np.array([90, 90, 90]) * a).astype(np.uint8)
        return im, clean
    book = [sheet(k) for k in ("white", "white", "black", "busy", "white", "busy", "white", "white")] + [sheet("white", False)]
    seen = [("Some-Raw.Se", (344, 754, 530, 784))]
    pages = [(i, (560, 800), seen if i in (0, 4) else []) for i in range(len(book))]
    marks = find(pages, lambda i: book[i][0])
    ok["the stamp is found from two readings"] = len(marks) == 1 and marks[0].text == "Some-Raw.Se"
    truth = np.zeros((800, 560), bool)
    truth[748:788, 340:540] = word > 128
    for i, (im, clean) in enumerate(book):
        got = mask(im, marks)
        if i == len(book) - 1:
            ok["a page without it is left alone"] = got is None
        else:
            ok["page %d: all of its letters, little else" % (i + 1)] = got is not None and (got[truth] > 0).mean() > 0.97 and (got > 0).sum() < 5.5 * truth.sum()
            ok["page %d: the page number stays" % (i + 1)] = got is not None and not got[720:745, 495:560].any()
    ok["a word of the story at the edge, once, is none"] = not find([(i, (560, 800), [("WELCOME", (344, 754, 530, 784))] if i == 0 else []) for i in range(9)], lambda i: book[i][0])
    ok["a page number is none"] = not latin("48") and not latin("魔法 ABCD") and latin("SomeRawCom")
    for i, name in ((0, "on paper"), (2, "on black"), (3, "on a drawing")):
        one = find([(i, (560, 800), seen)], lambda k: book[k][0])
        got = mask(book[i][0], one)
        ok["one single page, %s: by our line method" % name] = len(one) == 1 and one[0].only == i and got is not None and (got[truth] > 0).mean() > 0.9
    heap = [sheet("white", i in (1, 4)) for i in range(6)]
    got = find([(i, (560, 800), seen if i in (1, 4) else []) for i in range(6)], lambda i: heap[i][0])
    ok["a heap of pages, two with it: both are cleaned, the others left alone"] = all(
        ((mask(heap[i][0], [m for m in got if m.only in (None, i)]) if i in (1, 4) else np.ones((800, 560)))[truth] > 0).mean() > 0.9 for i in range(6)) and all(
        mask(heap[i][0], [m for m in got if m.only in (None, i)]) is None for i in (0, 2, 3, 5))
    other = np.full((700, 500, 3), 255, np.uint8)
    mixed = [other, sheet("white")[0], other, sheet("black")[0], sheet("busy")[0]]
    got = find([(i, m.shape[1::-1], seen if i == 1 else []) for i, m in enumerate(mixed)], lambda i: mixed[i])
    ok["mixed manga: read on one page, gone from all of that manga, the other left alone"] = all(
        mask(mixed[i], got) is not None and (mask(mixed[i], got)[truth] > 0).mean() > 0.95 for i in (1, 3, 4)) and mask(other, got) is None
    ok["wide letters are letters"] = latin("Ｓｏｍｅ－Ｒａｗ．Ｓｅ") and bool(_ADDRESS.search(plain("Ｓｏｍｅ－Ｒａｗ．Ｓｅ")))
    more = book + [sheet("white") for _ in range(3)]
    blind = [(i, (560, 800), []) for i in range(len(more))]
    got = find(blind, lambda i: more[i][0], read=lambda p: "Ｓｏｍｅ－Ｒａｗ．Ｓｅ")
    ok["read on no page at all: found because it is always there"] = len(got) == 1 and got[0].text == "Some-Raw.Se" and (mask(more[0][0], got)[truth] > 0).mean() > 0.97
    ok["a title in Japanese at the edge of every page stays"] = not find(blind, lambda i: more[i][0], read=lambda p: "魔法の本")
    for name, good in ok.items():
        print(("  PASS  " if good else "  FAIL  ") + name)
    print("ALL PASS" if all(ok.values()) else "FAILURES")
    raise SystemExit(0 if all(ok.values()) else 1)
