"""Text outside bubbles that the finder cut short.

It stops early on small handwriting: of 腰痛いです… it marked only the first two
letters, です was really ですね, あたためます really あたためますか？ (2026-12-23). The
rest stayed on the page in Japanese and was missing from the sentence.

Below each text outside a bubble the strokes that go on in its column are
followed and the reader sees the longer piece. It counts only when it begins
with the letters already read, goes on with more, and the reader is sure.
"""
from __future__ import annotations

import re

import cv2
import numpy as np
from PIL import Image

_WORD = re.compile(r"[ぁ-ゖァ-ヺ一-龯々]")         # a lone っ more is a scratch of the drawing
SURE = 0.8


def _core(text):
    return "".join(c for c in _WORD.findall(text or "") if c not in "っッ")


def goes_on(old, new):
    """Is `new` the text `old` and then more? The first letters may be in another
    order: two letters side by side were read as a row (痛腰 for 腰痛)."""
    a, b = _core(old), _core(new)
    return bool(a) and len(b) > len(a) and sorted(b[:len(a)]) == sorted(a)


def _strokes(gray, box, letter, others):
    """Strokes below `box` that go on in one column: [[(x1, y1, x2, y2)]], one list
    for each place a column could go on from. One lane a letter wide, or it wanders
    off into hair beside it (an eyebrow and a pigtail were erased)."""
    height, width = gray.shape
    x1, y1, x2, y2 = box
    top, bottom = max(0, y1 - 3), min(height, y2 + int(7 * letter))
    left, right = max(0, int(x1 - letter)), min(width, int(x2 + letter))
    dark = (gray[top:bottom, left:right] < 130).astype(np.uint8)
    n, _lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    parts = []
    for x, y, w, h, area in st[1:n]:
        q = (int(x) + left, int(y) + top, int(x + w) + left, int(y + h) + top)
        if (area >= 4 and q[3] > y2 + 2 and max(w, h) <= 1.3 * letter and q[2] > x1 - 2 and q[0] < x2 + 2
                and not any(q[0] < o[2] and q[2] > o[0] and q[1] < o[3] and q[3] > o[1] for o in others)):
            parts.append(q)
    mid = lambda q: (q[0] + q[2]) / 2.0
    lanes = []
    for first in sorted((q for q in parts if q[1] <= y2 + 0.45 * letter), key=lambda q: q[1]):
        got, end, at = [], y2, mid(first)
        while True:
            more = [q for q in parts if q not in got and end - letter < q[3] and q[1] <= end + 0.45 * letter
                    and abs(mid(q) - at) <= 0.6 * letter]
            if not more:
                break
            got += more
            end = max(end, max(q[3] for q in more))
            row = [q for q in got if q[3] > end - 0.6 * letter]      # handwriting leans
            at = (at + (min(q[0] for q in row) + max(q[2] for q in row)) / 2.0) / 2.0
            if end >= bottom - 1:
                got = []                         # it never ends: a drawing
                break
        if got and sorted(got) not in lanes:
            lanes.append(sorted(got))
    return lanes


def fits(old, new, box, strokes, letter):
    """Is there room for the letters that `new` says more than `old`? The rest of a text is
    as large as its beginning. ほかぁ over a baked potato was "completed" down the whole page:
    the reader fell into a loop and said it fifty times, HOT... HOT... HOT... over three
    bubbles (2026-12-25)."""
    more = len(_core(new)) - len(_core(old))
    length = max(q[3] for q in strokes) - box[3]
    return more <= 1 + 1.6 * length / max(1.0, letter)


def _end_marks(gray, strokes, letter, others):
    """Dots or a dash right under the last letter: (strokes, what they say). Looked for
    on their own: a box long enough for them has the hair beside them in it."""
    end = max(q[3] for q in strokes)
    row = [q for q in strokes if q[3] > end - 0.6 * letter]
    at = (min(q[0] for q in row) + max(q[2] for q in row)) / 2.0
    top, bottom = max(0, int(end - 0.5 * letter)), min(gray.shape[0], int(end + 3 * letter))
    left, right = max(0, int(at - letter)), min(gray.shape[1], int(at + letter))
    n, _lab, st, _ = cv2.connectedComponentsWithStats((gray[top:bottom, left:right] < 130).astype(np.uint8), connectivity=8)
    marks = []
    for x, y, w, h, area in sorted((tuple(int(v) for v in p) for p in st[1:n]), key=lambda p: p[1]):
        q = (x + left, y + top, x + w + left, y + h + top)
        if (area < 2 or w > 0.35 * letter or h > letter or q in strokes or q[1] < end - 1 or q[1] > end + 0.7 * letter
                or abs((q[0] + q[2]) / 2.0 - at) > 0.4 * letter
                or any(q[0] < o[2] and q[2] > o[0] and q[1] < o[3] and q[3] > o[1] for o in others)):
            continue
        marks.append(q)
        end, at = q[3], (at + (q[0] + q[2]) / 2.0) / 2.0
    dash = any(q[3] - q[1] >= 0.5 * letter for q in marks)
    return marks, "ー" if dash else "．．．" if len(marks) > 1 else ""


def _candidates(gray, box, others):
    """Longer boxes to try -> [(box, strokes, letter size)]"""
    x1, y1, x2, y2 = box
    out = []
    for part in (1.0, 0.7, 0.5):                 # the box may hold two columns side by side
        letter = part * min(x2 - x1, y2 - y1)
        if letter < 8:
            continue
        for got in _strokes(gray, box, letter, others)[:4]:
            longer = (max(0, min(x1, min(q[0] for q in got) - 3)), y1,
                      min(gray.shape[1], max(x2, max(q[2] for q in got) + 3)),
                      min(gray.shape[0], max(q[3] for q in got) + 4))
            if longer not in [b for b, _q, _l in out]:
                out.append((longer, got, letter))
    return out


def _join(r, strokes, ink, raw_mask):
    """The strokes (boxes) are part of region `r` from now on: one more line around
    them, and exactly their ink added to the mask of what is erased."""
    x1, y1 = min(q[0] for q in strokes) - 2, min(q[1] for q in strokes) - 2
    x2, y2 = max(q[2] for q in strokes) + 2, max(q[3] for q in strokes) + 2
    r.lines = np.concatenate([np.asarray(r.lines, np.int64).reshape(-1, 4, 2),
                              np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], np.int64)])
    for name in ("xyxy", "xywh", "center"):              # worked out from the lines, once
        r.__dict__.pop(name, None)
    add = np.zeros(ink.shape, np.uint8)
    for a, b, c, d in strokes:                   # exactly these strokes, not what else is in their boxes
        _n, lab, st, _ = cv2.connectedComponentsWithStats(ink[b:d, a:c].astype(np.uint8), connectivity=8)
        for k in range(1, _n):
            if st[k][2] == c - a and st[k][3] == d - b:
                add[b:d, a:c][lab == k] = 1
    if raw_mask.shape[:2] != ink.shape:
        add = cv2.resize(add, (raw_mask.shape[1], raw_mask.shape[0]), interpolation=cv2.INTER_AREA)
    raw_mask[add > 0] = 255


def _letter(text, box):
    """The size of one letter: the block of Japanese shared out. The lines are no help,
    a text read as one piece has a single "line" around all its columns."""
    n = max(1, len(re.sub(r"[\s．…・。、]", "", text)))
    x1, y1, x2, y2 = box
    return min(0.85 * ((x2 - x1) * (y2 - y1) / n) ** 0.5, x2 - x1, y2 - y1)


def _dash(ink, box, vertical, after, others, letter=0, beside=None, loose=False):
    """The long dash right before or after a text, as strokes, with the dots and marks
    that follow one behind it: [box]. [] when there is none. `beside(dash)`: may it stand
    in a column of its own next to the text? Only inside the same bubble."""
    x1, y1, x2, y2 = box
    if not vertical:                             # the same on the page turned over its diagonal
        got = _dash(ink.T, (y1, x1, y2, x2), True, after, [(b, a, d, c) for a, b, c, d in others], letter, None, loose)
        return [(b, a, d, c) for a, b, c, d in got]
    letter = letter or x2 - x1
    if letter < 8:
        return []
    far = int(6 * letter)
    top, bottom = max(0, y1 - (0 if after else far)), min(ink.shape[0], y2 + (far if after else 0))
    # its column: the first one (right) or the last (left), or one more beside it
    low, high = (x1 - 0.35 * letter, x1 + 1.3 * letter) if after else (x2 - 1.5 * letter, x2 + 0.35 * letter)
    left = max(0, int(x1 - 1.8 * letter if after and beside else x1 - 0.5 * letter))
    right = min(ink.shape[1], int(x2 + 1.8 * letter if beside and not after else x2 + 0.5 * letter))
    part = np.ascontiguousarray(ink[top:bottom, left:right]).astype(np.uint8)
    n, _lab, st, _ = cv2.connectedComponentsWithStats(part, connectivity=8)
    boxes = [(x + left, y + top, x + w + left, y + h + top, a) for x, y, w, h, a in (map(int, p) for p in st[1:n])]
    found, new = None, False
    for q in boxes:
        w, h, at = q[2] - q[0], q[3] - q[1], (q[0] + q[2]) / 2.0
        if (w > max(3, 0.2 * letter) or h < 0.9 * letter or q[4] < (0.8 if w > 3 else 0.6) * w * h
                or not (top < q[1] and q[3] < bottom)
                or any(q[0] < o[2] and q[2] > o[0] and q[1] < o[3] and q[3] > o[1] for o in others)):
            continue
        gap = q[1] - y2 if after else y1 - q[3]
        out = q[3] - y2 if after else y1 - q[1]          # how much of it the finder left out
        aside = x1 - at if after else at - x2
        if low <= at <= high and gap <= 0.7 * letter and out >= (-0.5 if after else 0.3) * letter:
            found, new = q, out >= 0.3 * letter
            break
        if beside and 0 < aside <= 1.6 * letter and h >= 1.2 * letter and abs(q[1] - y1) <= 1.3 * letter and beside(q[:4]):
            found, new = q, True
            break
    if not found:
        return []
    marks, end, at = [found[:4]], found[3], (found[0] + found[2]) / 2.0
    while after:                                         # ――…!? : what stands behind the dash
        more = [q for q in boxes if q[:4] not in marks and end - 0.2 * letter < q[1] <= end + 0.8 * letter
                and max(q[2] - q[0], q[3] - q[1]) <= letter and q[4] >= 3 and q[0] > left and q[2] < right
                and (beside(q[:4]) and abs((q[0] + q[2]) / 2.0 - at) <= 0.8 * letter if beside
                     # on the artwork only dots right under it: the rest is drawing (page 118)
                     else abs((q[0] + q[2]) / 2.0 - at) <= (0.25 if loose else 0.8) * letter
                     and (not loose or max(q[2] - q[0], q[3] - q[1]) <= 0.35 * letter))]
        if not more or len(marks) > 12:
            break
        marks += [q[:4] for q in more]
        end = max(q[3] for q in more)
        new = new or end > y2 + 0.1 * letter
    return marks if new else []


def _on_paper(gray, q, box, letter):
    """Even paper on both sides of the dash? Between the lines of a drawing it is a
    line of the drawing (a wall, a collar: pages 63 and 69, 2026-12-23)."""
    side, tall = max(4, int(0.35 * letter)), q[3] - q[1] >= q[2] - q[0]
    dx, dy = (side, 0) if tall else (0, side)
    x1, y1 = max(0, q[0] - dx), max(0, q[1] - dy)
    part = gray[y1:q[3] + dy, x1:q[2] + dx].astype(np.float32)
    use = np.ones(part.shape, bool)
    edge = (2, 0) if tall else (0, 2)            # the soft edge of the dash itself
    for b, (ex, ey) in ((q, edge), (box, (0, 0))):
        use[max(0, b[1] - ey - y1):max(0, b[3] + ey - y1), max(0, b[0] - ex - x1):max(0, b[2] + ex - x1)] = False
    if use.sum() < 0.3 * use.size:
        return False
    rest = part[use]
    return bool((np.abs(rest - np.median(rest)) > 60).mean() <= 0.04)


def _loud(image, marks, reader):
    """The ! and ? among these strokes, as the reader sees them; "" when it is not sure."""
    if reader is None:
        return ""
    x1, y1 = min(q[0] for q in marks), min(q[1] for q in marks)
    x2, y2 = max(q[2] for q in marks), max(q[3] for q in marks)
    crops = [Image.fromarray(np.ascontiguousarray(image[max(0, y1 - p):y2 + p, max(0, x1 - p):x2 + p, :3])) for p in (4, 8, 14)]
    said = ["".join(re.findall("[！？!?]", t)) for t in reader.baberu.read_batch(crops)]
    said = [t.replace("!", "！").replace("?", "？") for t in said if t]
    return max(set(said), key=said.count)[:3] if len(said) >= 2 else ""


def stutter(image, regions, raw_mask, det, reader, log=lambda s: None):
    """ま　待て！ : the first letter said twice stands in a column of its own. The finder
    marks it but gives it no line, so it was neither read nor erased (page 122, one of
    743 texts, 2026-12-23). One letter, right of the word, at its top, in its bubble."""
    import mt_bubbles
    if not det or not regions:
        return
    marked = raw_mask if raw_mask.shape[:2] == image.shape[:2] else cv2.resize(raw_mask, (image.shape[1], image.shape[0]))
    left = (marked > 100).astype(np.uint8)
    boxes = [tuple(int(v) for v in r.xyxy) for r in regions]
    for r in regions:
        for ln in np.asarray(r.lines, np.int64).reshape(-1, 4, 2):
            (a, b), (c, d) = np.maximum(0, ln.min(axis=0) - 4), ln.max(axis=0) + 4
            left[b:d, a:c] = 0
    n, _lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(left, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    gray = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_RGB2GRAY)
    ink = {True: gray > 150, False: gray < 130}
    for x, y, w, h, _a in (tuple(int(v) for v in p) for p in st[1:n]):
        cols = np.nonzero((np.abs(gray[y:y + h, x:x + w].astype(int) - int(np.median(gray[max(0, y - 6):y + h + 6, max(0, x - 6):x + w + 6]))) > 90).any(axis=0))[0]
        if not len(cols):
            continue
        # the reading aid of the word sticks to it on the left (ま of 待): only the letter
        gaps = np.nonzero(np.diff(cols) >= max(3, 0.12 * h))[0]
        w = w - int(cols[gaps[-1] + 1]) if len(gaps) else w
        x = x + int(cols[gaps[-1] + 1]) if len(gaps) else x
        q = (x, y, x + w, y + h)
        near = []
        for i, (r, b) in enumerate(zip(regions, boxes)):
            size = _letter(r.text, b)
            if (_core(r.text) and b[3] - b[1] > 1.4 * size and 0.5 * size <= min(w, h) and max(w, h) <= 1.4 * size
                    and -0.2 * size <= q[0] - b[2] <= 1.3 * size and abs(q[1] - b[1]) <= 0.7 * size):
                near.append((abs(q[1] - b[1]) + abs(q[0] - b[2]), i))
        if not near:
            continue
        i = min(near)[1]
        home = mt_bubbles.bubble_of(q, det)
        if home is None or home != mt_bubbles.bubble_of(boxes[i], det):
            continue
        crops = [Image.fromarray(np.ascontiguousarray(image[max(0, y - p):y + h + p, max(0, x - p):x + w + p, :3])) for p in (3, 6, 10)]
        said, sure = reader.baberu.read_batch(crops, with_confidence=True)
        said = [re.sub(r"[\s．…・。、]", "", t) for t in said]
        if len(set(said)) != 1 or not re.fullmatch("[ぁ-んァ-ン]", said[0]) or max(sure) < SURE:
            continue
        r = regions[i]
        mine = ink[min(int(c) for c in r.fg_colors) >= 150]
        _n, _lab, st_, _ = cv2.connectedComponentsWithStats(mine[y:y + h, x:x + w].astype(np.uint8), connectivity=8)
        strokes = [(x + a, y + b, x + a + c, y + b + d) for a, b, c, d, area in (tuple(int(v) for v in p) for p in st_[1:]) if area > 2]
        if not strokes:
            continue
        _join(r, strokes, mine, raw_mask)
        b = boxes[i]
        boxes[i] = (b[0], min(b[1], q[1]), max(b[2], q[2]), max(b[3], q[3]))
        r.text = said[0] + "、" + r.text.lstrip()
        log("its first letter, said twice: %s" % r.text)


def dashes(image, regions, raw_mask, log=lambda s: None, det=None, reader=None):
    """A long dash before or after a speech belongs to it. The finder marks only the
    letters: the dash stayed on the page and the English was written across it, or
    half of it was erased (pages 19, 33, 110, 121, 145; 2026-12-23)."""
    import mt_bubbles
    if not regions:
        return
    gray = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_RGB2GRAY)
    boxes = [tuple(int(v) for v in r.xyxy) for r in regions]
    for i, r in enumerate(regions):
        if not _core(r.text):
            continue
        box = boxes[i]
        size = _letter(r.text, box)
        upright = box[3] - box[1] >= box[2] - box[0]
        ways = [upright]
        if len(_core(r.text)) < 3 and max(box[2] - box[0], box[3] - box[1]) < 1.4 * min(box[2] - box[0], box[3] - box[1]):
            ways = [True, False]                 # one letter says nothing of its direction
        elif not upright and len(_core(r.text)) * size > 1.6 * (box[2] - box[0]):
            ways = [True]                        # a wide block of several columns
        ink = gray > 150 if min(int(c) for c in r.fg_colors) >= 150 else gray < 130
        others = [b for k, b in enumerate(boxes) if k != i]
        home = mt_bubbles.bubble_of(box, det) if det else None
        beside = (lambda q: mt_bubbles.bubble_of(q, det) == home) if home is not None else None
        for after in (False, True):
            got = next((g for g in (_dash(ink, box, w, after, others, size, beside, bool(det) and home is None) for w in ways) if g), [])
            # the reader saw it already: then it is one, on any ground (pages 110, 118, 121)
            read = bool(re.search("[ー―─—][．…！？!?.]*$" if after else "^[ー―─—]", r.text.strip()))
            if not got or not (read or _on_paper(gray, got[0], box, size)):
                continue
            # ――…!!? : the marks go with the dash, so they have to be in the text (page 121)
            loud = [q for q in got[1:] if max(q[2] - q[0], q[3] - q[1]) > 0.35 * size]
            said = ""
            if loud and not re.search("[！？!?]$", r.text.strip()):
                said = _loud(image, loud, reader)
                if not said:                     # not read: they stay as drawn
                    got = [q for q in got if q not in loud]
            _join(r, got, ink, raw_mask)
            if not read:
                r.text = r.text.rstrip() + "――" if after else "――" + r.text.lstrip()
            r.text += said
            log("a dash %s it: %s" % ("after" if after else "before", r.text))


def arrows(shape, regions, raw_mask, log=lambda s: None):
    """A label with an arrow pointing at it: its head was read as one more letter
    (テナル← as テナルく), and the frame between them was erased (page 144)."""
    for r in regions:
        t = r.text.strip()
        x1, y1, x2, y2 = (int(v) for v in r.xyxy)
        if len(r.lines) != 1 or x2 - x1 < 1.5 * (y2 - y1) or not re.fullmatch("[ァ-ヺー]{3,}[くへ＜<〈]", t):
            continue
        cut = int(x1 + (x2 - x1) * (len(t) - 1.15) / len(t))
        r.lines = np.array([[[x1, y1], [cut, y1], [cut, y2], [x1, y2]]], np.int64)
        for name in ("xyxy", "xywh", "center"):
            r.__dict__.pop(name, None)
        sy, sx = raw_mask.shape[0] / float(shape[0]), raw_mask.shape[1] / float(shape[1])
        raw_mask[int(y1 * sy):int(y2 * sy) + 1, int(cut * sx):int(x2 * sx) + 1] = 0
        r.text = t[:-1]
        log("an arrow beside it, no letter: %s" % r.text)


def complete(image, regions, det, reader, raw_mask, log=lambda s: None):
    """Regions cut short get the rest of their text and one more line around it (in
    place). The rest of the letters is added to raw_mask, so they are erased too."""
    import mt_bubbles
    if not det or not regions:
        return
    box_of = lambda r: tuple(int(v) for v in r.xyxy)
    gray = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_RGB2GRAY)
    boxes = [box_of(r) for r in regions]
    # white letters on a dark page: there the dark shapes are the drawing (page 51, 2026-12-25)
    lit = [min(int(c) for c in r.fg_colors) >= 150 for r in regions]
    seen = {False: gray, True: 255 - gray}
    jobs = []
    for i, r in enumerate(regions):
        if not _core(r.text) or mt_bubbles.bubble_of(boxes[i], det) is not None:
            continue
        others = [b for k, b in enumerate(boxes) if k != i]
        jobs += [(i, b, q, size, others) for b, q, size in _candidates(seen[lit[i]], boxes[i], others)]
    if not jobs:
        return
    crops = [Image.fromarray(np.ascontiguousarray(image[y1:y2, x1:x2, :3])) for _i, (x1, y1, x2, y2), *_ in jobs]
    texts, sure = reader.baberu.read_batch(crops, with_confidence=True)
    best = {}
    for (i, box, strokes, letter, others), text, conf in zip(jobs, texts, sure):
        # what says most, in the smallest box: a larger one has hair in it
        rank = (-len(_core(text)), (box[2] - box[0]) * (box[3] - box[1]))
        if (float(conf) >= SURE and goes_on(regions[i].text, text) and fits(regions[i].text, text, boxes[i], strokes, letter)
                and (i not in best or rank < best[i][0])):
            best[i] = (rank, float(conf), strokes, text.strip(), letter, others)
    for i, (_rank, conf, strokes, text, letter, others) in best.items():
        r = regions[i]
        marks, say = _end_marks(seen[lit[i]], strokes, letter, others)
        strokes = strokes + (marks if say else [])
        if say and _WORD.match(text[-1]):
            text += say
        log("cut short by the finder: %s -> %s" % (r.text, text))
        _join(r, strokes, seen[lit[i]] < 130, raw_mask)
        r.text = text
        r.prob = r._mt_prob = conf


def verdict(text, again):
    """A short text outside the bubbles, read three more times with a little more
    around it: [(text, confidence)] -> "fine", "doubt" (a drawing?) or a better reading.

    Lettering says the same each time, 0.9 and up; a collar, teeth, grass and the
    scribbles on a map said something else each time, all under 0.6 (57 texts,
    2026-12-23)."""
    said = [_core(t) for t, _c in again]
    sure = [float(c) for _t, c in again]
    if max(sure) < 0.6:
        return "drawing" if len({*said, _core(text)}) > 1 else "doubt"
    if len(set(said)) == 1 and min(sure) >= 0.95 and said[0] != _core(text) and len(said[0]) == len(_core(text)):
        return again[0][0].strip()               # one letter misread the first time
    return "fine"


def readings(image, boxes, reader):
    """Each place read four times, with more and more room round it -> [[(text, confidence)]]"""
    height, width = image.shape[:2]
    pads = (3, 7, 12, 18)
    crops = []
    for box in boxes:
        x1, y1, x2, y2 = (int(v) for v in box)
        crops += [Image.fromarray(np.ascontiguousarray(
            image[max(0, y1 - p):min(height, y2 + p), max(0, x1 - p):min(width, x2 + p), :3])) for p in pads]
    out = []
    for n in range(0, len(crops), 8):
        t, c = reader.baberu.read_batch(crops[n:n + 8], with_confidence=True)
        out += zip(t, (float(v) for v in c))
    return [out[k:k + 4] for k in range(0, len(out), 4)]


def _pieces(image, box):
    """One column in parts of about seven letters, cut where the least ink is -> [picture] or None."""
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = x2 - x1, y2 - y1
    if w < 8:
        return None
    m = max(2, w // 8)
    a = image[max(0, y1 - m):y2 + m, max(0, x1 - m):x2 + m, :3]
    n, high = int(np.ceil(h / (7.0 * w))), a.shape[0]
    if n < 2:
        return [a]
    gray = a.astype(np.float32).mean(2)
    row = (np.abs(gray - np.median(gray)) > 70).sum(1)
    cuts = [0]
    for k in range(1, n):
        want = high * k // n
        near = range(max(cuts[-1] + w, want - int(1.3 * w)), min(high - w, want + int(1.3 * w)))
        best = min(near, key=lambda q: (row[max(0, q - 1):q + 2].sum(), abs(q - want)), default=None)
        if best is None or row[best] > 0.12 * w:
            return None
        cuts.append(best)
    return [a[max(0, s - 1):e + 1] for s, e in zip(cuts, cuts[1:] + [high])]


def elected(text, sure, wide, column, cost):
    """The first reading against two with more room (wide) and one column by column
    (or None), each (text, confidence) -> the better (text, confidence) or None.

    By votes: said twice at least and more often than the first one, sure once (0.8), and
    better Japanese by the dictionary (cost, a point at least). By the column alone when that
    is nearly certain and far better Japanese. Of 380 texts of three books it changed ten, one of
    them to no use and none for the worse (2026-12-25)."""
    from .read import no_text_of

    said = [r for r in (*wide, column) if r and r[0].strip()]
    mine, first = 1 + sum(_core(t) == _core(text) for t, _c in said), cost(text)
    numbers = lambda t: re.findall("[0-9０-９]+", t)
    best = None
    for t, c in said:
        if _core(t) == _core(text) or numbers(t) != numbers(text) or no_text_of(t):
            continue
        same = [r for r in said if _core(r[0]) == _core(t)]
        top, now = max(q for _t, q in same), min(cost(s) for s, _q in same)
        votes = len(same) >= 2 and len(same) > mine and top >= max(0.8, sure - 0.08) and now <= first - 1
        alone = column and t == column[0] and c >= 0.97 and c > sure + 0.04 and now <= first - 5
        if (votes or alone) and (best is None or now < best[0]):
            best = (now, max(same, key=lambda r: r[1])[0].strip(), float(top))
    return best and best[1:]


def closer(image, units, reader, log=lambda s: None):
    """What the reader was nearly sure of (0.6 to 0.98), read again closer up (in place).

    It sees everything as a square of 224 px: in a bubble of two columns with 18 letters each
    a letter is 12 px high, and ノックしろ (knock!) was read as ックしろ, 0.89 (magic manga, page 62).
    Column by column in short parts: right, 0.99."""
    import mt_words

    jobs, crops = [], []
    for u in units:
        if not 0.6 <= float(u.prob) < 0.98 or len(_core(u.text)) < 3:
            continue
        x1, y1, x2, y2 = (int(v) for v in u.xyxy)
        boxes = [m.xyxy for m in getattr(u, "members", ())]
        upright = boxes and all(b[3] - b[1] > 1.5 * (b[2] - b[0]) for b in boxes)
        parts = [_pieces(image, b) for b in boxes] if upright else [None]
        parts = [] if any(p is None for p in parts) else [q for p in parts for q in p]
        jobs.append((u, len(crops), len(parts)))
        crops += [image[max(0, y1 - d):y2 + d, max(0, x1 - d):x2 + d, :3] for d in (7, 12)] + parts
    if not jobs:
        return
    read = []
    for k in range(0, len(crops), 8):
        t, c = reader.baberu.read_batch([Image.fromarray(np.ascontiguousarray(p)) for p in crops[k:k + 8]],
                                        with_confidence=True)
        read += zip(t, (float(v) for v in c))
    for u, k, n in jobs:
        parts = read[k + 2:k + 2 + n]
        column = ("".join(t.strip() for t, _c in parts), min(c for _t, c in parts)) if parts else None
        got = elected(u.text, float(u.prob), read[k:k + 2], column, mt_words.cost)
        if got:
            log("read again closer up: %s (%.2f) -> %s (%.2f)" % (u.text, u.prob, *got))
            u.text, u.prob = got
            for m in getattr(u, "members", ()):
                m.prob = got[1]


def unsure(image, regions, reader, log=lambda s: None, memory=None):
    """What the reader was not sure of (under 0.6) stays Japanese. Before that it is read
    again with a little more around it: a title was read at 0.47 with the box cutting into
    its first letters and at 0.84 with room (page 36, 2026-12-24). Counts when two readings
    agree and are sure."""
    jobs = [r for r in regions if float(getattr(r, "_mt_prob", 1.0)) < 0.6 and len(_core(r.text)) >= 2]
    # a label says what a sentence of the same page says, and that one was read surely (龍脈柱, page 95)
    sure_ = [_core(r.text) for r in regions if float(getattr(r, "_mt_prob", 1.0)) >= 0.8]
    for r in list(jobs):
        said = _core(r.text)
        if len(re.findall("[一-龯]", said)) >= 2 and len(said) >= 3 and any(said in s for s in sure_):
            log("unsure, but said elsewhere on the page: %s (%.2f)" % (r.text, r._mt_prob))
            r._mt_prob = 0.8
            jobs.remove(r)
    if not jobs:
        return
    for r, again in zip(jobs, readings(image, [r.xyxy for r in jobs], reader)):
        said = memory.settle(r.text, r._mt_prob, again) if memory else agreed(r.text, again)
        if said:
            log("unsure, read again: %s (%.2f) -> %s (%.2f)" % (r.text, r._mt_prob, *said))
            r.text, r._mt_prob = said


def agreed(text, again):
    """[(text, confidence)] -> the reading that came twice and sure, or None."""
    best = None
    for t, c in again:
        same = [float(q) for s, q in again if _core(s) == _core(t)]
        if len(_core(t)) >= 2 and len(same) >= 2 and min(same) >= 0.6 and max(same) >= 0.75 and (best is None or c > best[1]):
            best = (t.strip(), float(c))
    return best


def _enlarged(image, box, blocked, detector):
    """The finder once more, on this spot only and enlarged -> (its lines on the
    page that belong to the text at `box`, their mask, its corner)."""
    pad = max(110, int(0.7 * max(box[2] - box[0], box[3] - box[1])))
    x, y = max(0, box[0] - pad), max(0, box[1] - pad)
    crop = np.ascontiguousarray(image[y:box[3] + pad, x:box[2] + pad, :3])
    k = min(4.0, 1000.0 / max(crop.shape[:2]))
    lines, raw = detector.detect(cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), size=1024)
    area = lambda q: max(0, q[2] - q[0]) * max(0, q[3] - q[1])
    both = lambda p, q: area((max(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), min(p[3], q[3])))
    free = []
    for ln in lines:
        ln.pts = np.round(np.asarray(ln.pts) / k + (x, y)).astype(np.int64)
        for name in ("xyxy",):
            ln.__dict__.pop(name, None)
        q = (*ln.pts.min(axis=0).tolist(), *ln.pts.max(axis=0).tolist())
        if not blocked(q) and area(q):
            free.append((ln, q))
    mine = [f for f in free if both(f[1], box) > 0.25 * min(area(f[1]), area(box))]
    grew = bool(mine)
    while grew:                                  # the columns beside it
        grew = False
        for f in free:
            if any(f is m for m in mine):
                continue
            a = min(f[1][2] - f[1][0], f[1][3] - f[1][1])
            for _ln, q in mine:
                b = min(q[2] - q[0], q[3] - q[1])
                gap = max(max(f[1][0], q[0]) - min(f[1][2], q[2]), max(f[1][1], q[1]) - min(f[1][3], q[3]))
                if gap < 0.5 * b and 0.6 < a / max(1.0, b) < 1.7:
                    mine.append(f)
                    grew = True
                    break
    return [m[0] for m in mine], cv2.resize(raw, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_AREA), (x, y)


def second_look(image, regions, det, reader, detector, raw_mask, log=lambda s: None):
    """-> the regions, without drawings taken for text; short texts outside the bubbles
    found only in part are whole now. detector: a function that gives the text finder.

    Scrawled remarks are small for the finder on a whole page: of a six letter one it
    saw two, and MIN stood beside the rest (page 100)."""
    import mt_bubbles
    if not det or not regions:
        return regions
    boxes = [tuple(int(v) for v in r.xyxy) for r in regions]
    jobs = [i for i, (r, b) in enumerate(zip(regions, boxes))
            if 0 < len(_core(r.text)) <= 8 and min(b[2] - b[0], b[3] - b[1]) <= 90
            and mt_bubbles.bubble_of(b, det) is None]
    if not jobs:
        return regions
    crops = [Image.fromarray(np.ascontiguousarray(image[max(0, b[1] - p):b[3] + p, max(0, b[0] - p):b[2] + p, :3]))
             for b in (boxes[i] for i in jobs) for p in (2, 8, 16)]
    texts, sure = [], []
    for n in range(0, len(crops), 8):
        t, c = reader.baberu.read_batch(crops[n:n + 8], with_confidence=True)
        texts, sure = texts + list(t), sure + list(c)
    gone = set()
    for n, i in enumerate(jobs):
        r, b = regions[i], boxes[i]
        said = verdict(r.text, list(zip(texts[3 * n:3 * n + 3], sure[3 * n:3 * n + 3])))
        if said == "drawing":
            gone.add(i)
        elif said not in ("fine", "doubt"):
            log("read again: %s -> %s" % (r.text, said))
            r.text = said
        if said == "drawing" or (said == "fine" and len(_core(r.text)) > 4):
            continue
        others = [q for k, q in enumerate(boxes) if k != i and k not in gone]

        def blocked(q):
            size = max(1, (q[2] - q[0]) * (q[3] - q[1]))
            return mt_bubbles.bubble_of(q, det) is not None or any(
                max(0, min(q[2], o[2]) - max(q[0], o[0])) * max(0, min(q[3], o[3]) - max(q[1], o[1])) > 0.3 * size for o in others)
        lines, raw, (x, y) = _enlarged(image, b, blocked, detector())
        if not lines:
            if said == "doubt":
                gone.add(i)
            continue
        units = [u for u in reader.read(image, lines) or [] if _core(u.text)]
        text, prob = "".join(u.text.strip() for u in units), min((float(u.prob) for u in units), default=0.0)
        if len(_core(text)) < max(3, 1.5 * len(_core(r.text))) or prob < 0.9:
            continue
        log("found only in part: %s -> %s" % (r.text, text))
        r.text, r.prob, r._mt_prob = text, prob, prob
        r.lines = np.array([ln.pts for ln in lines], np.int64).reshape(-1, 4, 2)
        for name in ("xyxy", "xywh", "center"):
            r.__dict__.pop(name, None)
        boxes[i] = tuple(int(v) for v in r.xyxy)
        full = np.zeros(image.shape[:2], np.uint8)
        full[y:y + raw.shape[0], x:x + raw.shape[1]] = raw
        only = np.zeros_like(full)
        cv2.fillPoly(only, list(r.lines.astype(np.int32)), 255)
        full[only == 0] = 0
        if raw_mask.shape[:2] != full.shape:
            full = cv2.resize(full, (raw_mask.shape[1], raw_mask.shape[0]), interpolation=cv2.INTER_AREA)
        np.maximum(raw_mask, full, out=raw_mask)
    for i in sorted(gone):
        log("a drawing, no text: %s" % regions[i].text)
    return [r for i, r in enumerate(regions) if i not in gone]


if __name__ == "__main__":
    def _test():
        ok = {"more of the same text": goes_on("です", "ですね"),
              "two letters read as a row": goes_on("痛腰", "腰痛いです．．．"),
              "a neighbour's sound is no part of it": not goes_on("ちょっと", "はは．．．ちょっと"),
              "only dots more is nothing new": not goes_on("です", "です．．．"),
              "a scratch is no more text": not goes_on("ぞわわ", "ぞわわっ"),
              "votes for the better Japanese": elected("魔法災を", .95, [("魔法炎を", .96), ("魔法炎を", .95)], None,
                                                       lambda t: 9 if "災" in t else 5) == ("魔法炎を", .96),
              "...not for worse": elected("革命だ", .9, [("草命だ", .92), ("草命だ", .91)], None,
                                          lambda t: 9 if "草" in t else 5) is None,
              "...nor when the first has as many": elected("怖～い", .97, [("怖くい", .98), ("怖くい", .99)], ("怖～い", .86),
                                                           lambda t: 9 if "～" in t else 5) is None,
              "a column nearly certain of itself is enough": elected("ックしろ", .89, [("ックしろ", .88), ("ツクしろ", .8)],
                                                       ("ノックしろ", .99), lambda t: 3 if "ノ" in t else 9) == ("ノックしろ", .99),
              "a number is never voted on": elected("第３話だ", .9, [("第３３話だ", .95), ("第３３話だ", .95)], None,
                                                    lambda t: -len(t)) is None,
              "another reading is not a longer one": not goes_on("くち", "つつおいっ")}
        page = np.full((400, 300), 255, np.uint8)
        for y in (40, 70, 100, 130):
            page[y:y + 20, 100:120] = 0          # four letters; the finder saw two
        page[150:380, 180:290] = 0               # a head beside them
        got = _candidates(page, (97, 37, 123, 93), [])
        ok["the column is followed to its end"] = bool(got) and got[0][0] == (97, 37, 123, 154)
        page[158:161, 109:112] = page[166:169, 109:112] = page[174:177, 109:112] = 0
        ok["the dots behind it belong to it"] = [_end_marks(page, got[0][1], 26, [])[k] for k in (1,)] == ["．．．"]
        page[152:395, 104:112] = 0               # now it runs on into a long line
        ok["a drawing's line is no lettering"] = all(b[3] <= 154 for b, *_ in _candidates(page, (97, 37, 123, 93), []))
        page = np.full((400, 300), 255, np.uint8)
        page[100:300, 100:130] = 0                       # a column of letters, dashes at both ends
        page[20:95, 113:117] = page[306:380, 113:117] = 0
        page[386:390, 105:109] = page[386:390, 120:124] = 0
        ink, row = page < 130, (98, 98, 132, 302)
        ok["a dash before the letters"] = _dash(ink, row, True, False, []) == [(113, 20, 117, 95)]
        ok["a dash after them, with its marks"] = len(_dash(ink, row, True, True, [])) == 3
        ok["the same lying down"] = _dash(ink.T, (98, 98, 302, 132), False, False, []) == [(20, 113, 95, 117)]
        page[0:96, 113:117] = 0
        ok["a panel line is no dash"] = not _dash(page < 130, row, True, False, [])
        page = np.full((400, 300), 255, np.uint8)        # three columns read as one block, letters of 25 px
        page[60:260, 100:190] = 0
        page[62:112, 80:83] = 0                          # its dash in a column of its own on the left
        page[120:124, 80:84] = page[132:136, 80:84] = 0
        page[62:112, 206:209] = 0                        # and one on the right
        ink, block = page < 130, (98, 58, 192, 262)
        ok["a dash in a column of its own after the text"] = (
            len(_dash(ink, block, True, True, [], 25, lambda q: True)) == 3)
        ok["and before it"] = _dash(ink, block, True, False, [], 25, lambda q: True) == [(206, 62, 209, 112)]
        ok["a line beside the text in another bubble is none"] = not _dash(ink, block, True, True, [], 25, lambda q: False)
        ok["a dash on clean paper"] = _on_paper(page, (206, 62, 209, 112), block, 25)
        page[50:200, 201:203] = page[50:200, 213:215] = 0
        ok["a line between the lines of a drawing is none"] = not _on_paper(page, (206, 62, 209, 112), block, 25)
        ok["the size of a letter in a block"] = 18 <= _letter("あ" * 30, (0, 0, 100, 200)) <= 26
        from types import SimpleNamespace
        label = SimpleNamespace(text="テナルく", lines=np.array([[[100, 50], [220, 50], [220, 80], [100, 80]]]), xyxy=(100, 50, 220, 80))
        word = SimpleNamespace(text="ナく", lines=label.lines, xyxy=label.xyxy)
        seen = np.full((400, 300), 255, np.uint8)
        arrows((400, 300), [label, word], seen)
        ok["an arrow beside a label is no letter"] = (label.text == "テナル" and label.lines[0][1][0] < 190
                                                       and not seen[60, 195:220].any() and seen[60, 100:180].all() and word.text == "ナく")
        ok["lettering says the same each time"] = verdict("頼むよー", [("頼むよー", .98), ("頼むよー", .96), ("頼むよー", .95)]) == "fine"
        ok["grass says something else each time"] = verdict("こんなんだ", [("こんなに", .47), ("こんなに", .53), ("こんにちは", .58)]) == "drawing"
        ok["the same, but unsure: look closer"] = verdict("第３話", [("第３話", .39), ("第３話", .44), ("第３話", .39)]) == "doubt"
        ok["an unsure text read right twice with more room"] = agreed("△房やってみたい事", [
            ("△房やってみたい事", .47), ("今度やってみたい事", .77), ("今度やってみたい事．．．", .84), ("今", .9)]) == ("今度やってみたい事．．．", .84)
        said = [SimpleNamespace(text=t, _mt_prob=p, xyxy=(0, 0, 9, 9)) for t, p in
                (("龍脈柱", .53), ("実家に龍脈柱もあったしな", .97))]
        unsure(np.zeros((20, 20, 3), np.uint8), said, None)
        ok["an unsure label that a sentence of the page says too"] = said[0]._mt_prob >= 0.6
        ok["readings that differ or are not sure settle nothing"] = agreed("ずっいん", [("ずっいん", .43), ("ずいん", .6), ("ずっしん", .8), ("ずんっ", .5)]) is None
        ok["one letter misread the first time"] = verdict("微底してるな", [("徹底してるな", .97), ("徹底してるな", .96), ("徹底してるな", .97)]) == "徹底してるな"
        ok["more letters in a wider cut are no better reading"] = verdict("翌週", [("翌週", .96), ("一翌週", .76), ("一翌週", .94)]) == "fine"
        import mt_bubbles
        said = lambda *t: SimpleNamespace(baberu=SimpleNamespace(read_batch=lambda c, with_confidence=False: (
            (list(t), [.95] * 3) if with_confidence else list(t))))
        ok["the marks behind a dash"] = _loud(np.zeros((50, 50, 3), np.uint8), [(5, 5, 9, 30), (15, 5, 19, 30)], said("!!?", "！！？", "11?")) == "！！？"
        ok["marks nobody can read"] = _loud(np.zeros((50, 50, 3), np.uint8), [(5, 5, 9, 30)], said("い", "1", "!")) == ""
        page = np.full((400, 300, 3), 255, np.uint8)
        page[60:180, 100:130] = page[62:88, 160:186] = 0  # a word, and one letter right of it
        old = mt_bubbles.bubble_of
        try:
            for name, read, home, want in (("a first letter said twice", "ま", 1, "ま、待てよ！"),
                                           ("a kanji there is another word", "今", 1, "待てよ！"),
                                           ("nor one outside the bubble", "ま", None, "待てよ！")):
                r = SimpleNamespace(text="待てよ！", fg_colors=(0, 0, 0), xyxy=(98, 58, 132, 182),
                                    lines=np.array([[[98, 58], [132, 58], [132, 182], [98, 182]]]))
                raw = np.where(page[..., 0] < 130, 255, 0).astype(np.uint8)
                mt_bubbles.bubble_of = lambda b, det, home=home: home
                stutter(page, [r], raw, [1], said(read, read, read))
                ok[name] = r.text == want and len(r.lines) == (2 if want[0] == "ま" else 1)
        finally:
            mt_bubbles.bubble_of = old
        for name, fine in ok.items():
            print("  PASS " if fine else "  FAIL ", name)
        if all(ok.values()):
            print("ALL PASS")
            return 0
        return 1
    raise SystemExit(_test())
