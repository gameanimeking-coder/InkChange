"""
mtengine.read  -  read the text in the detected lines
=====================================================
Written for InkChange.

  1. reading direction of each line, by majority within nearby lines
  2. every line straightened into a 48 px strip (for its colours)
  3. lines grouped into reading units (one speech, usually) - Baberu reads a
     whole unit at once, which is how it was trained (bubble crops)
  4. each unit cropped upright at its natural size and read by Baberu OCR,
     all of a page's units in one GPU batch (app/mt_baberu.py)
  5. colours measured per line from its strip (app/mt_colours.py), unit
     confidence from Baberu's own certainty; units it cannot read (below
     min_conf) are dropped - they are almost always not text

Fixed compared with the reference engine: there, a unit's colours and
confidence were averaged over lines picked by position in the DETECTION
order while the units themselves were in SORTED order, so a unit could get
another line's colours. Here every unit keeps its own lines.
"""
from __future__ import annotations

import re

import cv2
import numpy as np
from PIL import Image

from . import digits, group
from .types import TextLine

LINE_STRIP = 48


def _directions(lines):
    """[(index, direction)] in the reference order: groups of nearby lines,
    each sorted along its majority direction."""
    out = []
    for g in group.linked(lines, range(len(lines)), aspect_tol=1.0):
        ids = list(g)
        d = group.majority(lines, ids)
        if d == "h":
            ids = sorted(ids, key=lambda i: lines[i].aabb[1] + lines[i].aabb[3] // 2)
        else:
            ids = sorted(ids, key=lambda i: -(lines[i].aabb[0] + lines[i].aabb[2]))
        out.extend((i, d) for i in ids)
    return out


def _unit_outline(members, prob):
    """One outline around several lines: the smallest rotated rectangle
    around each next line and the outline so far (reference behaviour)."""
    from shapely.geometry import Polygon
    base = members[0]
    for ln in members[1:]:
        rect = np.array(Polygon([*base.pts, *ln.pts]).minimum_rotated_rectangle.exterior.coords[:4])
        base = TextLine(rect, "", prob)
    return base


# ば read as は, ぱ or ぼ (outlined letters): none of these is a word, and the
# translator made "MY BOA" and "OHAACHAN" of them.
_GRANDMA = re.compile(r"[おわは][はぱぼば]あ(?=ちゃ)")


_WORD = re.compile(r"[ぁ-ゖァ-ヺ一-龯々]")


def _as_print(crop):
    """White letters on a dark banner as the reader knows them best -> views:
    black on white, and the same without the ornaments at both ends. [] if the
    line is no such banner."""
    import mt_colours
    fg, bg = (np.asarray(c, int) for c in mt_colours.line_colours(crop))
    if fg.min() < 150 or bg.max() >= 110:
        return []
    c = np.array(np.asarray(crop)[..., :3], np.uint8)
    lit = np.abs(c.astype(int) - bg).max(axis=2) > 60
    # the page beyond the banner reaches in at the corners: no lettering
    import cv2
    _n, part = cv2.connectedComponents((np.abs(c.astype(int) - bg).max(axis=2) > 24).astype(np.uint8), connectivity=8)
    page = np.isin(part, [k for k in (part[0, 0], part[0, -1], part[-1, 0], part[-1, -1]) if k])
    if page.any() and page.sum() < 0.5 * page.size:
        c[page] = bg
        lit &= ~page
    negative = 255 - c
    views = [negative]
    wide = c.shape[1] >= c.shape[0]
    run = lit.any(axis=0 if wide else 1)
    at = np.nonzero(run)[0]
    if len(at):
        pieces = []
        for a, b in ((g[0], g[-1]) for g in np.split(at, np.nonzero(np.diff(at) > 1)[0] + 1)):
            if pieces and a - pieces[-1][1] < 0.2 * min(c.shape[:2]):
                pieces[-1][1] = b
            else:
                pieces.append([a, b])
        if len(pieces) >= 3:
            a, b = max(0, pieces[1][0] - 3), pieces[-2][1] + 4
            views.append(np.ascontiguousarray(negative[:, a:b] if wide else negative[a:b]))
    return views


def _banners(crops, texts, confs, baberu):
    """Unsure readings of white-on-black lines, read again as black on white.

    ゼロ on a chapter banner became セロ (0.48) and "MAGIC CELLS", 第３話 stayed
    Japanese at 0.40: 0.85 and 0.96 this way (2026-12-23). A view that lost
    letters of the first reading does not count: the end was no ornament."""
    jobs = [(i, v) for i, conf in enumerate(confs) if conf < 0.9 for v in _as_print(crops[i])]
    if not jobs:
        return
    read, sure = baberu.read_batch([Image.fromarray(v) for _i, v in jobs], with_confidence=True)
    count = [len(_WORD.findall(t)) for t in texts]
    for (i, _v), text, conf in zip(jobs, read, sure):
        if conf >= 0.8 and conf > confs[i] and len(_WORD.findall(text)) >= max(1, count[i]):
            texts[i], confs[i] = text, conf


def _spans(filled):
    edge = np.diff(np.r_[0, np.asarray(filled).astype(np.int8), 0])
    return [(int(a), int(b)) for a, b in zip(np.nonzero(edge == 1)[0], np.nonzero(edge == -1)[0])]


def _column(image, box):
    """The page itself around one very long column, a little wider than it was found:
    the 3 of 第３話 is wider than the letters and lost its edges. None if not that long."""
    x, y, w, h = (int(round(v)) for v in box)
    if w < 8 or h < 11 * w:
        return None
    m = max(2, w // 8)
    return np.ascontiguousarray(image[max(0, y - m):y + h + m, max(0, x - m):x + w + m, :3])


def _parts(crop):
    """One long column cut at its wide gaps, each part short enough for the reader
    (longer ones as two columns side by side) -> [(picture, is a dash)] or []."""
    a = np.asarray(crop)[..., :3]
    h, w = a.shape[:2]
    if w < 8 or h < 8 * w:
        return []
    gray = a.astype(np.float32).mean(2)
    paper = float(np.median(gray))
    ink = np.abs(gray - paper) > 70
    parts = []
    for y1, y2 in _spans(ink.sum(1) > 1):             # a stray pixel is no ink
        if parts and y1 - parts[-1][1] < 0.45 * w:
            parts[-1][1] = y2
        else:
            parts.append([y1, y2])
    out = []
    for y1, y2 in parts:
        view = a[max(0, y1 - 3):y2 + 3]
        n = int(np.ceil((y2 - y1) / (9.0 * w)))
        if n > 1:
            row = ink[y1:y2].sum(1)
            cuts = [0]
            for k in range(1, n):              # between two letters: where the least ink is
                want = (y2 - y1) * k // n
                near = range(max(cuts[-1] + w, want - int(1.2 * w)), min(len(row) - w, want + int(1.2 * w)))
                best = min(near, key=lambda q: (row[q], abs(q - want)), default=None)
                if best is None or row[best] > 0.12 * w:
                    return []
                cuts.append(best)
            cuts.append(y2 - y1)
            rows = [a[y1 + s:y1 + e] for s, e in zip(cuts, cuts[1:])]
            gap = w // 2
            view = np.empty((max(len(r) for r in rows) + 2 * gap, n * (w + gap) + gap, 3), a.dtype)
            view[:] = np.median(a[np.abs(gray - paper) < 12], axis=0)
            for k, r in enumerate(rows):
                x = view.shape[1] - (k + 1) * (w + gap)
                view[gap:gap + len(r), x:x + w] = r
        # a little paper around it: cut to the edge, 第３話 was read right but at 0.73
        m = max(2, w // 10)
        view = np.pad(view, ((m, m), (m, m), (0, 0)), "edge")
        out.append((Image.fromarray(np.ascontiguousarray(view)), y2 - y1 < 0.45 * w))
    return out


def _long(crops, texts, confs, baberu):
    """Unsure readings of one very long column, read again in parts.

    The reader sees everything as a square of 224 px; a chapter title of 20 letters
    under one another is crushed in it: 第３話─魔力ゼロだが、一戦交えてみた on a contents
    page came out as 第３０歳一度力ゼロ (0.49) and stayed Japanese. In parts: 0.93 and
    1.00 (2026-12-23). Taken only when the reader is sure of every part."""
    jobs = [(i, p) for i, c in enumerate(crops) if c is not None and confs[i] < 0.9
            for p in [_parts(c)] if any(not dash for _v, dash in p)]
    views = [v for _i, p in jobs for v, dash in p if not dash]
    if not views:
        return
    read, sure = baberu.read_batch(views, with_confidence=True)
    got = iter(zip(read, sure))
    for i, p in jobs:
        said = [("─", 1.0) if dash else next(got) for _v, dash in p]
        least = min(float(c) for _t, c in said)
        if least >= 0.85 and least > confs[i] and all(t.strip() for t, _c in said):
            texts[i], confs[i] = "".join(t.strip() for t, _c in said), least


def _block(image, lines, texts, confs, baberu):
    """Many columns at once are too much for the reader: eight of handwriting came out as nonsense, another nonsense the
    second time, and the whole afterword stayed Japanese as "invented" (2026-12-27). What it is not sure of is read column by column"""
    for i, own in enumerate(lines):
        if confs[i] >= 0.8 or len(own) < 4 or len(texts[i].strip()) < 25:
            continue
        own = sorted((ln for ln in own if ln.aabb[3] > 1.3 * ln.aabb[2]), key=lambda ln: -(ln.aabb[0] + ln.aabb[2] / 2))
        if len(own) < 4:                             # not written downwards
            continue
        cut = []
        for ln in own:
            x, y, w, h = ln.aabb
            way = getattr(ln, "crop_direction", None)
            cut.append(Image.fromarray(ln.crop(image, "h", h)))
            ln.crop_direction = way                  # joining the lines asks for it later
        said, sure = baberu.read_batch(cut, with_confidence=True)
        size = np.array([max(1, len(t.strip())) for t in said], float)
        mean = float(np.dot(sure, size) / size.sum())
        if mean > confs[i] and all(t.strip() for t in said):
            texts[i], confs[i] = "".join(t.strip() for t in said), mean


# What the reader says when it sees no Japanese at all (invented writing on a map, an
# English subtitle, a bookcase): polite filler, never quite sure of it.
_FILLER = re.compile("それでも、?$|それでも(?:ない|いい)でしょうか|それはそういうこと|^そういうことで|このようになってしま")


def no_text_of(text):
    """Filler, foreign print or a bare row of waves (a dotted path on a map)?"""
    t = text.strip()
    return bool(_FILLER.search(t) or len(re.findall("[A-Za-z]", t)) >= 6 or re.fullmatch("[～~ー─―]{6,}", t))


def _upright(image, gray, line):
    """A sideways line that leans, turned upright: 6 of 8 tilted signs were read right so, 4 as they stood (2026-12-27)"""
    x1, y1, x2, y2 = (int(v) for v in line.xyxy)
    if not x2 - x1 > 1.1 * (y2 - y1) > 20:
        return None
    lean = group.lean(gray, (x1, y1, x2, y2))
    if abs(lean) < 5:
        return None
    import mt_slant
    row = mt_slant.look(image, (x1, y1, x2, y2), lean)
    if row is None:
        return None
    (a, b, c, d), m = row.box, 4 * mt_slant.ZOOM
    return Image.fromarray(row.upright(np.ascontiguousarray(image[..., :3]))[max(0, b - m):d + m, max(0, a - m):c + m])


# a wide letter by hand in a row falls into its halves: ルミール村 was read ルミール本寸 (2026-12-28, d 045)
_HALVES = {"木寸": "村", "本寸": "村", "火田": "畑", "日月": "明", "女子": "好", "田丁": "町", "禾火": "秋", "木木": "林", "言舌": "話",
           "金失": "鉄", "土成": "城", "舟白": "船", "馬尺": "駅", "食反": "飯", "金艮": "銀", "木交": "校", "弓長": "張", "山奇": "崎"}


def _whole_letters(text):
    """Halves put together again where that is better Japanese by the dictionary"""
    import mt_words
    for two, one in _HALVES.items():
        if two in text and mt_words.cost(text.replace(two, one)) <= mt_words.cost(text) - 1:
            text = text.replace(two, one)
    return text


def _invented(crops, texts, confs, baberu):
    """[0, 1, 2]: readings that are not of any text; 2 = in a bubble neither (a map on a
    table is taken for one). Real lettering says the same when the
    cut-out is a little wider: all 107 readings surer than 0.8 did, and 25 of 42 below
    that did not (2026-12-23). Only those are read again."""
    from .exchange import _likeness
    out = [2 if conf < 0.8 and no_text_of(t) else 0 for t, conf in zip(texts, confs)]
    ask = [i for i, conf in enumerate(confs) if conf < 0.8 and not out[i] and _WORD.search(texts[i])]
    if ask:
        import cv2

        def other(some, wide):
            """Those of some that read otherwise with a little more paper round them"""
            views = []
            for i in some:
                c = np.asarray(crops[i])[..., :3]
                p = max(3, int(wide * min(c.shape[:2])))
                views.append(Image.fromarray(cv2.copyMakeBorder(c, p, p, p, p, cv2.BORDER_REPLICATE)))
            off = []
            for i, again in zip(some, baberu.read_batch(views) if views else ()):
                a, b = ("".join(_WORD.findall(t)) for t in (texts[i], again))
                if a != b and (len(a) < 3 or _likeness(a, b) < 0.5):
                    off.append(i)
            return off
        bad = other(ask, 0.12)
        # a long text gets a third look: a large slanted sign was read well, once otherwise, and stayed Japanese
        # (d 119). Scribbles say something new each time
        long = [i for i in bad if len(_WORD.findall(texts[i])) >= 6]
        still = other(long, 0.05)
        for i in bad:
            out[i] = int(i not in long or i in still)
    return out


class Reader:
    def __init__(self):
        import mt_baberu
        self.baberu = mt_baberu.BaberuReader()

    def read(self, image, lines, min_conf=0.2):
        """-> list of reading units (TextLine with .text, .prob, colours, and
        .members = the lines it was read from)."""
        import mt_colours
        if not lines:
            return []
        lines = list(lines)
        # hair beside a column: its box holds letters of the column, and they were read twice (2026-12-28, b 027)
        drawing = group.beside_text(lines)
        beside = [tuple(int(v) for v in lines[i].xyxy) for i in sorted(drawing)]
        lines = [ln for i, ln in enumerate(lines) if i not in drawing]
        # 1-2: direction and 48 px strip per line (sets each line's crop_direction)
        strips = {}
        for i, d in _directions(lines):
            strips[i] = lines[i].crop(image, d, LINE_STRIP)

        # 3: reading units
        units = []
        home = group.fields(image)
        for g in group.linked(lines, range(len(lines)), home, aspect_tol=1.3, size_tol=2.0,
                              char_gap=1.0, char_gap2=3.0):
            for part in group.split(lines, g):
                ids = list(part)
                d = group.majority(lines, ids, break_ties_by_shape=True)
                ids = group.reading_sorted(lines, ids, d)
                members = [lines[i] for i in ids]
                prob = sum(m.prob for m in members) / len(members)
                outline = members[0] if len(members) == 1 else _unit_outline(members, prob)
                units.append((outline, ids))

        # units in reading-direction order, each keeping its own lines
        order = _directions([u[0] for u in units])
        units = [(units[k][0], units[k][1], d) for k, d in order]

        # 4: crop each unit upright at natural size, read all at once
        crops = []
        gray = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_RGB2GRAY)
        for outline, _ids, d in units:
            x, y, w, h = outline.aabb
            turned = _upright(image, gray, outline)
            outline._mt_turned = turned is not None
            crops.append(turned or Image.fromarray(outline.crop(image, "h", w if d == "h" else h)))
        texts, confs = (list(v) for v in self.baberu.read_batch(crops, with_confidence=True))
        _banners(crops, texts, confs, self.baberu)
        _long([_column(image, u[0].aabb) if len(u[1]) == 1 else None for u in units], texts, confs, self.baberu)
        _block(image, [[lines[i] for i in ids] for _o, ids, _d in units], texts, confs, self.baberu)
        invented = _invented(crops, texts, confs, self.baberu)

        # what cannot be read together is read piece by piece: a heading and a scrap of the button below it were
        # nonsense, and the heading stayed Japanese without a word about it (2026-12-27, d 120)
        # Also what was judged invented: another reader was 0.3 sure of the same nonsense, not 0.1 (2026-12-28)
        alone = [(k, i) for k, u in enumerate(units) if len(u[1]) > 1 and (confs[k] < min_conf or invented[k]) for i in u[1]]
        if alone:
            pieces = [Image.fromarray(lines[i].crop(image, units[k][2], (lines[i].aabb[3] if units[k][2] == "h" else lines[i].aabb[2]))) for k, i in alone]
            said, sure = (list(v) for v in self.baberu.read_batch(pieces, with_confidence=True))
            empty = _invented(pieces, said, sure, self.baberu)
            for (k, i), text, conf, nothing in zip(alone, said, sure, empty):
                if conf >= max(0.6, confs[k]) and text.strip() and not nothing:
                    confs[k] = min(confs[k], min_conf / 2)       # the piece speaks for itself, not the nonsense
                    units.append((lines[i], [i], units[k][2]))
                    texts.append(text), confs.append(conf), invented.append(nothing)
        self.unread = beside + [tuple(int(v) for v in u[0].xyxy) for u, conf in zip(units, confs) if conf < min_conf]

        # 5: colours per line, confidence per unit
        out = []
        for (outline, ids, _d), text, conf, nothing in zip(units, texts, confs, invented):
            if conf < min_conf or not text.strip():
                continue
            if _d == "h":
                text = _whole_letters(text)
            if _d == "v":
                text = digits.fix(text, image, [lines[i].xyxy for i in ids])
            kept = []
            paper = mt_colours.paper_around(image, outline.aabb)
            for i in ids:
                fg, bg = mt_colours.right_way_round(*mt_colours.line_colours(strips[i]), paper, strips[i])
                ln = lines[i]
                ln.prob = conf
                ln.fg_r, ln.fg_g, ln.fg_b = fg
                ln.bg_r, ln.bg_g, ln.bg_b = bg
                kept.append(ln)
            area = sum(m.area for m in kept)
            outline.prob = float(np.exp(sum(np.log(max(m.prob, 1e-6)) * m.area for m in kept) / max(area, 1)))
            fg, bg = mt_colours.main_colour([(m.fg_colors, m.bg_colors) for m in kept], [m.area for m in kept])
            outline.fg_r, outline.fg_g, outline.fg_b = (int(v) for v in fg)
            outline.bg_r, outline.bg_g, outline.bg_b = (int(v) for v in bg)
            outline.text = _GRANDMA.sub("おばあ", text)
            outline.members = kept
            outline.invented = nothing
            outline._mt_home = where = home(outline)
            outline._mt_sign = home.shape(where[0]) if where and where[2] else None
            out.append(outline)
        return out
