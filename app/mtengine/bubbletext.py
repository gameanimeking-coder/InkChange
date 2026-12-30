"""Text the finder passed by, and which text to leave as drawn.

The finder's strict setting misses stylised moans and some real speech; its
loose setting finds more but breaks up lines that were fine and picks up
drawings. So: the strict lines always, a loose line only where no strict line
is, and then every bubble that still has no text is read as a whole.
Sounds drawn into the artwork (outside bubbles) are dropped here. See
mt_moans.py for what is a moan, a sound, a word.
"""
from __future__ import annotations

import mt_trouble
import os
import re

import cv2
import numpy as np
from PIL import Image

import mt_bubbles
import mt_colours
import mt_moans

from . import notices, sounds

# sounds drawn into the artwork, for the Manual window only: far too eager for
# speech (it takes creases for letters), so the reader has to agree
FAINT = (dict(text_threshold=0.1, box_threshold=0.12), dict(text_threshold=0.05, box_threshold=0.06))
LOOSE = dict(text_threshold=0.4, box_threshold=0.5)
_KANJI = re.compile(r"[一-龯]")
_IMPACT = re.compile(r"^[パバガドビブゴズグ][ァ-ヴッ]{0,3}$")


def whole_bubbles():
    """Is reading bubbles without found text as a whole switched on?"""
    return os.environ.get("MT_WHOLE_BUBBLES", "1") == "1"


def _box(line):
    return tuple(int(v) for v in line.xyxy)


def add_lines(strict, loose):
    """-> (lines, ids of the added ones)"""
    boxes = [_box(l) for l in strict]
    new = [l for l in loose
           if not any(mt_bubbles._box_overlap(_box(l), b) > 0.2 or mt_bubbles._box_overlap(b, _box(l)) > 0.2
                      for b in boxes)]
    return list(strict) + new, {id(l) for l in new}


def _ink(image, unit):
    """Lettering inside a bubble (or lobe), without its outline: bool page crop, x, y"""
    m, x0, y0 = unit[0], unit[1], unit[2]
    h, w = m.shape
    e = max(3, int(0.08 * min(h, w)))
    core = cv2.erode(np.pad(m.astype(np.uint8), 1), np.ones((e, e), np.uint8))[1:-1, 1:-1] > 0
    part = np.ascontiguousarray(image[y0:y0 + h, x0:x0 + w, :3])
    core = core[:part.shape[0], :part.shape[1]]
    grey = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(part, cv2.COLOR_RGB2HSV)
    paper = float(np.median(grey[core])) if core.any() else 0
    if paper < 200:                       # dark or toned: not measured this way
        return np.zeros(core.shape, bool), x0, y0, core
    # The found shape often spills over its own drawn outline. Look at whole
    # strokes, on a wider piece of the page: one that runs around the bubble or
    # goes on outside it is outline or artwork, not lettering.
    g = 12
    X, Y = max(0, x0 - g), max(0, y0 - g)
    wide = np.ascontiguousarray(image[Y:y0 + h + g, X:x0 + w + g, :3])
    # anything clearly unlike the paper: thin coloured strokes are pale (the
    # 一 of a green 一人 was missed)
    white = np.median(part[core], axis=0) if core.any() else np.array([255, 255, 255])
    every = np.abs(wide.astype(np.int16) - white.astype(np.int16)).max(axis=2) > 70
    inner = np.zeros(every.shape, bool)
    at = np.s_[y0 - Y:y0 - Y + core.shape[0], x0 - X:x0 - X + core.shape[1]]
    if len(unit) > 5 and unit[5]:
        # The outline was traced: what is dark inside it is lettering, also where it
        # touches the line (the ん of んふーっ stayed on the page). Only scraps of the
        # line itself, never more than 2 px from the edge, are not.
        shape = m[:core.shape[0], :core.shape[1]]
        ink = every[at] & shape
        deep = cv2.distanceTransform(np.pad(shape, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        n, lab = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
        good = np.zeros(n, bool)
        good[np.unique(lab[ink & (deep > 2)])] = True
        good[0] = False
        return good[lab], x0, y0, core
    inner[at] = core
    n, lab, st, _ = cv2.connectedComponentsWithStats(every.astype(np.uint8), connectivity=8)
    inside = np.bincount(lab[inner], minlength=n)
    good = (inside >= 0.9 * st[:, cv2.CC_STAT_AREA]) & ~(
        (st[:, cv2.CC_STAT_WIDTH] >= 0.7 * w) & (st[:, cv2.CC_STAT_HEIGHT] >= 0.7 * h))
    good[0] = False
    return (good[lab] & inner)[at], x0, y0, core


def _whole(image, unit, others=()):
    """-> (box, ink mask) of a bubble's lettering without its hearts, or None"""
    ink, x0, y0, core = _ink(image, unit)
    n = int(ink.sum())
    if n < 60 or not 0.02 < n / max(1, int(core.sum())) < 0.45:
        return None
    ys, xs = np.nonzero(ink)
    full = (x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1)
    try:
        import mt_typeset
        for *_b, heart in mt_typeset.find_hearts(image, full, black=False):
            ink &= ~heart[y0:y0 + ink.shape[0], x0:x0 + ink.shape[1]]
    except Exception:
        mt_trouble.note()
        pass                                    # with its hearts, then
    # drop dust, but keep a stroke whole when part of it is solid: the bar of 一
    # is one pixel thin and stayed on the page
    solid = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    n, lab = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    good = np.zeros(n, bool)
    good[np.unique(lab[solid])] = True
    good[0] = False
    ink = good[lab]
    if int(ink.sum()) < 60:
        return None
    ys, xs = np.nonzero(ink)
    H, W = image.shape[:2]
    box = (max(0, x0 + int(xs.min()) - 4), max(0, y0 + int(ys.min()) - 4),
           min(W, x0 + int(xs.max()) + 5), min(H, y0 + int(ys.max()) + 5))
    # Black hearts stay on the page; mt_typeset sets them under the English. The
    # box keeps them, so the reader sees the bubble as ever: without them 7 of
    # 90 readings changed, not for the better.
    if os.environ.get("MT_TS_BLACK_HEARTS", "1").strip().lower() not in ("0", "false", "no"):
        import mt_hearts
        x1, y1, x2, y2 = box
        for a, b, c, d, heart in mt_hearts.find(image[y1:y2, x1:x2]):
            # with its soft edge, or a grey rim is erased round it
            heart = cv2.dilate(heart.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            t, l = max(0, y1 - y0), max(0, x1 - x0)
            part = ink[t:y2 - y0, l:x2 - x0]
            dy, dx = y0 + t - y1, x0 + l - x1
            part &= ~heart[dy:dy + part.shape[0], dx:dx + part.shape[1]]
        if int(ink.sum()) < 20:
            return None                          # nothing but hearts
    return box, (ink, x0, y0)


def _unit(image, box, text, ink):
    from .types import TextLine
    x1, y1, x2, y2 = box
    mask, x0, y0 = ink
    px = image[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1], :3][mask]
    fg = tuple(int(v) for v in np.median(px, axis=0))
    u = TextLine(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.int64), text, 1.0, fg, (255, 255, 255))
    u.members = [u]
    return u


def behind(box, over, what):
    """Does this writing stand over a person (or scenery)? over: [(box, {"person", "scenery"})] of finder.py"""
    x1, y1, x2, y2 = box
    on = all_ = 0
    for (a, b, c, d), kinds in over:
        n = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
        all_ += n
        on += n if what in kinds else 0
    return on > 0.5 * max(1, all_)


def complete(image, units, added, raw_mask, reader, log=lambda s: None, whole=None, drawn=None, names=(), aside=None, over=()):
    """The page's units with every bubble read -> units (whole gets
    (box, text, ink) of the bubbles read as one; mask.erase uses the ink).
    drawn gets what is left as drawn, for the Manual window.
    names: the people of the book so far; a name on a list or a sign is no sound.
    aside gets (unit, its entry in drawn) of the sounds: once the whole book is read, some
    turn out to be names."""
    drawn = [] if drawn is None else drawn
    whole = [] if whole is None else whole
    det = mt_bubbles.detect(image)
    if not det:
        return [u for u in units if not any(id(m) in added for m in u.members)]
    kept, impacts = [], []
    usual = [u.font_size for u in units if mt_bubbles.bubble_of(_box(u), det) is not None]
    usual = float(np.median(usual)) if usual else 0.0

    def in_the_picture(u, box):
        """Writing outside the bubbles that our own finder found and that is no speech: a sound by the dictionary, one
        Latin letter by itself (a scrap), a cry drawn large or over a person. The artist's stay (the user's choice)"""
        t = mt_moans.bare(u.text)
        if mt_moans.is_drawn(u.text) or re.fullmatch(r"[A-Za-zＡ-Ｚａ-ｚ0-9０-９]", t):
            return True
        large = usual and u.font_size > 1.6 * usual
        if large and len(t) <= 3 and not mt_moans.is_said(u.text) and re.fullmatch(r"[ぁ-ゖァ-ヺー]+", t) and (behind(box, over, "person") or behind(box, over, "scenery")):
            return True
        return mt_moans.is_moan(u.text) and not re.search("[？?]", u.text) and bool(large or behind(box, over, "person"))
    from .tails import _letter
    speech = [_letter(u.text, _box(u)) for u in units if u.prob >= 0.8 and mt_bubbles.bubble_of(_box(u), det) is not None]
    speech = float(np.median(speech)) if len(speech) >= 3 else 0.0
    for u in units:
        box, new = _box(u), all(id(m) in added for m in u.members)
        inside = mt_bubbles.bubble_of(box, det) is not None
        # letters more than two and a half times as large as the page's speech: a sound by the dictionary, or read
        # unsurely (オ as へぇ, 0.6) -> the artist's, whatever paper it stands on
        if speech and _letter(u.text, box) > 2.5 * speech and (mt_moans.is_sound(u.text) or u.prob < 0.8) and not _KANJI.search(u.text or ""):
            inside = False
            if not mt_moans.is_sound(u.text):
                log("left as drawn (large and unsure): %s" % u.text)
                sounds.note(drawn, u)
                continue
        named = u.prob >= 0.8 and re.sub(r"[^\w]", "", u.text) in names
        # a katakana word in a frame of its own is a name on a map or a sign, no sound (group.fields)
        framed = (getattr(u, "_mt_home", None) or (0, False, False))[2] and len(mt_moans.bare(u.text)) >= 3 and u.prob >= 0.8 and not mt_moans.is_drawn(u.text)
        if not inside and not named and not framed and (mt_moans.is_sound(u.text) or (over and in_the_picture(u, box)) or (new and not (_KANJI.search(u.text) and u.prob >= 0.8))):
            log("left as drawn (a sound in the artwork): %s" % u.text)
            had = len(drawn)
            sounds.note(drawn, u)
            if aside is not None:
                aside.append((u, drawn[-1] if len(drawn) > had else None))
            continue
        if u.prob < 0.85 and all(getattr(m, "_mt_again", False) for m in u.members):
            log("left as drawn (found in the second round, not surely read): %s" % u.text)
            sounds.note(drawn, u)
            continue
        if getattr(u, "invented", 0) > (1 if inside else 0):
            log("left as drawn (no text the reader knows): %s" % u.text)
            sounds.note(drawn, u)
            continue
        if new and inside and _IMPACT.match(mt_moans.bare(u.text)):
            impacts.append(box)
            sounds.note(drawn, u)
            continue
        if new and u.prob < 0.6 and not mt_moans.is_moan(u.text):
            continue                                       # read again below, as a whole
        if inside and mt_moans.is_moan(u.text):
            u.prob = 1.0                                   # fixed wording: nothing to be unsure of
            for m in u.members:
                m.prob = 1.0
        kept.append(u)

    # MT_WHOLE_BUBBLES=0 turns this off. It once erased part of the outline of
    # 12 of 128 bubbles: the eraser's margin is 30% of the text size, and here
    # that was the whole bubble. Now exactly the ink goes (mask.erase); measure
    # with parity/outlines.py.
    if not whole_bubbles():
        return kept
    from . import reread
    return reread.bubbles(image, kept, det, impacts, reader, log, whole, drawn, raw_mask)


def is_title(text):
    """Could this be the name of a book? A name is made of nouns (魔力ゼロの最強賢者); who speaks says I and you, has verbs and
    ends in ! or ... By size alone a dozen pages of a magazine kept their speech in Japanese (2026-12-28)"""
    import mt_context
    t = "".join((text or "").split())
    if not t or re.search("[！？!?…。、]|．{2,}|[ー―]$", t):
        return False
    try:
        words = [(w.surface, getattr(w.feature, "pos1", "")) for w in mt_context._tag(t)]
    except Exception:                                # no dictionary: by its letters
        mt_trouble.note()
        return len(re.findall("[ぁ-ゖ]", t)) <= 0.34 * len(t)
    return all(p in ("名詞", "接頭辞", "接尾辞", "形状詞", "補助記号", "記号", "空白") or p == "助詞" and s in "のと" for s, p in words)


def without_logos(image, regions, det, log=lambda s: None):
    """-> the regions without the title logo of a title page, and what stands in it.

    A logo is drawn, not written: erased it left coloured smudges (page 11), one of its
    letters became MA (page 1), and each title page named the book differently (2026-12-23).
    A title page has no speech bubble with text, and the logo's letters lie side by side,
    huge; a shout that size runs top to bottom."""
    boxes = [_box(r) for r in regions]
    if any(i is not None and not mt_bubbles.is_sign(i, det) for i in (mt_bubbles.bubble_of(b, det or []) for r, b in zip(regions, boxes) if not notices.is_label(r.text))):
        return regions
    c = np.asarray(image)[::4, ::4, :3].astype(np.int16)
    cover = float((c.max(axis=2) - c.min(axis=2) > 50).mean()) > 0.25
    logos = []
    for r, b in zip(regions, boxes):
        rows = [q for q in np.asarray(r.lines, np.int64).reshape(-1, 4, 2)]
        size = max(min(int(np.ptp(q[:, 0])), int(np.ptp(q[:, 1]))) for q in rows)
        # a caption of three rows is one block: its height was taken for a letter's, and four pages stayed Japanese (2026-12-28)
        size = min(size, 1.1 * (sum(int(np.ptp(q[:, 0])) * int(np.ptp(q[:, 1])) for q in rows) / max(1, len("".join((r.text or "").split())))) ** 0.5)
        # on a cover in colour it may run downwards as well (d 001)
        flat = cover or sum(np.ptp(q[:, 0]) for q in rows) >= sum(np.ptp(q[:, 1]) for q in rows)
        # what stands in a bubble or a frame is no logo, on a cover either
        # and a long name may run downwards on any title page (…した聖獣使い、竜の背中で開拓ライフ: its verb made it a speech, 2026-12-29)
        named = len("".join((r.text or "").split())) >= 8 and notices.ends_as_name(r.text)
        if size >= 0.04 * image.shape[0] and mt_bubbles.bubble_of(b, det or []) is None and (flat and (cover or is_title(r.text)) or named):
            logos.append((b, size))
    if not logos:
        return regions
    kept = []
    for r, b in zip(regions, boxes):
        # its own subtitle: over, in or right under it, not a sentence elsewhere on the page
        # and as short as one: an afterword of 80 letters under its heading stayed Japanese (2026-12-27)
        if cover and len(logos) > 1 or mt_bubbles.bubble_of(b, det or []) is None and len("".join((r.text or "").split())) <= 40 and any(b[0] < q[2] and b[2] > q[0] and b[1] < q[3] + 0.6 * size and b[3] > q[1] - 0.6 * size for q, size in logos):
            log("left as drawn (the title): %s" % r.text)
        else:
            kept.append(r)
    return kept


def restore(regions, whole):
    """Later steps read regions again, line by line: put back what a bubble
    read as a whole said."""
    for r in regions:
        text = read_whole(r, whole)
        if text is not None:
            r.text = text
            r.prob = r._mt_prob = 1.0


def readable(pieces):
    """Did splitting a bubble give two or more texts worth keeping?"""
    if len(pieces) < 2:
        return False
    for r in pieces:
        moan = mt_moans.is_moan(r.text) and mt_moans.bare(r.text).strip("っッ")
        if not moan and (r.prob < 0.6 or len(mt_moans.bare(r.text)) < 2):
            return False
    for r in pieces:
        if mt_moans.is_moan(r.text):
            r.prob = r._mt_prob = 1.0            # fixed wording, as in complete()
    return True


def read_whole(region, whole):
    """What this region said when its bubble was read as one piece, or None."""
    b = _box(region)
    for box, text, _ink_mask in whole:
        if mt_bubbles._box_overlap(box, b) > 0.7 and mt_bubbles._box_overlap(b, box) > 0.7:
            return text
    return None
