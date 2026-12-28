"""Read missed, uncertain or incomplete bubble lettering as a single crop."""
from __future__ import annotations

import mt_trouble
import re
import unicodedata

import cv2
import numpy as np
from PIL import Image

if __name__ == "__main__" and not __package__:
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "mtengine"

import mt_bubbles
import mt_moans
from mt_hearts import is_heart

from . import sounds


_KANA = re.compile(r"[ぁ-ゖァ-ヺ]")
_HIRA = re.compile(r"[ぁ-ゖ]+")
_KATA = re.compile(r"[ァ-ヺ]+")
_REPEAT = re.compile(r"([ぁ-ゖ])\1{2,}")
_VOICED = re.compile(r"[ぢじずぞぐがごだでおん]+")
_VOICE = re.compile(r"[ぢじずぞぐがごだで]")
_IMPACT = re.compile(r"(?:ガ|グ)[ッっ]*")
_DRAWN = {"ブビッ", "パン", "キュン"}
_LONG_O = re.compile(r"ん?お{2,}[っッ]*")
_DOUBLE_O = re.compile(r"(?:お[っッ]){2,}")
_SHORT = re.compile(r"[ぁ-ゖァ-ヺ]{1,3}")
_HEART_READ = re.compile(r"[あおはふんひほうえ][っッ]?[いしとり]")      # a moan and its heart
_KISS = re.compile(r"[ちぢじチヂジ][ゅゃゆやュャユヤ][っッ]?")      # ちゅ, ぢゅ, ちゃ


def _short(units):
    """One short kana reading, sure of itself: perhaps only the start of what is
    written there (ちゅ of ちゅぷく, 2026-12-22)."""
    return (len(units) == 1 and float(units[0].prob) >= 0.6
            and _SHORT.fullmatch(mt_moans.bare(units[0].text)) is not None)


def _longer(known, text, conf):
    """Is `text` surely the same reading with its missed end?"""
    a, b = (mt_moans.bare(t).translate(mt_moans._SMALL) for t in (known, text))
    return conf >= 0.6 and len(b) > len(a) and b.startswith(a) and len(_KANA.findall(b)) == len(b)


def _moan(text):
    """The word exceptions in is_moan also catch drawn-out おお."""
    if mt_moans.is_moan(text):
        return True
    t = mt_moans.bare(text)
    return bool(
        _DOUBLE_O.fullmatch(t)
        or (_LONG_O.fullmatch(t) and
            (len(t.rstrip("っッ")) >= 3 or re.search(r"[~〜～ー－]", text)))
    )


def settle(text, sure, coloured):
    """Return the reading to use, or empty text to leave the ink alone."""
    try:
        if not isinstance(text, str):
            return ""
        sure = float(sure)
        if not np.isfinite(sure) or not 0.3 <= sure <= 1.0:
            return ""
        text = text.strip()
        text = re.sub(r"(?<=[おオ][っッ])[とト](?=[おオ][っッ])", "", text)     # おッとおッ: two moans
        t = mt_moans.bare(text)
        if sure >= 0.8 and mt_moans.is_gasp(text):
            return text                                    # ……っ！ was left in Japanese at 0.99
        # ー〜ッ alone is the tail of a sound whose letter was not read
        if not t.strip("っッ") or t in _DRAWN:
            return ""

        # In black these can be perfectly good impact sounds.
        if _IMPACT.fullmatch(t):
            return "おッ" if coloured else ""

        if t == "わ" and re.search(r"[~〜～ー－]", text):
            return text if sure >= 0.6 else ""

        if len(t) == 1 and _KANA.fullmatch(t):
            return text if mt_moans.is_moan(text) else ""

        if _HIRA.fullmatch(t):
            voiced = _VOICED.fullmatch(t) and _VOICE.search(t)
            if _REPEAT.search(t) or (voiced and len(t) >= 3 and
                                     sum(c in "ぢじずぞぐがごだで" for c in t) >= 3):
                return "んおお～" if t.startswith("ん") else "おお～"
            # A short run of false dakuten needs the extra colour evidence.
            if voiced and len(t) >= 3 and ("お" in t or "ん" in t):
                if coloured:
                    return "んおお～" if t.startswith("ん") else "おお～"
                if not mt_moans.is_moan(text):
                    return ""

        if _moan(text):
            return re.sub(r"(?<=[ッっ])い+$", "", text)

        if re.match(r"[○〇◯OＯ0０]{1,2}く", t):
            return mt_moans.settle_reading(text, sure)

        # Do not turn a doubtful word or an isolated mark into a moan.
        if _KATA.fullmatch(t):
            return ""
        if sure >= 0.6 and mt_moans.is_chopped(text):
            return text
        kana = _KANA.findall(t)
        if len(kana) * 2 > len(t) and len(set(kana)) >= 3:
            if sure >= 0.65:
                return text
            # Short coloured lettering the reader stumbles over is a voiced
            # moan far more often than a word (そうだ 0.42, こくッ 0.45).
            if coloured and 0.4 <= sure < 0.6 and len(t) <= 7 and len(kana) == len(t):
                return "おッ"
            return ""
        # kanji are not read into stray strokes with any confidence
        if sure >= 0.9 or (sure >= 0.75 and len(re.findall(r"[一-龯]", t)) >= 2):
            return text
        return ""
    except Exception:
        mt_trouble.note()
        return ""


def coloured(image, ink):
    """Measure the lettering itself, not the paper behind it."""
    try:
        mask, x0, y0 = ink
        mask = np.asarray(mask, dtype=bool)
        h, w = mask.shape
        x0, y0 = int(x0), int(y0)
        page = np.asarray(image)
        if page.ndim != 3 or page.shape[2] < 3:
            return False
        height, width = page.shape[:2]
        x1, y1 = max(0, x0), max(0, y0)
        x2, y2 = min(width, x0 + w), min(height, y0 + h)
        if x2 <= x1 or y2 <= y1:
            return False
        part = mask[y1 - y0:y2 - y0, x1 - x0:x2 - x0]
        pixels = page[y1:y2, x1:x2, :3][part]
        if not len(pixels):
            return False
        if pixels.dtype != np.uint8:
            if np.issubdtype(pixels.dtype, np.floating) and np.max(pixels) <= 1:
                pixels = pixels * 255
            pixels = np.clip(pixels, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(np.ascontiguousarray(pixels.reshape(-1, 1, 3)),
                           cv2.COLOR_RGB2HSV).reshape(-1, 3)
        saturation, value = np.median(hsv[:, 1:], axis=0)
        return bool(saturation >= 100 and value >= 65)
    except Exception:
        mt_trouble.note()
        return False


def _outside(ink, boxes):
    """Is a substantial part of the lettering missing from the found lines?"""
    mask, x0, y0 = ink
    rest = np.asarray(mask, dtype=bool).copy()
    h, w = rest.shape
    total = int(np.count_nonzero(rest))
    if total < 60:
        return False

    for x1, y1, x2, y2 in boxes:
        dx = max(1, int(round(0.15 * (x2 - x1))))
        dy = max(1, int(round(0.15 * (y2 - y1))))
        left, top = max(0, x1 - dx - x0), max(0, y1 - dy - y0)
        right, bottom = min(w, x2 + dx - x0), min(h, y2 + dy - y0)
        if right > left and bottom > top:
            rest[top:bottom, left:right] = False

    # Several little dots should not add up to a missing letter.
    n, _, stats, _ = cv2.connectedComponentsWithStats(
        rest.astype(np.uint8), connectivity=8)
    if n <= 1:
        return False
    areas = stats[1:, cv2.CC_STAT_AREA]
    outside = int(areas[areas >= 12].sum())
    return outside >= 60 and outside >= 0.08 * total


class Letters(tuple):
    """(ink, x, y) holding letters only: hearts and shading were left out on
    purpose, so mt_typeset must not sweep them away as specks."""
    only = True


def _letters(ink, line, count):
    """Only the lettering of a short reading: what lies in its line, and strokes
    as solid as letters outside it. -> (box, ink) or None

    Black hearts and the dots of a shaded bubble count as ink too; they were
    erased with the missed letters (2026-12-22). Measured in eight bubbles:
    letters fill 0.45-0.62 of their hull, hearts 0.82 and more and are wider than
    tall, dots are half as thick as letters."""
    mask, x0, y0 = ink
    mask = np.asarray(mask, dtype=bool)
    x1, y1, x2, y2 = line
    # one of its `count` letters: the found box is often wider than they are
    size = min(x2 - x1, y2 - y1, max(x2 - x1, y2 - y1) / max(1, count))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep, solid, missed = np.zeros(n, bool), [], 0
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        part = np.pad(lab[y:y + h, x:x + w] == i, 1).astype(np.uint8)
        thick = float(cv2.distanceTransform(part, cv2.DIST_L2, 5).max())
        hull = cv2.convexHull(np.vstack(cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]))
        heart = 1.1 * h <= w <= 1.8 * h and thick >= 0.053 * size and area >= 0.75 * cv2.contourArea(hull)
        cx, cy = x0 + x + w / 2.0, y0 + y + h / 2.0
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            keep[i] = area >= 0.04 * size * size and not (heart and area >= 40)      # dots: see below
            if keep[i]:
                solid.append((x, y, x + w, y + h))
        elif area >= 12 and thick >= 0.053 * size and not heart:
            keep[i] = True
            solid.append((x, y, x + w, y + h))
            missed += area
    for i in range(1, n):                          # the ring of ぷ, the dots of ぢ
        x, y, w, h = (int(v) for v in st[i][:4])
        keep[i] |= any(a <= x + w / 2.0 <= c and b <= y + h / 2.0 <= d for a, b, c, d in solid) and w <= size / 2
    keep[0] = False
    if missed < max(40, 0.05 * size * size):
        return None
    mask = keep[lab]
    ys, xs = np.nonzero(mask)
    box = (min(x1, x0 + int(xs.min()) - 4), min(y1, y0 + int(ys.min()) - 4),
           max(x2, x0 + int(xs.max()) + 5), max(y2, y0 + int(ys.max()) + 5))
    return box, Letters((mask, x0, y0))


def _overlap(a, b):
    return (mt_bubbles._box_overlap(a, b) > 0.3 or
            mt_bubbles._box_overlap(b, a) > 0.3)


def _locations(places, units, box_of):
    """Associate units with places before deciding which ones can change."""
    occupants = [[] for _ in places]
    blocked = set()
    lines = []

    for u in units:
        box = box_of(u)
        members = getattr(u, "members", None)
        boxes = [box_of(m) for m in members] if members else [box]
        lines.extend((id(u), b) for b in boxes)

        hits = set()
        touches = set()
        for k, place in enumerate(places):
            if place is None:
                continue
            try:
                cover = mt_bubbles._cover(box, place)
                member_cover = [mt_bubbles._cover(b, place) for b in boxes]
                if cover > 0.3 or any(c > 0.3 for c in member_cover):
                    hits.add(k)
                # neighbours' boxes graze each other: that is not a shared text
                if cover > 0.1 or any(c > 0.1 for c in member_cover):
                    touches.add(k)
            except Exception:
                mt_trouble.note()
                blocked.add(k)

        # A joined reading belongs to neither half on its own.
        # (A place it only touches may hold a text of its own; the comparison
        # line by line in _candidate decides there.)
        if len(touches) > 1:
            blocked.update(hits)
        for k in hits:
            occupants[k].append((u, boxes))

    return occupants, blocked, lines


def _candidate(image, place, group, impacts, lines, whole_of):
    """Prepare one crop, without changing the first pass."""
    if any(mt_bubbles._cover(b, place) > 0.3 for b in impacts):
        return None

    units = [u for u, _ in group]
    if not units:
        kind = "empty"
    elif all(mt_moans.is_moan(u.text) for u in units):
        kind = "partial"
    elif all(float(u.prob) < 0.6 and not mt_moans.is_moan(u.text)
             for u in units):
        kind = "unsure"
    elif all(mt_moans.is_moan(u.text) or float(u.prob) < 0.6 for u in units):
        kind = "mixed"        # a moan, and beside it something not read well
    elif _short(units):
        kind = "short"        # a kana or two, and letters no line covers
    else:
        return None

    found = whole_of(image, place)
    if not found:
        return None
    if kind == "short":
        found = _letters(found[1], tuple(int(v) for v in units[0].xyxy), len(mt_moans.bare(units[0].text)))
        if not found:
            return None
    box, ink = found
    own = {id(u) for u in units}

    # Compare members, not just the large rectangle around a joined reading.
    if any(owner not in own and _overlap(b, box) for owner, b in lines):
        return None

    if kind == "partial":
        boxes = [b for _, members in group for b in members]
        if not _outside(ink, boxes):
            return None

    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= image.shape[1] and
            0 <= y1 < y2 <= image.shape[0]):
        return None
    crop = Image.fromarray(np.ascontiguousarray(image[y1:y2, x1:x2, :3]))
    return kind, units, box, ink, crop


def _shared(image, place, group, impacts, lines, whole_of):
    """Jobs for a place whose texts also reach into a neighbouring one: ink that
    no found line covers goes, mark by mark, to the nearest line.

    Such places were skipped, and letters the finder missed stayed under the
    English (2026-12-22). Only moans, only texts that lie in this place, and
    nothing of another text is touched."""
    if (not group or not all(mt_moans.is_moan(u.text) for u, _ in group)
            or any(mt_bubbles._cover(b, place) > 0.3 for b in impacts)):
        return []
    found = whole_of(image, place)
    if not found or not _outside(found[1], [b for _, b in lines]):
        return []
    mask, x0, y0 = found[1]
    mask = np.asarray(mask, dtype=bool)
    rest = mask.copy()
    for _, (a, b, c, d) in lines:
        rest[max(0, b - y0):max(0, d - y0), max(0, a - x0):max(0, c - x0)] = False
    n, lab, st, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
    marks = {}
    for i in range(1, n):
        if st[i][4] < 12:
            continue
        l, t = x0 + int(st[i][0]), y0 + int(st[i][1])
        r, m = l + int(st[i][2]), t + int(st[i][3])
        owner = min(lines, key=lambda q: np.hypot(max(q[1][0] - r, l - q[1][2], 0),
                                                  max(q[1][1] - m, t - q[1][3], 0)))[0]
        marks.setdefault(owner, []).append((i, (l, t, r, m)))
    H, W = image.shape[:2]
    jobs = []
    for unit, own in group:
        mine = marks.get(id(unit), [])
        if (sum(int(st[i][4]) for i, _ in mine) < max(60, 0.08 * mask.sum())
                or any(mt_bubbles._cover(b, place) < 0.8 for b in own)):
            continue
        every = [b for _, b in mine] + own
        box = (max(0, min(b[0] for b in every) - 4), max(0, min(b[1] for b in every) - 4),
               min(W, max(b[2] for b in every) + 4), min(H, max(b[3] for b in every) + 4))
        if any(o != id(unit) and _overlap(b, box) for o, b in lines):
            continue
        ink = np.isin(lab, [i for i, _ in mine])
        for a, b, c, d in own:
            part = np.s_[max(0, b - y0):max(0, d - y0), max(0, a - x0):max(0, c - x0)]
            ink[part] |= mask[part]
        crop = Image.fromarray(np.ascontiguousarray(image[box[1]:box[3], box[0]:box[2], :3]))
        jobs.append(("partial", [unit], box, (ink, x0, y0), crop))
    return jobs


# a bubble with nothing but a dash: ――が (But…), ――… (silence)
_DASH_ONLY = re.compile(r"[ー―─—一]{1,3}(が[．…。]*|[．…]+)")


def _decision(image, job, text, conf, unit_of):
    """Stage the replacement and manual notes before committing either."""
    kind, units, box, ink, _ = job
    if not isinstance(text, str):
        raise ValueError("missing OCR text")
    conf = float(conf)
    if not np.isfinite(conf) or not 0 <= conf <= 1:
        raise ValueError("invalid OCR confidence")

    from .read import no_text_of
    if conf < 0.8 and no_text_of(text):                # filler, not a reading: all stays
        return None, "", [], None
    accepted = settle(text, conf, coloured(image, ink))
    if not accepted and conf >= 0.4 and _DASH_ONLY.fullmatch(text.strip()):
        accepted = "――が" if "が" in text else "――．．．"   # so short that the reader is never sure
    notes = []

    if kind == "partial":
        if not _moan(accepted):
            # Keep the known reading, but erase the whole drawn-out ending.
            accepted = "".join(u.text for u in units)
    elif kind == "short":
        known = units[0].text
        if _longer(known, text, conf):
            accepted = text.strip()
        elif _KISS.fullmatch(mt_moans.bare(known)):
            accepted = known                           # a sound: its tail goes with it
        else:
            return None, "", [], None                  # a word: never erase what was not read
    elif kind == "mixed":
        unsure = [float(u.prob) for u in units if not mt_moans.is_moan(u.text)]
        if not (accepted and (_moan(accepted) or (conf >= 0.6 and conf > max(unsure)))):
            return None, "", [], None                  # no better: all stays as it was
    elif kind == "unsure":
        # 畑 by itself, 畑（小） with all of its sign: two looks that agree, though neither is sure (2026-12-28, d 120)
        known = _plain("".join(u.text for u in units))
        if not accepted and conf >= 0.6 and re.search("[一-龯]", known) and known in _plain(text) and len(_plain(text)) <= len(known) + 2:
            accepted = text.strip()
        if not (accepted and
                (_moan(accepted) or
                 (conf >= 0.6 and conf > max(float(u.prob) for u in units)))):
            accepted = ""
            for u in units:
                sounds.note(notes, u)
    elif not accepted:
        sounds.note(notes, unit_of(image, box, text, ink), ink)

    replacement = unit_of(image, box, accepted, ink) if accepted else None
    message = "bubble at (%d,%d) read as a whole: %s (%.2f) -> %s" % (
        box[0], box[1], text, conf, accepted or "left")
    return replacement, accepted, notes, message


def _small(image, place):
    """A small bubble with a traced outline. The rough shape of another has its
    drawn line inside: はっ fell from 0.99 to 0.44 and stayed Japanese."""
    if not (len(place) > 5 and place[5]):
        return False
    x1, y1, x2, y2 = place[3]
    return min(x2 - x1, y2 - y1) <= 0.054 * image.shape[0]


def _inside(image, place, box, ink=None):
    """What stands in `box`, everything outside the bubble (or, with `ink`, all but
    the letters) white, with air around it."""
    x1, y1, x2, y2 = box
    H, W = image.shape[:2]
    keep = np.zeros((H, W), bool)
    m, x, y = place[:3]
    keep[y:y + m.shape[0], x:x + m.shape[1]] = m
    if ink is not None:
        only = np.zeros((H, W), np.uint8)
        only[ink[2]:ink[2] + ink[0].shape[0], ink[1]:ink[1] + ink[0].shape[1]] = ink[0]
        keep &= cv2.dilate(only, np.ones((5, 5), np.uint8)) > 0
    part = np.where(keep[y1:y2, x1:x2, None], image[y1:y2, x1:x2, :3], 255).astype(np.uint8)
    g = (15 if ink is not None else 30) * min(x2 - x1, y2 - y1) // 100
    return Image.fromarray(cv2.copyMakeBorder(part, g, g, g, g, cv2.BORDER_CONSTANT, value=(255, 255, 255)))


def _two_views(image, work, small, texts, confidences, reader):
    """A small bubble is read twice: its inside with air, and its letters alone.

    Cut tight, the drawn outline was in the picture and はぁ read as さぁ (0.75) and
    はっ as すっ. One reading's confidence says little there. 126 small bubbles
    read by eye, half of them never tuned on: 14 wrong words printed -> 7,
    90 right -> 97. Alike, the two are believed; otherwise only a moan may pass."""
    try:
        again = [i for i, job in enumerate(work) if id(job) in small]
        if not again:
            return
        long = []
        read, sure = reader.baberu.read_batch(
            [_inside(image, small[id(work[i])], work[i][2], work[i][3]) for i in again], with_confidence=True)
        for i, text, conf in zip(again, read, sure):
            p, q = float(confidences[i]), float(conf)
            # a heart is taken for a letter in both views alike (おっ♥ as おい): then
            # the reading with the hearts covered decides, further down
            if (_same(texts[i], text) and min(p, q) >= 0.5
                    and (_moan(texts[i]) or not (_HEART_READ.fullmatch(mt_moans.bare(texts[i]))
                                                 or _views(image, work[i])[1]))):
                confidences[i] = max(p, q, 0.9)
            else:
                confidences[i] = min(p, 0.55)
                if min(len(_plain(texts[i])), len(_plain(text))) >= 4:
                    long.append((i, text))
        # Two looks at a whole sentence are hardly ever the same to the letter, and
        # narrow bubbles with long text stayed Japanese. The picture cut tight is a
        # third look; the reading most like the other two is taken when they nearly
        # agree. Of 144 bubbles read by eye all 9 like that were right.
        if long:
            crops = [Image.fromarray(np.ascontiguousarray(image[b:d, a:c, :3])) for a, b, c, d in
                     (work[i][2] for i, _ in long)]
            for (i, other), third in zip(long, reader.baberu.read_batch(crops, with_confidence=True)[0]):
                looks = [texts[i], other, third]
                like = [sum(_alike(t, o) for o in looks) - 1 for t in looks]
                best = int(np.argmax(like))
                if like[best] >= 2 * 0.9 and len(re.findall(r"[ぁ-ゖ一-龯]", _plain(looks[best]))) >= 5:
                    texts[i], confidences[i] = looks[best].replace("\n", ""), 0.9
    except Exception:
        mt_trouble.note()
        pass                                     # the first reading stands


def _plain(t):
    """Without marks, small letters, katakana, and dakuten on a vowel."""
    t = unicodedata.normalize("NFKC", mt_moans.bare(unicodedata.normalize("NFKC", t)))
    t = "".join(chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c for c in t)
    t = t.translate(str.maketrans("ぁぃぅぇぉっゃゅょ", "あいうえおつやゆよ"))
    return re.sub("[\u3099\u309a゛゜]", "", t).replace("ゔ", "う")


def _same(a, b):
    return _plain(a) == _plain(b)


def _alike(a, b):
    """1 for the same letters, 0 for nothing in common: the share that need not be changed."""
    a, b = _plain(a), _plain(b)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return 1 - row[-1] / max(1, len(a), len(b))


def _second_try(image, work, texts, confidences, reader):
    """Read failed crops once more with a margin and without furigana.

    Cut tight, 一人 with its little ひとり read as 人 (0.48); with air around
    it 一人 (0.98). Not for every crop: over 93 bubbles of three books the
    margin made reading worse (70 sure readings instead of 79). So only
    after a failure, and only for kanji read with confidence."""
    try:
        from . import ruby
        again, crops = [], []
        for i, (job, conf) in enumerate(zip(work, confidences)):
            if job[0] in ("partial", "short") or float(conf) >= 0.6:
                continue
            (x1, y1, x2, y2), ink = job[2], job[3]
            crop, _ = ruby.hide(image, job[2], ink)
            g = 8 + int(0.15 * min(x2 - x1, y2 - y1))
            crops.append(Image.fromarray(cv2.copyMakeBorder(
                np.ascontiguousarray(crop[:, :, :3]), g, g, g, g, cv2.BORDER_CONSTANT, value=(255, 255, 255))))
            again.append(i)
        if not crops:
            return
        for i, text, conf in zip(again, *reader.baberu.read_batch(crops, with_confidence=True)):
            if float(conf) >= 0.75 and len(re.findall(r"[一-龯]", text)) >= 2:
                texts[i], confidences[i] = text, float(conf)
    except Exception:
        mt_trouble.note()
        pass                                     # the first reading stands


def _views(image, job):
    """A bubble's lettering alone on white, its black hearts covered
    -> (crops with less and more air, number of hearts)"""
    (x1, y1, x2, y2), (ink, x0, y0) = (int(v) for v in job[2]), job[3]
    page = np.zeros(image.shape[:2], bool)
    ink = np.asarray(ink, bool)
    page[y0:y0 + ink.shape[0], x0:x0 + ink.shape[1]] = ink
    part = page[y1:y2, x1:x2]
    # from the page: the ink leaves out the hearts that stay
    dark = cv2.cvtColor(np.ascontiguousarray(image[y1:y2, x1:x2, :3]), cv2.COLOR_RGB2GRAY) < 128
    n, lab, st, _ = cv2.connectedComponentsWithStats((part | dark).astype(np.uint8), connectivity=8)
    hearts = [i for i in range(1, n) if is_heart(
        lab[st[i][1]:st[i][1] + st[i][3], st[i][0]:st[i][0] + st[i][2]] == i)]
    part = part | np.isin(lab, hearts)
    letters = part & ~np.isin(lab, hearts)
    if letters.sum() < max(60, 0.25 * part.sum()):
        return [], len(hearts)                   # a heart alone: from blank paper the reader made そういえば、
    near = cv2.dilate(letters.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if hearts:
        near &= cv2.dilate(np.isin(lab, hearts).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
    alone = np.where(near[..., None], image[y1:y2, x1:x2, :3], 255).astype(np.uint8)
    side = min(x2 - x1, y2 - y1)
    return [Image.fromarray(cv2.copyMakeBorder(alone, g, g, g, g, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
            for g in (8 + int(0.15 * side), 8 + int(0.45 * side))], len(hearts)


def _third_try(image, work, texts, confidences, reader):
    """Read what would be left in Japanese once more, its black hearts covered.

    The reader takes a heart for a letter: 出せ♥ read as 出せし, 出せっ and 出せ。,
    おっ♥♥ as おっと, all unsure, and the bubble stayed Japanese. Used only when
    the letters without the heart are how the first reading began, or both new
    readings are the same. A moan needs no heart: three readings alike will do."""
    try:
        again, crops = [], []
        for i, (job, text, conf) in enumerate(zip(work, texts, confidences)):
            if job[0] not in ("empty", "unsure", "mixed") or settle(text, conf, coloured(image, job[3])):
                continue
            views, hearts = _views(image, job)
            if not views:
                continue
            again.append((i, hearts))
            crops += views
        if not crops:
            return
        read, sure = reader.baberu.read_batch(crops, with_confidence=True)
        for k, (i, hearts) in enumerate(again):
            (a, b), (p, q) = read[2 * k:2 * k + 2], (float(v) for v in sure[2 * k:2 * k + 2])
            old, one, two = (mt_moans.bare(t) for t in (texts[i], a, b))
            if not one.strip("っッ") or mt_moans.is_sound(a):
                continue                          # nothing, or a drawn sound: stays as it is
            if one == two and _moan(a) and min(p, q) >= 0.5:
                texts[i], confidences[i] = a.strip(), max(p, q)
            elif old == one == two and re.search("[一-龯]", old) and min(p, q, float(confidences[i])) >= (0.4 if len(old) >= 3 or float(confidences[i]) >= 0.5 else 0.6) and len(old) >= 2:
                confidences[i] = 0.9              # 畑（小） three times alike, 0.7 each: what is no writing reads otherwise each time
            elif hearts and p >= 0.6 and (one == two and q >= 0.6 or
                                          len(old) > len(one) and old.startswith(one) or old == one):
                texts[i], confidences[i] = a.strip(), max(p, 0.9)
    except Exception:
        mt_trouble.note()
        pass                                     # the earlier reading stands


def _no_text(box, conf, seen, image):
    """A round white face passed for a bubble; its glasses and mouth were read as
    a sigh (0.45) and erased. The text finder is nowhere sure of a letter there
    (137 of 255). Not above 0.5: a real, tiny sigh it does not see read at 0.58."""
    if seen is None or float(conf) >= 0.5:
        return False
    down, across = seen.shape[0] / image.shape[0], seen.shape[1] / image.shape[1]
    x1, y1, x2, y2 = box
    part = seen[int(y1 * down):int(np.ceil(y2 * down)), int(x1 * across):int(np.ceil(x2 * across))]
    return bool(part.size) and int(part.max()) < 200


def bubbles(image, kept, det, impacts, reader, log=lambda s: None,
            whole=None, drawn=None, seen=None):
    """Read all eligible places in one batch, leaving other units unchanged.
    seen: the text finder's map of the page."""
    try:
        from . import pattern
        from .bubbletext import _box, _unit, _whole

        original = list(kept)
        places = list(det["units"])
        impacts = list(impacts) if impacts is not None else []
        whole = [] if whole is None else whole
        drawn = [] if drawn is None else drawn
        occupants, blocked, lines = _locations(places, original, _box)
    except Exception:
        mt_trouble.note()
        return kept

    work = []
    small = {}                                   # id of a job -> its small bubble
    for k, place in enumerate(places):
        if k in blocked or place is None:
            continue
        try:
            job = _candidate(image, place, occupants[k], impacts, lines, _whole)
            if job is not None:
                if job[0] == "empty" and pattern.even(job[3][0]):
                    log("no text at (%d,%d), an even pattern" % tuple(job[2][:2]))
                    continue                     # asked, the reader would make something up
                if job[0] in ("empty", "unsure") and _small(image, place):
                    job = job[:-1] + (_inside(image, place, job[2]),)
                    small[id(job)] = place
                work.append(job)
        except Exception:
            mt_trouble.note()
            continue

    taken = {id(u) for job in work for u in job[1]}
    for k in sorted(blocked):
        if places[k] is None:
            continue
        try:
            for job in _shared(image, places[k], occupants[k], impacts, lines, _whole):
                if not taken & {id(u) for u in job[1]}:
                    work.append(job)
                    taken |= {id(u) for u in job[1]}
        except Exception:
            mt_trouble.note()
            continue

    if not work:
        return original

    try:
        texts, confidences = reader.baberu.read_batch(
            [job[-1] for job in work], with_confidence=True)
        texts, confidences = list(texts), list(confidences)
    except Exception:
        mt_trouble.note()
        return original

    _two_views(image, work, small, texts, confidences, reader)
    _second_try(image, work, texts, confidences, reader)
    _third_try(image, work, texts, confidences, reader)

    # nobody has seen a letter there, only the reader says so: is there one?
    made_up = set()
    try:
        alone = [i for i, job in enumerate(work) if job[0] == "empty" and not job[1] and settle(texts[i], confidences[i], coloured(image, job[3]))]
        idle = pattern.nothing([(work[i][-1], texts[i], float(confidences[i])) for i in alone], reader.baberu)
        made_up = {i for i, no in zip(alone, idle) if no or pattern.crowded(work[i][3][0], texts[i])}
    except Exception:
        mt_trouble.note()
        pass                                     # then as it was read

    removed = set()
    replacements = {}
    additions = []

    for i, (job, text, conf) in enumerate(zip(work, texts, confidences)):
        _, units, box, ink, _ = job
        try:
            if i in made_up:
                log("no text at (%d,%d), the reader made it up: %s (%.2f)" % (box[0], box[1], text, conf))
                continue
            replacement, accepted, notes, message = _decision(
                image, job, text, conf, _unit)
            if message is None or any(id(u) in removed for u in units):
                continue
            if not units and _no_text(box, conf, seen, image):
                log("not text, left as drawn: %s (%.2f)" % (text, conf))
                continue
            # A failed note or a bad crop must not lose the original reading.
            nw, nd = len(whole), len(drawn)
            try:
                if replacement is not None:
                    whole.append((box, accepted, ink))
                if notes:
                    drawn.extend(notes)
            except Exception:
                del whole[nw:]
                del drawn[nd:]
                raise

            if units:
                removed.update(id(u) for u in units)
                if replacement is not None:
                    replacements[id(units[0])] = replacement
            elif replacement is not None:
                additions.append(replacement)

            try:
                log(message)
            except Exception:
                mt_trouble.note()
                pass
        except Exception:
            mt_trouble.note()
            continue

    result = []
    for u in original:
        key = id(u)
        if key in replacements:
            result.append(replacements.pop(key))
        elif key not in removed:
            result.append(u)
    result.extend(additions)
    return result


if __name__ == "__main__":
    import sys

    from .types import TextLine

    passed = True

    def check(name, condition):
        global passed
        good = bool(condition)
        print(("  PASS  " if good else "  FAIL  ") + name)
        passed = passed and good

    class Reader:
        def __init__(self, answers):
            self.baberu = self
            self.answers = answers
            self.calls = []

        def read_batch(self, crops, with_confidence=False):
            if with_confidence and all(isinstance(c, Image.Image) and np.asarray(c).std() == 0 for c in crops):
                return ["そういえば、"] * len(crops), [0.83] * len(crops)       # what the real one says to an empty sheet
            self.calls.append(len(crops))
            if not with_confidence or not all(isinstance(c, Image.Image) for c in crops):
                raise ValueError("expected PIL crops and confidence")
            return ([t for t, _ in self.answers],
                    [p for _, p in self.answers])

    def line(box, text, prob=1.0):
        x1, y1, x2, y2 = box
        u = TextLine(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                              dtype=np.int64), text, prob)
        u.members = [u]
        return u

    def page(count=1, colour=(0, 0, 0), tail=False, dots=False):
        image = np.full((120, count * 120, 3), 255, np.uint8)
        places = []
        for i in range(count):
            x = 120 * i
            mask = np.ones((100, 100), dtype=bool)
            places.append((mask, x + 10, 10, (x + 10, 10, x + 110, 110)))
            cv2.rectangle(image, (x + 43, 26), (x + 55, 49), colour, -1)
            cv2.rectangle(image, (x + 38, 32), (x + 62, 37), colour, -1)
            if tail:
                points = np.array([[x + 50, 53], [x + 61, 62],
                                   [x + 42, 74], [x + 56, 91]], np.int32)
                cv2.polylines(image, [points], False, colour, 5)
            if dots:
                for dx, dy in ((30, 72), (70, 78), (45, 90)):
                    cv2.circle(image, (x + dx, dy), 2, colour, -1)
        return image, {"units": places}

    def run(image, det, units, answers, impacts=()):
        reader = Reader(answers)
        whole, drawn, logs = [], [], []
        result = bubbles(image, units, det, impacts, reader, logs.append,
                         whole, drawn)
        return result, whole, drawn, reader.calls, logs

    img, det_ = page()
    out = run(img, det_, [], [("そういえば、", 0.71)])
    check("what the reader says to an empty sheet is no text", not out[0] and not out[1] and "made it up" in out[4][0])
    out = run(img, det_, [], [("そういえばさ", 0.71)])
    check("anything else is", len(out[0]) == 1 and out[0][0].text == "そういえばさ")
    dotted = np.full((120, 120, 3), 255, np.uint8)
    dotted[14:106:6, 14:106:6] = dotted[15:106:6, 14:106:6] = dotted[14:106:6, 15:106:6] = dotted[15:106:6, 15:106:6] = 0
    out = run(dotted, det_, [], [("ありがとう", 0.95)])
    check("an even pattern is not even shown to the reader", not out[0] and out[3] == [] and "even pattern" in out[4][0])

    check("A: mixed kana reading",
          settle("んぐっイグイグイグッ", 0.70, False) == "んぐっイグイグイグッ")
    check("A: repeated exclamation",
          settle("おッおッ", 0.63, False) == "おッおッ")
    check("A: drawn-out reading",
          settle("おお〜〜〜", 0.50, False) == "おお〜〜〜")
    check("A: repeated voiced kana",
          settle("んぢぢぢぢぢぢぢ", 0.62, False) == "んおお～")
    check("repeated hiragana",
          settle("あああ", 0.35, False) == "おお～")
    check("mixed voiced run",
          settle("んぞぢじず", 0.43, False) == "んおお～")
    check("kana confidence threshold",
          settle("いいじゃ", 0.65, False) == "いいじゃ" and
          settle("いいじゃ", 0.55, False) == "")
    check("exclamation threshold",
          settle("わ～", 0.6, False) == "わ～" and
          settle("わ～", 0.59, False) == "")
    check("stray letters and very low confidence",
          not settle("し", 0.14, False) and
          not settle("レ", 0.57, True) and
          not settle("し", 0.99, False) and
          not settle("は", 0.29, True))
    check("C: coloured voiced moans",
          settle("ガッ", 0.93, True) == "おッ" and
          settle("グッ", 0.91, True) == "おッ" and
          settle("んぞぢぢぢぢ", 0.8, True) == "んおお～" and
          settle("おぢぢ", 0.7, True) == "おお～")
    check("C: black impacts",
          not settle("ガッ", 0.93, False) and
          not settle("グッ", 0.45, False))
    check("C: real sounds in either colour",
          all(not settle(t, p, c) for t in ("ブビッ", "パン", "キュン")
              for p in (0.5, 0.93) for c in (False, True)))

    image, det = page(4)
    first = [("んぐっイグアグ", 0.53), ("おっと", 0.52),
             ("おおっ", 0.57), ("どんなんじゃんがおかげさん", 0.54)]
    answers = [("んぐっイグイグイグッ", 0.70), ("おッおッ", 0.63),
               ("おお〜〜〜", 0.50), ("んぢぢぢぢぢぢぢ", 0.62)]
    units = [line((120 * i + 36, 23, 120 * i + 65, 52), t, p)
             for i, (t, p) in enumerate(first)]
    result, whole, drawn, calls, logs = run(image, det, units, answers)
    check("A: four replacements in one batch",
          calls[:1] == [4] and len(whole) == 4 and not drawn and len(logs) == 4 and
          [u.text for u in result] ==
          ["んぐっイグイグイグッ", "おッおッ", "おお〜〜〜", "んおお～"] and
          all(u.prob == 1.0 and u not in units for u in result))

    image, det = page(tail=True)
    first = line((36, 23, 65, 52), "は")
    result, whole, drawn, calls, _ = run(
        image, det, [first], [("は～ッ", 0.76)])
    check("B: missing wave read and erased",
          calls[:1] == [1] and len(result) == len(whole) == 1 and
          result[0].text == "は～ッ" and result[0].xyxy[3] >= 91 and
          whole[0][2][0][80:, :].any() and not drawn)

    result, whole, drawn, calls, _ = run(
        image, det, [first], [("いいじゃ", 0.88)])
    check("B: keep first text but cover all ink",
          calls[:1] == [1] and len(result) == len(whole) == 1 and
          result[0].text == whole[0][1] == "は" and
          result[0].xyxy[3] >= 91 and not drawn)

    image, det = page(dots=True)
    result, whole, drawn, calls, _ = run(image, det, [first], [])
    check("sweat drops do not trigger a reread",
          result == [first] and not calls and not whole and not drawn)

    image, det = page(colour=(210, 30, 90))
    ink = (np.any(image != 255, axis=2), 0, 0)
    check("saturated lettering", coloured(image, ink))
    result, whole, drawn, calls, _ = run(image, det, [], [("ガッ", 0.93)])
    check("C: coloured impact-shaped reading in an empty bubble",
          calls[:1] == [1] and len(result) == 1 and result[0].text == "おッ" and
          len(whole) == 1 and not drawn)

    image, det = page()
    ink = (np.any(image != 255, axis=2), 0, 0)
    check("black lettering", not coloured(image, ink))
    result, whole, drawn, calls, _ = run(image, det, [], [("ガッ", 0.93)])
    check("C: black impact left as drawn",
          calls[:1] == [1] and not result and not whole and len(drawn) == 1)

    unsure = line((36, 23, 65, 52), "おっと", 0.52)
    result, whole, drawn, calls, _ = run(
        image, det, [unsure], [("いいじゃ", 0.55)])
    check("unsure given to drawn",
          calls[:1] == [1] and not result and not whole and len(drawn) == 1)

    speech = line((36, 23, 65, 52), "大丈夫です", 0.94)
    result, whole, drawn, calls, _ = run(image, det, [speech], [])
    check("sure speech untouched",
          result == [speech] and not calls and not whole and not drawn)
    result, whole, drawn, calls, _ = run(image, det, [speech, unsure], [])
    check("mixed sure and unsure untouched",
          result == [speech, unsure] and not calls and not whole and not drawn)
    result, whole, drawn, calls, _ = run(
        image, det, [], [], [(36, 23, 65, 52)])
    check("known impact blocks a second look",
          not result and not calls and not whole and not drawn)

    image, det = page(2, tail=True)
    joined = line((36, 23, 185, 52), "おっと", 0.47)
    joined.members = [line((36, 23, 65, 52), "おっ", 0.47),
                      line((156, 23, 185, 52), "と", 0.47)]
    result, whole, drawn, calls, _ = run(image, det, [joined], [])
    check("joined bubble members are never replaced",
          result == [joined] and not calls and not whole and not drawn)

    spanning = line((36, 23, 185, 52), "は")
    result, whole, drawn, calls, _ = run(image, det, [spanning], [])
    check("one line spanning both lobes is never replaced",
          result == [spanning] and not calls and not whole and not drawn)

    # a short sound or word read without its end
    for known, prob, answer, want in (
            ("ちゅ", 0.95, ("ちゅぷく", 0.9), "ちゅぷく"),       # the whole of it
            ("ちゅ", 0.95, ("し", 0.4), "ちゅ"),                 # unreadable: the tail is erased with it
            ("ぢゅ", 0.95, ("ぢゅぴ", 0.5), "ぢゅ"),
            ("そう", 0.95, ("そうか", 0.9), "そうか")):
        image, det = page(tail=True)
        u = line((36, 23, 65, 52), known, prob)
        result, whole, drawn, calls, _ = run(image, det, [u], [answer])
        check("short reading %s, again %s (%.1f) -> %s" % (known, *answer, want),
              calls[:1] == [1] and [r.text for r in result] == [want] and
              len(whole) == 1 and whole[0][2][0][80:, :].any() and not drawn)
    for answer in (("そうか", 0.5), ("ちがう", 0.95), ("そう", 0.95), ("そう思う", 0.95)):
        u = line((36, 23, 65, 52), "そう", 0.95)
        result, whole, drawn, calls, _ = run(image, det, [u], [answer])
        check("a word is left alone unless its end is surely read: %s (%.2f)" % answer,
              result == [u] and result[0] is u and not whole and not drawn)
    image, det = page(tail=True)
    cv2.ellipse(image, (85, 80), (9, 6), 0, 0, 360, (0, 0, 0), -1)          # a black heart
    for x in range(24, 36, 4):
        cv2.circle(image, (x, 80), 1, (90, 90, 90), -1)                     # shading
    u = line((36, 23, 65, 52), "ちゅ", 0.95)
    result, whole, drawn, calls, _ = run(image, det, [u], [("ちゅぷく", 0.9)])
    m = whole[0][2][0] if whole else np.zeros((100, 100), bool)
    check("a heart and shading beside the missed letters stay",
          len(whole) == 1 and getattr(whole[0][2], "only", False) and m[60:, 30:55].any() and not m[60:, 62:].any() and not m[60:, :26].any())
    image, det = page()
    cv2.ellipse(image, (85, 80), (9, 6), 0, 0, 360, (0, 0, 0), -1)
    result, whole, drawn, calls, _ = run(image, det, [u], [])
    check("a heart alone is no missed letter", result == [u] and not calls and not whole)
    image, det = page()
    u = line((36, 23, 65, 52), "ちゅ", 0.95)
    result, whole, drawn, calls, _ = run(image, det, [u], [])
    check("a short sound that is complete is not read again",
          result == [u] and not calls and not whole)

    # a moan beside something not read well: read again, used only when better
    image, det = page(tail=True)
    moan, poor = line((36, 23, 65, 52), "あっ"), line((38, 52, 66, 94), "そこに", 0.42)
    result, whole, drawn, calls, _ = run(image, det, [moan, poor], [("ああっ", 0.7)])
    check("a moan beside a poor reading is read as one",
          calls[:1] == [1] and [u.text for u in result] == ["ああっ"] and len(whole) == 1)
    result, whole, drawn, calls, _ = run(image, det, [moan, poor], [("そこ", 0.2)])
    check("...and stays as it was when that reads no better",
          result == [moan, poor] and not whole and not drawn)

    # two bubble shapes over each other: both texts lie in both of them
    image = np.full((240, 120, 3), 255, np.uint8)
    cv2.polylines(image, [np.array([[50, 25], [61, 40], [42, 55], [56, 75]], np.int32)], False, (0, 0, 0), 5)
    for top in (90, 170):
        cv2.rectangle(image, (43, top), (55, top + 24), (0, 0, 0), -1)
        cv2.rectangle(image, (38, top + 6), (62, top + 11), (0, 0, 0), -1)
    det = {"units": [(np.ones((220, 100), bool), 10, 10, (10, 10, 110, 230)),
                     (np.ones((150, 100), bool), 10, 80, (10, 80, 110, 230))]}
    near, other = line((36, 87, 65, 117), "あっ"), line((36, 167, 65, 197), "あっ")
    result, whole, drawn, calls, _ = run(image, det, [near, other], [("ああっ", 0.8)])
    check("missed letters in overlapping bubbles go to the nearest text, the other stays",
          calls[:1] == [1] and [u.text for u in result] == ["ああっ", "あっ"] and result[1] is other
          and len(whole) == 1 and not whole[0][2][0][157 - 10:, :].any())

    image, det = page(2)
    result, whole, drawn, calls, _ = run(
        image, det, [unsure], [(None, 0.8), ("はぁッ", 0.8)])
    check("bad reading leaves its first pass intact",
          calls[:1] == [2] and len(result) == 2 and result[0] is unsure and
          result[1].text == "はぁッ" and len(whole) == 1 and not drawn)
    check("a held breath is kept, a lone tail is not",
          settle("……っ！", 0.99, False) == "……っ！" and mt_moans.english("……っ！") == "...!"
          and mt_moans.english("っ！！") == "!!" and not settle("っ", 0.99, False) and not settle("っ！", 0.5, False))
    big = np.zeros((44, 48), np.uint8)
    cv2.fillPoly(big, [np.array([[2, 10], [10, 2], [18, 4], [24, 12], [30, 4], [38, 2], [46, 10], [44, 20], [24, 42], [4, 20]])], 1)
    ring = np.zeros((44, 44), np.uint8)
    cv2.circle(ring, (22, 22), 18, 1, 5)
    cross = np.zeros((44, 44), np.uint8)
    cross[4:40, 14:30] = 1
    cross[14:24, 4:40] = 1
    tick = np.zeros((44, 44), np.uint8)
    cv2.line(tick, (4, 4), (22, 40), 1, 4)
    cv2.line(tick, (22, 40), (40, 4), 1, 4)

    def cut(m):
        ys, xs = np.nonzero(m)
        return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0
    check("a heart is a heart, a ring, a bar and a thin V are not",
          is_heart(cut(big)) and not is_heart(cut(ring)) and not is_heart(np.ones((20, 24), bool)) and not is_heart(cut(tick))
          and not is_heart(cut(cross)))
    sheet = np.full((200, 120, 3), 255, np.uint8)
    sheet[120:164, 36:84][big > 0] = 0
    ink = np.zeros((200, 120), bool)
    ink[120:164, 36:84] = big > 0
    check("a heart alone is never read", _views(sheet, ("empty", [], (30, 20, 90, 170), (ink, 0, 0), None)) == ([], 1))
    sheet[30:100, 44:52] = 0
    sheet[60:68, 34:80] = 0
    ink = sheet[..., 0] < 128
    views, count = _views(sheet, ("empty", [], (30, 20, 90, 170), (ink, 0, 0), None))
    check("its heart is covered, its letters are not",
          count == 1 and len(views) == 2 and int((np.asarray(views[0])[..., 0] < 128).sum()) == int(ink[:110].sum()))
    third = Reader([("出せ", 0.85), ("そして、", 0.57)])
    got, how = ["出せっ"], [0.54]
    _third_try(sheet, [("empty", [], (30, 20, 90, 170), (ink, 0, 0), None)], got, how, third)
    check("the letters before the heart are taken", got == ["出せ"] and how[0] >= 0.9)
    place = (np.ones((180, 90), bool), 15, 10, (15, 10, 105, 190), 0, True)
    job = ("empty", [], (30, 20, 90, 170), (ink, 0, 0), None)
    for first, second, cut_tight, want in (
            ("ああ…っちんに…キてる", "ああ…っちんこ…キてる", "ああ…っちんこ…キてる", "ああ…っちんこ…キてる"),
            ("フックッちくひ", "フッ！？ちくひ", "フックッちくひ", None), ("はっ", "はい", "はい", None),
            ("Y4,400-X8,000-", "Y4,400-X8,000-", "Y4,400-X8,000", None)):
        got, how = [first], [0.8]
        _two_views(sheet, [job], {id(job): place}, got, how, Reader([(second, 0.8), (cut_tight, 0.8)]))
        check("a sentence: two of three looks nearly alike are believed, others not (%s)" % first[:3],
              (got == [want] and how[0] >= 0.9) if want else how[0] <= 0.55)
    third = Reader([("そうだ", 0.85), ("だから", 0.8)])
    got, how = ["出せっ"], [0.54]
    _third_try(sheet, [("empty", [], (30, 20, 90, 170), (ink, 0, 0), None)], got, how, third)
    check("a reading of its own is not", got == ["出せっ"] and how == [0.54])
    check("odd input is harmless",
          settle(None, None, False) == "" and
          not coloured(None, None) and
          bubbles(None, [speech], None, None, None) == [speech])

    print("ALL PASS" if passed else "FAILED")
    sys.exit(0 if passed else 1)
