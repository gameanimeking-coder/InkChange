"""
mtengine.written  -  a watermark the user has written down
==========================================================
The user, 2026-12-26: write exactly what you see in the watermark; when the same characters are
detected in the same order they are removed, before the text goes to the translator, "cause who knows
it might be mistaken for actual characters instead of what it is, a trademark".

Reading goes on as always. Then, before texts are joined, remembered or translated:
    take_out(rgb, units, page, reader)   texts that ARE the watermark go; one that was read together with
                                         something else is read again line by line, and only its lines go
    clean(regions, page)                 what is still left of it in a joined text
    mask(image, page, have)              its letters, to be painted over

Small stamps are not always read exactly: in 5 letters or more one may be wrong, in 10 or more two.
A short one (4 letters or less) must be the whole text, or a word of the story could go.
"""
from __future__ import annotations

import os
import re
import unicodedata

import cv2
import numpy as np

_SAME = str.maketrans("0|!1", "olll")               # look the same in most fonts


def wanted():
    """What the user wrote; several are parted by ; or a new line"""
    return [w.strip() for w in re.split(r"[;\n；]", os.environ.get("MT_WATERMARK", "")) if len(_bare(w)[0]) >= 2]


def _bare(text):
    """Only the characters, without blanks, dots, wide letters, capitals. -> (characters, their places)"""
    out, at = [], []
    for i, c in enumerate(text or ""):
        for d in unicodedata.normalize("NFKC", c).lower().translate(_SAME):
            if d.isalnum():
                out.append("l" if d == "i" else d)
                at.append(i)
    return "".join(out), at


def _wrong(n):
    return 0 if n < 5 else 1 if n < 10 else 2


def span(text, want):
    """(from, to) of the watermark in this text, or None: the same characters in the same order"""
    a, at = _bare(text)
    b = _bare(want)[0]
    if not a or len(b) < 2:
        return None
    most = _wrong(len(b))
    if len(b) < 5:
        return (0, len(text)) if a == b else None
    row = [(0, j) for j in range(len(a) + 1)]        # (mistakes, where it began), beginning anywhere
    for i, c in enumerate(b, 1):
        new = [(i, 0)]
        for j, d in enumerate(a, 1):
            new.append(min((row[j - 1][0] + (c != d), row[j - 1][1]), (row[j][0] + 1, row[j][1]), (new[j - 1][0] + 1, new[j - 1][1])))
        row = new
    j = min(range(len(row)), key=lambda j: (row[j][0], -j))
    if row[j][0] > most or j <= row[j][1]:
        return None
    return at[row[j][1]], at[j - 1] + 1


def hit(text):
    return any(span(text, w) for w in wanted())


def _is(text):
    """The text is the watermark and nothing else"""
    for w in wanted():
        s = span(text, w)
        if s and not _bare(text[:s[0]])[0] and not _bare(text[s[1]:])[0]:
            return True
    return False


def _box(unit):
    q = np.concatenate([np.asarray(m.pts).reshape(-1, 2) for m in getattr(unit, "members", None) or [unit]])
    return tuple(int(v) for v in (*q.min(axis=0), *q.max(axis=0)))


def take_out(rgb, units, page, reader=None, log=lambda s: None):
    """-> the units without the watermark. Where it stood goes into page.written"""
    if not wanted():
        return units
    out = []
    for u in units:
        if not hit(u.text):
            out.append(u)
            continue
        rest = []
        if not _is(u.text):
            lines = getattr(u, "members", None) or []
            if reader is None or len(lines) < 2:     # one line with both: cut out of the joined text later
                out.append(u)
                continue
            rest = [r for line in lines for r in (reader.read(rgb, [line]) or [])]
            if not any(_is(r.text) for r in rest):
                out.append(u)
                continue
        for r in rest or [u]:
            if _is(r.text):
                page.written = [*getattr(page, "written", ()), (r.text, _box(r))]
                log("Your watermark: %s. It is left out." % " ".join(r.text.split()))
            else:
                out.append(r)
    return out


def clean(regions, log=lambda s: None):
    """What is left of it in joined texts: cut out; a text that was nothing else goes"""
    want = wanted()
    if not want:
        return regions
    out = []
    for r in regions:
        text, cut = r.text, False
        for w in want:
            s = span(text, w)
            while s:
                text, cut = (text[:s[0]] + text[s[1]:]).strip(" .,・．，-"), True
                s = span(text, w)
        if cut:
            log("Your watermark is taken out of a text.")
            if not _bare(text)[0]:
                continue
            r.text = text
            if isinstance(getattr(r, "texts", None), list):
                r.texts = [text]
        out.append(r)
    return out


def mask(image, page, have=None):
    """The letters of the watermark on this page, to paint over. have: what is masked already"""
    from . import stamps

    H, W = image.shape[:2]
    out = have
    for _text, (x1, y1, x2, y2) in getattr(page, "written", ()):
        a, b, c, d = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if c <= a or d <= b or have is not None and (have[b:d, a:c] > 0).mean() > 0.05:
            continue                                 # known to the pixel from the whole book
        letters = stamps._by_lines(image, (a, b, c, d))
        if letters is None:                          # what differs from its ground
            part = image[b:d, a:c, :3].astype(np.int16)
            letters = np.zeros((H, W), np.uint8)
            letters[b:d, a:c] = np.abs(part - np.median(part.reshape(-1, 3), axis=0)).max(axis=2) > stamps.STEP
            letters = cv2.dilate(letters, np.ones((3, 3), np.uint8))
        out = np.zeros((H, W), np.uint8) if out is None else out
        np.maximum(out, cv2.dilate((letters > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) * 255, out=out)
    return out
