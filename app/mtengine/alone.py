"""
mtengine.alone  -  a text read a second time, its letters alone on white
========================================================================
On a net, dots or rays the reader takes strokes of the drawing for strokes of the letters: 思いているパアン for 泣いている,
0.55 sure. The cutter (cutter.py) knows which points are letters; those alone it read right, 0.88 sure (2026-12-29).

Only texts outside the bubbles, and only a reading that says nearly the same and is clearly surer counts: of a drawn sound the
cutter leaves next to nothing, and from blank paper the reader makes そういえば、.

pack(sheet) / again(units, lines, packed, reader)
"""
from __future__ import annotations

import difflib

import cv2
import numpy as np

from .tails import _core


def pack(sheet):
    """The cutter's sheet as a small picture, to be kept with the page (a book is found whole before it is read)"""
    return None if sheet is None else cv2.imencode(".png", (255 - 255 * np.clip((sheet - 0.3) / 0.4, 0, 1)).astype(np.uint8))[1]


def better(text, sure, other, so_sure):
    """Does the second reading count?"""
    a, b = _core(text), _core(other)
    if a == b or len(b) < 2 or len(b) < 0.6 * len(a) or difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() < 0.4:
        return False
    return so_sure >= 0.85 and so_sure >= sure + 0.06 or so_sure >= 0.995 > sure or sure < 0.5 and so_sure >= max(0.6, sure + 0.25)


def _share(a, b):
    both = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return both / max(1, (a[2] - a[0]) * (a[3] - a[1])), both / max(1, (b[2] - b[0]) * (b[3] - b[1]))


def again(units, lines, packed, reader, log=lambda s: None):
    """units: what was read; lines: the finder's lines as they were before (the reader turns them). Changes the units in place"""
    if packed is None:
        return
    jobs, some = [], {}
    for u in units:
        if u.prob >= 0.995 or len(_core(u.text)) < 2:
            continue
        own = [i for i, q in enumerate(lines) if _share(q.xyxy, u.xyxy)[0] > 0.8]
        if own and all(getattr(lines[i], "_mt_free", False) for i in own):
            jobs.append(u)
            some.update((i, lines[i]) for i in own)
    if not jobs:
        return
    white = np.repeat(cv2.imdecode(packed, cv2.IMREAD_GRAYSCALE)[..., None], 3, 2)
    unread = getattr(reader, "unread", [])
    said = reader.read(white, [some[i] for i in sorted(some)]) or []
    reader.unread = unread
    for u in jobs:
        for v in said:
            if min(_share(u.xyxy, v.xyxy)) > 0.7 and better(u.text, u.prob, v.text, v.prob):
                log("read again, the letters alone: %s (%.2f) -> %s (%.2f)" % (u.text.replace("\n", " "), u.prob, v.text.replace("\n", " "), v.prob))
                u.text, u.prob = v.text, v.prob
                break


if __name__ == "__main__":
    ok = {"a clearly surer reading counts": better("思いているパアン", .55, "泣いている", .88) and better("ほんどかな", .99, "ほんとかな", 1.0),
          "a hopeless one may be made better": better("メッシング森を抜けて薔薇の庭へ", .30, "鬱蒼とした森を抜けて薔薇の庭へ", .64),
          "hardly surer: the page counts": not better("行けえええ", .89, "行はえええ", .93),
          "something else altogether does not count": not better("ガシャン", .5, "そういえば、", .99),
          "the same said twice changes nothing": not better("まさか", .9, "まさか", 1.0),
          "half a text is not better": not better("だから何度も言ったでしょう", .8, "だから", 1.0)}
    for k, v in ok.items():
        print("  %s  %s" % ("PASS" if v else "FAIL", k))
    print("ALL PASS" if all(ok.values()) else "SOME FAILED")
    raise SystemExit(not all(ok.values()))
