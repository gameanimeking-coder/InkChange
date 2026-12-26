"""
mtengine.pattern  -  is that lettering at all?
==============================================
The reader always answers. It was shown 119 empty pictures (2026-12-26): seven different answers,
"soo ieba" 55 times, on blank paper 83% sure. How sure it is says how well its letters fit each
other, not that there are any. So where nobody has seen a letter (a bubble without a found text,
reread.py), the paper itself is asked, by counting:

even(ink)            many pieces, all the same distance apart: printed dots, not letters. A small
                     patch of grey, 22 points on a grid, was read as one letter in a real book
crowded(ink, text)   far more pieces than the letters it was read as could have
nothing(...)         the reader says the same about an empty sheet

Measured on 408 texts of three books that were found this way: at most 21 pieces for one letter,
unevenness 0.06 and more. A dotted wall: 271 pieces, 0.01. Plain code, no trained file.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

PIECES, UNEVEN = 30, 0.04
FEW, ALIKE = 16, 0.2              # a small patch of dots: then they have to be of one size as well
CROWDED = 60                      # pieces of ink for one letter
SURE = 0.9                        # it was never this sure of an empty sheet
_LETTER = re.compile(r"[ぁ-んァ-ヶ一-龯々〆A-Za-z0-9０-９Ａ-Ｚａ-ｚ]")


def pieces(ink, sizes=False):
    """The middles of the separate pieces of ink"""
    n, _lab, st, mid = cv2.connectedComponentsWithStats(np.asarray(ink, bool).astype(np.uint8), connectivity=8)
    area = st[1:, cv2.CC_STAT_AREA]
    return (mid[1:][area >= 3], area[area >= 3]) if sizes else mid[1:][area >= 3]


def unevenness(mid):
    """How much the way from a piece to its nearest neighbour differs: 0 = a grid"""
    if len(mid) < 2:
        return 1.0
    near = []
    for a in range(0, len(mid), 400):                 # in parts: 5000 dots are 25 million ways
        way = ((mid[a:a + 400, None] - mid[None]) ** 2).sum(2)
        way[np.arange(len(way)), np.arange(a, a + len(way))] = np.inf
        near.append(np.sqrt(way.min(1)))
    near = np.concatenate(near)
    usual = float(np.median(near))
    return float(np.median(np.abs(near - usual))) / max(usual, 0.1)


def even(ink):
    """Of 687 real bubbles with ink (98 pages, four books) none; with 10 to 13 pieces some are: rows of points."""
    mid, area = pieces(ink, sizes=True)
    if len(mid) < FEW or unevenness(mid) >= UNEVEN:
        return False
    usual = float(np.median(area))
    return len(mid) >= PIECES or float(np.median(np.abs(area - usual))) < ALIKE * usual


def crowded(ink, text):
    return len(pieces(ink)) > CROWDED * max(1, len(_LETTER.findall(text)))


def nothing(jobs, reader):
    """jobs: [(picture, text, sure)] -> [is that only what the reader says about an empty sheet?]"""
    from PIL import Image

    def bare(t):
        return "".join(_LETTER.findall(t))
    ask = [i for i, (_c, text, sure) in enumerate(jobs) if sure < SURE and bare(text)]
    out = [False] * len(jobs)
    if not ask:
        return out
    sheets = []
    for i in ask:
        a = np.asarray(jobs[i][0])[..., :3]
        for shade in (255, int(a.mean())):
            sheets.append(Image.fromarray(np.full(a.shape, shade, np.uint8)))
    said, _sure = reader.read_batch(sheets, with_confidence=True)
    for k, i in enumerate(ask):
        out[i] = bare(jobs[i][1]) in (bare(said[2 * k]), bare(said[2 * k + 1]))
    return out


if __name__ == "__main__":
    ok = True

    def check(name, cond, more=""):
        global ok
        ok = ok and bool(cond)
        print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond or not more else "  -> %s" % (more,)))

    def dots(h, w, step, share):
        yy, xx = np.mgrid[0:h * 3, 0:w * 3]
        t = step * 3
        u, v = (xx + yy) / 2 ** .5 % t - t / 2, (xx - yy) / 2 ** .5 % t - t / 2
        a = np.where(u * u + v * v < share * t * t / np.pi, 0, 255).astype(np.uint8)
        return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA) < 128

    for step in (5, 6, 7, 9, 12):
        for share in (.12, .25, .4):
            check("dots every %d px, %d%% black" % (step, 100 * share), even(dots(200, 160, step, share)))
    wall = dots(287, 203, 6, .3)
    wall[:, 180:] = True                                                      # something black beside it
    check("dots beside a black shape", even(wall))
    check("five letters cannot have a thousand pieces", crowded(wall, "そういえば、") and not crowded(dots(60, 60, 12, .3), "そういえば、"))
    rng = np.random.default_rng(1)
    strokes = np.zeros((300, 120), np.uint8)
    for k in range(40):                                                       # letters: strokes of all lengths, in columns
        x, y = 15 + 45 * (k % 2) + int(rng.integers(0, 25)), 8 + 7 * k + int(rng.integers(-3, 4))
        cv2.line(strokes, (x, y), (x + int(rng.integers(-12, 13)), y + int(rng.integers(3, 10))), 1, 3)
    check("strokes of letters stay", not even(strokes) and not crowded(strokes, "ありがとうございます"), unevenness(pieces(strokes)))
    check("a row of six points stays: too few to be a pattern", not even(dots(20, 100, 16, .2)))
    patch = np.zeros((40, 78), bool)
    for x, y in ((64, 2), (64, 7), (51, 10), (56, 10), (67, 10), (72, 10), (11, 18), (43, 18), (48, 18), (59, 18), (64, 18), (11, 23), (59, 23), (3, 26), (19, 26),
                 (35, 26), (59, 26), (3, 31), (35, 31), (11, 34), (27, 34), (43, 34)):
        patch[y:y + 2, x:x + 2] = True
    check("22 small points on a grid, as found in a book", even(patch), unevenness(pieces(patch)))
    patch[10:16, 51:60] = patch[26:30, 3:12] = patch[34:39, 27:30] = patch[18:27, 43:46] = patch[2:9, 64:70] = patch[18:20, 11:30] = patch[31:33, 35:40] = True
    check("as few pieces of different sizes stay", not even(patch))
    row = np.zeros((20, 120), bool)
    row[8:11, 5:110:9] = row[8:11, 6:110:9] = row[8:11, 7:110:9] = True
    check("a row of 12 points stays", not even(row), len(pieces(row)))
    check("no ink, one piece", not even(np.zeros((50, 50), bool)) and unevenness(np.zeros((1, 2))) == 1.0)

    class Reader:
        def read_batch(self, crops, with_confidence=False):
            return ["そういえば、" if np.asarray(c).min() > 100 else "．．．" for c in crops], [0.83] * len(crops)
    from PIL import Image
    sheet = Image.fromarray(np.full((60, 40, 3), 200, np.uint8))
    check("the answer for an empty sheet counts for nothing", nothing([(sheet, "そういえば、", .71), (sheet, "ありがとう", .71)], Reader()) == [True, False])
    check("surely read it is believed", nothing([(sheet, "そういえば、", .97)], Reader()) == [False])
    check("longer, it is a sentence", nothing([(sheet, "そういえば、昨日", .71)], Reader()) == [False])
    print("\nALL PASS" if ok else "\nFAILURES")
    raise SystemExit(0 if ok else 1)
