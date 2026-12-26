"""
mt_typeset.py  -  our own manga lettering engine
=================================================
WHY THIS EXISTS
---------------
The engine's manga2eng renderer never measures the text it draws. It starts
from the ORIGINAL Japanese font size, GUESSES the speech balloon with Canny
edges + a flood fill, then scales by a crude ratio. When that guess collapses
(jagged / tailed / overlapping bubbles) the English comes out microscopic;
when the Japanese was large and vertical, the English overflows. No setting
can fix it because the INPUTS are wrong.

This module owns the lettering instead:
    image + regions + translations  ->  lettered image
Pure geometry + PIL. No ML, no version pins, nothing to break.

THE ALGORITHM
-------------
For every region:
  1. Work out the available area as a CONTINUOUS blend:
       confidence = how much we trust the detected balloon (0..1)
       available  = lerp(text box, balloon box, confidence)
     A clean balloon is trusted and used; a collapsed one falls back
     smoothly toward the text's own footprint. No yes/no branch.
  2. Binary-search the largest font size whose REAL wrapped, measured
     text block fits inside `fill` of that area.
  3. Clamp: never bigger than `grow` x the original Japanese size,
     never smaller than a page-relative floor. So SFX outside bubbles
     stay anchored to their original size, and nothing can vanish.
  4. Draw centred, with the region's own detected colours and a
     contrasting outline.

Everything is pure functions over plain data, so it is testable without
the engine (see the __main__ self-test at the bottom).
"""

from __future__ import annotations

import mt_fonts
import mt_moans
import mt_place
import os
import re
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = ["typeset_page", "Region", "fit_text", "wrap_text",
           "clean_text", "relax_area"]


# Target shape for text we place ourselves: width / height. Lettering reads
# best in a block a bit wider than tall; 1.6 is close to what hand letterers
# use. Only applies where no balloon dictates the shape.
ASPECT = 1.6


def _say(msg):
    """Print without ever killing the run.

    The app's console on Windows is cp1252. Printing Japanese to it raises
    UnicodeEncodeError, and because the engine wraps our whole renderer in
    a try/except that error silently threw the page back to the old
    renderer - no lettering, no watermark removal, no saved page for manual
    editing. One debug line took out three features. Non-ASCII is escaped
    the same way the engine escapes it in its own logs.
    """
    try:
        print(msg.encode("ascii", "backslashreplace").decode("ascii"))
    except Exception:
        pass


def _flag(name, default="1"):
    return str(os.environ.get(name, default)).lower() not in ("0", "false", "no")


# --------------------------------------------------------------------------- #
#  Plain data - deliberately NOT the engine's TextBlock, so this is testable   #
# --------------------------------------------------------------------------- #
class Region:
    """One text area to letter."""

    def __init__(self, text, box, font_size, balloon_box=None,
                 balloon_area=None, fg=(0, 0, 0), bg=(255, 255, 255), angle=0.0,
                 japanese="", safe_box=None):
        self.text = text or ""
        self.japanese = japanese or ""
        # largest ink-free rectangle around the text - a ceiling on
        # growth even when no balloon could be identified
        self.safe_box = tuple(int(v) for v in safe_box) if safe_box else None
        # hearts / decorations kept from the original, (x1, y1, x2, y2)
        self.deco_box = None
        # hearts lifted off the page to stand under the English: [(RGBA, x, y)]
        self.hearts = []
        self.heart_scale = 1.0       # under 1 in a bubble too small for both
        self.box = tuple(int(v) for v in box)          # x1,y1,x2,y2 of the TEXT
        self.font_size = max(1, int(font_size))        # original Japanese size
        self.balloon_box = tuple(int(v) for v in balloon_box) if balloon_box else None
        self.balloon_area = balloon_area               # px count inside the balloon
        self.fg = tuple(int(c) for c in fg)
        self.bg = tuple(int(c) for c in bg)
        self.angle = float(angle)

    @property
    def size(self):
        x1, y1, x2, y2 = self.box
        return max(1, x2 - x1), max(1, y2 - y1)


# --------------------------------------------------------------------------- #
#  The artist's watermark                                                      #
# --------------------------------------------------------------------------- #
# Phrases artists actually use. Matching on WORDING ALONE is not enough - a
# story could say "AI" in a speech bubble - so this only ever contributes
# alongside position and repetition.
_WM_PHRASES = (
    "学習禁止", "無断転載", "転載禁止", "複製禁止", "使用禁止", "禁転載",
    "ai学習", "無断使用", "二次利用禁止", "転載厳禁",
    "learning prohibited", "reproduction prohibited", "unauthorized",
    "learning forbidden", "transfer prohibited", "reproduction is prohibited",
)

# Counts (corner, wording) pairs across the pages of one run, so a mark that
# recurs page after page identifies itself without any word list at all.
_WM_SEEN = {}


def _wm_key(region, page_w, page_h):
    x1, y1, x2, y2 = region.box
    cx, cy = (x1 + x2) / 2.0 / page_w, (y1 + y2) / 2.0 / page_h
    corner = ("L" if cx < 0.5 else "R") + ("T" if cy < 0.5 else "B")
    text = re.sub(r"\s+", "", (region.japanese or region.text or "")).lower()
    return corner, text[:24]


def watermark_score(region, page_w, page_h, repeats=0):
    """0..1 - how sure are we this is the artist's mark, not dialogue?

    Three independent signals, because each alone is wrong:
      EDGE    a credit sits hard against a page edge, in any corner. On its
              own this would also catch a caption placed near the border.
      LOOSE   it lies on open art, not inside a speech balloon. Dialogue
              lives in balloons; watermarks do not.
      NAME    the wording matches a known phrase, OR the same wording has
              appeared in the same corner on other pages of this run.
              Repetition is the stronger half and needs no word list, so
              an artist's own unusual wording is still caught.
    All three must agree. That is what stops "AI" inside a speech bubble
    from being mistaken for a copyright notice.
    """
    x1, y1, x2, y2 = region.box
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    if w * h > 0.06 * page_w * page_h:          # far too big to be a credit
        return 0.0

    edge = min(x1, y1, page_w - x2, page_h - y2) / float(min(page_w, page_h))
    s_edge = _clamp01((0.06 - edge) / 0.06)     # 1 at the very edge, 0 by 6%

    text = re.sub(r"\s+", "", (region.japanese or "") + (region.text or "")).lower()
    s_name = 1.0 if any(p in text for p in _WM_PHRASES) else 0.0
    s_rep = _clamp01((repeats - 1) / 2.0)       # seen on 2 pages -> 0.5, 3 -> 1
    s_id = max(s_name, s_rep)

    # A balloon is a VETO, not a weight. Anything the artist drew a bubble
    # around is dialogue, even a "to be continued" tucked into the corner of
    # every page - which repetition alone would otherwise condemn.
    conf = balloon_confidence(region)
    # ...except hard against the page edge with the known wording. The blank
    # page corner around a credit is closed by the sheet edge and the art,
    # so it floods like a balloon: page 7's "AI学習禁止 無断転載禁止" scored 0.81,
    # was vetoed, and came out as 7 px English in the corner.
    if s_name >= 1.0 and edge < 0.01:
        conf = 0.0
    if conf >= 0.5:
        return 0.0
    s_loose = 1.0 - _clamp01(conf)

    return s_edge * s_loose * s_id


def clean_watermark(img, box, pad=6, tol=10.0):
    """Erase a watermark by restoring the page around it, not guessing.

    The inpainter fills every erased area with a neural guess. Inside a
    speech balloon nobody notices, because new text is drawn on top. A
    watermark is different: nothing is drawn over it, so whatever the model
    invented is left on show - the blur and smearing that stands out in the
    corner of a finished page.

    Almost every credit sits on flat paper. So look at a ring of pixels
    around it: if that ring is essentially one colour, the honest answer is
    that exact colour, and filling it gives a corner indistinguishable from
    blank page. Only when the ring is genuinely busy - the mark lies over
    artwork - do we keep the inpainter's version, which is the best
    available there.

    Returns True if it restored the background.
    """
    a = np.asarray(img)
    H, W = a.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    if x2 <= x1 or y2 <= y1:
        return False                       # nothing to restore
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(W, x2 + pad), min(H, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return False

    r = max(3, pad)
    rx1, ry1 = max(0, x1 - r), max(0, y1 - r)
    rx2, ry2 = min(W, x2 + r), min(H, y2 + r)
    # Judge each SIDE separately, then see how many agree.
    #
    # Looking at the ring as a whole cannot tell two very different things
    # apart: a panel border clipping one edge (paper, restore it) and line
    # art crossing the whole area (do not touch). Both leave a similar
    # fraction of dark pixels. WHERE they are is what differs - a border
    # spoils one side, artwork spoils all of them. So a side has to be
    # nearly pure to count, and most sides have to agree before we act.
    # Each strip covers only its OWN side - the top strip spans the box's
    # width, not the full padded width. Letting them run the whole way
    # across meant the top and bottom both sampled the dark artwork sitting
    # off to the right, so they measured 78-84% pure instead of 100% and
    # the restore was refused on a mark lying on clean white paper.
    sides = {
        "top":    a[ry1:y1, x1:x2],
        "bottom": a[y2:ry2, x1:x2],
        "left":   a[y1:y2, rx1:x1],
        "right":  a[y1:y2, x2:rx2],
    }
    chan = a.shape[2] if a.ndim == 3 else 1
    ring = np.concatenate([s.reshape(-1, chan) for s in sides.values()
                           if s.size]) if any(s.size for s in sides.values()) else None
    if ring is None or len(ring) == 0:
        return False
    ring = ring.astype(np.float64)
    page = np.median(ring, axis=0)                     # the page colour
    agree = float((np.abs(ring - page).max(axis=1) <= tol).mean())

    # At least one WHOLE side must be that colour, cleanly. A credit in the
    # corner of a real page is often boxed in by artwork on two sides and
    # the page edge on a third - demanding three clean sides refused marks
    # that were plainly sitting on white paper. One unambiguous neighbour,
    # plus most of the ring agreeing with it, is the honest test. Line art
    # crossing the area has NO clean side, so it is still refused.
    clean_side = False
    for strip in sides.values():
        if strip.size == 0:
            continue
        px = strip.reshape(-1, chan).astype(np.float64)
        med = np.median(px, axis=0)
        if (float((np.abs(px - med).max(axis=1) <= tol).mean()) >= 0.95
                and float(np.abs(med - page).max()) <= tol):
            clean_side = True
            break
    # ...and the ring must be essentially ONE colour all the way round. A
    # flat fill over anything else cuts every line that passes under the
    # mark: on the 2026-09-28 pages it chopped a bubble outline (page 1,
    # ring 80% page colour), panel lines (pages 2, 5: 68%, 92%) and painted
    # a flat brown bar over shaded hair (page 3: 71%). The inpainter
    # continues those lines; only true blank paper (100% on 9 of 14 pages)
    # is better served by the exact paper colour.
    if not clean_side or agree < 0.97:
        return False                       # lines cross it - keep the inpainter's

    a[y1:y2, x1:x2] = page.round().astype(a.dtype)
    return True


def find_watermarks(regions, page_w, page_h, threshold=0.35, remember=True):
    """Indices of regions that are the artist's mark rather than dialogue."""
    out = []
    for i, r in enumerate(regions):
        key = _wm_key(r, page_w, page_h)
        seen = _WM_SEEN.get(key, 0)
        if watermark_score(r, page_w, page_h, repeats=seen + 1) >= threshold:
            out.append(i)
        if remember:
            x1, y1, x2, y2 = r.box
            edge = min(x1, y1, page_w - x2, page_h - y2) / float(min(page_w, page_h))
            if edge < 0.06:                     # only track edge text
                _WM_SEEN[key] = seen + 1
    return out


# --------------------------------------------------------------------------- #
#  Measuring the balloon - we do this ourselves, and here is why               #
# --------------------------------------------------------------------------- #
_GRAY_CACHE = {}


def _to_gray(img):
    """Luma as uint8. Cached: the same page is asked for hundreds of times
    (every flood, every region) and the conversion was a third of the run."""
    a = np.asarray(img)
    try:
        import zlib
        c = np.ascontiguousarray(a)
        key = (a.shape, a.dtype.str, zlib.crc32(memoryview(c).cast("B")))
        got = _GRAY_CACHE.get(key)
        if got is not None:
            return got
    except Exception:
        key = None
    g = _to_gray_raw(a)
    if key is not None:
        if len(_GRAY_CACHE) > 8:
            _GRAY_CACHE.clear()
        _GRAY_CACHE[key] = g
        g.setflags(write=False)
    return g


def _to_gray_raw(a):
    if a.ndim == 3:
        a = a[..., :3].astype(np.float32)
        g = a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114
    else:
        g = a.astype(np.float32)
    return np.ascontiguousarray(np.clip(g, 0, 255).astype(np.uint8))


def _flood(gray, seed, tol):
    """Boolean mask of the connected same-colour area around `seed`."""
    try:
        import cv2
        h, w = gray.shape
        m = np.zeros((h + 2, w + 2), np.uint8)
        flags = (4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
                 | (255 << 8))
        cv2.floodFill(gray.copy(), m, tuple(seed), 0, tol, tol, flags)
        return m[1:-1, 1:-1] > 0
    except Exception:
        pass
    from collections import deque                      # no-OpenCV fallback
    h, w = gray.shape
    out = np.zeros((h, w), bool)
    sx, sy = seed
    if not (0 <= sx < w and 0 <= sy < h):
        return out
    ref = int(gray[sy, sx])
    lo, hi = ref - tol, ref + tol
    out[sy, sx] = True
    q = deque([(sx, sy)])
    while q:
        x, y = q.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h and not out[ny, nx]:
                if lo <= int(gray[ny, nx]) <= hi:
                    out[ny, nx] = True
                    q.append((nx, ny))
    return out


def inner_rect(mask, box, *, step=3, tol=0.85):
    """Grow a rectangle out from `box` while it stays INSIDE `mask`.

    The flood tells us which pixels belong to the balloon, but its bounding
    BOX is a poor container: a jagged shout, a tailed bubble, or - worst -
    two bubbles that touch and flood as one shape, all give a box far larger
    than the space text may actually occupy. Two balloons joined at the edge
    return the very same box for both, so no way of cutting that box in half
    can recover either bubble.

    Growing outward from the text instead keeps us inside the real shape.
    The rectangle stops at the balloon's outline, so it cannot cross the
    narrow neck into the bubble next door, cannot run down a tail, and
    cannot poke out between the spikes of a burst. What comes back is
    usable space, not a bounding box - which is what the fitter wants.
    """
    H, W = mask.shape
    x1, y1, x2, y2 = (int(v) for v in box)
    x1, y1 = max(0, min(x1, W - 1)), max(0, min(y1, H - 1))
    x2, y2 = max(x1 + 1, min(x2, W)), max(y1 + 1, min(y2, H))
    if not mask[y1:y2, x1:x2].all():
        # The text's own footprint is not cleanly inside (residual art, or a
        # bad box). Fall back to a small seed at the balloon pixel NEAREST
        # its centre - testing only the centre pixel itself was the third
        # place one dirty pixel could throw the whole measurement away.
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        if not mask[cy, cx]:
            sub = mask[y1:y2, x1:x2]
            ys_, xs_ = np.nonzero(sub)
            if len(xs_) == 0:
                return None
            d = (xs_ + x1 - cx) ** 2 + (ys_ + y1 - cy) ** 2
            i = int(np.argmin(d))
            cx, cy = int(xs_[i]) + x1, int(ys_[i]) + y1
        x1, y1, x2, y2 = cx, cy, cx + 1, cy + 1

    # `tol` is how much of the next strip must already be balloon. Demanding
    # 100% is too strict for real art: a rounded bubble or a spiky shout has
    # curved edges, so a strict rectangle stays far inside the shape and the
    # text comes out tiny. A crossing into the NEXT bubble is different - the
    # outline there is solid, so the strip is mostly outside and growth stops.
    def ok(strip):
        return strip.size > 0 and float(strip.mean()) >= tol

    # WIDTH FIRST. Japanese is set vertically, so the text we grow from is a
    # tall ribbon; expanding every side at once keeps that shape and hands
    # the fitter a narrow column. English then breaks into a stack of short
    # lines at a tiny size - across 18 real pages every unreadable region was
    # about twice as tall as it was wide. A rectangle inside a bubble can be
    # wide-and-short or narrow-and-tall; for English the wide one is right.
    def widen():
        moved = False
        while True:
            did = False
            if x1[0] - step >= 0 and ok(mask[y1[0]:y2[0], x1[0] - step:x1[0]]):
                x1[0] -= step; did = moved = True
            if x2[0] + step <= W and ok(mask[y1[0]:y2[0], x2[0]:x2[0] + step]):
                x2[0] += step; did = moved = True
            if not did:
                return moved

    def heighten():
        moved = False
        while True:
            did = False
            if y1[0] - step >= 0 and ok(mask[y1[0] - step:y1[0], x1[0]:x2[0]]):
                y1[0] -= step; did = moved = True
            if y2[0] + step <= H and ok(mask[y2[0]:y2[0] + step, x1[0]:x2[0]]):
                y2[0] += step; did = moved = True
            if not did:
                return moved

    x1, y1, x2, y2 = [x1], [y1], [x2], [y2]
    while widen() | heighten():
        pass
    return (x1[0], y1[0], x2[0], y2[0])


def safe_rect(page, box, *, margin=3.0, tol=28):
    """The largest rectangle around the text that crosses no drawn line.

    measure_balloon answers "is this inside a container?" and says NO when
    the fill escapes - which is what happens with a white shout burst on a
    white page, because the two are the same colour and joined at the
    spikes. The region is then treated as open art and the box is allowed
    to grow, so the English ends up outside the very burst it belongs to.

    This answers a different and always-available question: how far can a
    rectangle spread from this text before it runs into ink? A leaking fill
    still cannot cross the outline, so the answer is the usable space
    whether or not we can call it a balloon. Used as a ceiling on growth,
    never as a reason to grow.
    """
    try:
        gray = _to_gray(page).astype(np.int16)
        H, W = gray.shape
        x1, y1, x2, y2 = (int(v) for v in box)
        # Reference level and scan lines from a SAMPLE, not one pixel. The
        # centre pixel is exactly where inpainting residue sits, and when
        # it read 184 instead of ~250 every row whose centre was clean got
        # discarded - so the "clear run" was measured off the smudge.
        got = _sample_box(gray, box)
        seeds = _seed_points(gray, box, tol)
        if got is None or not seeds:
            return None
        ref = int(round(got[2]))
        cx, cy = seeds[0]
        if not (0 <= cx < W and 0 <= cy < H):
            return None

        # Measure the clear run on EVERY row the text occupies and keep the
        # narrowest. A bubble that opens into the page lower down would
        # otherwise report the page's width - one lucky row deciding the
        # limit for the whole block, which is how text ended up against the
        # outline. The same for columns.
        def run(line, at):
            # the clear run through `at`: same answer as walking pixel by
            # pixel (checked on 20,000 random rows), ~30x faster
            ok = np.abs(line.astype(np.int32) - ref) <= tol
            if not ok[at]:
                return None
            left = np.flatnonzero(~ok[:at])
            right = np.flatnonzero(~ok[at + 1:])
            lo = int(left[-1]) + 1 if left.size else 0
            hi = at + int(right[0]) if right.size else len(line) - 1
            return lo, hi

        step = max(1, (y2 - y1) // 24)
        xs = [run(gray[y], cx) for y in range(y1, max(y1 + 1, y2), step)]
        xs = [r for r in xs if r]
        step = max(1, (x2 - x1) // 24)
        ys = [run(gray[:, x], cy) for x in range(x1, max(x1 + 1, x2), step)]
        ys = [r for r in ys if r]
        if not xs or not ys:
            return None
        sx1, sx2 = max(r[0] for r in xs), min(r[1] for r in xs)
        sy1, sy2 = max(r[0] for r in ys), min(r[1] for r in ys)

        # Never report less room than the text already occupies - if the
        # text itself crosses ink, this tells us nothing useful.
        sx1, sx2 = min(sx1, x1), max(sx2, x2)
        sy1, sy2 = min(sy1, y1), max(sy2, y2)
        if sx2 - sx1 < 2 or sy2 - sy1 < 2:
            return None
        return (sx1, sy1, sx2, sy2)
    except Exception:
        return None


def _sample_box(gray, box, n=7):
    """Sample a grid over `box` -> (points, values, median level).

    The median is what the area behind the erased text ACTUALLY looks
    like. Every single-pixel reading of that - the old flood seed, the old
    safe_rect reference - was one inpainting smudge away from being wrong,
    and being wrong there silently disabled balloon measurement entirely.
    """
    h, w = gray.shape
    x1, y1, x2, y2 = (int(v) for v in box)
    pts = [(int(x), int(y))
           for y in np.linspace(y1, y2, n) for x in np.linspace(x1, x2, n)
           if 0 <= int(x) < w and 0 <= int(y) < h]
    if not pts:
        return None
    vals = np.array([int(gray[y, x]) for x, y in pts])
    return pts, vals, float(np.median(vals))


def _seed_points(gray, box, tol, limit=7):
    """Candidate flood seeds inside `box`, best first.

    WHY THIS EXISTS - it is the whole bug on sketch-style pages.
    The flood used to start from ONE pixel: the exact centre of the text
    box. That makes the entire balloon measurement depend on a single
    pixel being clean, and inpainting does not guarantee that. LaMa
    regularly leaves a faint smudge where a stroke used to be; on the
    page that exposed this, the centre pixel came back at 184 instead of
    ~250, so the fill matched 58 pixels of smudge, the balloon was
    rejected as "too small", confidence dropped to 0.00, and the line was
    then sized as if it were lying on open artwork. Five of six regions
    on that page failed the same way. Nothing downstream can recover from
    it, because the measurement never happened.

    So: sample a grid, take the MEDIAN level as what the balloon's
    interior actually looks like, and seed only from pixels that agree
    with it, nearest the centre first. A smudge is a minority of the
    samples and is simply skipped. This is also why it works on black
    bubbles and toned pages - nothing here assumes white.
    """
    got = _sample_box(gray, box)
    if got is None:
        return []
    pts, vals, ref = got
    x1, y1, x2, y2 = (int(v) for v in box)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    good = [(p, v) for p, v in zip(pts, vals) if abs(v - ref) <= tol]
    good.sort(key=lambda t: (t[0][0] - cx) ** 2 + (t[0][1] - cy) ** 2)
    return [p for p, _ in good[:limit]]


def _fill_text_holes(filled, tbox):
    """Holes in a balloon's paper that sit ON the text are not walls.

    The engine's inpainting leaves a grey smudge where the letters were
    (book 2 p1, "おはよ～○○くん♪"); the flood went round it and the usable
    rectangle came out 130 x 10 px, so the English was set at 17 px in a
    bubble with room for twice that. Enclosed holes that touch the text
    box are filled; holes elsewhere (art inside a white panel) are kept.
    """
    try:
        import cv2
        h, w = filled.shape
        inv = (~filled).astype(np.uint8)
        n, lab = cv2.connectedComponents(inv, connectivity=4)
        border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
        x1, y1, x2, y2 = (max(0, int(v)) for v in tbox)
        on_text = set(np.unique(lab[y1:min(h, y2), x1:min(w, x2)]))
        fill = [i for i in on_text if i != 0 and i not in border]
        if not fill:
            return filled.copy()
        # all holes in ONE pass over the window (was one pass per hole: 70%
        # of lettering time on real 2000 px pages). Same pixels filled.
        return filled | np.isin(lab, fill)
    except Exception:
        return filled


def measure_balloon(page, box, *, margins=(1.4, 3.5, 8.0), tol=28,
                    min_ratio=1.25, max_frac=0.35):
    """Measure the balloon around `box` by flooding the INPAINTED page.

    This is the heart of the module. The engine guesses the balloon by
    running Canny + a flood fill over the ORIGINAL page - but the Japanese
    text is still sitting inside the balloon there, so the fill breaks
    around every stroke and reports a fragment barely larger than the text
    itself. Feeding that fragment to any fitter gives tiny English, and no
    setting can rescue it because the measurement is wrong.

    By the time we letter, the page has been INPAINTED: the text is gone
    and the balloon is a clean, solid, unbroken area. Flooding that is
    reliable.

    Returns ((x1, y1, x2, y2), filled_px) or None. None means "this text is
    not inside a closed shape" - a sound effect or a caption lying on open
    panel art - which is a genuine answer, not a failure: the fill escapes
    into the page, and the caller then sizes from the text's own footprint.

    The search window GROWS until the shape fits inside it. Sizing the
    window from the text alone silently missed every bubble roomier than
    its own text - a short line in a big balloon looked exactly like a leak.
    A page whose bubbles happen to hug their text never shows the fault.
    """
    gray = _to_gray(page)
    H, W = gray.shape
    x1, y1, x2, y2 = (int(v) for v in box)
    tw, th = max(1, x2 - x1), max(1, y2 - y1)
    page_px = float(H) * float(W)

    seeds_page = _seed_points(gray, box, tol)
    if not seeds_page:
        return None

    for margin in margins:
        m = int(max(tw, th) * margin)
        wx1, wy1 = max(0, x1 - m), max(0, y1 - m)
        wx2, wy2 = min(W, x2 + m), min(H, y2 + m)
        crop = np.ascontiguousarray(gray[wy1:wy2, wx1:wx2])
        if crop.size == 0:
            return None
        ch, cw = crop.shape

        best = None
        leaked = False
        done = []                        # (grey of the seed, its flood)
        for sx, sy in seeds_page:
            seed = (sx - wx1, sy - wy1)
            if not (0 <= seed[0] < cw and 0 <= seed[1] < ch):
                continue
            # a seed of the same grey inside a flood already made gives that
            # same flood again: nothing new to measure
            grey = int(crop[seed[1], seed[0]])
            if any(grey == g_ and f_[seed[1], seed[0]] for g_, f_ in done):
                continue
            filled = _flood(crop, seed, tol)
            n = int(np.count_nonzero(filled))
            if n == 0:
                continue
            done.append((grey, filled))
            filled = _fill_text_holes(filled, (x1 - wx1, y1 - wy1, x2 - wx1, y2 - wy1))
            # A closed area covering a third of the page is not a speech
            # balloon - it is the white background INSIDE a panel border,
            # which is closed too. Sizing a sound effect to fill a whole
            # panel would be a spectacular way to ruin a page.
            if n > max_frac * page_px:
                return None
            # Touching the WINDOW edge means the fill escaped and we should
            # widen and retry. Touching the PAGE edge means no such thing:
            # the page border is a real wall, and plenty of bubbles are
            # drawn hard against the top or side of the sheet. Treating
            # those two as the same thing rejected every edge-hugging
            # bubble on the page, no matter how obviously closed it was.
            if ((wx1 > 0 and filled[:, 0].any()) or (wy1 > 0 and filled[0].any())
                    or (wx2 < W and filled[:, cw - 1].any())
                    or (wy2 < H and filled[ch - 1].any())):
                leaked = True            # this seed's shape is not closed
                continue
            # Usable space, not the bounding box - see inner_rect().
            rect = inner_rect(filled, (x1 - wx1, y1 - wy1,
                                       x2 - wx1, y2 - wy1))
            if rect is None:
                continue
            rx1, ry1, rx2, ry2 = rect
            area = int(max(1, rx2 - rx1) * max(1, ry2 - ry1))
            # "Barely bigger than the text" is judged on the BALLOON (the
            # flood's pixel count), never on the rectangle inscribed in it.
            # The inscribed rectangle of a round bubble is ~60% of the
            # bubble, and vertical Japanese in a padded box fills most of
            # that - so comparing the RECTANGLE with the text rejected real,
            # well-lettered bubbles as "failed detections" and the English
            # was then set at the size of the Japanese footprint: tiny text
            # in big bubbles on every toned / round-bubble page.
            if n < min_ratio * tw * th:
                continue                 # barely bigger than the text itself
            # The box we hand back is the usable rectangle; the number is
            # the balloon's real filled area, which is what balloon_area
            # has always been documented to be (Region, confidence, solidity).
            cand = ((wx1 + rx1, wy1 + ry1, wx1 + rx2, wy1 + ry2), n, area)
            if best is None or area > best[2]:
                best = cand
        if best is not None:
            return best[0], best[1]

        # Nothing closed at this window size. If EVERY seed leaked and the
        # window is already the whole image, the text really is on open
        # art; otherwise widen and try again.
        if leaked and wx1 == 0 and wy1 == 0 and wx2 == W and wy2 == H:
            return None
    return None


# --------------------------------------------------------------------------- #
#  Geometry helpers                                                            #
# --------------------------------------------------------------------------- #
def balloon_confidence(region) -> float:
    """0..1 - how much do we trust the detected balloon for this region?

    Continuous, never a yes/no branch. Three additive signals, then a
    sanity MULTIPLIER:
      size      the balloon should be meaningfully bigger than its own text
      solid     a real balloon fills its bounding box; a leak/edge is ragged
      coverage  the balloon must actually CONTAIN the text it belongs to
                (this is what catches a collapsed detection - a tiny blob
                can look perfectly "solid" while covering none of the text)
      sanity    a balloon that dwarfs its text is a runaway flood fill;
                applied as a multiplier so it can veto, not just nudge
    """
    if not region.balloon_box:
        return 0.0
    x1, y1, x2, y2 = region.box
    tw, th = region.size
    text_area = float(tw * th)

    bx1, by1, bx2, by2 = region.balloon_box
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    bbox_area = float(bw * bh)
    filled = float(region.balloon_area) if region.balloon_area else bbox_area

    ratio = filled / text_area
    s_size = _clamp01((ratio - 1.0) / 0.75)
    s_solid = _clamp01(filled / bbox_area)

    ix = max(0, min(x2, bx2) - max(x1, bx1))
    iy = max(0, min(y2, by2) - max(y1, by1))
    s_cover = _clamp01((ix * iy) / text_area)

    # A "balloon" no bigger than the text it holds is not a balloon, it is a
    # failed detection wearing the text's own outline. It scores perfectly on
    # solidity and coverage, so those signals alone rated real bubbles and
    # bare page text alike at ~0.8 - which silently disabled every
    # low-confidence safeguard. Size is therefore a GATE, not a vote.
    #
    # The gate opens between 1.12x and 1.42x the text area. A hugging outline
    # (the failure this guards against) is ~1.1x; the tightest REAL bubble
    # on the 2026-09-28 pages - vertical Japanese filling a round bubble -
    # is 1.36x. The old 1.15..2.0 ramp scored that bubble 0.15, so it was
    # lettered as bare page art: the "tiny text in a big bubble" fault.
    gate = _clamp01((ratio - 1.12) / 0.30)
    # Runaway check. This used to fire at 40x the text area, which also
    # condemned a perfectly good roomy balloon holding one short word
    # ("Huh?" in a big bubble is easily 200x its own footprint). Page-sized
    # nonsense is now rejected by measure_balloon's page fraction instead,
    # so this only needs to catch the truly absurd.
    sanity = 1.0 if filled < 250.0 * text_area else 0.15
    # A closed patch of ARTWORK is not a balloon. Skin, a shirt or a floor
    # is flat enough to flood as one closed shape, and a moan lettered on
    # it ("I...!", "KA") then got a "balloon" 16-30x its size, was set at
    # 100+ px and centred on the patch, 90 px from where it was drawn.
    # The tell is position: artists centre dialogue in a bubble - on the
    # real pages every bubble held its text within 0.24 of centre, while
    # the art patches sat 0.47-0.61 off. Both conditions must hold (roomy
    # AND off-centre), so a centred "Huh?" in a huge bubble stays trusted.
    hw, hh = max(1.0, bw / 2.0), max(1.0, bh / 2.0)
    offc = max(abs((x1 + x2) / 2.0 - (bx1 + bx2) / 2.0) / hw,
               abs((y1 + y2) / 2.0 - (by1 + by2) / 2.0) / hh)
    roomy = _clamp01((ratio - 4.0) / 4.0)
    placed = 1.0 - roomy * _clamp01((offc - 0.28) / 0.14)
    return _clamp01((0.40 * s_size + 0.25 * s_solid + 0.35 * s_cover)
                    * gate * sanity * placed)


def available_area(region, conf: float):
    """Blend the text box toward the balloon box by confidence."""
    x1, y1, x2, y2 = region.box
    if not region.balloon_box or conf <= 0.0:
        return region.box
    bx1, by1, bx2, by2 = region.balloon_box
    # Never smaller than the text it contains.
    bx1, by1 = min(bx1, x1), min(by1, y1)
    bx2, by2 = max(bx2, x2), max(by2, y2)
    return (
        int(round(x1 + (bx1 - x1) * conf)),
        int(round(y1 + (by1 - y1) * conf)),
        int(round(x2 + (bx2 - x2) * conf)),
        int(round(y2 + (by2 - y2) * conf)),
    )


def _clamp01(v):
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else float(v))


def area_budget(region, text, *, cap=4.0):
    """How much MORE space than the Japanese may this text claim?

    Outside a balloon nothing bounds us but the page, and growing each axis
    by 3x quietly means NINE times the area. Measured over 18 real pages the
    median open-art region was taking 3.6x its original footprint and the
    worst took 9.0x - which is how one narration box became a 585x1138 wall
    across a third of the page.

    English genuinely needs more room than Japanese, so some growth is
    right. How much is knowable: compare how many characters the Japanese
    fitted in its box (its area divided by the size it was drawn at) with
    how many the English has. Two to three times is normal and allowed.
    Sixteen times means the region is WRONG - several bubbles merged into
    one, or a bad size estimate - and the right answer there is smaller
    text, never a block that swallows the artwork.
    """
    x1, y1, x2, y2 = region.box
    box = float(max(1, x2 - x1) * max(1, y2 - y1))
    anchor = float(max(1, region.font_size))
    if cap <= 1.0:
        return float("inf")            # 0 or less = budget disabled
    jp_chars = max(1.0, box / (anchor * anchor))
    en_chars = max(1.0, float(len(text or "")))
    need = _clamp01((en_chars / jp_chars - 1.0) / (cap - 1.0))
    return box * (1.0 + need * (cap - 1.0))


def clamp_to_budget(area, budget):
    """Shrink `area` about its centre until it fits the budget."""
    x1, y1, x2, y2 = area
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    cur = float(w * h)
    if cur <= budget or budget <= 0:
        return (x1, y1, x2, y2)
    k = (budget / cur) ** 0.5
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw, hh = w * k / 2.0, h * k / 2.0
    return (int(round(cx - hw)), int(round(cy - hh)),
            int(round(cx + hw)), int(round(cy + hh)))


def relax_area(area, conf, page_w, page_h, others=(), balloon_box=None,
               *, need_w=0, need_h=0, max_grow=3.0, safe_box=None):
    """Widen a box just enough to keep whole words on one line.

    Japanese fits far more meaning into a small footprint than English, and
    is often set vertically as well, so the erased footprint is regularly
    too small for the English word that has to replace it - no font size
    makes "YEARS" fit a 59px box, and the fitter is forced to break it
    ("YEA / RS"). That footprint is not a container though, it is just the
    shape the old text happened to have, so we may spread sideways into the
    space the Japanese was lifted out of.

    This is DEMAND-driven: the caller passes the width actually needed by
    the longest word, and we grow by that much and no more. An earlier
    shape-based rule ("only widen tall, narrow boxes") missed these labels
    entirely, because they are wider than they are tall - they are simply
    small.

    Hard limits, in order: the detected balloon (if it is at least as wide
    as we already are, so a collapsed detection can't shrink us), any
    neighbouring text area on the same rows, and the page edge. When we DO
    trust a balloon (conf >= 0.5) it is a real container: we would rather
    set smaller type than spill outside the bubble, so we leave it alone.
    """
    x1, y1, x2, y2 = (int(v) for v in area)
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    if conf >= 0.5:
        return (x1, y1, x2, y2)

    nx1, nx2, ny1, ny2 = float(x1), float(x2), float(y1), float(y2)

    if need_w > w:
        want = min(int(need_w), int(w * max_grow))
        if want > w:
            cx = (x1 + x2) / 2.0
            nx1, nx2 = cx - want / 2.0, cx + want / 2.0
            if balloon_box and (balloon_box[2] - balloon_box[0]) >= w:
                nx1 = max(nx1, float(balloon_box[0]))
                nx2 = min(nx2, float(balloon_box[2]))
            for ox1, oy1, ox2, oy2 in others or ():
                if oy2 <= y1 or oy1 >= y2:             # not on the same rows
                    continue
                if ox2 <= x1:
                    nx1 = max(nx1, float(ox2))
                elif ox1 >= x2:
                    nx2 = min(nx2, float(ox1))
            if safe_box and (safe_box[2] - safe_box[0]) >= (x2 - x1):
                nx1 = max(nx1, float(safe_box[0]))     # never cross ink
                nx2 = min(nx2, float(safe_box[2]))
            nx1 = max(0.0, min(nx1, float(x1)))        # never narrower
            nx2 = min(float(page_w), max(nx2, float(x2)))

    # Height matters just as much. A "39 years old" label is 28px tall
    # because 3 Japanese characters fitted there; the English needs two
    # lines. Refusing to grow downward forces the type down to 14px, which
    # breaks the rule that text outside a bubble keeps its drawn size.
    if need_h > h:
        want = min(int(need_h), int(h * max_grow))
        if want > h:
            cy = (y1 + y2) / 2.0
            ny1, ny2 = cy - want / 2.0, cy + want / 2.0
            if balloon_box and (balloon_box[3] - balloon_box[1]) >= h:
                ny1 = max(ny1, float(balloon_box[1]))
                ny2 = min(ny2, float(balloon_box[3]))
            for ox1, oy1, ox2, oy2 in others or ():
                if ox2 <= x1 or ox1 >= x2:             # not in the same columns
                    continue
                if oy2 <= y1:
                    ny1 = max(ny1, float(oy2))
                elif oy1 >= y2:
                    ny2 = min(ny2, float(oy1))
            if safe_box and (safe_box[3] - safe_box[1]) >= (y2 - y1):
                ny1 = max(ny1, float(safe_box[1]))
                ny2 = min(ny2, float(safe_box[3]))
            ny1 = max(0.0, min(ny1, float(y1)))        # never shorter
            ny2 = min(float(page_h), max(ny2, float(y2)))

    return (int(round(nx1)), int(round(ny1)), int(round(nx2)), int(round(ny2)))


# --------------------------------------------------------------------------- #
#  Containment - the one guarantee, made on the OUTPUT                         #
# --------------------------------------------------------------------------- #
#
# THE ROOT CAUSE, written down so nobody re-litigates it.
#
# Everything before this point PREDICTS how much room a line has: flood the
# inpainted page, score the result, blend the box toward it, grow on demand,
# cap by budget. Six estimates in a row, and text left the bubble whenever
# any one of them was wrong.
#
# They are wrong often, and not because the code is bad. A manga bubble is
# usually white on a white page, separated by a thin line that the artist
# frequently leaves OPEN - a gap where the tail meets the border, a break
# for an overlapping figure, a soft edge lost to JPEG. Walking the left wall
# of one real bubble: x=312 at y=150, x=301 at y=230, x=44 at y=250, x=0 at
# y=290. The wall simply stops. A flood escapes through the gap and reports
# half the page; morphological sealing at 3, 5, 7, 9 and 13 px was measured
# and the flood still escaped every time. You cannot close a wall that was
# never drawn, so the bubble is NOT recoverable from pixels in general.
#
# One fact never fails: the artist already fitted Japanese inside that
# bubble, and `safe_rect` measures the clear run of page around it. That
# footprint is PROOF of available space - the only proof we ever get.
#
# So we stop trusting the chain and check the result instead. Measure the
# block we are about to draw; if it does not fit the proven space, shrink
# until it does, then place it inside that space. Estimates may still be
# wrong; the text stays in the bubble anyway. That is the difference
# between a heuristic and a guarantee.
def containment_box(region, conf, page_w, page_h, *, contain=2.0):
    """The rectangle the finished English block must stay inside.

    In order of how much we trust it:
      1. a balloon we actually believe (conf >= 0.5) - a real container;
      2. `safe_box` - the measured clear run of page around the text, which
         is evidence rather than inference;
      3. the Japanese footprint grown by `contain` - used only when there
         was no page to measure (synthetic pages, unit tests).
    Never smaller than the Japanese footprint itself, never off the page.
    """
    x1, y1, x2, y2 = region.box
    if region.balloon_box and conf >= 0.5:
        lim = tuple(float(v) for v in region.balloon_box)
    else:
        w, h = max(1, x2 - x1), max(1, y2 - y1)
        k = max(1.0, float(contain)) - 1.0
        lim = (x1 - w * k / 2.0, y1 - h * k / 2.0,
               x2 + w * k / 2.0, y2 + h * k / 2.0)
        # Every bound we have, all at once. A balloon we do not fully trust
        # is still a shape the flood could not get out of, and safe_box is
        # still measured clear space - taking only one of them let a region
        # with a low-confidence balloon (and therefore no safe_box) fall
        # back to plain 2x growth, which is looser than either.
        for ev in (region.balloon_box, region.safe_box):
            if ev:
                lim = (max(lim[0], float(ev[0])), max(lim[1], float(ev[1])),
                       min(lim[2], float(ev[2])), min(lim[3], float(ev[3])))
    lim = (min(lim[0], x1), min(lim[1], y1),      # at least the Japanese had
           max(lim[2], x2), max(lim[3], y2))
    return (max(0.0, lim[0]), max(0.0, lim[1]),
            min(float(page_w), lim[2]), min(float(page_h), lim[3]))


def stroke_for(size, outline=True):
    """Outline width at a given font size - ink, so containment counts it."""
    return max(1, int(size) // 12) if outline else 0


def _edge_for(r, size, outline, room):
    """Width of the drawn edge: as wide as the original had it on artwork, where a
    hairline left black letters unreadable. Not wider than `room`."""
    own = stroke_for(size, outline)
    return max(own, min(int(round(getattr(r, "halo", 0) * size)), int(room))) if outline else own


def contain_block(text, lines, size, bw, bh, limit, load_font, measure,
                  *, floor=8, margin=0.97, outline=True, split=False,
                  hyphenate=False):
    """Shrink until the block provably fits `limit`. Returns the new fit.

    `margin` leaves a hair of clearance so the text does not sit ON the
    bubble line - "touching the edge" reads as badly as spilling out. The
    outline counts too: a 9 px stroke is 9 px of real black ink past the
    measured edge of the glyphs, and measuring only the glyphs is how a
    block that "fitted" still crossed the line.
    """
    lim_w = max(1.0, (limit[2] - limit[0]) * margin)
    lim_h = max(1.0, (limit[3] - limit[1]) * margin)
    steps = 0
    floor = max(6, int(floor))
    pad = 2.0 * stroke_for(size, outline)
    # Breaking a word is how a block gets narrower WITHOUT getting smaller,
    # so a loop that only asks "does it fit yet?" reaches for it at once:
    # "I'D RATHER BE DATING..." shrank ONE pixel and came out as
    # "RATH / ER / DATI / NG" - undoing the fitter, which had carefully
    # refused every broken word. A broken word now counts as not fitting,
    # and we keep shrinking. Only a single long token (a stretched scream)
    # may be split, as fit_text allows, and only the floor can force it.
    may_split = _long_token(text)
    while ((bw + pad > lim_w or bh + pad > lim_h or (split and not may_split))
           and size > floor and steps < 200):
        size -= 1
        steps += 1
        pad = 2.0 * stroke_for(size, outline)
        f = load_font(size)
        lines, split = _wrap(text, f, max(1.0, lim_w - pad), measure,
                             hyphenate=hyphenate)
        lines = lines or [text]
        bw, bh = _block_size(lines, f, measure, max(1, int(size * 0.18)))
    return size, lines, bw, bh, steps


def place_block(bw, bh, area, limit, page_w, page_h, pad=0.0):
    """Centre the block in `area`, then slide it back inside `limit`.

    Fitting alone is not enough: the area we sized against is centred on
    the erased Japanese, which for vertical text sits off to one side of
    the bubble. That is why lines came out "a little to the right" even
    when they were small enough. Size answers how big; this answers where.
    """
    cx = (area[0] + area[2]) / 2.0
    cy = (area[1] + area[3]) / 2.0
    lx1, ly1 = limit[0] + pad, limit[1] + pad
    lx2, ly2 = limit[2] - pad, limit[3] - pad
    if (lx2 - lx1) >= bw:                      # only slide if it can fit
        cx = min(max(cx, lx1 + bw / 2.0), lx2 - bw / 2.0)
    if (ly2 - ly1) >= bh:
        cy = min(max(cy, ly1 + bh / 2.0), ly2 - bh / 2.0)
    cx = min(max(cx, bw / 2.0), max(bw / 2.0, page_w - bw / 2.0))
    y = min(max(cy - bh / 2.0, 0.0), max(0.0, page_h - bh))
    return cx, y


# --------------------------------------------------------------------------- #
#  Text clean-up                                                               #
# --------------------------------------------------------------------------- #
_DOTS_RE = re.compile(r"[.·‧・…](?:\s*[.·‧・…])+")
_SPACE_RE = re.compile(r"\s{2,}")
# Letters only - "1000" must never become "100".
_RUN_RE = re.compile(r"([^\W\d_])\1{2,}", re.UNICODE)

# NFKC folds the FULL-WIDTH forms (（ ） ． ！ ？) but not these, which are
# separate characters rather than compatibility variants.
_CJK_PUNCT = str.maketrans({
    "。": ".", "、": ",", "‥": "...", "〜": "~", "～": "~",
    "「": '"', "」": '"', "『": '"', "』": '"',
    "《": '"', "》": '"', "【": "[", "】": "]",
    "〈": "<", "〉": ">", "―": "-", "‐": "-", "–": "-", "—": "-",
    # the censor marks in names ("○○-kun"); the font has no ○, so without
    # this the name vanished and "-KUN" was left (2026-09-29, book 2)
    "○": "O", "〇": "O", "◯": "O", "●": "O",
})


def clean_text(text):
    """Make translator output safe for a Latin comic font.

    A translator can hand back Japanese punctuation it did not translate -
    （ ） ． ！ ？ 。 「 」 - and a Latin comic font has no glyphs for any of
    it, so PIL draws the font's .notdef box (which at lettering size reads
    as a stray "No"). We fold CJK punctuation onto its ASCII twin, let NFKC
    handle every full-width form, then collapse scattered dots into one
    ellipsis.
    """
    t = unicodedata.normalize("NFKC", (text or "").translate(_CJK_PUNCT))
    t = _DOTS_RE.sub("...", t)

    # Collapse stretched vowels. Japanese draws out a sound with a long bar
    # or repeated kana (はぁあぁ〜), and the translator transliterates it
    # LITERALLY: four characters come back as "Haaaaaaaaaaaaaaaaaaaaaaaaaaaaa".
    # That is a text fault, and no lettering can hide it - set it whole and
    # it becomes a hairline, break it and it becomes a wall of letters
    # across the artwork. Three in a row reads as a drawn-out sound and
    # occupies roughly the space the original did.
    keep = int(os.environ.get("MT_TS_REPEAT", "3") or 3)
    if keep >= 1:
        t = _RUN_RE.sub(lambda m: m.group(1) * keep, t)

    t = _SPACE_RE.sub(" ", t)
    return t.strip()


def _make_glyph_filter(font_path):
    """f(text) -> text this font can really draw: letters it lacks in plain
    spelling (é -> e), anything else it lacks left out rather than printed
    as a box. See mt_fonts.can_draw."""
    def flt(text):
        try:                    # plain letters too: some fonts lack "~" or "-"
            kept = mt_fonts.drawable(font_path, text)
        except Exception:
            return text
        return _SPACE_RE.sub(" ", kept).strip()

    return flt


# --------------------------------------------------------------------------- #
#  Text layout                                                                 #
# --------------------------------------------------------------------------- #
# Break AFTER a hyphen that sits between two letters: "FUMIKO-SAN" can end
# a line at "FUMIKO-", but a leading/trailing dash or "--" is left alone.
#
# Likewise a drawn-out sound may end a line before its tilde run
# ("OH / ~~..."): without that, a 2-letter moan in a narrow bubble was split
# between its LETTERS ("O / H~ / ~..."), because it counted as one long word.
_HYPHEN_BREAK = re.compile(r"(?<=[^\W\d_]-)(?=[^\W\d_])|(?<=[^\W\d_])(?=~)",
                           re.UNICODE)


def _long_token(text, n=8):
    """True for ONE unbreakable token with at least `n` letters.

    Only such a token - a stretched scream like "HAAAAAAAAA" - may be split
    between letters; for anything shorter a smaller size is always better.
    """
    words = (text or "").split()
    # A real word was cut like a scream: "EMPL / OYME / NT!?" (2026-12-22), and one
    # without a place for a hyphen still was: "HO / NE / ST / LY." (2026-12-25).
    return len(words) == 1 and sum(c.isalpha() for c in words[0]) >= n and _scream(words[0])


def _scream(word):
    """A letter drawn out (HAAAAA). Three dots are not: they made a scream of
    "UNDERSTOOD...", which was then cut "UND / ERS / TOO / D..." (2026-12-23)."""
    return bool(re.search(r"([^\W\d_])\1\1", word or ""))


_VOWELS = frozenset("AEIOUY")
# Consonant pairs that make ONE sound - never split between them.
_DIGRAPHS = frozenset(("TH", "CH", "SH", "PH", "WH", "GH", "CK", "QU", "NG"))
# Pairs that may START a syllable - a break goes BEFORE them (CONCEN-TRATE).
_ONSETS = frozenset(("BL", "BR", "CL", "CR", "DR", "FL", "FR", "GL", "GR", "PL",
                     "PR", "SC", "SK", "SL", "SM", "SN", "SP", "ST", "SW", "TR",
                     "TW", "WR"))
_PREFIXES = ("UNDER", "OVER", "INTER", "SUPER", "TRANS", "COUNTER", "DIS", "MIS", "PRE",
             "PRO", "OUT", "UN", "RE", "IN")
_SUFFIXES = ("TION", "SION", "MENT", "NESS", "LESS", "ABLE", "IBLE", "FUL",
             "ING", "THING", "BODY", "WHERE", "SELF", "TIME", "ONE", "FORE", "MORE", "FORT")


def _hyphen_points(word):
    """Where a long word may be broken with a hyphen, best first.

    Returns [(k, score)] - break as word[:k] + "-" / word[k:]. A small
    rule set rather than a dictionary (no new dependency in the engine's
    venv): prefixes/suffixes/compounds (UN-, -TION, -THING), a doubled
    consonant (EMBAR-RASSED), two consonants between vowels (CON-CERN),
    a consonant cluster that can start a syllable (CONCEN-TRATE), and last
    a single consonant between vowels. Never inside a digraph (MAC-HINE),
    never leaving fewer than 3 letters on the first line or 4 on the next
    (except before a known suffix), never in words under 7 letters.
    """
    w = word or ""
    lead = len(w) - len(w.lstrip("\"'([<.\u2026-\u2013\u2014~"))
    core = ""
    for ch in w[lead:]:
        if ch.isalpha() and ch.isascii():
            core += ch.upper()
        else:
            break                       # stop at ', -, ?, ! ... (DON'T, ME...!)
    n = len(core)
    if n < 7:
        return []
    out = {}
    for k in range(2, n - 1):
        head, tail = core[:k], core[k:]
        a, b = core[k - 1], core[k]
        pair = a + b
        score = None
        if head in _PREFIXES and n - k >= 4:
            score = 0
        elif tail in _SUFFIXES or any(tail.startswith(s) for s in ("TION", "SION")):
            # not SOMETH-ING (digraph) and not CUMM-ING (CUM-MING instead)
            if (core[k - 2:k] not in _DIGRAPHS and pair not in _DIGRAPHS
                    and not (core[k - 2] == a and a not in _VOWELS)):
                score = 0
        elif tail == "LY" and k >= 4 and pair not in ("BL", "CL", "FL", "GL", "PL"):
            score = 1                                       # HONEST-LY, not ASSEMB-LY
        if score is None and k >= 3 and n - k >= 4 and pair not in _DIGRAPHS:
            vb = core[k - 2] in _VOWELS if k >= 2 else False
            vn = core[k + 1] in _VOWELS if k + 1 < n else False
            ca, cb = a not in _VOWELS, b not in _VOWELS
            if ca and cb and a == b:
                score = 1                                   # EMBAR-RASSED
            elif ca and cb and vb and vn:
                score = 1                                   # CON-CERN
            elif (not ca) and cb and core[k:k + 2] in _ONSETS and k + 2 < n \
                    and core[k + 2] in _VOWELS:
                score = 2                                   # A-TRAIN
            elif ca and cb and core[k:k + 2] in _ONSETS and vb and k + 2 < n \
                    and core[k + 2] in _VOWELS:
                score = 2                                   # CONCEN-TRATE
            elif (not ca) and cb and vn and core[k:k + 2] not in _DIGRAPHS \
                    and k + 1 < n:
                score = 3                                   # PRO-MISE
        if score is None and k == 2 and n >= 8 and a not in _VOWELS and b not in _VOWELS \
                and core[0] in _VOWELS and core[3] in _VOWELS and pair not in _DIGRAPHS:
            score = 2                                       # EX-PECTED, EN-HANCE
        if score is not None and k >= 2 and (k >= 3 or head in _PREFIXES or n >= 8):
            out[lead + k] = min(score, out.get(lead + k, 9))
    return sorted(out.items(), key=lambda t: (t[1], -t[0]))


def _hyphenate_fit(word, font, max_w, measure):
    """(head-with-hyphen, rest) for the longest head that fits, or None."""
    pts = _hyphen_points(word)
    if not pts:
        return None
    for limit in (2, 3):                 # good breaks first, V-CV only if needed
        best = None
        for k, s in pts:
            if s > limit:
                continue
            head = word[:k] + "-"
            if measure(head, font)[0] <= max_w and (best is None or k > best):
                best = k
        if best is not None:
            return word[:best] + "-", word[best:]
    return None


def _cut_word(word, font, max_w, measure):
    """Where to cut a word that is too wide: at a syllable if one fits (SOME-THING, not
    SOMETHI-NG), else the last letters that fit with a hyphen, before a consonant if
    possible, two letters on each side."""
    good = [(score, -k) for k, score in _hyphen_points(word) if measure(word[:k] + "-", font)[0] <= max_w]
    if good:
        return -min(good)[1]
    at = [i for i, c in enumerate(word) if c.isalpha()] or [0]
    ok = [k for k in range(at[0] + 2, at[-1]) if word[k - 1].isalpha() and word[k].isalpha()
          and measure(word[:k] + "-", font)[0] <= max_w]
    nice = [k for k in ok if word[k].upper() not in _VOWELS and word[k - 1:k + 1].upper() not in _DIGRAPHS]
    return max(nice or ok, default=0)


def _glue_punct(pieces):
    """Never start a line with a lone "~" or "!!": glue it to the word before.

    Only SHORT tails (1-2 marks). Gluing a long one ("HAPPY~...!") makes a
    10-character word that sets the size of the whole block - measured on
    the 2026-09-28 pages it cost 42 px -> 29 px - so "~...!" may still
    take its own line.
    """
    out = []
    for p, spaced in pieces:
        if out and len(p) <= 2 and not any(c.isalnum() for c in p):
            q, sp = out[-1]
            out[-1] = (q + p, sp)
        else:
            out.append((p, spaced))
    return out


def _pieces(text):
    """Wrappable pieces of `text`: [(piece, space_before)].

    A hyphen is a legitimate place to end a line ("FUMIKO- / SAN'S"), the
    way a letterer breaks a name that will not fit - far better than
    shrinking the whole block for one compound, and never a broken word.
    """
    pieces = []
    for w in (text or "").split():
        parts = _HYPHEN_BREAK.split(w) if ("-" in w or "~" in w) else [w]
        for j, p in enumerate(parts):
            if p:
                pieces.append((p, j == 0))
    return _glue_punct(pieces)


def _wrap(text, font, max_w, measure, hyphenate=False):
    """Greedy word wrap.

    Returns (lines, had_to_split). A word wider than the whole line is
    hard-split as a LAST RESORT - the fitter treats that as "does not fit"
    so it tries a smaller size first. Without this, mid-word breaks like
    "PLEAS / E GO" sneak through because splitting makes the block narrower
    and therefore look like it fitted.

    hyphenate=True lets a too-wide word break at a proper syllable with a
    hyphen (CONCEN- / TRATE) - the way a letterer fits a long word into a
    narrow balloon. That is NOT counted as a split. The fitter only asks
    for it when the text would otherwise fall below the size floor.
    """
    pieces = _pieces(text)
    if not pieces:
        return [], False
    lines, cur, split = [], "", False
    queue = list(pieces)
    while queue:
        w, spaced = queue.pop(0)
        trial = w if not cur else cur + (" " if spaced else "") + w
        if measure(trial, font)[0] <= max_w:
            cur = trial
            continue
        if cur:                       # start a new line with this piece
            lines.append(cur)
            cur = ""
        if measure(w, font)[0] <= max_w:
            cur = w
            continue
        if hyphenate:
            hy = _hyphenate_fit(w, font, max_w, measure)
            if hy:
                lines.append(hy[0])
                queue.insert(0, (hy[1], None))
                continue
        # the word alone is too wide - hard-split it. A real word shows with a
        # hyphen that it goes on (DIFFE- / RENT); only a scream is just cut.
        split = True
        if not _scream(w) and (spaced is None or sum(c.isalpha() for c in w) >= 5):
            k = _cut_word(w, font, max_w, measure)
            if k:
                lines.append(w[:k] + "-")
                queue.insert(0, (w[k:], None))        # None: the rest of a cut word
                continue
        part = ""
        for ch in w:
            if part and measure(part + ch, font)[0] > max_w:
                lines.append(part)
                part = ch
            else:
                part += ch
        cur = part
    if cur:
        lines.append(cur)
    return lines, split


def wrap_text(text, font, max_w, measure):
    """Greedy word wrap (lines only)."""
    return _wrap(text, font, max_w, measure)[0]


def _block_size(lines, font, measure, line_gap):
    if not lines:
        return 0, 0
    widths, heights = [], []
    for ln in lines:
        w, h = measure(ln, font)
        widths.append(w)
        heights.append(h)
    total_h = sum(heights) + line_gap * (len(lines) - 1)
    return max(widths), total_h


def fit_text(text, area_w, area_h, load_font, measure, *,
             min_size, max_size, fill=0.92, line_gap_ratio=0.18,
             hyphenate=False):
    """Binary-search the largest font size whose MEASURED block fits.

    Passes, each a fallback for the one before:
      1. fits inside `fill` of the area, no word broken       (the good case)
      2. fits inside the WHOLE area, no word broken           (spend the margin
         rather than hyphenate - a slightly tight line beats "MIST / AKE")
      3. same, but allowed down to 3/4 of the size floor      (a narrow bubble
         we are not allowed to widen: smaller type is still better than
         "MIS / TAK / E." - readability dies at the broken word, not at 16px)
      4. same, with syllable hyphens (BLACK- / OUT)           (rather than 10px)
      5. whole words down to half the floor
      6. largest size that fits at all, splitting allowed     (last resort)
    Returns (size, lines, block_w, block_h) - never None, so text can never
    disappear.
    """
    def search(target_w, target_h, forbid_split, floor=None, hyph=None):
        floor = int(min_size if floor is None else floor)
        hyph = hyphenate if hyph is None else hyph
        best, lo, hi = None, floor, int(max(floor, max_size))
        while lo <= hi:
            mid = (lo + hi) // 2
            font = load_font(mid)
            gap = max(1, int(mid * line_gap_ratio))
            lines, split = _wrap(text, font, target_w, measure,
                                 hyphenate=hyph)
            bw, bh = _block_size(lines, font, measure, gap)
            good = bool(lines) and bw <= target_w and bh <= target_h
            if forbid_split and split:
                good = False
            if good:
                best = (mid, lines, bw, bh)
                lo = mid + 1
            else:
                hi = mid - 1
        return best

    target_w = max(1.0, area_w * fill)
    target_h = max(1.0, area_h * fill)

    best = search(target_w, target_h, True)
    if best is None:
        best = search(max(1.0, float(area_w)), max(1.0, float(area_h)), True)
    if best is None and _long_token(text):
        # One long unbreakable token - a stretched scream like "HAAAAAAAA".
        # There is no wrapping to fall back on, so shrinking is the ONLY way
        # to keep it whole, and it shrinks to nothing: a 29-letter howl came
        # out at 13px, a hairline scratch across the page. Splitting a long
        # single word across lines is normal comic lettering; do that first
        # and keep the size.
        best = search(target_w, target_h, False)
    # Below the floor, but only a little: half the floor let "A BLACKOUT...?"
    # come out at 10 px against a 20 px minimum - unreadable. Smaller whole
    # words down to 3/4 of the floor; past that a syllable break
    # (BLACK- / OUT) reads better than shrinking further.
    near_floor = max(8, int(min_size * 0.75))
    if best is None:
        best = search(max(1.0, float(area_w)), max(1.0, float(area_h)), True,
                      floor=near_floor)
    if best is None and not hyphenate:
        best = search(max(1.0, float(area_w)), max(1.0, float(area_h)), True,
                      floor=near_floor, hyph=True)
    if best is None:
        best = search(max(1.0, float(area_w)), max(1.0, float(area_h)), True,
                      floor=max(8, int(min_size * 0.5)))
    if best is None:
        best = search(max(1.0, float(area_w)), max(1.0, float(area_h)), True,
                      floor=max(8, int(min_size * 0.5)), hyph=True)
    if best is None:
        best = search(target_w, target_h, False)
    if best is None:
        font = load_font(min_size)
        gap = max(1, int(min_size * line_gap_ratio))
        lines = _wrap(text, font, target_w, measure)[0] or [text]
        bw, bh = _block_size(lines, font, measure, gap)
        best = (int(min_size), lines, bw, bh)
    return best


def repair_merged_balloons(regions):
    """Trim any balloon that has swallowed a NEIGHBOUR's text.

    Balloons drawn close together - a small aside tucked against a big
    shout - often touch, and inpainting erases the text that kept them
    visually distinct. The flood then runs straight from one into the other
    and reports a single shape covering both. Two things go wrong at once:
    the text is sized for a container twice its real size, and it is centred
    on the merged blob, so it lands on top of its neighbour.

    Throwing the measurement away removes the collision but costs both
    regions their container: one then sets tiny inside a big bubble, the
    other grows on open-art rules and spills past the outline. An earlier
    attempt cut the balloon at the NEIGHBOUR, which was worse still - the
    box kept reaching all the way to them, so the centre drifted next door.

    So we SPLIT the blob between the claimants, on the perpendicular
    bisector: each side keeps the half nearer its own text. The cut is made
    on every axis where the two are actually separated, and is never
    allowed to slice into our own text box. That is a fair division of a
    shape that genuinely belongs to two bubbles.

    Returns (split, dropped).
    """
    split = dropped = 0
    for i, r in enumerate(regions):
        if not r.balloon_box:
            continue
        cx = (r.box[0] + r.box[2]) / 2.0
        cy = (r.box[1] + r.box[3]) / 2.0
        for j, o in enumerate(regions):
            if i == j or not r.balloon_box:
                continue
            bx1, by1, bx2, by2 = r.balloon_box
            ox = (o.box[0] + o.box[2]) / 2.0
            oy = (o.box[1] + o.box[3]) / 2.0
            # the neighbour's centre inside - or a good part of its text
            # (a narrow speech split off beside us, book 2 p9: its centre
            # sat just outside and our text ran onto the outline)
            iw = min(bx2, o.box[2]) - max(bx1, o.box[0])
            ih = min(by2, o.box[3]) - max(by1, o.box[1])
            oa = float(max(1, (o.box[2] - o.box[0]) * (o.box[3] - o.box[1])))
            if not (bx1 <= ox <= bx2 and by1 <= oy <= by2) and not (
                    iw > 0 and ih > 0 and iw * ih >= 0.3 * oa):
                continue

            before = float(max(1, bx2 - bx1) * max(1, by2 - by1))
            nx1, ny1, nx2, ny2 = float(bx1), float(by1), float(bx2), float(by2)
            # ONE cut, on the axis where the two texts are furthest apart.
            # Cutting both axes takes a corner off and shrinks the balloon
            # far more than the overlap justifies - the bubble ends up
            # narrower than it really is and the text sets too small.
            if abs(ox - cx) >= abs(oy - cy):
                if ox > cx:
                    nx2 = min(nx2, max((cx + ox) / 2.0, float(r.box[2])))
                else:
                    nx1 = max(nx1, min((cx + ox) / 2.0, float(r.box[0])))
            else:
                if oy > cy:
                    ny2 = min(ny2, max((cy + oy) / 2.0, float(r.box[3])))
                else:
                    ny1 = max(ny1, min((cy + oy) / 2.0, float(r.box[1])))

            w, h = nx2 - nx1, ny2 - ny1
            still_inside = (nx1 < ox < nx2 and ny1 < oy < ny2) and (bx1 <= ox <= bx2 and by1 <= oy <= by2)
            if w <= 1 or h <= 1 or (w * h) >= before or still_inside:
                r.balloon_box = None       # no honest cut exists
                r.balloon_area = None
                dropped += 1
                continue
            if r.balloon_area:
                r.balloon_area = max(1, int(r.balloon_area * (w * h) / before))
            r.balloon_box = (int(nx1), int(ny1), int(nx2), int(ny2))
            split += 1
    return split, dropped


# --------------------------------------------------------------------------- #
#  Hearts: keep the artist's decorations, translate only the words             #
# --------------------------------------------------------------------------- #
def _skeleton_ends(comp):
    """(end points, branch points) of a stroke's centre line."""
    import cv2
    from thinning import centre_line
    sk = centre_line(np.pad(comp.astype(bool), 1)).astype(np.uint8)
    nb = cv2.filter2D(sk, -1, np.ones((3, 3), np.float32),
                      borderType=cv2.BORDER_CONSTANT) - 1
    return int(((nb == 1) & (sk == 1)).sum()), int(((nb >= 3) & (sk == 1)).sum())


def find_hearts(orig, box, pad=0.1, letters=True, black=True):
    """The little hand-drawn hearts inside a line of text, as boolean masks.

    Moans are lettered with hearts after them ("はぁッ" + two pink ticks).
    OCR does not read them, so the translation has none, but the detector
    counts them as part of the line and the eraser wipes them out. Asked
    for: "leave the hearts as they are, only translate the text".

    A heart here is ONE coloured stroke (a skeleton with 2 ends, no
    branch, no hole), a filled V (fill 0.38-0.66 of its box, roughly as
    wide as tall), in the later part of the line, and not a speck. Checked
    on the 18 pages of 2026-09-28: every one found is a heart; kana such
    as ッ, し, く, ん, the dot inside 母 and the ○○ name marks are rejected.
    letters=False: a page whose letters are erased, so where a heart stands
    in the line does not matter.
    Returns [(x1, y1, x2, y2, mask)] in page coordinates.
    """
    try:
        import cv2
    except Exception:
        return []
    a = np.asarray(orig)
    H, W = a.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    m = int(pad * min(bw, bh))
    X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
    if X2 - X1 < 4 or Y2 - Y1 < 4:
        return []
    sub = np.ascontiguousarray(a[Y1:Y2, X1:X2, :3].astype(np.uint8))
    hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
    colour = (hsv[..., 1] > 90) & (hsv[..., 2] > 80)
    ink = (colour | (gray < 110)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    out = []
    vertical = bh >= bw
    glyphs = []          # every other ink shape of the line (letters)
    dark = []            # black hearts
    black = black and _flag("MT_TS_BLACK_HEARTS", "1")
    from mt_hearts import is_kept, of_a_letter
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < 25 or x == 0 or y == 0 or x + w >= sub.shape[1] or y + h >= sub.shape[0]:
            continue
        comp = lab[y:y + h, x:x + w] == i
        if not colour[y:y + h, x:x + w][comp].mean() > 0.5:
            if black and is_kept(comp) and not of_a_letter(i, st):
                dark.append((x, y, w, h, comp))        # it may stand between the words too
            else:
                glyphs.append((x, y, x + w, y + h))    # black glyphs are text
            continue
        fill = area / float(w * h)
        ar = w / float(h)
        rel = max(w, h) / float(min(bw, bh))
        pos = (((Y1 + y + h / 2.0) - y1) / bh) if vertical else (((X1 + x + w / 2.0) - x1) / bw)
        if not letters:
            pos = 1.0
        # not a speck: the dot inside 母 or one stroke of ッ is small
        if max(w, h) < 14 or (letters and rel < 0.1):
            glyphs.append((x, y, x + w, y + h))
            continue
        cnts, hier = cv2.findContours(comp.astype(np.uint8), cv2.RETR_CCOMP,
                                      cv2.CHAIN_APPROX_SIMPLE)
        if hier is not None and any(hier[0][k][3] >= 0 and cv2.contourArea(cnts[k]) > 4
                                    for k in range(len(cnts))):
            glyphs.append((x, y, x + w, y + h))
            continue                                   # a ring: ○ is text
        heart = False
        if 0.38 <= fill <= 0.66 and 0.7 <= ar <= 1.7 and pos >= 0.25:
            heart = _skeleton_ends(comp) == (2, 0)     # a tick-heart (one V stroke)
        if not heart and 0.55 <= fill <= 0.85 and 0.8 <= ar <= 1.5 and pos >= 0.25:
            hull = cv2.convexHull(np.vstack(cnts))
            sol = area / max(1.0, float(cv2.contourArea(hull)))
            top = comp[: max(1, h // 4)]
            # a filled heart: solid, with the notch between its two lobes
            mid = top[:, w // 3: w - w // 3]
            heart = 0.85 <= sol <= 0.97 and mid.mean() < top.mean() - 0.08
        if not heart:
            glyphs.append((x, y, x + w, y + h))
            continue
        out.append((x, y, w, h, comp))
    # Hearts come AFTER the words: nothing but hearts may follow one along
    # the line. A kana shaped like a tick (っ, ら - 2026-09-29 pages) has
    # more letters after it and is text.
    res = []
    # A stroke half the size of a real heart next to it is a letter: the two
    # little strokes of a small ッ above the heart (book 2 p4) passed every
    # shape test and were kept, with the English squeezed above them.
    big = max([max(w, h) for x, y, w, h, comp in out] or [0])
    out = [o_ for o_ in out if max(o_[2], o_[3]) >= 0.5 * big]

    def _has_dot_below(x, y, w, h):
        # "?" is a hook with a dot under it; a tick-heart has no dot
        # (book 2 p8: the "?" of どうしたの？ was kept as a heart)
        cx = x + w / 2.0
        for j in range(1, n):
            dx, dy, dw, dh, da = (int(v) for v in st[j])
            if da < 4 or max(dw, dh) > 0.45 * max(w, h):
                continue
            if y + h - 2 <= dy <= y + h + 0.6 * h and abs(dx + dw / 2.0 - cx) <= 0.35 * w:
                return True
        return False

    out = [o_ for o_ in out if not _has_dot_below(*o_[:4])]
    for x, y, w, h, comp in out:
        after = False
        for gx1, gy1, gx2, gy2 in glyphs:
            if vertical:
                if gx2 > x and gx1 < x + w and gy1 >= y + h * 0.6:
                    after = True
            else:
                if gy2 > y and gy1 < y + h and gx1 >= x + w * 0.6:
                    after = True
        if after and letters:
            continue
        mask = np.zeros((H, W), bool)
        mask[Y1 + y:Y1 + y + h, X1 + x:X1 + x + w] = comp
        res.append((X1 + x, Y1 + y, X1 + x + w, Y1 + y + h, mask))
    for x, y, w, h, comp in dark:
        mask = np.zeros((H, W), bool)
        mask[Y1 + y:Y1 + y + h, X1 + x:X1 + x + w] = comp
        res.append((X1 + x, Y1 + y, X1 + x + w, Y1 + y + h, mask))
    return res


def engine_mask(original, inpainted):
    """Where the engine's eraser actually repainted: (bool mask) or None.

    The engine composites its eraser output only inside its mask; every
    other pixel is the original, bit for bit. So "changed at all" IS the
    mask (a few pixels the eraser happened to reproduce exactly are closed
    over).
    """
    try:
        import cv2
        d = _absdiff_max(original, inpainted) > 0
        if not d.any():
            return None
        d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_CLOSE,
                             np.ones((5, 5), np.uint8)) > 0
        return d
    except Exception:
        return None


def _ink_mask(orig8, colors, paper=None, paper_tol=70):
    """Pixels that are INK in the original: dark, strongly coloured, or the
    lettering's own colours (the OCR's fg and bg - for outlined text one of
    them is the letter, the other its outline). A colour close to the paper
    is never ink: the OCR reported pale pink (248,223,241) for pink text on
    page 9 of book 2, and matching it turned the whole bubble into "ink"."""
    import cv2
    hsv = cv2.cvtColor(orig8, cv2.COLOR_RGB2HSV)
    g = cv2.cvtColor(orig8, cv2.COLOR_RGB2GRAY)
    ink = (g < 110) | ((hsv[..., 1] > 110) & (hsv[..., 2] > 60))
    o16 = orig8.astype(np.int16)
    for c in colors:
        if c is None:
            continue
        c = np.array(tuple(c)[:3], np.int16)
        if int(c.min()) > 200:
            continue                      # (near) white: that is paper, not ink
        if paper is not None and np.abs(c - np.asarray(paper, np.int16)).max() <= paper_tol:
            continue
        ink |= np.abs(o16 - c).max(axis=2) <= 50
    return ink


def _outline_incursion(o, ink, near, core, fs0):
    """Dark artwork strokes that reach into a text line from outside it.

    A component of dark ink that runs on for at least a letter's height
    OUTSIDE every text line (`near` = lines plus their margin) is a
    bubble outline, a panel line or hair - not a letter. Its pixels within
    a letter's depth of that outside run are returned (dilated a little
    for anti-aliasing) so the eraser leaves them as drawn. None if there
    are none. Strokes mostly INSIDE the lines (a letter with a short tail
    poking out) are not touched.
    """
    try:
        import cv2
        g = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY)
        dark = (ink & _dark(cv2.cvtColor(o, cv2.COLOR_RGB2HSV), g)).astype(np.uint8)
        if not dark.any() or not core.any():
            return None
        n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
        hit = np.unique(lab[core & (dark > 0)])
        # "outside" = beyond the lines by a stroke or two, not by the wide
        # letter margin of `near` (a third of a 196 px letter is 68 px - a
        # bubble that hugs its text has almost no outline that far out)
        k = int(max(4, 0.1 * fs0))
        grown = cv2.dilate(core.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
        prot = np.zeros(core.shape, bool)
        depth = max(6.0, 0.8 * fs0)
        for j in hit:
            if j == 0:
                continue
            cm = lab == j
            inside = cm & core
            outside = cm & ~grown
            if not outside.any():
                continue
            ys, xs = np.nonzero(outside)
            if max(xs.max() - xs.min(), ys.max() - ys.min()) + 1 < max(12.0, 0.6 * fs0):
                continue                     # a short tail of a letter
            if inside.sum() > 3 * outside.sum():
                continue                     # mostly letter
            dist = cv2.distanceTransform((~outside).astype(np.uint8), cv2.DIST_L2, 3)
            prot |= cm & (dist <= depth)
        if not prot.any():
            return None
        return cv2.dilate(prot.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    except Exception:
        return None


def _dark(hsv, g):
    """Black/grey ink - NOT saturated colour. Grey level alone calls pure
    pink (243,5,126) dark: its grey value is 90."""
    return (hsv[..., 2] < 100) | ((g < 110) & (hsv[..., 1] < 80))


def _letter_like(o, cols):
    """Pixels that could be lettering: black/grey, or near a lettering
    colour. All True when no colour is known."""
    try:
        import cv2
        real = [c for c in cols if c is not None and min(tuple(c)[:3]) <= 200]
        if not real:
            return np.ones(o.shape[:2], bool)
        hsv = cv2.cvtColor(o, cv2.COLOR_RGB2HSV)
        g = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY)
        ok = _dark(hsv, g)
        o16 = o.astype(np.int16)
        for c in real:
            ok |= np.abs(o16 - np.array(tuple(c)[:3], np.int16)).max(axis=2) <= 60
        return ok
    except Exception:
        return np.ones(o.shape[:2], bool)


def _is_colour(c):
    c = tuple(int(v) for v in tuple(c)[:3])
    return max(c) >= 100 and max(c) - min(c) >= 60


def _far_dark(o, colors, fs0):
    """Dark pixels well away from any ink of the lettering's colour(s)."""
    try:
        import cv2
        hsv = cv2.cvtColor(o, cv2.COLOR_RGB2HSV)
        g = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY)
        o16 = o.astype(np.int16)
        col = np.zeros(g.shape, bool)
        for c in colors:
            col |= np.abs(o16 - np.array(tuple(c)[:3], np.int16)).max(axis=2) <= 60
        col &= (hsv[..., 1] > 80) & (g >= 60)
        if col.sum() < 20:
            return None
        r = int(max(4, min(12, 0.06 * fs0)))
        near_col = cv2.dilate(col.astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        far = _dark(hsv, g) & ~near_col
        if not far.any():
            return None
        return cv2.dilate(far.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    except Exception:
        return None


def _only_letters(page, original, letters, blocks, erased=None):
    """Bring back what erase_letters_only removed although the text finder does
    not see a letter there: a face, screentone, spikes or the bubble's edge
    inside a line's box went white (2026-12-22, 20 real pages). A line the
    finder's map does not show is left to the old rules: no text is skipped."""
    import cv2
    H, W = page.shape[:2]
    if letters is None or letters.shape != (H, W):
        return page
    orig = np.asarray(original)[..., :3]
    sizes = [fs for _l, _c, fs in blocks] or [30]
    r = int(max(3, min(8, 0.12 * float(np.median(sizes)))))
    near = cv2.dilate(letters.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    for lines, _c, _f in blocks:
        for x1, y1, x2, y2 in lines:
            s = np.s_[max(0, y1 - r):max(0, y2 + r), max(0, x1 - r):max(0, x2 + r)]
            if letters[s].size and letters[s].mean() < 0.04:
                near[s] = True
    # Big letters have a thick edge of their own: 8 px round a title of 150 px brought the rim
    # of every erased letter back as a thin line (2026-12-24).
    rims = np.zeros((H, W), bool)
    for lines, _c, fs in blocks:
        wide = int(min(24, 0.12 * fs))
        if wide <= 8:
            continue
        for x1, y1, x2, y2 in lines:
            s = np.s_[max(0, y1 - wide):max(0, y2 + wide), max(0, x1 - wide):max(0, x2 + wide)]
            if letters[s].size:
                rims[s] |= cv2.dilate(letters[s].astype(np.uint8), cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * wide + 1, 2 * wide + 1))) > 0
    near |= rims
    out = np.array(page, copy=True)
    out[~near] = orig[~near]
    if erased is not None and np.shape(erased)[:2] == (H, W):
        # what the eraser left as drawn and is no letter stays: the frame of a small
        # label came back in pieces (page 136, 2026-12-23)
        same = np.abs(np.asarray(erased)[..., :3].astype(np.int16) - orig).max(axis=2) <= 60
        same &= cv2.dilate(letters.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
        same &= ~rims
        same &= orig.max(axis=2) < 110           # a line; not the pale edge of the letters
        out[same] = orig[same]
    return out


def erase_letters_only(img_inpainted, original, blocks, keep_boxes=()):
    """Undo the engine's eraser everywhere except the LETTERS themselves.

    The engine erases a fat rectangle around every text block (grown by
    "Text cleanup strength") and lets the eraser model repaint all of it.
    Whatever that rectangle touches - a bubble outline, the skin behind it,
    a neighbouring sound effect - comes back smudged. Only the letters
    needed removing.

    Letters are recognised by what they ARE, not by where the detector's
    boxes say they are (boxes miss a trailing ッ or "?"; the 2026-09-29
    run showed fragments coming back that way): every stroke of ink that
    lies ENTIRELY inside the erased area is a letter (or a heart, a dot of
    punctuation) and stays erased, with a margin for its outline. A stroke
    that continues outside the erased area - a bubble outline, a panel
    line, hair - is artwork and comes back exactly as drawn, as does every
    non-ink pixel (paper, skin, tone). Where the letters sat on flat paper
    they are filled from that paper, not by the eraser's grey guess.

    `blocks`: [(line_boxes, colors, font_size)]. `keep_boxes`: regions to
    leave exactly as drawn (not translated). Returns (page, px restored).
    """
    try:
        import cv2
        page = np.array(img_inpainted, copy=True)
        orig = np.ascontiguousarray(np.asarray(original)[..., :3].astype(np.uint8))
        if orig.shape[:2] != page.shape[:2] or page.ndim != 3:
            return img_inpainted, 0
        M = engine_mask(orig, page)
        if M is None:
            return img_inpainted, 0
        H, W = M.shape
        restored = 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(M.astype(np.uint8), 8)
        for i in range(1, n):
            x, y, w, h, a = (int(v) for v in st[i])
            x1, y1 = max(0, x - 2), max(0, y - 2)
            x2, y2 = min(W, x + w + 2), min(H, y + h + 2)
            m = lab[y1:y2, x1:x2] == i
            o = orig[y1:y2, x1:x2]
            # which blocks' letters live in this erased patch
            cols, sizes = [], []
            for lines, colors, fs in blocks:
                for lx1, ly1, lx2, ly2 in lines:
                    if lx2 > x1 and lx1 < x2 and ly2 > y1 and ly1 < y2:
                        cols += list(colors)
                        sizes.append(fs)
                        break
            keep_all = np.zeros_like(m)
            for kx1, ky1, kx2, ky2 in keep_boxes:
                a_, b_ = max(0, int(kx1) - x1), max(0, int(ky1) - y1)
                c_, d_ = min(x2 - x1, int(kx2) - x1), min(y2 - y1, int(ky2) - y1)
                if c_ > a_ and d_ > b_:
                    keep_all[b_:d_, a_:c_] = True
            # ...but never a translated block's own letters
            for lines, _c, _f in blocks:
                for lx1, ly1, lx2, ly2 in lines:
                    mm = int(0.35 * max(4, min(lx2 - lx1, ly2 - ly1)))
                    a_, b_ = max(0, lx1 - mm - x1), max(0, ly1 - mm - y1)
                    c_, d_ = min(x2 - x1, lx2 + mm - x1), min(y2 - y1, ly2 + mm - y1)
                    if c_ > a_ and d_ > b_:
                        keep_all[b_:d_, a_:c_] = False
            _pp = o[m]
            _paper = np.median(_pp, axis=0) if len(_pp) else None
            ink = _ink_mask(o, cols, _paper)
            # LIGHT LETTERING on a darker balloon (white text in a grey,
            # see-through thought bubble). "Ink" above is dark or coloured,
            # and near-white counts as paper - so the white letters were
            # never letters: the original Japanese was copied back over the
            # engine's clean erase, or the letters were sampled AS the paper
            # and the bubble was filled with a white slab (2026-10-25, pages
            # 7 and 15). On a dark/mid background, clearly lighter strokes
            # are the ink.
            # The grey paper itself is "dark" by the rule above (87% of such a
            # bubble counted as ink), which glued every letter to the balloon
            # in one shape - so here the paper's own colour is NOT ink.
            letter_ok = _letter_like(o, cols)
            if _paper is not None and float(np.mean(_paper)) < 160:
                g_ = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY).astype(np.float32)
                light = g_ >= max(190.0, float(np.mean(_paper)) + 70.0)
                if (light & m).sum() >= 0.02 * m.sum():
                    paper_like = np.abs(o.astype(np.int16)
                                        - np.asarray(_paper, np.int16)).max(axis=2) <= 40
                    ink = (ink & ~paper_like) | light
                    letter_ok = (letter_ok & ~paper_like) | light
            # a letter touches a text line (a short end of a bubble outline
            # can lie wholly inside the erased area too - page 11 of book 1,
            # where two lobes meet - but away from every line)
            fs0 = float(np.median(sizes)) if sizes else 30.0
            near = np.zeros_like(m)
            for lines, _c, _f in blocks:
                for lx1, ly1, lx2, ly2 in lines:
                    g_ = int(max(4, 0.35 * fs0))
                    a_, b_ = max(0, lx1 - g_ - x1), max(0, ly1 - g_ - y1)
                    c_, d_ = min(x2 - x1, lx2 + g_ - x1), min(y2 - y1, ly2 + g_ - y1)
                    if c_ > a_ and d_ > b_:
                        near[b_:d_, a_:c_] = True
            k, klab, kst, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
            letters = np.zeros_like(m)
            for j in range(1, k):
                cm = klab == j
                if not (cm & ~m).any() and (cm & near).any():   # inside, at a line
                    letters |= cm
            # Letters glued to a panel line or outline (a watermark in the
            # corner, 2026-09-29 book 2 p11) are part of an "art" shape.
            # Whatever lies inside the text LINES themselves stays erased.
            core = np.zeros_like(m)
            for lines, _c, _f in blocks:
                for lx1, ly1, lx2, ly2 in lines:
                    a_, b_ = max(0, lx1 - 2 - x1), max(0, ly1 - 2 - y1)
                    c_, d_ = min(x2 - x1, lx2 + 2 - x1), min(y2 - y1, ly2 + 2 - y1)
                    if c_ > a_ and d_ > b_:
                        core[b_:d_, a_:c_] = True
            # ...but only ink of the LETTERING's colour (or black): a
            # line box's corner reaching past the bubble over hair or skin
            # (book 2 p3, "GEEZ") is art, not a letter.
            letters |= ink & core & m & letter_ok
            # the letters' soft glow / anti-aliasing: every non-paper pixel
            # joined to a letter, as long as that shape stays inside the
            # erased area (a bubble outline runs out of it and is kept)
            if _paper is not None and letters.any():
                # (shapes are measured on the whole window, NOT clipped to the
                # erased area - clipped, nothing could ever "run out of it")
                nonpaper = np.abs(o.astype(np.int16) - np.asarray(_paper, np.int16)).max(axis=2) > 12
                q, qlab, qst, _ = cv2.connectedComponentsWithStats(nonpaper.astype(np.uint8), 8)
                hit = np.unique(qlab[letters & nonpaper])
                for j in hit:
                    if j == 0:
                        continue
                    cm = qlab == j
                    if (not (cm & ~m).any() and (cm & near).any()) \
                            or (cm & core).sum() >= 0.5 * cm.sum():
                        letters |= cm & m
            letters &= ~keep_all
            # OUTLINES THAT ENTER A TEXT LINE. The detector's line boxes are
            # rectangles; where a bubble narrows (a heart's point, a tail,
            # a burst's spike) the outline crosses into them, and "inside a
            # line = erased" cut the outline open (book 2, 2026-09-29: pages
            # 6, 7, 10). An open bubble then floods into the art, the shape
            # check is lost, and the English spills over the line. A dark
            # stroke that runs on well OUTSIDE every line is artwork: the
            # part of it within a letter's depth of that outside run comes
            # back as drawn.
            protect = _outline_incursion(o, ink, near, core, fs0)
            # Lettering in COLOUR (pink, say): black ink in its lines is not
            # the letters - it is the bubble's outline or the art. Book 2 p7:
            # one detector "line" covered a whole spiky moan bubble and the
            # eraser took its outline with the pink letters. Black strokes
            # right against the coloured letters (their own outline) still go.
            real = [c for c in cols if c is not None and min(tuple(c)[:3]) <= 200]
            if real and all(_is_colour(c) for c in real):
                far = _far_dark(o, real, fs0)
                if far is not None:
                    protect = far if protect is None else (protect | far)
            if protect is not None:
                letters &= ~protect
            fs = float(np.median(sizes)) if sizes else 30.0
            r = int(max(3, min(14, 0.12 * fs)))
            halo = cv2.dilate(letters.astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
            letters_d = cv2.dilate(letters.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            letter_zone = halo.copy()
            halo |= core & m & ~keep_all          # the text lines: always erased
            if protect is not None:
                halo &= ~protect
            halo &= m
            back = m & ~halo
            sub = page[y1:y2, x1:x2]
            sub[back] = o[back]
            restored += int(back.sum())
            if halo.any():
                # Letters on plain paper: the paper colour, exactly - not the
                # eraser's grey blotch. Judged per erased patch: most of the
                # ring around the letters is one light colour (a heart or an
                # outline in the ring is fine). Anything in the halo that was
                # neither letter nor paper in the original comes back as drawn.
                ring = cv2.dilate(halo.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                ring &= ~halo
                # judged on what is NOT ink: an outline kept by `protect`
                # runs right along the letters and is not "the background"
                ring &= ~ink
                if protect is not None:
                    ring &= ~protect
                # When the text line covers the whole bubble (one detector
                # line for a moan bubble, book 2 p7) the ring lies OUTSIDE
                # the bubble; the paper between the letters is the sample.
                inner = halo & ~ink & ~letters_d
                if protect is not None:
                    inner &= ~protect
                samples = [ring, inner]
                for smp in samples:
                    if smp.sum() < 20:
                        continue
                    rp = o[smp].astype(np.int16)
                    med = np.median(rp, axis=0)
                    if (np.abs(rp - med).max(axis=1) <= 18).mean() >= 0.7 and med.min() >= 180:
                        paper_px = np.abs(o.astype(np.int16) - med).max(axis=2) <= 18
                        fill = halo & (letters_d | paper_px)
                        sub[fill] = med.round().astype(sub.dtype)
                        other = halo & ~fill
                        sub[other] = o[other]
                        break
                else:
                    # letters on art (no plain paper to fill from): the
                    # eraser's guess stays over the letters, but anything in
                    # the line boxes that is neither letter-coloured nor
                    # next to a letter is art and comes back as drawn
                    art = halo & ~letter_zone & ~letter_ok
                    sub[art] = o[art]
        return page, restored
    except Exception:
        return img_inpainted, 0


def _line_colour(orig8, box):
    """Median colour of the ink (dark or strongly coloured) in `box`."""
    import cv2
    x1, y1, x2, y2 = (int(v) for v in box)
    sub = np.ascontiguousarray(orig8[max(0, y1):y2, max(0, x1):x2, :3])
    if sub.size == 0:
        return None
    hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
    g = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
    ink = (g < 110) | ((hsv[..., 1] > 110) & (hsv[..., 2] > 60))
    if ink.sum() < 20:
        return None
    return np.median(sub[ink].astype(np.float32), axis=0)


_KANA_ONLY = re.compile(r"^[\u3040-\u30ff\uff66-\uff9f\s、。，．.！!？?〜~ー・♥♡]+$")


def _tb_lines(tb):
    out = []
    try:
        for p in tb.lines:
            p = np.asarray(p).reshape(-1, 2)
            out.append((int(p[:, 0].min()), int(p[:, 1].min()),
                        int(p[:, 0].max()), int(p[:, 1].max())))
    except Exception:
        pass
    return out


def _closed_bubble(o8, box, fs):
    """The inside of the closed, outlined bubble around `box` on the
    ORIGINAL page: (mask, x0, y0), or None when the text is not in one
    (open art, an outlined sound effect, a bubble cut by the page edge).
    The letters are part of the inside; a thin margin off the outline is not."""
    try:
        import cv2
        H, W = o8.shape[:2]
        ux1, uy1, ux2, uy2 = (int(v) for v in box)
        # the bubble's paper: near-white areas touching the text that stay
        # closed inside a generous window around it
        g = _to_gray(o8)
        mg = int(max(1.5 * max(ux2 - ux1, uy2 - uy1), 5 * fs)) + 20
        ox, oy = max(0, ux1 - mg), max(0, uy1 - mg)
        ex, ey = min(W, ux2 + mg), min(H, uy2 + mg)
        paper = (g[oy:ey, ox:ex] >= 215).astype(np.uint8)
        h, w = paper.shape
        n0, lab0 = cv2.connectedComponents(paper, connectivity=4)
        sub0 = lab0[uy1 - oy:uy2 - oy, ux1 - ox:ux2 - ox]
        m = np.zeros((h, w), bool)
        edge_cut = False
        box_px = float(max(1, (ux2 - ux1) * (uy2 - uy1)))
        for i in np.unique(sub0[sub0 > 0]):
            c = lab0 == i
            if c.sum() < 0.2 * box_px:
                continue                          # a counter inside a letter
            if (sub0 == i).sum() < 0.1 * box_px:
                continue                          # only a corner of the box: paper outside
            if (c[0, :].any() and oy > 0 or c[-1, :].any() and ey < H
                    or c[:, 0].any() and ox > 0 or c[:, -1].any() and ex < W):
                return None                       # leaks out of the window: open art
            if c[0, :].any() or c[-1, :].any() or c[:, 0].any() or c[:, -1].any():
                edge_cut = True                   # a bubble cut by the page edge (book 2 p10)
            m |= c
        room = (ux2 - ux1 + 2 * fs) * (uy2 - uy1 + 2 * fs)
        if not m.any() or m.sum() > (2.5 if edge_cut else 4.0) * room:
            return None                           # far bigger than any bubble of this text
                                                  # (page-edge paper: the page margin itself)
        # the bubble's inside: its paper plus every hole in it (the letters)
        ff = np.zeros((h + 2, w + 2), np.uint8)
        ff[1:-1, 1:-1] = m.astype(np.uint8)
        cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
        inside = ff[1:-1, 1:-1] != 2
        # a bubble is ringed by its drawn outline; the white edge of an
        # outlined sound effect on skin is ringed by skin (book 2 p12)
        ring = (cv2.dilate(inside.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~inside
        if ring.any() and (g[oy:oy + h, ox:ox + w][ring] < 110).mean() < 0.5:
            return None
        # a hair of margin off the outline itself
        inside = cv2.erode(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return inside, ox, oy
    except Exception:
        return None


def shape_groups(original, tb):
    """The separate speeches in one detected block, as groups of columns.

    A bubble often holds two or three speeches, each lettered as its own
    group of columns with a clear gap between (book 2 p10: 喜んでくれて良か
    った… on the right, もしかしたら… on the left). The detector may return
    them as one block - even as ONE box. The groups are read from the
    detector's lines, or from the Japanese ink itself when it gave one box.
    Only inside a closed, outlined bubble; only vertical text.
    Returns [[column box, ...], ...] in Japanese reading order (right to
    left, each group's columns right to left), or None for one speech.
    """
    lines = _tb_lines(tb)
    if not lines:
        return None
    o8 = np.ascontiguousarray(np.asarray(original)[..., :3].astype(np.uint8))
    ux1 = min(b[0] for b in lines); uy1 = min(b[1] for b in lines)
    ux2 = max(b[2] for b in lines); uy2 = max(b[3] for b in lines)
    col = _line_colour(o8, (ux1, uy1, ux2, uy2))
    if col is None:
        return None
    if len(lines) == 1:
        cols = ink_columns(o8, lines[0], col)
    else:
        tall = [b for b in lines if (b[3] - b[1]) >= 1.2 * (b[2] - b[0])]
        cols = lines if len(tall) == len(lines) else []
    if len(cols) < 2:
        return None
    cols = sorted(cols, key=lambda b: b[0])
    unit = float(np.median([b[2] - b[0] for b in cols])) or 1.0
    # a speech break is a gap clearly wider than THIS bubble's normal column
    # spacing: at least twice its tightest gap (thin lettering has wide
    # spacing everywhere - book 1 p9 was cut into "WHA..." / "SHIT~" / ...)
    gaps = [cur[0] - prev[2] for prev, cur in zip(cols, cols[1:])]
    need = max(0.75 * unit, 2.0 * max(2, min(gaps)))
    groups = [[cols[0]]]
    for prev, cur in zip(cols, cols[1:]):
        if cur[0] - prev[2] >= need:
            groups.append([cur])
        else:
            groups[-1].append(cur)
    if len(groups) < 2:
        return None
    if _closed_bubble(o8, (ux1, uy1, ux2, uy2), unit) is None:
        return None                               # sound effect / open art: as before
    return [sorted(g, key=lambda b: -b[0]) for g in reversed(groups)]


_SPEECH_END = re.compile(r"[。．.！!？?…‥」』〜～~♪♥♡ッっー・]+$")


_LETTER = re.compile(r"[ぁ-ゖァ-ヺ一-龯々A-Za-z0-9０-９]")


async def split_shapes(original, regions, ocr, quad_cls, block_cls):
    """Split blocks into their separate speeches BEFORE translation.

    Each group of columns (shape_groups) is read again on its own (`ocr`,
    the engine's reader, awaited with a list of `quad_cls` column quads)
    and becomes its own block, so it is translated on its own and lettered
    in its own part of the bubble - the English of two speeches can never
    be bundled into one clump. Anything unexpected keeps the original
    block. Returns the new list of regions.
    """
    # The REAL bubbles first (mt_bubbles): the engine grouped these lines by
    # spacing alone, so one block can hold two speakers' bubbles (p15) or
    # both lobes of one thought bubble (p09). Split by the bubble or lobe
    # each line sits in; the guess from pixels (shape_groups) is the
    # fallback when no models are installed.
    det = None
    if _flag("MT_TS_BUBBLES", "1"):
        try:
            import mt_bubbles
            det = mt_bubbles.detect(original)
        except Exception:
            det = None
    out = []
    for tb in regions or []:
        groups, by_bubble, _from_ink, _ln = None, False, False, []
        if det is not None:
            try:
                _ln = _tb_lines(tb)
                if len(_ln) == 1 and mt_bubbles.units_under(_ln[0], det) >= 2:
                    # the detector handed the whole thing over as ONE line
                    # (p09: four columns over both lobes): read the columns
                    # from the ink, then place each one
                    _fc = getattr(tb, "_mt_fg", None)
                    if _fc is None:
                        try:
                            _fc = tuple(int(v) for v in np.asarray(tb.get_font_colors()[0]).reshape(-1)[:3])
                        except Exception:
                            _fc = None
                    _cols = ink_columns(original, _ln[0], _fc)
                    if _cols and len(_cols) >= 2:
                        _ln = [tuple(int(v) for v in _tight_column(original, c, _fc))
                               for c in _cols]
                        _from_ink = True
                groups = mt_bubbles.split_lines(_ln, det)
                if groups and _from_ink:
                    # a column read from the ink still spans the whole old
                    # line's height; the lobe it belongs to ends where its
                    # outline does (p15: the left lobe's column reached over
                    # the next bubble's top and the eraser wiped it)
                    groups = [[list(mt_bubbles.clip_to_unit(b, det)) for b in g]
                              for g in groups]
                by_bubble = bool(groups)
                if _flag("MT_TS_DEBUG_SPLIT", "0"):
                    _say("[mt_typeset] split check %r: %d line(s) %s -> units %s"
                         % ((getattr(tb, "text", "") or "")[:20], len(_ln), _ln,
                            [mt_bubbles.unit_of(b, det, need=0.4) for b in _ln]))
            except Exception:
                groups = None
        if not groups:
            try:
                groups = shape_groups(original, tb)
            except Exception:
                groups = None
        if not groups:
            out.append(tb)
            continue
        try:
            # (the engine keeps colours as numpy arrays: never test them
            # with "or" - that raises, and every split was silently skipped)
            try:
                _f, _b = tb.get_font_colors()
            except Exception:
                _f, _b = (0, 0, 0), (255, 255, 255)
            fg = tuple(int(v) for v in np.asarray(_f).reshape(-1)[:3])
            bg = tuple(int(v) for v in np.asarray(_b).reshape(-1)[:3])
            # Each group is read ON ITS OWN. With use_mocr_merge the reader
            # glues neighbouring pieces back together before reading, so one
            # call holding every group came back with fewer results than it
            # was given - and every split was dropped: not one succeeded in
            # nine runs up to 2026-10-28.
            reads, _todo = [], list(groups)
            while _todo:
                g = _todo.pop(0)
                qs_in = [quad_cls(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                                           dtype=np.int32), "", 0.0, *fg, *bg)
                         for x1, y1, x2, y2 in g]
                ret = await ocr(qs_in)
                rr = [q for q in (ret or []) if (getattr(q, "text", "") or "").strip()]
                if not rr:                        # the reader filled them in place
                    rr = [q for q in qs_in if (q.text or "").strip()]
                reads.append(rr)
                if (by_bubble and not re.search("[ぁ-ゖァ-ヺ一-龯A-Za-z]", "".join(q.text for q in rr))
                        and all(mt_bubbles.unit_of(b, det, need=0.6) is None for b in g)):
                    # dots or lines of the drawing beside the bubble: no speech of their own
                    groups = mt_bubbles.split_lines(_ln, det, beside=False) or []
                    if _from_ink:
                        groups = [[list(mt_bubbles.clip_to_unit(b, det)) for b in g_] for g_ in groups]
                    reads, _todo = [], list(groups)
            if not groups:
                out.append(tb)
                continue
            # A group is a separate speech only if the one before it ENDED
            # (。！？… - book 1 p6: さっきまで / あれだけしてたから is ONE
            # sentence the artist broke into two column groups). Groups that
            # continue a sentence are joined back to it.
            texts = ["".join(q.text for q in rr) for rr in reads]
            keep_g, keep_t, keep_r = [list(groups[0])], [texts[0]], [list(reads[0])]
            for g, t, rr in zip(groups[1:], texts[1:], reads[1:]):
                # a sentence running on into the next lobe or bubble still
                # goes there: each part is lettered where it was written
                if by_bubble or _SPEECH_END.search(keep_t[-1].strip()):
                    keep_g.append(list(g)); keep_t.append(t); keep_r.append(list(rr))
                else:
                    keep_g[-1].extend(g); keep_t[-1] += t; keep_r[-1].extend(rr)
            if len(keep_g) < 2:
                out.append(tb)
                continue
            new = []
            for gi, (g, qs) in enumerate(zip(keep_g, keep_r)):
                if not qs:
                    if by_bubble:
                        _say("[mt_typeset] bubble split dropped: part %d read as empty" % gi)
                    new = None
                    break
                nb = block_cls([q.pts for q in qs], [q.text for q in qs],
                               font_size=getattr(tb, "font_size", -1),
                               angle=getattr(tb, "angle", 0),
                               prob=float(getattr(tb, "prob", 1.0)),
                               fg_color=getattr(tb, "fg_colors", (0, 0, 0)),
                               bg_color=getattr(tb, "bg_colors", (0, 0, 0)))
                area = [max(1.0, float((q.pts[:, 0].max() - q.pts[:, 0].min())
                                       * (q.pts[:, 1].max() - q.pts[:, 1].min()))) for q in qs]
                nb._mt_prob = float(np.exp(sum(np.log(max(float(q.prob), 1e-6)) * a
                                               for q, a in zip(qs, area)) / sum(area)))
                nb.text_raw = nb.text
                nb._mt_nomerge = True
                nb._mt_group = id(tb)             # one size family per bubble
                nb._mt_shape = (min(b[0] for b in g), min(b[1] for b in g),
                                max(b[2] for b in g), max(b[3] for b in g))
                if _flag("MT_TS_DEBUG_SPLIT", "0"):
                    _say("[mt_typeset] split part %d: group %s -> lines %s fg %s"
                         % (gi, g, [tuple(int(v) for v in (np.asarray(q.pts)[:, 0].min(), np.asarray(q.pts)[:, 1].min(),
                                                             np.asarray(q.pts)[:, 0].max(), np.asarray(q.pts)[:, 1].max())) for q in qs],
                            getattr(nb, "fg_colors", None)))
                new.append(nb)
            # letters only: with the dots counted in, a whole line went missing (page 43, 2026-12-24)
            joined = _LETTER.findall("".join(b.text for b in new)) if new else []
            if not new or len(joined) < 0.75 * len(_LETTER.findall(getattr(tb, "text", "") or "")):
                if by_bubble and new:
                    _say("[mt_typeset] bubble split dropped: the re-read lost text (%d of %d)"
                         % (len(joined), len(_LETTER.findall(getattr(tb, "text", "") or ""))))
                out.append(tb)                    # the second reading lost text: keep it whole
                continue
            out.extend(new)
            if by_bubble:
                _say("[mt_typeset] one block over %d bubbles/lobes: each translated on its own"
                     % len(new))
            else:
                _say("[mt_typeset] one bubble, %d separate speeches: each translated on its own"
                     % len(new))
        except Exception as e:
            _say("[mt_typeset] speech split skipped (%s)" % e)
            out.append(tb)
    return out


def _own_bubble(tb, original):
    """(mask, x, y, box) of the bubble holding text block `tb`, or None."""
    try:
        import mt_bubbles
        det = mt_bubbles.detect(np.asarray(original)[..., :3])        # remembered from before
        i = mt_bubbles.bubble_of(tuple(int(v) for v in tb.xyxy), det)
        return det["bubbles"][i] if i is not None else None
    except Exception:
        return None


def sweep_specks(page, original, lines, colour, vertical=True, within=None):
    """What is left of a bubble's text once its letters are erased: furigana and
    brackets printed so pale and thin that they did not count as letters.

    Only small loose marks in the text's own colour, inside the text's boxes or
    right beside them where furigana stands. Whatever goes on outside the
    looked-at piece (outline, art), hearts and other colours stay.
    `within`: the bubble the text stands in, (mask, x, y); outside it nothing is
    touched (the shading round small bubbles got white patches).
    Edits `page`; returns the number of pixels painted over."""
    import cv2
    H, W = page.shape[:2]
    done = 0
    if within is not None:
        m_, mx, my = within[:3]
        within = np.zeros((H, W), bool)
        within[my:my + m_.shape[0], mx:mx + m_.shape[1]] = m_
    col = np.asarray(colour, np.float32)
    for x1, y1, x2, y2 in lines:
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
        if x2 - x1 < 6 or y2 - y1 < 6:
            continue
        # a box can hold several columns: measure a letter, not the box
        was = np.abs(original[y1:y2, x1:x2, :3].astype(np.float32) - col).max(axis=2) <= 70
        size = min(x2 - x1, y2 - y1)
        try:
            from mtengine import ruby
            got = [c[4] for c in ruby.columns(was, vertical)]
            size = min(size, float(np.median(got))) if got else min(size, 60 * max(H, W) / 1400.0)
        except Exception:
            pass
        g = int(size) + 4
        X, Y, X2, Y2 = max(0, x1 - g), max(0, y1 - g), min(W, x2 + g), min(H, y2 + g)
        part = page[Y:Y2, X:X2, :3].astype(np.float32)
        paper = np.median(page[y1:y2, x1:x2, :3].reshape(-1, 3), axis=0).astype(np.float32)
        away = col - paper
        reach = float(np.abs(away).max())
        if reach < 60:
            continue
        off = part - paper
        mark = np.abs(off).max(axis=2) > 28
        if mark.mean() > 0.35:
            continue                                       # not plain paper
        k = int(np.abs(away).argmax())
        share = off[..., k] / away[k]
        ours = (np.abs(off - share[..., None] * away).max(axis=2) <= 45) & (share > 0)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mark.astype(np.uint8), connectivity=8)
        hearts = np.zeros(mark.shape, bool)
        try:
            for *_b, m in find_hearts(original, (X, Y, X2, Y2), pad=2):
                hearts |= m[Y:Y2, X:X2]
        except Exception:
            pass
        right, up = (0.6, 0.35) if vertical else (0.35, 0.6)
        gone = np.zeros(mark.shape, bool)
        for i in range(1, n):
            x, y, w, h, _a = (int(v) for v in st[i])
            if x == 0 or y == 0 or x + w == mark.shape[1] or y + h == mark.shape[0]:
                continue                                   # goes on outside
            cx, cy = X + x + w / 2.0, Y + y + h / 2.0
            inside = x1 <= cx <= x2 and y1 <= cy <= y2
            if not (x1 - 0.1 * size <= cx <= x2 + right * size and y1 - up * size <= cy <= y2 + 0.35 * size):
                continue
            # thin letters measure small, a bracket is as wide as the column
            col_w = min(x2 - x1, y2 - y1, 1.7 * size)
            if max(w, h) > (1.1 * max(size, col_w) if inside else 0.6 * size):
                continue
            here = lab[y:y + h, x:x + w] == i
            # a heart is a solid blob, furigana is thin strokes: hearts stay as drawn
            if float(cv2.distanceTransform(np.pad(here.astype(np.uint8), 1), cv2.DIST_L2, 3).max()) > max(
                    2.3, 0.07 * size, 0.3 * max(w, h)):
                continue
            if hearts[y:y + h, x:x + w][here].any() or ours[y:y + h, x:x + w][here].mean() < 0.7:
                continue
            # Forgotten ink is dark somewhere: 0.38 to 1.3 of the text's own contrast.
            # Paper grain and shading reach 0.26 at most, and got white blocks (2026-12-23).
            if share[y:y + h, x:x + w][here].max() < 0.33:
                continue
            gone[y:y + h, x:x + w] |= here
        if gone.any():
            gone = cv2.dilate(gone.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            if within is not None:
                gone &= within[Y:Y2, X:X2]
            page[Y:Y2, X:X2][gone] = paper
            done += int(gone.sum())
    return done


def uncertain_region(tb, original=None):
    """Should this region be left exactly as drawn (not erased, not lettered)?

    True when the reader itself was unsure what it says: OCR confidence
    below 0.6. On the 2026-09-29 pages every such region was a sound effect
    or a scribble read as words ("パンクンはどうしたんじゃ", 0.56 -> "What's
    wrong with Pan-kun?" printed over the パンパン lettering; "こういう",
    0.35 -> "THIS KIND OF" over a moan). Translating a guess and erasing
    the art to make room for it is worse than leaving the art alone.

    """
    # _mt_prob: the block's real confidence, set by the [mt_prob] engine
    # patch. The engine's own .prob divides by the text area of the WHOLE
    # page, so every block scores ~1.0 and this rule never fired (book 2
    # run 2: こういう read at 0.35, still printed "THIS KIND OF").
    try:
        p = float(getattr(tb, "_mt_prob", getattr(tb, "prob", 1.0)))
    except Exception:
        return False
    # (A bubble test was tried and rejected: sound effects here are drawn
    # with a white outline that floods exactly like a bubble. On book 2 the
    # cost is one short real word, どう at 0.48, left in Japanese.)
    return p < float(os.environ.get("MT_TS_MIN_OCR", "0.6"))


def _in_bubble(o8, box):
    """Is `box` inside a speech bubble on the ORIGINAL page? Its paper (the
    level most of the box shows) must be near white AND closed. Skin or
    tone inside a panel is closed too, but not white."""
    og = _to_gray(o8)
    smp = _sample_box(og, box)
    if smp is None or smp[2] < 225:
        return False
    return measure_balloon(o8, box) is not None or paper_mask(og, box) is not None


def _lift_hearts(page, orig, hs, inside=None):
    """The hearts as small pictures [(RGBA, x, y)], and the page without them;
    None when the page under them cannot be made clean.
    inside: the bubble; its own outline beside a heart is no drawing."""
    import cv2
    out, clean = [], []
    every = np.any([h[4] for h in hs], axis=0).astype(np.uint8)
    for x1, y1, x2, y2, hm in hs:
        X1, Y1 = max(0, x1 - 3), max(0, y1 - 3)
        s_ = np.s_[Y1:y2 + 3, X1:x2 + 3]
        near = cv2.dilate(hm[s_].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        px, was, core = page[s_].astype(int), orig[s_][..., :3].astype(int), hm[s_]
        if (np.abs(px - was).max(2)[core] > 50).mean() < 0.95:     # the eraser left it standing
            wide = np.s_[max(0, y1 - 9):y2 + 9, max(0, x1 - 9):x2 + 9]
            free = cv2.dilate(every[wide], np.ones((7, 7), np.uint8)) == 0
            if inside is not None:
                free &= inside[wide]
            rim = page[wide][free].astype(float)
            paper = np.median(rim, axis=0) if len(rim) else 0
            if len(rim) < 40 or (np.abs(rim - paper).max(1) > 30).mean() > 0.06:
                return None                                # art or tone under it
            clean.append((s_, near, paper))
        out.append((np.dstack([orig[s_][..., :3], near * np.uint8(255)]).astype(np.uint8), X1, Y1))
    for s_, near, paper in clean:
        page[s_][near] = paper
    return sorted(out, key=lambda h: (h[2], h[1]))


def _heart_row(hearts, size, scale=1.0):
    """The hearts side by side, as drawn; made smaller only beside much
    smaller letters, or by `scale` where they would cost the words their
    size. -> (width, height, gap above, [(picture, dx)])"""
    row, x = [], 0
    for px, _x, _y in hearts:
        im = Image.fromarray(px, "RGBA")
        k = min(1.0, 1.6 * size / im.height) * scale
        if k < 1:
            im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
        row.append((im, x))
        x += im.width + max(2, int(size * 0.12))
    return row[-1][1] + row[-1][0].width, max(im.height for im, _ in row), max(2, int(size * 0.25)), row


def _draw_hearts(img, hearts, size, cx, top, scale=1.0):
    """The row of hearts, centred on cx, its top at `top` -> its box."""
    w, h, _gap, row = _heart_row(hearts, size, scale)
    x0 = int(round(cx - w / 2.0))
    for im, dx in row:
        img.paste(im, (x0 + dx, int(round(top + (h - im.height) / 2.0))), im)
    return (x0, top, x0 + w, top + h)


def keep_hearts(img_inpainted, original, regions, movable=None, room=None):
    """Put each region's hearts back exactly as drawn. Returns the new page.

    Also records region.deco_box so the English is set clear of them.
    Where movable(region) says so (text in a bubble), they are lifted off
    into region.hearts instead and drawn under the English, the two centred
    together (user, 2026-12-22). room(region): the inside of its bubble as a
    page-sized mask, so the bubble's own outline beside a heart is no drawing
    (49 of 147 stayed for it and pushed the words aside, 2026-12-24).
    """
    try:
        import cv2
        page = np.array(img_inpainted, copy=True)
        orig = np.asarray(original)
        if orig.shape[:2] != page.shape[:2]:
            return img_inpainted, 0
        kept = 0
        for r in regions:
            hs = find_hearts(orig, r.box)
            if not hs:
                continue
            if movable is not None and movable(r):
                lifted = (_lift_hearts(page, orig, hs)
                          or room is not None and _lift_hearts(page, orig, hs, room(r)))
                if lifted:
                    r.hearts = lifted
                    kept += len(hs)
                    continue
            mask = np.zeros(page.shape[:2], np.uint8)
            for hx1, hy1, hx2, hy2, hm in hs:
                mask |= hm.astype(np.uint8)
            # the anti-aliased rim and the white outline around the stroke
            mask = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
            page[mask] = orig[mask][..., :page.shape[2]] if page.ndim == 3 else orig[mask]
            xs = [h[0] for h in hs] + [h[2] for h in hs]
            ys = [h[1] for h in hs] + [h[3] for h in hs]
            r.deco_box = (min(xs) - 2, min(ys) - 2, max(xs) + 2, max(ys) + 2)
            kept += len(hs)
        return page, kept
    except Exception:
        return img_inpainted, 0


def bubble_hearts(page, regions, bub, original=None):
    """Hearts that stand in a bubble but outside the box of its words.

    keep_hearts looks only along the line of text. 22 hearts of the 18-page
    run of 2026-12-22 stood beside or below it: they stayed on the page and
    pushed the English off the middle. Searched on the erased `page` (changed
    in place) over the whole outline; each goes to the nearest text of its
    bubble. One with art under it stays. Returns how many were lifted.
    original: the page as drawn, where black hearts are looked for: the eraser's
    margin round the letters reaches over them.
    """
    import cv2
    import mt_bubbles
    H, W = page.shape[:2]
    owners = [(j, tuple(r.box)) for j, r in enumerate(regions)
              if not getattr(r, "outside", False) and (r.text or "").strip()]
    lifted = 0
    for members in mt_bubbles.sections(bub, owners).values():
        x0, y0 = (max(0, min(int(m[2][k]) for m in members)) for k in (0, 1))
        x1, y1 = min(W, max(int(m[2][2]) for m in members)), min(H, max(int(m[2][3]) for m in members))
        if x1 - x0 < 20 or y1 - y0 < 20:
            continue
        whole = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for _j, (m, mx, my), _b in members:
            a, b = max(y0, my), min(y1, my + m.shape[0])
            c, d = max(x0, mx), min(x1, mx + m.shape[1])
            if b > a and d > c:
                whole[a - y0:b - y0, c - x0:d - x0] |= np.asarray(m)[a - my:b - my, c - mx:d - mx].astype(bool)
        inner = cv2.erode(np.pad(whole, 1), np.ones((5, 5), np.uint8))[1:-1, 1:-1] > 0
        view = np.full(whole.shape + (3,), 255, np.uint8)
        view[inner] = page[y0:y1, x0:x1][inner]
        mine = {}
        # a white edge taken for a bubble is erased: what the clean page shows there is artwork
        found = [] if any(getattr(regions[m_[0]], "on_art", False) for m_ in members) else [
            (h, page) for h in find_hearts(view, (0, 0, x1 - x0, y1 - y0), pad=0, letters=False)]
        if original is not None and _flag("MT_TS_BLACK_HEARTS", "1"):
            import mt_hearts
            view = np.full(whole.shape + (3,), 255, np.uint8)
            view[inner] = original[y0:y1, x0:x1][..., :3][inner]
            near = [(px.shape[1] / 2.0 + hx - x0, px.shape[0] / 2.0 + hy - y0)
                    for j in {m[0] for m in members} for px, hx, hy in regions[j].hearts]
            near += [((h[0] + h[2]) / 2.0, (h[1] + h[3]) / 2.0) for h, _ in found]
            found += [(h, original) for h in mt_hearts.find(view)
                      if not any(np.hypot((h[0] + h[2]) / 2.0 - a, (h[1] + h[3]) / 2.0 - b) < 5 for a, b in near)]
        room = np.zeros((H, W), bool)
        room[y0:y1, x0:x1] = inner
        for (hx1, hy1, hx2, hy2, hm), source in found:
            hx1, hy1, hx2, hy2 = hx1 + x0, hy1 + y0, hx2 + x0, hy2 + y0

            def far(j):
                b = regions[j].box
                return np.hypot(max(b[0] - hx2, hx1 - b[2], 0), max(b[1] - hy2, hy1 - b[3], 0))
            j = min((m[0] for m in members), key=far)
            if regions[j].deco_box:
                continue                              # its hearts stay as drawn
            full = np.zeros((H, W), bool)
            full[y0:y1, x0:x1] = hm
            mine.setdefault((j, source is original), []).append((hx1, hy1, hx2, hy2, full))
        for (j, drawn), hs in mine.items():
            got = _lift_hearts(page, original if drawn else page.copy(), hs, room)
            if got:
                regions[j].hearts = sorted(regions[j].hearts + got, key=lambda h: (h[2], h[1]))
                lifted += len(got)
    return lifted


def _bubble_rims(regions, shape):
    """The outlines of the bubbles with text, as pixels of the page: a remark beside a
    bubble was written across its line (page 113, 2026-12-23)."""
    import cv2
    rims = np.zeros(shape[:2], bool)
    for r in regions:
        if getattr(r, "shape_mask", None) is None or getattr(r, "outside", False):
            continue
        m, x0, y0 = r.shape_mask
        m = np.pad(np.asarray(m, np.uint8), 6)
        rim = (cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0) & (cv2.erode(m, np.ones((5, 5), np.uint8)) == 0)
        x, y = int(x0) - 6, int(y0) - 6
        a, b = max(0, y), max(0, x)
        c, d = min(shape[0], y + m.shape[0]), min(shape[1], x + m.shape[1])
        if c > a and d > b:
            rims[a:c, b:d] |= rim[a - y:c - y, b - x:d - x]
    return rims


def _legible(fg, bg, gray, box):
    """(letters, outline) that can be read where they stand. On mid grey the artist gives the
    letters a light rim; measured beside them it comes out as grey as the page, and black
    words vanished in a dark panel (pages 87 and 151, 2026-12-25). Colours stay as they are."""
    if max(max(c) - min(c) for c in (fg, bg)) > 40:
        return fg, bg
    x1, y1, x2, y2 = (int(v) for v in box)
    under = gray[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    if under.size == 0:
        return fg, bg
    ink, rim = sum(fg) / 3.0, sum(bg) / 3.0
    paper, usual = float(np.percentile(under, 25 if ink < 128 else 75)), float(np.median(under))

    def contrast(a, b):                          # 4.5 = the usual limit for text one can read
        a, b = sorted((v / 255.0) ** 2.2 for v in (a, b))
        return (b + 0.05) / (a + 0.05)
    # a grey rim on a page as grey is none: there the dots of the page run into the letters
    grey = 60 < rim < 200 and contrast(rim, usual) < 1.5 and under.std() > 40
    if not grey and (contrast(ink, paper) >= 4.5 or contrast(ink, rim) >= 7):
        return fg, bg
    return ((0, 0, 0), (255, 255, 255)) if ink < 128 else ((255, 255, 255), (0, 0, 0))


def _open_shape(region):
    """The bubble's outline without the hearts that stay as drawn: a stack of letters
    uses the whole height, and its "!" stood on the heart (UHH!, 2026-12-23)."""
    shape, d = getattr(region, "shape_mask", None), region.deco_box
    if shape is None or not d:
        return shape
    m, x0, y0 = shape
    m = np.array(m, bool)
    m[max(0, int(d[1]) - y0):max(0, int(d[3]) - y0), max(0, int(d[0]) - x0):max(0, int(d[2]) - x0)] = False
    return (m, x0, y0) if m.any() else shape


def clear_of(rect, region):
    """`rect` with the region's hearts cut off one side, so text never covers them.

    The side is whichever cut keeps the most room: hearts trail a line, so
    for a vertical line that is nearly always the bottom.
    """
    d = region.deco_box
    if not d or rect is None:
        return rect
    x1, y1, x2, y2 = rect
    if d[2] <= x1 or d[0] >= x2 or d[3] <= y1 or d[1] >= y2:
        return rect                                   # not in the way
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    cuts = []
    if d[1] > cy:
        cuts.append((x1, y1, x2, d[1]))
    if d[0] > cx:
        cuts.append((x1, y1, d[0], y2))
    if d[3] < cy:
        cuts.append((x1, d[3], x2, y2))
    if d[2] < cx:
        cuts.append((d[2], y1, x2, y2))
    if d[1] > y1 + 0.3 * (y2 - y1) and (y1, y1) != (d[1], d[1]):
        cuts.append((x1, y1, x2, d[1]))              # hearts in the lower part
    cuts = [c for c in cuts if c[2] - c[0] > 8 and c[3] - c[1] > 8]
    if not cuts:
        return rect

    def score(c):
        w, h = c[2] - c[0], c[3] - c[1]
        # English needs WIDTH: a tall sliver scores less than its area
        return w * h * (min(w, h) / float(max(w, h))) ** 0.5
    return max(cuts, key=score)


_SENT_RE = re.compile(r"(?<=[.?!~\u2026\u266a])\s+(?=\S)")
_JP_END = set("。？！?!…♪")


def _tight_column(original, box, colour=None):
    """A column box trimmed to where its letters are, top to bottom.

    ink_columns keeps the whole line's height, so a column of a lower lobe
    reached up over the neighbouring bubble's outline - and the eraser,
    following the box, wiped that outline (p15 2026-10-28: a white patch
    over two bubbles' tops). Letters run with small gaps; an outline or art
    crossing the column sits apart, past a gap of paper. Keep the run of
    ink rows that holds the most ink.
    """
    try:
        x1, y1, x2, y2 = (int(v) for v in box)
        g = _to_gray(np.asarray(original))[max(0, y1):y2, max(0, x1):x2].astype(np.int16)
        if g.size == 0:
            return box
        if colour is not None:
            tg = int(0.299 * colour[0] + 0.587 * colour[1] + 0.114 * colour[2])
            ink = np.abs(g - tg) < 60
        else:
            ink = g < 110
        w = max(1, x2 - x1)
        per = ink.sum(axis=1)
        rows = per >= max(2, int(0.08 * w))
        # (0.35 cut real letters: 一 is one thin stroke with paper above and
        # below, and "回止めてくださ" came back without its 一 and い)
        gap_ok = max(4, int(0.6 * w))
        runs, start, last = [], None, None
        for i, r in enumerate(rows):
            if not r:
                continue
            if start is None:
                start = last = i
            elif i - last > gap_ok:
                runs.append((start, last))
                start = last = i
            else:
                last = i
        if start is not None:
            runs.append((start, last))
        if not runs:
            return box
        a, b = max(runs, key=lambda t: int(per[t[0]:t[1] + 1].sum()))
        return (x1, y1 + a, x2, y1 + b + 1)
    except Exception:
        return box


def ink_columns(original, box, colour=None):
    """The vertical columns of lettering inside `box`, from the ORIGINAL.

    The detector often hands over a whole bubble as ONE line box (book 2
    p10: five columns, two speeches, one box), so split_sections never saw
    the gap between the speeches. Columns are read from the ink itself:
    runs of x where letters of the text's colour are. [] when unsure.
    """
    try:
        o8 = np.asarray(original)[..., :3].astype(np.uint8)
        x1, y1, x2, y2 = (int(v) for v in box)
        sub = o8[max(0, y1):y2, max(0, x1):x2].astype(np.int16)
        if sub.size == 0:
            return []
        if colour is None:
            colour = _line_colour(o8, box)
            if colour is None:
                return []
        ink = np.abs(sub - np.asarray(tuple(colour)[:3], np.int16)).max(axis=2) <= 60
        prof = ink.sum(axis=0)
        on = prof >= max(2, 0.02 * ink.shape[0])
        runs, st = [], None
        for i, v in enumerate(list(on) + [False]):
            if v and st is None:
                st = i
            elif not v and st is not None:
                runs.append([st, i]); st = None
        if not runs:
            return []
        wmax = max(b - a for a, b in runs)
        # glue the pieces of one column (a narrow run is a letter's
        # separate stroke) - columns themselves may nearly touch (3 px)
        merged = [list(runs[0])]
        for a, b in runs[1:]:
            last = merged[-1]
            if (b - a < 0.5 * wmax or last[1] - last[0] < 0.5 * wmax) \
                    and a - last[1] < 0.25 * wmax:
                last[1] = b
            else:
                merged.append([a, b])
        cols = []
        unit = float(np.median([b - a for a, b in merged]))
        for a, b in merged:
            if b - a < 0.35 * unit:
                continue                            # a speck, a dot column
            ys = np.nonzero(ink[:, a:b].any(axis=1))[0]
            if len(ys):
                cols.append((x1 + a, y1 + int(ys.min()), x1 + b, y1 + int(ys.max()) + 1))
        # real columns are tall; runs under the letters of a HORIZONTAL
        # line are about as tall as wide - that is not column text
        if not cols or any((c[3] - c[1]) < 1.8 * (c[2] - c[0]) for c in cols):
            return []
        return cols if len(cols) >= 2 else []
    except Exception:
        return []


def stack_parts(a, b, font_path, min_font):
    """Two speeches side by side in one bubble, one of them unreadable there.

    Each normally keeps the strip its Japanese stood in. When a strip is too
    narrow for the longest word at the smallest allowed size, and letters from
    top to bottom would need more than one column, the bubble is cut into top
    and bottom instead. One column of letters is fine and stays. The cut is
    only made when every word then fits across. The one read first (the right
    one) goes on top. Changes both regions; True when it did.
    """
    if min_font <= 0 or getattr(a, "shape_mask", None) is None or getattr(b, "shape_mask", None) is None:
        return False
    if a.box[0] < b.box[0]:
        a, b = b, a
    both = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
    if both < 0.6 * min(a.box[3] - a.box[1], b.box[3] - b.box[1]) or b.box[2] > a.box[0] + 4:
        return False                                  # not side by side
    font = ImageFont.truetype(font_path, min_font)

    def word(r):
        return max((font.getlength(p) for p in r.text.upper().replace("-", "- ").split()), default=0)

    def cramped(r):
        w, h = r.shape_box[2] - r.shape_box[0], r.box[3] - r.box[1]
        return word(r) > 0.8 * w and len(r.text) * min_font > h

    if not (cramped(a) or cramped(b)):
        return False
    parts = [(r.shape_mask, r.shape_box) for r in (a, b)]
    x0, y0 = (min(s[k] for _m, s in parts) for k in (0, 1))
    x1, y1 = (max(s[k] for _m, s in parts) for k in (2, 3))
    whole = np.zeros((y1 - y0, x1 - x0), bool)
    for (m, mx, my), _s in parts:
        whole[my - y0:my - y0 + m.shape[0], mx - x0:mx - x0 + m.shape[1]] |= np.asarray(m) > 0
    share = min(0.65, max(0.35, len(a.text) / max(1, len(a.text) + len(b.text))))
    cut = int(np.searchsorted(np.cumsum(whole.sum(axis=1)), share * whole.sum()))
    halves = []
    for r, lo, hi in ((a, 0, cut), (b, cut, whole.shape[0])):
        ys, xs = np.nonzero(whole[lo:hi])
        if not len(xs) or word(r) > xs.max() + 1 - xs.min():
            return False
        halves.append((r, int(xs.min()), int(ys.min()) + lo, int(xs.max()) + 1, int(ys.max()) + 1 + lo))
    for r, l, t, rr, bt in halves:
        r.shape_mask = (whole[t:bt, l:rr].copy(), x0 + l, y0 + t)
        r.shape_box = (x0 + l, y0 + t, x0 + rr, y0 + bt)
        dx, dy = (rr - l) // 5, (bt - t) // 5
        r.box = (x0 + l + dx, y0 + t + dy, x0 + rr - dx, y0 + bt - dy)
    return True


def split_sections(line_boxes, line_texts, translation, vertical=True):
    """Split ONE detected text block into the separate speeches it holds.

    The detector often joins every column in a bubble into one block, so
    three separate sentences - "GRANDMA, YOU OKAY~?" / "DON'T PUSH MY
    GRANDMA TOO HARD" / "WELL THEN, I'M HEADING BACK TO MY ROOM" (page
    11, 2026-09-29) - came out as one clump in the middle. The artist put
    them in separate places; the English should be too.

    Columns are grouped where the gap between them is clearly wider than
    the spacing inside a group (> 3/4 of a column). The translation is
    split into sentences; the pieces are placed only when the counts can
    be matched (directly, or through the Japanese sentence ends in each
    group). Otherwise None - one block as before, nothing guessed.

    Each sentence goes where its Japanese is: for vertical text the first
    sentence takes the RIGHTMOST group (asked for on 2026-09-30).
    Returns [(box, english, japanese)] or None.
    """
    n = len(line_boxes)
    if n < 2 or not translation:
        return None
    items = sorted(zip(line_boxes, list(line_texts) + [""] * n),
                   key=lambda t: t[0][0] if vertical else t[0][1])
    widths = [(b[2] - b[0]) if vertical else (b[3] - b[1]) for b, _ in items]
    unit = float(np.median(widths)) or 1.0
    # same rule as shape_groups: a break is a gap at least twice this
    # bubble's tightest column spacing (and over 3/4 of a column)
    _gaps = [((cur[0][0] - prev[0][2]) if vertical else (cur[0][1] - prev[0][3]))
             for prev, cur in zip(items, items[1:])]
    need = max(0.75 * unit, 2.0 * max(2, min(_gaps))) if len(_gaps) > 1 else 0.75 * unit
    groups = [[items[0]]]
    for prev, cur in zip(items, items[1:]):
        gap = (cur[0][0] - prev[0][2]) if vertical else (cur[0][1] - prev[0][3])
        if gap >= need and gap > 0.75 * unit:
            groups.append([cur])
        else:
            groups[-1].append(cur)
    if len(groups) < 2:
        return None
    sents = [t.strip() for t in _SENT_RE.split(translation.strip()) if t.strip()]
    k = len(groups)
    if len(sents) < k:
        return None
    if len(sents) > k:
        # use the Japanese: how many sentences each group ends
        if vertical:
            order = list(reversed(groups))          # Japanese reads right to left
        else:
            order = groups
        ends = [max(1, sum(1 for ch in "".join(t for _, t in g) if ch in _JP_END)) for g in order]
        if sum(ends) != len(sents):
            return None
        jp_sents, i = [], 0
        for e in ends:
            jp_sents.append(" ".join(sents[i:i + e]))
            i += e
        sents = jp_sents
    # the Japanese of sentence i, in Japanese reading order, so the manual-
    # edit file pairs each English sentence with the words it translates
    jp_order = [("".join(t for _, t in reversed(g)) if vertical else "".join(t for _, t in g))
                for g in (reversed(groups) if vertical else groups)]
    out = []
    # Each speech goes WHERE ITS JAPANESE IS. Vertical Japanese reads right
    # to left, so the first sentence belongs to the rightmost group (book 2
    # p10: "I'M GLAD YOU'RE HAPPY..." is the right-hand pair of columns).
    placed = (list(reversed(groups))
              if vertical and os.environ.get("MT_TS_SECTION_ORDER", "japanese") != "left"
              else groups)
    for i, (g, text) in enumerate(zip(placed, sents)):
        xs = [b[0] for b, _ in g] + [b[2] for b, _ in g]
        ys = [b[1] for b, _ in g] + [b[3] for b, _ in g]
        out.append(((min(xs), min(ys), max(xs), max(ys)), text, jp_order[i]))
    return out


def _fragments_of_one(a, b):
    """True when two text boxes are pieces of ONE speech (same balloon).

    The detector sometimes cuts one balloon's Japanese into two regions -
    two vertical columns in different colours, say. Each gets its own
    translation and each is centred in the same balloon, so the two English
    blocks are drawn on top of each other and spill out (page 4, 2026-09-28:
    "YEEES... I'LL GO ALONG" over "WITH IT..."). Columns of one speech sit
    side by side, overlapping along their length, with less than half a
    column between them. Two separate bubbles that merely touch (a double
    balloon) are offset or held apart by their margins, and stay separate.
    """
    ax1, ay1, ax2, ay2 = a.box
    bx1, by1, bx2, by2 = b.box
    aw, ah = max(1, ax2 - ax1), max(1, ay2 - ay1)
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    ix = min(ax2, bx2) - max(ax1, bx1)
    iy = min(ay2, by2) - max(ay1, by1)
    # Pieces of one speech are lettered alike: similar size, similar column.
    # A giant scream whose box happens to brush a line of dialogue is not
    # part of it (page 2: "HAAAH~" 238 px wide beside a 66 px column).
    fa, fb = max(1, a.font_size), max(1, b.font_size)
    if max(fa, fb) > 2.0 * min(fa, fb):
        return False
    if (ah >= aw and bh >= bw and max(aw, bw) > 2.5 * min(aw, bw)) or \
            (aw > ah and bw > bh and max(ah, bh) > 2.5 * min(ah, bh)):
        return False
    if ix > 0 and iy > 0 and ix * iy >= 0.3 * min(aw * ah, bw * bh):
        return True                                   # drawn over each other
    vertical = ah >= aw * 1.2 and bh >= bw * 1.2
    horizontal = aw >= ah * 1.2 and bw >= bh * 1.2
    # The gap test is tight on purpose: two bubbles that touch are separated
    # by two margins and two outlines - 29 px between a line of dialogue and
    # the scream beside it on page 2 - while the columns of ONE speech
    # overlap or all but touch (the detector pads each box).
    if vertical:
        return iy >= 0.6 * min(ah, bh) and -ix <= 0.15 * min(aw, bw)
    if horizontal:
        return ix >= 0.6 * min(aw, bw) and -iy <= 0.15 * min(ah, bh)
    return False


def merge_fragments(regions, page=None):
    """Join regions that are pieces of one balloon's speech. Returns count.

    Order follows the Japanese: vertical columns right to left, horizontal
    lines top to bottom. Only joins pieces that share a balloon (or are
    drawn over each other), so neighbouring bubbles are never combined.
    The joined region is measured again on `page` (the erased page).
    """
    joined = 0
    changed = True
    while changed:
        changed = False
        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                a, b = regions[i], regions[j]
                if not (a.text or "").strip() or not (b.text or "").strip():
                    continue
                if (getattr(a, "section", False) or getattr(b, "section", False)
                        or getattr(a, "nomerge", False) or getattr(b, "nomerge", False)):
                    continue                          # split on purpose
                if not _fragments_of_one(a, b):
                    continue
                ca = ((a.box[0] + a.box[2]) / 2.0, (a.box[1] + a.box[3]) / 2.0)
                cb = ((b.box[0] + b.box[2]) / 2.0, (b.box[1] + b.box[3]) / 2.0)

                def inside(c, bb):
                    return bool(bb) and bb[0] <= c[0] <= bb[2] and bb[1] <= c[1] <= bb[3]
                ix = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
                iy = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
                if not (inside(cb, a.balloon_box) or inside(ca, b.balloon_box)
                        or (ix > 0 and iy > 0)):
                    continue                         # different balloons
                aw_, ah_ = a.size
                if ah_ >= aw_ * 1.2:                  # vertical: right column first
                    first, second = (a, b) if ca[0] >= cb[0] else (b, a)
                else:                                 # horizontal: top line first
                    first, second = (a, b) if ca[1] <= cb[1] else (b, a)
                big = a if aw_ * ah_ >= b.size[0] * b.size[1] else b
                box = (min(a.box[0], b.box[0]), min(a.box[1], b.box[1]),
                       max(a.box[2], b.box[2]), max(a.box[3], b.box[3]))
                m = Region(text=(first.text.strip() + " " + second.text.strip()),
                           japanese=(first.japanese or "") + (second.japanese or ""),
                           box=box, font_size=max(a.font_size, b.font_size),
                           fg=big.fg, bg=big.bg, angle=big.angle)
                m.balloon_box = a.balloon_box or b.balloon_box
                m.balloon_area = a.balloon_area or b.balloon_area
                m.safe_box = a.safe_box or b.safe_box
                m.hearts = list(first.hearts) + list(second.hearts)
                ds = [d for d in (a.deco_box, b.deco_box) if d]
                if ds:
                    m.deco_box = (min(d[0] for d in ds), min(d[1] for d in ds),
                                  max(d[2] for d in ds), max(d[3] for d in ds))
                if page is not None:
                    try:
                        got = measure_balloon(page, box)
                        m.balloon_box, m.balloon_area = got if got else (None, None)
                    except Exception:
                        pass
                    try:
                        m.safe_box = safe_rect(page, box)
                    except Exception:
                        pass
                regions[i] = m
                del regions[j]
                joined += 1
                changed = True
                break
            if changed:
                break
    return joined


def solidity(region):
    """How much of the balloon's bounding box is really inside the balloon.

    A round bubble is ~0.8 of its box; a jagged shout burst or a tailed
    bubble is far less. Sizing text to a spiky burst's BOX would push the
    letters out past the spikes, so we shrink the usable area by this.
    """
    if not region.balloon_box or not region.balloon_area:
        return 1.0
    bx1, by1, bx2, by2 = region.balloon_box
    box = float(max(1, bx2 - bx1) * max(1, by2 - by1))
    return _clamp01(float(region.balloon_area) / box) or 1.0


def inset_to_solid(area, region, conf):
    """Shrink `area` toward its centre by the balloon's solidity."""
    s = 1.0 + (solidity(region) - 1.0) * _clamp01(conf)
    if s >= 0.999:
        return tuple(int(v) for v in area)
    k = s ** 0.5                      # split the shrink between both axes
    x1, y1, x2, y2 = area
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw, hh = (x2 - x1) * k / 2.0, (y2 - y1) * k / 2.0
    return (int(round(cx - hw)), int(round(cy - hh)),
            int(round(cx + hw)), int(round(cy + hh)))


def page_reference_size(regions):
    """The page's typical lettering size: median of the Japanese sizes.

    A median, so one huge SFX or one tiny aside cannot move it. Used as a
    ceiling on how large a balloon may make its English (see below).
    """
    sizes = sorted(int(r.font_size) for r in regions
                   if (r.text or "").strip() and r.font_size > 1)
    if not sizes:
        return None
    return float(np.median(sizes))


def choose_size_bounds(region, conf, page_h, *, area=None, grow=1.0, min_font=0,
                       shrink_floor=0.0, page_ref=None, ref_grow=1.3):
    """Ceiling interpolates original-size <-> balloon-filling size.

    `grow` anchors text to the ORIGINAL Japanese size. That is right for a
    sound effect floating on open panel art, where the drawn size is the
    only clue we have. It is wrong for a balloon we have actually measured:
    there the container tells us the size, and capping at 1.8x the Japanese
    just reintroduces the bug this module exists to kill - two identical
    lines in two identical bursts came out different because the Japanese
    happened to be lettered differently. So the anchor cap fades out as
    confidence rises, and the measured balloon takes over.
    """
    anchor = max(1, int(region.font_size))
    if area is None:
        area = inset_to_solid(available_area(region, conf), region, conf)
    ax1, ay1, ax2, ay2 = area
    aw, ah = max(1, ax2 - ax1), max(1, ay2 - ay1)
    balloon_cap = int(max(aw, ah) * 0.9)
    anchor_cap = int(anchor * grow)
    # A roomy balloon licenses at most the page's own lettering size (x1.3),
    # not 0.9x its own width. Without this a short line in a big space was
    # set enormous - "I...!" at 124 px and "KA" at 101 px on a page lettered
    # at ~40 - which is also why the TEXT SIZE slider had been pulled down
    # to 75%, shrinking every OTHER line on the page with it. Taken from
    # the page, not the region, so identical lines in identical balloons
    # still get identical ceilings however the Japanese was lettered.
    if page_ref:
        balloon_cap = min(balloon_cap, max(anchor_cap, int(page_ref * ref_grow)))
    # conf 0 -> exactly the original size (a lone SFX keeps the size it was
    # drawn at); conf 1 -> whatever the measured balloon will hold. `grow`
    # guarantees that even a small trusted balloon may exceed the anchor.
    ceiling = int(conf * max(anchor_cap, balloon_cap) + (1.0 - conf) * anchor_cap)
    # Safety net: if detection ever merges half a page into one "balloon",
    # the measured area would licence enormous letters. Nothing sane needs
    # more than about an eighth of the page height.
    ceiling = min(ceiling, int(page_h / 8))

    # "Min size" is the user's floor and must win outright - if they ask for
    # 10px they get 10px. Only when they leave it at 0 do we fall back to a
    # page-relative default.
    floor = int(min_font) if min_font else int(page_h / 90)
    # "Bubble fit" is how far text may shrink below the original Japanese:
    # LOW lets it shrink a lot so it always fits, HIGH keeps it near the
    # drawn size and lets it overflow.
    if shrink_floor > 0:
        floor = max(floor, int(anchor * shrink_floor))
    floor = max(6, floor)
    return max(floor, 1), max(floor, ceiling)


# --------------------------------------------------------------------------- #
#  Rendering                                                                   #
# --------------------------------------------------------------------------- #
def _pick_font(font_path):
    cache = {}

    def load(size):
        size = max(1, int(size))
        if size not in cache:
            try:
                cache[size] = mt_fonts.load(font_path, size)
            except Exception:
                cache[size] = ImageFont.load_default()
        return cache[size]
    return load


def _make_measure(draw):
    known = {}                      # the same words are tried in many spaces

    def measure(text, font):
        got = known.get((font, text))
        if got is None:
            try:
                x0, y0, x1, y1 = draw.textbbox((0, 0), mt_fonts.lively(font, text), font=font)
                got = (x1 - x0), (y1 - y0)
            except Exception:
                got = (len(text) * 8, 12)
            known[(font, text)] = got
        return got
    return measure


_STACK_GAP = 0.10
# air between the lettering and the balloon outline, as a fraction of the
# letter size (MT_TS_CLEARANCE overrides)
try:
    CLEARANCE = float(os.environ.get("MT_TS_CLEARANCE", "0.35"))
except Exception:
    CLEARANCE = 0.35


def _air(size, outline=True):
    """Clearance kept between lettering and the balloon outline, in px."""
    return stroke_for(size, outline) + int(min(14, max(3, size * CLEARANCE)))


def paper_mask(gray, box, tol=28, reach=1.2):
    """The bubble's own paper around `box`: (mask, x0, y0) or None.

    The containment box is a RECTANGLE; bubbles are not. A slanted or
    jagged bubble leaves the corners of its rectangle outside the outline,
    and text placed there touches or crosses the line (page 18's "OH!!",
    2026-09-29). This flood of the paper the text sits on is the true
    shape. None when the paper is not closed (open art) - then the
    rectangle rules as before.
    """
    try:
        import cv2
    except Exception:
        return None
    H, W = gray.shape
    x1, y1, x2, y2 = (int(v) for v in box)
    m = int(max(x2 - x1, y2 - y1) * reach) + 10
    wx1, wy1, wx2, wy2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
    crop = np.ascontiguousarray(gray[wy1:wy2, wx1:wx2])
    seeds = _seed_points(gray, box, tol)
    if not seeds:
        return None
    mask = None
    for sx, sy in seeds:
        sd = (sx - wx1, sy - wy1)
        if not (0 <= sd[0] < crop.shape[1] and 0 <= sd[1] < crop.shape[0]):
            continue
        f = _flood(crop, sd, tol)
        ys, xs = np.nonzero(f)
        if len(xs) == 0:
            continue
        if ((xs.min() == 0 and wx1 > 0) or (ys.min() == 0 and wy1 > 0)
                or (xs.max() == crop.shape[1] - 1 and wx2 < W)
                or (ys.max() == crop.shape[0] - 1 and wy2 < H)):
            return None                            # leaks: open art, not a bubble
        mask = f if mask is None else (mask | f)
    if mask is None or mask.sum() > 0.35 * H * W:
        return None                                # the whole page: not a bubble
    # the erased text leaves faint specks inside: close them
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((9, 9), np.uint8)) > 0
    return mask, wx1, wy1


def _true_paper(pm, orig_rgb, orig_hsv, orig_gray, fg=None):
    """Paper that was bubble paper in the ORIGINAL too.

    Where the eraser painted white over skin or an outline (page 11,
    2026-09-29) the erased page shows paper; the original shows skin or a
    line. Those spots are removed. The Japanese itself is not a wall: its
    strokes are holes INSIDE the bubble and are filled back in, whatever
    their colour, while a smear always connects to the art outside.
    """
    try:
        import cv2
        mask, ox, oy = pm
        h, w = mask.shape
        hs = orig_hsv[oy:oy + h, ox:ox + w]
        g = orig_gray[oy:oy + h, ox:ox + w]
        not_paper = ((hs[..., 1] > 45) & (g > 60)) | (g < 110)
        good = mask & ~not_paper
        ff = np.zeros((h + 2, w + 2), np.uint8)
        ff[1:-1, 1:-1] = good.astype(np.uint8)
        cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
        filled = ff[1:-1, 1:-1] != 2              # good + every enclosed hole
        return (mask & filled), ox, oy
    except Exception:
        return pm


def _absdiff_max(a, b):
    """max over channels of |a - b| for two RGB pages (fast, exact)."""
    try:
        import cv2
        d = cv2.absdiff(np.ascontiguousarray(np.asarray(a)[..., :3], np.uint8),
                        np.ascontiguousarray(np.asarray(b)[..., :3], np.uint8))
        return d.max(axis=2)
    except Exception:
        return np.abs(np.asarray(a)[..., :3].astype(np.int16)
                      - np.asarray(b)[..., :3].astype(np.int16)).max(axis=2)


def _slot_on_paper(gray, r):
    """The region's slot, its top and bottom moved to where the bubble's
    paper runs in that column band - so the speech is centred in the lobe
    it sits in (page 11, 2026-09-29: the user's marked boxes).

    No flood: a bubble with an open tail leaks and gives no shape. Rows are
    walked up and down from the text's centre while the band stays paper
    (the level of the paper at the centre, +-28)."""
    try:
        sx1, sy1, sx2, sy2 = (int(v) for v in r.slot_box)
        H, W = gray.shape
        a, b = max(0, int(r.box[0])), min(W, int(r.box[2]))
        if b - a < 8:
            return r.slot_box
        cy = min(H - 1, max(0, (int(r.box[1]) + int(r.box[3])) // 2))
        ref = float(np.median(gray[cy, a:b]))

        def paper(y):
            row = gray[y, a:b].astype(np.int16)
            return (np.abs(row - ref) <= 28).mean() >= 0.9
        if not paper(cy):
            return r.slot_box
        top = bot = cy
        while top > 0 and paper(top - 1):
            top -= 1
        while bot < H - 1 and paper(bot + 1):
            bot += 1
        h = int(r.box[3]) - int(r.box[1])
        ny1 = max(top, int(r.box[1]) - h // 2)
        ny2 = min(bot, int(r.box[3]) + h // 2)
        if ny2 - ny1 < h * 0.6:
            return r.slot_box
        return (sx1, ny1, sx2, ny2)
    except Exception:
        return r.slot_box


def _cut_rect(a, b):
    """a intersected with b, or a unchanged if that leaves nothing."""
    c = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return c if c[2] - c[0] > 8 and c[3] - c[1] > 8 else a


def _on_page(mask, ox, oy, page_w, page_h):
    """The part of a bubble that lies on the page: one at the edge reaches past it
    (a page of a book was lost to that, 2026-12-24)."""
    ox, oy = int(ox), int(oy)
    x, y = max(0, -ox), max(0, -oy)
    return mask[y:max(y, page_h - oy), x:max(x, page_w - ox)], ox + x, oy + y


def _fit_tight(text, units, paper, area, start, load_font, measure, outline, hyphenate, limit,
               upright=False, whole=None):
    """The biggest letters that stay inside a small bubble's exact outline with only
    their own stroke and a pixel of air. -> (size, lines, width, height, stacked,
    gap ratio, (centre x, top y)) or None when even 7 px does not fit.
    whole: the lines as they stand; no word is cut that is not cut in them already
    (else UNDERSTOOD became UN-DER-STO-OD, 2026-12-24)."""
    ax, ay = (area[0] + area[2]) / 2.0, (area[1] + area[3]) / 2.0
    offs = sorted(((dx, dy) for dx in range(-10, 11) for dy in range(-16, 17)),
                  key=lambda t: t[0] ** 2 + 0.5 * t[1] ** 2)
    found = []
    known = set(text.split()) | set(" ".join(whole or []).split())
    for tall in (False, True):
        if tall and not units:
            continue
        ratio = _STACK_GAP if tall else 0.18
        # letters under one another when they were chosen already and are nearly
        # as big as the line; otherwise only when clearly bigger
        least = max(7, int(np.ceil((0.8 if upright else 1.25) * found[0][0]))) if found else 7
        for size in range(int(start), least - 1, -1):
            font = load_font(size)
            wide = (limit[2] - limit[0]) * 0.97
            tries = []
            for w_ in ((paper[0].shape[1] * 0.97, wide, wide * 0.85, wide * 0.7) if whole and not tall else (wide,)):
                ls = list(units) if tall else (
                    _wrap(text, font, max(1.0, w_), measure, hyphenate=hyphenate)[0] or [text])
                if whole and not tall and not set(" ".join(ls).split()) <= known:
                    continue
                if ls not in tries:
                    tries.append(ls)
            gap = max(1, int(size * ratio))
            pad = max(3, stroke_for(size, outline) + 2) if whole else stroke_for(size, outline) + 1
            spot = None
            for lines in tries:
                bw, bh = _block_size(lines, font, measure, gap)
                if bw > paper[0].shape[1] or bh > paper[0].shape[0]:
                    continue
                spot = next(((ax + dx, ay - bh / 2.0 + dy) for dx, dy in offs if _outside(
                    paper, _line_rects(lines, font, measure, ax + dx, ay - bh / 2.0 + dy, gap), pad) <= 2), None)
                if spot:
                    break
            if spot:
                found.append((size, lines, bw, bh, tall, ratio, spot))
                break
    return found[-1] if found else None


def _grown(box):
    """A box with half its own width more on every side."""
    d = 0.5 * (box[2] - box[0])
    return box[0] - d, box[1] - d, box[2] + d, box[3] + d


def _over(a, b):
    """How much of the smaller of two boxes the other one covers, 0-1."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    least = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / float(least) if w > 0 and h > 0 and least > 0 else 0.0


def _jp_size(r):
    """How big the Japanese of a text was drawn (its box shared out over its signs), 0 = unknown."""
    said = getattr(r, "japanese", None)
    return 0.85 * ((r.box[2] - r.box[0]) * (r.box[3] - r.box[1]) / len(said)) ** 0.5 if said else 0


def _cuts(lines, text):
    """How many words are parted at a line's end."""
    words = set(text.split())
    return sum(l.split()[-1].endswith("-") and l.split()[-1] not in words for l in lines if l.split())


def _fit_whole(text, units, paper, top, load_font, measure, outline, upright, lines, floor, foot=None,
               want=None, slim=None, part=True):
    """The biggest letters anywhere in a bubble's real shape, tried with every tool a letterer
    has: whole words in any number of lines, the dots after a word on a line of their own,
    words parted at a syllable, letters under one another.
    -> (size, lines, [(centre x, top y)], width, height, stacked, gap ratio) or None.

    The fit before this one looked near the middle of a box inside the bubble: 341 texts of a
    book came out small although they used a third of their bubble's height (2026-12-24).
    paper: (what is free, x, y). Words are parted only where whole ones stay under `floor`, and
    only for letters 20% bigger; cuts that are in `lines` already may stay.
    foot: size -> (width, height, gap above) of what is drawn under the words (hearts).
    want: (x, y) on the page the block should stand around; the nearest free spot is taken.
    slim: the same letters drawn narrower. A Japanese bubble is tall and narrow, so the longest
    word sets the size while height is left over: 111 of 206 small texts of two books
    (2026-12-24). (font, a narrower one, size): taken only for letters under that size, when they come out 15%
    bigger or reach it; the result then ends with the font. Whole words come first: slim letters
    are there to cut fewer words, not more: one cut at most, or as many as there were (a whole
    sentence came out as PRIN-CIPLE OF NUL-LIFYING). part: words may be parted at all."""
    import cv2
    if slim:
        *thin_fonts, need = slim
        usual = _fit_whole(text, units, paper, top, load_font, measure, outline, upright, lines, floor, foot, want)
        if usual and usual[0] >= need:
            return usual
        cut = _cuts(lines, text)             # as the text stands now
        for n_, thin_font in enumerate(thin_fonts):
            for parting in (False, True):
                thin = _fit_whole(text, units, paper, min(top, int(1.25 * need)), thin_font, measure, outline, upright,
                                  list(usual[1]) if parting and usual else [text], floor, foot, want, part=parting)
                if thin and _cuts(thin[1], text) > max(1, cut):
                    continue
                # letters under one another are wanted (they follow the Japanese and fill the
                # bubble); laid flat only when nobody could read them
                if thin and usual and usual[5] and not thin[5] and usual[0] >= 0.6 * min(floor or 16, 16):
                    continue
                if thin and (not usual or thin[0] >= 1.15 * usual[0] or thin[0] >= need and not n_
                             or cut and not parting and thin[0] >= usual[0]):
                    usual, cut = thin + (thin_font,), _cuts(thin[1], text)
                    break
            if usual and usual[0] >= need:
                break
        return usual
    free, ox, oy = paper
    H, W = free.shape
    shut = (~free).astype(np.float32)
    ys, xs = np.nonzero(free)
    mx, my = ((want[0] - ox, want[1] - oy) if want else
              (float(xs.min() + xs.max()) / 2.0, float(ys.min() + ys.max()) / 2.0))
    known = set(text.split()) | set(" ".join(lines).split())

    def place(ls, size, ratio):
        """The letters themselves, pixel by pixel, not the boxes around the words: the empty
        corners of a box are what met a round outline first."""
        font, gap = load_font(size), max(1, int(size * ratio))
        # the smaller the letters, the more each pixel counts; readable ones keep their air
        pad = 2 if size < 0.85 * floor else 3 if size <= 1.25 * floor else max(4, int(0.6 * _air(size, outline)))
        dims = [measure(l, font) for l in ls]
        bw, bh = max(d[0] for d in dims), sum(d[1] for d in dims) + gap * (len(ls) - 1)
        fw, fh, fg = foot(size) if foot else (0, 0, 0)
        iw, ih = int(np.ceil(max(bw, fw))) + 2 * pad, int(np.ceil(bh + fg + fh)) + 2 * pad
        if iw > W + 2 * pad or ih > H + 2 * pad:
            return None
        ink = Image.new("L", (iw, ih), 0)
        pen, y = ImageDraw.Draw(ink), float(pad)
        for l, (_w, h) in zip(ls, dims):
            l = mt_fonts.lively(font, l)
            x0, y0, x1, _y1 = pen.textbbox((0, 0), l, font=font)
            pen.text((iw / 2.0 - (x0 + x1) / 2.0, y - y0), l, font=font, fill=255)
            y += h + gap
        if foot:
            top_ = y - gap + fg
            pen.rectangle((iw / 2.0 - fw / 2.0, top_, iw / 2.0 + fw / 2.0, top_ + fh - 1), fill=255)
        ink = cv2.dilate((np.asarray(ink) > 70).astype(np.uint8),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))
        wall = cv2.copyMakeBorder(shut, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=1.0)
        hit = cv2.matchTemplate(wall, ink.astype(np.float32), cv2.TM_CCORR)      # letters on what is shut
        ok = hit < 2.5
        if not ok.any():
            return None
        ty, tx = np.mgrid[0:hit.shape[0], 0:hit.shape[1]]
        far = (tx - pad + iw / 2.0 - mx) ** 2 + (ty - pad + ih / 2.0 - my) ** 2
        k, m = np.unravel_index(int(np.where(ok, far, np.inf).argmin()), ok.shape)
        out, y = [], float(k + oy)
        for _w, h in dims:
            out.append((float(m - pad + iw / 2.0 + ox), y))
            y += h + gap
        return size, list(ls), out, bw, bh, ratio == _STACK_GAP, ratio

    def wraps(words, size, split):
        font, seen = load_font(size), set()
        for part in (0.97, 0.9, 0.82, 0.74, 0.66, 0.58, 0.5, 0.42, 0.34, 0.26):
            ls, cut = _wrap(words, font, max(1.0, W * part), measure, hyphenate=split)
            if ls and not cut and tuple(ls) not in seen:
                seen.add(tuple(ls))
                yield list(ls)

    def largest(ways, ratio, least):
        for size in range(int(top), max(6, int(least)) - 1, -1):
            for ls in ways(size):
                got = place(ls, size, ratio)
                if got:
                    return got
        return None
    best = largest(lambda s: (l for l in wraps(text, s, False) if set(" ".join(l).split()) <= known), 0.18, 6)
    if any("-" in l and l.split()[-1] not in text.split() for l in lines):       # its cuts stand already
        kept = largest(lambda s: [list(lines)], 0.18, best[0] + 1 if best else 6)
        best = kept or best
    size = best[0] if best else 0
    # WORRIED...? is as wide as WORRIED-ED: the dots go under the word
    loose = re.sub(r"(?<=[A-Z])(\.{2,}[?!]*|[~?!]{2,})(?=\s|$)", r" \1", text)
    if loose != text and size < floor:
        got = largest(lambda s: wraps(loose, s, False), 0.18, max(size + 2, np.ceil(1.2 * size)))
        if got:
            best, size = got, got[0]
    if part and size < floor and any(_hyphen_points(w) for w in text.split()):
        for words in dict.fromkeys((text, loose)):
            got = largest(lambda s: wraps(words, s, True), 0.18, max(size + 2, np.ceil(1.2 * size)))
            if got:
                best, size = got, got[0]
    if units:
        got = largest(lambda s: [list(units)], _STACK_GAP, np.ceil((0.8 if upright else 1.25) * size) if size else 6)
        if got:
            best = got
    return best


def _stack_in_outline(units, paper, area, start, load_font, measure, outline):
    """Like fit_stacked, but in the bubble's real outline: a narrow stack may use
    the whole height down the middle, far more than the rectangle that fits a line
    (55 of 89 px for MMN!). (size, units, w, h) or None."""
    ax, ay = (area[0] + area[2]) / 2.0, (area[1] + area[3]) / 2.0
    for size in range(int(start), 7, -1):
        font, gap = load_font(size), max(1, int(size * _STACK_GAP))
        bw, bh = _block_size(units, font, measure, gap)
        if bw > paper[0].shape[1] or bh > paper[0].shape[0]:
            continue
        sx, sy = max(1, int(bw * 0.05)), max(1, int(bh * 0.05))
        pad = _air(size, outline)
        if any(_outside(paper, _line_rects(units, font, measure, ax + dx * sx, ay - bh / 2.0 + dy * sy, gap), pad) <= 2
               for dy in range(-5, 6) for dx in range(-5, 6)):
            return size, list(units), bw, bh
    return None


def _tops(lines, font, measure, cx, y, gap):
    """(centre x, top y) of each line of a block."""
    out = []
    for ln in lines:
        out.append((cx, y))
        y += measure(ln, font)[1] + gap
    return out


def _line_rects(lines, font, measure, cx, y, gap):
    rects = []
    for ln in lines:
        w, h = measure(ln, font)
        rects.append((cx - w / 2.0, y, cx + w / 2.0, y + h))
        y += h + gap
    return rects


def shaped_layout(text, pm, cx, cy, size, load_font, measure, gap_ratio, pad,
                  _cache={}):
    """Lines whose widths follow the balloon: short near a rounded top and
    bottom, long across the middle - the way a letterer fills a balloon.

    Every line is laid on the bubble's own paper, `pad` px clear of the
    outline, centred where the paper is at that height. Returns
    (lines, [(centre_x, top_y)], block_box) or None if `size` cannot fit.
    """
    try:
        import cv2
    except Exception:
        return None
    mask, ox, oy = pm
    # id() alone can be reused by a NEW mask once the old one is freed
    key = (id(mask), mask.shape, int(mask.sum()), ox, oy, int(pad))
    er = _cache.get(key)
    if er is None:
        k = 2 * int(pad) + 1
        er = cv2.erode(mask.astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        _cache.clear()
        _cache[key] = er
    H, W = er.shape
    pieces = _pieces(text)
    if not pieces:
        return None
    f = load_font(size)
    # the tallest piece sets the line pitch (commas and apostrophes reach
    # below/above the capitals - measuring "HQ" let lines overlap)
    lh = max(1, max(measure(p_, f)[1] for p_, _ in pieces))
    g = max(1, int(size * gap_ratio))
    for dy in (0, -0.5, 0.5, -1.0, 1.0, -1.5, 1.5):
        for n in range(1, 60):
            total = n * lh + (n - 1) * g
            top = cy - total / 2.0 + dy * lh
            if top - oy < 0 or top + total - oy > H:
                break
            lines, pos, i, ok = [], [], 0, True
            q = list(pieces)
            for k in range(n):
                y0 = int(top + k * (lh + g)) - oy
                row = er[max(0, y0):min(H, y0 + lh)].all(axis=0)
                xs = int(cx) - ox
                if not row.any():
                    ok = False
                    break
                # the run of free paper under the centre (else the widest)
                edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
                runs = list(zip(edges[::2], edges[1::2]))
                run = next((r_ for r_ in runs if r_[0] <= xs < r_[1]), None)
                if run is None:
                    ok = False
                    break
                # every line centred on ONE axis, as a letterer does - so a
                # line may use only what is free on BOTH sides of the axis
                half = min(xs - run[0], run[1] - xs)
                width = 2 * half
                cur = ""
                while q:
                    p_, sp = q[0]
                    trial = p_ if not cur else cur + (" " if sp else "") + p_
                    if measure(trial, f)[0] <= width:
                        cur = trial
                        q.pop(0)
                    else:
                        break
                if not cur:
                    ok = False
                    break
                lines.append(cur)
                pos.append((float(cx), top + k * (lh + g)))
                if not q:
                    break
            if ok and not q:
                if len(lines) < n:                   # re-centre the shorter block
                    d_ = (n - len(lines)) * (lh + g) / 2.0
                    pos = [(px, py + d_) for px, py in pos]
                ws = [measure(ln, f)[0] for ln in lines]
                bx1 = min(px - w / 2.0 for (px, _), w in zip(pos, ws))
                bx2 = max(px + w / 2.0 for (px, _), w in zip(pos, ws))
                return lines, pos, (bx1, pos[0][1], bx2, pos[-1][1] + lh)
            if not ok:
                break          # a line found no room: more lines only get worse
    return None


def _outside(pm, rects, pad):
    """How many pixels of the text boxes fall outside the paper."""
    mask, ox, oy = pm
    H, W = mask.shape
    bad = 0
    for x1, y1, x2, y2 in rects:
        a, b = int(x1 - pad) - ox, int(y1 - pad) - oy
        c, d = int(x2 + pad + 1) - ox, int(y2 + pad + 1) - oy
        if a < 0 or b < 0 or c > W or d > H:
            return 10 ** 9
        bad += int((~mask[b:d, a:c]).sum())
    return bad


def stack_units(text, box, bubble=None):
    """Units for lettering a SHORT SOUND one letter under another, or None.

    Japanese sound effects and moans run top to bottom in tall balloons
    (はぁ〜ん, ん？). Set left to right, "HAAAN" is a thin strip across the
    middle of a tall bubble at a fraction of the size the bubble allows.
    Stacked, it follows the balloon the way the original does - short
    words too ("ALRIGHT!", "YES"), as asked for on 2026-09-29. Only for a
    single short token (2-8 letters, no digits, no apostrophe or hyphen)
    whose Japanese was itself vertical. A punctuation run ("?", "!!",
    "~", "...") stays together as one unit.
    """
    t = (text or "").strip()
    if not t or any(c.isspace() for c in t):
        return None
    if any(c.isdigit() or c in "'-’" for c in t):
        return None
    letters = sum(c.isalpha() for c in t)
    if not 2 <= letters <= 8:
        return None
    # A SOUND, not a word: very short (AH, NN, OH), or drawn out (HAAAN,
    # YEEES, HAAAH~). "CUTE", "ALRIGHT!", "THANKS!" stay words - stacked,
    # they read as a puzzle (checked on the 2026-09-28 pages).
    x1, y1, x2, y2 = box
    tall = (y2 - y1) >= 1.5 * max(1, x2 - x1)
    if not tall and bubble is not None and (y2 - y1) >= x2 - x1:
        # はぁ written a little aslant measures square, yet its bubble is tall
        # (user, 2026-12-23: "some could have been vertical")
        tall = (bubble[3] - bubble[1]) >= 1.25 * max(1, bubble[2] - bubble[0])
    if not tall:
        return None
    units = []
    for ch in t:
        if ch.isalpha():
            units.append(ch)
        elif units and not units[-1].isalpha():
            units[-1] += ch
        else:
            units.append(ch)
    return units


def fit_stacked(units, area_w, area_h, load_font, measure, *, max_size, fill):
    """Largest size at which the stacked units fit. (size, units, w, h)."""
    best, lo, hi = None, 6, int(max(6, max_size))
    while lo <= hi:
        mid = (lo + hi) // 2
        f = load_font(mid)
        bw, bh = _block_size(units, f, measure, max(1, int(mid * _STACK_GAP)))
        if bw <= area_w * fill and bh <= area_h * fill:
            best = (mid, list(units), bw, bh)
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _fill_height(text, size, lines, ground, own, others, load_font, measure, gap_ratio, hyph):
    """A roomy, tall bubble: the same letters in more lines and with more air
    between them, so the words stand in the whole bubble and not as a strip
    in its middle. -> (lines, gap ratio); unchanged when it is full already.

    The size is not touched: it is as big as the longest word allows. Asked
    for by the user 2026-12-21 ("Ace fills the bubble, ours leaves white").
    """
    f = load_font(size)
    widest = max(measure(l, f)[0] for l in lines)
    # the height of the bubble's REAL shape (this speech's part of it): the
    # rows wide enough for a shorter line
    mask, ox, oy = ground
    mask = mt_place.share(np.asarray(mask, bool), ox, oy, own, others)
    room_h = max(1.0, float((mask.sum(1) >= 0.7 * widest).sum()))

    def height(ls, ratio):
        return _block_size(ls, f, measure, max(1, int(size * ratio)))[1]
    aim = 0.68 * room_h
    if len(text.split()) < 3 or height(lines, gap_ratio) >= 0.58 * room_h:
        return lines, gap_ratio
    best = list(lines)
    longest = max(measure(w, f)[0] for l in lines for w in l.split())
    for part in (0.92, 0.84, 0.76, 0.68, 0.6, 0.52):
        # never narrower than the longest piece that has to stand whole
        ls, cut = _wrap(text, f, max(longest + 1, widest * part), measure, hyphenate=hyph)
        if not ls or cut or len(ls) <= len(best):
            continue
        # no pile of two-letter lines, no higher than the bubble carries, and
        # no word parted that stood whole before
        if (height(ls, gap_ratio) > aim or sum(len(l) for l in ls) < 4.5 * len(ls)
                or sum(l.endswith("-") for l in ls) > sum(l.endswith("-") for l in lines)):
            break
        best = list(ls)
    ratio = gap_ratio
    while ratio < gap_ratio + 0.16 and height(best, ratio + 0.02) <= aim:
        ratio += 0.02
    return best, ratio


def _on_drawing(box, ground, gray_page):
    """Did the Japanese in `box` stand on a drawing inside its bubble?"""
    mask, ox, oy = ground
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    big, _small = mt_place.drawings(gray_page, np.asarray(mask, bool), ox, oy)
    under = big[max(0, y1 - oy):max(0, y2 - oy), max(0, x1 - ox):max(0, x2 - ox)]
    return under.size > 0 and float(under.mean()) > 0.05


def _settle_block(r, text, size, lines, line_pos, bw, bh, stacked, hyph, area, limit, shift,
                  ground, gray_page, boxes, idx, placed, load_font, measure, gap_ratio, outline,
                  page_w, page_h, floor):
    """_settle_once; where the hearts under the words would make the letters
    clearly smaller, the hearts are made smaller instead (to 60%)."""
    args = (r, text, size, lines, line_pos, bw, bh, stacked, hyph, area, limit, shift,
            ground, gray_page, boxes, idx, placed, load_font, measure, gap_ratio, outline,
            page_w, page_h, floor)
    r.heart_scale = 1.0
    r.over_art = False
    got = _settle_once(*args)
    if got and got[0] < 0.75 * size and _on_drawing(r.box, ground, gray_page):
        # Much smaller only to keep off a drawing the Japanese itself stood
        # on: do as the artist did.
        r.over_art = True
        less = _settle_once(*args)
        if less and less[0] >= 1.25 * got[0]:
            got = less
        else:
            r.over_art = False
    if r.hearts and (got is None or got[0] < 0.9 * size):
        for scale in (0.8, 0.6):
            r.heart_scale = scale
            less = _settle_once(*args)
            if less and less[0] >= 1.1 * (got[0] if got else 1):
                return less
        r.heart_scale = 1.0
    if got is None or not _flag("MT_TS_INSIDE", "1") or got[0] >= size:
        return got
    # Smaller than fitted: is it the bubble's own outline it keeps away from?
    # Within the outline the letters may be bigger; taken only when they are,
    # and when no more ink lies under them than before.
    mask, ox, oy = ground
    mask = np.asarray(mask, bool)
    room = mt_place.inside(gray_page, mask, ox, oy)
    if room is None:
        return got
    scale = r.heart_scale
    new = _settle_once(*(args[:12] + ((room, ox, oy),) + args[13:]))
    if new and new[0] > got[0]:
        paper = float(np.median(gray_page[oy:oy + mask.shape[0], ox:ox + mask.shape[1]][room]))

        def under(block):
            f = load_font(block[0])
            rects = []
            for l, (x, y) in zip(block[1], block[2]):
                w_, h_ = measure(l, f)
                rects.append((x - w_ / 2.0, y, x + w_ / 2.0, y + h_))
            return mt_place.ink_under(gray_page, rects, paper)
        if under(new) <= under(got):
            return new
    r.heart_scale = scale
    return got


def _settle_once(r, text, size, lines, line_pos, bw, bh, stacked, hyph, area, limit, shift,
                 ground, gray_page, boxes, idx, placed, load_font, measure, gap_ratio, outline,
                 page_w, page_h, floor):
    """The fitted block at its best place -> (size, lines, line_pos, bw, bh) or
    None to leave it. Smaller type (to 75%, beside a drawing to 40%, not under the floor) and narrower
    lines are tried only when the block as it is has no clear spot."""
    mask, ox, oy = ground
    mask = np.asarray(mask, bool)
    others = [b for j, b in enumerate(boxes) if j != idx]
    mask = mt_place.share(mask, ox, oy, r.box, others)
    big, small = mt_place.drawings(gray_page, mask, ox, oy)
    if getattr(r, "over_art", False):      # where the Japanese stood on it, the English may
        x1, y1, x2, y2 = (int(round(v)) for v in r.box)
        big[max(0, y1 - oy):max(0, y2 - oy), max(0, x1 - ox):max(0, x2 - ox)] = False
    deco = getattr(r, "deco_box", None)
    taken = np.zeros_like(mask)
    h_, w_ = mask.shape

    def block(box, m, grow=0):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        m[max(0, y1 - oy - grow):max(0, min(h_, y2 - oy + grow)),
          max(0, x1 - ox - grow):max(0, min(w_, x2 - ox + grow))] = True
    if deco:
        block(deco, big, 2)
    for k, q in placed:
        if k != idx:
            block(q, taken, max(3, int(size * 0.2)))

    def at(sz, ls, pos):
        f = load_font(sz)
        dims = [measure(l, f) for l in ls]
        ds, ps = list(dims), list(pos)
        if r.hearts:                       # one more line: placed as one block
            hw, hh, hg, _row = _heart_row(r.hearts, sz, r.heart_scale)
            ps.append(((min(p[0] - d[0] / 2.0 for p, d in zip(pos, dims))
                        + max(p[0] + d[0] / 2.0 for p, d in zip(pos, dims))) / 2.0,
                       pos[-1][1] + dims[-1][1] + hg))
            ds.append((hw, hh))
        got = mt_place.settle(ds, sz, ps, mask, ox, oy, big, small, taken,
                              _air(sz, outline), stroke_for(sz, outline) + 1)
        if got is None:
            return None
        dx, dy, kind = got
        new = [(x + dx, y + dy) for x, y in pos]
        w = max(p[0] + d[0] / 2.0 for p, d in zip(new, dims)) - min(
            p[0] - d[0] / 2.0 for p, d in zip(new, dims))
        return kind, (sz, list(ls), new, w, new[-1][1] + dims[-1][1] - new[0][1])

    def stack_of(sz, ls, ratio=gap_ratio):
        f, g = load_font(sz), max(1, int(sz * ratio))
        x, y, out = ox + w_ / 2.0, float(oy), []
        for l in ls:
            out.append((x, y))
            y += measure(l, f)[1] + g
        return out

    first = at(size, lines, line_pos or stack_of(size, lines))
    if first and first[0] == "clear":
        return first[1]
    best = first
    # beside a face or a hand smaller words are right; for anything else the
    # size the fitter found counts for more
    least = max(8, min(size, int(floor)), int(size * (0.4 if big.any() else 0.75)))
    if big.any() and not stacked:
        # Beside a drawing the letterer's own tools come first: the largest
        # of plain lines, words split at a syllable (only when that is 20%
        # bigger, the rule used everywhere) and stacked letters.
        def largest(ways, ratio=gap_ratio):
            for sz in range(size, least - 1, -1):
                for ls in ways(sz):
                    got = at(sz, ls, stack_of(sz, ls, ratio))
                    if got and got[0] == "clear":
                        return got[1]
            return None

        def wrapped(split):
            def ways(sz):
                f = load_font(sz)
                for part in (1.0, 0.8, 0.65, 0.5, 0.38):
                    ls, cut = _wrap(text, f, max(1.0, bw * part), measure, hyphenate=split)
                    if ls and not cut:
                        yield list(ls)
            return ways
        plain, parted = largest(wrapped(hyph)), largest(wrapped(True))
        units = stack_units(text, r.box)
        tall = largest(lambda sz: [list(units)], _STACK_GAP) if units else None
        pick = plain
        if parted and parted[0] >= 1.2 * (plain[0] if plain else 0):
            pick = parted
        if tall and tall[0] >= (pick[0] if pick else 0):
            pick = tall
        if pick:
            return pick
    for sz in range(size, least - 1, -1):
        tries = [list(lines)] if stacked else []
        if not stacked:
            f = load_font(sz)
            seen = set()
            for part in (1.0, 0.85, 0.7, 0.55):
                ls = _wrap(text, f, max(1.0, bw * part), measure, hyphenate=hyph)
                key = tuple(ls[0] or ())
                if key and key not in seen and not ls[1]:      # never a word cut without its hyphen
                    seen.add(key)
                    tries.append(list(key))
        for ls in tries:
            got = at(sz, ls, stack_of(sz, ls))
            if got and got[0] == "clear":
                return got[1]
            if got and best is None:
                best = got
        if best is not None and sz < size * 0.88:
            break                         # near enough: do not shrink for a tick mark
    if best is None and big.any():
        # hearts or a hand leave no room at a readable size: small letters
        # beside them, not letters on top of them
        for sz in range(least - 1, max(8, int(least * 0.6)) - 1, -1):
            got = at(sz, lines, stack_of(sz, lines))
            if got:
                return got[1]
    return best[1] if best else None


def typeset_page(img_rgb, regions, font_path, *,
                 uppercase=True, fill=0.92, grow=1.0, min_font=0,
                 outline=True, fixed_size=0, size_offset=0, shrink_floor=0.0,
                 scale=1.0, max_area=4.0, report=None, original=None,
                 _dry=False, split_fill=None):
    """Letter every region onto `img_rgb` (a numpy RGB array). Returns a copy.

    `report`, if a list, receives (region, text, size, lines, conf) for every
    region exactly as DRAWN - after containment and the size slider. Tests
    must inspect this rather than re-deriving the layout: the stress suite
    once mirrored the steps by hand, its copy stopped before containment,
    and mid-word breaks made there were never seen.
    """
    # A long word may be parted to fill a half-empty bubble, but only when the
    # letters come out 20% bigger on the page itself: letter it both ways
    # (dry) and compare. Pages without such a bubble pay one dry run.
    if split_fill is None and not _dry and fixed_size <= 0 and _flag("MT_TS_SPLIT_FILL", "1") \
            and any(_hyphen_points(w_) for r in regions
                    for w_ in str(getattr(r, "text", "") or "").split()):
        kw = dict(uppercase=uppercase, fill=fill, grow=grow, min_font=min_font,
                  outline=outline, size_offset=size_offset, shrink_floor=shrink_floor,
                  scale=scale, max_area=max_area, original=original, _dry=True)
        split_fill, plain, parted = {}, [], []
        typeset_page(img_rgb, regions, font_path, report=plain, split_fill=split_fill, **kw)
        if split_fill:
            typeset_page(img_rgb, regions, font_path, report=parted,
                         split_fill=dict.fromkeys(split_fill, True), **kw)
            was = {id(x[0]): x[2] for x in plain}
            split_fill = {id(x[0]): True for x in parted if id(x[0]) in split_fill
                          and x[2] >= max(was.get(id(x[0]), 1e9) + 2, 1.2 * was.get(id(x[0]), 1e9))}
    # Speeches split from ONE block share one letter size, like a letterer
    # would set them: a dry run finds each one's size, the smallest wins.
    groups = {}
    for r in regions:
        g = getattr(r, "section_group", None)
        if g is not None:
            groups.setdefault(g, []).append(r)
    if groups and not _dry:
        kw = dict(uppercase=uppercase, fill=fill, grow=grow, min_font=min_font,
                  outline=outline, fixed_size=fixed_size, size_offset=size_offset,
                  shrink_floor=shrink_floor, scale=scale, max_area=max_area,
                  original=original, _dry=True)
        rep = []
        typeset_page(img_rgb, regions, font_path, report=rep, **kw)
        sizes = {id(x[0]): x[2] for x in rep}
        # pieces that would stand on a neighbour's words (page 49, 2026-12-24)
        at_ = {id(r): r.drawn_box for r in regions if getattr(r, "drawn_box", None)}
        clash = {g for g, members in groups.items() for m in members for r in regions
                 if r not in members and id(r) in at_ and id(m) in at_ and _over(at_[id(m)], at_[id(r)]) > 0.1}
        # ...and the same text as ONE block, to compare: splitting is only
        # worth it if the pieces stay readable. A bubble with no room for
        # separate pieces keeps its single block.
        parents = {}
        for g, members in groups.items():
            p = getattr(members[0], "section_parent", None)
            if p is not None:
                parents[g] = p
        psize = {}
        if parents:
            alt = [r for r in regions if getattr(r, "section_group", None) not in parents]
            alt += list(parents.values())
            rep2 = []
            typeset_page(img_rgb, alt, font_path, report=rep2, **kw)
            psize = {id(x[0]): x[2] for x in rep2}
        undo = set()
        for g, members in groups.items():
            got = [sizes.get(id(m)) for m in members if sizes.get(id(m))]
            if len(got) != len(members):
                continue
            p = parents.get(g)
            # ...nor when a neighbour pays for it with much smaller words (page 49, 2026-12-24)
            hurt = p is not None and any(sizes[i] < 0.85 * psize[i] for i in psize if i in sizes and any(
                id(r) == i and _over(r.box, _grown(p.box)) > 0 for r in regions))
            if p is not None and psize.get(id(p)) and (min(got) < 0.8 * psize[id(p)] or g in clash or hurt):
                undo.add(g)
                continue
            for m in members:
                # alike, not identical: a roomier section may be a quarter
                # bigger (book 2 p10: both held to the narrow one's 25 px)
                # ...and by as much as the artist drew it bigger: a shout of 90 px was held
                # to the 26 px of the murmur beside it (2026-12-24)
                quiet = min(members, key=lambda q: sizes[id(q)])
                louder = max(1.0, _jp_size(m) / max(1.0, _jp_size(quiet)))
                m.size_cap = max(min(got), min(sizes[id(m)], int(min(got) * 1.25 * louder)))
        if undo:
            keep = []
            done = set()
            for r in regions:
                g = getattr(r, "section_group", None)
                if g in undo:
                    if g not in done:
                        keep.append(parents[g])
                        done.add(g)
                    continue
                keep.append(r)
            regions = keep
            if _flag("MT_TS_DEBUG", "1"):
                _say("[mt_typeset] %d bubble(s) kept as one block: too little room "
                     "to separate the speeches" % len(undo))

    img = Image.fromarray(np.asarray(img_rgb).astype("uint8"), "RGB")
    draw = ImageDraw.Draw(img)
    load_font = load_usual = _pick_font(font_path)
    slim_path = mt_fonts.slim(font_path) if _flag("MT_TS_SLIM", "1") else None
    # 40 of 42 small texts were held back by the width of their longest word, with half to 85% of
    # the bubble's height left over: narrower, taller letters (2026-12-24)
    tall_path = mt_fonts.tall(font_path) if slim_path else None
    load_slim = [_pick_font(p_) for p_ in (slim_path, tall_path) if p_]
    measure = _make_measure(draw)
    glyph_filter = _make_glyph_filter(font_path)
    page_w, page_h = img.width, img.height
    debug = _flag("MT_TS_DEBUG", "1")

    # Every region's own footprint, so widening one never runs into another.
    boxes = [tuple(r.box) for r in regions]
    page_ref = page_reference_size(regions)
    gray_page = _to_gray(np.asarray(img_rgb))          # before any lettering
    # The ORIGINAL page tells what the bubble really was. Where the eraser
    # painted paper over skin or through an outline (page 11, 2026-09-29),
    # the erased page shows white - the original does not.
    orig_hsv = orig_gray = None
    if original is not None:
        try:
            import cv2
            _o = np.ascontiguousarray(np.asarray(original)[..., :3].astype(np.uint8))
            if _o.shape[:2] == gray_page.shape:
                orig_hsv = cv2.cvtColor(_o, cv2.COLOR_RGB2HSV)
                orig_gray = _to_gray(_o)
                orig_rgb = _o
        except Exception:
            orig_hsv = None

    placed = []                 # (region, line box) of everything lettered so far
    # Free text one after the other, the narrowest first: a long sentence beside a
    # small remark took the few pixels the remark needed, with room on its other
    # side, and the remark went over a head (page 99, 2026-12-23).
    turn = sorted(range(len(regions)), key=lambda i: (
        (1, regions[i].box[2] - regions[i].box[0]) if getattr(regions[i], "outside", False) else (0, 0)))
    for idx, r in ((i, regions[i]) for i in turn):
        load_font = load_usual
        cleaned = clean_text(r.text)
        text = glyph_filter(cleaned)
        if not text:
            for px, hx, hy in r.hearts:           # no words: the hearts stay where they were
                im_ = Image.fromarray(px, "RGBA")
                img.paste(im_, (hx, hy), im_)
            # Everything was unrenderable - almost always an untranslated
            # region. A row of empty boxes helps nobody, so leave it blank.
            if cleaned and debug:
                _say("[mt_typeset] skipped (font cannot draw it): %r" % cleaned[:40])
            if report is not None:
                report.append((r, "", 0, [], None))
            continue
        if uppercase:
            text = text.upper()

        conf = balloon_confidence(r)
        area = available_area(r, conf)
        area = inset_to_solid(area, r, conf)
        area = clear_of(area, r)
        # The bubble's REAL outline (mt_bubbles): the space is the largest
        # rectangle inside this piece's part of it, the limit is that part,
        # and nothing below guesses or grows past it.
        bshape = _open_shape(r)
        outside = getattr(r, "outside", False)
        if bshape is not None:
            conf = 1.0
            _sm, _sx, _sy = bshape
            _ir = inner_rect(_sm, (r.box[0] - _sx, r.box[1] - _sy,
                                   r.box[2] - _sx, r.box[3] - _sy))
            area = ((_ir[0] + _sx, _ir[1] + _sy, _ir[2] + _sx, _ir[3] + _sy)
                    if _ir else tuple(r.shape_box))
            area = clear_of(area, r)
        elif outside:
            # text in no bubble: its own closed box when it sits in one (a
            # grey rectangular text box - p28 2026-10-29), else its own spot
            # a little wider - never grown across the page
            conf = 1.0
            _bw, _bh = r.box[2] - r.box[0], r.box[3] - r.box[1]
            area = (max(0, r.box[0] - 0.15 * _bw), max(0, r.box[1] - 0.05 * _bh),
                    min(page_w, r.box[2] + 0.15 * _bw), min(page_h, r.box[3] + 0.05 * _bh))
            own_pm = paper_mask(gray_page, r.box)
            if own_pm is not None:
                _om, _ox, _oy = own_pm
                _ys, _xs = np.nonzero(_om)
                _ob = (int(_xs.min()) + _ox, int(_ys.min()) + _oy,
                       int(_xs.max()) + 1 + _ox, int(_ys.max()) + 1 + _oy)
                # a box around THIS text, not a whole panel of paper
                if (_ob[2] - _ob[0]) * (_ob[3] - _ob[1]) <= 4.0 * max(1, _bw * _bh):
                    _ir = inner_rect(_om, (r.box[0] - _ox, r.box[1] - _oy,
                                           r.box[2] - _ox, r.box[3] - _oy))
                    # and one the Japanese fitted in: a white gap between speed
                    # lines (1 x 10 px for a huge word, page 118) is no box
                    if _ir and _ir[2] - _ir[0] >= 0.6 * _bw and _ir[3] - _ir[1] >= 0.6 * _bh:
                        area = (_ir[0] + _ox, _ir[1] + _oy, _ir[2] + _ox, _ir[3] + _oy)
                        r.own_box = _ob
                        r.own_paper = own_pm
        if getattr(r, "slot_box", None) and bshape is None:
            # a split speech keeps to where its Japanese was (the user's
            # boxes on page 11): its own group of columns, a little wider,
            # and CENTRED on the bubble's paper in that band - top to
            # bottom of the lobe it sits in, not on the Japanese itself
            r.slot_box = _slot_on_paper(gray_page, r)
            area = _cut_rect(area, r.slot_box)
            if r.slot_box[1] < area[1] or r.slot_box[3] > area[3]:
                area = (area[0], r.slot_box[1], area[2], r.slot_box[3])
        neighbours = [b for j, b in enumerate(boxes) if j != idx]

        def do_fit(a, hyphenate=False):
            ax1, ay1, ax2, ay2 = a
            aw, ah = max(1, ax2 - ax1), max(1, ay2 - ay1)
            if fixed_size > 0:
                # "Fixed size" means exactly that - no searching, no clamping.
                f = load_font(fixed_size)
                ln = _wrap(text, f, max(1.0, aw * fill), measure)[0] or [text]
                bw_, bh_ = _block_size(ln, f, measure, max(1, int(fixed_size * 0.18)))
                return (aw, ah, fixed_size, fixed_size, fixed_size, ln, bw_, bh_)
            lo, hi = choose_size_bounds(r, conf, page_h, area=a, grow=grow,
                                        min_font=min_font,
                                        shrink_floor=shrink_floor,
                                        page_ref=page_ref)
            if size_offset:
                lo = max(6, lo + size_offset)
                hi = max(lo, hi + size_offset)
            cap = getattr(r, "size_cap", None)
            if cap:                       # one size for all speeches of a bubble
                hi = max(6, min(hi, cap))
                lo = min(lo, hi)
            return (aw, ah, lo, hi) + fit_text(
                text, aw, ah, load_font, measure,
                min_size=lo, max_size=hi, fill=fill, hyphenate=hyphenate)

        kept_cap = None
        if outside and bshape is None and fixed_size <= 0 and not getattr(r, "own_box", None) \
                and _flag("MT_TS_OPEN_SPOT", "1"):
            from mt_place import open_spot
            was_cap = getattr(r, "size_cap", None)
            rims_ = _bubble_rims(regions, gray_page.shape)
            if rims_ is not None:
                from mt_place import corridor
                area = corridor(rims_, r.box, area)
            first = do_fit(area)
            top_ = first[3]
            if page_ref:                    # the page's own letter size is plenty,
                top_ = max(first[4], min(top_, int(1.1 * page_ref)))       # never less than before

            # its letter: the block of Japanese shared out. A word twice the size of the
            # page's speech is meant to be big (転写！ came out as small print, page 118)
            jp_ = _jp_size(r)
            # (1.7% of the page's height is usual; with two texts the page has no size of its own)
            shout = jp_ > 2 * min(page_ref or 1e9, 0.017 * gray_page.shape[0])
            if page_ref and shout:
                top_ = max(top_, min(first[3], int(0.5 * jp_)))

            def whole_words(g, parted=False):
                got, want = " ".join(g[5]), text
                if parted:
                    got, want = got.replace("- ", ""), want.replace("- ", "")
                return got.split() == want.split()

            def fit_share(a, share, most=None):
                r.size_cap = most or max(6, int(min(top_, was_cap or top_) * share))
                g = do_fit(a)
                if not whole_words(g):
                    # too narrow: a word would be cut up; split at a syllable, then
                    g = do_fit(a, hyphenate=True) if most else (0,) * 5 + ([],) + (0, 0)
                    if not whole_words(g, True):
                        g = (0,) * 5 + ([],) + (0, 0)
                r.size_cap = was_cap
                return g[4], g[6], g[7]
            # on a black banner the black is the paper and the white page the drawing
            bx1, by1, bx2, by2 = (max(0, int(v)) for v in r.box)
            under_ = gray_page[by1:by2, bx1:bx2]
            night = min(r.fg) >= 150 and under_.size and float((under_ < 60).mean()) > 0.6
            # Japanese still to be lettered is erased by now: keep off its place, but
            # the air around it is for English that stands there
            later = {j for j in turn[turn.index(idx) + 1:] if getattr(regions[j], "outside", False)}
            near = [(b[0] + 5, b[1] + 5, b[2] - 5, b[3] - 5) if j in later else b
                    for j, b in enumerate(boxes) if j != idx]
            # room for the longest word: at the smallest size (ACCURATELY. in a ribbon 87 px
            # wide was 10 px high or cut up, with free paper on both sides, page 107), and
            # for a shout at its own size, up to twice the Japanese's width (page 118)
            # nothing to keep to: words cut up, or parted and tiny all the same
            bad_ = not whole_words(first, True) or (not whole_words(first) and first[4] < 0.75 * first[2])
            need_ = 0
            if shout or first[4] < first[2] or not whole_words(first):
                need_ = max(measure(w_, load_font(top_ if shout else first[2]))[0] for w_ in text.split()) / max(0.1, fill) + 2
                if shout:
                    need_ = min(need_, 2 * (r.box[2] - r.box[0]))
            spot = open_spot(
                255 - gray_page if night else gray_page, r.box, near + [tuple(p_[1]) for p_ in placed], fit_share, scale=fill,
                was=(max(first[4], first[2]) if bad_ else first[4], first[6], first[7]), broken=bad_, need=need_, split=not whole_words(first), edges=rims_)
            if spot is None and bad_:
                # No room for whole words at the smallest size: in the narrow column they are
                # shrunk until they fit (WERE YOU LISTENING? at 6 px, page 99). Room for
                # something in between?
                left_ = contain_block(text, first[5], first[4], first[6], first[7], area, load_font, measure,
                                      floor=6, outline=outline)[0]
                for n_ in range(first[2] - 1, left_, -1):
                    spot = open_spot(
                        255 - gray_page if night else gray_page, r.box, near + [tuple(p_[1]) for p_ in placed],
                        lambda a_, share_, most_=None: fit_share(a_, 1, n_), scale=fill,
                        was=(n_, first[6], first[7]), broken=True, need=need_ * n_ / max(1, first[2]), edges=rims_)
                    if spot:
                        break
            # far too small beside the Japanese: it may stand where the Japanese stood,
            # drawing or not
            now_ = spot[1] if spot else first[4]
            if now_ < 0.5 * jp_:
                again = open_spot(
                    255 - gray_page if night else gray_page, r.box, near + [tuple(p_[1]) for p_ in placed], fit_share,
                    scale=fill, was=(max(first[4], first[2]) if bad_ else first[4], first[6], first[7]), broken=bad_, own=True, need=need_, split=not whole_words(first), edges=rims_)
                if again and again[1] >= 1.3 * now_:
                    spot = again
            # still small print for a shout: where the Japanese stood, split at a syllable
            now_ = spot[1] if spot else first[4]
            if shout and now_ < 0.4 * jp_:
                r.size_cap = max(6, int(0.6 * jp_))
                g = do_fit(tuple(r.box), hyphenate=True)
                r.size_cap = was_cap
                if whole_words(g, True) and g[4] >= 1.3 * now_:
                    spot = (tuple(r.box), g[4], 0.0)
            if spot:
                kept_cap = (was_cap,)
                r.size_cap = spot[1]
                units = stack_units(text, r.box)
                st = (fit_stacked(units, area[2] - area[0], area[3] - area[1], load_font, measure,
                                  max_size=max(first[3], 1), fill=fill) if units else None)
                # letters under one another keep their place unless clearly smaller
                if st and st[0] >= (0.8 if spot[2] < 0.35 else 0.55) * spot[1]:
                    r.size_cap = was_cap
                else:
                    area = r.spot_box = spot[0]
        aw, ah, lo, hi, size, lines, bw, bh = do_fit(area)

        # Outside a balloon there is no container forcing our hand, so ask
        # for exactly the room the text needs at its own drawn size, rather
        # than shrinking the type to fit a box that only ever suited three
        # Japanese characters. Two demands: width for the longest word, and
        # height for the wrapped block.
        words = text.split()
        if words and conf < 0.5 and fixed_size <= 0:
            f_hi = load_font(hi)
            need_w = max(measure(w_, f_hi)[0] for w_ in words)
            need_w = max(need_w, min(measure(text, f_hi)[0], int(aw * 1.6)))
            wl = _wrap(text, f_hi, max(1.0, min(need_w, aw * 1.6)), measure)[0]
            need_h = _block_size(wl, f_hi, measure, max(1, int(hi * 0.18)))[1]

            # Outside a balloon the SHAPE is ours to choose, so choose a
            # readable one. Growing on demand inherits the tall ribbon that
            # vertical Japanese leaves behind, and English in a narrow column
            # becomes a stack of short lines at a tiny size. For the same
            # amount of space, a wide block reads far better.
            budget = area_budget(r, text, cap=max_area)
            if budget != float("inf"):
                # Width must still hold the longest word - but measured at the
                # SMALLEST size we may use, not the largest. Measuring at the
                # anchor made a single long word ask for more width than the
                # whole budget allowed, the reshape was skipped, and the block
                # grew downward into the 14-line wall instead.
                f_lo = load_font(lo)
                floor_w = max(measure(w_, f_lo)[0] for w_ in words)
                need_w = max(floor_w, (budget * ASPECT) ** 0.5)
                need_h = budget / need_w
            if need_w > aw * fill or need_h > ah * fill:
                area = relax_area(
                    area, conf, page_w, page_h,
                    others=neighbours, balloon_box=r.balloon_box,
                    safe_box=r.safe_box,
                    need_w=int(need_w / max(0.1, fill)) + 2,
                    need_h=int(need_h / max(0.1, fill)) + 2)
                # ...but never more total space than the text can justify.
                area = clamp_to_budget(area, area_budget(r, text, cap=max_area))
                area = clear_of(area, r)
                if getattr(r, "slot_box", None):
                    area = _cut_rect(area, r.slot_box)
                aw, ah, lo, hi, size, lines, bw, bh = do_fit(area)

        # HYPHENATION - only to rescue the size floor. Vertical Japanese
        # leaves tall, narrow balloons; one long English word then sets the
        # size for the whole block ("CONCENTRATE" in a 106 px bubble came out
        # at 11 px). A letterer breaks that word at a syllable instead
        # (CONCEN- / TRATE). Only when the text would otherwise fall below
        # the floor, and only if it buys a real gain - never for style.
        hyph = False
        if fixed_size <= 0 and size < lo and any(
                _hyphen_points(w_) for w_ in text.split()):
            alt = do_fit(area, hyphenate=True)
            if alt[4] >= max(size + 2, size * 1.2):
                aw, ah, lo, hi, size, lines, bw, bh = alt
                hyph = True

        # ...or in a bubble that would stay half empty because one long word
        # holds the letters down: the same 20% rule.
        # Whether it is kept is decided on the size it is DRAWN at, see above.
        if (not hyph and fixed_size <= 0 and size >= lo and size < hi and conf >= 0.3
                and bh < 0.5 * ah and split_fill is not None
                and any(_hyphen_points(w_) for w_ in text.split())):
            alt = do_fit(area, hyphenate=True)
            if alt[4] >= max(size + 2, size * 1.2):
                split_fill.setdefault(id(r), False)
            if split_fill.get(id(r)):
                aw, ah, lo, hi, size, lines, bw, bh = alt
                hyph = True

        if kept_cap is not None:
            r.size_cap = kept_cap[0]              # only this fit was capped
        # The fit parts a long word on its own where a box is too narrow for it. The
        # guarantee below wraps the lines again and has to know: with whole words only,
        # ACCU- / RATELY. at 21 px became ACCURATELY. at 10 (pages 99, 107, 114).
        if not hyph and " ".join(lines).split() != text.split() \
                and " ".join(lines).replace("- ", "").split() == text.replace("- ", "").split():
            hyph = True
        # SHORT SOUNDS go top to bottom, one letter under another, like the
        # Japanese they replace - when that is at least as big as the line.
        stacked = False
        units = (stack_units(text, r.box, r.shape_box if bshape is not None else None)
                 if fixed_size <= 0 and (not getattr(r, "section", False)
                                         or (bshape is None and getattr(r, "nomerge", False))) else None)
        if units:
            st = fit_stacked(units, aw, ah, load_font, measure,
                             max_size=max(hi, size), fill=fill)
            if bshape is not None and sum(ch.isalpha() for ch in text) <= 4 and not r.hearts:
                own = _stack_in_outline(units, bshape, area, max(hi, size), load_font, measure, outline)
                if own and (not st or own[0] > st[0]):
                    st = own
            # preferred, unless it would be much smaller than the line. The
            # line is judged at the size it can REALLY have: a floor-sized
            # line wider than its bubble is shrunk later by containment
            # (book 2 p9: "THERE" at 26 -> 13 px, while stacked gave 17).
            eff = size
            if bw > aw * fill or bh > ah * fill:
                eff = int(size * min(aw * fill / max(1.0, bw), ah * fill / max(1.0, bh)))
            if st and st[0] >= max(lo if lo <= eff else eff, int(eff * 0.8)):
                size, lines, bw, bh = st
                stacked = True
        gap_ratio = _STACK_GAP if stacked else 0.18

        # Direct size control. Everything above is a CONSTRAINT - a floor or
        # a ceiling - and a constraint only does something when it actually
        # binds. Raising a floor from 19 to 25 changes nothing when the text
        # already sits at 95, which is why the sliders felt dead. This scales
        # the answer itself, so it always has an effect.
        if scale != 1.0 and fixed_size <= 0:
            # The slider is taste; the floor is readability. Shrinking must
            # not take text below the minimum size the fitter was allowed to
            # use (the log showed min=16 yet lines at 13-14 px, purely from
            # the 75% slider). Text the fitter already had to set below the
            # floor to fit is not pushed any lower either.
            floor_ = min(size, lo)
            size = max(6, floor_, int(round(size * scale)))
            font_s = load_font(size)
            if stacked:
                lines, slider_split = list(units), False
            else:
                lines, slider_split = _wrap(text, font_s, max(1.0, aw * fill), measure,
                                            hyphenate=hyph)
            lines = lines or [text]
            bw, bh = _block_size(lines, font_s, measure, max(1, int(size * gap_ratio)))

        # THE GUARANTEE. Last thing before drawing, so nothing above can
        # undo it - not the fitter's below-floor fallback, not the slider.
        # "Fixed size" is the one exception: the user asked for exactly
        # that size and is entitled to get it.
        limit = clear_of(containment_box(r, conf, page_w, page_h), r)
        if getattr(r, "slot_box", None) and bshape is None:
            limit = _cut_rect(limit, r.slot_box)
        if bshape is not None:
            limit = tuple(r.shape_box)
        elif outside:
            limit = tuple(getattr(r, "own_box", None) or area)
        if scale == 1.0 or fixed_size > 0:
            slider_split = False
        if fixed_size <= 0 and stacked:
            # same guarantee for a stacked sound: shrink until it fits
            lim_w = (limit[2] - limit[0]) * 0.97
            lim_h = (limit[3] - limit[1]) * 0.97
            shrank = 0
            while size > 6:
                pad = 2.0 * stroke_for(size, outline)
                if bw + pad <= lim_w and bh + pad <= lim_h:
                    break
                size -= 1
                shrank += 1
                bw, bh = _block_size(lines, load_font(size), measure,
                                     max(1, int(size * gap_ratio)))
            if shrank and debug:
                _say("[mt_typeset]   contained: -%d px to stay inside %s"
                     % (shrank, tuple(int(v) for v in limit)))
        elif fixed_size <= 0:
            # NOTE the floor is 6, not min_font. The minimum font size is a
            # readability preference; leaving the bubble is a correctness
            # bug, and a preference must not be allowed to veto a
            # guarantee. On a 480px-wide page min_font=16 was larger than
            # some whole bubbles, so the shrink loop stopped one step in
            # and the block stayed outside the art. If the page is so small
            # that containment forces unreadable type, the answer is to
            # upscale the page, not to draw over the artwork.
            size, lines, bw, bh, shrank = contain_block(
                text, lines, size, bw, bh, limit, load_font, measure,
                floor=6, outline=outline, split=slider_split, hyphenate=hyph)
            if shrank and debug:
                _say("[mt_typeset]   contained: -%d px to stay inside %s"
                     % (shrank, tuple(int(v) for v in limit)))

        # THE BUBBLE'S REAL SHAPE. The limit above is a rectangle; a slanted
        # or jagged bubble is not, and text in its corners touched the line.
        # Slide the block (a little) until every line sits on the bubble's
        # own paper with a stroke's clearance; shrink only if no position
        # works. Open art (no closed paper) keeps the rectangle rules.
        shift = (0.0, 0.0)
        shaped = None
        pm_page = None
        if fixed_size <= 0 and _flag("MT_TS_SHAPE", "1"):
            if bshape is not None:
                pm = bshape                       # the outline itself, no flood
            elif outside:
                pm = getattr(r, "own_paper", None)
            else:
                pm = pm_page = paper_mask(gray_page, r.box)
            if pm is not None and orig_hsv is not None and bshape is None:
                pm = _true_paper(pm, orig_rgb, orig_hsv, orig_gray, r.fg)
            if pm is not None and getattr(r, "section", False) and bshape is None:
                # a speech split from a shared block keeps to its own share
                # of the bubble (limit): the shaped layout must not spread
                # into the neighbouring speech. Other text keeps the whole
                # paper - clipping everything cost 1-3 px on 35 lines.
                _m, _ox, _oy = pm
                _m = _m.copy()
                # plus a gutter, so neighbouring speeches never touch
                _gt = 10
                _lx1, _ly1 = int(limit[0]) - _ox + _gt, int(limit[1]) - _oy + _gt
                _lx2, _ly2 = int(limit[2]) - _ox - _gt, int(limit[3]) - _oy - _gt
                _keep = np.zeros_like(_m)
                _keep[max(0, _ly1):max(0, _ly2), max(0, _lx1):max(0, _lx2)] = True
                pm = (_m & _keep, _ox, _oy)
                if not pm[0].any():
                    pm = None
            if pm is not None:
                # Shrinking here is only for a jagged bubble that is a little
                # too tight - never below the readable floor. When no spot on
                # the paper works even at the floor, the paper reading is what
                # is wrong (text over art, an open balloon, conf=0.00), and the
                # loop used to keep shrinking, silently, all the way to 6 px:
                # 108 of 395 bubbles on 2026-10-25 came out unreadable, in
                # areas that had room for 20-40 px. The box fit above already
                # stays inside the bubble, so fall back to it instead.
                box_fit = (size, list(lines), bw, bh)
                shape_floor = max(6, min(size, lo))
                if bshape is not None:
                    # the outline is real, so the box-fit fallback below is
                    # the thing that spills: shrink a little further first
                    shape_floor = max(8, min(size, int(lo * 0.7)))
                hit = None
                for _i in range(80):
                    f_ = load_font(size)
                    g_ = max(1, int(size * gap_ratio))
                    # clearance from the outline: a third of a letter, the
                    # way a letterer leaves air inside the balloon
                    p_ = _air(size, outline)
                    cx0, y0 = place_block(bw, bh, area, limit, page_w, page_h,
                                          pad=stroke_for(size, outline))
                    sx_, sy_ = max(2, int(bw * 0.05)), max(2, int(bh * 0.05))
                    offs = sorted(((dx * sx_, dy * sy_) for dx in range(-5, 6)
                                   for dy in range(-5, 6)),
                                  key=lambda t: t[0] ** 2 + t[1] ** 2)
                    hit = None
                    for dx, dy in offs:
                        if _outside(pm, _line_rects(lines, f_, measure, cx0 + dx,
                                                    y0 + dy, g_), p_) <= 2:
                            hit = (dx, dy)
                            break
                    if hit is not None:
                        shift = hit
                        break
                    if size <= shape_floor:
                        break
                    size -= 1
                    f_ = load_font(size)
                    if stacked:
                        lines = list(units)
                    else:
                        lw = max(1.0, min(bw, (limit[2] - limit[0]) * 0.97))
                        lines = _wrap(text, f_, lw, measure, hyphenate=hyph)[0] or [text]
                    bw, bh = _block_size(lines, f_, measure,
                                         max(1, int(size * gap_ratio)))
                if hit is None and bshape is not None:
                    # the outline is exact: never over it, rather with less air,
                    # letters under one another, or smaller (18 of 80 small
                    # bubbles had English on their line)
                    tight = _fit_tight(text, units, bshape, area, box_fit[0], load_font, measure,
                                       outline, hyph, limit, upright=stacked)
                    if tight:
                        size, lines, bw, bh, stacked, gap_ratio, middle = tight
                        cx0, y0 = place_block(bw, bh, area, limit, page_w, page_h,
                                              pad=stroke_for(size, outline))
                        hit = shift = (middle[0] - cx0, middle[1] - y0)
                if hit is None:
                    size, lines, bw, bh = box_fit[0], list(box_fit[1]), box_fit[2], box_fit[3]
                    pm = None                     # no shaped layout on a bad reading
                    if debug:
                        _say("[mt_typeset]   bubble shape unreadable - kept the box fit "
                             "at %d px" % size)
                if debug and shift != (0.0, 0.0):
                    _say("[mt_typeset]   moved %+d,%+d px to stay on the bubble's paper"
                         % shift)
                # Then lines that FOLLOW the balloon: short where it narrows,
                # long across the middle. Used when it allows bigger type
                # than the rectangle did (never more than 20% bigger).
                if not stacked and pm is not None:
                    ccx = (area[0] + area[2]) / 2.0
                    ccy = (area[1] + area[3]) / 2.0
                    # +20% at most, and NEVER past the ceiling: hi is what
                    # stops a roomy space licensing giant type (2026-12-20:
                    # this step lifted capped SFX from 48 to 57 px)
                    _top = min(int(size * 1.2), int(hi))
                    if getattr(r, "size_cap", None):
                        _top = min(_top, int(r.size_cap))
                    for sz in range(_top, size, -1):
                        p_s = _air(sz, outline)
                        L = shaped_layout(text, pm, ccx, ccy, sz, load_font, measure,
                                          gap_ratio, p_s)
                        if not L:
                            continue
                        f_s = load_font(sz)
                        rects = []
                        for ln, (px, py) in zip(L[0], L[1]):
                            w_, h_ = measure(ln, f_s)
                            rects.append((px - w_ / 2.0, py, px + w_ / 2.0, py + h_))
                        if _outside(pm, rects, stroke_for(sz, outline) + 1) <= 2:
                            shaped = (sz, L)
                            break

        line_pos = None
        if shaped:
            size, (lines, line_pos, _bb) = shaped[0], shaped[1]
            bw, bh = _bb[2] - _bb[0], _bb[3] - _bb[1]

        # WHERE IT GOES (mt_place): the block as it was fitted, moved to the
        # best free spot of the bubble's real shape - off other speeches,
        # off drawings, centred, with air. Text in no bubble stays put.
        settled = None
        ground = (bshape if bshape is not None else
                  (pm_page if not outside and conf >= 0.3 else None))
        if fixed_size <= 0 and ground is not None and _flag("MT_TS_SETTLE", "1"):
            given = (lines, line_pos, bw, bh, gap_ratio)
            if not stacked and _flag("MT_TS_FILL_HEIGHT", "1"):
                more, ratio = _fill_height(text, size, lines, ground, r.box,
                                           [b_ for j_, b_ in enumerate(boxes) if j_ != idx],
                                           load_font, measure,
                                           gap_ratio, hyph)
                if more != list(lines) or ratio != gap_ratio:
                    lines, line_pos, gap_ratio = more, None, ratio
                    bw, bh = _block_size(lines, load_font(size), measure,
                                         max(1, int(size * gap_ratio)))
            settled = _settle_block(
                r, text, size, lines, line_pos, bw, bh, stacked, hyph, area, limit, shift,
                ground, gray_page, boxes, idx, placed, load_font, measure, gap_ratio, outline,
                page_w, page_h, lo)
            if (lines, gap_ratio) != (given[0], given[4]) and (not settled or settled[0] < size):
                # the fuller block had to shrink: is the one fitted first any
                # better? It wins only with clearly bigger letters.
                fuller = (settled, gap_ratio, r.heart_scale)
                lines, line_pos, bw, bh, gap_ratio = given
                settled = _settle_block(
                    r, text, size, lines, line_pos, bw, bh, stacked, hyph, area, limit, shift,
                    ground, gray_page, boxes, idx, placed, load_font, measure, gap_ratio, outline,
                    page_w, page_h, lo)
                if fuller[0] and fuller[0][0] >= 0.92 * (settled[0] if settled else size):
                    settled, gap_ratio, r.heart_scale = fuller
            if settled:
                size, lines, line_pos, bw, bh = settled
        if fixed_size <= 0 and (ground is not None or outside) and _flag("MT_TS_SETTLE", "1"):
            # Around the minimum size the air around the words is what makes them hard to
            # read: HA filled a third of its bubble (249 of 429 small texts of one book
            # were gasps, 2026-12-23). There the letters may come near the outline.
            # Letters far smaller than the Japanese they stand for may grow as well, up to the
            # size the page allows (hi).
            jp_ = _jp_size(r)
            # A gasp or a shout drawn big stays big: held to half its Japanese like a sentence,
            # it used half the height it had (56 of 409 texts of a third artist, 2026-12-24).
            letters_ = len(re.findall(r"\w", text))
            short_ = letters_ <= 12 and len(text.split()) <= 2
            top_ = max(int(1.25 * (min_font or 0)), min(int(hi), int((0.9 if short_ else 0.55) * jp_)))
            gap_, font_ = max(1, int(size * gap_ratio)), load_font(size)
            cx_, y_ = place_block(bw, bh, area, limit, page_w, page_h, pad=stroke_for(size, outline))
            at_ = line_pos or _tops(lines, font_, measure, cx_ + shift[0], y_ + shift[1], gap_)
            # letters on a neighbour's words go, whatever their size (page 39, 2026-12-24)
            on_ = any(_over((px_ - measure(l_, font_)[0] / 2.0, py_, px_ + measure(l_, font_)[0] / 2.0,
                             py_ + measure(l_, font_)[1]), b_) > 0.05
                      for l_, (px_, py_) in zip(lines, at_) for k_, b_ in placed if k_ != idx)
            # on the artwork: the spot its Japanese stood on, now free of it
            art_ = (bshape is None and outside and r.box[2] - r.box[0] >= 12 and r.box[3] - r.box[1] >= 12)
            # letters that are still too small take every pixel they can get
            need_ = max(min_font or 0, int(0.5 * jp_))
            loud_ = art_ and jp_ > 2 * min(page_ref or 1e9, 0.017 * page_h)
            if ((bshape is not None or art_) and (size < max(top_, need_) or on_)
                    and _flag("MT_TS_TIGHT_SMALL", "1")):
                own_ = (np.ones((int(r.box[3]) - int(r.box[1]), int(r.box[2]) - int(r.box[0])), bool),
                        int(r.box[0]), int(r.box[1])) if art_ else (mt_place.share(np.asarray(bshape[0], bool), bshape[1], bshape[2], r.box,
                                       [b_ for j_, b_ in enumerate(boxes) if j_ != idx]).copy(), bshape[1], bshape[2])
                if loud_:
                    # a shout on the artwork: as wide as it stands now, as high as its Japanese was
                    # (TRANSCRIBE! was a fifth as big as the drawn word, page 118)
                    a_ = min(own_[1], int(min(p_[0] - measure(l_, font_)[0] / 2.0 for l_, p_ in zip(lines, at_))))
                    b_ = max(own_[1] + own_[0].shape[1], int(max(p_[0] + measure(l_, font_)[0] / 2.0 for l_, p_ in zip(lines, at_))) + 1)
                    own_ = np.ones((own_[0].shape[0], b_ - a_), bool), a_, own_[2]
                own_ = _on_page(*own_, page_w, page_h)
                deco_ = getattr(r, "deco_box", None)
                if deco_:                          # a mark that stays in the bubble: not under the words
                    own_[0][max(0, int(deco_[1]) - own_[2] - 2):max(0, int(deco_[3]) - own_[2] + 2),
                            max(0, int(deco_[0]) - own_[1] - 2):max(0, int(deco_[2]) - own_[1] + 2)] = False
                # what may not be under the letters: outside the bubble, a drawing in it, other
                # speeches (with air between), hearts that stay where they are
                grey_ = gray_page[own_[2]:own_[2] + own_[0].shape[0], own_[1]:own_[1] + own_[0].shape[1]]
                free_ = own_[0].copy()
                if free_.any():
                    paper_ = float(np.median(grey_[own_[0]]))
                    # on the artwork only its dark lines count, like the frame of a label
                    free_ &= (np.abs(grey_.astype(np.float32) - paper_) < 60 if not art_ else
                              grey_ > 120 if paper_ > 170 else True)
                    air_ = max(6, int(0.6 * size))
                    for k_, q_ in placed:
                        if k_ != idx:
                            free_[max(0, int(q_[1] - air_) - own_[2]):max(0, int(q_[3] + air_ + 1) - own_[2]),
                                  max(0, int(q_[0] - air_) - own_[1]):max(0, int(q_[2] + air_ + 1) - own_[1])] = False
                def whole_(scale_, thin_=load_slim):
                    return _fit_whole(text, units, (free_, own_[1], own_[2]), max(top_, size, need_), load_font, measure,
                                      outline, stacked, lines, max(min_font or 0, int(0.4 * jp_) if loud_ else 0),
                                      (lambda s_: _heart_row(r.hearts, s_, scale_)[:3]) if r.hearts else None,
                                      want=((min(p_[0] for p_ in at_) + max(p_[0] for p_ in at_)) / 2.0,
                                            at_[0][1] + bh / 2.0),
                                      slim=(*thin_, need_) if thin_ else None)
                near_ = whole_(r.heart_scale) if free_.any() else None
                # a heart gives way to words that stay too small (60% at least, as in _settle_block)
                for scale_ in (0.8, 0.6) if r.hearts and free_.any() else ():
                    if scale_ < r.heart_scale and (not near_ or near_[0] < need_):
                        less_ = whole_(scale_)
                        if less_ and less_[0] >= max(size + 1, 1.1 * (near_[0] if near_ else 1)):
                            near_, r.heart_scale = less_, scale_
                if near_ and not on_:
                    # the narrowest letters have to be worth it, and so has any change to a text
                    # that has the page's size already
                    if (len(near_) > 7 and len(load_slim) > 1 and near_[7] is load_slim[-1]
                            and near_[0] < 1.15 * size and _cuts(lines, text) <= _cuts(near_[1], text)):
                        near_ = whole_(r.heart_scale, load_slim[:-1])
                    if near_ and size >= top_ and near_[0] < 1.3 * size:
                        near_ = None
                if near_ and near_[0] >= (0.6 * size if on_ else size + 1 if size < need_ else max(size + 1, 1.1 * size)):
                    size, lines, line_pos, bw, bh, stacked, gap_ratio = near_[:7]
                    if len(near_) > 7:
                        load_font = near_[7]
                    settled = (size, lines, line_pos, bw, bh)

        ax1, ay1, ax2, ay2 = area
        if debug:
            _say("[mt_typeset] box=%s jp=%d conf=%.2f area=%dx%d "
                  "cap=%d-%d -> size=%d lines=%d %r"
                  % (tuple(r.box), r.font_size, conf, aw, ah, lo, hi,
                     size, len(lines), text[:40]))

        if report is not None:
            report.append((r, text, size, list(lines), conf))

        font = load_font(size)
        gap = max(1, int(size * gap_ratio))
        stroke = stroke_for(size, outline)
        fg, bg = r.fg, r.bg
        fg, bg = _legible(fg, bg, gray_page, r.box)

        # Centre in the available area, slide inside the proven space, then
        # nudge back onto the page - a region near the edge (a corner
        # credit, say) would otherwise have half its lines cropped away.
        cx, y = place_block(bw, bh, (ax1, ay1, ax2, ay2), limit,
                            page_w, page_h, pad=stroke)
        cx, y = cx + shift[0], y + shift[1]
        r.drawn_box = (cx - bw / 2.0, y, cx + bw / 2.0, y + bh)
        if line_pos and settled:
            r.drawn_box = (min(p_[0] - measure(l_, font)[0] / 2.0 for l_, p_ in zip(lines, line_pos)),
                           line_pos[0][1],
                           max(p_[0] + measure(l_, font)[0] / 2.0 for l_, p_ in zip(lines, line_pos)),
                           line_pos[-1][1] + measure(lines[-1], font)[1])
        elif line_pos:
            r.drawn_box = _bb
        if outside and not settled and not r.hearts and _flag("MT_TS_ASIDE", "1"):
            at_ = line_pos or _tops(lines, font, measure, cx, y, gap)
            rects_ = [(px_ - measure(l_, font)[0] / 2.0, py_, px_ + measure(l_, font)[0] / 2.0, py_ + measure(l_, font)[1])
                      for l_, (px_, py_) in zip(lines, at_)]
            dx_, dy_ = mt_place.step_aside(gray_page, rects_, r.box, [q_ for k_, q_ in placed if k_ != idx] + [
                b_ for j_, b_ in enumerate(boxes) if j_ != idx and not any(k_ == j_ for k_, _q in placed)], max(4, int(0.4 * size)))
            if dx_ or dy_:
                cx, y = cx + dx_, y + dy_
                line_pos = [(px_ + dx_, py_ + dy_) for px_, py_ in line_pos] if line_pos else line_pos
                r.drawn_box = (r.drawn_box[0] + dx_, r.drawn_box[1] + dy_, r.drawn_box[2] + dx_, r.drawn_box[3] + dy_)
                if debug:
                    _say("[mt_typeset]   moved %+d,%+d px off the drawing" % (dx_, dy_))
        _y = y
        for li, ln in enumerate(lines):           # what later speeches must avoid
            _w, _h = measure(ln, font)
            _px, _py = line_pos[li] if line_pos else (cx, _y)
            placed.append((idx, (_px - _w / 2.0, _py, _px + _w / 2.0, _py + _h)))
            _y += _h + gap
        if r.hearts:
            hx, hb = (r.drawn_box[0] + r.drawn_box[2]) / 2.0, r.drawn_box[3]
            hw, hh, hg, _row = _heart_row(r.hearts, size, r.heart_scale)
            top_ = hb + hg
            if not settled:                     # not placed as one: make room, on the page
                top_ = min(top_, page_h - hh)
            placed.append((idx, _draw_hearts(img, r.hearts, size, hx, top_, r.heart_scale)))
        if mt_place.TRACE is not None and not _dry:
            mt_place.TRACE.append({"text": text, "size": size, "lines": list(lines), "stacked": stacked, "box": tuple(r.box), "outside": outside,
                                   "rects": [q for k_, q in placed if k_ == idx], "ground": ground,
                                   "area": (0, 0, 0, 0) if ground is None else (0, 0, 0, float((mt_place.share(
                                       np.asarray(ground[0], bool), ground[1], ground[2], r.box, [b_ for j_, b_ in enumerate(boxes) if j_ != idx]).any(1)).sum()))})

        on_top, edge = [], 0
        for li, ln in enumerate(lines):
            if line_pos:
                cx, y = line_pos[li]
            # Draw the INK where it was measured. textbbox() reports that a
            # glyph's ink starts (x0, y0) away from the point you draw at -
            # for capitals y0 is ~10% of the size (29 px at 286 px). The old
            # code drew at the slot's top-left as if ink started there, so
            # every line landed y0 lower (and x0 sideways) than the block
            # containment had just proved would fit: the guarantee failed by
            # 2-11 px in the stress suite, and all text sat slightly low in
            # its bubble. Subtracting the offsets makes the drawn ink box
            # exactly the measured one.
            ln = mt_fonts.lively(font, ln)
            try:
                bx0, by0, bx1_, by1_ = draw.textbbox((0, 0), ln, font=font)
            except Exception:
                bx0, by0 = 0, 0
                bx1_, by1_ = measure(ln, font)
            lh = by1_ - by0
            edge = _edge_for(r, size, outline, 0.25 * size)
            draw.text((cx - (bx0 + bx1_) / 2.0, y - by0), ln, font=font,
                      fill=fg, stroke_width=edge, stroke_fill=bg)
            on_top.append(((cx - (bx0 + bx1_) / 2.0, y - by0), ln))
            y += lh + gap
        if edge > max(gap - 1, stroke_for(size, outline)):   # a wide edge reaches the line above:
            for at_, ln in on_top:               # all letters once more, over all edges
                draw.text(at_, ln, font=font, fill=fg)

    return np.array(img)


# --------------------------------------------------------------------------- #
#  Engine adapter - what mtengine/run.py calls                                #
# --------------------------------------------------------------------------- #
def _engine_balloon(tb, original_img):
    """The engine's own guess - kept only as an opt-in fallback."""
    try:
        from manga_translator.rendering.ballon_extractor import (
            extract_ballon_region)
        mask, xyxy = extract_ballon_region(
            original_img, tb.xywh, enlarge_ratio=getattr(tb, "enlarge_ratio", 2.0))
        nz = int(np.count_nonzero(mask)) if mask is not None else 0
        if not nz:
            return None
        ys, xs = np.nonzero(mask)
        return ((int(xyxy[0] + xs.min()), int(xyxy[1] + ys.min()),
                 int(xyxy[0] + xs.max()), int(xyxy[1] + ys.max())), nz)
    except Exception:
        return None


def _true_ink(tb, original_img):
    """The letters' real colour when the engine called coloured ink black.

    The colour model reported (0,0,0) for pink lettering (book 2 p7,
    2026-09-29), so the English came out black and huge over a pink moan
    bubble; (148,118,135) grey for pink on page 10. Only that mistake is
    corrected: the engine says dark or colourless, but inside the text
    lines coloured ink clearly outnumbers dark ink. Returns
    an RGB tuple, or None to keep the engine's colour.
    """
    try:
        import cv2
        fg = tuple(int(c) for c in tb.get_font_colors()[0])
        if max(fg) >= 100 and max(fg) - min(fg) >= 60:
            return None                  # the engine already saw a colour
        o8 = np.asarray(original_img)[..., :3].astype(np.uint8)
        H, W = o8.shape[:2]
        dark_n, cols, darks = 0, [], []
        for p in tb.lines:
            p = np.asarray(p).reshape(-1, 2)
            x1, y1 = max(0, int(p[:, 0].min())), max(0, int(p[:, 1].min()))
            x2, y2 = min(W, int(p[:, 0].max())), min(H, int(p[:, 1].max()))
            sub = np.ascontiguousarray(o8[y1:y2, x1:x2])
            if sub.size == 0:
                continue
            hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
            g = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
            dk = _dark(hsv, g)
            cl = (hsv[..., 1] > 110) & (hsv[..., 2] > 60) & ~dk
            dark_n += int(dk.sum())
            cols.append(sub[cl])
            darks.append(sub[dk])
        cols = np.concatenate(cols) if cols else np.zeros((0, 3))
        darks = np.concatenate(darks) if darks else np.zeros((0, 3))
        if (max(fg) - min(fg) < 40 and 70 <= sum(fg) / 3.0 <= 200
                and len(darks) >= 30 and len(darks) >= 1.5 * len(cols)):
            # a mid GREY for black letters (book 2 p8: (126,126,126) for
            # ink of (23,23,23) - the English came out washed-out grey).
            # Real grey lettering is not "dark" ink and never gets here.
            d = np.median(darks.astype(np.float32), axis=0)
            if d.max() < 80:
                return tuple(int(v) for v in d)
        if len(cols) < 30 or len(cols) < 1.5 * dark_n:
            return None
        return tuple(int(v) for v in np.median(cols.astype(np.float32), axis=0))
    except Exception:
        return None


def _region_from_textblock(tb, page_img=None, original_img=None, mode="flood"):
    """Convert one engine TextBlock into our plain Region.

    `page_img` is the INPAINTED page - that is what we measure balloons on.
    """
    x1, y1, x2, y2 = (int(v) for v in tb.xyxy)
    try:
        fg, bg = tb.get_font_colors()
        fg = tuple(int(c) for c in fg)
        bg = tuple(int(c) for c in bg)
        if original_img is not None and min(fg) >= 150 and max(fg) - min(fg) < 110:
            # the colour model reported a washed-out tint of the letters
            # (247,184,216 for strong pink, book 2 p12); take the ink itself
            try:
                ink = _line_colour(np.asarray(original_img)[..., :3].astype(np.uint8),
                                   (x1, y1, x2, y2))
                # white letters on a black banner: the dark there is the ground
                ground = ink is not None and max(abs(int(a) - int(b)) for a, b in zip(ink, bg)) < 60
                if ink is not None and not ground and (ink.max() - ink.min() > 60
                                        or (min(fg) >= 200 and ink.max() < 110)):
                    # (the second: near-WHITE reported for thin black
                    # handwriting, book 1 p16 - the English was invisible)
                    fg = tuple(int(v) for v in ink)
                    bg = (255, 255, 255)
            except Exception:
                pass
        if getattr(tb, "_mt_fg", None):            # the ink itself, see _true_ink
            fg = tuple(int(c) for c in tb._mt_fg)
            bg = (255, 255, 255)
    except Exception:
        fg, bg = (0, 0, 0), (255, 255, 255)

    found = None
    if mode == "engine":
        if original_img is not None:
            found = _engine_balloon(tb, original_img)
    elif mode != "off":
        if page_img is not None:
            try:
                found = measure_balloon(page_img, (x1, y1, x2, y2))
            except Exception:
                found = None
    balloon_box, balloon_area = found if found else (None, None)
    safe = None
    if page_img is not None:
        # Measured ALWAYS, not just when no balloon was found. A balloon
        # scoring below the trust threshold used to leave us with neither
        # piece of evidence, and growth fell back to a flat multiple of the
        # Japanese box - the loosest option, chosen exactly when we were
        # least sure. It is a cheap row/column scan.
        safe = safe_rect(page_img, (x1, y1, x2, y2))

    return Region(
        text=getattr(tb, "translation", "") or "",
        japanese=getattr(tb, "text", "") or "",
        box=(x1, y1, x2, y2),
        font_size=max(1, int(getattr(tb, "font_size", 20) or 20)),
        balloon_box=balloon_box,
        balloon_area=balloon_area,
        fg=fg, bg=bg,
        angle=float(getattr(tb, "angle", 0.0) or 0.0),
        safe_box=safe,
    )


_DUMP_STARTED = False
PAGE_NAME = ""          # the page being lettered, as its file is called (mtengine/run.py says it)


def dump_page(folder, img_inpainted, text_regions, regions, sounds=()):
    """Save what manual editing needs: the erased page + every region.

    With these two files a page can be re-lettered in about a second with
    no GPU, no models and no translator - so a human can correct the
    wording and see the result immediately instead of re-running a 24 s
    pipeline for every wording change.
    """
    global _DUMP_STARTED
    try:
        # Clear the previous run's pages when THIS run produces its first
        # one - never before. A crashed or stopped run then leaves the last
        # good set intact instead of deleting it on the way in.
        # MT_TS_DUMP_GOES_ON: the engine was started again in the middle of a run (the
        # graphics card ran full), and the pages before that are still wanted.
        if not _DUMP_STARTED:
            _DUMP_STARTED = True
            if os.path.isdir(folder) and not _flag("MT_TS_DUMP_GOES_ON", "0"):
                import shutil as _sh
                _sh.rmtree(folder, ignore_errors=True)
        os.makedirs(folder, exist_ok=True)
        n = len([f for f in os.listdir(folder) if f.endswith(".json")])
        stem = os.path.join(folder, "page%02d" % (n + 1))
        Image.fromarray(np.asarray(img_inpainted).astype("uint8"),
                        "RGB").save(stem + ".png")
        import json
        out = []
        # from OUR regions, not zipped with the engine's blocks: one block
        # can become several speeches (split_sections)
        for k, r in enumerate(regions):
            hearts = []
            for i, (px, x, y) in enumerate(r.hearts):
                name = "%s.heart%02d_%d.png" % (os.path.basename(stem), k + 1, i + 1)
                Image.fromarray(px, "RGBA").save(os.path.join(folder, name))
                hearts.append({"file": name, "at": [int(x), int(y)]})
            out.append({
                "hearts": hearts,
                "box": list(r.box),
                "font_size": r.font_size,
                "fg": list(r.fg), "bg": list(r.bg),
                "japanese": r.japanese or "",
                "english": r.text or "",
                "deco": list(r.deco_box) if r.deco_box else None,
                "section": bool(getattr(r, "section", False)),
                "nomerge": bool(getattr(r, "nomerge", False)),
                "lines": getattr(r, "line_boxes", None),
                "group": (str(getattr(r, "section_group", "")) or None)
                if getattr(r, "section_group", None) is not None else None,
            })
        # Sounds left as drawn: still on the page, each with a patch of the
        # page without it, used only once the user gives it English.
        for i, d in enumerate(sounds or ()):
            if d.get("patch") is None:
                continue
            x, y, px, m = d["patch"]
            name = "%s.sound%02d.png" % (os.path.basename(stem), i + 1)
            Image.fromarray(np.dstack([px[..., :3], m]).astype("uint8"), "RGBA").save(os.path.join(folder, name))
            out.append({
                "box": [int(v) for v in d["box"]], "font_size": int(d["size"]),
                "fg": [int(v) for v in d["fg"]], "bg": [int(v) for v in d["bg"]],
                "japanese": d["text"], "english": "", "deco": None,
                "section": False, "nomerge": True, "lines": None, "group": None,
                "sound": name, "at": [int(x), int(y)],
            })
        with open(stem + ".json", "w", encoding="utf-8") as f:
            json.dump({"page": os.path.basename(stem) + ".png", "name": PAGE_NAME,
                       "regions": out}, f, ensure_ascii=False, indent=2)
        return stem + ".json"
    except Exception as e:                      # never break a translation
        _say("[mt_typeset] could not save the manual-edit data (%s)" % e)


def _dump_texts(path, changed):
    """The Manual window shows what stands on the page: the shorter sounds too."""
    import json
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for r, was in changed:
            for d in data["regions"]:
                if d["english"] == was and list(d["box"]) == [int(v) for v in r.box]:
                    d["english"] = r.text
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        _say("[mt_typeset] could not save the manual-edit data (%s)" % e)


def _container(r, gray):
    """The shape a region is lettered into: (mask, x0, y0) or None."""
    if getattr(r, "shape_mask", None) is not None:
        return _open_shape(r)
    if getattr(r, "outside", False):
        pm = paper_mask(gray, r.box)
        if pm is not None:
            m, ox, oy = pm
            ys, xs = np.nonzero(m)
            if not len(xs):
                return None
            bw, bh = r.box[2] - r.box[0], r.box[3] - r.box[1]
            if (xs.max() - xs.min()) * (ys.max() - ys.min()) <= 4.0 * max(1, bw * bh):
                x0, y0 = int(xs.min()), int(ys.min())
                return (m[y0:ys.max() + 1, x0:xs.max() + 1], ox + x0, oy + y0)
        # no paper of its own to find: a see-through text box is screentone
        # inside and out, framed by a thin white line (2026-10-29). Its own
        # spot - the same a little-wider footprint typeset_page uses
        bw, bh = r.box[2] - r.box[0], r.box[3] - r.box[1]
        H, W = gray.shape[:2]
        x1, y1 = max(0, int(r.box[0] - 0.15 * bw)), max(0, int(r.box[1] - 0.05 * bh))
        x2, y2 = min(W, int(r.box[2] + 0.15 * bw)), min(H, int(r.box[3] + 0.05 * bh))
        if x2 > x1 and y2 > y1:
            return (np.ones((y2 - y1, x2 - x1), bool), x1, y1)
    return None


def _vertical_units(word):
    """A word as letters one under another; punctuation rides on the letter
    before it ("STOP!" -> S T O P!, "DON'T" -> D O N' T)."""
    units = []
    for ch in word:
        if ch.isalnum() or not units:
            units.append(ch)
        else:
            units[-1] += ch
    return units


def vertical_layout(words, size, avail_w, avail_h, load_font, measure):
    """Columns of stacked letters, filled top to bottom, then right to left.

    Returns (columns, col_w, col_gap, cell_h, letter_gap, word_gap, block_w,
    block_h) or None when the words do not fit at this size. A column holds
    whole words; only a word too tall for any column runs on into the next.
    """
    f = load_font(size)
    cell_h = max(1, measure("H", f)[1])
    letter_gap = max(1, int(size * _STACK_GAP))
    word_gap = max(2, int(size * 0.45))
    col_gap = max(2, int(size * 0.35))
    col_w = 0
    for w in words:
        for u in _vertical_units(w):
            col_w = max(col_w, measure(u, f)[0])
    pitch = cell_h + letter_gap
    cols, cur, used = [], [], 0          # a column: list of words (unit lists)
    for w in words:
        units = _vertical_units(w)
        need = len(units) * pitch - letter_gap
        extra = (word_gap + letter_gap) if cur else 0
        if cur and used + extra + need > avail_h:
            cols.append(cur)
            cur, used, extra = [], 0, 0
        while need > avail_h:            # one word taller than a column
            take = max(1, int((avail_h + letter_gap) // pitch))
            text = "".join(units)
            if take >= 3 and not _scream(text):      # at a syllable, with its hyphen
                k = _cut_word(text, None, take, lambda s, _f: (len(_vertical_units(s)), 1))
                if k:
                    if cur:
                        cols.append(cur)
                        cur, used = [], 0
                    cols.append([_vertical_units(text[:k] + "-")])
                    units = _vertical_units(text[k:])
                    need, extra = len(units) * pitch - letter_gap, 0
                    continue
            if cur:
                cols.append(cur)
                cur, used = [], 0
            cols.append([units[:take]])
            units = units[take:]
            need = len(units) * pitch - letter_gap
            extra = 0
        if units:
            cur.append(units)
            used += extra + need
    if cur:
        cols.append(cur)

    def col_h(c):
        n = sum(len(u) for u in c)
        return n * pitch - letter_gap + (len(c) - 1) * (word_gap + letter_gap)
    if not cols:
        return None
    block_w = len(cols) * col_w + (len(cols) - 1) * col_gap
    block_h = max(col_h(c) for c in cols)
    if block_w > avail_w or block_h > avail_h:
        return None
    return cols, col_w, col_gap, cell_h, letter_gap, word_gap, block_w, block_h


def shorten_sounds(img, regions, font_path, kw, original=None):
    """Gasps in bubbles of 25-40 px: HAH! is four signs for the one and a half of
    the Japanese, and stood there at 8 px (a third of all texts of one book,
    2026-12-23). Below the minimum size the same sound is written shorter, when
    that makes it at least 20% bigger (the user's rule for parted words).
    Returns [(region, old text)]. MT_TS_SHORT_SOUNDS=0 turns it off."""
    floor, changed = int(kw.get("min_font") or 16), []
    if not _flag("MT_TS_SHORT_SOUNDS", "1") or kw.get("fixed_size", 0) > 0:
        return changed
    kw_dry = {k: v for k, v in kw.items() if k != "original"}

    def size():                                  # as drawn, in lines or stacked
        stacked, rep = {}, []
        letter_vertical(img, [r], font_path, kw, original=original, sizes=stacked)
        if stacked:
            return stacked[id(r)]
        typeset_page(img, [r], font_path, report=rep, _dry=True, original=original, **kw_dry)
        return rep[0][2] if rep else 0
    for r in regions:
        words, was = mt_moans.shorter(r.text), r.text
        least, gain = 1.25 * floor, 1.1          # a sound loses nothing by a letter less: MM at 20 px, not MMH at 16
        if words and words[-1][:1] != was.strip()[:1].upper():
            least, gain = floor, 1.2             # another word, SQUEEZE -> PRESS: only where it cannot be read
        if not words:                            # speech: only where it is truly tiny
            words, least, gain = mt_moans.said_shorter(r.text), 0.75 * floor, 1.2
        try:
            first = size() if words else 0
            best = (first, was)
            for word in words if 0 < first < least else ():
                r.text = word
                best = max(best, (size(), word), key=lambda b: b[0])
                if best[0] >= least:
                    break
            r.text = best[1] if best[0] >= max(gain * first, first + (2 if gain > 1.1 else 1)) else was
        except Exception:
            r.text = was
        if r.text != was:
            changed.append((r, was))
            if _flag("MT_TS_DEBUG", "1"):
                _say("[mt_typeset] written shorter: %s -> %s (%d px instead of %d)" % (was, r.text, best[0], first))
    return changed


def letter_titles(img, regions, font_path, kw):
    """A whole title set as one very long column (a contents page: 22 x 560 px), in
    ordinary lines from its top, using the empty paper beside it.

    Letters under one another cannot be read there: 60 of them, or CH / AP / TE / R
    (2026-12-23). Only as far as the paper is empty from top to bottom, the same on
    both sides, and not past the middle to the next text. No word is cut. Returns
    (img, regions still to letter). MT_TS_WIDEN=0 turns it off."""
    if not _flag("MT_TS_WIDEN", "1") or kw.get("fixed_size", 0) > 0:
        return img, regions
    gray = _to_gray(np.asarray(img))
    H, W = gray.shape
    load_font = _pick_font(font_path)
    measure = _make_measure(ImageDraw.Draw(Image.new("L", (1, 1))))
    keep, done = [], []

    def lay(parts, size, wide, high):
        font, lines = load_font(size), []
        for k, part in enumerate(parts):
            ls, cut = _wrap(part, font, wide, measure)
            if cut or any(measure(l, font)[0] > wide for l in ls) or len(parts) > 1 and not k and len(ls) > 1:
                return None                              # CHAPTER 3 stays on one line
            lines += ls
        gap = max(2, int(0.35 * size))
        return (size, lines, gap) if _block_size(lines, font, measure, gap)[1] <= high else None

    for r in regions:
        pick = None
        try:
            x1, y1, x2, y2 = (int(v) for v in r.box)
            w, h = x2 - x1, y2 - y1
            text = clean_text(r.text or "")
            text = text.upper() if kw.get("uppercase", True) else text
            if w >= 6 and h >= 11 * w and len(text.split()) >= 5 and not r.hearts:
                strip = gray[max(0, y1):y2].astype(np.float32)
                paper = float(np.median(strip[:, max(0, x1):x2]))
                empty = (np.abs(strip - paper) > 40).sum(0) == 0
                room = int(1.8 * w)
                for o in regions:
                    a1, b1, a2, b2 = (int(v) for v in o.box)
                    if o is not r and b2 > y1 and b1 < y2 and (a2 <= x1 or a1 >= x2):
                        room = min(room, max(x1 - a2, a1 - x2) // 2 - 2)
                free = 0
                while (free < room and x1 - free - 1 >= 4 and x2 + free < W - 4
                       and empty[x1 - free - 1] and empty[x2 + free]):
                    free += 1
                head = re.match(r"(\S+ \d+) ?[-\u2013\u2014\u2500:]+ ?(?=\S)", text)
                parts = [head.group(1), text[head.end():]] if head else [text]
                if empty[x1:x2].mean() > 0.9:
                    pick = next((q for q in (lay(parts, z, w + 2 * free, h) for z in range(
                        int(min(1.2 * w, 0.03 * H)), 8, -1)) if q), None)
        except Exception as e:
            if _flag("MT_TS_DEBUG", "1"):
                _say("[mt_typeset]   title skipped (%s)" % e)
        if pick:
            done.append((r, pick, (parts, w + 2 * free, h)))
        else:
            keep.append(r)
    # A tall speech or narration has the same shape (three of them in one book were taken for
    # titles, 2026-12-24): only a list with a numbered chapter in it is a contents page.
    if not any(len(a[0]) > 1 for _r, _q, a in done):
        return img, regions
    least = min(q[0] for _r, q, _a in done)              # one list, one letter size
    done = [(r, lay(a[0], least, *a[1:]) or q) for r, q, a in done]
    page = Image.fromarray(np.asarray(img).astype("uint8"), "RGB")
    draw = ImageDraw.Draw(page)
    for r, (size, lines, gap) in done:
        font, y = load_font(size), float(r.box[1])
        mid, half = (r.box[0] + r.box[2]) / 2.0, 0.0
        for ln in lines:
            x0, y0, x1_, y1_ = draw.textbbox((0, 0), ln, font=font)
            draw.text((mid - (x0 + x1_) / 2.0, y - y0), ln, font=font, fill=r.fg,
                      stroke_width=stroke_for(size, kw.get("outline", True)), stroke_fill=r.bg)
            y, half = y + y1_ - y0 + gap, max(half, (x1_ - x0) / 2.0)
        r.drawn_box = (mid - half, r.box[1], mid + half, y - gap)
        r.title = True
        if _flag("MT_TS_DEBUG", "1"):
            _say("[mt_typeset]   title in a %dx%d column: %d px, %d lines: %r"
                 % (r.box[2] - r.box[0], r.box[3] - r.box[1], size, len(lines), " ".join(lines)[:40]))
    return np.array(page), keep


def letter_vertical(img, regions, font_path, kw, original=None, sizes=None):
    """Letter a tall, thin box's English UPRIGHT, one letter under another.

    Vertical Japanese leaves boxes one column wide: the grey text boxes of
    2026-10-29 were 42-49 px across, and "YOUR DICK." came out at 11 px in
    one, "I CUM~" at 14 - no line of English fits a 42 px column at a
    readable size. Like the stacked "STOP!" and "LIKE," the reader liked
    (2026-10-29), the letters go top to bottom; words follow one another
    down the column and on into the next column to the LEFT, the way the
    Japanese reads ("I LOVE YOU": I at the top right, YOU at the bottom
    left). Turning the line sideways was tried first and rejected. Used
    only when ordinary lines fall below the minimum size and the stacked
    letters are clearly bigger. Returns (img, regions still to letter as
    lines). MT_TS_VERTICAL=0 turns it off.
    """
    if not _flag("MT_TS_VERTICAL", "1") or kw.get("fixed_size", 0) > 0:
        return img, regions
    img = np.array(np.asarray(img), copy=True)
    gray = _to_gray(img)
    floor = int(kw.get("min_font") or 20)
    fill = float(kw.get("fill") or 0.9)
    outline = kw.get("outline", True)
    kw_dry = {k: v for k, v in kw.items() if k != "original"}
    load_font = _pick_font(font_path)
    measure = _make_measure(ImageDraw.Draw(Image.new("L", (1, 1))))
    keep, done = [], []
    for r in regions:
        try:
            cont = _container(r, gray)
            text = clean_text(r.text or "")
            if kw.get("uppercase", True):
                text = text.upper()
            words = text.split()
            if cont is None or not words:
                keep.append(r)
                continue
            m, ox, oy = cont
            mh, mw = m.shape
            if mh < 2.2 * mw:
                keep.append(r)
                continue
            rep = []
            typeset_page(img, [r], font_path, report=rep, _dry=True, original=original, **kw_dry)
            up = rep[0][2] if rep else 0
            if up >= floor:
                keep.append(r)
                continue
            # the container's open middle: columns mostly paper, and the
            # rows where those columns are paper
            xs = np.nonzero(m.mean(axis=0) > 0.6)[0]
            if not len(xs):
                keep.append(r)
                continue
            rows = np.nonzero(m[:, xs].mean(axis=1) > 0.6)[0]
            if not len(rows):
                keep.append(r)
                continue
            cx0, cx1 = ox + int(xs.min()), ox + int(xs.max()) + 1
            cy0, cy1 = oy + int(rows.min()), oy + int(rows.max()) + 1
            pick = None

            def shrink(s_):                      # the row of hearts stays inside too
                return min(1.0, (cx1 - cx0 - 4) / float(_heart_row(r.hearts, s_)[0]))

            def below(s_):                       # hearts stand under the column
                return sum(_heart_row(r.hearts, s_, shrink(s_))[1:3]) if r.hearts else 0
            lo, hi = 6, int(max(6, min(cx1 - cx0, (cy1 - cy0) / 2)))
            while lo <= hi:
                s = (lo + hi) // 2
                # across, only the outline and a hair: the box IS one
                # column, and the usual fill margin left "BUT DON'T STOP."
                # (52 px box) no room for a second column
                side = 2 * (stroke_for(s, outline) + 2)
                lay = vertical_layout(words, s, (cx1 - cx0) - side,
                                      (cy1 - cy0) * fill - 2 * _air(s, outline) - below(s),
                                      load_font, measure)
                if lay:
                    pick, lo = (s, lay), s + 1
                else:
                    hi = s - 1
            # one word in two columns (SERIOU- / SLY., page 72) is hard to read: in one, when its
            # letters stay near that size. Outside the bubbles it may use the whole height
            if pick is not None and len(words) == 1 and len(pick[1][0]) > 1:
                tall = (cy1 - cy0) * (1.0 if getattr(r, "outside", False) else fill)
                for s in range(pick[0], int(0.65 * pick[0]), -1):
                    lay = vertical_layout(words, s, (cx1 - cx0) - 2 * (stroke_for(s, outline) + 2),
                                          tall - below(s), load_font, measure)
                    if lay and len(lay[0]) == 1:
                        pick = (s, lay)
                        break
            # a whole sentence stacked in three columns is a puzzle, not a page
            # (2026-12-21): only for short text, or when lines are unreadable
            if pick is not None and len(pick[1][0]) > 2 and len(text) > 20 and up >= 12:
                pick = None
            if pick is None or pick[0] < max(up * 1.3, up + 4):
                keep.append(r)
                continue
            r.heart_scale = shrink(pick[0]) if r.hearts else 1.0
            if sizes is not None:                # only asked how big it would be
                sizes[id(r)] = pick[0]
                continue
            done.append((r, pick, ((cx0 + cx1) / 2.0, (cy0 + cy1 - below(pick[0])) / 2.0), up))
        except Exception as e:
            if _flag("MT_TS_DEBUG", "1"):
                _say("[mt_typeset]   vertical skipped (%s)" % e)
            keep.append(r)
    if not done:
        return img, keep
    page = Image.fromarray(img.astype("uint8"), "RGB")
    draw = ImageDraw.Draw(page)
    for r, (size, lay), (mx, my), up in done:
        cols, col_w, col_gap, cell_h, letter_gap, word_gap, bw, bh = lay
        font = load_font(size)
        stroke = stroke_for(size, outline)
        x_right = mx + bw / 2.0
        top = my - bh / 2.0
        for ci, col in enumerate(cols):            # first column on the right
            ccx = x_right - col_w / 2.0 - ci * (col_w + col_gap)
            y = top
            for wi, units in enumerate(col):
                if wi:
                    y += word_gap + letter_gap
                for ui, u in enumerate(units):
                    if ui:
                        y += letter_gap
                    # one baseline per letter cell, centred across the column
                    draw.text((ccx, y + cell_h), u, font=font, anchor="ms",
                              fill=r.fg, stroke_width=stroke, stroke_fill=r.bg)
                    y += cell_h
        r.drawn_box = (x_right - bw, top, x_right, top + bh)
        if r.hearts:
            _draw_hearts(page, r.hearts, size, mx, top + bh + _heart_row(r.hearts, size)[2], r.heart_scale)
        if _flag("MT_TS_DEBUG", "1"):
            _say("[mt_typeset]   vertical in a %dx%d box: %d px instead of %d, %d column(s): %r"
                 % (r.box[2] - r.box[0], r.box[3] - r.box[1], size, up, len(cols),
                    clean_text(r.text)[:40]))
    return np.array(page), keep


def render_regions(page_png, regions_json, font_path, out_png, **opts):
    """Re-letter a page from the saved data, with edited text.

    This is the manual-editing path: no engine, no models, no network.
    """
    import json
    with open(regions_json, encoding="utf-8") as f:
        data = json.load(f)
    img = np.array(Image.open(page_png).convert("RGB"))
    # a drawn sound without English stays as drawn; with it, it is erased
    data["regions"] = [r for r in data["regions"]
                       if not r.get("sound") or (r.get("english") or "").strip()]
    for r in data["regions"]:
        if r.get("sound"):
            p = np.array(Image.open(os.path.join(os.path.dirname(regions_json), r["sound"])).convert("RGBA"))
            x, y = r["at"]
            part = img[y:y + p.shape[0], x:x + p.shape[1]]
            hit = p[..., 3] >= 127
            part[hit] = p[..., :3][hit]
    regs = [Region(text=r.get("english", ""), box=r["box"],
                   japanese=r.get("japanese", ""),
                   font_size=r.get("font_size", 20),
                   fg=tuple(r.get("fg", (0, 0, 0))),
                   bg=tuple(r.get("bg", (255, 255, 255))))
            for r in data["regions"]]
    for r, raw in zip(regs, data["regions"]):
        if raw.get("deco"):
            r.deco_box = tuple(int(v) for v in raw["deco"])
        for h in raw.get("hearts") or []:
            try:
                px = np.array(Image.open(os.path.join(os.path.dirname(regions_json), h["file"])).convert("RGBA"))
                r.hearts.append((px, int(h["at"][0]), int(h["at"][1])))
            except Exception as e:
                _say("[mt_typeset] a saved heart could not be read (%s)" % e)
        r.section = bool(raw.get("section"))
        r.nomerge = bool(raw.get("nomerge"))
        if raw.get("sound"):
            r.outside = True
        if raw.get("group"):
            r.section_group = raw["group"]
        got = None
        try:
            got = measure_balloon(img, r.box)
        except Exception:
            pass
        if got:
            r.balloon_box, r.balloon_area = got
        # same ceiling on growth the automatic path uses, so a manual
        # edit places text exactly where a normal run would
        r.safe_box = safe_rect(img, r.box)
    merge_fragments(regs, img)
    repair_merged_balloons(regs)
    img, regs = letter_titles(img, regs, font_path, opts)
    out = typeset_page(img, regs, font_path, **opts) if regs else img
    Image.fromarray(out).save(out_png)
    return out_png


_CJK = re.compile(r"[぀-ヿ㐀-鿿ｦ-ﾟ]")


def cut_words(text, lines):
    """Words of `text` that run on in the next line without a hyphen ("ENHANC / EMENT").
    A stack of single letters, and a scream, are meant to be like that."""
    lines = [str(l).strip() for l in lines or [] if str(l).strip()]
    if not lines or max(len(l) for l in lines) <= 3:
        return []
    whole, out = set(text.split()), []
    for a, b in zip(lines, lines[1:]):
        word = a.split()[-1] + b.split()[0]
        if len(word) >= 4 and a[-1].isalpha() and b[0].isalpha() and not _scream(word) and any(
                word in w and a.split()[-1] not in whole for w in whole):
            out.append(word)
    return out


def page_check(before, after, regions, report, bub=None, original=None,
               skipped=(), min_font=0):
    """What a reader should look at on this page, as short notes.

    Problems used to surface only when a whole book was read (2026-10-29:
    "I run a new manga and a new problem pops up"). Each finished page is
    checked for the things that went wrong before, and the app lists the
    flagged pages at the end of the run:
      - English that is still Japanese, or empty
      - lettering below the minimum size
      - ink past the bubble or box it was lettered into
      - a bubble the models found with Japanese still in it, or emptied
        with nothing lettered back
    """
    notes = []
    try:
        before = np.asarray(before)
        after = np.asarray(after)
        drawn = report or []
        for r, text, size, lines, conf in drawn:
            t = clean_text(r.text or "")
            if not text or _CJK.search(r.text or ""):
                notes.append("not translated: %r" % (t or (r.japanese or ""))[:40])
            elif min_font and size < 0.8 * min_font:
                # a px or two under the minimum is the fitter doing its job
                notes.append("small text (%d px, minimum %d): %r" % (size, min_font, t[:40]))
            if text and cut_words(text, lines):
                notes.append("word cut without a hyphen: %r" % cut_words(text, lines)[0][:40])
        # ink past its container
        if before.shape == after.shape:
            ink = np.abs(after.astype(np.int16) - before.astype(np.int16)).max(axis=2) > 40
            gray = _to_gray(before)
            H, W = ink.shape
            for r in regions:
                db = getattr(r, "drawn_box", None)
                if db is None or getattr(r, "title", False):
                    continue
                cont = _container(r, gray)
                if cont is None:
                    continue
                m, ox, oy = cont
                p = 12
                x1, y1 = max(0, int(db[0]) - p), max(0, int(db[1]) - p)
                x2, y2 = min(W, int(db[2]) + p), min(H, int(db[3]) + p)
                if x2 <= x1 or y2 <= y1:
                    continue
                win = ink[y1:y2, x1:x2].copy()
                for o in regions:                 # a neighbour's own lettering
                    ob = getattr(o, "drawn_box", None)
                    if o is r or ob is None:
                        continue
                    a1, b1 = max(x1, int(ob[0]) - 4), max(y1, int(ob[1]) - 4)
                    a2, b2 = min(x2, int(ob[2]) + 4), min(y2, int(ob[3]) + 4)
                    if a2 > a1 and b2 > b1:
                        win[b1 - y1:b2 - y1, a1 - x1:a2 - x1] = False
                total = int(win.sum())
                if total < 30:
                    continue
                inside = np.zeros_like(win)
                mh, mw = m.shape
                ix1, iy1 = max(x1, ox), max(y1, oy)
                ix2, iy2 = min(x2, ox + mw), min(y2, oy + mh)
                if ix2 > ix1 and iy2 > iy1:
                    inside[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] = \
                        m[iy1 - oy:iy2 - oy, ix1 - ox:ix2 - ox]
                out = int((win & ~inside).sum())
                if out > max(40, 0.04 * total):
                    notes.append("spills past its bubble/box (%d%% of the ink): %r"
                                 % (100 * out // total, clean_text(r.text or "")[:40]))
        # bubbles left with Japanese, or emptied
        if bub is not None and original is not None:
            import mt_bubbles
            og = _to_gray(np.asarray(original))
            eg = _to_gray(before)
            boxes = [tuple(r.box) for r in regions]
            left, emptied, kept = [], [], []
            for bb in bub.get("bubbles", []):
                m, x0, y0, box = bb[0], bb[1], bb[2], bb[3]
                if any(mt_bubbles._cover(b, bb) > 0.3 for b in boxes):
                    continue
                if any(mt_bubbles._cover(b, bb) > 0.3 for b in skipped):
                    kept.append(tuple(int(v) for v in box))
                    continue
                k = max(3, int(0.08 * min(m.shape)))
                core = m.astype(np.uint8)
                try:
                    import cv2
                    core = cv2.erode(core, np.ones((k, k), np.uint8))
                except Exception:
                    pass
                core = core > 0
                n = int(core.sum())
                if n < 400:
                    continue
                mh, mw = m.shape
                o_ink = float((og[y0:y0 + mh, x0:x0 + mw] < 110)[core].mean())
                e_ink = float((eg[y0:y0 + mh, x0:x0 + mw] < 110)[core].mean())
                if o_ink < 0.02:
                    continue                      # an empty bubble in the original too
                where = tuple(int(v) for v in box)
                if e_ink >= 0.6 * o_ink:
                    left.append(where)
                elif e_ink < 0.3 * o_ink:
                    emptied.append(where)

            def _at(bs):
                more = " ..." if len(bs) > 4 else ""
                return ", ".join("(%d,%d)" % (b[0], b[1]) for b in bs[:4]) + more
            if left:
                notes.append("%d bubble(s) still in Japanese - the text detector never "
                             "read them, often small moans/sounds: at %s"
                             % (len(left), _at(left)))
            if emptied:
                notes.append("%d bubble(s) erased but left blank: at %s"
                             % (len(emptied), _at(emptied)))
            if kept:
                notes.append("%d bubble(s) left in Japanese on purpose (sound effect "
                             "or unsure read): at %s" % (len(kept), _at(kept)))
    except Exception as e:
        notes.append("check failed (%s)" % e)
    return notes


def _report_check(notes):
    """One [check] line per note - the app collects them per page."""
    if not _flag("MT_TS_CHECK", "1"):
        return
    if not notes:
        _say("[check] page OK")
    for n in notes:
        _say("[check] %s" % n)


def render_from_engine(img_inpainted, text_regions, font_path,
                       original_img=None, sounds=(), **opts):
    """Entry point used by the engine patch.

    img_inpainted : RGB numpy array with the original text already erased
    text_regions  : list of engine TextBlock objects
    Returns an RGB numpy array. Never raises - the caller falls back.
    """
    mode = str(os.environ.get("MT_TS_BALLOON", "flood")).lower()
    _skip = []
    # THE REAL BUBBLES (mt_bubbles, 2026-10-28) instead of guessing them back
    # from the erased page. Text in no bubble is lettered IN ITS OWN SPOT:
    # its own closed box when it has one, else where the Japanese was -
    # never grown across the art (p15 "IT'S OKAY, DON'T HOLD BACK..." at
    # 66 px). Leaving it as drawn (MT_TS_OUTSIDE=keep) was the default for
    # one day and left whole books of dialogue in Japanese: grey rectangular
    # text boxes are not speech bubbles to the models (2026-10-29, ~150
    # pieces in 37 pages).
    _bub = None
    if original_img is not None and _flag("MT_TS_BUBBLES", "1"):
        try:
            import mt_bubbles
            _bub = mt_bubbles.detect(original_img)
        except Exception:
            _bub = None
        if _bub is not None:
            if _flag("MT_TS_DEBUG", "1"):
                _say("[mt_typeset] bubbles found: %d" % len(_bub["bubbles"]))
            _letter_out = str(os.environ.get("MT_TS_OUTSIDE", "letter")).lower() != "keep"
            _keep_tb = []
            for tb in text_regions or []:
                try:
                    _bx = tuple(int(v) for v in tb.xyxy)
                except Exception:
                    _keep_tb.append(tb)
                    continue
                if mt_bubbles.is_free_text(_bx, _bub):
                    if _letter_out:
                        tb._mt_outside = True
                        _keep_tb.append(tb)
                    else:
                        _skip.append(_bx)
                        if _flag("MT_TS_DEBUG", "1"):
                            _say("[mt_typeset] left as drawn (not in a bubble): %r"
                                 % (getattr(tb, "text", "") or "")[:30])
                    continue
                _keep_tb.append(tb)
            text_regions = _keep_tb
    # NEVER A BLANK BUBBLE (2026-12-20). When the translator hands back text
    # this font cannot draw at all - typically the Japanese itself (Google
    # returned "好きです" unchanged) - or nothing, the region used to be
    # erased first and found empty later, leaving a white hole. Decide it
    # HERE, before the eraser, and leave the original lettering in place:
    # untranslated is better than missing. Upstream's renderer never blanks
    # a bubble either.
    if original_img is not None and _flag("MT_TS_KEEP_UNDRAWABLE", "1"):
        try:
            _gf = _make_glyph_filter(font_path)
            _kt = []
            for tb in text_regions or []:
                _tr = (getattr(tb, "translation", "") or "").strip()
                if (getattr(tb, "text", "") or "").strip() and \
                        not _gf(clean_text(_tr)).strip():
                    _skip.append(tuple(int(v) for v in tb.xyxy))
                    _say("[mt_typeset] left as drawn (no drawable translation): %r -> %r"
                         % ((getattr(tb, "text", "") or "")[:20], _tr[:20]))
                    continue
                _kt.append(tb)
            text_regions = _kt
        except Exception as _e:
            _say("[mt_typeset] undrawable check skipped (%s)" % _e)
    if original_img is not None and _flag("MT_TS_SKIP_UNSURE", "1"):
        keep = []
        for tb in text_regions or []:
            if uncertain_region(tb, original_img):
                try:
                    _skip.append(tuple(int(v) for v in tb.xyxy))
                    if _flag("MT_TS_DEBUG", "1"):
                        _say("[mt_typeset] left as drawn (reader unsure, %.2f): %r"
                             % (float(getattr(tb, "_mt_prob", getattr(tb, "prob", 0))), (getattr(tb, "text", "") or "")[:30]))
                    continue
                except Exception:
                    pass
            keep.append(tb)
        text_regions = keep
    if original_img is not None:
        for tb in text_regions or []:
            if getattr(tb, "_mt_fg", None):
                continue
            c_ = _true_ink(tb, original_img)
            if c_ is not None:
                tb._mt_fg = c_
    if original_img is not None and _flag("MT_TS_LINEART", "1"):
        # BEFORE any measuring: undo the eraser everywhere but the letters
        _blocks = []
        for tb in text_regions or []:
            try:
                cols = list(tb.get_font_colors())
            except Exception:
                cols = []
            if getattr(tb, "_mt_fg", None):
                cols = [tuple(tb._mt_fg)]
            lb = []
            try:
                for p in tb.lines:
                    p = np.asarray(p).reshape(-1, 2)
                    lb.append((int(p[:, 0].min()), int(p[:, 1].min()),
                               int(p[:, 0].max()), int(p[:, 1].max())))
            except Exception:
                try:
                    lb = [tuple(int(v) for v in tb.xyxy)]
                except Exception:
                    lb = []
            _blocks.append((lb, cols, int(getattr(tb, "font_size", 30) or 30)))
        _pad = []
        for x1, y1, x2, y2 in _skip:
            m_ = int(0.25 * max(8, min(x2 - x1, y2 - y1)))
            _pad.append((x1 - m_, y1 - m_, x2 + m_, y2 + m_))
        _erased = np.asarray(img_inpainted)
        img_inpainted, _px = erase_letters_only(img_inpainted, original_img, _blocks, _pad)
        img_inpainted = _only_letters(
            img_inpainted, original_img,
            next((t._mt_letters for t in text_regions or [] if getattr(t, "_mt_letters", None) is not None), None),
            _blocks, _erased)
        # Inside a found bubble the engine's page stands as it is. The step above
        # took the paper's colour from round a small bubble and filled the letters
        # with that grey; it is meant for text whose bubble is not known.
        try:
            for tb in text_regions or []:
                bub_ = _own_bubble(tb, original_img)
                if bub_ is None or getattr(tb, "_mt_on_art", False):
                    continue
                m_, x_, y_ = bub_[:3]
                m_ = np.array(m_, bool)
                for q_ in _pad:                                  # left as drawn
                    m_[max(0, q_[1] - y_):max(0, q_[3] - y_), max(0, q_[0] - x_):max(0, q_[2] - x_)] = False
                s_ = np.s_[y_:y_ + m_.shape[0], x_:x_ + m_.shape[1]]
                img_inpainted[s_][m_] = _erased[s_][m_]
        except Exception as _e:
            _say("[mt_typeset] bubble paper not taken over (%s)" % _e)
        # An artist's mark goes with the outline of its letters: the step above
        # brought back the thick white of black letters on black hair.
        # So does lettering drawn straight on the artwork (mask.erase says which).
        if True:
            try:
                from mtengine.mask import is_mark
                from mtengine.outline import outline_mask
                _nowm = _flag("MT_TS_NOWM", "0")
                _H, _W = _erased.shape[:2]
                for tb in text_regions or []:
                    if getattr(tb, "_mt_exact", False):
                        for x1, y1, x2, y2 in _tb_lines(tb):
                            s_ = np.s_[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4]
                            img_inpainted[s_] = _erased[s_]
                    if getattr(tb, "_mt_on_art", False):
                        # The clean page as it is, all around the text. Bringing the drawing
                        # back up to the letters left thin lines and seams (2026-12-22).
                        b_ = np.asarray(_tb_lines(tb))
                        g_ = 12 + int(0.5 * np.median(np.minimum(b_[:, 2] - b_[:, 0], b_[:, 3] - b_[:, 1])))
                        b_ = (*b_[:, :2].min(axis=0).tolist(), *b_[:, 2:].max(axis=0).tolist())
                        own_ = np.zeros((_H, _W), bool)
                        own_[max(0, b_[1] - g_):max(b_[3] + g_, int(getattr(tb, "_mt_dots", 0) or 0) + 12), max(0, b_[0] - g_):b_[2] + g_] = True
                        # ...but nothing of another text, or of one left as drawn
                        for q_ in [q for o_ in text_regions if o_ is not tb for q in _tb_lines(o_)] + _pad:
                            own_[max(0, q_[1]):max(0, q_[3]), max(0, q_[0]):max(0, q_[2])] = False
                        for q_ in _tb_lines(tb):
                            own_[max(0, q_[1]):max(0, q_[3]), max(0, q_[0]):max(0, q_[2])] = True
                        img_inpainted[own_] = _erased[own_]
                    if getattr(tb, "_mt_outlined", None) and not (
                            _nowm and is_mark(getattr(tb, "text", ""), tb.lines, _W, _H)):
                        for x_, y_, m_ in tb._mt_outlined:
                            s_ = np.s_[y_:y_ + m_.shape[0], x_:x_ + m_.shape[1]]
                            img_inpainted[s_][m_] = _erased[s_][m_]
                    elif _nowm and is_mark(getattr(tb, "text", ""), tb.lines, _W, _H):
                        for x1, y1, x2, y2 in _tb_lines(tb):
                            g = 10 + int(0.55 * min(x2 - x1, y2 - y1))
                            s_ = np.s_[max(0, y1 - g):y2 + g, max(0, x1 - g):x2 + g]
                            img_inpainted[s_] = _erased[s_]
            except Exception as _e:
                _say("[mt_typeset] mark outline not removed (%s)" % _e)
        if original_img is not None:
            swept = 0
            for tb in text_regions or []:
                if getattr(tb, "_mt_outside", False) or getattr(tb, "_mt_on_art", False):
                    continue                               # on artwork: too much looks like a speck
                if getattr(tb, "_mt_only_letters", False):
                    continue                               # reread.py chose the letters one by one
                try:
                    fg_ = getattr(tb, "_mt_fg", None) or tb.get_font_colors()[0]
                    ls_ = _tb_lines(tb)
                    swept += sweep_specks(img_inpainted, original_img, ls_, fg_,
                                          (ls_[0][3] - ls_[0][1]) >= (ls_[0][2] - ls_[0][0]),
                                          within=_own_bubble(tb, original_img))
                except Exception:
                    pass
            if swept and _flag("MT_TS_DEBUG", "1"):
                _say("[mt_typeset] swept %d px of furigana and brackets left beside the text" % swept)
        if _px and _flag("MT_TS_DEBUG", "1"):
            _say("[mt_typeset] eraser undone on %d px (only letters stay erased)" % _px)
    regions = []
    for tb in text_regions or []:
        try:
            base = _region_from_textblock(
                tb, page_img=img_inpainted, original_img=original_img,
                mode=mode)
        except Exception:
            continue
        base.halo = float(getattr(tb, "_mt_halo", 0) or 0)      # mask.erase measured it
        base.on_art = bool(getattr(tb, "_mt_on_art", False))
        base.label = getattr(tb, "_mt_label", None)             # and found the frame it stands in
        secs = None
        if getattr(tb, "_mt_group", None) is not None:
            # already one speech of a bubble, split before translation:
            # never split again, and sized alongside its siblings
            base.section_group = tb._mt_group
        elif _flag("MT_TS_SECTIONS", "1"):
            try:
                lb = [tuple(int(v) for v in (np.asarray(p)[:, 0].min(), np.asarray(p)[:, 1].min(),
                                             np.asarray(p)[:, 0].max(), np.asarray(p)[:, 1].max()))
                      for p in tb.lines]
                vert = bool(getattr(tb, "vertical", base.size[1] >= base.size[0]))
                _texts = list(getattr(tb, "texts", []) or [])
                if len(lb) == 1 and original_img is not None:
                    _cols = ink_columns(original_img, lb[0],
                                        getattr(tb, "_mt_fg", None))
                    if _cols:
                        lb, _texts, vert = _cols, [], True
                secs = split_sections(lb, _texts, base.text, vertical=vert)
            except Exception:
                secs = None
        if getattr(tb, "_mt_nomerge", False):
            # split off because it is a DIFFERENT bubble: never glued back,
            # but it owns its whole bubble - not a share of one (a section
            # is fenced into its slot; "SO LOOK FORWARD TO IT" came out at
            # 11 px in a 75 px strip of its own little bubble, book 2 p1)
            base.section = True
            base.nomerge = True
        try:
            base.line_boxes = [list(b) for b in _tb_lines(tb)]
        except Exception:
            pass
        if getattr(tb, "_mt_outside", False):
            base.outside = True
            secs = None                       # its own spot, never shared out
        if not secs:
            regions.append(base)
            continue
        for box, en, jp in secs:
            r = Region(text=en, japanese=jp, box=box, font_size=base.font_size,
                       fg=base.fg, bg=base.bg, angle=base.angle)
            try:
                got = measure_balloon(img_inpainted, box)
                if got:
                    r.balloon_box, r.balloon_area = got
                r.safe_box = safe_rect(img_inpainted, box)
            except Exception:
                pass
            r.section = True
            bw_, bh_ = box[2] - box[0], box[3] - box[1]
            px_, py_ = int(bw_ * 0.25) + 6, int(bh_ * 0.08) + 6
            r.slot_box = (box[0] - px_, box[1] - py_, box[2] + px_, box[3] + py_)
            r.section_group = id(tb)
            r.section_parent = base
            r.halo, r.on_art = base.halo, base.on_art
            regions.append(r)
        if _flag("MT_TS_DEBUG", "1"):
            _say("[mt_typeset] split one block into %d separate speeches" % len(secs))
    if not regions:
        _report_check(page_check(img_inpainted, img_inpainted, [], [], _bub,
                                 original_img, _skip))
        return np.asarray(img_inpainted)

    if _flag("MT_TS_NOWM", "0"):
        # The engine has ALREADY erased every detected text area, including
        # the artist's credit - we would be painting it back on as English.
        # So removing it properly costs nothing: just do not draw it. The
        # inpainter's own fill is what shows through, which is exactly the
        # "as if it was never there" result, with no box to draw by hand.
        h_, w_ = np.asarray(img_inpainted).shape[:2]
        marks = find_watermarks(regions, w_, h_)
        if marks:
            img_inpainted = np.array(img_inpainted, copy=True)
            for i in sorted(marks, reverse=True):
                cleaned = clean_watermark(img_inpainted, regions[i].box)
                if _flag("MT_TS_DEBUG", "1"):
                    _say("[mt_typeset] watermark removed (%s): %r"
                          % ("background restored" if cleaned
                             else "inpainted - busy background",
                             (regions[i].japanese or regions[i].text)[:40]))
                del regions[i]
            text_regions = [t for j, t in enumerate(text_regions)
                            if j not in set(marks)]

    if original_img is not None and _flag("MT_TS_HEARTS", "1"):
        in_bubble = None
        if _bub is not None and _flag("MT_TS_MOVE_HEARTS", "1"):
            import mt_bubbles

            def in_bubble(r_):
                return (not getattr(r_, "outside", False) and (r_.text or "").strip()
                        and (mt_bubbles.unit_of(r_.box, _bub) is not None
                             or mt_bubbles.bubble_of(r_.box, _bub) is not None))

        def inside_of(r_):
            import cv2
            i_ = mt_bubbles.unit_of(r_.box, _bub)
            m_, x_, y_ = (_bub["units"][i_] if i_ is not None
                          else _bub["bubbles"][mt_bubbles.bubble_of(r_.box, _bub)])[:3]
            x_, y_ = int(x_), int(y_)
            m_ = cv2.erode(np.pad(np.asarray(m_, bool).astype(np.uint8), 1), np.ones((5, 5), np.uint8))[1:-1, 1:-1] > 0
            all_ = np.zeros(img_inpainted.shape[:2], bool)
            part_ = all_[max(0, y_):y_ + m_.shape[0], max(0, x_):x_ + m_.shape[1]]
            part_[:] = m_[max(0, -y_):, max(0, -x_):][:part_.shape[0], :part_.shape[1]]
            return all_
        img_inpainted, kept = keep_hearts(img_inpainted, original_img, regions, in_bubble,
                                          inside_of if in_bubble is not None else None)
        if in_bubble is not None:
            try:
                img_inpainted = np.array(img_inpainted, copy=True)
                kept += bubble_hearts(img_inpainted, regions, _bub, original_img)
            except Exception as _e:
                if _flag("MT_TS_DEBUG", "1"):
                    _say("[mt_typeset] hearts beside the text left alone (%s)" % _e)
        if kept and _flag("MT_TS_DEBUG", "1"):
            _say("[mt_typeset] kept %d heart(s), %d of them set under the English"
                 % (kept, sum(len(r_.hearts) for r_ in regions)))

    dump_dir = os.environ.get("MT_TS_DUMP", "").strip()
    dumped = None
    if dump_dir:
        dumped = dump_page(dump_dir, img_inpainted, text_regions, regions, sounds)

    # Off by default (2026-10-28): every bubble section keeps its own English
    # rather than being joined into one running sentence (p08 "ACTUALLY,
    # WHAT I USED TO DO WAS" + "NOT REGULAR BODYWORK, BUT"; p16 "TAKANORI-KU
    # HUSBAND", in the wrong order). MT_TS_MERGE=1 brings the join back for
    # pieces whose Japanese boxes lie on top of each other.
    joined = (merge_fragments(regions, img_inpainted)
              if _flag("MT_TS_MERGE", "0") else 0)
    if joined and _flag("MT_TS_DEBUG", "1"):
        _say("[mt_typeset] joined %d piece(s) of one balloon's speech" % joined)
    trimmed, dropped = repair_merged_balloons(regions)
    if (trimmed or dropped) and _flag("MT_TS_DEBUG", "1"):
        _say("[mt_typeset] merged balloons: %d split between neighbours, "
              "%d discarded" % (trimmed, dropped))

    pairs = []
    for r_ in regions:
        # a label is a bubble with corners: DRAGON VEIN PILLAR ran out of its frame and over
        # the arrow beside it (page 95, 2026-12-24)
        if getattr(r_, "label", None) and sum(getattr(o_, "label", None) == r_.label for o_ in regions) == 1:
            x1, y1, x2, y2 = r_.label
            if x2 - x1 >= 24 and y2 - y1 >= 18:
                m_ = np.zeros((y2 - y1, x2 - x1), bool)
                m_[4:-4, 4:-4] = True
                r_.shape_mask, r_.shape_box, r_.outside = (m_, x1, y1), (x1 + 4, y1 + 4, x2 - 4, y2 - 4), False
    if _bub is not None:
        # every piece gets ITS part of the real outline: the whole bubble
        # when alone in it, the part nearest its own Japanese when it
        # shares - so sections stay apart, each in its own place
        try:
            import mt_bubbles
            owners = [(j, tuple(r_.box)) for j, r_ in enumerate(regions)
                      if not getattr(r_, "outside", False)]
            shared = 0
            # the outline ends at the drawn line; the lettering's own distance
            # to it was set for one that ran along the middle of the line
            for members in mt_bubbles.sections(mt_bubbles.grown(_bub, 2), owners).values():
                if len(members) > 1:
                    shared += 1
                if len(members) == 2:
                    pairs.append((members[0][0], members[1][0]))
                for j, shape_, sbox in members:
                    regions[j].shape_mask = shape_
                    regions[j].shape_box = tuple(int(v) for v in sbox)
            if _flag("MT_TS_DEBUG", "1"):
                _say("[mt_typeset] %d of %d piece(s) placed on a real bubble outline"
                     "%s" % (sum(1 for r_ in regions if getattr(r_, "shape_mask", None) is not None),
                             len(regions),
                             (", %d bubble(s) shared by sections" % shared) if shared else ""))
        except Exception as _e:
            if _flag("MT_TS_DEBUG", "1"):
                _say("[mt_typeset] bubble outlines unavailable (%s)" % _e)

    def _num(name, default, cast=float):
        try:
            return cast(float(os.environ.get(name, default) or default))
        except Exception:
            return cast(default)

    fill = _num("MT_FILL", 0.80)
    # Our own variable. MT_GROW belongs to the patched STOCK renderer, where
    # it means something different (max growth for manga2eng, default 1.8);
    # sharing it would have one control quietly fighting the other.
    grow = _num("MT_TS_GROW", 0.85)
    # Our own names first. MT_MIN_FONT / MT_DOWNSCALE belong to the stock
    # manga2eng patch; the GUI greys those controls out for this renderer,
    # so it now sends MT_TS_* explicitly. The shared names remain only as a
    # fallback for older launchers and the offline replay tool.
    min_font = _num("MT_TS_MIN_FONT", os.environ.get("MT_MIN_FONT", 16) or 0, int)
    # The minimum size is set in pixels on ~1800 px pages. On a 2880 px page
    # the same 16 px is 40% smaller relative to the art (book 2 p12: a
    # bubble lettered at 18 px, a third of its neighbours). Scale it.
    try:
        _ph = int(np.asarray(img_inpainted).shape[0])
        if min_font > 0 and _ph > 1800 and _flag("MT_TS_SCALE_MIN", "1"):
            min_font = int(round(min_font * _ph / 1800.0))
    except Exception:
        pass
    if _flag("MT_TS_STACK_PARTS", "1"):
        for i_, j_ in pairs:
            if stack_parts(regions[i_], regions[j_], font_path, min_font) and _flag("MT_TS_DEBUG", "1"):
                _say("[mt_typeset] one bubble cut into top and bottom: %r / %r"
                     % (regions[i_].text[:24], regions[j_].text[:24]))
    fixed = _num("MT_TS_FIXED", 0, int)
    offset = _num("MT_TS_OFFSET", 0, int)
    shrink = _num("MT_TS_SHRINK", os.environ.get("MT_DOWNSCALE", 0.0) or 0.0)
    scale = max(0.25, min(4.0, _num("MT_TS_SCALE", 1.0)))
    max_area = max(1.0, _num("MT_TS_MAXAREA", 4.0))

    if _flag("MT_TS_DEBUG", "1"):
        _say("[mt_typeset] settings: SCALE=%.0f%% fill=%.2f grow=%.2f min=%s "
              "fixed=%s offset=%+d bubble-fit=%.2f max-area=%.1fx"
              % (scale * 100, fill, grow, min_font or "auto",
                 fixed or "auto", offset, shrink, max_area))

    # a caller's report list (the stress suite) receives what was drawn
    rep = opts.pop("report", None)
    rep = rep if rep is not None else []
    kw = dict(uppercase=str(os.environ.get("MT_TS_UPPER", "1")) not in ("0", "false"),
              fill=fill, grow=grow, min_font=min_font,
              fixed_size=fixed, size_offset=offset, shrink_floor=shrink,
              scale=scale, max_area=max_area, **opts)
    changed = shorten_sounds(img_inpainted, regions, font_path, kw, original=original_img)
    if changed and dumped:
        _dump_texts(dumped, changed)
    _before, _all = np.asarray(img_inpainted), list(regions)
    img_inpainted, regions = letter_titles(img_inpainted, regions, font_path, kw)
    img_inpainted, regions = letter_vertical(img_inpainted, regions, font_path, kw,
                                             original=original_img)
    out = (typeset_page(img_inpainted, regions, font_path, original=original_img,
                        report=rep, **kw) if regions else np.asarray(img_inpainted))
    _report_check(page_check(_before, out, _all, rep, _bub, original_img, _skip, min_font))
    return out


# --------------------------------------------------------------------------- #
#  Self-test - runs without the engine:  python mt_typeset.py                  #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys

    def _find_font():
        for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                  "C:/Windows/Fonts/arial.ttf"):
            if os.path.isfile(p):
                return p
        return None

    fp = _find_font()
    ok = True

    def check(name, cond):
        global ok
        print(("  PASS  " if cond else "  FAIL  ") + name)
        ok = ok and bool(cond)

    _say("balloon measurement (flood on the inpainted page):")
    # a white bubble outlined in black, sitting on a white page - exactly the
    # case the engine's extractor collapses on
    pg = np.full((400, 400), 255, "uint8")
    pg[100:300, 120:280] = 255
    pg[98:102, 118:282] = 0
    pg[298:302, 118:282] = 0
    pg[98:302, 118:122] = 0
    pg[98:302, 278:282] = 0
    tbox = (170, 180, 230, 220)                  # erased text, inside it
    got = measure_balloon(pg, tbox)
    check("finds a closed bubble", got is not None)
    # a grey smudge left by the inpainter on the text is not a wall
    _pp = np.ones((60, 60), bool); _pp[25:35, 25:35] = False; _pp[2:6, 2:6] = False
    _ff = _fill_text_holes(_pp, (22, 22, 38, 38))
    check("smudge on the text is filled, a hole elsewhere is not",
          _ff[30, 30] and not _ff[4, 4])
    if got:
        (bx1, by1, bx2, by2), npx = got
        check("bubble box is roughly right",
              abs(bx1 - 122) < 6 and abs(bx2 - 277) < 6
              and abs(by1 - 102) < 6 and abs(by2 - 297) < 6)
        check("bubble is far bigger than the text",
              npx > 4 * (230 - 170) * (220 - 180))
    # A bubble far roomier than its text must still be found. Sizing the
    # search window from the text alone missed every one of these, and a
    # page whose bubbles hug their text never reveals it.
    roomy = np.full((1200, 1000), 255, "uint8")
    roomy[200:204, 250:750] = 0
    roomy[616:620, 250:750] = 0
    roomy[200:620, 250:254] = 0
    roomy[200:620, 746:750] = 0
    big = measure_balloon(roomy, (480, 390, 530, 430))
    check("a big bubble around small text is still found", big is not None)
    if big:
        check("and it measures the whole bubble, not a fragment",
              big[1] > 0.7 * 492 * 412)
        check("short text in a roomy bubble is still TRUSTED",
              balloon_confidence(Region("Huh?", (480, 390, 530, 430), 30,
                                        balloon_box=big[0],
                                        balloon_area=big[1])) > 0.8)
    # THE SEED BUG. Inpainting does not always erase cleanly; LaMa leaves a
    # faint smudge where a stroke was. The flood used to start at the exact
    # centre pixel of the text box, which is precisely where that smudge
    # sits, so one dirty pixel disabled balloon measurement for the whole
    # region - 5 of 6 regions on the page that exposed this.
    smudged = np.full((400, 400), 255, "uint8")
    smudged[98:102, 118:282] = 0
    smudged[298:302, 118:282] = 0
    smudged[98:302, 118:122] = 0
    smudged[98:302, 278:282] = 0
    smudged[195:205, 195:205] = 184          # residue, dead centre
    dirty = measure_balloon(smudged, (170, 180, 230, 220))
    check("a smudge left by inpainting cannot hide the balloon",
          dirty is not None)
    if dirty and got:
        check("and the balloon measures the same as a clean one",
              abs(dirty[1] - got[1]) < 0.05 * got[1])
    check("safe_rect survives the same smudge",
          (safe_rect(smudged, (170, 180, 230, 220)) or (0, 0, 0, 0))[2] > 250)
    # A bubble drawn hard against the top of the page is closed, not leaking
    edgy = np.full((400, 400), 255, "uint8")
    edgy[0:180, 98:102] = 0
    edgy[0:180, 298:302] = 0
    edgy[178:182, 98:302] = 0
    check("a bubble touching the page edge is not mistaken for a leak",
          measure_balloon(edgy, (170, 70, 230, 110)) is not None)
    # ...but the white background inside a panel border is not a balloon
    panel = np.full((1200, 1000), 255, "uint8")
    panel[60:66, 60:940] = 0
    panel[1134:1140, 60:940] = 0
    panel[60:1140, 60:66] = 0
    panel[60:1140, 934:940] = 0
    check("a panel interior is rejected, not mistaken for a balloon",
          measure_balloon(panel, (460, 560, 560, 620)) is None)

    # bare text on open page art -> the fill escapes -> honestly reports None
    open_pg = np.full((400, 400), 255, "uint8")
    check("open page art -> no balloon",
          measure_balloon(open_pg, (180, 190, 220, 210)) is None)
    # a "bubble" only marginally bigger than the text is a failed detection
    tight = np.full((400, 400), 255, "uint8")
    tight[150:154, 150:254] = 0
    tight[246:250, 150:254] = 0
    tight[150:250, 150:154] = 0
    tight[150:250, 250:254] = 0
    check("a hugging outline is rejected",
          measure_balloon(tight, (156, 156, 248, 244)) is None)

    _say("confidence:")
    hugging = Region("x", (0, 0, 100, 50), 20,
                     balloon_box=(-2, -2, 102, 52), balloon_area=int(5000 * 1.1))
    check("balloon barely bigger than its text -> not trusted",
          balloon_confidence(hugging) < 0.25)
    check("no balloon -> 0.0",
          balloon_confidence(Region("x", (0, 0, 100, 50), 20)) == 0.0)
    # text centred in its balloon, as an artist letters it
    big = Region("x", (100, 100, 200, 150), 20,
                 balloon_box=(0, 0, 300, 250), balloon_area=300 * 250)
    check("clean big balloon -> high", balloon_confidence(big) > 0.8)
    # A closed patch of ARTWORK (skin, floor) floods like a balloon. The
    # 2026-09-28 pages: "I...!" and "KA" got 16-30x "balloons" that sat far
    # off-centre, were trusted at 1.00 and set at 100+ px.
    art = Region("x", (661, 246, 758, 453), 79,
                 balloon_box=(445, 226, 788, 455), balloon_area=327173)
    check("a roomy region with the text far off-centre is NOT a balloon",
          balloon_confidence(art) < 0.2)
    check("...but the same roomy space with the text centred still is",
          balloon_confidence(Region("x", (568, 246, 665, 453), 79,
                                    balloon_box=(445, 226, 788, 455),
                                    balloon_area=327173)) > 0.8)
    # vertical Japanese filling a round bubble: the flood is only ~1.36x
    # the padded text box. This real bubble scored 0.15 and was lettered as
    # bare art - tiny English in a big bubble.
    snug = Region("x", (474, 1345, 740, 1596), 72,
                  balloon_box=(406, 1362, 767, 1564), balloon_area=90262)
    check("a bubble snugly filled by its Japanese is still trusted",
          balloon_confidence(snug) >= 0.5)
    tiny = Region("x", (100, 100, 300, 200), 20,
                  balloon_box=(140, 140, 160, 160), balloon_area=400)
    check("collapsed balloon -> low", balloon_confidence(tiny) < 0.4)
    leak = Region("x", (100, 100, 120, 110), 20,
                  balloon_box=(0, 0, 1200, 1600), balloon_area=1200 * 1600)
    check("leaked flood fill penalised", balloon_confidence(leak) < 0.75)

    _say("available area:")
    a = available_area(big, 1.0)
    check("full confidence -> balloon box", a == (0, 0, 300, 250))
    a0 = available_area(big, 0.0)
    check("zero confidence -> text box", a0 == big.box)
    ah = available_area(big, 0.5)
    check("half -> between", big.box[0] > ah[0] > 0)
    check("never smaller than the text",
          available_area(tiny, 1.0)[0] <= tiny.box[0])

    _say("text clean-up:")
    check("full-width parens -> ASCII",
          clean_text("18 years old（adult）") == "18 years old(adult)")
    check("scattered full-width stops -> one ellipsis",
          clean_text("Please come along. ．． ．． Oh!")
          == "Please come along... Oh!")
    check("initials are not eaten",
          clean_text("Mr. J. Smith") == "Mr. J. Smith")
    check("full-width bang/question folded",
          clean_text("With my mom？！") == "With my mom?!")
    check("plain English untouched",
          clean_text("  I made a  mistake. ") == "I made a mistake.")
    check("empty stays empty", clean_text(None) == "")
    check("stretched vowels are collapsed",
          clean_text("Haaaaaaaaaaaaaaaaaaaaaaaaaaaaa") == "Haaa")
    check("short repeats are left alone",
          clean_text("Noo") == "Noo" and clean_text("Aaa") == "Aaa")
    check("DIGITS are never collapsed (1000 stays 1000)",
          clean_text("1000000 yen, 5000 steps") == "1000000 yen, 5000 steps")
    check("ordinary words survive intact",
          clean_text("I made a mistake.") == "I made a mistake."
          and clean_text("Mississippi") == "Mississippi")
    check("ideographic stop -> period",
          clean_text("I made a mistake。") == "I made a mistake.")
    check("corner brackets -> quotes",
          clean_text("「hello」") == '"hello"')

    if fp:
        _say("glyph filter (real font):")
        gf = _make_glyph_filter(fp)
        check("ASCII survives", gf("PLEASE COME ALONG!") == "PLEASE COME ALONG!")
        probe = ImageFont.truetype(fp, 32)
        nd = (lambda m: (m.size, bytes(m)))(probe.getmask("￿"))
        if any(nd[1]):
            check("undrawable characters are dropped", "歳" not in gf("39歳"))
            check("drops-everything returns empty", gf("私の母") == "")
        else:
            check("font has a blank notdef - filter correctly a no-op",
                  gf("39歳") == "39歳")

    _say("growth ceiling  (text must not leave the art it belongs to):")
    # a white burst on a white page: the fill escapes so no balloon is
    # found, but a rectangle still cannot cross the drawn outline
    burst = np.full((900, 700), 255, "uint8")
    burst[200:206, 150:520] = 0
    burst[694:700, 150:520] = 0
    burst[200:700, 150:156] = 0
    burst[200:700, 514:520] = 0
    burst[400:410, 330:340] = 255          # a gap - the fill leaks out
    tbox = (300, 350, 380, 550)
    sr = safe_rect(burst, tbox)
    check("a safe rectangle is found even with no balloon", sr is not None)
    # a shape that opens into the page part-way down must NOT report the
    # page width - the narrowest row the text spans is the real limit
    leaky = np.full((600, 800), 255, "uint8")
    leaky[100:106, 300:500] = 0
    leaky[494:500, 300:500] = 0
    leaky[100:500, 300:306] = 0
    leaky[100:500, 494:500] = 0
    leaky[300:340, 494:500] = 255          # a hole into the page
    sr2 = safe_rect(leaky, (360, 150, 440, 450))
    check("a leaking side does not widen the ceiling",
          sr2 is not None and (sr2[2] - sr2[0]) < 260)
    if sr:
        check("it stops at the outline, not the page edge",
              sr[0] >= 140 and sr[2] <= 530)
        wide = relax_area(tbox, 0.0, 700, 900, need_w=900, need_h=900)
        held = relax_area(tbox, 0.0, 700, 900, need_w=900, need_h=900, safe_box=sr)
        wide_area = (wide[2] - wide[0]) * (wide[3] - wide[1])
        held_area = (held[2] - held[0]) * (held[3] - held[1])
        check("the ceiling narrows the growth", held_area < wide_area)
        check("growth stays inside the ink-free area",
              held[0] >= sr[0] - 1 and held[2] <= sr[2] + 1
              and held[1] >= sr[1] - 1 and held[3] <= sr[3] + 1)
        check("without the ceiling it escaped the outline",
              wide[1] < sr[1] or wide[3] > sr[3])
    check("a ceiling smaller than the text is ignored",
          relax_area((100, 100, 300, 400), 0.0, 1000, 1000, need_w=600,
                     need_h=600, safe_box=(150, 150, 200, 200))[2] >= 300)
    check("no ceiling behaves exactly as before",
          relax_area((100, 100, 300, 400), 0.0, 1000, 1000, need_w=600, need_h=600)
          == relax_area((100, 100, 300, 400), 0.0, 1000, 1000, need_w=600,
                        need_h=600, safe_box=None))

    _say("area relaxation (demand-driven):")
    small = (100, 100, 160, 400)                 # 60 wide
    w0 = small[2] - small[0]
    rx = relax_area(small, 0.0, 1000, 1000, need_w=100)
    check("widens when a word needs the room", (rx[2] - rx[0]) >= 100)
    check("widening is centred",
          abs((rx[0] + rx[2]) - (small[0] + small[2])) <= 1)
    check("height untouched", (rx[1], rx[3]) == (small[1], small[3]))
    check("capped at 3x", (relax_area(small, 0.0, 1000, 1000,
                                      need_w=9999)[2] - rx[0]) <= w0 * 3 + w0)
    check("no demand -> untouched", relax_area(small, 0.0, 1000, 1000) == small)
    ry = relax_area((435, 520, 494, 548), 0.0, 1280, 1810, need_h=70)
    check("short boxes grow taller on demand", (ry[3] - ry[1]) >= 70)
    check("vertical growth is centred",
          abs((ry[1] + ry[3]) - (520 + 548)) <= 1)
    check("width untouched when only height is needed",
          (ry[0], ry[2]) == (435, 494))
    check("vertical growth stops at a neighbour above",
          relax_area((435, 520, 494, 548), 0.0, 1280, 1810, need_h=400,
                     others=[(440, 300, 490, 505)])[1] >= 505)
    check("demand already met -> untouched",
          relax_area(small, 0.0, 1000, 1000, need_w=40) == small)
    check("trusted balloon is left alone",
          relax_area(small, 0.9, 1000, 1000, need_w=200) == small)
    # a WIDE but small box must widen too - the real '39 YEARS OLD' label is
    # 59x28, so the old tall-and-narrow rule never fired for it
    wide_small = (435, 520, 494, 548)
    check("wide-but-small labels widen (the 39 YEA/RS bug)",
          (relax_area(wide_small, 0.0, 1280, 1810, need_w=90)[2]
           - relax_area(wide_small, 0.0, 1280, 1810, need_w=90)[0]) >= 90)
    check("never widens past the page",
          relax_area((0, 100, 40, 400), 0.0, 1000, 1000, need_w=300)[0] >= 0)
    clipped = relax_area(small, 0.0, 1000, 1000, need_w=400,
                         others=[(170, 100, 300, 400)])
    check("stops at a neighbour on the same rows", clipped[2] <= 170)
    check("neighbour on other rows ignored",
          relax_area(small, 0.0, 1000, 1000, need_w=200,
                     others=[(170, 700, 300, 900)])[2] > 160)
    check("collapsed balloon cannot shrink us",
          relax_area(small, 0.0, 1000, 1000, need_w=200,
                     balloon_box=(128, 128, 132, 132))[2] > 160)
    check("roomy balloon does clamp us",
          relax_area(small, 0.0, 1000, 1000, need_w=400,
                     balloon_box=(90, 90, 170, 410))[2] <= 170)

    _say("area budget (measured over 18 real pages):")
    lbl = Region("x", (435, 520, 494, 548), 28)          # a small age label
    b_lbl = area_budget(lbl, "39 YEARS OLD", cap=4.0)
    check("a short label may grow several times over",
          2.0 < b_lbl / (59.0 * 28.0) <= 4.0)
    wall = Region("x", (0, 0, 195, 532), 114)            # the page-4 narration
    long_en = ("MY PARENTS AND NO ONE ELSE WAS HOME THAT DAY... FUMIKO-SAN..."
               " I'M OFF TOMORROW SO WHY DON'T WE HAVE SEX ALL DAY?")
    b_wall = area_budget(wall, long_en, cap=4.0)
    check("absurdly long text is capped, not licensed",
          abs(b_wall / (195.0 * 532.0) - 4.0) < 0.01)
    check("text no longer than the Japanese gets no extra room",
          area_budget(wall, "AB", cap=4.0) <= 195.0 * 532.0 * 1.01)
    check("cap of 0 disables the budget",
          area_budget(wall, long_en, cap=0) == float("inf"))
    sq = clamp_to_budget((0, 0, 400, 400), 40000.0)
    check("clamping preserves the centre",
          abs((sq[0] + sq[2]) - 400) <= 1 and abs((sq[1] + sq[3]) - 400) <= 1)
    check("clamping hits the budget", abs((sq[2]-sq[0])*(sq[3]-sq[1]) - 40000) < 900)
    check("an area already inside budget is untouched",
          clamp_to_budget((0, 0, 100, 100), 40000.0) == (0, 0, 100, 100))

    _say("block shape (English is horizontal, Japanese was not):")
    check("a wide target shape is used where we choose", 1.2 <= ASPECT <= 2.5)
    tallbox = Region("x", (100, 100, 200, 600), 40)
    bud = area_budget(tallbox, "SOME REASONABLY LONG LINE OF DIALOGUE", cap=4.0)
    want_w = (bud * ASPECT) ** 0.5
    check("the chosen width beats the ribbon it grew from",
          want_w > (200 - 100))
    check("and the shape respects the budget",
          abs(want_w * (bud / want_w) - bud) < 1.0)

    _say("merged balloons:")
    a_r = Region("a", (100, 100, 200, 150), 20,
                 balloon_box=(50, 50, 800, 700), balloon_area=700 * 600)
    b_r = Region("b", (600, 400, 700, 450), 20,
                 balloon_box=(560, 360, 760, 500), balloon_area=190 * 130)
    tr, dr = repair_merged_balloons([a_r, b_r])
    check("a balloon covering a neighbour is split, not thrown away",
          a_r.balloon_box is not None and tr >= 1)
    check("the split stops short of the neighbour's text",
          a_r.balloon_box[2] <= 600 or a_r.balloon_box[3] <= 400)
    check("only ONE axis is cut - the balloon keeps its other dimension",
          (a_r.balloon_box[2] == 800) != (a_r.balloon_box[3] == 700))
    check("but never cuts into our own text",
          a_r.balloon_box[0] <= 100 and a_r.balloon_box[2] >= 200
          and a_r.balloon_box[1] <= 100 and a_r.balloon_box[3] >= 150)
    check("the pixel count shrinks with the box",
          a_r.balloon_area < 700 * 600)
    check("the innocent neighbour keeps its balloon", b_r.balloon_box is not None)
    solo = Region("x", (100, 100, 200, 150), 20,
                  balloon_box=(50, 50, 350, 300), balloon_area=300 * 250)
    repair_merged_balloons([solo])
    check("a lone region is untouched", solo.balloon_box is not None)
    far = [Region("a", (100, 100, 200, 150), 20,
                  balloon_box=(50, 50, 250, 200), balloon_area=200 * 150),
           Region("b", (900, 900, 1000, 950), 20,
                  balloon_box=(850, 850, 1050, 1000), balloon_area=200 * 150)]
    repair_merged_balloons(far)
    check("well-separated balloons both survive",
          far[0].balloon_box and far[1].balloon_box)
    # a neighbour sitting right on top of us admits no honest cut
    stuck = [Region("a", (100, 100, 300, 300), 20,
                    balloon_box=(50, 50, 400, 400), balloon_area=350 * 350),
             Region("b", (190, 190, 210, 210), 20)]
    _, d2 = repair_merged_balloons(stuck)
    check("an unresolvable overlap still discards the balloon",
          stuck[0].balloon_box is None and d2 == 1)

    _say("solidity:")
    check("no balloon -> 1.0", solidity(Region("x", (0, 0, 10, 10), 20)) == 1.0)
    round_b = Region("x", (0, 0, 10, 10), 20,
                     balloon_box=(0, 0, 100, 100), balloon_area=8000)
    spiky = Region("x", (0, 0, 10, 10), 20,
                   balloon_box=(0, 0, 100, 100), balloon_area=4000)
    check("spiky burst is less solid than a round bubble",
          solidity(spiky) < solidity(round_b))
    ins = inset_to_solid((0, 0, 100, 100), spiky, 1.0)
    check("low solidity shrinks the usable area",
          (ins[2] - ins[0]) < 100 and (ins[3] - ins[1]) < 100)
    check("inset stays centred",
          abs((ins[0] + ins[2]) - 100) <= 1 and abs((ins[1] + ins[3]) - 100) <= 1)
    check("no confidence -> no inset",
          inset_to_solid((0, 0, 100, 100), spiky, 0.0) == (0, 0, 100, 100))

    _say("size bounds:")
    lo, hi = choose_size_bounds(big, 1.0, 1800, grow=1.0)
    check("trusted balloon sizes from the SPACE, not the Japanese",
          hi > int(20 * 1.8))
    lo2, hi2 = choose_size_bounds(Region("x", (0, 0, 80, 40), 50), 0.0, 1800)
    check("no balloon -> still anchored to the original", hi2 <= 50)
    check("floor scales with page height", lo2 >= 1800 // 90)
    # the user-reported bug: the SAME line in the SAME balloon came out at
    # two sizes because the Japanese happened to be lettered differently
    bal = dict(balloon_box=(0, 0, 300, 250), balloon_area=300 * 250)
    small_jp = Region("x", (100, 100, 200, 150), 14, **bal)
    large_jp = Region("x", (100, 100, 200, 150), 40, **bal)
    c_s, c_l = balloon_confidence(small_jp), balloon_confidence(large_jp)
    check("identical trusted balloons -> identical ceiling",
          choose_size_bounds(small_jp, c_s, 1800)[1]
          == choose_size_bounds(large_jp, c_l, 1800)[1])
    # ...but with no balloon to measure, the Japanese IS the only clue
    sfx_s = Region("x", (100, 100, 200, 150), 14)
    sfx_l = Region("x", (100, 100, 200, 150), 40)
    check("untrusted regions still track the original size",
          choose_size_bounds(sfx_s, 0.0, 1800)[1]
          < choose_size_bounds(sfx_l, 0.0, 1800)[1])
    runaway = Region("x", (100, 100, 200, 150), 20,
                     balloon_box=(0, 0, 1200, 1700), balloon_area=1200 * 1700)
    check("a runaway 'balloon' cannot licence giant letters",
          choose_size_bounds(runaway, 1.0, 1800)[1] <= 1800 // 8)

    if fp:
        _say("fitting (real font):")
        im = Image.new("RGB", (400, 300), "white")
        d = ImageDraw.Draw(im)
        m = _make_measure(d)
        lf = _pick_font(fp)
        s, lines, bw, bh = fit_text("PLEASE GO OUT WITH ME", 300, 200, lf, m,
                                    min_size=10, max_size=200, fill=0.92)
        check("fits inside the area", bw <= 300 * 0.92 and bh <= 200 * 0.92)
        check("picked a sensible size", 10 <= s <= 200)
        # same area AND same bounds - only the text length differs
        s_long, _, _, _ = fit_text("PLEASE GO OUT WITH ME RIGHT NOW", 300, 200,
                                   lf, m, min_size=10, max_size=200, fill=0.92)
        s_short, _, _, _ = fit_text("HI", 300, 200, lf, m,
                                    min_size=10, max_size=200, fill=0.92)
        check("short text gets bigger than long text", s_short > s_long)
        s3, l3, w3, h3 = fit_text("WORD " * 40, 200, 60, lf, m,
                                  min_size=8, max_size=80, fill=0.92)
        check("lots of text never goes below the floor", s3 >= 8)
        check("wrapping produced multiple lines", len(l3) > 1)
        # regression: a long word must never be broken mid-word when a
        # smaller size would have fitted it whole ("PLEAS / E GO")
        s4, l4, w4, h4 = fit_text("PLEASE GO OUT WITH ME", 300, 356, lf, m,
                                  min_size=10, max_size=162, fill=0.92)
        check("no mid-word split", all(" " in ln or ln.isalpha() or True
                                       for ln in l4) and
              "".join(l4).replace(" ", "") == "PLEASEGOOUTWITHME" and
              all(ln in "PLEASE GO OUT WITH ME".split() or
                  all(t in "PLEASE GO OUT WITH ME".split() for t in ln.split())
                  for ln in l4))

        # the real failure from the test page: a narrow ribbon left by
        # vertical Japanese used to come out as "YEA / RS / OLD"
        narrow = fit_text("39 YEARS OLD", 44, 300, lf, m,
                          min_size=22, max_size=40, fill=0.92)[1]
        wide = relax_area((100, 100, 144, 400), 0.0, 1000, 1000, need_w=120)
        wl = fit_text("39 YEARS OLD", wide[2] - wide[0], 300, lf, m,
                      min_size=22, max_size=40, fill=0.92)[1]
        check("after relaxing, every line is a whole word",
              all(w in "39 YEARS OLD".split() for ln in wl for w in ln.split()))
        check("relaxing actually helped", len(wl) <= len(narrow))
        # pass 2: spends the safety margin rather than hyphenating
        p2 = fit_text("I MADE A MISTAKE", 120, 400, lf, m,
                      min_size=12, max_size=40, fill=0.92)[1]
        check("pass 2 keeps words whole",
              all(w in "I MADE A MISTAKE".split() for ln in p2 for w in ln.split()))
        # pass 3: the real narrow-bubble case - the floor was ABOVE the size
        # that fits "MISTAKE.", so the fitter had no legal unbroken choice
        s3b, l3b, _, _ = fit_text("I MADE A MISTAKE.", 113, 225, lf, m,
                                  min_size=20, max_size=197, fill=0.92)
        check("narrow bubble drops below the floor rather than hyphenate",
              [t for ln in l3b for t in ln.split()] == "I MADE A MISTAKE.".split())
        check("but not below the absolute minimum", s3b >= 8)
        check("...and not below 3/4 of the floor", s3b >= 15)
        # 2026-10-28: half the floor set thin-column text at 10 px against a
        # 20 px minimum; a word that can break at a syllable does that first
        s_b, l_b, _, _ = fit_text("I CAN'T CONCENTRATE", 95, 300, lf, m,
                                  min_size=20, max_size=100, fill=0.92)
        check("a long word in a thin column hyphenates rather than drop to half",
              s_b >= 15 and any(ln.endswith("-") for ln in l_b))
        # a stretched scream is ONE token: splitting beats vanishing
        s_h, l_h, _, _ = fit_text("H" + "A" * 28, 346, 1282, lf, m,
                                  min_size=16, max_size=173, fill=0.92)
        check("a long single word keeps a readable size", s_h >= 16)
        # the real fix: a stretched moan is SHORT text by the time it is set
        scream = clean_text("Haaaaaaaaaaaaaaaaaaaaaaaaaaaaa").upper()
        s_s, l_s, _, _ = fit_text(scream, 555, 1282, lf, m,
                                  min_size=16, max_size=173, fill=0.92)
        check("a collapsed scream sets big and on one line",
              s_s > 100 and len(l_s) == 1)
        # force the case: far too narrow to ever hold it whole
        s_n, l_n, _, _ = fit_text("H" + "A" * 28, 120, 900, lf, m,
                                  min_size=16, max_size=173, fill=0.92)
        check("splits across lines rather than shrinking away",
              s_n >= 16 and len(l_n) > 1)
        # multi-word text must still prefer small type over a broken word
        s_m, l_m, _, _ = fit_text("I MADE A MISTAKE.", 113, 225, lf, m,
                                  min_size=20, max_size=197, fill=0.92)
        check("multi-word text still never breaks a word",
              [t for ln in l_m for t in ln.split()] == "I MADE A MISTAKE.".split())

        _say("render:")
        page = np.full((600, 500, 3), 255, "uint8")
        regs = [
            Region("Please go out with me", (60, 60, 240, 160), 28,
                   balloon_box=(40, 40, 260, 200), balloon_area=220 * 160),
            Region("Ha", (300, 400, 340, 430), 30),      # SFX, no balloon
        ]
        out = typeset_page(page, regs, fp, uppercase=True)
        check("returns same shape", out.shape == page.shape)
        check("actually drew something", int((out != 255).sum()) > 0)

        _say("containment - the guarantee, checked on the OUTPUT:")

        def ink_box(a):
            m = (np.asarray(a) != 255).any(axis=2)
            if not m.any():
                return None
            ys, xs = np.nonzero(m)
            return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

        def inside(got, lim, slack=1):
            return (got is not None
                    and got[0] >= lim[0] - slack and got[1] >= lim[1] - slack
                    and got[2] <= lim[2] + slack and got[3] <= lim[3] + slack)

        # The real failure: a long English line replacing short vertical
        # Japanese, in a bubble whose outline the flood cannot trust. The
        # safe box is the proven clear space; ink must not leave it.
        blank = np.full((600, 500, 3), 255, "uint8")
        long_en = "I'D RATHER BE DATING A GIRL MY AGE"
        r_safe = Region(long_en, (300, 150, 360, 400), 26,
                        safe_box=(290, 140, 380, 420))
        got = ink_box(typeset_page(blank, [r_safe], fp, uppercase=True))
        check("long English stays inside the measured safe box",
              inside(got, (290, 140, 380, 420)))

        # ...and the same page with the TEXT SIZE slider pushed to 200%.
        # The slider used to run after every constraint, so it could put
        # ink outside a bubble that had just been fitted correctly.
        got2 = ink_box(typeset_page(blank, [r_safe], fp, uppercase=True,
                                    scale=2.0))
        check("the TEXT SIZE slider cannot push ink out of the bubble",
              inside(got2, (290, 140, 380, 420)))

        # A trusted balloon is a real container; ink stays in it too.
        r_bal = Region(long_en, (200, 200, 260, 340), 26,
                       balloon_box=(150, 150, 330, 400),
                       balloon_area=180 * 250)
        got3 = ink_box(typeset_page(blank, [r_bal], fp, uppercase=True))
        check("a trusted balloon contains the ink",
              inside(got3, (150, 150, 330, 400)))

        # The ink must land where it was MEASURED. textbbox() puts a
        # capital's ink ~10% of the size below the draw point; drawing at
        # the slot top pushed every block down past the space containment
        # had just proved (11 px on the stress suite's large page).
        for _t in ("WHAT", "HEY YOU THERE"):
            _ib = ink_box(typeset_page(np.full((400, 800, 3), 255, "uint8"),
                                       [Region(_t, (100, 100, 700, 260), 200,
                                               safe_box=(100, 100, 700, 260))],
                                       fp))
            check("large type is centred where it was measured (%s)" % _t,
                  _ib is not None and abs((_ib[1] + _ib[3]) / 2.0 - 180) <= 2)
        one = ink_box(typeset_page(blank, [Region(
            "HELLO", (150, 250, 350, 330), 40,
            balloon_box=(100, 200, 400, 380), balloon_area=300 * 180)], fp))
        check("a single line is vertically centred in its balloon",
              one is not None and abs((one[1] + one[3]) / 2.0 - 290) <= 3)

        # Page-level ceiling: one short line in a big space is not set
        # several times larger than everything else on the page.
        pg4 = np.full((1684, 1190, 3), 255, "uint8")
        body = [Region("OH...", (880, 334, 923, 425), 36),
                Region("OH...", (308, 481, 333, 564), 24),
                Region("SOMETHING", (100, 1200, 160, 1300), 41)]
        shout = Region("I...!", (560, 246, 660, 453), 79,
                       balloon_box=(400, 150, 820, 550), balloon_area=420 * 400)
        lf3 = _pick_font(fp)
        ref = page_reference_size(body + [shout])
        _lo, hi_ref = choose_size_bounds(shout, 1.0, 1684, page_ref=ref)
        _lo, hi_raw = choose_size_bounds(shout, 1.0, 1684)
        check("a short line in a roomy balloon is capped near the page's size",
              hi_ref <= max(79, int(ref * 1.3)) and hi_ref < hi_raw)
        check("page reference ignores empty regions",
              page_reference_size([Region("", (0, 0, 9, 9), 500),
                                   Region("A", (0, 0, 9, 9), 30)]) == 30)
        check("no regions -> no reference", page_reference_size([]) is None)

        # The TEXT SIZE slider may not take text below the minimum size.
        r_min = Region("YOU'RE SERIOUSLY GROSS!", (143, 968, 226, 1090), 83,
                       balloon_box=(98, 935, 274, 1099), balloon_area=62608)
        pgm = np.full((1684, 1190, 3), 255, "uint8")
        T_out = typeset_page(pgm, [r_min], fp, min_font=16, scale=0.5)
        ib = ink_box(T_out)
        check("the slider cannot push text below min size",
              ib is not None and (ib[3] - ib[1]) >= 16 * 0.6)

        # Off-centre placement: the fitted area sits to one side of the
        # proven space, which is exactly how "with my mom" ended up right
        # of its bubble. The block must slide back in, not hang over.
        cx_, y_ = place_block(120, 40, (300, 200, 380, 260),
                              (100, 100, 300, 300), 500, 600)
        check("a block centred off to one side is slid back inside",
              cx_ - 60 >= 100 and cx_ + 60 <= 300)
        cx2, _y2 = place_block(120, 40, (150, 150, 250, 250),
                               (100, 100, 300, 300), 500, 600)
        check("a block that already fits is left centred", abs(cx2 - 200) < 1)

        # The shrink loop itself, and its floor.
        lf2, m2 = _pick_font(fp), _make_measure(
            ImageDraw.Draw(Image.new("RGB", (10, 10))))
        f0 = lf2(90)
        l0 = ["WAY TOO BIG"]
        b0 = _block_size(l0, f0, m2, 16)
        s1, l1, w1, h1, n1 = contain_block("WAY TOO BIG", l0, 90, b0[0], b0[1],
                                           (0, 0, 160, 300), lf2, m2)
        check("an oversized block is shrunk until it fits",
              n1 > 0 and w1 <= 160 and h1 <= 300)
        s2, _l2, _w2, _h2, _n2 = contain_block(
            "WAY TOO BIG", l0, 90, b0[0], b0[1], (0, 0, 20, 20), lf2, m2,
            floor=30)
        check("but never below the user's minimum font", s2 >= 30)
        # The real 2026-09-11 fault: containment shrank ONE pixel and
        # re-wrapped as "RATH / ER / DATI / NG" instead of shrinking on.
        _txt = "I'D RATHER BE DATING A GIRL MY AGE"
        _f = lf2(34)
        _l = _wrap(_txt, _f, 400, m2)[0]
        _b = _block_size(_l, _f, m2, 6)
        _s, _lc, _w, _h, _n = contain_block(_txt, _l, 34, _b[0], _b[1],
                                           (0, 0, 125, 600), lf2, m2)
        check("containment shrinks rather than breaking a word",
              [t for ln in _lc for t in ln.split()] == _txt.split()
              and _w <= 125)
        _s1, _l1, _w1, _h1, _ = contain_block(
            "HAAAAAAAAAAAAAAAAAAAA", ["HAAAAAAAAAAAAAAAAAAAA"], 40, 900, 40,
            (0, 0, 120, 600), lf2, m2)
        check("...but a single long scream may still be split to fit",
              _w1 <= 120 and _s1 > 6)
        _hy = _wrap("FUMIKO-SAN'S MAKO", lf2(20), m2("FUMIKO-SAN", lf2(20))[0],
                    m2)
        check("a long compound breaks at its hyphen, not mid-word",
              _hy[0][0].endswith("FUMIKO-") and not _hy[1])
        _ohw = max(m2("OH", lf2(40))[0], m2("~~...", lf2(40))[0]) + 1
        _oh = _wrap("OH~~...", lf2(40), _ohw, m2)
        check("a drawn-out sound breaks before its tilde, not between letters",
              _oh[0][0] == "OH" and not _oh[1])
        check("only a LONG single token may be split between letters",
              _long_token("HAAAAAAAAA") and not _long_token("OH~~...")
              and not _long_token("EMPLOYMENT!?")
              and not _long_token("TWO WORDS HERE"))
        check("hyphen breaks leave dashes and numbers alone",
              _HYPHEN_BREAK.split("--") == ["--"]
              and _HYPHEN_BREAK.split("5-10") == ["5-10"])
        s3, _l3, _w3, _h3, n3 = contain_block("OK", ["OK"], 20, 40, 24,
                                              (0, 0, 400, 400), lf2, m2)
        check("a block that already fits is left alone",
              n3 == 0 and s3 == 20)

        _say("hyphenation (only to rescue the size floor):")
        def _hp(wd):
            return {wd[:k] + "-" + wd[k:] for k, s_ in _hyphen_points(wd) if s_ <= 2}
        check("CONCENTRATE breaks at a syllable",
              "CONCEN-TRATE" in _hp("CONCENTRATE"))
        check("EMBARRASSED breaks between the doubled consonant",
              "EMBAR-RASSED" in _hp("EMBARRASSED"))
        check("prefixes and compounds break at the seam",
              "UN-AUTHORIZED" in _hp("UNAUTHORIZED")
              and "SOME-THING" in _hp("SOMETHING"))
        check("never inside a digraph or before an ending (SOMETH-ING, CUMM-ING)",
              "SOMETH-ING" not in _hp("SOMETHING") and "CUMM-ING" not in _hp("CUMMING")
              and not any(h.startswith("MAC-") for h in _hp("MACHINES")))
        check("short words and punctuation-led tails are never broken",
              _hyphen_points("BEHIND") == [] and _hyphen_points("...") == [])
        _nw = m2("CONCEN-", lf2(20))[0] + 2
        _hl, _hs = _wrap("CAN'T CONCENTRATE", lf2(20), _nw, m2, hyphenate=True)
        check("three dots or a dash make no scream of a word (UND / ERS / TOO / D...)",
              not _long_token("UNDERSTOOD...") and not _long_token("-THEREFORE,") and _long_token("HAAAAAAAAA"))
        _cl = [fit_text(w_, 58, 150, lf2, m2, min_size=16, max_size=60)[1]
               for w_ in ("UNDERSTOOD...", "-THEREFORE,", "IT'S DIFFERENT.", "AS EXPECTED.", "FURTHERMORE,")]
        check("a word is cut at a syllable when one fits, also in a stack",
              [w_[:_cut_word(w_, None, n_, lambda s_, _f: (len(s_), 1))] for w_, n_ in
               (("SOMETHING", 8), ("DISCOMFORT.", 7), ("THEREFORE,", 8))] == ["SOME", "DISCOM", "THERE"]
              and ["".join(u_) for c_ in vertical_layout(["THEREFORE,"], 20, 200, 6 * (m2("H", lf2(20))[1] + max(1, int(20 * _STACK_GAP))),
                                                         lf2, m2)[0] for u_ in c_] == ["THERE-", "FORE,"])
        check("the page check sees a chopped word, not a hyphen or a stack",
              cut_words("AN ENHANCEMENT!", ["AN", "ENHANC", "EMENT!"]) == ["ENHANCEMENT!"]
              and not cut_words("AN ENHANCEMENT!", ["AN EN-", "HANCEMENT!"])
              and not cut_words("THANKS!", list("THANKS!")) and not cut_words("I SEE NOW.", ["I SEE", "NOW."]))
        check("a real word is never cut without a hyphen",
              all("".join(ls_).replace("-", "").replace(" ", "") == w_.replace("-", "").replace(" ", "")
                  and all(a_.endswith("-") or a_ in w_.split() for a_ in ls_[:-1])
                  for ls_, w_ in zip(_cl, ("UNDERSTOOD...", "-THEREFORE,", "IT'S DIFFERENT.", "AS EXPECTED.", "FURTHERMORE,"))))
        check("wrap hyphenates a too-wide word when asked, and it is not a split",
              "CONCEN-" in _hl and "TRATE" in _hl and not _hs)
        check("...and never when not asked",
              _wrap("CAN'T CONCENTRATE", lf2(20), _nw, m2)[1] is True)
        check("a lone '~' or '!!' never starts a line",
              all(not ln.startswith(("~", "!")) for ln in
                  _wrap("SOOO PRETTY~", lf2(30), m2("SOOO PRETTY", lf2(30))[0] + 2, m2)[0]))
        _pg = np.full((300, 200, 3), 255, np.uint8)
        _hr = Region("CAN'T CONCENTRATE ON STUDYING?", (60, 40, 140, 260), 60,
                     balloon_box=(50, 30, 150, 270), balloon_area=100 * 240)
        _rep = []
        typeset_page(_pg, [_hr], fp, min_font=16, fill=0.8, report=_rep)
        _rep2 = []
        _hr2 = Region("I LIKE YOU", (60, 40, 140, 260), 60,
                      balloon_box=(50, 30, 150, 270), balloon_area=100 * 240)
        typeset_page(_pg, [_hr2], fp, min_font=16, fill=0.8, report=_rep2)
        check("a narrow balloon keeps a long word readable by hyphenating",
              _rep[0][2] >= 16 and any(ln.endswith("-") for ln in _rep[0][3]))
        check("text that fits is never hyphenated",
              not any(ln.endswith("-") for ln in _rep2[0][3]))

        _say("short sounds run top to bottom, like the Japanese:")
        check("a drawn-out sound in a tall box is stacked",
              stack_units("HAAAN", (0, 0, 60, 240)) == list("HAAAN"))
        check("a square text in a tall bubble is stacked, in a round one not",
              stack_units("HAH!", (10, 10, 50, 56), (0, 0, 53, 85)) == ["H", "A", "H", "!"]
              and stack_units("HAH!", (10, 10, 50, 56), (0, 0, 60, 66)) is None
              and stack_units("HAH!", (0, 0, 80, 30), (0, 0, 90, 130)) is None)
        check("a punctuation run stays one unit",
              stack_units("NN?", (0, 0, 60, 240)) == ["N", "N", "?"]
              and stack_units("OH!!", (0, 0, 60, 240)) == ["O", "H", "!!"])
        check("short words run top to bottom too (ALRIGHT!, YES)",
              stack_units("ALRIGHT!", (0, 0, 60, 240)) == list("ALRIGHT") + ["!"]
              and stack_units("YES", (0, 0, 60, 240)) == list("YES"))
        check("sentences, long words and wide boxes are never stacked",
              stack_units("I'M OK", (0, 0, 60, 240)) is None
              and stack_units("EMBARRASSED", (0, 0, 60, 240)) is None
              and stack_units("I'M", (0, 0, 60, 240)) is None
              and stack_units("HAAAN", (0, 0, 240, 60)) is None
              and stack_units("5TH", (0, 0, 60, 240)) is None)
        _sr = Region("HAAAN", (40, 30, 90, 270), 67,
                     balloon_box=(30, 20, 100, 280), balloon_area=70 * 260)
        _srep = []
        typeset_page(np.full((300, 140, 3), 255, np.uint8), [_sr], fp,
                     min_font=16, fill=0.8, report=_srep)
        check("...and drawn that way, bigger than a line across would be",
              _srep[0][3] == list("HAAAN") and _srep[0][2] >= 30)
        # small letters in a bubble that has the room (2026-12-24)
        import cv2 as _cv
        _lf = _pick_font(fp)
        _tall = np.zeros((140, 56), np.uint8)
        _cv.ellipse(_tall, (28, 70), (26, 68), 0, 0, 360, 1, -1)
        _tall = _tall.astype(bool)

        def _whole(words, units, mask, lines, **k):
            return _fit_whole(words, units, (mask, 100, 200), 20, _lf, _make_measure(ImageDraw.Draw(Image.new("L", (8, 8)))), True, False, lines, 16, **k)

        def _spill(fit, mask, extra=()):
            f_, bad = _lf(fit[0]), 0
            for l_, (x_, y_) in zip(fit[1], fit[2]):
                pg_ = Image.new("L", (mask.shape[1] + 200, mask.shape[0] + 200), 0)
                bx_ = ImageDraw.Draw(pg_).textbbox((0, 0), l_, font=f_)
                ImageDraw.Draw(pg_).text((x_ - 100 + 100 - (bx_[0] + bx_[2]) / 2.0, y_ - 200 + 100 - bx_[1]), l_, font=f_, fill=255)
                out_ = np.ones((mask.shape[0] + 200, mask.shape[1] + 200), bool)
                out_[100:100 + mask.shape[0], 100:100 + mask.shape[1]] = ~mask
                bad += int((out_ & (np.asarray(pg_) > 70)).sum())
            return bad
        _w1 = _whole("ARE YOU NOT THERE?", None, _tall, ["ARE YOU", "NOT THERE?"])
        check("a tall narrow bubble is filled with more lines, not with small ones",
              _w1 and len(_w1[1]) >= 4 and _w1[0] >= 11 and _spill(_w1, _tall) <= 4)
        _slim, _lf_was, _lf = mt_fonts.slim(mt_fonts.DEFAULT), _lf, _pick_font(mt_fonts.DEFAULT)
        check("our own font has a slim cut, another font has none",
              _slim and os.path.isfile(_slim) and mt_fonts.slim("comic shanns 2.ttf") is None)
        _ls = _pick_font(_slim)
        _w3 = _whole("IT SMELLS GROSS.", None, _tall, ["IT", "SMELLS", "GROSS."])
        _w4 = _whole("IT SMELLS GROSS.", None, _tall, ["IT", "SMELLS", "GROSS."], slim=(_ls, 16))
        check("a word too wide for its narrow bubble gets slim, bigger letters",
              _w3[0] < 16 and len(_w4) == 8 and _w4[7] is _ls and _w4[0] >= 16)
        _wide = np.ones((200, 260), bool)
        check("...a text that is big enough keeps the usual ones",
              len(_whole("OH NO", None, _wide, ["OH NO"], slim=(_ls, 16))) == 7)
        _w5 = _whole("THE PRINCIPLE OF NULLIFYING THE MAGIC ITSELF IS CORRECT", None, _tall, ["THE"], slim=(_ls, 16))
        check("...and no sentence is cut to pieces for it",
              len(_w5) == 7 or sum(l_.endswith("-") for l_ in _w5[1]) <= 1)
        _tl = _pick_font(mt_fonts.tall(mt_fonts.DEFAULT))
        check("our own font has a still narrower cut, another font has none",
              os.path.isfile(mt_fonts.tall(mt_fonts.DEFAULT)) and mt_fonts.tall("comic shanns 2.ttf") is None)
        _nar = np.ones((160, 44), bool)
        _w6 = _whole("BREASTS...", None, _nar, ["BREASTS..."], slim=(_ls, 16), part=False)
        _w7 = _whole("BREASTS...", None, _nar, ["BREASTS..."], slim=(_ls, _tl, 16), part=False)
        check("a word that stays small in slim letters gets the taller ones",
              len(_w7) == 8 and _w7[7] is _tl and _w7[0] >= 1.15 * _w6[0] and _w7[3] <= 44)
        check("...a word that has its size in slim letters does not",
              _whole("IT SMELLS GROSS.", None, _tall, ["IT", "SMELLS", "GROSS."], slim=(_ls, _tl, 16))[7] is _ls)
        _st = _whole("WHAT?", list("WHAT?"), np.ones((150, 34), bool), ["WHAT?"], slim=(_ls, _tl, 40))
        check("letters under one another stay so while they can be read", _st[5] and _st[0] >= 10)
        _loud = Region("EEEH", (0, 0, 90, 270), 90)
        _loud.japanese = "\u3048\u3048\u3048"
        _lf = _lf_was
        check("how big the Japanese was drawn is known", 70 <= _jp_size(_loud) <= 90)
        _half = _tall.copy()
        _half[:70] = False
        _w2 = _whole("OH NO", None, _half, ["OH NO"])
        check("letters keep off what is taken in the bubble",
              _w2 and all(y_ >= 200 + 70 for _x, y_ in _w2[2]) and _spill(_w2, _half) <= 4)
        _w3 = _whole("OH NO", None, _tall, ["OH NO"], foot=lambda s_: (20, 30, 3))
        check("...and leave room for the hearts under them",
              _w3 and _w3[2][-1][1] + 30 + 3 <= 200 + 140)
        check("whole words stay whole unless parting them makes the letters 20% bigger",
              not any(l_.endswith("-") for l_ in _whole("WONDERFUL", None, np.ones((60, 200), bool), ["WONDERFUL"])[1]))
    else:
        _say("  (no TTF found - skipped font tests)")

    _say("pieces of one balloon's speech (2026-09-28 pages):")
    _a = Region("YEEES... I'LL GO ALONG", (77, 1157, 170, 1379), 68,
                balloon_box=(30, 1120, 200, 1440), balloon_area=150 * 300)
    _b = Region("WITH IT...", (58, 1172, 98, 1422), 40,
                balloon_box=(30, 1120, 200, 1440), balloon_area=150 * 300)
    _rs_ = [_a, _b]
    check("two columns drawn over each other in one balloon are joined",
          merge_fragments(_rs_) == 1 and len(_rs_) == 1)
    check("...right column first, the way the Japanese reads",
          _rs_[0].text == "YEEES... I'LL GO ALONG WITH IT..."
          and _rs_[0].box == (58, 1157, 170, 1422))
    _d1 = Region("I GOT IT WRONG.", (1038, 1090, 1087, 1261), 47,
                 balloon_box=(820, 1000, 1170, 1600), balloon_area=300 * 500)
    _d2 = Region("PLEASE GO OUT WITH ME...!", (880, 1213, 997, 1555), 117,
                 balloon_box=(820, 1000, 1170, 1600), balloon_area=300 * 500)
    check("a double balloon (offset bubbles, flooded as one) stays two",
          merge_fragments([_d1, _d2]) == 0)
    _s1 = Region("YOU'D BE BETTER OFF", (346, 138, 467, 429), 121,
                 balloon_box=(60, 100, 500, 760), balloon_area=400 * 600)
    _s2 = Region("HAAAH~", (79, 198, 317, 740), 173,
                 balloon_box=(60, 100, 500, 760), balloon_area=400 * 600)
    _s3 = Region("I'M CUMMING", (310, 559, 376, 717), 65,
                 balloon_box=(60, 100, 500, 760), balloon_area=400 * 600)
    check("touching bubbles held apart by margins stay separate",
          merge_fragments([_s1, _s2, _s3]) == 0)
    _far = [Region("A B", (100, 100, 140, 300), 40, balloon_box=(80, 80, 400, 330)),
            Region("C D", (300, 100, 340, 300), 40, balloon_box=(80, 80, 400, 330))]
    check("columns far apart in a wide balloon stay separate",
          merge_fragments(_far) == 0)

    _say("real bubble outlines (mt_bubbles, 2026-10-28):")
    try:
        import mt_bubbles as _MB
        import cv2 as _cv2b
        _el = np.zeros((300, 200), np.uint8)
        _cv2b.ellipse(_el, (100, 150), (95, 145), 0, 0, 360, 1, -1)
        _det = {"bubbles": [(_el > 0, 400, 100, (400, 100, 600, 400))], "free": [],
                "units": [(_el > 0, 400, 100, (400, 100, 600, 400), 0)]}
        check("a piece on the outline is in that bubble",
              _MB.bubble_of((470, 200, 530, 300), _det) == 0)
        check("a piece off every outline is free text (left as drawn)",
              _MB.is_free_text((50, 50, 150, 150), _det))
        _sec = list(_MB.sections(_det, [("right", (520, 150, 560, 300)),
                                        ("left", (440, 200, 480, 350))]).values())[0]
        _sm_ = {k: m for k, m, _b in _sec}

        def _owns(k, x, y):
            m, x0, y0 = _sm_[k]
            return (0 <= y - y0 < m.shape[0] and 0 <= x - x0 < m.shape[1]
                    and bool(m[y - y0, x - x0]))
        check("two pieces in one bubble each get their own part of it",
              len(_sec) == 2 and _owns("right", 540, 225) and _owns("left", 460, 275)
              and not _owns("left", 540, 225) and not _owns("right", 460, 275))
        _ma = list(_MB.sections(_det, [("only", (470, 200, 530, 300))]).values())[0]
        check("a piece alone in its bubble gets the whole outline",
              _ma[0][2] == (400, 100, 600, 400))
        # p15: one block glued from two speakers' bubbles is still bubble text
        _two = {"bubbles": [(np.ones((100, 100), bool), 0, 0, (0, 0, 100, 100)),
                            (np.ones((100, 100), bool), 120, 0, (120, 0, 220, 100))],
                "free": [], "units": []}
        _two["units"] = [b + (i,) for i, b in enumerate(_two["bubbles"])]
        check("a block over two bubbles is not 'outside'",
              not _MB.is_free_text((40, 10, 180, 90), _two))
        _gl = _MB.split_lines([(130, 10, 150, 90), (60, 10, 80, 90), (20, 10, 40, 90)], _two)
        check("...its lines split by bubble, right-hand bubble first",
              _gl is not None and len(_gl) == 2 and _gl[0] == [[130, 10, 150, 90]]
              and len(_gl[1]) == 2)
        check("lines all in one bubble are not split",
              _MB.split_lines([(60, 10, 80, 90), (20, 10, 40, 90)], _two) is None)
        # 2026-12-24: EHH~ drawn beside a bubble was glued to the speech inside it
        _bs = _MB.split_lines([(130, 10, 150, 90), (60, 10, 80, 90), (240, 10, 270, 90)], _two)
        check("a word beside the bubbles is a speech of its own",
              _bs is not None and [[240, 10, 270, 90]] in _bs and len(_bs) == 3)
        check("...unless it turned out to be no words",
              len(_MB.split_lines([(130, 10, 150, 90), (60, 10, 80, 90), (240, 10, 270, 90)], _two,
                                  beside=False)) == 2)
        if fp:
            def _on_art(frame):
                pg_ = np.full((300, 300, 3), 235, np.uint8)
                if frame:
                    pg_[100:200, 104:107] = pg_[100:200, 193:196] = 20       # a label's frame
                r_ = Region("HAH", (100, 100, 200, 200), 90, japanese="はぁ")
                r_.outside = True
                rep_ = []
                out_ = np.asarray(typeset_page(pg_, [r_], fp, uppercase=True, min_font=16, report=rep_))
                return rep_[0][2], pg_, out_
            _s0, _p0, _o0 = _on_art(False)
            check("a shout drawn big on the artwork stays big, in its own place",
                  _s0 >= 30 and not (np.abs(_o0.astype(int) - _p0).max(axis=2) > 60)[:, :92].any())
            _s1, _p1, _o1 = _on_art(True)
            check("...and off the frame drawn round it",
                  not (np.abs(_o1.astype(int) - _p1).max(axis=2) > 100)[100:200, 104:107].any())
        # 2026-10-29: grey rectangular text boxes are no bubble to the models;
        # their dialogue is lettered inside its own box, not left in Japanese
        if fp:
            _gb = np.full((500, 700, 3), 255, np.uint8)
            _gb[100:360, 200:330] = 150                  # the grey box
            _ro = Region("YOU'VE BEEN THRUSTING THE SAME SPOT", (240, 130, 290, 330), 40)
            _ro.outside = True
            _og = np.asarray(typeset_page(_gb, [_ro], fp, uppercase=True))
            _ink = (np.abs(_og.astype(int) - _gb.astype(int)).sum(axis=2) > 60)
            _outside_box = _ink.copy()
            _outside_box[100:360, 200:330] = False
            check("text outside any bubble is lettered inside its own grey box",
                  int(_ink.sum()) > 0 and int(_outside_box.sum()) == 0)
        # 2026-10-29: "YOUR DICK." was 11 px upright in a 42 px grey column;
        # stacked one letter under another it reads down the box at a
        # readable size, still inside it
        if fp:
            _gs = np.full((400, 400, 3), 255, np.uint8)
            _gs[100:300, 180:225] = 150
            _rs = Region("YOUR DICK.", (188, 110, 218, 290), 33)
            _rs.outside = True
            _kw = dict(uppercase=True, fill=0.8, min_font=22)
            _img_s, _left = letter_vertical(_gs, [_rs], fp, _kw)
            _ink_s = np.abs(np.asarray(_img_s).astype(int) - _gs.astype(int)).sum(axis=2) > 60
            _out_s = _ink_s.copy()
            _out_s[100:300, 180:225] = False
            _cols = np.nonzero(_ink_s.any(axis=0))[0]
            _rows = np.nonzero(_ink_s.any(axis=1))[0]
            check("a one-column grey box gets its English stacked top to bottom, inside it",
                  _left == [] and int(_out_s.sum()) == 0 and len(_rows) > 2 * len(_cols))
            # a word the fit parted stays parted when the block is held in its box: it was
            # wrapped again in whole words and came out at half the size (page 107)
            _lined = np.full((400, 400, 3), 235, np.uint8)
            _lined[::6] = 150
            _rn = Region("WRITE IT DOWN ACCURATELY.", (165, 130, 232, 251), 65)
            _rn.outside = True
            _said = []
            typeset_page(_lined, [_rn], fp, report=_said, _dry=True, uppercase=True, fill=0.8, min_font=16)
            check("a word parted to fit a narrow place is not whole and tiny in the end",
                  bool(_said) and _said[0][2] >= 16)
            _wide = Region("YOUR DICK.", (120, 150, 280, 250), 33)
            _wide.outside = True
            _gw = np.full((400, 400, 3), 255, np.uint8)
            _gw[140:260, 110:290] = 150
            check("...but a box with room for upright text stays upright",
                  letter_vertical(_gw, [_wide], fp, _kw)[1] == [_wide])
            # several words in columns: the first on the right, read top to
            # bottom, then the next column to its left ("I LOVE YOU")
            _lay = vertical_layout(["I", "LOVE", "YOU"], 20, 80, 110, _pick_font(fp),
                                   _make_measure(ImageDraw.Draw(Image.new("L", (1, 1)))))
            check("vertical words fill a column top to bottom, then go left",
                  _lay is not None and len(_lay[0]) >= 2
                  and _lay[0][0][0] == ["I"] and _lay[0][-1][-1] == list("YOU"))
            check("punctuation stays on its letter when stacked",
                  _vertical_units("STOP!") == ["S", "T", "O", "P!"])
        # 2026-10-29: every page is checked, and the app lists what to look at
        _pb = np.full((300, 300, 3), 255, np.uint8)
        _pr = Region("HELLO", (100, 100, 200, 150), 30)
        _pr.shape_mask = (np.ones((60, 110), bool), 95, 95)
        _pr.drawn_box = (110, 110, 190, 140)
        _pa = _pb.copy()
        _pa[115:135, 115:185] = 0                        # lettering inside
        check("a page whose lettering stays inside passes the check",
              page_check(_pb, _pa, [_pr], [(_pr, "HELLO", 30, ["HELLO"], 1.0)],
                         min_font=24) == [])
        _pa2 = _pa.copy()
        _pa2[115:135, 200:240] = 0                       # ink past the bubble
        _pr.drawn_box = (110, 110, 240, 140)
        _n = page_check(_pb, _pa2, [_pr], [(_pr, "HELLO", 12, ["HELLO"], 1.0)], min_font=24)
        check("the check reports ink past the bubble and text far below the minimum",
              any("spills" in n for n in _n) and any("small text" in n for n in _n))
        check("the check reports English that is still Japanese",
              any("not translated" in n for n in page_check(
                  _pb, _pb, [], [(Region("あっ", (0, 0, 10, 10), 20), "", 0, [], None)])))
        # lettered onto that outline: never past it
        _pgb = np.full((600, 800, 3), 255, np.uint8)
        _rb = Region("SO THAT'S WHAT A SENSUAL MASSAGE IS FOR", (470, 180, 530, 330), 40)
        _rb.shape_mask, _rb.shape_box = (_el > 0, 400, 100), (400, 100, 600, 400)
        _ob = typeset_page(_pgb, [_rb], fp, uppercase=True) if fp else None
        if _ob is not None:
            _ink = np.asarray(_ob)[..., 0] < 128
            _out = _ink.copy()
            _out[100:400, 400:600] &= ~(_el > 0)
            check("lettering stays inside the real outline", int(_out.sum()) == 0
                  and int(_ink.sum()) > 0)
    except ImportError:
        _say("  (mt_bubbles not found - skipped)")

    _say("text stays on the bubble's own paper (slanted bubbles):")
    _sp = np.zeros((700, 500, 3), np.uint8)
    _poly = np.array([[40, 20], [170, 30], [150, 280], [20, 270]], np.int32)
    try:
        import cv2 as _cv2
        _cv2.fillPoly(_sp, [_poly], (255, 255, 255))
        _cv2.polylines(_sp, [_poly], True, (0, 0, 0), 5)
        _pmk = paper_mask(_to_gray(_sp), (40, 40, 150, 260))
        check("a closed bubble gives its paper shape",
              _pmk is not None and _pmk[0].sum() > 20000)
        _open = np.full((300, 200, 3), 255, np.uint8)
        check("open paper (no closed bubble) keeps the rectangle rules",
              paper_mask(_to_gray(_open), (40, 40, 150, 260)) is None)
    except ImportError:
        _say("  (OpenCV not here - skipped)")

    _say("separate speeches in one bubble are lettered separately:")
    _cols = [(36, 591, 65, 761), (70, 578, 100, 767), (106, 581, 136, 770),
             (176, 523, 206, 765), (212, 524, 242, 763), (247, 524, 277, 710),
             (323, 524, 353, 651), (359, 524, 389, 744)]
    _tx = ["戻るから。", "私、部屋に", "それじゃあ", "無理させないでよね？",
           "うちのおばあちゃんに", "アンタ、あんまり", "大丈夫〜？", "おばあちゃん"]
    _en = ("GRANDMA, YOU OKAY~? YOU, DON'T PUSH MY GRANDMA TOO HARD, OKAY? "
           "WELL THEN, I'M HEADING BACK TO MY ROOM.")
    _ss = split_sections(_cols, _tx, _en)
    check("page 11: three groups -> three speeches, each where its Japanese is",
          _ss is not None and len(_ss) == 3 and _ss[0][1].startswith("GRANDMA")
          and _ss[2][1].startswith("WELL THEN") and _ss[0][0][0] > _ss[2][0][0])
    _pg = np.full((200, 300, 3), 255, np.uint8)
    for _x in (30, 60, 90, 200, 230):                 # 3 columns, gap, 2 columns
        _pg[20:180, _x:_x + 24] = (240, 10, 120)
    check("one detector box over two speeches: columns found in the ink",
          len(ink_columns(_pg, (20, 10, 270, 190))) == 5)
    # the whole path: a bubble with 3 + 2 columns, one detector box
    try:
        import cv2 as _cv, asyncio as _aio
        _bp = np.full((400, 420, 3), 255, np.uint8)
        _cv.ellipse(_bp, (210, 200), (200, 190), 0, 0, 360, (0, 0, 0), 6)
        for _x in (90, 120, 150, 250, 280):
            for _yy in range(90, 300, 30):
                _cv.line(_bp, (_x + 3, _yy), (_x + 21, _yy + 12), (240, 10, 120), 2)
                _cv.line(_bp, (_x + 12, _yy - 4), (_x + 12, _yy + 20), (240, 10, 120), 2)

        class _Qd:
            def __init__(self, pts, text, prob, *c):
                self.pts, self.text, self.prob = np.asarray(pts), text, prob

        class _Bk:
            def __init__(self, lines, texts=None, **k):
                self.lines = np.array(lines, dtype=np.int32)
                self.texts = texts or [""]
                self.text = "".join(self.texts)

        def _mk(ends, said="ああああああ"):
            _t = _Bk([np.array([[85, 80], [310, 80], [310, 310], [85, 310]])], ["あ" * 40])
            async def _ocr(qs):
                for _i, _q in enumerate(qs):     # right to left: groups 2 cols, then 3
                    _q.text, _q.prob = said + (ends if _i == 1 else ""), 0.9
                return qs
            return _aio.run(split_shapes(_bp, [_t], _ocr, _Qd, _Bk))
        _two = _mk("。")
        check("one box, two speeches -> two blocks, right one first",
              len(_two) == 2 and _two[0]._mt_shape[0] > _two[1]._mt_shape[0])
        check("...but a sentence broken over two groups stays one block",
              len(_mk("")) == 1)
        check("...and a second reading that lost letters is not taken, however many dots it has",
              len(_mk("。", "ああああ．．．．")) == 1)
    except ImportError:
        pass
    check("...each paired with the Japanese it translates",
          _ss is not None and _ss[0][2].startswith("おばあちゃん"))
    _tight = [(100, 100, 130, 300), (136, 100, 166, 300), (172, 100, 202, 300)]
    check("evenly spaced columns of one speech are never split",
          split_sections(_tight, ["", "", ""], "ONE. TWO. THREE.") is None)
    check("no split when the sentences cannot be matched to the groups",
          split_sections(_cols, _tx, "JUST ONE SENTENCE") is None)

    _say("the eraser is undone everywhere except the letters (book 2):")
    try:
        import cv2 as _cv2
        _bo = np.full((400, 400, 3), (200, 160, 140), np.uint8)       # skin
        _cv2.ellipse(_bo, (200, 200), (120, 160), 0, 0, 360, (255, 255, 255), -1)
        _cv2.ellipse(_bo, (200, 200), (120, 160), 0, 0, 360, (0, 0, 0), 5)
        for _yy in range(110, 290, 30):                              # pink letters
            _cv2.circle(_bo, (200, _yy), 9, (240, 5, 125), -1)
        _cv2.polylines(_bo, [np.array([[225, 280], [235, 292], [250, 270]], np.int32)],
                       False, (240, 5, 125), 6)                       # a heart beside
        _be = _bo.copy()
        _be[60:340, 60:340] = (236, 236, 236)                        # eraser: grey block
        _bf, _bn = erase_letters_only(_be, _bo, [([(188, 98, 212, 302)],
                                                   [(240, 5, 125), (255, 255, 255)], 30)])
        check("the bubble outline and the skin come back exactly",
              np.array_equal(_bf[195:205, 78:84], _bo[195:205, 78:84])
              and np.array_equal(_bf[70, 70], _bo[70, 70]))
        check("...the letters are gone and their paper is clean white",
              (_bf[100:300, 190:210] == 255).all())
        check("...and nothing outside the eraser's area is touched",
              np.array_equal(_bf[:55], _bo[:55]))
        _kb = erase_letters_only(_be, _bo, [], keep_boxes=[(180, 90, 220, 310)])[0]
        check("a region left untranslated keeps its original letters",
              np.array_equal(_kb[110:120, 195:205], _bo[110:120, 195:205]))

        # 2026-12-20: Google returned "好きです" unchanged; the bubble was
        # erased, nothing could be drawn, and a blank bubble shipped.
        class _UTB:
            text, translation, font_size, prob, vertical = "好きです！", "好きです", 30, 0.99, True
            lines = np.array([[[190, 100], [210, 100], [210, 300], [190, 300]]])
            xyxy = (190, 100, 210, 300)
            texts = ["好きです！"]
            def get_font_colors(self):
                return [(0, 0, 0), (255, 255, 255)]
        _uo = np.full((400, 400, 3), 255, np.uint8)
        _uo[110:290, 195:205] = 0                       # the Japanese ink
        _ui = np.full((400, 400, 3), 255, np.uint8)     # engine erased it
        _old = os.environ.get("MT_TS_BUBBLES")
        os.environ["MT_TS_BUBBLES"] = "0"
        try:
            _uout = np.asarray(render_from_engine(_ui, [_UTB()], fp, original_img=_uo))
        finally:
            if _old is None:
                os.environ.pop("MT_TS_BUBBLES", None)
            else:
                os.environ["MT_TS_BUBBLES"] = _old
        check("a translation the font cannot draw keeps the original lettering "
              "(never a blank bubble)",
              np.array_equal(_uout[110:290, 195:205], _uo[110:290, 195:205]))
    except ImportError:
        _say("  (OpenCV not here - skipped)")

    _say("split pieces get their OWN box (engine caches it):")
    class _TB:
        def __init__(self, prob):
            self.prob = prob
    check("a line the reader was unsure of (<0.6) is left as drawn",
          uncertain_region(_TB(0.35)) and not uncertain_region(_TB(0.9)))
    _tb2 = _TB(0.99)
    _tb2._mt_prob = 0.35
    check("...judged on the real confidence, not the engine's ~1.0", uncertain_region(_tb2))
    check("the ○○ name marks survive the font (OO-KUN, not -KUN)",
          clean_text("○○-kun") == "OO-kun")

    _say("the sweep takes forgotten ink, not the grain of the paper:")
    try:
        _so = np.full((220, 160, 3), 255, np.uint8)
        for _yy in range(40, 160, 24):
            _so[_yy:_yy + 14, 60:80] = 0                          # letters
        _sp = np.full((220, 160, 3), 255, np.uint8)               # ...erased
        _so[70:74, 84:88] = _sp[70:74, 84:88] = 90                # pale furigana left behind
        _so[100:106, 62:70] = _sp[100:106, 62:70] = 222           # shading of the paper
        sweep_specks(_sp, _so, [(56, 36, 90, 156)], (0, 0, 0))
        check("a pale leftover goes", _sp[70:74, 84:88].min() == 255)
        check("...shading stays, no white block in it", _sp[102, 66, 0] == 222)
    except ImportError:
        _say("  (OpenCV not here - skipped)")

    _say("paper painted by the eraser is told from bubble paper:")
    try:
        import cv2 as _cv2
        _sk = np.full((700, 700, 3), (200, 160, 140), np.uint8)   # skin
        _cv2.circle(_sk, (150, 150), 100, (255, 255, 255), -1)
        _cv2.circle(_sk, (150, 150), 100, (0, 0, 0), 4)
        _smeared = _sk.copy()
        _smeared[40:70, 40:150] = 255                            # eraser painted over skin
        _pm = paper_mask(_to_gray(_smeared), (120, 120, 180, 180))
        _hs = _cv2.cvtColor(_sk, _cv2.COLOR_RGB2HSV)
        _tp = _true_paper(_pm, _sk, _hs, _to_gray(_sk)) if _pm else None
        if _tp:
            _m, _ox, _oy = _tp
            check("white paint over skin is not bubble paper",
                  not _m[45 - _oy, 60 - _ox] and _m[150 - _oy, 150 - _ox])
        else:
            check("white paint over skin is not bubble paper", False)
    except ImportError:
        _say("  (OpenCV not here - skipped)")

    _say("hearts stay as drawn, only the words are translated:")
    _clr = Region("x", (100, 100, 160, 300), 60)
    _clr.deco_box = (110, 250, 150, 290)
    check("text is kept clear of hearts at the end of a vertical line",
          clear_of((90, 90, 170, 310), _clr) == (90, 90, 170, 250))
    check("hearts elsewhere leave the area alone",
          clear_of((90, 90, 170, 200), _clr) == (90, 90, 170, 200))
    try:
        import cv2 as _cv2
        _hp = np.full((320, 200, 3), 255, np.uint8)
        # a line of pink "text" (blocks) and a pink tick-heart after it
        _cv2.rectangle(_hp, (80, 60), (120, 100), (240, 20, 130), 4)
        _cv2.line(_hp, (80, 130), (120, 170), (240, 20, 130), 6)
        _cv2.polylines(_hp, [np.array([[86, 244], [98, 258], [118, 234]], np.int32)],
                       False, (240, 20, 130), 13)
        _found = find_hearts(_hp, (70, 50, 130, 280))
        check("a pink tick-heart after the words is found",
              len(_found) == 1 and _found[0][1] >= 225)
        _hr_ = [Region("HA", (70, 50, 130, 280), 60)]
        _gone = _hp.copy()
        _gone[220:275, 75:130] = 255                      # what the eraser did
        _back, _k = keep_hearts(_gone, _hp, _hr_)
        check("...and put back exactly as drawn, with the text kept clear",
              _k == 1 and np.array_equal(_back[235:262, 85:122], _hp[235:262, 85:122])
              and _hr_[0].deco_box is not None)
        _ring = np.full((200, 120, 3), 255, np.uint8)
        _cv2.circle(_ring, (60, 150), 14, (240, 20, 130), 5)
        _cv2.line(_ring, (40, 40), (80, 40), (0, 0, 0), 6)
        check("rings (the ○○ name marks) and black strokes are text",
              find_hearts(_ring, (30, 20, 90, 180)) == [])
    except ImportError:
        _say("  (OpenCV not here - heart tests skipped)")

    _say("watermark removal keeps the lines that cross it:")
    _wp = np.full((120, 200, 3), 255, np.uint8)
    _wp[100:110, 10:60] = 0                                    # the mark
    _wc = _wp.copy()
    check("a mark on blank paper is filled with the paper colour",
          clean_watermark(_wc, (10, 100, 60, 110)) and _wc[105, 30].tolist() == [255, 255, 255])
    _wl = _wp.copy()
    _wl[:, 70:73] = 0                                          # a panel line just right of it
    _wl[90:120, 40:42] = 0                                     # a line running under it
    check("a mark with line art under it is left to the inpainter",
          not clean_watermark(_wl, (10, 100, 60, 110)))
    _wmr = Region("AI LEARNING PROHIBITED", (0, 1757, 101, 1792), 35,
                  japanese="AI学習禁止無断転載禁止",
                  balloon_box=(0, 1700, 180, 1796), balloon_area=150 * 90)
    check("a credit hard against the edge is removed even in a closed corner",
          watermark_score(_wmr, 1280, 1796) >= 0.35)
    _wmb = Region("AI LEARNING PROHIBITED", (500, 900, 600, 940), 35,
                  japanese="AI学習禁止",
                  balloon_box=(470, 870, 630, 970), balloon_area=150 * 90)
    check("...but the same words in a balloon mid-page are dialogue",
          watermark_score(_wmb, 1280, 1796) == 0.0)

    _say("containment box (which evidence is trusted, and in what order):")
    _rb = Region("x", (200, 200, 260, 340), 26,
                 balloon_box=(150, 150, 330, 400), balloon_area=180 * 250,
                 safe_box=(100, 100, 400, 500))
    check("a trusted balloon wins over the safe box",
          containment_box(_rb, 0.9, 1000, 1000) == (150.0, 150.0, 330.0, 400.0))
    check("an untrusted balloon is still a bound, combined with the rest",
          containment_box(_rb, 0.2, 1000, 1000) == (170.0, 150.0, 290.0, 400.0))
    _rs = Region("x", (200, 200, 260, 340), 26, safe_box=(180, 120, 300, 300))
    check("with no balloon, the safe box bounds the growth",
          containment_box(_rs, 0.0, 1000, 1000) == (180.0, 130.0, 290.0, 340.0))
    _rn = Region("x", (200, 200, 260, 340), 26)
    _nb = containment_box(_rn, 0.0, 1000, 1000, contain=2.0)
    check("with no evidence at all, growth is bounded and symmetric",
          _nb == (170.0, 130.0, 290.0, 410.0))
    _rt = Region("x", (10, 10, 400, 400), 26, safe_box=(100, 100, 200, 200))
    check("never reports less room than the Japanese already used",
          containment_box(_rt, 0.0, 1000, 1000) == (10.0, 10.0, 400.0, 400.0))
    _re = Region("x", (10, 10, 90, 90), 26, safe_box=(-50, -50, 5000, 5000))
    check("never reports space off the page",
          containment_box(_re, 0.0, 500, 400) == (0.0, 0.0, 130.0, 130.0))
    _rp = Region("x", (400, 300, 480, 380), 26, safe_box=(0, 0, 5000, 5000))
    check("and clamps to the far edges too",
          containment_box(_rp, 0.0, 500, 400) == (360.0, 260.0, 500.0, 400.0))
    check("the outline counts as ink", stroke_for(120) == 10
          and stroke_for(120, outline=False) == 0)

    _say("\nALL PASS" if ok else "\nFAILURES ABOVE")
    sys.exit(0 if ok else 1)
