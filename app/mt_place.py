"""
mt_place.py  -  the last step of the lettering: where the block goes
====================================================================
mt_typeset decides the size, the lines, word splits and stacked letters. This
only moves the finished block (and makes it a little smaller when nothing
else helps) so that it

  1. never lies on another speech in the same bubble
  2. stays off what is drawn inside the bubble (a face, a hand, hearts)
  3. sits in the middle of the free space, with air to the outline

settle(...) looks at every position in the bubble's real shape. It tries the
strictest wish first and gives way step by step; if no position is better
than the one it was given, that one is kept. MT_TS_SETTLE=0 turns it off.
"""
from __future__ import annotations

import numpy as np

TRACE = None            # a list here collects what was placed (tests)


def share(mask, ox, oy, own, others):
    """The part of a bubble nearer to this speech's Japanese than to any
    other's. Boxes are (x1, y1, x2, y2) on the page."""
    h, w = mask.shape
    inside = [b for b in others
              if 0 <= (b[0] + b[2]) / 2 - ox < w and 0 <= (b[1] + b[3]) / 2 - oy < h
              and mask[int((b[1] + b[3]) / 2 - oy), int((b[0] + b[2]) / 2 - ox)]]
    if not inside:
        return mask
    ys, xs = np.mgrid[0:h, 0:w]

    def far(b):
        dx = np.maximum(np.maximum(b[0] - ox - xs, xs - (b[2] - ox)), 0)
        dy = np.maximum(np.maximum(b[1] - oy - ys, ys - (b[3] - oy)), 0)
        return np.hypot(dx, dy)
    mine = far(own)
    out = mask.copy()
    for b in inside:
        out &= mine <= far(b)
    return out if out.any() else mask


def inside(gray, mask, ox, oy):
    """The bubble within its own drawn outline, or None when that changes nothing.

    The found shape often reaches a little over the outline. drawings() then took
    the outline for a drawing in the bubble, and the text was made small to keep
    away from it (2026-12-22: 76 of 83 shrunk texts of one book)."""
    import cv2
    h, w = mask.shape
    if ox < 0 or oy < 0 or oy + h > gray.shape[0] or ox + w > gray.shape[1] or int(mask.sum()) < 400:
        return None
    sub = gray[oy:oy + h, ox:ox + w].astype(np.float32)
    core = cv2.erode(np.pad(mask, 1).astype(np.uint8), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0
    if not core.any():
        return None
    paper = mask & (np.abs(sub - float(np.median(sub[core]))) <= 45)
    n, lab, st, _ = cv2.connectedComponentsWithStats(paper.astype(np.uint8), connectivity=4)
    if n < 2:
        return None
    room = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    # its holes are marks standing free in the bubble: small ones may be covered
    n, lab, st, _ = cv2.connectedComponentsWithStats(np.pad(~room, 1, constant_values=True).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if i != lab[0, 0] and st[i, cv2.CC_STAT_AREA] < 0.004 * mask.sum():
            room |= (lab == i)[1:-1, 1:-1]
    room &= mask
    if not 0.5 * mask.sum() <= room.sum() < 0.98 * mask.sum():
        return None
    room = cv2.erode(np.pad(room, 1).astype(np.uint8), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0
    return room if room.any() else None


def ink_under(gray, rects, paper, around=2):
    """Pixels of drawing under the lines, with 2 px around them."""
    n = 0
    for x1, y1, x2, y2 in rects:
        p = gray[max(0, int(y1) - around):max(0, int(np.ceil(y2)) + around),
                 max(0, int(x1) - around):max(0, int(np.ceil(x2)) + around)]
        n += int((np.abs(p.astype(np.float32) - paper) > 90).sum())
    return n


def step_aside(gray, rects, home, taken, air):
    """How far (dx, dy) lettering outside the bubbles moves to get off a drawing, without
    leaving the place where its Japanese stood (`home`): a text in the sky whose last line
    reached the bushes goes up a little (page 026 of a book, 2026-12-24). (0, 0) when it
    stands well, or no place there has clearly less drawing under the letters.
    English is wider than the column it replaces: YOU'RE THOROUGH ran over the frame of the
    panel with paper free on its other side. Sideways it may go as long as the middle of the
    Japanese stays well under it, up and down with a third of its height past it (2026-12-24).
    On plain paper only: on tone or speed lines every place has ink, and it jumped about."""
    x1, y1 = min(q[0] for q in rects), min(q[1] for q in rects)
    x2, y2 = max(q[2] for q in rects), max(q[3] for q in rects)
    a, b, c, d = (int(v) for v in home)
    under = gray[max(0, b):d, max(0, a):c]
    if under.size == 0:
        return 0, 0
    paper = float(np.median(under))
    size = sum((q[2] - q[0]) * (q[3] - q[1]) for q in rects)
    now = ink_under(gray, rects, paper)
    plain = paper > 170 and float((np.abs(under.astype(np.float32) - paper) < 30).mean()) > 0.85
    if now < (4 if plain else 0.02 * size):
        return 0, 0
    # letters that barely touch something (the dots on a hood) move a little, not across the panel
    slight = plain and now < max(8, 0.006 * size)
    sides = max(0, int(min(0.15 * (c - a), 24)))
    lean, mid, over = 0.15 * (x2 - x1), (a + c) / 2.0, 0.35 * (y2 - y1)
    left_, right_ = max(0, x1 - a + sides), max(0, c + sides - x2)
    if plain:
        left_, right_ = max(left_, x2 - lean - mid), max(right_, mid - x1 - lean)
    else:
        over = 0
    best = clear = None
    for dy in range(-int(max(0, y1 - b + over)), int(max(0, d + over - y2)) + 1, 2):
        if y1 + dy < 2 or y2 + dy > gray.shape[0] - 2:
            continue
        for dx in range(-int(left_), int(right_) + 1, 3) or (0,):
            if x1 + dx < 2 or x2 + dx > gray.shape[1] - 2:
                continue
            far = abs(dy) + 1.5 * abs(dx)
            if clear and far >= clear[0] or slight and far > 24:
                continue
            if any(x1 + dx < q[2] + air and x2 + dx > q[0] - air and y1 + dy < q[3] + air and y2 + dy > q[1] - air for q in taken):
                continue
            moved = [(q[0] + dx, q[1] + dy, q[2] + dx, q[3] + dy) for q in rects]
            left = ink_under(gray, moved, paper, 4)
            if left == 0:
                clear = (far, dx, dy)
            elif left <= 0.25 * now and (best is None or far < best[0]):
                best = (far, dx, dy)
    return (clear or best or (0, 0, 0))[1:]


def drawings(gray, mask, ox, oy):
    """What is drawn inside a bubble on the erased page -> (big, small) masks.
    big: a face, a hand. small: sweat drops and motion ticks."""
    import cv2
    h, w = mask.shape
    big, small = np.zeros_like(mask), np.zeros_like(mask)
    sub = gray[max(0, oy):oy + h, max(0, ox):ox + w]
    if sub.shape != mask.shape or int(mask.sum()) < 400:
        return big, small
    side = min(np.ptp(np.nonzero(mask)[0]), np.ptp(np.nonzero(mask)[1])) + 1
    k = max(3, int(side * 0.04)) | 1             # leave the outline itself out
    core = cv2.erode(np.pad(mask, 1).astype(np.uint8), np.ones((k, k), np.uint8))[1:-1, 1:-1] > 0
    if not core.any():
        return big, small
    paper = float(np.median(sub[core]))
    ink = (np.abs(sub.astype(np.float32) - paper) > 45) & core
    n, lab, st, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    for i in range(1, n):
        _x, _y, cw, ch, area = (int(v) for v in st[i])
        if area < 25:
            continue
        shape = lab == i
        if min(cw, ch) >= 0.12 * side and area >= 0.008 * mask.sum():
            big |= cv2.dilate(shape.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        else:
            small |= cv2.dilate(shape.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return big & mask, small & mask


def _spots(free, rects):
    """Every offset (dy, dx) of the block at which all its lines are on free
    ground: a boolean map, index = offset + (oy0, ox0)."""
    h, w = free.shape
    total = np.zeros((h + 1, w + 1), np.int32)
    total[1:, 1:] = np.cumsum(np.cumsum(~free, 0), 1)
    x0, y0 = min(r[0] for r in rects), min(r[1] for r in rects)
    x1, y1 = max(r[2] for r in rects), max(r[3] for r in rects)
    nx, ny = w - (x1 - x0), h - (y1 - y0)
    if nx < 1 or ny < 1:
        return None, 0, 0
    bad = np.zeros((ny, nx), np.int32)
    for a, b, c, d in rects:
        a, c, b, d = a - x0, c - x0, b - y0, d - y0
        bad += (total[d:d + ny, c:c + nx] - total[b:b + ny, c:c + nx]
                - total[d:d + ny, a:a + nx] + total[b:b + ny, a:a + nx])
    return bad, x0, y0


def _rects(lines, tops, pad):
    """Whole-pixel boxes of the lines, block-relative, with air around them."""
    return [(int(np.floor(cx - w / 2.0 - pad)), int(np.floor(y - pad)),
             int(np.ceil(cx + w / 2.0 + pad)), int(np.ceil(y + h + pad)))
            for (w, h), (cx, y) in zip(lines, tops)]


def settle(lines, sizes, pos, mask, ox, oy, big, small, taken, air, tight, home=None):
    """-> (dx, dy, kind) to move the block by, or None.

    lines   their (w, h);  pos  their (centre x, top y) on the page
    mask    free shape of the bubble, its corner at (ox, oy)
    big, small   drawings;  taken  mask of other speeches already lettered
    air     the clearance a letterer leaves;  tight  the least there may be
    home    centre to aim for (page x, y); default: middle of the free space
    """
    local = [(cx - ox, y - oy) for cx, y in pos]
    clean = mask & ~big & ~small & ~taken
    found = []                                # (cost, spot): off-centre against less air
    for ground, pad, kind, cost in (
            (clean, air * 1.5, "clear", 0.0),
            (clean, air, "clear", 0.25),
            (clean, max(tight, air * 0.7), "clear", 0.6),
            (mask & ~big & ~taken, air, "over ticks", 0.0),
            (mask & ~big & ~taken, tight, "tight", 0.0)):
        if cost == 0.6 and not found:
            continue                          # full air nowhere: that is "tight", see below
        if kind != "clear" and found:
            break
        if not ground.any():
            continue
        rects = _rects(lines, local, pad)
        bad, x0, y0 = _spots(ground, rects)
        if bad is None or not (bad <= 1).any():
            continue
        ys, xs = np.nonzero(bad <= 1)
        # block centre at each good offset, against the middle of the ground
        bw, bh = max(r[2] for r in rects) - x0, max(r[3] for r in rects) - y0
        if home is None:
            gy, gx = np.nonzero(mask & ~big & ~taken)
            hx, hy = (gx.min() + gx.max()) / 2.0, (gy.min() + gy.max()) / 2.0
            hx, hy = (hx + gx.mean()) / 2.0, (hy + gy.mean()) / 2.0
        else:
            hx, hy = home[0] - ox, home[1] - oy
        away = np.hypot(xs + bw / 2.0 - hx, ys + bh / 2.0 - hy)
        i = int(np.argmin(away))
        got = float(xs[i] - x0), float(ys[i] - y0), kind
        if kind != "clear":
            return got
        found.append((away[i] + cost * sizes, got))
    return min(found)[1] if found else None


def corridor(edges, box, area):
    """`area` of a text outside the bubbles, cut at the outline of the bubble beside it. The first
    layout did not know the outline, and stood when no better place was found: JUST LOWER IT
    DOWN FOR NOW. ran over I'LL GIVE IT A TRY. in the next bubble (page 88, 2026-12-25)."""
    H, W = edges.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    a, b, c, d = area
    left, right = max(0, int(min(a, x1))), min(W, int(max(c, x2)))
    seen = np.flatnonzero(edges[max(0, y1):min(H, y2), left:right].any(axis=0)) + left
    mid = (x1 + x2) / 2.0
    lo, hi = seen[seen < mid], seen[seen >= mid]
    new = (max(a, lo.max() + 4) if len(lo) else a, b, min(c, hi.min() - 4) if len(hi) else c, d)
    # what it loses on one side it may take on the other, as far as the page is empty there
    if new[2] - new[0] >= x2 - x1:
        return new
    if len(lo) and not len(hi):
        new = (new[0], b, min(W - 6, c + new[0] - a), d)
    elif len(hi) and not len(lo):
        new = (max(6, a - (c - new[2])), b, new[2], d)
    # the Japanese itself stands across the outline: nothing to go by
    return new if new[2] - new[0] >= 0.5 * (x2 - x1) and new[2] - new[0] >= 24 else area


def open_spot(gray, box, others, fit, scale=0.92, was=None, cell=8, broken=False, own=False, need=0, split=False, edges=None):
    """Room for lettering that stands in no bubble: (area, size, share of it on art) or None.

    Vertical Japanese leaves a ribbon, and English squeezed into it came out tiny
    beside empty paper, or on a panel line (2026-12-22). Tries wider spaces around
    `box` on the erased page `gray` and slides the block to the calmest place:
    big letters first, then off the drawing, then near where the Japanese was.
    `others`: boxes it may not touch. fit(area, share) -> (size, width, height)
    with letters of at most that share of the largest size (or of `size`, its third argument); `was`:
    the same three as it stands now; None when no spot is better than that one.
    `own`: where the Japanese stood counts as clean paper: the artist lettered it, and what
    is there now was filled in by the eraser. For text that would come out far too small.
    `need`: a width to try as well, for the longest word.
    `edges`: the outlines of the page's bubbles, as pixels: it never stands across one.
    `split`: it stands there with a word split, which has to be worth 20%: whole words
    elsewhere may be that much smaller.
    `broken`: as it stands now words are cut up anywhere (WE / RE), so any spot is better."""
    import cv2
    H, W = gray.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    far = int(max(bw, bh))
    ox, oy = max(0, int(x1) - far), max(0, int(y1) - far)
    part = np.ascontiguousarray(gray[oy:min(H, int(y2) + far), ox:min(W, int(x2) + far)]).astype(np.uint8)
    drawn = np.abs(cv2.Laplacian(part, cv2.CV_32F, ksize=3)) > 90
    dark = (part < 110).astype(np.uint8)
    lines = (cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, 45), np.uint8))
             | cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((45, 1), np.uint8))) > 0
    # a solid black area is no line: only thin ones count
    lines &= cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) == 0
    if edges is not None:                        # the outlines of the bubbles, straight or not
        lines |= edges[oy:oy + part.shape[0], ox:ox + part.shape[1]]
    bare = np.ones(part.shape, bool)
    if own:
        bare[max(0, int(y1) - oy):max(0, int(y2) - oy), max(0, int(x1) - ox):max(0, int(x2) - ox)] = False
    ch, cw = part.shape[0] // cell, part.shape[1] // cell
    if ch < 2 or cw < 2:
        return None

    def grid(m):
        m = m[:ch * cell, :cw * cell].reshape(ch, cell, cw, cell).any(axis=(1, 3))
        return cv2.integral(m.astype(np.uint8))
    art, rule = grid((drawn | (dark > 0)) & bare), grid(lines)
    # a solid black shape (hair, clothes) under the letters is the worst place
    solid = grid((cv2.erode(dark, np.ones((9, 9), np.uint8)) > 0) & bare)
    walls = [(b[0] - ox - 5, b[1] - oy - 5, b[2] - ox + 5, b[3] - oy + 5) for b in others]

    def under(table, a, b, c, d):
        # places over the edge are asked too, and thrown out later: one page failed on it (2026-12-25)
        a, c = (np.clip(v, 0, cw).astype(int) for v in (a // cell, -(-c // cell)))
        b, d = (np.clip(v, 0, ch).astype(int) for v in (b // cell, -(-d // cell)))
        return (table[d, c] - table[b, c] - table[d, a] + table[b, a]) / np.maximum(1, (c - a) * (d - b))

    cx, cy = (x1 + x2) / 2 - ox, (y1 + y2) / 2 - oy
    widest = min(max(1.3 * bw, 0.75 * bh, need), 0.45 * W)
    tall = bh * 1.1 if bh > 1.5 * bw else bh * 1.6
    least, bar, over_now, calm = (was[0] if was else 0), 0.0, 0.0, 0.0
    if was:
        w_, h_ = was[1] / 2, was[2] / 2
        now = [np.array([v]) for v in (max(0, cx - w_), max(0, cy - h_), cx + w_, cy + h_)]
        # Striped or dotted paper is "drawn" everywhere, and no place seemed better than
        # the tiny one: then what the calmest place in reach has counts as paper.
        gx_, gy_ = (v.ravel() for v in np.meshgrid(np.arange(0, max(1, part.shape[1] - 2 * w_), cell),
                                                   np.arange(0, max(1, part.shape[0] - 2 * h_), cell)))
        calm = float(under(art, gx_, gy_, gx_ + 2 * w_, gy_ + 2 * h_).min())
        calm = calm if calm > 0.6 else 0.0
        over_now = min(1.0, max(0.0, float(under(art, *now)[0]) - calm) + 2 * float(under(solid, *now)[0]))
        bar = 0.0 if broken else was[0] * (1 - 0.85 * over_now) * (0.6 if under(rule, *now)[0] > 0 else 1)
    worth_split = 1.2 if split else 1.0
    bar /= worth_split
    best = clean = None
    tried = set()
    shapes = [(w, s, False) for w in np.linspace(1.3 * bw, max(1.3 * bw, widest), 5) for s in (1, 0.8, 0.6)]
    if over_now > 0.15:
        # It stands on a drawing: a wide, low block of the same letters may fit
        # above or below. Only to get off the drawing, never to grow.
        shapes += [(min(w, 0.45 * W), s, True) for w in (1.3 * bw, *((1.5 * bw, 1.8 * bw) if broken else ()), *(k * bh for k in (0.6, 0.9, 1.1, 1.3, 1.6, 2.0)))
                   for s in (1, 0.93, 0.87, 0.8, 0.75)]
    for w, share_, low in shapes:
        size, tw, th = fit((0, 0, w, tall), share_, max(6, int(round(least * share_)))) if low else fit((0, 0, w, tall), share_)
        if size < 1 or (size, tw, th) in tried or (not 0.74 * least <= size <= least if low else size < int(least / worth_split)):
            continue
        tried.add((size, tw, th))
        tw, th = tw + 6, th + 6
        if tw > part.shape[1] or th > part.shape[0]:
            continue
        rx, ry = max(0.0, (tw + bw) / 2 - 0.6 * bw), max(0.0, (tall - th) / 2)
        by = cell - 2
        px, py = (v.ravel() for v in np.meshgrid(np.r_[-np.arange(by, rx + 1, by)[::-1], np.arange(0, rx + 1, by)],
                                                 np.r_[-np.arange(8, ry + 1, 8)[::-1], np.arange(0, ry + 1, 8)]))
        a, b = cx + px - tw / 2, cy + py - th / 2
        c, d = a + tw, b + th
        ok = ((a >= 0) & (b >= 0) & (c <= part.shape[1]) & (d <= part.shape[0]) & (a + ox >= 6) & (b + oy >= 6)
              & (c + ox <= W - 6) & (d + oy <= H - 6))
        for q in walls:
            ok &= ~((a < q[2]) & (c > q[0]) & (b < q[3]) & (d > q[1]))
        ok &= under(rule, a - 3, b - 3, c + 3, d + 3) == 0        # never across a panel line
        if not ok.any():
            continue
        a, b, c, d, away = a[ok], b[ok], c[ok], d[ok], np.hypot(px, py)[ok] / far
        on_art = np.maximum(0, under(art, a, b, c, d) - calm)
        over = np.minimum(1.0, on_art + 2 * under(solid, a, b, c, d))
        worth = size * (1 - 0.85 * over) * (1 - 0.3 * away)
        if low:
            worth[over > 0.5 * over_now] = 0
        n = int(worth.argmax())
        if worth[n] > max(bar, best[0] if best else 0):
            best = (float(worth[n]), (a[n] + ox, b[n] + oy, c[n] + ox, d[n] + oy), size, tw, th, float(on_art[n]))
            best_over = float(over[n])
        # (0.6: the next wording of the same line stood on the face again, with room above it)
        free = np.where((over <= 0.15) & (away <= 0.6), worth, 0)
        n = int(free.argmax())
        if free[n] > (clean[0] if clean else 0):
            clean = (float(free[n]), (a[n] + ox, b[n] + oy, c[n] + ox, d[n] + oy), size, tw, th, float(on_art[n]))
    # on a drawing (a face, hair) with free paper right beside it: there, unless much smaller (page 113)
    if best and clean and best_over > 0.35 and clean[2] >= 0.6 * best[2]:
        best = clean
    if best is None:
        # a gap a pixel or two too narrow for the coarse grid: once more, finer
        return open_spot(gray, box, others, fit, scale, was, 4, broken, own, need, split, edges) if cell > 4 else None
    _v, (a, b, c, d), size, tw, th, on_art = best
    if cell > 4 and over_now > 0.15 and on_art > 0.15:
        # still on a drawing: a tighter fit, if it covers at most half as much
        fine = open_spot(gray, box, others, fit, scale, was, 4, broken, own, need, split, edges)
        if fine and fine[2] <= 0.5 * on_art:
            return fine
    gx, gy = tw * (1 / scale - 1) / 2 + 3, th * (1 / scale - 1) / 2 + 3
    return (max(0, a - gx), max(0, b - gy), min(W, c + gx), min(H, d + gy)), size, on_art
