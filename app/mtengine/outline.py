"""Distance-bounded outline masks for lettering on artwork."""

import cv2
import numpy as np


def _diff(a, b):
    """Maximum absolute RGB channel difference."""
    r, g, b = cv2.split(cv2.absdiff(a, b))
    return cv2.max(cv2.max(r, g), b)


def _grow(a, radius):
    k = 2 * radius + 1
    return cv2.dilate(a, np.ones((k, k), np.uint8))


def _hist(rings, selected, n):
    return cv2.calcHist([rings], [0], selected.astype(np.uint8),
                        [n], [0, n]).ravel()


def _letters(image, box, ink):
    h, w = image.shape[:2]
    l, t, r, b = box
    x, y = max(0, l - 8), max(0, t - 8)
    patch = image[y:min(h, b + 8), x:min(w, r + 8)]
    lo = tuple(max(0, c - 60) for c in ink)
    hi = tuple(min(255, c + 60) for c in ink)
    dark = cv2.inRange(patch, lo, hi)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    xx, yy, ww, hh, area = stats.T
    span = np.maximum(ww, hh)
    side = min(r - l, b - t)
    tol = max(2, min(5, side // 12))
    valid = ((xx + x >= l - tol) & (yy + y >= t - tol) &
             (xx + ww + x <= r + tol) & (yy + hh + y <= b + tol) &
             (area >= 4) & (span >= 3) & (span <= side * 1.25 + 4))
    valid[0] = False
    ids = np.flatnonzero(valid)
    if not len(ids):
        return None

    # Weight by stroke area, but don't let one large mark set the scale.
    ids = ids[np.argsort(span[ids])]
    weights = np.minimum(area[ids], max(20, np.median(area[ids]) * 4))
    sums = np.cumsum(weights)
    typical = span[ids[np.searchsorted(sums, sums[-1] * .75)]]
    size = min(side, max(12, int(typical * 1.18)))
    valid &= span <= size * 1.25 + 2
    strokes = valid[labels].astype(np.uint8)
    if cv2.countNonZero(strokes) < 8:
        return None
    return x, y, strokes, labels, valid, size


def _thickness(d, same, changed, cap):
    # Only count paper near a transition, not endless white surroundings.
    n = cap + 6
    rings = np.minimum(d + .5, n - 1).astype(np.float32)
    rings = np.floor(rings)
    other = (~same) & (d > 1.8)
    near = _grow(other.astype(np.uint8), 5) != 0
    visible = near & (d > 1.8)
    total = _hist(rings, visible, n)
    hits = _hist(rings, visible & other, n)
    edge = np.flatnonzero((hits >= 4) & (hits >= .24 * total) &
                          (np.arange(n) >= 3) & (np.arange(n) <= cap + 1))
    estimate = int(edge[0] - 1) if len(edge) else 0

    if changed is not None:
        # Changed outline pixels are direct evidence, even on mostly paper.
        evidence = _hist(rings, same & changed & (d > 1.5), n)
        peak = evidence[2:cap + 1].max(initial=0)
        if peak >= 4:
            strong = evidence >= max(3, .12 * peak)
            supported = strong & (np.r_[False, strong[:-1]] |
                                  np.r_[strong[1:], False])
            ids = np.flatnonzero(supported[2:cap + 1])
            if len(ids):
                hint = int(ids[-1] + 2)
                if estimate and abs(estimate - hint) <= 2:
                    return min(cap, max(estimate, hint))
                return hint
        if evidence[2:cap + 1].sum() < 6:
            return 0
        return min(cap, estimate)
    estimate = min(cap, estimate)
    if estimate < 2:
        return estimate
    inside, outside = _seen(d, same, estimate)
    if inside <= .5 * outside:
        return estimate
    # Handwriting on white paper beside a face "had an outline" too, and the
    # face was wiped with it. Look for the place where the artwork really starts.
    steps = [(*_seen(d, same, t), t) for t in range(2, cap + 1)]
    steps = [(o - i, t) for i, o, t in steps if o >= .05 and i <= .5 * o]
    return max(steps)[1] if steps else 0


def _seen(d, same, t):
    """How much artwork shows within t of the letters, and how much just outside.
    A real outline hides it: nothing inside."""
    inside = (d > 2.2) & (d <= max(3.2, t - .8))
    outside = (d > t + 1.5) & (d <= t + 4.5)
    return tuple(np.count_nonzero(zone & ~same) / max(1, np.count_nonzero(zone)) for zone in (inside, outside))


def _one(image, box, ink, clean, again=False):
    found = _letters(image, box, ink)
    if found is None:
        return None
    sx, sy, seed, labels, valid, size = found
    h, w = image.shape[:2]
    l, t, r, b = box
    margin = int(.8 * size) + 25
    x, y = max(0, l - margin), max(0, t - margin)
    right, bottom = min(w, r + margin), min(h, b + margin)
    part = image[y:bottom, x:right]
    shape = part.shape[:2]
    ys = slice(sy - y, sy - y + seed.shape[0])
    xs = slice(sx - x, sx - x + seed.shape[1])
    strokes = np.zeros(shape, np.uint8)
    strokes[ys, xs] = seed

    # Sample beyond the anti-aliased ink edge.
    collar = (_grow(strokes, 3) != 0) & (_grow(strokes, 1) == 0)
    samples = part[collar]
    if len(samples) < 12:
        return None
    colour = np.median(samples, axis=0).astype(np.uint8)
    if np.max(np.abs(colour.astype(np.int16) - ink)) < 55:
        return None
    rgb = tuple(int(c) for c in colour)
    delta = _diff(part, rgb + (0,))
    same = delta <= 32
    even = np.count_nonzero(same & collar) / len(samples)
    if again and .4 <= even < .65:
        # dark artwork in the corner of the text's box counted as letters, and the edge
        # of one sound was not found: look again without what has no such edge itself
        near = _grow(strokes, 3) != 0
        _, own = cv2.connectedComponents(near.astype(np.uint8), connectivity=8)
        n = own.max() + 1
        share = np.bincount(own[same & collar], minlength=n) / np.maximum(1, np.bincount(own[collar], minlength=n))
        keep = share >= .65
        keep[0] = False
        left = strokes * keep[own].astype(np.uint8)
        if cv2.countNonZero(left) >= .5 * cv2.countNonZero(strokes):
            strokes = left
            gone = np.unique(labels[(seed != 0) & (strokes[ys, xs] == 0)])
            valid = valid.copy()
            valid[gone] = False
            seed = strokes[ys, xs].copy()
            collar = (_grow(strokes, 3) != 0) & (_grow(strokes, 1) == 0)
            even = np.count_nonzero(same & collar) / max(1, np.count_nonzero(collar))
    if even < .65:
        return None

    # Discard isolated ink-coloured art without an outline-coloured collar.
    good = _grow((same & collar).astype(np.uint8), 3)[ys, xs]
    boundary = seed & (cv2.erode(seed, np.ones((3, 3), np.uint8)) == 0)
    ids = labels[boundary != 0]
    counts = np.bincount(ids, minlength=len(valid))
    support = np.bincount(labels[(boundary & good) != 0], minlength=len(valid))
    valid &= (counts > 0) & (support >= .42 * counts)
    strokes[ys, xs] = valid[labels]
    if cv2.countNonZero(strokes) < 8:
        return None

    d = cv2.distanceTransform(1 - strokes, cv2.DIST_L2, 5)
    diff = None
    if clean is not None:
        restored = clean[y:bottom, x:right]
        diff = _diff(part, restored)
    cap = max(3, int(.6 * size))
    thickness = _thickness(d, same, None if diff is None else diff > 25, cap)
    if thickness < 2:
        return None

    reach = d <= thickness + 3.55
    core = same & (d <= thickness + .75)
    rim = (_grow(core.astype(np.uint8), 3) != 0) & reach & ~same
    if diff is not None:
        # A blend is closer to the outline than the restored artwork is.
        background = _diff(restored, rgb + (0,))
        rim &= (diff >= 3) & (cv2.subtract(background, delta) >= 2)
    else:
        # Look for a darker or more strongly coloured neighbour outside.
        local = _grow(delta, 3)
        rim &= cv2.subtract(local, delta) >= 10

    mask = (same & reach) | rim | (d <= 1.5)
    # Protect solid connected artwork, allowing only its blended edge.
    ink_delta = _diff(part, ink + (0,))
    foreign = (ink_delta <= 60) & (strokes == 0)
    deep = cv2.erode(foreign.astype(np.uint8), np.ones((5, 5), np.uint8))
    mask[foreign & ((deep != 0) | (ink_delta <= 12))] = False

    # Fill small shut-in parts, never a stroke continuing out of the mask.
    _, holes, stats, _ = cv2.connectedComponentsWithStats(
        (~mask).astype(np.uint8), connectivity=4)
    xx, yy, ww, hh, area = stats.T
    fill = ((xx > 0) & (yy > 0) & (xx + ww < shape[1]) &
            (yy + hh < shape[0]) & (ww <= size) & (hh <= size) &
            (area <= size * size * .45))
    fill[0] = False
    fill[holes[~reach]] = False
    fill[holes[(deep != 0) & (d > thickness)]] = False
    mask |= fill[holes]
    if diff is not None:
        # pale grey art counts as art here (a board, a shirt)
        smudge = _smudges(mask, delta <= 12, background > 12, size)
        mask &= ~smudge
    else:
        smudge = np.zeros_like(mask)
    return (x, y, mask, smudge, even, thickness / size) if mask.any() else None


def _smudges(mask, same, painted, size):
    """Paint on the clean page that continues nothing: a dash or a drawn stroke
    that only touches the text was drawn on underneath it. Artwork behind the
    letters meets the mask's edge along a stretch, or on two opposite sides."""
    out = np.zeros_like(mask)
    if not mask.any():
        return out
    n, labels = cv2.connectedComponents((mask & painted).astype(np.uint8), connectivity=8)
    edge = (_grow(mask.astype(np.uint8), 2) != 0) & ~mask & ~same
    for i in range(1, n):
        blob = labels == i
        centre = np.array([v.mean() for v in np.nonzero(blob)[::-1]])
        touch = (_grow(blob.astype(np.uint8), 3) != 0) & edge
        k, _, stats, mid = cv2.connectedComponentsWithStats(touch.astype(np.uint8), 8)
        ends = [j for j in range(1, k) if stats[j][4] >= 3]
        wide = max((max(int(stats[j][2]), int(stats[j][3])) for j in ends), default=0)
        way = [mid[j] - centre for j in ends]
        through = any(np.dot(a, b) < -.5 * np.linalg.norm(a) * np.linalg.norm(b)
                      for i_, a in enumerate(way) for b in way[i_ + 1:])
        if wide < .8 * size and not through:
            out |= _grow(blob.astype(np.uint8), 2) != 0
    return out


def outline_mask(image, boxes, ink, clean=None, smudges=False, widths=None, again=False):
    """Return (page_x, page_y, boolean_mask) for each visible outline.

    ink: the letters' colour, or a list of colours that may be it. The reader
    sometimes calls the outline the letters; the true letters are the ones with
    one even colour all around them.
    smudges: a fourth entry, where the clean page holds paint that must not be used.
    widths: a list that gets the thickness of each outline, as a share of the letters' size.
    again: leave out dark artwork standing in the box, for a shape found round the letters."""
    result = []
    if not isinstance(image, np.ndarray) or image.ndim != 3:
        return result
    if image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
        return result
    if not isinstance(clean, np.ndarray) or clean.shape != image.shape or clean.dtype != np.uint8:
        clean = None
    h, w = image.shape[:2]
    try:
        inks = [(0, 0, 0)] if ink is None else [ink] if np.ndim(ink) == 1 else list(ink)
        inks = [tuple(int(c) for c in i) for i in inks]
        inks = [i for i in inks if len(i) == 3 and min(i) >= 0 and max(i) <= 255]
        boxes = iter(boxes)
    except (TypeError, ValueError, OverflowError):
        return result
    for box in boxes:
        try:
            l, t, r, b = map(int, box)
            box = max(0, l), max(0, t), min(w, r), min(h, b)
            if box[2] - box[0] < 5 or box[3] - box[1] < 5:
                continue
            found = [e for e in (_one(image, box, i, clean, again) for i in inks) if e is not None]
            if found:
                # the first colour is the likely one: another must be clearly better
                best = max(found, key=lambda e: e[4])
                best = found[0] if best[4] < found[0][4] + .05 else best
                result.append(best[:4 if smudges else 3])
                if widths is not None:
                    widths.append(best[5])
        except (TypeError, ValueError, OverflowError, IndexError, cv2.error):
            continue
    return result


if __name__ == "__main__":
    def test(thickness, columns=1, colour=(255, 255, 255), ink=(0, 0, 0),
             paper=False, neighbour=False, use_clean=True):
        rng = np.random.default_rng(72)
        base = rng.integers(70, 145, (340, 360, 3), dtype=np.uint8)
        base[:170] = 255
        if paper:
            base[:] = 255
        letters = np.zeros(base.shape[:2], np.uint8)
        for x in range(130, 130 + columns * 48, 48):
            for y in range(65, 290, 43):
                cv2.line(letters, (x, y - 14), (x, y + 14), 1, 5)
                cv2.line(letters, (x - 13, y), (x + 13, y), 1, 5)
        box = (110, 45, x + 21, 300)
        art = np.zeros_like(letters)
        if neighbour:
            cv2.line(art, (x + 32, 10), (x + 32, 330), 1, 22)
            base[_grow(art, 4) != 0] = 255
            base[art != 0] = 0
        d = cv2.distanceTransform(1 - letters, cv2.DIST_L2, 5)
        alpha = np.clip((thickness + 3.5 - d) / 3.5, 0, 1)[..., None]
        page = np.rint(base * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8)
        page[letters != 0] = ink
        page[art != 0] = 0
        entries = outline_mask(page, [box], ink, base if use_clean else None)
        if paper:
            return not entries
        out = np.zeros_like(letters, bool)
        for a, b, m in entries:
            out[b:b + m.shape[0], a:a + m.shape[1]] |= m
        target = (letters == 0) & (_diff(page, base) >= 4)
        other = (alpha[..., 0] == 0) & (base[..., 0] < 250)
        return (bool(entries) and out[target].mean() >= .97 and
                out[other].mean() <= .02 and
                (not neighbour or out[art != 0].mean() <= .03))

    def beside_a_drawing():
        """Letters on white paper, hair drawn right up to them: no outline."""
        page = np.full((340, 360, 3), 255, np.uint8)
        for y in range(65, 290, 43):
            cv2.line(page, (130, y - 14), (130, y + 14), (0, 0, 0), 5)
            cv2.line(page, (117, y), (143, y), (0, 0, 0), 5)
        for y in range(40, 310, 9):
            cv2.line(page, (138, y), (230, y + 30), (90, 90, 90), 2)
        return not outline_mask(page, [(110, 45, 151, 300)], (0, 0, 0))

    cases = {
        "a drawing beside letters": beside_a_drawing,
        "mixed T6": lambda: test(6), "mixed T14": lambda: test(14),
        "without clean": lambda: test(6, use_clean=False),
        "paper": lambda: test(6, paper=True, use_clean=False),
        "neighbour": lambda: test(6, neighbour=True),
        "columns": lambda: test(14, 3),
        "colour": lambda: test(6, colour=(245, 185, 235)),
        "light ink": lambda: test(8, colour=(15, 12, 28), ink=(255, 255, 255)),
        "garbage": lambda: not outline_mask(np.zeros((20, 20, 3), np.uint8),
            [None, (), (1, 2, 3), (0, 0, 1, 1), (-50, -50, -1, -1),
             (30, 30, 50, 50), (5, 5, 2, 2), ("x", 0, 8, 8)], None)}
    failed = False
    for name, run in cases.items():
        try:
            ok = run()
        except Exception as exc:
            print(name, exc)
            ok = False
        print("PASS" if ok else "FAIL", name)
        failed |= not ok
    raise SystemExit(int(failed))
