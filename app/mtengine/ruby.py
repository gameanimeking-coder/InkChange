"""Locate small Japanese reading aids beside vertical or horizontal text."""

import mt_trouble
import re

import cv2
import numpy as np


def _box(box, w, h):
    try:
        a = np.asarray(box, dtype=np.float64).reshape(-1)
        if a.size != 4 or not np.isfinite(a).all():
            return None
        x, y, r, b = a
        x = max(0, int(np.floor(x)))
        y = max(0, int(np.floor(y)))
        r = min(w, int(np.ceil(r)))
        b = min(h, int(np.ceil(b)))
        if r > x and b > y:
            return x, y, r, b
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _boxes(boxes, w, h):
    result = []
    for box in boxes:
        q = _box(box, w, h)
        if q is not None:
            result.append(q)
    return result


def _bounds(boxes):
    return (min(q[0] for q in boxes), min(q[1] for q in boxes),
            max(q[2] for q in boxes), max(q[3] for q in boxes))


def _local(boxes, x, y):
    return [(l - x, t - y, r - x, b - y) for l, t, r, b in boxes]


def _inside(shape, boxes):
    a = np.zeros(shape, np.uint8)
    for x, y, r, b in boxes:
        a[y:b, x:r] = 1
    return a


def _rgb(image):
    a = np.asarray(image)
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    elif a.ndim == 3 and a.shape[2] >= 3:
        a = a[:, :, :3]
    else:
        return None
    if a.dtype != np.uint8:
        if not np.issubdtype(a.dtype, np.number):
            return None
        a = np.clip(a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


def _paper(pixels):
    """Find a dominant, fairly flat background, not necessarily white."""
    if len(pixels) < 30:
        return None
    p = pixels[::max(1, len(pixels) // 4096)]
    # A quantised mode is less sensitive to black borders than a mean.
    u = p.astype(np.int32)
    keys = ((u[:, 0] >> 4) << 8) | ((u[:, 1] >> 4) << 4) | (u[:, 2] >> 4)
    key = np.bincount(keys, minlength=4096).argmax()
    paper = np.median(p[keys == key], axis=0).astype(np.int16)
    d = np.max(np.abs(p.astype(np.int16) - paper), axis=1)
    near = d <= 18
    if near.sum() < 0.48 * len(p):
        return None
    paper = np.median(p[near], axis=0).astype(np.int16)
    d = np.max(np.abs(p.astype(np.int16) - paper), axis=1)
    if np.count_nonzero(d <= 12) < 0.43 * len(p):
        return None
    return paper


def _lettering(rgb, region):
    pixels = rgb[region != 0]
    paper = _paper(pixels)
    if paper is None:
        return None, None
    p = pixels[::max(1, len(pixels) // 8192)].astype(np.int16)
    d = np.max(np.abs(p - paper), axis=1)
    far = d[d >= 34]
    if len(far) < max(8, len(p) * 0.004):
        return None, None

    # Estimate the solid ink from the darker end of the antialias ramp.
    cutoff = max(34, int(np.percentile(far, 65)))
    solid = p[d >= cutoff]
    colour = np.median(solid, axis=0).astype(np.float32)
    direction = colour - paper
    contrast = float(np.max(np.abs(direction)))
    if contrast < 34:
        return None, None

    # Test the colour of a stroke, allowing mixtures with the paper.
    k = int(np.argmax(np.abs(direction)))
    delta = rgb[:, :, k].astype(np.float32) - float(paper[k])
    alpha = delta / direction[k]
    ink = (alpha >= max(0.20, 22.0 / contrast)) & (alpha <= 1.65)
    for c in range(3):
        if c == k:
            continue
        error = rgb[:, :, c].astype(np.float32) - float(paper[c])
        error -= alpha * direction[c]
        ink &= np.abs(error) <= 22 + 0.12 * np.abs(delta)
    n = np.count_nonzero(ink & (region != 0))
    if n < 15 or n > 0.49 * np.count_nonzero(region):
        return None, None
    return ink, paper.astype(np.uint8)


def _components(ink):
    # Coordinates are half-open throughout.
    a = np.ascontiguousarray(ink, dtype=np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(a, 8)
    s = stats[1:].astype(np.int32, copy=True)
    s[:, 2:4] += s[:, :2]
    return labels, s


def _rotate_stats(stats, height):
    s = stats.copy()
    s[:, 0] = height - stats[:, 3]
    s[:, 1] = stats[:, 0]
    s[:, 2] = height - stats[:, 1]
    s[:, 3] = stats[:, 2]
    return s


def _rotate_boxes(boxes, height):
    return [(height - b, x, height - y, r) for x, y, r, b in boxes]


def _in_boxes(s, boxes):
    """Use centres, with some tolerance for tightly cut line boxes."""
    keep = np.zeros(len(s), bool)
    cx = s[:, 0] + s[:, 2]
    cy = s[:, 1] + s[:, 3]
    for x, y, r, b in boxes:
        keep |= ((cx >= 2 * x - 4) & (cx < 2 * r + 4) &
                 (cy >= 2 * y - 4) & (cy < 2 * b + 4))
    return keep


def _typical(s, keep):
    w = s[:, 2] - s[:, 0]
    h = s[:, 3] - s[:, 1]
    m = np.maximum(w, h)
    good = (keep & (m >= 16) & (m <= 78) &
            (np.minimum(w, h) >= 4) & (s[:, 4] >= 24) &
            (s[:, 4] < 0.88 * w * h))
    if not good.any():
        # A horizontal bar such as 一 can be the only large component.
        good = keep & (m >= 19) & (m <= 70) & (s[:, 4] >= 28)
    if not good.any():
        return 0.0
    v = m[good]
    # Small disconnected radicals and ruby should not set the scale.
    upper = float(np.percentile(v, 80))
    v = v[(v >= upper * 0.72) & (v <= upper * 1.32)]
    return float(np.clip(np.median(v) if len(v) else upper, 17, 68))


def _layout(s, keep, size):
    """Group full-sized components by their cross-column position."""
    if not size:
        return []
    w = s[:, 2] - s[:, 0]
    h = s[:, 3] - s[:, 1]
    area = s[:, 4]
    centres = (s[:, 0] + s[:, 2]) * 0.5
    large = ((w >= 0.57 * size) & (h >= 0.42 * size))
    large |= (w >= 0.73 * size) & (h >= 0.055 * size)
    large |= (h >= 0.76 * size) & (w >= 0.34 * size)
    good = (keep & large & (w <= 1.45 * size) &
            (h <= 1.65 * size) & (area >= 0.025 * size * size))
    ids = np.flatnonzero(good)
    if not len(ids):
        return []

    # Wide components give better column centres than narrow radicals.
    ids = ids[np.argsort(-w[ids], kind="stable")]
    groups = []
    for i in ids:
        c = centres[i]
        best = None
        dist = 0.34 * size
        for g in groups:
            d = abs(c - g[0])
            if d < dist:
                best, dist = g, d
        if best is None:
            groups.append([float(c), [int(i)]])
        else:
            best[1].append(int(i))

    result = []
    for centre, ids in groups:
        a = s[ids]
        widths = a[:, 2] - a[:, 0]
        wide = widths >= 0.65 * size
        if wide.any():
            frame = a[wide]
            left = float(np.median(frame[:, 0]))
            right = float(np.median(frame[:, 2]))
            estimate = float(np.percentile(widths[wide], 70))
            estimate = max(estimate, 0.82 * size)
        else:
            # Narrow but tall characters still occupy a full type cell.
            estimate = size
            left = centre - 0.43 * size
            right = centre + 0.43 * size
        estimate = float(np.clip(estimate, 0.75 * size, 1.25 * size))
        left = min(left, float(np.min(a[:, 0])))
        right = max(right, float(np.max(a[:, 2])))
        if right - left > 1.55 * size:
            continue
        top = int(a[:, 1].min())
        bottom = int(a[:, 3].max())
        result.append((int(round(left)), top, int(round(right)), bottom,
                       estimate, ids))
    result.sort(key=lambda g: (g[0], g[1]))
    return result


def columns(ink, vertical=True):
    """Return the main text columns, or rows, in a boolean stroke crop."""
    try:
        a = np.asarray(ink)
        if a.ndim != 2 or not a.size or not np.any(a):
            return []
        if not vertical:
            a = np.rot90(a, -1)
        _, s = _components(a != 0)
        keep = np.ones(len(s), bool)
        groups = _layout(s, keep, _typical(s, keep))
        out = []
        for l, t, r, b, size, _ in groups:
            l, r = max(0, l), min(a.shape[1], r)
            if vertical:
                out.append((l, t, r, b, size))
            else:
                out.append((t, a.shape[1] - r, b, a.shape[1] - l, size))
        return out
    except Exception:
        mt_trouble.note()
        return []


def _orientation(s, keep, size, boxes):
    # Pair alignment resolves wide boxes containing several columns.
    w = s[:, 2] - s[:, 0]
    h = s[:, 3] - s[:, 1]
    ids = np.flatnonzero(keep & (np.maximum(w, h) >= 0.67 * size) &
                         (np.minimum(w, h) >= 0.32 * size) &
                         (np.maximum(w, h) <= 1.45 * size))
    score = 0.0
    for x, y, r, b in boxes:
        ratio = (b - y) / max(1, r - x)
        score += float(np.clip(np.log(ratio), -1.6, 1.6))
    if 1 < len(ids) <= 180:
        a = s[ids]
        cx = (a[:, 0] + a[:, 2]) * 0.5
        cy = (a[:, 1] + a[:, 3]) * 0.5
        dx = np.abs(cx[:, None] - cx)
        dy = np.abs(cy[:, None] - cy)
        v = (dx < 0.32 * size) & (dy > 0.55 * size) & (dy < 1.60 * size)
        h = (dy < 0.32 * size) & (dx > 0.55 * size) & (dx < 1.60 * size)
        score += 0.45 * (np.count_nonzero(v) - np.count_nonzero(h))
    return score >= 0


def _shape(a, size):
    """Reject dots, bars, round punctuation and simple decorative marks."""
    h, w = a.shape
    n = int(np.count_nonzero(a))
    if n < max(5, 0.005 * size * size):
        return False
    if min(w, h) < max(2, 0.085 * size):
        return False
    if max(w, h) > 0.66 * size or max(w, h) < 0.19 * size:
        return False
    density = n / (w * h)
    if density > 0.78 or density < 0.095:
        return False
    if min(w, h) < 0.26 * max(w, h):
        return False

    u = np.ascontiguousarray(a, dtype=np.uint8)
    contours, hierarchy = cv2.findContours(
        u, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    outer = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(outer)
    perimeter = cv2.arcLength(outer, True)
    if perimeter <= 0:
        return False
    circularity = 4.0 * np.pi * area / (perimeter * perimeter)
    if circularity > 0.69 and min(w, h) >= 0.68 * max(w, h):
        return False
    if hierarchy is not None:
        for j, c in enumerate(contours):
            if hierarchy[0, j, 3] >= 0:
                hole = cv2.contourArea(c)
                if hole >= 0.22 * w * h and circularity > 0.49:
                    return False

    # A straight diagonal has a large bounding box but very little bend.
    points = cv2.findNonZero(u)
    _, (rw, rh), _ = cv2.minAreaRect(points)
    if min(rw, rh) < max(1.0, 0.115 * max(rw, rh)):
        return False

    # Hearts and drops taper to a point and have near mirror symmetry.
    if w >= 6 and h >= 6:
        third = max(1, h // 3)
        upper = np.count_nonzero(u[:third])
        lower = np.count_nonzero(u[-third:])
        symmetry = np.count_nonzero(u & u[:, ::-1]) / n
        if symmetry > 0.69 and (lower < upper * 0.68 or upper < lower * 0.56):
            return False
        if density > 0.55 and symmetry > 0.72:
            return False
        if area > 0.40 * w * h:
            hull = cv2.contourArea(cv2.convexHull(outer))
            if hull and area / hull > 0.85 and density > 0.48:
                return False
    return True


def _glyphs(ids, s, size):
    """Join detached strokes of a kana without joining its neighbours."""
    groups = []
    for i in sorted(ids, key=lambda i: (s[i, 1], s[i, 0])):
        x, y, r, b = map(int, s[i, :4])
        best = None
        gap = 1e9
        for g in reversed(groups):
            l, t, rr, bb = g[:4]
            if y - bb > 0.14 * size:
                continue
            if max(b, bb) - min(y, t) > 0.66 * size:
                continue
            if max(r, rr) - min(x, l) > 0.66 * size:
                continue
            dx = max(0, x - rr, l - r)
            dy = max(0, y - bb, t - b)
            overlap = min(b, bb) - max(y, t)
            tiny = min(b - y, bb - t) < 0.19 * size
            if dx <= 0.14 * size and (overlap > 0 or
                                     (tiny and dy <= 0.105 * size)):
                if dx + dy < gap:
                    best, gap = g, dx + dy
        if best is None:
            groups.append([x, y, r, b, [i]])
        else:
            best[0] = min(best[0], x)
            best[1] = min(best[1], y)
            best[2] = max(best[2], r)
            best[3] = max(best[3], b)
            best[4].append(i)
    return groups


def _near_letter(g, anchors, size):
    x, y, r, b = g[:4]
    for l, t, rr, bb, _ in anchors:
        # A thin 一 occupies a whole cell despite its small ink height.
        extra = max(0.0, (0.76 * size - (bb - t)) * 0.5)
        if y < bb + extra + 0.17 * size and b > t - extra - 0.17 * size:
            if x >= rr - 0.17 * size and x <= rr + 0.43 * size:
                return True
    return False


def _runs(glyphs, size):
    runs = []
    for g in sorted(glyphs, key=lambda g: g[1]):
        if runs:
            prev = runs[-1][-1]
            dx = abs((g[0] + g[2]) - (prev[0] + prev[2])) * 0.5
            gap = g[1] - prev[3]
            if dx <= 0.32 * size and -0.13 * size <= gap <= 0.49 * size:
                runs[-1].append(g)
                continue
        runs.append([g])
    return runs


def _detect(ink, boxes, vertical, closed=None):
    """Return a crop mask. Components are labelled before clipping strips."""
    if not ink.size or not ink.any():
        return None
    labels, s = _components(ink)
    if not len(s) or len(s) > 6000:
        return None
    keep = _in_boxes(s, boxes)
    size = _typical(s, keep)
    if not size:
        return None
    if vertical is None:
        vertical = _orientation(s, keep, size, boxes)
    if not vertical:
        height = ink.shape[0]
        boxes = _rotate_boxes(boxes, height)
        labels = np.rot90(labels, -1)
        s = _rotate_stats(s, height)
        if closed is not None:
            closed = np.rot90(closed, -1)
    groups = _layout(s, keep, size)
    if not groups:
        return None

    main = np.zeros(len(s), bool)
    for g in groups:
        main[g[5]] = True
    selected = np.zeros(len(s) + 1, bool)
    w = s[:, 2] - s[:, 0]
    h = s[:, 3] - s[:, 1]
    usable = (~main & (s[:, 4] >= 3) &
              (np.maximum(w, h) <= 0.83 * size))
    if closed is not None:
        outside = np.unique(labels[~np.asarray(closed, dtype=bool)])
        outside = outside[outside > 0]
        usable[outside - 1] = False

    for left, top, right, bottom, letter, ids in groups:
        anchors = s[ids]
        # Test the complete component, including pixels beyond the line box.
        possible = (usable & (s[:, 0] >= right - 0.105 * letter) &
                    (s[:, 2] <= right + 0.94 * letter) &
                    (s[:, 1] >= top - 0.59 * letter) &
                    (s[:, 3] <= bottom + 0.59 * letter) &
                    (w <= 0.65 * letter) & (h <= 0.65 * letter) &
                    (np.maximum(w, h) >= 0.105 * letter))
        if not possible.any():
            continue

        # Do not borrow small kana or punctuation from the next column.
        cx = (s[:, 0] + s[:, 2]) * 0.5
        for ol, ot, oright, ob, other_size, _ in groups:
            if ol <= left or ol > right + 1.45 * letter:
                continue
            possible &= ~((cx >= ol - 0.045 * other_size) &
                          (cx <= oright + 0.045 * other_size) &
                          (s[:, 3] >= ot - 0.55 * other_size) &
                          (s[:, 1] <= ob + 0.55 * other_size))

        candidates = []
        for g in _glyphs(np.flatnonzero(possible), s, letter):
            x, y, r, b, members = g
            if x > right + 0.40 * letter:
                continue
            if (x + r) * 0.5 < right + 0.055 * letter:
                continue
            if not _near_letter(g, anchors, letter):
                continue
            if min(r - x, b - y) < 0.115 * letter:
                continue
            patch = labels[y:b, x:r]
            if len(members) == 1:
                a = patch == members[0] + 1
            else:
                a = np.isin(patch, np.asarray(members) + 1)
            if not _shape(a, letter):
                continue
            candidates.append(g)

        for run in _runs(candidates, letter):
            if len(run) == 1:
                x, y, r, b, members = run[0]
                # An isolated fleck is not enough evidence for a reading.
                if max(r - x, b - y) < 0.245 * letter:
                    continue
                if min(r - x, b - y) < 0.145 * letter:
                    continue
                if sum(int(s[i, 4]) for i in members) < 0.012 * letter ** 2:
                    continue
            else:
                widths = [g[2] - g[0] for g in run]
                heights = [g[3] - g[1] for g in run]
                if max(heights) < 0.225 * letter:
                    continue
                if max(widths) < 0.16 * letter:
                    continue
            for g in run:
                selected[np.asarray(g[4]) + 1] = True

    if not selected.any():
        return None
    removed = int(s[selected[1:], 4].sum())
    # Include ruby outside the original boxes, but not unrelated margin ink.
    total = int(s[keep | selected[1:], 4].sum())
    if removed > 0.35 * total:
        return None
    out = selected[labels]
    return out if vertical else np.rot90(out, 1)


def mask(image, boxes, vertical=None, closed=None):
    """Return page-sized ruby strokes belonging to one set of line boxes."""
    try:
        a = np.asarray(image)
        if a.ndim < 2:
            return np.zeros((0, 0), bool)
        h, w = a.shape[:2]
        result = np.zeros((h, w), bool)
    except Exception:
        mt_trouble.note()
        return np.zeros((0, 0), bool)

    try:
        boxes = _boxes(boxes, w, h)
        if not boxes:
            return result
        if closed is not None:
            closed = np.asarray(closed)
            if closed.shape != (h, w):
                return result

        l, t, r, b = _bounds(boxes)
        # A guard beyond the search strip catches strokes running into art.
        hint = max(24, min(62, max(min(q[2] - q[0], q[3] - q[1])
                                    for q in boxes)))
        guard = int(np.ceil(1.45 * hint))
        end = int(np.ceil(0.70 * hint))
        if vertical is None:
            x, y = max(0, l - end), max(0, t - guard)
            rr, bb = min(w, r + guard), min(h, b + end)
        elif vertical:
            x, y = max(0, l - end), max(0, t - end)
            rr, bb = min(w, r + guard), min(h, b + end)
        else:
            x, y = max(0, l - end), max(0, t - guard)
            rr, bb = min(w, r + end), min(h, b + end)
        crop = _rgb(a[y:bb, x:rr])
        if crop is None or not crop.size:
            return result
        local = _local(boxes, x, y)
        region = _inside(crop.shape[:2], local)
        inside = None
        if closed is not None:
            inside = np.asarray(closed[y:bb, x:rr], dtype=bool)
            region[~inside] = 0
        ink, _ = _lettering(crop, region)
        if ink is None:
            return result
        found = _detect(ink, local, vertical, inside)
        if found is not None:
            result[y:bb, x:rr] = found
    except Exception:
        mt_trouble.note()
        pass
    return result


_KANA = re.compile("[\u3041-\u3096\u30a1-\u30fa\u30fc\u30fb]+")


def drop(image, regions, log=lambda s: None):
    """Regions without those that are only the reading aid of another one.

    "ookata" beside its kanji was translated as a speech of its own: a tiny
    "ROUGHLY" at the edge of the bubble. Two books, 114 pages: 0.44 to 0.91 of
    the ink of the five reading aids is ruby of their neighbour, at most 0.07
    of any real speech.
    """
    rgb = _rgb(image)
    if rgb is None or len(regions) < 2:
        return regions
    height, width = rgb.shape[:2]
    lines = [_boxes([(*np.min(p, axis=0), *np.max(p, axis=0)) for p in r.lines], width, height) for r in regions]
    gone = set()
    for i, region in enumerate(regions):
        if not lines[i] or not _KANA.fullmatch(str(region.text).strip()):
            continue
        x, y, r, b = _bounds(lines[i])
        part = rgb[y:b, x:r]
        paper = _paper(part.reshape(-1, 3))
        if paper is None:
            continue
        ink = np.abs(part.astype(np.int16) - paper).max(axis=2) > 90
        for j, other in enumerate(regions):
            if j == i or j in gone or not lines[j] or ink.sum() < 8:
                continue
            l, t, rr, bb = _bounds(lines[j])
            if l - 40 > r or rr + 40 < x or t - 40 > b or bb + 40 < y:
                continue
            found = mask(rgb, lines[j])[y:b, x:r]
            if (found & ink).sum() >= 0.25 * ink.sum():
                other._mt_ruby = [*getattr(other, "_mt_ruby", ()), *region.lines]
                gone.add(i)
                log("reading aid, no speech of its own: %s (of %s)" % (region.text, other.text))
                break
    return [r for i, r in enumerate(regions) if i not in gone]


def hide(image, box, ink):
    """Paint ruby in an OCR crop and return a mask in ink's coordinates."""
    empty = np.empty((0, 0, 3), np.uint8)
    crop = empty
    try:
        a = np.asarray(image)
        if a.ndim < 2:
            return empty, None
        h, w = a.shape[:2]
        q = _box(box, w, h)
        if q is None:
            return empty, None
        l, t, r, b = q
        rgb = _rgb(a[t:b, l:r])
        if rgb is None:
            return empty, None
        crop = rgb.copy()
        strokes, x0, y0 = ink
        strokes = np.asarray(strokes, dtype=bool)
        if strokes.ndim != 2 or not strokes.size:
            return crop, None
        x0, y0 = int(x0), int(y0)
        ih, iw = strokes.shape
        x, y = max(l, x0), max(t, y0)
        rr, bb = min(r, x0 + iw), min(b, y0 + ih)
        if rr <= x or bb <= y:
            return crop, None
        local = [(x - x0, y - y0, rr - x0, bb - y0)]
        found = _detect(strokes, local, None)
        if found is None:
            return crop, None

        sy = slice(y - y0, bb - y0)
        sx = slice(x - x0, rr - x0)
        target = found[sy, sx]
        if not target.any():
            return crop, None
        part = crop[y - t:bb - t, x - l:rr - l]
        background = part[~strokes[sy, sx]]
        paper = _paper(background)
        if paper is None:
            return crop, None

        # Use nearby paper where possible, especially on tinted balloons.
        pad = 5
        ring = cv2.dilate(target.astype(np.uint8),
                          np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
        nearby = part[(ring != 0) & ~strokes[sy, sx]]
        if len(nearby) >= 12:
            close = np.max(np.abs(nearby.astype(np.int16) - paper), axis=1) <= 18
            if close.sum() >= 12:
                paper = np.median(nearby[close], axis=0)
        part[target] = np.asarray(paper, dtype=np.uint8)
        return crop, found
    except Exception:
        mt_trouble.note()
        return crop, None


if __name__ == "__main__":
    def _line(a, p, q, thickness=2):
        cv2.line(a, p, q, 1, thickness, cv2.LINE_8)

    def _main(a, x, y, n=32):
        d = n - 1
        k = max(2, round(n / 11))
        _line(a, (x + 1, y + 2), (x + d - 1, y + 2), k)
        _line(a, (x + 2, y + 2), (x + 2, y + d - 1), k)
        _line(a, (x + d - 2, y + 2), (x + d - 2, y + d - 1), k)
        _line(a, (x + 2, y + d - 1), (x + d - 2, y + d - 1), k)
        _line(a, (x + 2, y + n // 2), (x + d - 2, y + n // 2), k)
        _line(a, (x + n // 2, y + 2), (x + n // 2, y + d - 1), k)

    def _kana(a, x, y):
        _line(a, (x + 1, y + 1), (x + 1, y + 8), 2)
        cv2.ellipse(a, (x + 5, y + 8), (4, 4), 0, 0, 180, 1, 2)
        _line(a, (x + 9, y + 8), (x + 10, y + 6), 2)

    def _scene(cols=(42,), ruby=True):
        main = np.zeros((210, 250), np.uint8)
        small = np.zeros_like(main)
        for x in cols:
            for y in (30, 70, 110, 150):
                _main(main, x, y)
            if ruby:
                for y in (33, 50, 72):
                    _kana(small, x + 36, y)
        return main, small

    def _image(main, small, colour=(16, 16, 16), paper=(250, 250, 250)):
        a = np.empty((*main.shape, 3), np.uint8)
        a[:] = paper
        a[(main | small) != 0] = colour
        return a

    def _matches(found, expected):
        return (found is not None and found.dtype == np.bool_ and
                np.array_equal(found, expected != 0))

    failures = []

    def _check(name, test):
        try:
            passed = bool(test())
        except Exception:
            passed = False
        print("  PASS  " + name if passed else "  FAIL  " + name)
        if not passed:
            failures.append(name)

    m, f = _scene()
    box = (37, 24, 77, 190)
    img = _image(m, f)
    _check("one column with ruby",
           lambda: _matches(mask(img, [box]), f))

    m3, f3 = _scene((30, 86, 142))
    img3 = _image(m3, f3)
    _check("three columns in one box with ruby between",
           lambda: _matches(mask(img3, [(25, 24, 179, 190)], True), f3))
    _check("columns exclude ruby",
           lambda: len(columns((m3 | f3) != 0)) == 3)

    horizontal = np.rot90(img, 1)
    hbox = (24, img.shape[1] - 77, 190, img.shape[1] - 37)
    _check("horizontal with ruby above",
           lambda: _matches(mask(horizontal, [hbox]), np.rot90(f, 1)))

    _check("coloured text",
           lambda: all(_matches(mask(_image(m, f, c), [box]), f)
                       for c in ((18, 124, 63), (149, 24, 36), (235, 109, 22))))
    _check("light text on dark",
           lambda: _matches(mask(_image(m, f, (239, 232, 217),
                                        (30, 34, 45)), [box]), f))

    single = np.zeros_like(f)
    _kana(single, 78, 39)
    _check("single reading glyph",
           lambda: _matches(mask(_image(m, single), [box]), single))

    small_main = m.copy()
    small_main[66:106, :] = 0
    _kana(small_main, 58, 80)
    _check("small っ kept",
           lambda: not mask(_image(small_main, np.zeros_like(f)), [box]).any())

    punctuation = m.copy()
    cv2.circle(punctuation, (83, 41), 5, 1, 2)
    _line(punctuation, (80, 75), (85, 80), 2)
    _line(punctuation, (83, 112), (83, 126), 2)
    for yy in (151, 157, 163):
        cv2.circle(punctuation, (82, yy), 1, 1, -1)
    _check("punctuation kept",
           lambda: not mask(_image(punctuation, np.zeros_like(f)), [box]).any())

    heart = m.copy()
    points = np.array([[84, 45], [77, 38], [77, 34], [80, 32],
                       [84, 35], [88, 32], [91, 34], [91, 38]], np.int32)
    cv2.fillPoly(heart, [points], 1)
    _check("hearts kept",
           lambda: not mask(_image(heart, np.zeros_like(f)), [box]).any())

    other = m.copy()
    for yy in (32, 51, 70, 89, 108, 127):
        _kana(other, 116, yy)
    _check("second small speech kept",
           lambda: not mask(_image(other, np.zeros_like(f)),
                            [(37, 24, 135, 190)], True).any())

    border = m.copy()
    cv2.ellipse(border, (57, 104), (94, 101), 0, 0, 360, 1, 3)
    _check("outline untouched",
           lambda: _matches(mask(_image(border, f), [box]), f))

    next_main, _ = _scene((42, 98), False)
    _check("next full column kept",
           lambda: _matches(mask(_image(next_main, f),
                                 [(37, 24, 134, 190)], True), f))

    closed = np.ones(m.shape, bool)
    closed[:, 77:] = False
    _check("bubble boundary respected",
           lambda: not mask(img, [box], closed=closed).any())

    def _hide_test():
        x0, y0 = 25, 12
        strokes = (m | f)[y0:202, x0:120] != 0
        q = (32, 20, 103, 195)
        painted, found = hide(img, q, (strokes, x0, y0))
        expected = _image(m, np.zeros_like(f))[20:195, 32:103]
        return (_matches(found, f[y0:202, x0:120]) and
                np.array_equal(painted, expected) and
                np.array_equal(img, _image(m, f)))

    _check("hide() paints only ruby", _hide_test)
    def _drop_test():
        from types import SimpleNamespace as R
        quad = lambda l, t, r, b: np.array([[l, t], [r, t], [r, b], [l, b]])
        speech = R(text="\u5927\u65b9", lines=[quad(37, 24, 77, 190)])
        aid = R(text="\u304a\u304a", lines=[quad(76, 30, 94, 86)])
        near = _image(m, single * 0)
        left = drop(img, [aid, speech])
        both = drop(near, [R(text="\u3042", lines=[quad(100, 30, 118, 86)]), speech])
        return left == [speech] and len(speech._mt_ruby) == 1 and len(both) == 2

    _check("a reading aid is no speech of its own", _drop_test)
    _check("empty and off-page boxes",
           lambda: not mask(img, [(-30, 0, -1, 40), (1, 1, 1, 1)]).any())
    if failures:
        raise SystemExit(1)
    print("ALL PASS")
