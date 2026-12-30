"""Refine detected text masks and clean up white balloon residue.

1. Resize the image and detection mask and scale the text lines.
2. Split connected components at line borders and assign them to lines.
3. Refine each assigned line with a dense CRF and adaptive dilation.
4. Combine the line masks, dilate once more and restore source resolution.
5. Remove small masked remnants inside translated white balloons in place.
"""

from __future__ import annotations

import mt_trouble
import os
import cv2
import numpy as np
from shapely.geometry import box

from .types import TextLine


def _line_rect(line):
    """Truncate the origin and dimensions independently."""
    x, y = line.pts.min(axis=0)
    right, bottom = line.pts.max(axis=0)
    return int(x), int(y), int(right - x), int(bottom - y)


def _expand(rect, margin, width, height):
    """Expand a rectangle, leaving out the last image row and column."""
    x, y, w, h = rect
    x = max(x - margin, 0)
    y = max(y - margin, 0)
    w = min(w + 2 * margin, width - x - 1)
    h = min(h + 2 * margin, height - y - 1)
    return x, y, w, h


def _slices(rect):
    x, y, w, h = rect
    return slice(y, y + h), slice(x, x + w)


def _union_rect(previous, rect):
    if previous is None:
        return rect

    x, y, w, h = previous
    rx, ry, rw, rh = rect
    left = min(x, rx)
    top = min(y, ry)
    right = max(x + w, rx + rw)
    bottom = max(y + h, ry + rh)
    return left, top, right - left, bottom - top


def _choose_line(rect, area, lines, polygons, areas, bounds):
    """Choose a line by overlap, falling back to centroid distance."""
    x, y, w, h = rect
    right, bottom = x + w, y + h
    component = box(x, y, right, bottom)
    ratios = np.zeros(len(lines), dtype=np.float32)

    # Disjoint bounding boxes cannot contribute positive intersection area.
    lefts, tops, rights, bottoms = bounds
    candidates = np.flatnonzero(
        (lefts < right) & (rights > x) & (tops < bottom) & (bottoms > y)
    )
    for i in candidates:
        denominator = min(area, areas[i])
        if denominator > 0:
            overlap = polygons[i].intersection(component).area
            ratios[i] = overlap / denominator

    selected = int(ratios.argmax())

    # This rejection deliberately happens before the distance fallback.
    if area >= areas[selected]:
        return None

    if ratios[selected] <= 0.01:
        center = component.centroid
        distances = np.fromiter(
            (polygon.distance(center) for polygon in polygons),
            dtype=np.float32,
            count=len(polygons),
        )
        selected = int(distances.argmin())
        limit = max(min(lines[selected].font_size, w, h), 10)
        if distances[selected] >= 0.5 * limit:
            return None

    return selected


def _assign_components(mask, lines):
    """Build independent line masks and their component union rectangles."""
    for line in lines:
        x, y, w, h = _line_rect(line)
        cv2.rectangle(mask, (x, y), (x + w, y + h), 0, 1)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    polygons = [line.polygon for line in lines]
    areas = [polygon.area for polygon in polygons]
    bounds = np.asarray([polygon.bounds for polygon in polygons], dtype=np.float64).T

    # Allocate a line's zero mask only when its first component is accepted.
    masks = [None] * len(lines)
    rectangles = [None] * len(lines)

    for label in range(1, count):
        x, y, w, h, area = map(int, stats[label])
        if area <= 9:
            continue

        rect = x, y, w, h
        selected = _choose_line(rect, area, lines, polygons, areas, bounds)
        if selected is None:
            continue

        if masks[selected] is None:
            masks[selected] = np.zeros_like(mask)

        # Compare labels only inside this component's statistics rectangle.
        crop = _slices(rect)
        target = masks[selected][crop]
        target[labels[crop] == label] = 255
        rectangles[selected] = _union_rect(rectangles[selected], rect)

    return masks, rectangles


def _refine_line(line_mask, rect, output, edge):
    """The finder's marks of one line, with a thin edge.

    The margin used to be 30% of the "letter size", which for a block of several
    columns was the width of the whole block: faces beside the text and the
    artwork in see-through bubbles were wiped with it.
    """
    height, width = output.shape
    crop = _slices(_expand(rect, 2 * edge + 1, width, height))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge + 1, 2 * edge + 1))
    target = output[crop]
    cv2.bitwise_or(target, cv2.dilate(line_mask[crop], kernel), dst=target)


def refine(regions, image, raw_mask, dilation_offset=30, kernel_size=3) -> np.ndarray:
    """Return a source-resolution uint8 text mask containing only 0 and 255."""
    height, width = image.shape[:2]
    mask_height = raw_mask.shape[0]
    scale = max(min((mask_height - height / 3) / mask_height, 1.0), 0.5)
    size = int(width * scale), int(height * scale)

    # Use the common unrounded scale, not the rounded resize dimensions.
    lines = [
        TextLine(points * scale)
        for region in regions
        for points in region.lines
    ]
    if not lines:
        return np.zeros((height, width), dtype=np.uint8)

    working_mask = cv2.resize(raw_mask, size, interpolation=cv2.INTER_LINEAR)
    working_mask[working_mask > 0] = 255

    masks, rectangles = _assign_components(working_mask, lines)
    if all(rect is None for rect in rectangles):
        return np.zeros((height, width), dtype=np.uint8)

    output = np.zeros_like(working_mask)
    # 10 is the program's own setting: the finder's marks and a thin edge
    edge = max(1, max(3, round(max(output.shape) / 600)) + round(0.15 * (dilation_offset - 10)))

    for line, line_mask, rect in zip(lines, masks, rectangles):
        if rect is None:
            continue
        _refine_line(line_mask, rect, output, edge)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    output = cv2.dilate(output, kernel)
    output = cv2.resize(output, (width, height), interpolation=cv2.INTER_LINEAR)
    output[output > 0] = 255
    return output


def _finish_strokes(image, out, letters, region, kernel):
    """A stroke that is mostly lettering goes completely: of a long dash the
    finder marks only the first part, and the rest stayed as a stub. Only strokes
    begun on: all others nearby are text left as drawn (a lone ? in the bubble above,
    the number behind a title went with them; pages 99 and 100, 2026-12-23)."""
    try:
        ink = region.get_font_colors()[0]
    except Exception:
        mt_trouble.note()
        ink = None
    if ink is None:
        return
    height, width = out.shape
    x1, y1, x2, y2 = _box_of(region)
    at = np.s_[max(0, y1 - 60):min(height, y2 + 60), max(0, x1 - 60):min(width, x2 + 60)]
    same = np.abs(image[at][..., :3].astype(np.int16) - np.asarray(ink[:3], np.int16)).max(axis=2) < 70
    count, labels, stats, _ = cv2.connectedComponentsWithStats(same.astype(np.uint8), connectivity=8)
    if count < 2:
        return
    area = np.maximum(1, stats[:, cv2.CC_STAT_AREA])
    marked = np.bincount(labels[letters[at] & same], minlength=count) / area
    erased = np.bincount(labels[(out[at] > 0) & same], minlength=count) / area
    # a reading aid beside its kanji goes too: small, and right at the text
    from .tails import _letter
    letter = _letter(getattr(region, "text", ""), (x1, y1, x2, y2))
    x, y, w, h = (stats[:, k] for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    x, y, near = x + at[1].start, y + at[0].start, 0.4 * letter
    aid = ((np.maximum(w, h) <= 0.6 * letter) & (x >= x1 - near) & (x + w <= x2 + near)
           & (y >= y1 - near / 2) & (y + h <= y2 + near / 2))
    todo = (marked >= 0.5) & ((erased >= 0.1) | aid) & (erased < 1)
    todo[0] = False
    if todo.any():
        cv2.bitwise_or(out[at], cv2.dilate(todo[labels].astype(np.uint8) * 255, kernel), dst=out[at])
    # A big letter among speed lines of its own colour is one shape with them, and the end of a
    # stroke stayed (page 118, 2026-12-24). Its strokes are thick: without the thin lines it
    # stands alone, and what is nearly all erased goes completely.
    if letter >= 60:
        size = 2 * int(round(0.02 * letter)) + 1
        thick = cv2.morphologyEx(same.astype(np.uint8), cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
        area = np.maximum(1, stats[:, cv2.CC_STAT_AREA])
        marked = np.bincount(labels[letters[at] & (thick > 0)], minlength=count) / area
        erased = np.bincount(labels[(out[at] > 0) & (thick > 0)], minlength=count) / area
        todo = (marked >= 0.4) & (erased >= 0.8) & (erased < 1)
        todo[0] = False
        if todo.any():
            cv2.bitwise_or(out[at], cv2.dilate(todo[labels].astype(np.uint8) * 255, kernel), dst=out[at])


def _finish_rim(image, out, region, inks):
    """The light edge round letters on the artwork goes completely. A sliver of it left beside
    a reading sign, on grey, made the painter paint a white dot (page 110, 2026-12-24)."""
    from .tails import _letter
    if not inks or len(inks) < 2 or min(inks[1][:3]) < 180:      # its mean with the grey round it
        return
    height, width = out.shape
    x1, y1, x2, y2 = _box_of(region)
    air = int(max(12, 0.6 * _letter(getattr(region, "text", ""), (x1, y1, x2, y2))))
    at = np.s_[max(0, y1 - air):min(height, y2 + air), max(0, x1 - air):min(width, x2 + air)]
    rim = cv2.morphologyEx((image[at][..., :3].min(axis=2) > 225).astype(np.uint8), cv2.MORPH_OPEN,
                           np.ones((3, 3), np.uint8)) > 0      # not the white dots of a screen tone
    count, labels, stats, _ = cv2.connectedComponentsWithStats(rim.astype(np.uint8), connectivity=8)
    erased = np.bincount(labels[(out[at] > 0) & rim], minlength=count) / np.maximum(1, stats[:, cv2.CC_STAT_AREA])
    todo = (erased >= 0.8) & (erased < 1)
    todo[0] = False
    if todo.any():
        cv2.bitwise_or(out[at], cv2.dilate(todo[labels].astype(np.uint8) * 255, np.ones((7, 7), np.uint8)), dst=out[at])


def _same_box(points, rect):
    x, y = np.min(points, axis=0)
    r, b = np.max(points, axis=0)
    w, h = max(0, min(r, rect[2]) - max(x, rect[0])), max(0, min(b, rect[3]) - max(y, rect[1]))
    return w * h > 0.7 * max((r - x) * (b - y), (rect[2] - rect[0]) * (rect[3] - rect[1]))


def _part_of(points, rect):
    """The bubble read as one piece, or one of the texts it was split into."""
    if _same_box(points, rect):
        return True
    x, y = np.min(points, axis=0)
    r, b = np.max(points, axis=0)
    w, h = max(0, min(r, rect[2]) - max(x, rect[0])), max(0, min(b, rect[3]) - max(y, rect[1]))
    return w * h > 0.7 * max(1, (r - x) * (b - y))


def drawn_on(image, raw_mask, region) -> list:
    """The finder's marks on dark artwork that letters stand on -> [(x, y, marks to drop)]

    The dots of a line stood on the black suit of a small man: more than half of the suit was
    marked, so the whole man was erased with them (magic manga, page 55, 2026-12-25). Judged by
    the text's own letters: these are marked completely and have strokes of one thickness. What is
    marked in part only, larger than two letters and twice as thick or more is no letter. On 274
    pages of three books it changes two: this one, and a dark shape beside a text."""
    from .tails import _letter
    try:
        ink = np.asarray(region.get_font_colors()[0][:3], np.int16)
    except Exception:
        mt_trouble.note()
        return []
    x1, y1, x2, y2 = _box_of(region)
    letter = _letter(getattr(region, "text", ""), (x1, y1, x2, y2))
    height, width = image.shape[:2]
    x0, y0 = max(0, x1 - 60), max(0, y1 - 60)
    at = np.s_[y0:min(height, y2 + 60), x0:min(width, x2 + 60)]
    same = (np.abs(image[at][..., :3].astype(np.int16) - ink).max(axis=2) < 70).astype(np.uint8)
    if not same.size or letter < 20:                 # in tiny print two letters stick together (page 67)
        return []
    same = cv2.morphologyEx(same, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))     # a dotted grey is one shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(same, connectivity=8)
    if count < 6:
        return []
    marks = raw_mask[at] > 60 if raw_mask.shape == (height, width) else cv2.resize(
        (raw_mask > 60).astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)[at] > 0
    flat, thick = labels.ravel(), cv2.distanceTransform(same, cv2.DIST_L2, 5).ravel()
    area = np.maximum(1, stats[:, cv2.CC_STAT_AREA])
    marked = np.bincount(flat[marks.ravel()], minlength=count) / area
    radius = np.zeros(count, np.float32)
    np.maximum.at(radius, flat, thick)
    large = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    own = (marked >= 0.95) & (large >= 0.2 * letter) & (large <= 1.5 * letter)
    own[0] = False
    if own.sum() < 5:
        return []                                    # too few letters to know their strokes
    usual = max(1.5, float(np.median(radius[own])))
    out, near = [], None
    for i in np.nonzero((marked > 0.02) & (marked < 0.8) & (large > 2 * letter) & (radius >= 2 * usual))[0]:
        if not i:
            continue
        # its thick part alone: a letter may run into it, and that has to go
        shape = labels == i
        core = cv2.dilate((shape & (thick.reshape(same.shape) > 1.5 * usual)).astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(3 * usual) | 1,) * 2)) > 0
        core &= shape
        if core.sum() < 0.3 * letter * letter or marks[core].mean() < 0.3:
            continue                                 # hardly marked: nothing goes wrong there
        if near is None:                             # the letters themselves and the paper right at them
            own = (marked >= 0.8) & (large <= 1.5 * letter) & (large >= 0.1 * letter)
            own |= (marked >= 0.1) & (large <= 0.3 * letter) & (large >= 0.1 * letter)      # a dot
            own[0] = False
            near = cv2.dilate(own[labels].astype(np.uint8), np.ones((2 * int(0.13 * letter) + 1,) * 2, np.uint8)) > 0
        free = (cv2.dilate(core.astype(np.uint8), np.ones((2 * int(0.2 * letter) + 1,) * 2, np.uint8)) > 0) & marks & ~near
        ys, xs = np.nonzero(free)
        if len(ys):
            y, x = int(ys.min()), int(xs.min())
            out.append((x0 + x, y0 + y, free[y:ys.max() + 1, x:xs.max() + 1]))
    return out


def _without_artwork(image, raw_mask, regions):
    """The finder's marks without the artwork that letters stand on."""
    found = [s for region in regions for s in drawn_on(image, raw_mask, region)]
    if not found:
        return raw_mask
    height, width = image.shape[:2]
    art = np.zeros((height, width), np.uint8)
    for x, y, shape in found:
        art[y:y + shape.shape[0], x:x + shape.shape[1]][shape] = 1
    if raw_mask.shape != art.shape:
        art = cv2.resize(art, raw_mask.shape[::-1], interpolation=cv2.INTER_NEAREST)
    out = raw_mask.copy()
    # refine() takes the faintest mark: the pale rim round these goes with them
    out[(cv2.dilate(art, np.ones((9, 9), np.uint8)) > 0) & (raw_mask <= 60)] = 0
    out[art > 0] = 0
    return out


def _all_marked(image, raw_mask, region):
    """The reader read the whole text, the finder marked only some of its letters, and the others stayed beside the English
    (15 of 3632 texts of a magazine, 2026-12-28). A text of 26 letters with the ink of five is not complete: then what stands
    in its lines, looks like letters and has their colour is marked too. -> how many pieces were added; raw_mask in place"""
    from .tails import _core, _letter
    text = getattr(region, "text", "") or ""
    n = len(_core(text))
    if n < 3 or float(getattr(region, "_mt_prob", 1.0)) < 0.8:
        return 0
    height, width = image.shape[:2]
    x1, y1, x2, y2 = _box_of(region)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if x2 - x1 < 12 or y2 - y1 < 12:
        return 0
    size = _letter(text, (x1, y1, x2, y2))
    marks = raw_mask if raw_mask.shape == (height, width) else cv2.resize(raw_mask, (width, height), interpolation=cv2.INTER_NEAREST)
    marks = marks[y1:y2, x1:x2] > 60
    gray = cv2.cvtColor(np.ascontiguousarray(image[y1:y2, x1:x2, :3]), cv2.COLOR_RGB2GRAY).astype(np.int16)
    paper = int(np.median(gray))
    ink = gray < paper - 90 if paper >= 128 else gray > paper + 90
    count, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if count < 4 or (np.abs(gray[~ink] - paper) < 30).mean() < 0.8:        # not on plain paper
        return 0
    hit = np.bincount(lab[marks & ink], minlength=count) / np.maximum(1, st[:, cv2.CC_STAT_AREA])
    side = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    w, h = x2 - x1, y2 - y1
    inside = (st[:, 0] > 0) & (st[:, 1] > 0) & (st[:, 0] + st[:, 2] < w) & (st[:, 1] + st[:, 3] < h)
    like = inside & (side <= 1.7 * size) & (st[:, cv2.CC_STAT_AREA] >= 6)
    like[0] = False
    known, new = like & (hit >= 0.3), like & (hit < 0.3)
    large = side >= 0.3 * size
    area = st[:, cv2.CC_STAT_AREA]
    if area[new & large].sum() < 0.35 * area[like & large].sum() or area[known & large].sum() / (n * size * size) > 0.14:
        return 0
    far = cv2.distanceTransform(np.pad(ink, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    thick = np.zeros(count, np.float32)
    np.maximum.at(thick, lab.ravel(), far.ravel())
    usual = float(np.median(thick[like & large])) if (like & large).any() else 0
    new &= (thick <= 2.2 * usual + 1)
    if not (new & large).any():
        return 0
    full = np.isin(lab, np.flatnonzero(new)).astype(np.uint8)
    full = cv2.dilate(full, np.ones((3, 3), np.uint8))
    whole = np.zeros((height, width), np.uint8)
    whole[y1:y2, x1:x2] = full
    if raw_mask.shape != whole.shape:
        whole = cv2.resize(whole, raw_mask.shape[::-1], interpolation=cv2.INTER_AREA)
    raw_mask[whole > 0] = 255
    return int(new.sum())


def _huge_letters(image, raw_mask, region):
    """Huge black letters on the drawing: the finder marked bits of the drawing between them, and the letters stood under
    their English (壊せ!!!, 未知を!!!, 2026-12-28). What tells them from the drawing is the white edge all round each stroke.
    -> how many strokes were added; raw_mask in place, without the marks that were none of theirs"""
    from .tails import _core, _letter
    text = getattr(region, "text", "") or ""
    if not _core(text) or float(getattr(region, "_mt_prob", 1.0)) < 0.8:
        return 0
    height, width = image.shape[:2]
    x1, y1, x2, y2 = _box_of(region)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    size = _letter(text, (x1, y1, x2, y2))
    if size < 70:
        return 0
    marks = raw_mask if raw_mask.shape == (height, width) else cv2.resize(raw_mask, (width, height), interpolation=cv2.INTER_NEAREST)
    marks = marks[y1:y2, x1:x2] > 60
    gray = cv2.cvtColor(np.ascontiguousarray(image[y1:y2, x1:x2, :3]), cv2.COLOR_RGB2GRAY)
    black = (gray < 80).astype(np.uint8)
    pen = 2 * max(1, int(round(0.025 * size))) + 1                          # thinner than any stroke of such a letter
    thick = cv2.morphologyEx(black, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pen, pen)))
    count, lab, st, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
    away = 2 * max(2, int(round(0.04 * size))) + 1
    found = np.zeros(count, bool)
    for k in range(1, count):
        x, y, w, h, area = (int(v) for v in st[k])
        if max(w, h) > 1.8 * size or max(w, h) < 0.12 * size or area < 0.004 * size * size:
            continue
        a, b, c, d = max(0, x - away), max(0, y - away), min(lab.shape[1], x + w + away), min(lab.shape[0], y + h + away)
        one = (lab[b:d, a:c] == k).astype(np.uint8)
        near, far = cv2.dilate(one, np.ones((5, 5), np.uint8)), cv2.dilate(one, np.ones((away, away), np.uint8))
        ring = (far > 0) & (near == 0)
        if ring.sum() and (gray[b:d, a:c][ring] > 200).mean() >= 0.8:
            found[k] = True
    area = st[:, cv2.CC_STAT_AREA]
    ink = np.isin(lab, np.flatnonzero(found))
    if not found.any() or area[found].sum() < 0.12 * len(_core(text)) * size * size:
        return 0
    if (marks & ink).sum() > 0.6 * ink.sum():                                # they are marked already
        return 0
    whole = np.zeros((height, width), np.uint8)
    whole[y1:y2, x1:x2] = cv2.dilate(ink.astype(np.uint8), np.ones((away, away), np.uint8))
    room = np.zeros((height, width), np.uint8)
    room[y1:y2, x1:x2] = 1
    if raw_mask.shape != whole.shape:
        whole, room = (cv2.resize(z, raw_mask.shape[::-1], interpolation=cv2.INTER_NEAREST) for z in (whole, room))
    raw_mask[(room > 0) & (whole == 0)] = 0
    raw_mask[whole > 0] = 255
    return int(found.sum())


def erase(regions, image, raw_mask, dilation_offset=30, whole=()) -> np.ndarray:
    """What to redraw: refine(), except for two cases it gets wrong.

    whole: (box, text, (ink, x, y)) of bubbles read as one piece. Their "line" is
    the bubble, so refine's margin (30% of the line) ate the drawn outline:
    here exactly the ink goes, with a thin edge.
    An artist's mark goes together with the thick outline of its letters.
    """
    from types import SimpleNamespace
    raw_mask = _without_artwork(image, raw_mask, regions)
    raw_mask = raw_mask.copy()
    for region in regions:                           # more of a text than the finder marked, seen by what the reader read
        if not _huge_letters(image, raw_mask, region):
            _all_marked(image, raw_mask, region)
    boxes = [w[0] for w in whole]
    rest = []
    for region in regions:
        lines = [p for p in region.lines if not any(_part_of(np.asarray(p), b) for b in boxes)]
        # exactly the ink goes: mt_typeset must not put pale strokes back
        region._mt_exact = len(lines) < len(region.lines)
        # ...nor sweep up the hearts and shading left out of the ink on purpose
        region._mt_only_letters = any(getattr(w[2], "only", False) and _part_of(np.asarray(p), w[0])
                                      for w in whole for p in region.lines)
        # its reading aid, read as a speech of its own (ruby.drop): erased with it
        lines += [p for p in getattr(region, "_mt_ruby", ()) if not any(_part_of(np.asarray(p), b) for b in boxes)]
        if lines:
            rest.append(SimpleNamespace(lines=lines))
    out = refine(rest, image, raw_mask, dilation_offset)
    height, width = out.shape
    edge = max(3, round(max(height, width) / 600))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge + 1, 2 * edge + 1))
    kept = [p for region in regions for p in (*region.lines, *getattr(region, "_mt_ruby", ()))]
    import mt_bubbles
    det = mt_bubbles.detect(image) if whole else None
    whole = [(b, t, (_no_artwork(image, i[0], i[1], i[2], det), i[1], i[2])) for b, t, i in whole]
    for box_, _text, (ink, x0, y0) in whole:
        if not any(_part_of(np.asarray(p), box_) for p in kept):
            continue                             # left as drawn after all
        full = np.zeros_like(out)
        full[y0:y0 + ink.shape[0], x0:x0 + ink.shape[1]][ink] = 255
        cv2.bitwise_or(out, cv2.dilate(full, kernel), dst=out)
    # the tiny reading kana beside kanji: the finder leaves them out, and they
    # stayed behind as specks under the English
    from . import ruby
    small = np.ones((5, 5), np.uint8)
    # which pixels are letters, as the text finder sees it: mt_typeset removes
    # nothing else, so a face or dots inside a line's box stay
    letters = raw_mask > 60
    if letters.shape != out.shape:
        letters = cv2.resize(letters.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    for _box, _text, (ink, x0, y0) in whole:
        letters[y0:y0 + ink.shape[0], x0:x0 + ink.shape[1]] |= ink > 0
    for region in regions:
        region._mt_letters = letters
        _finish_strokes(image, out, letters, region, kernel)
        ink = ruby.mask(image, [(*np.min(p, axis=0), *np.max(p, axis=0)) for p in region.lines])
        if ink.any():
            letters |= ink > 0
            cv2.bitwise_or(out, cv2.dilate(ink.astype(np.uint8) * 255, small), dst=out)
    # Lettering straight on the artwork has a thick light outline too, and it
    # stayed as white blobs over hair and windows.
    import mt_bubbles
    from .outline import outline_mask
    det = mt_bubbles.detect(image)
    framed = []
    for region in regions:
        pts = np.concatenate([np.asarray(p).reshape(-1, 2) for p in region.lines])
        around = (*pts.min(axis=0), *pts.max(axis=0))
        mark = is_mark(getattr(region, "text", ""), region.lines, width, height)
        frame = None if mark or len(getattr(region, "text", "")) < 2 else _frame(image, tuple(int(v) for v in around))   # 口 is no frame
        if frame:
            framed.append((region, frame))
            continue                             # a label: its own paper, no artwork
        box_ = tuple(int(v) for v in around)
        if mark or (det and (mt_bubbles.is_free_text(box_, det) or _just_outline(image, box_, region, det)
                             or _see_through(image, box_, region, det))):
            try:
                ink = region.get_font_colors()[0]
            except Exception:
                mt_trouble.note()
                ink = None
            if mark:
                done = [_cover_outline(image, out, points, ink, mark) for points in region.lines]
                region._mt_outlined = [d for d in done if d]     # mt_typeset must not put these back
            else:
                region._mt_on_art = True     # mt_typeset looks again, with the clean page to compare
                try:
                    inks = [c for c in region.get_font_colors() if c is not None]
                except Exception:
                    mt_trouble.note()
                    inks = None
                if _on_banner(image, region, letters):
                    _only_letters(image, out, letters, region, regions)
                    continue
                widths = []
                full_ = _with_dots(image, box_, inks)
                region._mt_dots = full_[3]       # mt_typeset brings the page back below the text otherwise
                for x, y, m in outline_mask(image, [full_], inks, widths=widths,
                                            again=not mt_bubbles.is_free_text(box_, det) if det else False):
                    # a sliver of white left at the edge made the AI paint more white
                    m = cv2.dilate(m.astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
                    part = out[y:y + m.shape[0], x:x + m.shape[1]]
                    cv2.bitwise_or(part, m, dst=part)
                _finish_rim(image, out, region, inks)
                # the English gets an edge as wide as the Japanese had (mt_typeset)
                region._mt_halo = max(widths, default=0)
        elif det:
            i = mt_bubbles.bubble_of(box_, det)
            grey = _grey_paper(image, det["bubbles"][i]) if i is not None else None
            if grey:
                x, y = int(det["bubbles"][i][1]), int(det["bubbles"][i][2])
                part = out[y:y + grey[1].shape[0], x:x + grey[1].shape[1]]
                near = cv2.dilate((part > 0).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
                part[(cv2.dilate((grey[1] & near).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                     & (np.asarray(det["bubbles"][i][0])[:part.shape[0], :part.shape[1]] > 0)] = 255
                region._mt_grey = grey[0]
    for region in regions:
        if not any(region is r for r, _f in framed):
            _cloud(image, out, letters, region)
    if det:
        _spare_lines(image, out, letters, regions, det)
    for region, (line, x, y) in framed:
        _spare_frame(image, out, letters, region, line, x, y, regions)
    for region in regions:
        if getattr(region, "_mt_person", False):
            _over_person(out, letters, region, regions, image)
            _cloud(image, out, letters, region)
    return out


def _frame(image, box_):
    """The drawn frame of a label with this text in it -> (its line, x, y), or None.

    Erasing letters of a tiny label took its frame too, the margin round the
    letters is wider than the paper there (page 144, 2026-12-23). One dark line,
    all four sides straight along its box, nothing of it inside. Of 743 texts on
    123 pages it found the 12 with a frame and no other."""
    x1, y1, x2, y2 = box_
    w, h = x2 - x1, y2 - y1
    pad = int(max(12, 0.8 * min(w, h)))
    left, top = max(0, x1 - pad), max(0, y1 - pad)
    part = np.ascontiguousarray(image[top:y2 + pad, left:x2 + pad, :3]).astype(np.uint8)
    if not part.size:
        return None
    gray = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY)
    cx, cy = (x1 + x2) / 2 - left, (y1 + y2) / 2 - top
    for dark in (130, 80):                       # 80: a grey drawing touches the frame
        n, label, box, _ = cv2.connectedComponentsWithStats((gray < dark).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            a, b, c, d = (int(v) for v in box[i][:4])
            if c < 0.7 * w or d < 0.7 * h or not (a < cx < a + c and b < cy < b + d) \
                    or a <= 0 or b <= 0 or a + c >= part.shape[1] or b + d >= part.shape[0]:
                continue
            line = label[b:b + d, a:a + c] == i
            t = max(3, int(0.08 * min(c, d)))
            sides = (line[:t].any(0), line[-t:].any(0), line[:, :t].any(1), line[:, -t:].any(1))
            inside = line[t:-t, t:-t]
            if min(s.mean() for s in sides) >= 0.9 and inside.size and inside.mean() < 0.04:
                return line, a + left, b + top
    found = _four_sides(gray, (x1 - left, y1 - top, x2 - left, y2 - top))
    return found and (found[0], found[1] + left, found[2] + top)


def _four_sides(gray, box_):
    """A frame that is no shape of its own: a horizon runs into it, or an arrow leaves
    through one side. Four straight lines round the text that meet at the corners; one of
    them may be open for a good half of its length (page 95, 2026-12-24)."""
    x1, y1, x2, y2 = (max(0, int(v)) for v in box_)
    thin = gray < 130
    # a line may lean a little; widened across itself only, or it would grow into the letters
    tall, flat = (cv2.dilate(thin.astype(np.uint8), np.ones(k, np.uint8)) > 0 for k in ((1, 3), (3, 1)))
    height, width = thin.shape
    x2, y2 = min(width, x2), min(height, y2)
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None

    def ends(run):
        """How much of a side is drawn, counted from its two corners."""
        gaps = np.flatnonzero(~run)
        return 1.0 if not len(gaps) else min(1.0, (gaps[0] + len(run) - 1 - gaps[-1]) / len(run))

    def upright(columns):
        """The first lines met, nearest first; a letter as high as the text may be among them."""
        found, clean = [], False
        for x in columns:
            if clean and tall[y1:y2, x].mean() >= 0.5:
                found.append(x)
                clean = False
            clean = clean or thin[y1:y2, x].mean() < 0.15
        return found[:6]

    def level(rows, a, b):
        return next((y for y in rows if ends(flat[y, a:b + 1]) >= 0.4), None)

    def closed(l, r):
        """The four sides, when these two uprights belong to a frame round the text."""
        middle = (y1 + y2) // 2
        top, bottom = level(range(middle, -1, -1), l, r), level(range(middle, height), l, r)
        if top is None or bottom is None or bottom - top < 0.6 * (y2 - y1) or r - l < 0.7 * (x2 - x1):
            return None
        shares = sorted((ends(tall[top:bottom + 1, l]), ends(tall[top:bottom + 1, r]),
                         ends(flat[top, l:r + 1]), ends(flat[bottom, l:r + 1])))
        paper = gray[top + 4:bottom - 3, l + 4:r - 3]
        if shares[0] < 0.4 or shares[1] < 0.95 or not paper.size or (paper > 215).sum() < 0.55 * max(1, (paper >= 130).sum()):
            return None
        return l, r, top, bottom

    into = int(0.35 * (x2 - x1))                 # the finder may have taken the frame for a part of the text
    rights = upright(range(x2 - 1 - into, width))
    sides = next((s for l in upright(range(x1 + into, -1, -1)) for r in rights if r - l >= 14
                  for s in (closed(l, r),) if s), None)
    if sides is None:
        return None
    l, r, top, bottom = sides
    # the lines themselves, as thick as they are drawn
    x, y, x_, y_ = max(0, l - 5), max(0, top - 5), min(width, r + 6), min(height, bottom + 6)
    ink = gray[y:y_, x:x_] < 130
    line = np.zeros(ink.shape, bool)
    line[:, :l - x + 2] = line[:, r - x - 1:] = line[:top - y + 2] = line[bottom - y - 1:] = True
    line &= ink
    near = np.flatnonzero(line.mean(axis=0) >= 0.4), np.flatnonzero(line.mean(axis=1) >= 0.4)
    if not len(near[0]) or not len(near[1]):
        return None
    a, c, b, d = near[0][0], near[0][-1] + 1, near[1][0], near[1][-1] + 1
    return line[b:d, a:c], x + int(a), y + int(b)


def _spare_frame(image, out, letters, region, line, x, y, regions):
    """Nothing of a label's frame goes, nor of the drawing beyond it; the paper
    inside gets its own colour back instead of a painted guess (plain_paper)."""
    h, w = line.shape
    g = 14
    # as far as its own erasing reached: the finder took an arrow under the label for a letter
    own = [np.asarray(p) for p in region.lines]
    far = g + int(max(0.4 * min(np.ptp(p[:, 0]), np.ptp(p[:, 1])) for p in own)) if own else g
    a, b = np.min([p.min(axis=0) for p in own], axis=0).astype(int) - far
    c, d = np.max([p.max(axis=0) for p in own], axis=0).astype(int) + far
    top, left = max(0, min(y - g, b)), max(0, min(x - g, a))
    zone = np.s_[top:max(y + h + g, d), left:max(x + w + g, c)]
    edge = np.zeros(out.shape, bool)
    region._mt_label = (x, y, x + w, y + h)      # its English stands in it (mt_typeset)
    edge[y:y + h, x:x + w] = cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    inside = np.zeros(out.shape, bool)
    inside[y:y + h, x:x + w] = True
    beyond = ~inside
    for other in regions:                        # a text right beside the label still goes
        for p in (() if other is region else other.lines):
            p = np.asarray(p)
            m = 4 + int(0.3 * min(np.ptp(p[:, 0]), np.ptp(p[:, 1])))
            a, b = np.maximum(0, p.min(axis=0) - m).astype(int)
            c, d = (p.max(axis=0) + m).astype(int)
            beyond[b:d, a:c] = False
    out[zone][(edge | beyond)[zone]] = 0
    paper = inside & ~edge
    clean = image[paper & (out == 0) & ~letters][:, :3].astype(np.int16)
    if len(clean) >= 20:
        colour = np.median(clean, axis=0)
        if (np.abs(clean - colour).max(axis=1) <= 24).mean() >= 0.85:
            region._mt_banner = (paper, colour)
            return
    # letters that fill their label leave the painter nothing to go by: grey stripes (page 95)
    every = image[paper][:, :3].astype(np.int16)
    if len(every) >= 60:
        colour = np.median(every[every.sum(axis=1) >= np.quantile(every.sum(axis=1), 0.7)], axis=0)
        if colour.min() > 200 and (np.abs(every - colour).max(axis=1) <= 24).mean() >= 0.25:
            region._mt_banner = (paper, colour)


def _box_of(region):
    pts = np.concatenate([np.asarray(p).reshape(-1, 2) for p in region.lines])
    return tuple(int(v) for v in (*pts.min(axis=0), *pts.max(axis=0)))


def _spare_lines(image, mask, letters, regions, det):
    """Take the drawn line of a bubble out of the mask again: the margin round
    the letters is a share of their size, and reached over the line."""
    import mt_bubbles
    height, width = mask.shape
    boxes = [_box_of(r) for r in regions]
    of = [mt_bubbles.bubble_of(b, det) for b in boxes]
    ring = np.ones((25, 25), np.uint8)
    exact = det.get("exact") or ()
    for i in sorted(set(of) - {None}):
        own = [r for r, j in zip(regions, of) if j == i]
        if any(getattr(r, "_mt_on_art", False) or getattr(r, "_mt_outlined", None) for r in own):
            continue                             # no bubble: its light outline goes too
        m, x0, y0 = np.asarray(det["bubbles"][i][0], bool), *map(int, det["bubbles"][i][1:3])
        X, Y = max(0, x0 - 12), max(0, y0 - 12)
        at = np.s_[Y:min(height, y0 + m.shape[0] + 12), X:min(width, x0 + m.shape[1] + 12)]
        part = image[at][..., :3].astype(np.int16)
        shape = np.zeros(part.shape[:2], bool)
        m = m[:shape.shape[0] - (y0 - Y), :shape.shape[1] - (x0 - X)]
        shape[y0 - Y:y0 - Y + m.shape[0], x0 - X:x0 - X + m.shape[1]] = m
        paper = _paper(part, shape)
        if paper is None:
            continue
        paper, _colour, away = paper
        text = np.zeros_like(shape)
        for r in own:
            for p in (*r.lines, *getattr(r, "_mt_ruby", ())):
                a, b = np.min(p, axis=0), np.max(p, axis=0)
                text[max(0, int(a[1]) - Y):max(0, int(b[1]) - Y), max(0, int(a[0]) - X):max(0, int(b[0]) - X)] = True
        if not text.any() or (text & paper).sum() < 0.85 * text.sum():
            continue                             # not sure where the paper ends
        spare = (cv2.dilate(shape.astype(np.uint8), ring) > 0) & ~paper
        line = None
        if i < len(exact) and exact[i]:
            # The text finder's marks are blurred and lay over the drawn line above a big letter: a
            # corner of it was erased, cut off straight where the text's box ends (2026-12-26). Taken
            # out of the marks themselves, for mt_typeset cleans up with them as well.
            line = _drawn_line(away > 40, shape)
            letters[at][line] = False
        guard = cv2.dilate((letters[at] & text).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if line is not None:                     # its soft edge as well
            guard &= shape | (cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
        spare &= ~guard
        for b, j in zip(boxes, of):              # what belongs to other texts stays as it is
            if j != i:
                spare[max(0, b[1] - 12 - Y):max(0, b[3] + 12 - Y), max(0, b[0] - 12 - X):max(0, b[2] + 12 - X)] = False
        mask[at][spare] = 0


def _drawn_line(ink, shape):
    """The line a traced bubble is drawn with: one stroke that runs along a good part of its edge,
    outside it. Not a letter the edge happens to cut (new manga 79: two bubbles in one, no line
    between them), and not a letter that hangs on the line."""
    full = shape.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if count < 2:
        return np.zeros_like(shape)
    edge = (cv2.dilate(full, np.ones((3, 3), np.uint8)) > 0) & ~shape
    touch = np.bincount(labels[edge & ink], minlength=count)
    line = touch >= 0.2 * max(1, int(edge.sum()))
    line[0] = False
    return line[labels] & ~shape


def _paper(part, shape):
    """(the paper within a bubble's drawn line, with the letters standing in it,
    its colour, how far each pixel is from it), or None. part: the page as drawn;
    in a narrow bubble the mask covers so much that only the line was left to see."""
    middle = cv2.erode(np.pad(shape, 1).astype(np.uint8), np.ones((7, 7), np.uint8))[1:-1, 1:-1] > 0
    if middle.sum() < 40:
        return None
    light = part[middle].max(axis=1)
    top = np.argmax(np.convolve(np.bincount(light, minlength=256), np.ones(9), "same"))
    colour = np.median(part[middle][np.abs(light - top) <= 8], axis=0).astype(np.int16)
    away = np.abs(part - colour).max(axis=2)
    n, lab, st, _ = cv2.connectedComponentsWithStats(((away <= 40) & shape).astype(np.uint8), connectivity=4)
    if n < 2:
        return None
    paper = _filled(lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) & shape
    return (paper, colour, away) if paper.sum() >= 0.4 * shape.sum() else None


def _with_dots(image, box_, inks):
    """The box of a column of letters with the dots that go on below it.

    The reader's box ended in the middle of the dots of a drawn EEEH...: half a dot
    was erased and stood there as a smudge (2026-12-24). Only round dots of one size,
    one under another at one distance, the first of them still in the box."""
    x1, y1, x2, y2 = box_
    w = x2 - x1
    if not inks or w < 12 or y2 - y1 < 1.5 * w:
        return box_
    top, left, end = max(0, y2 - w), max(0, x1 - 4), min(image.shape[0], y2 + 5 * w)
    part = image[top:end, left:x2 + 4, :3].astype(np.int16)
    for ink in inks:                             # the reader may take the white edge for the letters
        same = (np.abs(part - np.asarray(ink, np.int16)).max(axis=2) <= 60).astype(np.uint8)
        _, _, st, mid = cv2.connectedComponentsWithStats(same, connectivity=8)
        dots = [(mid[i][1] + top, mid[i][0], max(a, b)) for i, (_x, _y, a, b, n) in enumerate(st.tolist())
                if i and 4 <= min(a, b) and max(a, b) <= 0.45 * w and max(a, b) <= 1.35 * min(a, b) and n >= 0.65 * a * b]
        dots.sort()
        start = [d for d in dots if d[0] - d[2] / 2 < y2]
        if not start:
            continue
        last, step, bottom = start[-1], None, None
        for d in dots[dots.index(last) + 1:]:
            gap = d[0] - last[0]
            if abs(d[1] - last[1]) > 0.35 * last[2] + 2 or abs(d[2] - last[2]) > 0.3 * last[2] + 1 or gap > w \
                    or (step and abs(gap - step) > 0.2 * step + 1):
                break
            last, step, bottom = d, gap, d[0] + d[2] / 2
        if bottom is not None:
            return x1, y1, x2, int(bottom) + 2
    return box_


def _just_outline(image, box_, region, det):
    """The bubble finder takes the thick white outline of letters on artwork for
    a bubble. That one hugs the letters and has no drawn line around it. Measured
    2026-12-22: 0.94 and 1.00 of it is outline; at most 0.79 in 58 real bubbles."""
    import mt_bubbles
    from .outline import outline_mask
    i = mt_bubbles.bubble_of(box_, det)
    try:
        inks = [c for c in region.get_font_colors() if c is not None]
    except Exception:
        mt_trouble.note()
        return False
    if i is None:
        return _outline_pieces(image, box_, inks, det)
    piece, x0, y0 = det["bubbles"][i][:3]
    height, width = image.shape[:2]
    piece = (np.asarray(piece) > 0)[:height - y0, :width - x0]
    bubble = np.zeros((height, width), bool)
    bubble[y0:y0 + piece.shape[0], x0:x0 + piece.shape[1]] = piece
    cover = np.zeros((height, width), np.uint8)
    for x, y, m in outline_mask(image, [box_], inks, again=True):
        cover[y:y + m.shape[0], x:x + m.shape[1]] |= m.astype(np.uint8)
    cover = cv2.dilate(cover, np.ones((9, 9), np.uint8)) > 0
    if not bubble.any() or (bubble & cover).sum() < 0.88 * bubble.sum():
        return False
    away = cv2.distanceTransform((~bubble).astype(np.uint8), cv2.DIST_L2, 5)
    ring = (away > 1) & (away < 4)
    dark = cv2.erode(image.max(axis=2), np.ones((7, 7), np.uint8)) < 90
    return (bool(ring.any() and dark[ring].mean() < 0.8) and not _own_line(image, det["bubbles"][i], box_, inks)
            and not _ring(image, det["bubbles"][i], inks[0] if inks else None) is not None)


def _ring(image, bub, ink):
    """The line drawn right round the text, within the shape, or None. Then it is a bubble, however tight.
    A scribbled one with a white edge outside its line was wiped as the edge of the
    letters, and AH! stood on a smudge (2026-12-24). One line as wide and as high as
    the shape: 0.76 of it there, at most 0.35 in 15 real edges."""
    m, x, y = np.asarray(bub[0], bool), int(bub[1]), int(bub[2])
    part = image[y:y + m.shape[0], x:x + m.shape[1], :3].astype(np.int16)
    m = m[:part.shape[0], :part.shape[1]]
    ys, xs = np.nonzero(m)
    if not len(ys) or ink is None:
        return None
    line = (np.abs(part - np.asarray(ink, np.int16)).max(axis=2) <= 40) & m
    line = line.astype(np.uint8)                 # dark artwork is no line: far thicker
    line &= 1 - cv2.dilate(cv2.morphologyEx(line, cv2.MORPH_OPEN, np.ones((17, 17), np.uint8)), np.ones((3, 3), np.uint8))
    _, lab, st, _ = cv2.connectedComponentsWithStats(line, connectivity=8)
    span = np.minimum(st[:, 2] / (np.ptp(xs) + 1), st[:, 3] / (np.ptp(ys) + 1))
    span[0] = 0
    return lab == span.argmax() if len(st) > 2 and span.max() >= 0.6 else None


def _no_artwork(image, ink, x0, y0, det):
    """The ink of a bubble's text without the dark artwork seen through the bubble.

    A dark band across it touched a letter, counted as its ink and was painted over.
    Solid, far thicker than a stroke, and running on to the bubble's edge: artwork.
    A black heart ends inside. What is darker than it, dots or a stroke, stays ink."""
    ink = np.asarray(ink) > 0
    if not det or not ink.any():
        return ink
    import mt_bubbles
    ys, xs = np.nonzero(ink)
    i = mt_bubbles.bubble_of((int(xs.min()) + x0, int(ys.min()) + y0, int(xs.max()) + x0 + 1, int(ys.max()) + y0 + 1), det)
    if i is None:
        return ink
    m, bx, by = np.asarray(det["bubbles"][i][0], np.uint8), int(det["bubbles"][i][1]), int(det["bubbles"][i][2])
    part = image[y0:y0 + ink.shape[0], x0:x0 + ink.shape[1], :3]
    ring = _ring(image, det["bubbles"][i], np.median(part[ink], axis=0))
    if ring is not None:
        # letters scribbled into the bubble's line: the line stays
        depth = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1][:ring.shape[0], :ring.shape[1]]
        ring = cv2.dilate((ring & (depth <= 0.14 * min(m.shape))).astype(np.uint8), np.ones((3, 3), np.uint8))
        page = np.zeros(image.shape[:2], bool)
        page[by:by + ring.shape[0], bx:bx + ring.shape[1]] = ring > 0
        ink = ink & ~page[y0:y0 + ink.shape[0], x0:x0 + ink.shape[1]]
        if not ink.any():
            return ink
    away = cv2.distanceTransform(np.pad(ink, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    top = away == cv2.dilate(away, np.ones((5, 5), np.uint8))
    # half a stroke's width; a band has many middle points, so at most what letters this big can have
    stroke = max(2.0, min(float(np.median(away[top & ink])), 0.06 * min(np.ptp(xs) + 1, np.ptp(ys) + 1)))
    k = 2 * int(round(2.2 * stroke)) + 1
    solid = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    if not solid.any():
        return ink
    room = np.zeros(ink.shape, np.uint8)
    inner = cv2.erode(np.pad(m, 1), np.ones((13, 13), np.uint8))[1:-1, 1:-1]
    ax, ay, bx2, by2 = max(x0, bx), max(y0, by), min(x0 + ink.shape[1], bx + m.shape[1]), min(y0 + ink.shape[0], by + m.shape[0])
    if ax < bx2 and ay < by2:
        room[ay - y0:by2 - y0, ax - x0:bx2 - x0] = inner[ay - by:by2 - by, ax - bx:bx2 - bx]
    n, lab, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    out = ink.copy()
    gray = part.max(axis=2).astype(np.int16)
    for j in range(1, n):
        here = lab == j
        if not (here & (room == 0)).any():
            continue
        # artwork is lighter than the letters or goes on beyond the bubble; a black heart near its edge is neither
        yy, xx = np.nonzero(here)
        a, c = max(0, int(yy.min()) + y0 - 14), max(0, int(xx.min()) + x0 - 14)
        view = image[a:int(yy.max()) + y0 + 15, c:int(xx.max()) + x0 + 15, :3].max(axis=2).astype(np.int16)
        spot = np.zeros(view.shape, np.uint8)
        spot[yy + y0 - a, xx + x0 - c] = 1
        shape = np.zeros(image.shape[:2], np.uint8)
        shape[by:by + m.shape[0], bx:bx + m.shape[1]] = m[:image.shape[0] - by, :image.shape[1] - bx]
        out_ = ((cv2.dilate(spot, np.ones((25, 25), np.uint8)) > 0)
                & (cv2.dilate(shape, np.ones((7, 7), np.uint8))[a:a + view.shape[0], c:c + view.shape[1]] == 0))
        if np.median(gray[here]) < np.quantile(gray[ink], 0.1) + 50 and (
                out_.sum() < 20 or (np.abs(view[out_] - np.median(gray[here])) < 40).mean() < 0.4):
            continue
        grown = cv2.dilate(here.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        out &= ~(grown & (gray > np.median(gray[here]) - 40))
    return out


def _white_edge(image, letters, most):
    """How far the white edge drawn round these letters reaches, in points: white all round them, and then it stops.
    0 on white paper, which never stops, and where there is none"""
    away = cv2.distanceTransform((~letters).astype(np.uint8), cv2.DIST_L2, 5)
    white = image.min(axis=2) > 225
    share = []
    for d in range(2, most + 5):                     # the first two points are the soft edge of the letter
        ring = (away > d - 0.5) & (away <= d + 0.5)
        share.append(float(white[ring].mean()) if ring.sum() > 30 else 0.0)
    top = max(share[:6], default=0)
    if top < 0.7:
        return 0
    for k, v in enumerate(share):
        if k and v < 0.72 * top:
            return k + 2 if k + 2 <= most else 0
    return 0


def cloud_reach(gray, letters, own, letter):
    """How far the soft light or shadow round these letters goes, in points; 0 without one. Round glowing letters the page
    gets steadily darker (or lighter) with every step away and then stays as it is. Paper, dots and drawing are the same
    near and far, a hard white edge ends at once (outline.py takes that one)."""
    most = int(min(70, max(24, 1.3 * letter)))
    away = cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 5)
    other = cv2.dilate((letters & ~own).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    soft = cv2.GaussianBlur(gray, (0, 0), 1.5)          # the dots of a tone count as their grey
    step = np.minimum(away, most + 1).astype(np.int32)
    line = []
    for d in range(4, most + 1):                        # the first points are the soft edge of the letter itself
        ring = (step == d) & ~other
        line.append(float(np.median(soft[ring])) if ring.sum() > 40 else np.nan)
    line = np.array(line)
    if np.isnan(line).any() or len(line) < 16:
        return 0
    line = np.convolve(np.pad(line, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    more = line - np.median(line[-6:])
    if abs(more[0]) < 14:
        return 0
    more = more * np.sign(more[0])
    end = int(np.argmax(more < 4))
    if more[end] >= 4 or end > len(line) - 6 or end < 4:
        return 0
    # a hard edge falls within three or four points, a cloud takes its time
    if int(np.argmax(more < 0.15 * more[0])) - int(np.argmax(more < 0.85 * more[0])) < 6:
        return 0
    # steadily down: hardly a step up, and not all of it in one jump
    down = -np.diff(more[:end + 1])
    if (down < -max(2.5, 0.05 * more[0])).any() or down.max(initial=0) > 0.5 * more[0] or np.ptp(more[end:]) > 0.35 * more[0] + 4:
        return 0
    return end + 4 + 2 if end + 6 <= max(20, 0.9 * letter) else 0      # farther than that it is the drawing that changes


def _cloud(image, out, letters, region):
    """The cloud round glowing letters goes with them: grey rests of it stood round the English (2026-12-29)"""
    from .tails import _letter
    height, width = out.shape
    x1, y1, x2, y2 = _box_of(region)
    at = np.s_[max(0, y1 - 90):min(height, y2 + 90), max(0, x1 - 90):min(width, x2 + 90)]
    own = np.zeros(out.shape, np.uint8)
    cv2.fillPoly(own, [np.int32(p) for p in region.lines], 1)
    own = (cv2.dilate(own[at], np.ones((9, 9), np.uint8)) > 0) & letters[at]
    if own.sum() < 60:
        return
    gray = cv2.cvtColor(np.ascontiguousarray(image[at][..., :3]), cv2.COLOR_RGB2GRAY).astype(np.float32)
    reach = cloud_reach(gray, letters[at], own, _letter(getattr(region, "text", ""), (x1, y1, x2, y2)))
    if reach:
        region._mt_cloud = reach
        out[at][cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 5) <= reach] = 255


def _over_person(out, letters, region, regions, image):
    """Speech over a person: exactly the points of the letters go, with the thin edge and the measured
    outline that touch them. All else the steps before had taken there is a face or clothes"""
    height, width = out.shape
    x1, y1, x2, y2 = _box_of(region)
    at = np.s_[max(0, y1 - 60):min(height, y2 + 60), max(0, x1 - 60):min(width, x2 + 60)]
    own = np.zeros(out.shape, np.uint8)
    cv2.fillPoly(own, [np.int32(p) for p in region.lines], 1)
    own = cv2.dilate(own[at], np.ones((7, 7), np.uint8)) > 0
    from .tails import _letter
    # the edge as it is measured there was too narrow on grey hair, and white blots stayed (2026-12-28, b 027)
    edge = _white_edge(image[at][..., :3], letters[at] & own, int(0.35 * _letter(getattr(region, "text", ""), (x1, y1, x2, y2))))
    reach = 2 * max(1 + int(np.ceil(2 + getattr(region, "_mt_halo", 0))), edge + 1) + 1
    exact = cv2.dilate((letters[at] & own).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))) > 0
    for r in regions:                                # what another text erases here stays erased
        if r is not region:
            for p in r.lines:
                a, b = np.min(p, axis=0).astype(int), np.max(p, axis=0).astype(int)
                exact[max(0, a[1] - 8 - at[0].start):max(0, b[1] + 8 - at[0].start), max(0, a[0] - 8 - at[1].start):max(0, b[0] + 8 - at[1].start)] = True
    out[at][~exact] = 0


def _on_banner(image, region, letters):
    """Light letters on a solid dark ground: a chapter banner, a message box. The
    dark there is no outline round the letters, and erasing it as one took the
    banner with it (2026-12-23). Between the letters nearly all is that dark
    (0.88 and up on 20 of them; 0.34 where the letters had a real dark outline)."""
    try:
        fg, bg = (np.asarray(c, int) for c in region.get_font_colors())
    except Exception:
        mt_trouble.note()
        return False
    if fg.min() < 150 or bg.max() >= 110:
        return False
    like = seen = 0
    for p in region.lines:
        p = np.asarray(p)
        x1, y1 = np.maximum(0, p.min(axis=0)).astype(int)
        x2, y2 = p.max(axis=0).astype(int)
        gap = ~letters[y1:y2, x1:x2]
        near = np.abs(image[y1:y2, x1:x2, :3].astype(int) - bg).max(axis=2) < 60
        like, seen = like + int((near & gap).sum()), seen + int(gap.sum())
    return seen > 0 and like >= 0.8 * seen


def _only_letters(image, out, letters, region, regions):
    """On a banner exactly the letters go, and they get its own colour (even_ground).
    The usual edge round them reaches past a banner barely higher than its letters."""
    height, width = out.shape
    bg = np.asarray(region.get_font_colors()[1], np.int16)
    x1, y1, x2, y2 = _box_of(region)
    at = np.s_[max(0, y1 - 30):min(height, y2 + 30), max(0, x1 - 30):min(width, x2 + 30)]
    other = np.abs(image[at][..., :3].astype(np.int16) - bg).max(axis=2) > 24
    count, labels, stats, _ = cv2.connectedComponentsWithStats(other.astype(np.uint8), connectivity=8)
    marked = np.bincount(labels[letters[at] & other], minlength=count) / np.maximum(1, stats[:, cv2.CC_STAT_AREA])
    ours = marked >= 0.3
    ours[0] = False
    exact = cv2.dilate(ours[labels].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if exact.sum() < 0.3 * int((letters[at] & other).sum()):
        return                                   # letters run into the page: leave it to the painter
    free = np.ones(exact.shape, bool)            # what other texts erase here stays erased
    for r in regions:
        if r is not region:
            for p in r.lines:
                a, b = np.min(p, axis=0).astype(int), np.max(p, axis=0).astype(int)
                free[max(0, a[1] - 8 - at[0].start):max(0, b[1] + 8 - at[0].start),
                     max(0, a[0] - 8 - at[1].start):max(0, b[0] + 8 - at[1].start)] = False
    out[at][free] = 0
    out[at][exact] = 255
    full = np.zeros(out.shape, bool)
    full[at] = exact
    region._mt_banner = (full, tuple(int(v) for v in bg))


def _outline_pieces(image, box_, inks, det):
    """The finder cut the white edge of one text into several "bubbles": the text
    counted as speech over two bubbles, and its edge stayed as white blobs with the
    English half on them. All of every piece is outline (1.00 on the 2 of 2700 texts
    in three books that lie on pieces, 2026-12-24)."""
    import mt_bubbles
    from .outline import outline_mask
    pieces = [b for b in det["bubbles"] if mt_bubbles._cover(box_, b) > 0.03]
    if not pieces:
        return False
    height, width = image.shape[:2]
    cover = np.zeros((height, width), np.uint8)
    for x, y, m in outline_mask(image, [box_], inks):
        cover[y:y + m.shape[0], x:x + m.shape[1]] |= m.astype(np.uint8)
    cover = cv2.dilate(cover, np.ones((9, 9), np.uint8)) > 0
    for b in pieces:
        x0, y0 = int(b[1]), int(b[2])
        piece = (np.asarray(b[0]) > 0)[:height - y0, :width - x0]
        if (piece & cover[y0:y0 + piece.shape[0], x0:x0 + piece.shape[1]]).sum() < 0.88 * piece.sum():
            return False
    return True


def _grey_paper(image, bub):
    """(colour, white edge) of a bubble in one even grey where the only white hugs the
    ink: the letters' own edge. None for white paper, artwork, a black bubble.
    That edge stayed, and the AI painter smeared it over the bubble (2026-12-24)."""
    m, x, y = np.asarray(bub[0], bool), int(bub[1]), int(bub[2])
    part = image[y:y + m.shape[0], x:x + m.shape[1], :3].astype(np.int16)
    m = m[:part.shape[0], :part.shape[1]]
    if m.sum() < 400:
        return None
    low, high = part.min(axis=2), part.max(axis=2)
    ink = (high < 110) & m
    white = (low >= 246) & m
    rest = m & ~ink & ~white & (cv2.dilate((ink | white).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    if rest.sum() < max(150, 0.12 * m.sum()):
        return None
    light = low[rest]
    top = int(np.argmax(np.convolve(np.bincount(np.clip(light, 0, 255), minlength=256), np.ones(9), "same")))
    colour = np.median(part[rest][np.abs(light - top) <= 6], axis=0).astype(np.int16)
    if colour.min() < 150 or colour.max() > 240:
        return None
    if (np.abs(part[rest] - colour).max(axis=1) <= 10).mean() < 0.93:
        return None                              # shaded or drawn on: the painter knows better
    close = cv2.dilate(ink.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    if white.sum() < 60 or (white & close).sum() < 0.9 * white.sum():
        return None
    return colour, white


def _see_through(image, box_, region, det):
    """A bubble without paper: only a line, the artwork goes on inside. Its letters
    have a light outline of their own, as on artwork (2 of 859 texts in two books)."""
    import mt_bubbles
    from .outline import outline_mask
    i = mt_bubbles.bubble_of(box_, det)
    if i is None:
        return False
    m, x, y = np.asarray(det["bubbles"][i][0], bool), *map(int, det["bubbles"][i][1:3])
    part = image[y:y + m.shape[0], x:x + m.shape[1], :3].astype(np.int16)
    if _paper(part, m[:part.shape[0], :part.shape[1]]) is not None:
        return False
    try:
        inks = [c for c in region.get_font_colors() if c is not None]
    except Exception:
        mt_trouble.note()
        return False
    return bool(outline_mask(image, [box_], inks))


def _own_line(image, bub, box, inks):
    """Is this white patch a small bubble, with a line of its own?

    A small bubble is so full of its letters that all of it lies near them, like
    an outline of letters, and its drawn line lies inside the found shape. Of 27
    texts erased as "just an outline" in one book 25 or more were such bubbles:
    the whole bubble was wiped, blurred artwork painted in its place (2026-12-22).

    A bubble has a dark line right round its paper, or a line with light artwork
    behind it, or a smooth shape. The outline of letters follows the letters, and
    artwork begins where it ends."""
    m, x0, y0 = np.asarray(bub[0], bool), int(bub[1]), int(bub[2])
    height, width = image.shape[:2]
    X, Y = max(0, x0 - 8), max(0, y0 - 8)
    part = image[Y:y0 + m.shape[0] + 8, X:x0 + m.shape[1] + 8, :3].astype(np.int16)
    shape = np.zeros(part.shape[:2], np.uint8)
    m = m[:shape.shape[0] - (y0 - Y), :shape.shape[1] - (x0 - X)]
    shape[y0 - Y:y0 - Y + m.shape[0], x0 - X:x0 - X + m.shape[1]] = m
    near = cv2.dilate(shape, np.ones((9, 9), np.uint8)) > 0
    l, t, r, b = box[0] - X - 3, box[1] - Y - 3, box[2] - X + 3, box[3] - Y + 3
    best = None
    for ink in inks:
        # strokes wholly within the text's box: a piece of the bubble's line is none
        some = (np.abs(part - np.asarray(ink, np.int16)).max(axis=2) <= 90).astype(np.uint8)
        _, lab, st, _ = cv2.connectedComponentsWithStats(some, connectivity=8)
        good = ((st[:, 0] >= l) & (st[:, 1] >= t) & (st[:, 0] + st[:, 2] <= r) & (st[:, 1] + st[:, 3] <= b)
                & (st[:, 4] >= 4) & ~((st[:, 2] >= 0.8 * m.shape[1]) & (st[:, 3] >= 0.8 * m.shape[0])))
        good[0] = False
        strokes = good[lab].astype(np.uint8)
        collar = ((cv2.dilate(strokes, np.ones((7, 7), np.uint8)) > 0)
                  & (cv2.dilate(strokes, np.ones((3, 3), np.uint8)) == 0) & near)
        if collar.sum() < 12:
            continue
        colour = np.median(part[collar], axis=0).astype(np.int16)
        if np.abs(colour - np.asarray(ink, np.int16)).max() < 55:
            continue
        away = np.abs(part - colour).max(axis=2)
        even = float((away[collar] <= 40).mean())
        if best is None or even > best[0] + 0.05:
            best = even, away, collar
    if best is None:
        return False
    _, away, collar = best
    same = (away <= 40) & near
    n, lab = cv2.connectedComponents(same.astype(np.uint8), connectivity=4)
    count = np.bincount(lab[collar & same], minlength=n)
    count[0] = 0
    paper = _filled(np.isin(lab, np.flatnonzero(count >= max(8, 0.12 * count.sum()))))
    edge = paper & ~(cv2.erode(np.pad(paper, 1).astype(np.uint8), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0)
    ys, xs = np.nonzero(edge)
    inner = (ys + Y > 2) & (xs + X > 2) & (ys + Y < height - 3) & (xs + X < width - 3)   # the page's end is no edge
    ys, xs = ys[inner], xs[inner]
    if len(ys) < 20:
        return False
    line = cv2.dilate(np.where(paper, 0, away).astype(np.float32), np.ones((9, 9), np.uint8))[ys, xs] > 120
    grown = paper.astype(np.uint8)
    behind = ((cv2.dilate(grown, np.ones((19, 19), np.uint8)) > 0)
              & (cv2.dilate(grown, np.ones((11, 11), np.uint8)) == 0))
    dark = float((away[behind] > 90).mean()) if behind.any() else 0.0
    shapes, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    big = max(shapes, key=cv2.contourArea)
    smooth = cv2.contourArea(big) / max(1.0, cv2.contourArea(cv2.convexHull(big)))
    # with artwork as dark as a line all round, a "line" says nothing (white shapes left on page 14 of a third book)
    return bool((line.mean() >= 0.9 and dark < 0.9) or dark < 0.12 or smooth >= 0.92)


def _filled(area):
    """`area` with its holes."""
    n, lab = cv2.connectedComponents(np.pad(~area, 1, constant_values=True).astype(np.uint8), connectivity=8)
    return (lab != lab[0, 0])[1:-1, 1:-1]


def is_mark(text, lines, width, height):
    """The artist's "no AI training / no reposting" note at the page edge."""
    import mt_typeset
    plain = "".join((text or "").split()).lower()
    if not any(p in plain for p in mt_typeset._WM_PHRASES):
        return False
    pts = np.concatenate([np.asarray(p).reshape(-1, 2) for p in lines])
    x, y = pts.min(axis=0)
    r, b = pts.max(axis=0)
    return min(x, y, width - r, height - b) < 0.06 * min(width, height)


def _cover_outline(image, mask, points, ink=None, mark=False):
    """Extend the mask over the outline around a mark's letters (page 11 of a
    book: black letters in thick white on black hair left white blobs)."""
    height, width = mask.shape
    x, y, w, h = cv2.boundingRect(np.asarray(points, dtype=np.int32))
    g = max(6, int(0.5 * min(w, h)))
    X, Y, X2, Y2 = max(0, x - g), max(0, y - g), min(width, x + w + g), min(height, y + h + g)
    part, hole = image[Y:Y2, X:X2, :3].astype(np.int16), mask[Y:Y2, X:X2]
    line = np.zeros(hole.shape, np.uint8)
    line[y - Y:y - Y + h, x - X:x - X + w] = 1
    ring = (cv2.dilate(hole, np.ones((5, 5), np.uint8)) > 0) & (hole == 0) & (line > 0)
    if ink is not None:
        # right beside the letters: the mask may already reach past the outline
        letters = ((np.abs(part - np.asarray(ink, np.int16)).max(axis=2) <= 60) & (line > 0)).astype(np.uint8)
        close = (cv2.dilate(letters, np.ones((7, 7), np.uint8)) > 0) & (
            cv2.dilate(letters, np.ones((3, 3), np.uint8)) == 0)
        if close.sum() >= 60:
            colour = np.median(part[close], axis=0)
            if (np.abs(part[close] - colour).max(axis=1) <= 40).mean() >= 0.7:
                ring = close
    if ring.sum() < 20:
        return False
    colour = np.median(part[ring], axis=0)
    same = np.abs(part - colour).max(axis=2) <= 40
    outside = line == 0
    if not outside.any() or same[outside].mean() > 0.9:
        return False                             # plain paper around it: no outline
    # an outline ends near the letters; paper goes on to the edge of the piece
    frame = np.concatenate([same[0], same[-1], same[:, 0], same[:, -1]])
    if not mark and frame.mean() > 0.55:       # a mark is often half on paper
        return False
    count, labels = cv2.connectedComponents(same.astype(np.uint8), connectivity=4)
    touching = np.unique(labels[same & (line > 0)])
    halo = np.isin(labels, touching[touching > 0])
    # letter parts the first mask missed are shut in by the outline
    count, labels = cv2.connectedComponents((~halo).astype(np.uint8), connectivity=4)
    rim = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    beyond = np.isin(labels, rim) & (labels > 0)
    halo |= ~beyond & (labels > 0)
    grown = cv2.dilate(halo.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    # Strokes that go on outside are artwork (a drawn ド beside the text was
    # smeared): only their edge, blended with the outline, may be redrawn.
    grown[cv2.erode(beyond.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    cv2.bitwise_or(hole, grown, dst=hole)
    return X, Y, grown > 0


def _replace_residue(image, mask, interior, uniform, colour, max_dimension):
    """Replace whole nonuniform components only when every pixel qualifies."""
    nonuniform = cv2.bitwise_not(uniform)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(nonuniform)

    for label in range(1, count):
        x, y, w, h, _ = map(int, stats[label])
        if w > max_dimension or h > max_dimension:
            continue

        crop = _slices((x, y, w, h))
        pixels = labels[crop] == label
        if not interior[crop][pixels].all():
            continue
        if np.any(mask[crop][pixels] < 127):
            continue

        target = image[crop]
        target[pixels] = colour


def _clean_line(image, mask, points, kernel):
    height, width = image.shape[:2]
    points = np.asarray(points, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(points)
    if x < 3 or y < 3 or x + w + 3 > width or y + h + 3 > height:
        return

    crop = _slices((x - 3, y - 3, w + 6, h + 6))
    image_crop = image[crop]
    mask_crop = mask[crop]

    polygon = np.zeros((h + 6, w + 6), dtype=np.uint8)
    local = points - np.array((x - 3, y - 3), dtype=np.int32)
    cv2.fillConvexPoly(polygon, local, 1)
    ring = cv2.dilate(polygon, kernel) > polygon
    interior = polygon != 0

    colour = np.median(image_crop[ring], axis=0)
    if np.any(colour < 245):
        return

    uniform = cv2.inRange(image_crop, colour - 8, colour + 8)
    if np.mean(uniform[ring] != 0) < 0.98:
        return

    uniform_inside = uniform[interior] != 0
    if uniform_inside.all() or uniform_inside.mean() < 0.85:
        return

    _replace_residue(
        image_crop, mask_crop, interior, uniform, colour, min(w, h)
    )


def plain_paper(image, mask, regions, original) -> int:
    """Give what was erased in a bubble of one even colour exactly that colour.

    The AI painter left grey specks in the middle of plain white bubbles: 49 of
    140 in one book, 10 of 55 in another (2026-12-22)."""
    import mt_bubbles
    det = mt_bubbles.detect(original)
    done = 0
    if not det:
        return done
    height, width = mask.shape
    # letters' white edge found as a bubble is no paper: it was erased, and painted back white here
    inside = ({mt_bubbles.bubble_of(_box_of(r), det) for r in regions}
              - {mt_bubbles.bubble_of(_box_of(r), det) for r in regions if getattr(r, "_mt_on_art", False)} - {None})
    for i in sorted(inside):
        m, x0, y0 = np.asarray(det["bubbles"][i][0], bool), *map(int, det["bubbles"][i][1:3])
        m = m[:height - y0, :width - x0]
        at = np.s_[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        hole = mask[at] > 0
        grey = next((r._mt_grey for r in regions if getattr(r, "_mt_grey", None) is not None
                     and mt_bubbles.bubble_of(_box_of(r), det) == i), None)
        if grey is not None:                     # one even grey, its letters' white edge erased with them
            image[at][m & hole] = grey.astype(image.dtype)
            done += 1
            continue
        found = _paper(original[at][..., :3].astype(np.int16), m) if (hole & m).any() else None
        if found is None:
            continue
        paper, colour, away = found
        # the outline is exact, so all of it is paper but the letters' soft edge; a
        # small bubble has few such pixels, and was left to the painter's smudges
        core = cv2.erode(np.pad(paper, 1).astype(np.uint8), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0
        small = paper.sum() < 2500
        near = np.ones((3, 3) if small else (7, 7), np.uint8)
        known = core & (cv2.dilate((away > 40).astype(np.uint8), near) == 0)
        if known.sum() < (20 if small else 40) or (away[known] <= (16 if small else 10)).mean() < (0.85 if small else 0.93):
            continue                             # toned or drawn on: the painter knows better
        # `paper` stops at letters that hang on the drawn line, and the painter
        # smudged those. Within an exact outline all that was erased is paper.
        exact = det.get("exact")
        image[at][(m if exact and exact[i] else paper) & hole] = colour.astype(image.dtype)
        done += 1
    return done


def even_ground(image, mask, original, regions=()) -> int:
    """Outside bubbles too: a spot erased on ground of one colour gets that colour.

    On a black chapter banner the painter drew the page from beyond it into the
    gaps, and the banner turned grey (2026-12-23). Judged spot by spot on the
    drawn page: all round the spot there must be the one colour. Where a spot reaches
    a drawing somewhere, its other parts are judged by themselves (_invented)."""
    for region in regions:
        spot, colour = getattr(region, "_mt_banner", None) or (None, None)
        if spot is not None:
            image[spot & (mask > 0)] = colour
    height, width = mask.shape
    n, label, box, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    any_hole = cv2.dilate((mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    done = 0
    for i in range(1, n):
        x, y, w, h = (int(v) for v in box[i][:4])
        at = np.s_[max(0, y - 6):min(height, y + h + 6), max(0, x - 6):min(width, x + w + 6)]
        spot = label[at] == i
        ring = (cv2.dilate(spot.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & ~any_hole[at]
        if ring.sum() < 20:
            continue
        around = original[at][..., :3][ring].astype(np.int16)
        colour = np.median(around, axis=0)
        if (np.abs(around - colour).max(axis=1) <= 16).mean() < 0.97:
            done += _invented(image, original, label == i, any_hole, at)
            continue
        image[at][spot] = colour.astype(image.dtype)
        done += 1
    return done


def _places(regions, shape) -> np.ndarray:
    """Where the texts stand, with a little air."""
    out = np.zeros(shape, bool)
    for region in regions:
        for points in (*region.lines, *getattr(region, "_mt_ruby", ())):
            (x1, y1), (x2, y2) = np.min(points, axis=0), np.max(points, axis=0)
            air = max(6, int(0.15 * min(x2 - x1, y2 - y1)))
            out[max(0, int(y1) - air):max(0, int(y2) + air), max(0, int(x1) - air):max(0, int(x2) + air)] = True
    return out


def frame_lines(image, regions) -> np.ndarray:
    """Long thin straight lines of the drawing, outside the places of the texts: the frame of
    a panel. They are never letters. A sound drawn against one took the line with it, and
    half the panel stood without its upper edge (page 019, 2026-12-24)."""
    grey = image[..., :3].max(axis=2) if image.ndim == 3 else image
    height, width = grey.shape
    dark = (grey < 100).astype(np.uint8)
    thin = dark & (cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8)) == 0)
    found = cv2.HoughLinesP(thin * 255, 1, np.pi / 360, 100, minLineLength=max(100, int(0.12 * width)), maxLineGap=2)
    drawn = np.zeros((height, width), np.uint8)
    for x1, y1, x2, y2 in (found.reshape(-1, 4) if found is not None else ()):
        cv2.line(drawn, (int(x1), int(y1)), (int(x2), int(y2)), 1, 7)
    drawn &= thin
    drawn[_places(regions, grey.shape)] = 0
    # with its soft edge and the paper along it: a narrow strip left to the painter beside a
    # line it could not see whole came back as a grey shadow. Not where other ink is near.
    drawn = cv2.dilate(drawn, np.ones((3, 3), np.uint8))
    ink = cv2.dilate(((grey < 160) & (drawn == 0)).astype(np.uint8), np.ones((7, 7), np.uint8))
    return (drawn > 0) | ((cv2.dilate(drawn, np.ones((23, 23), np.uint8)) > 0) & (ink == 0) & ~_places(regions, grey.shape))


def _invented(image, original, hole, any_hole, at) -> int:
    """Marks the painter made up on plain paper go: a squiggle stood where the reading
    signs of a sentence had been, white all round it, and the English moved aside for it
    (page 026, 2026-12-24). Only a mark by itself: nothing drawn near it, and not the end
    of a line that goes on outside what was erased."""
    top, left = at[0].start, at[1].start
    part, spot = image[at][..., :3].astype(np.int16), hole[at]
    known, was = ~any_hole[at], original[at][..., :3].astype(np.int16)
    light = known & (was.min(axis=2) > 200)
    if light.sum() < 60:
        return 0
    colour = np.median(was[light], axis=0)
    odd = (np.abs(part - colour).max(axis=2) > 24) & spot
    n, label, box, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(odd.astype(np.uint8), np.ones((5, 5), np.uint8)), connectivity=8)
    height, width = image.shape[:2]
    done = 0
    for i in range(1, n):
        x, y, w, h = (int(v) for v in box[i][:4])
        if max(w, h) > 160:
            continue
        for reach in (16, 32, 48, 80):
            near = np.s_[max(0, top + y - reach):min(height, top + y + h + reach),
                         max(0, left + x - reach):min(width, left + x + w + reach)]
            seen = original[near][..., :3][~any_hole[near]].astype(np.int16)
            if len(seen) >= max(80, 0.25 * w * h):
                break
        if len(seen) < 80 or (np.abs(seen - colour).max(axis=1) <= 16).mean() < 0.985:
            continue
        image[at][(label == i) & spot] = colour.astype(image.dtype)
        done += 1
    return done


def clean_residue(image, mask, regions) -> None:
    """Remove masked residue from translated white balloons in place."""
    kernel = np.ones((7, 7), dtype=np.uint8)

    # Keep the original order so overlapping lines see earlier replacements.
    for region in regions:
        translation = getattr(region, "translation", None)
        if not translation or not translation.strip():
            continue
        for points in region.lines:
            _clean_line(image, mask, points, kernel)
