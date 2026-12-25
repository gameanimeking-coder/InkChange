"""Hand-drawn sound effects for the Manual window.

Finding a sound does not erase it. The caller saves a cleaned patch and
applies that patch only when the user supplies a translation.
"""

from __future__ import annotations

import re

import cv2
import numpy as np

import mt_bubbles
import mt_moans

from .types import TextLine


_JAPANESE = re.compile(r"[ぁ-ゖァ-ヺ一-龯々]")
_KATAKANA = re.compile(r"[ァ-ヺ]+")
_REPEATED = re.compile(r"^(.{2,4})\1+$")
_NOISE = re.compile(r"^[しシソノリレフヘイロニコエワクくへー一]+$")

# These often start a sound even when the reader misses its second half.
_START = frozenset("パバガドビブゴズグダボポベバギゲザジピプペデドタカバぱびぐぬ")
_END = frozenset("ンッャュョァィゥェォんっゃゅょ")
_MIN_CONF = 0.60


def _clip(box, width=None, height=None):
    """Half-open page coordinates. An empty intersection is not a box."""
    try:
        x1, y1, x2, y2 = (int(v) for v in box)
    except (TypeError, ValueError, OverflowError):
        return None

    x1, y1 = max(0, x1), max(0, y1)
    if width is not None:
        x2 = min(width, x2)
    if height is not None:
        y2 = min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _box(unit, width=None, height=None):
    try:
        return _clip(unit.xyxy, width, height)
    except (AttributeError, TypeError, ValueError, IndexError, OverflowError):
        return None


def _grow(box, margin, width, height):
    x1, y1, x2, y2 = box
    return (max(0, x1 - margin), max(0, y1 - margin),
            min(width, x2 + margin), min(height, y2 + margin))


def _intersection(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x1 >= x2 or y1 >= y2:
        return None
    return x1, y1, x2, y2


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _overlaps(a, b, fraction=0.20):
    # Intersection over the smaller box catches a line inside a large unit.
    w = min(a[2], b[2]) - max(a[0], b[0])
    if w <= 0:
        return False
    h = min(a[3], b[3]) - max(a[1], b[1])
    return h > 0 and w * h > fraction * min(_area(a), _area(b))


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]),
            max(a[2], b[2]), max(a[3], b[3]))


def _at(box, x0=0, y0=0):
    x1, y1, x2, y2 = box
    return np.s_[y1 - y0:y2 - y0, x1 - x0:x2 - x0]


def _size(d):
    try:
        return max(8, int(d.get("size", 8)))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return 8


def _colour(unit, name, default):
    try:
        values = getattr(unit, name + "_colors", None)
        if values is None:
            values = [getattr(unit, name + "_" + c) for c in "rgb"]
        r, g, b = values
        return tuple(max(0, min(255, int(v))) for v in (r, g, b))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return default


def _rectangle(box):
    x1, y1, x2, y2 = box
    return np.array(((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
                    dtype=np.int64)


def _entry(unit, box, text, ink=None, width=None, height=None):
    if box is None or not text or not _JAPANESE.search(text):
        return None

    members = getattr(unit, "members", None)
    if members is None:
        members = (unit,)

    lines, sizes = [], []
    try:
        members = list(members)
    except TypeError:
        members = []
    if not members:
        members = [unit]

    for m in members:
        try:
            p = np.asarray(m.pts, dtype=np.float64).reshape(4, 2)
            if not np.isfinite(p).all():
                continue
            p = np.rint(p).astype(np.int64)
            np.clip(p[:, 0], 0, width, out=p[:, 0])
            np.clip(p[:, 1], 0, height, out=p[:, 1])
            if np.ptp(p[:, 0]) > 0 and np.ptp(p[:, 1]) > 0:
                lines.append(p)
        except (AttributeError, TypeError, ValueError, OverflowError):
            pass
        try:
            size = float(m.font_size)
            if np.isfinite(size) and size > 0:
                sizes.append(size)
        except (AttributeError, TypeError, ValueError, IndexError, OverflowError):
            pass

    if not lines:
        lines = [_rectangle(box)]
    if not sizes:
        sizes = [min(box[2] - box[0], box[3] - box[1])]

    if ink is not None:
        try:
            pixels, x0, y0 = ink
            pixels = np.asarray(pixels, dtype=bool)
            if pixels.ndim != 2 or not pixels.size:
                return None
            ink = pixels, int(x0), int(y0)
        except (TypeError, ValueError, OverflowError):
            return None

    return dict(box=box, text=text, ink=ink, lines=lines,
                size=max(8, int(min(sizes))),
                fg=_colour(unit, "fg", (0, 0, 0)),
                bg=_colour(unit, "bg", (255, 255, 255)))


def note(drawn, unit, ink=None):
    """Record a unit left as drawn, retaining its original Japanese reading."""
    if drawn is None or unit is None:
        return
    text = getattr(unit, "text", None)
    if not isinstance(text, str) or not _JAPANESE.search(text):
        return

    # note has no page argument. Clip the far edges when a page is available.
    d = _entry(unit, _box(unit), text.strip(), ink)
    if d is not None:
        drawn.append(d)


def _normalise(drawn, width, height):
    """Clip entries made by note once we know the page dimensions."""
    valid = []
    if drawn is None:
        return valid
    for d in drawn:
        if not isinstance(d, dict):
            continue
        box = _clip(d.get("box"), width, height)
        if box is None:
            continue
        d["box"] = box
        valid.append(d)
    return valid


def _huge(text, box, size):
    """A string of neighbouring impacts is not one editable sound."""
    n = len(text)
    if n > 9:
        return True
    w, h = box[2] - box[0], box[3] - box[1]
    long_side, short_side = max(w, h), min(w, h)
    scale = max(8, min(size, short_side))

    repeated = _REPEATED.fullmatch(text)
    if repeated:
        part = repeated.group(1)
        copies = n // len(part)
        if copies >= 3:
            return True
        if part in ("パン", "ぱん", "バン", "ドン", "ガチャ", "ビュルル"):
            return True
        if long_side > 3.6 * scale:
            return True

    # Allow stretched lettering, but not a strip across several sounds.
    if long_side > max(5.0, 1.75 * n + 1.0) * scale:
        return True
    if n >= 6 and long_side > 5.5 * scale:
        return True
    if n >= 6 and w * h > 15 * size * size:
        return True
    return False


def _reading(unit, width, height):
    """Check the reader, not the faint detector's confidence."""
    box = _box(unit, width, height)
    if box is None:
        return None
    try:
        prob = float(getattr(unit, "prob", 1.0))
        original = getattr(unit, "text", "")
        if not isinstance(original, str):
            return None
        text = mt_moans.bare(original)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.isfinite(prob) or prob < _MIN_CONF or not text:
        return None
    if not _JAPANESE.search(text) or len(text) > 9:
        return None

    # A crease is commonly read as one little kana, even at high confidence.
    if _NOISE.fullmatch(text):
        return None
    if not mt_moans.is_sound(text):
        # Some hiragana endings are useful only if joined to a start.
        if text not in ("ん", "っ", "ょ", "ゅ", "ゃ"):
            return None

    d = _entry(unit, box, text, width=width, height=height)
    if d is None or _huge(text, box, d["size"]):
        return None
    return d, prob


def _standalone(d, prob):
    text = d["text"]
    if len(text) == 1:
        if text in _END:
            return False
        if text not in _START and text not in ("ぬ", "の"):
            return False
        return prob >= 0.64
    if text in ("ルル", "ルルル", "ンン", "ッッ"):
        return False
    return mt_moans.is_sound(text)


def _continuation(left, right):
    """Only join plausible fragments, never two completed impacts."""
    a, b = left["text"], right["text"]
    if len(a) + len(b) > 6 or a == b:
        return False
    if a[-1] in "ンんッっ" or a[0] in _END:
        return False
    if not mt_moans.is_sound(a + b):
        return False

    if len(a) == 1:
        if a not in _START:
            return False
        if len(b) == 1:
            return b not in _START or b in _END
        # ガ + チャ, ビ + ュルル, ド + キッ.
        return (b[0] in _END or b[-1] in _END or
                b in ("チャ", "チャン", "シュ", "ルル", "ルルル"))
    if len(b) == 1:
        return b in _END or (b == "ル" and a.endswith(("ュ", "ル")))
    # A repeated tail belongs with its leading syllable, not the next sound.
    return (a.endswith(("ュ", "ユ", "ゅ", "ル")) and
            re.fullmatch(r"ル{1,3}ッ?", b) is not None)


def _join_score(a, b, vertical):
    """Cost of placing b immediately below or to the right of a."""
    if not _continuation(a, b):
        return None

    x1, y1, x2, y2 = a["box"]
    u1, v1, u2, v2 = b["box"]
    if not vertical:
        x1, y1, x2, y2 = y1, x1, y2, x2
        u1, v1, u2, v2 = v1, u1, v2, u2

    if v1 + v2 <= y1 + y2:
        return None
    gap = v1 - y2
    cross = min(x2, u2) - max(x1, u1)
    narrow = min(x2 - x1, u2 - u1)
    wide = max(x2 - x1, u2 - u1)
    scale = max(8, min(max(a["size"], b["size"]), wide))
    if narrow < 0.26 * wide:
        return None
    if cross < 0.35 * narrow:
        return None
    if not -0.30 * scale <= gap <= (0.55 if vertical else 0.40) * scale:
        return None

    offset = abs((x1 + x2) - (u1 + u2)) / (2 * wide)
    if offset > 0.55:
        return None
    return abs(gap) / scale + offset + (0 if vertical else 0.04)


def _join(found):
    # Match disjoint pairs by best fit. A merged box cannot recruit a third.
    edges = []
    for i, (a, _) in enumerate(found):
        for j, (b, _) in enumerate(found):
            if i == j:
                continue
            for vertical in (True, False):
                score = _join_score(a, b, vertical)
                if score is not None:
                    edges.append((score, i, j))

    used, result = set(), []
    for _, i, j in sorted(edges):
        if i in used or j in used:
            continue
        a, b = found[i][0], found[j][0]
        merged = dict(a)
        merged.update(box=_union(a["box"], b["box"]),
                      text=a["text"] + b["text"],
                      lines=a["lines"] + b["lines"],
                      size=min(a["size"], b["size"]))
        result.append(merged)
        used.update((i, j))

    for i, (d, prob) in enumerate(found):
        if i not in used and _standalone(d, prob):
            result.append(d)
    result.sort(key=lambda d: (d["box"][1], d["box"][0]))
    return result


def _look_below(image, sounds, taken, reader):
    """A lone パ is nearly always the top of パン: the finder takes the ン for
    hatching, and it would stay behind the English. Read a taller piece once
    more and keep it only if the reader then sees the second letter."""
    height, width = image.shape[:2]
    asked = []
    for d in sounds:
        if len(d["text"]) != 1 or d["ink"] is not None:
            continue
        x1, y1, x2, y2 = d["box"]
        gx, down = int(0.2 * (x2 - x1)), int(0.9 * (y2 - y1))
        box = _clip((x1 - gx, y1, x2 + gx, y2 + down), width, height)
        if box is None or any(_overlaps(box, o) for o in taken if o != d["box"]):
            continue
        asked.append((d, TextLine(_rectangle(box))))
    if not asked:
        return
    for unit in reader.read(image, [line for _d, line in asked], _MIN_CONF) or ():
        if len(getattr(unit, "members", None) or (unit,)) != 1:
            continue                             # two sounds taken for one
        got = _reading(unit, width, height)
        if got is None:
            continue
        for d, line in asked:
            if (_box(line, width, height) == got[0]["box"] and len(got[0]["text"]) in (2, 3)
                    and got[0]["text"][0] == d["text"]):
                d.update(box=got[0]["box"], text=got[0]["text"], lines=got[0]["lines"])


def find(image, faint_lines, units, reader, drawn, log=lambda s: None):
    """Add sounds from progressively more sensitive detector passes."""
    if (drawn is None or faint_lines is None or reader is None or
            not isinstance(image, np.ndarray) or image.ndim < 2 or not image.size):
        return

    height, width = image.shape[:2]
    taken = [d["box"] for d in _normalise(drawn, width, height)]
    if units is not None:
        for unit in units:
            box = _box(unit, width, height)
            if box is not None:
                taken.append(box)

    det = mt_bubbles.detect(image)
    found = []

    def available(box):
        if box is None:
            return False
        if any(_overlaps(box, old) for old in taken):
            return False
        if det and mt_bubbles.bubble_of(box, det) is not None:
            return False
        return True

    for lines in faint_lines:
        if lines is None:
            continue
        todo = []
        for line in lines:
            box = _box(line, width, height)
            if available(box):
                todo.append(line)
        if not todo:
            continue

        readings = reader.read(image, todo, _MIN_CONF)
        if readings is None:
            continue
        candidates = []
        for unit in readings:
            candidate = _reading(unit, width, height)
            if candidate is not None and available(candidate[0]["box"]):
                candidates.append(candidate)

        # Within a pass prefer a whole reading over a duplicate fragment.
        candidates.sort(key=lambda item: (
            len(item[0]["text"]) > 1, item[1], -_area(item[0]["box"])),
            reverse=True)
        accepted = []
        for d, prob in candidates:
            box = d["box"]
            if any(_overlaps(box, other["box"], 0.35)
                   for other, _ in accepted):
                continue
            accepted.append((d, prob))
        found.extend(accepted)
        taken.extend(d["box"] for d, _ in accepted)

    sounds = _join(found)
    _look_below(image, sounds, taken, reader)
    for d in sounds:
        log("drawn sound, for the Manual window: %s" % d["text"])
        drawn.append(d)


def _ellipse(radius):
    n = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def _dilate(mask, radius):
    if radius <= 0:
        return mask.copy()
    return cv2.dilate(mask, _ellipse(radius))


def _ink_crop(ink, crop):
    """Place an ink crop safely, including ink whose origin is off-page."""
    try:
        pixels, x0, y0 = ink
        pixels = np.asarray(pixels)
        x0, y0 = int(x0), int(y0)
        if pixels.ndim != 2 or not pixels.size:
            return None
    except (TypeError, ValueError, OverflowError):
        return None

    h, w = pixels.shape
    common = _intersection(crop, (x0, y0, x0 + w, y0 + h))
    if common is None:
        return None
    x1, y1, x2, y2 = crop
    result = np.zeros((y2 - y1, x2 - x1), np.uint8)
    result[_at(common, x1, y1)] = (
        pixels[_at(common, x0, y0)] != 0).astype(np.uint8)
    return result


def _components(binary, inside, min_area):
    """Separate strokes stopping in the box from lines crossing its edges."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(binary, dtype=np.uint8), connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    counts = np.bincount(labels[inside].ravel(), minlength=n)
    outside = areas - counts

    # Allow the antialiased edge to stray just past a detector box.
    good = ((counts >= min_area) &
            (outside <= np.maximum(2, 0.075 * areas)))
    good[0] = False

    crossing = (counts > 0) & ~good & (outside > 2)
    crossing[0] = False
    return good[labels], crossing[labels], labels, stats


def _outline(white, seeds, inside, radius, limit):
    """Follow a light outline only while it stays near the lettering."""
    if not white.any() or not seeds.any():
        return np.zeros_like(white, dtype=bool)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(white, dtype=np.uint8), connectivity=8)
    near = _dilate(seeds.astype(np.uint8), 2) != 0
    touching = np.bincount(lab[near & white], minlength=n)
    areas = stats[:, cv2.CC_STAT_AREA]
    counts = np.bincount(lab[inside].ravel(), minlength=n)
    # The paper itself must not become the outline.
    good = ((touching >= 2) & (counts > 0) &
            (areas <= limit) & (counts >= 0.72 * areas))
    good[0] = False
    halo = good[lab]
    if not halo.any():
        return halo
    reach = _dilate(seeds.astype(np.uint8), radius) != 0
    return halo & reach


def _fill_holes(mask):
    """Close trapped islands without filling open space between letters."""
    padded = np.pad(mask.astype(np.uint8), 1)
    cv2.floodFill(padded, None, (0, 0), 2)
    return padded[1:-1, 1:-1] != 2


def _sound_crop(d, image, raw_mask, crop, dilation_offset):
    """A local binary mask, with a guard band for following artwork lines."""
    box = d["box"]
    x0, y0, x3, y3 = crop
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    size = min(_size(d), max(8, min(w, h)))
    shape = (y3 - y0, x3 - x0)
    inner = _at(box, x0, y0)
    inside = np.zeros(shape, bool)
    inside[inner] = True

    def fallback(protect=None):
        filled = inside.copy()
        if protect is not None:
            filled &= ~protect
        return filled.astype(np.uint8) * 255

    if d.get("ink") is not None:
        ink = _ink_crop(d["ink"], crop)
        if ink is None or not ink.any():
            return np.zeros(shape, np.uint8)
        edge = max(2, min(4, round(size * 0.055)))
        return _dilate(ink, edge) * 255

    if w < 4 or h < 4:
        return fallback()

    part = image[y0:y3, x0:x3]
    if part.ndim == 2:
        grey = np.ascontiguousarray(part, dtype=np.uint8)
        rgb = cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB)
    elif part.ndim == 3 and part.shape[2] >= 3:
        rgb = np.ascontiguousarray(part[..., :3], dtype=np.uint8)
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        return fallback()

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, value = cv2.split(hsv)

    raw = np.zeros(shape, bool)
    if (isinstance(raw_mask, np.ndarray) and raw_mask.ndim >= 2 and
            raw_mask.shape[:2] == image.shape[:2]):
        local = raw_mask[y0:y3, x0:x3]
        if local.ndim == 3:
            local = local.max(axis=2)
        if local.ndim == 2:
            raw = local > 0

    dark = grey < 145
    # Pink outlines can be quite pale. Skin is usually on the orange side.
    pink = (((hue >= 145) | (hue <= 5)) &
            (sat >= 42) & (value >= 115))
    colour = ((sat >= 105) & (value >= 90) &
              ((hue > 22) | (hue <= 5)))
    coloured = pink | colour
    white = (grey >= 218) & (sat <= 48)

    minimum = max(3, min(20, round(size * size * 0.001)))
    black_ink, black_out, _, _ = _components(dark, inside, minimum)
    colour_ink, colour_out, _, _ = _components(coloured, inside, minimum)

    # Keep the two colours separate: a pink border may touch black artwork.
    seeds = black_ink | colour_ink
    protect = black_out | colour_out
    seed_count = int(np.count_nonzero(seeds & inside))
    area = w * h
    min_ink = max(5, round(area * 0.003))

    # Light lettering on dark hair can have no dark core of its own.
    if seed_count < min_ink:
        light_ink, _, _, _ = _components(white, inside, minimum)
        light_count = int(np.count_nonzero(light_ink & inside))
        if min_ink <= light_count <= 0.60 * area:
            seeds |= light_ink
            seed_count = int(np.count_nonzero(seeds & inside))

    # The detector can rescue a faint stroke on a similarly coloured field.
    if raw.any():
        detector, _, _, _ = _components(raw, inside, minimum)
        detector &= ~protect
        detector_count = int(np.count_nonzero(detector & inside))
        if min_ink <= detector_count <= 0.50 * area:
            if seed_count >= min_ink:
                nearby = _dilate(seeds.astype(np.uint8),
                                 max(2, round(size * 0.12))) != 0
                seeds |= detector & nearby
            else:
                seeds |= detector
            seed_count = int(np.count_nonzero(seeds & inside))

    # A dark field is not a thin crossing line. Do not let it veto fallback.
    protected_fraction = np.count_nonzero(protect & inside) / area
    if protected_fraction > 0.50:
        protect = np.zeros(shape, bool)

    if seed_count < min_ink or seed_count > 0.72 * area:
        return fallback(protect)

    # A speck in a large empty box is not enough evidence for a tight mask.
    sy, sx = np.nonzero(seeds & inside)
    span_x = int(sx.max() - sx.min() + 1)
    span_y = int(sy.max() - sy.min() + 1)
    if span_x < 0.16 * w and span_y < 0.16 * h:
        return fallback(protect)

    try:
        offset = max(0, min(100, int(dilation_offset)))
    except (TypeError, ValueError, OverflowError):
        offset = 30

    # A white rim on paper has no measurable outer boundary. In that case
    # allow a lettering-sized margin, not the speech eraser's large dilation.
    radius = max(3, min(24, round(0.13 * size + 0.055 * offset)))
    halo = _outline(white, seeds, inside,
                    max(radius + 3, round(size * 0.25)),
                    max(20, int(area * 0.85)))

    base = seeds | halo
    base = _fill_holes(base) & ~protect

    # Keep small detached dots and antialiasing around the main strokes.
    edge = max(1, min(3, round(size * 0.035)))
    grown = _dilate(base.astype(np.uint8), edge) != 0
    if not halo.any():
        grown |= _dilate(seeds.astype(np.uint8), radius) != 0
    else:
        # A partly visible outline can merge into a patch of white paper.
        grown |= _dilate(seeds.astype(np.uint8),
                         max(edge, round(radius * 0.75))) != 0

    # A through-going artwork stroke must survive even inside the margin.
    grown &= ~protect
    if not np.any(grown & inside):
        return fallback(protect)
    return grown.astype(np.uint8) * 255


def _patch_box(d, width, height):
    return _grow(d["box"], max(6, _size(d) // 6), width, height)


class _SoundMask(np.ndarray):
    """A normal page mask retaining local ownership until patches are saved.

    The union alone loses the boundary between two touching dilations.
    Only the small per-sound crops are retained, never another page per sound.
    """

    def __new__(cls, shape):
        obj = np.zeros(shape, dtype=np.uint8).view(cls)
        obj._parts = {}
        return obj

    def __array_finalize__(self, source):
        self._parts = getattr(source, "_parts", None)


def ink_mask(drawn, image, raw_mask, dilation_offset=30) -> np.ndarray:
    """Return the union of the sound masks, as page-size uint8 0/255."""
    if not isinstance(image, np.ndarray) or image.ndim < 2:
        return np.zeros((0, 0), np.uint8)
    height, width = image.shape[:2]
    out = _SoundMask((height, width))
    if not height or not width:
        return out

    entries = _normalise(drawn, width, height)
    for d in entries:
        patch = _patch_box(d, width, height)
        # Look beyond the patch so a line crossing the box is not cut short.
        guard = max(8, min(32, _size(d) // 4))
        crop = _grow(patch, guard, width, height)
        try:
            local = _sound_crop(d, image, raw_mask, crop, dilation_offset)
        except (cv2.error, TypeError, ValueError, IndexError, OverflowError):
            continue

        part = local[_at(patch, crop[0], crop[1])].copy()
        if not part.size:
            continue
        out._parts[id(d)] = (d["box"], patch, part)
        target = np.asarray(out[_at(patch)])
        cv2.bitwise_or(target, part, dst=target)
    return out


def _box_distance(box, crop):
    """Squared distance to a box, only over the crop in question."""
    x1, y1, x2, y2 = box
    x0, y0, right, bottom = crop
    x = np.arange(x0, right, dtype=np.float32)
    y = np.arange(y0, bottom, dtype=np.float32)
    dx = np.maximum(np.maximum(x1 - x, x - (x2 - 1)), 0)
    dy = np.maximum(np.maximum(y1 - y, y - (y2 - 1)), 0)
    return dy[:, None] ** 2 + dx[None, :] ** 2


def _separate(part, d, crop, neighbours, owned):
    """Remove neighbours, also when passed a plain ndarray without ownership."""
    if not neighbours or not part.any():
        return part

    own_distance = None
    labels = None
    home = None
    x0, y0 = crop[:2]

    for other in neighbours:
        other_box = other["box"]
        common = _intersection(crop, other_box)
        if common is None:
            continue
        sl = _at(common, x0, y0)
        if not part[sl].any() and owned:
            continue

        if own_distance is None:
            own_distance = _box_distance(d["box"], crop)
        distance = _box_distance(other_box, crop)

        # A neighbour's box owns its own strokes, not our dilation.
        foreign = (distance < own_distance)
        if owned:
            part[foreign] = 0
            continue

        # For a saved or copied plain union, discard entire components
        # belonging to the neighbour before splitting any touching ones.
        if labels is None:
            n, labels = cv2.connectedComponents(
                np.ascontiguousarray(part != 0, dtype=np.uint8), connectivity=8)
            home = np.bincount(
                labels[_at(d["box"], x0, y0)].ravel(), minlength=n)
        away = np.bincount(labels[sl].ravel(), minlength=len(home))
        theirs = (away > 0) & (home == 0)
        theirs[0] = False
        part[theirs[labels] | foreign] = 0

    return part


def attach_patches(drawn, page_without, mask):
    """Save independent RGB and mask copies for each manual replacement."""
    if (not isinstance(page_without, np.ndarray) or page_without.ndim != 3 or
            page_without.shape[2] < 3 or not page_without.size or
            not isinstance(mask, np.ndarray) or mask.ndim != 2 or
            mask.shape != page_without.shape[:2]):
        return

    height, width = mask.shape
    entries = _normalise(drawn, width, height)
    parts = getattr(mask, "_parts", None)
    for d in entries:
        crop = _patch_box(d, width, height)
        x0, y0, x2, y2 = crop
        if x2 <= x0 or y2 <= y0:
            continue

        rgb = page_without[_at(crop)][..., :3].copy()
        union = np.asarray(mask[_at(crop)])
        saved = parts.get(id(d)) if isinstance(parts, dict) else None
        owned = (saved is not None and saved[0] == d["box"] and
                 saved[1] == crop and saved[2].shape == union.shape)
        if owned:
            part = cv2.bitwise_and(saved[2], np.asarray(union, dtype=np.uint8))
        else:
            part = (union != 0).astype(np.uint8) * 255

        neighbours = [other for other in entries
                      if other is not d and
                      _intersection(crop, other["box"]) is not None]
        part = _separate(part, d, crop, neighbours, owned)
        d["patch"] = (x0, y0, rgb, part.copy())


if __name__ == "__main__":
    import sys
    from types import SimpleNamespace

    ok = True

    def check(name, condition):
        global ok
        passed = bool(condition)
        print(("  PASS  " if passed else "  FAIL  ") + name)
        ok = ok and passed

    def line(box, text, prob=0.95, size=None):
        x1, y1, x2, y2 = box
        u = SimpleNamespace(
            xyxy=box, pts=_rectangle(box), text=text, prob=prob,
            font_size=size if size is not None else min(x2 - x1, y2 - y1),
            fg_r=10, fg_g=15, fg_b=20,
            bg_r=250, bg_g=245, bg_b=240)
        u.members = [u]
        return u

    class Reader:
        def __init__(self):
            self.calls = []

        def read(self, image, lines, min_conf):
            self.calls.append((list(lines), min_conf))
            # Deliberately return low confidence readings too.
            return list(lines)

    def entry(box, text="パン", size=40, ink=None):
        d = []
        note(d, line(box, text, size=size), ink)
        return d[0]

    saved_detect = mt_bubbles.detect
    saved_bubble_of = mt_bubbles.bubble_of
    mt_bubbles.detect = lambda image: None

    try:
        page = np.full((360, 480, 3), 245, np.uint8)

        drawn = []
        note(drawn, line((10, 10, 40, 40), "U"))
        note(drawn, line((10, 10, 40, 40), "ー"))
        note(drawn, line((10, 10, 40, 40), "  音！  ", size=4))
        check("note keeps Japanese only",
              len(drawn) == 1 and drawn[0]["text"] == "音！")
        check("entry geometry and colours",
              drawn[0]["size"] == 8 and
              drawn[0]["lines"][0].shape == (4, 2) and
              np.issubdtype(drawn[0]["lines"][0].dtype, np.integer) and
              drawn[0]["fg"] == (10, 15, 20) and
              drawn[0]["bg"] == (250, 245, 240))

        drawn = []
        reader = Reader()
        first = [
            line((10, 10, 40, 40), "パ", 0.64),
            line((10, 43, 40, 73), "ン", 0.67),
            line((10, 110, 40, 170), "パン"),
            line((10, 205, 40, 265), "パン"),
            line((90, 10, 125, 55), "ビュ"),
            line((90, 59, 125, 115), "ルル"),
            line((180, 15, 210, 45), "パ"),
            line((213, 15, 243, 45), "ン"),
        ]
        second = [
            line((8, 8, 42, 75), "パン"),
            line((310, 20, 350, 85), "ガチャ", 0.64),
            line((320, 130, 360, 170), "ドン", 0.40),
            line((270, 180, 450, 340), "パンパンパンパンパン"),
        ]
        find(page, [first, second], [], reader, drawn)
        texts = [d["text"] for d in drawn]
        check("one reader batch per sensitive pass", len(reader.calls) == 2)
        check("earlier boxes excluded before reading",
              len(reader.calls[1][0]) == 3)
        check("vertical, horizontal and repeated sounds",
              texts.count("パン") == 4 and len(drawn) == 6)
        check("multi-kana split joins",
              texts.count("ビュルル") == 1 and "ルル" not in texts)
        check("low confidence and huge readings rejected",
              "ガチャ" in texts and "ドン" not in texts and
              all(len(t) <= 6 for t in texts))
        check("joined lines retained",
              sum(len(d["lines"]) == 2 for d in drawn) == 3)

        reader = Reader()
        drawn = []
        noise = [line((10 + i * 30, 10, 33 + i * 30, 40), t)
                 for i, t in enumerate(("U", "V", "C", "し", "ー", "ノ", "ン"))]
        find(page, [noise], [], reader, drawn)
        check("creases and orphan endings rejected", not drawn)

        reader = Reader()
        drawn = []
        find(page, [[line((-15, -8, 22, 40), "パン"),
                     line((450, 310, 530, 390), "ドン"),
                     line((-90, 5, -4, 20), "ガチャ"),
                     line((15, 10, 15, 20), "パン")]], [],
             reader, drawn)
        check("off-page and empty boxes",
              len(drawn) == 2 and drawn[0]["box"] == (0, 0, 22, 40) and
              drawn[1]["box"] == (450, 310, 480, 360))

        reader = Reader()
        drawn = [entry((80, 20, 120, 60))]
        known = [line((10, 10, 50, 65), "話")]
        mt_bubbles.detect = lambda image: {"units": [1]}
        mt_bubbles.bubble_of = lambda box, det: 0 if box[0] >= 200 else None
        find(page, [[line((15, 12, 35, 40), "パン"),
                     line((85, 23, 115, 55), "パン"),
                     line((210, 20, 250, 70), "パン"),
                     line((140, 20, 170, 60), "ドン")]],
             known, reader, drawn)
        check("speech, recorded units and bubbles excluded",
              len(reader.calls) == 1 and len(reader.calls[0][0]) == 1 and
              len(drawn) == 2 and drawn[-1]["text"] == "ドン")
        mt_bubbles.detect = lambda image: None

        reader = Reader()
        drawn = []
        find(page, [[line((20, 20, 50, 50), "パ"),
                     line((20, 52, 50, 82), "ン"),
                     line((20, 85, 50, 115), "パ"),
                     line((20, 117, 50, 147), "ン")]],
             [], reader, drawn)
        check("no chaining of consecutive impacts",
              [d["text"] for d in drawn] == ["パン", "パン"])

        image = np.full((180, 250, 3), (222, 178, 150), np.uint8)
        raw = np.zeros(image.shape[:2], np.uint8)
        outline = np.zeros_like(raw)
        cv2.line(outline, (70, 47), (92, 108), 255, 19)
        cv2.line(outline, (111, 43), (132, 102), 255, 19)
        image[outline > 0] = (255, 255, 255)
        cv2.line(image, (70, 47), (92, 108), (10, 10, 10), 7)
        cv2.line(image, (111, 43), (132, 102), (10, 10, 10), 7)
        cv2.line(image, (46, 0), (46, 179), (20, 20, 20), 3)
        drawn = [entry((35, 25, 155, 135), size=65)]
        mask = ink_mask(drawn, image, raw)
        check("page-size binary mask",
              mask.shape == raw.shape and mask.dtype == np.uint8 and
              set(np.unique(mask)) == {0, 255})
        check("black strokes and thick white outline covered",
              np.all(mask[outline > 0] == 255))
        check("through-going artwork survives",
              not mask[25:135, 46].any())
        check("not simply a filled detector box",
              mask[28, 150] == 0 and mask[90, 145] == 0)

        image = np.full((160, 190, 3), (65, 55, 60), np.uint8)
        raw = np.zeros(image.shape[:2], np.uint8)
        pink = np.zeros_like(raw)
        cv2.circle(pink, (85, 75), 27, 255, -1)
        image[pink > 0] = (255, 110, 177)
        cv2.circle(image, (85, 75), 18, (15, 10, 12), -1)
        drawn = [entry((45, 35, 125, 115), size=60)]
        mask = ink_mask(drawn, image, raw)
        check("pink outline on dark artwork",
              np.all(mask[pink > 0] == 255) and mask[36, 46] == 0)

        image = np.full((100, 140, 3), 255, np.uint8)
        raw = np.zeros(image.shape[:2], np.uint8)
        drawn = [entry((20, 20, 60, 65))]
        mask = ink_mask(drawn, image, raw)
        check("empty detector and no separable ink fall back to box",
              np.all(mask[20:65, 20:60] == 255) and
              np.count_nonzero(mask) == 40 * 45)

        ink = np.zeros((30, 30), bool)
        ink[10:15, 10:15] = True
        drawn = [entry((5, 5, 35, 35), ink=(ink, 5, 5))]
        mask = ink_mask(drawn, image, raw)
        check("given ink with thin edge only",
              mask[17, 17] == 255 and mask[14, 17] == 255 and
              mask[7, 7] == 0 and mask[28, 28] == 0)

        ink = np.ones((14, 14), bool)
        drawn = [entry((0, 0, 12, 12), ink=(ink, -5, -5))]
        mask = ink_mask(drawn, image, raw)
        check("negative ink origin clipped safely",
              mask[0, 0] == 255 and mask[-1, -1] == 0)

        image = np.full((120, 180, 3), 255, np.uint8)
        raw = np.zeros(image.shape[:2], np.uint8)
        cv2.rectangle(image, (35, 35), (59, 75), (0, 0, 0), -1)
        cv2.rectangle(image, (65, 35), (89, 75), (0, 0, 0), -1)
        drawn = [entry((28, 27, 62, 83), size=60),
                 entry((63, 27, 97, 83), size=60)]
        mask = ink_mask(drawn, image, raw)
        clean = np.full_like(image, 171)
        attach_patches(drawn, clean, mask)
        x, y, rgb, m = drawn[0]["patch"]
        check("patch margin and dimensions",
              (x, y) == (18, 17) and rgb.shape == (76, 54, 3) and
              m.shape == rgb.shape[:2])
        check("neighbour's strokes excluded",
              m[50 - y, 50 - x] == 255 and m[50 - y, 67 - x] == 0)
        clean[:] = 0
        mask[:] = 0
        check("patches are independent copies",
              np.all(rgb == 171) and m[50 - y, 50 - x] == 255)

        plain = np.zeros(image.shape[:2], np.uint8)
        plain[35:76, 35:60] = 255
        plain[35:76, 65:90] = 255
        attach_patches(drawn, image, plain)
        x, y, _, m = drawn[0]["patch"]
        check("plain union mask also separates neighbours",
              m[50 - y, 50 - x] == 255 and m[50 - y, 67 - x] == 0)

        drawn = [entry((0, 0, 12, 15), size=12)]
        attach_patches(drawn, image, plain)
        x, y, rgb, m = drawn[0]["patch"]
        check("patch clipped at page edge",
              (x, y) == (0, 0) and rgb.shape == (21, 18, 3))

        odd = [dict(box=(5, 5, 5, 9)), dict(box=(-20, 1, -1, 9)),
               dict(box=(500, 500, 600, 600)), {}, None]
        empty = ink_mask(odd, image, None)
        attach_patches(odd, image, empty)
        find(image, [[], None], [], Reader(), [])
        check("empty and invalid input skipped", not empty.any())
        check("zero-size page",
              ink_mask([], np.zeros((0, 0, 3), np.uint8), None).shape == (0, 0))

    finally:
        mt_bubbles.detect = saved_detect
        mt_bubbles.bubble_of = saved_bubble_of

    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)
