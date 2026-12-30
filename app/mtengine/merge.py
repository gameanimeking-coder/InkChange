"""
mtengine.merge  -  from reading units to speech regions
========================================================
merge_units(units)       group lines and build the regions
repair_brackets(text)    remove unpaired brackets and fix mismatched pairs
is_valuable_text(text)   whether there is something worth translating
filter_regions(regions)  clean the text and report rejected regions
order_panels(panels)     put page panels in reading order
sort_regions(regions)    put speeches in reading order, panel by panel
merge(units)             merge, filter and sort
"""
from __future__ import annotations

import logging
import math
import string
import unicodedata

import numpy as np

from . import group
from .types import TextRegion


_logger = logging.getLogger(__name__)

# A horizontal target overrides the shape of the original text. Automatic
# targets take their direction from the largest line in the region.
_TARGET_DIRECTIONS = {
    "ENG": "h",
    "CHS": "auto",
    "CHT": "auto",
}

_BRACKETS = dict(pair for pair in (
    "()", "（）", "[]", "【】", "{}", "〔〕", "〈〉", "「」",
    '""', "＂＂", "''", "“”", "《》", "『』", "〝〞", "﹁﹂",
    "﹃﹄", "⸂⸃", "⸄⸅", "⸉⸊", "⸌⸍", "⸜⸝", "⸠⸡",
    "‹›", "«»", "＜＞", "<>",
))
_CLOSERS = frozenset(_BRACKETS.values())


# Merge -------------------------------------------------------------------

def _sound_beside(a, b):
    """A drawn sound next to a speech, its letters more than twice as large: デデーン!! went into the speech, was erased,
    and the English of both lay across the table (2026-12-28). By the letters, not by the block they fill"""
    import mt_moans
    from .tails import _letter
    p, q = (_letter(u.text or "", tuple(int(v) for v in u.xyxy)) for u in (a, b))
    small, large = (a, b) if p < q else (b, a)
    return max(p, q) > 2.2 * max(1.0, min(p, q)) and mt_moans.is_sound(large.text or "") and not mt_moans.is_sound(small.text or "")


def _unit_groups(units):
    """Linked components in first-seen order, split at unusual gaps."""
    rule = dict(aspect_tol=1.3, size_tol=2, char_gap=1.0, char_gap2=3.0)
    every = range(len(units))
    beside = [(i, j) for i in every for j in every if i < j and _beside(units[i], units[j])]
    where = [getattr(u, "_mt_home", None) for u in units]
    beside += [(i, j) for i in every for j in every if i < j and where[i] and where[j] and where[i][0] == where[j][0] and where[i][1] and where[j][1] and _one_row(units[i], units[j])]
    pairs = beside + [(i, j) for i in every for j in every if i < j and group.can_join(units[i], units[j], **rule)]
    # each field of a menu, each name on a map is a text of its own (group.fields)
    beside, pairs = ([(i, j) for i, j in q if not group.apart(where[i], where[j]) and not _sound_beside(units[i], units[j])] for q in (beside, pairs))
    for component in group.groups(list(every), pairs):
        parts = []
        for ids in group.split(units, sorted(component)):
            # The grouping functions return sets. Restore input order for
            # direction ties and for lines with equal reading coordinates.
            parts.append(set(ids))
        # what stands side by side like two columns of one text stays together, wherever the gaps were cut
        for ids in group.groups(sorted(component), [(a, b) for p in parts for a in p for b in p if a < b]
                                + [(a, b) for a, b in beside if a in component]):
            yield from _chapters(units, sorted(ids))


def _chapters(units, ids):
    """A list of chapters is one entry each, not one speech: 第１話…第２話…第３話… came as one text (2026-12-29)"""
    from .notices import is_chapter
    heads = [i for i in ids if is_chapter(units[i].text)]
    if len(heads) < 2:
        yield ids
        return
    middle = lambda i: ((units[i].xyxy[0] + units[i].xyxy[2]) / 2, (units[i].xyxy[1] + units[i].xyxy[3]) / 2)
    parts = {h: [] for h in heads}
    for i in ids:
        parts[i if i in parts else min(heads, key=lambda h: abs(middle(h)[0] - middle(i)[0]) + abs(middle(h)[1] - middle(i)[1]))].append(i)
    yield from parts.values()


def once(units, log=lambda s: None):
    """No text twice: a piece that stands inside another and says a part of it (鐘が鳴る in そして鐘が鳴る) would be
    lettered a second time beside it"""
    said = ["".join(c for c in (u.text or "") if c.isalnum()) for u in units]
    gone = set()
    for i, a in enumerate(units):
        for j, b in enumerate(units):
            if i == j or j in gone or not said[i] or said[i] not in said[j] or (said[i] == said[j] and (a.prob, -i) > (b.prob, -j)):
                continue
            (x1, y1, x2, y2), (u1, v1, u2, v2) = a.xyxy, b.xyxy
            both = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
            if both > 0.6 * max(1, (x2 - x1) * (y2 - y1)):
                gone.add(i)
                log("found twice: %s, a part of %s" % (a.text, b.text))
                break
    return [u for i, u in enumerate(units) if i not in gone]


def _letter(unit):
    """How large its letters are. A block of several columns is not one letter as wide as the block: は、はは was too
    small to belong to the two columns beside it, and stayed a speech of its own (2026-12-27)"""
    lines = getattr(unit, "members", None) or [unit]
    size = max(m.font_size for m in lines)
    text = "".join((unit.text or "").split())
    n = len(text) - text.count("．") * 2 / 3
    return min(size if len(lines) == 1 else 9e9, (min(unit.area, sum(m.area for m in lines) * 1.15) / n) ** 0.5) if n > 2 else size


def _one_row(a, b):
    """民家 and （小） on one button, with a wide space between them"""
    (x1, y1, x2, y2), (u1, v1, u2, v2) = a.xyxy, b.xyxy
    s, t = _letter(a), _letter(b)
    return min(y2, v2) - max(y1, v1) > 0.4 * min(y2 - y1, v2 - v1) and min(x2, u2) <= max(x1, u1) + 0.2 * s and a.gap_to(b) < 1.6 * max(s, t) and max(s, t) < 1.6 * min(s, t)


def _down(unit):
    """Written downwards? By its shape: the lines forget their direction while they are read"""
    return all(m.aabb[3] > 1.2 * m.aabb[2] for m in (getattr(unit, "members", None) or [unit]) if m.area > 0.3 * unit.area)


def _beside(a, b):
    """Two pieces of one text written downwards: letters alike, a column's gap between them, beginning at the same height.
    魔力 and 全開 are too short for the general rule to see columns in them. Or one column with a space in it"""
    if not (_down(a) and _down(b)):
        return False
    s, t = _letter(a), _letter(b)
    (x1, y1, x2, y2), (u1, v1, u2, v2) = a.xyxy, b.xyxy
    small = min(s, t)
    if max(s, t) > 1.7 * small:
        return False
    if min(x2, u2) - max(x1, u1) > 0.7 * small and max(y1, v1) - min(y2, v2) > -0.3 * small:      # one under the other
        return max(x2 - x1, u2 - u1) < 1.5 * small and max(s, t) < 1.25 * small and max(y1, v1) - min(y2, v2) < 0.95 * small
    return a.gap_to(b) < 0.75 * small and abs(y1 - v1) < 1.25 * small and min(y2, v2) - max(y1, v1) > 1.2 * small


def _main_colors(units, ids):
    """The colour most of the block's lettering has, and its paper."""
    import mt_colours

    return mt_colours.main_colour([(units[i].fg_colors, units[i].bg_colors) for i in ids],
                                  [units[i].area for i in ids])


def _probabilities(units, ids, areas, total_area):
    """Area-weighted geometric means for the region and the translator.

    The region probability deliberately uses the area of the whole input
    as its denominator. The translator uses only the area of this block
    and puts a floor under each line's probability.
    """
    block_area = sum(areas[i] for i in ids)
    log_prob = 0.0
    log_mt_prob = 0.0

    for i in ids:
        area = areas[i]
        if area <= 0:
            continue
        p = units[i].prob
        if p <= 0:
            log_prob = -math.inf
        else:
            log_prob += math.log(p) * area
        log_mt_prob += math.log(max(p, 1e-6)) * area

    prob = math.exp(log_prob / total_area) if total_area > 0 else 1.0
    mt_prob = math.exp(log_mt_prob / max(block_area, 1.0))
    return prob, mt_prob


def _join_texts(texts):
    """Join lines without a space next to a U+3000–U+9FFF character."""
    text = texts[0]
    if not text:
        return text

    for next_text in texts[1:]:
        if ("\u3000" <= text[-1] <= "\u9fff"
                or (next_text and "\u3000" <= next_text[0] <= "\u9fff")):
            text += next_text
        else:
            text += " " + next_text
    return text


def _vertical(units, ids, areas, target_lang):
    """Target direction first, otherwise the largest line's bounding box."""
    direction = _TARGET_DIRECTIONS.get(target_lang, "auto")
    if direction != "auto":
        return direction == "v"
    largest = max(ids, key=lambda i: areas[i])
    _, _, w, h = units[largest].aabb
    return bool(w < h)


def _make_region(units, ids, areas, total_area, target_lang):
    """Build one speech, keeping both its individual lines and joined text."""
    fg, bg = _main_colors(units, ids)
    direction = group.majority(units, ids, break_ties_by_shape=True)
    ids = group.reading_sorted(units, ids, direction)

    lines = [units[i].pts for i in ids]
    texts = [units[i].text for i in ids]
    font_size = round(int(min(units[i].font_size for i in ids)))
    angle = math.degrees(float(np.mean([units[i].angle for i in ids]))) - 90
    if abs(angle) < 3:
        angle = 0

    prob, mt_prob = _probabilities(units, ids, areas, total_area)
    region = TextRegion(
        lines=lines,
        texts=texts,
        font_size=font_size,
        angle=angle,
        prob=prob,
        fg_color=fg,
        bg_color=bg,
        vertical=_vertical(units, ids, areas, target_lang),
    )
    region.line_texts = texts
    region.text = _join_texts(texts)
    region.text_raw = region.text
    region._mt_prob = mt_prob
    region.target_lang = target_lang
    region.source_direction = direction
    return region


def merge_units(units, target_lang="ENG") -> list[TextRegion]:
    """Combine reading units into speeches without changing the input lines.

    Regions come out in component order. Page reading order is handled
    separately, after the text filters.
    """
    units = list(units)
    if not units:
        return []

    areas = [unit.area for unit in units]
    total_area = sum(areas)
    return [
        _make_region(units, ids, areas, total_area, target_lang)
        for ids in _unit_groups(units)
    ]


# Text filters ------------------------------------------------------------

def repair_brackets(text: str) -> str:
    """Remove unmatched brackets, then correct the surviving closers.

    In the first pass any closer balances any opener, regardless of type.
    The second pass gives each opener its own matching closer. A character
    that can do both jobs (a straight quote) is always an opener.
    """
    stack = []
    deleted = set()
    for i, char in enumerate(text):
        if char in _BRACKETS:
            stack.append(i)
        elif char in _CLOSERS:
            if stack:
                stack.pop()
            else:
                deleted.add(i)
    deleted.update(stack)

    stack.clear()
    out = []
    for i, char in enumerate(text):
        if i in deleted:
            continue
        if char in _BRACKETS:
            stack.append(char)
        elif char in _CLOSERS:
            char = _BRACKETS[stack.pop()]
        out.append(char)
    return "".join(out)


def is_valuable_text(text: str) -> bool:
    """At least one character other than punctuation, control, space or digit.

    ASCII punctuation includes symbols such as '+' and '$' that Unicode
    classifies separately from punctuation.
    """
    for char in text:
        if char in string.punctuation or char.isspace() or char.isdigit():
            continue
        if unicodedata.category(char).startswith(("P", "C")):
            continue
        return True
    return False


def _rejection_reason(text, source_lang, target_lang, min_text_length,
                      no_text_lang_skip):
    """First failed filter, in the order applied by the engine."""
    if len(text) < min_text_length:
        return "too_short"
    if not is_valuable_text(text):
        return "not_valuable"
    if (not no_text_lang_skip and source_lang is not None
            and source_lang == target_lang):
        return "same_language"
    return None


def filter_regions(regions, source_lang=None, target_lang="ENG",
                   min_text_length=0, no_text_lang_skip=False):
    """Clean region text in place and return (kept, rejected).

    Rejected entries are (region, reason) pairs. Reasons are 'too_short',
    'not_valuable' and 'same_language'. The original joined text remains
    in text_raw and the individual readings remain in line_texts.
    """
    kept, rejected = [], []
    for region in regions:
        region.text = repair_brackets(region.text.strip()).strip()
        reason = _rejection_reason(
            region.text, source_lang, target_lang, min_text_length,
            no_text_lang_skip,
        )
        if reason is None:
            kept.append(region)
        else:
            rejected.append((region, reason))
    return kept, rejected


# Reading order -----------------------------------------------------------

def order_panels(panels, right_to_left=True) -> list:
    """Order (x, y, w, h) panels in rows, starting at the top of the page.

    A row starts at its first panel's top. Allow a difference of 30% of
    the mean panel height, with a minimum tolerance of 10 pixels.
    """
    panels = sorted(panels, key=lambda panel: panel[1])
    if not panels:
        return []

    tolerance = max(10.0, 0.3 * float(np.mean([p[3] for p in panels])))
    rows = []
    for panel in panels:
        if not rows or panel[1] - rows[-1][0][1] > tolerance:
            rows.append([])
        rows[-1].append(panel)

    ordered = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda p: p[0], reverse=right_to_left))
    return ordered


def _panel_index(center, panels):
    """Smallest panel containing the centre (an inset panel lies inside a
    bigger one and owns its own text), else the nearest rectangle.

    Squared distance to the closest point on the rectangle avoids a square
    root. Equal distances favour the first panel in reading order.
    """
    cx, cy = center
    if panels and all(hasattr(p, "panel") for p in panels):      # our own finder knows the real shapes
        shapes = [p.panel for p in panels]
        held = [i for i, p in enumerate(shapes) if p.holds(cx, cy)]
        return held[0] if held else min(range(len(shapes)), key=lambda i: shapes[i].distance(cx, cy))
    nearest, best = 0, math.inf
    inside = [i for i, (x, y, w, h) in enumerate(panels)
              if x <= cx <= x + w and y <= cy <= y + h]
    if inside:
        return min(inside, key=lambda i: panels[i][2] * panels[i][3])
    for i, (x, y, w, h) in enumerate(panels):
        dx = max(x - cx, 0, cx - (x + w))
        dy = max(y - cy, 0, cy - (y + h))
        distance = dx * dx + dy * dy
        if distance < best:
            nearest, best = i, distance
    return nearest


def _smart_sort(regions, right_to_left):
    """Read by columns or rows according to the spread of speech centres.

    Columns break at horizontal gaps over 20 pixels, rows at vertical
    gaps over 15. Within a column read down; within a row read across.
    """
    if len(regions) < 2:
        return list(regions)

    centers = np.asarray([region.center for region in regions], dtype=float)
    columns = np.std(centers[:, 0]) > np.std(centers[:, 1])
    primary = 0 if columns else 1
    secondary = 1 - primary
    gap = 20 if columns else 15

    ids = sorted(
        range(len(regions)),
        key=lambda i: centers[i, primary],
        reverse=bool(columns and right_to_left),
    )
    bands = []
    for i in ids:
        if (not bands or
                abs(centers[i, primary] - centers[bands[-1][-1], primary]) > gap):
            bands.append([])
        bands[-1].append(i)

    ordered = []
    for band in bands:
        band.sort(
            key=lambda i: centers[i, secondary],
            reverse=bool(not columns and right_to_left),
        )
        ordered.extend(regions[i] for i in band)
    return ordered


def _simple_sort(regions, right_to_left):
    """Insert speeches from top to bottom, reading overlapping boxes across."""
    ordered = []
    for region in sorted(regions, key=lambda r: r.xyxy[1]):
        x1, y1, _, y2 = region.xyxy
        for i, other in enumerate(ordered):
            ox1, oy1, _, oy2 = other.xyxy
            overlap = y1 < oy2 and oy1 < y2
            before = x1 > ox1 if right_to_left else x1 < ox1
            if y2 <= oy1 or (overlap and before):
                ordered.insert(i, region)
                break
        else:
            ordered.append(region)
    return ordered


def sort_regions(regions, panels=None, right_to_left=True,
                 panels_ordered=False) -> list:
    """Read speeches panel by panel, or treat the whole page as one panel.

    Panel boxes are supplied by the caller as (x, y, w, h);
    panels_ordered: they already come in reading order (mtengine.panels
    does that), otherwise they are ordered by rows here. If panel
    ordering or assignment fails, keep all speeches and use the simpler
    overlap-based page order.
    """
    regions = list(regions)
    if not regions:
        return []

    try:
        if panels is None or len(panels) == 0:
            return _smart_sort(regions, right_to_left)

        ordered_panels = (list(panels) if panels_ordered
                          else order_panels(panels, right_to_left))
        buckets = [[] for _ in ordered_panels]
        for region in regions:
            index = _panel_index(region.center, ordered_panels)
            buckets[index].append(region)

        ordered = []
        for bucket in buckets:
            ordered.extend(_smart_sort(bucket, right_to_left))
        return ordered
    except Exception:
        _logger.exception("Panel reading order failed; using simple region sort")
        return _simple_sort(regions, right_to_left)


def merge(units, target_lang="ENG", panels=None, right_to_left=True,
          panels_ordered=False, **filter_options):
    """Merge, filter and sort reading units into speeches.

    Return (regions, rejected), with kept regions in page reading order
    and rejected (region, reason) pairs in their original merge order.
    Extra keyword arguments are passed to filter_regions.
    """
    regions = merge_units(units, target_lang=target_lang)
    kept, rejected = filter_regions(
        regions, target_lang=target_lang, **filter_options,
    )
    return sort_regions(kept, panels=panels, right_to_left=right_to_left,
                        panels_ordered=panels_ordered), rejected
