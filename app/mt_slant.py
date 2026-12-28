"""Text that stands aslant: the buttons of a tilted menu, a sign seen from below, a name on a tilted map.

The lettering (mt_typeset) writes only straight, and straight letters across a tilted button took its frame with
them (2026-12-27, d 120). So the piece of the page is turned upright, everything is done there, and only what was
changed is turned back:

look(rgb, box, angle)       the one row of letters in there -> Row, or None (then the Japanese stays)
Row.hole(shape)             exactly those letters, to be erased; a line that runs on past them is a frame and stays
letter(page, original, regions, font_path)    the English on the page, at the angle of the Japanese

angle: degrees, as mtengine.group.lean says it: the row runs along (cos a, sin a), y downwards.
"""
from __future__ import annotations

import cv2
import numpy as np

SMALL = 9                   # letters smaller than that on the page cannot be read: then it stays Japanese
ZOOM = 2                    # upright it is worked on twice as large: turned twice, letters would get soft


class Row:
    """One row of letters, upright: turn = page -> upright, box = the row in there, ink = its letters"""

    def __init__(self, turn, size, box, ink, fg, bg, room):
        self.turn, self.size, self.box, self.ink, self.fg, self.bg, self.room = turn, size, box, ink, fg, bg, room

    def upright(self, page):
        return cv2.warpAffine(page, self.turn, self.size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def back(self, piece, shape):
        return cv2.warpAffine(piece, self.turn, (shape[1], shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def hole(self, shape):
        """The letters with their soft edge -> mask of the page, 0 or 255"""
        wide = cv2.dilate(self.ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * ZOOM + 1,) * 2))
        return np.where(self.back(wide * 255, shape) > 60, 255, 0).astype(np.uint8)


def _turn(box, angle, reach=0.35):
    """page -> upright, with some of what stands round it"""
    x1, y1, x2, y2 = box
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    w, h = x2 - x1, y2 - y1
    pad = reach * max(h, 0.4 * w)
    size = (int(ZOOM * (w * c + h * abs(s) + 2 * pad)), int(ZOOM * (h * c + w * abs(s) + 2 * pad)))
    m = ZOOM * np.array([[c, s, 0], [-s, c, 0]], np.float64)
    m[:, 2] = np.array(size) / 2 - m[:, :2] @ np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    return m, size


def look(rgb, box, angle):
    turn, size = _turn(box, angle)
    row = Row(turn, size, None, None, None, None, None)
    piece = row.upright(np.ascontiguousarray(rgb[..., :3]))
    gray = cv2.cvtColor(piece, cv2.COLOR_RGB2GRAY).astype(np.int16)
    H, W = gray.shape
    # where the box of the Japanese lies in here: only what has its middle in it can be its letters
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], np.float64) @ turn.T
    mine = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), np.int32(np.round(corners)), 1) > 0
    core = gray[H // 2 - H // 8:H // 2 + H // 8 + 1, W // 4:W - W // 4]
    paper = float(np.bincount(np.clip(core, 0, 255).ravel(), minlength=256).argmax())
    dark = paper >= 128
    ink = gray < paper - 60 if dark else gray > paper + 60
    n, lab, st, mid = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    letters = []
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in st[k])
        cx, cy = int(mid[k][0]), int(mid[k][1])
        if area < 6 * ZOOM or not mine[min(H - 1, cy), min(W - 1, cx)]:
            continue
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:          # goes on outside: a frame, a drawing
            continue
        if w > 0.6 * W or area < 0.05 * w * h or (w > 8 * h and w > 0.3 * W):
            continue
        letters.append((k, x, y, w, h, area))
    if not letters:
        return None
    # the row: where the most ink stands, as high as most of its letters. Not as high as the highest: trees over a sign
    # were letters too (d 045)
    by_height = sorted(letters, key=lambda q: q[4])
    upto = np.cumsum([q[5] for q in by_height])
    tall = by_height[int(np.searchsorted(upto, upto[-1] / 2))][4]

    def strongest(some):
        weight = np.zeros(H)
        for _k, _x, y, _w, h, a in some:
            weight[y:y + h] += a / h
        at = int(np.convolve(weight, np.ones(max(3, tall)), "same").argmax())
        return [q for q in some if q[2] - 0.3 * tall < at < q[2] + q[4] + 0.3 * tall and abs(q[2] + q[4] / 2 - at) < 0.75 * tall and q[4] < 2.2 * tall]
    inside = strongest(letters)
    ink_of = lambda some: sum(q[5] for q in some)
    rest = [q for q in letters if q not in inside]
    if not inside or rest and ink_of(strongest(rest)) > 0.6 * ink_of(inside):        # a second row as strong as the first
        return None
    # the height most of its letters stand in
    full = [q for q in inside if q[4] >= 0.6 * tall] or inside
    top, foot = int(np.median([q[2] for q in full])), int(np.median([q[2] + q[4] for q in full]))
    left, right = min(q[1] for q in inside), max(q[1] + q[3] for q in inside)
    for q in rest:
        _k, x, y, w, h, _a = q
        dot = h < 0.5 * tall and w < 0.6 * tall and x > left and x + w < right and top - 0.3 * tall < y + h / 2 < foot + 0.3 * tall
        # a first letter twice as large as the others (d 119)
        large = h < 3.2 * tall and w < 2.2 * tall and min(y + h, foot) - max(y, top) > 0.4 * (foot - top) and x + w > left - 0.8 * tall and x < left + tall
        if dot or large:
            inside.append(q)
    for q in rest:                                   # the other stroke of such a large letter
        _k, x, y, w, h, _a = q
        if q not in inside and any(s[4] > 1.5 * tall and min(y + h, s[2] + s[4]) - max(y, s[2]) > 0.7 * h and h > 0.4 * s[4]
                                   and max(x, s[1]) - min(x + w, s[1] + s[3]) < 0.8 * tall and w < 1.2 * tall for s in inside):
            inside.append(q)
    box_ = (min(q[1] for q in inside), min(q[2] for q in inside), max(q[1] + q[3] for q in inside), max(q[2] + q[4] for q in inside))
    if box_[2] - box_[0] < 1.2 * (box_[3] - box_[1]):
        return None
    row.box, row.ink = box_, np.isin(lab, [q[0] for q in inside])
    strong = cv2.erode(row.ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    row.fg = tuple(int(v) for v in np.median(piece[strong if strong.sum() > 20 else row.ink], axis=0))
    row.bg = (int(paper),) * 3
    # how far it may reach before it meets a line that is not its own
    other = ink & ~cv2.dilate(row.ink.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # a finger over the sign: a line that comes from outside and lies between the letters. English would lie across it (d 122)
    high = max(1, foot - top)
    between = lab[top + 3 * high // 10:foot - 3 * high // 10, box_[0]:box_[2]]
    outside = {k for k in np.unique(between[other[top + 3 * high // 10:foot - 3 * high // 10, box_[0]:box_[2]]]).tolist() if k and (
        st[k][0] <= 1 or st[k][1] <= 1 or st[k][0] + st[k][2] >= W - 1 or st[k][1] + st[k][3] >= H - 1 or st[k][4] > 2 * row.ink.sum())}
    if any((between == k).sum() > 0.25 * high * 2 for k in outside):
        return None
    row.room = _room(other, (box_[0], max(box_[1], top), box_[2], min(box_[3], foot)), (W, H))
    return row


def _room(other, box, size):
    """The row's box, grown to all sides up to the next line, less a little air"""
    x1, y1, x2, y2 = box
    W, H = size
    air = max(2, (y2 - y1) // 12)
    most = (y2 - y1) // 2
    go = [True] * 4
    while any(go):
        for i, strip in enumerate(((slice(y1, y2), slice(x1 - 1, x1)), (slice(y1 - 1, y1), slice(x1, x2)),
                                   (slice(y1, y2), slice(x2, x2 + 1)), (slice(y2, y2 + 1), slice(x1, x2)))):
            if not go[i]:
                continue
            edge = (x1 <= 1, y1 <= 1, x2 >= W - 2, y2 >= H - 2)[i]
            far = (box[0] - x1, box[1] - y1, x2 - box[2], y2 - box[3])[i] >= most
            if edge or far or other[strip].any():
                go[i] = False
                continue
            x1, y1, x2, y2 = x1 - (i == 0), y1 - (i == 1), x2 + (i == 2), y2 + (i == 3)
    return (min(box[0], x1 + air), min(box[1], y1 + air), max(box[2], x2 - air), max(box[3], y2 - air))


def _fit(text, room, load_font, high):
    """The largest letters that fit -> (size, lines). One line if it can be, else two or three"""
    w, h = room[2] - room[0], room[3] - room[1]
    words = text.split()
    best = None
    for n in range(1, min(4, len(words)) + 1):
        for size in range(int(high), SMALL * ZOOM - 1, -1):
            font = load_font(size)
            lines = _lines(words, n, font)
            wide = max(font.getlength(q) for q in lines)
            step = 1.12 * size
            if wide <= w and step * (len(lines) - 1) + 0.82 * size <= h:
                if best is None or size > 1.15 * best[0]:
                    best = (size, lines)
                break
    return best


def _lines(words, n, font):
    """The words in n lines of about the same width"""
    if n == 1:
        return [" ".join(words)]
    best = None
    for cut in range(1, len(words) - n + 2):
        tail = _lines(words[cut:], n - 1, font)
        lines = [" ".join(words[:cut])] + tail
        wide = max(font.getlength(q) for q in lines)
        if best is None or wide < best[0]:
            best = (wide, lines)
    return best[1]


def letter(page, original, regions, font_path, uppercase=True, log=None):
    """The English of regions with _mt_slant onto the erased page, in the same slant, inside the frame
    -> the page, and a mask of everything that is finished there"""
    from PIL import Image, ImageDraw

    import mt_typeset as ts
    out = np.array(page)[..., :3].astype(np.uint8)
    ready = np.zeros(out.shape[:2], bool)
    load_font, drawable = ts._pick_font(font_path), ts._make_glyph_filter(font_path)
    for r in regions:
        text = ts.clean_text(getattr(r, "translation", "") or "")
        text = drawable(text.upper() if uppercase else text).strip()
        row = look(np.asarray(original), tuple(int(v) for v in r.xyxy), r._mt_slant)
        if row is None:
            continue
        got = _fit(text, row.room, load_font, 1.15 * (row.box[3] - row.box[1])) if text else None
        if got is None:                                                   # no room for letters one can read: as drawn
            put = row.hole(out.shape) > 0
            ready |= put
            out[put] = np.asarray(original)[..., :3][put]
            continue
        size, lines = got
        font = load_font(size)
        x1, y1, x2, y2 = row.room
        ink = Image.new("L", row.size, 0)
        pen = ImageDraw.Draw(ink)
        step = 1.12 * size
        boxes = [pen.textbbox((0, 0), q, font=font) for q in lines]
        top = (y1 + y2) / 2 - (step * (len(lines) - 1) + boxes[-1][3] - boxes[0][1]) / 2 - boxes[0][1]
        middle = (row.box[0] + row.box[2]) / 2
        for k, (q, b) in enumerate(zip(lines, boxes)):
            half = (b[2] - b[0]) / 2
            x = min(max(middle, x1 + half), x2 - half) if 2 * half <= x2 - x1 else (x1 + x2) / 2
            pen.text((x - half - b[0], top + k * step), q, font=font, fill=255)
        a = cv2.GaussianBlur(np.asarray(ink), (3, 3), 0)
        a = (row.back(a, out.shape).astype(np.float32) / 255.0)[..., None]
        ready |= (row.hole(out.shape) > 0) | (a[..., 0] > 0)
        out = np.clip(out * (1 - a) + np.array(row.fg, np.float32) * a + 0.5, 0, 255).astype(np.uint8)
        if log:
            log("aslant (%d degrees): %s" % (r._mt_slant, " ".join(lines)))
    return out, ready
