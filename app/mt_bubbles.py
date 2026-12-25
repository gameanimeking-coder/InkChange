r"""
mt_bubbles.py  -  find the REAL speech bubbles on a page
=========================================================
Rewritten 2026-12-22. The first version gave two finders the whole page shrunk
to 640x640: on an answer key of 185 bubbles (25 pages, two artists) 27 were
missed, nearly all of them small ones, and the outlines were rough.

Two separate jobs now:

  WHERE  three finders look at the page at a size where small bubbles are still
         shapes, and their answers are put together:
           kitsumed/yolov8m_seg-speech-bubble (GPL-3.0) at 1280 and 1600
           our own code (mtengine\ours.py): closed rooms with a text lying in them
           ogkalu/comic-text-and-bubble-detector (Apache-2.0), boxes only, on
           the page and on overlapping pieces: see-through bubbles, lobes, and
           text that is NOT in a bubble
         What only one of them sees gets a second look from close by (_look):
         that keeps faces and gaps in the drawing out, and small bubbles in.
  SHAPE  the finders' shape is rough at any size (one point = 4 to 11 pixels),
         so it only says which line is meant. The outline is then traced on the
         page itself, on the drawn line (_trace).

Several text pieces in one bubble each get the part of it nearest their own
Japanese - their SECTION - so speeches stay apart.

Everything here fails soft: no models, no onnxruntime, any error -> None,
and the typesetter carries on without bubbles.
"""
from __future__ import annotations

import os
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MT_BUBBLE_MODELS") or next(
    (d for d in (os.path.join(HERE, "models", "bubbles"),
                 os.path.join(HERE, "..", "app", "models", "bubbles"))
     if os.path.isfile(os.path.join(d, "ogkalu_detector.onnx"))),
    os.path.join(HERE, "models", "bubbles"))
MODEL_A = "ogkalu_detector.onnx"
MODEL_B = "kitsumed_bubble_seg.onnx"
SIZES_B = (1280, 1600)
# A "bubble" bigger than this share of the page is a panel, not a balloon
# (133 real ones on 18 pages: the largest covers 14%).
MAX_PAGE_SHARE = float(os.environ.get("MT_BUBBLE_MAX_PAGE", "0.30"))
SURE, MAYBE = 0.4, 0.25    # what counts as seen; as perhaps seen

_SESS = {}


def available():
    try:
        import onnxruntime  # noqa: F401
        import cv2  # noqa: F401
    except Exception:
        return False
    return all(os.path.isfile(os.path.join(MODEL_DIR, f)) for f in (MODEL_A, MODEL_B))


def _session(name, size=640):
    s = _SESS.get((name, size))
    if s is None:
        # on the GPU through Vulkan, never on the CPU: mt_vulkan stops the run
        # instead. Fixed sizes keep the shape arithmetic off the CPU.
        import mt_vulkan
        if name == MODEL_A:
            path, dims = os.path.join(MODEL_DIR, name), {"N": 1, "H": 640, "W": 640}
        elif name == MODEL_B:
            path, dims = os.path.join(MODEL_DIR, name), {"batch": 1, "height": size, "width": size}
        else:
            path, dims = name, None
        s = mt_vulkan.session(path, "bubbles %s %d" % (os.path.basename(path).split("_")[0], size), dims=dims)
        _SESS[(name, size)] = s
    return s


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


# ---- where -----------------------------------------------------------------

def _boxes(rgb, thr=0.4):
    """Model A on one picture -> (bubbles, text in bubbles, free text), boxes."""
    import cv2
    H, W = rgb.shape[:2]
    x = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_AREA if min(H, W) > 640 else cv2.INTER_LINEAR)
    x = cv2.dnn.blobFromImage(x, 1.0 / 255.0)
    labels, boxes, scores = _session(MODEL_A).run(None, {
        "images": x, "orig_target_sizes": np.array([[W, H]], np.int64)})
    out = ([], [], [])
    for l, b, s in sorted(zip(labels[0], boxes[0], scores[0]), key=lambda t: -t[2]):
        b = (max(0.0, float(b[0])), max(0.0, float(b[1])), min(float(W), float(b[2])), min(float(H), float(b[3])))
        if s < (thr if int(l) == 0 else MAYBE) or int(l) > 2 or b[2] - b[0] < 4 or b[3] - b[1] < 4:
            continue
        if not any(_iou(b, o) > 0.6 for o in out[int(l)]):
            out[int(l)].append(b)
    return out


def _boxes_near(rgb):
    """Model A on the page and on its four quarters, from closer by."""
    H, W = rgb.shape[:2]
    bub, text, free = _boxes(rgb)
    t = int(max(H, W) * 0.55)
    if t < 400:
        return bub, text, free
    for y in sorted({0, max(0, H - t)}):
        for x in sorted({0, max(0, W - t)}):
            part = rgb[y:y + t, x:x + t]
            h, w = part.shape[:2]
            for mine, found in zip((bub, text), _boxes(part)):
                for b in found:
                    if ((x > 0 and b[0] < 4) or (y > 0 and b[1] < 4)
                            or (x + w < W and b[2] > w - 4) or (y + h < H and b[3] > h - 4)):
                        continue                       # cut by the edge of the piece
                    b = (b[0] + x, b[1] + y, b[2] + x, b[3] + y)
                    if not any(_iou(b, o) > 0.6 for o in mine):
                        mine.append(b)
    return bub, text, free


def _look(rgb, box, sure, shape=None):
    """Only one finder saw this: is it a bubble? Model A looks from close by.
    On 60 such places of the answer key a real bubble was seen again with text
    in it; faces, gaps and captions on the art were not, bar one face."""
    H, W = rgb.shape[:2]
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    half = max(box[2] - box[0], box[3] - box[1]) * 0.8
    x, y = int(max(0, cx - half)), int(max(0, cy - half))
    part = rgb[y:int(min(H, cy + half)), x:int(min(W, cx + half))]
    if min(part.shape[:2]) < 8:
        return False
    here = (box[0] - x, box[1] - y, box[2] - x, box[3] - y)
    bub, text, free = _boxes(part)
    seen = any(_iou(b, here) > 0.5 for b in bub)
    said = any(_box_overlap(t, here) > 0.6 for t in text)
    if sure:
        return seen or said
    if seen and said and not any(_box_overlap(t, here) > 0.6 for t in free):
        return True
    if shape is None:
        return False
    # Two bubbles that touch are one shape and no single bubble: then each is asked
    # for itself, and together they have to be the shape (magic manga 106, new manga 8).
    mask, x0, y0 = shape[:3]
    held = np.zeros(mask.shape, bool)
    lobes = [b for b in bub if _box_overlap(b, here) >= 0.8 and any(_box_overlap(t, b) > 0.6 for t in text)
             and not any(_box_overlap(t, b) > 0.6 for t in free)]
    for b in lobes:
        held[max(0, int(b[1] + y - y0)):max(0, int(b[3] + y - y0)),
             max(0, int(b[0] + x - x0)):max(0, int(b[2] + x - x0))] = True
    return len(lobes) > 1 and (held & (mask > 0)).sum() >= 0.8 * (mask > 0).sum()


def _shapes(rgb, name, size, kind=None):
    """An outline model -> [(score, mask_crop, x0, y0, box)], rough shapes.
    kind: which class to take from a model that ends in final boxes."""
    import cv2
    H, W = rgb.shape[:2]
    r = size / max(H, W)
    nw, nh = max(1, int(round(W * r))), max(1, int(round(H * r)))
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    x = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0)
    o0, o1 = _session(name, size).run(None, {"images": np.ascontiguousarray(x)})
    if kind is None:
        p = o0[0].T
        p = p[p[:, 4] >= MAYBE]
        if not len(p):
            return []
        box = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
        keep = cv2.dnn.NMSBoxes([[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in box],
                                [float(s) for s in p[:, 4]], 0.0, 0.6)
        keep = np.array(keep).reshape(-1).astype(int)
        score, box, coef = p[keep, 4], box[keep], p[keep, 5:]
    else:
        p = o0[0]
        p = p[(p[:, 4] >= MAYBE) & (p[:, 5].round() == kind)]
        score, box, coef = p[:, 4], p[:, :4], p[:, 6:]
    protos = o1[0]
    c, mh, mw = protos.shape
    cell = size / float(mw)
    out = []
    for s, b, co in zip(score, box, coef):
        # only the piece of the page the box covers is ever scaled up
        px1, py1 = max(0, int((b[0]) / cell) - 1), max(0, int((b[1]) / cell) - 1)
        px2, py2 = min(mw, int(np.ceil(b[2] / cell)) + 1), min(mh, int(np.ceil(b[3] / cell)) + 1)
        if px2 - px1 < 2 or py2 - py1 < 2:
            continue
        low = np.tensordot(co, protos[:, py1:py2, px1:px2], 1).astype(np.float32)
        X1, Y1 = (px1 * cell - dx) / r, (py1 * cell - dy) / r
        k = cell / r
        x1, y1 = max(0, int(round((b[0] - dx) / r))), max(0, int(round((b[1] - dy) / r)))
        x2, y2 = min(W, int(round((b[2] - dx) / r))), min(H, int(round((b[3] - dy) / r)))
        if x2 - x1 < 6 or y2 - y1 < 6:
            continue
        mx = ((np.arange(x1, x2) + 0.5 - X1) / k - 0.5).astype(np.float32)
        my = ((np.arange(y1, y2) + 0.5 - Y1) / k - 0.5).astype(np.float32)
        full = cv2.remap(low, np.tile(mx, (len(my), 1)), np.tile(my[:, None], (1, len(mx))),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > 0
        got = _solid(full, x1, y1)
        if got is not None and got[0].sum() >= 150:
            out.append((float(s),) + got)
    return out


def _solid(m, x0, y0):
    """The biggest piece of a mask, its holes filled -> (mask_crop, x0, y0, box)."""
    import cv2
    cs, _ = cv2.findContours(np.asarray(m).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    out = np.zeros((h, w), np.uint8)
    cv2.drawContours(out, [c - [x, y]], -1, 1, -1)
    return out > 0, x0 + x, y0 + y, (x0 + x, y0 + y, x0 + x + w, y0 + y + h)


def _ellipse_in(box):
    import cv2
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    w, h = max(2, x2 - x1), max(2, y2 - y1)
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (max(1, int(w * 0.48)), max(1, int(h * 0.48))),
                0, 0, 360, 1, -1)
    return m > 0, x1, y1, (x1, y1, x2, y2)


def _shared(a, b):
    """Pixels two shapes have in common."""
    x1, y1 = max(a[3][0], b[3][0]), max(a[3][1], b[3][1])
    x2, y2 = min(a[3][2], b[3][2]), min(a[3][3], b[3][3])
    if x2 <= x1 or y2 <= y1:
        return 0
    return int((a[0][y1 - a[2]:y2 - a[2], x1 - a[1]:x2 - a[1]]
                & b[0][y1 - b[2]:y2 - b[2], x1 - b[1]:x2 - b[1]]).sum())


def _agree(found):
    """Several finders' shapes -> one per bubble: [(score, shape, ways, rooms)], and
    the smaller shapes inside a bigger one, which are its lobes: [box].
    ways: that shape and each finder's own, for _trace to choose from; rooms:
    the shapes of who is unsure, which have to earn it (see detect). Seen
    once only, it may be a face or a gap in the drawing (see _look)."""
    groups = []
    for q in sorted(found, key=lambda q: -q[1]):
        s = q[2:]
        n = int(s[0].sum())
        for g in groups:
            c = _shared(g[0][2:], s)
            if c > 0.55 * (n + int(g[0][2].sum()) - c):
                g.append(q)
                break
        else:
            groups.append([q])
    got = []
    for g in groups:
        own = {}
        for q in g:                                # the best of each finder
            own.setdefault(q[0], q[2:])
        if len(own) == 1:
            got.append((g[0][1], g[0][2:], [g[0][2:]], []))
            continue
        rooms = []
        if max(q[1] for q in g) >= SURE:           # who is unsure confirms the bubble and
            rooms = [q[2:] for q in g if q[1] < SURE]
            g = [q for q in g if q[1] >= SURE]     # leaves its outline to who is sure (new manga 32)
            own = {k: next((q[2:] for q in g if q[0] == k), g[0][2:]) for k in own}
        x1, y1 = min(q[5][0] for q in g), min(q[5][1] for q in g)
        x2, y2 = max(q[5][2] for q in g), max(q[5][3] for q in g)
        vote = np.zeros((y2 - y1, x2 - x1), np.float32)
        for _, s, m, x0, y0, _b in g:
            vote[y0 - y1:y0 - y1 + m.shape[0], x0 - x1:x0 - x1 + m.shape[1]] += s * m
        shape = _solid(vote > 0.5 * sum(q[1] for q in g), x1, y1)
        if shape is not None:
            got.append((g[0][1], shape, [shape] + list(own.values()), rooms))
    # one finder sees a joined bubble, another its lobes: the joined one is the
    # bubble. Unless most of it is neither lobe: then it is a guess too big.
    got.sort(key=lambda t: -int(t[1][0].sum()))
    out, lobes, gone = [], [], set()
    for i, (s, a, ways, rooms) in enumerate(got):
        if i in gone:
            continue
        inside = [j for j in range(i + 1, len(got)) if j not in gone
                  and _shared(a, got[j][1]) > 0.7 * got[j][1][0].sum()]
        held = sum(int(got[j][1][0].sum()) for j in inside)
        if inside and held < 0.6 * a[0].sum() and max(got[j][0] for j in inside) > s:
            continue
        gone.update(inside)
        lobes += [got[j][1][3] for j in inside]
        out.append((s, a, ways, rooms))
    return out, lobes


# ---- shape -----------------------------------------------------------------

def _disc(r):
    import cv2
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _flood(height, inner, outer):
    """The inside. Both sides rise together through the paper and meet on the
    drawn line, the highest thing between them; a gap in the line does not let
    either through, for they meet halfway there. Letters stay inside: the
    paper all round them is reached first."""
    import cv2
    lab = np.zeros(height.shape, np.uint8)
    lab[outer] = 2
    lab[inner] = 1
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    for level in (8, 16, 24, 36, 50, 66, 82, 256):
        free = (height < level) & (lab == 0)
        if not free.any():
            continue
        # a stretch only one side reaches is its, in one step; where both do,
        # pixel by pixel until they meet
        n, part = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
        whose = np.zeros(n, np.uint8)
        whose[np.unique(part[cv2.dilate((lab == 1).astype(np.uint8), cross) > 0])] = 1
        whose[np.unique(part[cv2.dilate((lab == 2).astype(np.uint8), cross) > 0])] += 2
        whose[0] = 0
        got = whose[part]
        both = got == 3
        got[both] = 0
        lab += got
        x, y, w, h = cv2.boundingRect(both.astype(np.uint8))
        if not w:
            continue
        at = np.s_[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1]
        sub, todo = lab[at], both[at]
        while True:
            one = cv2.dilate((sub == 1).astype(np.uint8), cross).astype(bool) & todo
            two = cv2.dilate((sub == 2).astype(np.uint8), cross).astype(bool) & todo
            if not one.any() and not two.any():
                break
            sub[two] = 2
            sub[one] = 1
            todo &= ~(one | two)
    return lab == 1


def _paper_side(g, whole, paper, z=1):
    """`whole` ends on the drawn line; take the line off, no more and no less.
    How thick it is gets measured at every point of the edge, then smoothed
    along the edge: where a letter touches the line the ink is suddenly deep,
    and that is the letter's, not the line's."""
    import cv2
    pad = cv2.copyMakeBorder(whole, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cs, _ = cv2.findContours(pad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0]
    n = len(c)
    # which way is in: from the smoothed shape, a pixel edge has no direction
    far = cv2.GaussianBlur(cv2.distanceTransform(pad, cv2.DIST_L2, 5)
                           - cv2.distanceTransform(1 - pad, cv2.DIST_L2, 5), (0, 0), 2)
    gy, gx = np.gradient(far)
    nx, ny = gx[c[:, 1], c[:, 0]], gy[c[:, 1], c[:, 0]]
    size = np.hypot(nx, ny) + 1e-6
    t = np.arange(0, 14.01, 0.25, np.float32) * (2 if z > 1 else 1)
    ray = cv2.remap(g.astype(np.float32),
                    (c[:, 0, None] - 1 + (nx / size)[:, None] * t).astype(np.float32),
                    (c[:, 1, None] - 1 + (ny / size)[:, None] * t).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    off = np.abs(ray - paper)
    peak = off[:, :13].max(axis=1)                       # the line, within 3 pixels
    # ink ends where it is a third of the way from paper to line
    clear = off < np.maximum(20.0, 0.33 * peak)[:, None]
    start = np.where(peak > 40, off[:, :13].argmax(axis=1), 0)
    clear &= np.arange(len(t))[None] >= start[:, None]
    depth = np.where(clear.any(axis=1), t[clear.argmax(axis=1)], np.nan)
    depth[peak <= 40] = 0.0                              # no line here
    k = max(3, min(n // 6, 14 * z))
    # every few points along the edge will do for what is usual there
    around = np.stack([np.roll(depth, i) for i in range(-k, k + 1, max(1, k // 7))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a stretch with no end of ink in reach
        usual = np.nanmedian(around, axis=0)
    usual = np.where(np.isfinite(usual), usual, np.nanmedian(depth) if np.isfinite(depth).any() else 0.0)
    depth = np.where(np.isfinite(depth), depth, usual)
    depth = np.minimum(depth, usual + 1.5 * z)               # deeper than its neighbours: a letter
    mark = np.ones(pad.shape, np.uint8)
    mark[c[:, 1], c[:, 0]] = 0
    dist, lab = cv2.distanceTransformWithLabels(mark, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(int(lab.max()) + 1, np.float32)
    of[lab[c[:, 1], c[:, 0]]] = depth
    keep = (pad > 0) & (dist >= of[lab] - 0.25)
    return keep[1:-1, 1:-1].astype(np.uint8)


def _trace(gray, shape, others=(), loose=False, fine=False):
    """A rough shape -> (how much of its edge is a drawn line, the paper inside
    that line, to the pixel). loose: the shape is only an ellipse in a box, so
    look further. None when nothing sensible comes out."""
    import cv2
    m0, x0, y0, box = shape
    H, W = gray.shape
    side = min(m0.shape)
    if side < 70 and not fine:
        # a small one is traced three times as large, where two pixels are six
        z = 3
        q = 40
        X1, Y1, X2, Y2 = max(0, x0 - q), max(0, y0 - q), min(W, box[2] + q), min(H, box[3] + q)

        def grow(t):
            m = np.zeros((Y2 - Y1, X2 - X1), np.uint8)
            a1, b1, a2, b2 = max(X1, t[1]), max(Y1, t[2]), min(X2, t[3][2]), min(Y2, t[3][3])
            if a2 <= a1 or b2 <= b1:
                return None
            m[b1 - Y1:b2 - Y1, a1 - X1:a2 - X1] = t[0][b1 - t[2]:b2 - t[2], a1 - t[1]:a2 - t[1]]
            big = cv2.resize(m, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST) > 0
            return big, 0, 0, (0, 0, big.shape[1], big.shape[0])
        me = _solid(grow(shape)[0], 0, 0)
        big = cv2.resize(gray[Y1:Y2, X1:X2], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
        got = _trace(big, me, [t for t in map(grow, others) if t is not None], loose, fine=True) if me else None
        if got is None:
            return None
        held, (m, x, y, _b) = got
        back = np.zeros((big.shape[0], big.shape[1]), np.uint8)
        back[y:y + m.shape[0], x:x + m.shape[1]] = m
        # a pixel is inside when all but a sliver of it is
        small = cv2.resize(back * 255, (X2 - X1, Y2 - Y1), interpolation=cv2.INTER_AREA) > 150
        out = _solid(small, X1, Y1)
        return None if out is None else (held, out)
    d = int(np.clip((0.2 if loose else 0.09) * side, 12 if fine else 4, 30 if loose else 14))
    p = d + 8
    X1, Y1, X2, Y2 = max(0, x0 - p), max(0, y0 - p), min(W, box[2] + p), min(H, box[3] + p)
    m = np.zeros((Y2 - Y1, X2 - X1), np.uint8)
    m[y0 - Y1:y0 - Y1 + m0.shape[0], x0 - X1:x0 - X1 + m0.shape[1]] = m0
    g = cv2.GaussianBlur(gray[Y1:Y2, X1:X2], (3, 3), 0)
    # at the page's edge the bubble goes on: nothing is taken off there
    wide = cv2.copyMakeBorder(m, d + 2, d + 2, d + 2, d + 2, cv2.BORDER_REPLICATE)
    inner = cv2.erode(wide, _disc(d))[d + 2:-d - 2, d + 2:-d - 2] > 0
    outer = cv2.dilate(m, _disc(d)) == 0
    for q in others:
        o = np.zeros_like(m)
        a1, b1, a2, b2 = max(X1, q[1]), max(Y1, q[2]), min(X2, q[3][2]), min(Y2, q[3][3])
        if a2 > a1 and b2 > b1:
            o[b1 - Y1:b2 - Y1, a1 - X1:a2 - X1] = q[0][b1 - q[2]:b2 - q[2], a1 - q[1]:a2 - q[1]]
            both = (o > 0) & (m > 0)
            outer |= (cv2.erode(o, _disc(d)) > 0) & ~both
            if both.sum() < 0.5 * m.sum():
                inner &= ~both                   # both claim it: the line decides
    if not inner.any():
        return None
    paper = float(np.median(g[inner]))
    line = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT if paper > 110 else cv2.MORPH_TOPHAT, _disc(12 if fine else 6))
    step = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    # Paper is never a border, however sharp the ink beside it: in a small
    # bubble the gap between a letter and the line is one or two pixels wide.
    # And a line is a line: a black letter is no higher than a grey outline.
    unlike = np.abs(g.astype(np.int16) - int(paper))
    height = np.maximum(line, (step * 0.6).astype(np.uint8)).astype(np.int16)
    height = np.clip(np.minimum(height, 2 * np.maximum(0, unlike - 12)), 0, 90).astype(np.uint8)
    full = _flood(height, inner, outer).astype(np.uint8)
    full = _solid(cv2.morphologyEx(full, cv2.MORPH_OPEN, _disc(1)), 0, 0)
    if full is None:
        return None
    whole = np.zeros_like(m)
    whole[full[2]:full[3][3], full[1]:full[3][2]] = full[0]
    k3 = np.ones((3, 3), np.uint8)
    rim = (whole > 0) & (cv2.erode(cv2.copyMakeBorder(whole, 1, 1, 1, 1, cv2.BORDER_REPLICATE), k3)[1:-1, 1:-1] == 0)
    drawn = rim.copy()                                 # the page's own edge is no line, nor a lack of one
    drawn[0] &= Y1 > 0
    drawn[-1] &= Y2 < H
    drawn[:, 0] &= X1 > 0
    drawn[:, -1] &= X2 < W
    held = float((cv2.dilate(height, k3)[drawn] > 60).mean()) if drawn.any() else 0.0
    inside = _paper_side(g, whole, paper, 3 if fine else 1)
    out = _solid(cv2.morphologyEx(inside, cv2.MORPH_OPEN, _disc(1)), X1, Y1)
    if out is None or not (0.5 if loose else 0.7) * m0.sum() < out[0].sum() < (2.2 if loose else 1.5) * m0.sum():
        return None
    return held, out


# ---- together --------------------------------------------------------------

_CACHE = {}


def _key(rgb):
    import zlib
    rgb = np.ascontiguousarray(np.asarray(rgb)[..., :3].astype(np.uint8))
    return rgb.shape, zlib.crc32(memoryview(rgb[::7, ::7].copy()).cast("B"))


def _halves(parts, texts):
    """The parts of a bubble without those that are none. Halves lie side by side; two that
    cover each other and share one text are one place seen twice, and cut the bubble in
    pieces (magic manga 170). With a text of its own each they are halves set diagonally."""
    own = set()
    for t in texts:
        inside = [_box_overlap(t, b) for b in parts]
        if inside and max(inside) > 0.5:
            own.add(int(np.argmax(inside)))
    return [b for k, b in enumerate(parts) if k in own or not any(
        max(_box_overlap(b, q), _box_overlap(q, b)) > 0.5 for i, q in enumerate(parts) if i != k)]


def recall(rgb, found):
    """What detect() said of this page in an earlier round: not asked again."""
    if found is not None:
        if len(_CACHE) > 4:
            _CACHE.clear()
        _CACHE[_key(rgb)] = found


def detect(rgb):
    """{"bubbles": [(mask_crop, x0, y0, box)], "units": [...], "free": [box]}
    or None.

    "units" are the places one speech can sit: a bubble, or each LOBE of a
    bubble when a finder sees its lobes separately inside the one outline.
    Each unit is (mask_crop, x0, y0, box, bubble_index). "exact": which
    outlines end at the drawn line, to the pixel. Cached per page: the
    pre-translation split and the lettering both ask for the same page.
    """
    try:
        if not available():
            return None
        import cv2
        import zlib
        rgb = np.ascontiguousarray(np.asarray(rgb)[..., :3].astype(np.uint8))
        key = (rgb.shape, zlib.crc32(memoryview(rgb[::7, ::7].copy()).cast("B")))
        if key in _CACHE:
            return _CACHE[key]
        lim = MAX_PAGE_SHARE * rgb.shape[0] * rgb.shape[1]
        found = []
        for z in SIZES_B:
            found += [("b%d" % z,) + s for s in _shapes(rgb, MODEL_B, z)]
        boxes, text, free = _boxes_near(rgb)
        from mtengine import ours
        found += [("own",) + s for s in (ours.bubbles(rgb, text + free))]
        found = [q for q in found if q[2].sum() <= lim]
        boxes = [b for b in boxes if 0.785 * (b[2] - b[0]) * (b[3] - b[1]) <= lim]
        shapes, small = _agree(found)
        shapes = [q for q in shapes if len(q[2]) > 2 or _look(rgb, q[1][3], q[0] >= SURE, q[1])]
        rough, loose = [q[1] for q in shapes], [False] * len(shapes)
        ways, rooms = [q[2] for q in shapes], [q[3] for q in shapes]
        lobes = {}
        for b in boxes + small:
            # mostly on one bubble: that bubble, or a lobe of it
            on = [_cover(b, m) for m in rough]
            if on and max(on) >= 0.5:
                mine = lobes.setdefault(int(np.argmax(on)), [])
                if not any(_iou(b, o) > 0.5 for o in mine):
                    mine.append(b)
                continue
            # an outline cut short INSIDE the box is the same bubble
            part = [i for i, m in enumerate(rough) if _box_overlap(m[3], b) >= 0.8]
            if part:
                rough[part[0]] = _union(rough[part[0]], _ellipse_in(b))
                ways[part[0]].append(rough[part[0]])
                continue
            # only boxed: a see-through bubble, or a face
            if _look(rgb, b, False):
                rough.append(_ellipse_in(b))
                loose.append(True)
                ways.append([rough[-1]])
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        bubbles, exact = [], []
        for i, s in enumerate(rough):
            near = [o for j, o in enumerate(rough) if j != i and _box_overlap(o[3], s[3]) + _box_overlap(s[3], o[3]) > 0]
            best = None
            for way in ways[i]:
                got = _trace(gray, way, near, loose[i])
                if got is not None and (best is None or got[0] > best[0] + 0.02):
                    best = got
                if best is not None and best[0] > 0.93:
                    break
            # A finder that is sure may still cut a big bubble short, straight through the
            # paper (magic manga 170). An unsure one's room is taken instead when it lies on
            # a drawn line all the way round and holds this bubble alone.
            for room in rooms[i] if i < len(rooms) and (best is None or best[0] <= 0.93) else ():
                if any(j != i and _shared(room, o) > 0.5 * o[0].sum() for j, o in enumerate(rough)):
                    continue
                got = _trace(gray, room, near)
                if got is not None and got[0] > 0.93:
                    best = got
            bubbles.append(best[1] if best else s)
            exact.append(best is not None)
        # traced, one may turn out to lie inside another: it is a lobe of it
        drop = set()
        for i in sorted(range(len(bubbles)), key=lambda i: int(bubbles[i][0].sum())):
            for j, o in enumerate(bubbles):
                if (j != i and j not in drop and o[0].sum() >= bubbles[i][0].sum()
                        and _shared(o, bubbles[i]) > 0.7 * bubbles[i][0].sum()):
                    drop.add(i)
                    mine = lobes.setdefault(j, [])
                    for b in lobes.get(i) or [bubbles[i][3]]:
                        if not any(_iou(b, q) > 0.5 for q in mine):
                            mine.append(b)
                    break
        lobes = {n: lobes.get(i, []) for n, i in enumerate(i for i in range(len(bubbles)) if i not in drop)}
        bubbles = [q for i, q in enumerate(bubbles) if i not in drop]
        exact = [q for i, q in enumerate(exact) if i not in drop]
        units = []
        for i, bub in enumerate(bubbles):
            ls = lobes.get(i, [])
            # a box round nearly all of it is the bubble again, not a lobe
            ls = [b for b in ls if _box_overlap(bub[3], b) < 0.85]
            ls = _halves(ls, text + free)
            parts = [q for q in (_clip(bub[0], bub[1], bub[2], b) for b in ls) if q is not None] if len(ls) > 1 else []
            # last: is this the whole bubble, its outline traced on the drawn line?
            units += [q + (i, False) for q in parts] if len(parts) > 1 else [bub + (i, exact[i])]
        res = {"bubbles": bubbles, "units": units, "free": free, "exact": exact}
        if len(_CACHE) > 4:
            _CACHE.clear()
        _CACHE[key] = res
        return res
    except Exception as e:
        # fail soft on bad input - but a GPU that cannot run the models must
        # stop the run, not silently letter without bubbles
        if type(e).__name__ == "GpuUnavailable" or os.environ.get("MT_BUBBLE_DEBUG"):
            raise
        return None


def grown(det, n):
    """The same bubbles, each outline `n` pixels further out."""
    import cv2
    disc = _disc(n)

    def wider(q):
        m = cv2.dilate(np.pad(q[0], n).astype(np.uint8), disc) > 0
        x, y = q[1] - n, q[2] - n
        m = m[max(0, -y):, max(0, -x):]
        x, y = max(0, x), max(0, y)
        return (m, x, y, (x, y, x + m.shape[1], y + m.shape[0])) + tuple(q[4:])
    return dict(det, bubbles=[wider(q) for q in det["bubbles"]], units=[wider(q) for q in det["units"]])


def _union(a, b):
    """Two outlines as one: (mask_crop, x0, y0, box)."""
    x1, y1 = min(a[1], b[1]), min(a[2], b[2])
    x2 = max(a[1] + a[0].shape[1], b[1] + b[0].shape[1])
    y2 = max(a[2] + a[0].shape[0], b[2] + b[0].shape[0])
    m = np.zeros((y2 - y1, x2 - x1), bool)
    for mm, x0, y0 in ((a[0], a[1], a[2]), (b[0], b[1], b[2])):
        m[y0 - y1:y0 - y1 + mm.shape[0], x0 - x1:x0 - x1 + mm.shape[1]] |= mm
    return m, x1, y1, (x1, y1, x2, y2)


def _clip(m, x0, y0, box):
    """The part of an outline inside `box`, as (mask_crop, x0, y0, box)."""
    h, w = m.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cx1, cy1 = max(0, x1 - x0), max(0, y1 - y0)
    cx2, cy2 = min(w, x2 - x0), min(h, y2 - y0)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    part = m[cy1:cy2, cx1:cx2]
    ys, xs = np.nonzero(part)
    if not len(xs):
        return None
    sx1, sy1, sx2, sy2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    X0, Y0 = x0 + cx1 + sx1, y0 + cy1 + sy1
    return part[sy1:sy2, sx1:sx2], X0, Y0, (X0, Y0, X0 + (sx2 - sx1), Y0 + (sy2 - sy1))


def _cover(box, bub):
    """Fraction of `box` lying on the bubble's outline."""
    m, x0, y0 = bub[0], bub[1], bub[2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    area = max(1, (x2 - x1) * (y2 - y1))
    h, w = m.shape
    cx1, cy1 = max(0, x1 - x0), max(0, y1 - y0)
    cx2, cy2 = min(w, x2 - x0), min(h, y2 - y0)
    if cx2 <= cx1 or cy2 <= cy1:
        return 0.0
    return float(m[cy1:cy2, cx1:cx2].sum()) / area


def _box_overlap(box, other):
    ix = max(0.0, min(box[2], other[2]) - max(box[0], other[0]))
    iy = max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
    return ix * iy / max(1.0, (box[2] - box[0]) * (box[3] - box[1]))


def bubble_of(box, det):
    """Index of the bubble this text box sits in, or None if it is in none."""
    if not det:
        return None
    best, cov = None, 0.0
    for i, b in enumerate(det["bubbles"]):
        c = _cover(box, b)
        if c > cov:
            best, cov = i, c
    if cov >= 0.5:
        return best
    return None


def unit_of(box, det, need=0.5):
    """Index into det["units"] of the bubble or lobe holding most of `box`."""
    if not det:
        return None
    best, cov = None, 0.0
    for i, u in enumerate(det["units"]):
        c = _cover(box, u)
        if c > cov:
            best, cov = i, c
    return best if cov >= need else None


def units_under(box, det, need=0.15):
    """How many bubbles/lobes a box lies across (each holding >= `need` of it)."""
    if not det:
        return 0
    return sum(1 for u in det["units"] if _cover(box, u) >= need)


def clip_to_unit(box, det, pad=4):
    """`box` cut, top to bottom, to the bubble/lobe it sits in."""
    u = unit_of(box, det, need=0.5)
    if u is None:
        return tuple(box)
    m, x0, y0 = det["units"][u][:3]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h, w = m.shape
    cx1, cx2 = max(0, x1 - x0), min(w, x2 - x0)
    if cx2 <= cx1:
        return tuple(box)
    rows = np.nonzero(m[:, cx1:cx2].any(axis=1))[0]
    if not len(rows):
        return tuple(box)
    top, bot = int(rows.min()) + y0 + pad, int(rows.max()) + 1 + y0 - pad
    ny1, ny2 = max(y1, top), min(y2, bot)
    if ny2 - ny1 < 0.5 * (y2 - y1):
        return tuple(box)                 # would cut the letters: keep it
    return (x1, ny1, x2, ny2)


def split_lines(line_boxes, det, beside=True):
    """Group one block's lines by the bubble or lobe each sits in.

    The engine groups lines into speeches BEFORE translation by spacing
    alone, never by bubble: p15 glued Sakamoto's white bubble to her grey
    one (two speakers, one English sentence), p09 glued both lobes of one
    thought bubble. Returns [[line_box, ...], ...] in reading order (right
    to left, then top down), or None when every line is in one place.

    beside: words drawn on the page BESIDE a bubble are a group of their own.
    Glued to the speech inside, their English stood across the bubble's line and
    their own place stayed empty (2026-12-24).
    """
    if not det or len(line_boxes) < 2:
        return None
    groups = {}
    for lb in line_boxes:
        u = unit_of(lb, det, need=0.6)     # clearly in it, not just near it
        groups.setdefault(("u", u) if u is not None else ("line", tuple(lb)), []).append(list(lb))
    if len(groups) < 2:
        return None
    if all(k[0] == "line" for k in groups):
        return None                       # on no bubble at all: not ours to split
    # lines half on a bubble go with the nearest group that is on one
    named = {k: v for k, v in groups.items() if k[0] == "u"}
    apart = [k for k in groups if beside and k[0] == "line"
             and max((_cover(k[1], det["units"][u[1]]) for u in named), default=0.0) < 0.2]
    for k, v in groups.items():
        if k[0] == "line" and k not in apart:
            lb = v[0]
            cx, cy = (lb[0] + lb[2]) / 2.0, (lb[1] + lb[3]) / 2.0

            def gap(g):
                return min(abs((b[0] + b[2]) / 2.0 - cx) + abs((b[1] + b[3]) / 2.0 - cy) for b in g)
            min(named.values(), key=gap).extend(v)
    if apart:
        named["beside"] = [b for k in apart for b in groups[k]]
    if len(named) < 2:
        return None
    out = list(named.values())
    for g in out:                         # columns read right to left
        g.sort(key=lambda b: (-b[2], b[1]))
    out.sort(key=lambda g: (-max(b[2] for b in g), min(b[1] for b in g)))
    return out


def sections(det, owners):
    """{bubble index: [(region_key, (mask_crop, x0, y0), box)]}.

    `owners` is [(region_key, text_box)]. Pieces sharing a bubble split it
    by nearness: every pixel goes to the piece whose Japanese box is
    closest, so each speech keeps the part of the bubble it was written in.
    """
    import cv2
    groups, shapes = {}, {}
    for key, box in owners:
        # its lobe when it sits in one, else the whole bubble
        u = unit_of(box, det)
        if u is not None:
            k = ("u", u)
            shapes[k] = det["units"][u][:4]
        else:
            b = bubble_of(box, det)
            if b is None:
                continue
            k = ("b", b)
            shapes[k] = det["bubbles"][b]
        groups.setdefault(k, []).append((key, box))
    out = {}
    for i, members in groups.items():
        m, x0, y0, bbox = shapes[i]
        if len(members) == 1:
            key, _ = members[0]
            out[i] = [(key, (m, x0, y0), bbox)]
            continue
        h, w = m.shape
        dists = []
        for _, box in members:
            inv = np.ones((h, w), np.uint8)
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            inv[max(0, y1 - y0):max(0, min(h, y2 - y0)),
                max(0, x1 - x0):max(0, min(w, x2 - x0))] = 0
            if inv.all():                     # box outside the crop: use its centre
                cx = min(w - 1, max(0, (x1 + x2) // 2 - x0))
                cy = min(h - 1, max(0, (y1 + y2) // 2 - y0))
                inv[cy, cx] = 0
            dists.append(cv2.distanceTransform(inv, cv2.DIST_L2, 3))
        owner = np.argmin(np.stack(dists), axis=0)
        res = []
        for k, (key, _) in enumerate(members):
            share = m & (owner == k)
            ys, xs = np.nonzero(share)
            if not len(xs):
                continue
            sx1, sy1, sx2, sy2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            res.append((key, (share[sy1:sy2, sx1:sx2], x0 + sx1, y0 + sy1),
                        (x0 + sx1, y0 + sy1, x0 + sx2, y0 + sy2)))
        out[i] = res
    return out


def is_free_text(box, det):
    """True when the text is in no bubble (sound effects, signs, narration
    on the art) - or the detector calls it free text and no bubble holds
    most of it."""
    if not det:
        return False
    i = bubble_of(box, det)
    if i is None:
        # on no ONE bubble - but a piece the engine glued together from two
        # bubbles (p15: two speakers) is still bubble text, not art text
        return sum(_cover(box, b) for b in det["bubbles"]) < 0.5
    if any(_box_overlap(box, f) >= 0.6 for f in det["free"]) and _cover(box, det["bubbles"][i]) < 0.8:
        # a text's box reaches a few pixels past its letters, over the drawn line
        # of a small bubble; taken for free text, that line was erased with it
        one = grown({"bubbles": [det["bubbles"][i]], "units": []}, 4)["bubbles"][0]
        return _cover(box, one) < 0.8
    return False
