"""InkChange in brush calligraphy. Each letter is a few strokes with a pressure of its own; a stroke is
many bristles side by side, and each runs out of ink in its own time.
python Tools/dev/logo/brush.py <out folder>   a sheet to choose from
python Tools/dev/logo/brush.py app [A|B|C]    what the app uses: app/look/logo_*.png and app/icon.ico"""
import os, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
INK, PAPER, BLUE = (14, 18, 22), (255, 255, 255), (92, 184, 228)
K = 3.2                                              # points of a letter -> pixels while drawing

# x, y (up from the line), pressure. Down strokes heavy, up strokes light: that is the whole secret.
L = {
    "I": (150, [[(-34, 168, 5), (4, 196, 13), (50, 203, 17), (104, 194, 11), (128, 206, 3)],
                [(60, 200, 18), (58, 150, 33), (48, 80, 37), (40, 24, 34), (36, 4, 24)],
                [(-26, 6, 6), (8, 0, 17), (46, -5, 21), (96, 4, 12), (126, 20, 3)]]),
    "n": (112, [[(0, 82, 5), (14, 101, 17), (18, 72, 29), (10, 24, 30), (6, -3, 19)],
                [(12, 38, 5), (34, 82, 10), (62, 102, 21), (76, 80, 31), (68, 28, 30), (76, 1, 19), (112, 26, 3)]]),
    "k": (116, [[(8, 186, 7), (28, 211, 21), (24, 130, 32), (10, 40, 32), (4, -5, 20)],
                [(92, 104, 25), (70, 96, 19), (16, 52, 7)], [(26, 58, 9), (50, 40, 26), (82, 2, 32), (118, -16, 15), (148, -6, 3)]]),
    "C": (150, [[(128, 158, 28), (132, 188, 22), (100, 209, 13), (48, 192, 20), (8, 136, 35), (4, 68, 40), (36, 12, 33), (86, -4, 19), (146, 34, 3)]]),
    "h": (114, [[(8, 186, 7), (28, 211, 21), (24, 130, 32), (10, 40, 32), (4, -5, 20)],
                [(10, 38, 5), (34, 82, 10), (62, 102, 21), (78, 80, 31), (70, 28, 30), (78, 1, 19), (114, 26, 3)]]),
    "a": (110, [[(76, 88, 17), (50, 103, 13), (14, 76, 25), (4, 32, 32), (28, -2, 22), (58, 26, 8), (80, 84, 6)],
                [(82, 103, 13), (78, 60, 29), (72, 18, 29), (82, 0, 17), (112, 24, 3)]]),
    "g": (112, [[(78, 88, 17), (50, 103, 13), (14, 76, 25), (4, 34, 32), (28, 2, 22), (58, 28, 8), (80, 84, 6)],
                [(84, 103, 13), (80, 40, 29), (70, -36, 31), (34, -88, 23), (-16, -86, 13), (-30, -58, 7), (30, -26, 5), (112, 24, 3)]]),
    "e": (96, [[(2, 42, 4), (42, 54, 11), (70, 78, 15), (54, 104, 15), (18, 82, 25), (4, 38, 33), (28, -3, 25), (74, 12, 9), (112, 40, 2)]]),
}


def line(points, per=9.0):
    """A smooth line through the points (Catmull-Rom) -> x, y, pressure at even steps."""
    p = np.array(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1:i + 3]
        t = np.linspace(0, 1, max(6, int(np.hypot(*(c - b)[:2]) / per * 6)), endpoint=False)[:, None]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    out = np.vstack(out + [p[-2][None]])
    out[:, 2] = np.maximum(out[:, 2], .8)
    return out


def stroke(m, pts, rng, dry=.5, hairs=70, wet=1.0):
    """One pull of the brush onto the mask m. dry 0..1: how soon the ink runs out."""
    n = len(pts)
    way = np.gradient(pts[:, :2], axis=0)
    way /= np.maximum(np.hypot(way[:, 0], way[:, 1]), 1e-6)[:, None]
    side = np.stack([-way[:, 1], way[:, 0]], 1)
    gone = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts[:, :2], axis=0).T))])
    gone /= max(gone[-1], 1)
    slow = np.cumsum(rng.normal(0, 1, (hairs, n)), 1)
    slow = cv2.GaussianBlur((slow - slow.mean(1, keepdims=True)).astype(np.float32), (0, 0), max(1, n / 60), sigmaY=.8)
    slow /= np.abs(slow).max() + 1e-6
    ink = 1.25 * wet - dry * gone[None] ** 1.6 * rng.uniform(.5, 1.7, (hairs, 1)) + .38 * slow
    edge = np.abs(np.linspace(-1, 1, hairs))[:, None]
    ink -= .30 * dry * edge ** 3
    for h in range(hairs):
        o = (h + .5) / hairs - .5
        q = pts[:, :2] + side * (o * pts[:, 2:3]) + rng.normal(0, .25, 2)
        on = ink[h] > .42
        thick = np.maximum(1, np.round(pts[:, 2] / hairs * 2.3)).astype(int)
        start = None
        for i in range(n):
            if on[i] and start is None:
                start = i
            if start is not None and (not on[i] or i == n - 1 or i - start > 14):
                cv2.polylines(m, [np.round(q[start:i + 1] * 8).astype(np.int32)], False, 255, int(thick[(start + i) // 2]), cv2.LINE_AA, 3)
                start = i if on[i] else None
    for i, r in ((0, .5), (n - 1, .42)):                 # a brush sets down round
        if ink[:, i].mean() > .5:
            cv2.circle(m, tuple(np.round(pts[i, :2] * 8).astype(int)), int(pts[i, 2] * r * 8), 255, -1, cv2.LINE_AA, 3)


def word(text, rng, slant=.20, gap=4, dry=.5, scale=1.0, bold=1.0):
    """-> mask, the place of the line in it (y)"""
    k = K * scale
    W, H, base = int(sum(L[c][0] for c in text) * k + 520 * scale), int(420 * k), int(270 * k)
    m, x = np.zeros((H, W), np.uint8), 90 * scale * 1.6
    for c in text:
        width, strokes = L[c]
        for s in strokes:
            p = line([(x + (px + slant * py) * k, base - py * k, w * k * bold) for px, py, w in s])
            stroke(m, p, rng, dry)
        x += (width + gap) * k
    ys, xs = np.nonzero(m > 40)
    y0, x0 = max(0, ys.min() - 20), max(0, xs.min() - 20)
    return m[y0:ys.max() + 20, x0:xs.max() + 20], base - y0


def ring(w, h, rng, thick, dry=.75, tail=(-.30, .36)):
    """A speech bubble in one single pull of the brush: from the tip of the tail, all the way round, and back
    to the tip. tail: how far left or right of the middle and how far below it goes. -> ink, inside"""
    W, H = int(w * 1.5), int(h * 1.9)
    cx, cy = W / 2, h * .72
    t = np.linspace(np.radians(124), np.radians(124 + 332), 240)
    round_ = np.stack([cx + w / 2 * np.cos(t), cy + h / 2 * np.sin(t)], 1)
    tip = np.array([cx + tail[0] * w * 1.2, cy + h * (.5 + tail[1])])
    first, last = round_[0], round_[-1]
    away = lambda a, bend: np.stack([(1 - u) ** 2 * tip + 2 * u * (1 - u) * (tip * .42 + a * .58 + np.array([bend, 0])) + u * u * a  # noqa: E731
                                     for u in np.linspace(0, 1, 40)[:-1]])
    path = np.vstack([away(first, w * .012), round_, away(last, -w * .02)[::-1]])
    path = cv2.GaussianBlur(path.astype(np.float32), (1, 9), .01, sigmaY=2.0, borderType=cv2.BORDER_REPLICATE).astype(float)
    n = len(path)
    u = np.linspace(0, 1, n)
    press = thick * (.18 + .55 * np.clip(u / .12, 0, 1) + .40 * np.sin(np.pi * u) ** 1.2 + .20 * np.sin(2 * np.pi * u + .6)) * np.clip((1 - u) / .16, .10, 1) ** .6
    ink, inside = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    cv2.fillPoly(inside, [np.round(path).astype(np.int32)], 255, cv2.LINE_AA)
    stroke(ink, np.column_stack([path, np.maximum(press, 2)]), rng, dry, hairs=90)
    return ink, inside


def drops(shape, rng, at, n, spread, big, way=0.0):
    m = np.zeros(shape, np.uint8)
    for _ in range(n):
        d = abs(rng.normal(0, 1)) * spread
        a = way + rng.normal(0, .75)
        r = big * rng.random() ** 3.2 + 1.2
        x, y = at[0] + np.cos(a) * d, at[1] + np.sin(a) * d
        cv2.ellipse(m, (int(x * 8), int(y * 8)), (int(r * rng.uniform(1, 2.1) * 8), int(r * 8)), np.degrees(a), 0, 360, 255, -1, cv2.LINE_AA, 3)
    return m


def grow(m, r):
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


class Sheet:
    def __init__(self, w, h):
        self.a = np.zeros((h, w, 4), np.float32)

    def put(self, m, colour, x=0, y=0):
        H, W = self.a.shape[:2]
        x, y = int(x), int(y)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + m.shape[1]), min(H, y + m.shape[0])
        k = (m[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) / 255)[..., None]
        p = self.a[y0:y1, x0:x1]
        new = k + p[..., 3:] * (1 - k)
        p[..., :3] = np.where(new > 0, (np.array(colour, np.float32) * k + p[..., :3] * p[..., 3:] * (1 - k)) / np.maximum(new, 1e-6), 0)
        p[..., 3:] = new

    def image(self, h=None):
        ys, xs = np.nonzero(self.a[..., 3] > .02)
        a = self.a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        im = Image.fromarray(np.dstack([a[..., :3], a[..., 3] * 255]).clip(0, 255).astype(np.uint8), "RGBA")
        h = h or 420
        return im.resize((round(im.width * h / im.height), h), Image.LANCZOS)


def logo_a(dark):
    """Ink, as the manga was made; and Change, the new words, in the speech bubble."""
    rng = np.random.default_rng(8)
    a, ya = word("Ink", rng, dry=.60, bold=1.16, scale=1.12)
    b, yb = word("Change", rng, dry=.40, bold=1.06)
    ink, inside = ring(b.shape[1] * 1.16, b.shape[0] * 1.34, rng, 66, dry=.62, tail=(-.30, .20))
    S = Sheet(a.shape[1] + ink.shape[1] + 200, max(ink.shape[0], a.shape[0]) + 500)
    x, y = 60, 60
    rx = x + a.shape[1] - int(ink.shape[1] * (1 - 1 / 1.5) / 2) - 62
    bx, by = rx + ink.shape[1] // 2 - b.shape[1] // 2 + 6, y + int(b.shape[0] * 1.34 * .72) - b.shape[0] // 2 + 22
    S.put(inside, PAPER, rx, y), S.put(ink, BLUE, rx, y)
    S.put(b, INK, bx, by)
    c = PAPER if dark else INK
    if not dark:
        S.put(grow(a, 9), (242, 244, 244), x, by + yb - ya)
    else:
        S.put(grow(a, 9), (16, 18, 20), x, by + yb - ya)
    S.put(a, c, x, by + yb - ya)
    S.put(drops(S.a.shape[:2], rng, (x + a.shape[1] * .62, by + yb - ya + 30), 22, 105, 15, -1.0), BLUE)
    return S.image()


def logo_b(dark):
    """The other way round: Ink in the bubble, and Change runs out of it."""
    rng = np.random.default_rng(8)
    a, ya = word("Ink", rng, dry=.42, bold=1.12)
    b, yb = word("Change", rng, dry=.55, bold=1.06)
    ink, inside = ring(a.shape[1] * 1.22, a.shape[0] * 1.46, rng, 74, dry=.6, tail=(-.30, .22))
    S = Sheet(ink.shape[1] + b.shape[1] + 200, max(ink.shape[0], b.shape[0]) + 500)
    ax, ay = 40 + ink.shape[1] // 2 - a.shape[1] // 2, 40 + int(a.shape[0] * 1.46 * .72) - a.shape[0] // 2
    S.put(inside, PAPER, 40, 40), S.put(ink, BLUE, 40, 40), S.put(a, INK, ax, ay)
    bx = 40 + ink.shape[1] // 2 + int(a.shape[1] * .61) + 46
    S.put(drops(S.a.shape[:2], rng, (bx - 40, ay + 20), 24, 110, 16, -.8), BLUE)
    S.put(b, PAPER if dark else INK, bx, ay + ya - yb)
    return S.image()


def logo_c(dark):
    """Brush straight on the page; the dot of ink that falls is the bubble."""
    rng = np.random.default_rng(12)
    a, ya = word("InkChange", rng, dry=.62, bold=1.18)
    S = Sheet(a.shape[1] + 760, a.shape[0] + 700)
    ink, inside = ring(330, 250, rng, 46, dry=.4, tail=(-.34, .24))
    x, y = 60, 330
    S.put(inside, BLUE, x + a.shape[1] - 210, y - 210), S.put(ink, BLUE, x + a.shape[1] - 210, y - 210)
    c = PAPER if dark else INK
    p = line([(x + 30, y + ya + 96, 5), (x + a.shape[1] * .3, y + ya + 70, 34), (x + a.shape[1] * .6, y + ya + 84, 26), (x + a.shape[1] * .72, y + ya + 74, 4)])
    u = np.zeros(S.a.shape[:2], np.uint8)
    stroke(u, p, rng, 1.0)
    S.put(u, BLUE)
    S.put(a, c, x, y)
    S.put(drops(S.a.shape[:2], rng, (x + a.shape[1] - 250, y + 20), 22, 100, 15, 2.6), BLUE)
    return S.image()


def icon():
    rng = np.random.default_rng(5)
    a, ya = word("I", rng, dry=.12, bold=1.6, slant=.12)
    ink, inside = ring(900, 780, rng, 128, dry=.30, tail=(-.34, .16))
    S = Sheet(ink.shape[1] + 200, ink.shape[0] + 200)
    S.put(grow(ink, 10), INK, 60, 60), S.put(inside, PAPER, 60, 60), S.put(ink, BLUE, 60, 60)
    k = 560 / a.shape[0]
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    S.put(a, INK, 60 + ink.shape[1] // 2 - a.shape[1] // 2, 60 + int(780 * .72) - a.shape[0] // 2)
    im = S.image(512)
    k = max(im.size)
    sq = Image.new("RGBA", (k, k), (0, 0, 0, 0))
    sq.paste(im, ((k - im.width) // 2, (k - im.height) // 2))
    return sq.resize((256, 256), Image.LANCZOS)


LOGOS = {"A": logo_a, "B": logo_b, "C": logo_c}
if __name__ == "__main__":
    if sys.argv[1] == "app":
        f = LOGOS[(sys.argv + ["A"])[2]]
        for dark in (True, False):
            im = f(dark)
            im.resize((round(im.width * 184 / im.height), 184), Image.LANCZOS).save(os.path.join(ROOT, "app", "look", "logo_%s.png" % ("dark" if dark else "light")))
        icon().save(os.path.join(ROOT, "app", "icon.ico"), sizes=[(n, n) for n in (16, 20, 24, 32, 40, 48, 64, 128, 256)])
        raise SystemExit
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    lab = ImageFont.truetype("segoeui.ttf", 26)
    W, H = 1800, 1560
    im = Image.new("RGB", (W, H), "#15171a"); d = ImageDraw.Draw(im); d.rectangle((W // 2, 0, W, H), fill="#f2f4f4")
    for i, (n, f) in enumerate(LOGOS.items()):
        for k, dark in enumerate((True, False)):
            g = f(dark); big = g.copy(); big.thumbnail((800, 320), Image.LANCZOS); y, x = 50 + i * 470, 40 + k * W // 2
            im.paste(big, (x, y), big)
            d.rectangle((x, y + 330, x + 810, y + 406), fill="#101214" if k == 0 else "#e6eaeb")
            s = g.resize((round(g.width * 60 / g.height), 60), Image.LANCZOS); im.paste(s, (x + 18, y + 338), s)
            d.text((x + 50 + s.width, y + 350), "Translate     Pages     Options", font=lab, fill="#a6afb8" if k == 0 else "#566067")
            d.text((x, y - 42), n, font=lab, fill="#5cb8e4" if k == 0 else "#12719f")
    ic = icon()
    for j, z in enumerate((128, 64, 32, 24, 16)):
        q = ic.resize((z, z), Image.LANCZOS)
        for k in (0, 1):
            im.paste(q, (40 + k * W // 2 + sum((150, 90, 60, 50)[:j]), 1420), q)
    im.save(os.path.join(out, "brush.png"))
