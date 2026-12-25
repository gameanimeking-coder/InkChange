"""Logos drawn from our own letters: a slanted nib gives them the thick and thin of a pen, then ink, drops, bubble.
python Tools/dev/logo/logo.py <out folder>     a sheet to choose from
python Tools/dev/logo/logo.py app              what the app uses: app/look/logo_*.png and app/icon.ico"""
import os, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
INK, PAPER, BLUE, RED = (14, 18, 22), (255, 255, 255), (92, 184, 228), (222, 62, 48)
Z = 2                                                     # everything is drawn large and shrunk


def letter(ch, size, cut="Regular", nib=0.0, angle=-38, weight=1.0, slant=0.0, turn=0.0):
    """One letter as a mask. nib 0 = as in the font; 1 = strong thick and thin, like a brush pen."""
    f = ImageFont.truetype(os.path.join(ROOT, "fonts", "InkChange-%s.ttf" % cut), size)
    pad = size // 2
    x0, y0, x1, y1 = f.getbbox(ch)
    im = Image.new("L", (x1 - x0 + 2 * pad, int(size * 1.3) + 2 * pad), 0)
    ImageDraw.Draw(im).text((pad - x0, pad), ch, font=f, fill=255)
    m = (np.asarray(im) > 127).astype(np.uint8)
    if nib or weight != 1:
        s = 2 * cv2.distanceTransform(m, cv2.DIST_L2, 5).max()          # how thick the pen was
        thin = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, int(s * .62)) | 1,) * 2))
        a, b = s * (.55 + .45 * nib) * weight, s * (.55 - .36 * nib) * weight
        k = int(a) | 1
        pen = np.zeros((k + 2, k + 2), np.uint8)
        cv2.ellipse(pen, (k // 2 + 1, k // 2 + 1), (max(1, int(a / 2)), max(1, int(b / 2))), angle, 0, 360, 1, -1)
        m = cv2.dilate(thin, pen)
    M = np.float32([[1, -slant, slant * m.shape[0] * .75], [0, 1, 0]])
    m = cv2.warpAffine(m * 255, M, (int(m.shape[1] + abs(slant) * m.shape[0]), m.shape[0]), flags=cv2.INTER_LINEAR)
    if turn:
        h, w = m.shape
        m = cv2.warpAffine(m, cv2.getRotationMatrix2D((w / 2, h / 2), turn, 1), (w, h))
    return m


def word(text, size, gap=0.0, big=(), more=1.0, bounce=0, rng=None, **kw):
    """Letters side by side, as close as their ink allows."""
    out, right = np.zeros((int(size * 3.4), int(size * (len(text) + 3))), np.uint8), None
    base = int(size * 2.35)
    x = size
    for i, ch in enumerate(text):
        k = more if i in big else 1.0
        turn = rng.uniform(-bounce, bounce) if rng is not None and bounce else 0
        m = letter(ch, int(size * k), turn=turn, **kw)
        ys, xs = np.nonzero(m > 127)
        m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        y = base - m.shape[0] + (int(rng.uniform(-1, 1) * bounce * size * .012) if rng is not None else 0)
        y += int((k - 1) * size * .16)
        if right is not None:                             # shift left until the ink nearly touches
            rows = slice(y, y + m.shape[0])
            first = np.where((m > 127).any(1), (m > 127).argmax(1), 10 ** 6)
            room = (x + first) - right[rows]
            x -= int(room.min() - size * gap)
        part = out[y:y + m.shape[0], x:x + m.shape[1]]
        np.maximum(part, m[:part.shape[0], :part.shape[1]], out=part)
        ink = out > 127
        right = np.where(ink.any(1), out.shape[1] - 1 - ink[:, ::-1].argmax(1), -10 ** 6)
        x += m.shape[1]
    ys, xs = np.nonzero(out > 127)
    p = size // 3
    return np.pad(out[ys.min():ys.max() + 1, xs.min():xs.max() + 1], p)


def noise(shape, cell, rng, stretch=(1, 1)):
    h, w = shape
    n = rng.random((max(2, int(h / cell / stretch[1]) + 2), max(2, int(w / cell / stretch[0]) + 2))).astype(np.float32)
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)


def rough(m, rng, much=.16, cell=9):
    """The edge ink has on paper: not quite even."""
    soft = cv2.GaussianBlur(m, (0, 0), 3.2).astype(np.float32) / 255
    return ((soft + (noise(m.shape, cell, rng) - .5) * much * 2) > .5).astype(np.uint8) * 255


def dry(m, rng, much, angle=-14):
    """Where the brush runs dry it leaves streaks."""
    h, w = m.shape
    n = noise((h * 2, w * 2), 2.2, rng, (26, 1))
    n = cv2.warpAffine(n, cv2.getRotationMatrix2D((w, h), -angle, 1), (w * 2, h * 2))[h // 2:h // 2 + h, w // 2:w // 2 + w]
    where = noise(m.shape, 90, rng)
    return np.where((n > .74) & (where > 1 - much), 0, m).astype(np.uint8)


def drops(shape, rng, at, n, spread, big):
    m = np.zeros(shape, np.uint8)
    for _ in range(n):
        a, d = rng.uniform(0, 2 * np.pi), abs(rng.normal(0, 1)) * spread
        x, y, r = at[0] + np.cos(a) * d * 1.5, at[1] + np.sin(a) * d, max(1.0, big * rng.random() ** 3)
        cv2.ellipse(m, (int(x), int(y)), (int(r * rng.uniform(1, 1.9)) + 1, int(r) + 1), np.degrees(a), 0, 360, 255, -1)
    return m


class Sheet:
    def __init__(self, w, h):
        self.a = np.zeros((h, w, 4), np.float32)

    def put(self, m, colour, x=0, y=0):
        H, W = self.a.shape[:2]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + m.shape[1]), min(H, y + m.shape[0])
        k = (m[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) / 255)[..., None]
        p = self.a[y0:y1, x0:x1]
        new = k + p[..., 3:] * (1 - k)
        p[..., :3] = np.where(new > 0, (np.array(colour, np.float32) * k + p[..., :3] * p[..., 3:] * (1 - k)) / np.maximum(new, 1e-6), 0)
        p[..., 3:] = new

    def image(self):
        ys, xs = np.nonzero(self.a[..., 3] > .02)
        a = self.a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        im = Image.fromarray(np.dstack([a[..., :3], a[..., 3] * 255]).clip(0, 255).astype(np.uint8), "RGBA")
        return im.resize((im.width // Z, im.height // Z), Image.LANCZOS)


def grow(m, r):
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


def balloon(w, h, rng, line, tail):
    """A speech bubble as a pen draws it: the line swells and thins. -> (ink, paper)"""
    H, W = h + 260, w + 160
    t = np.linspace(0, 2 * np.pi, 720)
    c = lambda k, lo: k / 2 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** lo          # noqa: E731
    s = lambda k, lo: k / 2 * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** lo          # noqa: E731
    cx, cy = W / 2, 60 + h / 2
    out = np.stack([cx + c(w, .74), cy + s(h, .74)], 1)
    swell = line * (.75 + .55 * np.sin(t - .6) + .12 * np.sin(5 * t))
    inn = np.stack([cx + c(w, .74) * (1 - 2 * swell / w), cy + s(h, .74) * (1 - 2 * swell / h)], 1)
    ink, paper = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    (x, y), bend = tail, 26
    ax, bx = cx + x * .55 - 70, cx + x * .55 + 62
    by = cy + h * .40
    tip = (cx + x, cy + h / 2 + y)
    q = lambda p0, p1, p2: [((1 - u) ** 2 * np.array(p0) + 2 * u * (1 - u) * np.array(p1) + u * u * np.array(p2)) for u in np.linspace(0, 1, 40)]  # noqa: E731
    tail_o = q((ax, by), (ax + bend, by + h * .25), tip) + q(tip, (bx - bend * .3, by + h * .28), (bx, by))
    k = line * 1.05
    tail_i = q((ax + k, by - 14), (ax + bend + k * .9, by + h * .20), (tip[0] + (k * .5 if x < 0 else -k * .5), tip[1] - k * 2.6)) + \
        q((tip[0] + (k * .5 if x < 0 else -k * .5), tip[1] - k * 2.6), (bx - bend * .3 - k * .8, by + h * .20), (bx - k * .8, by - 14))
    for m, shapes in ((ink, (out, tail_o)), (paper, (inn, tail_i))):
        for p in shapes:
            cv2.fillPoly(m, [np.round(np.asarray(p) * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
    return ink, paper


def bubble_logo(dark=True):
    """MANGA in ink inside a bubble, TRANSLATOR said beside it."""
    rng = np.random.default_rng(5)
    a = word("MANGA", 300, gap=.035, nib=.85, weight=1.32, slant=.12, bounce=2.2, rng=rng)
    a = dry(rough(a, rng, .10), rng, .30)
    b = word("TRANSLATOR", 168, gap=.05, nib=.55, weight=1.15, slant=.12)
    ink, paper = balloon(a.shape[1] - 20, a.shape[0] + 96, rng, 17, (-250, 92))
    S = Sheet(ink.shape[1] + b.shape[1] + 200, ink.shape[0] + 200)
    x, y = 60, 40
    if dark:
        S.put(grow(ink, 3), PAPER, x, y)
    S.put(ink, INK, x, y), S.put(paper, PAPER, x, y)
    S.put(a, INK, x + (ink.shape[1] - a.shape[1]) // 2, y + 60 + 48)
    d = drops(S.a.shape[:2], rng, (x + ink.shape[1] - 96, y + 90), 26, 46, 15)
    S.put(d, BLUE)
    S.put(b, PAPER if dark else INK, x + ink.shape[1] - 78, y + 60 + (a.shape[0] + 96) // 2 - b.shape[0] // 2 + 10)
    return S.image()


def cover_logo(dark=True):
    """Like the title on a cover: big slanted letters, ink outline, a second colour behind."""
    rng = np.random.default_rng(11)
    a = word("MANGA", 330, gap=.01, big=(0,), more=1.32, nib=.8, weight=1.45, slant=.22, bounce=1.5, rng=rng)
    b = word("TRANSLATOR", 190, gap=.02, nib=.7, weight=1.3, slant=.22)
    S = Sheet(a.shape[1] + b.shape[1] + 300, a.shape[0] + 260)
    x, y = 60, 60
    bx, by = x + a.shape[1] - 150, y + a.shape[0] - b.shape[0] - 6
    both = np.zeros(S.a.shape[:2], np.uint8)
    for m, px, py in ((a, x, y), (b, bx, by)):
        np.maximum(both[py:py + m.shape[0], px:px + m.shape[1]], m, out=both[py:py + m.shape[0], px:px + m.shape[1]])
    S.put(drops(both.shape, rng, (x + 210, y + a.shape[0] - 150), 60, 120, 22), BLUE)
    S.put(np.roll(np.roll(grow(both, 15), 15, 0), 15, 1), BLUE)
    S.put(rough(grow(both, 16), rng, .10, 14), INK)
    S.put(both, PAPER)
    return S.image()


def brush_logo(dark=True):
    """One brush: letters straight on the page, the big M and the splash carry it."""
    rng = np.random.default_rng(23)
    a = word("MANGA", 320, gap=.0, big=(0,), more=1.38, nib=1.0, weight=1.5, slant=.2, bounce=2.5, rng=rng)
    a = dry(rough(a, rng, .22, 7), rng, .62)
    b = word("TRANSLATOR", 150, gap=.11, nib=.6, weight=1.0, slant=.2)
    S = Sheet(a.shape[1] + b.shape[1] + 200, a.shape[0] + 320)
    x, y = 50, 60
    h, w = 120, a.shape[1] + b.shape[1] - 210
    t = np.linspace(0, 1, 300)
    top = np.stack([t * w, 40 + 16 * np.sin(t * 2.6) - 26 * np.sin(np.pi * t) ** .6], 1)
    bot = np.stack([t[::-1] * w, 46 + 16 * np.sin(t[::-1] * 2.6) + 16 * (1 - t[::-1]) ** .5], 1)
    st = np.zeros((h, w), np.uint8)
    cv2.fillPoly(st, [np.concatenate([top, bot]).astype(np.int32)], 255, cv2.LINE_AA)
    st = dry(rough(st, rng, .3, 8), rng, .8, 0)
    S.put(st, BLUE, x + 90, y + a.shape[0] - 128)
    S.put(drops(S.a.shape[:2], rng, (x + a.shape[1] - 120, y + 170), 40, 90, 17), BLUE)
    c = PAPER if dark else INK
    S.put(a, c, x, y), S.put(b, c, x + a.shape[1] - 130, y + a.shape[0] - b.shape[0] - 62)
    return S.image()


def burst_logo(dark=True, words=True):
    """The cover letters bursting out of a speech bubble: ink and bubble in one."""
    rng = np.random.default_rng(4)
    a = word("MANGA", 330, gap=.01, big=(0,), more=1.30, nib=.8, weight=1.45, slant=.2, bounce=1.5, rng=rng)
    b = word("TRANSLATOR", 215, gap=.03, nib=.7, weight=1.28, slant=.2)
    a, b = np.pad(a, 40), np.pad(b, 40)
    ink, paper = balloon(int(a.shape[1] * .80), int(a.shape[0] * .70), rng, 20, (-240, 84))
    S = Sheet(a.shape[1] + b.shape[1] + 300, max(a.shape[0], ink.shape[0]) + 260)
    x, y = 110, 90
    bx, by = x + (a.shape[1] - ink.shape[1]) // 2 + 6, y + (a.shape[0] - ink.shape[0]) // 2 + 74
    if dark:
        S.put(grow(ink, 5), PAPER, bx, by)
    S.put(ink, INK, bx, by), S.put(paper, BLUE, bx, by)
    dots = np.zeros_like(paper)                              # the printer's dots, thinning out upwards
    for j, yy in enumerate(range(0, paper.shape[0], 21)):
        r = 8.2 * (yy / paper.shape[0]) ** 1.3
        for xx in range((j % 2) * 11, paper.shape[1], 22):
            if r > 1:
                cv2.circle(dots, (int(xx * 8), int(yy * 8)), int(r * 8), 255, -1, cv2.LINE_AA, 3)
    S.put(np.minimum(dots, paper), (62, 150, 196), bx, by)
    S.put(drops(S.a.shape[:2], rng, (bx + ink.shape[1] - 60, by + 90), 34, 62, 20), BLUE if not dark else PAPER)
    S.put(rough(grow(a, 17), rng, .10, 14), INK, x, y), S.put(a, PAPER, x, y)
    if words:
        tx, ty = x + a.shape[1] - 128, y + a.shape[0] - b.shape[0] - 34
        if dark:
            S.put(b, PAPER, tx, ty)
        else:
            S.put(b, INK, tx, ty)
    return S.image()


def icon():
    """The M of the logo in its bubble; big enough to be seen at 16 pixels."""
    rng = np.random.default_rng(4)
    m = np.pad(word("M", 620, nib=.7, weight=1.5, slant=.12), 40)
    ink, paper = balloon(980, 760, rng, 44, (-250, 120))
    S = Sheet(1240, 1240)
    x, y = (1240 - ink.shape[1]) // 2, 90
    S.put(grow(ink, 14), PAPER, x, y), S.put(ink, INK, x, y), S.put(paper, BLUE, x, y)
    mx, my = 620 - m.shape[1] // 2, y + 60 + 380 - m.shape[0] // 2
    S.put(grow(m, 34), INK, mx, my), S.put(m, PAPER, mx, my)
    im = S.image()
    k = max(im.size)
    sq = Image.new("RGBA", (k, k), (0, 0, 0, 0))
    sq.paste(im, ((k - im.width) // 2, (k - im.height) // 2))
    return sq.resize((256, 256), Image.LANCZOS)


if __name__ == "__main__":
    if sys.argv[1] == "app":
        look = os.path.join(ROOT, "app", "look")
        os.makedirs(look, exist_ok=True)
        for dark in (True, False):
            im = burst_logo(dark)
            im.resize((round(im.width * 168 / im.height), 168), Image.LANCZOS).save(os.path.join(look, "logo_%s.png" % ("dark" if dark else "light")))
        icon().save(os.path.join(ROOT, "app", "icon.ico"), sizes=[(n, n) for n in (16, 20, 24, 32, 40, 48, 64, 128, 256)])
        raise SystemExit
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    rows = []
    for name, f in (("1", bubble_logo), ("2", cover_logo), ("3", brush_logo), ("4", burst_logo)):
        for dark in (True, False):
            f(dark).save(os.path.join(out, "logo%s_%s.png" % (name, "dark" if dark else "light")))
    lab = ImageFont.truetype("segoeui.ttf", 26)
    W, H = 1800, 1980
    im = Image.new("RGB", (W, H), "#15171a"); d = ImageDraw.Draw(im); d.rectangle((W // 2, 0, W, H), fill="#f2f4f4")
    for i, n in enumerate("4231"):
        for k, t in enumerate(("dark", "light")):
            L = Image.open(os.path.join(out, "logo%s_%s.png" % (n, t))); big = L.copy(); big.thumbnail((800, 300), Image.LANCZOS)
            y = 60 + i * 480
            im.paste(big, (40 + k * W // 2, y), big)
            bar = "#101214" if k == 0 else "#e6eaeb"
            d.rectangle((40 + k * W // 2, y + 320, 850 + k * W // 2, y + 394), fill=bar)
            s = L.copy(); s = s.resize((round(L.width * 58 / L.height), 58), Image.LANCZOS)
            im.paste(s, (60 + k * W // 2, y + 328), s)
            d.text((80 + s.width + k * W // 2, y + 340), "Translate     Pages     Options", font=lab, fill="#a6afb8" if k == 0 else "#566067")
            d.text((40 + k * W // 2, y - 44), "ABCD"[i], font=lab, fill="#5cb8e4" if k == 0 else "#12719f")
    im.save(os.path.join(out, "sheet.png"))
