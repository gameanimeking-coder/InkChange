"""Builds our own comic lettering font from pen strokes (glyphs_latin.py, glyphs_more.py).
python make_font.py out.ttf [--name N] [--style S] [--stroke .138] [--width 1] [--slant 0] [--wobble .01] [--side .072]
Needs fonttools and shapely. Everything is drawn here; no other font is read.
Units while drawing: cap height = 1. --width narrows the letters, never the pen."""
import argparse, math, random, sys, types, unicodedata
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

UPM, CAP, PEN = 1000, 843, 0.138


# Strokes -----------------------------------------------------------------
class S:
    def __init__(self, pts, k=1.0, r=None, fill=False): self.p, self.k, self.r, self.fill = np.array(pts, float).reshape(-1, 2), k, r, fill
def _spline(p, closed):
    p = np.array(p, float)
    if len(p) < 3: return p
    q = np.vstack([p[-1], p, p[0], p[1]]) if closed else np.vstack([2*p[0]-p[1], p, 2*p[-1]-p[-2]]); out = []
    for a, b, c, d in zip(q, q[1:], q[2:], q[3:]):
        t = np.cumsum([0] + [max(1e-6, math.dist(u, v))**.5 for u, v in ((a, b), (b, c), (c, d))])
        for x in np.linspace(t[1], t[2], 24, endpoint=False):
            f = lambda u, v, i, j: (t[j]-x)/(t[j]-t[i])*u + (x-t[i])/(t[j]-t[i])*v
            A, B, C = f(a, b, 0, 1), f(b, c, 1, 2), f(c, d, 2, 3); out.append(f(f(A, B, 0, 2), f(B, C, 1, 3), 1, 2))
    return np.vstack(out + [p[0] if closed else p[-1]])
def line(*p):
    if len(p) == 1: p = p[0]
    out = [np.linspace(a, b, 12, endpoint=False) for a, b in zip(np.array(p, float), np.array(p, float)[1:])]
    return S(np.vstack(out + [np.array(p[-1], float)]))
def curve(*p): return S(_spline(p, False))
def loop(*p): return S(_spline(p, True))
def arc(cx, cy, rx, ry, a0, a1): t = np.radians(np.linspace(a0, a1, 60)); return S(np.c_[cx+rx*np.cos(t), cy+ry*np.sin(t)])
def dot(x, y, r): return S([(x, y)], r=r)
def blob(*p): return S(_spline(p, True), fill=True)
def thin(s, k): return S(s.p, s.k*k, s.r, s.fill)
pen = types.ModuleType("pen"); pen.__dict__.update(line=line, curve=curve, loop=loop, arc=arc, dot=dot, blob=blob, thin=thin); sys.modules["pen"] = pen
from glyphs_latin import LATIN
from glyphs_more import MORE
MORE["*"] = (.46, [line((.23, .55), (.23, .93)), line((.07, .65), (.39, .83)), line((.07, .83), (.39, .65))])
from glyphs_alive import ALIVE
DATA = {**MORE, **LATIN}
for c, (w, strokes) in ALIVE.items():              # character may not cost space: never wider than the plain letter
    room = min(w, LATIN[c][0])
    for q in strokes: q.p[:, 0] = PEN/2 + (q.p[:, 0]-PEN/2)*(room-PEN)/(w-PEN)
    DATA[c] = (room, strokes)

# Accents: strokes around x = 0, y = 0 is their lower edge
ACC = {"\u0300": [line((-.10, .17), (.07, .06))], "\u0301": [line((-.07, .06), (.10, .17))], "\u0302": [line((-.13, .06), (0, .17), (.13, .06))], "\u030c": [line((-.13, .17), (0, .06), (.13, .17))],
       "\u0303": [curve((-.17, .07), (-.09, .14), (0, .105), (.09, .07), (.17, .14))], "\u0308": [dot(-.13, .09, .56), dot(.13, .09, .56)], "\u030a": [arc(0, .13, .075, .075, 0, 360)], "\u0306": [curve((-.13, .16), (-.07, .08), (0, .06), (.07, .08), (.13, .16))]}
ROUND, OPEN = {"L": "CGOQ\u0421\u041e", "R": "BCDGOQSP\u0420\u0424\u042e"}, {"L": "AVWXYTZ\u0410\u0422\u0423\u0425", "R": "AVWXYTLKRZEF\u0410\u0422\u0423\u0425\u041a\u0413"}
KERN = {"AV": -70, "AW": -55, "AY": -75, "AT": -65, "TA": -65, "VA": -70, "WA": -55, "YA": -75, "LT": -80, "LV": -75, "LY": -80, "LO": -20, "PA": -60, "FA": -55, "TO": -30, "OT": -28, "RT": -28, "RV": -28, "RY": -30, "KO": -32,
        "OV": -25, "VO": -28, "OY": -32, "YO": -35, "OA": -25, "AO": -25, "WO": -22, "OW": -20, "TE": -8, "YE": -15, "T.": -60, "Y.": -65, "V.": -65, "P.": -70, "F.": -65, "A'": -45, "L'": -70, "T-": -45, "L-": -40, "XO": -28, "KY": -15, "RA": -8, "CO": -12, "GA": -10}


def brush(p, h, a, rnd):
    """One pen stroke as ink: a flat-tipped marker held at an angle (thick and
    thin), a firm start and a lighter lift-off, straight strokes bent a hair."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; L = d[-1]
    if L < 1e-6: return Point(*p[0]).buffer(h)
    n = max(8, int(L/.022)); u = np.linspace(0, L, n); q = np.c_[np.interp(u, d, p[:, 0]), np.interp(u, d, p[:, 1])]; t = u/L
    closed = math.dist(p[0], p[-1]) < 1e-6
    if not closed and math.dist(p[0], p[-1]) > .985*L and L > .3:       # a straight one
        v = (p[-1]-p[0])/L; q += np.outer(np.sin(np.pi*t)*a.bow*rnd.choice((-1, 1))*rnd.uniform(.5, 1)*min(1, L), (-v[1], v[0]))
    r = np.full(n, h) if closed else h*(1 + a.taper*.35*np.exp(-u/.10) - a.taper*np.exp(-(L-u)/.16))
    c, z = math.cos(math.radians(a.nibangle)), math.sin(math.radians(a.nibangle)); R = np.array([[c, z], [-z, c]]); k = np.array([1.0, 1/a.nib])
    m = (q@R.T)*k; tips = [Point(*x).buffer(y, 12) for x, y in zip(m, r)]
    g = unary_union([unary_union([i, j]).convex_hull for i, j in zip(tips, tips[1:])]); g = affinity.scale(g, 1, a.nib, origin=(0, 0))
    return affinity.rotate(g, a.nibangle, origin=(0, 0))


def build(a):
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable
    from fontTools.ttLib.tables._k_e_r_n import KernTable_format_0
    h0, h = PEN/2, a.stroke/2

    def ink(ch, second=False):
        """Shapely shape of one drawn character, and its data width."""
        w, strokes = DATA[ch]; rnd = random.Random(ord(ch)*7 + second); am = a.wobble*(1.6 if second else 1)
        f = [(rnd.uniform(2, 5), rnd.uniform(0, 6.3), rnd.uniform(2, 5), rnd.uniform(0, 6.3)) for _ in range(2)]; parts = []
        letter = ch.isalpha()
        for s in strokes:
            p = s.p.copy(); x, y = p[:, 0].copy(), p[:, 1].copy()
            sx = (max(1e-6, w*a.width - 2*h) if w > .45 else w-2*h0)/max(1e-6, w-2*h0) if w > 2*h0+.01 else 1
            nx = h + (x-h0)*sx; ny = np.where(y > .931, y + h0-h, np.where(y < .069, y + h-h0, h + (y-h0)*(1-2*h)/(1-2*h0)))
            if s.r is not None or s.fill:
                c = np.array([nx.mean(), ny.mean()]); o = np.array([x.mean(), y.mean()])
                g = Point(*c).buffer(s.r*a.stroke, 24) if s.r is not None else Polygon(np.c_[c[0]+(x-o[0])*(.5+.5*a.width), c[1]+y-o[1]]).buffer(0)
                parts.append(g); continue
            if letter and am:
                dx = sum(math.pi/6*np.sin(k*ny+q) for k, q, _, _ in f); dy = sum(math.pi/6*np.sin(k*nx+q) for _, _, k, q in f); nx = nx + am*dx; ny = ny + am*dy
            if letter or ch.isdigit() or ch in "!?&~-–—": ny = ny + a.rise*(nx - w/2)*(1 if letter else .5)
            parts.append(brush(np.c_[nx, ny], h*s.k, a, rnd))
        g = unary_union(parts)
        if letter and second: g = affinity.rotate(g, rnd.uniform(-1, 1), origin=(w/2, 0))
        if letter:                                          # exactly on the baseline, exactly cap high
            x1, y1, x2, y2 = g.bounds
            if -.08 < y1 < .08 and .90 < y2 < 1.10: g = affinity.scale(g, 1, 1/(y2-y1), origin=(0, 0)); g = affinity.translate(g, 0, -g.bounds[1])
        return g

    def marks(g, base, comb):
        x1, y1, x2, y2 = g.bounds; cx = (x1+x2)/2
        if comb == "\u0327": return unary_union([g, LineString(_spline([(cx, .02), (cx+.05, -.08), (cx+.01, -.16), (cx-.08, -.15)], False)).buffer(h*.75)])
        return unary_union([g] + [Point(cx+s.p[0, 0], 1.06+s.p[0, 1]).buffer(s.r*a.stroke*.95, 20) if s.r is not None else LineString(np.c_[cx+s.p[:, 0]*(.6+.4*a.width), 1.06+s.p[:, 1]]).buffer(h*.8, quad_segs=12) for s in ACC[comb]])

    shapes = {}; base_of = {}
    def make(ch):
        if ch in shapes: return True
        if ch in DATA: g = ink(ch); b = ch
        else:
            d = unicodedata.normalize("NFD", ch)
            up = {"ÿ": "Ÿ"}.get(ch, ch.upper())
            if len(d) == 2 and d[1] in (*ACC, "\u0327"):
                if not make(d[0]): return False
                g = marks(shapes[d[0]], d[0], d[1]); b = base_of[d[0]]
            elif len(up) == 1 and up != ch and up in DATA: g = ink(up, True); b = up
            else: return False
        shapes[ch], base_of[ch] = g, b; return True
    want = [chr(c) for c in range(0x21, 0x7F)] + [chr(c) for c in range(0xC0, 0x100)] + list("…–—‘’“”„¡¿«»·♥♡♪○☆★ŒœŸẞⅠ") + [chr(c) for c in range(0x410, 0x450)] + list("Ёё")
    absent = [c for c in want if not make(c)]
    order, cmap, glyphs, metrics = [".notdef", "space"], {32: "space", 0xA0: "space"}, {}, {}
    def outline(g):
        p = TTGlyphPen(None)
        for poly in (g.geoms if isinstance(g, MultiPolygon) else [g]):
            poly = poly.simplify(.35)
            for ring, cw in [(poly.exterior, True)] + [(r, False) for r in poly.interiors]:
                c = [(round(x), round(y)) for x, y in ring.coords[:-1]]; c = [q for i, q in enumerate(c) if q != c[i-1]]
                if len(c) < 3: continue
                if (sum(x1*y2-x2*y1 for (x1, y1), (x2, y2) in zip(c, c[1:]+c[:1])) < 0) != cw: c.reverse()
                p.moveTo(c[0]); [p.lineTo(q) for q in c[1:]]; p.closePath()
        return p.glyph()
    glyphs[".notdef"] = outline(Polygon([(60, 0), (560, 0), (560, CAP), (60, CAP)], [[(120, 60), (500, 60), (500, CAP-60), (120, CAP-60)]])); metrics[".notdef"] = (620, 60)
    glyphs["space"] = TTGlyphPen(None).glyph(); metrics["space"] = (round(.56*CAP*(.4+.6*a.width)), 0)
    for ch, g in shapes.items():
        b = base_of[ch]; k = lambda t: .75 if b in ROUND[t] else .45 if b in OPEN[t] else 1 if ch.isalpha() else .8
        g = affinity.skew(g, xs=a.slant, origin=(0, 0)); x1, _, x2, _ = g.bounds; l, r = a.side*k("L"), a.side*k("R"); n = "u%04X" % ord(ch)
        g = affinity.scale(affinity.translate(g, l-x1), CAP, CAP, origin=(0, 0)); order.append(n); cmap[ord(ch)] = n; glyphs[n] = outline(g); metrics[n] = (round((x2-x1+l+r)*CAP), round(l*CAP))
    cmap[0x2010] = cmap[0x2011] = cmap[ord("-")]
    fb = FontBuilder(UPM, isTTF=True); fb.setupGlyphOrder(order); fb.setupCharacterMap(cmap); fb.setupGlyf(glyphs); fb.setupHorizontalMetrics(metrics); fb.setupHorizontalHeader(ascent=1110, descent=-230)
    ps = (a.name+"-"+a.style).replace(" ", ""); fb.setupNameTable(dict(familyName=a.name, styleName=a.style, uniqueFontIdentifier="0.100;"+ps, fullName=a.name+" "+a.style, psName=ps, version="Version 0.100", copyright="Copyright 2026 The %s Project Authors" % a.name,
        licenseDescription="This Font Software is licensed under the SIL Open Font License, Version 1.1.", licenseInfoURL="https://openfontlicense.org"))
    fb.setupOS2(sTypoAscender=1110, sTypoDescender=-230, sTypoLineGap=0, usWinAscent=1110, usWinDescent=230, sCapHeight=CAP, sxHeight=CAP); fb.setupPost(italicAngle=-a.slant)
    t = KernTable_format_0(); t.coverage, t.version, t.apple, t.kernTable = 1, 0, False, {}
    for pair, v in KERN.items():
        for l in {pair[0], pair[0].lower()}:
            for r in {pair[1], pair[1].lower()}: t.kernTable[cmap[ord(l)], cmap[ord(r)]] = round(v*a.width)
    k = newTable("kern"); k.version, k.kernTables = 0, [t]; fb.font["kern"] = k; fb.save(a.out)
    f = TTFont(a.out); cm = f.getBestCmap(); print("%s: %d characters, missing: %s" % (a.out, len(cm), "".join(absent) or "none"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--name", default="InkChange"); p.add_argument("--style", default="Regular")
    for n, d in (("stroke", PEN), ("width", 1.0), ("slant", 0.0), ("wobble", .010), ("side", .072), ("nib", .80), ("nibangle", 35), ("taper", .22), ("bow", .022), ("rise", .045)): p.add_argument("--"+n, type=float, default=d)
    build(p.parse_args())
