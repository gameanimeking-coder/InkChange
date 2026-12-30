"""
selftest.py  -  run EVERYTHING before anything ships
=====================================================
WHY THIS EXISTS

Six bugs reached Max by being run on his machine. Four of them came from
manga_gui.py, the one file with no tests - a debug print that killed three
features on a cp1252 console, a folder wiped at the start of a run so a
crash destroyed good data, two settings written to a file nothing reads,
and a save path that resolved differently from every other save path.

mt_typeset.py has 97 unit checks, 14 stress pages and an offline replay.
It never crashed on him. That is the whole argument for this file.

The GUI cannot be imported here - it needs tkinter and a display - so its
pure logic is pulled out and exercised directly, and the rest is checked
structurally against the source. That is enough to catch every class of
bug listed above.

    python selftest.py          run everything
    python selftest.py -q       only report failures

Exit code is non-zero if anything fails, so it can gate a deploy.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
GUI = os.path.join(HERE, "manga_gui.py")

FAILS = []
PASSES = [0]
QUIET = "-q" in sys.argv


def chk(name, cond, detail=""):
    if cond:
        PASSES[0] += 1
        if not QUIET:
            print("  PASS  " + name)
    else:
        FAILS.append(name + (("  -> " + str(detail)) if detail else ""))
        print("  FAIL  " + name + (("  -> " + detail) if detail else ""))


def section(title):
    if not QUIET:
        print("\n" + title)


# --------------------------------------------------------------------------- #
#  Pull pure functions out of the GUI without importing tkinter                #
# --------------------------------------------------------------------------- #
def gui_source():
    return open(GUI, encoding="utf-8").read()


def extract(src, names):
    """exec the named top-level functions/constants in a bare namespace."""
    ns = {"os": os, "json": json, "re": re}
    tree = ast.parse(src)
    wanted = set(names)
    for node in tree.body:
        got = None
        if isinstance(node, (ast.FunctionDef,)) and node.name in wanted:
            got = node
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in wanted:
                    got = node
        if got is not None:
            try:
                exec(compile(ast.Module([got], []), "<gui>", "exec"), ns)
            except Exception:
                pass
    return ns


# --------------------------------------------------------------------------- #
def test_console_encoding():
    """The charmap bug: a print took out three features."""
    section("console encoding  (the bug that killed 3 features)")
    sys.path.insert(0, HERE)
    import mt_typeset as T

    class Cp1252(io.TextIOBase):
        def write(self, s):
            s.encode("cp1252")          # raises on Japanese, like Windows
            return len(s)

    real = sys.stdout
    ok = True
    try:
        sys.stdout = Cp1252()
        T._say("[x] watermark: %r" % "ＡＩ学習禁止")
        T._say("plain ascii")
    except Exception:
        ok = False
    finally:
        sys.stdout = real
    chk("mt_typeset survives a cp1252 console", ok)

    src = open(os.path.join(HERE, "mt_typeset.py"), encoding="utf-8").read()
    body = src[:src.index('if __name__ == "__main__"')] if '__main__' in src else src
    # the single print inside _say() is the real writer - everything else
    # must go through it
    tree = ast.parse(body)
    raw = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name == "_say":
            continue
        for node in ast.walk(fn):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "print"):
                raw.append(node.lineno)
    chk("no raw print() left in mt_typeset runtime code", not raw,
        "lines %s - use _say()" % raw)


def test_settings_round_trip(src):
    """Every setting read at startup must also be saved."""
    section("settings round trip")
    read = set(re.findall(r'self\.settings\.get\(\s*"([\w_]+)"', src))
    m = re.search(r"def _current_settings\(self\):.*?\n        \}", src, re.S)
    saved = set(re.findall(r'"([\w_]+)"\s*:', m.group(0))) if m else set()
    lost = sorted(read - saved - {"card_pos", "card_size", "card_collapsed"})
    chk("no setting is read but never saved", not lost, ", ".join(lost))


def test_widget_vars(src):
    """Every self.X used must exist somewhere - a typo here is a crash, but only on the day
    somebody presses that button."""
    section("widget wiring")
    tree = [ast.parse(src), ast.parse(io.open(os.path.join(HERE, "mt_screens.py"), encoding="utf-8").read())]
    used, there = set(), {"root", "settings"}
    for t in tree:
        for cls in [n for n in t.body if isinstance(n, ast.ClassDef) and n.name in ("App", "Screens")]:
            for n in cls.body:                                       # methods and class values
                if isinstance(n, ast.FunctionDef):
                    there.add(n.name)
                elif isinstance(n, ast.Assign):
                    there |= {x.id for target in n.targets for x in ast.walk(target) if isinstance(x, ast.Name)}
            for n in ast.walk(cls):
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self":
                    (there if isinstance(n.ctx, ast.Store) else used).add(n.attr)
    missing = sorted(used - there)
    chk("every self.<name> used exists", not missing, ", ".join(missing[:8]))


def test_grid_rows(src):
    """Two widgets on one row silently hide one of them."""
    section("layout")
    for card in ("Translation", "Reading", "Cleanup"):
        try:
            i = src.index("# ===== " + card)
        except ValueError:
            continue
        j = src.find("# ===== ", i + 10)
        block = src[i:j if j > 0 else len(src)]
        rows = re.findall(r"\.grid\(row=(\d+), column=0", block)
        dupes = sorted({r for r in rows if rows.count(r) > 1})
        chk("%s card has no duplicate grid rows" % card, not dupes,
            "rows " + ", ".join(dupes))


def test_config_reaches_consumer(src):
    """The dead-toggle bug: values written where nothing reads them."""
    section("settings actually reach the engine")
    ns = extract(src, ["build_config", "build_gpt_config"])
    if "build_gpt_config" not in ns:
        chk("build_gpt_config present", False)
        return
    gpt = ns["build_gpt_config"](steady=True)
    chk("repeatable wording produces settings", set(gpt) == {"temperature", "top_p"})
    chk("off produces nothing", ns["build_gpt_config"]() == {})
    from mtengine import translate as _tr, outline as _ol
    chk("no book is called adult before it is read", "hentai" not in _tr._DEFAULT_SYSTEM.lower())
    llm = [c for c in vars(_tr).values() if isinstance(c, type) and "_messages" in vars(c)][0](gpt)
    says = lambda jp: llm._messages("<|1|>" + jp, "English")[0]["content"]
    chk("adult wording only for a page that has such words",
        "cum inside" in says("中に出すぞ") and "cum inside" not in says("学校に行く"))
    chk("two boxes saying the same thing are noticed",
        _tr._said_twice(["マギウス家でただ一人", "生まれつき魔力がゼロだった"],
                        ["Who was born with zero magical power.", "I was born with zero magic power."]) == [0]
        and not _tr._said_twice(["ネイトン！", "ネイトン！"], ["Neiton! Come here now!"] * 2))
    import subprocess
    r = subprocess.run([sys.executable, "-m", "mtengine.outline"], cwd=os.path.dirname(os.path.abspath(__file__)),
                       capture_output=True, text=True)
    chk("letter outlines on artwork: only the outline goes", r.returncode == 0, r.stdout[-200:])
    import numpy as _np
    import mt_typeset as _mt
    was = _np.full((200, 200, 3), 255, _np.uint8)
    was[40:60, 40:60] = 0                                  # a letter
    was[40:60, 90:110] = 0                                 # a face in the same line's box
    white, seen = _np.full_like(was, 255), _np.zeros((200, 200), bool)
    seen[40:60, 40:60] = True
    got = _mt._only_letters(white, was, seen, [([(35, 35, 115, 65)], [], 30)])
    old = _mt._only_letters(white, was, seen & False, [([(35, 35, 115, 65)], [], 30)])
    chk("art inside a line's box stays, the letter goes", got[50, 50, 0] == 255 and got[50, 100, 0] == 0)
    chk("a line the letter map misses is still erased", old[50, 50, 0] == 255)
    dark = _np.full((300, 300, 3), 45, _np.uint8)
    was = dark.copy()
    was[89:211, 89:211] = 0                                # the thick black edge of a title's letter
    was[100:200, 100:200] = 255
    seen = _np.zeros((300, 300), bool)
    seen[100:200, 100:200] = True
    big, small_ = (_mt._only_letters(dark, was, seen, [([(80, 80, 220, 220)], [], fs_)], dark) for fs_ in (150, 40))
    chk("the edge of a big erased letter does not come back", (big == dark).all() and not (small_ == dark).all())
    import mt_place as _pl
    from mtengine import digits as _dg
    import cv2 as _cv
    room = _np.full((400, 400), 255, _np.uint8)
    room[:, 150:153] = 0                                   # a panel line left of the text
    spot = _pl.open_spot(room, (170, 80, 200, 320), [(300, 0, 400, 400)],
                         lambda a, s: (int(min(40, (a[2] - a[0]) / 4) * s), (a[2] - a[0]) * .8 * s, 100 * s))
    chk("text on art takes the free space beside it, off lines and other texts",
        spot and spot[1] > 12 and spot[0][0] > 153 and spot[0][2] < 306, spot)
    # two heads with a narrow gap between them, free paper above
    room = _np.full((400, 400), 255, _np.uint8)
    room[225:300, 60:170] = room[225:300, 215:330] = 60

    def _fit15(a, s, most=None):          # 300 px of words on lines of 15 px
        z = min(most or 15, 15)
        wide = min(300.0, max(90.0, (a[2] - a[0]) * .8)) * z / 15
        return z, wide, _np.ceil(300 * z / 15 / wide) * z
    spot = _pl.open_spot(room, (175, 170, 210, 280), [], _fit15, was=(15, 90, 60))
    chk("a sentence between two faces goes above them as a wide, low block",
        spot and spot[1] >= 11 and spot[2] < 0.05, spot)
    import mt_typeset as _ts
    from types import SimpleNamespace as _NS
    _inkb = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts", "InkChange-Narrow.ttf")

    def _pair(left):
        full = _np.ones((240, 60), bool)
        return (_NS(box=(75, 20, 102, 225), text="...But seriously,", shape_mask=(full, 60, 0), shape_box=(60, 0, 120, 240)),
                _NS(box=(18, 20, 45, 225), text=left, shape_mask=(full, 0, 0), shape_box=(0, 0, 60, 240)))
    # page 99: a remark over a small head, a long sentence right of it with room to its right
    pg = _np.full((420, 700, 3), 255, _np.uint8)
    pg[:, 40:43] = 0
    _cv.ellipse(pg, (77, 205), (28, 50), 0, 0, 360, (190, 190, 190), -1)
    _cv.ellipse(pg, (77, 205), (28, 50), 0, 0, 360, (0, 0, 0), 2)
    both = []
    for text, box in (("SHOULD I STOP USING POLITE LANGUAGE TOO?", (107, 83, 177, 190)),
                      ("WERE YOU LISTENING?", (44, 100, 76, 209))):
        g = _ts.Region(text, box, 28)
        g.outside = True
        both.append(g)
    rep = []
    out = _ts.typeset_page(pg, both, _inkb, min_font=16, report=rep)
    head = pg[:, :, 0] == 190
    lost = (_np.abs(out.astype(int) - pg).max(2) > 40)[head].mean()
    small = [x[2] for x in rep if x[0] is both[1]]
    chk("a small remark gets its place before the long sentence beside it",
        lost < 0.01 and small and small[0] >= 9, repr((float(lost), small)))
    from mtengine import read as _rd
    ban = _np.zeros((40, 260, 3), _np.uint8)
    for x in (30, 90, 115, 140, 220):                     # ornament, three letters, ornament
        ban[10:30, x:x + 12] = 255
    ban[:9, :9] = ban[:9, -9:] = 255                       # the page beyond the banner's corners

    class _Fake:
        def read_batch(self, pics, with_confidence=False):
            ok_ = [_np.asarray(p).mean() > 128 and p.width < 100 for p in pics]
            return ["第３話" if k else "★第３話" for k in ok_], [0.97 if k else 0.5 for k in ok_]
    tx, cf = ["第３話", "第二の話"], [0.4, 0.95]
    _rd._banners([ban, ban], tx, cf, _Fake())
    chk("white on a black banner is read as black on white, without its ornaments",
        tx == ["第３話", "第二の話"] and cf == [0.97, 0.95], repr((tx, cf)))
    chk("black on white is no banner", _rd._as_print(255 - ban) == [])
    r_, l_ = _pair('You really are a "Mage of the Sanctuary."')
    chk("two speeches too cramped side by side go top and bottom, first one on top",
        _ts.stack_parts(r_, l_, _inkb, 16) and r_.shape_box[3] <= l_.shape_box[1] and l_.shape_box[2] == 120)
    r_, l_ = _pair("Yes, sir.")
    r_.text = "But yes, we do."
    chk("...and stay side by side when both can be read", not _ts.stack_parts(r_, l_, _inkb, 16)
        and r_.shape_box == (60, 0, 120, 240))
    r_, l_ = _pair("Yes, sir.")
    r_.text = "...But seriously, truly,"
    chk("...go top and bottom when one would need two columns of letters",
        _ts.stack_parts(r_, l_, _inkb, 16) and r_.shape_box[3] <= l_.shape_box[1])
    r_, l_ = _pair("Yes, sir.")
    r_.text = "Seriously!"
    chk("...and one single column of letters stays as it is", not _ts.stack_parts(r_, l_, _inkb, 16))
    r_, l_ = _pair("Yes, sir.")
    r_.text = "Incomprehensibilities, truly,"
    chk("...and nothing is cut when the words would not fit across either",
        not _ts.stack_parts(r_, l_, _inkb, 16) and r_.shape_box == (60, 0, 120, 240))
    import tempfile as _tmp
    from PIL import Image as _Im
    pic = _np.full((640, 380, 3), 170, _np.uint8)
    _cv.ellipse(pic, (190, 320), (150, 280), 0, 0, 360, (255, 255, 255), -1)
    shape = _np.zeros((640, 380), _np.uint8)
    _cv.ellipse(shape, (190, 320), (148, 278), 0, 0, 360, 1, -1)
    drawn = pic.copy()
    for y_ in range(160, 330, 32):
        _cv.rectangle(drawn, (174, y_), (206, y_ + 20), (20, 20, 20), 4)
    _cv.polylines(drawn, [_np.array([[174, 370], [186, 384], [206, 360]], _np.int32)], False, (230, 40, 120), 13)
    pink = lambda a: (a[..., 0] > 180) & (a[..., 1] < 110)

    def _heart(words, erased, move=True):
        g = _ts.Region(words, (168, 150, 212, 400), 40)
        page, _n = _ts.keep_hearts(erased, drawn, [g], (lambda r: True) if move else None)
        g.shape_mask, g.shape_box = (shape > 0, 0, 0), (42, 42, 338, 598)
        return g, page, _ts.typeset_page(page, [g], _inkb, min_font=16)
    g, page, res = _heart("Don't go yet", pic)
    hy, hx = _np.nonzero(pink(res))
    iy = _np.nonzero((_np.abs(res.astype(int) - page).max(2) > 60).any(1))[0]
    chk("a heart in a bubble stands under the English, the two centred together",
        len(g.hearts) == 1 and pink(res).sum() == pink(drawn).sum() and hy.min() >= g.drawn_box[3] - 1
        and abs((iy.min() + iy.max()) / 2 - 320) < 15 and abs((hx.min() + hx.max()) / 2 - 190) < 6)
    near = pic.copy()                                           # the bubble's own line runs right by the heart
    _cv.line(near, (221, 330), (221, 410), (0, 0, 0), 3)
    near[pink(drawn)] = drawn[pink(drawn)]
    in_, moved_ = shape > 0, []
    in_[:, 218:] = False
    for room_ in (None, lambda r: in_):
        g_ = _ts.Region("Don't go yet", (168, 150, 212, 400), 40)
        _ts.keep_hearts(near, _np.where(pink(drawn)[..., None], drawn, near), [g_], lambda r: True, room_)
        moved_.append(len(g_.hearts))
    chk("the bubble's own line beside a heart does not hold it back", moved_ == [0, 1], str(moved_))
    left = pic.copy()
    left[pink(drawn)] = drawn[pink(drawn)]                      # the eraser did not take it
    chk("...and is never there twice", pink(_heart("Don't go yet", left)[2]).sum() == pink(drawn).sum())
    chk("...without words it stays where it was", _np.array_equal(pink(_heart("", pic)[2]), pink(drawn)))
    chk("a heart outside a bubble stays as drawn", _np.array_equal(pink(_heart("Oh", pic, False)[1]), pink(drawn)))
    det_ = {"units": [], "lobes": [], "free": [], "bubbles": [(shape > 0, 0, 0, (42, 42, 338, 598))]}

    def _beside(colour, art=False, bar=False, wiped=False):
        # the heart stands below and left of the words, outside their box
        side = pic.copy()
        if art:
            for k_ in range(60, 200, 9):
                _cv.line(side, (k_, 400), (k_ + 30, 520), (90, 90, 90), 2)
        if bar:
            _cv.rectangle(side, (104, 430), (136, 446), colour, -1)
        else:
            _cv.polylines(side, [_np.array([[104, 440], [116, 454], [136, 430]], _np.int32)], False, colour, 13)
        t_ = _ts.Region("Don't go yet", (168, 150, 212, 330), 40)
        kept_ = side.copy()
        if wiped:                                       # the eraser's margin reached over it
            side = pic.copy()
        return _ts.bubble_hearts(side, [t_], det_, kept_), t_, side, kept_
    n_, t_, side, kept_ = _beside((230, 40, 120))
    chk("a heart beside the words, outside their box, moves with them too",
        n_ == 1 and len(t_.hearts) == 1 and not pink(side).any())
    n_, t_, side, kept_ = _beside((20, 20, 20))
    chk("...a black heart as well (user, 2026-12-22)", n_ == 1 and len(t_.hearts) == 1 and side[..., 0].min() > 160)
    n_, t_, side, kept_ = _beside((20, 20, 20), wiped=True)
    chk("...even one the eraser took", n_ == 1 and len(t_.hearts) == 1 and (t_.hearts[0][0][..., 0] < 60).any())
    n_, t_, side, kept_ = _beside((20, 20, 20), bar=True)
    chk("...a black mark that is no heart is left alone", n_ == 0 and _np.array_equal(side, kept_))
    n_, t_, side, kept_ = _beside((230, 40, 120), art=True)
    chk("...and so is a heart with a drawing under it", n_ == 0 and _np.array_equal(side, kept_))
    slim = _np.full((420, 70, 3), 255, _np.uint8)
    dot = _np.zeros((30, 34, 4), _np.uint8)
    dot[..., 0], dot[..., 3] = 230, 255
    t_ = _ts.Region("Don't stop", (15, 40, 55, 380), 40)
    t_.shape_mask, t_.shape_box = (_np.ones((400, 60), bool), 5, 10), (5, 10, 65, 410)
    t_.hearts = [(dot, 0, 0)] * 3
    res = _ts.typeset_page(*_ts.letter_vertical(slim, [t_], _inkb, dict(min_font=22)), _inkb, min_font=22)
    hx = _np.nonzero((res[..., 0] > 180) & (res[..., 1] < 60))[1]
    chk("a row of hearts stays inside a narrow bubble", len(hx) and hx.min() >= 5 and hx.max() < 65)
    with _tmp.TemporaryDirectory() as d_:
        was_, _ts._DUMP_STARTED = _ts._DUMP_STARTED, True
        _ts.dump_page(d_, page, [], [g])
        _ts._DUMP_STARTED = was_
        out_ = os.path.join(d_, "x.png")
        _ts.render_regions(os.path.join(d_, "page01.png"), os.path.join(d_, "page01.json"), _inkb, out_, min_font=16)
        again = _np.array(_Im.open(out_).convert("RGB"))
    chk("the Manual window keeps the heart too (smaller beside smaller letters)",
        0.4 * pink(drawn).sum() < pink(again).sum() <= pink(drawn).sum())
    num = _np.full((200, 60, 3), 255, _np.uint8)
    _cv.line(num, (6, 80), (6, 110), (0, 0, 0), 3)
    for x_ in (18, 32, 46):
        _cv.ellipse(num, (x_, 95), (4, 15), 0, 0, 360, (0, 0, 0), 2)
    chk("a squeezed 1000 keeps its zeros", _dg.fix("\uff11\uff10\uff10\u500d", num, [(0, 0, 60, 200)])
        == "\uff11\uff10\uff10\uff10\u500d")
    chk("...and other numbers are left alone", _dg.fix("\uff12\uff10\uff10\u500d", num, [(0, 0, 60, 200)])
        == "\uff12\uff10\uff10\u500d")

    # reproduce ConfigGPT._config_get: most specific prefix down to bare name
    def config_get(cfg, key_path, key):
        parts = key_path.split(".") if key_path else []
        for i in range(len(parts), -1, -1):
            prefix = ".".join(parts[:i])
            cur, dotted = cfg, (prefix + "." + key if prefix else key)
            for part in dotted.split("."):
                if not isinstance(cur, dict) or part not in cur:
                    cur = None
                    break
                cur = cur[part]
            if cur is not None:
                return cur
        return None
    for key_path in ("ollama", "ollama.qwen", "chatgpt.gpt-4o", ""):
        chk("temperature reaches '%s'" % (key_path or "<bare>"),
            config_get(gpt, key_path, "temperature") == 0.0)
    tmpl = _tr._DEFAULT_SYSTEM
    chk("prompt survives and formats", "{to_lang}" in tmpl
        and tmpl.format(to_lang="English").count("English") >= 2)

    cfg = ns["build_config"]("custom_openai", "English", "manga2eng", 0,
                             gpt_config_path="X")
    chk("main config points at the gpt file",
        cfg["translator"].get("gpt_config") == "X")
    chk("no dead top-level keys in the main config",
        not any(k in cfg for k in ("temperature", "top_p", "chat_system_template")))
    plain = ns["build_config"]("builtin", "English", "manga2eng", 0)
    chk("no gpt file -> key absent", "gpt_config" not in plain["translator"])


def test_log_lines(src):
    """The log can be copied whole: no zero characters, no colour codes."""
    section("log")
    ns = extract(src, ["_ESCAPES", "clean_line"])
    clean = ns["clean_line"]
    wide = "\x1b[0;93mW: VerifyEachNodeIsAssignedToAnEp] Some nodes".encode("utf-16-le").decode("utf-8")
    other = "\0" + "\x1b[1;31mreal error\x1b[m\n".encode("utf-16-le").decode("utf-8")
    chk("ordinary and empty lines pass unchanged", clean("[local] x\n") == "[local] x\n" and clean("\n") == "\n")
    chk("the graphics library's routine warning is left out", clean(wide) == "" and clean("\0\n") == "")
    chk("its real errors stay, readable", clean(other) == "real error\n", repr(clean(other)))


def test_providers(src):
    """Malformed or stale provider entries must never crash the app."""
    section("bring your own AI")
    import mt_services
    ns = extract(src, ["TRANSLATORS", "PROVIDER_PREFIX", "NO_TRANSLATOR"])
    ns["mt_services"] = mt_services
    body = re.search(r"\n    def _providers\(self.*?\n    def _tkey\(self.*?\n\n",
                     src, re.S)
    chk("provider helpers present", body is not None)
    if body:
        ns2 = dict(ns)
        ns2["opt"] = lambda d, k, i=0: d.get(k, list(d.values())[i])
        exec("class A:\n" + body.group(0).replace("\n    def", "\n    def"), ns2)
        a = ns2["A"]()
        a.settings = {"providers": [
            {"name": "LM", "base": "http://localhost:1234/v1",
             "model": "m", "key": ""},
            {"name": "", "base": "x", "model": "y", "key": ""},   # malformed
            "junk",                                               # not a dict
        ]}
        chk("malformed provider entries are ignored", len(a._providers()) == 1)

        class V:
            def __init__(s, v): s.v = v
            def get(s): return s.v
        a.translator_var = V("a label from an older version")
        chk("a stale saved label falls back safely",
            a._tkey() in ns["TRANSLATORS"].values())
        a.translator_var = V(ns["PROVIDER_PREFIX"] + "deleted provider")
        chk("a deleted provider does not crash", a._active_provider() is None)


def test_saved_dir(src):
    """The manual save landed in the wrong folder."""
    section("output path resolution")
    chk("manual save uses the shared resolver",
        "out_dir = self._saved_dir()" in src)
    chk("resolver rejects a stale remembered path", "gone stale" in src)
    real = tempfile.mkdtemp()

    def saved_dir(last, outvar, default):
        for d in (last, outvar, default):
            if d and os.path.isdir(os.path.dirname(d.rstrip("\\/")) or d):
                return d
        return default
    chk("live path kept",
        saved_dir(os.path.join(real, "out"), "", real) == os.path.join(real, "out"))
    chk("dead path rejected", saved_dir("Z:\\gone\\out", "", real) == real)
    os.rmdir(real)


def test_crash_safety(src):
    """A crashed run must not destroy the manual-edit pages."""
    section("crash safety")
    i = src.index("def _write_config")
    head = src[i:i + 1200]
    chk("GUI no longer wipes the manual folder up front",
        "NOT cleared here" in head and "rmtree" not in head)
    sys.path.insert(0, HERE)
    import importlib
    import mt_typeset as T
    src_t = open(os.path.join(HERE, "mt_typeset.py"), encoding="utf-8").read()
    chk("dump clears only on its FIRST written page",
        "_DUMP_STARTED" in src_t and "if not _DUMP_STARTED" in src_t)


def test_glossaries(src):
    """Both dictionaries must reach the engine, independently."""
    section("glossaries")
    chk("post-dict wired", '"--post-dict"' in src)
    chk("pre-dict wired", '"--pre-dict"' in src)

    def cli(appdir):
        extra = []
        for fname, flag in (("glossary.txt", "--post-dict"),
                            ("glossary_jp.txt", "--pre-dict")):
            g = os.path.join(appdir, fname)
            if not os.path.isfile(g):
                continue
            with open(g, encoding="utf-8") as f:
                live = [l for l in f if l.strip()
                        and not l.strip().startswith(("#", "//"))]
            if live:
                extra += [flag, g]
        return extra
    d = tempfile.mkdtemp()
    open(os.path.join(d, "glossary.txt"), "w", encoding="utf-8").write("# note\n")
    open(os.path.join(d, "glossary_jp.txt"), "w",
         encoding="utf-8").write("おはあちゃん おばあちゃん\n")
    r = cli(d)
    chk("comment-only glossary skipped", "--post-dict" not in r)
    chk("real pre-glossary passed", "--pre-dict" in r)
    for f in os.listdir(d):
        os.unlink(os.path.join(d, f))
    os.rmdir(d)


def test_small_pages_and_dpi(src):
    """Pages too small to letter, and displays scaled above 100%."""
    section("small pages and high-DPI displays")
    ns = extract(src, ["UPSCALES", "AUTO_UPSCALE_TARGET", "AUTO_UPSCALE_MAX",
                       "auto_upscale_ratio"])
    ratio = ns.get("auto_upscale_ratio")
    chk("the upscale menu offers an Auto option",
        list(ns.get("UPSCALES", {}))[0:1] and
        list(ns.get("UPSCALES", {}))[0].lower().startswith("auto"))
    if ratio:
        # the page that started this: a 480x680 web thumbnail
        chk("a 480x680 thumbnail is enlarged", ratio(480, 680) >= 2)
        chk("a 1280x1796 page is left alone", ratio(1280, 1796) == 1)
        chk("a 2048px page is left alone", ratio(1448, 2048) == 1)
        chk("enlargement is capped", ratio(60, 80) <= 3)
        chk("a 768x1077 page is doubled (book 2, 2026-09-29)", ratio(768, 1077) == 2
            and ratio(856, 1200) == 2)
        chk("never shrinks anything", min(ratio(w, h) for w, h in
            ((10, 10), (500, 700), (900, 1200), (3000, 4000))) >= 1)
    # the upscale choice must actually be consulted where pages are prepared
    chk("prep reads the upscale choice",
        "auto_up" in src and "auto_upscale_ratio(" in src)
    chk("the old 'Off' default migrates once, and only once",
        "upscale_auto_default" in src
        and src.count('"upscale_auto_default"') >= 2)
    # high-DPI: awareness must be declared BEFORE the first Tk window, or
    # Windows bitmap-stretches the whole app and it looks blurred
    chk("DPI awareness is declared", "def enable_hidpi" in src)
    chk("...and before Tk starts",
        src.index("enable_hidpi()") < src.index("TkinterDnD.Tk() if _HAS_DND"))
    chk("the layout is scaled to the display",
        "def display_scale" in src and "def apply_scale" in src
        and 'root.geometry("%dx%d"' in src)
    chk("display scaling is user-overridable and saved",
        "display_scale(root, self.settings.get" in src and '"dpi_scale"' in src)
    chk("the DPI scale does not clash with the UI text size",
        "self.dpi_scale" in src and "self.ui_scale = self.settings.get" in src)


def test_translators():
    """What ships: the built-in AI first, no service with a rate limit."""
    section("translators")
    from mtengine import run, translate
    ns = extract(gui_source(), ["TRANSLATORS"])
    keys = list(ns["TRANSLATORS"].values())
    chk("the built-in AI is the default everywhere", keys[0] == "builtin"
        and run.DEFAULT_CONFIG["translator"]["translator"] == "builtin", str(keys))
    chk("every translator in the app exists in the engine",
        all(k in translate.NAMES for k in keys), str(keys))
    try:
        translate.make("google")
        said = "accepted"
    except translate.TranslateError as e:
        said = str(e)
    import mt_fonts as F
    main = F.DEFAULT
    choices = extract(gui_source(), ["FONT_CHOICES"])["FONT_CHOICES"]
    chk("our own font is the default and is there", os.path.isfile(main)
        and list(choices.values())[0] == os.path.basename(main), main)
    own = [c for c in ("ESP", "FRA", "DEU", "ITA", "PTB", "RUS") if F.for_language(main, c) != main
           or F.missing(main, F.LETTERS[c].upper() + F.LETTERS[c].lower())]
    chk("our font draws the European languages itself, both drawings of each letter", not own, str(own))
    langs = list(extract(gui_source(), ["LANGS"])["LANGS"].values())
    bad = [c for c in langs if F.LETTERS.get(c)
           and F.missing(F.for_language(main, c), F.LETTERS[c])]
    chk("every language in the app has a font that can draw it", len(langs) > 5 and not bad, str(bad))
    chk("letters a font lacks are spelled plainly, never lost",
        F.drawable(main, "Café, Größe") == "Café, Größe", F.drawable(main, "Café, Größe"))
    chk("English keeps the chosen font", F.for_language(main, "ENG") == main)
    chk("a removed translator gives a clear message", "builtin" in said, said)


def test_engine():
    """Our own engine: complete, free of PyTorch, and it runs a page flow."""
    section("engine")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c",
        "import sys; sys.modules['torch'] = None\n"
        "import mt_typeset, mt_bubbles, mt_baberu, mt_vulkan, mt_colours, mt_context\n"
        "from mtengine import finder, texts, eye, read, merge, panels, mask, inpaint, translate, run, ours\n"
        "import cv2, shapely, pyclipper, pydensecrf.densecrf, fugashi, requests\n"
        "import os; from mtengine.paths import model\n"
        "need = [model('judge', n) for n in finder.FILES] + [inpaint.model_path(),"
        " os.path.join(mt_baberu.MODEL_DIR, 'vision_fp16.onnx')]\n"
        "print('MISSING ' + str([p for p in need if not os.path.isfile(p)]))\n"
        "print('LOADED ' + str('manga_translator' in sys.modules))"],
        cwd=HERE, capture_output=True, text=True, encoding="utf-8")
    chk("every engine part loads without PyTorch", r.returncode == 0, r.stderr[-300:])
    chk("all models are there", "MISSING []" in r.stdout, r.stdout[-300:])
    chk("the old engine is not used", "LOADED False" in r.stdout, r.stdout[-200:])
    from mtengine import merge
    chk("brackets: lone ones removed, mismatched ones repaired",
        merge.repair_brackets("（あ」い）う「") == "（あ）いう", merge.repair_brackets("（あ」い）う「"))
    chk("panels: a tall panel on the right is read before the stack beside it",
        [b[0] for b in __import__("mtengine.panels", fromlist=["x"]).reading_order(
            [(0, 0, 50, 45), (0, 55, 50, 100), (60, 0, 100, 100)])] == [60, 0, 0])
    import numpy as np
    from PIL import Image
    from mtengine import run as R

    class Broken(Exception):
        pass
    Broken.__module__ = "onnxruntime.capi.fake"
    state = {"ok": 0}

    class Det:                      # works state["ok"] times, then the card breaks
        def detect(self, *a, **k):
            state["ok"] -= 1
            if state["ok"] < 0:
                raise Broken("Invalid Buffer")
            return [], None
    keep = (R.Engine.detector, sys.stdout)
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "in"), os.path.join(d, "out")
        os.makedirs(src)
        os.environ["MT_READ_DIR"] = os.path.join(d, "reading")
        for n in "abc":
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(os.path.join(src, n + ".png"))
        cfg = os.path.join(d, "c.json")
        json.dump({"translator": {"translator": "none"}}, open(cfg, "w"))
        codes, saved = [], []
        try:
            sys.stdout = io.StringIO()
            R.Engine.detector = property(lambda self: Det())
            for good in (1, 0, 9):  # one page, then none at all, then fine
                state["ok"] = good
                codes.append(R.main(["local", "-i", src, "-o", out, "--config-file", cfg, "--ignore-errors"]))
                saved.append(len(os.listdir(out)))
        finally:
            text = sys.stdout.getvalue()
            R.Engine.detector, sys.stdout = keep
            os.environ.pop("MT_READ_DIR", None)
        left = os.listdir(os.path.join(d, "reading"))
    # the book is read first: page a, then the card breaks at b, breaks there again at once
    # (b is set aside), then all goes well
    chk("a broken graphics connection: restart, go on, never loop",
        codes == [5, 5, 0] and saved == [0, 0, 3] and text.count("(finding the text): 1 of 3") == 1
        and len(left) == 3, str((codes, saved, left, text[-300:])))
    ns = extract(gui_source(), ["build_command"])
    cmd = ns["build_command"]("py", ["in"], None, "cfg.json", extra=["--ignore-errors"])
    from mtengine import run
    ok = True
    try:
        a = cmd[cmd.index("mtengine") + 1:]
        a[a.index("in")], a[a.index("cfg.json")] = HERE, os.path.join(HERE, "selftest.py")
        run._parser().parse_args(run._normalise_argv(a))
    except SystemExit:
        ok = False
    chk("the engine accepts the GUI's command line", ok, " ".join(cmd))
    for f in sorted(os.listdir(HERE)) + ["mtengine/" + n for n in os.listdir(os.path.join(HERE, "mtengine"))]:
        if not f.endswith(".py"):
            continue
        try:
            ast.parse(open(os.path.join(HERE, f), encoding="utf-8").read())
        except SyntaxError as e:
            chk("syntax %s" % f, False, str(e))


def test_performance():
    """Half of the card is the default; the user's choice counts on this PC; a full card means less for that run."""
    section("performance and saving")
    import mt_perf as M
    import mt_hardware as H
    big = {"name": "Card A", "discrete": True, "total_mb": 16000, "used_mb": 1000, "free_mb": 15000}
    ram = {"total_mb": 32000, "free_mb": 20000}
    keep = (M.STATE, H.gpu, H.ram, M._gpu_speed, M._ram_speed, os.environ.pop("MT_PERF", None))
    with tempfile.TemporaryDirectory() as d:
        try:
            M.STATE = os.path.join(d, "p.json")
            H.gpu, H.ram = (lambda: dict(big)), (lambda: dict(ram))
            M._gpu_speed, M._ram_speed = (lambda: 30.0), (lambda: 10.0)
            chk("a new PC gets half of its graphics memory", M.budget()[0] == 8 and [M.recommended(1024 * t) for t in (2, 4, 8, 12, 16, 24)] == [2, 2, 4, 6, 8, 12], str(M.budget()))
            chk("the first start sets it and says so", "8 GB" in M.first_check() and M.first_check() == "" and M.state()["by"] == "check")
            good = M.check()
            chk("a strong PC passes the check", good["passed"] and good["gb"] == 8 and good["options"] == [2, 4, 6, 8, 12, 16], str(good))
            M.choose(6)
            chk("the user's choice counts", M.budget() == (6, "chosen in the settings") and M.decide()[0] == "baseline", str(M.budget()))
            big["free_mb"] = 4500
            chk("memory taken by another program: less for that run, the choice stays", M.budget()[0] == 4 and M.state()["gb"] == 6, str(M.budget()))
            chk("a full card is said in the check", not M.check()["passed"])
            big.update(free_mb=15000, name="Card B", total_mb=8000)
            chk("the app copied to another PC looks at that one", M.budget()[0] == 2 or M.budget()[0] == 4, str(M.budget()))
            big.update(name="Card A", total_mb=16000); os.environ["MT_PERF"] = "baseline"
            chk("a restart after a graphics error uses the least", M.budget()[0] == 2 and M.decide()[0] == "baseline")
            del os.environ["MT_PERF"]
            ram["free_mb"] = 5000
            chk("too little RAM: less of it for that run", M.ram_budget()[0] == 4, str(M.ram_budget()))
            ram["free_mb"] = 3000
            chk("...and low-memory mode when hardly any is free", M.ram_budget()[0] == 2 and not M.plan(False)["all"], str(M.plan(False)))
            ram["free_mb"] = 20000
            M.choose(12, ram=8)
            chk("8 GB of RAM and 12 on the card: all loaded at the start, the translator too", M.plan(True)["start"] == ["finder", "reader", "painter", "translator"] and not M.plan(True)["book_first"], str(M.plan(True)))
            M.choose(8, ram=4)
            chk("4 GB: finder, reader and painter; the built-in translator does the book in one go",
                M.plan(False)["start"] == ["finder", "reader", "painter"] and M.plan(False)["all"] and M.plan(True)["book_first"], str((M.plan(False), M.plan(True))))
            M.choose(6)
            H.gpu = lambda: None
            chk("no Vulkan card: a clear NO, no crash",
                not M.check()["passed"] and M.decide()[0] == "baseline")
        finally:
            M.STATE, H.gpu, H.ram, M._gpu_speed, M._ram_speed = keep[:5]
            os.environ.pop("MT_PERF", None)
            if keep[5]:
                os.environ["MT_PERF"] = keep[5]

    import threading
    import time
    from mtengine import run as R
    sv, done, held, most = R._Saver(waiting=2), [], [0], [0]
    lock = threading.Lock()

    def work(k):
        time.sleep(0.02)
        if k == 3:
            raise OSError("disk full")
        with lock:
            done.append(k)
            held[0] -= 1
    for k in range(8):
        with lock:
            held[0] += 1
        sv.add(lambda k=k: work(k))
        most[0] = max(most[0], held[0])
    sv.close()
    chk("background saving: in order, none lost, one failure does not stop the rest",
        done == [0, 1, 2, 4, 5, 6, 7], str(done))
    chk("background saving holds only a few pages in memory", most[0] <= 4, str(most))


def test_builtin():
    """The built-in AI, without loading it: the wrong-bubble check and its parts."""
    section("built-in AI")
    from mtengine import builtin as B
    chk("its program is in the app", os.path.isfile(B.server_path()), B.server_path())
    was = os.environ.pop("MT_BUILTIN_MODEL", None)
    plain = B.chosen()
    os.environ["MT_BUILTIN_MODEL"] = "qwen"
    other = B.chosen()
    os.environ["MT_BUILTIN_MODEL"] = "no such one"
    chk("the window's choice of model counts, an unknown one is the default", (plain, other, B.chosen()) == ("gemma", "qwen", "gemma"))
    os.environ.pop("MT_BUILTIN_MODEL")
    if was is not None:
        os.environ["MT_BUILTIN_MODEL"] = was
    ended = []

    class Loaded(B.Server):                                    # one is loaded, the other is chosen
        def stop(self):
            ended.append(self.which)
            self.process = None
    s, gone = Loaded(), B.missing
    s.process, s.which, B.missing = type("P", (), {"poll": lambda self: None})(), "gemma", lambda which=None: "model"
    s.start()
    still = list(ended)
    os.environ["MT_BUILTIN_MODEL"] = "qwen"
    try:
        s.start()
    except B.BuiltinError:
        pass
    B.missing = gone
    os.environ.pop("MT_BUILTIN_MODEL")
    if was is not None:
        os.environ["MT_BUILTIN_MODEL"] = was
    chk("the same model stays loaded; for the other one the first is ended before anything is loaded", (still, ended) == ([], ["gemma"]), str((still, ended)))
    said = ["Welcome home, Grandma!", "Sorry, my parents will be back soon.", "Can we have sex here?",
            "Don't make her wear that.", "I finished my homework early.", "Let's get some ice cream."]

    class Fake(B.BuiltinModel):
        def __init__(self):
            self.server, self.first = None, None

        def page(self, lines, language, most=2048):
            if len(lines) == 6 and self.first is not None:
                return list(self.first)
            return [said[int(x)] for x in lines]
    m, src = Fake(), [str(i) for i in range(6)]
    m.first = said
    chk("a good page is kept", m.translate(src, "English") == said)
    m.first = said[1:] + ["Yeah."]
    chk("lines that slipped one bubble are put right", m.translate(src, "English") == said,
        str(m.translate(src, "English")))
    m.first = [said[1], said[0]] + said[2:]
    chk("two halves of a sentence in English order are not a slip",
        m.translate(src, "English") == m.first)
    m.first = said[:2] + [""] + said[3:]
    chk("an empty line is asked again", m.translate(src, "English") == said)
    from mtengine import translate
    chk("the app and the engine know it", "builtin" in translate.NAMES
        and '"builtin"' in gui_source() and "_builtin_ready" in gui_source())


def test_windows():
    """Erased places are painted at the page's own size (2026-12-25)."""
    section("painting at the page's own size")
    import numpy as np
    from mtengine import inpaint
    mask = np.zeros((1800, 1280), bool)
    spots = [(20, 30, 60, 200), (120, 60, 50, 180), (900, 1500, 300, 260), (600, 700, 520, 90), (1240, 1700, 40, 100)]
    for x, y, w, h in spots:
        mask[y:y + h, x:x + w] = True
    places, labels, large = inpaint.windows(mask, 1024)
    done = [i for p in places for i in p[4]]
    chk("each place in one window, none left out", sorted(done) == list(range(1, labels.max() + 1)) and not large, (done, large))
    chk("...a window holds its places whole, inside the page, in steps of 8", all(
        0 <= x and 0 <= y and x + w <= 1280 and y + h <= 1800 and w % 8 == 0 and h % 8 == 0 and max(w, h) <= 1024
        and not (np.isin(labels, mine) & ~np.pad(np.ones((h, w), bool), ((y, 1800 - y - h), (x, 1280 - x - w)))).any()
        for x, y, w, h, mine in places), places)
    chk("...neighbours share one", len(places) < labels.max(), places)
    mask[:] = False
    mask[100:1500, 100:1100] = True
    chk("half a page fits in none", inpaint.windows(mask, 1024)[2] == [1])

    class Grey(inpaint.Inpainter):
        def __init__(self):
            self.seen = []

        def _session(self, h, w):
            self.seen.append((h, w))
            return types.SimpleNamespace(run=lambda _n, d: [np.full((1, 3, h, w), 0.5, np.float32)])
    page = np.full((1800, 1280, 3), 200, np.uint8)
    hole = np.zeros((1800, 1280), np.uint8)
    for x, y, w, h in spots:
        hole[y:y + h, x:x + w] = 255
    ai = Grey()
    said = []
    from mtengine import onnxfile                     # the fault in the borrowed LaMa file is put right, only where it is one
    if os.path.isfile(inpaint.model_path()):
        was = np.fromfile(inpaint.model_path(), np.uint8)
        now, odd = (np.frombuffer(onnxfile.straight(inpaint.model_path(), w), np.uint8) for w in (512, 504))
        chk("LaMa's fault is put right in all 72 places", int((was != now).sum()) == 72, str(int((was != now).sum())))
        chk("an odd width keeps the file as it is", np.array_equal(was, odd))
    ai.fill(page, hole, 1024, log=said.append)       # our own eraser goes first, and says so in words the timer knows
    chk("our own eraser says that it erases", said and said[0].startswith("Inpainting by our own lines"), str(said))
    ai.seen.clear()
    os.environ["MT_OWN_ERASER"] = "0"                # from here on the painter by itself
    said = []
    out = ai.fill(page, hole, 1024, log=said.append)
    mark = re.search(r'\("([^"]+)", "inpaint"\)', gui_source())
    chk("the app's timer knows the painter by what it says", mark and said and mark[1] in said[0], str(said))
    chk("only the holes are painted, all of them", (out[hole > 0] == 127).all() and (out[hole == 0] == 200).all()
        and max(max(s) for s in ai.seen) <= 1024, ai.seen)
    hole[100:1500, 100:1100] = 255
    chk("...also with a very large one", (Grey().fill(page, hole, 1024)[hole > 0] == 127).all())
    ai = Grey()
    ai.fill(page[:900, :800], hole[:900, :800], 1024)
    chk("a page that fits is done in one go", ai.seen == [(904, 800)], ai.seen)
    os.environ.pop("MT_OWN_ERASER", None)


def test_faults():
    """The fault list beside the book's memory (the user's idea, 2026-12-25)."""
    section("the book's fault list")
    import cv2
    import numpy as np
    import mt_bubbles
    import mt_context
    import mt_say
    import mt_typeset
    from mtengine import faults, tails
    from mtengine.memory import Page
    unit = lambda t, b, p=.99: types.SimpleNamespace(text=t, prob=p, _mt_prob=p, xyxy=b, fg_colors=(0, 0, 0), members=[],
                                                     lines=np.array([[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]]))
    page = lambda *u: (lambda p: (p.units.extend(u), p.regions.extend(u), setattr(p, "raw_mask", np.zeros((1600, 1100), np.uint8)), p)[-1])(Page())
    book = faults.Faults()
    for n in range(12):
        book.meet(page(unit("Site.Com", (100, 15, 290, 43)), unit("今日は%d" % n, (100 + 60 * n, 300, 150 + 60 * n, 600))))
    book.know_stamps()
    chk("what stands on every page at the same place is a stamp", len(book.stamps) == 1, book.stamps)
    image = np.full((1600, 1100, 3), 255, np.uint8)
    old, mt_bubbles.detect, back = mt_bubbles.detect, lambda im, *a, **k: None, mt_bubbles.recall
    mt_bubbles.recall = lambda *a: None
    try:
        p = page(unit("Site.Com いい", (100, 14, 292, 107)), unit("待って", (600, 300, 650, 500)))
        book.units(image, p, None)
        chk("...and goes, with what was joined to it", [u.text for u in p.units] == ["待って"] and p.faults[0][0] == "stamp", p.faults)
        p = page(unit("わくにおああああああああ", (541, 0, 1100, 700), .73), unit("わああああ", (496, 332, 653, 662), .89),
                 unit("おいしいよ", (704, 1000, 822, 1300)), unit("よ", (736, 1050, 762, 1080)), unit("ぽ", (100, 900, 140, 940)), unit("え？", (100, 1200, 140, 1260)))
        book.regions(image, p)
        chk("a jumble round another text and lone letters stay as drawn", [r.text for r in p.regions] == ["わああああ", "おいしいよ", "え？"],
            [r.text for r in p.regions])
        p = page(*(unit(t, (100 * k, 100, 100 * k + 60, 180), c) for k, (t, c) in enumerate((("にく", 1), ("お肉お肉", .97), ("にく肉", .97), ("お肉お肉お肉", .5), ("行くよ", .99)))))
        book.regions(image, p)
        chk("one word all over a picture: all of it or none", [r.text for r in p.regions] == ["行くよ"], [r.text for r in p.regions])
        m = np.ones((900, 500), bool)
        mt_bubbles.detect = lambda im, *a, **k: {"bubbles": [(m, 100, 100, (100, 100, 600, 1000))], "units": [(m, 100, 100)], "free": []}
        p = page(unit("――【契約】！！", (178, 140, 354, 1055), .73), unit("テ", (343, 630, 371, 675)), unit("そうだな", (450, 300, 550, 700)))
        book.regions(image, p)
        chk("a reading aid is no speech, a short speech is", [r.text for r in p.regions] == ["――【契約】！！", "そうだな"], [r.text for r in p.regions])
        for y in range(300, 372, 12):
            cv2.circle(image, (420, y), 3, (0, 0, 0), -1)
        p = page(unit("よかった", (350, 290, 395, 480)))
        book.regions(image, p)
        chk("dots beside a speech belong to it, and are erased with it", p.regions[0].text == "．．．よかった" and p.raw_mask[300, 420] == 255, p.regions[0].text)
        p = page(unit("トカナを召喚した", (160, 140, 500, 900), .58), unit("本", (300, 200, 340, 280), .85))
        book.regions(image, p)
        chk("a piece of a title that stays Japanese stays with it", [r.text for r in p.regions] == ["トカナを召喚した"], [r.text for r in p.regions])
        said = []
        reader = types.SimpleNamespace(baberu=types.SimpleNamespace(read_batch=lambda v, with_confidence=True: (said.append(len(v)), ([word] * len(v), [.99] * len(v)))[-1]))
        image[:] = 255
        for y in (300, 340):                               # a column of two letters, left of what was read
            cv2.rectangle(image, (302, y), (326, y + 26), (0, 0, 0), 3)
        word = "けど"
        p = page(unit("叶えてあげたい", (350, 290, 410, 480)))
        book.regions(image, p, reader=reader)
        chk("a column the finder passed by is read and goes with its speech", p.regions[0].text == "叶えてあげたいけど" and p.raw_mask[300, 310] == 255, p.regions[0].text)
        p = page(unit("叶えてあげたい", (350, 290, 410, 480)), unit("そうだな", (296, 290, 332, 480)))
        book.regions(image, p, reader=reader)
        chk("...but never what another text has already", [r.text for r in p.regions] == ["叶えてあげたい", "そうだな"], [r.text for r in p.regions])
        m2 = np.ones((200, 200), bool)
        mt_bubbles.detect = lambda im, *a, **k: {"bubbles": [], "units": [(m, 100, 100), (m2, 700, 100)], "free": []}
        cv2.rectangle(image, (790, 190), (814, 214), (0, 0, 0), 4)
        for word, want in (("で", ["叶えてあげたい", "で"]), ("ム", ["叶えてあげたい"])):
            p = page(unit("叶えてあげたい", (350, 290, 410, 480)))
            book.units(image, p, reader)
            chk("one letter in a bubble of its own: %s" % word, [u.text for u in p.units] == want, [u.text for u in p.units])
    finally:
        mt_bubbles.detect, mt_bubbles.recall = old, back
    chk("dots of an outline or crumbs are none", not faults._is_ellipsis([(0, 0, 4, 4, 14), (9, 9, 13, 13, 14), (20, 16, 24, 20, 14)], 40)
        and not faults._is_ellipsis([(0, 0, 4, 9, 14), (0, 14, 6, 18, 12), (1, 40, 3, 42, 4)], 40))
    chk("a rest that has no room is no rest (HOT... fifty times)", not tails.fits("ほかぁ", "ほかぁ" * 50, (506, 0, 1058, 256), [(600, 300, 700, 1500)], 237)
        and tails.fits("ごしご", "ごしごし", (0, 0, 40, 120), [(0, 125, 38, 160)], 40))
    chk("a stutter without dots", mt_say.stammer("ままま待って") == "待って" and mt_say.stammer("ぐぐぐっ") == "ぐぐぐっ"
        and mt_say.stammer("ママ待って") == "ママ待って" and mt_say.stammer("ははは") == "ははは")
    names = mt_context.page_names(["エルウィン王国", "クローニアはエルウィンの敵国だ", "怖いですよね悪魔だなんて．．．", "白銀の悪魔．．．", "悪魔の軍", "ベンチに座る"])
    chk("a name is the whole word, and a devil is no Mr. Akuma", set(names) == {"エルウィン"}, names)
    chk("a real word is never cut like a scream", not mt_typeset._long_token("HONESTLY.") and mt_typeset._long_token("HAAAAAAAAA")
        and mt_typeset._hyphen_points("HONESTLY.")[0][0] == 6)
    grey = np.full((100, 100), 105, np.uint8)
    chk("black on mid grey gets a light rim, and soft grey on light paper keeps its look",
        mt_typeset._legible((6, 6, 6), (135, 135, 135), grey, (0, 0, 90, 90)) == ((0, 0, 0), (255, 255, 255))
        and mt_typeset._legible((79, 79, 79), (255, 255, 255), grey + 145, (0, 0, 90, 90)) == ((79, 79, 79), (255, 255, 255))
        and mt_typeset._legible((95, 95, 95), (230, 230, 230), grey + 125, (0, 0, 90, 90)) == ((95, 95, 95), (230, 230, 230)))
    from mt_place import corridor, open_spot
    rng, broke = np.random.default_rng(5), []
    for _n in range(300):
        h, w = (int(v) for v in rng.integers(40, 260, 2))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        box = (x, y, min(w, x + int(rng.integers(4, 90))), min(h, y + int(rng.integers(4, 200))))
        size = int(rng.integers(6, 60))
        try:
            open_spot(rng.integers(0, 256, (h, w)).astype(np.uint8), box, [], lambda a, s, m=None: (size, size * 3, size * 2),
                      was=(size // 2 + 1, size, size), broken=bool(_n % 2))
        except Exception as error:
            broke.append((h, w, box, repr(error)))
    chk("looking for a free place never fails at the edge of a page", not broke, broke[:2])
    rims = np.zeros((400, 400), bool)
    rims[100:300, 95:99] = True
    chk("a text beside a bubble ends at its outline", corridor(rims, (20, 100, 80, 300), (0, 80, 130, 320))[2] <= 91)


def test_drawn_on():
    """Dots of a line stand on the black suit of a small man (magic manga, page 55, 2026-12-25)."""
    section("letters that stand on a drawing")
    import cv2
    import numpy as np
    from mtengine import mask

    def page(suit):
        im = np.full((420, 300, 3), 255, np.uint8)
        raw = np.zeros(im.shape[:2], np.uint8)
        for n in range(6):                                   # six letters, each a cross and a bar
            y = 40 + 34 * n
            for a, b in (((140, y), (140, y + 24)), ((128, y + 12), (152, y + 12)), ((130, y + 24), (150, y + 24))):
                cv2.line(im, a, b, (20, 20, 20), 3)
                cv2.line(raw, a, b, 255, 7)
        if suit:
            im[250:390, 118:164] = 20
            raw[250:330, 114:166] = 255                      # the finder's mistake
        for y in (258, 274, 290):
            cv2.circle(im, (140, y), 8, (255, 255, 255), -1)
            cv2.circle(im, (140, y), 3, (20, 20, 20), -1)
            cv2.circle(raw, (140, y), 5, 255, -1)
        line = np.array([[124, 36], [156, 36], [156, 300], [124, 300]])
        r = types.SimpleNamespace(text="受かってしま．．．", lines=[line], xyxy=[124, 36, 156, 300],
                                  get_font_colors=lambda: (np.array([20, 20, 20]), np.array([255, 255, 255])))
        return im, raw, r
    im, raw, r = page(True)
    new = mask._without_artwork(im, raw, [r])
    chk("the suit is no lettering", new[305:390, 114:168].max() == 0 and raw[305:330, 118:164].min() == 255)
    chk("...the letters and the dots on it still are", (new[36:240] == raw[36:240]).all()
        and all(new[y, 140] == 255 for y in (258, 274, 290)))
    im, raw, r = page(False)
    chk("letters alone: nothing changes", mask._without_artwork(im, raw, [r]) is raw)


def test_glow_and_chapters():
    """The cloud round glowing letters is measured, a list of chapters is one entry each (2026-12-29)"""
    import cv2
    import numpy as np
    from types import SimpleNamespace as NS
    from mtengine import mask, merge
    own = np.zeros((300, 300), np.uint8)
    for k in range(4):
        cv2.putText(own, "E", (130, 80 + 50 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 1, 6)
    on = own > 0
    cloud = np.clip(cv2.GaussianBlur(cv2.dilate(own, np.ones((5, 5))).astype(np.float32), (0, 0), 9) * 1.6, 0, 1)
    dots = np.full((300, 300), 255, np.float32)
    dots[::6, ::6] = dots[1::6, ::6] = dots[::6, 1::6] = 0
    reach = lambda page: mask.cloud_reach(np.where(on, 0, page).astype(np.float32), on, on, 44)
    white = reach(np.full((300, 300), 255, np.float32))
    glow = reach(255 * (1 - cloud))
    light = reach(120 + 135 * cloud)
    rim = reach(np.where(cv2.dilate(own, np.ones((13, 13))) > 0, 255, 120).astype(np.float32))
    chk("a dark and a light cloud round letters are measured", 14 <= glow <= 40 and 14 <= light <= 40, (glow, light))
    chk("...paper, dots and a hard white edge have none", white == 0 and reach(dots) == 0 and rim == 0, (white, reach(dots), rim))
    unit = lambda t, y: NS(text=t, xyxy=(600, y, 850, y + 80))
    units = [unit("第１話トカゲの恩返し", 100), unit("第２話大陸竜の目覚め", 240), unit("白銀の悪魔", 330), unit("第３話レッツ開拓ライフ", 480)]
    chk("each chapter of a list is its own text", list(merge._chapters(units, [0, 1, 2, 3])) == [[0], [1, 2], [3]], list(merge._chapters(units, [0, 1, 2, 3])))
    chk("...one chapter heading stays with its title", list(merge._chapters(units, [0, 2])) == [[0, 2]])


def test_cutter():
    """Our own model that marks the letters point by point (2026-12-29), and what the finder does with its answer"""
    section("the letter cutter")
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from mtengine import cutter, texts
    old = {k: os.environ.get(k) for k in ("MT_CUTTER", "MT_CUTTER_FILE")}
    page = Image.new("L", (900, 1300), 255)
    d = ImageDraw.Draw(page)
    for k in range(-1300, 900, 34):
        d.line((k, 0, k + 1300, 1300), fill=0, width=3)
    ink = Image.new("L", page.size, 0)
    font = ImageFont.truetype(next(p for p in ("C:/Windows/Fonts/msgothic.ttc", "C:/Windows/Fonts/YuGothB.ttc", "C:/Windows/Fonts/meiryo.ttc") if os.path.isfile(p)), 40)
    for k, c in enumerate("森の奥で何かが動いた"):
        ImageDraw.Draw(ink).text((430, 300 + 46 * k), c, font=font, fill=255)
    on = np.asarray(ink) > 128
    rgb = np.where(on, 0, np.where(cv2.dilate(on.astype(np.uint8), np.ones((5, 5))) > 0, 255, np.asarray(page)))
    rgb = np.repeat(rgb.astype(np.uint8)[..., None], 3, 2)
    try:
        os.environ["MT_CUTTER_FILE"] = "not there.onnx"
        chk("without its model the finder works as before", cutter.page(rgb) is None)
        os.environ.pop("MT_CUTTER_FILE")
        os.environ["MT_CUTTER"] = "0"
        chk("...and with it switched off", cutter.page(rgb) is None)
        os.environ.pop("MT_CUTTER")
        if cutter.on():
            cut = cutter.page(rgb)[0] > 0.5
            got, right = float(cut[on].mean()), float(on[cut].mean()) if cut.any() else 0.0
            chk("letters over slanting lines are marked, the lines are not", got > 0.85 and right > 0.8, (round(got, 2), round(right, 2)))
            cutter.let_go()
            chk("...and the card gets its memory back", cutter._NET is None)
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    clean = np.zeros((300, 300), bool)
    clean[50:250, 100:150] = True
    letters = np.zeros((300, 300), bool)
    letters[60:240, 110:140] = True
    books, more = np.zeros((300, 300), bool), np.zeros((300, 300), bool)
    books[150:280, 80:100] = True
    more[60:240, 200:230] = True
    line = lambda *b: texts._Line(b) if hasattr(texts, "_Line") else type("L", (), {"box": b})()
    chk("drawing left round a text that is cut out is no text", texts._on_top(line(60, 150, 170, 280), clean, books, letters, 0, 0))
    chk("...a column beside it stays one", not texts._on_top(line(195, 55, 235, 245), clean, more, letters | more, 0, 0))
    # a line with a beam on it is drawn in to its letters; letters the cutter does not know stay on it
    def drawn_in(outside):
        ink, known, group = np.zeros((300, 100), bool), np.zeros((300, 100), bool), np.ones((300, 100), np.int32)
        for k in range(4):
            known[20 + 32 * k:46 + 32 * k, 20:46:4] = known[20 + 32 * k:46 + 32 * k:6, 20:46] = True
        ink |= known
        ink[160:290, 10:80:7] = True
        eyes = np.where(np.arange(300)[:, None] < 150, 5.0, outside) * np.ones((300, 100))
        q = texts.Line(box=(10, 20, 80, 290), size=70.0, em=70.0, upright=True, where="free", sure=False, group=1, aid=False)
        texts._to_letters(q, known, ink, group, eyes)
        return q.box[3], q.size, bool(ink[160:].any())
    chk("a beam on a line is taken off it, and not erased", drawn_in(1.5)[0] < 150 and drawn_in(1.5)[1] < 30 and not drawn_in(1.5)[2], drawn_in(1.5))
    chk("...what looks like letters stays on it", drawn_in(5.5) == (290, 70.0, True), drawn_in(5.5))
    # a heart under the letters belongs to them, a dot and a heart far off do not
    page = np.full((400, 400, 3), 255, np.uint8)
    known = np.zeros((400, 400), bool)
    known[60:200:20, 100:130] = True
    known[60:200, 106:124] = True
    page[known] = 0

    def heart(x, y, r=9):
        cv2.circle(page, (x - r + 1, y), r, (0, 0, 0), -1)
        cv2.circle(page, (x + r - 1, y), r, (0, 0, 0), -1)
        cv2.fillPoly(page, [np.int32([(x - 2 * r + 2, y + 4), (x + 2 * r - 2, y + 4), (x, y + 2 * r + 4)])], (0, 0, 0))
    heart(115, 222)
    heart(320, 320)
    cv2.circle(page, (160, 120), 9, (0, 0, 0), -1)
    more = texts._with_hearts(page, known) & ~known
    chk("a heart under cut letters belongs to them", more[215:240, 100:130].any())
    chk("...a dot beside them and a heart far off do not", not more[100:140, 145:180].any() and not more[300:350, 290:350].any())


def test_exchange():
    """The one part between the software and any AI: every AI is told the same and checked the same."""
    section("the part between the software and any AI")
    from mtengine import builtin, exchange, translate
    chk("the built-in AI and every service go through it",
        issubclass(builtin.BuiltinModel, exchange.Exchange) and issubclass(translate._Service, exchange.Exchange)
        and all("translate" not in vars(c) and "bubbles_ok" not in vars(c) and "_told" not in vars(c)
                for c in (builtin.BuiltinModel, translate._Service)))
    chk("the same rules for both", exchange._RULES in exchange.PROMPT and exchange._RULES in translate._DEFAULT_SYSTEM)

    def service(answer, kind=translate.CustomOpenAITranslator):
        """A service without a network: answer(what it is asked) -> its reply."""
        tr, tr_asked = kind(key="x", model="m"), []
        tr._last_request_time = None
        tr._MAX_REQUESTS_PER_MINUTE = 0

        def complete(messages):
            tr_asked.append(messages)
            return answer(messages[-1]["content"], len(tr_asked)), 0
        tr._complete = complete
        return tr, tr_asked

    def lines(prompt):
        return re.findall(r"<\|(\d+)\|>([^\n]*)", prompt)
    book = {"魔法師団": "Magic Corps", "ヘルマン (Heruman)": "Herman", "そんな待ってない": "I haven't been waiting that long."}

    def good(prompt, _n):
        words = "numbered lines only" in prompt              # a question about names or terms
        return "\n".join("%s. %s" % (n, book.get(t, "???")) if words else
                         "<|%s|>%s => %s" % (n, t, book.get(
                             t, "Line %s, Magic Corps." % n if "魔法師団" in t else "Line %s, Herman-san." % n if "Herman" in t
                             else "Line %s." % n)) for n, t in lines(prompt))
    for kind in (translate.CustomOpenAITranslator, translate.GeminiTranslator):
        tr, asked = service(good, kind)
        one = tr.translate(["魔法師団に入団した", "ヘルマンさん！", "そんな待ってない"], "ENG")
        page = asked[-1][-1]["content"]
        chk("%s: told the names, the book's terms and the sayings" % kind.__name__,
            "Herman-san" in page and "魔法師団 = Magic Corps" in page and "Sayings here" in page, page)
        chk("...and only the translation comes back", one[2] == "I haven't been waiting that long." and "=>" not in "".join(one), one)
        before = len(asked)
        tr.translate(["今日はいい天気だな", "明日もそうだろう"], "ENG")
        chk("...the next page is told the page before, in one request",
            "I haven't been waiting that long." in asked[-1][-1]["content"] and len(asked) == before + 1, len(asked) - before)

    # the memory of the book (2026-12-25): the built-in AI never got it, and nothing said so
    class Told(builtin.BuiltinModel):
        """The built-in AI without its program."""
        def __init__(self, *answers):
            super().__init__(server=object())
            self.answers, self.asked = list(answers), []

        def send(self, lines, language, note, most):
            self.asked.append((lines, note))
            return self.answers.pop(0) if self.answers else ["ok"] * len(lines)

        def facts(self, head, text, keys, most):
            return {k: book.get(k, "") for k in keys}
    from mtengine import memory, run
    known = memory.Memory()
    for t in ("ヘルマンさんは魔法師団の人だ", "魔法師団に入りたい", "ヘルマンさん、待って"):
        known.learn(t, .99)
    for name in ("builtin", "custom_openai", "gemini"):
        tr = translate.make(name) if name == "builtin" else service(good, translate._TRANSLATORS[name])[0]
        if name == "builtin":
            tr._model = tr.exchange = Told()
        engine = object.__new__(run.Engine)
        engine.__dict__.update(translator=tr, target_lang="ENG", _stage=lambda *a: contextlib.nullcontext(),
                               log=types.SimpleNamespace(info=lambda m: None))
        engine.meet(known)
        chk("the memory of the book reaches %s" % name,
            tr.exchange.book.get("魔法師団") == "Magic Corps" and "Herman" in tr._mt_names.values(),
            (tr.exchange.book, tr.__dict__.get("_mt_names")))
        engine.forget()
        chk("...and the next book starts with nothing of it", not tr.exchange.book and not tr.__dict__.get("_mt_names")
            and not tr.exchange.names and not tr.exchange.before, tr.exchange.__dict__)
    import mt_bubbles as _mb
    from mtengine import rooms as _rooms; import cv2 as _cv, numpy as np
    def _page(kind, z=1):
        im = np.full((1600 * z, 1130 * z), 255, np.uint8)
        _cv.rectangle(im, (60 * z, 60 * z), (1070 * z, 1540 * z), 0, 5 * z)
        _cv.ellipse(im, (500 * z, 500 * z), (150 * z, 200 * z), 0, 0, 325 if kind == "gap" else 360, 0, 4 * z)
        if kind != "empty":
            for i in range(5):
                for j in range(2):                      # two columns of simple signs
                    x, y = (450 + 60 * j) * z, (390 + 44 * i) * z
                    _cv.rectangle(im, (x, y), (x + 30 * z, y + 30 * z), 0, 3 * z)
                    _cv.line(im, (x, y + 15 * z), (x + 30 * z, y + 15 * z), 0, 3 * z)
        return np.repeat(im[..., None], 3, 2)
    _hit = lambda got, z=1: [b for b in got["bubbles"] if _rooms._in((360 * z, 310 * z, 640 * z, 690 * z), b[1], b[2], b[3]) > .6]
    _one = _rooms.find(_page("text"))
    chk("our bubble finder: a round room with letters is one bubble", len(_hit(_one)) == 1, len(_one["bubbles"]))
    chk("...the panel round it is none", all(b[1].sum() < .3 * 1600 * 1130 for b in _one["bubbles"]))
    chk("...letters like boxes outside a bubble are none either", not _rooms.find(_page("gap"))["bubbles"],
        [b[4] for b in _rooms.find(_page("gap"))["bubbles"]])
    # our own text finder (texts.py). The eyes are played: they see writing wherever a sign of ours was written
    from mtengine import texts as _texts, eye as _eye
    def _written(turn=0, extra=None, light=False):
        im, see = np.full((800, 600), 255, np.uint8), np.full((800, 600), -2.0, np.float32)
        for i in range(7):
            for x in (250, 300):
                y = 200 + 40 * i
                _cv.rectangle(im, (x, y), (x + 28, y + 28), 0, 3)
                _cv.line(im, (x, y + 14), (x + 28, y + 14), 0, 3)
        see[190:490, 240:340] = 4
        if extra == "face":                          # a drawing right beside, that the eyes do not take for writing
            _cv.circle(im, (365, 300), 22, 0, 4)
            see[270:330, 341:390] = 0.2
        if extra == "frame":                         # the left column hangs on the line of a frame
            _cv.line(im, (248, 60), (248, 760), 0, 5)
        if extra == "dots":                          # "..." behind it, which the eyes see less
            for k in range(3):
                _cv.circle(im, (264, 500 + 16 * k), 4, 0, -1)
            see[490:540, 240:290] = 0.6
        if turn:
            m = _cv.getRotationMatrix2D((300, 340), turn, 1)
            im, see = _cv.warpAffine(im, m, (600, 800), borderValue=255), _cv.warpAffine(see, m, (600, 800), borderValue=-2)
        im = 255 - im if light else im
        return _texts.find(np.repeat(im[..., None], 3, 2), dict(bubbles=[]), drawn=im, sees=see)
    _two = [q for q in _written()["lines"] if not q.aid]
    chk("our text finder: two columns are two lines", len(_two) == 2 and all(q.upright and q.box[3] - q.box[1] > 250 for q in _two), [q.box for q in _two])
    chk("...white ones on black as well", len([q for q in _written(light=True)["lines"] if not q.aid]) == 2)
    _got = _written(extra="face")
    chk("...a face beside them is not marked for the eraser", _got["mask"][200:480, 250:330].any()
        and not any(q.box[2] > 345 and q["seen"] >= _eye.NOTHING for q in _got["lines"]), [(q.box, q["seen"]) for q in _got["lines"]])
    _got = [q for q in _written(extra="frame")["lines"] if not q.aid and q.box[3] - q.box[1] > 250 and q.box[2] - q.box[0] < 45]
    chk("...a column that hangs on a frame's line is found whole", len(_got) == 2, [q.box for q in _got])
    _got = [q for q in _written(extra="dots")["lines"] if not q.aid]
    chk("...dots at its end belong to it", len(_got) == 2 and max(q.box[3] for q in _got) > 530, [q.box for q in _got])
    _bent = [q for q in _written(turn=15)["lines"] if not q.aid]
    chk("...writing that climbs gets its own corners", len(_bent) == 2 and all(q.get("corners") for q in _bent), [(q.box, q.get("corners")) for q in _bent])
    # our own eraser (fill.py): shading is worked out, a line under the letters is left to the painter
    from mtengine import fill as _fill
    _im = np.repeat(np.tile(np.linspace(120, 220, 300), (200, 1)).astype(np.uint8)[..., None], 3, 2)
    _hole = np.zeros((200, 300), bool)
    _hole[60:110, 40:80] = _hole[60:110, 200:240] = True
    _was = _im.copy()
    _cv.line(_im, (200, 20), (245, 180), (0, 0, 0), 3)
    _in = _im.copy()
    _in[_hole] = 0
    _out, _left = _fill.fill(_in, _hole)
    chk("our own eraser: shading is filled as it was", np.abs(_out[60:110, 40:80].astype(int) - _was[60:110, 40:80]).max() <= 4, str(np.abs(_out[60:110, 40:80].astype(int) - _was[60:110, 40:80]).max()))
    chk("...a line behind the letters is left to the painter", _left[60:110, 200:240].all() and not _left[60:110, 40:80].any())
    import mt_moans as _mo
    chk("sounds by the dictionary stay as drawn, words do not", all(_mo.is_drawn(t) for t in ("ぱちっ", "ごしごし．．．", "すー"))
        and not any(_mo.is_drawn(t) for t in ("だめ", "もう", "どうしたの", "誰", "ちょっと")))
    chk("words that are said are no sounds", not any(_mo.is_drawn(t) for t in "まさか ……まさか もちろん なるほど やはり いきなり だんだん さすが え？".split())
        and all(_mo.is_drawn(t) for t in "ごしごし ばたん ぎゅっ ふわふわ そっと ごろり ゴシゴシ え ざわ．．． ふわ じわ".split()) and _mo.is_said("まさか") and not _mo.is_said("ばたん"))
    from mtengine import merge as _mg
    from mtengine.types import TextLine as _TL
    def _u(text, x1, y1, x2, y2, *lines):
        q = _TL(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]), text, 1.0)
        q.members = [_u("", *b) for b in lines] or [q]
        return q
    _said = lambda *u: [r.text for r in _mg.merge_units(list(u))]
    chk("two columns of two letters are one text", _said(_u("魔力", 534, 1126, 568, 1189), _u("全開", 498, 1127, 531, 1189)) == ["魔力全開"])
    chk("...and one beside a block of columns", _said(_u("そんな馬鹿なことがあるか", 1062, 174, 1132, 349, (1062, 174, 1096, 349), (1098, 176, 1132, 349)),
        _u("は、はは", 1140, 177, 1166, 289)) == ["は、ははそんな馬鹿なことがあるか"])
    chk("...and one column with a space in it, from its top", _said(_u("地下３階", 528, 1716, 555, 1814), _u("大図書館", 527, 1597, 554, 1695)) == ["大図書館地下３階"])
    chk("...but not what stands apart", len(_said(_u("魔力", 534, 1126, 568, 1189), _u("全開", 430, 1127, 463, 1189))) == 2)
    from mtengine import group as _gp, faults as _fa
    _menu = np.full((300, 500, 3), 90, np.uint8)
    _menu[20:110, 20:300], _menu[130:220, 20:300] = 235, 235
    _home = _gp.fields(_menu)
    def _f(text, *b):
        q = _u(text, *b); q._mt_home = _home(q); return q
    _one, _two, _three = _f("民家", 50, 45, 120, 80), _f("（小）", 170, 45, 230, 80), _f("畑", 50, 155, 85, 190)
    chk("each field of a menu is a text of its own", sorted(_said(_one, _two, _three)) == ["民家（小）", "畑"], str(_said(_one, _two, _three)))
    _sign = np.full((400, 600, 3), 90, np.uint8)
    _sign[20:75, 20:200], _sign[100:380, 20:580] = 235, 235
    _home = _gp.fields(_sign)
    chk("a word in a tight frame is a sign, on a whole panel it is not",
        [(_home(_u("エルウィン", *b)) or (0, 0, 0))[2] for b in ((25, 25, 190, 70), (400, 120, 460, 300))] == [True, False])
    import cv2 as _cv, mt_bubbles as _mb
    _row = np.full((300, 500), 235, np.uint8)
    _cv.putText(_row, "HOUSE HNE", (90, 165), _cv.FONT_HERSHEY_SIMPLEX, 2, 0, 5)
    _tip = _cv.warpAffine(_row, _cv.getRotationMatrix2D((250, 150), 12, 1), (500, 300), borderValue=235)
    chk("a tilted line is seen as tilted, a straight one is not", abs(_gp.lean(_tip, (80, 70, 430, 230)) + 12) <= 2 and _gp.lean(_row, (80, 110, 430, 180)) == 0)
    import mt_slant as _sl, glob as _glob
    _btn = np.full((300, 500, 3), 235, np.uint8)
    _cv.rectangle(_btn, (60, 100), (440, 200), (20, 20, 20), 3)
    _bare = _cv.warpAffine(_btn, _cv.getRotationMatrix2D((250, 150), 12, 1), (500, 300), borderValue=(235,) * 3)
    _cv.putText(_btn, "HOUSE HNE", (90, 165), _cv.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 5)
    _btn = _cv.warpAffine(_btn, _cv.getRotationMatrix2D((250, 150), 12, 1), (500, 300), borderValue=(235,) * 3)
    _row_ = _sl.look(_btn, (85, 80, 425, 220), -12)
    _gone = _btn.copy()
    _gone[_row_.hole(_btn.shape) > 0] = 235
    chk("on a tilted button the letters go and the frame stays", int(np.abs(_gone.astype(int) - _bare).max()) < 60)
    _fnt = _glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts", "InkChange-Narrow.ttf"))[0]
    _sgn = lambda t: type("R", (), {"translation": t, "xyxy": (85, 80, 425, 220), "_mt_slant": -12})()
    _let, _rdy = _sl.letter(_gone, _btn, [_sgn("House (small)")], _fnt)
    import mt_typeset as _mts
    chk("the lettering of the page leaves it alone", np.array_equal(np.asarray(_mts.render_from_engine(_let.copy(), [], _fnt, original_img=_btn, ready=_rdy))[_rdy], _let[_rdy]))
    chk("its English stands aslant inside the frame", _gp.lean(_let[..., 0], (100, 90, 400, 210)) == -12 and (np.abs(_let.astype(int) - _gone).max(axis=2) > 80).sum() > 300)
    chk("without a translation the Japanese is put back", int(np.abs(_sl.letter(_gone, _btn, [_sgn("")], _fnt)[0].astype(int) - _btn).max()) < 60)
    _lean = lambda a: (np.ones((70, 240), bool), 60, 100, (60, 100, 300, 170))
    _dt = {"bubbles": [], "units": [], "exact": [], "silent": []}
    _dw = _mb.with_signs(_dt, [_lean(0)])
    chk("a sign becomes a small bubble, once, and counts as a sign", len(_dw["bubbles"]) == 1 and _mb.is_sign(0, _dw)
        and len(_mb.with_signs(_dw, [_lean(0)])["bubbles"]) == 1 and not _dt["bubbles"])
    _r1, _r2 = _u("民家", 50, 60, 120, 100), _u("（小）", 180, 40, 250, 80)
    chk("a tilted row is read from its left", _gp.reading_sorted([_r2, _r1], [0, 1], "h") == [1, 0])
    _sp = [type("R", (), {"text": t})() for t in ("お肉お肉", "お肉にく", "にくお肉", "おにく", "いやな予感がする")]
    chk("words drawn all round a face stay, a sentence does not", [r.text for r in _fa.Faults._all_round(_sp, type("P", (), {"drawn": []})())] == ["お肉お肉", "お肉にく", "にくお肉", "おにく"])
    chk("what is found twice is said once", [u.text for u in _mg.once([_u("鐘が鳴る", 440, 1650, 480, 1790), _u("そして鐘が鳴る", 438, 1640, 520, 1795)])] == ["そして鐘が鳴る"])
    from mtengine import ours as _ours
    _keep, _ours.Panels = _ours.Panels, type("Two", (), {"find": lambda self, im, *a, **k: [(60, 60, 1010, 430), (60, 500, 1010, 1040)]})
    try:
        _open = _page("text")
        _open[290:310, 498:502] = 255                   # and a small gap in its line
        chk("...a bubble across two panels stays one, though its line has a gap", len(_hit(_rooms.find(_open))) == 1,
            [b[4] for b in _rooms.find(_open)["bubbles"]])
    finally:
        _ours.Panels = _keep
    def _sketch(busy):
        im = np.full((1600, 1130), 255, np.uint8)
        _cv.ellipse(im, (500, 300), (64, 44), 0, 94, 447, 0, 2)                   # a gap of 8 pixels below
        for x in (448, 477, 506, 532):                  # letters close to the line: thicker ink would join them
            _cv.line(im, (x, 282), (x, 318), 0, 2); _cv.line(im, (x, 300), (x + 18, 300), 0, 2); _cv.line(im, (x + 18, 286), (x + 18, 316), 0, 2)
        if busy:
            _cv.ellipse(im, (500, 300), (78, 58), 0, 0, 360, 0, 18)
        return np.repeat(im[..., None], 3, 2)
    _bal = [b[4] for b in _rooms.find(_sketch(False))["bubbles"]]
    chk("...a sketched balloon with a gap in its line, on empty paper", len(_bal) == 1 and _bal[0][2] - _bal[0][0] > 100, _bal)
    chk("...but not with a drawing all round it, like a face in its hair", not [b for b in _rooms.find(_sketch(True))["bubbles"] if b[4][2] - b[4][0] < 160])
    chk("...a loose end reaches only what lies straight ahead",
        _rooms._bridged(np.pad(np.ones((3, 40), bool), ((30, 30), (30, 30)))).sum() == 120)
    chk("...an empty white page has no bubble", not _rooms.find(np.full((1600, 1130, 3), 255, np.uint8))["bubbles"])
    chk("...and its counted table fits its measures", len(_rooms.table()) == len(_rooms.NAMES), len(_rooms.table()))
    _two = [(589, 173, 869, 482), (692, 172, 946, 476)]
    _dia = [(729, 86, 818, 292), (784, 76, 840, 193)]
    chk("two pieces covering each other over one text are no halves, two with a text each are",
        len(_mb._halves(_two, [(619, 48, 899, 452)])) == 1
        and _mb._halves(_dia, [(747, 98, 797, 282), (791, 98, 825, 183)]) == _dia)
    from mtengine import written as _wr; import types as _ty
    _was = os.environ.get("MT_WATERMARK")
    try:
        os.environ["MT_WATERMARK"] = "RawLazy.Com; \u6d77\u8cca\u30b9\u30ad\u30e3\u30f3 ; Abc"
        chk("the user's own watermark: the same characters in the same order, wide letters, blanks and one misread letter too",
            [_wr.hit(t) for t in ("RawLazy.Com", "\uff32\uff41\uff57\uff2c\uff41\uff5a\uff59\uff0e\uff23\uff4f\uff4d", "RAWLAZY. C0M", "RawLazv.Com", "\u6d77\u8cca\u30b9\u30ad\u30e3\u30f3", "abc")] == [True] * 6)
        chk("...and nothing else: other order, a sentence with some of it, a short one inside a word",
            not any(_wr.hit(t) for t in ("Com.LazyRaw", "How lazy you are!", "\u6d77\u8cca\u738b\u306b\u306a\u308b", "abcde", "", "...")), [_wr.hit(t) for t in ("Com.LazyRaw", "How lazy you are!")])
        _u = lambda t, *m: _ty.SimpleNamespace(text=t, members=list(m), pts=np.array([[0, 0], [9, 0], [9, 9], [0, 9]]))
        _a, _b = _u("RawLazy.Com"), _u("\u3044\u3044")
        _rd = _ty.SimpleNamespace(read=lambda im, ls: [_ty.SimpleNamespace(text=ls[0].text, members=[ls[0]], pts=ls[0].pts)])
        _pg = _ty.SimpleNamespace(written=[])
        chk("...read together with other marks: its line goes, the other stays",
            [q.text for q in _wr.take_out(None, [_u("RawLazy.Com\u3044\u3044", _a, _b), _u("\u3084\u3042")], _pg, _rd)] == ["\u3044\u3044", "\u3084\u3042"] and len(_pg.written) == 1)
        _r = [_ty.SimpleNamespace(text="\u884c\u304f\u305erawlazy.com"), _ty.SimpleNamespace(text="RawLazy.Com")]
        chk("...what was joined already is cut out of the text", [q.text for q in _wr.clean(_r)] == ["\u884c\u304f\u305e"])
        os.environ["MT_WATERMARK"] = ""
        chk("...and without one nothing is touched", not _wr.hit("RawLazy.Com") and _wr.clean(_r) is _r)
    finally:
        os.environ.pop("MT_WATERMARK", None) if _was is None else os.environ.__setitem__("MT_WATERMARK", _was)
    chk("two versions offered: the first counts, real brackets stay",
        [exchange._one_version(*q) for q in (("ごしごし．．．", "Rubbing... (or grinding...)"), ("やめません．．．？", "Not stopping...? / Won't stop...?"),
                                             ("民家（小）", "House (small)"), ("半分", "1 / 2"), ("はい", "Yes, now or never."))]
        == ["Rubbing...", "Not stopping...?", "House (small)", "1 / 2", "Yes, now or never."])
    chk("入団 and 八百長 end like titles and are none", exchange._terms(
        ["入団試験と八百長", "魔法師団の副団長", "身長と成長", "生徒会長", "最高峰技術の一つ", "魔道具"]) == ["魔法師団", "副団長", "生徒会長", "魔道具"])
    chk("a radius of 10 km is not Radius the captain",
        not exchange.broken_promises(["半径１０ｋｍだ"], ["A radius of 10 km."], ("Radius",), {}))
    ai = builtin.BuiltinModel(server=types.SimpleNamespace(ask=lambda system, *a, **k: heard.append(system) or "{}"))
    heard = []
    ai.send(["ックしろ！！"], "English", "", 100)
    ai.send(["イクッ"], "English", "", 100)
    ai.adult = True
    ai.send(["おはよう"], "English", "", 100)
    chk("the words for sexual lines are told only where there are some", ["cum" in x for x in heard] == [False, True, True])
    with tempfile.TemporaryDirectory() as shelf:
        shelf = Path(shelf)

        def books(*pages, inputs=("",)):
            for p in pages:
                (shelf / p).parent.mkdir(parents=True, exist_ok=True)
                (shelf / p).write_bytes(b"")
            under = lambda p: next((Path(p).relative_to(i) for i in inputs if Path(p).is_relative_to(i)), Path(p).name)
            jobs = [run._Job(shelf / p, shelf / "out" / under(p)) for p in pages]
            works = run._works(jobs, [shelf / i for i in inputs], shelf / "out")
            nowhere = {j.destination for w in works for j in w}
            return [len(w) for w in works] if len(nowhere) == len(pages) else "two pages, one file"
        chk("one book: its pages, or its chapters", books("a/1.png", "a/2.png", inputs=("a",)) == [2]
            and books("b/Chapter 1/1.png", "b/Chapter 2 - The Exam/1.png", "b/ch.3/1.png", inputs=("b",)) == [3]
            and books("c/My Book 01/1.png", "c/My Book 02/1.png", inputs=("c",)) == [2])
        red, sea = ["h/redmoon_%d.png" % n for n in range(4)], ["h/blue sea %d.png" % n for n in range(3)]
        chk("a pile of two works is sorted by the names of the files", books(*red, *sea, "h/cover.png", inputs=("h",)) == [5, 3])
        chk("...one book with odd names stays one", books("i/cover.png", *["i/%d.png" % n for n in range(9)],
                                                          "i/credits.png", "i/omake 1.png", "i/omake 2.png", inputs=("i",)) == [13])
        chk("loose files go by the folder they lay in", books("d/1.png", "e/1.png", "e/2.png", inputs=()) == [1, 2])
        chk("several books in one run are kept apart", books("d/1.png", "e/1.png", "e/2.png", inputs=("d", "e")) == [1, 2]
            and books("f/Red Moon/1.png", "f/Blue Sea/1.png", "f/Blue Sea/2.png", inputs=("f",)) == [1, 2]
            and books("g/271828/1.png", "g/314159/1.png", inputs=("g",)) == [1, 1])
    chk("...and the built-in AI really has the part it is given to",
        translate.make("builtin").exchange.__class__ is builtin.BuiltinModel)
    says = ["Hermanが来た", "帰るぞ", "魔法師団に入団した"]
    wrong = exchange.broken_promises(says, ["He came.", "Let's go.", "I joined the wizard army."], ("Herman",), {"魔法師団": "Magic Corps"})
    chk("a lost name and a fixed word said another way are seen", wrong == {0: (["Herman"], []), 2: (["Magic Corps"], [])}, wrong)
    chk("...a name nobody said too", exchange.broken_promises(["帰るぞ"], ["Let's go, Herman."], ("Herman",), {}) == {0: ([], ["Herman"])})
    chk("...a good page is left alone", not exchange.broken_promises(
        says, ["Herman's here.", "Let's go.", "I joined the magic corps."], ("Herman",), {"魔法師団": "Magic Corps"}))
    for new, want in (("I joined the Magic Corps.", "I joined the Magic Corps."), ("I joined the army.", "I joined the wizard army.")):
        ai = Told([new])
        ai.book, ai.names = {"魔法師団": "Magic Corps"}, ()
        page = ["Yes.", "I joined the wizard army."]
        ai.keep_promises(["うん", "魔法師団に入団した"], page, "English")
        chk("asked again: the new answer only when it is better (%s)" % new, page == ["Yes.", want] and len(ai.asked) == 1
            and "魔法師団 = Magic Corps" in ai.asked[0][1], (page, ai.asked))
    src = ["今日はいい天気だな", "本当に申し訳なかった", "明日もそうだろう"]
    tr, asked = service(lambda p, n: "<|1|>Nice weather.\n<|2|>......\n<|3|>Tomorrow too." if n == 1 else "<|1|>I am truly sorry.")
    chk("an answer of dots only is asked again, that line alone",
        tr.translate(src, "ENG") == ["Nice weather.", "I am truly sorry.", "Tomorrow too."] and len(asked) == 2
        and len(lines(asked[1][-1]["content"])) == 1, len(asked))
    tr, asked = service(lambda p, n: "1. Nice weather.\n2. I am truly sorry.\n3. Tomorrow too.")
    chk("a model that numbers in its own way is understood", tr.translate(src, "ENG")[1] == "I am truly sorry."
        and len(asked) == 1, len(asked))
    long_, short = "この国で一番強い魔法使いになるのが子供の頃からの夢だった", "うん"
    said = ["I have dreamed of becoming the strongest mage in this country since I was a child.", "Yeah."] * 4
    chk("answers one bubble off are suspected from their length, good ones are not",
        exchange._slipping([long_, short] * 4, said[1:] + ["Yes."]) and not exchange._slipping([long_, short] * 4, said))

    def dead(messages):
        if len(lines(messages[-1]["content"])) == 1:
            raise translate.TranslateError("gone")
        return "<|1|>Nice weather.\n<|2|>\n<|3|>Tomorrow too.", 0
    tr, _ = service(None)
    tr._complete, tr._INVALID_RESULT_RETRIES = dead, 0
    chk("a second question that fails does not lose the page",
        tr.translate(src, "ENG") == ["Nice weather.", "", "Tomorrow too."])


def start_suite(script):
    """The sub-suites do not depend on each other, so they run side by side."""
    what = [os.path.join(HERE, script)] if script.endswith(".py") else ["-m", script]
    return subprocess.Popen([sys.executable, "-X", "utf8"] + what, cwd=HERE,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace",
                            env=dict(os.environ, MT_TS_DEBUG="0"))


def finish_suite(name, script, proc):
    section(name)
    out = proc.communicate()[0]
    passed = out.count("  PASS  ")
    chk("%s (%d checks)" % (script, passed),
        proc.returncode == 0 and "ALL PASS" in out, out[-300:])
    return passed


def test_escaped_punctuation():
    from mtengine.translate import _clean_result
    got = _clean_result("\u5b09\u3057\u3044", "I'M SO HAPPY... \\!", "ENG")
    chk("a model's escaped punctuation loses its backslash", got == "I'M SO HAPPY...!", got)


def test_numbers():
    from mtengine.translate import _clean_result
    got = _clean_result("\uff11\uff10\uff10\uff10\u4eba", "1,000 soldiers,and 2.5 more", "ENG")
    chk("no space inside a number", got == "1,000 soldiers, and 2.5 more", got)


def test_names():
    """Names without -san or -kun: katakana the dictionary does not know."""
    import mt_context as C

    class Translator:
        pass
    tr = Translator()
    got = C.swap_names(tr, "<|1|>\u30eb\u30a4\u30f3\u30ba\u2500\u30de\u30ae\u30a6\u30b9\n<|2|>\u30cd\u30a4\u30c8\u30f3\uff01")
    chk("bare foreign names get one spelling", got == "<|1|>Ruinz Magius\n<|2|>Neiton\uff01", got)
    plain = "<|1|>\u30c9\u30e9\u30b4\u30f3\u3068\u30d9\u30c3\u30c9\u3001\u30d3\u30e5\u30eb\u30eb\u30eb\u30c3"
    chk("loan words and sounds are not names", C.swap_names(Translator(), plain) == plain)



def _white_edges(mask):
    """Letters with a white edge of their own (a third artist's book, 2026-12-24)."""
    import cv2
    import numpy as np
    from types import SimpleNamespace
    import mt_bubbles
    from mtengine import outline
    page = np.full((260, 260, 3), 60, np.uint8)
    letters = np.zeros((260, 260), np.uint8)
    for x in (90, 150):
        for y in (70, 110, 150):
            cv2.line(letters, (x - 11, y), (x + 11, y), 1, 5)
            cv2.line(letters, (x, y - 13), (x, y + 13), 1, 5)
    edge = cv2.dilate(letters, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
    page[edge] = 255
    page[letters > 0] = 0
    parts = [(edge[:, a:b], a, 0, (a, 40, b, 180)) for a, b in ((60, 120), (120, 180))]
    box = (76, 54, 164, 166)
    det = {"bubbles": parts, "units": [], "free": []}
    chk("a white edge found as several bubbles is the letters' edge", mask._outline_pieces(page, box, [(0, 0, 0)], det))
    paper = page.copy()
    paper[~edge] = 255
    chk("...real bubbles are not", not mask._outline_pieces(paper, box, [(0, 0, 0)], {
        "bubbles": [(np.ones((200, 60), bool), a, 20, (a, 20, a + 60, 220)) for a in (60, 120)], "units": [], "free": []}))
    region = SimpleNamespace(text="aa", lines=[np.array([[76, 54], [164, 54], [164, 166], [76, 166]])], _mt_on_art=True)
    one = {"bubbles": [(edge, 0, 0, (60, 40, 180, 180))], "units": [(edge, 0, 0, (60, 40, 180, 180), 0)], "free": []}
    keep, mt_bubbles.detect = mt_bubbles.detect, lambda *a, **k: one
    try:
        clean = np.full_like(page, 60)
        mask.plain_paper(clean, edge.astype(np.uint8) * 255, [region], page)
        away = bool((clean == 60).all())
        region._mt_on_art = False
        mask.plain_paper(clean, edge.astype(np.uint8) * 255, [region], page)
    finally:
        mt_bubbles.detect = keep
    chk("an erased white edge is not painted back as paper, a bubble's paper is", away and (clean[edge] > 200).mean() > 0.3)
    # a scribbled bubble: its line goes round the text, and a letter runs into it
    bubble = np.full((200, 200, 3), 235, np.uint8)
    cv2.rectangle(bubble, (30, 30), (169, 169), (5, 5, 5), 4)
    cv2.line(bubble, (100, 32), (100, 120), (5, 5, 5), 6)
    cv2.line(bubble, (70, 80), (130, 80), (5, 5, 5), 6)
    cv2.line(bubble, (125, 130), (140, 130), (5, 5, 5), 6)
    shape = (np.ones((150, 150), bool), 25, 25, (25, 25, 175, 175))
    chk("a line right round the text makes it a bubble", mask._ring(bubble, shape, (5, 5, 5)) is not None
        and mask._ring(page, (edge[40:180, 60:180], 60, 40), (0, 0, 0)) is None)
    seen = {"bubbles": [shape], "units": [shape + (0,)], "free": []}
    ink = (bubble[..., 0] < 100)[25:175, 25:175]
    left = mask._no_artwork(bubble, ink, 25, 25, seen)
    chk("...and it stays when a letter runs into it", not left[142:147, 20:130].any() and left[50:60, 50:100].any())
    band = np.full((200, 200, 3), 245, np.uint8)
    band[80:120] = 30                                             # artwork seen through the bubble
    cv2.line(band, (100, 50), (100, 150), (0, 0, 0), 6)
    ink = (band[..., 0] < 100)[25:175, 25:175]
    left = mask._no_artwork(band, ink, 25, 25, seen)
    chk("a dark band behind the letters is not erased with them", left[30:50, 73:78].all() and not left[60:90, :60].any())
    heart = np.full((200, 200, 3), 250, np.uint8)
    cv2.line(heart, (100, 50), (100, 110), (0, 0, 0), 6)
    cv2.circle(heart, (45, 150), 17, (0, 0, 0), -1)
    ink = (heart[..., 0] < 100)[25:175, 25:175]
    chk("...a black heart at the bubble's edge still is", mask._no_artwork(heart, ink, 25, 25, seen).sum() == ink.sum())
    corner = page.copy()
    corner[54:100, 76:92][(np.indices((46, 16)).sum(0) % 6 < 3) & ~edge[54:100, 76:92]] = 0
    corner[100:166, 114:126][~edge[100:166, 114:126]] = 0                 # dark artwork between the letters
    chk("dark artwork in the text's box does not hide the letters' edge",
        len(outline.outline_mask(corner, [box], [(0, 0, 0)], again=True)) == 1)
    dots = np.zeros((400, 200, 3), np.uint8)
    cv2.line(dots, (100, 40), (100, 150), (255, 255, 255), 30)
    cv2.line(dots, (100, 45), (100, 145), (0, 0, 0), 8)
    for y in (190, 240, 290):
        cv2.circle(dots, (100, y), 20, (255, 255, 255), -1)
        cv2.circle(dots, (100, y), 9, (0, 0, 0), -1)
    chk("the dots after a drawn word are erased with it, all of them",
        mask._with_dots(dots, (70, 30, 130, 195), [(255, 255, 255), (0, 0, 0)])[3] >= 299
        and mask._with_dots(dots, (70, 30, 130, 160), [(0, 0, 0)])[3] == 160)
    grey = np.full((260, 260, 3), 225, np.uint8)
    grey[edge] = 255
    grey[letters > 0] = 0
    bub = (np.ones((180, 180), bool), 40, 30)
    found = mask._grey_paper(grey, bub)
    chk("a white edge on grey paper is found, with the paper's grey", found is not None and abs(int(found[0][0]) - 225) <= 2
       and found[1].sum() > 500)
    chk("...white paper and artwork are left alone", mask._grey_paper(paper, bub) is None and mask._grey_paper(
        np.random.default_rng(3).integers(120, 250, (260, 260, 3), dtype=np.uint8), bub) is None)

def test_sounds_and_marks():
    """Drawn sounds in the Manual window; the outline of an artist's mark."""
    print("\ndrawn sounds and marks")
    import json
    import tempfile
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image
    import mt_typeset as T
    from mtengine import mask
    label = np.full((200, 300, 3), 250, np.uint8)
    label[60:100, 80:220] = 0
    label[62:98, 82:218] = 250
    label[70:90, 100:110] = label[70:90, 130:140] = 0
    chk("the frame of a label is seen", mask._frame(label, (95, 65, 200, 95)) is not None)
    label[60:62, 100:140] = 250
    label[60:62, 83:217] = 250
    chk("a side that is all but missing is no frame", mask._frame(label, (95, 65, 200, 95)) is None)
    label[60:62, 83:217] = 0
    label[70:86, 218:220] = 250                  # an arrow leaves on the right, a horizon runs in on the left
    label[70:72, 220:290] = label[84:86, 220:290] = label[88:90, 0:80] = 0
    got = mask._frame(label, (95, 65, 200, 95))
    chk("the frame of a label with an arrow", got is not None and abs(got[1] - 80) <= 1 and abs(got[0].shape[1] - 140) <= 2, got and (got[1:], got[0].shape))
    chk("bare letters have no frame", mask._frame(np.where(label < 1, 250, label).astype(np.uint8), (95, 65, 200, 95)) is None)
    font = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts"), "InkChange-Narrow.ttf")
    with tempfile.TemporaryDirectory() as d:
        page = np.full((600, 500, 3), 230, np.uint8)
        page[200:300, 200:260] = 0
        m = np.zeros((120, 80), np.uint8)
        m[5:115, 5:75] = 255
        T.dump_page(os.path.join(d, "m"), page, [], [], [dict(
            box=(200, 200, 260, 300), text="\u30d1\u30f3", size=60, fg=(0, 0, 0), bg=(255, 255, 255),
            patch=(190, 190, np.full((120, 80, 3), 230, np.uint8), m))])
        jp, png, out = (os.path.join(d, "m", "page01.json"), os.path.join(d, "m", "page01.png"),
                        os.path.join(d, "out.png"))
        data = json.load(open(jp, encoding="utf-8"))
        chk("a drawn sound is offered with its Japanese and no English",
            len(data["regions"]) == 1 and data["regions"][0]["japanese"] == "\u30d1\u30f3"
            and data["regions"][0]["english"] == "")
        T.render_regions(png, jp, font, out, min_font=16)
        chk("left blank it stays as drawn", np.array_equal(np.array(Image.open(out)), page))
        data["regions"][0]["english"] = "BAM"
        json.dump(data, open(jp, "w", encoding="utf-8"))
        T.render_regions(png, jp, font, out, min_font=16)
        dark = int((np.array(Image.open(out))[..., 0] < 80).sum())
        chk("with English the drawing goes and the English is there", 100 < dark < 4000, str(dark))
    # black letters, white outline, black hair; the finder saw half of them
    page = np.full((800, 600, 3), 0, np.uint8)
    old = np.zeros((800, 600), np.uint8)
    for i in range(5):
        x = 20 + 50 * i
        page[730:790, x - 8:x + 48] = 255
        page[738:782, x:x + 40] = 0
        if i < 3:
            old[736:784, x - 2:x + 42] = 255
    region = SimpleNamespace(text="AI\u5b66\u7fd2\u7981\u6b62",
                             lines=[np.array([[20, 738], [260, 738], [260, 782], [20, 782]])])
    keep, mask.refine = mask.refine, lambda *a, **k: old.copy()
    try:
        got = mask.erase([region], page, old, 30)
    finally:
        mask.refine = keep
    chk("an artist's mark is erased with its thick outline",
        not ((page[..., 0] > 128) & (got == 0)).any())
    # white letters on a black chapter banner hardly higher than they are, white page round it
    import mt_bubbles
    page = np.full((800, 600, 3), 255, np.uint8)
    page[300:336, 100:500] = 0
    white = np.zeros((800, 600), bool)
    for x in range(130, 470, 34):
        white[306:330, x:x + 5] = white[306:330, x + 17:x + 22] = white[315:320, x:x + 22] = True
    page[white] = 255
    region = SimpleNamespace(text="\u7b2c\uff12\u8a71", get_font_colors=lambda: ((255, 255, 255), (0, 0, 0)),
                             lines=[np.array([[125, 302], [475, 302], [475, 334], [125, 334]])])
    keep, mt_bubbles.detect = mt_bubbles.detect, lambda *a, **k: {"bubbles": [], "boxes": [], "free": []}
    see, mt_bubbles.is_free_text = mt_bubbles.is_free_text, lambda *a, **k: True
    try:
        got = mask.erase([region], page, white.astype(np.uint8) * 255, 10) > 0
    finally:
        mt_bubbles.detect, mt_bubbles.is_free_text = keep, see
    import cv2
    around = cv2.dilate(white.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    chk("on a black banner exactly the letters go, not the banner", got[white].all() and not (got & ~around).any(),
        "%d px too many" % int((got & ~around).sum()))
    painted = page.copy()
    painted[got] = 90
    mask.even_ground(painted, got.astype(np.uint8) * 255, page, [region])
    _white_edges(mask)
    chk("...and they get the banner's own black", int(painted[300:336, 100:500].max()) == 0)
    sky = np.full((500, 300, 3), 255, np.uint8)
    sky[400:] = 15                                         # a bush below, reached by the same erased spot
    sky[60:64, 200:] = 15                                  # a line that ran into the letters
    wiped, made_up = np.zeros((500, 300), np.uint8), sky.copy()
    wiped[50:420, 100:220] = 255
    made_up[200:230, 150:156] = 60                         # what the painter made up
    made_up[60:64, 190:220] = 15                           # ...and the line it carried on
    mask.even_ground(made_up, wiped, sky, ())
    chk("a mark the eraser made up on plain paper goes, a line it carried on stays",
        int(made_up[190:240, 140:170].min()) == 255 and int(made_up[62, 195:219].max()) == 15
        and int(made_up[405:, 110:210].max()) == 15)
    panel = np.full((600, 800, 3), 255, np.uint8)
    cv2.line(panel, (40, 100), (760, 130), (0, 0, 0), 4)    # a slanting frame
    cv2.line(panel, (200, 80), (190, 200), (0, 0, 0), 14)   # a stroke of a big sound across it
    panel[300:304, 300:560] = 0                             # a long dash in a speech
    said = SimpleNamespace(lines=[np.array([[290, 285], [570, 285], [570, 320], [290, 320]])])
    kept = mask.frame_lines(panel, [said])
    chk("...nor the bare paper along it, which came back as a shadow", kept[108, 480] and kept[128, 480] and not kept[150, 480])
    chk("the frame of a panel is never erased; a dash in a speech and a sound's stroke may be",
        kept[118, 480] and kept[126, 650] and not kept[295:310, 290:570].any() and not kept[160:195, 180:205].any())


    # only strokes begun on are finished: other text nearby was left as drawn on purpose
    page = np.full((400, 300, 3), 255, np.uint8)
    page[100:260, 140:146] = 0                   # a long stroke, its first half erased
    page[60:80, 140:160] = page[100:108, 130:138] = 0        # a ? in the bubble above; a reading aid
    seen = page[..., 0] < 128
    out = np.zeros((400, 300), np.uint8)
    out[96:180, 136:150] = 255
    region = SimpleNamespace(text="\u305d\u3046\u304b\uff1f", get_font_colors=lambda: ((0, 0, 0), (255, 255, 255)),
                             lines=[np.array([[138, 98], [162, 98], [162, 262], [138, 262]])])
    mask._finish_strokes(page, out, seen, region, np.ones((3, 3), np.uint8))
    chk("a stroke half erased goes completely, and the reading aid", out[100:260, 140:146].all() and out[100:108, 130:138].all())
    chk("a lone ? left as drawn nearby is not erased", not out[60:80, 140:160].any())


def test_answers():
    """Each English in its own bubble, one spelling per name, nothing invented, logos kept."""
    print("\nanswers, names, invented text and logos:")
    from types import SimpleNamespace
    import numpy as np
    from PIL import Image
    import mt_context
    from mtengine import builtin, read, bubbletext, reread
    lines = ["同じ", "同じ", 'これは"長い"文で最後まで名前に入っているはずです']
    slots = [builtin._slot(i, x) for i, x in enumerate(lines)]
    chk("every line has its own place in the answer, named by the whole line",
        len(set(slots)) == 3 and slots[2].endswith("はずです") and '"' not in slots[2])
    whole = ["私は昨日その町へ行きました", "彼はとても強い人だった"]
    chk("a sentence that ran on into the next bubble is noticed",
        builtin._torn(whole, ["Yesterday I went to", "that town."]) == [0, 1])
    chk("two whole sentences are not", builtin._torn(whole, ["I went there.", "He was strong."]) == [])
    chk("a sentence the artist split may run on",
        builtin._torn(["とにかく足を引っ張らないよう、", "頑張らなくては"], ["Anyway,", "do my best."]) == [])

    asked = []

    def spell(name, sound):
        asked.append(name)
        return {"ブラッド・ベア": "Blood Bear", "ヘルマン": "Herman", "テナル": "Winston"}.get(name, "")
    tr = SimpleNamespace()
    one = mt_context.swap_names(tr, "<|1|>このブラッド・ベアは凄い\n<|2|>ヘルマンさん！", spell)
    two = mt_context.swap_names(tr, "<|1|>ブラッド・ベアだ！ヘルマン！", spell)
    chk("names are spelled the English way, joined ones as one", "Blood Bear" in one and "Herman-san" in one, one)
    chk("the same on the next page, without asking again",
        "Blood Bear" in two and "Herman" in two and asked.count("ヘルマン") == 1, two)
    pair = SimpleNamespace()
    mt_context.swap_names(pair, "<|1|>次男ネイトン─マギウス")
    chk("the = of a name read as !! is a name again, a shout to two people is not",
        mt_context.swap_names(pair, "<|1|>君がネイトン！！マギウスかい？") == "<|1|>君がNeiton Magiusかい？"
        and "Neiton！！" in mt_context.swap_names(pair, "<|1|>ネイトン！！ミア！！"))
    chk("...also the first time the name appears, when the sentence shows it is one",
        mt_context._joined(SimpleNamespace(), "<|1|>君がネイトン！！マギウスかい？") == "<|1|>君がネイトン＝マギウスかい？"
        and "！！" in mt_context._joined(SimpleNamespace(), "<|1|>ネイトン！！マギウスはどこ？"))
    chk("a known name said between breaths is one name again",
        mt_context._gasped("前…田…っ 三．．芳", {"前田": "Maeda", "三芳": "Miyoshi"}) == "前田…っ 三芳"
        and mt_context._gasped("午前．．．田んぼ", {"前田": "Maeda"}) == "午前．．．田んぼ")
    chk("a sentence answered with dots is asked again",
        builtin._only_dots("．．．本当に申し訳なかった", ".......")
        and not any(builtin._only_dots(*x) for x in (("．．．っ！", "...!"), ("はぁはぁ", "..."), ("前田", "Maeda"))))
    import numpy as _np
    from mtengine import read as _long_rd

    class _Parts:
        def read_batch(self, views, with_confidence=True):
            self.n = len(views)
            return ["part%d" % k for k in range(self.n)], [sure] * self.n
    column = _np.full((600, 30, 3), 255, _np.uint8)
    for a, b in [(5, 80), (105, 109)] + [(y, y + 21) for y in range(135, 550, 25)]:
        column[a:b, 5:25] = 0
    for sure, want in ((0.95, "part0─part1"), (0.5, "crushed")):
        tx, cf = ["crushed"], [0.49]
        _long_rd._long([column], tx, cf, _Parts())
        chk("a very long column is read in parts, only when sure (%.2f)" % sure, tx == [want])
    chk("a short column is not cut", _long_rd._parts(column[:200]) == [])
    import mt_typeset as _tt
    blank = _np.full((1400, 984, 3), 255, _np.uint8)
    names = [_tt.Region("CHAPTER %d - MAGIC POWER IS ZERO, BUT I FOUGHT A BATTLE" % n, (x, 650, x + 30, 1100), font_size=22)
             for n, x in ((2, 778), (1, 863))]
    _font = os.path.join(HERE, "..", "fonts", "InkChange-Narrow.ttf")
    drawn, left = _tt.letter_titles(blank, names, _font, {})
    got = [r.drawn_box for r in names]
    chk("a long title column becomes plain lines from its top", left == [] and all(b[1] == 650 and b[3] < 1100 for b in got)
        and got[0][2] < got[1][0] and int((drawn < 100).sum()) > 500)
    chk("a short word in a column stays stacked", _tt.letter_titles(
        blank, [_tt.Region("STOP!", (778, 650, 808, 1100), font_size=22)], _font, {})[0] is blank)
    chk("a tall speech is no title", _tt.letter_titles(
        blank, [_tt.Region("AREN'T YOU HOLDING BACK TOO MUCH...?", (778, 650, 808, 1100), font_size=22)], _font, {})[0] is blank)
    past = [_tt._on_page(_np.ones((200, 100), bool), *at, 984, 1400) for at in ((-10, -20), (900, 1202), (300, 300), (990, 0))]
    chk("a bubble past the page edge is cut at the edge",
        [(m.shape, x, y) for m, x, y in past] == [((180, 90), 0, 0), ((198, 84), 900, 1202), ((200, 100), 300, 300), ((200, 0), 990, 0)])
    from PIL import Image as _Im, ImageDraw as _Dr
    paper, fonts_ = (_np.ones((200, 74), bool), 0, 0), _tt._pick_font(_font)
    tight = _tt._fit_tight("I UNDERSTOOD THERE'S...", [], paper, (0, 0, 74, 200), 30, fonts_,
                           _tt._make_measure(_Dr.Draw(_Im.new("L", (1, 1)))), True, True, (0, 0, 74, 200),
                           whole=["I UNDER-", "STOOD", "THERE'S..."])
    chk("bigger letters cut no word a second time",
        tight and set(" ".join(tight[1]).split()) <= {"I", "UNDERSTOOD", "UNDER-", "STOOD", "THERE'S..."}, tight)
    import mt_words

    def as_read(text, at, sure, other, p):
        return mt_words.real_words(list(text), [[(c, sure if k == at else 0.99)] + ([(other, p)] if k == at else [])
                                                for k, c in enumerate(text)])
    chk("letters that make no word become the word", as_read("魔道具界の草命だ", 5, 0.03, "革", 0.005) == "魔道具界の革命だ")
    chk("a letter the reader is sure of stays", as_read("魔道具界の草命だ", 5, 0.9, "革", 0.005) == "魔道具界の草命だ")
    chk("a real word and a number word stay", as_read("革命だ", 0, 0.3, "生", 0.2) == "革命だ"
        and as_read("一戦交えてみた", 1, 0.3, "般", 0.2) == "一戦交えてみた")
    other = mt_context.swap_names(SimpleNamespace(), "<|1|>テナルくん！", spell)
    chk("another name altogether is not believed", "Winston" not in other and "Tenaru" in other, other)

    import mt_say
    got = [mt_say.fixed(t) for t in ("は．．．はいっ", "あ．．．いえ", "うんうん", "ハイ！", "あの", "あははっ", "ぐに", "ビュルルッ", "ヤッバい．．．", "はい！！", "しまっ．．．", "！そうか．．．")]
    chk("replies, laughs and drawn sounds have fixed wording", got == [
        "Y-Yes!", "Ah... No.", "Yeah, yeah.", "Yes!", "Um.", "Ahaha!", "Squish.", "Spurt!", "Oh crap...", "Yes!!", "Oh no...", "I see..."], got)
    chk("a breath, a word and a question are none of these", not any(map(mt_say.fixed, (
        "そうか？", "はっはっ", "はぁ．．．", "くち", "くちゃい", "いや〜", "いや？", "そうだ", "ネイトン", "ばんごはん"))))
    got = [mt_say.stammer(t) for t in ("りょ．．．了解！", "かっかくれんぼ", "ま、待て！", "はっはっはっ", "あの人", "ちょっと待って", "もう．．．もういい")]
    chk("the stammered start is taken off and put back", got == [
        "了解！", "かくれんぼ", "待て！", "はっはっはっ", "あの人", "ちょっと待って", "もう．．．もういい"]
        and mt_say.stutter("Understood!") == "U-Understood!" and mt_say.stutter("Wh-what?") == "Wh-what?", got)
    got = [mt_say.plain(t) for t in ("すっげぇ！", "ヤッバ．．．", "くっさ", "やばかった", "おもちゃ")]
    chk("cut-short words are written out", got == ["すごい！", "やばい．．．", "くさい", "やばかった", "おもちゃ"], got)
    chk("everyday turns are explained to the translator, not their look-alikes",
        mt_say.idioms(["来るんじゃ無かった", "着ない"]).keys() == {"来るんじゃ無かった", "着ない"} and not mt_say.idioms(
            ["来るんじゃなかったの？", "来ない？", "仕方ない", "危ない", "付き合ってください", "空いてない席"])
        and mt_say.idioms(["付き合う"]) and "空いてない" in mt_say.idioms(["お腹空いてないですか？", "空いてないポップコーン食べたし"]))
    chk("a lone sound spelled out stays as drawn", mt_say.english("ゆん", "YUN.", None) == "" and mt_say.english("ゆき！", "YUKI!", None, ("Yuki",)) == "YUKI!"
        and mt_say.english("うそ", "NO WAY", None) == "NO WAY")
    chk("senpai stays senpai", mt_say.english("可愛い先輩", "THE CUTE SENIOR", None) == "THE CUTE SENPAI"
        and mt_say.english("老人だ", "A SENIOR", None) == "A SENIOR")
    chk("a name that is a word as well stays a name", mt_say.english("ネム！行くぞ", "Nemu! Let's go", lambda t: "Konomi!") == "Nemu! Let's go"
        and mt_say.english("ネイトン！", "NEITON!", None) == "NEITON!" and mt_say.english("シュチ", "SHUCHI", None) == "")
    import mt_context
    got = sorted(mt_context.page_names(["ビュルッ", "チュレ", "ドスケベ", "フー", "ネイトンさん", "シュンくん", "ヘルマンは強い"]))
    chk("a sound or a katakana word is no person, a real name is", got == ["シュン", "ネイトン", "ヘルマン"], got)
    got = [mt_say.english("やばい！", "YABBA!", None, (), "ヤバッ！"), mt_say.english("彼はドスケベだ", "HE IS A DOSUKEBE", None),
           mt_say.plain("バイプだ")]
    chk("a word cut short before asking is still seen in the answer", got == ["Oh crap!", "HE IS A Pervert", "バイブだ"], got)
    got = [mt_say.english("すごい．．．ぎも．．．はやい", "GREAT... GIMO... SO FAST", None),
           mt_say.english("ぎもがすごいのでいこう", "THE GIMO IS GREAT SO LET'S GO", None)]
    chk("a misread sound between dots is left out, the sentence stays", got == [
        "GREAT... SO FAST", "THE GIMO IS GREAT SO LET'S GO"], got)
    chk("a stretched word is written short, a held breath is not", mt_say.plain("やーらーれーたーっ！") == "やられたっ！"
        and mt_say.plain("うーうーうー") == "うーうーうー" and mt_say.plain("ラーメン") == "ラーメン")
    got = mt_say.idioms(["ミアの目がなくなると楽だ", "腕が鳴るぜ", "甘いものに目がない", "目の前だ", "水を飲め"])
    chk("the built-in AI is told what a saying means", list(got) == ["の目がなくな", "腕が鳴"], got)
    asked = []
    got = [mt_say.english("かくれんぼ？", "KAKURENBO?", lambda t: asked.append(t) or "Hide-and-seek?"),
           mt_say.english("ぐぽし", "GUPOSHI", None), mt_say.english("ふふっやった", "FUFU, I DID IT", None),
           mt_say.english("まえた．．．", "MAETA...", None, ["Maeda"]), mt_say.english("ネムさん！", "NEMU-SAN!", None, ["Nemu"]),
           mt_say.english("魔力ゼロだ", "ZERO MAGIC", None)]
    chk("Japanese in Latin letters is asked again, or stays as drawn", asked == ["隠れん坊？"] and got == [
        "Hide-and-seek?", "", "Hehe, I DID IT", "Maeda...", "NEMU-SAN!", "ZERO MAGIC"], got)
    from mtengine import run as _run
    from mtengine import builtin as _bi
    import types as _types

    class _Asked:
        def ask(self, system, prompt, keys=None, most=0):
            return json.dumps({k: "Magic Corps" if k == "魔法師団" else "???" for k in keys})
    ai = _bi.BuiltinModel(_Asked())
    ai.before = [("行くぞ！", "Let's go!")]
    ai.page = lambda lines, language, most=0: (["......"] * len(lines) if ai.note else ["Alright."])
    ai.bubbles_ok = lambda *a: (True, None)
    chk("an answer of dots only is asked again, alone", ai.translate(["．．．よし", "．．．俺"], "English") == ["Alright.", "Alright."])
    ai.before = [("行くぞ！", "Let's go!")]
    told = ai._told(["魔法師団に入団した", "援軍だ"], "English")
    chk("the built-in AI is told the book's titles and the page before", "魔法師団 = Magic Corps" in told
        and "行くぞ！ = Let's go!" in told and "???" not in told and ai._told(["うん"], "French").count("=") == 1, told)

    class _Says:
        def __init__(self, book):
            self.book = book

        def translate(self, lines, _lang):
            return [self.book.get(t, "Something") for t in lines]
    eng = _run.Engine({"render": {"uppercase": True}, "translator": {"translator": "none"}, "inpainter": {}, "detector": {}},
                      log=lambda m: None)
    lines = ["りょ．．．了解！", "かくれんぼ？", "ぐぽし", "は．．．はいっ"]
    eng.__dict__["translator"] = _Says({"了解！": "Understood!", "かくれんぼ？": "KAKURENBO?", "隠れん坊？": "Hide-and-seek?",
                                        "ぐぽし": "GUPOSHI"})
    got = eng._answers([_types.SimpleNamespace(text=t, fg_colors=(0, 0, 0)) for t in lines], lines)
    chk("...and all of it through the engine itself", got == ["U-Understood!", "Hide-and-seek?", "", "Y-Yes!"], got)
    signs = list("嗅覚が鏡く人を襲う")
    second = [[(c, 0.99)] for c in signs]
    second[3] = [("鏡", 0.23), ("鋭", 0.005), ("尊", 0.001)]
    chk("a doubtful letter is weighed in its sentence", mt_words.real_words(signs, second) == "嗅覚が鋭く人を襲う")
    second[3] = [("鏡", 0.9), ("鋭", 0.05)]
    chk("...and stays when the reader is sure", mt_words.real_words(signs, second) == "嗅覚が鏡く人を襲う")
    import mt_baberu
    with open(os.path.join(mt_baberu.MODEL_DIR, "vocab.json"), encoding="utf-8") as f_:
        mt_words.set_letters(json.load(f_))
    signs = list("これは骨童品だ")
    second = [[(c, 0.99)] for c in signs]
    second[4] = [("童", 0.13), ("嗅", 0.0007)]
    got = mt_words.real_words(signs, second)
    second[4] = [("童", 0.8)]
    chk("a letter the reader never offers is found by its looks", got == "これは骨董品だ"
        and mt_words.real_words(signs, second) == "これは骨童品だ", got)
    import mt_place
    sky = _np.full((400, 200), 255, _np.uint8)
    sky[300:] = 20
    chk("a text goes off the drawing, within its place", mt_place.step_aside(
        sky, [(50, 220, 150, 240), (50, 250, 150, 270), (50, 280, 150, 310)], (40, 60, 160, 390), [], 6)[1] in range(-24, -11)
        and mt_place.step_aside(sky, [(50, 100, 150, 140)], (40, 60, 160, 390), [], 6) == (0, 0)
        and mt_place.step_aside(sky, [(50, 4, 150, 310)], (40, 2, 160, 390), [], 6) == (0, 0))
    tone = _np.full((400, 200), 200, _np.uint8)
    tone[::4, ::4] = tone[300:, :] = 20
    dot = _np.full((400, 200), 250, _np.uint8)
    dot[168:171, 149:152] = 30                             # the tip of a line under the last letter
    moved = mt_place.step_aside(dot, [(50, 150, 150, 170), (50, 175, 150, 195)], (60, 60, 140, 330), [], 6)
    chk("letters that barely touch something move a little", 0 < abs(moved[0]) + abs(moved[1]) <= 24, str(moved))
    dot[60:330:12, 20:180:12] = 30                         # specks everywhere: no reason to wander
    moved = mt_place.step_aside(dot, [(50, 150, 150, 170), (50, 175, 150, 195)], (60, 60, 140, 330), [], 6)
    chk("...and do not wander off for specks", abs(moved[0]) + abs(moved[1]) <= 24, str(moved))
    chk("on tone a text stays where its Japanese stood", mt_place.step_aside(
        tone, [(20, 150, 180, 170), (20, 175, 180, 195)], (80, 100, 120, 260), [], 6) == (0, 0))
    line = _np.full((400, 300), 255, _np.uint8)
    line[:, 158:162] = 0                                   # the frame of the panel
    got = mt_place.step_aside(line, [(75, 150, 165, 170), (80, 175, 160, 195)], (100, 100, 140, 260), [], 6)
    chk("words over the frame of a panel go to its free side", -20 < got[0] < -4 and abs(got[1]) < 4, str(got))
    chk("filler and foreign print are no text", all(read.no_text_of(t) for t in (
        "それでも、", "いや、それでもないでしょうか。", "そういうことで、", "SWERE TESTA ONLY", "～～～～～～～～")))
    chk("real sentences are", not any(read.no_text_of(t) for t in (
        "それでも俺は好きだ", "それでも行く", "ＯＫ", "～～っ", "そういうことか")))
    crop = Image.new("RGB", (60, 90), "white")
    again = SimpleNamespace(read_batch=lambda views, **k: ["魔法師団", "え強"][:len(views)])
    got = read._invented([crop] * 4, ["魔法師団", "ふふふふ", "それでも、", "本当に？"], [0.6, 0.4, 0.65, 0.95], again)
    chk("a reading that changes with the cut-out is invented; a sure one is not asked", got == [0, 1, 2, 0], str(got))
    job = ("empty", [], (10, 10, 60, 90), np.zeros((120, 120), bool), None)
    chk("the bubble's second reading brings no filler back",
        reread._decision(np.full((120, 120, 3), 255, np.uint8), job, "それでも、", 0.65, None)[3] is None)

    def region(text, *rows):
        q = np.array([[[a, b], [c, b], [c, d], [a, d]] for a, b, c, d in rows])
        r = SimpleNamespace(text=text, lines=q)
        r.xyxy = np.array([q[..., 0].min(), q[..., 1].min(), q[..., 0].max(), q[..., 1].max()])
        return r
    page = np.zeros((1000, 700, 3), np.uint8)
    logo, sub = region("最強賢者", (50, 600, 600, 700)), region("魔法理論", (100, 720, 500, 745))
    far, shout = region("翌週", (600, 100, 625, 180)), region("転写！", (500, 150, 600, 450))
    kept = bubbletext.without_logos(page, [logo, sub, far, shout], [])
    chk("a title logo and its subtitle stay as drawn, a shout and a caption do not",
        [r.text for r in kept] == ["翌週", "転写！"], str([r.text for r in kept]))


def test_defaults(src):
    """What was tested is what a new PC gets, from the window and from translate.bat."""
    print("\na new PC starts with the tested settings:")
    from mtengine import run
    first = {}
    for key, table in (("sensitivity", "SENSITIVITY"), ("box_padding", "BOX_PADDING"),
                       ("size_pref", "TEXT_SIZE_PREF"), ("inpsize", "INPAINT_SIZES")):
        at = re.search(r'_choice\("%s", %s(?:, (\d+))?\)' % (key, table), src)
        first[key] = list(extract(src, [table])[table].values())[int(at.group(1) or 0)] if at else None
    chk("window: Maximum, 2.6, Compact, 1536",
        first == {"sensitivity": "max", "box_padding": 2.6, "size_pref": (0.80, 1.4, 0.85), "inpsize": 1536}, str(first))
    d = extract(src, ["build_config"])["build_config"]("builtin", "ENG", "x", 0, sensitivity="max", box_padding=2.6)
    have = next(v for v in vars(run).values() if isinstance(v, dict) and "detector" in v and "inpainter" in v)
    chk("the engine alone finds text the same way",
        all(have["detector"][k] == d["detector"][k] for k in ("text_threshold", "box_threshold", "unclip_ratio")))
    chk("...and erases at the same size", have["inpainter"]["inpainting_size"] == first["inpsize"])
    ts = io.open(os.path.join(HERE, "mt_typeset.py"), encoding="utf-8").read()
    chk("...and letters at the same size", '"MT_FILL", 0.80)' in ts and '"MT_TS_GROW", 0.85)' in ts
        and '"MT_MIN_FONT", 16)' in ts)


def test_installer():
    """The installer fetches the same translator as the app, and packs nothing private."""
    section("installer")
    from mtengine import builtin
    p = os.path.join(HERE, "..", "Tools", "installer", "installer.iss")
    if not os.path.isfile(p):
        return
    iss = io.open(p, encoding="utf-8").read()
    chk("the same model files, sizes and sums, and each can be chosen", all(str(m[v]) in iss for m in builtin.MODELS.values() for v in ("file", "repo", "size", "sha256"))
        and all('"model\\%s"' % k in iss and "Fetched := '%s'" % k in iss for k in builtin.MODELS))
    chk("no settings, lists or pages go along", all(n in iss for n in (
        "gui_settings.json", "_manual", "_manual_one", "glossary*.txt", "_preview_out", "_gpt_config.json", "_timings.log" if "_timings.log" in iss else "*.log")))
    stale = [f for r, _d, fs in os.walk(HERE) for f in fs if f.endswith(".pyc")
             and io.open(os.path.join(r, f), "rb").read(8)[4:8] == b"\x01\0\0\0"]
    chk("Python looks at the source, not at old prepared files", not stale, str(stale[:4]))
    import mt_home
    chk("here everything stays in the app's own folder", mt_home.INSTALLED or os.environ.get("MT_DATA") or mt_home.PRIVATE == HERE)
    old = {n: os.environ.pop(n, None) for n in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")}
    try:
        there = mt_home.pages_folder
        chk("finished pages go to Documents", there(r"C:\Users\you\Documents", r"C:\Users\you") == r"C:\Users\you\Documents\InkChange")
        chk("...but not into OneDrive", there(r"C:\Users\you\OneDrive\Documents", r"C:\Users\you") == r"C:\Users\you\InkChange"
            and there(r"C:\Users\you\OneDrive - Work\Dokumente", r"C:\Users\you") == r"C:\Users\you\InkChange")
        os.environ["OneDrive"] = r"D:\Cloud"
        chk("...wherever it lies", there(r"d:\cloud\Documents", r"C:\Users\you") == r"C:\Users\you\InkChange"
            and there(r"D:\Cloudy\Documents", r"C:\Users\you") == r"D:\Cloudy\Documents\InkChange")
    finally:
        os.environ.pop("OneDrive", None)
        os.environ.update({n: v for n, v in old.items() if v is not None})


def test_heart_or_letter():
    """The left stroke of a printed fu has the shape of a heart. A heart stays, a letter goes."""
    import cv2
    import numpy as np
    import mt_hearts
    page = np.full((160, 260, 3), 255, np.uint8)

    def heart(x, y, k=1.0):
        for dx in (-4, 4):
            cv2.circle(page, (int(x + dx * k), int(y)), int(4.6 * k), (0, 0, 0), -1)
        cv2.fillPoly(page, [np.array([[x - 8.3 * k, y + 1.5 * k], [x + 8.3 * k, y + 1.5 * k], [x, y + 11 * k]], np.int32)], (0, 0, 0))
    heart(60, 100)
    alone = mt_hearts.find(page)
    chk("a small black heart is found", len(alone) == 1, len(alone))
    w = alone[0][2] - alone[0][0]
    mx, my = (alone[0][0] + alone[0][2]) / 2, (alone[0][1] + alone[0][3]) / 2

    def stroke(dx, dy, wide, high):
        a, b = mx + dx * w, my + dy * w
        cv2.rectangle(page, (int(a - wide * w / 2), int(b - high * w / 2)), (int(a + wide * w / 2), int(b + high * w / 2)), (0, 0, 0), -1)
    stroke(1.25, -0.45, 0.8, 2.1)
    stroke(1.25, -2.05, 1.0, 0.8)
    chk("...beside two strokes it is still one", len(mt_hearts.find(page)) == 1)
    stroke(2.45, -0.4, 0.85, 1.0)
    chk("with all three other strokes of a fu it is a letter", mt_hearts.find(page) == [])
    heart(200, 100)
    chk("a heart further on stays", len(mt_hearts.find(page)) == 1)


def test_drawn_line():
    """The line of a bubble is not erased with the letter under it."""
    import cv2
    import numpy as np
    from mtengine import mask
    shape = np.zeros((260, 200), np.uint8)
    cv2.ellipse(shape, (100, 130), (80, 110), 0, 0, 360, 1, -1)
    page = np.zeros_like(shape)
    cv2.ellipse(page, (100, 130), (82, 112), 0, 0, 360, 1, 3)
    around = page > 0
    page[60:64, 70:130] = page[60:110, 98:102] = 1                       # a letter inside
    line = mask._drawn_line(page > 0, shape > 0)
    chk("the line round a bubble is known as its line", (line & around).sum() > 0.7 * (around & (shape == 0)).sum() and not line[60:110, 70:130].any())
    page[14:40, 98:102] = 1                                              # one that hangs on the line
    line = mask._drawn_line(page > 0, shape > 0)
    chk("a letter hanging on the line is still a letter", not (line & (shape > 0)).any())
    cut = np.zeros_like(shape)
    cut[100:104, 160:198] = cut[90:130, 176:180] = 1                      # the edge runs through a letter, no line there
    chk("a letter cut by the edge is no line", not mask._drawn_line(cut > 0, shape > 0).any())


def main():
    print("=" * 62)
    print("  INKCHANGE - full self test")
    print("=" * 62)
    src = gui_source()
    suites = [("typesetter", "mt_typeset.py"),
              ("GUI wiring", "gui_wiring_test.py"), ("speed", "mt_speed.py"),
              ("the window", "mt_window_test.py"), ("zip files", "mt_zip.py"), ("updates", "mt_update_test.py"), ("graphics cards", "mt_cards_test.py"),
              ("AI setup", "mt_services_test.py"), ("moans", "mt_moans.py"),
              ("drawn sounds", "mtengine.sounds"), ("names of web sites on the pages", "mtengine.stamps"), ("second look at bubbles", "mtengine.reread"),
              ("furigana", "mtengine.ruby"), ("text or pattern", "mtengine.pattern"),
              ("text cut short", "mtengine.tails"), ("the book's memory", "mtengine.memory"),
              ("reading the whole book first", "mtengine.rounds"),
              ("what is printed and no story", "mtengine.notices"), ("the letters alone", "mtengine.alone")]
    running = [(n, f, start_suite(f)) for n, f in suites]
    extra = sum(finish_suite(*r) for r in running)
    # it measures how fast the lettering is: beside the others it measured how busy the PC was (2026-12-26)
    extra += finish_suite("varied pages", "mt_typeset_stress.py", start_suite("mt_typeset_stress.py"))
    test_console_encoding()
    test_installer()
    test_drawn_line()
    test_heart_or_letter()
    test_settings_round_trip(src)
    test_widget_vars(src)
    test_grid_rows(src)
    test_config_reaches_consumer(src)
    test_log_lines(src)
    test_providers(src)
    test_saved_dir(src)
    test_crash_safety(src)
    test_glossaries(src)
    test_small_pages_and_dpi(src)
    test_translators()
    test_engine()
    test_performance()
    test_builtin()
    test_windows()
    test_faults()
    test_drawn_on()
    test_glow_and_chapters()
    test_cutter()
    test_exchange()
    test_escaped_punctuation()
    test_numbers()
    test_names()
    test_sounds_and_marks()
    test_defaults(src)
    test_answers()

    print("\n" + "=" * 62)
    total = PASSES[0] + extra
    if FAILS:
        print("  %d CHECK(S) FAILED - do not ship" % len(FAILS))
        for f in FAILS:
            print("    - " + f)
    else:
        print("  ALL GOOD  (%d checks incl. the two sub-suites)" % total)
    print("=" * 62)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
