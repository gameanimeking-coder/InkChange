"""
mt_typeset_stress.py  -  does the typesetter hold up on pages we have NOT seen?
===============================================================================
The self-test inside mt_typeset.py checks the pieces. This checks the WHOLE
thing against pages deliberately unlike the one it was tuned on, because a
lettering engine that only works on your test page is worthless.

It asserts INVARIANTS - things that must be true for every page, rather than
numbers copied off one log:

  1. never raises, whatever it is handed
  2. returns an image of the same shape and dtype
  3. draws something for every translated region
  4. never breaks a word unless the word cannot fit even at minimum size
  5. never draws outside the page
  6. is deterministic - same input, same output
  7. finishes fast enough to batch a chapter

Run:  python mt_typeset_stress.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mt_typeset as T                                          # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    ok = bool(cond)
    print(("  PASS  " if ok else "  FAIL  ") + name + ("" if ok else "  " + detail))
    if not ok:
        FAILURES.append(name)
    return ok


def find_font():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "..", "fonts", "InkChange-Narrow.ttf"),
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "C:/Windows/Fonts/arial.ttf"):
        if os.path.isfile(p):
            return os.path.abspath(p)
    return None


class FakeBlock:
    """Stands in for the engine's TextBlock."""

    def __init__(self, box, font_size, translation, fg=(0, 0, 0),
                 bg=(255, 255, 255)):
        self.xyxy = box
        x1, y1, x2, y2 = box
        self.xywh = (x1, y1, x2 - x1, y2 - y1)
        self.font_size = font_size
        self.translation = translation
        self.angle = 0.0
        self._c = (fg, bg)

    def get_font_colors(self):
        return self._c


# --------------------------------------------------------------------------- #
#  Page builders - each is a DIFFERENT kind of manga page                      #
# --------------------------------------------------------------------------- #
def blank(h, w, v=255, colour=False):
    return (np.full((h, w, 3), v, "uint8") if colour
            else np.full((h, w, 3), v, "uint8"))


def draw_bubble(page, box, line=0, fill=255, t=4):
    x1, y1, x2, y2 = box
    page[y1:y2, x1:x2] = fill
    page[y1:y1 + t, x1:x2] = line
    page[y2 - t:y2, x1:x2] = line
    page[y1:y2, x1:x1 + t] = line
    page[y1:y2, x2 - t:x2] = line


def scenarios():
    """(name, page, [FakeBlock, ...])"""
    out = []

    # 1. roomy bubbles, short lines - the case a text-sized window misses
    p = blank(1400, 1000)
    draw_bubble(p, (200, 200, 700, 600))
    draw_bubble(p, (200, 800, 800, 1300))
    out.append(("roomy bubbles, short lines", p, [
        FakeBlock((430, 370, 480, 430), 40, "Huh?"),
        FakeBlock((480, 1020, 530, 1080), 40, "Yes."),
    ]))

    # 2. black bubble, white text (inverted)
    p = blank(1000, 800)
    draw_bubble(p, (100, 100, 700, 500), line=255, fill=0)
    out.append(("black bubble, white text", p, [
        FakeBlock((350, 270, 450, 330), 36, "At last.", fg=(255, 255, 255),
                  bg=(0, 0, 0)),
    ]))

    # 3. grey / toned bubble on a grey page
    p = blank(1000, 800, v=190)
    draw_bubble(p, (100, 100, 700, 500), line=20, fill=240)
    out.append(("toned page, light bubble", p, [
        FakeBlock((300, 250, 500, 350), 30, "It is quiet here."),
    ]))

    # 4. nothing but open art - every region is a sound effect
    p = blank(1600, 1200)
    out.append(("no bubbles at all (all SFX)", p, [
        FakeBlock((100, 100, 200, 160), 44, "Boom!"),
        FakeBlock((900, 1400, 1150, 1500), 60, "Crash!!"),
        FakeBlock((500, 700, 560, 900), 30, "Rumble"),
    ]))

    # 5. text jammed into all four corners - clipping test
    p = blank(1000, 800)
    out.append(("text in every corner", p, [
        FakeBlock((0, 0, 90, 40), 24, "Top left corner"),
        FakeBlock((710, 0, 800, 40), 24, "Top right corner"),
        FakeBlock((0, 960, 90, 1000), 24, "Bottom left corner"),
        FakeBlock((710, 960, 800, 1000), 24, "Bottom right corner"),
    ]))

    # 6. nasty text - long words, empty, punctuation only, untranslated
    p = blank(1200, 900)
    draw_bubble(p, (100, 100, 500, 400))
    out.append(("hostile strings", p, [
        FakeBlock((200, 200, 300, 300), 30, "Antidisestablishmentarianism"),
        FakeBlock((600, 200, 700, 300), 30, ""),
        FakeBlock((600, 400, 700, 500), 30, "   "),
        FakeBlock((600, 600, 700, 700), 30, "!?!?"),
        FakeBlock((600, 800, 700, 900), 30, "私のお母さんと？！"),
        FakeBlock((100, 1000, 800, 1100), 30, "A" * 200),
    ]))

    # 7. tiny page and huge page - page-relative rules must scale
    p = blank(300, 200)
    draw_bubble(p, (20, 20, 180, 150))
    out.append(("very small page", p, [
        FakeBlock((60, 60, 140, 110), 12, "Small page test"),
    ]))
    p = blank(4000, 2800)
    draw_bubble(p, (300, 300, 1800, 1400))
    out.append(("very large page", p, [
        FakeBlock((700, 700, 1100, 1000), 90, "A very large page indeed"),
    ]))

    # 8. crowded - many regions close together (neighbour clipping)
    p = blank(1500, 1100)
    blocks = []
    for i in range(12):
        x = 60 + (i % 4) * 260
        y = 80 + (i // 4) * 420
        blocks.append(FakeBlock((x, y, x + 90, y + 50), 26,
                                "Crowded region %d here" % i))
    out.append(("many crowded regions", p, blocks))

    # 9. colour page with a coloured bubble
    p = np.zeros((1200, 900, 3), "uint8")
    p[..., 0], p[..., 1], p[..., 2] = 240, 200, 210
    draw_bubble(p, (150, 150, 700, 600), line=0, fill=255)
    out.append(("colour page, white bubble", p, [
        FakeBlock((350, 330, 500, 420), 34, "Colour page line"),
    ]))

    # 10. bubble running off the page edge (bleed)
    p = blank(1000, 800)
    draw_bubble(p, (-0, 600, 400, 1000))
    out.append(("bubble bleeding off the edge", p, [
        FakeBlock((120, 750, 280, 850), 30, "Off the edge"),
    ]))

    # 11. vertical ribbons (tall narrow Japanese footprints)
    p = blank(1600, 1200)
    draw_bubble(p, (700, 200, 1000, 1200))
    out.append(("tall narrow ribbons", p, [
        FakeBlock((820, 320, 870, 1000), 40, "Please come along with me now"),
        FakeBlock((200, 300, 240, 800), 34, "Sixty years old"),
    ]))

    # 12. sound effects inside a bordered panel. The white background of a
    # panel is a closed region too, so a naive flood treats the whole panel
    # as a balloon and blows the SFX up to fill it.
    p = blank(1200, 1000)
    p[60:66, 60:940] = 0
    p[1134:1140, 60:940] = 0
    p[60:1140, 60:66] = 0
    p[60:1140, 934:940] = 0
    out.append(("SFX inside a bordered panel", p, [
        FakeBlock((450, 550, 550, 610), 34, "Thud"),
        FakeBlock((200, 900, 320, 960), 40, "Whoosh"),
    ]))

    # 13. no regions at all
    out.append(("empty page, no regions", blank(800, 600), []))
    return out


# --------------------------------------------------------------------------- #
def words_of(lines):
    """Words as drawn, re-joining a line that ended at a hyphen.

    "FUMIKO- / SAN'S" is a letterer's break, not a broken word, so it is
    counted as the single word FUMIKO-SAN'S.
    """
    out, glue = [], False
    for ln in lines:
        toks = ln.split()
        for k, t in enumerate(toks):
            # ...and "OH / ~~..." is one drawn-out sound, not two words
            if k == 0 and out and (glue or (t.startswith("~")
                                             and out[-1][-1:].isalpha())):
                out[-1] += t
            else:
                out.append(t)
        glue = bool(toks) and len(toks[-1]) > 1 and toks[-1].endswith("-") \
            and toks[-1][-2].isalpha()
    return out


def earned_split(page, blocks, font, r, text, lines, whole=0):
    """A long word parted to fill a half-empty bubble (2026-12-21): right only
    at real syllables, nothing lost, and with letters 20% bigger than the
    same page lettered without such splits - or than `whole`, the largest the
    unbroken word could be in all the room it may claim."""
    pieces, words, k = " ".join(lines).split(), text.split(), 0
    for w in words:
        rest = w
        while rest:
            if k >= len(pieces):
                return False
            got = pieces[k]
            k += 1
            if rest == got or rest.startswith(got):
                rest = rest[len(got):]
            elif got.endswith("-") and rest.startswith(got[:-1]) and (
                    len(got) - 1 in [c for c, _ in T._hyphen_points(rest)]
                    or len(w) - len(rest) + len(got) - 1 in [c for c, _ in T._hyphen_points(w)]):
                rest = rest[len(got) - 1:]
            else:
                return False
    if k != len(pieces):
        return False
    size = {tuple(q.box): z for q, _, z, _, _ in relet(page, blocks, font)[0]}
    if whole and size.get(tuple(r.box), 0) >= 1.2 * whole:
        return True
    was = os.environ.get("MT_TS_SPLIT_FILL")
    os.environ["MT_TS_SPLIT_FILL"] = "0"
    try:
        plain = {tuple(q.box): z for q, _, z, _, _ in relet(page, blocks, font)[0]}
    finally:
        os.environ.pop("MT_TS_SPLIT_FILL")
        if was is not None:
            os.environ["MT_TS_SPLIT_FILL"] = was
    return size[tuple(r.box)] >= 1.2 * plain[tuple(r.box)]


def relet(page, blocks, font):
    """The layout exactly as typeset_page DREW it.

    This used to re-run the layout steps by hand ("mirrors typeset_page").
    The mirror stopped before containment and the size slider, so the
    checks below inspected lines that were never drawn - and missed real
    mid-word breaks ("RATHE / R", "DATIN / G") made by the containment
    shrink. Now it asks the renderer for what it actually did.
    """
    im = Image.fromarray(page)
    d = ImageDraw.Draw(im)
    measure = T._make_measure(d)
    load = T._pick_font(font)
    rows = []
    T.render_from_engine(page, blocks, font, original_img=page, report=rows)
    return rows, measure, load


def main():
    font = find_font()
    if not font:
        print("No TTF found - cannot run.")
        return 1
    print("font: %s\n" % font)

    total_regions = 0
    # loading the bubble models happens once a run, not once a page
    import mt_bubbles
    mt_bubbles.detect(np.full((1200, 850, 3), 255, np.uint8))
    t0 = time.time()

    for name, page, blocks in scenarios():
        print("scenario: %s" % name)
        h, w = page.shape[:2]

        # --- 1/2. never raises, shape and dtype preserved -------------------
        try:
            out = T.render_from_engine(page, blocks, font, original_img=page)
            raised = None
        except Exception as e:                                  # noqa: BLE001
            out, raised = None, e
        if not check("  does not raise", raised is None, repr(raised)):
            continue
        check("  same shape and dtype",
              out.shape == page.shape and out.dtype == page.dtype,
              "%s vs %s" % (out.shape, page.shape))

        # --- 6. deterministic ----------------------------------------------
        out2 = T.render_from_engine(page, blocks, font, original_img=page)
        check("  deterministic", np.array_equal(out, out2))

        # --- 3. every translatable region got drawn ------------------------
        rows, measure, load = relet(page, blocks, font)
        total_regions += len(rows)
        drew = int((out != page).any(axis=2).sum())
        expect = any(t for _, t, _, _, _ in rows)
        check("  drew ink when there was text to draw",
              (drew > 0) == expect, "ink=%d expect=%s" % (drew, expect))

        # --- 4. no gratuitous mid-word breaks ------------------------------
        bad = []
        for r, text, size, lines, conf in rows:
            if not text or not lines:
                continue
            if T.stack_units(text, r.box) == list(lines):
                continue            # a short word lettered top to bottom, on purpose
            if words_of(lines) != text.split():
                # Allowed ONLY when the word cannot fit even at minimum size
                # in the widest area we would ever be allowed to claim - a
                # balloon may not be exceeded, open art may grow 3x, and
                # neither may exceed the page itself.
                longest = max(text.split(), key=len)
                narrow = measure(longest, load(8))[0]
                if r.balloon_box:
                    avail = r.balloon_box[2] - r.balloon_box[0]
                else:
                    avail = (r.box[2] - r.box[0]) * 3
                avail = max(1, min(avail, w))
                whole = max((z for z in range(8, 80) if measure(longest, load(z))[0] <= 0.8 * avail), default=0)   # the usual margin
                if narrow <= avail and not earned_split(page, blocks, font, r, text, lines, whole):
                    bad.append((text[:28], lines))
        check("  no avoidable mid-word breaks", not bad, str(bad[:2]))

        # --- 5. nothing drawn outside the page -----------------------------
        edge = 0
        diff = (out != page).any(axis=2)
        if diff.any():
            ys, xs = np.nonzero(diff)
            edge = int((xs.min() < 0) + (ys.min() < 0)
                       + (xs.max() > w - 1) + (ys.max() > h - 1))
        check("  stays inside the page", edge == 0)

        # --- 9. CONTAINMENT: no region's ink leaves its proven space -------
        # Checked per region on a blank page, because on the real page one
        # region's ink is indistinguishable from another's. This is the
        # invariant the whole bubble problem comes down to: whatever the
        # detector believed, the drawn block stays inside the space we can
        # actually justify.
        escaped = []
        for r, text, _s, _l, _c in rows:
            if not text:
                continue
            conf = T.balloon_confidence(r)
            lim = T.containment_box(r, conf, w, h)
            blank = np.full((h, w, 3), 255, "uint8")
            r.spot_box = None
            solo = T.typeset_page(blank, [r], font, uppercase=True)
            if r.spot_box:                 # text on art: the free spot it was given
                lim = r.spot_box
            m = (solo != 255).any(axis=2)
            if not m.any():
                continue
            ys, xs = np.nonzero(m)
            out_by = max(lim[0] - xs.min(), lim[1] - ys.min(),
                         xs.max() - lim[2], ys.max() - lim[3])
            if out_by > 1:
                escaped.append((text[:24], int(out_by)))
        check("  no ink outside the proven space", not escaped, str(escaped[:3]))

        # --- 8. text is never blown up to fill a whole panel ---------------
        if name == "SFX inside a bordered panel":
            grew = [(t, s, r.font_size) for r, t, s, _, _ in rows
                    if t and s > r.font_size * 2.5]
            check("  panel background did not inflate the SFX",
                  not grew, str(grew))
        print("")

    dt = time.time() - t0
    print("%d regions across %d pages in %.1fs (%.0f ms/region)"
          % (total_regions, len(scenarios()), dt,
             1000.0 * dt / max(1, total_regions)))
    check("fast enough to batch a chapter", dt / max(1, total_regions) < 0.75)

    print("\nALL PASS" if not FAILURES else
          "\nFAILURES: " + ", ".join(FAILURES))
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
