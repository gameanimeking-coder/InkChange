"""
mt_typeset_replay.py  -  re-letter a REAL page offline, in a second
===================================================================
WHY THIS EXISTS
---------------
Every lettering fix so far was checked by asking you to run the app, paste a
log, and post the picture. That is a 20-second GPU run plus a round trip per
guess, and worse, the tests in between were built from synthetic pages I drew
from my own assumptions - so they could only ever confirm what I already
believed. Real pages kept finding faults the synthetic ones structurally
could not.

The engine already writes everything needed to skip all of that. With -v on,
each run saves the INPAINTED page (text erased, exactly what the typesetter
measures) into result/<run>/inpainted.png, and the
[mt_typeset] lines in result/log_*.txt carry every region's box, original
Japanese size and translated text.

So we can re-letter a real page locally: no GPU, no models, no translator, no
waiting. Change a constant, re-render, LOOK at it.

USAGE
-----
    python mt_typeset_replay.py                 # newest run, all pages
    python mt_typeset_replay.py --list          # what runs are available
    python mt_typeset_replay.py --out D:\\tmp    # write the PNGs somewhere

Writes replay_<page>.png next to this file (or --out).
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mt_typeset as T                                          # noqa: E402

ROOT = os.path.join(HERE, "..")
RESULT = os.path.abspath(os.path.join(ROOT, "result"))
FONT = os.path.abspath(os.path.join(ROOT, "fonts", "InkChange-Narrow.ttf"))

TS_RE = re.compile(
    r"\[mt_typeset\] box=\((\d+), (\d+), (\d+), (\d+)\) jp=(\d+) "
    r"conf=([\d.]+) area=(\d+)x(\d+) cap=(\d+)-(\d+) -> size=(\d+) "
    r"lines=(\d+) ['\"](.*)['\"]")     # %r flips to \" when the text has an '
TR_RE = re.compile(r"\[[\w.\-]*Translator\] \d+: .* => (.*)$")
SET_RE = re.compile(
    r"settings: SCALE=([\d.]+)% fill=([\d.]+) grow=([\d.]+) min=(\w+) "
    r"fixed=(\w+) offset=([-+]?\d+) bubble-fit=([\d.]+)")


def apply_settings(text):
    """Replay with the SAME knobs the real run used.

    Without this the replay silently used defaults - a different size floor,
    for one - so its numbers never matched the run being investigated.
    """
    m = SET_RE.search(text)
    if not m:
        return {}
    scale, fill, grow, mn, fx, off, fit = m.groups()
    env = {"MT_TS_SCALE": str(float(scale) / 100.0), "MT_FILL": fill,
           "MT_TS_GROW": grow, "MT_TS_OFFSET": off, "MT_DOWNSCALE": fit,
           "MT_MIN_FONT": "0" if mn == "auto" else mn,
           "MT_TS_FIXED": "0" if fx == "auto" else fx}
    os.environ.update(env)
    return env


class Block:
    """Minimal stand-in for the engine's TextBlock."""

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


def read_log(path):
    """-> ([page_regions, ...], [translations])

    A batch run writes several pages into one log, so regions are split on
    the engine's own per-page marker rather than guessed at.
    """
    pages, cur, trans = [], [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "Running rendering" in line:
                if cur:
                    pages.append(cur)
                cur = []
                continue
            m = TS_RE.search(line)
            if m:
                g = m.groups()
                cur.append((tuple(int(v) for v in g[:4]), int(g[4]),
                            g[12], int(g[10]), float(g[5])))
                continue
            m = TR_RE.search(line)
            if m:
                trans.append(m.group(1).strip())
    if cur:
        pages.append(cur)
    return [p for p in pages if p], trans


_ESC = re.compile(r"\\u([0-9a-fA-F]{4})|\\U([0-9a-fA-F]{8})")


def unescape(s):
    """Logs record non-ASCII as \\uXXXX - turn it back into the character.

    Left as-is, a full-width stop arrives as the eight literal characters
    "\\UFF0E", which is longer than the text it stands for and defeats
    clean_text entirely.
    """
    return _ESC.sub(lambda m: chr(int(m.group(1) or m.group(2), 16)), s)


def best_translation(logged, translations):
    """Recover the full string the renderer actually used.

    The debug line prints exactly clean_text(t).upper()[:40], so the right
    candidate is the one whose cleaned form has precisely that prefix -
    matching on a shorter slice picked up unrelated lines that merely
    started the same way ("AH" matched a whole sentence beginning "AH~...").
    """
    key = logged.rstrip()
    cands = [(t, T.clean_text(unescape(t)).upper()) for t in translations]
    if len(key) < 40:
        # Not truncated - the logged text IS the whole string, so anything
        # longer is a different line that merely starts the same way.
        hit = [t for t, c in cands if c == key]
        if hit:
            return unescape(hit[0])
    hit = [t for t, c in cands if c[:len(key)] == key]
    if hit:
        return unescape(max(hit, key=lambda t: len(T.clean_text(unescape(t)))))
    return logged


def runs():
    """Newest first: (dir, inpainted_path, page_size)."""
    out = []
    for d in sorted(glob.glob(os.path.join(RESULT, "*")), reverse=True):
        p = os.path.join(d, "inpainted.png")
        if os.path.isfile(p):
            out.append((d, p))
    return out


def logs():
    return sorted(glob.glob(os.path.join(RESULT, "log_*.txt")), reverse=True)


def fits_page(page_regions, size):
    w, h = size
    return all(b[2] <= w + 8 and b[3] <= h + 8 for b, _, _, _, _ in page_regions)


def _run_ms(d):
    """Epoch milliseconds the engine puts at the front of each result dir."""
    m = re.match(r"(\d{12,})-", os.path.basename(d))
    return int(m.group(1)) if m else None


def _log_ms(path):
    """log_YYYYMMDDHHMMSS.txt (the PC's local time) -> epoch ms."""
    import datetime
    m = re.search(r"log_(\d{14})", os.path.basename(path))
    if not m:
        return None
    try:
        return int(datetime.datetime.strptime(
            m.group(1), "%Y%m%d%H%M%S").timestamp() * 1000)
    except Exception:
        return None


def pick_window(runs_oldest_first, pages, log_path):
    """The consecutive result dirs that belong to THIS log.

    Taking the newest N dirs was only right for the newest log; with
    --log on an older one every page was paired with the wrong artwork
    (and then skipped as "order is off"). Pages are still paired BY ORDER
    inside the window; the window is the one whose pages all fit and which
    starts closest after the log was opened.
    """
    n = len(pages)
    t0 = _log_ms(log_path)
    best = None
    for i in range(0, len(runs_oldest_first) - n + 1):
        win = runs_oldest_first[i:i + n]
        try:
            if not all(fits_page(p, Image.open(w[1]).size)
                       for p, w in zip(pages, win)):
                continue
        except Exception:
            continue
        ms = _run_ms(win[0][0])
        # runs that START before the log opened cannot belong to it; the
        # 12 h slack absorbs any timezone difference between machines
        gap = (ms - t0) if (ms is not None and t0 is not None) else 0
        score = abs(gap) if gap >= -12 * 3600 * 1000 else float("inf")
        if best is None or score < best[0]:
            best = (score, win)
    return best[1] if best else runs_oldest_first[-n:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    available = runs()
    if args.list or not available:
        print("inpainted pages found in result/:")
        for d, p in available:
            print("   %-52s %s" % (os.path.basename(d), Image.open(p).size))
        print("\nlogs:")
        for l in logs()[:8]:
            print("   " + os.path.basename(l))
        return 0 if available else 1

    os.makedirs(args.out, exist_ok=True)
    log_path = args.log or logs()[0]
    raw = open(log_path, "r", encoding="utf-8", errors="replace").read()
    used_env = apply_settings(raw)
    if used_env:
        print("replaying with the run's own settings: %s"
              % " ".join("%s=%s" % kv for kv in sorted(used_env.items())))
    pages, translations = read_log(log_path)
    if not pages:
        print("No [mt_typeset] lines in %s - run a page with the typesetter "
              "selected first." % os.path.basename(log_path))
        return 1
    print("log: %s  (%d page(s), %d regions)"
          % (os.path.basename(log_path), len(pages),
             sum(len(p) for p in pages)))

    # The engine writes one result dir per page, in processing order, so pair
    # them BY ORDER. Matching on image size instead silently mis-paired pages
    # whenever two pages shared dimensions - and then every balloon
    # measurement was taken from the wrong artwork.
    runs_oldest_first = list(reversed(available))
    if len(runs_oldest_first) >= len(pages):
        runs_oldest_first = pick_window(runs_oldest_first, pages, log_path)
    else:
        print("  only %d inpainted pages on disk for %d logged pages"
              % (len(runs_oldest_first), len(pages)))

    for idx, page_regions in enumerate(pages, 1):
        if idx > len(runs_oldest_first):
            break
        target = runs_oldest_first[idx - 1]
        if not fits_page(page_regions, Image.open(target[1]).size):
            print("  page %d: regions do not fit %s - order is off, skipping"
                  % (idx, os.path.basename(target[0])))
            continue
        img = np.array(Image.open(target[1]).convert("RGB"))
        blocks = [Block(box, jp, best_translation(txt, translations))
                  for box, jp, txt, _, _ in page_regions]
        print("\npage %d  <- %s  %s"
              % (idx, os.path.basename(target[0]), img.shape[1::-1]))
        out = T.render_from_engine(img, blocks, FONT, original_img=img)
        dest = os.path.join(args.out, "replay_page%d.png" % idx)
        Image.fromarray(out).save(dest)
        print("  wrote %s" % dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
