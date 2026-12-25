"""
mt_speed.py  -  skip the debug images nobody keeps
===================================================
The app runs the engine with -v, because -v is what writes inpainted.png
(needed by the offline replay tool) and the log file. But -v also writes,
for EVERY page, six more full-size debug PNGs - input, mask_raw,
bboxes_unfiltered, bboxes, inpaint_input, mask_final - plus one small PNG
per text line (result/.../ocrs/). The app deletes all of them as soon as
the run ends (_prune_debug_output keeps only inpainted.png).

Writing them cost ~0.5 s per page at 1190x1684 and ~1.8 s per page on a
page the "Auto - enlarge small pages" option has doubled - measured, with
the engine's own cv2.imwrite - for files that are thrown away unread.

install() wraps cv2.imwrite so those files are simply not written, and
ONLY those files: the name must be one of the six below (or sit in an
"ocrs" folder) AND the path must be inside a "result" folder. Everything
else - inpainted.png, final.png, the translated pages, any other caller -
goes straight to the real cv2.imwrite, unchanged.

Opt-in: does nothing unless MT_SKIP_DEBUG_IMAGES=1 (the app sets it).
Never raises: any problem leaves the engine exactly as it was.
"""

from __future__ import annotations

import os

# Written with -v, deleted by the app unread.
SKIP_NAMES = frozenset({
    "input.png", "mask_raw.png", "bboxes_unfiltered.png", "bboxes.png",
    "inpaint_input.png", "mask_final.png",
})
# Never skipped, whatever else changes: the replay tool needs inpainted.png,
# and final.png is cheap insurance for the GUI's single-image fallback.
KEEP_NAMES = frozenset({"inpainted.png", "final.png"})


def should_skip(filename) -> bool:
    """True only for a known debug image inside a result folder."""
    try:
        parts = [p for p in str(filename).replace("\\", "/").split("/") if p]
    except Exception:
        return False
    if len(parts) < 2:
        return False
    name = parts[-1].lower()
    dirs = [p.lower() for p in parts[:-1]]
    if name in KEEP_NAMES or "result" not in dirs:
        return False
    if name in SKIP_NAMES:
        return True
    # per-line OCR crops: result/ocrs/<n>.png or result/<run>/ocrs/<n>.png
    return "ocrs" in dirs[dirs.index("result"):] and name.endswith(".png")


def install_lossless_webp(env=None) -> bool:
    """Save .webp pages LOSSLESSLY when MT_LOSSLESS_WEBP=1.

    The engine saves a translated page in its input format with
    img.save(path, quality=100). For WebP that is still LOSSY: measured on
    the 2026-09-28 pages, one save altered 27% of all pixels of an untouched
    page, softening every line of the artwork - the "smudged" look far from
    any erased text. Lossless WebP keeps every pixel (0.00% changed), keeps
    the .webp name, and costs ~2.3x the file size (~0.7 MB/page).
    Only affects saves to *.webp through PIL; JPEG/PNG are untouched.
    """
    env = os.environ if env is None else env
    if str(env.get("MT_LOSSLESS_WEBP", "0")).strip() != "1":
        return False
    try:
        from PIL import Image
    except Exception:
        return False
    real = getattr(Image.Image.save, "_mt_real", None) or Image.Image.save

    def save(self, fp, format=None, **params):
        try:
            name = fp if isinstance(fp, (str, bytes, os.PathLike)) else getattr(fp, "name", "")
            is_webp = (str(format or "").upper() == "WEBP"
                       or str(os.fspath(name) if name else "").lower().endswith(".webp"))
            if is_webp and "lossless" not in params:
                params = dict(params)
                params.pop("quality", None)
                params["lossless"] = True
                params.setdefault("method", 4)
        except Exception:
            pass
        return real(self, fp, format, **params)

    save._mt_real = real
    try:
        Image.Image.save = save
    except Exception:
        return False
    return True


def _has_cjk(text) -> bool:
    """Any kana, kanji or hangul at all."""
    for ch in text:
        o = ord(ch)
        if (0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0x3400 <= o <= 0x4DBF
                or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF
                or 0xFF66 <= o <= 0xFF9F or 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF):
            return True
    return False


def keep_original(src, dst, env=None) -> bool:
    """Should the engine leave this region UNTOUCHED (not erased, not lettered)?

    The engine already does this when the translation equals the original
    ("Translation identical to original"). Its comparison is a plain
    lower(), so full-width letters defeat it: OCR read the book spines on
    a shelf (page 6, 2026-09-28) as "ａｒｉｐｈ－", the translator returned
    "ariph-", the two did not compare equal, and the shelf was ERASED and
    "ARIPH-" printed over a white smear.

    With MT_KEEP_ORIGINAL=1 (the app sets it):
      * the comparison ignores width, case and spacing (NFKC), and
      * a region whose source has no Japanese/Chinese/Korean script at all
        but does have Latin letters is kept as drawn. Latin text in a
        Japanese page is either already English or a misread of line art;
        either way erasing it can only do harm.
    Without it: exactly the engine's own test.
    """
    s, d = (src or ""), (dst or "")
    stock = s.lower().strip() == d.lower().strip()
    env = os.environ if env is None else env
    if str(env.get("MT_KEEP_ORIGINAL", "0")).strip() != "1":
        return stock
    try:
        import unicodedata

        def norm(t):
            return "".join(unicodedata.normalize("NFKC", t).casefold().split())
        if stock or (norm(s) and norm(s) == norm(d)):
            return True
        ns = unicodedata.normalize("NFKC", s)
        if not _has_cjk(ns) and any(c.isascii() and c.isalpha() for c in ns):
            return True
    except Exception:
        return stock
    return stock


def install(env=None) -> bool:
    """Wrap cv2.imwrite if MT_SKIP_DEBUG_IMAGES=1. Safe to call repeatedly."""
    env = os.environ if env is None else env
    try:
        install_lossless_webp(env)
    except Exception:
        pass
    if str(env.get("MT_SKIP_DEBUG_IMAGES", "0")).strip() != "1":
        return False
    try:
        import cv2
    except Exception:
        return False
    real = getattr(cv2.imwrite, "_mt_real", None) or cv2.imwrite

    def imwrite(filename, img, *args, **kwargs):
        try:
            if should_skip(filename):
                return True            # what cv2.imwrite returns on success
        except Exception:
            pass
        return real(filename, img, *args, **kwargs)

    imwrite._mt_real = real
    try:
        cv2.imwrite = imwrite
    except Exception:
        return False
    return True


if __name__ == "__main__":                                   # self-test
    import sys
    import tempfile

    ok = True

    def check(name, cond):
        global ok
        print(("  PASS  " if cond else "  FAIL  ") + name)
        ok = ok and bool(cond)

    for n in sorted(SKIP_NAMES):
        check("skips result/<run>/" + n, should_skip("result/1790-abc/" + n))
    check("Windows paths too",
          should_skip(r"C:\Some Folder\result\1790-x\bboxes.png"))
    check("keeps inpainted.png", not should_skip("result/1790-x/inpainted.png"))
    check("keeps final.png", not should_skip("result/1790-x/final.png"))
    check("keeps result/final.png (GUI fallback)", not should_skip("result/final.png"))
    check("skips OCR crops", should_skip("result/ocrs/3.png")
          and should_skip(r"result\1790-x\ocrs\12.png"))
    check("never touches the translated pages",
          not should_skip(r"C:\Temp\mt_in_x-translated\input.png")
          and not should_skip(r"C:\Temp\mt_in_x-translated\1.webp"))
    check("a folder merely NAMED like a debug file is not a result folder",
          not should_skip("output/input.png") and not should_skip("input.png"))
    check("case-insensitive", should_skip(r"RESULT\x\MASK_RAW.PNG"))
    check("garbage never raises", should_skip(None) is False
          and should_skip(12345) is False)

    try:
        import cv2
        import numpy as np
    except Exception:
        print("  (OpenCV not installed here - wrapper tests skipped)")
        cv2 = None
    if cv2 is not None:
        plain = cv2.imwrite

        def real(path, img, *more):       # cv2's own cannot write to a folder with an accent
            done, data = cv2.imencode(os.path.splitext(path)[1], img, *more)
            data.tofile(path)
            return done
        cv2.imwrite = real
        check("off by default", install({}) is False and cv2.imwrite is real)
        check("on when asked", install({"MT_SKIP_DEBUG_IMAGES": "1"}) is True)
        check("installing twice does not stack wrappers",
              install({"MT_SKIP_DEBUG_IMAGES": "1"})
              and cv2.imwrite._mt_real is real)
        d = tempfile.mkdtemp()
        img = np.zeros((20, 30, 3), np.uint8)
        run = os.path.join(d, "result", "1790-x")
        os.makedirs(run)
        check("skipped write still reports success",
              cv2.imwrite(os.path.join(run, "bboxes.png"), img) is True)
        check("...and wrote nothing", not os.path.exists(os.path.join(run, "bboxes.png")))
        check("inpainted.png is really written",
              cv2.imwrite(os.path.join(run, "inpainted.png"), img)
              and os.path.isfile(os.path.join(run, "inpainted.png")))
        out = os.path.join(d, "pages-translated")
        os.makedirs(out)
        check("output pages are really written",
              cv2.imwrite(os.path.join(out, "input.png"), img)
              and os.path.isfile(os.path.join(out, "input.png")))
        check("extra imwrite arguments pass through",
              cv2.imwrite(os.path.join(out, "q.jpg"), img,
                          [cv2.IMWRITE_JPEG_QUALITY, 90])
              and os.path.isfile(os.path.join(out, "q.jpg")))
        cv2.imwrite = real

    try:
        from PIL import Image
        import io
        import numpy as np
        d2 = tempfile.mkdtemp()
        rng = np.random.default_rng(1)
        pic = Image.fromarray(rng.integers(0, 256, (60, 80, 3), dtype=np.uint8))
        realsave = Image.Image.save
        check("lossless webp: off by default", install_lossless_webp({}) is False
              and Image.Image.save is realsave)
        pic.save(os.path.join(d2, "lossy.webp"), quality=100)
        lossy = np.asarray(Image.open(os.path.join(d2, "lossy.webp")).convert("RGB"))
        check("(control) quality=100 webp IS lossy", not np.array_equal(lossy, np.asarray(pic)))
        check("lossless webp: on when asked", install_lossless_webp({"MT_LOSSLESS_WEBP": "1"}))
        pic.save(os.path.join(d2, "page.webp"), quality=100)       # exactly the engine's call
        back = np.asarray(Image.open(os.path.join(d2, "page.webp")).convert("RGB"))
        check("engine's save(path, quality=100) now keeps every pixel",
              np.array_equal(back, np.asarray(pic)))
        buf = io.BytesIO()
        pic.save(buf, format="WEBP", quality=90)
        check("file objects with format=WEBP are lossless too",
              np.array_equal(np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")),
                             np.asarray(pic)))
        pic.save(os.path.join(d2, "page.jpg"), quality=95)
        check("JPEG saves are untouched (still lossy JPEG)",
              Image.open(os.path.join(d2, "page.jpg")).format == "JPEG")
        pic.save(os.path.join(d2, "page.png"))
        check("PNG saves still work", Image.open(os.path.join(d2, "page.png")).format == "PNG")
        check("installing twice does not stack", install_lossless_webp({"MT_LOSSLESS_WEBP": "1"})
              and Image.Image.save._mt_real is realsave)
        Image.Image.save = realsave
    except ImportError:
        print("  (Pillow/numpy not installed here - lossless tests skipped)")

    on = {"MT_KEEP_ORIGINAL": "1"}
    check("keep-original: off = the engine's own test exactly",
          keep_original("ａｒｉｐｈ－", "ariph-", {}) is False
          and keep_original("もみ", "もみ", {}) is True)
    check("keep-original: full-width misread of line art is left alone",
          keep_original("ａｒｉｐｈ－", "ariph-", on))
    check("keep-original: Latin already in the art is left alone",
          keep_original("OK", "Okay", on) and keep_original("ＮＧ", "No good", on))
    check("keep-original: Japanese is still translated",
          not keep_original("好きです！", "I like you!", on)
          and not keep_original("１８歳（成人）", "18 years old (adult)", on)
          and not keep_original("○○君", "OO-kun", on)
          and not keep_original("はぁ〜ん", "Haaaan", on))
    check("keep-original: punctuation-only and empty are unchanged",
          not keep_original("！！", "!!!", on) and keep_original("", "", on))

    print("\nALL PASS" if ok else "\nFAILURES ABOVE")
    sys.exit(0 if ok else 1)
