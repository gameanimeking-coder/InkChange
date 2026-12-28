"""
InkChange - desktop app (GUI)
====================================
The window of the app; the work is done by our own engine, app/mtengine.

Features:
  - Drag images or folders onto the window (or use the Browse buttons)
  - Batch: translate many images / whole folders at once
  - Translator dropdown: the built-in AI (offline) + your own providers
  - Renderer + font-size controls (helps vertical / non-bubble text)
  - Dark / Light mode (remembered between runs)
  - Real progress bar with percentage, elapsed time and ETA
  - Watermark BOX tool: draw a box over the watermark on one page and it is
    blanked on every page before translating (works for any wording/position,
    never touches dialogue). A "Skip" toggle bypasses it entirely.
  - Before/after preview (Original with the box, and the translated Result)
  - Built-in diagnostic log pane
"""

import os
import re
import sys
import time
import json
import queue
import shutil
import tempfile
import threading
import subprocess
from collections import Counter

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import mt_home
import mt_screens
import mt_services
import mt_update
import mt_works
from mt_look import PALETTES, windows_theme

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    _HAS_DND = True
except Exception:
    _HAS_DND = False

try:
    from PIL import Image, ImageTk, ImageDraw
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False


# --------------------------------------------------------------------------- #
#  Paths / constants                                                           #
# --------------------------------------------------------------------------- #
APP_DIR = os.path.dirname(os.path.abspath(__file__))


ROOT = os.path.dirname(APP_DIR)
BASE = ROOT
FONTS_DIR = os.path.join(ROOT, "fonts")
PRIVATE, SHELF = mt_home.PRIVATE, mt_home.SHELF      # what is the user's, and what can be made again
RESULT_DIR = os.path.join(SHELF, "result")     # the engine's kept "inpainted" pages


def _find_pyexe():
    """Python that runs the engine: the installed venv, or a portable
    'runtime' folder, or (last resort) whatever Python is running us."""
    for c in (os.path.join(ROOT, "venv", "Scripts", "python.exe"),
              os.path.join(ROOT, "runtime", "python.exe")):
        if os.path.isfile(c):
            return c
    return sys.executable


PYEXE = _find_pyexe()
DEFAULT_OUTPUT = mt_home.OUTPUT
SETTINGS_FILE = os.path.join(PRIVATE, "gui_settings.json")


def _load_output_path(saved):
    """The saved output folder, valid wherever this project folder now sits.
    Inside the project it is stored relative ("output"), so a moved folder
    keeps writing next to itself. An old absolute path whose parent no longer
    exists (the project was moved or the drive is gone) falls back to the
    default instead of silently recreating the old location."""
    if not saved:
        return DEFAULT_OUTPUT
    if not os.path.isabs(saved):
        return os.path.normpath(os.path.join(ROOT, saved))
    if os.path.isdir(os.path.dirname(os.path.normpath(saved))):
        return saved
    return DEFAULT_OUTPUT


def _store_output_path(path):
    """Relative to the project when inside it, so the setting survives moves."""
    path = os.path.normpath(path or DEFAULT_OUTPUT)
    try:
        rel = os.path.relpath(path, ROOT)
    except ValueError:          # another drive
        return path
    return path if rel.startswith("..") else rel

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")

TRANSLATORS = {
    # The app's own model (mtengine/builtin.py): one fixed model, nothing to
    # set up. Every other AI, on this PC or in the cloud, is set up in the
    # "AI setup" window (mt_aisetup.py) and joins this list.
    "Built-in AI  (offline, free - no setup)": "builtin",
    "Built-in AI  (Qwen3.5 4B)": "builtin",
}
# which model of mtengine/builtin.py each of them is; the first label is older than the choice (user, 2026-12-28)
BUILTIN_MODELS = {"Built-in AI  (offline, free - no setup)": "gemma", "Built-in AI  (Qwen3.5 4B)": "qwen"}
PROVIDER_PREFIX = "My AI:  "
NO_TRANSLATOR = "No Translator  (switched off)"          # the only built-in model was switched off in the options

DETECTORS = {
    "Default  (Vulkan GPU, recommended)": "default_vulkan",
}
UPSCALES = {
    "Auto - enlarge small pages (recommended)": -1,
    "Off": 0,
    "Always 2x": 2,
    "Always 3x": 3,
}

# Below this, a page is too small for English to be legible no matter how
# well it is fitted. A 480x680 web thumbnail leaves bubbles 36 px wide -
# "then please throw him out of that book" lands at 8 px there, and no
# typesetting fixes that, because the room simply is not on the page.
# Enlarging first also gives the detector, the OCR and the inpainter more
# to work with, which is where the smudges that break balloon measurement
# come from in the first place.
AUTO_UPSCALE_TARGET = 1600          # desired long side, in pixels
AUTO_UPSCALE_MAX = 3                # never more than this


def auto_upscale_ratio(w, h, target=AUTO_UPSCALE_TARGET, cap=AUTO_UPSCALE_MAX):
    """Whole-number enlargement that brings the long side near `target`.

    Rounding to the nearest whole number left 1077-1200 px pages (1.3-1.5x
    short of the target) un-enlarged, and their English came out at 6-11 px
    (2026-09-29, book 2 pages 1 and 8). A page at least 1.3x short is now
    doubled.
    """
    longest = max(int(w), int(h))
    if longest <= 0:
        return 1
    need = float(target) / longest
    ratio = int(round(need))
    if ratio < 2 and need >= 1.3:
        ratio = 2
    return max(1, min(int(cap), ratio))
LANGS = {
    "English": "ENG", "Chinese (Simplified)": "CHS", "Korean": "KOR",
    "Spanish": "ESP", "French": "FRA", "German": "DEU", "Russian": "RUS",
    "Portuguese (BR)": "PTB", "Italian": "ITA",
}
# Inpainting cost scales with AREA, and this caps the longer side. On a
# 1280x1796 page, 1536 ran at 1096x1536 and took 6.3 s of a 25 s page.
# Those times were the old engine's. Measured again 2026-12-22 with ours on a
# 984x1400 page: 1024 = 0.5 s, 1.7 GB graphics memory; full size = 0.9 s,
# 2.9 GB, sharper lines and about 8% less damage to the art. With less than
# 6 GB (mt_perf) larger pages are done in pieces of 1024.
INPAINT_SIZES = {
    "Sharp (1536)  - recommended": 1536,
    "Balanced (1024)": 1024,
    "Faster (768)": 768,
    "Fastest (512)  - simple pages": 512,
    "Sharpest (2048)  - slowest": 2048,
    "Maximum (2560)": 2560,
}
WM_FILLS = {
    "Auto solid  (recommended)": "auto",
    "Inpaint  (busy backgrounds)": "inpaint",
    "White": "white",
    "Black": "black",
}
# Lettering fonts (fonts/ folder).
FONT_CHOICES = {
    "InkChange Narrow  (our own, fits bubbles best)": "InkChange-Narrow.ttf",
    "InkChange": "InkChange-Regular.ttf",
    "Comic Shanns 2": "comic shanns 2.ttf",
    "Noto Sans  (plain, every language)": "NotoSansMonoCJK-VF.ttf.ttc",
}
def fonts_here():
    """The fonts that are really in the folder."""
    return {name: f for name, f in FONT_CHOICES.items()
            if not f or os.path.isfile(os.path.join(FONTS_DIR, f))}


GLOSSARY_FILE = "glossary.txt"       # English out - post-translation
PRE_GLOSSARY_FILE = "glossary_jp.txt"  # Japanese in - pre-translation
# How full to pack a bubble, and how far text may grow past the original size.
# A new PC starts with the settings every test ran with: Compact, Maximum, 2.6. The
# engine alone (translate.bat) has the same ones (selftest checks it, 2026-12-23).
TEXT_SIZE_PREF = {
    # (fill, grow_engine, grow_typesetter)
    #   fill             how full a bubble is packed (both renderers)
    #   grow_engine      unused (the old renderer's limit)
    #   grow_typesetter  our size limit for text OUTSIDE a bubble, as a
    #                    multiple of the original Japanese (1.0 = keep it)
    "Balanced": (0.92, 1.8, 1.00),
    "Compact  (more breathing room)": (0.80, 1.4, 0.85),
    "Large  (fills bubbles)": (1.00, 2.2, 1.35),
}
SENSITIVITY = {
    "Normal": "normal",
    "High  (catch faint / small text)": "high",
    "Maximum  (catch everything)": "max",
}
BOX_PADDING = {
    "Normal (2.3)": 2.3,
    "Wider (2.6)  - avoids clipped characters": 2.6,
    "Widest (3.0)": 3.0,
}


# --------------------------------------------------------------------------- #
#  Pure helpers (unit-tested separately)                                       #
# --------------------------------------------------------------------------- #
def build_config(translator_key, target_lang, renderer, font_size_offset,
                 inpainter="lama_large", inpainting_size=2048, mask_dilation=10,
                 ocr="48px", detector="default", upscale_ratio=0, uppercase=False,
                 font_size=0, sensitivity="normal", box_padding=2.3, font_min=0,
                 gpt_config_path=None):
    render = {"renderer": renderer, "font_size_offset": int(font_size_offset),
              "uppercase": bool(uppercase)}
    if font_size and int(font_size) > 0:
        # Fixed size stops huge text spilling out of bubbles.
        render["font_size"] = int(font_size)
    if font_min and int(font_min) > 0:
        # Floor in PIXELS - stops text collapsing to unreadable sizes.
        render["font_size_minimum"] = int(font_min)
    det = {"detector": detector, "unclip_ratio": float(box_padding)}
    # Lower thresholds = catches more/fainter text (fixes missed lines).
    if sensitivity == "high":
        det.update({"text_threshold": 0.4, "box_threshold": 0.5})
    elif sensitivity == "max":
        det.update({"text_threshold": 0.3, "box_threshold": 0.4})
    cfg = {
        "render": render,
        "translator": {
            "translator": translator_key, "target_lang": target_lang,
        },
        "inpainter": {"inpainter": inpainter, "inpainting_size": int(inpainting_size)},
        "detector": det,
        "ocr": {"ocr": ocr, "use_mocr_merge": (ocr in ("mocr", "baberu"))},
        "mask_dilation_offset": int(mask_dilation),
    }
    if gpt_config_path:
        # The GPT translators do NOT read their settings from this file.
        # Config is a pydantic model that silently drops unknown keys, and
        # ConfigGPT loads a SEPARATE file named by translator.gpt_config.
        # Writing temperature/prompt here looked right and did nothing.
        cfg["translator"]["gpt_config"] = gpt_config_path
    return cfg


def build_gpt_config(steady=False):
    """Settings for the LLM translators, written to their own file.

    ConfigGPT looks each key up from the most specific prefix down to the
    bare name, so top level here covers custom_openai / chatgpt / gemini
    alike without one entry per provider.
    """
    gpt = {}
    if steady:
        # temperature 0.5 makes the SAME page come back worded differently
        # each run - "With my mother?!" one time, "With my mom?!" the next.
        # Shorter text fits a bigger font, so sizes appear to change on
        # their own and any A/B comparison is meaningless. 0 = repeatable.
        gpt["temperature"] = 0.0
        gpt["top_p"] = 1.0
    return gpt


_ESCAPES = re.compile(r"\x1b?\[[0-9;]*m")


def clean_line(line):
    """A line of the engine's output as it goes into the log; "" = leave out.

    The graphics library writes its warnings in two-byte text: every other
    character arrives as a zero, and Windows ends copied text at the first
    zero. Copying the log lost everything after it (2026-12-21)."""
    if "\0" not in line and "\x1b" not in line:
        return line
    out = _ESCAPES.sub("", line.replace("\0", "")).strip()
    if not out or "VerifyEachNodeIsAssignedToAnEp" in out:     # harmless, on every page
        return ""
    return out + "\n"


def build_command(pyexe, inputs, out_dir, config_path, extra=None):
    cmd = [pyexe, "-X", "utf8", "-m", "mtengine", "local", "-v"]
    cmd += ["-i"] + list(inputs)
    if out_dir:
        cmd += ["-o", out_dir]
    cmd += ["--config-file", config_path]
    if extra:
        cmd += list(extra)
    return cmd


def looks_like_image(path):
    return os.path.isfile(path) and path.lower().endswith(IMAGE_EXTS)


def natural_key(name):
    """2.webp before 10.webp."""
    return [(1, int(p), "") if p.isdigit() else (0, 0, p) for p in re.split(r"(\d+)", name.lower())]


def list_all_images(items):
    out = []
    for p in items:
        if os.path.isdir(p):
            for r, dirs, files in os.walk(p):
                dirs.sort(key=natural_key)           # ch 2 before ch 10
                for f in sorted(files, key=natural_key):
                    if f.lower().endswith(IMAGE_EXTS):
                        out.append(os.path.join(r, f))
        elif looks_like_image(p):
            out.append(p)
    return out


def list_result_pages(out_dir):
    """The pages a run saved, in reading order. Subfolders ("previous", or
    any the user keeps there) hold other runs: listing them too made one run
    look like the book was translated twice (2026-12-21)."""
    try:
        names = sorted(os.listdir(out_dir), key=natural_key)
    except OSError:
        return []
    return [p for p in (os.path.join(out_dir, n) for n in names)
            if p.lower().endswith(IMAGE_EXTS) and os.path.isfile(p)]


def save_as(draft, dest):
    """The new drawing in the place of the finished page, in that file's own format."""
    end = os.path.splitext(dest)[1].lower()
    new = dest + ".new"
    with Image.open(draft) as im:
        im = im.convert("RGB")
        if end in (".jpg", ".jpeg"):
            im.save(new, format="JPEG", quality=100, subsampling=0)
        elif end == ".webp":
            im.save(new, format="WEBP", lossless=True, quality=100)
        else:
            im.save(new, format={".bmp": "BMP", ".tif": "TIFF", ".tiff": "TIFF"}.get(end, "PNG"))
    os.replace(new, dest)                      # a full disk must not cost the finished page
    os.remove(draft)


def free_folder(parent, name):
    """parent\\name, or "name (2)" when an earlier run left one there: nothing is overwritten."""
    path, n = os.path.join(parent, name), 1
    while os.path.exists(path):
        n += 1
        path = os.path.join(parent, "%s (%d)" % (name, n))
    return path


def count_images_in(paths):
    return len(list_all_images(paths))


def _drop_old_work_folders(older_than=24 * 3600):
    """Closing the app in the middle of a run leaves that run's working copy
    of the pages in the temp folder. Remove such leftovers after a day."""
    tmp = tempfile.gettempdir()
    try:
        names = [n for n in os.listdir(tmp) if re.fullmatch(r"mt_in_\w{8}(-translated)?", n)]
    except OSError:
        return
    for n in names:
        p = os.path.join(tmp, n)
        try:
            if time.time() - os.path.getmtime(p) > older_than:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


def count_images_recursive(folder):
    n = 0
    if os.path.isdir(folder):
        for _r, _d, files in os.walk(folder):
            n += sum(1 for f in files if f.lower().endswith(IMAGE_EXTS))
    return n


def format_duration(seconds):
    if seconds is None or seconds < 0:
        return "--:--"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def compute_eta(done, total, elapsed):
    if done <= 0 or total <= 0 or done >= total:
        return None
    return (elapsed / done) * (total - done)


def frac_box_to_px(box, w, h):
    x1, y1, x2, y2 = box
    px = (int(round(min(x1, x2) * w)), int(round(min(y1, y2) * h)),
          int(round(max(x1, x2) * w)), int(round(max(y1, y2) * h)))
    return (max(0, px[0]), max(0, px[1]), min(w, px[2]), min(h, px[3]))


def _sample_fill(rgb_img, box_px):
    x1, y1, x2, y2 = box_px
    W, H = rgb_img.size
    px = rgb_img.load()
    samples, ring = [], 3
    stepx = max(1, (x2 - x1) // 20)
    stepy = max(1, (y2 - y1) // 20)
    for x in range(x1, x2, stepx):
        for y in (y1 - ring, y2 + ring):
            if 0 <= x < W and 0 <= y < H:
                samples.append(px[x, y])
    for y in range(y1, y2, stepy):
        for x in (x1 - ring, x2 + ring):
            if 0 <= x < W and 0 <= y < H:
                samples.append(px[x, y])
    if not samples:
        return (255, 255, 255)
    return Counter(samples).most_common(1)[0][0]


def clean_watermark(pil_img, frac_box, fill="auto"):
    """Return a copy of the image with the fractional box cleaned.

    fill:
      "auto"    - solid fill with the sampled background colour (cleanest on
                  plain margins; default)
      "inpaint" - reconstruct the box from surroundings (best over artwork)
      "white" / "black" - solid colour
    """
    img = pil_img.convert("RGB").copy()
    w, h = img.size
    x1, y1, x2, y2 = frac_box_to_px(frac_box, w, h)
    if x2 <= x1 or y2 <= y1:
        return img
    if fill == "inpaint":
        try:
            import cv2
            import numpy as np
            arr = np.array(img)[:, :, ::-1].copy()  # RGB -> BGR
            mask = np.zeros((h, w), np.uint8)
            mask[y1:y2, x1:x2] = 255
            res = cv2.inpaint(arr, mask, 3, cv2.INPAINT_TELEA)
            return Image.fromarray(res[:, :, ::-1])
        except Exception:
            pass  # fall back to a solid fill if OpenCV isn't available
        color = _sample_fill(img, (x1, y1, x2, y2))
    elif fill == "white":
        color = (255, 255, 255)
    elif fill == "black":
        color = (0, 0, 0)
    else:
        color = _sample_fill(img, (x1, y1, x2, y2))
    ImageDraw.Draw(img).rectangle((x1, y1, x2, y2), fill=color)
    return img


def prepare_cleaned_copies(items, frac_box, dest_dir, fill="auto"):
    """Write watermark-blanked copies of every input image into dest_dir."""
    os.makedirs(dest_dir, exist_ok=True)
    written, used = [], set()
    for src in list_all_images(items):
        base = os.path.basename(src)
        name, i = base, 1
        while name in used:
            n, e = os.path.splitext(base)
            name = f"{n}_{i}{e}"
            i += 1
        used.add(name)
        dst = os.path.join(dest_dir, name)
        img = Image.open(src)
        clean_watermark(img, frac_box, fill).save(dst)
        written.append(dst)
    return written


def parse_dnd_paths(data):
    paths, buf, in_brace = [], "", False
    for ch in data:
        if ch == "{":
            in_brace, buf = True, ""
        elif ch == "}":
            in_brace = False
            paths.append(buf); buf = ""
        elif ch == " " and not in_brace:
            if buf:
                paths.append(buf); buf = ""
        else:
            buf += ch
    if buf:
        paths.append(buf)
    return [p for p in paths if p]


def opt(mapping, label, default_index=0):
    """Look up a dropdown label safely.

    Saved settings can hold a label from an older version; never raise - fall
    back to the default choice instead (this used to silently kill the button).
    """
    if label in mapping:
        return mapping[label]
    return list(mapping.values())[default_index]


def load_settings():
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(d):
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
#  The app                                                                     #
# --------------------------------------------------------------------------- #
class App(mt_screens.Screens):
    """The work and the settings; what it looks like is in mt_screens.py."""

    # the drawing part uses these from here
    SHELF, PRIVATE = SHELF, PRIVATE
    ROOT, TEXT_SIZE_PREF, SENSITIVITY, BOX_PADDING = ROOT, TEXT_SIZE_PREF, SENSITIVITY, BOX_PADDING
    UPSCALES, INPAINT_SIZES, WM_FILLS, PROVIDER_PREFIX = UPSCALES, INPAINT_SIZES, WM_FILLS, PROVIDER_PREFIX
    BUILTIN_MODELS = BUILTIN_MODELS
    list_all_images, looks_like_image = staticmethod(list_all_images), staticmethod(looks_like_image)
    natural_key, parse_dnd_paths = staticmethod(natural_key), staticmethod(parse_dnd_paths)
    frac_box_to_px, _fonts_here = staticmethod(frac_box_to_px), staticmethod(lambda: list(fonts_here()))
    _languages = staticmethod(lambda: list(LANGS))

    def __init__(self, root):
        self.root = root
        self.proc = None
        self.log_queue = queue.Queue()
        self.settings = load_settings()
        # Anime Ace is gone (2026-12-25): settings that still name it get our own font.
        if str(self.settings.get("font", "")).startswith("Anime Ace"):
            self.settings.pop("font")
        # Our own font was called Inkbubble until the app became InkChange (2026-12-26).
        if str(self.settings.get("font", "")).startswith("Inkbubble"):
            self.settings["font"] = self.settings["font"].replace("Inkbubble", "InkChange", 1)
        # The erase margin was tuned for the old engine: 30 was its default, 10 is
        # ours (2026-12-22). Move the old default over once; a later choice stays.
        if not self.settings.get("erase_margin_default"):
            self.settings["erase_margin_default"] = True
            if self.settings.get("mask_dilation") == 30:
                self.settings["mask_dilation"] = 10
        # The three old API windows became one (2026-12-21).
        mt_services.migrate(self.settings, PROVIDER_PREFIX)
        # One-off migration. "Off" was the old DEFAULT, not a decision
        # anyone made, and leaving it off is why a 480px page came out with
        # 8 px lettering. Anyone who genuinely wants it off can set it
        # again; this only ever fires once.
        if not self.settings.get("upscale_auto_default"):
            self.settings["upscale_auto_default"] = True
            if self.settings.get("upscale") in (None, "Off"):
                self.settings["upscale"] = list(UPSCALES)[0]
        # A new PC looks the way Windows is set; one that has a theme keeps it.
        if "theme" not in self.settings:
            self.settings["theme_like_windows"] = True
        self.theme = windows_theme() if self.settings.get("theme_like_windows") else self.settings.get("theme", "dark")
        if self.theme not in PALETTES:
            self.theme = "dark"
        self.ui_scale = self.settings.get("ui_scale", "Normal")

        # the run
        self.busy = False                    # from the click on Translate to the last page saved
        self._stopping = self._quitting = False
        self._pausing, self.paused = False, 0.0      # asked for; since when it stands still
        self._resume, self._new_job = threading.Event(), None
        self.said = []                       # (Japanese, translation) of the last texts
        self.news = None                     # mt_update: a newer version
        self._stop_file = ""
        self._monitor_stop = None
        self._failed_pages = set()
        self._flagged = self._was_read = 0
        self._last_error = ""
        self.last_output_dir = None
        self.run, self.end = {}, {}
        self._runs = [{"title": "Startup", "chunks": []}]
        self._run_view = 0
        self._ticked = 0.0
        self.faults = 0                      # messages the window could not deal with (see the log)

        # the books and their pages
        self.items = []                      # what was added: folders and pictures
        self.books = []                      # mt_works.Book
        self.pairs = {}                      # page -> its translated file
        self.mode = "empty"                  # empty, ready, running, finished
        self.orig_list, self.orig_idx = [], 0
        self.current_preview_path = self.preview_pil = self.result_pil = None
        self.preview_scale, self.preview_off = 1.0, (0, 0)
        # The marked spot belongs to the manga that is open. It used to be saved, and
        # blanked the same place on every page of the next one (2026-12-26).
        self.wm_box_frac = None
        self.marking = False
        self._drag_start = self._box_id = None
        self.thumbs, self._asked = {}, set()
        self._thumb_jobs, self._thumb_worker = queue.LifoQueue(), None
        self.option = "Lettering"

        root.title("InkChange")
        self.tray = None                     # mt_tray.Tray, made in main()
        try:
            root.iconbitmap(default=os.path.join(APP_DIR, "icon.ico"))
        except tk.TclError:
            pass
        # Everything below is authored at 100%; on a scaled display we ask
        # Tk to lay out proportionally and enlarge the pixel sizes to match,
        # so the window stays the same PHYSICAL size on a 1440p or 4K screen
        # instead of shrinking to a postage stamp.
        self.apply_scale, self.display_scale = apply_scale, display_scale
        self.dpi_scale = apply_scale(
            root, display_scale(root, self.settings.get("dpi_scale")))
        px = self.px
        root.geometry("%dx%d" % (min(px(1240), root.winfo_screenwidth() - 20), min(px(820), root.winfo_screenheight() - 90)))
        root.minsize(min(px(980), root.winfo_screenwidth() - 20), min(px(660), root.winfo_screenheight() - 90))
        self.style = ttk.Style()
        try:
            self.style.theme_use("clam")
        except Exception:
            pass
        shutil.rmtree(os.path.join(SHELF, "cache", "unpacked"), ignore_errors=True)     # zips of the last time

        self._build_vars()
        self.build()
        if _HAS_DND:
            root.drop_target_register(DND_FILES)      # the whole window takes files
            root.dnd_bind("<<Drop>>", self.on_drop)
        self._check_install()
        self.root.bind("<Left>", lambda e: self._key_nav(-1))
        self.root.bind("<Right>", lambda e: self._key_nav(1))
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._drain_log)
        self.root.after(700, self._first_check)
        # Follow the window between monitors with different scaling, the way
        # a browser does: it is built again at the new size straight away.
        self._dpi_seen = _window_dpi(root)
        self._dpi_job = None
        self.root.bind("<Configure>", self._on_root_configure, add="+")

    def px(self, n):
        return int(round(n * self.dpi_scale))

    def _build_vars(self):
        """Every setting, once; the window can be built again round them."""
        get = self.settings.get
        self.translator_var = tk.StringVar(value=self._choice("translator", self._translator_choices(), 0))
        self.own_ai_var = tk.BooleanVar(value=bool(get("own_ai")))
        self._right_model()
        self.translator_var.trace_add("write", self._translator_changed)
        self.lang_var = tk.StringVar(value=self._choice("lang", LANGS, 0))
        # 1.0.0 saved to Documents by itself, also when that was in OneDrive: leave it once. Who
        # chooses that folder after this keeps it
        saved = get("output")
        if (saved and mt_home.BEFORE and not get("output_out_of_cloud")
                and os.path.normcase(os.path.normpath(saved)) == os.path.normcase(os.path.normpath(mt_home.BEFORE))):
            saved = None
        self.out_var = tk.StringVar(value=_load_output_path(saved))
        self.font_var = tk.StringVar(value=self._choice("font", fonts_here(), 0))
        # Our typesetter measures and fits by itself, so 100% is the size
        # that actually fits; this is for taste only.
        self.ts_scale = tk.DoubleVar(value=float(self.settings.get("ts_scale", 1.0)))
        self.fontmin_var = tk.IntVar(value=self.settings.get("font_min", 16))
        self.sizepref_var = tk.StringVar(value=self._choice("size_pref", TEXT_SIZE_PREF, 1))
        self.upper_var = tk.BooleanVar(value=self.settings.get("uppercase", True))
        self.sens_var = tk.StringVar(value=self._choice("sensitivity", SENSITIVITY, 2))
        self.pad_var = tk.StringVar(value=self._choice("box_padding", BOX_PADDING, 1))
        self.upscale_var = tk.StringVar(value=self._choice("upscale", UPSCALES, 0))
        self.inpsize_var = tk.StringVar(value=self._choice("inpsize", INPAINT_SIZES, 0))
        self.maskdil_var = tk.IntVar(value=self.settings.get("mask_dilation", 10))
        # Lossless output: a WebP "quality=100" save is still lossy and softened
        # every line of every page (27% of pixels altered on an untouched page).
        self.lossless_var = tk.BooleanVar(value=self.settings.get("lossless_output", True))
        self.autowm_var = tk.BooleanVar(value=self.settings.get("auto_wm", True))
        self.wmtext_var = tk.StringVar(value=str(self.settings.get("watermark_text", "") or ""))
        self.wm_fill_var = tk.StringVar(value=self._choice("wm_fill", WM_FILLS, 0))
        self.box_status = tk.StringVar(value="")
        self.steady_var = tk.BooleanVar(value=self.settings.get("steady", True))
        self.gpu_var = tk.BooleanVar(value=self.settings.get("use_gpu", True))
        self.card_var = tk.StringVar(value=self.CARDS[1 if self.settings.get("card") == "saving" else 0])
        shown = self.settings.get("panels") or (["Log"] if self.settings.get("show_log") else [])
        self.panel_vars = {n: tk.BooleanVar(value=n in shown) for n in self.PANELS}
        self.update_var = tk.BooleanVar(value=self.settings.get("look_for_updates", True))
        self.tray_var = tk.BooleanVar(value=self.settings.get("close_to_tray", False))
        self._run_var = tk.StringVar(value="Startup")
        self.theme_var, self.uiscale_var, self.dpi_var = tk.StringVar(), tk.StringVar(), tk.StringVar()

    def after_start(self):
        """Once the window stands: what the last update came to, and whether there is a newer one."""
        got = mt_update.result(SHELF)
        if got and got.get("ok"):
            self.notice("InkChange is now version %s." % got["version"])
        elif got:
            self.notice("The update did not work, everything is as before: %s" % got.get("why", ""), bad=True)
        if self.update_var.get() and not mt_update.source_folder():
            self._ask_for_news()
        self.root.after(1200, self._offer_model)

    def _on_root_configure(self, e):
        if e.widget is not self.root or self.settings.get("dpi_scale"):
            return
        if self._dpi_job:
            try:
                self.root.after_cancel(self._dpi_job)
            except Exception:
                pass
        self._dpi_job = self.root.after(250, self._check_dpi)

    # ---- UI ---------------------------------------------------------------
    def _saved_dir(self):
        """Where results actually went last (or the current Save-to folder).

        Falls back to the app's own output folder if the remembered path has
        gone stale - a page once landed in a temp folder because a
        remembered directory outlived the run that created it.
        """
        for d in (self.last_output_dir, self.out_var.get().strip(), DEFAULT_OUTPUT):
            if d and os.path.isdir(os.path.dirname(d.rstrip("\\/")) or d):
                return d
        return DEFAULT_OUTPUT

    def _open_saved_location(self):
        try:
            out = self._saved_dir()
            os.makedirs(out, exist_ok=True)
            os.startfile(out)
        except Exception:
            pass

    def _check_dpi(self):
        self._dpi_job = None
        dpi = _window_dpi(self.root)
        if not dpi or dpi == self._dpi_seen:
            return
        if self.tabs:                        # something may be typed in there: wait until it is closed
            self._dpi_job = self.root.after(3000, self._check_dpi)
            return
        old, self._dpi_seen = self.dpi_scale, dpi
        self.dpi_scale = apply_scale(self.root, max(0.75, min(3.0, dpi / 96.0)))
        k, place = self.dpi_scale / old, self.place
        self.root.geometry("%dx%d" % (int(self.root.winfo_width() * k), int(self.root.winfo_height() * k)))
        self.thumbs.clear()
        self._asked.clear()
        self.build()
        self.go(place)

    # ---- Glossary (name / term consistency) -------------------------------
    def _open_glossary(self, pre=False):
        p = PALETTES[self.theme]
        path = os.path.join(PRIVATE, PRE_GLOSSARY_FILE if pre else GLOSSARY_FILE)
        win = self._tab("misread" if pre else "names")
        if win is None:
            return
        win.title("Misread Japanese" if pre else "Names and Terms")
        try:
            win.transient(self.root)
            win.grab_set()
        except Exception:
            pass
        frm = ttk.Frame(win, padding=14)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, justify="left", text=(
            ("One word per line: first as it is read, then a space, then as it should be.\n"
             "It is put right before translating. Lines that start with # are notes.")
            if pre else
            ("One word per line: first what comes out, then a space, then what you want instead.\n"
             "Neither may have a space in it. Lines that start with # are notes."))).pack(anchor="w", pady=(0, 8))
        txt = tk.Text(frm, width=60, height=14, wrap="none",
                      bg=p["log_bg"], fg=p["log_fg"], insertbackground=p["log_fg"],
                      borderwidth=0, highlightthickness=1,
                      highlightbackground=p["border"])
        txt.pack(fill="both", expand=True)
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    txt.insert("1.0", f.read())
            except Exception:
                pass
        else:
            txt.insert("1.0",
                       ("# Fix characters the OCR misreads.\n"
                        "# Example - a missing dakuten turns grandma into nonsense:\n"
                        "# \u304a\u306f\u3042\u3061\u3083\u3093  \u304a\u3070\u3042\u3061\u3083\u3093\n")
                       if pre else
                       ("# Examples (delete these):\n"
                        "# Takuya    Takuya\n"
                        "# Onii-chan Big-bro\n"))
        msg = tk.StringVar(value="")
        ttk.Label(frm, textvariable=msg).pack(anchor="w", pady=(6, 0))
        btns = ttk.Frame(frm)
        btns.pack(anchor="e", pady=(8, 0))

        def save():
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(txt.get("1.0", "end-1c"))
                msg.set("Saved. It will be applied on the next translation.")
            except Exception as e:
                msg.set(f"Could not save: {e}")

        ttk.Button(btns, text="Save", style="Accent.TButton",
                   command=save).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Close", command=win.destroy).pack(side="left")

    # ---- Bring your own AI ------------------------------------------------
    def _providers(self):
        out = []
        for p in (self.settings.get("providers") or []):
            if isinstance(p, dict) and p.get("name"):
                out.append(p)
        return out

    def _translator_choices(self):
        """The built-in translator plus every AI the user set up."""
        d = dict(TRANSLATORS)
        for p in self._providers():
            d[PROVIDER_PREFIX + p["name"]] = mt_services.engine_key(p)
        now = self.translator_var.get() if hasattr(self, "translator_var") else self.settings.get("translator")
        if now == NO_TRANSLATOR:                     # in the list only while it is so
            d[NO_TRANSLATOR] = "off"
        return d

    def _active_provider(self):
        """The user-defined provider currently selected, if any."""
        label = self.translator_var.get()
        if label.startswith(PROVIDER_PREFIX):
            want = label[len(PROVIDER_PREFIX):]
            for p in self._providers():
                if p.get("name") == want:
                    return p
        return None

    def _builtin_model(self):
        """Which built-in model is chosen: "gemma" or "qwen"."""
        return BUILTIN_MODELS.get(self.translator_var.get(), "gemma")

    def _use_model(self, which):
        self.translator_var.set({v: k for k, v in BUILTIN_MODELS.items()}[which])

    def _right_model(self):
        """At the start: the built-in model that was ticked in the installer, once; and when the chosen one is not on this
        PC but the other is, that one. Whoever uses another AI keeps it."""
        if self.translator_var.get() not in BUILTIN_MODELS:
            return
        from mtengine import builtin
        there, (ticked, mark) = builtin.here(), builtin.from_setup()
        if mark and mark != self.settings.get("setup_choice"):
            self.settings["setup_choice"] = mark
            if ticked in builtin.MODELS:
                self._use_model(ticked)
        elif there and self._builtin_model() not in there:
            self._use_model(there[0])

    # ---- the built-in models in the options (user, 2026-12-28) ----
    def _toggle_model(self, which):
        """The switch beside a model, the same choice as the list in the main window. One on, the other off, and the other way
        round; the only one there is can be switched off, and then no built-in translator is used at all."""
        from mtengine import builtin
        if BUILTIN_MODELS.get(self.translator_var.get()) != which:
            self._use_model(which)
        else:
            others = [k for k in builtin.here() if k != which]
            if others:
                self._use_model(others[0])
            else:
                self.translator_var.set(NO_TRANSLATOR)
        self._save_quietly()

    def _translator_changed(self, *_a):
        if self.place == "options" and self.option == "Translator":
            self.root.after_idle(self._refresh_models)

    def _refresh_models(self):
        if self.place == "options" and self.option == "Translator" and self.option_room.winfo_exists():
            self._fill_option()

    def _delete_model(self, which):
        from mtengine import builtin
        name, others = builtin.MODELS[which]["name"], [k for k in builtin.here() if k != which]
        if self.busy:
            self.notice("Not while a translation is running.", bad=True)
            return
        if not others and not self.own_ai_var.get():
            messagebox.showinfo("Built-in AI", "%s is the only translator on this PC, so it stays.\n\nFetch the other one first, or turn on "
                                "\"I Use My Own AI\" below if you translate with a program like LM Studio or with a cloud service." % name)
            return
        if not others and not self._providers():
            messagebox.showinfo("Built-in AI", "Set up your own AI first, under AI Setup. Without it InkChange could not translate any more.")
            return
        if not messagebox.askyesno("Built-in AI", "Delete %s from this PC? That frees %.1f GB.\n\nYou can fetch it again later." % (name, builtin.MODELS[which]["size"] / 1e9),
                                   default="no", icon="warning"):
            return
        left = builtin.delete(which)
        if which not in builtin.here() and (not others or BUILTIN_MODELS.get(self.translator_var.get()) == which):
            if others:
                self._use_model(others[0])
            else:
                if not self._active_provider():
                    self.translator_var.set(PROVIDER_PREFIX + self._providers()[0]["name"])
        self._save_quietly()
        self.notice("%s could not be deleted. Is another program using it?" % name if left else "%s is deleted." % name, bad=bool(left))
        self._refresh_models()

    def _own_ai_changed(self):
        self._save_quietly()
        if self.own_ai_var.get() and not self._providers():
            self._open_ai_setup()

    def _offer_model(self):
        """A copy from the zip had no setup to ask which translator to fetch: ask at the first start, once."""
        from mtengine import builtin
        if mt_home.INSTALLED or self.busy or self.settings.get("model_offered") or self.own_ai_var.get() or self._tkey() != "builtin" or builtin.here():
            return
        self.settings["model_offered"] = True
        self._save_quietly()
        self._open_model_download()

    def _tkey(self):
        """Engine translator key for the current selection."""
        return opt(self._translator_choices(), self.translator_var.get())

    def _save_settings(self):
        save_settings(self._current_settings())

    # ---- Manual translation ----------------------------------------------
    def _manual_dir(self):
        return os.path.join(PRIVATE, "_manual")

    def _manual_pages(self):
        d = self._manual_dir()
        if not os.path.isdir(d):
            return []
        out = []
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                png = os.path.join(d, f[:-5] + ".png")
                if os.path.isfile(png):
                    out.append((os.path.join(d, f), png))
        return out

    def _copyable(self, parent, text, width):
        """Text to read, select and copy (Ctrl+C or right-click), not to edit."""
        p = PALETTES[self.theme]
        # Japanese letters are about two of Tk's (Latin) columns wide
        cols = sum(2 if ord(c) > 0x2E7F else 1 for c in text)
        t = tk.Text(parent, width=width, height=max(1, -(-cols // max(1, width - 2))),
                    wrap="char", relief="flat", bd=0, highlightthickness=0,
                    font=self.look.body, bg=p["card"], fg=p["fg"],
                    cursor="xterm")
        t.insert("1.0", text)
        t.configure(state="disabled")

        def copy(_e=None):
            try:
                got = t.get("sel.first", "sel.last")
            except tk.TclError:
                got = text                    # nothing selected: all of it
            t.clipboard_clear()
            t.clipboard_append(got)
            return "break"

        def menu(e):
            m = tk.Menu(t, tearoff=0)
            m.add_command(label="Copy", command=copy)
            m.tk_popup(e.x_root, e.y_root)
        t.bind("<Button-1>", lambda _e: t.focus_set())
        t.bind("<Control-c>", copy)
        t.bind("<Control-C>", copy)
        t.bind("<Button-3>", menu)
        return t

    def _open_manual(self):
        """Edit the translation yourself, then re-letter in about a second.

        The engine has already done the hard parts - finding the text,
        reading it, and erasing it from the art. Only the WORDING is left,
        and that is the part a person is better at. Re-lettering uses the
        saved erased page, so there is no GPU work and no waiting.
        """
        pages = self._manual_pages()
        if not pages:
            self.go("translate")
            self.notice("Translate a manga first. Then you can change the words in its bubbles here.")
            return

        p = PALETTES[self.theme]
        here = self.current_preview_path if self.place == "pages" else None
        win = self._tab("wording")
        if win is None:
            return
        win.title("Wording")
        frm = ttk.Frame(win, padding=12)
        frm.pack(fill="both", expand=True)

        done_as = self._done_as()
        names = [self._page_name(j) for j, _p in pages]
        at = next((i for i, n in enumerate(names) if here and n and done_as.get(n) == self.pairs.get(here)), 0)
        state = {"idx": at, "rows": []}
        head = tk.StringVar()
        dest_lbl = tk.StringVar()
        ttk.Label(frm, textvariable=head).grid(row=0, column=0, columnspan=3,
                                               sticky="w", pady=(0, 6))
        ttk.Label(frm, justify="left", text=(
            "Left is what was read, right is what stands in the bubble. Change the right side, then save the page.\n"
            "Nothing on the right leaves the bubble empty. A line with a small picture is a sound in the drawing:\n"
            "write something there to replace it.")
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 8))

        canv = tk.Canvas(frm, bg=p["card"], highlightthickness=0, height=340)
        sb = ttk.Scrollbar(frm, orient="vertical", command=canv.yview)
        inner = ttk.Frame(canv)
        inner.bind("<Configure>",
                   lambda _e: canv.configure(scrollregion=canv.bbox("all")))
        canv.create_window((0, 0), window=inner, anchor="nw")
        canv.configure(yscrollcommand=sb.set)
        canv.grid(row=2, column=0, columnspan=2, sticky="nsew")
        sb.grid(row=2, column=2, sticky="ns")
        frm.rowconfigure(2, weight=1)
        frm.columnconfigure(0, weight=1)

        def dest_of(i):
            """The finished page itself; a new file only when that is gone."""
            path = done_as.get(names[i])
            if path and os.path.isdir(os.path.dirname(path)):
                return path
            out_dir = self._saved_dir()
            return os.path.join(out_dir, "manual_%s.png" % (names[i] or os.path.basename(pages[i][1])[:-4]))

        def load(idx):
            state["idx"] = max(0, min(idx, len(pages) - 1))
            jpath, _png = pages[state["idx"]]
            for w in inner.winfo_children():
                w.destroy()
            state["rows"] = []
            state["pics"] = []             # Tk drops pictures nobody holds
            page_img = None
            try:
                with open(jpath, encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                messagebox.showerror("Manual translation",
                                     "Could not read that page: %s" % e)
                return
            state["data"] = data
            head.set("Page %s,  %d of %d" % (names[state["idx"]] or "", state["idx"] + 1, len(pages)))
            dest_lbl.set("Saved as:  %s" % dest_of(state["idx"]))
            for i, r in enumerate(data["regions"]):
                cell = ttk.Frame(inner)
                cell.grid(row=i, column=0, sticky="w", padx=(0, 10), pady=3)
                if r.get("sound") and _HAS_PIL:
                    try:
                        if page_img is None:
                            page_img = Image.open(_png).convert("RGB")
                        x1, y1, x2, y2 = r["box"]
                        pic = page_img.crop((max(0, x1 - 12), max(0, y1 - 12), x2 + 12, y2 + 12))
                        pic.thumbnail((64, 64))
                        pic = ImageTk.PhotoImage(pic)
                        state["pics"].append(pic)
                        ttk.Label(cell, image=pic).pack(side="left", padx=(0, 6))
                    except Exception:
                        pass
                self._copyable(cell, r.get("japanese") or "(no text read)",
                               20 if r.get("sound") else 28).pack(side="left")
                var = tk.StringVar(value=r.get("english", ""))
                ttk.Entry(inner, textvariable=var, width=46).grid(
                    row=i, column=1, sticky="ew", pady=3)
                state["rows"].append(var)

        def apply_now():
            data = state.get("data")
            if not data:
                return
            jpath, png = pages[state["idx"]]
            for r, var in zip(data["regions"], state["rows"]):
                r["english"] = var.get()
            try:
                with open(jpath, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            except Exception as e:
                messagebox.showerror("Manual translation", "Could not save: %s" % e)
                return
            dest = dest_of(state["idx"])
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            draft = os.path.join(os.path.dirname(jpath), "_new.png")
            btn_apply.configure(state="disabled")
            head.set("Lettering the page…")

            # read Tk variables HERE, on the UI thread - Tk is not
            # thread-safe and work() runs on a background thread
            ts_opts = self._typeset_opts()
            font = os.path.join(FONTS_DIR, "InkChange-Narrow.ttf")
            fc = FONT_CHOICES.get(self.font_var.get(), "")
            if fc and os.path.isfile(os.path.join(FONTS_DIR, fc)):
                font = os.path.join(FONTS_DIR, fc)
            import mt_fonts          # one that can draw the chosen language
            font = mt_fonts.for_language(font, opt(LANGS, self.lang_var.get()))

            def work():
                try:
                    if APP_DIR not in sys.path:
                        sys.path.insert(0, APP_DIR)
                    import importlib
                    mt = importlib.import_module("mt_typeset")
                    importlib.reload(mt)
                    os.environ["MT_TS_DEBUG"] = "0"
                    # the SAME options the automatic run used - see
                    # _typeset_opts(); unchanged text must re-letter the same
                    mt.render_regions(png, jpath, font, draft, **ts_opts)
                    save_as(draft, dest)
                    self.log_queue.put(("__CALL__", lambda: done(dest, None)))
                except Exception as ex:                       # noqa: BLE001
                    self.log_queue.put(("__CALL__", lambda why=str(ex): done(None, why)))
            threading.Thread(target=work, daemon=True).start()

        def done(dest, err):
            btn_apply.configure(state="normal")
            load(state["idx"])
            if err:
                messagebox.showerror("Manual translation",
                                     "Re-lettering failed:\n%s" % err)
                return
            self._log("[manual] lettered again: %s" % dest)
            head.set(head.get() + "   Saved.")
            self.thumbs.pop(dest, None)
            self._draw_strip()

        ttk.Label(frm, textvariable=dest_lbl, wraplength=560, justify="left"
                  ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 0))
        nav = ttk.Frame(frm)
        nav.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        ttk.Button(nav, text="Page Before",
                   command=lambda: load(state["idx"] - 1)).pack(side="left")
        ttk.Button(nav, text="Next Page",
                   command=lambda: load(state["idx"] + 1)).pack(side="left", padx=4)
        btn_apply = ttk.Button(nav, text="Save This Page", style="Accent.TButton", command=apply_now)
        btn_apply.pack(side="right")
        ttk.Button(nav, text="Close", command=win.destroy).pack(side="right", padx=6)
        load(state["idx"])

    def _first_check(self):
        """The first start on a PC: look at its graphics card and set what fits (user, 2026-12-28)."""
        import threading
        import mt_perf

        def look():
            try:
                said = mt_perf.first_check()
            except Exception:                        # noqa: BLE001 - then every run decides by itself
                said = ""
            if said:
                self.log_queue.put(("__CALL__", lambda: self.notice(said)))
        threading.Thread(target=look, daemon=True).start()

    def _open_performance(self):
        """What this PC has, and how much graphics memory suits it. The check runs in its own process
        so the window never holds graphics memory (and a driver problem cannot take the app down)."""
        import mt_perf
        win = self._tab("speed")
        if win is None:
            return
        win.title("Speed Check")
        frm = ttk.Frame(win, padding=14); frm.pack(fill="both", expand=True)
        now = tk.StringVar()
        ttk.Label(frm, textvariable=now, font=self.look.strong).grid(
            row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(frm, justify="left", text=(
            "InkChange runs from 2 GB of graphics memory and 3.6 GB of RAM up. With more it does not\n"
            "have to load the same parts again and again. The finished pages look the same.\n\n"
            "Recommended is half of what the graphics card has, so that the PC stays usable.\n"
            "When other programs need the card, a run takes less by itself.")
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 10))
        table = ttk.Frame(frm); table.grid(row=2, column=0, columnspan=3, sticky="ew")
        msg = tk.StringVar()
        ttk.Label(frm, textvariable=msg, wraplength=460, justify="left").grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(8, 8))
        result = {}

        def refresh():
            gb = mt_perf.chosen()[0]
            now.set("Now: up to %d GB of graphics memory" % gb)
            best = result.get("gb")
            b_use.config(text="Use %d GB" % best if best else "Use What Is Recommended", state="normal" if best and best != gb else "disabled")

        def show(res, error=""):
            if not win.winfo_exists():
                return
            b_check.config(state="normal")
            for w in table.winfo_children():
                w.destroy()
            result.clear(); result.update(res or {})
            if not res:
                msg.set("The check could not run: " + error)
                refresh(); return
            for r, x in enumerate(res["rows"]):
                tk.Label(table, text="  OK  " if x["ok"] else "  NO  ", fg="#ffffff",
                         bg="#2e9e5b" if x["ok"] else "#c94f4f").grid(
                    row=r, column=0, sticky="ew", pady=1)
                for c, t in ((1, x["what"]), (2, x["found"]), (3, "needs " + x["needed"])):
                    ttk.Label(table, text=t).grid(row=r, column=c, sticky="w", padx=(10, 0))
            bad = [x["what"].lower() for x in res["rows"] if not x["ok"]]
            msg.set(("Recommended for this PC: up to %d GB." % res["gb"]) + ("" if not bad else
                    " Short right now: %s. If other programs are using it (LM Studio, a game), close them." % ", ".join(bad)))
            refresh()

        def check():
            if self.proc is not None:
                msg.set("A translation is running. Check again when it is done.")
                return
            b_check.config(state="disabled")
            msg.set("Checking this PC... (a few seconds)")

            def run():
                res, err = None, "no answer"
                try:
                    out = subprocess.run(
                        [PYEXE, "-X", "utf8", os.path.join(APP_DIR, "mt_perf.py"), "--json"],
                        cwd=APP_DIR, capture_output=True, text=True, encoding="utf-8",
                        errors="replace", timeout=120,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                    line = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")]
                    if line:
                        res = json.loads(line[-1][7:])
                    else:
                        err = (out.stderr.strip().splitlines() or [err])[-1][:200]
                except Exception as e:
                    err = str(e)[:200]
                self.log_queue.put(("__CALL__", lambda: show(res, err)))
            threading.Thread(target=run, daemon=True).start()

        def use():
            mt_perf.choose(result["gb"], "check", result.get("ram"))
            msg.set("Up to %d GB from the next run." % result["gb"])
            refresh()

        b_check = ttk.Button(frm, text="Check This PC", command=check)
        b_check.grid(row=4, column=0, sticky="w")
        b_use = ttk.Button(frm, text="Use What Is Recommended", command=use)
        b_use.grid(row=4, column=1, padx=6)
        self._perf_ui = {"win": win, "check": check, "use": b_use,
                         "now": now, "msg": msg, "show": show}
        refresh()

    def _open_ai_setup(self):
        import mt_aisetup

        def saved(providers, selected):
            self.settings["providers"] = providers
            if selected:
                self.translator_var.set(PROVIDER_PREFIX + selected)
            if self.translator_var.get() not in self._translator_choices():
                self.translator_var.set(list(TRANSLATORS)[0])
            self._save_settings()

        win = self._tab("ai")
        if win is None:
            return
        prov = self._active_provider()
        mt_aisetup.AISetup(win, self._providers(), saved, PALETTES[self.theme],
                           target=lambda: opt(LANGS, self.lang_var.get()),
                           active=prov["name"] if prov else None, win=win)

    # ---- run --------------------------------------------------------------
    def _check_install(self):
        if not os.path.isfile(PYEXE):
            self._log("WARNING: engine not found at:\n  " + PYEXE)

    def _choice(self, key, mapping, default_index=0):
        """Saved label, but only if it still exists in this version."""
        v = self.settings.get(key)
        return v if v in mapping else list(mapping)[default_index]

    @staticmethod
    def _num(var, default, cast=int, lo=None, hi=None):
        """Read a numeric Tk variable without ever raising.

        IntVar/DoubleVar.get() raises TclError when its Spinbox holds
        anything that is not a number - an emptied box, "1 6", "abc". That
        exception fired inside the Translate button's handler, so clicking
        Translate silently did nothing (and closing the app lost the
        settings). A bad entry now falls back to the default instead.
        """
        try:
            v = cast(float(var.get()))
        except Exception:
            v = cast(default)
        if lo is not None:
            v = max(cast(lo), v)
        if hi is not None:
            v = min(cast(hi), v)
        return v

    def _typeset_opts(self):
        """Every option our typesetter uses, from ONE place.

        The automatic run gets these through env vars (_build_env); the
        manual re-lettering calls render_regions() directly. The manual path
        used to pass only UPPERCASE and TEXT SIZE, so fill, growth and the
        minimum size fell back to library defaults - re-lettering a page
        with its text UNCHANGED gave a different result from the run that
        produced it. Both paths now read this.
        """
        _fill, _grow, ts_grow = opt(TEXT_SIZE_PREF, self.sizepref_var.get())
        return {
            "uppercase": bool(self.upper_var.get()),
            "scale": self._num(self.ts_scale, 1.0, float, 0.25, 4.0),
            "fill": float(_fill),
            "grow": float(ts_grow),
            # 0 = automatic (page-relative) floor
            "min_font": self._num(self.fontmin_var, 0, int, 0, 200),
        }

    def _current_settings(self):
        return {
            "theme": self.theme, "theme_like_windows": bool(self.settings.get("theme_like_windows")), "ui_scale": self.ui_scale, "dpi_scale": self.settings.get("dpi_scale"),
            "translator": self.translator_var.get(), "lang": self.lang_var.get(),
            "output": _store_output_path(self.out_var.get().strip()),
            "output_out_of_cloud": True,
            "font": self.font_var.get(), "uppercase": bool(self.upper_var.get()),
            "font_min": self._num(self.fontmin_var, 16, int, 0, 200),
            "ts_scale": round(self._num(self.ts_scale, 1.0, float, 0.25, 4.0), 3),
            "size_pref": self.sizepref_var.get(),
            "sensitivity": self.sens_var.get(), "box_padding": self.pad_var.get(),
            "upscale": self.upscale_var.get(), "upscale_auto_default": True,
            "inpsize": self.inpsize_var.get(),
            "mask_dilation": self._num(self.maskdil_var, 10, int, 0, 200), "erase_margin_default": True,
            "lossless_output": bool(self.lossless_var.get()),
            "auto_wm": bool(self.autowm_var.get()), "watermark_text": self.wmtext_var.get().strip(), "wm_fill": self.wm_fill_var.get(),
            "steady": bool(self.steady_var.get()), "use_gpu": bool(self.gpu_var.get()),
            "card": "saving" if self.card_var.get() == self.CARDS[1] else "strong",
            "look_for_updates": bool(self.update_var.get()),
            "tray_told": bool(self.settings.get("tray_told")),
            "panels": [n for n in self.PANELS if self.panel_vars[n].get()], "show_log": False, "close_to_tray": bool(self.tray_var.get()),
            "pace": self.settings.get("pace") or {},
            "own_ai": bool(self.own_ai_var.get()),
            "setup_choice": self.settings.get("setup_choice") or "", "model_offered": bool(self.settings.get("model_offered")),
            "providers": self._providers(),
        }

    def _save_quietly(self):
        try:
            save_settings(self._current_settings())
        except Exception:
            pass

    def pick_output(self):
        d = filedialog.askdirectory(parent=self.root, title="Where should the finished pages go?")
        if d:
            self.out_var.set(os.path.normpath(d))

    def _use_typesetter(self):
        return True

    def _write_config(self):
        # NOTE: the manual-edit pages are NOT cleared here. A run that
        # crashes or is stopped never reaches the rendering step, so wiping
        # them up front threw away the last GOOD pages and left "translate a
        # page first" with nothing to edit. mt_typeset clears the folder when
        # it writes its FIRST page instead, so the old set survives until a
        # new one actually exists.
        gpt = build_gpt_config(steady=self.steady_var.get())
        gpt_path = None
        if gpt:
            gpt_path = os.path.join(PRIVATE, "_gpt_config.json")
            with open(gpt_path, "w", encoding="utf-8") as f:
                json.dump(gpt, f, indent=2, ensure_ascii=False)
        cfg = build_config(
            self._tkey(),
            opt(LANGS, self.lang_var.get()),
            "mt_typeset",
            0,
            inpainter="lama_vulkan",
            inpainting_size=opt(INPAINT_SIZES, self.inpsize_var.get()),
            mask_dilation=self._num(self.maskdil_var, 10, int, 0, 200),
            ocr="baberu",
            detector="default_vulkan",
            upscale_ratio=opt(UPSCALES, self.upscale_var.get()),
            uppercase=self.upper_var.get(),
            sensitivity=opt(SENSITIVITY, self.sens_var.get()),
            box_padding=opt(BOX_PADDING, self.pad_var.get()),
            font_min=self._num(self.fontmin_var, 0, int, 0, 200),
            gpt_config_path=gpt_path)
        path = os.path.join(PRIVATE, "_gui_config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        return path

    def _build_env(self, translator_key):
        """Env vars for the engine subprocess (API keys + bubble-fit tuning)."""
        env = os.environ.copy()
        # GPU on = Vulkan (default); off = the CPU is allowed on purpose
        _gpu = getattr(self, "gpu_var", None)
        env["MT_GPU_BACKEND"] = "cpu" if (_gpu is not None and not bool(_gpu.get())) else "Vulkan"
        _card = getattr(self, "card_var", None)
        if _card is not None and _card.get() == self.CARDS[1]:
            env["MT_CARD"] = "saving"
        env["MT_MIN_FONT"] = str(max(6, self._num(self.fontmin_var, 12, int) or 12))
        if self._use_typesetter():
            ts = self._typeset_opts()
            env["MT_TYPESET"] = "1"
            env["MT_TS_UPPER"] = "1" if ts["uppercase"] else "0"
            env["MT_TS_SCALE"] = f"{ts['scale']:.3f}"
            env["MT_TS_MIN_FONT"] = str(ts["min_font"])
            # Old size limits stay off, whatever the environment holds.
            env["MT_TS_FIXED"] = "0"
            env["MT_TS_OFFSET"] = "0"
            env["MT_TS_SHRINK"] = "0"
            # saved so a page can be re-worded and re-lettered by hand
            env["MT_TS_DUMP"] = self._manual_dir()
            env["MT_TS_NOWM"] = "1" if self.autowm_var.get() else "0"
        env["MT_WATERMARK"] = self.wmtext_var.get().strip()
        env["MT_RESULT_DIR"] = RESULT_DIR
        env.setdefault("MT_READ_DIR", os.path.join(SHELF, "cache", "reading"))
        env.pop("MT_LOSSLESS_WEBP", None)
        try:
            if bool(self.lossless_var.get()):
                env["MT_LOSSLESS_WEBP"] = "1"
        except Exception:
            env["MT_LOSSLESS_WEBP"] = "1"
        # Leave Latin text / full-width misreads of line art as drawn instead
        # of erasing them (mt_speed.keep_original). Engine test otherwise.
        env["MT_KEEP_ORIGINAL"] = "1"
        _fill, _grow, _ts_grow = opt(TEXT_SIZE_PREF, self.sizepref_var.get())
        env["MT_FILL"] = f"{_fill:.2f}"
        env["MT_TS_GROW"] = f"{_ts_grow:.2f}"
        env["MT_BUILTIN_MODEL"] = self._builtin_model()
        prov = self._active_provider()
        if prov:
            env.update(mt_services.engine_env(prov))
        return env

    def _builtin_ready(self, translator_key):
        """For the built-in AI: offer the download when the model is not on
        this PC, and never run it beside another local AI by accident."""
        if translator_key != "builtin":
            return True
        from mtengine import builtin
        gone = builtin.missing(self._builtin_model())
        if gone == "program":
            messagebox.showerror("Built-in AI", "The program that runs the built-in AI is missing:\n"
                                 + builtin.server_path() + "\n\nCopy it back from a backup.")
            return False
        if gone:
            self._open_model_download(self._builtin_model() if builtin.here() else None)
            return False
        import mt_hardware
        busy = mt_hardware.ai_programs()
        if busy:
            return messagebox.askyesno(
                "Another AI is loaded",
                "%s is holding %.1f GB of graphics memory.\n\nThe built-in AI needs about %s GB of "
                "its own. Running both is slower and can fill the card.\n\nTip: close it or unload its "
                "model first (another run of this app: wait until it is done).\n\nStart anyway?"
                % (busy[0][0], busy[0][1] / 1024.0, builtin.MODELS[self._builtin_model()]["card"]), default="no", icon="warning")
        return True

    def _open_model_download(self, which=None, after=None):
        """One-time download of a built-in model. It can be stopped and goes on later where it was. While there is none on
        this PC the user chooses which (2026-12-28), and that one is used then; later the other can be fetched in the options."""
        from mtengine import builtin
        first = which is None and not builtin.here()
        pick = tk.StringVar(value=which or self._builtin_model())

        def line(k):
            m = builtin.MODELS[k]
            return "%s  -  %.1f GB, uses about %s GB of graphics memory" % (m["name"], m["size"] / 1e9, m["card"])
        win = tk.Toplevel(self.root)
        win.title("Built-in AI")
        win.transient(self.root); win.grab_set()
        frm = ttk.Frame(win, padding=14); frm.pack(fill="both", expand=True)
        ttk.Label(frm, justify="left", text=(
            "The built-in AI translates on this PC: no internet, no account, no limit.\n"
            + ("It needs one download first, from huggingface.co. Which one do you want?\n"
               "You can fetch the other one later and switch: Options, Translator." if first else
               "This one is fetched from huggingface.co:\n\n    " + line(pick.get())))
        ).grid(row=0, column=0, columnspan=2, sticky="w")
        radios = []
        if first:
            box = ttk.Frame(frm); box.grid(row=4, column=0, columnspan=2, sticky="w", pady=(10, 0))
            for k in builtin.MODELS:
                radios.append(ttk.Radiobutton(box, text=line(k), value=k, variable=pick))
                radios[-1].pack(anchor="w", pady=2)
        bar = ttk.Progressbar(frm, maximum=1000); bar.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(12, 4))
        msg = tk.StringVar(value="")
        ttk.Label(frm, textvariable=msg, wraplength=440, justify="left").grid(row=6, column=0, columnspan=2, sticky="w")
        state = {"stop": False, "on": False, "done": 0, "total": 1, "end": None, "t": 0.0, "from": 0}

        def work(which):
            try:
                def step(done, total):
                    if not state["from"]:
                        state["from"] = done
                    state["done"], state["total"] = done, total
                ok = builtin.download(step, lambda: state["stop"], which)
                state["end"] = "ready" if ok else "Stopped. It goes on from here next time."
            except Exception as e:
                state["end"] = str(e)

        def poll():
            if not win.winfo_exists():
                return
            d, t = state["done"], state["total"]
            bar.config(value=1000.0 * d / t)
            if state["end"] is None:
                if d >= t > 1:
                    msg.set("Checking the file...")
                elif d:
                    speed = (d - state["from"]) / max(time.time() - state["t"], 1)
                    left = " - about %s left" % format_duration((t - d) / speed) if speed > 1e5 else ""
                    msg.set("%.2f of %.2f GB%s" % (d / 1e9, t / 1e9, left))
                win.after(300, poll)
                return
            state["on"] = False
            if state["end"] == "ready":
                win.destroy()
                if first:
                    self._use_model(pick.get())
                    self._save_quietly()
                if after:
                    after()
                messagebox.showinfo("Built-in AI", "Ready. Click Translate to start." if self._builtin_model() == pick.get() and self._tkey() == "builtin"
                                    else "Ready. Choose it in the list of translators to use it.")
                return
            msg.set(state["end"]); b_go.config(state="normal")
            for r in radios:
                r.config(state="normal")

        def go():
            m, free = builtin.MODELS[pick.get()], shutil.disk_usage(SHELF).free
            if free < m["size"] + 1e9:
                msg.set("There is not enough space on this drive: %.1f GB free, %.1f GB needed." % (free / 1e9, m["size"] / 1e9 + 1))
                return
            state.update(stop=False, on=True, end=None, t=time.time()); state["from"] = 0
            b_go.config(state="disabled"); msg.set("Connecting...")
            for r in radios:
                r.config(state="disabled")
            threading.Thread(target=work, args=(pick.get(),), daemon=True).start(); poll()

        def close():
            state["stop"] = True
            win.destroy()

        b_go = ttk.Button(frm, text="Download", style="Accent.TButton", command=go)
        b_go.grid(row=7, column=0, sticky="w", pady=(12, 0))
        ttk.Button(frm, text="Close", command=close).grid(row=7, column=1, sticky="e", pady=(12, 0))
        win.protocol("WM_DELETE_WINDOW", close)
        self._dl_ui = {"win": win, "msg": msg, "go": b_go, "pick": pick, "radios": radios}

    def _needs_key_missing(self, translator_key):
        if translator_key == "off":
            messagebox.showinfo("InkChange", "No translator is switched on.\n\nSwitch on a built-in one under Options, Translator, or choose your own AI there.")
            self.show_option("Translator")
            return True
        prov = self._active_provider()
        why = mt_services.problem(prov) if prov else ""
        if why:
            messagebox.showerror("AI setup", "'%s' is not ready.\n\n%s\n\n"
                                 "Open 'AI setup...' to put it right." % (prov["name"], why))
        return bool(why)

    def _cli_extras(self):
        """CLI-only options: the lettering font and the word lists."""
        # --ignore-errors: one page the translator refuses (Grok answers some
        # pages with a 403 "permission-denied") used to abort the WHOLE run -
        # 2026-10-25 stopped at page 7 of 31 and saved nothing. Now that page
        # is skipped and reported, and the rest still get translated.
        extra = ["--ignore-errors"]
        # Every model runs on the GPU through Vulkan by itself (mt_vulkan).
        font = FONT_CHOICES.get(self.font_var.get(), "")
        if font and os.path.isfile(os.path.join(FONTS_DIR, font)):
            extra += ["--font-path", os.path.join(FONTS_DIR, font)]
        for fname, flag in ((GLOSSARY_FILE, "--post-dict"),
                            (PRE_GLOSSARY_FILE, "--pre-dict")):
            gpath = os.path.join(PRIVATE, fname)
            try:                              # only with at least one real (non-comment) entry
                with open(gpath, "r", encoding="utf-8") as f:
                    if any(ln.strip() and not ln.strip().startswith(("#", "//")) for ln in f):
                        extra += [flag, gpath]
            except OSError:
                pass
        return extra

    def _job(self, items, out_dir, preview):
        """All a run needs, read from the window now, in the window's own thread."""
        key = self._tkey()
        env = self._build_env(key)
        if preview:                           # trying one page must not take the book's wording away
            env["MT_TS_DUMP"] = self._manual_dir() + "_one"
        box = self.wm_box_frac if _HAS_PIL else None
        return {"items": list(items), "out_dir": out_dir, "config": self._write_config(), "preview": preview, "env": env,
                "box": box, "fill": opt(WM_FILLS, self.wm_fill_var.get()), "enlarge": opt(UPSCALES, self.upscale_var.get()),
                "extra": self._cli_extras(), "translator": key, "language": opt(LANGS, self.lang_var.get())}

    def _can_start(self):
        if self.busy:
            return False
        if not os.path.isfile(PYEXE):
            messagebox.showerror("InkChange", f"A part of the app is missing:\n{PYEXE}")
            return False
        key = self._tkey()
        return not self._needs_key_missing(key) and self._builtin_ready(key)

    def _launch(self, job, title):
        self.busy, self._stopping, self._stop_file = True, False, ""
        self._pausing, self.paused = False, 0.0
        self._resume.clear()
        self._last_error, self._flagged, self._was_read = "", 0, 0
        self.translate_btn.config(state="disabled")
        self.preview_btn.config(state="disabled")
        self._start_run(title)
        self._log("Translator: %s -> %s%s%s" % (self._translator_name(self.translator_var.get()), job["language"], "  |  a marked spot is covered" if job["box"] else "",
                                               "  |  credits of websites are left out" if self.autowm_var.get() else ""))
        threading.Thread(target=self._worker, args=(job,), daemon=True).start()

    def start(self):
        if self.busy:
            return
        if self.items and not self.books:            # added by a script, not through the window
            self._books_changed()
        if not self.books:
            self.notice("Add a manga first: a folder, a zip or some pictures.", bad=True)
            return
        if not self._can_start():
            return
        self._save_quietly()
        out_dir = self.out_var.get().strip() or DEFAULT_OUTPUT
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError:
            self.notice("The folder to save to cannot be used: %s" % out_dir, bad=True)
            return
        sizes = [len(b.pages) for b in self.books]
        self.run = {"books": list(self.books), "progress": self.new_pace(sizes), "began": time.time(), "book": 0,
                    "what": "Getting Ready\u2026", "picture": self.books[0].pages[0], "reading": True}
        self.mode = "running"
        self.notice()
        self._launch(self._job(self.items, out_dir, False), "Translate %d page(s)" % sum(sizes))
        self.show_scene()
        self.go("translate")

    def preview_one(self):
        """Translate only the page that is shown."""
        if self.busy:
            self.page_note.configure(text="A translation is running. Try a page when it is done.", fg=self.look.p["muted"])
            return
        target = self.current_preview_path
        if not target or not self._can_start():
            return
        prev_out = os.path.join(PRIVATE, "_preview_out")
        shutil.rmtree(prev_out, ignore_errors=True)
        os.makedirs(prev_out, exist_ok=True)
        self.run = {}
        self.page_note.configure(text="Translating this page. It takes about half a minute\u2026", fg=self.look.p["muted"])
        self._launch(self._job([target], prev_out, True), "Preview: " + os.path.basename(target))

    def _monitor(self, out_dir, total, stop_event):
        """Counts the finished pages while the engine works, and shows the newest."""
        last = None
        while True:
            over = stop_event.wait(1.0)
            found = []
            for r, _d, files in os.walk(out_dir):
                found += [os.path.join(r, f) for f in files if f.lower().endswith(IMAGE_EXTS)]
            done = min(total, len({os.path.splitext(os.path.basename(f))[0] for f in found} | self._failed_pages))
            try:
                newest = max(found, key=os.path.getmtime) if found else None
            except OSError:
                newest = None
            if (done, newest) != last and done:
                last = (done, newest)
                self.log_queue.put(("__PAGES__", done, newest))
            if over:
                return

    def stop(self):
        """Ask the engine to stop: it ends the step it is in and saves every
        finished page first. If it has not ended after 15 seconds (waiting
        for a slow translator), it is closed; saving is long done by then.
        Pressed while the pages are still being prepared it counts as well."""
        if not self.busy or self._stopping:
            return
        self._stopping = True
        self._log("\nStopping - finished pages are being saved...")
        self.paused = 0.0
        self._resume.set()                   # it may stand still just now
        self._tick_view()
        self._ask_to_stop()

    def pause(self):
        """Pause: the engine ends the page in work and lets go of the graphics card. Continue: it
        goes on with the next page, with the settings as they are then (user, 2026-12-26)."""
        if not self.busy or self._stopping:
            return
        if self.paused:
            if self._needs_key_missing(self._tkey()) or not self._builtin_ready(self._tkey()):
                return
            self.run["began"] += time.time() - self.paused
            if "progress" in self.run:
                self.run["progress"].paused(time.time() - self.paused)
            if self.run.get("translating"):          # the pause is no work: measure the pages anew
                self.run["translating"] = None
            self._new_job = self._job(self.items, "", False)
            self._pausing, self.paused = False, 0.0
            self._save_quietly()
            self._log("\nGoing on. Translator: %s -> %s" % (self._translator_name(self.translator_var.get()), self._new_job["language"]))
            self._resume.set()
            self.show_scene()
            self._live_picture()
        elif not self._pausing:
            self._pausing = True
            self._log("\nPausing - the page in work is finished first...")
            self._tick_view()
            self._ask_to_stop()

    def _ask_to_stop(self):
        try:
            if self._stop_file:
                with open(self._stop_file, "w"):
                    pass
        except OSError:
            pass
        self.root.after(15000, self._close_if_stuck)

    def _close_if_stuck(self):
        proc = self.proc
        if self.busy and (self._stopping or self._pausing and not self.paused) and proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass

    def _summary(self, job, imgs, pairs, rc, seconds):
        """What the last screen says."""
        n, total = len(pairs), len(imgs)
        # a book read before takes half as long: that is no measure for the next one
        each = seconds / total if n == total and total >= 5 and self._was_read >= total and not job["preview"] else None
        took = mt_screens.clock(seconds)
        if n and n == total:
            title, text = "Finished", "%s translated in %s." % (mt_screens.count(n, "page"), took)
        elif n and self._stopping:
            title, text = "Stopped", "%d of %d pages are finished and saved. Nothing of them is lost." % (n, total)
        elif n:
            title, text = "Finished, but Not All of It", ("%d of %d pages were translated. The others could not be done%s" % (
                n, total, ": " + self._last_error if self._last_error else "."))
        elif self._stopping:
            title, text = "Stopped", "No page was finished yet, so nothing was saved."
        else:
            title, text = "That Did Not Work", (self._last_error or "The translation ended too early. The log says more.")
        if n and self._flagged and not self._stopping:
            text += " On %s something small may be left to look at; the log says where." % mt_screens.count(self._flagged, "page")
        return {"title": title, "text": text, "saved": n, "pairs": pairs, "first": next((p for p in imgs if p in pairs), None),
                "again": n < total, "preview": job["preview"], "per_page": each}

    def _on_close(self):
        if self.tray_var.get() and self._to_background():
            return
        self.quit()

    def quit(self):
        """Really end it. A running translation is stopped first, so that its finished pages
        are saved (they lie in a work folder until then)."""
        if self.busy and not self._quitting:
            if not messagebox.askyesno(
                    "InkChange", "A translation is running. If you quit, it stops here. The pages that are finished are saved.\n\n"
                    "Stop and quit?", icon="warning", default="no", parent=self.root):
                return
            self._quitting = True
            self._save_quietly()
            self.stop()
            self.root.withdraw()
            self.root.after(40000, self._end)        # whatever happens, it does not stay for ever
            return
        self._end()

    def _end(self):
        if not self._quitting:
            self._save_quietly()
        self._stopping = True
        proc = self.proc
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
        self._leave_background()
        self.root.destroy()

    def _to_background(self):
        """Hide the window; the icon beside the clock brings it back. Without an icon there
        would be no way back, so then it only goes down to the task bar."""
        if self.tray is None or not self.tray.show():
            self.root.iconify()
            return True
        self._save_quietly()
        self.root.withdraw()
        if not self.settings.get("tray_told"):           # said once, not every time
            self.settings["tray_told"] = True
            self.tray.message("InkChange is still open", "It goes on here beside the clock. Click the icon to open it again.")
        return True

    def _on_tray(self, what):
        if what == "quit":
            self._come_back()
            self.quit()
        else:
            self._come_back()

    def _come_back(self):
        self.root.deiconify()
        self.root.state("normal") if self.root.state() == "iconic" else None
        self.root.lift()
        self.root.focus_force()
        if self.tray is not None:
            self.tray.hide()

    def _leave_background(self):
        if self.tray is not None:
            self.tray.close()

    # ---- which finished page belongs to which page of the wording list -----------
    def _remember_pages(self, done):
        try:
            os.makedirs(self._manual_dir(), exist_ok=True)
            with open(os.path.join(self._manual_dir(), "done.txt"), "w", encoding="utf-8") as f:
                json.dump(done, f, ensure_ascii=False)
        except OSError:
            pass

    def _done_as(self):
        try:
            with open(os.path.join(self._manual_dir(), "done.txt"), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _page_name(jpath):
        try:
            with open(jpath, encoding="utf-8") as f:
                return json.load(f).get("name") or ""
        except (OSError, ValueError):
            return ""

    def _prune_debug_output(self, keep_pages=20):
        """Keep the engine's debug folder tiny, automatically.

        Running with -v makes the engine dump eight images per page (about
        7.7 MB each time). Left alone that quietly grows without limit. Only
        ONE of them - inpainted.png, the page with the Japanese erased - is
        worth keeping: it lets a bad page be re-checked offline later without
        translating it again. Everything else is deleted as soon as the run
        finishes, so the folder settles at roughly 1 MB per page.
        """
        root = RESULT_DIR
        if not os.path.isdir(root):
            return
        try:
            runs = sorted(
                (os.path.join(root, d) for d in os.listdir(root)
                 if os.path.isdir(os.path.join(root, d))),
                key=os.path.getmtime, reverse=True)
            for i, run in enumerate(runs):
                if i >= keep_pages:
                    shutil.rmtree(run, ignore_errors=True)
                    continue
                for f in os.listdir(run):
                    if f == "inpainted.png":
                        continue
                    p = os.path.join(run, f)
                    if os.path.isdir(p):
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        os.remove(p)
                if not os.listdir(run):
                    os.rmdir(run)
            logs = sorted((os.path.join(root, f) for f in os.listdir(root)
                           if f.startswith("log_") and f.endswith(".txt")),
                          key=os.path.getmtime, reverse=True)
            for old in logs[5:]:
                os.remove(old)
        except Exception:
            pass          # housekeeping must never break a translation

    def _worker(self, job):
        """The whole run, in its own thread. Everything it needs from the window was read
        before (job): Tk must not be asked from here, and sometimes answered wrong (2026-12-26)."""
        items, out_dir, cfg_path = job["items"], job["out_dir"], job["config"]
        is_preview, env = job["preview"], job["env"]
        input_dir = translated_dir = counter = None
        rc, pairs, failed, missing, home, imgs = 1, {}, set(), [], {}, []
        began = time.time()
        try:
            # Build a private input folder; the engine writes its results to
            # "<input_folder>-translated".
            imgs = list_all_images(items)
            total = max(1, len(imgs))
            use_box = bool(job["box"])
            _drop_old_work_folders()
            input_dir = tempfile.mkdtemp(prefix="mt_in_")
            self._stop_file = os.path.join(input_dir, "stop.request")
            translated_dir = input_dir + "-translated"
            enlarge = job["enlarge"]                         # -1 auto, 0 off, 2, 3
            upscaled = []
            self.log_queue.put(f"[prep] preparing {len(imgs)} page(s)"
                               + (" (blanking watermark box)" if use_box else "") + "\n")
            # Which page is of which book: each book gets a folder of its own here, so that
            # the engine never takes the names of one for another (2026-12-25; before, all
            # pages of all books lay in one heap, page 1 of each, page 2 of each...)
            books = mt_works.sort_into_books(imgs, [p for p in items if os.path.isdir(p)])
            home = {p: n for n, b in enumerate(books, 1) for p in b.pages}
            titles = list(dict.fromkeys(b.title for b in books))
            came_from = {}                   # name in the work folder -> (title, the page's own name)
            inputs = [input_dir]
            if len(books) > 1:
                inputs = [os.path.join(input_dir, "book%d" % n) for n in range(1, len(books) + 1)]
                for d in inputs:
                    os.makedirs(d)
                self.log_queue.put("[prep] %d different books, each is translated on its own:\n%s\n" % (
                    len(books), "\n".join("  %d. %s: %d page(s), %s to %s" % (
                        n, b.title, len(b.pages), os.path.basename(b.pages[0]), os.path.basename(b.pages[-1]))
                        for n, b in enumerate(books, 1))))
            used, source_of = set(), {}
            for src in [p for b in books for p in b.pages]:
                base = os.path.basename(src)
                name, i = base, 1
                n, e = os.path.splitext(base)
                # 3.jpg of one book and 3.webp of another: pages are known by their name
                # without its ending from here on, and one landed in the other's folder
                while os.path.splitext(name)[0].lower() in used:
                    name = f"{n}_{i}{e}"; i += 1
                if self._stopping:
                    break
                used.add(os.path.splitext(name)[0].lower())
                source_of[os.path.splitext(name)[0]] = src
                came_from[os.path.splitext(name)[0]] = (books[home[src] - 1].title, os.path.splitext(base)[0])
                place = inputs[home[src] - 1]
                parts = list(dict.fromkeys(map(os.path.dirname, books[home[src] - 1].pages)))
                if len(parts) > 1:           # chapters stay one after the other
                    place = os.path.join(place, "ch %d" % (parts.index(os.path.dirname(src)) + 1))
                    os.makedirs(place, exist_ok=True)
                dst = os.path.join(place, name)
                try:
                    if use_box:
                        img = clean_watermark(
                            Image.open(src), job["box"], fill=job["fill"])
                    else:
                        img = None
                    ratio = 1
                    if enlarge:
                        probe = img if img is not None else Image.open(src)
                        ratio = (auto_upscale_ratio(*probe.size) if enlarge == -1
                                 else int(enlarge))
                        if ratio > 1:
                            img = probe.convert("RGB").resize(
                                (probe.width * ratio, probe.height * ratio),
                                Image.LANCZOS)
                            upscaled.append((name, probe.size, img.size))
                    if img is not None:
                        # LOSSLESS: a plain .webp save is quality 80 - an
                        # enlarged page lost detail on every line before the
                        # engine even saw it (2026-09-29, book 2 p1/p8).
                        ext = os.path.splitext(dst)[1].lower()
                        if ext == ".webp":
                            img.save(dst, lossless=True, method=4)
                        elif ext in (".jpg", ".jpeg"):
                            img.save(dst, quality=100, subsampling=0)
                        else:
                            img.save(dst)
                    else:
                        shutil.copy(src, dst)
                except Exception as e:
                    self.log_queue.put(f"[prep] could not prepare {base}: {e}\n")

            if upscaled:
                a, was, now = upscaled[0]
                self.log_queue.put(
                    "[prep] enlarged %d small page(s) before translating, "
                    "e.g. %s %dx%d -> %dx%d. A page this small leaves "
                    "bubbles only a few dozen pixels wide, which is too "
                    "little room for English at a readable size.\n"
                    % (len(upscaled), a, was[0], was[1], now[0], now[1]))

            # progress monitor watches the engine's output folder
            self._monitor_stop = threading.Event()
            counter = threading.Thread(target=self._monitor, args=(translated_dir, total, self._monitor_stop), daemon=True)
            counter.start()

            cmd = build_command(PYEXE, inputs, translated_dir if len(books) > 1 else None, cfg_path,
                                extra=job["extra"])
            self.log_queue.put("[run] " + " ".join(cmd) + "\n")
            env = dict(env or os.environ, MT_STOP_FILE=self._stop_file)
            while True:
                rc = self._run_and_stream(cmd, cwd=APP_DIR, env=env) if not self._stopping else 0
                # 5 = the graphics card's connection broke (memory full, e.g. a
                # big model loaded in LM Studio). A new engine process goes on
                # with the next unfinished page; every start finishes at least
                # one, so this ends.
                failed |= self._failed_pages
                for _ in range(4 * total + 1):       # reading a page counts as well (rounds.py)
                    if rc != 5 or self._stopping or self._pausing:
                        break
                    self.log_queue.put("\n[!] The graphics card ran into a problem - "
                                       "restarting the engine with less memory "
                                       "(2 GB) and going on.\n\n")
                    env["MT_PERF"] = "baseline"
                    env["MT_TS_DUMP_GOES_ON"] = "1"          # the pages done so far keep their wording
                    self.log_queue.put(("__AGAIN__",))
                    rc = self._run_and_stream(cmd, cwd=APP_DIR, env=env)
                    failed |= self._failed_pages
                if not self._pausing or self._stopping or count_images_recursive(translated_dir) >= total:
                    break
                self.log_queue.put(("__PAUSED__",))
                self._resume.wait()
                self._resume.clear()
                if self._stopping:
                    break
                new = self._new_job                          # the settings as they are now
                cmd = build_command(PYEXE, inputs, translated_dir if len(books) > 1 else None, new["config"], extra=new["extra"])
                env = dict(new["env"], MT_STOP_FILE=self._stop_file, MT_TS_DUMP_GOES_ON="1")
                try:
                    os.remove(self._stop_file)
                except OSError:
                    pass
                self.log_queue.put(("__AGAIN__",))

            # Keep whatever pages DID finish, even when the run crashed or was
            # stopped - the temp folder is deleted below, so anything not
            # copied now is lost (2026-10-25: 6 good pages thrown away).
            produced = list_all_images([translated_dir])
            # With --ignore-errors the engine still SAVES a page whose
            # translation failed - untranslated. Those are not results
            # (2026-10-25: Sugoi failed all 31 pages, "Saved 31" anyway).
            produced = [p for p in produced
                        if os.path.splitext(os.path.basename(p))[0] not in failed]
            if not produced and failed:
                self.log_queue.put(
                    "\n[!] No page was translated - the translator failed on "
                    "every page (see the errors above). Nothing was saved and "
                    "the output folder was left as it was.\n")
            if produced:
                done_names = {os.path.splitext(os.path.basename(p))[0]
                              for p in produced}
                missing = sorted(n for n in map(os.path.basename, list_all_images([input_dir]))
                                 if os.path.splitext(n)[0] not in done_names)
                if missing and self._stopping:
                    self.log_queue.put("\nStopped with %d page(s) still to do:\n  %s\n"
                                       % (len(missing), ", ".join(missing)))
                elif missing:
                    self.log_queue.put(
                        "\n[!] %d page(s) were NOT translated (the translator "
                        "refused or failed them - see the errors above):\n  %s\n"
                        "Try them again on their own, or with another translator.\n"
                        % (len(missing), ", ".join(missing)))
                os.makedirs(out_dir, exist_ok=True)
                # Each book gets a folder of its own, never one that is there already. One book
                # used to go straight into the output folder, the one before it into "previous",
                # and the one before that was deleted (2026-12-26).
                folder = {t: out_dir if is_preview else free_folder(out_dir, t) for t in titles}
                for p in produced:
                    try:
                        stem = os.path.splitext(os.path.basename(p))[0]
                        title, own = came_from.get(stem, (titles[0], stem))
                        os.makedirs(folder[title], exist_ok=True)
                        d = os.path.join(folder[title], own + os.path.splitext(p)[1])
                        if os.path.exists(d):            # 1.png of two chapters
                            d = os.path.join(folder[title], os.path.basename(p))
                        shutil.copy(p, d)
                        if stem in source_of:
                            pairs[source_of[stem]] = d
                    except Exception as e:
                        self.log_queue.put(f"[save] {e}\n")
                self.log_queue.put("\nSaved %d translated page(s) to:\n%s\n" % (
                    len(pairs), "\n".join("  " + f for f in dict.fromkeys(folder.values()) if os.path.isdir(f))))
                if not is_preview:
                    self._remember_pages({stem: pairs[src] for stem, src in source_of.items() if src in pairs})
                    self.last_output_dir = out_dir if len(titles) > 1 else folder[titles[0]]
                self._prune_debug_output()
            if rc != 0 and not self._stopping:
                self.log_queue.put(f"\nFinished with errors (exit code {rc}).\n")
                if rc in (3221225477, -1073741819):   # 0xC0000005 access violation
                    self._last_error = ("The PC or the graphics card ran out of memory. Close big programs (a game, LM Studio) and "
                                        "try again. If it happens again: Options, Reading, Small pages, Off.")
                    self.log_queue.put("This is a Windows crash (access violation), usually out of memory.\n")
        except Exception as e:                       # noqa: BLE001 - said on the screen, not lost in a thread
            import traceback
            self._last_error = str(e) or type(e).__name__
            self.log_queue.put("\n[!] %s\n" % traceback.format_exc())
        finally:
            if counter:                      # its last word comes before "done", never after it
                self._monitor_stop.set()
                counter.join(5)
            for d in (input_dir, translated_dir):
                if d:
                    shutil.rmtree(d, ignore_errors=True)
            self.proc = None
            self.log_queue.put(("__DONE__", self._summary(job, imgs, pairs, rc, time.time() - began)))

    # Stage markers the engine already prints. We time them as they arrive,
    # so we learn where a page's seconds actually go without touching the
    # engine at all - it never times itself.
    _STAGES = (
        ("Loading models", "load"),
        ("Running text detection", "detect"),
        ("Running ocr", "ocr"),
        ("Running text translation", "translate"),
        ("Running mask refinement", "mask"),
        ("Inpainting ", "inpaint"),
        ("Running rendering", "render"),
        ("Saving ", "save"),
    )

    def _report_timings(self, timings):
        """One line per page showing where the seconds went."""
        timings = [(n, s) for n, s in timings if s >= 0.05]
        if not timings:
            return
        total = sum(s for _, s in timings)
        parts = " | ".join("%s %.1fs" % (n, s) for n, s in timings)
        worst = max(timings, key=lambda t: t[1])
        line = ("[timing] %s   = %.1fs total   (slowest: %s)"
                % (parts, total, worst[0]))
        self.log_queue.put(line + "\n")
        _save_timing(line)

    def _stage_of(self, line):
        for marker, name in self._STAGES:
            if marker in line:
                return name
        return None

    def _run_and_stream(self, cmd, cwd=None, quiet_label="", env=None):
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(
            cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, encoding="utf-8", errors="replace",
            creationflags=creationflags)
        try:                           # whatever ends this window ends the engine, too: it
            from mtengine import builtin      # must never go on alone and hold the graphics card
            builtin._end_with_us(self.proc)
        except Exception as e:
            self.log_queue.put("[!] The engine could not be tied to the window (%s)\n" % e)
        timings, cur, t0 = [], None, time.time()
        self._failed_pages = set()     # page names (no extension) that errored
        page = None
        checks = {}                    # page -> notes from the typesetter's [check]
        for line in self.proc.stdout:
            line = clean_line(line)
            if not line:
                continue
            self.log_queue.put(quiet_label + line)
            if "[check]" in line and page:
                note = line.split("[check]", 1)[1].strip()
                if note != "page OK":
                    checks.setdefault(page, [])
                    if note not in checks[page]:     # pages can be lettered twice
                        checks[page].append(note)
                else:
                    checks.setdefault(page, [])
            m = re.search(r"Reading the book \((.+?)\): (\d+) of (\d+)", line)
            if m:                      # rounds.py: the whole book is read before page 1 is translated
                self.log_queue.put(("__READING__", m.group(1), int(m.group(2)), int(m.group(3))))
                self._was_read += m.group(1) == "reading it"
                timings, cur, t0 = [], None, time.time()
            power = re.search(r"Graphics memory: up to (\d+) GB - (.*)", line)
            if power:
                import mt_hardware                   # here, for the answer can take a second
                try:
                    card = (mt_hardware.gpu() or {}).get("name") or ""
                except Exception:                    # not every card says it
                    card = ""
                self.log_queue.put(("__POWER__", power.group(1), card, power.group(2).strip()))
            if "translator is loading" in line:
                self.log_queue.put(("__AI_LOADS__",))
            elif "translator ready" in line:
                self.log_queue.put(("__AI_READY__",))
            m = re.search(r"Loading now: (.+) \((\d+) of (\d+)\)", line)
            if m:                      # run.preload: what stays loaded, one part after the other
                self.log_queue.put(("__LOADS__", m.group(1), int(m.group(2)), int(m.group(3))))
            m = re.search(r"Translating the book: (\d+) of (\d+)", line)
            if m:
                self.log_queue.put(("__SAYING__", int(m.group(1)), int(m.group(2))))
            if "The book is read." in line:
                self.log_queue.put(("__READ__",))
            if re.search(r"\b(ERROR|Error)\b", line):
                self._last_error = re.sub(r"^\s*(\[[^\]]*\]\s*)*(ERROR:?\s*)?", "", line).strip()[:300]
            if "Translating:" in line:
                self.log_queue.put(("__TRANSLATING__",))
                m = re.search(r'Translating:\s*"([^"]+)"', line)
                page = os.path.splitext(os.path.basename(m.group(1)))[0] if m else None
            elif "Page failed:" in line:
                # by its own name: pages are saved while the next one runs
                m = re.search(r"Page failed: (.+) \([^()]*\)\s*$", line)
                if m:
                    self._failed_pages.add(os.path.splitext(m.group(1))[0])
            stage = self._stage_of(line)
            if stage:
                self.log_queue.put(("__STAGE__", stage))
                now = time.time()
                if cur:
                    timings.append((cur, now - t0))
                cur, t0 = stage, now
            elif "Translating:" in line and cur:
                timings.append((cur, time.time() - t0))
                self._report_timings(timings)
                timings, cur, t0 = [], None, time.time()
        if cur:
            timings.append((cur, time.time() - t0))
        self._report_timings(timings)
        self.proc.stdout.close()
        rc = self.proc.wait()
        self.proc = None
        self._report_checks(checks)
        return rc

    def _report_checks(self, checks):
        """End-of-run list of the pages worth a look, and why.

        Problems used to be found only by reading the whole book; the
        typesetter now checks every page it letters (mt_typeset.page_check)
        and this gathers its notes in one place.
        """
        if not checks:
            return
        flagged = {p: n for p, n in checks.items() if n}
        self._flagged = len(flagged)
        lines = ["", "=" * 60,
                 "PAGE CHECK: %d of %d page(s) worth a look"
                 % (len(flagged), len(checks))]
        for p in sorted(flagged):
            lines.append("  %s:" % p)
            lines.extend("      - %s" % n for n in flagged[p])
        if not flagged:
            lines.append("  every page passed: no leftover Japanese, tiny text "
                         "or spills found")
        lines.append("=" * 60)
        self.log_queue.put("\n".join(lines) + "\n")

    # ---- logging / progress ----------------------------------------------
    def _log(self, msg):
        self.log_queue.put(msg + "\n")

    _MAX_RUNS = 20      # older runs are dropped from the log

    def _start_run(self, title):
        """Begin a new log section (goes through the queue, so it stays in
        order with the lines logged around it)."""
        self.log_queue.put(("__RUN_START__",
                            "%s  -  %s" % (time.strftime("%H:%M:%S"), title)))


# --------------------------------------------------------------------------- #
#  High-DPI displays (1440p, 4K, and any Windows scaling above 100%)           #
# --------------------------------------------------------------------------- #
# Without this, Windows treats the app as a legacy 96-DPI program: it renders
# the window at 96 DPI and then BITMAP-STRETCHES it to the display scaling.
# That is exactly the "grainy" look - every letter and border is a blurred,
# resampled version of a smaller image. Declaring the process DPI-aware stops
# the stretching and makes Windows hand us real pixels; we then scale the UI
# ourselves so it stays the same physical size instead of shrinking.
def enable_hidpi():
    """Tell Windows we draw at the real resolution. Call BEFORE Tk starts.

    Returns a short description of the awareness actually in force, e.g.
    "per-monitor-v2", or "unaware" - the log shows the truth, not a hope.

    THE BUG THIS REPLACES (2026-09-28): the old code called
    SetProcessDpiAwarenessContext(-4) without declaring the argument type.
    ctypes passes a bare Python int as a 32-bit C int, so on 64-bit Windows
    the function received 0x00000000FFFFFFFC instead of the handle -4, said
    "invalid parameter" by returning FALSE - and since that is not an
    exception, the code returned True, logged "hidpi=True" and never tried
    the fallbacks. The app stayed DPI-UNAWARE: Windows kept bitmap-
    stretching it (the blur) and reported 96 DPI to it (so the layout never
    scaled either). That is why the "fix" did nothing.

    This is the same model the Claude desktop app (Chromium) uses:
    per-monitor-v2 awareness, and a UI scale of exactly monitor DPI / 96.
    """
    if not sys.platform.startswith("win"):
        return "not-windows"
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    try:                       # Windows 10 1703+: per-monitor v2 (Chromium's mode)
        f = user32.SetProcessDpiAwarenessContext
        f.argtypes = [ctypes.c_void_p]
        f.restype = wintypes.BOOL
        for ctx in (-4, -3):   # PER_MONITOR_AWARE_V2, then PER_MONITOR_AWARE
            if f(ctypes.c_void_p(ctx)):
                break
    except Exception:
        pass
    if _dpi_awareness() in ("unaware", "unknown"):
        try:                   # Windows 8.1+: per-monitor
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
    if _dpi_awareness() in ("unaware", "unknown"):
        try:                   # Vista+: system-wide; still stops the blur
            user32.SetProcessDPIAware()
        except Exception:
            pass
    return _dpi_awareness()


def _dpi_awareness():
    """What Windows says this process's DPI awareness really is."""
    if not sys.platform.startswith("win"):
        return "not-windows"
    import ctypes
    try:
        user32 = ctypes.windll.user32
        g = user32.GetThreadDpiAwarenessContext
        g.restype = ctypes.c_void_p
        a = user32.GetAwarenessFromDpiAwarenessContext
        a.argtypes = [ctypes.c_void_p]
        a.restype = ctypes.c_int
        ctx = g()
        v = int(a(ctx))
        if v == 2:
            try:
                eq = user32.AreDpiAwarenessContextsEqual
                eq.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                if eq(ctypes.c_void_p(ctx), ctypes.c_void_p(-4)):
                    return "per-monitor-v2"
            except Exception:
                pass
            return "per-monitor"
        return {0: "unaware", 1: "system"}.get(v, "unknown")
    except Exception:
        pass
    try:
        return "system" if ctypes.windll.user32.IsProcessDPIAware() else "unaware"
    except Exception:
        return "unknown"


def _window_dpi(root):
    """DPI of the monitor the window is on (per-monitor aware), or None."""
    if not sys.platform.startswith("win"):
        return None
    try:
        import ctypes
        user32 = ctypes.windll.user32
        f = user32.GetDpiForWindow
        f.argtypes = [ctypes.c_void_p]
        f.restype = ctypes.c_uint
        try:
            hwnd = int(root.wm_frame(), 16)      # the real top-level window
        except Exception:
            hwnd = int(root.winfo_id())
        return int(f(ctypes.c_void_p(hwnd))) or None
    except Exception:
        return None


def display_scale(root, override=None):
    """UI scale factor, 1.0 at 96 DPI. 125% -> 1.25, 150% -> 1.5.

    Exactly what Windows' "Scale" setting says for the monitor the window
    is on - the same factor the Claude app and every browser use.
    """
    try:
        if override:
            return max(0.75, min(3.0, float(override)))
    except (TypeError, ValueError):
        pass
    dpi = _window_dpi(root)
    if not dpi:
        try:
            dpi = float(root.winfo_fpixels("1i"))
        except Exception:
            dpi = 96.0
    return max(0.75, min(3.0, float(dpi) / 96.0))


def apply_scale(root, scale):
    """Make Tk lay out for `scale`. Point-sized fonts follow automatically."""
    try:
        root.tk.call("tk", "scaling", 96.0 * scale / 72.0)
    except Exception:
        pass
    return scale


LOG_PATH = os.path.join(SHELF, "cache", "gui_error.log")
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
TIMINGS_PATH = os.path.join(PRIVATE, "_timings.log")


def _save_timing(line, keep=400):
    """Append one per-page [timing] line to app\\_timings.log.

    The timings used to exist only in the window's log and were lost when
    the app closed, so every speed decision had to be argued from one old
    run. Kept to the last `keep` lines (a few KB). Never raises.
    """
    try:
        import datetime
        stamp = "%s  %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            line.strip())
        old = []
        if os.path.isfile(TIMINGS_PATH):
            with open(TIMINGS_PATH, encoding="utf-8", errors="replace") as f:
                old = f.read().splitlines()
        old = (old + [stamp])[-keep:]
        with open(TIMINGS_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(old) + "\n")
    except Exception:
        pass


def _logfile(msg):
    try:
        import datetime
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")
    except Exception:
        pass


def main():
    import traceback
    _logfile("=== app starting ===")
    _logfile(f"python={sys.executable}  PIL={_HAS_PIL}  DND={_HAS_DND}")
    import mt_tray
    if mt_tray.wake():            # it runs already, perhaps hidden beside the clock
        _logfile("already open: brought to the front")
        return
    try:                          # its own icon in the task bar, not Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("InkChange.App")
    except Exception:
        pass
    awareness = enable_hidpi()    # must happen before the first Tk window
    _logfile(f"dpi awareness={awareness}")
    try:
        root = TkinterDnD.Tk() if _HAS_DND else tk.Tk()
    except Exception:
        _logfile("TkinterDnD failed, falling back to plain Tk:\n" + traceback.format_exc())
        root = tk.Tk()

    def _excepthook(exc_type, exc, tb):
        _logfile("UNHANDLED:\n" + "".join(traceback.format_exception(exc_type, exc, tb)))
    sys.excepthook = _excepthook

    try:
        app = App(root)
        try:
            app.tray = mt_tray.Tray(lambda what: app.log_queue.put(("__TRAY__", what)), os.path.join(APP_DIR, "icon.ico"))
        except Exception:
            _logfile("no icon beside the clock:\n" + traceback.format_exc())
        _logfile("app window created OK  (display scale %.0f%%, window dpi %s)"
                 % (app.dpi_scale * 100, _window_dpi(root)))
        root.after(1500, app.after_start)
        root.mainloop()
    except Exception:
        _logfile("CRASH during startup:\n" + traceback.format_exc())
        try:
            messagebox.showerror("InkChange error",
                                 "The app hit an error. Details saved to:\n" + LOG_PATH)
        except Exception:
            pass
        raise


if __name__ == "__main__":
    import sys
    main()
