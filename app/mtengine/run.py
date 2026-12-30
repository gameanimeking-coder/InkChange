"""Synchronous local manga translation and the reusable single-page engine.

A page goes through these steps:

1. Load the EXIF-oriented RGB image, keeping its alpha channel and metadata.
2. Detect text lines and read them with OCR.
3. Find panels, merge lines into speeches, split shapes and restore reading order.
4. Apply the source dictionary, translate, adjust case and punctuation, and
   apply the translation dictionary.
5. Filter translations that should be left as originally drawn.
6. Refine the mask, inpaint the surviving regions and clean up residue.
7. Letter the translated speeches and restore the original alpha channel.
8. Save atomically, copying the original bytes when nothing changed and the
   output format is unchanged.

Engine.translate_page() implements the RGB portion of this pipeline. Image
loading, filesystem handling, retries and saving belong to the local runner.
"""

from __future__ import annotations

import mt_trouble
import argparse
import asyncio
import copy
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import threading
import time
import traceback
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any
from urllib.parse import unquote

# The application's mt_* modules live beside the mtengine package.
APP_DIR = Path(__file__).resolve().parent.parent
APP_PARENT = APP_DIR.parent
if str(APP_DIR) in sys.path:
    sys.path.remove(str(APP_DIR))
sys.path.insert(0, str(APP_DIR))


IMAGE_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}

MOANS_IN_LATIN = {"ENG", "ESP", "FRA", "DEU", "PTB", "ITA"}
VERTICAL_LANGUAGES = frozenset({"CHS", "CHT", "JPN", "KOR"})
PUNCTUATION_LANGUAGES = frozenset({"CHS", "CHT", "JPN"})

DEFAULT_CONFIG: dict[str, Any] = {
    "render": {
        "uppercase": False,
        "lowercase": False,
    },
    "translator": {
        "translator": "builtin",
        "target_lang": "ENG",
        "gpt_config": None,
    },
    "inpainter": {
        "inpainter": "lama",
        "inpainting_size": 1536,
    },
    "detector": {
        "detection_size": 2048,
        "text_threshold": 0.3,
        "box_threshold": 0.4,
        "unclip_ratio": 2.6,
    },
    "mask_dilation_offset": 10,
}

Dictionary = list[tuple[re.Pattern[str], str]]


def _configure_stdout() -> None:
    """Keep non-ASCII OCR and translation output intact on Windows too."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError, AttributeError):
            pass


_print_lock = threading.Lock()


def _print(message: object, name: str = "local") -> None:
    with _print_lock:         # pages are saved in a second thread
        sys.stdout.write(f"[{name}] {message}\n")
        sys.stdout.flush()


class _Logger:
    def __init__(
        self,
        verbose: bool = False,
        callback: Callable[[str], None] | None = None,
    ) -> None:
        self.verbose = verbose
        self.callback = callback

    def _write(self, message: object, name: str) -> None:
        if self.callback is None:
            _print(message, name)
        else:
            self.callback(f"[{name}] {message}")

    def info(self, message: object) -> None:
        self._write(message, "local")

    def warning(self, message: object) -> None:
        self._write(message, "warning")

    def error(self, message: object) -> None:
        self._write(message, "error")

    def debug(self, message: object) -> None:
        if self.verbose:
            self._write(message, "debug")


GPU_RESET = 5      # exit code: start me again, I will go on where I stopped


class _GpuReset(Exception):
    """The connection to the graphics card broke (usually its memory was
    full). It stays broken for this process, whatever is released - measured
    2026-12-21 - so the run has to go on in a new one."""


class _Stopped(BaseException):
    """The app asked to stop (MT_STOP_FILE appeared). Not an Exception, so no
    stage mistakes it for a failed page."""


def _check_stop() -> None:
    path = os.environ.get("MT_STOP_FILE")
    if path and os.path.exists(path):
        raise _Stopped


class _Saver:
    """Saves finished pages while the next page is being worked on.

    One thread, in order. At most `waiting` pages are held in memory: when
    saving falls behind, the engine waits, so a book of any length needs the
    same memory. close() returns when everything handed over is on disk.
    """

    def __init__(self, waiting: int) -> None:
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="save")
        self._places = threading.BoundedSemaphore(waiting)
        self._jobs: list[Any] = []
        self.failed = 0

    def add(self, work: Callable[[], None]) -> None:
        self._places.acquire()

        def run() -> None:
            try:
                work()
            finally:
                self._places.release()

        self._jobs = [job for job in self._jobs if not job.done()]
        self._jobs.append(self._pool.submit(run))

    def wait(self) -> None:
        for job in self._jobs:
            job.exception()          # waits; work() reports its own errors
        self._jobs = []

    def close(self) -> None:
        self.wait()
        self._pool.shutdown(wait=True)


class TranslatorSetupError(RuntimeError):
    """The configured translator could not be constructed."""


@dataclass(slots=True)
class PageResult:
    """The RGB result of a single page, independent of its output filename."""

    image: Any
    regions: list[Any] = field(default_factory=list)
    unchanged: bool = False
    failed_stage: str | None = None


@dataclass(slots=True)
class _LoadedImage:
    rgb: Any
    alpha: Any
    image_format: str
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _Job:
    source: Path
    destination: Path


def _path(value: str | os.PathLike[str]) -> Path:
    text = unquote(os.fspath(value))
    if text.lower().startswith("file:///"):
        text = text[7:]
        if os.name == "nt" and re.match(r"^/[A-Za-z]:", text):
            text = text[1:]
    elif text.lower().startswith("file://"):
        text = text[7:]
    return Path(text).expanduser().absolute()


def _existing_path(value: str) -> Path:
    path = _path(value)
    if not path.exists():
        raise argparse.ArgumentTypeError(f"Path does not exist: {path}")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _normalise_config(
    supplied: Mapping[str, Any] | None,
    log: _Logger,
) -> dict[str, Any]:
    config = copy.deepcopy(DEFAULT_CONFIG)
    if supplied is None:
        return config
    if not isinstance(supplied, Mapping):
        raise ValueError("Configuration must be a JSON object")

    for key, value in supplied.items():
        if key == "force_simple_sort":
            continue
        if key not in config:
            log.debug(f"Ignoring unknown configuration key: {key}")
            continue

        default = config[key]
        if isinstance(default, dict):
            if value is None:
                continue
            if not isinstance(value, Mapping):
                raise ValueError(f"Configuration section {key} must be an object")
            for subkey, subvalue in value.items():
                if subkey == "force_simple_sort":
                    continue
                if subkey in default:
                    if subvalue is not None:
                        default[subkey] = subvalue
                else:
                    log.debug(f"Ignoring unknown configuration key: {key}.{subkey}")
        elif value is not None:
            config[key] = value

    translator = config["translator"]
    translator["target_lang"] = str(translator["target_lang"] or "ENG").upper()

    detector = config["detector"]
    detector["detection_size"] = int(detector["detection_size"])
    for key in ("text_threshold", "box_threshold", "unclip_ratio"):
        detector[key] = float(detector[key])

    inpainter = config["inpainter"]
    inpainter["inpainting_size"] = int(inpainter["inpainting_size"])
    config["mask_dilation_offset"] = int(config["mask_dilation_offset"])

    return config


def _gpt_settings(
    value: Any,
    config_dir: Path | None,
    log: _Logger,
) -> dict[str, Any]:
    if not value:
        return {}
    if isinstance(value, Mapping):
        return dict(value)

    raw = Path(os.path.expanduser(os.fspath(value)))
    path = _path(value)
    if not raw.is_absolute() and config_dir is not None:
        relative = config_dir / raw
        if relative.is_file() or not path.is_file():
            path = relative

    if not path.is_file():
        log.warning(f"GPT configuration file not found: {path}")
        return {}

    return _read_json(path)


def _font_path(explicit: str | os.PathLike[str] | None) -> str:
    if explicit:
        return str(_path(explicit))

    candidates = (
        APP_PARENT / "fonts" / "InkChange-Narrow.ttf",
        APP_PARENT / "fonts" / "comic shanns 2.ttf",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    # Let the typesetter report a missing font only if lettering is needed.
    return str(candidates[0])


def _load_dictionary(
    path: str | os.PathLike[str] | None,
    log: _Logger,
) -> Dictionary:
    rules: Dictionary = []
    if not path:
        return rules

    with _path(path).open("r", encoding="utf-8-sig") as stream:
        for number, raw in enumerate(stream, start=1):
            line = re.split(r"#|//", raw, maxsplit=1)[0].strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) not in (1, 2):
                log.error(f"Invalid dictionary entry at line {number}: {line}")
                continue

            pattern = parts[0]
            replacement = parts[1] if len(parts) == 2 else ""
            try:
                compiled = re.compile(pattern)
                # Validate replacement escapes and group references up front.
                compiled.sub(replacement, "")
            except (re.error, IndexError, ValueError, OverflowError):
                log.error(f"Invalid dictionary entry at line {number}: {line}")
                continue

            rules.append((compiled, replacement))

    return rules


def _apply_dictionary(
    texts: Sequence[str],
    rules: Dictionary,
    kind: str,
    log: _Logger,
) -> list[str]:
    result: list[str] = []
    changed = False

    for original in texts:
        text = original
        for pattern, replacement in rules:
            text = re.sub(pattern, replacement, text)
        if text != original:
            if not changed:
                log.info(f"{kind.capitalize()}-translation replacements:")
                changed = True
            log.info(f"{original} => {text}")
        result.append(text)

    if not changed:
        log.info(f"No {kind}-translation replacements made.")
    return result


_PUNCTUATION_RULES = (
    ("(", "（「【"),
    ("（", "(「【"),
    (")", "）」】"),
    ("）", ")」】"),
    ("[", "［【「"),
    ("［", "[【「"),
    ("]", "］】」"),
    ("］", "]】」"),
    ("「", "“‘『【"),
    ("」", "”’』】"),
    ("『", "“‘「【"),
    ("』", "”’」】"),
    ("【", "(（「『["),
    ("】", ")）」』]"),
)

_FINAL_PUNCTUATION = str.maketrans(
    {
        "“": "「",
        "‘": "「",
        "”": "」",
        "’": "」",
        "[": "【",
        "]": "】",
    }
)


def _fix_punctuation(source: str, translated: str, target: str) -> str:
    if not source or not translated or target not in PUNCTUATION_LANGUAGES:
        return translated

    for opening, closing in (("『", "』"), ("「", "」"), ("【", "】")):
        if opening not in source or closing not in source:
            continue
        count = source.count(opening)
        if (
            count in (translated.count('"'), translated.count("＂"))
            and not translated.isascii()
        ):
            translated = re.sub(
                r'"([^"]*)"',
                lambda match: opening + match.group(1) + closing,
                translated,
            )
        break

    for standard, alternatives in _PUNCTUATION_RULES:
        count = source.count(standard)
        if not count:
            continue
        if count == sum(source.count(char) for char in alternatives):
            continue
        if count != sum(translated.count(char) for char in standard + alternatives):
            continue
        translated = translated.translate(
            str.maketrans({char: standard for char in alternatives})
        )

    return translated.translate(_FINAL_PUNCTUATION)


def _log_stage_error(
    log: _Logger,
    stage: str,
    error: Exception,
    translate_error: type[Exception] | tuple[()] = (),
) -> None:
    if stage == "translating" and isinstance(error, translate_error):
        details = str(error)
    else:
        details = traceback.format_exc().rstrip()
    log.error(f"Error during {stage}:\n{details}")


class Engine:
    """A reusable, synchronous engine. Models are constructed on first use.

    Pass a configuration dictionary and, optionally, dictionary/font paths.
    The optional log callback receives complete prefixed log messages. Without
    a callback, messages go to stdout.

    translate_page() accepts an RGB numpy array and does not modify the
    caller's original image. A recoverable stage failure returns that original
    image with failed_stage set. GPU and translator setup errors propagate.
    """

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        font_path: str | os.PathLike[str] | None = None,
        pre_dict: str | os.PathLike[str] | None = None,
        post_dict: str | os.PathLike[str] | None = None,
        verbose: bool = False,
        log: Callable[[str], None] | None = None,
        config_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.log = _Logger(verbose, log)
        self.verbose = verbose
        self.config = _normalise_config(config, self.log)
        self.target_lang = self.config["translator"]["target_lang"]
        self.font_path = _font_path(font_path)
        import mt_fonts

        wanted, self.font_path = self.font_path, mt_fonts.for_language(
            self.font_path, self.config["translator"]["target_lang"]
        )
        if self.font_path != wanted:
            self.log.info(
                f"Font: {os.path.basename(wanted)} cannot draw this language - using "
                f"{os.path.basename(self.font_path).partition('#')[0]}"
            )
        self.config_dir = _path(config_dir) if config_dir else None

        self._has_pre_dict = bool(pre_dict)
        self._has_post_dict = bool(post_dict)
        self._pre_rules = _load_dictionary(pre_dict, self.log)
        self._post_rules = _load_dictionary(post_dict, self.log)

        # Optional regex (config "filter_text"): matching text, such as a
        # reprint notice, is left as drawn.
        pattern = (config or {}).get("filter_text")
        self._filter_text = None
        if pattern:
            try:
                self._filter_text = re.compile(str(pattern))
            except re.error as error:
                self.log.error(f"Invalid filter_text: {error}")

        self.gpu_broken = False
        self.pages_done = 0          # in this process
        self.pages_read = 0          # rounds.py: steps of the reading done
        self.keep: set[str] = set()  # models a round needs for its next page too
        self.reset = _GpuReset
        self.next_picture: Callable[[], Any] | None = None      # rounds.py: the page after this one
        self.in_background: Callable[[Callable[[], None]], None] | None = None

        # How much of the PC may be used (see app/mt_perf.py)
        import mt_perf

        self.builtin = self.config["translator"]["translator"] == "builtin"
        self.plan = plan = mt_perf.plan(self.builtin)
        gb, ram = plan["gb"], plan["ram"]
        self.low_memory = not plan["all"]
        self.book_first = plan["book_first"]       # the built-in translator does the whole book in one go
        self.painter_stays = gb >= 4
        self.log.info(f"Graphics memory: up to {gb} GB - {plan['why']}")
        self.log.info(f"System RAM: up to {ram} GB - {plan['ram_why']}")
        os.environ["MT_PAINTER_SIZES"] = "4" if gb >= 4 and ram >= 4 else "2"
        os.environ["MT_JUDGE_TWIN"] = "1" if gb >= 4 and ram >= 4 else "0"
        os.environ["MT_CUTTER_SIDE"] = "768" if gb >= 4 else "512"
        if gb < 6 or ram < 4:
            os.environ["MT_OCR_BATCH"] = str(mt_perf.BASELINE_OCR_BATCH * (2 if gb >= 4 and ram >= 4 else 1))
            short = mt_perf.shortage() if gb < 4 else ""
            if short:
                self.log.warning(short)
            limit = mt_perf.BASELINE_INPAINT
            if self.config["inpainter"]["inpainting_size"] > limit:
                self.log.info(f"Erase detail size is limited to {limit}, larger pages are done in pieces")
                self.config["inpainter"]["inpainting_size"] = limit
        self._loading_announced = False
        self._translate_error: type[Exception] | tuple[()] = ()
        self._stage_name = "detection"
        self.timings: dict[str, list[float]] = defaultdict(list)

        # The local runner supplies a stem for verbose artifacts. A GUI can
        # also set it before translating a page.
        self.page_stem = "page"
        self._last_debug_ms = 0

    def _announce_models(self) -> None:
        if not self._loading_announced:
            self.log.info("Loading models")
            self._loading_announced = True

    @cached_property
    def detector(self) -> Any:
        self._announce_models()
        from .finder import Finder

        return Finder(self.log.info)

    @cached_property
    def reader(self) -> Any:
        self._announce_models()
        from .read import Reader

        return Reader()

    @cached_property
    def panel_finder(self) -> Any:
        self._announce_models()
        from . import ours

        return ours.Panels()

    @cached_property
    def inpainter(self) -> Any:
        self._announce_models()
        from .inpaint import Inpainter

        return Inpainter()

    @cached_property
    def translator(self) -> Any:
        self._announce_models()
        import mt_vulkan

        try:
            from . import translate

            self._translate_error = translate.TranslateError
            settings = self.config["translator"]
            gpt_config = _gpt_settings(
                settings["gpt_config"], self.config_dir, self.log
            )
            translator = translate.make(settings["translator"], gpt_config)
            if not callable(getattr(translator, "translate", None)):
                raise TypeError("Translator does not provide translate()")
            return translator
        except mt_vulkan.GpuUnavailable:
            raise
        except Exception as error:
            raise TranslatorSetupError(str(error)) from error

    @contextmanager
    def _stage(self, name: str, marker: str | None = None) -> Iterator[None]:
        _check_stop()
        self._stage_name = name
        if marker:
            self.log.info(marker)
        started = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name].append(time.perf_counter() - started)

    def _let_go(self, *models: str) -> None:
        """Baseline: take models off the graphics card once their step is
        done."""
        if not self.low_memory:
            return
        self.release(*(name for name in models if name not in self.keep and not (name == "inpainter" and self.painter_stays and "detector" not in self.keep)))

    def release(self, *models: str) -> None:
        if not self.low_memory or not models:
            return
        import gc

        for name in models:
            gone = self.__dict__.pop(name, None)
            if hasattr(gone, "close"):               # our finder has a program of its own running
                gone.close()
        gc.collect()

    def close(self) -> None:
        """End the built-in translator, if it was started."""
        translator = self.__dict__.get("translator")
        if hasattr(translator, "close"):
            translator.close()

    def _rest_translator(self) -> None:
        """Baseline on a small card: the built-in translator makes room for
        the next steps. With room to spare it stays (loading takes 3-5 s)."""
        if not (self.low_memory and self.builtin):
            return
        import mt_hardware

        card = mt_hardware.gpu()
        if card and card["free_mb"] is not None and card["free_mb"] < 3000:
            self.close()

    def _split_shapes(self, image: Any, regions: list[Any]) -> list[Any]:
        enabled = os.environ.get("MT_TS_SHAPES", "1").strip().lower()
        if enabled in {"0", "false", "no"} or not regions:
            return regions

        import mt_vulkan

        try:
            import mt_typeset
            from .types import TextLine, TextRegion

            def quad_cls(
                pts: Any,
                text: str,
                prob: float,
                fr: int,
                fg: int,
                fb: int,
                br: int,
                bg: int,
                bb: int,
            ) -> TextLine:
                return TextLine(
                    pts, text, prob, (fr, fg, fb), (br, bg, bb)
                )

            async def ocr(lines: list[Any]) -> list[Any]:
                return self.reader.read(image, lines)

            # Splitting may edit regions in place. Keep a clean set to fall
            # back to if the optional splitter fails halfway through.
            working = copy.deepcopy(regions)
            split = asyncio.run(
                mt_typeset.split_shapes(
                    image,
                    working,
                    ocr,
                    quad_cls,
                    TextRegion,
                )
            )
            return working if split is None else list(split)
        except mt_vulkan.GpuUnavailable:
            raise
        except Exception as error:
            self.log.warning(f"[mt_shapes] skipped ({error})")
            return regions

    def _merge(self, image: Any, units: list[Any], whole: Any = ()) -> list[Any]:
        from . import bubbletext, merge

        panels = self.panel_finder.find(image, texts=[tuple(int(v) for v in u.xyxy) for u in units])
        self._panels = panels
        regions, rejected = merge.merge(
            units,
            self.target_lang,
            panels=panels,
            right_to_left=True,
            panels_ordered=True,
            source_lang=None,
        )
        kept_boxes = [tuple(int(v) for v in region.xyxy) for region, _reason in rejected]
        for region, reason in rejected:
            self.log.info(f"Filtered out: {region.text}")
            self.log.info(f"Reason: {reason}")

        # The user's choice: a bubble with two texts is split, so each English
        # stands in its own place. For a bubble read as one piece only when the
        # pieces can be read: "．．．" "．．．" lost the good reading once.
        done = [r for r in regions if bubbletext.read_whole(r, whole) is not None]
        regions = self._split_shapes(image, [r for r in regions if not any(r is d for d in done)])
        for region in done:
            pieces = self._split_shapes(image, [region])
            regions += pieces if bubbletext.readable(pieces) else [region]
        regions = self._none_lost(units, regions, kept_boxes)
        if regions:
            ordered = merge.sort_regions(
                regions,
                panels=panels,
                panels_ordered=True,
                right_to_left=True,
            )
            # Accommodate both an in-place sort and a returned ordered list.
            if ordered is not None:
                regions = list(ordered)
        return regions

    def _none_lost(self, units: list[Any], regions: list[Any], rejected: list[Any]) -> list[Any]:
        """A line the reader was sure of must not vanish while speeches are joined and split."""
        import mt_bubbles

        from . import memory, merge

        for unit in memory.missing(units, regions):
            box = tuple(int(v) for v in unit.xyxy)
            if any(mt_bubbles._box_overlap(box, b) > 0.5 for b in rejected):
                continue
            again, _no = merge.merge([unit], self.target_lang, panels=[], right_to_left=True,
                                     panels_ordered=True, source_lang=None)
            if not again:
                continue
            parts = [r for r in regions if mt_bubbles._box_overlap(tuple(int(v) for v in r.xyxy), box) > 0.6]
            self.log.info("a line got lost while joining, back again: %s" % unit.text)
            regions = [r for r in regions if not any(r is p for p in parts)] + list(again)
        return regions

    def _answers(self, regions: list[Any], queries: list[str]) -> list[str]:
        """The translator's answers, except for what it is bad at: moans get
        fixed wording, a sentence chopped over several bubbles goes as one,
        and a sentence broken off before another speaker says so."""
        import mt_moans
        import mt_say

        n = len(queries)
        plain = self.target_lang == "ENG" and mt_say.enabled()
        stammered: set[int] = set()
        out: list[str] = [""] * n
        ask = {i: q for i, q in enumerate(queries)}
        if plain:                                # replies, laughs, drawn sounds (mt_say.py)
            for i, text in enumerate(queries):
                out[i] = mt_say.fixed(text)
                if out[i]:
                    del ask[i]
        if self.target_lang in MOANS_IN_LATIN:
            for i, text in list(ask.items()):
                if mt_moans.is_moan(text) and mt_moans.english(text):
                    out[i] = mt_moans.english(text)
                    del ask[i]
        if self.target_lang == "ENG":            # EPISODE 2, then CHAPTER 3 (2026-12-23)
            for i, text in list(ask.items()):
                number = re.fullmatch(r"第\s*([0-9０-９]+)\s*話", text.strip())
                if number:
                    out[i] = "Chapter %d" % int(number.group(1))
                    del ask[i]
                elif re.fullmatch(r"(?=.*ざわ)([ざさ]わ[っッ]*[．…。・~〜～ー]*\s*)+", text.strip()):      # a crowd: SAWA... ZAW... (page 50)
                    out[i] = "Murmur..."
                    del ask[i]
                elif re.fullmatch(r"[ー―─—]*が[．…。]*", text.strip()):       # ――が alone: THAT (page 113)
                    out[i] = "But..."
                    del ask[i]
                elif re.fullmatch(r"で[．…。？?]*", text.strip()):               # で in a bubble of its own (page 72)
                    out[i] = "So..."
                    del ask[i]
        pieces = mt_moans.pieces_of(["" if plain and out[i] and not mt_moans.is_moan(q) else q
                                     for i, q in enumerate(queries)])
        if plain:
            for i, text in list(ask.items()):
                if i in pieces:
                    continue
                clean = mt_say.stammer(text)
                if clean != text:
                    stammered.add(i)
                ask[i] = mt_say.plain(clean)
        if pieces:
            self.log.info("one sentence in pieces: %s" % " ".join(queries[i] for i in pieces))
            for i in pieces[1:]:
                del ask[i]
            whole = re.sub(r"[っッ\s、]", "", "".join(queries[i] for i in pieces))
            ask[pieces[0]] = re.sub(r"ち[○〇◯]?こ", "ちんこ", whole) + "！"      # its ring is not read
        order = sorted(ask)
        for i, k in zip(order, order[1:]):
            # another ink = another speaker: do not finish the sentence there
            import numpy as np
            far = float(np.abs(np.subtract(regions[i].fg_colors, regions[k].fg_colors)).max())
            if far > 120 and mt_moans.is_unfinished(ask[i]):
                ask[i] = ask[i].strip() + "……"
        if order:
            answers = list(self.translator.translate([ask[i] for i in order], self.target_lang) or [])
            for i, answer in zip(order, answers):
                out[i] = "" if answer is None else str(answer)
                if plain and out[i]:
                    names = list((getattr(self.translator, "_mt_names", None) or {}).values())
                    was = out[i]
                    out[i] = mt_say.english(ask[i], out[i], lambda line: str((self.translator.translate(
                        [line], self.target_lang) or [""])[0] or ""), names, queries[i])
                    if out[i] != was:
                        self.log.info(f"Japanese in Latin letters: {ask[i]}: {was} => {out[i] or '(stays as drawn)'}")
                    if i in stammered and out[i]:
                        out[i] = mt_say.stutter(out[i])
        if plain:                                # しゅ / 就職！？: the start of the next bubble's word
            for i in range(n - 1):
                said = queries[i].strip(" ．.…っッー―─")
                if (i in ask and 1 <= len(said) <= 2 and out[i + 1][:1].isalpha()
                        and mt_say.stammer(said + "．．．" + queries[i + 1]) == queries[i + 1]):
                    out[i] = mt_say.stutter(out[i + 1]).split("-")[0] + "-"
        if pieces:
            self.log.info("in one: %s => %s" % (ask[pieces[0]], out[pieces[0]]))
            parts = mt_moans.spread(out[pieces[0]], len(pieces))
            if parts is None:
                parts = list(self.translator.translate([queries[i] for i in pieces], self.target_lang) or [])
            for i, part in zip(pieces, parts):
                out[i] = part or ""
        return out

    def _translate(self, regions: list[Any]) -> list[Any]:
        import mt_speed

        queries = [region.text for region in regions]
        if self._has_pre_dict:
            queries = _apply_dictionary(queries, self._pre_rules, "pre", self.log)
            for region, query in zip(regions, queries):
                if region.text != query:
                    region.text = query

        translations = self._answers(regions, queries)
        # Missing answers are empty translations, never permission to erase
        # the corresponding source speech.
        answers = list(translations) if translations is not None else []
        render = self.config["render"]
        processed: list[str] = []

        for index, source in enumerate(queries):
            answer = answers[index] if index < len(answers) else ""
            text = "" if answer is None else str(answer)
            if render["uppercase"]:
                text = text.upper()
            elif render["lowercase"]:
                text = text.lower()
            processed.append(_fix_punctuation(source, text, self.target_lang))

        if self._has_post_dict:
            processed = _apply_dictionary(
                processed, self._post_rules, "post", self.log
            )

        kept: list[Any] = []
        empty = 0

        for region, source, translated in zip(regions, queries, processed):
            region.translation = translated
            region.target_lang = self.target_lang
            region.vertical = (
                region.vertical if self.target_lang in VERTICAL_LANGUAGES else False
            )
            self.log.info(f"{source} => {translated}")

            reason = None
            if not translated.strip():
                empty += 1
                reason = "Translation contain blank areas"
            elif translated.isnumeric():
                reason = "Numeric translation"
            elif self._filter_text and self._filter_text.search(translated):
                reason = f"Matched filter text: {self._filter_text.pattern}"
            elif self._filter_text and self._filter_text.search(source):
                reason = f"Matched filter text: {self._filter_text.pattern}"
            elif mt_speed.keep_original(source, translated):
                reason = "Translation identical to original"

            if reason is not None:
                self.log.info(f"Filtered out: {translated}")
                self.log.info(f"Reason: {reason}")
            else:
                kept.append(region)

        if empty:
            noun = "region" if empty == 1 else "regions"
            self.log.warning(
                f"{empty} {noun} with empty translation after all retries; "
                "leaving the original text as drawn."
            )

        return kept

    def _save_debug_image(self, image: Any, stem: str) -> None:
        if not self.verbose:
            return

        import mt_vulkan

        root = os.environ.get("MT_RESULT_DIR")
        result_root = _path(root) if root else APP_PARENT / "result"
        timestamp = max(time.time_ns() // 1_000_000, self._last_debug_ms + 1)
        self._last_debug_ms = timestamp
        path = result_root / f"{timestamp}-{stem}" / "inpainted.png"

        try:
            from PIL import Image

            _atomic_write(
                path,
                lambda temporary: Image.fromarray(image).save(
                    temporary, format="PNG"
                ),
            )
        except mt_vulkan.GpuUnavailable:
            raise
        except Exception as error:
            self.log.warning(f"Failed to save debug image: {path}")
            self.log.debug(f"Error saving {path.name} debug image: {error}")

    # -- the steps of a page (rounds.py goes through the book with each) --

    def _ahead(self) -> None:
        """The built-in translator is loaded while the first page is still being read: 5 to 7 seconds
        less to wait. Only with room for it beside what reads (it takes 5.7 GB, reading 2)."""
        if not self.builtin or self.book_first or self.__dict__.get("_went_ahead"):
            return                                   # book_first: it gets the memory once the reading is done
        self._went_ahead = True
        import mt_hardware

        try:
            card = mt_hardware.gpu()
            if not card or card["free_mb"] is None or card["free_mb"] < 10000:
                return
            start = self.translator._model.start_ahead
        except Exception:                            # its turn comes, and then it is said what is wrong
            mt_trouble.note()
            return
        threading.Thread(target=start, daemon=True).start()

    NAMES = {"finder": "the finder", "reader": "the reader", "painter": "the painter", "translator": "the translator"}

    def preload(self) -> None:
        """What is to stay loaded is loaded at the start, one after the other, and the window shows it (mt_perf.plan)"""
        if self.__dict__.get("_loaded_ahead"):
            return
        self._loaded_ahead = True
        parts = self.plan["start"]
        load = {"finder": lambda: self.detector.judge.start(), "reader": lambda: (self.reader, self.panel_finder),
                "painter": lambda: self.inpainter.warm(), "translator": lambda: self.translator._model.server.start()}
        for n, part in enumerate(parts, 1):
            self.log.info(f"Loading now: {self.NAMES[part]} ({n} of {len(parts)})")
            try:
                load[part]()
            except Exception:                        # its turn comes, and then it is said what is wrong
                mt_trouble.note()

    def find_text(self, rgb: Any, page: Any) -> None:
        """Step 1: where text stands."""
        from . import bubbletext, ours

        self._ahead()

        ahead = getattr(self.__dict__.get("detector"), "prepared", None)
        if ahead is None or ahead(rgb) is None:      # else it was met when it was worked out ahead (finder.py)
            ours.meet(rgb)
        if hasattr(self.detector, "next"):
            self.detector.next, self.next_picture = self.next_picture, None
        with self._stage("detection", "Running text detection"):
            cfg = self.config["detector"]
            lines, page.raw_mask = self.detector.detect(
                rgb.copy(),
                size=cfg["detection_size"],
                text_threshold=cfg["text_threshold"],
                box_threshold=cfg["box_threshold"],
                unclip_ratio=cfg["unclip_ratio"],
                loose=bubbletext.LOOSE,
                faint=bubbletext.FAINT if os.environ.get("MT_TS_DUMP", "").strip() else (),
            )
            page.lines, added = bubbletext.add_lines(
                lines or [], getattr(self.detector, "loose_lines", None) or [])
            page.added = [i for i, line in enumerate(page.lines) if id(line) in added]
            page.faint = getattr(self.detector, "faint_lines", None)      # before it is let go
            page.over = list(getattr(self.detector, "over", None) or ())
            from . import alone
            page.cut = alone.pack(getattr(self.detector, "cut", None))
            if hasattr(self.detector, "over"):       # our finder has looked for the bubbles already: not again when it is read
                import mt_bubbles
                page.bubbles = mt_bubbles.detect(rgb)
        self._let_go("detector")
        page.step = "found"

    def read_text(self, rgb: Any, page: Any) -> None:
        """Step 2: what it says, and which of it is a sound in the artwork."""
        import mt_bubbles

        from . import bubbletext, sounds, tails

        mt_bubbles.recall(rgb, page.bubbles)
        if page.lines or bubbletext.whole_bubbles():
            with self._stage("ocr", "Running ocr"):
                import copy

                from . import alone
                as_found = copy.deepcopy(page.lines)
                units = self.reader.read(rgb, page.lines) or []
                alone.again(units, as_found, getattr(page, "cut", None), self.reader, self.log.info)
                for b in getattr(self.reader, "unread", ()):
                    self.log.info("left as drawn (nothing the reader can read) at %d,%d" % b[:2])
                from . import stamps, written
                units = written.take_out(rgb, units, page, self.reader, self.log.info)     # before anything is joined
                page.prints = stamps.prints(units) + list(page.written)       # what the next step would drop
                page.units = bubbletext.complete(
                    rgb, units, {id(page.lines[i]) for i in page.added}, page.raw_mask, self.reader,
                    self.log.info, whole=page.whole, drawn=page.drawn,
                    names=getattr(self.__dict__.get("translator"), "__dict__", {}).get("_mt_names", ()),
                    aside=page.sounds, over=getattr(page, "over", ())) or []
                if page.faint and page.units:
                    sounds.find(rgb, page.faint, page.units, self.reader, page.drawn,
                                self.log.info)
                if os.environ.get("MT_CLOSER", "1") != "0":
                    tails.closer(rgb, page.units, self.reader, self.log.info)
                page.units = written.take_out(rgb, page.units, page, None, self.log.info)
                page.bubbles = mt_bubbles.heard(mt_bubbles.detect(rgb), [tuple(int(v) for v in u.xyxy) for u in page.units]
                                                + [tuple(int(v) for v in line.xyxy) for line in page.lines])
                page.bubbles = mt_bubbles.with_signs(page.bubbles, [
                    u._mt_sign for u in page.units if getattr(u, "_mt_sign", None)
                    and u._mt_sign[0].size < 0.6 * rgb.shape[0] * rgb.shape[1]])      # a page with nothing but its title is no sign (d 186)
                mt_bubbles.recall(rgb, page.bubbles)
        page.lines, page.added, page.faint = [], [], None
        page.step = "read"

    def join_lines(self, rgb: Any, page: Any, memory: Any = None) -> None:
        """Step 3: which lines are one speech. Only now, with the reading settled."""
        import mt_bubbles
        import mt_colours

        from . import bubbletext, notices, ruby, tails, written

        page.regions = []
        if page.units:
            with self._stage("textline_merge"):
                mt_bubbles.recall(rgb, page.bubbles)
                from . import merge
                page.units = merge.once(page.units, self.log.info)
                units, raw_mask = page.units, page.raw_mask
                regions = self._merge(rgb, units, page.whole)
                bubbletext.restore(regions, page.whole)
                regions = ruby.drop(rgb, regions, self.log.info)
                # after merging: a longer box would be merged with its neighbour
                found = mt_bubbles.detect(rgb)
                regions = bubbletext.without_logos(rgb, regions, found, self.log.info)
                regions = notices.leave(regions, units, self._panels, found, rgb.shape, self.log.info)
                for r in regions:                    # the eraser is careful there (mask.py)
                    r._mt_person = bubbletext.behind(tuple(int(v) for v in r.xyxy), getattr(page, "over", ()), "person")
                tails.arrows(rgb.shape, regions, raw_mask, self.log.info)
                regions = tails.second_look(rgb, regions, found, self.reader, self.log.info)
                self._let_go("detector")
                tails.unsure(rgb, regions, self.reader, self.log.info, memory)
                tails.complete(rgb, regions, found, self.reader, raw_mask, self.log.info)
                tails.stutter(rgb, regions, raw_mask, found, self.reader, self.log.info)
                tails.dashes(rgb, regions, raw_mask, self.log.info, found, self.reader)
                mt_colours.recolour(regions, units)
                page.regions = written.clean(regions, self.log.info)
        self._let_go("reader", "panel_finder")
        page.step = "joined"

    def guarded(self, work: Callable[[], None]) -> bool:
        """Do one step of the reading; False when it failed (gpu_broken says why)."""
        import mt_vulkan

        try:
            self._announce_models()
            work()
            return True
        except (mt_vulkan.GpuUnavailable, TranslatorSetupError):
            raise
        except Exception as error:
            if type(error).__module__.startswith("onnxruntime"):
                self.gpu_broken = True
            _log_stage_error(self.log, self._stage_name, error, self._translate_error)
            return False

    def forget(self) -> None:
        """A new book: nothing of the one before may get into it."""
        import mt_words

        mt_words.forget()
        translator = self.__dict__.get("translator")
        if translator is not None:
            for name in ("_mt_names", "_mt_pairs", "_mt_common"):
                translator.__dict__.pop(name, None)
            if getattr(translator, "exchange", None) is not None:
                translator.exchange.forget()

    def meet(self, memory: Any) -> None:
        """The names of the whole book, before its first page is translated."""
        import mt_context

        from .exchange import ADULT

        exchange = getattr(self.translator, "exchange", None)
        if exchange is None or self.target_lang != "ENG" or not memory.said:
            return
        # one line that looks like it can be a slip of the reader; a book of that kind has many
        exchange.adult = sum(bool(ADULT.search(t)) for t in memory.said.values()) >= 3
        lines = memory.lines()
        self.translator._mt_common = mt_context.common_words(memory.said.values())
        with self._stage("names", "Getting to know the names of the book"):
            for k in range(0, len(lines), 40):
                exchange.named(self.translator, lines[k:k + 40])
            # titles and special words the book says more than once, asked together so that
            # 龍脈, 龍脈柱 and 副団長 fit each other
            exchange.learn_terms([t for t, n in memory.terms.most_common() if n >= 2])
        names = getattr(self.translator, "_mt_names", None) or {}
        if names:
            self.log.info("Names of the book: " + ", ".join("%s = %s" % x for x in list(names.items())[:40]))
        words = {t: w for t, w in exchange.book.items() if w}
        if words:
            self.log.info("Words of the book: " + ", ".join("%s = %s" % x for x in list(words.items())[:40]))

    def _only_stamps(self, rgb: Any, stamp: Any) -> PageResult:
        """A page without any text to translate: only the site's name goes."""
        if stamp is None:
            return PageResult(rgb, unchanged=True)
        with self._stage("inpainting"):
            clean = self.inpainter.fill(rgb.copy(), stamp, size=self.config["inpainter"]["inpainting_size"], log=self.log.info)
        self._let_go("inpainter")
        return PageResult(clean, [])

    @staticmethod
    def _unstamped(rgb: Any, inpainted: Any, stamp: Any) -> Any:
        """The page as it came, for the lettering to compare with; the stamp must not come back."""
        page = rgb.copy()
        if stamp is not None:
            page[stamp > 0] = inpainted[stamp > 0]
        return page

    def translate_page(self, rgb: Any, page: Any = None) -> PageResult:
        """Translate one RGB array, returning the untouched input on failure.
        self.gpu_broken is set when a model failed on the graphics card.
        page: what rounds.py has read of it already; without it all steps are done here."""
        import mt_vulkan

        from . import sounds

        self._stage_name = "detection"
        stem = self.page_stem
        mt_trouble.PAGE = str(stem)
        self._announce_models()       # before the first stage marker: the GUI
                                      # times each stage from its marker
        try:
            image = rgb.copy()
            if page is None:
                from .memory import Page

                page = Page()
                self.find_text(image, page)
                self.read_text(image, page)
                self.join_lines(image, page)
            else:
                import mt_bubbles

                mt_bubbles.recall(image, page.bubbles)
            regions, whole, drawn, raw_mask = page.regions, page.whole, page.drawn, page.raw_mask
            from . import stamps, written

            # the names of web sites printed on the page (stamps.py), and what the user wrote down (written.py)
            stamp = stamps.mask(rgb, [m for m in getattr(page, "marks", ()) if os.environ.get("MT_TS_NOWM") == "1" or written.hit(m.text)])
            stamp = written.mask(rgb, page, stamp)

            if not regions:
                return self._only_stamps(rgb, stamp)

            if not getattr(page, "english", False):       # else the whole book is translated already (rounds.english)
                with self._stage("translating", "Running text translation"):
                    regions = self._translate(regions)
                self._rest_translator()

            if not regions:
                return self._only_stamps(rgb, stamp)

            import mt_slant

            # what stands aslant is erased and lettered in its own way
            aslant = [r for r in regions if getattr(r, "_mt_slant", 0)]
            straight = [r for r in regions if not getattr(r, "_mt_slant", 0)]
            paint_config = self.config["inpainter"]
            erase = str(paint_config["inpainter"]).strip().lower() != "none"

            if erase:
                with self._stage("mask-generation", "Running mask refinement"):
                    from . import mask

                    final_mask = mask.erase(
                        straight,
                        image,
                        raw_mask,
                        self.config["mask_dilation_offset"],
                        whole=whole,
                    )
                    # sounds stay as drawn; the page without them is kept for
                    # the Manual window (one pass of the inpainter does both)
                    if not os.environ.get("MT_TS_DUMP", "").strip():
                        drawn = []
                    sound_mask = (sounds.ink_mask(drawn, image, raw_mask, self.config["mask_dilation_offset"])
                                  if drawn else None)
                    frame = mask.frame_lines(image, straight)
                    for taken in (final_mask, sound_mask):
                        if taken is not None:
                            taken[frame] = 0
                    for r in aslant:
                        row = mt_slant.look(image, tuple(int(v) for v in r.xyxy), r._mt_slant)
                        if row is not None:
                            final_mask = final_mask | row.hole(final_mask.shape)
                    if stamp is not None:
                        final_mask = final_mask | stamp

                with self._stage("inpainting"):
                    inpainted = self.inpainter.fill(
                        image,
                        final_mask if sound_mask is None else final_mask | sound_mask,
                        size=paint_config["inpainting_size"],
                        log=self.log.info,
                    )
                    if sound_mask is not None:
                        sounds.attach_patches(drawn, inpainted, sound_mask)
                        back = (sound_mask > 0) & (final_mask == 0)
                        inpainted[back] = image[back]
                    mask.clean_residue(inpainted, final_mask, straight)
                    mask.even_ground(inpainted, final_mask, image, straight)
                    mask.plain_paper(inpainted, final_mask, straight, image)
            else:
                # Letter over the original art without erasing any pixels
                # first. The renderer may modify its input in place.
                inpainted = rgb.copy()
                drawn = []

            self._let_go("inpainter")
            kept = inpainted.copy() if self.verbose else None
            if kept is not None and self.in_background:
                self.in_background(lambda: self._save_debug_image(kept, stem))
            elif kept is not None:
                self._save_debug_image(kept, stem)

            with self._stage("rendering", "Running rendering"):
                import mt_bubbles
                import mt_typeset

                mt_typeset.PAGE_NAME = self.page_stem
                page_as_was = self._unstamped(rgb, inpainted, stamp)
                # without its stamp it is another picture: the bubbles were looked for again, and found
                # differently (English beside its balloon, 2026-12-26). They are still the same ones
                mt_bubbles.recall(page_as_was, page.bubbles)
                ready = None
                if aslant:
                    inpainted, ready = mt_slant.letter(inpainted, page_as_was, aslant, self.font_path,
                                                os.environ.get("MT_TS_UPPER", "1") not in ("0", "false"), self.log.info)
                rendered = mt_typeset.render_from_engine(
                    inpainted,
                    straight,
                    self.font_path,
                    original_img=page_as_was,
                    sounds=drawn,
                    ready=ready,
                )
                if rendered is None:
                    raise ValueError("Renderer returned no image")
                if rendered.shape != rgb.shape:
                    raise ValueError(
                        f"Renderer returned shape {rendered.shape}, "
                        f"expected {rgb.shape}"
                    )

            return PageResult(rendered, regions)

        except (mt_vulkan.GpuUnavailable, TranslatorSetupError):
            raise
        except Exception as error:
            if type(error).__module__.startswith("onnxruntime"):
                self.gpu_broken = True
            stage = self._stage_name
            _log_stage_error(self.log, stage, error, self._translate_error)
            return PageResult(rgb, unchanged=True, failed_stage=stage)


def _natural_key(path: Path) -> tuple[Any, ...]:
    """Compare digit runs numerically and other path components without case."""
    text = path.as_posix()
    parts = re.split(r"(\d+)", text.casefold())
    key = tuple(
        (1, int(part)) if part.isdecimal() else (0, part)
        for part in parts
    )
    return key, text


def _output_suffix(value: str) -> str:
    suffix = "." + value.strip().lower().lstrip(".")
    if suffix not in IMAGE_FORMATS:
        raise argparse.ArgumentTypeError(f"Format {value} is not supported.")
    return suffix


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_FORMATS


def _with_format(path: Path, suffix: str | None) -> Path:
    if suffix:
        return path.with_suffix(suffix)
    if not _is_image(path):
        return path.with_suffix(".png")
    return path


def _folder_jobs(
    source: Path,
    destination: Path,
    suffix: str | None,
) -> Iterator[_Job]:
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(f"Destination is not a directory: {destination}")

    source_real = source.resolve()
    destination_real = destination.resolve()
    if source_real == destination_real:
        raise ValueError(f"Input and output folders must differ: {source}")

    # Collect before writing. This also prevents the walk from discovering
    # output files created while this run is in progress.
    relative_files: list[Path] = []
    relative_dirs: list[Path] = []

    def walk_error(error: OSError) -> None:
        raise error

    for root, directories, filenames in os.walk(source, onerror=walk_error):
        current = Path(root)
        directories[:] = [
            name
            for name in directories
            if (current / name).resolve() != destination_real
        ]
        relative_dirs.append(current.relative_to(source))

        for name in filenames:
            path = current / name
            if _is_image(path):
                relative_files.append(path.relative_to(source))

    for relative in relative_dirs:
        (destination / relative).mkdir(parents=True, exist_ok=True)

    for relative in sorted(relative_files, key=_natural_key):
        yield _Job(
            source / relative,
            _with_format(destination / relative, suffix),
        )


def _jobs(
    inputs: Sequence[Path],
    destination: Path | None,
    suffix: str | None,
) -> Iterator[_Job]:
    for source in inputs:
        if source.is_dir():
            output = destination or source.with_name(source.name + "-translated")
            yield from _folder_jobs(source, output, suffix)
            continue

        if not source.is_file():
            raise ValueError(f"Input is not a file or folder: {source}")
        if not _is_image(source):
            raise ValueError(f"Unsupported input image: {source}")

        if destination is None:
            output = source.with_name(f"{source.stem}-translated{source.suffix}")
        elif _is_image(destination) and not destination.is_dir():
            output = destination
        else:
            output = destination / source.name

        yield _Job(source, _with_format(output, suffix))


def _works(jobs: Sequence[_Job], inputs: Sequence[Path], destination: Path | None = None) -> list[list[_Job]]:
    """The jobs of a run, sorted by book (mt_works). Two books with a page 1.png in one output
    folder: each gets its own folder there, or the second would be lost."""
    import mt_works

    by_file = {str(job.source): job for job in jobs}
    books = mt_works.sort_into_books(list(by_file), [str(p) for p in inputs if p.is_dir()])
    works = [(book.title, [by_file[p] for p in book.pages]) for book in books]
    if destination is not None and len({job.destination for job in jobs}) < len(by_file):
        moved = []
        for title, pages in works:
            moved.append((title, [_Job(job.source, destination / title / job.destination.relative_to(destination))
                                  for job in pages]))
            for job in moved[-1][1]:
                job.destination.parent.mkdir(parents=True, exist_ok=True)
        works = moved
    return [pages for _title, pages in works]


def _load_image(path: Path) -> _LoadedImage:
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as original:
        image_format = (original.format or "").upper()
        metadata = {
            key: original.info[key]
            for key in ("icc_profile", "dpi")
            if original.info.get(key) is not None
        }
        image = ImageOps.exif_transpose(original)
        image.load()

        # Transparency can also be stored as a palette index or colour key.
        has_alpha = (
            "A" in image.getbands()
            or "a" in image.getbands()
            or "transparency" in image.info
        )
        if has_alpha:
            rgba = image.convert("RGBA")
            alpha = rgba.getchannel("A").copy()
            rgb = np.array(rgba.convert("RGB"), dtype=np.uint8, copy=True)
        else:
            alpha = None
            rgb = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)

    return _LoadedImage(rgb, alpha, image_format, metadata)


def _atomic_write(destination: Path, write: Callable[[Path], None]) -> None:
    """Expose a complete image to watchers only after the write succeeds."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=".mtengine-",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(fd)
    temporary = Path(name)
    try:
        write(temporary)
        os.replace(temporary, destination)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _save_page(
    job: _Job,
    loaded: _LoadedImage,
    result: PageResult,
    quality: int,
) -> None:
    from PIL import Image

    output_format = IMAGE_FORMATS.get(job.destination.suffix.lower(), "PNG")

    if result.unchanged and loaded.image_format == output_format:
        if job.source.resolve() == job.destination.resolve():
            return
        _atomic_write(
            job.destination,
            lambda temporary: shutil.copyfile(job.source, temporary),
        )
        return

    image = Image.fromarray(result.image)
    if image.mode != "RGB":
        image = image.convert("RGB")

    if loaded.alpha is not None and output_format != "JPEG":
        image.putalpha(loaded.alpha)

    options = dict(loaded.metadata)
    if output_format == "JPEG":
        options.update(quality=quality, subsampling=0)
    elif output_format == "WEBP":
        options.update(
            lossless=os.environ.get("MT_LOSSLESS_WEBP") == "1",
            quality=100,
        )

    _atomic_write(
        job.destination,
        lambda temporary: image.save(temporary, format=output_format, **options),
    )


def _save_unreadable_original(job: _Job) -> None:
    """A failed decoder can still leave the source available for byte copying."""
    source_format = IMAGE_FORMATS.get(job.source.suffix.lower())
    output_format = IMAGE_FORMATS.get(job.destination.suffix.lower())
    if source_format != output_format:
        raise ValueError("Cannot convert an unreadable source image")
    if job.source.resolve() != job.destination.resolve():
        _atomic_write(
            job.destination,
            lambda temporary: shutil.copyfile(job.source, temporary),
        )


def _elapsed(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} hours"
    if seconds >= 60:
        return f"{seconds / 60:.1f} minutes"
    return f"{seconds:.1f} seconds"


def _retry_message(attempt: int, attempts: int) -> str:
    message = f"Retrying translation! Attempt {attempt}"
    if attempts != -1:
        message += f" of {attempts}"
    return message


def _can_retry(attempt: int, attempts: int) -> bool:
    return attempts == -1 or attempt < attempts


def _save_finished(
    job: _Job,
    loaded: _LoadedImage,
    result: PageResult,
    engine: Engine,
    args: argparse.Namespace,
    saver: _Saver,
) -> bool:
    """Runs in the saver's thread: a finished page to disk, never half of it."""
    started = time.perf_counter()
    try:
        _save_page(job, loaded, result, args.save_quality)
        engine.pages_done += 1          # skipped pages do not count
        engine.timings["saving"].append(time.perf_counter() - started)
        return True
    except Exception as error:
        _log_stage_error(engine.log, "saving", error)
    saver.failed += 1
    engine.log.error(f"Page failed: {job.source.name} (saving)")
    return False


def _run_job(
    job: _Job, engine: Engine, args: argparse.Namespace, saver: _Saver, book: Any = None
) -> bool:
    """Run a page, retrying failures before committing an original fallback.
    A finished page is handed to the saver, and the next page can start."""
    import mt_vulkan

    log = engine.log
    if job.destination.exists() and not args.overwrite:
        log.info(
            f'Skipping as already translated: "{job.destination}". '
            "Use --overwrite to overwrite existing translations."
        )
        return True

    log.info(f'Translating: "{job.source}"')
    engine.page_stem = job.source.stem
    attempt = 0

    while True:
        loaded: _LoadedImage | None = None
        result: PageResult | None = None
        failed_stage: str | None = None

        try:
            with engine._stage("loading"):
                loaded = _load_image(job.source)
        except mt_vulkan.GpuUnavailable:
            raise
        except Exception as error:
            failed_stage = "loading"
            log.warning(f"Failed to open image: {job.source}")
            _log_stage_error(log, failed_stage, error)

        if loaded is not None:
            result = engine.translate_page(loaded.rgb, book.page(job) if book else None)
            failed_stage = result.failed_stage

        if failed_stage is None and result is not None and loaded is not None:
            if args.skip_no_text and not result.regions:
                log.debug("Not saving due to --skip-no-text")
                if book:
                    book.finished(job)
                return True

            log.info(f'Saving "{job.destination}"')
            page, finished = loaded, result

            def save() -> None:
                if _save_finished(job, page, finished, engine, args, saver) and book:
                    book.finished(job)

            saver.add(save)
            return True

        saver.wait()                 # pages_done must count what is on disk
        if engine.gpu_broken and engine.pages_done:
            raise _GpuReset          # this page gets a fresh start
        if _can_retry(attempt, args.attempts):
            attempt += 1
            log.info(_retry_message(attempt, args.attempts))
            continue

        if not args.ignore_errors and not engine.gpu_broken:
            # The run ends here. An untranslated copy would count as done, and
            # the next try would skip this page for good (translate.bat).
            log.error(f"Page failed: {job.source.name} ({failed_stage})")
            return False

        # Never save a partly processed image after an exhausted failure.
        # Even --skip-no-text must not suppress a failed page's fallback.
        try:
            log.info(f'Saving "{job.destination}"')
            with engine._stage("saving"):
                if loaded is None:
                    _save_unreadable_original(job)
                else:
                    _save_page(
                        job,
                        loaded,
                        PageResult(loaded.rgb, unchanged=True),
                        args.save_quality,
                    )
        except mt_vulkan.GpuUnavailable:
            raise
        except Exception as error:
            _log_stage_error(log, "saving", error)

        log.error(f"Page failed: {job.source.name} ({failed_stage})")
        if engine.gpu_broken:        # failed even in a fresh process: skip it
            raise _GpuReset
        return False


def _read_book(engine: Engine, jobs: Sequence[_Job], args: argparse.Namespace) -> Any:
    """All reading before the first translation. MT_BOOK=0: each page by itself, as before."""
    if os.environ.get("MT_BOOK", "1") == "0":
        return None
    from . import rounds

    def load(job: _Job) -> Any:
        try:
            return _load_image(job.source).rgb
        except Exception:
            mt_trouble.note()
            return None                      # _run_job tells what is wrong with it

    todo = [job for job in jobs if args.overwrite or not job.destination.exists()]
    if todo:
        engine.preload()
    book = rounds.Book(engine, load).read(todo, [job for job in jobs if job not in todo])
    if todo:
        engine.log.info("The book is read. Now it is translated and lettered.")
        try:
            engine.meet(book.memory)
        except (_Stopped, TranslatorSetupError):
            raise
        except Exception as error:
            engine.log.debug(f"Names are met page by page: {error}")
        if engine.book_first:
            book.translate(todo)
    return book


def _attempts(value: str) -> int:
    number = int(value)
    if number < -1:
        raise argparse.ArgumentTypeError("Attempts must be -1 or nonnegative")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mtengine",
        description="Translate manga images locally.",
        allow_abbrev=False,
    )
    parser.add_argument("mode", choices=("local",))
    parser.add_argument(
        "-i",
        "--input",
        type=_existing_path,
        nargs="+",
        action="extend",
        required=True,
        metavar="PATH",
        help="One or more image files or folders.",
    )
    parser.add_argument("-o", "--dest", type=_path, metavar="PATH")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--config-file", type=_existing_path, metavar="JSON")
    parser.add_argument("--ignore-errors", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--font-path", type=_existing_path)
    parser.add_argument("--pre-dict", type=_existing_path)
    parser.add_argument("--post-dict", type=_existing_path)
    parser.add_argument("--context-size", type=int, default=0)
    parser.add_argument("--attempts", type=_attempts, default=0)
    parser.add_argument("-f", "--format", type=_output_suffix, metavar="FORMAT")
    parser.add_argument("--save-quality", type=int, default=100)
    parser.add_argument("--skip-no-text", action="store_true")
    parser.add_argument("--use-gpu", action="store_true", help=argparse.SUPPRESS)
    return parser


def _normalise_argv(argv: Sequence[str]) -> list[str]:
    """Move the mode first so a preceding -i with nargs='+' cannot eat it."""
    tokens = list(argv)
    takes_value = {
        "-o",
        "--dest",
        "--config-file",
        "--font-path",
        "--pre-dict",
        "--post-dict",
        "--context-size",
        "--attempts",
        "-f",
        "--format",
        "--save-quality",
    }
    skip_value = False
    for index, token in enumerate(tokens):
        if skip_value:
            skip_value = False
            continue
        if token in takes_value:
            skip_value = True
            continue
        if token == "local":
            return ["local", *tokens[:index], *tokens[index + 1 :]]
    return tokens


def _print_summary(engine: Engine, count: int, started: float) -> None:
    elapsed = time.perf_counter() - started
    plural = "" if count == 1 else "s"
    engine.log.info(f"Done. Translated {count} image{plural} in {_elapsed(elapsed)}")
    for stage, samples in engine.timings.items():
        if samples:
            engine.log.info(
                f"Median {stage}: {statistics.median(samples):.3f} seconds"
            )


def _show_module_logs(verbose: bool) -> None:
    """Print what the other modules log (translate, merge) in the same style."""
    import logging

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
    for name in ("translate", "mtengine"):
        logger = logging.getLogger(name)
        logger.handlers = [handler]
        logger.setLevel(logging.DEBUG if verbose else logging.INFO)
        logger.propagate = False


def main(argv: Sequence[str] | None = None) -> int:
    """Run local translation and return the process exit status."""
    try:
        return _main(argv)
    finally:
        print("[local] " + mt_trouble.summary(), flush=True)        # nothing fails without a word (mt_trouble.py)


def _main(argv: Sequence[str] | None = None) -> int:
    _configure_stdout()
    parser = _parser()
    arguments = sys.argv[1:] if argv is None else argv

    try:
        args = parser.parse_args(_normalise_argv(arguments))
    except SystemExit as error:
        return int(error.code or 0)

    log = _Logger(args.verbose)
    _show_module_logs(args.verbose)
    log.info("Running in local mode")
    started = time.perf_counter()

    try:
        import mt_vulkan
    except Exception as error:
        log.error(f"{type(error).__name__}: {error}")
        return 1

    engine = None
    try:
        log.info(mt_vulkan.status())

        try:
            config = _read_json(args.config_file) if args.config_file else {}
            engine = Engine(
                config,
                font_path=args.font_path,
                pre_dict=args.pre_dict,
                post_dict=args.post_dict,
                verbose=args.verbose,
                config_dir=args.config_file.parent if args.config_file else None,
            )
        except mt_vulkan.GpuUnavailable:
            raise
        except Exception as error:
            log.error(f"{type(error).__name__}: {error}")
            log.debug(f"Exception details: {traceback.format_exc().rstrip()}")
            return 2

        count = 0
        exit_code = 0

        saver = _Saver(waiting=1 if engine.low_memory else 2)
        engine.in_background = saver.add
        try:
            jobs = list(_jobs(args.input, args.dest, args.format))
            works = _works(jobs, args.input, args.dest)
            for n, pages in enumerate(works, 1):
                if len(works) > 1:
                    log.info(f'Book {n} of {len(works)}: "{pages[0].source.parent}" ({len(pages)} pages)')
                if n > 1:
                    saver.wait()     # the last pages of the one before still need its names
                    engine.forget()
                book = _read_book(engine, pages, args)
                for job in pages:
                    _check_stop()
                    success = _run_job(job, engine, args, saver, book)
                    if success:
                        count += 1
                    if not args.ignore_errors and (saver.failed or not success):
                        exit_code = 1
                        break
                if exit_code:
                    break
        finally:
            saver.close()            # whatever happened: finished pages are kept
            engine.close()
        count -= saver.failed
        if saver.failed and not args.ignore_errors:
            exit_code = 1

        _print_summary(engine, count, started)
        return exit_code

    except _Stopped:
        log.info("Stopped. Every finished page was saved.")
        return 0
    except _GpuReset:
        log.warning(
            "The graphics card reported an error (usually: its memory was "
            "full). The engine must be started again to go on."
        )
        return GPU_RESET
    except mt_vulkan.GpuUnavailable as error:
        log.error(str(error))
        # It worked a moment ago: a broken connection, not a missing card.
        return GPU_RESET if engine is not None and (engine.pages_done or engine.pages_read) else 3
    except TranslatorSetupError as error:
        log.error(f"Translator setup failed: {error}")
        return 2
    except Exception as error:
        log.error(f"{type(error).__name__}: {error}")
        log.debug(f"Exception details: {traceback.format_exc().rstrip()}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
