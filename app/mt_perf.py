"""
mt_perf.py  -  how much graphics memory the engine may use
==========================================================
One number, chosen in the settings (user, 2026-12-28): 2, 4, 6, 8, 12 or 16 GB. Until somebody chooses, half of what
the graphics card has. The finished pages are the same; more memory saves loading the same thing again and again.

    2 GB     for small cards: one thing after the other, the painter makes room after every page
    4 GB     the painter stays, the judge gets a second helper
    6 GB     larger pieces at once; the painter stays beside the built-in translator
    8 GB up  finder, reader and painter all stay

Measured 2026-12-28, each by itself: finder 3.3 GB (2.3 without the helper), reader 0.9, painter 3.2 with all its sizes
(1.7 with one), built-in translator 3.1 (RAM 0.4 since it gives its borrowed tables back, builtin.give_back). The painter was loaded 560 times for 422 pages, 1.5 s each time.

budget()   called at the start of every run -> (GB, reason). Less than chosen when the card is full just now
check()    measures this PC -> rows of (what, found, needed, ok) and the recommended GB
choose()   remembers the choice for THIS graphics card and RAM only

    python mt_perf.py           the check, readable
    python mt_perf.py --json    the check, for the app
Override for one run: MT_PERF_GB=<number>, or MT_PERF=baseline (2 GB) / full (8 GB).
"""
from __future__ import annotations

import json
import os
import sys
import time

import mt_home

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(mt_home.PRIVATE, "_perf.json")

BASELINE_VRAM, BASELINE_RAM = 2200, 3600      # MB, what baseline needs free
FULL_DISK = 2000                              # MB on the drive with the app
FULL_GPU_MS = 2500                            # one run of the eraser at 512: 2.5 times the work of the former test, a bubble model (155 to 61 ms)
FULL_RAM_SPEED = 4.0                          # GB/s
BASELINE_INPAINT = 1024                       # largest erase size in baseline
BASELINE_OCR_BATCH = 16                       # speeches read at once


def _gb(mb):
    return "%.1f GB" % (mb / 1024.0)


def _gpu_speed():
    """Milliseconds for one run of the eraser (middle of 5)."""
    import numpy as np
    import mt_vulkan
    from mtengine import inpaint
    s = mt_vulkan.session(inpaint.model_path(), "speed test", dims={"batch": 1, "h": 512, "w": 512})
    x = {"image": np.zeros((1, 3, 512, 512), np.float32), "mask": np.zeros((1, 1, 512, 512), np.float32)}
    s.run(None, x)                               # the first run prepares
    times = []
    for _ in range(5):
        t = time.perf_counter()
        s.run(None, x)
        times.append((time.perf_counter() - t) * 1000)
    return sorted(times)[2]


def _ram_speed():
    """GB/s copying 256 MB in memory (best of 3)."""
    import numpy as np
    a = np.ones(256 * 1024 * 1024, np.uint8)
    b = np.empty_like(a)
    best = 0.0
    for _ in range(3):
        t = time.perf_counter()
        np.copyto(b, a)
        best = max(best, 0.25 / max(time.perf_counter() - t, 1e-6))
    return best


def check():
    """-> {'passed', 'rows': [{what, found, needed, ok}], 'pc', 'gb': recommended, 'options'}"""
    import mt_hardware as H
    rows = []

    def row(what, found, needed, ok):
        rows.append({"what": what, "found": found, "needed": needed, "ok": bool(ok)})

    g, r, d = H.gpu(), H.ram(), H.disk(HERE)
    gb = recommended(g["total_mb"]) if g and g["discrete"] else CHOICES[0]
    row("Graphics card", g["name"] if g else "none with Vulkan found",
        "a separate card with Vulkan", g and g["discrete"])
    if g:
        free = g["free_mb"] if g["free_mb"] is not None else g["total_mb"]
        row("Free graphics memory", "%s of %s" % (_gb(free), _gb(g["total_mb"])), _gb(gb * 1024), free >= gb * 1024)
    ram = ram_recommended(r["total_mb"])
    row("Free RAM", "%s of %s" % (_gb(r["free_mb"]), _gb(r["total_mb"])), _gb(ram * 1024), r["free_mb"] >= ram * 1024)
    row("Free disk space", _gb(d["free_mb"]), _gb(FULL_DISK), d["free_mb"] >= FULL_DISK)
    speed = _ram_speed()
    row("RAM speed", "%.0f GB/s" % speed, "%.0f GB/s" % FULL_RAM_SPEED, speed >= FULL_RAM_SPEED)
    if g:
        try:
            ms = _gpu_speed()
            row("Graphics card speed", "%.0f ms per test" % ms,
                "%d ms or less" % FULL_GPU_MS, ms <= FULL_GPU_MS)
        except Exception as e:
            row("Graphics card speed", "test failed: %s" % str(e)[:80], "a working test", False)
    return {"passed": all(x["ok"] for x in rows), "rows": rows, "pc": _pc(g, r), "gb": recommended(g["total_mb"]) if g and g["discrete"] else CHOICES[0], "ram": ram,
            "options": options(g["total_mb"]) if g else [CHOICES[0]]}


def _pc(g, r):
    """What identifies this PC: a copied app folder must be checked again."""
    return {"gpu": g["name"] if g else "", "vram_mb": g["total_mb"] if g else 0,
            "ram_gb": round(r["total_mb"] / 1024)}


def state():
    try:
        with open(STATE, encoding="utf-8") as f:
            s = json.load(f)
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(s):
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1, ensure_ascii=False)
    os.replace(tmp, STATE)


CHOICES = (2, 4, 6, 8, 12, 16)                # GB
FULL = 8                                      # from here on nothing leaves the card
HINTS = {2: "Smallest. For cards with 2 to 4 GB. Slower: parts are loaded again and again.",
         4: "The painter stays loaded for the whole book.",
         6: "Larger pieces at once, and room for the built-in translator beside the painter.",
         8: "Everything stays loaded.",
         12: "Everything stays loaded, the built-in translator too.",
         16: "The same as 12 GB, with more room to spare."}


RAM_CHOICES = (2, 4, 8)                       # GB of ordinary memory (user, 2026-12-28)
RAM_HINTS = {2: "Low-memory mode: one part at a time is loaded, the built-in translator too. Slower, above all with an old hard disk.",
             4: "Finder, reader and painter are loaded at the start and stay. The built-in translator gets the memory to itself while it works.",
             8: "Everything is loaded once at the start and stays."}


def ram_recommended(total_mb):
    return 8 if total_mb >= 22000 else 4 if total_mb >= 7500 else 2


def ram_options(total_mb):
    return [c for c in RAM_CHOICES if c * 1024 <= total_mb * 0.75] or [2]


def chosen_ram():
    """-> (GB, "user", "check" or "")"""
    import mt_hardware as H
    g, r = H.gpu(), H.ram()
    s = state()
    if s.get("ram") in RAM_CHOICES and s.get("pc") == _pc(g, r):
        return s["ram"], s.get("ram_by", "user")
    return ram_recommended(r["total_mb"]), ""


def ram_budget():
    """-> (GB, reason) for the run about to start"""
    forced = os.environ.get("MT_PERF", "").strip().lower()
    if os.environ.get("MT_PERF_RAM", "").strip().isdigit():
        return max(RAM_CHOICES[0], int(os.environ["MT_PERF_RAM"])), "set for this run"
    if forced in ("full", "baseline"):
        return (8 if forced == "full" else 2), "set for this run"
    try:
        import mt_hardware as H
        gb, by = chosen_ram()
        free = H.ram()["free_mb"]
        fits = 8 if free >= 8500 else 4 if free >= 4500 else 2
        if fits < gb:
            return fits, "only %s RAM is free right now" % _gb(free)
        return gb, "chosen in the settings" if by == "user" else "what suits this PC"
    except Exception as e:
        return RAM_CHOICES[0], "the memory could not be read (%s)" % e


def plan(builtin):
    """What stays loaded with what is chosen: the window shows it, the engine does it. ->
    dict(gb, why, ram, ram_why, all: nothing ever leaves, start: the parts loaded at the start,
    book_first: the built-in translator does the whole book in one go, so that nothing changes places on every page)"""
    gb, why = budget()
    ram, ram_why = ram_budget()
    everything = gb >= (12 if builtin else FULL) and ram >= (8 if builtin else 4)
    start = ["finder", "reader", "painter"] + (["translator"] if builtin else []) if everything else ["finder", "reader"] if ram >= 4 else ["finder"]
    return dict(gb=gb, why=why, ram=ram, ram_why=ram_why, all=everything, start=start, book_first=builtin and not everything)


def options(total_mb):
    """The choices that fit into a card of this size"""
    return [c for c in CHOICES if c * 1024 <= total_mb * 1.05] or [CHOICES[0]]


def recommended(total_mb):
    """Half of what the card has (user, 2026-12-28)"""
    return max(c for c in CHOICES if c == CHOICES[0] or c * 1024 <= total_mb * 0.5 * 1.05)


def choose(gb=None, by="user", ram=None):
    """Remember a choice, for this PC; the other one stays"""
    import mt_hardware as H
    pc = _pc(H.gpu(), H.ram())
    s = state() if state().get("pc") == pc else {}
    s = {k: s[k] for k in ("gb", "by", "ram", "ram_by") if k in s}
    if gb is not None:
        s.update(gb=int(gb), by=by)
    if ram is not None:
        s.update(ram=int(ram), ram_by=by)
    _write(dict(s, pc=pc, checked=time.strftime("%Y-%m-%d %H:%M")))


def chosen():
    """-> (GB, "user", "check" or ""): what is set for this PC, else what the card suggests"""
    import mt_hardware as H
    g, r = H.gpu(), H.ram()
    s = state()
    if s.get("gb") in CHOICES and s.get("pc") == _pc(g, r):
        return s["gb"], s.get("by", "user")
    if not g or not g["discrete"]:                # a chip in the processor shares the RAM
        return CHOICES[0], ""
    return recommended(g["total_mb"]), ""


def first_check():
    """At the first start on a PC: look at the card and set what fits. -> a sentence for the user, or "" when it is set already"""
    import mt_hardware as H
    g, r = H.gpu(), H.ram()
    s = state()
    if s.get("gb") in CHOICES and s.get("pc") == _pc(g, r):
        return ""
    gb, ram = chosen()[0], ram_recommended(r["total_mb"])
    choose(gb, "check", ram)
    return ("%s with %s and %s of RAM: InkChange may use up to %d GB of graphics memory and %d GB of RAM. You can change that in the options, under Speed."
            % (g["name"], _gb(g["total_mb"]), _gb(r["total_mb"]), gb, ram)) if g else ""


def budget(extra_vram=0):
    """-> (GB, reason) for the run about to start."""
    forced = os.environ.get("MT_PERF", "").strip().lower()
    if os.environ.get("MT_PERF_GB", "").strip().isdigit():
        return max(CHOICES[0], int(os.environ["MT_PERF_GB"])), "set for this run"
    if forced in ("full", "baseline"):
        return (FULL if forced == "full" else CHOICES[0]), "set for this run"
    try:
        import mt_hardware as H
        g, r = H.gpu(), H.ram()
        gb, by = chosen()
        why = "chosen in the settings" if by == "user" else "half of what the graphics card has"
        if g and g["free_mb"] is not None and g["free_mb"] < gb * 1024:
            fits = max([c for c in CHOICES if c * 1024 <= g["free_mb"]] or [CHOICES[0]])
            if fits < gb:
                gb, why = fits, "only %s of graphics memory is free right now" % _gb(g["free_mb"])
        return gb, why
    except Exception as e:
        return CHOICES[0], "the memory could not be read (%s)" % e


def decide(extra_vram=0):
    """-> ("full" or "baseline", reason): is it enough for everything to stay loaded?"""
    gb, why = budget(extra_vram)
    return ("full" if gb >= FULL else "baseline"), why


def shortage():
    """What even baseline is short of right now, as a sentence, or ''."""
    try:
        import mt_hardware as H
        g, r = H.gpu(), H.ram()
        short = []
        if g and g["discrete"] and g["free_mb"] is not None and g["free_mb"] < BASELINE_VRAM:
            short.append("%s graphics memory (needs %s)" % (_gb(g["free_mb"]), _gb(BASELINE_VRAM)))
        ram = BASELINE_RAM + (BASELINE_VRAM if g and not g["discrete"] else 0)       # a built-in chip works in the RAM
        if r["free_mb"] < ram:
            short.append("%s RAM (needs %s)" % (_gb(r["free_mb"]), _gb(ram)))
        return ("Only %s free. Close other programs if this run fails or is very slow."
                % " and ".join(short)) if short else ""
    except Exception:
        return ""


if __name__ == "__main__":
    res = check()
    if "--json" in sys.argv:
        print("RESULT " + json.dumps(res))
    else:
        for x in res["rows"]:
            print("%-4s %-22s %-32s needs %s" % ("ok" if x["ok"] else "NO", x["what"], x["found"], x["needed"]))
        print("recommended: up to %d GB of graphics memory (it fits: %s)" % (res["gb"], ", ".join(map(str, res["options"]))))
