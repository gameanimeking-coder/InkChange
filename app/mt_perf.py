"""
mt_perf.py  -  how much of this PC the engine may use
=====================================================
baseline   the default, for any PC with a Vulkan graphics card. Each AI model
           is loaded when its step comes and let go right after. Same pages,
           less memory, but slower (14 pages: 172 s against 105 s).
           Measured 2026-12-21: 2.0 GB graphics memory, 3.5 GB RAM.
full       every model stays loaded. Unlocked by passing the check below.
           Measured: up to 5.7 GB graphics memory, 8 GB RAM.

check()    measures this PC -> rows of (what, found, needed, ok)
unlock()   remembers a passed check, for THIS graphics card and RAM only
decide()   called at the start of every run: full only when it was unlocked
           here AND that much memory is free right now (a big model loaded in
           LM Studio counts) - otherwise baseline, with the reason

    python mt_perf.py           the check, readable
    python mt_perf.py --json    the check, for the app
Override for one run: MT_PERF=baseline or full.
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
FULL_VRAM, FULL_RAM = 6500, 9000              # MB, what full needs free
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
    """-> {'passed', 'rows': [{what, found, needed, ok}], 'pc'}"""
    import mt_hardware as H
    rows = []

    def row(what, found, needed, ok):
        rows.append({"what": what, "found": found, "needed": needed, "ok": bool(ok)})

    g, r, d = H.gpu(), H.ram(), H.disk(HERE)
    row("Graphics card", g["name"] if g else "none with Vulkan found",
        "a separate card with Vulkan", g and g["discrete"])
    if g:
        free = g["free_mb"] if g["free_mb"] is not None else g["total_mb"]
        row("Free graphics memory", "%s of %s" % (_gb(free), _gb(g["total_mb"])),
            _gb(FULL_VRAM), free >= FULL_VRAM)
    row("Free RAM", "%s of %s" % (_gb(r["free_mb"]), _gb(r["total_mb"])),
        _gb(FULL_RAM), r["free_mb"] >= FULL_RAM)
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
    return {"passed": all(x["ok"] for x in rows), "rows": rows, "pc": _pc(g, r)}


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


def unlock(result):
    """Allow full power on this PC - only with a passed check."""
    if not result.get("passed"):
        raise ValueError("the check was not passed")
    _write({"mode": "full", "pc": result["pc"], "checked": time.strftime("%Y-%m-%d %H:%M")})


def lock():
    """Back to baseline."""
    _write(dict(state(), mode="baseline"))


def decide(extra_vram=0):
    """-> ('full' or 'baseline', reason) for the run about to start.
    extra_vram: MB something else in this run needs (the built-in translator)."""
    forced = os.environ.get("MT_PERF", "").strip().lower()
    if forced in ("full", "baseline"):
        return forced, "set for this run"
    s = state()
    if s.get("mode") != "full":
        return "baseline", "full power is not unlocked"
    try:
        import mt_hardware as H
        g, r = H.gpu(), H.ram()
        if s.get("pc") != _pc(g, r):
            return "baseline", "this is not the PC that passed the check - run it again"
        need = FULL_VRAM + extra_vram
        if g["free_mb"] is not None and g["free_mb"] < need:
            return "baseline", ("only %s graphics memory is free right now, full power needs %s"
                                % (_gb(g["free_mb"]), _gb(need)))
        if r["free_mb"] < FULL_RAM:
            return "baseline", ("only %s RAM is free right now, full power needs %s"
                                % (_gb(r["free_mb"]), _gb(FULL_RAM)))
        return "full", "this PC passed the check"
    except Exception as e:
        return "baseline", "the memory could not be read (%s)" % e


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
        print("full power: " + ("yes" if res["passed"] else "no - baseline works on this PC"))
