"""
mt_hardware.py  -  what this PC has, and how much of it is free
===============================================================
Used by the performance check (mt_perf.py). Read-only; nothing is changed.

  gpu()            {'name', 'discrete', 'total_mb', 'used_mb', 'free_mb'}
  ram()            {'total_mb', 'free_mb'}
  disk(path)       {'free_mb'}
  own_memory()     {'ram_mb', 'vram_mb'} of this process
"""
from __future__ import annotations

import ctypes
import os
import re
import shutil
from ctypes import wintypes

MB = 1024 * 1024


# Windows performance counters ----------------------------------------------

class _Value(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("value", ctypes.c_longlong)]


class _Item(ctypes.Structure):
    _fields_ = [("name", wintypes.LPWSTR), ("value", _Value)]


def _counters(path):
    """{instance: value} of a counter with a wildcard. The English names are
    used, so it also works on a Windows in another language. {} on failure."""
    try:
        pdh = ctypes.WinDLL("pdh")
        H, DW = ctypes.c_void_p, wintypes.DWORD
        pdh.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(H)]
        pdh.PdhAddEnglishCounterW.argtypes = [H, wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(H)]
        pdh.PdhCollectQueryData.argtypes = [H]
        pdh.PdhCloseQuery.argtypes = [H]
        pdh.PdhGetFormattedCounterArrayW.argtypes = [
            H, DW, ctypes.POINTER(DW), ctypes.POINTER(DW), ctypes.c_void_p]
        for f in (pdh.PdhOpenQueryW, pdh.PdhAddEnglishCounterW, pdh.PdhCollectQueryData,
                  pdh.PdhCloseQuery, pdh.PdhGetFormattedCounterArrayW):
            f.restype = DW
        q, c = H(), H()
        if pdh.PdhOpenQueryW(None, 0, ctypes.byref(q)):
            return {}
        try:
            if pdh.PdhAddEnglishCounterW(q, path, 0, ctypes.byref(c)) or pdh.PdhCollectQueryData(q):
                return {}
            size, n = DW(0), DW(0)
            large = 0x400                                   # PDH_FMT_LARGE
            pdh.PdhGetFormattedCounterArrayW(c, large, ctypes.byref(size), ctypes.byref(n), None)
            if not size.value:
                return {}
            buf = ctypes.create_string_buffer(size.value)
            if pdh.PdhGetFormattedCounterArrayW(c, large, ctypes.byref(size), ctypes.byref(n), buf):
                return {}
            items = ctypes.cast(buf, ctypes.POINTER(_Item))
            return {items[i].name: items[i].value.value for i in range(n.value)
                    if items[i].value.status in (0, 1)}
        finally:
            pdh.PdhCloseQuery(q)
    except Exception:
        return {}


# Graphics card ---------------------------------------------------------------

def gpu():
    """The card the models run on, or None when Vulkan finds none.
    used_mb/free_mb are None if Windows does not report them. A built-in chip has next to no
    memory of its own (Windows says 128 MB) and works in the PC's: that is what counts then."""
    import mt_vulkan
    dev = mt_vulkan._device()
    if dev is None:
        return None
    meta = dict(dev.device.metadata)
    m = re.search(r"\d+", meta.get("DxgiVideoMemory", ""))
    total = int(m.group(0)) if m else 0
    used = None
    try:
        luid = "luid_0x%08x_0x%08x" % divmod(int(meta["LUID"]), 1 << 32)
        rows = [v for k, v in _counters(r"\GPU Adapter Memory(*)\Dedicated Usage").items()
                if k.lower().startswith(luid)]
        used = int(sum(rows) / MB) if rows else None
    except (KeyError, ValueError):
        pass
    name = meta.get("Description") or dev.device.vendor
    if meta.get("Discrete") != "1":
        import mt_cards
        card, pc = mt_cards.best(), ram()
        most = card["memory_mb"] if card and card["kind"] == "built-in" and card["memory_mb"] else pc["total_mb"] // 2
        return {"name": name, "discrete": False, "total_mb": most, "used_mb": None, "free_mb": min(most, pc["free_mb"])}
    return {"name": name, "discrete": True, "total_mb": total, "used_mb": used,
            "free_mb": None if used is None else max(0, total - used)}


def ai_programs(least_mb=1000):
    """[(program, MB)] of local AI programs holding graphics memory: LM Studio,
    Ollama, llama.cpp. Their windows alone need far less than least_mb."""
    try:
        k = ctypes.WinDLL("kernel32")
        k.OpenProcess.restype = ctypes.c_void_p
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.QueryFullProcessImageNameW.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.LPWSTR,
                                                 ctypes.POINTER(wintypes.DWORD)]
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        use = {}
        for name, v in _counters(r"\GPU Process Memory(*)\Dedicated Usage").items():
            m = re.match(r"pid_(\d+)_", name)
            if not m or not v:
                continue
            h = k.OpenProcess(0x1000, False, int(m.group(1)))       # query only
            if not h:
                continue
            buf, n = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
            ok = k.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n))
            k.CloseHandle(h)
            path = buf.value.lower() if ok else ""
            for key, title in (("\\runtime\\llama\\", "Another run of InkChange"),
                               ("lm studio", "LM Studio"), (".lmstudio", "LM Studio"),
                               ("ollama", "Ollama"), ("llama-server", "a llama.cpp server")):
                if key in path:
                    use[title] = use.get(title, 0) + v / MB
                    break
        return sorted(((t, int(v)) for t, v in use.items() if v >= least_mb), key=lambda x: -x[1])
    except Exception:
        return []


# PC memory and disk ------------------------------------------------------------

class _MemStatus(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("load", wintypes.DWORD)] + [
        (n, ctypes.c_ulonglong) for n in ("total", "free", "page_total", "page_free",
                                          "virt_total", "virt_free", "ext")]


def ram():
    s = _MemStatus()
    s.size = ctypes.sizeof(s)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return {"total_mb": int(s.total / MB), "free_mb": int(s.free / MB)}


def disk(path):
    while path and not os.path.exists(path):
        path = os.path.dirname(path)
    return {"free_mb": int(shutil.disk_usage(path).free / MB)}


# This process --------------------------------------------------------------------

class _ProcMem(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in ("peak_ws", "ws", "qpp", "qp", "qnpp", "qnp",
                                       "pagefile", "peak_pagefile", "private")]


def own_memory():
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
    m = _ProcMem()
    m.cb = ctypes.sizeof(m)
    k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(m), m.cb)
    pid = "pid_%d_" % os.getpid()
    vram = sum(v for n, v in _counters(r"\GPU Process Memory(*)\Dedicated Usage").items()
               if n.startswith(pid))
    return {"ram_mb": int(m.private / MB), "ws_mb": int(m.ws / MB), "vram_mb": int(vram / MB)}


if __name__ == "__main__":
    print(gpu(), ram(), disk(__file__), own_memory(), sep="\n")
