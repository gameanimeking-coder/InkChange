"""The graphics cards of this PC, asked of Vulkan itself. Read-only.

Why not leave it to the engines (2026-12-26): a laptop often has a small chip and a strong card, and
"the first one" may be the small chip; and older NVIDIA cards (GTX 10 and before) cannot calculate
with half precision, which one of our models needs. Neither engine tells us that beforehand.

  cards()     every real card, the way Vulkan lists them
  best()      the one to use; MT_CARD=saving takes the built-in chip
  report()    plain lines to paste into a bug report: no paths, no names of files, no keys

    python mt_cards.py          prints the report
"""
from __future__ import annotations

import ctypes
import os
import struct
import sys

_KIND = {1: "built-in", 2: "separate", 3: "virtual", 4: "processor"}
_CACHE = None
ERROR = ""


class _Chain(ctypes.Structure):
    """Every Vulkan answer starts like this."""
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p), ("data", ctypes.c_ubyte * 4096)]


def _loader():
    if os.name == "nt":
        return ctypes.WinDLL(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "vulkan-1.dll"))
    return ctypes.CDLL("libvulkan.so.1")


def _ask():
    vk = _loader()
    H, P, U = ctypes.c_void_p, ctypes.POINTER, ctypes.c_uint32
    vk.vkCreateInstance.argtypes, vk.vkCreateInstance.restype = [H, H, P(H)], ctypes.c_int32
    vk.vkDestroyInstance.argtypes, vk.vkDestroyInstance.restype = [H, H], None
    vk.vkEnumeratePhysicalDevices.argtypes, vk.vkEnumeratePhysicalDevices.restype = [H, P(U), H], ctypes.c_int32
    for n in ("vkGetPhysicalDeviceProperties", "vkGetPhysicalDeviceMemoryProperties", "vkGetPhysicalDeviceProperties2", "vkGetPhysicalDeviceFeatures2"):
        f = getattr(vk, n)
        f.argtypes, f.restype = [H, H], None

    class App(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_int32), ("pNext", H), ("name", ctypes.c_char_p), ("version", U), ("engine", ctypes.c_char_p),
                    ("engineVersion", U), ("api", U)]

    class Create(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_int32), ("pNext", H), ("flags", U), ("app", P(App)), ("layers", U), ("layerNames", H),
                    ("extensions", U), ("extensionNames", H)]
    app = App(0, None, b"InkChange", 1, None, 0, 1 << 22 | 2 << 12)
    made, inst = Create(1, None, 0, ctypes.pointer(app), 0, None, 0, None), H()
    r = vk.vkCreateInstance(ctypes.byref(made), None, ctypes.byref(inst))
    if r:
        raise OSError("Vulkan could not be started (%d)" % r)
    try:
        n = U(0)
        vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), None)
        devices = (H * max(1, n.value))()
        vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), devices)
        return [_one(vk, H(devices[i]), i) for i in range(n.value)]
    finally:
        vk.vkDestroyInstance(inst, None)


def _version(v):
    return "%d.%d.%d" % (v >> 22 & 0x7F, v >> 12 & 0x3FF, v & 0xFFF)


def _one(vk, dev, index):
    p = (ctypes.c_uint64 * 256)()                       # VkPhysicalDeviceProperties, 824 bytes
    vk.vkGetPhysicalDeviceProperties(dev, p)
    raw = bytes(p)
    api, driver, vendor, _device, kind = struct.unpack_from("<IIIIi", raw, 0)
    card = {"index": index, "name": raw[20:276].split(b"\0")[0].decode("utf-8", "replace"), "vendor": vendor, "kind": _KIND.get(kind, "other"),
            "vulkan": _version(api), "driver": str(driver), "biggest_buffer_mb": struct.unpack_from("<I", raw, 296 + 28)[0] >> 20,
            "half": False, "luid": None}
    m = (ctypes.c_uint64 * 128)()                       # VkPhysicalDeviceMemoryProperties
    vk.vkGetPhysicalDeviceMemoryProperties(dev, m)
    raw = bytes(m)
    heaps = [struct.unpack_from("<QI", raw, 264 + 16 * i) for i in range(min(16, struct.unpack_from("<I", raw, 260)[0]))]
    card["memory_mb"] = max([size >> 20 for size, flags in heaps if flags & 1] or [0])
    if api >= (1 << 22 | 1 << 12):                      # the questions below came with Vulkan 1.1
        names, ids = _Chain(sType=1000196000), _Chain(sType=1000071004)
        if api >= (1 << 22 | 2 << 12):
            ids.pNext = ctypes.addressof(names)
        head = _Chain(sType=1000059001, pNext=ctypes.addressof(ids))
        vk.vkGetPhysicalDeviceProperties2(dev, ctypes.byref(head))
        raw = bytes(ids.data)
        if struct.unpack_from("<I", raw, 44)[0]:
            card["luid"] = struct.unpack_from("<Q", raw, 32)[0]
        info = bytes(names.data)[260:516].split(b"\0")[0].decode("utf-8", "replace")
        if info:
            card["driver"] = info
        calc, store = _Chain(sType=1000082000), _Chain(sType=1000083000)
        store.pNext = ctypes.addressof(calc) if api >= (1 << 22 | 2 << 12) else None
        head = _Chain(sType=1000059000, pNext=ctypes.addressof(store))
        vk.vkGetPhysicalDeviceFeatures2(dev, ctypes.byref(head))
        f16, (s16, u16) = struct.unpack_from("<I", bytes(calc.data), 0)[0], struct.unpack_from("<II", bytes(store.data), 0)
        card["half"] = bool(f16 and s16 and u16)
    return card


def cards():
    """[{name, kind, memory_mb, half, driver, ...}]; [] with the reason in ERROR"""
    global _CACHE, ERROR
    if _CACHE is None:
        try:
            _CACHE = [c for c in _ask() if c["kind"] != "processor"]
            ERROR = "" if _CACHE else "no graphics card with Vulkan"
        except (OSError, AttributeError, ValueError, struct.error) as e:
            _CACHE, ERROR = [], str(e) or type(e).__name__
    return _CACHE


def choose(found, saving=False):
    """The separate card with the most memory; saving = the built-in chip, if there is one."""
    rank = {"separate": 2, "virtual": 1, "built-in": 0}
    if saving:
        small = [c for c in found if c["kind"] == "built-in"]
        if small:
            return max(small, key=lambda c: c["memory_mb"])
    return max(found, key=lambda c: (rank.get(c["kind"], 0), c["memory_mb"], -c["index"]), default=None)


def saving():
    return os.environ.get("MT_CARD", "") == "saving"


def best():
    return choose(cards(), saving())


def half():
    """Can the card calculate with half precision? Unknown counts as yes: as before."""
    if os.environ.get("MT_GPU_LIKE") == "old":          # to try it on a card that can
        return False
    c = best()
    if c and c["kind"] == "separate":                   # several of them: the engine may take another one
        return all(x["half"] for x in cards() if x["kind"] == "separate")
    return c is None or c["half"]


def report():
    import platform
    out = ["Windows %s, Python %s" % (platform.version(), platform.python_version())]
    used = best()
    for c in cards():
        out.append("%s %s: %s, %.1f GB, driver %s, Vulkan %s, half precision %s, biggest buffer %d MB" % (
            "*" if c is used else "-", c["name"], c["kind"], c["memory_mb"] / 1024, c["driver"], c["vulkan"], "yes" if c["half"] else "no", c["biggest_buffer_mb"]))
    if not used:
        out.append("No card: %s" % ERROR)
    return "\n".join(out)


if __name__ == "__main__":
    print(report())
    sys.exit(0 if best() else 1)
