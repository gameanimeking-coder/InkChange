"""
mt_vulkan.py  -  run ONNX models on the GPU through Vulkan
==========================================================
One place where every model in the app gets its ONNX Runtime session.
Replaces ROCm (decision 2026-12-20): Vulkan works on any GPU, ships with the
graphics driver, and needs no special PyTorch builds.

HOW
  onnxruntime (the normal CPU package) + the `onnxruntime-ep-webgpu` plugin,
  which runs models through Dawn on the Vulkan backend.

THE LOADER QUIRK (found 2026-12-20)
  The plugin cannot open Windows' own Vulkan loader from System32 ("Couldn't
  load Vulkan: vulkan-1.dll Windows Error 87") and then SILENTLY runs every
  model on the CPU. With a copy of vulkan-1.dll next to the plugin it works.
  _ensure_loader() keeps that copy in step with System32 (driver updates
  replace the loader), so nobody has to know about it.

GPU ONLY (user's rule, 2026-12-20: "nothing should run on CPU")
  If the GPU cannot run a model, the run STOPS with the reason - it never
  falls back to grinding on the CPU. MT_GPU_BACKEND=cpu is the only way to
  use the CPU, and has to be chosen on purpose.

Settings (environment):
  MT_GPU_BACKEND   Vulkan (default) | D3D12 | cpu
  MT_CARD          saving = the built-in chip of a laptop; else its strong card (mt_cards.py)
  MT_GPU_ADAPTER   adapter index in the plugin's own list; beats MT_CARD
  MT_GPU_LIKE      old = act like a weak card, to try it: no half precision, 1 GB in one piece
  MT_GPU_CACHE     how graphics memory is kept for reuse: bucket (the
                   plugin's default) | lazyRelease | simple | disabled
"""
from __future__ import annotations

import os
import shutil
import sys

_STATE = {"registered": False, "device": None, "error": None}


class GpuUnavailable(RuntimeError):
    """The GPU could not run a model; the CPU is deliberately NOT used."""


def _say(msg):
    print("[mt_vulkan] " + msg, file=sys.stderr, flush=True)


def _ensure_loader(plugin_dir):
    """Keep a copy of the system Vulkan loader beside the plugin (see above)."""
    src = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "vulkan-1.dll")
    dst = os.path.join(plugin_dir, "vulkan-1.dll")
    if not os.path.isfile(src):
        return "no Vulkan loader in System32 (graphics driver missing?)"
    try:
        s, d = os.stat(src), (os.stat(dst) if os.path.isfile(dst) else None)
        if d is None or d.st_size != s.st_size or int(d.st_mtime) != int(s.st_mtime):
            shutil.copy2(src, dst)
    except OSError as e:
        if os.path.isfile(dst):                      # an older copy does: installed in Program Files
            return None
        try:                                         # already loaded, it is found by its name
            import ctypes
            _STATE["loader"] = ctypes.WinDLL(src)
        except OSError:
            return "could not copy the Vulkan loader (%s)" % e
    return None


def _device():
    """The plugin's GPU device, registering the plugin once. None on failure."""
    if _STATE["registered"]:
        return _STATE["device"]
    _STATE["registered"] = True
    try:
        import onnxruntime as ort
        import onnxruntime_ep_webgpu as w
    except Exception as e:
        _STATE["error"] = "GPU plugin not installed (%s)" % e
        return None
    lib = w.get_library_path()
    err = _ensure_loader(os.path.dirname(lib))
    if err:
        _STATE["error"] = err
        return None
    try:
        ort.register_execution_provider_library("webgpu", lib)
        _STATE["device"] = _same_card([d for d in ort.get_ep_devices() if d.ep_name == w.get_ep_name()])
        if _STATE["device"] is None:
            _STATE["error"] = "no Vulkan-capable GPU found"
    except Exception as e:
        _STATE["error"] = "GPU plugin failed to start (%s)" % e
    return _STATE["device"]


def _same_card(devices):
    """Of the plugin's cards the one mt_cards has chosen. It only names the card and its memory:
    which one really works is decided by powerPreference below, the plugin does not look at the
    device it is given (0.6.0; onnxruntime issue 33803)."""
    import mt_cards
    want = mt_cards.best()
    if want and want["luid"] is not None:
        for d in devices:
            if dict(d.device.metadata).get("LUID") == str(want["luid"]):
                return d
    return devices[0] if devices else None


def _model(path):
    """The file, or for a card without half precision (GTX 10 and older) the same model in full."""
    import mt_cards
    if mt_cards.half() or isinstance(path, bytes):       # bytes: put right on the way (LaMa), it has no halves
        return path
    import mt_widen
    with open(path, "rb") as f:
        data = f.read()
    if not mt_widen.halves(data):
        return path
    _say("%s: written in full precision for this card" % os.path.basename(path))
    return mt_widen.wide(data)


def session(path, label=None, dims=None):
    """An onnxruntime InferenceSession for `path` on the GPU.

    dims: fixed sizes for the model's flexible input dimensions, e.g.
    {"batch": 1, "height": 640, "width": 640}. With every size known up
    front, ONNX Runtime works the shape arithmetic out ONCE at load time;
    left flexible, those small ops run on the CPU on every call (measured
    2026-12-20: 5-6% of op time; fixed: 0).
    """
    import onnxruntime as ort
    label = label or os.path.basename(path)
    backend = os.environ.get("MT_GPU_BACKEND", "Vulkan")
    if backend.lower() != "cpu":
        dev = _device()
        if dev is not None:
            try:
                so = ort.SessionOptions()
                for k, v in (dims or {}).items():
                    so.add_free_dimension_override_by_name(k, int(v))
                options = {
                    "dawnBackendType": "D3D12" if backend.upper() == "D3D12" else "Vulkan",
                    "powerPreference": "low-power" if os.environ.get("MT_CARD") == "saving" else "high-performance"}
                if os.environ.get("MT_GPU_LIKE") == "old":       # Intel chips: 1 GB in one piece. 256 MB is too little (2026-12-26)
                    options.update(maxStorageBufferBindingSize=str(1 << 30), maxStorageBuffersPerShaderStage="8", disableFeatures="subgroupMatrix")
                if os.environ.get("MT_GPU_ADAPTER"):
                    options["adapterIndex"] = os.environ["MT_GPU_ADAPTER"]
                cache = os.environ.get("MT_GPU_CACHE")
                if cache:
                    options["storageBufferCacheMode"] = cache
                so.add_provider_for_devices([dev], options)
                s = ort.InferenceSession(_model(path), sess_options=so)
                if s.get_providers()[0] == "WebGpuExecutionProvider":
                    _say("%s on the GPU (%s)" % (label, backend))
                    return s
                reason = "the GPU refused it"
            except Exception as e:
                reason = str(e).splitlines()[0][:160]
        else:
            reason = _STATE["error"] or "unknown"
        _say("STOPPED: %s cannot run on the GPU: %s" % (label, reason))
        raise GpuUnavailable("%s cannot run on the GPU (Vulkan): %s. Nothing was "
                             "run on the CPU. Check the graphics driver, or set "
                             "MT_GPU_BACKEND=cpu to allow the CPU on purpose."
                             % (label, reason))
    _say("%s on the CPU (MT_GPU_BACKEND=cpu was chosen)" % label)
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def status():
    """One line for the GUI / logs."""
    if os.environ.get("MT_GPU_BACKEND", "Vulkan").lower() == "cpu":
        return "GPU off (MT_GPU_BACKEND=cpu)"
    dev = _device()
    if dev is None:
        return "GPU unavailable: %s" % _STATE["error"]
    try:
        return "GPU: %s (Vulkan)" % (dict(dev.device.metadata).get("Description") or dev.device.vendor)
    except Exception:
        return "GPU: Vulkan"


if __name__ == "__main__":
    print(status())
