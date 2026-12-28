"""GUI -> typesetter wiring checks (runs headless; Tk is stubbed if absent).

Guards three faults found 2026-09-28:
  * greyed-out manga2eng knobs (fixed size / size adjust / bubble fit) were
    still sent to our typesetter and applied - invisibly;
  * Manual translation -> Apply re-lettered with different options from
    the automatic run, so unchanged text came out differently;
  * an emptied Spinbox raised TclError inside Translate and nothing ran.
"""
import os, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("DISPLAY", "")
try:
    import tkinter
except ImportError:                          # headless box: stub Tk to import
    tkinter = types.ModuleType("tkinter")
    class TclError(Exception): pass
    tkinter.TclError = TclError
    for sub in ("ttk", "filedialog", "messagebox"):
        m = types.ModuleType("tkinter." + sub); setattr(tkinter, sub, m)
        sys.modules["tkinter." + sub] = m
    sys.modules["tkinter"] = tkinter
import manga_gui as G
import mt_typeset as T

class V:                        # stand-in for a Tk variable
    def __init__(s, v): s.v = v
    def get(s):
        if isinstance(s.v, Exception): raise s.v
        return s.v

def app(**over):
    a = G.App.__new__(G.App)
    vals = dict(fontmin_var=V(16), translator_var=V(list(G.TRANSLATORS)[0]),
                maskdil_var=V(30), ts_scale=V(0.748),
                upper_var=V(True), sizepref_var=V("Compact  (more breathing room)"),
                renderer_var=V("Our typesetter  (NEW - measured fit)"),
                autowm_var=V(True), wmtext_var=V(""), lossless_var=V(True))
    vals.update(over)
    for k, v in vals.items(): setattr(a, k, v)
    a._manual_dir = lambda: "/tmp/_manual"
    a._active_provider = lambda: None
    return a

ok = True
def check(name, cond):
    global ok; print(("  PASS  " if cond else "  FAIL  ") + name); ok = ok and bool(cond)

a = app()
env = a._build_env("custom_openai")
check("old size limits stay off", (env["MT_TS_FIXED"], env["MT_TS_OFFSET"], env["MT_TS_SHRINK"]) == ("0", "0", "0"))
check("visible Min size IS sent", env["MT_TS_MIN_FONT"] == "16")
check("TEXT SIZE slider is sent", env["MT_TS_SCALE"] == "0.748")
check("Vulkan GPU by default; the CPU only when GPU is switched off",
      env["MT_GPU_BACKEND"] == "Vulkan" and app(gpu_var=V(False))._build_env("builtin")["MT_GPU_BACKEND"] == "cpu")
check("kept pages go to the app's own result folder", env["MT_RESULT_DIR"] == G.RESULT_DIR)
check("lossless output ON by default", env.get("MT_LOSSLESS_WEBP") == "1")
check("keep-original filter switched on", env.get("MT_KEEP_ORIGINAL") == "1")
check("lossless output OFF -> not set",
      "MT_LOSSLESS_WEBP" not in app(lossless_var=V(False))._build_env("builtin"))
check("the built-in model chosen in the window is the one the engine is told, and every choice has a model",
      [app(translator_var=V(t))._build_env("builtin")["MT_BUILTIN_MODEL"] for t in G.TRANSLATORS] == ["gemma", "qwen"] and set(G.BUILTIN_MODELS) == set(G.TRANSLATORS))
import tempfile
G.TIMINGS_PATH = os.path.join(tempfile.mkdtemp(), "_timings.log")
for k in range(405):
    G._save_timing("[timing] ocr 1.0s | inpaint 2.0s   = 3.0s total   (slowest: inpaint) #%d" % k)
_tl = open(G.TIMINGS_PATH, encoding="utf-8").read().splitlines()
check("timings are saved to a file and capped", len(_tl) == 400 and _tl[-1].endswith("#404"))
G.TIMINGS_PATH = os.path.join(tempfile.mkdtemp(), "no", "such", "dir", "t.log")
try:
    G._save_timing("x"); check("saving timings never raises", True)
except Exception:
    check("saving timings never raises", False)

# the options render_from_engine will derive from that env == manual path's
saved = dict(os.environ); os.environ.update(env)
captured = {}
orig = T.typeset_page
T.typeset_page = lambda img, regs, fp, **kw: captured.update(kw) or img
import numpy as np
blk = types.SimpleNamespace(xyxy=(10, 10, 50, 50), translation="HI", text="x",
                            font_size=20, angle=0, get_font_colors=lambda: ((0,0,0),(255,255,255)))
T.render_from_engine(np.full((200, 200, 3), 255, "uint8"), [blk], "x.ttf")
T.typeset_page = orig
os.environ.clear(); os.environ.update(saved)
man = a._typeset_opts()
same = all(abs(float(captured[k]) - float(man[k])) < 1e-6 for k in man)
check("manual re-letter gets the SAME options as the automatic run %s" % man, same)
check("automatic run: no fixed size, no offset, no shrink floor",
      captured["fixed_size"] == 0 and captured["size_offset"] == 0 and captured["shrink_floor"] == 0)

bad = app(fontmin_var=V(tkinter.TclError("expected integer")),
          maskdil_var=V(tkinter.TclError("x")), ts_scale=V(tkinter.TclError("x")))
try:
    env2 = bad._build_env("builtin"); s = bad._typeset_opts()
    check("an emptied spinbox no longer crashes Translate", True)
    check("...and falls back to sane values", env2["MT_TS_MIN_FONT"] == "0" and s["scale"] == 1.0)
except Exception as e:
    check("an emptied spinbox no longer crashes Translate (%r)" % e, False)
print("\nALL PASS" if ok else "\nFAILURES"); sys.exit(0 if ok else 1)
