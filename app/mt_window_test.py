"""The real window, every button and switch pressed, and whole runs with a stand-in for the engine.

Nothing is shown, no model is loaded, and settings, output and lists go to a temporary folder. Written
because parts of the old window worked only sometimes (user, 2026-12-26).
"""
import gc
import json
import os
import sys
import tempfile
import time
import tkinter as tk
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mt_look as L
import mt_screens as M
import manga_gui as G
from PIL import Image

T = tempfile.mkdtemp(prefix="mt_window_")
ok = True


def check(name, cond, more=""):
    global ok
    ok = ok and bool(cond)
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond or not more else "  -> %s" % (more,)))


def book(name, n, size=(60, 90), end="jpg"):
    d = os.path.join(T, name)
    os.makedirs(d, exist_ok=True)
    for i in range(1, n + 1):
        Image.new("RGB", size, (20 * i % 255, 90, 160)).save(os.path.join(d, "%02d.%s" % (i, end)))
    return d


# ---- nothing of the user's is touched -------------------------------------------------
G.SETTINGS_FILE = os.path.join(T, "settings.json")
G.DEFAULT_OUTPUT = os.path.join(T, "output")
G.RESULT_DIR = os.path.join(T, "result")
G.TIMINGS_PATH = os.path.join(T, "timings.log")
REAL_APP, G.PRIVATE = G.APP_DIR, os.path.join(T, "app")
os.makedirs(G.PRIVATE)
import mt_perf
mt_perf.STATE = os.path.join(G.PRIVATE, "_perf.json")      # not the user's own
asked, answer, opened = [], {"yes": True}, []
for n in ("showinfo", "showerror", "showwarning"):
    setattr(G.messagebox, n, lambda *a, _n=n, **k: asked.append((_n, a[1] if len(a) > 1 else "")))
G.messagebox.askyesno = lambda *a, **k: (asked.append(("askyesno", a[1])), answer["yes"])[1]
picked = {"dir": "", "files": ()}
G.filedialog.askdirectory = lambda **k: picked["dir"]
G.filedialog.askopenfilenames = lambda **k: picked["files"]
os.startfile = lambda p, *a, **k: opened.append(p)

gc.disable()
errors = []
tk.Tk.report_callback_exception = lambda self, *a: (errors.append(str(a[1])), traceback.print_exception(*a))
root = (G.TkinterDnD.Tk if G._HAS_DND else tk.Tk)()
root.withdraw()
clip = []                                    # what the user has copied is not touched either
root.clipboard_clear, root.clipboard_append = clip.clear, clip.append


class Engine:
    """Says and saves what the real engine would, for the pages it finds."""

    def __init__(self):
        self.fail, self.codes, self.seen, self.slow, self.before = set(), [0], [], 0.0, None

    def __call__(self, cmd, cwd=None, quiet_label="", env=None):
        app._failed_pages = set()
        inputs = cmd[cmd.index("-i") + 1:cmd.index("-o") if "-o" in cmd else cmd.index("--config-file")]
        code = self.codes.pop(0) if len(self.codes) > 1 else self.codes[0]
        self.seen.append(dict(env))
        n = 0
        for d in inputs:
            out = cmd[cmd.index("-o") + 1] if "-o" in cmd else d + "-translated"
            pages = G.list_all_images([d])
            for step in ("finding the text", "reading it", "joining the lines"):
                for i in range(len(pages)):
                    app.log_queue.put(("__READING__", step, i + 1, len(pages)))
            app.log_queue.put(("__READ__",))
            for p in pages:
                if os.path.exists(app._stop_file):
                    return 0
                time.sleep(self.slow)
                stem = os.path.splitext(os.path.basename(p))[0]
                if stem in self.fail:
                    app._failed_pages.add(stem)
                    app._last_error = "the AI refused this page"
                    continue
                dst = os.path.join(out, os.path.basename(d) if "-o" in cmd else "", os.path.relpath(p, d))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if not os.path.exists(dst):
                    Image.new("RGB", (60, 90), (1, 2, 3)).save(dst)
                    n += 1
                if code == 5 and n >= 2:
                    return 5
        return code


def pump(until=None, most=15.0):
    end = time.time() + most
    while time.time() < end:
        root.update()
        if until is not None and until():
            return True
        time.sleep(0.005)
    return until is None


def fresh(**settings):
    global app, engine
    for w in root.winfo_children():
        w.destroy()
    with open(G.SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(settings, f)
    if "app" in globals():
        check("no message was too much for the window", app.faults == 0, "".join(c for r in app._runs for c in r["chunks"] if "[window]" in c)[-400:])
        app.log_queue = G.queue.Queue()                            # the old one's timers find nothing more
    gc.collect()                                   # here, not in a worker: without mainloop each old Tk variable costs it a second
    app = G.App(root)
    engine = Engine()
    app._run_and_stream = engine
    app._builtin_ready = lambda key: True
    pump(most=0.2)
    return app


def every(kind, w=None):
    for c in (w or root).winfo_children():
        if isinstance(c, kind):
            yield c
        yield from every(kind, c)


def press(text, where=None):
    for b in every(L.Button, where):
        if b.text == text and b.winfo_manager():
            b.invoke()
            pump(most=0.05)
            return True
    return False


def run(most=20.0):
    app.translate_btn.invoke()
    return pump(lambda: not app.busy and app.mode != "running", most)


def files(d):
    return sorted(os.path.relpath(os.path.join(r, f), d).replace("\\", "/") for r, _d, fs in os.walk(d) for f in fs)


def main():
    global app
    red, blue = book("Red Moon", 6), book("Blue Sea", 4, end="png")
    print("\nadding a manga")
    app = fresh()
    app.translate_btn.invoke()
    check("Translate without a manga says what to do", "Add a manga first" in app.notice_lbl["text"] and not app.busy)
    picked["dir"] = red
    check("Choose a Folder", press("Choose a Folder") and app.mode == "ready" and [b.title for b in app.books] == ["Red Moon"])
    app.add([red])
    check("the same folder twice is one book", len(app.books) == 1)
    import zipfile
    z = os.path.join(T, "Green.zip")
    with zipfile.ZipFile(z, "w") as f:
        for i in (1, 2, 3):
            f.write(os.path.join(blue, "%02d.png" % i), "Green/%02d.png" % i)
    app.add([z])
    pump(lambda: len(app.books) == 2)
    check("a zip is a book of its own", [b.title for b in app.books] == ["Red Moon", "Green"], [b.title for b in app.books])
    open(os.path.join(T, "x.rar"), "w").close()
    open(os.path.join(T, "note.txt"), "w").close()
    app.add([os.path.join(T, "x.rar"), os.path.join(T, "note.txt")])
    check("what cannot be used is said on the screen", "x.rar" in app.notice_lbl["text"] and "note.txt" in app.notice_lbl["text"] and len(app.books) == 2)
    app.remove_book(app.books[0])
    check("x on a cover takes that book away", [b.title for b in app.books] == ["Green"])
    picked["files"] = [os.path.join(blue, "0%d.png" % i) for i in (2, 1)]
    app.add_images()
    check("pictures can be added to it", sum(len(b.pages) for b in app.books) == 5)
    app.remove_book(next(b for b in app.books if b.title == "Blue Sea"))
    check("...and taken away again", len(app.books) == 1)
    press("Remove All")
    check("Remove All", app.mode == "empty" and not app.items and not app.orig_list)
    app.on_drop(type("E", (), {"data": "{%s} {%s}" % (red, blue)}))
    check("dropping two folders", len(app.books) == 2 and app.mode == "ready")

    print("\na run")
    done = run()
    out = G.DEFAULT_OUTPUT
    check("two books are translated, each into its own folder", done and files(out) == ["Blue Sea/%02d.png" % i for i in range(1, 5)]
          + ["Red Moon/%02d.jpg" % i for i in range(1, 7)], files(out))
    check("the last screen says so", app.mode == "finished" and app.end["title"] == "Finished" and "10 pages" in app.end["text"], app.end)
    check("...and has no folder pop up by itself", not opened)
    check("the bar was full", app.end["saved"] == 10)
    check("each page knows its translation", all(os.path.basename(a) == os.path.basename(b) for a, b in app.pairs.items()) and len(app.pairs) == 10)
    check("Open the Folder", press("Open the Folder") and opened[-1:] == [out], opened)
    check("Look at the Pages", press("Look at the Pages") and app.place == "pages" and app.result_pil is not None)
    app._nav(1)
    check("Next shows the same page on both sides", app.orig_idx == 1 and app.pairs[app.current_preview_path].endswith("02.jpg"))
    app._nav(-5)
    check("Back stops at the first page", app.orig_idx == 0)
    app.back_to_books()
    run()
    check("a second run does not touch the first", "Red Moon (2)/01.jpg" in files(out) and "Red Moon/01.jpg" in files(out))
    app.clear_items()
    app.add([blue])
    run()
    app.clear_items()
    app.add([red])
    run()
    app.back_to_books()
    run()
    check("one book after the other: nothing is ever thrown away", len(files(out)) == 10 + 10 + 4 + 6 + 6 and not any("previous" in f for f in files(out)),
          len(files(out)))

    print("\nwhen something goes wrong")
    app = fresh()
    app.add([red])
    engine.fail = {"03"}
    run()
    check("a page that fails: the others are saved, and it is said", app.end["saved"] == 5 and "Not All" in app.end["title"] and "refused" in app.end["text"], app.end)
    engine.fail = {"%02d" % i for i in range(1, 7)}
    app.back_to_books()
    run()
    check("no page at all: the reason stands there", app.end["title"] == "That Did Not Work" and "refused" in app.end["text"] and app.run["picture"] is None)
    check("...with a way to the log", press("Show the Log") and app.option == "Log" and app.place == "options")
    engine.fail, engine.codes = set(), [5, 5, 0]
    app.back_to_books()
    run(30)
    check("a full graphics card: it goes on with less memory", app.end["saved"] == 6 and engine.seen[-1].get("MT_PERF") == "baseline")
    check("...and keeps the wording of the pages before", "MT_TS_DUMP_GOES_ON" not in engine.seen[-3] and engine.seen[-1].get("MT_TS_DUMP_GOES_ON") == "1")
    engine.codes, engine.slow = [0], 0.6
    app.back_to_books()
    app.translate_btn.invoke()
    app.stop()                                                    # at once, while the pages are being prepared
    check("Stop right after the start works", pump(lambda: not app.busy, 10) and app.end["title"] == "Stopped", app.end)
    app.back_to_books()
    app.translate_btn.invoke()
    app.translate_btn.invoke()
    pump(lambda: app.run["progress"].done >= 2, 10)
    f = app.run["progress"].share()
    app.add_folder()
    check("adding while it runs is refused, and said", len(app.books) == 1 and "running" in app.notice_lbl["text"])
    press("Stop")
    check("Stop keeps the finished pages", pump(lambda: not app.busy, 10) and 2 <= app.end["saved"] < 6 and app.end["title"] == "Stopped", app.end)
    check("the bar was somewhere before the end then", 0 < f < 1, f)

    def broken(*_a, **_k):
        raise RuntimeError("something new")
    app._run_and_stream, engine.slow = broken, 0.0
    app.back_to_books()
    run()
    check("a fault nobody thought of is shown and the app goes on", app.end["title"] == "That Did Not Work" and "something new" in app.end["text"] and not app.busy)

    print("\npause and continue")
    app = fresh(sensitivity="Normal")
    app.add([red])
    engine.slow = 0.4
    app.translate_btn.invoke()
    pump(lambda: app.run["progress"].done >= 2, 10)
    check("Pause", press("Pause") and pump(lambda: app.paused, 10) and app.live["what"]["text"] == "Paused" and app.busy)
    pump(most=1.2)                                                 # the counter's last look
    n, began = app.run["progress"].done, app.live["gone"]["text"]
    pump(most=1.3)
    check("nothing goes on while it is paused, the clock too", app.run["progress"].done == n and app.live["gone"]["text"] == began and app.proc is None)
    app.ts_scale.set(1.4)
    app.lang_var.set("French")
    check("Continue", press("Continue") and pump(lambda: not app.busy, 15) and app.end["saved"] == 6, app.end)
    a, b = engine.seen[-2:]
    check("what was changed counts from there on", (a["MT_TS_SCALE"], b["MT_TS_SCALE"], b.get("MT_TS_DUMP_GOES_ON")) == ("1.000", "1.400", "1"))
    with open(os.path.join(G.PRIVATE, "_gui_config.json"), encoding="utf-8") as f:
        check("...the language as well", json.load(f)["translator"]["target_lang"] == "FRA")
    app.back_to_books()
    app.translate_btn.invoke()
    pump(lambda: app.run["progress"].done >= 1, 10)
    press("Pause"), pump(lambda: app.paused, 10)
    check("Stop while it is paused saves the pages", press("Stop") and pump(lambda: not app.busy, 10) and app.end["title"] == "Stopped" and app.end["saved"] >= 1, app.end)
    app.back_to_books()
    app.translate_btn.invoke()
    app.pause()
    check("Pause at the very start", pump(lambda: app.paused, 10))
    press("Continue")
    check("...and on from there", pump(lambda: not app.busy, 15) and app.end["saved"] == 6)

    print("\npanels on the Translate page")
    app = fresh()
    app.show_option("Translate Page")
    for w in list(every(L.Switch, app.option_room)):
        w.invoke()
    app.go("translate")
    heads = [w["text"] for w in every(tk.Label, app.scene) if w["text"] in app.PANELS and str(w["font"]) == "MTstrong"
             and any(isinstance(x, L.Button) and x.text == "\u00d7" for x in w.master.winfo_children())]
    check("each one switched on stands there", heads == list(app.PANELS), heads)
    check("...with its controls", len(list(every((L.Pick, L.Slide, L.Switch), app.scene))) >= 14)
    app.add([red])
    engine.slow = 1.0
    app.translate_btn.invoke()
    pump(lambda: app.busy, 5)
    app.log_queue.put(("__TRANSLATING__",))
    app._log("[local] \u306f\u3044 => YES")
    pump(lambda: app.run["progress"].done >= 3, 10)
    check("they stay while it runs, with live numbers", app._details["pages"][0]["text"].endswith("of 6") and "seconds" in app._details["each"][0]["text"],
          {k: [x["text"] for x in v] for k, v in app._details.items()})
    check("Live Text", "YES" in app._said_views[-1].get("1.0", "end"))
    pump(lambda: not app.busy)
    app._hide_panel("Speed")
    saved = app._current_settings()["panels"]
    check("x takes one away, and that is remembered", "Speed" not in saved and len(saved) == 9)
    app = fresh(panels=saved)
    check("...at the next start too", [n for n in app.PANELS if app.panel_vars[n].get()] == saved)
    app = fresh()
    check("without a choice it is the simple page", not any(isinstance(w, L.Scroll) for w in app.scene.winfo_children()))

    print("\nthe pages")
    app = fresh()
    app.add([red, blue])
    app.look_at(app.orig_list[7])
    check("a click on a cover opens that book", app.place == "pages" and app.book_var.get() == "Blue Sea")
    dump = os.path.join(G.PRIVATE, "_manual")
    press("Try This Page")
    pump(lambda: not app.busy)
    check("Try this page translates only that page", list(app.pairs) == [app.orig_list[7]] and app.result_pil is not None)
    check("...and leaves the book's wording alone", engine.seen[-1]["MT_TS_DUMP"] == dump + "_one")
    for v in M.VIEWS:
        app.view_var.set(v)
        app._show_page()
    check("the three views", app._sides_for == M.VIEWS[2] and not app.result_canvas.winfo_manager())
    app.view_var.set(M.BESIDE)
    app.mark_watermark()
    app.preview_off, app.preview_scale = (0, 0), 1.0
    ev = lambda x, y: type("E", (), {"x": x, "y": y})             # noqa: E731
    app._box_press(ev(40, 80)), app._box_move(ev(20, 50)), app._box_release(ev(10, 45))
    check("a spot is marked, drawn in any direction", app.wm_box_frac and [round(v, 2) for v in app.wm_box_frac] == [0.17, 0.5, 0.67, 0.89], app.wm_box_frac)
    app._mark_done()
    app._box_press(ev(1, 1)), app._box_release(ev(30, 30))
    check("afterwards a drag on the page changes nothing", round(app.wm_box_frac[1], 2) == 0.5 and app.option == "Watermark")
    app.clear_items()
    check("the next manga starts without the spot", app.wm_box_frac is None)

    print("\nevery option")
    pressed = 0
    for s in app.SECTIONS:
        app.show_option(s)
        pump(most=0.03)
        for w in list(every((L.Button, L.Pick, L.Switch, L.Slide), app.option_room)):
            if not w.winfo_exists() or getattr(w, "text", "") in ("Mark the Spot\u2026", "AI Setup\u2026", "Open It", "Look for an Update", "Report It on GitHub"):
                continue
            if isinstance(w, L.Slide):
                w._to(type("E", (), {"x": 9999})), w._to(type("E", (), {"x": 0})), w.event_generate("<Right>")
            elif isinstance(w, L.Pick):
                was = w.var.get()
                w.invoke()
                check_list = w.menu
                if not check_list.winfo_exists() or len([r for r in check_list.rows if r]) != len(w.list()) + len(w.extra):
                    errors.append("list of %s" % s)
                check_list.event_generate("<Escape>") if s == "Window" else check_list.take(len(w.list()) - 1)
                pump(most=0.02)
                if check_list.winfo_exists():
                    check_list.shut()
                if s != "Window" and w.winfo_exists():
                    if w.var.get() != w.list()[-1]:
                        errors.append("choosing in %s" % s)
                    w.var.set(was)
            elif isinstance(w, L.Switch):
                w.invoke(), w.invoke()
            else:
                w.invoke()
            pressed += 1
            pump(most=0.01)
            for t in list(app.tabs.values()):
                t.shut()
            if app.place != "options":
                app.go("options")
    check("all of them pressed without an error (%d)" % pressed, not errors and pressed > 25, errors)
    app.show_option("Lettering")
    before = {k: v for k, v in app._current_settings().items()}
    for var, v in ((app.ts_scale, 1.3), (app.fontmin_var, 20), (app.upper_var, False), (app.maskdil_var, 14), (app.lossless_var, False), (app.autowm_var, False), (app.wmtext_var, "Some-Raw.Se"),
                   (app.steady_var, False), (app.sizepref_var, list(G.TEXT_SIZE_PREF)[2]), (app.sens_var, "Normal"), (app.pad_var, list(G.BOX_PADDING)[0]),
                   (app.inpsize_var, "Balanced (1024)"), (app.lang_var, "French"), (app.gpu_var, False), (app.upscale_var, "Always 2x"),
                   (app.font_var, "Comic Shanns 2"), (app.wm_fill_var, "White"), (app.tray_var, True), (app.panel_vars["Details"], True), (app.update_var, False), (app.card_var, app.CARDS[1]), (app.own_ai_var, True)):
        var.set(v)
    now = app._current_settings()
    same = [k for k in now if now[k] == before[k] and k not in ("theme", "theme_like_windows", "ui_scale", "dpi_scale", "translator", "output", "providers",
                                                              "pace", "upscale_auto_default", "erase_margin_default", "tray_told", "show_log", "output_out_of_cloud", "setup_choice", "model_offered")]
    check("each change is saved", not same, same)
    app.add([red])
    job = app._job(app.items, out, False)
    with open(job["config"], encoding="utf-8") as f:
        cfg = json.load(f)
    e = job["env"]
    check("...and reaches the engine", (e["MT_TS_SCALE"], e["MT_TS_MIN_FONT"], e["MT_TS_UPPER"], e["MT_TS_NOWM"], e["MT_WATERMARK"], e.get("MT_LOSSLESS_WEBP"), e["MT_GPU_BACKEND"],
                                      e["MT_TS_GROW"]) == ("1.300", "20", "0", "0", "Some-Raw.Se", None, "cpu", "1.35") and cfg["mask_dilation_offset"] == 14
          and cfg["translator"]["target_lang"] == "FRA" and cfg["detector"]["unclip_ratio"] == 2.3 and "text_threshold" not in cfg["detector"]
          and cfg["inpainter"]["inpainting_size"] == 1024 and job["enlarge"] == 2 and "comic shanns 2.ttf" in job["extra"][2], (e["MT_TS_SCALE"], cfg, job["extra"]))
    app._save_quietly()
    saved = G.load_settings()
    again = fresh(**saved)._current_settings()
    check("a new start has all of it", again == now, [k for k in now if again.get(k) != now[k]])
    old = fresh(theme="dark", skip_wm=True, wm_box=[0, 0, .5, .5], renderer="gone", ocr="gone", font="Anime Ace 3  (classic manga lettering)", opacity=0.97)
    check("the font keeps being chosen under its new name", fresh(font="Inkbubble").font_var.get() == "InkChange")
    check("settings of the old window do no harm", old.wm_box_frac is None and old.font_var.get() == list(G.FONT_CHOICES)[0] and old.theme == "dark")

    print("\nthe tabs")
    app.show_option("Words")
    app._open_glossary()
    app._open_glossary(pre=True)
    app._open_glossary()
    check("a tool opens once, as a tab", list(app.tabs) == ["names", "misread"] and app.place == "names")
    txt = next(every(tk.Text, app.tabs["names"]))
    txt.insert("end", "\nTakuya Takuya-kun\n")
    next(b for b in every(G.ttk.Button, app.tabs["names"]) if b["text"] == "Save").invoke()
    check("the word list is saved and used", "--post-dict" in app._cli_extras())
    app.tabs["names"].shut()
    check("closing a tab", list(app.tabs) == ["misread"] and app.place in ("options", "misread"))
    app.tabs["misread"].shut()
    app._open_ai_setup()
    check("AI setup is a tab", "ai" in app.tabs and app.place == "ai")
    app.tabs["ai"].shut()
    app._open_performance()
    app.tabs["speed"].shut()
    app._open_manual()
    check("wording without a translated manga: said, not an empty window", "Translate a manga first" in app.notice_lbl["text"] and not app.tabs)

    # a page worded by hand takes the place of the finished page
    app.add([red])
    run()
    page = app.pairs[app.orig_list[2]]
    Image.new("RGB", (300, 400), "white").save(os.path.join(dump, "page01.png"))
    with open(os.path.join(dump, "page01.json"), "w", encoding="utf-8") as f:
        json.dump({"page": "page01.png", "name": "03", "regions": [{"box": [60, 60, 240, 200], "font_size": 24, "fg": [0, 0, 0], "bg": [255, 255, 255],
                                                                 "japanese": "\u306f\u3044", "english": "YES"}]}, f)
    size, count = Image.open(page).size, len(files(out))
    app.look_at(app.orig_list[2])
    sys.path.insert(0, REAL_APP)
    app._open_manual()
    entry = next(w for w in every(G.ttk.Entry, app.tabs["wording"]) if not isinstance(w, G.ttk.Combobox))
    entry.delete(0, "end"), entry.insert(0, "NO WAY")
    next(b for b in every(G.ttk.Button, app.tabs["wording"]) if b["text"] == "Save This Page").invoke()
    def new_size():
        try:
            return Image.open(page).size
        except OSError:                       # looked just while the page is being replaced
            return size
    pump(lambda: new_size() != size, 20)
    check("your own wording goes into the finished page itself", Image.open(page).size == (300, 400) and len(files(out)) == count, (Image.open(page).size, page))
    pump(most=0.3)
    app.tabs["wording"].shut()

    print("\nlooks")
    for size in ("Small", "Extra large"):
        for name in (*L.THEMES, L.LIKE_WINDOWS):
            app.show_option("Window")
            app.theme_var.set(name), app.uiscale_var.set(size)
            app._restyle()
            pump(most=0.05)
            app.go("pages"), app.go("translate")
    check("every theme in two letter sizes", not errors and app.ui_scale == "Extra large", errors)
    for p in L.PALETTES.values():
        low = [(a, b) for a, b in (("fg", "bg"), ("fg", "card"), ("fg", "entry"), ("fg", "panel"), ("fg", "sel"), ("muted", "bg"), ("muted", "card"), ("muted", "entry"),
                                   ("on_accent", "accent"), ("on_accent", "hover"), ("accent", "bg"), ("bad", "bg"), ("log_fg", "log_bg")) if L.contrast(p[a], p[b]) < 4.5]
        if low:
            check("a theme can be read", False, low)
    check("all words can be read in all themes (4.5 to 1 or better)", ok)

    print("\nprogress and time")
    import mt_pace
    t = [0.0]
    known = {"start": 4, "find": 2, "read": 8, "join": 2, "load": 6, "page": 14}
    P = mt_pace.Pace([1], known, now=lambda: t[0])
    check("one page: all steps are in the first estimate, loading too", abs(P.left() - 36) < 0.1, P.left())
    seen, lefts = [], []
    def on(seconds):
        for _ in range(int(seconds * 2)):
            t[0] += 0.5
            seen.append(P.share()), lefts.append(P.left())
    on(4), P.reading("finding the text", 1, 1), on(2), P.reading("reading it", 1, 1), on(8), P.reading("joining the lines", 1, 1), on(2), P.book_read()
    P.translating(), P.loading(), on(6), P.loaded(), on(13)
    P.pages(1), seen.append(P.share())
    check("...the bar only goes forward, never stands still for long, and ends at 100%", seen == sorted(seen) and seen[-1] == 1.0
          and max(b - a for a, b in zip(seen[:-1], seen[1:-1])) < 0.05 and seen[-2] > 0.9, [round(x, 2) for x in seen[::6]])
    check("...and the time left goes down like a clock", max(b - a for a, b in zip(lefts, lefts[1:])) <= 0.01 or max(b - a for a, b in zip(lefts, lefts[1:])) < 7, lefts[::6])
    t[0] = 0.0
    P = mt_pace.Pace([3, 2], known, now=lambda: t[0])
    t[0] = 4
    for n in (1, 2, 3):
        P.reading("finding the text", n, 3)
        t[0] += 2
    P.loading()
    for n in (1, 2, 3):
        P.reading("reading it", n, 3)
        t[0] += 20                                           # this book is slower than the PC's usual ones
    P.loaded()
    check("a slow book corrects the estimate while it runs", 13 < P.each("read") < 20, P.each("read"))
    P.book_read()
    P.translating()
    t[0] += 30
    P.paused(30)
    check("a pause does not count", P.unit == "page" and t[0] - P.since < 1)
    P.again()
    check("...nor is a page counted twice when the engine starts anew", P.left() > 0 and P.begun <= 1)
    P.pages(5)
    check("...at the end nothing is left, and the PC's own times are kept for the next run", P.left() == 0 and P.learned()["read"] > 10, P.learned())
    check("an AI elsewhere is not loaded", [q[0] for q in mt_pace.Pace([1], loads=False).steps()] == ["start", "read", "page"])
    check("times are said plainly", [M.spoken(s) for s in (3, 32, 65, 34 * 60, 3600, 5000)] == ["a few seconds", "30 seconds", "65 seconds", "34 minutes", "1 hour", "1 hour 25 min"],
          [M.spoken(s) for s in (3, 32, 65, 34 * 60, 3600, 5000)])

    print("\nwhere pages go, and which one is shown")
    cloud, mine = os.path.join(T, "OneDrive", "Documents", "InkChange"), os.path.join(T, "mine")
    os.makedirs(cloud), os.makedirs(mine)
    G.mt_home.BEFORE = cloud
    check("what 1.0.0 set by itself in OneDrive is left once", fresh(output=cloud).out_var.get() == G.DEFAULT_OUTPUT)
    check("...that is remembered", app._current_settings().get("output_out_of_cloud") is True)
    check("chosen after that, it stays", fresh(output=cloud, output_out_of_cloud=True).out_var.get() == cloud)
    check("a folder of one's own stays", fresh(output=mine).out_var.get() == mine)
    G.mt_home.BEFORE = None
    app = fresh()
    app.add([red, blue])
    flat = [p for b in app.books for p in b.pages]
    app.run = {"books": list(app.books), "progress": app.new_pace([len(b.pages) for b in app.books]), "began": time.time(), "book": 0, "what": "", "picture": None}
    app.mode = "running"
    n = len(app.books[0].pages)
    app._on_reading("finding the text", n, n)
    was = app.run["picture"]
    app._on_translating()
    check("while a page is translated that page is shown, not the last one read", was == flat[n - 1] and app.run["picture"] == flat[0], (was, app.run["picture"]))
    app._on_pages(1, "new.png")
    app._on_translating()
    check("...then the newest finished one", app.run["picture"] == "new.png")
    app.run, app.mode = {}, "ready"

    print("\ngraphics cards")
    import mt_cards
    kept = mt_cards._CACHE
    one = {"kind": "separate", "memory_mb": 6144, "index": 1, "half": True, "luid": 1, "driver": "1", "vulkan": "1.3.0", "biggest_buffer_mb": 4095, "vendor": 1, "name": "Card A"}
    lists = lambda: [w for w in every(L.Pick, app.option_room)]                                                    # noqa: E731
    words = lambda: " ".join(w.cget("text") for w in every(tk.Label, app.option_room))                             # noqa: E731
    app = fresh()
    mt_cards._CACHE = [one]
    app.show_option("Speed")
    check("one card: its name, and no card to choose, only how much memory", "Card A" in words() and len(lists()) == 2 and "MT_CARD" not in app._build_env("builtin"))
    pick = lists()[0]
    check("graphics memory: what fits this PC, half of it recommended", sum("recommended" in v for v in pick.list()) == 1 and all(v.split()[1] == "GB" for v in pick.list()), str(pick.list()))
    pick.choose(pick.list()[0])
    check("...chosen, it is kept", mt_perf.state().get("gb") == mt_perf.CHOICES[0] and mt_perf.chosen() == (mt_perf.CHOICES[0], "user"), str(mt_perf.state()))
    pick = lists()[1]
    pick.choose(pick.list()[0])
    check("system RAM is chosen beside it, the other choice stays", mt_perf.state().get("ram") == 2 and mt_perf.state().get("gb") == mt_perf.CHOICES[0] and mt_perf.plan(True)["book_first"], str(mt_perf.state()))
    mt_cards._CACHE = [dict(one, kind="built-in", name="Chip B", index=0), one]
    app.show_option("Speed")
    check("a laptop with two: a choice, the strong one first", len(lists()) == 3 and "Chip B and Card A" in words() and app.card_var.get() == app.CARDS[0])
    app.card_var.set(app.CARDS[1])
    check("the built-in chip chosen: the engine is told, and it is kept", app._build_env("builtin").get("MT_CARD") == "saving" and app._current_settings()["card"] == "saving")
    check("...also the next time", fresh(card="saving").card_var.get() == app.CARDS[1])
    mt_cards._CACHE = []
    app.show_option("Speed")
    check("no card: what to do is said", "Update the driver" in words())
    mt_cards._CACHE = [one]
    app._runs.append({"title": "x", "chunks": ["ok line\n", "[!] C:/Users/you/My Secret Book/01.png could not be read\n", "ERROR the card is full\n"]})
    app.show_option("About")
    app.copy_details()
    text = "".join(clip)
    check("the details for a report: version, card, errors, no names", all(x in text for x in ("InkChange ", "Card A", "the card is full")) and "Secret" not in text and "ok line" not in text, text)
    mt_cards._CACHE = kept

    print("\nupdates")
    app = fresh()
    U = M.mt_update
    kept = {n: getattr(U, n) for n in ("look", "fetch", "start_helper", "source_folder", "result")}
    news, helped = {"version": "9.0.0", "notes": "Better.", "full": False, "repo": "a/b", "manifest": {"files": {}}}, []
    texts = lambda w: [x.cget("text") for x in every(tk.Label, w)] + [x.text for x in every(L.Button, w)]      # noqa: E731
    U.look, U.source_folder, U.result = lambda *a: None, lambda *a: False, lambda *a: {"ok": True, "version": "1.2.3"}
    app.show_option("About")
    app.after_start()
    pump(most=0.3)
    check("after an update its number is said, and no newer one is claimed", "1.2.3" in app.notice_lbl.cget("text") and app.news is None)

    def none(*_a):
        raise U.UpdateProblem("GitHub could not be reached.")
    U.look = none
    app._ask_for_news(True)
    pump(lambda: "reached" in app.update_lbl.cget("text"), 3)
    check("asked for and no internet: said", "reached" in app.update_lbl.cget("text"))
    U.look = lambda *a: news
    app._ask_for_news()
    pump(lambda: app.news, 3)
    check("a newer version: a button on top and its notes", "Update Available" in texts(app.top) and "Better." in texts(app.option_room))
    app.busy = True
    app.update_now()
    check("not while a translation runs", "running" in app.update_lbl.cget("text"))
    app.busy, U.fetch = False, none
    app.update_now()
    pump(lambda: "reached" in app.update_lbl.cget("text"), 3)
    check("a failed fetch is said and can be tried again", "reached" in app.update_lbl.cget("text") and app.update_btn["state"] != "disabled")
    ended, U.fetch, U.start_helper = [], lambda n, s, progress: (progress(0, 2), ("stage", ["a", "b"]))[1], helped.append
    app._end = lambda: ended.append(1)
    app.update_now()
    pump(lambda: ended, 3)
    check("fetched: the helper is started, then the app ends", helped == ["stage"] and ended == [1], (helped, ended))
    app.news = dict(news, full=True)
    app.show_option("About")
    check("a new model or package: the download page", "Open the Download Page" in texts(app.option_room))
    for n, f in kept.items():
        setattr(U, n, f)

    print("\nthe two built-in translators")
    from mtengine import builtin as B
    kept = {n: getattr(B, n) for n in ("here", "from_setup", "download")}
    gemma, qwen = list(G.TRANSLATORS)[:2]
    switches = lambda: {x.text.split(",")[0].split()[0]: x for x in every(L.Switch, app.option_room) if x.text.endswith("GB")}      # noqa: E731
    are = lambda: {k: x.var.get() for k, x in switches().items()}                                                        # noqa: E731
    B.here, B.from_setup = lambda: ["qwen"], lambda: ("qwen", "qwen 2026")
    app = fresh()
    check("the one ticked in the setup is used", app.translator_var.get() == qwen and app._build_env("builtin")["MT_BUILTIN_MODEL"] == "qwen")
    B.here = lambda: ["gemma", "qwen"]
    app = fresh(translator=gemma, setup_choice="qwen 2026")
    check("switched since then: that stays", app.translator_var.get() == gemma)
    app = fresh(translator=gemma, setup_choice="gemma 2025")
    check("a new setup that fetched the other one: that one", app.translator_var.get() == qwen)
    B.here, B.from_setup = lambda: ["gemma"], lambda: ("", "")
    app = fresh(translator=qwen)
    check("the chosen one is gone, the other is there: the other", app.translator_var.get() == gemma)
    app.show_option("Translator")
    check("the options: one is here, the other can be fetched", len(switches()) == 1 and texts(app.option_room).count("Download\u2026") == 1, texts(app.option_room))
    B.here = lambda: ["gemma", "qwen"]
    app.show_option("Translator")
    check("both here: nothing to fetch", "Download\u2026" not in texts(app.option_room))
    B.here, here = lambda: list(here), []
    app = fresh()
    app._offer_model()
    ui = app._dl_ui
    check("the zip's first start, none here: it asks which", len(ui["radios"]) == 2 and ui["pick"].get() == "gemma")
    fetched = []
    B.download = lambda step, stopped, which: (fetched.append(which), here.append(which), step(1, 1))[0] is None
    told, box = [], G.messagebox.showinfo
    G.messagebox.showinfo = lambda *a, **k: told.append(a)
    ui["pick"].set("qwen")
    ui["go"].invoke()
    pump(lambda: told, 4)
    G.messagebox.showinfo = box
    check("that one is fetched and used", fetched == ["qwen"] and app.translator_var.get() == qwen and "Ready" in str(told), (fetched, told))
    app._dl_ui, here[:] = None, []
    app._offer_model()
    check("asked once, not at every start", app._dl_ui is None and G.load_settings().get("model_offered"))
    # load and delete in the options
    kept.update({n: getattr(B, n) for n in ("own_files", "delete")})
    here[:], gone = ["gemma", "qwen"], []
    B.own_files, B.from_setup, B.delete = lambda k: [k] if k in here else [], lambda: ("", ""), lambda k: (gone.append(k), here.remove(k))[2:]
    app = fresh()
    app.show_option("Translator")
    check("a switch and Delete beside each, one is on", are() == {"Gemma": True, "Qwen3.5": False} and texts(app.option_room).count("Delete\u2026") == 2, are())
    switches()["Qwen3.5"].invoke()
    pump(most=0.1)
    check("one on, the other off; the main window, the file and the engine know it", are() == {"Gemma": False, "Qwen3.5": True} and app.translator_var.get() == qwen
          and G.load_settings()["translator"] == qwen and app._build_env("builtin")["MT_BUILTIN_MODEL"] == "qwen", are())
    switches()["Qwen3.5"].invoke()
    pump(most=0.1)
    check("one off, the other on", are() == {"Gemma": True, "Qwen3.5": False} and app.translator_var.get() == gemma, are())
    app.translator_var.set(qwen)
    pump(most=0.1)
    check("chosen in the main window: the switches follow", are() == {"Gemma": False, "Qwen3.5": True}, are())
    answer["yes"] = False
    app._delete_model("qwen")
    check("deleting asks first, and No keeps it", not gone)
    answer["yes"] = True
    app._delete_model("qwen")
    check("deleted: the other one is used", gone == ["qwen"] and app.translator_var.get() == gemma)
    box, told = G.messagebox.showinfo, []
    G.messagebox.showinfo = lambda *a, **k: told.append(a[1])
    app.show_option("Translator")
    switches()["Gemma"].invoke()
    pump(most=0.1)
    check("the only one can be switched off, then there is none", are() == {"Gemma": False} and app._tkey() == "off" and app._translator_name(app.translator_var.get()) == "No Translator", are())
    check("nothing starts without one, and it is said", app._needs_key_missing(app._tkey()) and "No translator" in told[-1], told)
    app = fresh(**G.load_settings())
    check("it is still off after a new start", app._tkey() == "off")
    app.show_option("Translator")
    switches()["Gemma"].invoke()
    pump(most=0.1)
    check("on again", are() == {"Gemma": True} and app.translator_var.get() == gemma and G.NO_TRANSLATOR not in app._translator_choices(), are())
    app._delete_model("gemma")
    check("the last one stays, and it is said why", gone == ["qwen"] and "only translator" in told[-1], told)
    app.own_ai_var.set(True)
    app._delete_model("gemma")
    check("own AI switched on but none set up: it still stays", gone == ["qwen"] and "Set up your own AI" in told[-1], told)
    app.settings["providers"] = [{"name": "Mine", "kind": "custom_openai", "url": "http://127.0.0.1:1/v1", "model": "m"}]
    app._delete_model("gemma")
    check("own AI set up: the last one can go, and that AI is used", gone == ["qwen", "gemma"] and app.translator_var.get() == app.PROVIDER_PREFIX + "Mine", app.translator_var.get())
    check("the switch is kept", app._current_settings()["own_ai"] is True)
    G.messagebox.showinfo = box
    for n, f in kept.items():
        setattr(B, n, f)

    print("\nclosing")
    app = fresh(close_to_tray=True)

    class Icon:
        def __init__(self): self.shown, self.said = False, []
        def show(self): self.shown = True; return True
        def hide(self): self.shown = False
        def says(self, _t): pass
        def message(self, *a): self.said.append(a)
        def close(self): self.shown = False
    app.tray = Icon()
    app.add([red])
    engine.slow = 0.6
    app.translate_btn.invoke()
    app._on_close()
    check("on: the close button hides it and the work goes on", app.busy and app.tray.shown and root.state() == "withdrawn")
    pump(lambda: not app.busy)
    check("...and it tells when it is done", app.end["saved"] == 6 and app.tray.said[-1][0] == "Finished", app.tray.said)
    app.tray_var.set(False)
    ended = []
    app._leave_background, destroy = (lambda: ended.append(1)), root.destroy
    root.destroy = lambda: ended.append(2)
    app.back_to_books()
    app.translate_btn.invoke()
    pump(lambda: app.run["progress"].done >= 2)
    answer["yes"] = False
    app._on_close()
    check("off, while it runs: it asks first, and No goes on", asked[-1][0] == "askyesno" and app.busy and not ended)
    answer["yes"] = True
    count = len(files(out))
    app._on_close()
    pump(lambda: 2 in ended)
    check("Yes stops it, saves the finished pages and ends", 2 in ended and len(files(out)) >= count + 2, (ended, len(files(out)) - count))
    root.destroy = destroy
    app.log_queue.put(("__READING__", "only two"))                # a message that is wrong
    app.log_queue.put("still here\n")
    pump(most=0.3)
    check("a wrong message does not freeze the window", "still here\n" in app._runs[-1]["chunks"] and app.faults == 1)
    check("no error anywhere", not errors, errors)


try:
    main()
except Exception:                                                 # noqa: BLE001
    traceback.print_exc()
    ok = False
print("\nALL PASS" if ok else "\nFAILURES")
sys.stdout.flush()
import shutil                                                     # noqa: E402
shutil.rmtree(T, ignore_errors=True)
os._exit(0 if ok else 1)                                          # threads of the pictures may still wait
