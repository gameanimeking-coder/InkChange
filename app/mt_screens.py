"""What the window shows (user, 2026-12-26): drop a manga in, choose, click Translate, sit back.

Three places: Translate (the one that matters), Pages (Japanese and English side by side) and
Options, where everything sits that most people never need. Bigger tools (word lists, wording by
hand, AI setup, the speed check) open as tabs of the same window. manga_gui.App does the work and
holds the settings; this part draws them. The whole window is simply built again when the
colours or the letter size change.
"""
from __future__ import annotations

import os
import queue
import re
import threading
import time
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox, ttk

import mt_update
import mt_works
import mt_zip
from mt_look import LIKE_WINDOWS, THEMES, Bar, Button, Look, Pick, Popup, Scroll, Slide, Slim, Switch, short, two_lines, wheel_for, windows_theme

try:
    from PIL import Image, ImageDraw, ImageTk
except ImportError:
    Image = None

SAID = re.compile(r"\[local\] (.+?) => (.+?)\s*$")            # what the engine says of each text
BESIDE = "Side by Side"
VIEWS = (BESIDE, "Only the Translation", "Only the Original")


def spoken(seconds):
    """A time as one says it: nobody needs the seconds of half an hour, but everybody those of a minute."""
    if seconds < 8:
        return "a few seconds"
    if seconds < 90:
        return "%d seconds" % (5 * int(round(seconds / 5.0)))
    m = max(1, int(round(seconds / 60.0)))
    if m < 60:
        return "%d minute%s" % (m, "" if m == 1 else "s")
    h, m = divmod(5 * int(round(m / 5.0)), 60)
    return "%d hour%s" % (h, "" if h == 1 else "s") + (" %d min" % m if m else "")


def about(seconds):
    said = spoken(seconds)
    return said if said.startswith("a few") else "about " + said


def clock(seconds):
    m, s = divmod(int(max(0, seconds)), 60)
    h, m = divmod(m, 60)
    return "%d:%02d:%02d" % (h, m, s) if h else "%d:%02d" % (m, s)


def count(n, what):
    return "%d %s%s" % (n, what, "" if n == 1 else "s")



def clean_of_names(line):
    """A line of the log without paths, file names, addresses, keys and Japanese."""
    line = re.sub(r"(?i)https?://\S+", "<address>", line)
    line = re.sub(r"(?i)(\b[a-z]:[\\/]|\\\\)[^\"'<>|]*?\.(?:png|jpe?g|webp|bmp|tiff?|zip|cbz|onnx|gguf|json|txt|py|dll|exe)\b", "<path>", line)
    line = re.sub(r"(?i)(\b[a-z]:[\\/]|\\\\)[^\"'<>|]*", "<path>", line)
    line = re.sub(r"(?i)[^\"':\]>]*\.(?:png|jpe?g|webp|bmp|tiff?|zip|cbz)\b", " <page>", line)     # a name may have blanks in it
    line = re.sub(r"[A-Za-z0-9_\-]{24,}", "<key?>", line)
    return re.sub(r"[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef]+", "<text>", line)


class Tab(tk.Frame):
    """A tab that takes the place of a separate window: tools written for a Toplevel run in it."""

    def __init__(self, app, key):
        self.app, self.key, self.name = app, key, key
        super().__init__(app.stage, bg=app.look.p["card"])
        self._close = self.destroy

    def title(self, text):
        self.name = text.split(" - ")[0]
        self.app._draw_tabs()

    def protocol(self, _name, command):
        self._close = command

    def shut(self):
        self._close()

    def destroy(self):
        self.app._tab_gone(self)
        super().destroy()

    def _nothing(self, *_a, **_k):
        pass
    transient = grab_set = grab_release = geometry = resizable = minsize = maxsize = iconbitmap = attributes = _nothing

    def deiconify(self):
        self.app.go(self.key)


class Screens:
    # ------------------------------------------------------------------ frame --
    def build(self):
        """The whole window, from what the settings and the lists say."""
        for w in list(self.root.winfo_children()):
            if not isinstance(w, tk.Toplevel):
                w.destroy()
        sizes = {"Small": 10, "Normal": 11, "Large": 13, "Extra large": 15}
        self.look = Look(self.root, self.theme, sizes.get(self.ui_scale, 11), self.dpi_scale)
        p = self.look.p
        self.root.configure(bg=p["bg"])
        self._style()
        self.tabs, self.place, self._log_views, self._pics = {}, "translate", [], []
        self._said_views, self._details, self._memory, self._measuring, self.wide = [], {}, {}, False, 620
        self.top = tk.Frame(self.root, bg=p["header"])
        self.top.pack(fill="x")
        self.stage = tk.Frame(self.root, bg=p["bg"])
        self.stage.pack(fill="both", expand=True)
        self.rooms = {name: tk.Frame(self.stage, bg=p["bg"]) for name in ("translate", "pages", "options")}
        self._wordmark = self.look.logo(self.px(46)) if Image else None
        self._build_translate(self.rooms["translate"])
        self._build_pages(self.rooms["pages"])
        self._build_options(self.rooms["options"])
        self.go("translate")

    def _style(self):
        """Tk's own fields inside the tools follow the same colours."""
        p, look, s = self.look.p, self.look, self.style
        import tkinter.font as tkfont
        for f in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkTooltipFont"):
            tkfont.nametofont(f).configure(family="Segoe UI", size=look.body["size"])
        s.configure(".", background=p["card"], foreground=p["fg"], fieldbackground=p["entry"], bordercolor=p["border"],
                    lightcolor=p["border"], darkcolor=p["border"], troughcolor=p["entry"], focuscolor=p["accent"])
        for c in ("TFrame", "TLabel", "TCheckbutton"):
            s.configure(c, background=p["card"], foreground=p["fg"])
        s.map("TCheckbutton", background=[("active", p["card"])])
        s.configure("TSeparator", background=p["border"])
        s.configure("TButton", background=p["panel"], foreground=p["fg"], borderwidth=0, padding=(14, 7), relief="flat")
        s.map("TButton", background=[("disabled", p["entry"]), ("active", p["sel"])], foreground=[("disabled", p["muted"])])
        s.configure("Accent.TButton", background=p["accent"], foreground=p["on_accent"])
        s.map("Accent.TButton", background=[("disabled", p["entry"]), ("active", p["hover"])], foreground=[("disabled", p["muted"])])
        s.configure("TProgressbar", background=p["accent"], troughcolor=p["panel"], borderwidth=0)
        s.configure("TScrollbar", background=p["border"], troughcolor=p["card"], arrowcolor=p["muted"], borderwidth=0, relief="flat")
        s.map("TScrollbar", background=[("active", p["muted"])])
        for c in ("TCombobox", "TSpinbox", "TEntry"):
            s.configure(c, fieldbackground=p["entry"], foreground=p["fg"], background=p["panel"], arrowcolor=p["fg"],
                        bordercolor=p["border"], insertcolor=p["fg"], padding=5)
        s.map("TCombobox", fieldbackground=[("readonly", p["entry"])], foreground=[("readonly", p["fg"])],
              selectbackground=[("readonly", p["entry"])], selectforeground=[("readonly", p["fg"])], background=[("readonly", p["entry"])])
        for k, v in (("background", p["entry"]), ("foreground", p["fg"]), ("selectBackground", p["accent"]),
                     ("selectForeground", p["on_accent"]), ("font", "TkDefaultFont")):
            self.root.option_add("*TCombobox*Listbox.%s" % k, v)

    def _draw_tabs(self):
        for w in self.top.winfo_children():
            w.destroy()
        p, px = self.look.p, self.px
        if self._wordmark:
            tk.Label(self.top, image=self._wordmark, bg=p["header"]).pack(side="left", padx=(px(20), px(22)), pady=px(7))
        names = [("translate", "Translate"), ("pages", "Pages"), ("options", "Options")] + [(k, t.name) for k, t in self.tabs.items()]
        for key, name in names:
            on = key == self.place
            box = tk.Frame(self.top, bg=p["header"])
            box.pack(side="left", padx=px(3), fill="y")
            row = tk.Frame(box, bg=p["header"])
            row.pack(expand=True)
            b = Button(row, self.look, name, lambda k=key: self.go(k), kind="quiet", font=self.look.strong if on else self.look.body, pad=(13, 7))
            b.pack(side="left")
            b.itemconfigure("all")
            b._ink = p["fg"] if on else p["muted"]
            b.paint = lambda b=b: self._paint_tab(b)
            b.paint()
            if key in self.tabs:
                x = Button(row, self.look, "\u00d7", self.tabs[key].shut, kind="quiet", pad=(7, 7))
                x.pack(side="left")
            tk.Frame(box, bg=p["accent"] if on else p["header"], height=px(3)).pack(fill="x", side="bottom")
        if self.news:
            Button(self.top, self.look, "Update Available", lambda: self.show_option("About"), kind="main", font=self.look.body, pad=(14, 6)).pack(
                side="right", padx=px(20))

    def _paint_tab(self, b):
        w, h = b.size()
        p = self.look.p
        b.delete("all")
        if b._over or b.focused():
            b.create_image(0, 0, anchor="nw", image=self.look.shape(w, h, self.px(7), p["panel"] if b._over else p["header"], p["fg"] if b.focused() else None, 2))
        b.create_text(w // 2, h // 2, text=b.text, fill=p["fg"] if b._over else b._ink, font=b.font)

    def go(self, name):
        if name not in self.rooms and name not in self.tabs:
            name = "translate"
        self.place = name
        for w in list(self.rooms.values()) + list(self.tabs.values()):
            w.pack_forget()
        (self.rooms.get(name) or self.tabs[name]).pack(fill="both", expand=True)
        self._draw_tabs()
        if name == "pages":
            self.root.update_idletasks()
            self._show_page()

    def _tab(self, key):
        """A new tab, or None when it is open already (then it comes to the front)."""
        if key in self.tabs:
            self.go(key)
            return None
        t = self.tabs[key] = Tab(self, key)
        self.go(key)
        return t

    def _tab_gone(self, tab):
        if self.tabs.pop(tab.key, None) is not None and self.top.winfo_exists():
            if self.place == tab.key:
                self.go("options")
            else:
                self._draw_tabs()

    def flowing(self, parent, text, font=None, colour="fg"):
        """Words that break where the room ends, however wide that is."""
        lab = self.words(parent, text, font, colour)
        lab.bind("<Configure>", lambda e: lab.configure(wraplength=max(120, e.width - 4)) if abs(int(str(lab["wraplength"])) - e.width + 4) > 3 else None)
        lab.configure(wraplength=self.px(260), width=1)
        return lab

    def words(self, parent, text, font=None, colour="fg", wrap=0, **kw):
        return tk.Label(parent, text=text, bg=parent["bg"], fg=self.look.p[colour], font=font or self.look.body, justify="left",
                        wraplength=self.px(wrap) if wrap else 0, anchor=kw.pop("anchor", "w"), **kw)

    # ------------------------------------------------------------ Translate -----
    def _build_translate(self, room):
        px, p = self.px, self.look.p
        self.setup = tk.Frame(room, bg=p["card"])
        self.setup.pack(side="bottom", fill="x")
        self.notice_lbl = self.words(room, "", colour="muted", anchor="center")
        self.notice_lbl.pack(side="bottom", fill="x", pady=(px(4), px(10)))
        self.scene = tk.Frame(room, bg=p["bg"])
        self.scene.pack(side="top", fill="both", expand=True)
        row = tk.Frame(self.setup, bg=p["card"])
        row.pack(fill="x", padx=px(24), pady=px(16))
        Pick(row, self.look, "Translate Into", self.lang_var, self._languages, width=196).pack(side="left")
        Pick(row, self.look, "Translator", self.translator_var, self._translator_choices, shown=self._translator_name, width=236,
             extra=(("Set Up Another AI\u2026", self._open_ai_setup),)).pack(side="left", padx=px(12))
        Pick(row, self.look, "Save To", self.out_var, (), shown=lambda v: os.path.basename(v.rstrip("\\/")) or v or "output", width=212,
             extra=(("Choose a Folder\u2026", self.pick_output), ("Open the Folder", self._open_saved_location))).pack(side="left")
        self.translate_btn = Button(row, self.look, "Translate", self.start, kind="main", font=self.look.lead, pad=(40, 12), radius=10)
        self.translate_btn.pack(side="right")
        self.show_scene()

    def show_scene(self):
        """empty -> ready -> running -> finished"""
        for w in self.scene.winfo_children():
            w.destroy()
        self._pics, self.live = [], {}
        if self.mode in ("empty", "ready"):
            self.setup.pack(side="bottom", fill="x", before=self.notice_lbl)
        else:
            self.setup.pack_forget()
        chosen = [n for n in self.PANELS if self.panel_vars[n].get()]
        if chosen:
            self._build_panels(self.scene, chosen)
        main = tk.Frame(self.scene, bg=self.look.p["bg"])
        main.pack(side="left", fill="both", expand=True)
        getattr(self, "_scene_" + self.mode)(main)
        self._tick_panels()

    # ---- parts of Options that stand on this page: everyone's own workflow (user, 2026-12-26) ----
    PANELS = ("Details", "Live Text", "Lettering", "Reading", "Erasing", "Watermark", "Words", "Translator", "Speed", "Log")
    ABOUT_PANELS = {
        "Details": "Step, speed, pages and memory while it runs.", "Live Text": "What is read and what it becomes, line by line.",
        "Lettering": "Font, letter size, how full the bubbles are.", "Reading": "How hard to look for text.",
        "Erasing": "How the Japanese is taken out.", "Watermark": "Credits and logos.", "Words": "Your wording and the word lists.",
        "Translator": "Which AI translates.", "Speed": "Memory and graphics card.", "Log": "Everything the app says."}

    def _build_panels(self, room, chosen):
        px, p, look = self.px, self.look.p, self.look
        side = Scroll(room, look)
        side.pack(side="right", fill="y", padx=(0, px(10)), pady=px(14))
        side.canvas.configure(width=px(388))
        for name in chosen:
            card = tk.Canvas(side.inside, bg=p["bg"], highlightthickness=0, bd=0)
            card.pack(fill="x", padx=(0, px(8)), pady=(0, px(12)))
            box = tk.Frame(card, bg=p["card"])
            head = tk.Frame(box, bg=p["card"])
            head.pack(fill="x", padx=(px(6), 0))
            self.words(head, name, look.strong).pack(side="left", pady=px(8))
            Button(head, look, "\u00d7", lambda n=name: self._hide_panel(n), kind="quiet", pad=(8, 4)).pack(side="right")
            body = tk.Frame(box, bg=p["card"])
            body.pack(fill="x", padx=px(6), pady=(0, px(8)))
            self._fill_part(name, body, 320)
            card.create_window(px(10), px(6), window=box, anchor="nw", width=px(360), tags="box")

            def fit(_e=None, card=card, box=box):
                h = box.winfo_reqheight() + px(12)
                if int(card["height"]) != h:
                    card.configure(height=h)
                    card.delete("back")
                    card.create_image(0, 0, anchor="nw", image=look.shape(px(380), h, px(12), p["card"]), tags="back")
                    card.tag_lower("back")
            box.bind("<Configure>", fit)
            fit()

    def _hide_panel(self, name):
        self.panel_vars[name].set(False)
        self._panels_changed()

    def _panels_changed(self):
        self._save_quietly()
        self.show_scene()
        if self.mode in ("running", "finished"):
            self._live_picture()

    def _fill_part(self, name, body, wide):
        """The same controls in Options and in a panel; a panel is narrower."""
        self.wide, was = wide, self.wide
        try:
            getattr(self, "_option_" + name.lower().replace(" ", "_"))(body)
        finally:
            self.wide = was

    def _option_translate_page(self, b):
        self.words(b, "The Translate page is simple as it comes. Switch on what you want to have there as well. While a manga is translated you can "
                      "press Pause, change something in these panels and go on: it counts for the pages still to come.", colour="muted", wrap=self.wide).pack(anchor="w")
        for name in self.PANELS:
            self._switch(b, name, self.panel_vars[name], self.ABOUT_PANELS[name], on_change=self._panels_changed)

    def _option_details(self, b):
        for key, name in (("step", "Step"), ("pages", "Pages Done"), ("each", "Time per Page"), ("who", "Translator"), ("card", "Graphics Memory"), ("ram", "Memory")):
            row = tk.Frame(b, bg=b["bg"])
            row.pack(fill="x", pady=self.px(2))
            self.words(row, name, colour="muted").pack(side="left")
            lab = self.words(row, "\u2013", anchor="e")
            lab.pack(side="right")
            self._details.setdefault(key, []).append(lab)
        self._tick_panels()

    def _tick_panels(self):
        r = self.run
        said = {"who": self._translator_name(self.translator_var.get())}
        if self.mode == "running" and "progress" in r:
            done, total = r["progress"].done, r["progress"].total
            said["pages"] = "%d of %d" % (done, total)
            said["step"] = "Paused" if self.paused else self.STAGES.get(r.get("stage"), r["what"].split(" Page ")[0])
            if r.get("translating") and done > r["translating"][1]:
                said["each"] = "%d seconds" % round((time.time() - r["translating"][0]) / (done - r["translating"][1]))
        said.update(self._memory)
        for key, labs in self._details.items():
            labs[:] = [x for x in labs if x.winfo_exists()]
            for x in labs:
                x.configure(text=said.get(key, "\u2013"))
        if any(self._details.values()) and not self._measuring:
            self._measuring = True
            threading.Thread(target=self._measure, daemon=True).start()

    STAGES = {"load": "Loading", "detect": "Finding text", "ocr": "Reading", "translate": "Translating", "mask": "Erasing", "inpaint": "Repainting",
              "render": "Lettering", "save": "Saving"}

    def _measure(self):
        """Memory in use; asked in a thread, for the answer can take a second."""
        import mt_hardware
        got = {}
        try:
            g = mt_hardware.gpu()
            got["card"] = "%.1f of %.0f GB" % (g["used_mb"] / 1024, g["total_mb"] / 1024)
        except Exception:                                            # noqa: BLE001 - not every card says it
            pass
        try:
            m = mt_hardware.ram()
            got["ram"] = "%.1f of %.0f GB" % ((m["total_mb"] - m["free_mb"]) / 1024, m["total_mb"] / 1024)
        except Exception:                                            # noqa: BLE001
            pass
        time.sleep(2)
        self.log_queue.put(("__MEMORY__", got))

    def _on_memory(self, got):
        self._memory, self._measuring = got, False

    def _option_live_text(self, b):
        p = self.look.p
        t = tk.Text(b, height=14, wrap="word", bd=0, highlightthickness=0, bg=b["bg"], fg=p["fg"], font=self.look.body, width=10,
                    selectbackground=p["accent"], selectforeground=p["on_accent"], spacing3=self.px(6))
        t.tag_configure("jp", foreground=p["muted"], font=self.look.small, spacing3=0)
        t.pack(fill="both", expand=True)
        self._said_views.append(t)
        t.insert("end", "What is translated appears here.\n" if not self.said else "", "jp")
        for jp, en in self.said[-60:]:
            self._say_pair(t, jp, en)
        t.configure(state="disabled")

    def _say_pair(self, t, jp, en):
        t.insert("end", jp + "\n", "jp")
        t.insert("end", en + "\n")
        t.see("end")

    def notice(self, text="", bad=False):
        try:
            self.notice_lbl.configure(text=text, fg=self.look.p["bad" if bad else "muted"])
        except tk.TclError:
            pass

    def _scene_empty(self, room):
        px, p, look = self.px, self.look.p, self.look
        c = tk.Canvas(room, bg=p["bg"], highlightthickness=0, bd=0, cursor="hand2")
        c.pack(fill="both", expand=True, padx=px(24), pady=(px(24), px(6)))
        row = tk.Frame(c, bg=p["bg"])
        for text, command in (("Choose a Folder", self.add_folder), ("Choose a Zip", self.add_zip), ("Choose Pictures", self.add_images)):
            Button(row, look, text, command).pack(side="left", padx=px(6))

        def draw(_e=None):
            w, h = c.winfo_width(), c.winfo_height()
            c.delete("all")
            m = px(3)
            self._dashed(c, m, m, w - m, h - m, px(16))
            y = h // 2 - px(74)
            c.create_text(w // 2, y, text="Drop Your Manga Here", fill=p["fg"], font=look.head)
            c.create_text(w // 2, y + px(44), text="A folder, a zip file or some pictures. Several books at once are fine.", fill=p["muted"], font=look.body)
            c.create_window(w // 2, y + px(112), window=row)
        c.bind("<Configure>", draw)
        c.bind("<Button-1>", lambda _e: self.add_folder())

    def _dashed(self, c, x0, y0, x1, y1, r):
        dash, col, k = (self.px(9), self.px(7)), self.look.p["border"], self.px(2)
        for a, b, d, e in ((x0 + r, y0, x1 - r, y0), (x0 + r, y1, x1 - r, y1), (x0, y0 + r, x0, y1 - r), (x1, y0 + r, x1, y1 - r)):
            c.create_line(a, b, d, e, fill=col, width=k, dash=dash)
        for x, y, start in ((x0, y0, 90), (x1 - 2 * r, y0, 0), (x0, y1 - 2 * r, 180), (x1 - 2 * r, y1 - 2 * r, 270)):
            c.create_arc(x, y, x + 2 * r, y + 2 * r, start=start, extent=90, style="arc", outline=col, width=k)

    def _scene_ready(self, room):
        px, p, look = self.px, self.look.p, self.look
        n = sum(len(b.pages) for b in self.books)
        head = tk.Frame(room, bg=p["bg"])
        head.pack(fill="x", padx=px(30), pady=(px(22), px(4)))
        self.words(head, "Ready to Translate", look.head).pack(side="left")
        whole = self.new_pace([len(b.pages) for b in self.books]).left() if n else 0
        self.words(head, "%s, %s%s" % (count(len(self.books), "book"), count(n, "page"), ", " + about(whole) if n else ""), colour="muted").pack(side="left", padx=px(16), pady=(px(10), 0))
        Button(head, look, "Remove All", self.clear_items, kind="quiet").pack(side="right")
        add = Button(head, look, "+ Add More", kind="plain")
        add.configure(command=lambda: self._add_menu(add))
        add.pack(side="right", padx=px(8))
        area = Scroll(room, look)
        area.pack(fill="both", expand=True, padx=(px(24), px(14)))
        cards = [self._book_card(area.inside, b) for b in self.books]
        self._flow(area, cards)

    def _add_menu(self, by):
        Popup(by, self.look, [("Folder\u2026", self.add_folder, False), ("Zip File\u2026", self.add_zip, False), ("Pictures\u2026", self.add_images, False)])

    def _flow(self, area, cards):
        """Cards side by side, as many as fit."""
        def lay(_e=None):
            if not cards or not cards[0].winfo_exists():
                return
            w = cards[0].winfo_reqwidth() + self.px(26)
            across = max(1, area.canvas.winfo_width() // w)
            for i, c in enumerate(cards):
                c.grid(row=i // across, column=i % across, padx=self.px(8), pady=self.px(12), sticky="n")
        area.canvas.bind("<Configure>", lay, add="+")
        lay()

    def _cover(self, path, w, h, r=8):
        """The top of a page as a card with round corners."""
        try:
            with Image.open(path) as im:
                im.draft("RGB", (w * 2, h * 2))
                im = im.convert("RGB")
            k = max(w / im.width, h / im.height)
            im = im.resize((max(w, round(im.width * k)), max(h, round(im.height * k))), Image.LANCZOS)
            x = (im.width - w) // 2
            im = im.crop((x, 0, x + w, h)).convert("RGBA")
        except Exception:                                            # noqa: BLE001 - a broken file still gets a card
            im = Image.new("RGBA", (w, h), self.look.p["panel"])
        m = Image.new("L", (w * 3, h * 3), 0)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 3 - 1, h * 3 - 1), r * 3, fill=255)
        im.putalpha(m.resize((w, h), Image.LANCZOS))
        return ImageTk.PhotoImage(im, master=self.root)

    def _book_card(self, parent, book):
        px, p, look = self.px, self.look.p, self.look
        w, h = (px(250), px(352)) if len(self.books) < 4 else (px(178), px(250))
        box = tk.Frame(parent, bg=p["bg"])
        pic = self._cover(book.pages[0], w, h, px(8))
        self._pics.append(pic)
        c = tk.Canvas(box, width=w, height=h, bg=p["bg"], highlightthickness=0, cursor="hand2")
        c.pack()
        c.create_image(0, 0, anchor="nw", image=pic, tags="cover")
        c.tag_bind("cover", "<Button-1>", lambda _e: self.look_at(book.pages[0]))
        k = px(30)
        c.create_image(w - px(8), px(8), anchor="ne", image=look.shape(k, k, k // 2, p["header"]), tags="x")
        c.create_text(w - px(8) - k // 2, px(8) + k // 2 - 1, text="\u00d7", fill=p["fg"], font=look.lead, tags="x")
        c.tag_bind("x", "<Button-1>", lambda _e: (self.root.after_idle(self.remove_book, book), "break")[1])
        self.words(box, two_lines(book.title, look.strong, w), look.strong).pack(fill="x", pady=(px(9), px(1)))
        self.words(box, count(len(book.pages), "page"), look.small, "muted").pack(fill="x")
        return box

    def _scene_running(self, room):
        px, p, look = self.px, self.look.p, self.look
        mid = tk.Frame(room, bg=p["bg"])
        mid.pack(fill="both", expand=True, padx=(px(46), px(30)), pady=(px(30), px(8)))
        few = not any(v.get() for v in self.panel_vars.values())
        pic = tk.Canvas(mid, bg=p["bg"], highlightthickness=0, bd=0, width=px(400 if few else 300))
        pic.pack(side="left", fill="y")
        side = tk.Frame(mid, bg=p["bg"])
        side.pack(side="left", fill="both", expand=True, padx=(px(52), 0))
        inner = tk.Frame(side, bg=p["bg"])
        inner.pack(expand=True, fill="x")
        L = self.live = {"pic": pic}
        L["book"] = self.words(inner, "", colour="muted")
        L["book"].pack(fill="x")
        L["what"] = self.words(inner, "Getting Ready\u2026", look.head)
        L["what"].pack(fill="x", pady=(px(2), 0))
        L["percent"] = self.words(inner, "0%", look.huge, "accent")
        L["percent"].pack(fill="x", pady=(px(6), 0))
        L["bar"] = self.progress = Bar(inner, look, 16)
        L["bar"].pack(fill="x", pady=(px(4), px(18)))
        row = tk.Frame(inner, bg=p["bg"])
        row.pack(fill="x")
        for key, name in (("left", "Time Left"), ("gone", "Time So Far")):
            f = tk.Frame(row, bg=p["bg"])
            f.pack(side="left", padx=(0, px(54)))
            self.words(f, name, look.small, "muted").pack(anchor="w")
            L[key] = self.words(f, "", look.lead)
            L[key].pack(anchor="w")
        steps = tk.Frame(inner, bg=p["bg"])
        steps.pack(fill="x", pady=(px(22), 0))
        steps.columnconfigure(1, weight=1)
        L["steps"] = {}
        for i, (key, name) in enumerate(self._step_names()):
            row = [self.words(steps, "", look.body), self.words(steps, name, look.body), self.words(steps, "", look.small, "muted", anchor="e")]
            row[0].grid(row=i, column=0, sticky="w", padx=(0, px(10)), pady=px(2))
            row[1].grid(row=i, column=1, sticky="w")
            row[2].grid(row=i, column=2, sticky="e")
            L["steps"][key] = row
        L["mode"] = self.flowing(inner, "", look.small, "muted")
        L["mode"].pack(fill="x", pady=(px(10), 0))
        row = tk.Frame(inner, bg=p["bg"])
        row.pack(fill="x", pady=(px(22), px(8)))
        self.pause_btn = Button(row, look, "Continue" if self.paused else "Pause", self.pause, kind="main" if self.paused else "plain", pad=(26, 9))
        self.pause_btn.pack(side="left")
        self.stop_btn = Button(row, look, "Stop", self.stop)
        self.stop_btn.pack(side="left", padx=px(10))
        L["hint"] = self.flowing(inner, "", look.small, "muted")
        L["hint"].pack(fill="x")
        pic.bind("<Configure>", lambda _e: self._live_picture())
        room.bind("<Configure>", lambda e: self._make_room(e.width, pic, side))
        self._tick_view()

    def _make_room(self, width, pic, beside):
        """In a narrow window the numbers matter more than the picture."""
        if not pic.winfo_exists():
            return
        if width < self.px(700) and pic.winfo_manager():
            pic.pack_forget()
        elif width >= self.px(700) and not pic.winfo_manager():
            pic.pack(side="left", fill="y", before=beside)

    def _live_picture(self):
        c, path = self.live.get("pic"), self.run.get("picture")
        if not c or not path or c.winfo_height() < 60:
            return
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
        except Exception:                                            # noqa: BLE001 - it is being written: next time
            return
        w, h = c.winfo_width(), c.winfo_height()
        k = min(w / im.width, h / im.height)
        self.live["shown"] = ImageTk.PhotoImage(im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS), master=self.root)
        c.delete("all")
        c.create_image(w // 2, h // 2, image=self.live["shown"])

    def _tick_view(self):
        """The numbers of the running screen; once a second."""
        L, r = self.live, self.run
        if self.mode != "running" or "bar" not in L:
            return
        gone = (self.paused or time.time()) - r["began"]
        f = r["progress"].share()
        L["hint"].configure(text="Paused. Change what you like, in the panels or in Options, and press Continue. It counts for the pages still to come." if self.paused
                            else "The page in work is finished first." if self._pausing or self._stopping
                            else "You can leave it alone now. If you stop, the finished pages are kept.")
        self.pause_btn.config(text="Continue" if self.paused else "Pausing\u2026" if self._pausing else "Pause",
                              state="disabled" if self._stopping or self._pausing and not self.paused else "normal")
        left = r["progress"].left() if not self.paused else r.get("left")
        r["left"] = left
        self._tick_steps(L, r)
        L["percent"].configure(text="%d%%" % int(100 * f))
        if self.tray is not None:
            self.tray.says("InkChange: %d%%%s" % (int(100 * f), "" if left is None else ", %s left" % about(left)))
        L["bar"].configure(value=f, maximum=1.0)
        L["gone"].configure(text=clock(gone))
        L["left"].configure(text="\u2013" if self._stopping or self.paused else "working it out\u2026" if left is None else about(left))
        L["what"].configure(text="Stopping\u2026" if self._stopping else "Paused" if self.paused else "Pausing\u2026" if self._pausing else r["what"])
        many = len(r["books"]) > 1
        L["book"].configure(text=short(("Book %d of %d:  " % (r["book"] + 1, len(r["books"])) if many else "") + r["books"][r["book"]].title,
                                       self.look.body, max(200, L["book"].winfo_width())))

    # ---- the steps of a run, one under the other ----
    def new_pace(self, sizes):
        import mt_pace
        who = self.translator_var.get()
        known = (self.settings.get("pace") or {}).get(who)
        import mt_perf
        self.load_plan = plan = mt_perf.plan(who.startswith("Built-in"))
        return mt_pace.Pace(sizes, known if isinstance(known, dict) else None, loads=who.startswith("Built-in") and "translator" not in plan["start"],
                            book_first=plan["book_first"])

    def _step_names(self):
        many = self.run["progress"].total > 1 if "progress" in self.run else True
        plan = getattr(self, "load_plan", None) or {"start": ["finder"], "book_first": False}
        names = {"start": {4: "Load Everything", 3: "Load Finder, Reader and Painter", 2: "Load Finder and Reader"}.get(len(plan["start"]), "Start, and Load the AI That Reads"),
                 "read": "Read the Pages" if many else "Read the Page", "load": "Load the AI That Translates",
                 "say": "Translate the Pages" if many else "Translate the Page", "page": "Erase and Letter" if plan["book_first"] else "Translate and Letter"}
        return [(s[0], names[s[0]]) for s in self.run["progress"].steps()] if "progress" in self.run else []

    def _tick_steps(self, L, r):
        p = self.look.p
        now = None
        for key, state, took, n, of in r["progress"].steps():
            row = L.get("steps", {}).get(key)
            if row is None:
                continue
            row[0].configure(text={"done": "\u2713", "now": "\u25cf", "todo": "\u25cb"}[state], fg=p["accent"] if state != "todo" else p["muted"])
            row[1].configure(fg=p["muted"] if state == "todo" else p["fg"], font=self.look.strong if state == "now" else self.look.body)
            says = ""
            if took is not None and state == "done":
                says = "%d s" % max(1, round(took)) if took < 90 else clock(took)
            elif state == "now":
                doing = self.STAGES.get(r.get("stage"), "") if key == "page" else r.get("loads", "") if key == "start" else ""
                says = ", ".join(x for x in (("%d of %d" % (max(1, n), of) if of > 1 else ""), doing.lower()) if x) or "now"
                now = now if now and key == "load" else key       # beside the reading it only loads ahead
            row[2].configure(text=says)
        L["mode"].configure(text=r.get("mode", ""))
        total = r["progress"].total
        r["what"] = {"start": "Loading %s\u2026" % (r.get("loads") or "the AI"), "say": "Translating the Book" if total > 1 else "Translating the Page", "read": "Reading the Book" if total > 1 else "Reading the Page", "load": "Loading the Translator\u2026",
                     "page": "Translating Page %d of %d" % (min(max(1, r["progress"].begun), total), total) if total > 1 else "Translating the Page"}.get(now, r["what"])

    def _on_power(self, gb, card="", why=""):
        """How much graphics memory the engine may use, and on what."""
        self.run["mode"] = "Uses up to %s GB of graphics memory%s." % (gb, " on the %s" % card if card else "") + (
            " (%s%s)" % (why[:1].upper(), why[1:]) if why.startswith("only") else "")

    def _on_loads(self, part, n, of):
        """At the start: which part is being loaded just now"""
        self.run["loads"] = "%s, %d of %d" % (part, n, of) if of > 1 else part

    def _on_saying(self, n, of):
        if "progress" in self.run:
            self.run["progress"].saying(n, of)

    def _on_ai_loads(self):
        if "progress" in self.run:
            self.run["progress"].loading()

    def _on_ai_ready(self):
        if "progress" in self.run:
            self.run["progress"].loaded()

    def _scene_finished(self, room):
        px, p, look, end = self.px, self.look.p, self.look, self.end
        mid = tk.Frame(room, bg=p["bg"])
        mid.pack(fill="both", expand=True, padx=px(46), pady=px(30))
        pic = tk.Canvas(mid, bg=p["bg"], highlightthickness=0, bd=0, width=px(400))
        pic.pack(side="left", fill="y")
        self.live = {"pic": pic}
        pic.bind("<Configure>", lambda _e: self._live_picture())
        inner = tk.Frame(mid, bg=p["bg"])
        inner.pack(side="left", expand=True, fill="x", padx=(px(52), 0))
        self.words(inner, end["title"], look.head).pack(fill="x")
        self.flowing(inner, end["text"], colour="muted").pack(fill="x", pady=(px(8), px(24)))
        row = tk.Frame(inner, bg=p["bg"])
        row.pack(fill="x")
        if end["saved"]:
            Button(row, look, "Look at the Pages", lambda: self.look_at(end["first"]), kind="main", pad=(26, 11)).pack(side="left")
            Button(row, look, "Open the Folder", self._open_saved_location, pad=(20, 11)).pack(side="left", padx=px(10))
        else:
            Button(row, look, "Try Again", self.back_to_books, kind="main", pad=(26, 11)).pack(side="left")
            Button(row, look, "Show the Log", lambda: self.show_option("Log"), pad=(20, 11)).pack(side="left", padx=px(10))
        Button(inner, look, "Translate Another Manga", self.clear_items, kind="quiet", pad=(4, 9)).pack(anchor="w", pady=(px(16), 0))
        if end["saved"] and end["again"]:
            Button(inner, look, "Back to These Books", self.back_to_books, kind="quiet", pad=(4, 9)).pack(anchor="w")

    # ------------------------------------------------------------- the books -----
    def _busy_says(self):
        if self.busy:
            self.notice("A translation is running. Add more when it is done.")
        return self.busy

    def add_images(self):
        if self._busy_says():
            return
        paths = filedialog.askopenfilenames(parent=self.root, title="Choose the pages", filetypes=[
            ("Pictures", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff"), ("All files", "*.*")])
        self.add(sorted(paths, key=self.natural_key))

    def add_folder(self):
        if self._busy_says():
            return
        d = filedialog.askdirectory(parent=self.root, title="Choose the folder with the pages")
        self.add([d] if d else [])

    def add_zip(self):
        if self._busy_says():
            return
        self.add(filedialog.askopenfilenames(parent=self.root, title="Choose a zip or cbz file",
                                             filetypes=[("Zip and cbz", "*.zip *.cbz"), ("All files", "*.*")]))

    def on_drop(self, event):
        if not self._busy_says():
            self.add(self.parse_dnd_paths(event.data))
        return getattr(event, "action", None)

    def add(self, paths):
        """Folders, zips, pictures; what cannot be used is said, not swallowed."""
        paths = [os.path.normpath(p) for p in paths if p]
        if not paths:
            return
        zips = [p for p in paths if mt_zip.is_zip(p)]
        for p in paths:                                      # a folder of zips is a shelf of books
            if os.path.isdir(p) and not self.list_all_images([p]):
                zips += [os.path.join(p, f) for f in sorted(os.listdir(p), key=self.natural_key) if mt_zip.is_zip(os.path.join(p, f))]
        said, others = [], []
        for p in paths:
            if p in zips or p in self.items:
                continue
            if p.lower().endswith(mt_zip.OTHERS):
                said.append("%s: this kind of file cannot be opened here. Unpack it first, then add the folder." % os.path.basename(p))
            elif os.path.isdir(p) and self.list_all_images([p]) or self.looks_like_image(p):
                others.append(p)
            elif not (os.path.isdir(p) and any(os.path.dirname(z) == p for z in zips)):
                said.append("There are no pictures in %s." % os.path.basename(p) if os.path.isdir(p)
                            else "%s is not a picture." % os.path.basename(p))
        self.items += others
        if not zips:
            self._books_changed(said)
            return
        self.notice("Unpacking %s\u2026" % (os.path.basename(zips[0]) if len(zips) == 1 else "%d zip files" % len(zips)))
        self.translate_btn.config(state="disabled")
        home = os.path.join(self.SHELF, "cache", "unpacked")

        def work():
            got, bad = [], list(said)
            for z in zips:
                try:
                    got.append(mt_zip.unpack(z, home))
                except mt_zip.ZipProblem as e:
                    bad.append(str(e))
            self.log_queue.put(("__UNPACKED__", got, bad))
        threading.Thread(target=work, daemon=True).start()

    def _books_changed(self, said=()):
        self.translate_btn.config(state="normal")
        pages = self.list_all_images(self.items)
        self.books = mt_works.sort_into_books(pages, [p for p in self.items if os.path.isdir(p)]) if pages else []
        self.orig_list = [p for b in self.books for p in b.pages]
        self.orig_idx = min(self.orig_idx, max(0, len(self.orig_list) - 1))
        self.mode = "ready" if self.books else "empty"
        self.notice("\n".join(said), bad=bool(said))
        for s in said:
            self._log(s)
        self.show_scene()
        self._pages_changed()

    def remove_book(self, book):
        gone = set(book.pages)
        keep = []
        for item in self.items:
            inside = self.list_all_images([item])
            if not gone.intersection(inside):
                keep.append(item)
            elif not gone.issuperset(inside):                # the item holds other books too
                keep += [p for p in inside if p not in gone]
        self.items = keep
        self._books_changed()

    def clear_items(self):
        if self._busy_says():
            return
        self.items, self.pairs, self.wm_box_frac = [], {}, None
        self._books_changed()
        self.go("translate")

    def back_to_books(self):
        self.mode = "ready" if self.books else "empty"
        self.notice()
        self.show_scene()
        self.go("translate")

    # ---------------------------------------------------------------- Pages ------
    def _build_pages(self, room):
        px, p, look = self.px, self.look.p, self.look
        left = tk.Frame(room, bg=p["card"], width=px(184))
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        self.book_var = tk.StringVar()
        self.book_pick = Pick(left, look, "Book", self.book_var, lambda: [b.title for b in self.books], width=164, on_change=self._to_book)
        self.strip = tk.Canvas(left, bg=p["card"], highlightthickness=0, bd=0, takefocus=1)
        bar = self.strip_bar = Slim(left, look, self._strip_yview)
        bar.pack(side="right", fill="y")
        self.strip.pack(side="left", fill="both", expand=True)
        self.strip.configure(yscrollcommand=lambda a, b: (bar.set(a, b), self._draw_strip()))
        self.strip.bind("<Configure>", lambda _e: self._draw_strip())
        self.strip.bind("<Button-1>", self._strip_click)
        wheel_for(left, self.strip, 90)
        right = tk.Frame(room, bg=p["bg"])
        right.pack(side="left", fill="both", expand=True)
        self.mark_row = tk.Frame(right, bg=p["sel"])
        self.words(self.mark_row, "Draw a box over the watermark with the mouse. It is covered on every page.").pack(side="left", padx=px(18), pady=px(10))
        Button(self.mark_row, look, "Done", self._mark_done, kind="main", pad=(18, 6)).pack(side="right", padx=px(14))
        foot = tk.Frame(right, bg=p["card"])
        foot.pack(side="bottom", fill="x")
        whole, foot = foot, tk.Frame(foot, bg=p["card"])
        foot.pack(side="left")
        Button(foot, look, "\u2039  Back", lambda: self._nav(-1), pad=(16, 8)).pack(side="left", padx=(px(18), px(6)), pady=px(12))
        self.orig_nav_var = tk.StringVar(value="")
        tk.Label(foot, textvariable=self.orig_nav_var, bg=p["card"], fg=p["fg"], font=look.body, width=12).pack(side="left")
        Button(foot, look, "Next  \u203a", lambda: self._nav(1), pad=(16, 8)).pack(side="left", padx=px(6))
        self.view_var = tk.StringVar(value=BESIDE)
        Pick(foot, look, "", self.view_var, VIEWS, width=206, on_change=self._show_page).pack(side="left", padx=px(14))
        more = tk.Frame(whole, bg=p["card"])
        Button(more, look, "Change the Wording", self._open_manual).pack(side="right", padx=(px(6), px(18)), pady=px(12))
        self.preview_btn = Button(more, look, "Try This Page", self.preview_one)
        self.preview_btn.pack(side="right", padx=(px(18), 0))

        def two_rows(e):
            """Side by side, or one above the other when that does not fit."""
            tight = foot.winfo_reqwidth() + more.winfo_reqwidth() > e.width
            if more.winfo_manager() and getattr(more, "tight", None) == tight:
                return
            more.tight = tight
            for w in (foot, more):
                w.pack_forget()
            foot.pack(side="top" if tight else "left", anchor="w")
            more.pack(side="top" if tight else "right", anchor="w" if tight else "e")
        whole.bind("<Configure>", two_rows)
        self.page_note = self.words(right, "", look.small, "muted", anchor="center")
        self.page_note.pack(side="bottom", fill="x", pady=(0, px(4)))
        self.pair = tk.Frame(right, bg=p["bg"])
        self.pair.pack(fill="both", expand=True, padx=px(16), pady=(px(10), 0))
        self.pair.rowconfigure(1, weight=1)
        self.sides = []
        for k, name in enumerate(("Original", "Translated")):
            lab = self.words(self.pair, name, look.small, "muted", anchor="center")
            c = tk.Canvas(self.pair, bg=p["bg"], highlightthickness=0, bd=0)
            self.sides.append((lab, c))
        self.orig_canvas, self.result_canvas = self.sides[0][1], self.sides[1][1]
        self.orig_canvas.bind("<ButtonPress-1>", self._box_press)
        self.orig_canvas.bind("<B1-Motion>", self._box_move)
        self.orig_canvas.bind("<ButtonRelease-1>", self._box_release)
        self.orig_canvas.bind("<Configure>", lambda _e: self._redraw_preview())
        self.result_canvas.bind("<Configure>", lambda _e: self._redraw_result())
        self._sides_for = None
        self._pages_changed()

    def _pages_changed(self):
        self.book_pick.pack_forget()
        if len(self.books) > 1:
            self.book_pick.pack(side="top", padx=self.px(10), pady=(self.px(10), 0), before=self.strip_bar)
        self._strip_items = {}
        self.strip.delete("all")
        self.strip.configure(scrollregion=(0, 0, 10, max(1, len(self.orig_list) * self._row())))
        self._draw_strip()
        if self.place == "pages":
            self._show_page()

    def _row(self):
        return self.px(176)

    def _strip_yview(self, *a):
        self.strip.yview(*a)

    def _draw_strip(self):
        """Only the small pages in sight are drawn; a book can have 300."""
        c, px, p = self.strip, self.px, self.look.p
        if not self.orig_list or c.winfo_height() < 10:
            return
        row, w, h = self._row(), px(112), px(150)
        a = max(0, int(c.canvasy(0) // row))
        b = min(len(self.orig_list), int(c.canvasy(c.winfo_height()) // row) + 1)
        for i in [i for i in self._strip_items if not a <= i < b]:
            for t in self._strip_items.pop(i):
                c.delete(t)
        x = max(px(6), (c.winfo_width() - w) // 2)
        for i in range(a, b):
            src = self.orig_list[i]
            done, on = src in self.pairs, i == self.orig_idx
            for t in self._strip_items.pop(i, ()):
                c.delete(t)
            y, items = i * row + px(12), []
            if on:
                items.append(c.create_image(x - px(4), y - px(4), anchor="nw", image=self.look.shape(w + px(8), h + px(8), px(9), p["accent"])))
            pic = self.thumbs.get(self.pairs.get(src, src))
            if pic is None:
                self._want_thumb(self.pairs.get(src, src), w, h)
                items.append(c.create_image(x, y, anchor="nw", image=self.look.shape(w, h, px(6), p["panel"])))
            else:
                items.append(c.create_image(x, y, anchor="nw", image=pic))
            tag = str(i + 1) + ("  \u2713" if done else "")
            tw = self.look.small.measure(tag) + px(14)
            th = self.look.small.metrics("linespace") + px(4)
            items.append(c.create_image(x + px(6), y + h - th - px(6), anchor="nw", image=self.look.shape(tw, th, px(5), p["accent"] if done else p["header"])))
            items.append(c.create_text(x + px(6) + tw // 2, y + h - px(6) - th // 2, text=tag, fill=p["on_accent"] if done else p["fg"], font=self.look.small))
            self._strip_items[i] = items

    def _want_thumb(self, path, w, h):
        if path in self._asked:
            return
        self._asked.add(path)
        self._thumb_jobs.put((path, w, h, self.px(6)))
        if not self._thumb_worker:
            self._thumb_worker = threading.Thread(target=self._make_thumbs, daemon=True)
            self._thumb_worker.start()

    def _make_thumbs(self):
        while True:
            path, w, h, r = self._thumb_jobs.get()
            try:
                with Image.open(path) as im:
                    im.draft("RGB", (w * 2, h * 2))
                    im = im.convert("RGB")
                k = max(w / im.width, h / im.height)
                im = im.resize((max(w, round(im.width * k)), max(h, round(im.height * k))), Image.BILINEAR)
                x = (im.width - w) // 2
                im = im.crop((x, 0, x + w, h)).convert("RGBA")
                m = Image.new("L", (w * 2, h * 2), 0)
                ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 2 - 1, h * 2 - 1), r * 2, fill=255)
                im.putalpha(m.resize((w, h), Image.LANCZOS))
            except Exception:                                        # noqa: BLE001 - its place stays grey
                continue
            self.log_queue.put(("__THUMB__", path, im))

    def _got_thumb(self, path, im):
        if len(self.thumbs) > 400:
            self.thumbs.clear()
            self._asked.clear()
        self._asked.discard(path)
        self.thumbs[path] = ImageTk.PhotoImage(im, master=self.root)
        self._draw_strip()

    def _strip_click(self, e):
        i = int(self.strip.canvasy(e.y) // self._row())
        if 0 <= i < len(self.orig_list):
            self.orig_idx = i
            self._show_page()

    def _to_book(self):
        for b in self.books:
            if b.title == self.book_var.get():
                self.look_at(b.pages[0])

    def look_at(self, src):
        if src in self.orig_list:
            self.orig_idx = self.orig_list.index(src)
        self.go("pages")

    def _nav(self, delta):
        if self.place == "pages" and self.orig_list:
            self.orig_idx = max(0, min(len(self.orig_list) - 1, self.orig_idx + delta))
            self._show_page()

    def _key_nav(self, delta):
        try:
            w = self.root.focus_get()
        except KeyError:
            return
        if (w.winfo_class() if w else "") not in ("TEntry", "Entry", "TCombobox", "TSpinbox", "Text", "Listbox"):
            self._nav(delta)

    def _show_page(self):
        """The chosen page and, when there is one, its translation: always the same page."""
        self._lay_sides()
        self.preview_pil = self.result_pil = self.current_preview_path = None
        if self.orig_list and Image:
            self.orig_idx = max(0, min(self.orig_idx, len(self.orig_list) - 1))
            src = self.orig_list[self.orig_idx]
            self.orig_nav_var.set("%d of %d" % (self.orig_idx + 1, len(self.orig_list)))
            for b in self.books:
                if src in b.pages:
                    self.book_var.set(b.title)
            try:
                with Image.open(src) as im:
                    self.preview_pil = im.convert("RGB")
                self.current_preview_path = src
            except Exception as e:                                   # noqa: BLE001
                self._log("Could not open %s: %s" % (src, e))
            try:
                if src in self.pairs:
                    with Image.open(self.pairs[src]) as im:
                        self.result_pil = im.convert("RGB")
            except Exception:                                        # noqa: BLE001 - moved or deleted since
                self.pairs.pop(src, None)
            self._strip_to(self.orig_idx)
        else:
            self.orig_nav_var.set("")
        self._draw_strip()
        self._redraw_preview()
        self._redraw_result()

    def _strip_to(self, i):
        c, n = self.strip, max(1, len(self.orig_list))
        a, b = c.yview()
        if not (a <= i / n and (i + 1) / n <= b):
            c.yview_moveto(max(0.0, (i - 1) / n))

    def _lay_sides(self):
        view = VIEWS[2] if self.marking else self.view_var.get()
        if view == self._sides_for:
            return
        self._sides_for = view
        for k, (lab, c) in enumerate(self.sides):
            show = view == BESIDE or (view == VIEWS[1]) == (k == 1)
            for w, r in ((lab, 0), (c, 1)):
                w.grid(row=r, column=k, sticky="nsew", padx=self.px(8)) if show else w.grid_forget()
            self.pair.columnconfigure(k, weight=1 if show else 0, uniform="side" if show else "")
        self.root.update_idletasks()

    def _draw_fit(self, c, im, empty):
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 30 or h < 30:
            return None
        if im is None:
            c.create_text(w // 2, h // 2, text=empty, fill=self.look.p["muted"], font=self.look.body, width=w - 40, justify="center")
            return None
        k = min(w / im.width, h / im.height, 2.0)
        pic = ImageTk.PhotoImage(im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS), master=self.root)
        off = ((w - pic.width()) // 2, (h - pic.height()) // 2)
        c.create_image(*off, anchor="nw", image=pic)
        return pic, k, off

    def _redraw_preview(self):
        got = self._draw_fit(self.orig_canvas, self.preview_pil, "Add a manga on the Translate page first.")
        self._box_id = None
        if got:
            self._orig_tk, self.preview_scale, self.preview_off = got
            if self.wm_box_frac:
                iw, ih = self.preview_pil.size
                x1, y1, x2, y2 = self.frac_box_to_px(self.wm_box_frac, iw, ih)
                k, (ox, oy) = self.preview_scale, self.preview_off
                self._box_id = self.orig_canvas.create_rectangle(ox + x1 * k, oy + y1 * k, ox + x2 * k, oy + y2 * k,
                                                                 outline=self.look.p["bad"], width=self.px(2))

    def _redraw_result(self):
        got = self._draw_fit(self.result_canvas, self.result_pil, "Not translated yet" if self.orig_list else "")
        self._result_tk = got[0] if got else None

    # ---- the watermark box ----
    def mark_watermark(self):
        if not self.orig_list:
            self.go("translate")
            self.notice("Add a manga first, then mark the spot on one of its pages.", bad=True)
            return
        self.marking = True
        self.mark_row.pack(side="top", fill="x", before=self.pair)
        self.go("pages")

    def _mark_done(self):
        self.marking = False
        self.mark_row.pack_forget()
        self._show_page()
        self._watermark_says()
        self.show_option("Watermark")

    def _canvas_to_frac(self, cx, cy):
        ox, oy = self.preview_off
        iw, ih = self.preview_pil.size
        return (min(max((cx - ox) / self.preview_scale / iw, 0.0), 1.0), min(max((cy - oy) / self.preview_scale / ih, 0.0), 1.0))

    def _box_press(self, e):
        if self.marking and self.preview_pil:
            self._drag_start = (e.x, e.y)
            if self._box_id:
                self.orig_canvas.delete(self._box_id)
            self._box_id = self.orig_canvas.create_rectangle(e.x, e.y, e.x, e.y, outline=self.look.p["bad"], width=self.px(2))

    def _box_move(self, e):
        if self._drag_start and self._box_id:
            self.orig_canvas.coords(self._box_id, *self._drag_start, e.x, e.y)

    def _box_release(self, e):
        if self._drag_start:
            a, b = self._canvas_to_frac(*self._drag_start), self._canvas_to_frac(e.x, e.y)
            self._drag_start = None
            (x1, x2), (y1, y2) = sorted((a[0], b[0])), sorted((a[1], b[1]))
            self.wm_box_frac = (x1, y1, x2, y2) if x2 - x1 >= 0.005 and y2 - y1 >= 0.005 else None
            self._watermark_says()
            self._redraw_preview()

    def clear_box(self):
        self.wm_box_frac = None
        self._watermark_says()
        self._redraw_preview()

    def _watermark_says(self):
        self.box_status.set("A spot is marked: it is covered on every page of this manga." if self.wm_box_frac else "No spot is marked.")

    # -------------------------------------------------------------- Options ------
    SECTIONS = ("Translate Page", "Lettering", "Reading", "Erasing", "Watermark", "Words", "Translator", "Speed", "Window", "Log", "About")

    def _build_options(self, room):
        px, p, look = self.px, self.look.p, self.look
        nav = tk.Frame(room, bg=p["card"], width=px(196))
        nav.pack(side="left", fill="y")
        nav.pack_propagate(False)
        tk.Frame(nav, bg=p["card"], height=px(14)).pack()
        self._nav_btns = {}
        for s in self.SECTIONS:
            b = Button(nav, look, s, lambda s=s: self.show_option(s), kind="quiet", pad=(18, 9))
            b.pack(fill="x", padx=px(10), pady=px(1))
            b.paint = lambda b=b: self._paint_nav(b)
            self._nav_btns[s] = b
        tk.Label(nav, text="Version %s" % mt_update.here()["version"], bg=p["card"], fg=p["muted"], font=look.small).pack(side="bottom", anchor="w", padx=px(26), pady=(0, px(16)))
        self.option_room = tk.Frame(room, bg=p["bg"])
        self.option_room.pack(side="left", fill="both", expand=True)
        self._fill_option()

    def _paint_nav(self, b):
        w, h = b.size()
        p, on = self.look.p, b.text == self.option
        b.delete("all")
        if on or b._over or b.focused():
            b.create_image(0, 0, anchor="nw", image=self.look.shape(w, h, self.px(8), p["sel"] if on else p["panel"] if b._over else p["card"],
                                                                     p["fg"] if b.focused() else None, 2))
        b.create_text(self.px(16), h // 2, anchor="w", text=b.text, fill=p["fg"] if on or b._over else p["muted"], font=self.look.strong if on else self.look.body)

    def show_option(self, name):
        self.option = name
        self._fill_option()
        self.go("options")

    def _fill_option(self):
        for w in self.option_room.winfo_children():
            w.destroy()
        for b in self._nav_btns.values():
            b.paint()
        px = self.px
        area = tk.Frame(self.option_room, bg=self.look.p["bg"]) if self.option == "Log" else Scroll(self.option_room, self.look)
        area.pack(fill="both", expand=True)
        body = tk.Frame(getattr(area, "inside", area), bg=self.look.p["bg"])
        body.pack(fill="both", expand=True, padx=px(36), pady=(px(26), px(16)))
        self.words(body, self.option, self.look.head).pack(anchor="w", pady=(0, px(10)))
        if self.option in self.PANELS:
            self._switch(body, "Show on the Translate Page", self.panel_vars[self.option], on_change=self._panels_changed)
        self._fill_part(self.option, body, 620)

    def _row_of(self, body, text, note=""):
        """A name, what it is good for, and room for the control under it."""
        px = self.px
        self.words(body, text, self.look.strong).pack(anchor="w", pady=(px(16), 0))
        if note:
            self.words(body, note, self.look.small, "muted", wrap=self.wide).pack(anchor="w", pady=(px(1), 0))
        f = tk.Frame(body, bg=body["bg"])
        f.pack(anchor="w", pady=(px(7), 0))
        return f

    def _switch(self, body, text, var, note="", **kw):
        Switch(body, self.look, text, var, note, width=min(680, self.wide + 20), **kw).pack(anchor="w", pady=(self.px(8), 0))

    def _option_lettering(self, b):
        Pick(self._row_of(b, "Font"), self.look, "", self.font_var, self._fonts_here, width=min(420, self.wide)).pack()
        Slide(self._row_of(b, "Letter Size", "100% is the size that fits the bubble."), self.look, self.ts_scale, 0.5, 2.0, lambda v: "%d%%" % round(100 * v), width=min(360, self.wide)).pack()
        Slide(self._row_of(b, "Smallest Letters", "Text is never drawn smaller than this if there is any way round it."),
              self.look, self.fontmin_var, 8, 40, lambda v: "%d" % v, step=1, width=min(360, self.wide)).pack()
        Pick(self._row_of(b, "How Full the Bubbles Are"), self.look, "", self.sizepref_var, list(self.TEXT_SIZE_PREF), width=min(420, self.wide)).pack()
        self._switch(b, "Capital Letters Only", self.upper_var, "The usual way in English manga.")

    def _option_reading(self, b):
        self.words(b, "These are set to what worked best on whole books. Change them only when text is missed.", colour="muted", wrap=self.wide).pack(anchor="w")
        Pick(self._row_of(b, "How Hard to Look for Text"), self.look, "", self.sens_var, list(self.SENSITIVITY), width=min(420, self.wide)).pack()
        Pick(self._row_of(b, "Room Around Each Text", "More room when the edges of letters are cut off."), self.look, "", self.pad_var, list(self.BOX_PADDING), width=min(420, self.wide)).pack()
        Pick(self._row_of(b, "Small Pages", "Pages of low quality are enlarged first, so that English fits into the bubbles."),
             self.look, "", self.upscale_var, list(self.UPSCALES), width=min(420, self.wide)).pack()

    def _option_erasing(self, b):
        import mt_perf
        note = "How finely the artwork behind the letters is repainted." + ("" if mt_perf.chosen()[0] >= 6 else
               " With less than 6 GB (see Speed) larger pages are done in pieces of 1024, whatever stands here.")
        Pick(self._row_of(b, "Detail", note), self.look, "", self.inpsize_var, list(self.INPAINT_SIZES), width=min(420, self.wide)).pack()
        Slide(self._row_of(b, "Margin", "How far round the letters is erased. More when traces of Japanese stay, less when art is lost."),
              self.look, self.maskdil_var, 0, 40, lambda v: "%d" % v, step=1, width=min(360, self.wide)).pack()
        self._switch(b, "Save Without Loss", self.lossless_var, "The untouched parts of a page stay exactly as they were. Webp files are about twice as large.")

    def _option_watermark(self, b):
        self._switch(b, "Leave Out the Names of Websites", self.autowm_var, "The address a website prints on every page is found from the whole book and painted over. The drawing behind it stays.")
        f = self._row_of(b, "Write the Watermark", "Type exactly what you see in it. Wherever the same characters are read, they are taken out before anything is "
                         "translated, and painted over. More than one: put a ; between them.")
        ttk.Entry(f, textvariable=self.wmtext_var, width=44, font=self.look.body).pack(side="left")
        Button(f, self.look, "Clear", lambda: self.wmtext_var.set(""), kind="quiet").pack(side="left", padx=self.px(6))
        f = self._row_of(b, "Cover a Spot on Every Page", "For a logo that is always in the same place. Only for the manga that is open now.")
        Button(f, self.look, "Mark the Spot\u2026", self.mark_watermark).pack(side="left")
        Button(f, self.look, "Remove the Mark", self.clear_box, kind="quiet").pack(side="left", padx=self.px(6))
        self._watermark_says()
        tk.Label(b, textvariable=self.box_status, bg=b["bg"], fg=self.look.p["muted"], font=self.look.small).pack(anchor="w", pady=(self.px(6), 0))
        Pick(self._row_of(b, "Covered With"), self.look, "", self.wm_fill_var, list(self.WM_FILLS), width=min(420, self.wide)).pack()

    def _option_words(self, b):
        for name, note, label, command in (
                ("Your Own Wording", "Change what stands in the bubbles of the last manga. A page is lettered again in about a second.", "Change the Wording\u2026", self._open_manual),
                ("Names and Terms", "Words that are always replaced in the English, so that a name is the same on every page.", "Open the List\u2026", self._open_glossary),
                ("Misread Japanese", "Letters that are read wrong again and again, put right before translating.", "Open the List\u2026", lambda: self._open_glossary(pre=True))):
            Button(self._row_of(b, name, note), self.look, label, command).pack()

    def _option_translator(self, b):
        self.words(b, "The built-in AI works on this PC, without internet and without limits. You can use another one instead: one on this PC, "
                      "or one in the cloud with your own key.", colour="muted", wrap=self.wide).pack(anchor="w")
        Pick(self._row_of(b, "Translator"), self.look, "", self.translator_var, self._translator_choices, shown=self._translator_name, width=min(420, self.wide)).pack()
        from mtengine import builtin
        there = builtin.here()
        row = self._row_of(b, "Built-in Models", "Switch on the one you want; the other one goes off. It is the same choice as in the list above and in the main window. "
                                                 "Only the one that is on is ever in the memory. If there is only one, it can be switched off altogether.")
        for k, m in builtin.MODELS.items():
            f = tk.Frame(row, bg=row["bg"])
            f.pack(anchor="w", pady=self.px(2))
            name = "%s, %.1f GB" % (m["name"], m["size"] / 1e9)
            if k in there:
                mine = builtin.own_files(k)
                on = tk.BooleanVar(value=self.BUILTIN_MODELS.get(self.translator_var.get()) == k)
                Switch(f, self.look, name, on, "On this PC" if mine else "In LM Studio's folder", width=320, on_change=lambda k=k: self._toggle_model(k)).pack(side="left")
                if mine:
                    Button(f, self.look, "Delete\u2026", lambda k=k: self._delete_model(k), pad=(14, 6)).pack(side="left")
            else:
                self.words(f, name, colour="muted").pack(side="left", padx=(0, self.px(14)))
                Button(f, self.look, "Download\u2026", lambda k=k: self._open_model_download(k, self._fill_option), pad=(14, 6)).pack(side="left")
        Button(self._row_of(b, "Other AIs"), self.look, "AI Setup\u2026", self._open_ai_setup).pack()
        self._switch(b, "I Use My Own AI", self.own_ai_var, "One on this PC, with LM Studio or a similar program, or one in the cloud. Both built-in models can be deleted then.", on_change=self._own_ai_changed)
        self._switch(b, "Same Page, Same Words", self.steady_var, "For the other AIs: the same page is translated the same way each time. The built-in AI always does that.")

    def _option_speed(self, b):
        import mt_perf
        self._memory_part(b)
        self._card_part(b)
        self._switch(b, "Use the Graphics Card", self.gpu_var, "Leave this on. Without it everything runs on the processor, many times slower.")

    def _memory_part(self, b):
        """How much graphics memory may be used: what fits this PC, and which of it is a good choice here."""
        import mt_hardware
        import mt_perf
        card = mt_hardware.gpu()
        total = card["total_mb"] if card else 0
        best = mt_perf.recommended(total) if card and card["discrete"] else mt_perf.CHOICES[0]
        named = {"%d GB%s" % (g, " (recommended)" if g == best else ""): g for g in mt_perf.options(total)}
        now = mt_perf.chosen()[0]
        self.memory_var = tk.StringVar(value=next((t for t, g in named.items() if g == now), list(named)[0]))
        f = self._row_of(b, "Graphics Memory", ("This PC has the %s with %.0f GB. InkChange never takes more than you allow here, and less when other "
                         "programs need the card. More is faster; the pages look the same." % (card["name"], total / 1024)) if card else
                         "No graphics card was found that InkChange can use.")
        Pick(f, self.look, "", self.memory_var, list(named), width=min(420, self.wide), on_change=lambda: chosen()).pack(anchor="w")
        hint = self.words(b, mt_perf.HINTS[now], self.look.small, "muted", wrap=self.wide)
        hint.pack(anchor="w", pady=(self.px(4), 0))

        def chosen():
            gb = named[self.memory_var.get()]
            mt_perf.choose(gb)
            hint.configure(text=mt_perf.HINTS[gb] + " Counts from the next run.")
        ram = mt_hardware.ram()["total_mb"]
        good = mt_perf.ram_recommended(ram)
        rams = {"%d GB%s" % (g, " (recommended)" if g == good else " (low-memory mode)" if g == 2 else ""): g for g in mt_perf.ram_options(ram)}
        have = mt_perf.chosen_ram()[0]
        self.ram_var = tk.StringVar(value=next((t for t, g in rams.items() if g == have), list(rams)[0]))
        f = self._row_of(b, "System RAM", "This PC has %.0f GB. A run takes less when other programs need it." % (ram / 1024))
        Pick(f, self.look, "", self.ram_var, list(rams), width=min(420, self.wide), on_change=lambda: chosen_ram()).pack(anchor="w")
        hint_ram = self.words(b, mt_perf.RAM_HINTS[have], self.look.small, "muted", wrap=self.wide)
        hint_ram.pack(anchor="w", pady=(self.px(4), 0))

        def chosen_ram():
            gb = rams[self.ram_var.get()]
            mt_perf.choose(ram=gb)
            hint_ram.configure(text=mt_perf.RAM_HINTS[gb] + " Counts from the next run.")
        Button(self._row_of(b, "Test This PC", "Measures the graphics card, the memory and the disk. It takes a few seconds."),
               self.look, "Check This PC\u2026", self._open_performance).pack()

    CARDS = ("The strong card (recommended)", "The built-in chip (slower, saves power)")

    def _card_part(self, b):
        """Which card works. A choice only where there is one: a laptop with two."""
        import mt_cards
        found = mt_cards.cards()
        if {"built-in", "separate"} <= {c["kind"] for c in found}:
            Pick(self._row_of(b, "Graphics Card", "This PC has %s." % " and ".join(c["name"] for c in found)), self.look, "", self.card_var,
                 self.CARDS, width=min(420, self.wide), on_change=self._save_quietly).pack()
        elif found:
            self._row_of(b, "Graphics Card", mt_cards.choose(found)["name"])
        else:
            self._row_of(b, "No Graphics Card with Vulkan Found", "Update the driver of your graphics card, from NVIDIA, AMD or Intel. (%s)" % mt_cards.ERROR)

    def _option_window(self, b):
        self.theme_var.set(self._theme_name())
        Pick(self._row_of(b, "Colours", "Like Windows is light or dark, whichever Windows is set to."), self.look, "", self.theme_var,
             [LIKE_WINDOWS, *THEMES], width=min(260, self.wide), on_change=self._restyle).pack()
        self.uiscale_var.set(self.ui_scale)
        Pick(self._row_of(b, "Letters in This Window"), self.look, "", self.uiscale_var, ("Small", "Normal", "Large", "Extra large"), width=min(260, self.wide), on_change=self._restyle).pack()
        now = self.settings.get("dpi_scale")
        self.dpi_var.set(LIKE_WINDOWS if not now else "%d%%" % round(float(now) * 100))
        Pick(self._row_of(b, "Size of Everything", "Like Windows follows the scaling of the screen the window is on."), self.look, "", self.dpi_var, (LIKE_WINDOWS, "100%", "125%", "150%", "175%", "200%"), width=min(260, self.wide), on_change=self._restyle).pack()

        self._switch(b, "Keep Working When the Window Is Closed", self.tray_var, "On: the close button hides the window beside the clock, and a "
                     "translation goes on there. Off: the close button ends the app, and a running translation with it.", on_change=self._save_quietly)

    def _theme_name(self):
        if self.settings.get("theme_like_windows"):
            return LIKE_WINDOWS
        return next((n for n, k in THEMES.items() if k == self.theme), "Studio")

    def _restyle(self):
        for t in list(self.tabs.values()):                   # they may hold something not saved
            t.shut()
        if self.tabs:
            return
        like = self.settings["theme_like_windows"] = self.theme_var.get() == LIKE_WINDOWS
        self.theme = windows_theme() if like else THEMES.get(self.theme_var.get(), "dark")
        self.ui_scale = self.uiscale_var.get()
        v = self.dpi_var.get()
        self.settings["dpi_scale"] = None if v == LIKE_WINDOWS else float(v.rstrip("%")) / 100
        self.dpi_scale = self.apply_scale(self.root, self.display_scale(self.root, self.settings["dpi_scale"]))
        self.thumbs.clear()
        self._asked.clear()
        self.root.after_idle(lambda: (self.build(), self.go("options")))   # not inside the menu that asked for it
        self._save_quietly()

    def _option_log(self, b):
        px = self.px
        row = tk.Frame(b, bg=b["bg"])
        row.pack(fill="x", pady=px(12))
        self._run_pick = Pick(row, self.look, "", self._run_var, lambda: [r["title"] for r in self._runs][::-1], width=min(420, self.wide - 100), on_change=self._pick_run)
        self._run_pick.pack(side="left")
        Button(row, self.look, "Copy", self._copy_run).pack(side="left", padx=px(10))
        self.copied_lbl = self.words(row, "", self.look.small, "muted")
        self.copied_lbl.pack(side="left")
        self._log_view(b, 10).pack(fill="both", expand=True)

    # what is in it: (name, what it does, whose, licence). THIRD-PARTY.md has the whole list with the links
    OURS = (("InkChange Engine", "Reads the whole book first, remembers its names, then translates page by page", "AGPL 3.0"),
            ("InkChange Lines", "Finds panels, speech bubbles and text with straight lines", "AGPL 3.0"),
            ("QIC", "\"Qwen Ink Change\": sees what is writing and what is drawing. Our own judges and word list, built on Qwen3.5-0.8B", "AGPL 3.0, with Qwen under Apache 2.0"),
            ("InkChange Eraser", "Fills paper and soft shading where the Japanese was", "AGPL 3.0"),
            ("InkChange Lettering", "Fits the new words into the bubbles", "AGPL 3.0"),
            ("InkChange Font", "Narrow, Regular, Slim and Tall", "SIL OFL 1.1"))
    OTHERS = (("Qwen3.5-0.8B", "The model QIC is built on. By the Qwen team, Alibaba; its weights are unchanged", "Apache 2.0"),
              ("Gemma 4 E4B", "The built-in translator. By Google, changed by HauhauCS", "Listed as Gemma; Google's original Apache 2.0"),
              ("Qwen3.5 4B", "The other built-in translator to choose. By the Qwen team, Alibaba, changed by HauhauCS", "Apache 2.0"),
              ("Baberu OCR", "Reads the Japanese. By genshiai-daichi", "Apache 2.0"),
              ("Manga LaMa", "Redraws artwork behind the text. By dreMaz, exported by ogkalu", "MIT, Apache 2.0"),
              ("Noto Sans Mono CJK", "The font for Japanese, Chinese and Korean. By Adobe", "SIL OFL 1.1"),
              ("Comic Shanns", "A font to choose. By Shannon Miwa", "MIT"),
              ("llama.cpp, ONNX Runtime, Python", "Run the models and the app", "MIT, MIT, PSF"),
              ("OpenCV, NumPy, Pillow and more", "Python packages, all named in the list", "Apache 2.0, BSD, MIT and others"))

    def _credits(self, b, title, rows):
        px, p = self.px, self.look.p
        self.words(b, title, self.look.strong).pack(anchor="w", pady=(px(20), px(6)))
        table = tk.Frame(b, bg=p["bg"])
        table.pack(anchor="w")
        for i, (name, what, licence) in enumerate(rows):
            for k, (text, colour, wrap) in enumerate(((name, "fg", px(170)), (what, "muted", px(270)), (licence, "muted", px(150)))):
                tk.Label(table, text=text, bg=p["bg"], fg=p[colour], font=self.look.body if k == 0 else self.look.small, wraplength=wrap, justify="left", anchor="nw").grid(
                    row=i, column=k, sticky="nw", padx=(0, px(14)), pady=px(3))

    def _option_about(self, b):
        self.words(b, "InkChange translates manga on your own PC. Free and open source (GNU AGPL 3.0).", wrap=self.wide).pack(anchor="w")
        self.words(b, "Ink, because most manga is drawn with it. Change, because the words are changed into another language.",
                   colour="muted", wrap=self.wide).pack(anchor="w", pady=(self.px(8), 0))
        self._update_part(b)
        f = self._row_of(b, "Something Does Not Work?", "Copies your version, graphics card and the last errors, to paste into a report. No keys, no names of files or books.")
        Button(f, self.look, "Copy the Details", self.copy_details).pack(side="left")
        Button(f, self.look, "Report It on GitHub", self._report_page).pack(side="left", padx=self.px(10))
        self.details_lbl = self.words(f, "", self.look.small, "muted")
        self.details_lbl.pack(side="left")
        Button(self._row_of(b, "The App's Folder"), self.look, "Open It", lambda: os.startfile(self.ROOT)).pack()
        Button(self._row_of(b, "Your Settings and Word Lists", "They stay on this PC. The settings hold your keys for other AIs, if you use any."),
               self.look, "Open It", lambda: os.startfile(self.PRIVATE)).pack()
        self._credits(b, "Made for InkChange", self.OURS)
        self._credits(b, "Made by Others, With Thanks", self.OTHERS)
        f = self._row_of(b, "The Whole List", "Every part with its author, its licence and where it comes from (THIRD-PARTY.md), and the full texts of the licences.")
        Button(f, self.look, "Open the List", lambda: self._open_text("THIRD-PARTY.md")).pack(side="left")
        Button(f, self.look, "Open the Licences", lambda: os.startfile(os.path.join(self.ROOT, "licenses"))).pack(side="left", padx=self.px(10))

    def _open_text(self, name):
        """In Notepad: Windows knows no program for .md files"""
        os.startfile("notepad.exe", arguments='"%s"' % os.path.join(self.ROOT, name))

    def details(self):
        """What a report needs. Anything that could name a file, a book or a key is cut out."""
        import mt_cards
        import mt_hardware
        import mt_home
        import mt_perf
        m = mt_hardware.ram()
        out = ["InkChange %s, %s" % (mt_update.here()["version"], "installed" if mt_home.INSTALLED else "unpacked"), mt_cards.report(),
               "RAM %.0f GB, %.1f free; %s; graphics card %s" % (m["total_mb"] / 1024, m["free_mb"] / 1024, "up to %d GB of graphics memory" % mt_perf.chosen()[0], "on" if self.gpu_var.get() else "off")]
        log = "".join(self._runs[-1]["chunks"]) if self._runs else ""
        bad = [x.strip() for x in log.splitlines() if re.search(r"STOPPED|\bERROR\b|Error\b|\[!\]|could not|cannot run|Traceback|out of memory|code \d", x) and " => " not in x]
        out += ["", "Last errors:"] + ([clean_of_names(x)[:300] for x in dict.fromkeys(bad)][-8:] or ["none"])
        return "\n".join(out)

    def copy_details(self):
        text = self.details()
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.details_lbl.configure(text="Copied, %s." % count(text.count("\n") + 1, "line"))

    def _report_page(self):
        import webbrowser
        webbrowser.open("https://github.com/%s/issues/new" % mt_update.here()["repo"])

    # ------------------------------------------------------------------ updates ----
    def _update_part(self, b):
        news, px = self.news, self.px
        f = self._row_of(b, "Version %s" % mt_update.here()["version"] if not news else "Version %s Is Out" % news["version"],
                         news["notes"] if news else "An update fetches only what changed, mostly in a few seconds.")
        if news and news["full"]:
            Button(f, self.look, "Open the Download Page", self._download_page, kind="main").pack(side="left")
        elif news:
            self.update_btn = Button(f, self.look, "Update Now", self.update_now, kind="main", state=None)
            self.update_btn.pack(side="left")
        else:
            Button(f, self.look, "Look for an Update", lambda: self._ask_for_news(True)).pack(side="left")
        self.update_lbl = self.words(f, "This one needs the full download, once." if news and news["full"] else "", self.look.small, "muted")
        self.update_lbl.pack(side="left", padx=px(14))
        self._switch(b, "Look for Updates at the Start", self.update_var, "Asks GitHub once whether there is a new version. Nothing about you or your manga is sent.",
                     on_change=self._save_quietly)

    def _update_says(self, text, bad=False):
        try:
            self.update_lbl.configure(text=text, fg=self.look.p["bad" if bad else "muted"])
        except (AttributeError, tk.TclError):
            pass

    def _download_page(self):
        import webbrowser
        webbrowser.open("https://github.com/%s/releases/latest" % mt_update.here()["repo"])

    def _ask_for_news(self, asked=False):
        """In a thread; at the start a failure is no news, when asked for it is said."""
        if asked:
            self._update_says("Looking\u2026")

        def work():
            try:
                self.log_queue.put(("__NEWS__", mt_update.look(), asked, ""))
            except Exception as e:                                   # noqa: BLE001
                self.log_queue.put(("__NEWS__", None, asked, str(e)))
        threading.Thread(target=work, daemon=True).start()

    def _on_news(self, news, asked, why):
        if news:
            self.news = news
            self._draw_tabs()
            if self.option == "About":
                self._fill_option()
        elif asked:
            self._update_says(why or "This is the newest version.", bad=bool(why))

    def update_now(self):
        if self.busy:
            self._update_says("A translation is running. Update when it is done.", bad=True)
            return
        if mt_update.source_folder():
            self._update_says("This is the folder the app is written in. It is not updated from outside.", bad=True)
            return
        news = self.news
        self.update_btn.config(state="disabled")
        self._update_says("Fetching\u2026")

        def work():
            try:
                stage, files = mt_update.fetch(news, self.SHELF, lambda n, of: self.log_queue.put(("__FETCHED__", n, of)))
                self.log_queue.put(("__FETCHED_ALL__", stage, len(files)))
            except Exception as e:                                   # noqa: BLE001
                self.log_queue.put(("__FETCH_FAILED__", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def _on_fetched(self, n, of):
        self._update_says("Fetching file %d of %d\u2026" % (min(n + 1, of), of) if of else "Fetching\u2026")

    def _on_fetch_failed(self, why):
        self._update_says(why, bad=True)
        try:
            self.update_btn.config(state="normal")
        except tk.TclError:
            pass

    def _on_fetched_all(self, stage, n):
        if self.busy:                                                # started in the meantime
            self._on_fetch_failed("A translation is running. Update when it is done.")
            return
        for t in list(self.tabs.values()):                           # they may hold something not saved
            t.shut()
        if self.tabs:
            self._on_fetch_failed("Close the open tabs first, then update.")
            return
        self._update_says("Closing, and opening again in a moment\u2026")
        self._save_quietly()
        mt_update.start_helper(stage)
        self.root.after(300, self._end)

    # ----------------------------------------------------------------- the log ----
    def _log_view(self, parent, lines):
        p = self.look.p
        f = tk.Frame(parent, bg=p["log_bg"])
        t = tk.Text(f, height=lines, wrap="word", bd=0, highlightthickness=0, bg=p["log_bg"], fg=p["log_fg"], padx=self.px(12), pady=self.px(8),
                    font=("Consolas", max(8, self.look.small["size"])), selectbackground=p["accent"], selectforeground=p["on_accent"])
        s = Slim(f, self.look, t.yview)
        t.configure(yscrollcommand=s.set)
        s.pack(side="right", fill="y")
        t.pack(side="left", fill="both", expand=True)
        self._log_views = [v for v in self._log_views if v.winfo_exists()] + [t]
        self._fill_log(t)
        return f

    def _fill_log(self, t):
        t.configure(state="normal")
        t.delete("1.0", "end")
        t.insert("end", "".join(self._runs[self._run_view]["chunks"]))
        t.see("end")
        t.configure(state="disabled")

    def _show_run(self, idx):
        self._run_view = max(0, min(idx, len(self._runs) - 1))
        self._run_var.set(self._runs[self._run_view]["title"])
        for t in self._log_views:
            if t.winfo_exists():
                self._fill_log(t)

    def _pick_run(self):
        titles = [r["title"] for r in self._runs]
        if self._run_var.get() in titles:
            self._show_run(titles.index(self._run_var.get()))

    def _log_line(self, text):
        pair = SAID.match(text)
        if pair:
            self.said = self.said[-200:] + [pair.groups()]
            self._said_views = [t for t in self._said_views if t.winfo_exists()]
            for t in self._said_views:
                t.configure(state="normal")
                self._say_pair(t, *pair.groups())
                t.configure(state="disabled")
        self._runs[-1]["chunks"].append(text)
        if self._run_view == len(self._runs) - 1:
            for t in self._log_views:
                if t.winfo_exists():
                    low = t.yview()[1] > 0.99                # someone who scrolled up is reading
                    t.configure(state="normal")
                    t.insert("end", text)
                    t.configure(state="disabled")
                    if low:
                        t.see("end")

    def _copy_run(self):
        text = "".join(self._runs[self._run_view]["chunks"]).strip()
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        if self.copied_lbl.winfo_exists():
            self.copied_lbl.configure(text="Copied, %s." % count(text.count("\n") + 1 if text else 0, "line"))

    # ------------------------------------------------------------ what comes in ---
    def _drain_log(self):
        """Everything the threads have to say arrives here; only this one touches the window."""
        try:
            for _ in range(400):
                item = self.log_queue.get_nowait()
                try:
                    if isinstance(item, tuple):
                        getattr(self, "_on_" + item[0].strip("_").lower())(*item[1:])
                    else:
                        self._log_line(item)
                except tk.TclError:
                    pass                                     # the part it was for is closed
                except Exception:                            # noqa: BLE001 - one bad message must not stop all that follow
                    self._runs[-1]["chunks"].append("[window] %s\n" % traceback.format_exc())
                    self.faults += 1
        except queue.Empty:
            pass
        finally:
            self.root.after(80, self._drain_log)
        if time.time() - self._ticked >= 1.0:
            self._ticked = time.time()
            try:
                self._tick_view()
                self._tick_panels()
            except tk.TclError:
                pass

    def _on_call(self, do):
        """A thread has a result for the window: done here, in the window's own thread."""
        do()

    def _on_unpacked(self, folders, said):
        self.items += folders
        self._books_changed(said)

    def _on_thumb(self, path, im):
        self._got_thumb(path, im)

    def _on_run_start(self, title):
        self._runs.append({"title": title, "chunks": []})
        del self._runs[:-self._MAX_RUNS]
        self._show_run(len(self._runs) - 1)

    def _on_reading(self, step, n, of):
        r = self.run
        if "progress" in r:
            r["progress"].reading(step, n, of)
            r["book"] = min(r["progress"].at, len(r["books"]) - 1)
            r["what"] = "Reading the Book"
            if not r.get("picture") or r.get("reading"):
                pages = r["books"][r["book"]].pages
                src = pages[min(n, len(pages)) - 1]
                if r.get("picture") != src:
                    r["picture"], r["reading"] = src, True
                    self._live_picture()

    def _on_read(self):
        if "progress" in self.run:
            self.run["progress"].book_read()

    def _on_again(self):
        if "progress" in self.run:
            self.run["progress"].again()

    def _on_pages(self, done, newest):
        r = self.run
        if self.mode != "running" or "progress" not in r:
            return
        r["progress"].pages(done)
        total = r["progress"].total
        left, r["book"] = done, 0
        for k, size in enumerate(r["progress"].sizes):
            r["book"] = k
            if left < size:
                break
            left -= size
        if done or not r.get("reading"):
            r["what"] = "Translating Page %d of %d" % (min(done + 1, total), total) if done < total else "Saving the Pages"
        if newest and newest != r.get("picture"):
            r["picture"], r["reading"] = newest, False
            self._live_picture()

    def _on_paused(self):
        self.paused = time.time()
        self.show_scene()
        self._live_picture()

    def _on_stage(self, name):
        if self.run:
            self.run["stage"] = name

    def _on_translating(self):
        r = self.run
        if "progress" in r and not r.get("translating"):
            r["translating"] = (time.time(), r["progress"].done)
        if "progress" in r:
            r["progress"].translating()
        if "progress" in r and r["progress"].done < r["progress"].total:
            r["what"] = "Translating Page %d of %d" % (r["progress"].done + 1, r["progress"].total)
            pages = [p for b in r["books"] for p in b.pages]
            if r.get("reading") and r["progress"].done < len(pages) and r.get("picture") != pages[r["progress"].done]:
                r["picture"] = pages[r["progress"].done]     # not the last one that was read
                self._live_picture()

    def _on_done(self, end):
        self.busy = False
        if self._quitting:
            self.root.after_idle(self._end)
            return
        self.translate_btn.config(state="normal")
        self.preview_btn.config(state="normal")
        self.pairs.update(end["pairs"])
        for path in end["pairs"].values():
            self.thumbs.pop(path, None)
        if end["preview"]:
            self.page_note.configure(text="" if end["pairs"] else "This page could not be translated. The reason stands under Options, Log.",
                                     fg=self.look.p["bad"])
            self._show_page()
            return
        if end["saved"] and "progress" in self.run:          # how long each step takes on this PC
            pace = dict(self.settings.get("pace") or {})
            pace[self.translator_var.get()] = self.run["progress"].learned()
            self.settings["pace"] = pace
            self._save_quietly()
        self.end = end
        first = end["pairs"].get(end["first"])
        self.run = {"picture": first}
        self.mode = "finished"
        self.show_scene()
        self._pages_changed()
        self._live_picture()
        if self.tray is not None:                            # it may be hidden beside the clock
            self.tray.says("InkChange")
            self.tray.message(end["title"], end["text"])

    def _translator_name(self, label):
        if label in self.BUILTIN_MODELS:
            return "Built-in AI: " + {"gemma": "Gemma 4", "qwen": "Qwen3.5"}[self.BUILTIN_MODELS[label]]
        name = label[len(self.PROVIDER_PREFIX):] if label.startswith(self.PROVIDER_PREFIX) else label.split("  (")[0]
        return name
