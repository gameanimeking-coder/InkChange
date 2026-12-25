"""How the window looks: colours, letters and the few controls everything is made of.

Tk's own buttons and lists look like Windows 95, so these are drawn: round corners by PIL (four
times too large, then shrunk, so that they are smooth), the words by Tk (sharp at any scaling).
All of them work with the keyboard: Tab goes on, Space or Enter presses.
"""
from __future__ import annotations

import os
import tkinter as tk
import tkinter.font as tkfont

try:
    from PIL import Image, ImageDraw, ImageTk
except ImportError:                                  # the window opens without pictures
    Image = None

# Each theme: ground, card, field, line, words, quiet words, accent, words on the accent. The rest is
# mixed from these, so a new theme is one line. contrast() below checks that all can be read.
_THEMES = {
    "dark": ("Studio", "#15171a", "#1d2024", "#282c33", "#343a42", "#eceff1", "#a6afb8", "#5cb8e4", "#0a1920"),
    "light": ("Paper", "#f2f4f4", "#ffffff", "#eef1f2", "#cdd4d7", "#1b1f22", "#566067", "#12719f", "#ffffff"),
    "ink": ("Ink", "#000000", "#0d0d0d", "#1a1a1a", "#333333", "#ffffff", "#b4b4b4", "#ffd22e", "#1a1500"),
    "night": ("Night", "#101626", "#182036", "#222c47", "#31405f", "#e9eefb", "#a3b0cf", "#8fb4ff", "#0a1430"),
    "forest": ("Forest", "#121815", "#1a231e", "#25312a", "#35463c", "#e8f0ea", "#a3b5a9", "#7fd19b", "#08200f"),
    "sakura": ("Sakura", "#fbf1f3", "#ffffff", "#f8e9ed", "#e6cdd4", "#2b1a20", "#745a63", "#b3315f", "#ffffff"),
    "sepia": ("Old Book", "#f0e7d5", "#faf4e6", "#ece1cb", "#d3c4a6", "#2c2318", "#695a45", "#8c4a1c", "#ffffff"),
}
LIKE_WINDOWS = "Like Windows"


def _mix(a, b, k):
    a, b = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b))
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * k) for x, y in zip(a, b))


def _palette(ground, card, field, line, words, quiet, accent, on_accent):
    dark = int(ground[1:3], 16) < 128
    return {"bg": ground, "card": card, "entry": field, "border": line, "fg": words, "muted": quiet, "accent": accent,
            "on_accent": on_accent, "panel": _mix(field, words, 0.07), "header": _mix(ground, "#000000", 0.3 if dark else 0.05),
            "sel": _mix(card, accent, 0.28 if dark else 0.2), "hover": _mix(accent, "#ffffff" if dark else "#000000", 0.18),
            "log_bg": _mix(ground, "#000000", 0.2) if dark else card, "log_fg": words, "canvas": ground,
            "bad": "#ff8f84" if dark else "#b3261e"}


PALETTES = {key: _palette(*t[1:]) for key, t in _THEMES.items()}
THEMES = {t[0]: key for key, t in _THEMES.items()}               # the name in the list -> its key


def contrast(a, b):
    """1 = the same, 21 = black on white; 4.5 is what small text needs."""
    def light(c):
        v = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    x, y = sorted((light(a), light(b)), reverse=True)
    return (x + 0.05) / (y + 0.05)


def windows_theme():
    """"dark" or "light", as Windows is set for apps."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            return "light" if winreg.QueryValueEx(k, "AppsUseLightTheme")[0] else "dark"
    except (ImportError, OSError):
        return "dark"


class Look:
    """Colours, fonts and scaling in one place; every control gets it."""

    def __init__(self, root, theme="dark", size=11, scale=1.0):
        self.root, self.p, self.scale = root, PALETTES.get(theme, PALETTES["dark"]), scale
        self.pics = {}
        for name, more, bold in (("body", 0, 0), ("small", -1, 0), ("strong", 0, 1), ("lead", 3, 0), ("head", 9, 1), ("huge", 34, 1)):
            args = dict(family="Segoe UI Semibold" if bold else "Segoe UI", size=size + more)
            try:
                f = tkfont.nametofont("MT" + name)
                f.configure(**args)
            except tk.TclError:
                f = tkfont.Font(root, name="MT" + name, **args)
            f.delete_font = False                    # else it goes with the Look that made it, and the next one has none
            setattr(self, name, f)

    def px(self, n):
        return int(round(n * self.scale))

    def shape(self, w, h, r, fill, line=None, width=0):
        """A round-cornered box as a picture (kept, so a hover costs nothing)."""
        key = (w, h, r, fill, line, width)
        if key not in self.pics:
            z = 4
            im = Image.new("RGBA", (w * z, h * z), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.rounded_rectangle((0, 0, w * z - 1, h * z - 1), r * z, fill=line or fill)
            if line:
                k = max(1, width) * z
                d.rounded_rectangle((k, k, w * z - 1 - k, h * z - 1 - k), max(0, r * z - k), fill=fill)
            if len(self.pics) > 400:
                self.pics.clear()
            self.pics[key] = ImageTk.PhotoImage(im.resize((w, h), Image.LANCZOS), master=self.root)
        return self.pics[key]

    def logo(self, height):
        """The app's name as Tools/dev/logo/brush.py paints it; one for dark, one for light."""
        dark = contrast(self.p["header"], "#ffffff") > contrast(self.p["header"], "#000000")
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "look", "logo_%s.png" % ("dark" if dark else "light"))
        with Image.open(path) as im:
            return ImageTk.PhotoImage(im.resize((round(im.width * height / im.height), height), Image.LANCZOS), master=self.root)


class _Drawn(tk.Canvas):
    """What the drawn controls share: size, hover, focus, keyboard."""

    def __init__(self, parent, look, w, h, bg=None):
        self.look = look
        super().__init__(parent, width=w, height=h, bg=bg or parent["bg"], highlightthickness=0, bd=0, takefocus=1, cursor="hand2")
        self._w0, self._h0, self._over, self._off = w, h, False, False
        self.bind("<Configure>", lambda _e: self.paint())
        self.bind("<Enter>", lambda _e: self._hover(True))
        self.bind("<Leave>", lambda _e: self._hover(False))
        self.bind("<FocusIn>", lambda _e: self.paint())
        self.bind("<FocusOut>", lambda _e: self.paint())
        self.bind("<ButtonRelease-1>", self._up)
        for k in ("<space>", "<Return>"):
            self.bind(k, lambda _e: (self.invoke(), "break")[1])

    def _hover(self, on):
        self._over = on
        self.paint()

    def _up(self, e):
        if 0 <= e.x < self.winfo_width() and 0 <= e.y < self.winfo_height():
            self.invoke()

    def size(self):
        w, h = self.winfo_width(), self.winfo_height()
        return (w, h) if w > 2 else (self._w0, self._h0)

    def focused(self):
        try:
            return self.focus_get() is self
        except KeyError:                             # a Tk menu has the focus
            return False

    def invoke(self):
        pass

    def paint(self):
        pass


class Button(_Drawn):
    """kind: "main" (one on a page), "plain", "quiet" (words only)."""

    def __init__(self, parent, look, text, command=None, kind="plain", font=None, pad=(18, 9), radius=8, state=None):
        self.text, self.command, self.kind = text, command, kind
        self.font, self.pad, self.radius = font or (look.strong if kind == "main" else look.body), pad, radius
        super().__init__(parent, look, *self._fit(look))
        self.paint()

    def _fit(self, look):
        return (self.font.measure(self.text) + 2 * look.px(self.pad[0]), self.font.metrics("linespace") + 2 * look.px(self.pad[1]))

    def configure(self, cnf=None, **kw):
        changed = False
        for k in ("text", "command", "state"):
            if k in kw:
                v = kw.pop(k)
                changed = True
                if k == "state":
                    self._off = str(v) == "disabled"
                    super().configure(cursor="arrow" if self._off else "hand2")
                else:
                    setattr(self, k, v)
                    if k == "text":
                        self._w0, self._h0 = self._fit(self.look)
                        super().configure(width=self._w0, height=self._h0)
        got = super().configure(cnf, **kw) if (cnf or kw or not changed) else None
        if changed:
            self.paint()
        return got
    config = configure

    def invoke(self):
        if not self._off and self.command:
            return self.command()

    def paint(self):
        p, (w, h) = self.look.p, self.size()
        self.delete("all")
        main = self.kind == "main"
        fill = (p["hover"] if self._over else p["accent"]) if main else (p["sel"] if self._over else p["panel"])
        ink = p["on_accent"] if main else p["fg"]
        if self.kind == "quiet":
            fill, ink = (p["panel"] if self._over else None), p["accent"]
        if self._off:
            fill, ink = (None if self.kind == "quiet" else p["entry"]), p["muted"]
        line = p["fg"] if self.focused() else None
        if fill or line:
            self.create_image(0, 0, anchor="nw", image=self.look.shape(w, h, self.look.px(self.radius), fill or self["bg"], line, 2))
        self.create_text(w // 2, h // 2, text=self.text, fill=ink, font=self.font)


def _round_corners(win):
    """Windows 11 rounds a window's corners when asked; older ones leave them square."""
    try:
        import ctypes
        from ctypes import wintypes
        f = ctypes.windll.dwmapi.DwmSetWindowAttribute
        f.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        two = ctypes.c_int(2)                        # DWMWCP_ROUND
        f(int(win.wm_frame(), 16), 33, ctypes.byref(two), 4)
    except Exception:                                # noqa: BLE001 - only looks
        pass


class Popup(tk.Toplevel):
    """The list that opens under a field: round like everything else, which Tk's own menu is not.
    rows: (words, command, chosen) or None for a line. Mouse, arrow keys, Enter, Escape."""

    def __init__(self, by, look, rows, width=0):
        super().__init__(by, bg=look.p["border"])
        self.withdraw()
        self.overrideredirect(True)
        self.look, self.rows, self.at, self.by = look, rows, None, by
        px, f = look.px, look.body
        self.row, self.gap = f.metrics("linespace") + 2 * px(8), px(11)
        w = max([width, px(150)] + [f.measure(r[0]) + px(64) for r in rows if r])
        h = sum(self.row if r else self.gap for r in rows) + 2 * px(6)
        self.c = tk.Canvas(self, width=w - 2, height=h - 2, bg=look.p["entry"], highlightthickness=0, bd=0, cursor="hand2")
        self.c.pack(padx=1, pady=1)
        top = by.winfo_toplevel()
        x, y, up = by.winfo_rootx(), by.winfo_rooty() + by.winfo_height() + px(4), by.winfo_rooty() - h - px(4)
        if y + h > top.winfo_rooty() + top.winfo_height() and up >= top.winfo_rooty():
            y = up
        x = max(top.winfo_rootx() + px(4), min(x, top.winfo_rootx() + top.winfo_width() - w - px(4)))
        self.geometry("%dx%d+%d+%d" % (w, h, x, y))
        self.at = next((i for i, r in enumerate(rows) if r and r[2]), None)
        self._paint()
        self.update_idletasks()
        _round_corners(self)
        self.deiconify()
        self.lift()
        try:
            self.attributes("-topmost", True)
            self.grab_set()                          # a click beside it comes here, too
        except tk.TclError:
            pass
        self.focus_force()
        self.c.bind("<Motion>", lambda e: self._over(self._row_at(e.y)))
        self.bind("<Button-1>", self._click)
        self.bind("<Escape>", lambda _e: self.shut())
        self.bind("<Return>", lambda _e: self.take(self.at))
        self.bind("<space>", lambda _e: self.take(self.at))
        self.bind("<Down>", lambda _e: self._step(1))
        self.bind("<Up>", lambda _e: self._step(-1))
        self.bind("<FocusOut>", lambda _e: self.after(80, self._left))

    def _left(self):
        try:
            if self.winfo_exists() and self.focus_get() is None:
                self.shut()
        except (KeyError, tk.TclError):
            pass

    def _row_at(self, y):
        top = self.look.px(6)
        for i, r in enumerate(self.rows):
            h = self.row if r else self.gap
            if top <= y < top + h:
                return i if r else None
            top += h
        return None

    def _over(self, i):
        if i != self.at:
            self.at = i
            self._paint()

    def _step(self, d):
        n = len(self.rows)
        i = -1 if self.at is None and d > 0 else (self.at if self.at is not None else n)
        for _ in range(n):
            i = (i + d) % n
            if self.rows[i]:
                break
        self._over(i)

    def _click(self, e):
        x, y = e.x_root - self.winfo_rootx(), e.y_root - self.winfo_rooty()
        if 0 <= x < self.winfo_width() and 0 <= y < self.winfo_height():
            self.take(self._row_at(y))
        else:
            self.shut()

    def take(self, i):
        if i is not None and self.rows[i]:
            command = self.rows[i][1]
            self.shut()
            command()

    def shut(self):
        if self.winfo_exists():
            self.grab_release()
            self.destroy()
            if self.by.winfo_exists():
                self.by.focus_set()

    def _paint(self):
        c, p, px, f = self.c, self.look.p, self.look.px, self.look.body
        c.delete("all")
        w, y = int(c["width"]), px(6)
        for i, r in enumerate(self.rows):
            if not r:
                c.create_line(px(12), y + self.gap // 2, w - px(12), y + self.gap // 2, fill=p["border"])
                y += self.gap
                continue
            if i == self.at:
                c.create_image(px(5), y, anchor="nw", image=self.look.shape(w - 2 * px(5), self.row, px(7), p["accent"]))
            ink = p["on_accent"] if i == self.at else p["fg"]
            if r[2]:
                m, x = y + self.row // 2, px(17)
                c.create_line(x, m, x + px(4), m + px(4), x + px(11), m - px(5), fill=ink if i == self.at else p["accent"], width=max(2, px(2)), capstyle="round")
            c.create_text(px(38), y + self.row // 2, anchor="w", text=r[0], fill=ink, font=f)
            y += self.row


class Pick(_Drawn):
    """A choice from a list: what it is about (small), what is chosen, and a menu on a click."""

    def __init__(self, parent, look, caption, var, values, shown=None, extra=(), width=230, on_change=None, bg=None):
        self.caption, self.var, self.values, self.shown = caption, var, values, shown or plain
        self.extra, self.on_change = extra, on_change
        h = look.body.metrics("linespace") + (look.small.metrics("linespace") if caption else 0) + 2 * look.px(8)
        super().__init__(parent, look, look.px(width), h, bg)
        self._trace = var.trace_add("write", lambda *_a: self.winfo_exists() and self.paint())
        self.bind("<Destroy>", self._gone)
        for k in ("<Down>", "<Up>"):
            self.bind(k, lambda e: (self._step(1 if e.keysym == "Down" else -1), "break")[1])

    def _gone(self, _e):
        try:
            self.var.trace_remove("write", self._trace)
        except (tk.TclError, ValueError):
            pass

    def list(self):
        return list(self.values() if callable(self.values) else self.values)

    def choose(self, v):
        self.var.set(v)
        if self.on_change:
            self.on_change()

    def _step(self, d):
        have = self.list()
        if have:
            at = have.index(self.var.get()) if self.var.get() in have else 0
            self.choose(have[max(0, min(len(have) - 1, at + d))])

    def invoke(self):
        now = self.var.get()
        rows = [(self.shown(v), lambda v=v: self.choose(v), v == now) for v in self.list()]
        if self.extra:
            rows += ([None] if rows else []) + [(label, command, False) for label, command in self.extra]
        self.menu = Popup(self, self.look, rows, self.winfo_width())

    def paint(self):
        p, (w, h), px = self.look.p, self.size(), self.look.px
        self.delete("all")
        fill = p["sel"] if self._over else p["entry"]
        self.create_image(0, 0, anchor="nw", image=self.look.shape(
            w, h, px(8), fill, p["fg"] if self.focused() else p["border"], 2 if self.focused() else 1))
        y = px(8)
        if self.caption:
            self.create_text(px(14), y, anchor="nw", text=self.caption, fill=p["muted"], font=self.look.small)
            y += self.look.small.metrics("linespace")
        self.create_text(px(14), y, anchor="nw", text=short(self.shown(self.var.get()), self.look.body, w - px(44)),
                         fill=p["fg"], font=self.look.body)
        x, m, k = w - px(20), h // 2, px(4)
        self.create_line(x - k, m - k // 2, x, m + k // 2, x + k, m - k // 2, fill=p["muted"], width=max(1, px(2)), capstyle="round", joinstyle="round")


class Switch(_Drawn):
    """On or off, with what it does beside it."""

    def __init__(self, parent, look, text, var, note="", width=560, on_change=None):
        self.text, self.var, self.note, self.on_change = text, var, note, on_change
        self._wrap = look.px(width - 80)
        lines = 0
        if note:
            probe = tk.Label(parent, text=note, font=look.small, wraplength=self._wrap, justify="left")
            lines = probe.winfo_reqheight()
            probe.destroy()
        super().__init__(parent, look, look.px(width), look.body.metrics("linespace") + lines + 2 * look.px(9))
        self._trace = var.trace_add("write", lambda *_a: self.winfo_exists() and self.paint())
        self.bind("<Destroy>", lambda _e: Pick._gone(self, _e))

    def invoke(self):
        self.var.set(not self.var.get())
        if self.on_change:
            self.on_change()

    def paint(self):
        p, (w, h), px = self.look.p, self.size(), self.look.px
        self.delete("all")
        on, tw, th = bool(self.var.get()), px(42), px(24)
        y = px(9)
        self.create_image(0, y - px(1), anchor="nw", image=self.look.shape(
            tw, th, th // 2, p["accent"] if on else p["panel"], p["fg"] if self.focused() else (None if on else p["border"]), 2 if self.focused() else 1))
        k = th - px(8)
        self.create_image(tw - k - px(4) if on else px(4), y - px(1) + px(4), anchor="nw",
                          image=self.look.shape(k, k, k // 2, p["on_accent"] if on else p["muted"]))
        self.create_text(tw + px(14), y, anchor="nw", text=self.text, fill=p["fg"], font=self.look.body)
        if self.note:
            self.create_text(tw + px(14), y + self.look.body.metrics("linespace"), anchor="nw", text=self.note, width=self._wrap,
                             fill=p["muted"], font=self.look.small)


class Slide(_Drawn):
    """A value between two ends; `show` writes it."""

    def __init__(self, parent, look, var, low, high, show, step=0.05, width=360):
        self.var, self.low, self.high, self.show, self.step = var, low, high, show, step
        super().__init__(parent, look, look.px(width), look.px(34))
        self.bind("<ButtonPress-1>", self._to)
        self.bind("<B1-Motion>", self._to)
        self.bind("<Left>", lambda _e: (self._set(self._now() - step), "break")[1])
        self.bind("<Right>", lambda _e: (self._set(self._now() + step), "break")[1])
        self._trace = var.trace_add("write", lambda *_a: self.winfo_exists() and self.paint())
        self.bind("<Destroy>", lambda _e: Pick._gone(self, _e))

    def _now(self):
        try:
            return float(self.var.get())
        except (tk.TclError, ValueError):
            return self.low

    def _set(self, v):
        v = max(self.low, min(self.high, round(v / self.step) * self.step))
        self.var.set(round(v, 4) if isinstance(self.var, tk.DoubleVar) else int(round(v)))

    def _room(self):
        px = self.look.px
        return px(10), self.size()[0] - px(76)

    def _to(self, e):
        self.focus_set()
        a, b = self._room()
        self._set(self.low + (self.high - self.low) * (e.x - a) / max(1, b - a))

    def _up(self, e):
        pass

    def paint(self):
        p, (w, h), px = self.look.p, self.size(), self.look.px
        self.delete("all")
        a, b = self._room()
        x = a + (b - a) * (max(self.low, min(self.high, self._now())) - self.low) / (self.high - self.low)
        self.create_line(a, h // 2, b, h // 2, fill=p["panel"], width=px(6), capstyle="round")
        self.create_line(a, h // 2, x, h // 2, fill=p["accent"], width=px(6), capstyle="round")
        k = px(18)
        self.create_image(int(x), h // 2, image=self.look.shape(k, k, k // 2, p["fg"], p["accent"] if self.focused() else None, 3))
        self.create_text(w - px(4), h // 2, anchor="e", text=self.show(self._now()), fill=p["fg"], font=self.look.body)


class Bar(tk.Canvas):
    """How far it is. config(value=, maximum=) like Tk's own."""

    def __init__(self, parent, look, height=14):
        self.look, self.value, self.maximum = look, 0.0, 1.0
        super().__init__(parent, height=look.px(height), bg=parent["bg"], highlightthickness=0, bd=0)
        self.bind("<Configure>", lambda _e: self.paint())

    def __getitem__(self, k):
        return getattr(self, k) if k in ("value", "maximum") else super().__getitem__(k)

    def configure(self, cnf=None, **kw):
        mine = {k: kw.pop(k) for k in ("value", "maximum") if k in kw}
        for k, v in mine.items():
            setattr(self, k, float(v))
        got = super().configure(cnf, **kw) if (cnf or kw or not mine) else None
        if mine:
            self.paint()
        return got
    config = configure

    def paint(self):
        w, h, p = self.winfo_width(), self.winfo_height(), self.look.p
        self.delete("all")
        if w < 10:
            return
        self.create_image(0, 0, anchor="nw", image=self.look.shape(w, h, h // 2, p["panel"]))
        x = int(w * max(0.0, min(1.0, self.value / (self.maximum or 1))))
        if x > 0:
            self.create_image(0, 0, anchor="nw", image=self.look.shape(max(h, x), h, h // 2, p["accent"]))


class Slim(tk.Canvas):
    """A thin scrollbar that is only there when it is needed."""

    def __init__(self, parent, look, command):
        self.look, self.command, self.at = look, command, (0.0, 1.0)
        super().__init__(parent, width=look.px(10), bg=parent["bg"], highlightthickness=0, bd=0)
        self.bind("<Configure>", lambda _e: self.paint())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._move)

    def set(self, a, b):
        self.at = (float(a), float(b))
        self.paint()

    def _press(self, e):
        a, b = self.at
        y = e.y / max(1, self.winfo_height())
        self._grab = y - a if a <= y <= b else (b - a) / 2
        self._move(e)

    def _move(self, e):
        self.command("moveto", max(0.0, e.y / max(1, self.winfo_height()) - self._grab))

    def paint(self):
        self.delete("all")
        a, b = self.at
        w, h = self.winfo_width(), self.winfo_height()
        if b - a >= 0.999 or h < 20:
            return
        y, k = int(a * h), max(self.look.px(30), int((b - a) * h))
        self.create_image(self.look.px(2), min(y, h - k), anchor="nw", image=self.look.shape(max(4, w - self.look.px(4)), k, self.look.px(3), self.look.p["border"]))


class Scroll(tk.Frame):
    """Room that scrolls when it is too small; put things into .inside"""

    def __init__(self, parent, look, bg=None):
        bg = bg or parent["bg"]
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.slim = Slim(self, look, self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.slim.set)
        self.slim.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inside = tk.Frame(self.canvas, bg=bg)
        self._id = self.canvas.create_window(0, 0, window=self.inside, anchor="nw")
        self.inside.bind("<Configure>", self._fit)
        self.canvas.bind("<Configure>", self._fit)
        wheel_for(self, self.canvas)

    def _fit(self, _e=None):
        c = self.canvas
        c.itemconfigure(self._id, width=c.winfo_width())
        c.configure(scrollregion=(0, 0, c.winfo_width(), max(self.inside.winfo_reqheight(), c.winfo_height())))


def wheel_for(area, canvas, units=60):
    """The mouse wheel moves what the mouse is over."""
    def turn(e):
        if canvas.winfo_exists() and canvas.yview() != (0.0, 1.0):
            canvas.yview_scroll(int(-e.delta / 120 * 2), "units")
        return "break"
    canvas.configure(yscrollincrement=units // 2)
    area.bind("<Enter>", lambda _e: area.bind_all("<MouseWheel>", turn))
    area.bind("<Leave>", lambda _e: area.unbind_all("<MouseWheel>"))


def plain(label):
    """"Compact  (more breathing room)" -> "Compact (more breathing room)" """
    return " ".join(str(label).split())


def short(text, font, room):
    if font.measure(text) <= room:
        return text
    while text and font.measure(text + "\u2026") > room:
        text = text[:-1]
    return text.rstrip() + "\u2026"


def two_lines(text, font, room):
    """A book's title on at most two lines."""
    if font.measure(text) <= room:
        return text
    n = len(text)
    while n > 1 and font.measure(text[:n]) > room:
        n -= 1
    gap = text.rfind(" ", 0, n + 1)
    n = gap if gap > n // 2 else n
    return text[:n].rstrip() + "\n" + short(text[n:].strip(), font, room)
