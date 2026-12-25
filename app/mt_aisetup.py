"""The "AI setup" window: every AI besides the built-in one, in one place.

    AISetup(root, providers, on_save, palette, centre, target, active)

on_save(providers, selected_name_or_None) is called after every change; the
window itself stores nothing. All knowledge about services is in
mt_services.py. Slow work runs in threads that only put their result in a
queue; the window picks it up, and drops results for a form that has changed
since (`_ticket`).
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
import webbrowser
from tkinter import messagebox, ttk

import mt_services as S

STATES = {"ready": "running", "key": "running, needs its key",
          "empty": "running, no model loaded", "off": "not running"}
MEMORY_NOTE = ("A model on this PC shares the graphics card with the app. A big one can slow "
               "the pages down or run out of memory.")


class AISetup:
    def __init__(self, root, providers, on_save, palette, centre=None, target=None,
                 active=None, win=None):
        self.providers = [dict(p) for p in providers]
        self.on_save, self.target = on_save, target or (lambda: "ENG")
        self.index = None              # which saved AI the form shows; None = a new one
        self.kind = "openai"
        self.all_models = []
        self._ticket = 0
        self._saved_form = None
        self._results = queue.Queue()

        self.win = win = win or tk.Toplevel(root)          # a tab of the app's window, or a window
        win.title("AI Setup")
        win.configure(bg=palette["card"])
        win.resizable(False, False)
        try:
            win.transient(root)
            win.grab_set()
        except tk.TclError:
            pass
        win.protocol("WM_DELETE_WINDOW", self.close)
        frm = ttk.Frame(win, padding=16)
        frm.pack(fill="both", expand=True)

        def listbox(parent, **kw):
            return tk.Listbox(parent, exportselection=False, bg=palette["entry"],
                              fg=palette["fg"], selectbackground=palette["accent"],
                              selectforeground=palette.get("on_accent", "#ffffff"), highlightthickness=0,
                              relief="flat", **kw)

        # ---- left: what is set up, and what runs on this PC
        left = ttk.Frame(frm)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 18))
        ttk.Label(left, text="Your AIs").pack(anchor="w")
        self.lst = listbox(left, height=7, width=36)
        self.lst.pack(fill="x", pady=(2, 4))
        self.lst.bind("<<ListboxSelect>>", self._picked)
        row = ttk.Frame(left)
        row.pack(fill="x")
        ttk.Button(row, text="New", command=self.new).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Delete", command=self.delete).pack(
            side="left", expand=True, fill="x", padx=(4, 0))
        ttk.Label(left, text="AI Programs on This PC").pack(anchor="w", pady=(16, 0))
        self.found = listbox(left, height=len(S.LOCAL), width=36)
        self.found.pack(fill="x", pady=(2, 4))
        self.found.bind("<<ListboxSelect>>", self._picked_found)
        self.b_find = ttk.Button(left, text="Find Running Programs", command=self.find)
        self.b_find.pack(fill="x")
        self._found_labels = list(S.LOCAL)
        for label in S.LOCAL:
            self.found.insert("end", S.LOCAL[label][0])

        # ---- right: the form
        right = ttk.Frame(frm)
        right.grid(row=0, column=1, sticky="n")
        right.columnconfigure(0, weight=1)
        self.preset, self.name, self.base, self.key, self.model = (
            tk.StringVar(win) for _ in range(5))
        self.help, self.msg = tk.StringVar(win), tk.StringVar(win)

        def label(r, text):
            ttk.Label(right, text=text).grid(row=r, column=0, columnspan=2, sticky="w")

        label(0, "Service")
        cb = ttk.Combobox(right, textvariable=self.preset, values=list(S.PRESETS),
                          state="readonly", width=48, height=len(S.PRESETS))
        cb.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        cb.bind("<<ComboboxSelected>>", lambda _e: self.use_preset(self.preset.get()))
        ttk.Label(right, textvariable=self.help, wraplength=400, justify="left").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(0, 8))
        label(3, "Address")
        self.e_base = ttk.Entry(right, textvariable=self.base)
        self.e_base.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        label(5, "API Key")
        ttk.Entry(right, textvariable=self.key, show="*").grid(row=6, column=0, sticky="ew",
                                                               pady=(0, 8))
        self.b_key = ttk.Button(right, text="Get a Key…", command=self._key_page)
        self.b_key.grid(row=6, column=1, sticky="ew", padx=(6, 0), pady=(0, 8))
        label(7, "Model  (choose, or type part of the name)")
        self.cb_model = ttk.Combobox(right, textvariable=self.model, height=18)
        self.cb_model.grid(row=8, column=0, sticky="ew", pady=(0, 8))
        self.cb_model.bind("<KeyRelease>", self._filter)
        self.b_models = ttk.Button(right, text="Get List", command=self.get_models)
        self.b_models.grid(row=8, column=1, sticky="ew", padx=(6, 0), pady=(0, 8))
        label(9, "Name in the Translator List")
        ttk.Entry(right, textvariable=self.name).grid(row=10, column=0, columnspan=2,
                                                      sticky="ew", pady=(0, 8))
        ttk.Label(right, textvariable=self.msg, wraplength=400, justify="left").grid(
            row=11, column=0, columnspan=2, sticky="w", pady=(2, 8))
        ttk.Label(right, wraplength=400, justify="left", text=(
            "Keys stay in this app's folder (gui_settings.json, readable text) and go only "
            "to the address above.")).grid(row=12, column=0, columnspan=2, sticky="w")

        row = ttk.Frame(frm)
        row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(14, 0))
        self.b_test = ttk.Button(row, text="Test Translation", command=self.test)
        self.b_test.pack(side="left")
        ttk.Button(row, text="Close", command=self.close).pack(side="right")
        ttk.Button(row, text="Save & Use", style="Accent.TButton", command=self.save).pack(
            side="right", padx=6)

        for var in (self.base, self.key):      # a list belongs to one address and key
            var.trace_add("write", lambda *_: self._changed())
        self._show_list()
        names = [p["name"] for p in self.providers]
        if active in names:
            self.show(names.index(active))
        elif names:
            self.show(0)
        else:
            self.new()
        self._poll()
        if centre:
            centre(win)

    # ---- background work ---------------------------------------------------
    def _run(self, work, done):
        """work() in a thread; done(result, error) here if the form is the same."""
        ticket = self._ticket

        def go():
            try:
                self._results.put((ticket, done, work(), None))
            except Exception as error:
                known = isinstance(error, S.ServiceError)
                self._results.put((ticket, done, None, str(error) if known else
                                   "Something went wrong (%s)." % type(error).__name__))
        threading.Thread(target=go, daemon=True).start()

    def _poll(self):
        try:
            if not self.win.winfo_exists():
                return
        except tk.TclError:
            return
        while True:
            try:
                ticket, done, result, error = self._results.get_nowait()
            except queue.Empty:
                break
            if ticket is None or ticket == self._ticket:
                done(result, error)
        self.win.after(80, self._poll)

    def _changed(self):
        self._ticket += 1
        self.all_models = []
        self.cb_model.configure(values=[])
        for b in (self.b_models, self.b_test):
            b.configure(state="normal")

    # ---- the form ----------------------------------------------------------
    def form(self):
        base = self.base.get().strip()
        if self.kind != "gemini":
            base = S.clean_base(base)
        return {"name": self.name.get().strip(), "kind": self.kind, "base": base,
                "model": self.model.get().strip(), "key": self.key.get().strip()}

    def _dirty(self):
        if self.index is None:         # looking around in the list loses nothing
            return bool(self.key.get().strip())
        return self._saved_form is not None and self.form() != self._saved_form

    def _may_leave(self):
        return not self._dirty() or messagebox.askyesno(
            "Not saved", "Leave without saving what you changed?", parent=self.win)

    def _fill(self, service, index):
        self.index = index
        label = S.preset_for(service)
        self.kind = S.kind_of(service)
        self.preset.set(label)
        self.base.set(service.get("base", ""))
        self.key.set(service.get("key", ""))
        self.model.set(service.get("model", ""))
        self.name.set(service.get("name", ""))
        self._describe(label)
        self._saved_form = self.form()

    def _describe(self, label):
        _name, base, where, note = S.PRESETS[label]
        self._key_url = where if where.startswith("https://") else ""
        self.b_key.configure(state="normal" if self._key_url else "disabled")
        self.e_base.configure(state="readonly" if self.kind == "gemini" else "normal")
        if label in S.LOCAL:
            text = " ".join(filter(None, (where, note, MEMORY_NOTE)))
        elif label in S.CLOUD:
            text = "Runs on the internet: the text of your pages is sent there."
        else:
            text = "Any service or program with an OpenAI-compatible address."
        self.help.set(text)
        self.msg.set("")

    def new(self):
        if not self._may_leave():
            return self._show_list()
        self.lst.selection_clear(0, "end")
        self._fill({"name": "", "base": "", "model": "", "key": ""}, None)
        self.preset.set("")
        self.help.set("Choose a service, or find the AI programs that run on this PC.")

    def show(self, index):
        self._fill(self.providers[index], index)
        self._show_list()

    def use_preset(self, label):
        name, base, _where, _note = S.PRESETS[label]
        self.preset.set(label)
        self.kind = "gemini" if base == S.GEMINI_BASE else "openai"
        self.base.set(base)
        self.key.set("")               # never carry a key over to another service
        self.model.set("")
        taken = {p["name"] for i, p in enumerate(self.providers) if i != self.index}
        self.name.set(S.free_name(name, taken))
        self._describe(label)

    def _key_page(self):
        if self._key_url:
            webbrowser.open(self._key_url)

    # ---- the two lists -----------------------------------------------------
    def _show_list(self):
        self.lst.delete(0, "end")
        for p in self.providers:
            self.lst.insert("end", "%s  -  %s" % (p["name"], p.get("model") or "no model"))
        if self.index is not None and self.index < len(self.providers):
            self.lst.selection_set(self.index)

    def _picked(self, _event=None):
        sel = self.lst.curselection()
        if not sel or sel[0] == self.index:
            return
        if self._may_leave():
            self.show(sel[0])
        else:
            self._show_list()

    def delete(self):
        if self.index is None:
            return
        name = self.providers[self.index]["name"]
        if not messagebox.askyesno("Delete", "Remove '%s' and its key from the app?" % name,
                                   parent=self.win):
            return
        del self.providers[self.index]
        self.on_save([dict(p) for p in self.providers], None)
        self.index, self._saved_form = None, None
        if self.providers:
            self.show(0)
        else:
            self._show_list()
            self.new()

    def find(self):
        self.b_find.configure(state="disabled", text="Looking…")
        def done(rows, error):
            self.b_find.configure(state="normal", text="Find Running Programs")
            self.found.delete(0, "end")
            for label, state, _models in rows or []:
                self.found.insert("end", "%s  -  %s" % (S.LOCAL[label][0], STATES[state]))
            if error:
                self.msg.set(error)
            elif all(state == "off" for _l, state, _m in rows):
                self.msg.set("Nothing answered. Start the program and its server first: click "
                             "it in the list to see how.")
        ticket, self._ticket = self._ticket, None   # wanted whatever the form shows
        try:
            self._run(S.find_local, done)
        finally:
            self._ticket = ticket

    def _picked_found(self, _event=None):
        sel = self.found.curselection()
        if not sel:
            return
        label = self._found_labels[sel[0]]
        self.found.selection_clear(0, "end")
        base = S.LOCAL[label][1]
        for i, p in enumerate(self.providers):
            if S.preset_for(p) == label:
                if i != self.index and self._may_leave():
                    self.show(i)
                return
        if not self._may_leave():
            return
        self._fill({"name": "", "base": base, "model": "", "key": ""}, None)
        self._show_list()
        self.use_preset(label)
        self.get_models()

    # ---- models ------------------------------------------------------------
    def get_models(self):
        form = self.form()
        # a program on this PC says itself whether it wants a key
        why = S.problem(form, need_model=False)
        if why:
            self.msg.set(why)
            return
        self.b_models.configure(state="disabled")
        self.msg.set("Asking for the models…")

        def done(names, error):
            self.b_models.configure(state="normal")
            if error:
                self.msg.set(error)
                return
            self.all_models = names
            self.cb_model.configure(values=names)
            if len(names) == 1 and not self.model.get().strip():
                self.model.set(names[0])
            self.msg.set("%d model%s to choose from." % (len(names), "" if len(names) == 1 else "s")
                         if names else "It runs, but has no model. Load or download one there.")
        self._run(lambda: S.list_models(form), done)

    def _filter(self, event=None):
        if event is not None and event.keysym in ("Up", "Down", "Return", "Escape", "Tab"):
            return
        words = self.model.get().lower().split()
        self.cb_model.configure(values=[m for m in self.all_models
                                        if all(w in m.lower() for w in words)])

    # ---- test, save, close -------------------------------------------------
    def test(self):
        form = self.form()
        why = S.problem(form)
        if why:
            self.msg.set(why)
            return
        self.b_test.configure(state="disabled")
        self.msg.set("Translating one line…" + ("  (the model may have to load first)"
                                                if S.is_local_base(form["base"]) else ""))
        target = self.target()

        def done(result, error):
            self.b_test.configure(state="normal")
            self.msg.set("Failed: " + error[:300] if error else
                         "It works  (%.1f s)\n%s\n→  %s" % (result[1], S.TEST_LINE,
                                                            result[0][:200]))
        self._run(lambda: S.try_translation(form, target), done)

    def save(self):
        form = self.form()
        others = {p["name"] for i, p in enumerate(self.providers) if i != self.index}
        why = S.problem(form)
        if not why and not form["name"]:
            why = "Give it a name."
        if not why and form["name"] in others:
            why = "There is already one called '%s'." % form["name"]
        if why:
            self.msg.set(why)
            return
        if self.index is None:
            self.providers.append(form)
        else:
            self.providers[self.index] = form
        self.on_save([dict(p) for p in self.providers], form["name"])
        self.win.destroy()

    def close(self):
        if self._may_leave():
            self.win.destroy()
