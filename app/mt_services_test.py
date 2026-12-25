"""AI setup: services, keys, model lists, old settings, the window.

Everything talks to a pretend server on this PC; nothing goes online and the
real settings file is never touched.
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mt_services as S
from mtengine import translate as T

ok = True


def check(name, cond, extra=""):
    global ok
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond else "   " + repr(extra)[:300]))
    ok = ok and bool(cond)


CFG, SEEN = {"key": "", "models": [], "script": []}, []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, headers=()):
        b = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(b)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def denied(self):
        if CFG["key"] and self.headers.get("Authorization") != "Bearer " + CFG["key"]:
            self.send(401, {"error": {"message": "wrong key " + str(self.headers.get("Authorization"))}})
            return True

    def do_GET(self):
        SEEN.append(("GET", self.path, self.headers.get("Authorization")))
        if CFG.get("redirect"):
            return self.send(302, {}, [("Location", CFG["redirect"])])
        if not self.denied():
            self.send(200, {"data": [{"id": m} for m in CFG["models"]]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(("POST", self.path, body))
        if not self.denied():
            code, reply = CFG["script"].pop(0) if CFG["script"] else (200, say("<|1|>Good morning, nice weather."))
            self.send(code, reply)


def say(text, finish="stop", **message):
    return {"choices": [{"message": {"content": text, **message}, "finish_reason": finish}]}


def server():
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return "http://127.0.0.1:%d/v1" % s.server_port


def fails(work):
    try:
        return "no error: %r" % (work(),)
    except S.ServiceError as e:
        return e


BASE = server()
me = {"name": "x", "kind": "openai", "base": BASE, "model": "m", "key": ""}

# ---- addresses and keys
check("this PC and the house are local; the internet is not",
      all(map(S.is_local_base, ("http://localhost:1/v1", "http://127.0.0.1/v1", "http://[::1]:1/v1",
                                "http://192.168.1.5:1/v1", "http://172.20.0.1/v1", "http://my-pc:1/v1")))
      and not any(map(S.is_local_base, ("https://api.openai.com/v1", "https://localhost.evil.com/v1",
                                        "https://x.com/?localhost", "", "http://["))))
check("pasted addresses are tidied",
      [S.clean_base(u) for u in ("https://api.x.ai/v1/chat/completions", "127.0.0.1:1234",
                                 "https://openrouter.ai/api/v1/", "api.groq.com/openai/v1")]
      == ["https://api.x.ai/v1", "http://127.0.0.1:1234/v1", "https://openrouter.ai/api/v1",
          "https://api.groq.com/openai/v1"])
check("a cloud service without a key is stopped", "needs an API key" in S.problem(
    dict(me, base="https://api.openai.com/v1")))
check("a key never goes over http to the internet", "https" in S.problem(
    dict(me, base="http://api.example.com/v1", key="k")))
check("a local one needs no key", S.problem(me) == "")
check("a bad address is a sentence, not a crash", "address" in S.problem(dict(me, base="http://[")))
check("every preset is known again when it is opened",
      all(S.preset_for({"base": p[1], "kind": "gemini" if p[1] == S.GEMINI_BASE else "openai"}) == l
          for l, p in S.PRESETS.items() if p[1])
      and S.preset_for({"base": "http://localhost:1234/v1"}).startswith("LM Studio"))
check("cloud addresses are all https", all(p[1].startswith("https://") for p in S.CLOUD.values()))

# ---- model lists
CFG["models"] = ["Zeta", "alpha-chat", "text-embedding-3", "whisper-1", "gpt-image-1", "gemma-3-12b-it"]
check("model list: sorted, only models that translate",
      S.list_models(me) == ["alpha-chat", "gemma-3-12b-it", "Zeta"], S.list_models(me))
CFG["models"] = ["nomic-embed"]
check("a list with nothing else is shown whole", S.list_models(me) == ["nomic-embed"])
CFG.update(key="right", models=["m"])
e = fails(lambda: S.list_models(me))
check("a program that wants a key says so", isinstance(e, S.KeyNeeded) and "needs an API key" in str(e), e)
e = fails(lambda: S.list_models(dict(me, key="sekret")))
check("a wrong key is told, never shown", isinstance(e, S.KeyNeeded) and "sekret" not in str(e), e)
check("the right key works", S.list_models(dict(me, key="right")) == ["m"])
SEEN.clear()
dead = "http://127.0.0.1:9/v1"
rows = S.find_local({"A": ("A", BASE), "B": ("B", dead)}, timeout=2)
check("find: sees what runs, what needs a key, what is off", [r[:2] for r in rows] == [("A", "key"), ("B", "off")], rows)
check("find sends no key", all(s[2] is None for s in SEEN), SEEN)
CFG.update(key="", redirect=BASE + "/elsewhere")
SEEN.clear()
fails(lambda: S.list_models(dict(me, key="sekret")))
check("a key does not follow a redirect", len(SEEN) == 1, SEEN)
CFG["redirect"] = None

# ---- translating
text, took = S.try_translation(me)
check("test button translates a line", text == "Good morning, nice weather.", text)
CFG["key"] = "right"
e = fails(lambda: S.try_translation(dict(me, key="sekret")))
check("test with a wrong key: an error without the key", "401" in str(e) and "sekret" not in str(e), e)
CFG["key"] = ""
check("server off: a clear sentence", "Cannot reach" in str(fails(lambda: S.try_translation(dict(me, base=dead)))))


def posts():
    return [s[2] for s in SEEN if s[0] == "POST"]


time_sleep, time.sleep = time.sleep, lambda s: None
t = T.CustomOpenAITranslator(key="test-key-123", base=BASE, model="m")
CFG["script"] = [(400, {"error": {"message": "Unsupported parameter: 'max_tokens'"}}),
                 (400, {"error": {"message": "'temperature' does not support 0.5"}}),
                 (200, say("<|1|>Hello there"))]
SEEN.clear()
r = t.translate(["おはよう"], "ENG")
check("a model that rejects two settings still translates", r == ["Hello there"] and len(posts()) == 3
      and "max_completion_tokens" in posts()[-1] and "temperature" not in posts()[-1], (r, posts()))
SEEN.clear()
t.translate(["またね"], "ENG")
check("the next page starts with what works", len(posts()) == 1 and "temperature" not in posts()[0], posts())
check("streaming is switched off", posts()[0]["stream"] is False)

for how, first in (("in its own field", say("", "length", reasoning_content="hmm")),
                   ("in the text", say("<think>hmm hmm", "length"))):
    t = T.CustomOpenAITranslator(key="test-key-123", base=BASE, model="m")
    CFG["script"] = [(200, first), (200, say("<|1|>Hello there"))]
    SEEN.clear()
    r = t.translate(["おはよう"], "ENG")
    check("thinking filled the reply (%s): asked again with room" % how, r == ["Hello there"]
          and [p["max_tokens"] for p in posts()] == [2048, 8192], (r, posts()))
t = T.CustomOpenAITranslator(key="test-key-123", base=BASE, model="m")
CFG["script"] = [(200, say("<|1|>Hello there", "length"))]
SEEN.clear()
r = t.translate(["おはよう"], "ENG")
check("a rambling model does not get more room", len(posts()) == 1, posts())
t = T.CustomOpenAITranslator(key="test-key-123", base=BASE, model="m")
CFG["script"] = [(200, say("<think>a</think><|1|>Hello there <think>b", "length")),
                 (400, {"error": {"message": "too long"}})]
r = t.translate(["おはよう"], "ENG")
check("more room refused: the first answer is kept", r == ["Hello there"], r)
check("thinking without its opening tag is removed", T._without_thinking("hmm</think><|1|>A") == "<|1|>A")
time.sleep = time_sleep

# ---- settings
check("the engine gets the service's own names",
      S.engine_env(me) == {"CUSTOM_OPENAI_API_KEY": "not-needed", "CUSTOM_OPENAI_API_BASE": BASE,
                           "CUSTOM_OPENAI_MODEL": "m"}
      and S.engine_env({"kind": "gemini", "key": "g", "model": "n"}) == {"GEMINI_API_KEY": "g", "GEMINI_MODEL": "n"})
P = "My AI:  "
old = {"translator": "Custom API  (Grok / LM Studio / any OpenAI-compatible)", "api_key": "K", "model": "grok-x",
       "base_url": "https://api.x.ai/v1", "gemini_key": "G", "gemini_model": "gem",
       "providers": [{"name": "Grok", "base": "http://localhost:1234/v1", "model": "q", "key": ""}, "junk"], "lang": "x"}
S.migrate(old, P)
check("old settings: nothing lost, nothing overwritten",
      [(p["name"], p["key"], p["model"]) for p in old["providers"]]
      == [("Grok", "", "q"), ("Grok 2", "K", "grok-x"), ("Gemini", "G", "gem")] and old["lang"] == "x", old)
check("old settings: the same AI stays chosen", old["translator"] == P + "Grok 2", old["translator"])
again = json.dumps(old)
check("old settings: moved only once", S.migrate(old, P) is False and json.dumps(old) == again)
new = {"translator": "Gemini  (your API key - great general)", "gemini_key": "", "api_key": "",
       "base_url": "https://api.x.ai/v1"}
S.migrate(new, P)
check("empty old settings make no entries", new["providers"] == [])

# ---- names without a name, letters with an outline
import mt_colours
import mt_context
check("the nameless hero gets one spelling", [mt_context.ring_names(t) for t in
      ("〇〇君はとっても", "ッＯＯ君に", "とＯＯが付き合い", "○○くん")]
      == ["OO-kunはとっても", "ッOO-kunに", "とOOが付き合い", "OO-kun"])
check("blanked-out words are left alone", all(mt_context.ring_names(t) == t for t in
      ("お〇〇こ", "お〇んこ", "ま○こ", "チＯコ", "ち〇こっ")))
from mtengine.read import _GRANDMA
check("grandma with a mark misread is still grandma",
      all(_GRANDMA.sub("おばあ", t) == "おばあちゃん" for t in ("おぼあちゃん", "おはあちゃん", "ははあちゃん", "おばあちゃん"))
      and _GRANDMA.sub("おばあ", "はぁあぁ、あちゃー") == "はぁあぁ、あちゃー")
W3, PINK = (255, 255, 255), (241, 12, 240)
BLACK = (4, 4, 4)
got = [tuple(int(v) for v in c) for c in mt_colours.main_colour([(BLACK, W3), (PINK, W3), (BLACK, W3)], [5, 9, 6])]
check("pink beside black is one of them, never purple", got == [BLACK, W3], got)
check("outlined letters: the outline is the ink", mt_colours.right_way_round(W3, PINK, W3) == (PINK, W3))
check("plain, and white on dark, stay as measured",
      mt_colours.right_way_round(PINK, W3, W3) == (PINK, W3)
      and mt_colours.right_way_round(W3, (20, 20, 20), (20, 20, 20)) == (W3, (20, 20, 20)))
import numpy as np
banner = np.zeros((40, 300, 3), np.uint8)
banner[12:28, 20:280:12] = 255
rimmed = np.full((40, 300, 3), 255, np.uint8)
for x_ in range(20, 280, 30):
    rimmed[8:32, x_:x_ + 24] = PINK
    rimmed[13:27, x_ + 6:x_ + 18] = 255
check("white letters on a thin black banner stay white", mt_colours.right_way_round(W3, (0, 0, 0), W3, banner) == (W3, (0, 0, 0)))
check("...and an outline is still the ink", mt_colours.right_way_round(W3, PINK, W3, rimmed) == (PINK, W3))

# ---- the window
try:
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
except Exception:
    root = None
    print("  (no screen here - window checks skipped)")
if root:
    import mt_aisetup as W
    PAL = {"card": "#111", "entry": "#222", "fg": "#eee", "accent": "#66f"}
    out = []
    W.messagebox.askyesno = lambda *a, **k: True

    def until(cond, seconds=8):
        end = time.time() + seconds
        while time.time() < end and not cond():
            root.update()
            time.sleep(0.01)
        return cond()

    CFG["models"] = ["only-one"]
    label = next(iter(S.LOCAL))
    real = S.LOCAL[label]
    S.LOCAL[label] = S.PRESETS[label] = (real[0], BASE, real[2], real[3])
    w = W.AISetup(root, [], lambda p, n: out.append((p, n)), PAL)
    w.found.selection_set(0)
    w._picked_found()
    check("click a program: address, name and its only model fill in",
          until(lambda: w.model.get() == "only-one") and w.base.get() == BASE and w.name.get() == real[0],
          (w.msg.get(), w.model.get()))
    w.test()
    check("the test shows the translation", until(lambda: "nice weather" in w.msg.get()), w.msg.get())
    w.save()
    check("save & use hands over the AI", out and out[-1][1] == real[0] and out[-1][0][0]["base"] == BASE, out)
    w = W.AISetup(root, out[-1][0], lambda p, n: out.append((p, n)), PAL, active=real[0])
    w.key.set("sekret")
    w.use_preset("OpenAI")
    check("changing the service empties the key", w.key.get() == "" and w.base.get().startswith("https://api.openai"))
    n = len(out)
    w.model.set("m")
    w.save()
    check("cloud without a key is not saved", len(out) == n and "API key" in w.msg.get(), w.msg.get())
    w.base.set(BASE)
    w.get_models()
    w.use_preset("Groq")
    end = time.time() + 1
    until(lambda: time.time() > end)
    check("a late answer for another service is ignored", not w.all_models and w.model.get() == "", w.all_models)
    w.use_preset("Gemini  (Google)")
    w.key.set("g"); w.model.set("n"); w.save()
    check("Gemini keeps its own way of talking", out[-1][0][0]["kind"] == "gemini", out[-1])
    w = W.AISetup(root, out[-1][0], lambda p, n: out.append((p, n)), PAL)
    w.delete()
    check("delete removes it", out[-1] == ([], None), out[-1])
    w.win.destroy()
    root.destroy()

print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
