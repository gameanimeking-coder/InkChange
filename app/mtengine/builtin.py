"""
mtengine.builtin  -  the translator inside the app
==================================================
Gemma 4 E4B (uncensored build by HauhauCS), run by llama.cpp on the graphics
card through Vulkan. One fixed model: anyone who wants to choose models uses
LM Studio. Chosen by the user after a test on 8 unseen pages (2026-12-21):
wrong meanings in 5 of 87 lines; Hy-MT3 1.8B had 13, Gemma 4 E2B 22.

  Server      starts llama-server on a free local port, only while a run is
              going; Windows ends it together with the engine, whatever happens
  send        the whole page in one request; the answer is JSON with exactly
              one entry per bubble (enforced by llama.cpp)
  What it is told and how its answers are checked is the same for every AI:
  mtengine/exchange.py.
  find_model  uses a copy LM Studio already has instead of a second one
  download    for everyone else: 5.4 GB, checked, can be continued
"""
from __future__ import annotations

import mt_trouble
import ctypes
import json
import logging
import os
import re
import socket
import subprocess
import tempfile
import threading
import time
from ctypes import wintypes

import requests

from .exchange import ADDRESS, ADULT, ENGLISH, PROMPT, Exchange, _only_dots, _torn          # noqa: F401 (tests)
from .paths import _SEARCH, ROOT, model

logger = logging.getLogger("translate")

MODEL_FILE = "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf"
MODEL_REPO = "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive"
MODEL_URL = "https://huggingface.co/%s/resolve/main/%s" % (MODEL_REPO, MODEL_FILE)
MODEL_SIZE = 5369246688
MODEL_SHA256 = "05146429870f4ec4c16882f44bec29c51e4797463ad7080044a5c748cabb2486"
VRAM_MB = 3700              # what the model needs while it is loaded
# The built-in translators to choose from (user, 2026-12-28: "make it so I can switch the default model"). One at a time is
# loaded, never two. The window says which one with MT_BUILTIN_MODEL.
_QWEN = "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive"
MODELS = {
    "gemma": dict(name="Gemma 4 E4B", file=MODEL_FILE, repo=MODEL_REPO, size=MODEL_SIZE, card="3.5", sha256=MODEL_SHA256),
    "qwen": dict(name="Qwen3.5 4B", file=_QWEN + "-Q6_K.gguf", repo="HauhauCS/" + _QWEN, size=3464055136, card="4",
                 sha256="ba93c21300854075ab42655bc30dca82c7c6c958f511d1ec9ea2b3e750b4b75f"),
}
DEFAULT = "gemma"
LINES_AT_ONCE = 20          # longer pages are sent in parts

class BuiltinError(Exception):
    pass


def server_path():
    return os.path.join(ROOT, "runtime", "llama", "llama-server.exe")


def chosen(which=None):
    """Which of MODELS is to be used: the one asked for, else the window's choice, else the default."""
    which = which or os.environ.get("MT_BUILTIN_MODEL", "").strip().lower()
    return which if which in MODELS else DEFAULT


def find_model(which=None):
    """The model file: the app's own copy, else one LM Studio already has."""
    m = MODELS[chosen(which)]
    own = model("translator", m["file"])
    home = os.path.expanduser("~")
    folders = [os.path.join(home, ".lmstudio", "models"), os.path.join(home, ".cache", "lm-studio", "models")]
    try:
        with open(os.path.join(home, ".lmstudio", "settings.json"), encoding="utf-8") as f:
            folders.insert(0, json.load(f).get("downloadsFolder") or folders[0])
    except (OSError, ValueError, AttributeError):
        pass
    for path in [own] + [os.path.join(f, *m["repo"].split("/"), m["file"]) for f in folders]:
        if os.path.isfile(path) and os.path.getsize(path) == m["size"]:
            return path
    return ""


def here():
    """The built-in models that are on this PC."""
    return [k for k in MODELS if find_model(k)]


def own_files(which):
    """The app's own copies of a model, a half fetched one too. Never one of LM Studio's."""
    names = [MODELS[which]["file"], MODELS[which]["file"] + ".part"]
    return [p for p in (os.path.join(base, "translator", n) for base in _SEARCH for n in names) if os.path.isfile(p)]


def delete(which):
    """Takes a model off this PC. -> the files that are still there; none: done. An app in Program Files may not
    delete there: then Windows asks the user for leave."""
    locked = []
    for path in own_files(which):
        for _ in range(10):                          # the program that had it open is just ending
            try:
                os.remove(path)
                break
            except PermissionError:
                time.sleep(0.2)
            except OSError:
                break
        if os.path.isfile(path):
            locked.append(path)
    if locked and os.name == "nt" and not all(os.access(os.path.dirname(p), os.W_OK) and _may_write(os.path.dirname(p)) for p in locked):
        ask = ctypes.WinDLL("shell32").ShellExecuteW
        ask.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_int]
        ask.restype = ctypes.c_void_p
        if (ask(None, "runas", os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "cmd.exe"),
                "/d /c del /q " + " ".join('"%s"' % p for p in locked), None, 0) or 0) > 32:
            for _ in range(50):
                if not any(map(os.path.isfile, locked)):
                    break
                time.sleep(0.2)
    return own_files(which)


def _may_write(folder):
    import mt_home
    return mt_home.can_write(folder)


def from_setup():
    """-> (model, mark): what was ticked in the installer. The mark is new with every installation that fetched one."""
    try:
        with open(model("translator", "choice.txt"), encoding="utf-8-sig") as f:
            mark = f.read(200).strip()
        return (mark.split() or [""])[0].lower(), mark
    except (OSError, ValueError):
        return "", ""


def download(progress=None, stopped=None, which=None):
    """Fetch the model into models\\translator. progress(done, total) in bytes;
    stopped() -> True ends it, and the next call goes on where it was."""
    import hashlib
    import mt_home
    m = MODELS[chosen(which)]
    size, url = m["size"], "https://huggingface.co/%s/resolve/main/%s" % (m["repo"], m["file"])
    folder = os.path.join(ROOT, "models", "translator")
    if not mt_home.can_write(folder):                # installed in Program Files
        folder = os.path.join(mt_home.SHELF, "models", "translator")
        os.makedirs(folder, exist_ok=True)
    target, part = os.path.join(folder, m["file"]), os.path.join(folder, m["file"] + ".part")
    have = os.path.getsize(part) if os.path.isfile(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    if have < size:
        head = {"Range": "bytes=%d-" % have} if have else {}
        try:
            with requests.get(url, headers=head, stream=True, timeout=60) as r:
                if r.status_code not in (200, 206):
                    raise BuiltinError("The download page answered with error %d." % r.status_code)
                if have and r.status_code == 200:         # it cannot continue: from the start
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    for block in r.iter_content(4 << 20):
                        f.write(block)
                        have += len(block)
                        if progress:
                            progress(have, size)
                        if stopped and stopped():
                            return False
        except requests.RequestException as e:
            raise BuiltinError("The download was interrupted (%s). Try again - it goes on where "
                               "it stopped." % type(e).__name__) from None
        except OSError as e:
            raise BuiltinError("The file could not be saved: %s" % e) from None
    h = hashlib.sha256()
    with open(part, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    if h.hexdigest() != m["sha256"]:
        os.remove(part)
        raise BuiltinError("The downloaded file is damaged and was removed. Please try again.")
    os.replace(part, target)
    return True


def missing(which=None):
    """What is not there yet: 'model', 'program' or ''."""
    if not os.path.isfile(server_path()):
        return "program"
    return "" if find_model(which) else "model"


# The server ---------------------------------------------------------------------

def _end_with_us(process):
    """Put the server in a Windows job that is closed with this process, so
    it can never be left behind holding graphics memory (Stop, a crash, the
    app being closed)."""
    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("flags", wintypes.DWORD),
                    ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD),
                    ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("m", ctypes.c_size_t * 4)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k.CreateJobObjectW(None, None)
    info = Extended()
    info.basic.flags = 0x2000                                  # KILL_ON_JOB_CLOSE
    ok = (job and k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
          and k.AssignProcessToJobObject(job, int(process._handle)))
    if not ok:
        logger.warning("The translator could not be tied to the app (error %d).",
                       ctypes.get_last_error())
    return job                                                 # keep it: closing it ends the server


def _one_card():
    """With several cards llama.cpp takes them all, or none we know of: name ours (mt_cards.py)."""
    env = dict(os.environ)
    try:
        import mt_cards
        card = mt_cards.best()
        if card and len(mt_cards.cards()) > 1 and "GGML_VK_VISIBLE_DEVICES" not in env:
            env["GGML_VK_VISIBLE_DEVICES"] = str(card["index"])
    except Exception as e:                             # noqa: BLE001 - then as llama.cpp likes
        logger.warning("The graphics cards could not be read (%s)", e)
    if env.get("MT_GPU_LIKE") == "old":
        env.update(GGML_VK_DISABLE_F16="1", GGML_VK_DISABLE_COOPMAT="1", GGML_VK_DISABLE_COOPMAT2="1", GGML_VK_DISABLE_BFLOAT16="1",
                   GGML_VK_DISABLE_INTEGER_DOT_PRODUCT="1", GGML_VK_FORCE_MAX_BUFFER_SIZE=str(1 << 30), GGML_VK_FORCE_MAX_ALLOCATION_SIZE=str(1 << 30))
    return env


def give_back(process):
    """The model's word tables lie in the RAM as a loan from the file on the disk, 3.7 GB, though each word needs one line of
    them. Windows takes them back when it is asked to: it goes on with less than 0.1 GB, as fast and with the same words
    (2026-12-28, user: fix its memory). What is needed again comes from the disk by itself."""
    if os.name != "nt":
        return False
    try:
        kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel.OpenProcess.argtypes, kernel.OpenProcess.restype = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        psapi.EmptyWorkingSet.argtypes, psapi.EmptyWorkingSet.restype = [wintypes.HANDLE], wintypes.BOOL
        handle = kernel.OpenProcess(0x0500, False, process.pid)              # ask about it, and set its limits
        if not handle:
            return False
        done = bool(psapi.EmptyWorkingSet(handle))
        kernel.CloseHandle(handle)
        return done
    except Exception:
        mt_trouble.note()
        return False


class Server:
    def __init__(self):
        self.process = self._job = self._log = None
        self.url = self.which = ""
        self._one = threading.RLock()                # it may be started ahead, while the page is still being read

    def start(self):
        with self._one:
            self._start()

    def _start(self):
        which = chosen()
        if self.process is not None and self.process.poll() is None and self.which == which:
            return
        self.stop()                                  # the other one goes first: never two in the memory
        self.which, name, path = which, MODELS[which]["name"], find_model(which)
        gone = missing()
        if gone:
            raise BuiltinError("The built-in translator's %s is missing. Choose the translator again "
                               "in the app to download it." % gone if gone == "model" else
                               "The built-in translator's program is missing (%s)." % server_path())
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = "http://127.0.0.1:%d" % port
        cpu = os.environ.get("MT_GPU_BACKEND", "").lower() == "cpu"
        self._log = tempfile.TemporaryFile()
        began = time.time()
        logger.info("Built-in translator is loading: %s", name)
        self.process = subprocess.Popen(
            [server_path(), "-m", path, "-ngl", "0" if cpu else "99", "-c", "6144",
             "-np", "1", "--host", "127.0.0.1", "--port", str(port), "--jinja", "--reasoning-budget", "0", "--no-webui",
             "--cache-ram", "0"],              # else it keeps up to 8 GB of old questions
            stdin=subprocess.DEVNULL, stdout=self._log, stderr=self._log, env=_one_card(),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._job = _end_with_us(self.process)
        while time.time() - began < 120:
            if self.process.poll() is not None:
                break
            try:
                if requests.get(self.url + "/health", timeout=2).status_code == 200:
                    has = self._has()
                    if has != MODELS[which]["file"]:         # asked of the program itself, not taken for granted
                        self.stop()
                        raise BuiltinError("The built-in translator loaded %s instead of %s." % (has or "nothing known", name))
                    logger.info("Built-in translator ready: %s (%.0f s)", name, time.time() - began)
                    give_back(self.process)
                    return
            except requests.RequestException:
                pass
            time.sleep(0.2)
        why = self._last_lines()
        self.stop()
        raise BuiltinError("The built-in translator could not start - the graphics card may be "
                           "full. Close other AI programs and try again. [%s]" % why)

    def _has(self):
        """The file the program says it has loaded."""
        return os.path.basename(str(requests.get(self.url + "/props", timeout=5).json().get("model_path") or ""))

    def _last_lines(self):
        try:
            self._log.seek(0)
            text = self._log.read().decode("utf-8", "replace")
            bad = [x.strip() for x in text.splitlines() if re.search(r"(?i)error|failed|unable", x)]
            return (bad or text.splitlines() or ["no message"])[-1][:200]
        except (OSError, ValueError):
            return "no message"

    def stop(self):
        p, self.process = self.process, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
        if self._job:
            ctypes.WinDLL("kernel32").CloseHandle(wintypes.HANDLE(self._job))
        if self._log:
            self._log.close()
        self._job = self._log = None

    def ask(self, system, text, keys=(), most=2048):
        """One question, the same answer every time. keys: the answer must be
        JSON with exactly these entries, in this order."""
        body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
                "temperature": 0, "top_k": 1, "max_tokens": most, "seed": 1}
        if keys:
            names = list(keys)
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "page", "strict": True, "schema": {
                    "type": "object", "properties": {n: {"type": "string"} for n in names},
                    "required": names, "additionalProperties": False}}}
        for attempt in (1, 2):
            self.start()
            try:
                r = requests.post(self.url + "/v1/chat/completions", json=body, timeout=120)
                if r.status_code != 200:
                    raise BuiltinError("The built-in translator answered with an error: "
                                       + r.text[:200])
                return r.json()["choices"][0]["message"].get("content") or ""
            except requests.RequestException as e:
                self.stop()                        # it died or hangs: once more, fresh
                if attempt == 2:
                    raise BuiltinError("The built-in translator stopped answering (%s)."
                                       % type(e).__name__) from None


# Translating --------------------------------------------------------------------

def _slot(i, line):
    """The name of line i's place in the answer: its number and the line itself. With the
    number alone the model lost count: of 89 lines 7 stood in a neighbour's bubble and 4
    lost a part; none this way. Not shortened: it then translates only what the name shows
    (2026-12-23)."""
    return "%d %s" % (i + 1, re.sub(r'[\\"\x00-\x1f]', "", line))


class BuiltinModel(Exchange):
    at_once = LINES_AT_ONCE

    def __init__(self, server=None):
        super().__init__()
        self.server = server or Server()

    def close(self):
        self.server.stop()

    def start_ahead(self):
        """In a thread, while a page is read. What goes wrong here is said when its turn comes."""
        try:
            self.server.start()
        except Exception:                                    # noqa: BLE001
            mt_trouble.note()
            pass

    @staticmethod
    def prompt(language, adult=True):
        from .translate import _DEFAULT_SAMPLES
        sample = ("Example:\n%s\nis translated as\n%s\n" % _DEFAULT_SAMPLES["English"]
                  if language == "English" else "")
        return (PROMPT + ("" if language != "English" else ENGLISH if adult else ADDRESS)).replace("{to_lang}", language) + sample

    def send(self, lines, language, note, most):
        slots = [_slot(i, x) for i, x in enumerate(lines)]
        answer = self.server.ask(
            self.prompt(language, self.adult or bool(ADULT.search("\n".join(lines)))), note + "\n".join("<|%d|>%s" % (i + 1, x) for i, x in enumerate(lines))
            + '\n\nAnswer as JSON. Each key is the number and the Japanese piece itself; its value is '
              'the complete translation of exactly that piece: {"%s": "...", ...}' % slots[0], keys=slots, most=most)
        try:
            data = json.loads(answer)
            return [" ".join(str(data[n]).split()) for n in slots]
        except (ValueError, KeyError, TypeError):
            return None

    def facts(self, head, text, keys, most):
        try:
            data = json.loads(self.server.ask(head, text + "\n".join(keys), keys=keys, most=most))
            return data if isinstance(data, dict) else {}
        except ValueError:
            return {}
