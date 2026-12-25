"""Updates in seconds: only the files that changed, straight from GitHub.

The public repository has a manifest.json: the version, what is new, and the SHA-256 of every file
of the program (not of the models, Python and its packages: those are the "base"). The app asks for
it when it starts. If it is newer, a click fetches the files whose sum differs, each checked against
the manifest, into cache/update. Then the app closes, a helper puts them in place and opens it again.
Whatever goes wrong on the way, the files of before are put back.

A new base (a model, a package) cannot come this way: then the app says that the full download is needed.
Settings, word lists and pages are never in the manifest, so they are never touched.

    python mt_update.py --apply <stage> <pid>      the helper; asks Windows for permission when it needs it
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PARTS = ("app/", "fonts/", "licenses/", "Tools/", "docs/")            # and single files beside them
NEVER = re.compile(r"(^|/)(\.\.?|gui_settings\.json|_manual[^/]*|_preview_out|_perf\.json|glossary[^/]*|installed\.txt)(/|$)", re.I)


class UpdateProblem(Exception):
    """Said to the user as it is."""


def here(root=ROOT):
    """{"version": "1.0.0", "base": 1, "repo": "name/InkChange"} of this copy"""
    try:
        with open(os.path.join(root, "app", "version.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"version": "0", "base": 0, "repo": ""}


def number(version):
    return tuple(int(n) for n in re.findall(r"\d+", str(version))[:4])


def source_folder(root=ROOT):
    """The author's own folder: its changes must not be written over."""
    return os.path.exists(os.path.join(root, ".git"))


def _get(url, most):
    import requests
    try:
        r = requests.get(url, timeout=15, headers={"Cache-Control": "no-cache"})
    except requests.RequestException as e:
        raise UpdateProblem("GitHub could not be reached (%s)." % type(e).__name__) from None
    if r.status_code != 200:
        raise UpdateProblem("GitHub answered with error %d." % r.status_code)
    if len(r.content) > most:
        raise UpdateProblem("The answer from GitHub is not what it should be.")
    return r.content


def address(repo, ref, path):
    from urllib.parse import quote
    start = os.environ.get("MT_UPDATE_FROM") or "https://raw.githubusercontent.com"         # the tests have their own
    return "%s/%s/%s/%s" % (start.rstrip("/"), repo, ref, quote(path))


def allowed(path):
    return (isinstance(path, str) and "\\" not in path and ":" not in path and not path.startswith("/") and not NEVER.search(path)
            and (path.startswith(PARTS) or "/" not in path))


def look(root=ROOT):
    """-> None when this copy is up to date, else {"version", "notes", "full", "manifest"}"""
    mine = here(root)
    if not mine.get("repo"):
        return None
    try:
        new = json.loads(_get(address(mine["repo"], "main", "manifest.json"), 4 << 20).decode("utf-8"))
        files = new["files"]
        if number(new["version"]) <= number(mine["version"]):
            return None
    except (ValueError, KeyError, TypeError, AttributeError):
        raise UpdateProblem("The answer from GitHub is not what it should be.") from None
    if not all(allowed(p) and re.fullmatch(r"[0-9a-f]{64}", str(s)) for p, s in files.items()):
        raise UpdateProblem("The update holds something that does not belong in it. It is left alone.")
    return {"version": str(new["version"]), "notes": str(new.get("notes") or "")[:1500], "manifest": new,
            "full": int(new.get("base", 0)) != int(mine.get("base", 0)), "repo": mine["repo"]}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(news, shelf, progress=lambda done, of: None, root=ROOT):
    """The changed files -> the folder they wait in. Nothing of the program is touched yet."""
    stage = os.path.join(shelf, "cache", "update")
    shutil.rmtree(stage, ignore_errors=True)
    files = news["manifest"]["files"]
    todo = []
    for path, want in files.items():
        old = os.path.join(root, *path.split("/"))
        if not os.path.isfile(old) or sha(old) != want:
            todo.append(path)
    for n, path in enumerate(todo):
        progress(n, len(todo))
        data = _get(address(news["repo"], "v" + news["version"], path), 80 << 20)
        if hashlib.sha256(data).hexdigest() != files[path]:
            raise UpdateProblem("A file arrived damaged (%s). Nothing was changed. Please try again." % path)
        dst = os.path.join(stage, "new", *path.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(data)
    os.makedirs(stage, exist_ok=True)
    with open(os.path.join(stage, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(news["manifest"], f)
    progress(len(todo), len(todo))
    return stage, todo


def _old_manifest(root):
    try:
        with open(os.path.join(root, "app", "manifest.json"), encoding="utf-8") as f:
            return json.load(f)["files"]
    except (OSError, ValueError, KeyError):
        return {}


def put_in_place(stage, root=ROOT, sure=False):
    """new files in, files that are gone out; all or nothing
    sure: with Windows' permission nothing is believed that lay on the disk; the list comes from GitHub again"""
    with open(os.path.join(stage, "manifest.json"), encoding="utf-8") as f:
        new = json.load(f)
    if sure and look(root)["manifest"] != new:
        raise UpdateProblem("The update is not the one on GitHub.")
    files = new["files"]
    if not all(allowed(p) for p in files):
        raise UpdateProblem("The update holds something that does not belong in it.")
    coming = [p for p in files if os.path.isfile(os.path.join(stage, "new", *p.split("/")))]
    fresh = {}
    for p in coming:                                    # once more, and kept: it lay in a folder others can write to
        with open(os.path.join(stage, "new", *p.split("/")), "rb") as f:
            fresh[p] = f.read()
        if hashlib.sha256(fresh[p]).hexdigest() != files[p]:
            raise UpdateProblem("A file of the update was changed while it waited.")
    leaving = [p for p in _old_manifest(root) if p not in files and allowed(p)]
    # beside the program and not in the stage: what is put back must not have been in other hands
    safe = os.path.join(root, "app", "_before_update")
    shutil.rmtree(safe, ignore_errors=True)
    done = []
    try:
        for p in coming + leaving:
            old, kept = os.path.join(root, *p.split("/")), os.path.join(safe, *p.split("/"))
            there = os.path.isfile(old)
            if there:
                os.makedirs(os.path.dirname(kept), exist_ok=True)
                shutil.copy2(old, kept)
            done.append((old, kept if there else None))
            if p in files:
                os.makedirs(os.path.dirname(old), exist_ok=True)
                with open(old + ".new", "wb") as f:
                    f.write(fresh[p])
                os.replace(old + ".new", old)
            elif there:
                os.remove(old)
        with open(os.path.join(root, "app", "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(new, f)
        wrong = [p for p, s in files.items() if not os.path.isfile(os.path.join(root, *p.split("/"))) or sha(os.path.join(root, *p.split("/"))) != s]
        if wrong:
            raise UpdateProblem("After the update %s was not right." % wrong[0])
        # the new program must at least start: read by Python, every file of it
        test = subprocess.run([sys.executable, "-X", "utf8", "-c", "import manga_gui, mt_screens"], cwd=os.path.join(root, "app"),
                              capture_output=True, text=True, timeout=120, creationflags=0x08000000 if os.name == "nt" else 0)
        if test.returncode:
            raise UpdateProblem("The new version does not start (%s)." % (test.stderr.strip().splitlines() or ["?"])[-1][:160])
    except BaseException:
        for old, kept in reversed(done):
            try:
                if kept:
                    shutil.copyfile(kept, old + ".new")
                    os.replace(old + ".new", old)
                elif os.path.isfile(old):
                    os.remove(old)
            except OSError:
                pass
        raise
    finally:
        shutil.rmtree(safe, ignore_errors=True)
    return new["version"], len(coming) + len(leaving)


# -- the helper ---------------------------------------------------------------------------

def start_helper(stage):
    """Called by the app just before it closes."""
    copy = os.path.join(stage, "helper.py")             # its own file may be among the new ones
    shutil.copyfile(os.path.abspath(__file__), copy)
    subprocess.Popen([sys.executable, "-X", "utf8", copy, "--apply", stage, str(os.getpid()), ROOT], cwd=os.path.dirname(stage),
                     creationflags=0x08000000 | 0x00000008 if os.name == "nt" else 0, close_fds=True)


def _gone(pid, most=60):
    """Wait until that program has ended."""
    if os.name != "nt":
        return True
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype, k.OpenProcess.argtypes = wintypes.HANDLE, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.WaitForSingleObject.argtypes, k.CloseHandle.argtypes = [wintypes.HANDLE, wintypes.DWORD], [wintypes.HANDLE]
    h = k.OpenProcess(0x00100000, False, pid)
    if not h:
        return True
    over = k.WaitForSingleObject(h, most * 1000) == 0
    k.CloseHandle(h)
    return over


def _writable(root):
    probe = os.path.join(root, "app", ".write-%d" % os.getpid())
    try:
        with open(probe, "w"):
            pass
        os.remove(probe)
        return True
    except OSError:
        return False


def _as_admin(args):
    """The same helper with Windows' permission (the blue question). -> its exit code, None if refused"""
    import ctypes
    from ctypes import wintypes

    class Info(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("fMask", ctypes.c_ulong), ("hwnd", wintypes.HWND), ("lpVerb", wintypes.LPCWSTR),
                    ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR), ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int),
                    ("hInstApp", wintypes.HINSTANCE), ("lpIDList", ctypes.c_void_p), ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
                    ("dwHotKey", wintypes.DWORD), ("hIcon", wintypes.HANDLE), ("hProcess", wintypes.HANDLE)]
    s, k = ctypes.WinDLL("shell32", use_last_error=True), ctypes.WinDLL("kernel32")
    s.ShellExecuteExW.argtypes, s.ShellExecuteExW.restype = [ctypes.POINTER(Info)], wintypes.BOOL
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    i = Info(cbSize=ctypes.sizeof(Info), fMask=0x40, lpVerb="runas", lpFile=sys.executable, lpParameters=subprocess.list2cmdline(args), nShow=0)
    if not s.ShellExecuteExW(ctypes.byref(i)) or not i.hProcess:
        return None
    k.WaitForSingleObject(i.hProcess, 300000)
    code = wintypes.DWORD()
    k.GetExitCodeProcess(i.hProcess, ctypes.byref(code))
    return code.value


def _say(stage, **what):
    with open(os.path.join(stage, "result.json"), "w", encoding="utf-8") as f:
        json.dump(what, f)


def result(shelf):
    """What the last update came to, once: {"ok", "version", "why"} or None"""
    p = os.path.join(shelf, "cache", "update", "result.json")
    try:
        with open(p, encoding="utf-8") as f:
            got = json.load(f)
    except (OSError, ValueError):
        return None
    shutil.rmtree(os.path.dirname(p), ignore_errors=True)
    return got


def helper(stage, pid, root, again=True):
    try:
        if not _gone(pid):
            raise UpdateProblem("InkChange did not close.")
        time.sleep(0.5)
        if _writable(root):
            version, n = put_in_place(stage, root)
            _say(stage, ok=True, version=version, files=n)
        else:
            code = _as_admin(["-X", "utf8", os.path.join(root, "app", "mt_update.py"), "--files", stage, root])
            if code is None:
                raise UpdateProblem("Windows was not given permission.")
            if not os.path.isfile(os.path.join(stage, "result.json")):
                raise UpdateProblem("The files could not be put in place.")
    except Exception as e:                              # noqa: BLE001 - told when the app opens again
        _say(stage, ok=False, why=str(e) or type(e).__name__)
    if again:
        exe = os.path.join(root, "venv", "Scripts", "pythonw.exe")
        subprocess.Popen([exe, os.path.join(root, "app", "manga_gui.py")], cwd=root, close_fds=True)


if __name__ == "__main__":
    what, a = sys.argv[1], sys.argv[2:]
    if what == "--apply":
        helper(a[0], int(a[1]), a[2], again="--stay" not in a)
    elif what == "--files":                             # with Windows' permission
        try:
            version_, n_ = put_in_place(a[0], a[1], sure=True)
            subprocess.run([sys.executable, "-m", "compileall", "-q", "app"], cwd=a[1], creationflags=0x08000000 if os.name == "nt" else 0)
            _say(a[0], ok=True, version=version_, files=n_)
        except Exception as e:                          # noqa: BLE001
            _say(a[0], ok=False, why=str(e) or type(e).__name__)
            raise SystemExit(1)
