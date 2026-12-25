"""Where the app keeps what it writes.

In its own folder, as long as it is a copy that somebody unpacked somewhere (it can then be moved
with everything in it). Installed by the installer it may lie in C:\\Program Files, where Windows
lets no program write: then settings, word lists and the cache go to the user's own folder
(%LOCALAPPDATA%\\InkChange) and finished pages to Documents, or beside it when OneDrive has taken
Documents over: finished pages must not go to a cloud by themselves. The installer leaves the file
"installed.txt" beside the app folder; that is how the two are told apart.
"""
from __future__ import annotations

import os

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(APP_DIR)
INSTALLED = os.path.isfile(os.path.join(ROOT, "installed.txt"))


def _documents():
    """The user's Documents folder, wherever Windows has it (OneDrive moves it)."""
    try:
        import ctypes
        from ctypes import wintypes

        class Guid(ctypes.Structure):
            _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]
        docs = Guid(0xFDD39AD0, 0x238F, 0x46AF, (ctypes.c_ubyte * 8)(0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7))
        f = ctypes.windll.shell32.SHGetKnownFolderPath
        f.argtypes = [ctypes.POINTER(Guid), wintypes.DWORD, wintypes.HANDLE, ctypes.POINTER(ctypes.c_wchar_p)]
        out = ctypes.c_wchar_p()
        if f(ctypes.byref(docs), 0, None, ctypes.byref(out)) == 0 and out.value:
            return out.value
    except Exception:                                # noqa: BLE001 - then the usual place
        pass
    return os.path.join(os.path.expanduser("~"), "Documents")


def in_onedrive(folder):
    """Is it uploaded by OneDrive? Windows often puts Documents there without asking."""
    here = os.path.normcase(os.path.abspath(folder))
    for name in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        top = os.environ.get(name)
        if top and (here + os.sep).startswith(os.path.normcase(os.path.abspath(top)).rstrip(os.sep) + os.sep):
            return True
    return any(part.startswith("onedrive") for part in here.lower().replace("/", os.sep).split(os.sep))


def pages_folder(documents, home=None):
    """Where finished pages go unless the user says otherwise."""
    return os.path.join((home or os.path.expanduser("~")) if in_onedrive(documents) else documents, "InkChange")


BEFORE = None                                        # where 1.0.0 saved, if that was in OneDrive
if INSTALLED or os.environ.get("MT_DATA"):
    DATA = os.environ.get("MT_DATA") or os.path.join(
        os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local"), "InkChange")
    PRIVATE, SHELF, OUTPUT = DATA, DATA, pages_folder(_documents())
    if in_onedrive(_documents()):
        BEFORE = os.path.join(_documents(), "InkChange")
    os.makedirs(DATA, exist_ok=True)
else:
    DATA = ROOT
    PRIVATE = APP_DIR                                # settings, word lists, the wording of the last book
    SHELF = ROOT                                     # cache, erased pages, models fetched later
    OUTPUT = os.path.join(ROOT, "output")


def can_write(folder):
    """Asked by doing it: Windows' own answer (os.access) is wrong for Program Files."""
    try:
        os.makedirs(folder, exist_ok=True)
        probe = os.path.join(folder, ".write-%d" % os.getpid())
        with open(probe, "w"):
            pass
        os.remove(probe)
        return True
    except OSError:
        return False
