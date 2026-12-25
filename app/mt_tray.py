"""The icon beside the clock: the app goes on working there when its window is closed.

Plain Windows calls, no extra package. A hidden window in a thread of its own gets the clicks and
puts them into the app's queue ("__TRAY__", "open" or "quit"), so Tk is only touched by the app.
The same hidden window tells a second start of the app that one is running (wake).
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
from ctypes import wintypes

WM_APP, WM_DESTROY, WM_CLOSE, WM_LBUTTONUP, WM_RBUTTONUP, WM_CONTEXTMENU = 0x8000, 0x0002, 0x0010, 0x0202, 0x0205, 0x007B
BALLOON_CLICK = 0x0405                               # NIN_BALLOONUSERCLICK
ICON_EVENT, WAKE = WM_APP + 1, WM_APP + 2
ADD, MODIFY, DELETE = 0, 1, 2


def _name():
    """The same for every copy, installed or unpacked: only one runs at a time (user, 2026-12-26).
    Two would share the graphics card and both be slow. MT_TRAY_NAME is for the tests."""
    return os.environ.get("MT_TRAY_NAME") or "InkChangeOnlyOne"


class _Data(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("hWnd", wintypes.HWND), ("uID", wintypes.UINT), ("uFlags", wintypes.UINT),
                ("uCallbackMessage", wintypes.UINT), ("hIcon", wintypes.HICON), ("szTip", wintypes.WCHAR * 128),
                ("dwState", wintypes.DWORD), ("dwStateMask", wintypes.DWORD), ("szInfo", wintypes.WCHAR * 256),
                ("uVersion", wintypes.UINT), ("szInfoTitle", wintypes.WCHAR * 64), ("dwInfoFlags", wintypes.DWORD),
                ("guidItem", ctypes.c_byte * 16), ("hBalloonIcon", wintypes.HICON)]


if sys.platform == "win32":
    LRESULT = ctypes.c_ssize_t
    _PROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

    class _Class(ctypes.Structure):
        _fields_ = [("style", wintypes.UINT), ("lpfnWndProc", _PROC), ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                    ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON), ("hCursor", wintypes.HANDLE),
                    ("hbrBackground", wintypes.HANDLE), ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR)]

    _u, _k, _s = (ctypes.WinDLL(n, use_last_error=True) for n in ("user32", "kernel32", "shell32"))
    for lib, name, back, args in (                   # 64 bit: every handle needs its type said
            (_k, "GetModuleHandleW", wintypes.HMODULE, [wintypes.LPCWSTR]),
            (_u, "RegisterClassW", wintypes.ATOM, [ctypes.POINTER(_Class)]),
            (_u, "CreateWindowExW", wintypes.HWND, [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD] + [ctypes.c_int] * 4
             + [wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]),
            (_u, "DefWindowProcW", LRESULT, [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]),
            (_u, "DestroyWindow", wintypes.BOOL, [wintypes.HWND]),
            (_u, "PostMessageW", wintypes.BOOL, [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]),
            (_u, "FindWindowW", wintypes.HWND, [wintypes.LPCWSTR, wintypes.LPCWSTR]),
            (_u, "GetMessageW", ctypes.c_int, [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]),
            (_u, "TranslateMessage", wintypes.BOOL, [ctypes.POINTER(wintypes.MSG)]),
            (_u, "DispatchMessageW", LRESULT, [ctypes.POINTER(wintypes.MSG)]),
            (_u, "PostQuitMessage", None, [ctypes.c_int]),
            (_u, "RegisterWindowMessageW", wintypes.UINT, [wintypes.LPCWSTR]),
            (_u, "LoadImageW", wintypes.HANDLE, [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT, ctypes.c_int, ctypes.c_int, wintypes.UINT]),
            (_u, "CreatePopupMenu", wintypes.HMENU, []), (_u, "DestroyMenu", wintypes.BOOL, [wintypes.HMENU]),
            (_u, "AppendMenuW", wintypes.BOOL, [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]),
            (_u, "TrackPopupMenu", wintypes.BOOL, [wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.LPVOID]),
            (_u, "GetCursorPos", wintypes.BOOL, [ctypes.POINTER(wintypes.POINT)]),
            (_u, "SetForegroundWindow", wintypes.BOOL, [wintypes.HWND]), (_u, "AllowSetForegroundWindow", wintypes.BOOL, [wintypes.DWORD]),
            (_s, "Shell_NotifyIconW", wintypes.BOOL, [wintypes.DWORD, ctypes.POINTER(_Data)])):
        f = getattr(lib, name)
        f.restype, f.argtypes = back, args


def wake():
    """A second start: the one that runs comes to the front. -> True if there is one"""
    if sys.platform != "win32":
        return False
    hwnd = _u.FindWindowW(_name(), None)
    if not hwnd:
        return False
    _u.AllowSetForegroundWindow(0xFFFFFFFF)
    return bool(_u.PostMessageW(hwnd, WAKE, 0, 0))


class Tray:
    def __init__(self, out, icon):
        """out(what) gets "open" or "quit" (from another thread: put it into a queue)"""
        self.out, self.icon, self.hwnd, self.shown, self.tip = out, icon, None, False, "InkChange"
        self._ready = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()
        self._ready.wait(5)

    def _loop(self):
        try:
            me = _k.GetModuleHandleW(None)
            self._proc = _PROC(self._on)             # must live as long as the window
            c = _Class(lpfnWndProc=self._proc, hInstance=me, lpszClassName=_name())
            _u.RegisterClassW(ctypes.byref(c))
            self._again = _u.RegisterWindowMessageW("TaskbarCreated")
            self._pic = _u.LoadImageW(None, self.icon, 1, 0, 0, 0x10 | 0x40)          # from a file, usual size
            self.hwnd = _u.CreateWindowExW(0, _name(), "InkChange", 0, 0, 0, 0, 0, None, None, me, None)
        finally:
            self._ready.set()
        msg = wintypes.MSG()
        while self.hwnd and _u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            _u.TranslateMessage(ctypes.byref(msg))
            _u.DispatchMessageW(ctypes.byref(msg))

    def _on(self, hwnd, msg, w, l):
        if msg == WAKE:
            self.out("open")
        elif msg == ICON_EVENT:
            if l & 0xFFFF in (WM_LBUTTONUP, BALLOON_CLICK):
                self.out("open")
            elif l & 0xFFFF in (WM_RBUTTONUP, WM_CONTEXTMENU):
                self._menu()
        elif msg == getattr(self, "_again", -1) and self.shown:      # Explorer was started anew: the icon is gone
            self._say(ADD)
        elif msg == WM_DESTROY:
            _u.PostQuitMessage(0)
            return 0
        return _u.DefWindowProcW(hwnd, msg, w, l)

    def _menu(self):
        m, at = _u.CreatePopupMenu(), wintypes.POINT()
        _u.AppendMenuW(m, 0, 1, "Open InkChange")
        _u.AppendMenuW(m, 0, 2, "Quit")
        _u.GetCursorPos(ctypes.byref(at))
        _u.SetForegroundWindow(self.hwnd)            # else the menu stays when one clicks beside it
        got = _u.TrackPopupMenu(m, 0x0100 | 0x0002, at.x, at.y, 0, self.hwnd, None)
        _u.DestroyMenu(m)
        if got:
            self.out("open" if got == 1 else "quit")

    def _say(self, what, title="", text=""):
        d = _Data(cbSize=ctypes.sizeof(_Data), hWnd=self.hwnd, uID=1, uFlags=1 | 2 | 4, uCallbackMessage=ICON_EVENT, hIcon=self._pic)
        d.szTip = self.tip[:127]
        if text:
            d.uFlags |= 0x10
            d.szInfoTitle, d.szInfo, d.dwInfoFlags = title[:63], text[:255], 0x4 | 0x20
            d.hBalloonIcon = self._pic
        return bool(_s.Shell_NotifyIconW(what, ctypes.byref(d)))

    def show(self):
        """-> True when the icon is there; without it the window must not be hidden"""
        if self.hwnd and not self.shown:
            self.shown = self._say(ADD)
        return self.shown

    def hide(self):
        if self.shown:
            self._say(DELETE)
            self.shown = False

    def says(self, tip):
        if tip != self.tip:
            self.tip = tip
            if self.shown:
                self._say(MODIFY)

    def message(self, title, text):
        if self.shown:
            self._say(MODIFY, title, text)

    def close(self):
        self.hide()
        if self.hwnd:
            _u.PostMessageW(self.hwnd, WM_CLOSE, 0, 0)
            self.hwnd = None
