"""A manga in a zip (or cbz) file: its pictures laid out in a folder, ready to be a book.

Only pictures are taken out, and only into the folder given: a name in a zip can point anywhere
("..\\..\\x"), so no name is used as it comes. The folders stay until the app is started again.
"""
from __future__ import annotations

import os
import re
import shutil
import zipfile

ZIPS = (".zip", ".cbz")
OTHERS = (".rar", ".cbr", ".7z", ".cb7")          # Python cannot open these
PICTURES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


class ZipProblem(Exception):
    """Said to the user as it is."""


def is_zip(path):
    return os.path.isfile(path) and path.lower().endswith(ZIPS)


def _name(info):
    """The name as it was typed. Without the UTF-8 mark a zip from a Japanese PC holds
    Shift-JIS, which Python reads as the letters of an old American PC."""
    if info.flag_bits & 0x800:
        return info.filename
    try:
        raw = info.filename.encode("cp437")
    except UnicodeEncodeError:
        return info.filename
    for code in ("ascii", "utf-8", "cp932"):
        try:
            return raw.decode(code)
        except UnicodeDecodeError:
            pass
    return info.filename


def _safe(part):
    part = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", part).strip(" .")
    if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", part):     # Windows' own names
        part = "_" + part
    stem, end = os.path.splitext(part)
    return (stem[:80].strip() + end) or "_"


def pictures(z):
    """[(info, [folder, ..., file])] for each picture in it"""
    out = []
    for info in z.infolist():
        name = _name(info).replace("\\", "/")
        parts = [p for p in name.split("/") if p not in ("", ".", "..")]
        if (info.is_dir() or not parts or not parts[-1].lower().endswith(PICTURES)
                or parts[-1].startswith("._") or "__MACOSX" in parts):
            continue
        out.append((info, [_safe(p) for p in parts]))
    return out


def unpack(path, home, room=None):
    """The zip's pictures -> a new folder in `home`, called like the zip."""
    title = _safe(os.path.splitext(os.path.basename(path))[0])
    try:
        with zipfile.ZipFile(path) as z:
            found = pictures(z)
            if not found:
                raise ZipProblem("There are no pictures in %s." % os.path.basename(path))
            if any(i.flag_bits & 1 for i, _p in found):
                raise ZipProblem("%s is locked with a password. Unpack it first, then add the folder."
                                 % os.path.basename(path))
            need = sum(i.file_size for i, _p in found)
            os.makedirs(home, exist_ok=True)
            if need + 200e6 > (shutil.disk_usage(home).free if room is None else room):
                raise ZipProblem("There is not enough space to unpack %s." % os.path.basename(path))
            # one folder round everything is only a wrapper
            while len({p[0] for _i, p in found}) == 1 and all(len(p) > 1 for _i, p in found):
                found = [(i, p[1:]) for i, p in found]
            out, n = os.path.join(home, title), 1
            while os.path.exists(out):
                n += 1
                out = os.path.join(home, "%s (%d)" % (title, n))
            try:
                for info, parts in found:
                    place = os.path.join(out, *parts[:-1])
                    os.makedirs(place, exist_ok=True)
                    stem, end = os.path.splitext(parts[-1])
                    dst, k = os.path.join(place, parts[-1]), 1
                    while os.path.exists(dst):
                        k += 1
                        dst = os.path.join(place, "%s_%d%s" % (stem, k, end))
                    left = info.file_size                     # never more than it said it holds
                    with z.open(info) as src, open(dst, "wb") as f:
                        while left > 0:
                            piece = src.read(min(1 << 20, left))
                            if not piece:
                                break
                            f.write(piece)
                            left -= len(piece)
            except BaseException:
                shutil.rmtree(out, ignore_errors=True)
                raise
            return out
    except ZipProblem:
        raise
    except (zipfile.BadZipFile, EOFError, NotImplementedError, RuntimeError, OSError) as e:
        raise ZipProblem("%s could not be opened (%s)." % (os.path.basename(path), e or type(e).__name__))


def test():
    import tempfile
    t, ok = tempfile.mkdtemp(), []

    def check(name, cond):
        ok.append(bool(cond))
        print(("  PASS  " if cond else "  FAIL  ") + name)

    def make(name, files, flag=None):
        p = os.path.join(t, name)
        with zipfile.ZipFile(p, "w") as z:
            for n, data in files:
                z.writestr(n, data)
        return p

    def tree(d):
        return sorted(os.path.relpath(os.path.join(r, f), d).replace("\\", "/") for r, _d, fs in os.walk(d) for f in fs)
    home = os.path.join(t, "home")
    d = unpack(make("My Book.zip", [("My Book/01.jpg", b"a"), ("My Book/02.png", b"b"), ("My Book/read me.txt", b"c"),
                                    ("__MACOSX/My Book/._01.jpg", b"d")]), home)
    check("only the pictures, without the folder round them", tree(d) == ["01.jpg", "02.png"] and os.path.basename(d) == "My Book")
    d = unpack(make("b.cbz", [("ch 1/1.jpg", b"a"), ("ch 2/1.jpg", b"b")]), home)
    check("chapters stay folders", tree(d) == ["ch 1/1.jpg", "ch 2/1.jpg"])
    d = unpack(make("evil.zip", [("../../out.jpg", b"a"), ("C:/x/in.jpg", b"b"), ("..\\..\\up.jpg", b"c")]), home)
    check("a name cannot leave the folder", len(tree(d)) == 3 and not os.path.exists(os.path.join(t, "out.jpg")))
    check("the same zip twice does not overwrite", unpack(os.path.join(t, "b.cbz"), home).endswith("b (2)"))
    info = zipfile.ZipInfo("x")
    info.filename, info.flag_bits = "表紙.jpg".encode("cp932").decode("cp437"), 0
    check("Japanese names are read right", _name(info) == "表紙.jpg")
    for what, p in (("no pictures", make("t.zip", [("a.txt", b"x")])), ("no zip", os.path.join(t, "no.zip"))):
        if what == "no zip":
            open(p, "wb").write(b"nothing")
        try:
            unpack(p, home)
            check("%s: said plainly" % what, False)
        except ZipProblem as e:
            check("%s: said plainly" % what, os.path.basename(p) in str(e))
    try:
        unpack(os.path.join(t, "b.cbz"), home, room=10)
        check("a full disk is seen before", False)
    except ZipProblem as e:
        check("a full disk is seen before", "space" in str(e))
    shutil.rmtree(t, ignore_errors=True)
    print("\nALL PASS" if all(ok) else "\nFAILURES")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(test())
