"""Which page belongs to which book (user, 2026-12-25).

One run can hold several folders, loose files, or a pile of pages of different works. What is
learned from one book (names, titles, words) is wrong for the next, so every run is sorted into
books first. Used by the window (manga_gui.py) and by the engine (mtengine.run).

What tells books apart, in this order:
  1. the folder a page came from. Each folder that was added is a book; its subfolders are
     chapters when their names differ only in a number, else each is a book of its own
  2. inside one folder, the words in the file names (redmoon_01.png, bluesea_01.png)
Pages of different works in one folder with nothing but numbers for names cannot be told apart.
"""
from __future__ import annotations

import os
import re
from collections import namedtuple

# title:  the folder the results go to; the same for all pages that lay together
# pages:  the files, in the order they came
Book = namedtuple("Book", "title pages")

_CHAPTER = re.compile(r"^\W*(?:(?:chapter|chap|ch|c|episode|ep|part|volume|vol|v)[\s._-]*#|第#[話章巻回]).*", re.S)
_PLAIN = {"page", "pages", "img", "image", "images", "scan", "pic", "picture", "photo", "cover", "back", "credit", "credits",
          "extra", "omake", "bonus", "copy", "screenshot", "chapter", "chap", "vol", "volume", "part", "episode", "color",
          "colour", "translated", "raw", "untitled", "front", "spread", "end", "afterword", "contents"}


def _same_but_for_the_number(name):
    """Chapter 04, Ch. 5 - The Exam and 第5話 are chapters of one book; 271828 is no chapter."""
    return _CHAPTER.sub("#", re.sub(r"(?<!\d)\d{1,4}(?!\d)", "#", name.lower())).strip()


def _words(path):
    """What a file name says besides the page number."""
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    return " ".join(w for w in re.findall(r"[^\W\d_]{3,}|[぀-ヿ一-鿿]{2,}", stem) if w not in _PLAIN)


def _by_name(pages):
    """Pages of one folder -> [pages of one book]. Only when the names say so clearly: at least
    three pages each, and hardly a page without a home. A cover alone goes to the longest one."""
    groups = {}
    for p in pages:
        groups.setdefault(_words(p), []).append(p)
    big = [g for g in groups.values() if len(g) >= 3]
    if len(big) < 2 or sum(map(len, big)) < 0.8 * len(pages):
        return [list(pages)]
    most, home = max(big, key=len), {}
    for g in big:
        home.update((p, id(g)) for p in g)
    return [[p for p in pages if home.get(p, id(most)) == id(g)] for g in big]


def _folder_name(text):
    """A name Windows takes, short enough for a long path."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", text).strip(" .")[:60].strip(" .") or "book"


def sort_into_books(pages, folders=()):
    """pages: files in reading order, folders: the folders the user added -> [Book]"""
    roots = sorted((os.path.abspath(f) for f in folders), key=len, reverse=True)
    lay = {}                                             # where they lay -> (title, pages)
    for page in pages:
        path = os.path.abspath(page)
        root = next((r for r in roots if path.startswith(os.path.join(r, ""))), None)
        if root is None:
            root = os.path.dirname(path)
        inside = os.path.relpath(path, root).split(os.sep)[:-1]
        part = _same_but_for_the_number(inside[0]) if inside else ""
        key = (os.path.normcase(root), part)
        if key not in lay:
            lay[key] = [os.path.basename(root) if "#" in part or not inside else inside[0], []]
        lay[key][1].append(page)
    out, taken = [], set()
    for title, group in lay.values():
        title = first = _folder_name(title)
        n = 1
        while title.lower() in taken:                    # two folders called "raw"
            n += 1
            title = "%s (%d)" % (first, n)
        taken.add(title.lower())
        out += [Book(title, g) for g in _by_name(group)]
    return out
