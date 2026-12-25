"""
mt_fonts.py  -  a lettering font that can draw the chosen language
==================================================================
Comic fonts are made for English. One that has no Korean letters leaves every
bubble in Japanese (the typesetter never prints empty boxes), so before a run
the chosen font is tried on the language's letters and exchanged if needed.

  for_language(font, code)   the same font, or one that can draw the language
  drawable(font, text)       letters the font lacks in plain spelling
  load(font, size)           opens a font. "file.ttc#1" is the second font in
                             the file; the Noto file holds one per language
"""
from __future__ import annotations

import functools
import os

FONTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")
NOTO = "NotoSansMonoCJK-VF.ttf.ttc"
OWN = "InkChange"           # our own font (Tools/font): file names start with this
DEFAULT = os.path.join(FONTS, OWN + "-Narrow.ttf")
NOTO_FOR = {"JPN": 0, "KOR": 1, "CHS": 2, "CHT": 3}

# What a font must be able to draw. English needs no check.
LETTERS = {
    "ESP": "áéíóúüñÁÉÍÓÚÜÑ¿¡", "FRA": "àâçéèêëîïôùûüÀÂÇÉÈÊËÎÏÔÙÛÜ", "DEU": "äöüÄÖÜ",
    "ITA": "àèéìòùÀÈÉÌÒÙ", "PTB": "ãõáâàéêíóôúçÃÕÁÂÀÉÊÍÓÔÚÇ",
    "RUS": "абвгдеёжзийклмнопрстуфхцчшщъыьэюяБГДЖЗИЙЛПФЦЧШЩЪЫЬЭЮЯ",
    "KOR": "안녕하세요뭐괜찮아왜", "CHS": "你好吗谢为什么这里对", "CHT": "你好嗎謝為什麼這裡對", "JPN": "あいうえおアイウ日本語",
}


def load(font, size):
    from PIL import ImageFont
    path, _, index = str(font).partition("#")
    f = ImageFont.truetype(path, size, index=int(index or 0))
    if os.path.basename(path) == NOTO:
        try:
            f.set_variation_by_name("Bold")       # lettering weight
        except (OSError, ValueError):
            pass
    f.lively = os.path.basename(path).startswith(OWN)
    return f


def slim(font):
    """The narrower cut of our own font, for a text that would be too small to read; or None."""
    path = os.path.join(os.path.dirname(str(font)), OWN + "-Slim.ttf")
    return path if os.path.basename(str(font)).startswith(OWN) and os.path.isfile(path) else None


def tall(font):
    """The narrowest cut: a third taller than the slim one in the same width; or None."""
    path = os.path.join(os.path.dirname(str(font)), OWN + "-Tall.ttf")
    return path if os.path.basename(str(font)).startswith(OWN) and os.path.isfile(path) else None


def lively(font, line):
    """A line as our own font should set it: every second time a capital comes
    up it is the font's other drawing of it (kept in the small letters), and
    a lone I gets its bars. Any other font: the line unchanged."""
    if not getattr(font, "lively", False) or not line:
        return line
    seen, out = {}, []
    for i, ch in enumerate(line):
        if ch == "I" and not (line[i - 1:i].isalpha() or line[i + 1:i + 2].isalpha()):
            out.append("\u2160")
            continue
        if ch.isupper():
            seen[ch] = seen.get(ch, 0) + 1
            if seen[ch] % 2 == 0 and len(ch.lower()) == 1:
                ch = ch.lower()
        out.append(ch)
    return "".join(out)


# A plain spelling for letters a font may lack; correct in their languages.
PLAIN = {"œ": "oe", "Œ": "OE", "æ": "ae", "Æ": "AE", "ß": "ss", "ẞ": "SS", "„": '"', "«": '"', "»": '"'}


@functools.lru_cache(maxsize=4096)
def _picture(font, ch):
    m = load(font, 32).getmask(ch)
    return m.size, bytes(m)


@functools.lru_cache(maxsize=4096)
def can_draw(font, ch):
    """Does this font really have this character?

    Not when it draws nothing or its "missing" box. And not when an accented
    letter shows a RUSSIAN one: Russian versions of comic fonts (both Anime
    Ace files here) keep Cyrillic in the places of the accented letters, so
    MÈRE came out as MИRE (2026-12-21).
    """
    if ch.isspace():
        return True
    seen = _picture(font, ch)
    if not any(seen[1]) or seen in [_picture(font, c) for c in ("\U000f1234", "\uffff", "\u0378")]:
        return False
    if 0xA1 <= ord(ch) <= 0xFF:
        try:
            twin = bytes([ord(ch)]).decode("cp1251")
        except UnicodeDecodeError:
            return True
        if twin != ch and seen == _picture(font, twin):
            return False
    return True


def missing(font, text):
    """The characters of text this font cannot draw."""
    return "".join(c for c in dict.fromkeys(text) if not can_draw(str(font), c))


def drawable(font, text):
    """text with every character the font lacks replaced by a plain spelling
    (é -> e, œ -> oe), or left out when there is none."""
    import unicodedata
    out = []
    for ch in text:
        if can_draw(str(font), ch):
            out.append(ch)
            continue
        for plain in (PLAIN.get(ch, ""), "".join(
                c for c in unicodedata.normalize("NFD", ch) if not unicodedata.combining(c))):
            if plain and plain != ch and all(can_draw(str(font), c) for c in plain):
                out.append(plain)
                break
    return "".join(out)


def for_language(font, code):
    """font itself when it can draw the language, else the best that can."""
    need = LETTERS.get(code, "")
    if not need:
        return font
    noto = os.path.join(FONTS, NOTO) + "#%d" % NOTO_FOR.get(code, 0)
    for candidate in (font, DEFAULT, os.path.join(FONTS, "comic shanns 2.ttf"), noto):
        try:
            if os.path.isfile(str(candidate).partition("#")[0]) and not missing(str(candidate), need):
                return candidate
        except (OSError, ValueError):
            continue
    return font
