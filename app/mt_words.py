"""
mt_words  -  a misread letter that makes no word becomes the one that does
==========================================================================
Written for InkChange. The reader takes 革命 for 草命 and 予想 for 子想, and says
so with full confidence; the translator then writes "grass life". Neither is a word.
Where two Chinese letters side by side make none in the dictionary (fugashi +
unidic-lite, already in the app), the reader's own next best letters are tried in
that place. One is taken only when the reader was unsure of its letter (3% for 草), and
only when exactly one real word comes out, or one this book has used before.
In 424 texts of one book it changed 5, all rightly: 革命, 入団, 八百長, 貫通, 半径 (2026-12-23).

Then every doubtful Chinese letter is weighed in its whole sentence (weigh(), 2026-12-24):
how likely the reader finds the other letter, and how much better the dictionary's own
costs make of the sentence with it. 鏡く is a letter pair the first rule cannot see (a mirror
and a く); 鋭く is a word, and the sentence is 10 points better.
A letter the reader never offers is found by its looks (alike(), look(), 2026-12-24): 骨童品
is no word, 董 looks like 童, 骨董品 (antique) is one.
MT_WORDS=0 turns it off; anything that fails here leaves the text as it was.
"""
import mt_trouble
import collections
import math
import os
import re

_KANJI = re.compile("[一-龯々]")
_NUMBER = re.compile("[一二三四五六七八九十百千万]")
UNSURE = 0.75            # a letter the reader is surer of than this stays
LEAST = 0.002            # how likely the reader itself must find the other letter
_book = collections.Counter()   # words read so far, and how often
LEAD = 5.0               # points (natural log) the other letter must be ahead in the whole sentence
ALIKE = 0.70             # two letters look the same from here on (blurred pictures of them, 1 = equal)
LOOK = 6.5               # points a look-alike must make the sentence better by
_costs = None
_shapes = None
log = None               # set to a list to see what was changed


def _pieces(text):
    """[(start, word, known)] of the text."""
    import mt_context
    out, at = [], 0
    for w in mt_context._tag(text):
        start = text.index(w.surface, at)
        at = start + len(w.surface)
        f = w.feature
        out.append((start, w.surface, not getattr(w, "is_unk", False),
                    getattr(f, "pos1", ""), getattr(f, "pos2", "")))
    return out


def _word_at(pieces, i):
    """The dictionary's own word of 2 or more Chinese letters over place i, or None."""
    for start, word, known, kind, sort in pieces:
        if start <= i < start + len(word):
            good = known and kind == "名詞" and sort != "固有名詞" and len(_KANJI.findall(word)) >= 2
            return word if good else None
    return None


def cost(text):
    """What the dictionary makes of a sentence, in points: lower is better Japanese."""
    global _costs
    if _costs is None:
        import fugashi
        import unidic_lite
        _costs = fugashi.GenericTagger('-r "%s" -d "%s" -O mt' % (
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "mt_words.rc").replace("\\", "/"),
            unidic_lite.DICDIR.replace("\\", "/")))
    return int(_costs.parse(text).strip().split(",")[-1]) / 1000.0


def set_letters(letters):
    """All letters the reader knows (once, when it starts)."""
    global _shapes
    _shapes = (sorted({c for c in letters if len(c) == 1 and _KANJI.match(c)}), None, {})


def alike(letter):
    """The letters that look like this one, and how much: 童 -> 董 0.83 ..."""
    global _shapes
    if not _shapes or os.environ.get("MT_WORDS", "1") == "0":
        return []
    letters, table, known = _shapes
    if letter in known:
        return known[letter]
    try:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFilter, ImageFont
        if table is None:                              # about 1.5 seconds, once
            font = ImageFont.truetype(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts",
                                                   "NotoSansMonoCJK-VF.ttf.ttc"), 40)
            rows = []
            for c in letters:
                pic = Image.new("L", (48, 48))
                ImageDraw.Draw(pic).text((24, 24), c, font=font, fill=255, anchor="mm")
                v = np.asarray(pic.filter(ImageFilter.GaussianBlur(1.0)), np.float32).ravel()
                v = v - v.mean()
                rows.append(v / (np.linalg.norm(v) + 1e-9))
            table = np.stack(rows)
            _shapes = (letters, table, known)
        if letter in letters:
            near = table @ table[letters.index(letter)]
            known[letter] = [(letters[i], float(near[i])) for i in np.nonzero(near >= ALIKE)[0] if letters[i] != letter]
        else:
            known[letter] = []
    except Exception:
        mt_trouble.note()
        known[letter] = []
    return known[letter]


def look(signs, second):
    """A doubtful Chinese letter in no word, in a row of three or more: the look-alike that
    makes one. In a row of two there is too little to tell by (同言 -> 同署 was wrong)."""
    signs = list(signs)
    if len(signs) < 3 or _garbled(signs, second):
        return signs
    for k, s in enumerate(signs[:len(second)]):
        chance = dict(second[k])
        if len(s) != 1 or not _KANJI.match(s) or _NUMBER.match(s) or chance.get(s, 0.0) >= 0.5:
            continue
        text, at = "".join(signs), sum(len(c) for c in signs[:k])
        row = next(m for m in re.finditer("[一-龯々]+", text) if m.start() <= at < m.end())
        if len(row.group()) < 3 or _word_at(_pieces(text), at):
            continue
        now, found = cost(text), []
        for other, same in alike(s):
            new = text[:at] + other + text[at + 1:]
            word = _word_at(_pieces(new), at)
            if not word or _NUMBER.search(word):
                continue
            if now - cost(new) >= LOOK:                # the reader's own numbers say nothing here
                found.append((same + (0.05 if word in _book else 0.0), other, word))
        found.sort(reverse=True)
        if found and (len(found) < 2 or found[0][0] - found[1][0] >= 0.03):
            if log is not None:
                log.append((text, k, s, [(w, round(v, 2)) for v, _o, w in found[:4]]))
            signs[k] = found[0][1]
    return signs


def _garbled(signs, second):
    """The reader was unsure of a quarter of the text: then any letter would do."""
    every = [dict(second[k]).get(s, 0.0) for k, s in enumerate(signs[:len(second)]) if s.strip()]
    return sum(p < UNSURE for p in every) > max(1, 0.25 * len(every))


def weigh(signs, second):
    """The letters, with each doubtful Chinese letter replaced by the one that makes the
    better sentence. Left alone: a text the reader could not read as a whole (then any
    letter would do), numbers, and a place where two others are as good."""
    marks = [k for k, s in enumerate(signs) if len(s) == 1 and _KANJI.match(s) and k < len(second)]
    sure = [dict(second[k]).get(signs[k], 0.0) for k in marks]
    if len(signs) < 3 or _garbled(signs, second):
        return signs
    signs = list(signs)
    for k, p in zip(marks, sure):
        if p >= UNSURE or _NUMBER.match(signs[k]):
            continue
        text = "".join(signs)
        now, found = cost(text), []
        for other, q in second[k]:
            if other == signs[k] or q < 0.0005 or len(other) != 1 or not _KANJI.match(other) or _NUMBER.match(other):
                continue
            new = "".join(signs[:k] + [other] + signs[k + 1:])
            at = sum(len(s) for s in signs[:k])
            word = next((w for a, w, known, kind, sort in _pieces(new) if known and a <= at < a + len(w)
                         and sort != "固有名詞"), "")
            if len(word) < 2 or (len(word) == 2 and _NUMBER.search(word)):
                continue                               # it makes no word there either
            lead = now - cost(new) - math.log(max(p, 1e-6) / q) + (2.0 if word in _book else 0.0)
            found.append((lead, other, word))
        used = [f for f in found if f[0] >= LEAD and _book[f[2]]]        # the word this book uses
        found = [f for f in used if _book[f[2]] == max(_book[u[2]] for u in used)] or found
        found.sort(reverse=True)
        if found and found[0][0] >= LEAD and (len(found) < 2 or found[0][0] - found[1][0] >= 1.0):
            if log is not None:
                log.append((text, k, signs[k], [(w, round(v, 1)) for v, _o, w in found[:3]]))
            signs[k] = found[0][1]
    return signs


def forget():
    """The next book has its own words."""
    _book.clear()


def met(text, sure=1.0):
    """A book read before the program was started again: its words count as read."""
    try:
        if sure >= 0.9:
            _book.update(w for _a, w, known, kind, _s in _pieces(text)
                         if known and kind == "名詞" and len(_KANJI.findall(w)) >= 2 and w not in _book)
    except Exception:
        mt_trouble.note()
        pass


def real_words(signs, second):
    """signs: the letters read, second: [(letter, likelihood)] for each -> the text."""
    text = "".join(signs)
    if os.environ.get("MT_WORDS", "1") == "0" or not re.search("[一-龯]", text):
        return text
    try:
        if _garbled(signs, second):
            return text
        place, where = [], 0
        for s in signs:
            place.append(where)
            where += len(s)
        for k, s in enumerate(signs):
            i = place[k]
            if len(s) != 1 or not _KANJI.match(s) or _NUMBER.match(s) or k >= len(second):
                continue
            if dict(second[k]).get(s, 0.0) >= UNSURE:
                continue
            side = [j for j in (i - 1, i + 1) if 0 <= j < len(text) and _KANJI.match(text[j])]
            now = _pieces(text)
            if not side or _word_at(now, i):
                continue
            alone = [j for j in side if not _word_at(now, j)]
            if not alone:
                continue
            sure = {j: dict(second[m]).get(signs[m], 0.0) for m, j in enumerate(place) if j in alone and m < len(second)}
            if any(v < dict(second[k])[s] for v in sure.values()):
                continue                       # its neighbour is the doubtful one
            tries = []
            for other, p in sorted(second[k], key=lambda t: -t[1]):
                if other == s or p < LEAST or len(other) != 1 or not _KANJI.match(other):
                    continue
                new = text[:i] + other + text[i + 1:]
                got = _pieces(new)
                word = _word_at(got, i)
                if word and len(got) < len(now) and (len(word) > 2 or not _NUMBER.search(word)):
                    tries.append((new, word, p))
            tries = [t for t in tries if t[1] in _book] or tries
            if len(tries) == 1:
                if log is not None:
                    log.append((text, i, s, [(t[1], round(t[2], 4)) for t in tries]))
                text = tries[0][0]
                signs = list(signs)
                signs[k] = text[i]
        text = "".join(look(weigh(signs, second), second))
        _book.update(w for _a, w, known, kind, sort in _pieces(text)
                     if known and kind == "名詞" and len(_KANJI.findall(w)) >= 2)
        return text
    except Exception:
        mt_trouble.note()
        return "".join(signs)
