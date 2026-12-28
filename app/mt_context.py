"""Book context for the LM Studio translator (custom_openai).

A small local model sees one page at a time. It read the same name
differently on almost every page (孝紀: Katsuhiro, Kouta, Takashi, Yoshiki,
Koki - one book, 2026-10-26), and listing the right spellings in the prompt
did not help. So the names go to the model already written in English:
the Japanese dictionary the OCR already ships (fugashi + unidic-lite) gives
each name ONE reading, and 孝紀くん reaches the model as "Takanori-kun" on
every page. Works for any manga; nothing to type in.

mtengine/translate.py calls swap_names() for each request. MT_CONTEXT=0
turns it off. Anything that fails here leaves the text as it was.
"""
import mt_trouble
import os
import re

HONORIFICS = "さん|くん|君|ちゃん|様|さま|先輩|先生|殿"

_T = """ア a イ i ウ u エ e オ o カ ka キ ki ク ku ケ ke コ ko サ sa シ shi ス su
セ se ソ so タ ta チ chi ツ tsu テ te ト to ナ na ニ ni ヌ nu ネ ne ノ no ハ ha
ヒ hi フ fu ヘ he ホ ho マ ma ミ mi ム mu メ me モ mo ヤ ya ユ yu ヨ yo ラ ra
リ ri ル ru レ re ロ ro ワ wa ヲ o ン n ガ ga ギ gi グ gu ゲ ge ゴ go ザ za
ジ ji ズ zu ゼ ze ゾ zo ダ da ヂ ji ヅ zu デ de ド do バ ba ビ bi ブ bu ベ be
ボ bo パ pa ピ pi プ pu ペ pe ポ po ヴ vu ァ a ィ i ゥ u ェ e ォ o ャ ya ュ yu
ョ yo""".split()
KANA = dict(zip(_T[0::2], _T[1::2]))

_tagger = None


def enabled():
    return os.environ.get("MT_CONTEXT", "1") not in ("0", "false", "no")


def romaji(kana):
    """Hepburn for a name: サカモト -> Sakamoto, ショウタ -> Shota."""
    kana = "".join(chr(ord(c) + 96) if "ぁ" <= c <= "ゖ" else c for c in kana)
    out, i = "", 0
    while i < len(kana):
        c = kana[i]
        n = kana[i + 1] if i + 1 < len(kana) else ""
        if n and n in "ャュョ" and KANA.get(c, "").endswith("i"):
            base = KANA[c][:-1]
            out += (base if base in ("sh", "ch", "j") else base + "y") + KANA[n][-1]
            i += 2
            continue
        if c == "ッ" and n in KANA:
            out += KANA[n][0]
        elif c != "ー":
            out += KANA.get(c, "")
        i += 1
    # long vowels as English translations write them: Shouta -> Shota
    out = out.replace("ou", "o").replace("uu", "u")
    return out.capitalize()


def western(name):
    """A foreign name as it is usually written: Ruinzu -> Ruinz, Magiusu ->
    Magius. Japanese adds the u only because it cannot end on s or z."""
    return re.sub(r"(?<=[aeioun])(s|z)u$", r"\1", name) if len(name) > 4 else name


_KATA_NAME = re.compile(r"[ァ-ヺ][ァ-ヺー]{2,9}")


def _unknown_names(toks):
    """Katakana words the dictionary does not know: ルインズ, ネイトン. It knows
    the loan words (ドラゴン, チョコ), so what is left is nearly always a name,
    in every kind of story. Sounds are not: they repeat or end in ッ or ン+ッ."""
    for w in toks:
        t = w.surface
        # ルインズーマギウス: two names joined by a dash read as a long vowel
        # (and ネムーウィナーズ: no word goes on like that after a long vowel)
        for part in re.split(r"(?<=[ァィゥェォッンズスツ])ー(?=[ァ-ヺ]{3})|(?<=[ァ-ヺ]{2})ー(?=ウ[ァィェォ][ァ-ヺー]{2})", t) if getattr(w, "is_unk", False) else ():
            if ((_KATA_NAME.fullmatch(part) or (part != t and len(part) == 2)) and not part.endswith(("ッ", "ー"))
                    and not re.search(r"(.{1,3})\1|(.)\2|ッ$|ルル", part)):
                yield part


def _tag(text):
    global _tagger
    if _tagger is None:
        import fugashi
        _tagger = fugashi.Tagger()
    return list(_tagger(text))


_NO_NAME = set("ドスケベ スケベ バイプ バイブ カウパー パイズ パイズリ イキ イク キチ ヤバ ヤッバ".split())


def _just_sound(name, lines):
    """A katakana "name" that is a sound or a plain word: ビュル was taken for a Mr. Byuru, was
    protected as a name from then on and drawn as BYURU (2026-12-24). Real when somebody calls
    it with a -san, or when it is joined to a name."""
    if not re.fullmatch("[ァ-ヺー]+", name):
        return False
    text = "\n".join(lines)
    if re.search(re.escape(name) + "(?:" + HONORIFICS + ")|[─―－・＝=]" + re.escape(name) + "|" + re.escape(name) + "[─―－・＝=]", text):
        return False
    import mt_moans
    import mt_say
    if name in _NO_NAME or mt_say.sound(name) or mt_say.laugh(name) or mt_moans.is_moan(name) or mt_say.fixed(name):
        return True
    if re.fullmatch("[ァ-ヺ]ー+", name):                       # フー, ハー
        return True
    return bool(len(name) <= 3 and re.match("[ァ-ヺ][ュャョ]|.*ッ", name) and not name.endswith(("ン", "ウ", "ー")))


def page_names(lines, common=()):
    """{written name: English spelling} for the names in these lines. common: words that
    are none, whatever one line of them looks like (common_words of the whole book)."""
    lines = list(lines)
    every = set(common) | common_words(lines)
    return {k: v for k, v in _page_names(lines).items() if k not in every and not _just_sound(k, lines)}


def common_words(lines):
    """Words in Chinese letters the dictionary takes for a person in one line and for an
    everyday word in most: 悪魔 (a devil) was a Mr. Akuma in one of four lines, and so
    in the whole book (2026-12-25)."""
    votes = {}
    for line in lines:
        try:
            toks = _tag(line)
        except Exception:
            mt_trouble.note()
            return set()
        for w in toks:
            if re.fullmatch("[一-龯々]{2,}", w.surface):
                person = getattr(w.feature, "pos3", "") == "人名"
                yes, no = votes.get(w.surface, (0, 0))
                votes[w.surface] = (yes + person, no + (getattr(w.feature, "pos2", "") != "固有名詞"))
    return {k for k, (yes, no) in votes.items() if yes and no >= yes}


# エルウィン王国, シーリン村: what stands before these is a name, also when the dictionary cuts
# it into words it knows (エル + ウィン, クロー + ニア). Unseen, each page spelled it its own way:
# ELWIN and ERWIN, CLONIA and CLORNIA (2026-12-25).
_PLACE = re.compile("([ァ-ヺ][ァ-ヺー]{2,9})(?:王国|帝国|公国|共和国|王家|国|村|町|街|城|領|軍|卿|殿下|陛下|公爵|侯爵|伯爵|子爵|男爵)")


def _called(line):
    """Katakana words of this line that a title or a kind of place makes a name."""
    for m in _PLACE.finditer(line):
        if m.start() and re.match("[ァ-ヺー]", line[m.start() - 1]):
            continue
        if len(_tag(m[1])) > 1 and not re.search(r"(.{1,3})\1|ッ$", m[1]):
            yield m[1]


def _page_names(lines):
    found = {}
    for line in lines:
        try:
            toks = _tag(line)
        except Exception:
            mt_trouble.note()
            toks = []
        # a name is the whole word: エル of エルウィン and ベン of ベンチ are none
        words = set(re.findall("[ァ-ヺー]+", line))
        for k, w in enumerate(toks):
            f = w.feature
            if getattr(f, "pos2", "") != "固有名詞" or getattr(f, "pos3", "") != "人名":
                continue
            if re.fullmatch("[ァ-ヺー]+", w.surface) and w.surface not in words:
                continue
            reading = getattr(f, "kana", None)
            if (not reading or len(w.surface) < 2 or w.surface.endswith("ッ")
                    or re.search("[ぁ-ゖ]", w.surface)):
                # イッ (from イッちゃう) and さゆみ -> さ + ゆみ are misreads
                continue
            near = toks[max(0, k - 1):k] + toks[k + 1:k + 2]
            if any(getattr(t.feature, "pos3", "") == "人名" for t in near):
                # 弓孝 comes out as 弓 (Yumi) + 孝 (Takashi): a wrong
                # spelling in the prompt is worse than none
                continue
            name = romaji(reading)
            found.setdefault(w.surface, western(name) if _KATA_NAME.fullmatch(w.surface) else name)
        for t in _unknown_names([w for w in toks if w.surface in words]):
            found.setdefault(t, western(romaji(t)))
        for t in _called(line):
            found.setdefault(t, western(romaji(t)))
        # ルインズ─マギウス: what a dash or dot joins to a name is a name too, even
        # when the dictionary cuts it into words (マギ + ウス)
        for x, y in re.findall(r"([ァ-ヺ][ァ-ヺー]{2,9})[─―－・＝=]([ァ-ヺ][ァ-ヺー]{2,9})", line):
            if x in found or y in found:
                for t in (x, y):
                    found.setdefault(t, western(romaji(t)))
        # katakana names the dictionary doesn't know: キラリちゃん, マキ君
        for m in re.finditer(r"(?<![ァ-ヺー])([ァ-ヺー]{2,8})(?:" + HONORIFICS + ")", line):
            if not any(k in m.group(1) for k in found):
                found.setdefault(m.group(1), romaji(m.group(1)))
    return found


def _lines(prompt):
    return [m.group(1) for m in re.finditer(r"<\|\d+\|>([^\n]*)", prompt or "")]


EN_HONORIFIC = {"さん": "-san", "くん": "-kun", "君": "-kun", "ちゃん": "-chan",
                "様": "-sama", "さま": "-sama", "先輩": "-senpai", "先生": "-sensei",
                "殿": "-dono"}


_RINGS = re.compile(r"(?<![おオまマちチ〇○◯ＯO])[〇○◯ＯO]{2}(?:(%s)|(?=[がはもとのをにへ、．…]))" % HONORIFICS)


def ring_names(text):
    """The nameless hero, 〇〇君 -> OO-kun. Left to itself the model writes
    "[NAME]-KUN", "OOH-KUN" or "O-KUN". Blanked-out words (お〇〇こ) stay."""
    return _RINGS.sub(lambda m: "OO" + EN_HONORIFIC.get(m.group(1) or "", ""), text)


def _sounds_like(name, sound):
    """Is it the same name in another spelling (Heruman, Herman), not another one?"""
    def bones(t):
        t = t.lower()
        for a, b in (("ph", "f"), ("th", "s"), ("ch", "s"), ("sh", "s"), ("ts", "s"), ("ck", "k"), ("x", "ks"),
                     ("c", "k"), ("q", "k"), ("l", "r"), ("v", "b"), ("z", "s"), ("j", "s"), ("w", "")):
            t = t.replace(a, b)
        return re.sub(r"(.)\1+", r"\1", re.sub(r"[^bcdfgkmnprst]", "", t))
    import difflib
    a, b = bones(name), bones(sound)
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.6


def _spelled(names, line_text, book, spell):
    """New katakana names in the spelling an English edition would use: Herman, not
    Heruman; Blood Bear, not Buraddo Bear. Asked once, kept for the whole book."""
    out = dict(names)
    joined = {m for m in re.findall(r"[ァ-ヺ][ァ-ヺー]+(?:[・＝=][ァ-ヺ][ァ-ヺー]+)+", line_text)
              if any(p in names or p in book for p in re.split("[・＝=]", m))}
    for name in sorted(joined, key=len, reverse=True) + [n for n in names if len(n) > 2 and re.fullmatch("[ァ-ヺー]+", n)]:
        if name in book or (name in out and out[name] != names.get(name)):
            continue
        parts = re.split("[・＝=]", name)
        sound = " ".join(names.get(p) or book.get(p) or western(romaji(p)) for p in parts)
        got = spell(name, sound)
        if not re.fullmatch(r"[A-Z][A-Za-z'. -]{1,40}", got or "") or not _sounds_like(got, sound):
            continue
        out[name] = got
        if len(parts) > 1 and len(got.split()) == len(parts):
            out.update({p: w for p, w in zip(parts, got.split()) if p not in book and p in names})
    return out


def _joined(tr, prompt):
    """ネイトン！！マギウス -> ネイトン＝マギウス: printed top to bottom the ＝ in a name
    looks like two strokes, and the reader takes it for !! ("NEITON!! I'M MAGIUS.").
    Only for two names the book has joined with a dash somewhere, or when the sentence goes
    on as after one name (…かい？ …です), so that a shout to two people stays one."""
    pairs = tr.__dict__.setdefault("_mt_pairs", set())
    pairs.update(re.findall(r"([ァ-ヺ][ァ-ヺー]+)[─―－・＝=]([ァ-ヺ][ァ-ヺー]+)", prompt))
    prompt = re.sub(r"(?<![ァ-ヺー])([ァ-ヺ][ァ-ヺー]{2,})[！!‖∥]{1,2}([ァ-ヺ][ァ-ヺー]{2,})"
                    r"(?=(?:かい|か|だな|だ|です|と申|と言|という|といい|である)(?:[？?！!。．…、\s]|$|[ぁ-ん]))",
                    lambda m: m[0] if m[1] == m[2] else m[1] + "＝" + m[2], prompt)
    for a, b in pairs:
        prompt = re.sub("(?<![ァ-ヺー])%s[！!‖∥]{1,2}%s(?![ァ-ヺー])" % (re.escape(a), re.escape(b)), a + "＝" + b, prompt)
    return prompt


def _gasped(prompt, book):
    """前…田… -> 前田…: a known name said between breaths became "BEFORE... TA...".
    Only a name of two or more signs, whole, with nothing but dots inside it."""
    for name in sorted((k for k in book if len(k) > 1), key=len, reverse=True):
        inside = r"[．.…・っッ～♥♡]{1,6}".join(re.escape(c) for c in name)
        prompt = re.sub(r"(?<![一-龯ァ-ヺー])%s(?![一-龯ァ-ヺー])" % inside, name, prompt)
    return prompt


def swap_names(tr, prompt, spell=None):
    """The prompt with each name already in English: 孝紀くん -> Takanori-kun.

    Listing the spellings in the system prompt did not work - Shisa 12B
    still wrote 孝紀 as Takashi, Koji and Keiki on three pages and マキ as
    Makoto right under "マキ = Maki". A name already written in English it
    simply copies.
    """
    if not enabled():
        return prompt
    prompt = _joined(tr, ring_names(prompt))
    try:
        book = tr.__dict__.setdefault("_mt_names", {})   # one run = one book
        new = {k: v for k, v in page_names(_lines(prompt), tr.__dict__.get("_mt_common", ())).items() if k not in book}
        if spell:
            new = _spelled(new, prompt, book, spell)
        for k, v in new.items():
            book.setdefault(k, v)
        if not book:
            return prompt
        prompt = _gasped(prompt, book)
        pat = re.compile("(%s)(%s)?" % (
            "|".join(re.escape(k) if len(k) > 2 or not re.fullmatch("[ァ-ヺー]+", k) else
                     "(?<![ァ-ヺー])%s(?![ァ-ヺ]|ー(?!ウ))" % k             # ネム is not the start of ネムイ
                     for k in sorted(book, key=len, reverse=True)),
            HONORIFICS))
        done = pat.sub(lambda m: book[m.group(1)] + EN_HONORIFIC.get(m.group(2) or "", ""),
                       prompt)
        # ルインズ─マギウス: first and last name, not "Ruinz—Magius"
        return re.sub(r"(?<=[a-z])[ー─―－・＝=](?=[A-Z][a-z])", " ", done)
    except Exception:
        mt_trouble.note()
        return prompt
