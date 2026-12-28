"""Moans, drawn sounds and chopped sentences: what they are, and in English.

The user's choice (2026-12-21): moans in bubbles are translated, sounds drawn
into the artwork stay as they are. A language model is bad at moans (it made
"HEY!" of はぁッ and "HAPPY~" of は～), so they get fixed wording here.
"""
from __future__ import annotations

import mt_trouble
import re

_MARKS = r"\s\u3000~〜～ー－\-―─.．…・･、。,！!？?♡♥❤♪゛゜\"'“”"
_BARE = re.compile("[" + _MARKS + "]+")
_SMALL = str.maketrans("ァィゥェォッャュョアイウエオハヒフヘホンクナ", "ぁぃぅぇぉっゃゅょあいうえおはひふへほんくな")
_MOAN = re.compile(r"[ぁ-おっはひふへほんくぐゃゅょ]+")
# made of the same kana, but words
_WORDS = re.compile(r"はい+|はーい|いい+|うん+|ううん|おい|いえ|いいえ|ええ|えっ|うえ|あう|いう|おう|あい|ほう|ふう|くう|おお|"
                    r"うお|あんあい|いく|いくいく|いっく|いっくう|おく|あく|ふく|はく|ひく|いくう+")
_KATAKANA = re.compile(r"[ァ-ヴ]+")
# how something feels, drawn beside a head: one of two わく became WOW, the other stayed (2026-12-24)
_FEELS = re.compile(r"((?:わく|どき|ぞく|ぞわ|そわ|もじ|にこ|にや|きら|ふわ|むか|うず)っ?)\1*")
_DRAWN = re.compile(r"(ぬぷ|ぬっぷ|ぬっ?ぷん|ぬる|ぬち|もみ|もに|どろ|とろ|くちゅ|ぐちゅ|ちゅ|ぱん|ぶるん|ぷるん|"
                    r"たぷ|びく|びゅ|どぷ|ごく|ずぷ|じゅぷ|ぬ$|のー*$)")


def bare(text):
    return _BARE.sub("", text or "")


def is_moan(text):
    t = bare(text).translate(_SMALL)
    # a heart after the letters is often read as い: あッい, ふッい
    t = re.sub(r"(?<=っ)い+$", "", t)
    # おお is a word ("oh, I see"), but おッおッ and おお～ are not
    if re.fullmatch(r"ん?(お+っ*)+", t) and (re.search(r"お[っ]+お", t) or
                                          (t.count("お") > 1 and re.search(r"[~〜～ー－]", text))):
        return len(t) <= 9
    return bool(t) and len(t) <= 9 and _MOAN.fullmatch(t) is not None and not _WORDS.fullmatch(t.replace("っ", ""))


# said, not heard, however much it is stretched: デッッッカッ (2026-12-24)
_REMARK = re.compile(r"デカイ?|デケー?|ヤバイ?|スゴイ?|スゲー?|エロイ?|キモイ?|ウマイ|カワイイ|コワイ|ムリ|ダメ|マジ|ウソ|バカ|イヤ|イク|ナニ")


def is_sound(text):
    """A sound effect, for text that is NOT in a bubble."""
    t = bare(text)
    if not t:
        return True
    if _REMARK.fullmatch(re.sub("[ッっ]", "", t)):
        return False
    return len(t) <= 9 and (_KATAKANA.fullmatch(t) is not None or _DRAWN.match(t) is not None
                            or _FEELS.fullmatch(t) is not None)


# adverbs people say that are built like a sound: doubled, or ending in っ, ん, り, っと
_TALK = re.compile("もう|まだ|また|やや|つい|まず|よく|ごく|なお|わざ|まあ|まぁ|どう|そう|こう|ほら|"
                   "だんだん|いよいよ|わざわざ|なかなか|まだまだ|そろそろ|ますます|たまたま|いろいろ|ときどき|もともと|いちいち|せいぜい|とうとう|つくづく|まあまあ|まずまず|"
                   "そこそこ|ほどほど|おのおの|さんざん|ぜんぜん|それぞれ|くれぐれ|おいおい|なくなく|やれやれ|ちかぢか|たびたび|べつべつ|はやばや|よくよく|"
                   "もちろん|たぶん|ずいぶん|いちばん|じゅうぶん|とつぜん|やはり|やっぱり|あまり|あんまり|かなり|つまり|いきなり|ゆっくり|はっきり|しっかり|すっかり|てっきり|"
                   "ばっかり|ぴったり|ちょっと|もっと|ずっと|やっと|きっと|ちゃんと|わざと|ほんと|なんと|ざっと|なぜ|やっぱ|いつも|ぜんぶ|すこし|とても|すぐ")
# how the language builds a sound: doubled (ごしごし), cut short (ぱちっ, ばたん, ごろり), drawn out (すー), ぎゅっと
_BUILT = re.compile(r"(.{1,3}?)\1+[っッー]?|.{1,4}[っッんンー]|.{2}り|.?.[っん].り|.{1,2}[っん]と|にゃ+[あぁー]*|.{1,3}[ぁぃぅぇぉァィゥェォ]")


def is_drawn(text):
    """ぱちっ, ごしごし: a sound by the dictionary, in kana only. For writing outside the bubbles: the artist's
    own sound stays (the user's choice), and erasing one cost half a face (2026-12-26). The dictionary calls every
    sound an adverb, but まさか, もちろん and なるほど too: those are said, and stayed Japanese (2026-12-27).
    So it must also be built like a sound"""
    t = bare(text)
    if not t or len(t) > 9 or not re.fullmatch(r"[ぁ-ゖァ-ヺー]+", t) or _TALK.fullmatch(t) or _REMARK.fullmatch(re.sub("[ッっ]", "", t)):
        return False
    if len(t) == 1:                                  # one letter by itself, drawn into the picture; え？ asks something
        return not (t in "えあおうはへ" and re.search("[？?]", text))
    if is_moan(t) or _WORDS.fullmatch(t):
        return False
    kinds = _kinds(t)
    return bool(kinds) and kinds[0] in ("副詞", "記号") and all(k in ("副詞", "記号", "補助記号") for k in kinds) and _built(t)


def _built(t):
    """Built like a sound, or half of a doubled one: ざわ．．． became MURMUR in 2.0.1, because only ざわざわ counted"""
    return bool(_BUILT.fullmatch(t)) or len(t) == 2 and _kinds(t + t) == ["副詞"]


def _kinds(t):
    try:
        import mt_words
        return [p[3] for p in mt_words._pieces(t)]
    except Exception:
        mt_trouble.note()
        return []


def is_said(text):
    """まさか, もちろん: a word by itself that people say, never a sound, however large it is written"""
    t = bare(text)
    return len(t) > 1 and (bool(_TALK.fullmatch(t)) or _kinds(t) == ["副詞"] and not _built(t))


_FIRST = {"あ": "AH", "ぁ": "AH", "お": "OH", "ぉ": "OH", "は": "HAH", "ひ": "HII", "ふ": "MMH", "へ": "HEH",
          "ほ": "HOH", "く": "NGH", "ぐ": "NGH", "ん": "MMN", "い": "EEK", "ぃ": "EEK", "う": "UHH", "ぅ": "UHH",
          "え": "EHH", "ぇ": "EHH"}
_LONG = {"AH": "AAAH", "OH": "OOOH", "HAH": "HAAH", "HII": "HIII", "MMH": "MMMH", "HEH": "HEEH", "HOH": "HOOH",
         "NGH": "NNGH", "MMN": "MMMN", "UHH": "UUUH", "EHH": "EEEH", "EEK": "EEEK"}


def english(text):
    """はぁッ -> HAH!   お～～ッ -> OOOH~!   はッはッ -> HAH! HAH!"""
    if re.search(r"[?？]", text or ""):                    # asked, not moaned
        first = bare(text).translate(_SMALL)[:1]
        return "HM?" if first == "ん" else "HUH?" if first in ("え", "は", "へ") else _FIRST.get(first, "HUH") + "?"
    out = []
    for part in re.findall(r"[^っッ]+[っッ]*[" + _MARKS + r"]*", text or "") or [text or ""]:
        kana = bare(part).translate(_SMALL)
        core = kana.replace("っ", "")
        if not core or (out and core == "い"):
            continue
        # はぁ〜ん is one long breath, not three sounds
        word = _FIRST.get(core[0])
        if word is None:
            continue
        drawn_out = re.search(r"[~〜～ー－]", part) or len(core) >= 3
        word = _LONG.get(word, word) if drawn_out else word
        end = "~" if drawn_out else "..." if re.search(r"[…．.]", part) else ""
        end += "!" if re.search(r"[！!]", part) or ("っ" in kana and not end) else ""
        out.append(word + end)
    if not out and is_gasp(text):                          # ……っ！ has no letter to say
        return ("..." if re.search(r"[…．.]", text) else "") + ("!!" if len(re.findall(r"[！!]", text)) > 1 else "!")
    return " ".join(out[:3])


_SHORT = {"HAAH": "HAH", "HAH": "HA", "MMMH": "MMH", "MMH": "MM", "MMMN": "MMN", "MMN": "MM", "AAAH": "AAH", "AAH": "AH",
          "OOOH": "OOH", "OOH": "OH", "NNGH": "NGH", "UUUH": "UHH", "UHH": "UH", "EEEH": "EHH", "EHH": "EH", "HEEH": "HEH",
          "HOOH": "HOH", "PHEW": "HOO", "EEEK": "EEK", "HIII": "HII", "SQUEEZE": "PRESS", "PRESS": "GRIP"}


def shorter(text):
    """The same sound in fewer letters, for a bubble too small to read it in: the
    longest first. HAH! -> HAH, HA!, HA. Nothing for words, or for several sounds
    (HA HA would be a laugh): those lose their marks at most."""
    words = (text or "").upper().split()
    parts = [re.fullmatch(r"([A-Z]+)([~.!]*)", w) for w in words]
    if not parts or not all(p and (p.group(1) in _SHORT or p.group(1) in _LONG) for p in parts):
        return []
    out = [" ".join(p.group(1) for p in parts)]
    if len(parts) == 1:
        word, marks = parts[0].groups()
        while word in _SHORT:
            word = _SHORT[word]
            out += [word + marks[-1:] if marks[-1:] != "." else word, word]
    seen = [" ".join(words)]
    return [w for w in out if not (w in seen or seen.append(w))]


# English the way it is said, not one word that says something else
_SAID = [(re.compile(a, re.I), b) for a, b in (
    (r"\b(what|that|it|he|she|there|where|who|how) is(?= (?!it\b)\w)", r"\1's"), (r"\bi am(?= \w)", "I'm"),
    (r"(?<!of )\b(you|we|they) are(?= \w)", r"\1're"), (r"\b(i|you|we|they|it|he|she) will(?= \w)", r"\1'll"),
    (r"\b(do|does|did|is|are|was|were|could|would|should|have|has) not\b", r"\1n't"), (r"\bcan ?not\b", "can't"),
    (r"\b(centimeters|centimetres)\b", "cm"), (r"^wait (a|one|just a) (minute|moment|second)\b", "wait"),
    (r"^which one is it\b", "which one"))]
_SMALL_WORDS = {"a", "an", "the", "just", "like", "that", "this", "to", "in", "on", "of", "you", "me", "my", "your", "because",
                "about", "for", "from", "with", "all", "as", "at", "if", "when", "what", "how", "why", "been", "her", "his"}


def said_shorter(text):
    """The same line as people say it, for a bubble it is too long for: WHAT IS THAT?
    -> WHAT'S THAT?, ARE YOU NOT WORRIED? -> NOT WORRIED? Fixed rules on purpose: asked
    for a shorter line the built-in AI also wrote LET'S K., and found it fine (2026-12-23)."""
    out, seen = [], [text or ""]
    parts = re.findall(r"[^.!?\u2026]+[.!?\u2026]*\s*|[.!?\u2026]+\s*", text or "")
    short = []
    for p in parts:
        for find, put in _SAID:
            p = find.sub(put, p)
        short.append(p)

    def bare_(p):
        for start in (r"are you (?=\w)", r"(it's|i'm) (?=\w)", r"((?:yeah|yes|ah|oh|well), )(?:that's|it's) (?=\w)"):
            m = re.match(start, p, re.I)
            rest = p[m.end():] if m else ""
            words = re.findall(r"[a-z']+", rest.lower())
            if words and words[0] not in _SMALL_WORDS and (len(words) > 1 or len(words[0]) > 2) and "," not in p[:3]:
                if start.startswith("are") and "?" not in p:
                    continue
                return (m.group(1) if start.startswith("((") else "") + rest
        return p
    for t in ("".join(short), "".join(bare_(p) for p in short)):
        t = t.upper() if (text or "").isupper() else t[:1].upper() + t[1:]
        if t not in seen and len(t) < len(text):
            seen.append(t)
            out.append(t)
    return out


def is_gasp(text):
    """A breath held, without a letter: ……っ！  っ！！"""
    return bool(re.fullmatch(r"[っッ]+", bare(text))) and re.search(r"[！!]", text) is not None


def settle_reading(text, sure):
    """A bubble only the bubble search found: lettering so stylised that the
    finder passed it by, nearly always a moan. -> the text to go on with, or ""
    to leave the bubble as drawn."""
    t = bare(text)
    if not t:
        return ""
    if re.match(r"[○〇◯OＯ0０]{1,2}く", t):
        return "〇〇くん～"                                   # she calls his name
    if _KATAKANA.fullmatch(t) and sure >= 0.8:
        return ""                                            # パン: an impact taken for a bubble
    if is_moan(text):
        return re.sub(r"(?<=[ッっ])い+$", "", text.strip())
    if sure >= 0.9 or (sure >= 0.6 and is_chopped(text)):
        return text
    if re.fullmatch(r"[ぁ-ヴ]+", t) and len(t) <= 7:           # おいし, はいはい, ガッッ: a guess
        first = t.translate(_SMALL)[0]
        return (first if first in _FIRST else "お") + "ッ"
    return ""


def is_chopped(text):
    """One piece of a sentence spoken in gasps: 溶けっ るっ, マっ ジっ."""
    t = bare(text)
    return bool(re.fullmatch(r".{1,3}[っッ](.{1,3}[っッ])*|.{1,2}[○〇◯].{1,2}[っッ]", t)) and not is_moan(text)


def pieces_of(texts):
    """Which of a page's texts are one sentence spoken in gasps -> indices."""
    sure = [i for i, t in enumerate(texts) if is_chopped(t)]
    if len(sure) < 3:
        return []
    return [i for i, t in enumerate(texts) if i in sure
            or (len(bare(t)) == 1 and not is_moan(t) and re.fullmatch(r"[ぁ-ヴ]", bare(t)))]


def is_unfinished(text):
    """Broken off in the middle of a sentence (したほうが). Not a label (３９歳,
    ※３０分前) and not a whole sentence that merely has no full stop."""
    t = (text or "").strip()
    return len(t) >= 8 and re.search(r"(ほうが|より|けれど|けど|から|ので|のに|たら|れば|なら|[がをにはと])$", t) is not None


def _syllables(word):
    """seriously -> se, rious, ly (rough: a vowel group each, no lone letters)"""
    parts = re.findall(r"[^aeiouy]*[aeiouy]+(?:[^aeiouy]+$|[^aeiouy](?=[^aeiouy]))?|[^aeiouy]+$", word, re.I)
    if "".join(parts) != word or len(parts) < 2:
        return [word]
    if re.search(r"[^aeiouyl]e[^a-z]*$", word, re.I):       # a silent e at the end
        parts[-2:] = ["".join(parts[-2:])]
    return parts


def spread(sentence, n):
    """An English sentence over n bubbles, in order; by syllable when it has
    fewer words than bubbles, as the Japanese does."""
    words = sentence.split()
    if n <= 1 or not words:
        return None
    # (text, starts a new word?)
    bits = [(w, True) for w in words]
    while len(bits) < n:
        k = max((k for k in range(len(bits)) if len(_syllables(bits[k][0])) > 1),
                key=lambda k: len(bits[k][0]), default=None)
        if k is None:
            return None
        syl = _syllables(bits[k][0])
        bits[k:k + 1] = [(syl[0], bits[k][1]), ("".join(syl[1:]), False)]
    total, out, k = sum(len(b[0]) for b in bits), [], 0
    for i in range(n):
        left, goal = n - i - 1, total * (i + 1) / n
        first = k
        k += 1
        while len(bits) - k > left and (left == 0 or
                                        sum(len(b[0]) for b in bits[:k]) + len(bits[k][0]) / 2 <= goal):
            k += 1
        part = "".join((" " if b[1] and m else "") + b[0] for m, b in enumerate(bits[first:k]))
        out.append(part if left == 0 else part.rstrip(",.") + "-")
    return out


if __name__ == "__main__":
    import sys
    ok = True

    def check(name, cond, extra=""):
        global ok
        print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond else "   %r" % (extra,)))
        ok = ok and bool(cond)
    check("moans are known", all(map(is_moan, ("はぁッ", "おッ", "お～～～", "あッい", "ふ〜〜〜っふ〜っ", "んおっ！！", "はッはッ",
                                              "くっ．．．", "はぁ〜ん", "は～…"))))
    check("drawn-out and repeated お", all(map(is_moan, ("おお～", "おお〜〜〜", "おッおッ", "んおお～")))
          and not is_moan("おお") and english("おッおッ") == "OH! OH!" and english("おお～") == "OOOH~")
    said = ("はい．．．ッ", "はいい．．．ッ", "いい", "うん．．．", "おい", "ん？今", "しあわせえ", "イク", "好き", "すごいよぉ", "あらあら")
    check("words are not moans", not any(map(is_moan, said)), [x for x in said if is_moan(x)])
    got = [english(x) for x in ("はぁッ", "おッ", "お～～～", "あッい", "はッはッ", "は～…", "はぁ〜ん", "んおっ！！", "くっ．．．")]
    check("fixed wording", got == ["HAH!", "OH!", "OOOH~", "AH!", "HAH! HAH!", "HAAH~", "HAAH~", "MMN!", "NGH..."], got)
    check("the same sound in fewer letters", shorter("HAH!") == ["HAH", "HA!", "HA"] and shorter("MMMH~")[-1] == "MM"
          and shorter("HAH! HAH!") == ["HAH HAH"] and not shorter("HAND!") and not shorter("AH"), shorter("HAH!"))
    got = [said_shorter(x)[-1:] for x in ("WHAT IS THAT...", "ARE YOU NOT WORRIED...?", "WAIT A MINUTE...", "YEAH, THAT'S TRUE.",
                                          "IT'S NOT BAD...?", "HOW MANY CENTIMETERS IS IT...?", "It is hot. Do not go!")]
    check("a line as people say it", got == [["WHAT'S THAT..."], ["NOT WORRIED...?"], ["WAIT..."], ["YEAH, TRUE."],
                                             ["NOT BAD...?"], ["HOW MANY CM IS IT...?"], ["Hot. Don't go!"]], got)
    check("nothing that would lose its sense", not any(map(said_shorter, (
        "IT'S JUST...", "THAT'S THE THING.", "I KNOW WHAT IT IS.", "WHAT IS IT?", "ARE YOU?", "I'M IN", "WELL, IT'S..."))),
        [said_shorter(x) for x in ("IT'S JUST...", "I KNOW WHAT IT IS.", "WHAT IS IT?")])
    check("a question is not a moan", [english(x) for x in ("ん？", "え？", "はぁ？", "あ？")] == ["HM?", "HUH?", "HUH?", "AH?"])
    check("only a broken-off sentence is unfinished", is_unfinished("同い年の女の子とお付き合いしたほうが")
          and not any(map(is_unfinished, ("３９歳", "※３０分前", "チョコアイス", "首引き恋慕", "それじゃあ部屋に戻るね"))))
    check("drawn sounds are known", all(map(is_sound, ("パン", "ガチャ", "ビュルルルッ", "ぬぷ～", "どろ～", "もみ")))
          and not any(map(is_sound, ("おじゃましました～", "※３０分後", "後ろづけ", "ありがとね"))))
    check("a stretched word is said, not a sound", not any(map(is_sound, ("デッッッカッ", "ヤッッバ", "スゴッ", "マジッ")))
          and all(map(is_sound, ("ドキッ", "ガシャッッ"))))
    check("a feeling drawn beside a head is a sound", all(map(is_sound, ("わく", "わくわく", "ぞくっ", "どきどき")))
          and not any(map(is_sound, ("わくわくする", "にこにこして", "きらい"))))
    check("a stylised bubble: moan, name, impact, word", [settle_reading(*x) for x in (
        ("おいし", .7), ("OOくくん", .89), ("パン", .94), ("？", .82), ("あッい", .5))] == ["おッ", "〇〇くん～", "", "", "あッ"])
    check("a chopped sentence is noticed", all(map(is_chopped, ("溶けっるっ", "マっジっ", "でっ", "ち〇こっ")))
          and not any(map(is_chopped, ("おッ", "はぁッ", "サンキュー！", "かわいいっ"))))
    check("single letters join their sentence", pieces_of(["マっ", "おッ", "ジっ", "でっ", "ち", "あ", "るっ"]) == [0, 2, 3, 4, 6]
          and pieces_of(["でっ", "ち", "パン"]) == [])
    s = spread("My cock is seriously melting!", 4)
    check("and spread over its bubbles", s and len(s) == 4 and s[-1] == "melting!", s)
    s = spread("Seriously, my cock is melting!", 7)
    check("fewer words than bubbles: by syllable", s and len(s) == 7 and
          re.sub(r"[-, ]", "", "".join(s)) == "Seriouslymycockismelting!", s)
    check("nothing to split: said so", spread("Oh no", 4) is None)
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)
