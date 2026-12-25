"""
mt_say  -  short lines a language model gets wrong: replies, stammering, laughs, sounds
=======================================================================================
Written for InkChange. In two whole books (1843 texts, 2026-12-24) most of the odd
short lines were not hard Japanese at all: は．．．はいっ came out as a moan (HAAH~), ハイ！ as
HI!, あの as THAT, laughter as AAAH~, ぐに as GUNI, かくれんぼ as KAKURENBO. They get fixed
wording here, or go to the translator in the form it knows. English only.

    fixed(text)               the English of a reply, a laugh or a drawn sound, or ""
    stammer(text)             りょ．．．了解 -> 了解 (the English gets its R-... back: stutter())
    plain(text)               くっさ -> くさい: the word without the stress the letters show
    romaji(text, answer)      words of the answer that are the Japanese spelled out

MT_SAY=0 turns it off.
"""
import os
import re

MARKS = r"\s\u3000~〜～ー－\-―─—.．…・･、。,！!？?♡♥❤♪゛゜\"'“”「」『』ｖ"
_BARE = re.compile("[" + MARKS + "]+")
_HIRA = {k: k - 96 for k in range(ord("ァ"), ord("ヶ") + 1)}
_BIG = str.maketrans("ぁぃぅぇぉ", "あいうえお")


def enabled():
    return os.environ.get("MT_SAY", "1") not in ("0", "false", "no")


def _kana(text):
    """Only the letters, in hiragana, without marks."""
    return _BARE.sub("", text or "").translate(_HIRA)


def _dressed(text, words):
    """The English with the marks the Japanese has: ...YES!  UM..."""
    if words[-1] in "!?.~":
        return words
    head = "..." if re.match(r"\s*[．.…・]{2,}", text) else ""
    tail = re.search(r"[" + MARKS + "]*$", text).group(0)
    asks, loud = re.search("[？?]", tail), re.search("[！!]", tail)
    end = ("?!" if asks and loud else "?" if asks else "!!" if len(re.findall("[！!]", tail)) > 1 else "!" if loud or re.search("[っッ]\\s*$", text)
           else "..." if re.search(r"[．.…・]{2,}", tail) else "-" if re.search("[ー―─—]$", tail) and len(_kana(text)) < 3 else ".")
    return head + words + end


# Whole lines. Only what means the same wherever it is said.
_REPLY = {"ちょ": "Hey", "はい": "Yes", "はーい": "Yes", "いえ": "No", "いいえ": "No", "いや": "No", "いやいや": "No, no", "うん": "Yeah",
          "うんうん": "Yeah, yeah", "ううん": "No", "えっと": "Um", "えと": "Um", "ええと": "Um", "えーと": "Um", "あの": "Um",
          "あのう": "Um", "おい": "Hey", "ほら": "Look", "うむ": "Mm-hm", "ふう": "Phew", "やば": "Oh crap", "やばい": "Oh crap",
          "うわ": "Whoa", "うわあ": "Whoa", "まじ": "Seriously", "まじか": "Seriously", "まじで": "Seriously",
          "すげ": "Wow", "すげえ": "Wow", "すご": "Wow", "おっけ": "Okay", "おっけえ": "Okay", "どうも": "Thanks",
          "まさか": "No way", "どすけべ": "Pervert", "なるほど": "I see", "そうか": "I see", "そっか": "I see", "しまった": "Oh no", "しまっ": "Oh no", "おま": "You", "ごめん": "Sorry", "すまん": "Sorry"}

# Drawn sounds by their first letters, the wording English editions use.
_SOUND = [(re.compile(a), b) for a, b in (
    (r"(ぐっ?ちゃ|ぐっ?ちゅ|く[っ]?ちゅ|ぬっ?ちゅ|ぬっ?ち|ぬっ?ちゃ|ぬっ?ぷ|にゅっ?ぷ|ぐっ?ぽ|ぐっ?ぼ|じゅっ?ぽ|じゅっ?ぷ|ずっ?ぷ|ずっ?ぽ|ぐっ?じゅ|にちゃ|べちゃ|びちゃ)", "Squelch"),
    (r"(ぐに|むに|もに|ふに|ぷに|むぎゅ|むにゅ)", "Squish"), (r"(もみ|ぎゅう?|ぎゅむ)", "Squeeze"), (r"(ぐりっ?|ごり)", "Grind"),
    (r"(ど?[びぴ]ゅっ?|ど[ぷぴ]ゅ?)", "Spurt"), (r"(びく|ぴく|ひく)", "Twitch"),
    (r"(ぢゅ?る|じゅ?る|ずず|ぺろ|れろ)", "Slurp"), (r"(ぱん|ばし|べし|びし)", "Smack"), (r"(ぽた|ぼた)", "Drip"),
    (r"(どき|どく|ばく|どっく)", "Ba-dump"), (r"(ごくり?|ごっくん?)", "Gulp"), (r"(ぎし|みし)", "Creak"),
    (r"(がちゃ|かちゃ)", "Clack"), (r"(ばたん|ばん)", "Slam"), (r"(ぞく|ぞわ)", "Shiver"), (r"(ぶるん?|ぷるん?|たぷ)", "Jiggle"),
    (r"(ぼと|ぼとり)", "Plop"), (r"(がさ|ごそ)", "Rustle"), (r"(がた)", "Rattle"), (r"(きゅん)", "Throb"), (r"(あせあせ)", "Fluster"), (r"(しゅん)", "Droop"), (r"(ぶひゅ?|ふご)", "Snort"), (r"(こんこん|とんとん)", "Knock"))]
_SOUND_END = r"(?:[っんりゅうぅ]|る|\1|[ぼぽちぷ]ゅ?)*"


def sound(text):
    """ぐに -> Squish, ビュルルッ -> Spurt; "" when it is no sound, or an unknown one."""
    t = _kana(text)
    if not 2 <= len(t) <= 12 or t in ("ぬち", "ばん", "どく", "ぎゅう", "がた") and not re.search("[っッァ-ヺ]", text):
        return ""
    for start, word in _SOUND:
        m = re.match(start, t)
        if m and re.fullmatch(start.pattern + _SOUND_END, t):
            return word
    return ""


def laugh(text):
    """あははっ -> Ahaha, ふふふ -> Heh heh. はっはっ is panting, not laughter."""
    t = _kana(text)
    if re.fullmatch("[あぁ]はは+っ*", t):
        return "Ahaha"
    if re.fullmatch("はは+っ*", t) and re.search("[はハ]{2}", text) and not re.search("[ぁァ♥♡]", text):
        return "Haha"
    if re.fullmatch("ふふ+っ*", t) and re.search("[ふフ]{2}", text) and not re.search("[ぅゥ♥♡]", text):
        return "Hehe"
    return "Hehe" if re.fullmatch("へへ+っ*", t) and re.search("[へヘ]{2}", text) else ""


def _reply(kana):
    """The table, for a word drawn out or cut short: はいぃ, はいっ."""
    if kana in _REPLY:                                       # しまっ... has its っ for a reason
        return _REPLY[kana]
    k = kana.translate(_BIG).rstrip("っ")
    k = k if k in _REPLY else k.replace("っ", "")            # ヤッバい
    if k in _REPLY:
        return _REPLY[k]
    k = re.sub(r"(.)([あいうえお])\2*$", lambda m: m[1] + m[2] if m[1] != m[2] else m[1], k)
    return _REPLY.get(k, "")


def stammer(text):
    """The line without its stammered start: りょ．．．了解 -> 了解, はっはい -> はい, かっかくれんぼ ->
    かくれんぼ. The same line when nobody stammers. The start must be how the word begins."""
    m = re.match(r"([ぁ-ゖァ-ヺ])\1{2,}(?=[一-龯ぁ-ゖァ-ヺ])", text or "")
    if (m and m[1] not in "あいうえおんはひふへほぁぃぅぇぉっアイウエオンハヒフヘホッ"
            and re.search("[^%sっッー\\W]" % m[1], text[m.end():])):      # ままま待って: no dots between
        try:
            import mt_context
            rest = text[m.end():]
            for whole in (rest, m[1] + rest):                 # ままま待って: 待って, ここここれは: これは
                first = mt_context._tag(whole)[0]
                reading = (getattr(first.feature, "kana", "") or first.surface).translate(_HIRA)
                if len(reading) > 1 and not getattr(first, "is_unk", False) and reading.startswith(m[1].translate(_HIRA)):
                    return whole
        except Exception:
            pass
    m = re.match(r"(\s*[．.…・―─—ー]*)([きしちにひみりぎじびぴキシチニヒミリギジビピ][ゃゅょャュョ]|[ぁ-ゖァ-ヺ])([っッ]?[．.…・、ー\s]*)(?=[ぁ-ゖァ-ヺ一-龯])", text or "")
    if not m or not m[3]:
        return text
    rest, first = text[m.end():], m[2].translate(_HIRA)
    if re.match("[っッ]", m[3]) and len(m[3]) == 1 and not (rest[:1].translate(_HIRA) == first or re.match("[一-龯]", rest)):
        return text
    begins = _kana(rest)
    if re.match("[一-龯]", rest):
        try:
            import mt_context
            begins = (getattr(mt_context._tag(rest)[0].feature, "kana", "") or "").translate(_HIRA)
        except Exception:
            return text
    if not begins.startswith(first) or len(_kana(rest)) < 2:
        return text
    if re.fullmatch("[あはふほおうんえひくぐ]+[っぁぅぉん]*(?:[あはふほおうんえひくぐ]*[っぁぅぉん]*)*", _kana(rest)) and not _reply(_kana(rest)):
        return text                                           # はっはっ, あ…あん: breath
    return m[1] + rest


def stutter(english):
    """Understood! -> U-Understood!   The -> Th-The"""
    m = re.match(r"([^A-Za-z]*)((?:[Tt]h|[Ww]h|[Ss]h|[Cc]h|[A-Za-z]))(.*)", english or "", re.S)
    if not m or re.match(r"[^A-Za-z]*[A-Za-z]{1,3}[-.…]{1,3} ?[A-Za-z]", english):
        return english
    start = m[2] if len(m[2]) == 1 or m[2].lower() != "wh" else m[2][0]
    return m[1] + start + "-" + m[2] + m[3]


def fixed(text):
    """The English of a line that is only a reply, a laugh or a sound; "" for all others."""
    if not enabled():
        return ""
    clean = stammer(text)
    kana = _kana(clean)
    if not kana or re.search("[^ぁ-ゖ]", kana):
        return ""
    if kana in ("そうか", "そっか") and re.search("[？?]", text):
        return ""                                            # is that so? the sentence tells
    if kana == "いや" and re.search("[~〜～ー]", text):
        return ""                                            # いや～ is "well", "wow", "no": the sentence tells
    if re.search("[？?]", text) and kana.rstrip("っ") in ("はい", "うん", "いや", "あの", "いえ", "すご"):
        return "" if kana[:2] != "はい" else "Huh?"
    words = laugh(clean) or _reply(kana)
    if not words:
        # あ．．．いえ, は．．．はい after another breath: the breath, then the reply
        m = re.fullmatch(r"\s*[．.…]*([あえうんは])[ぁぇぅっッ]*[．.…、！!]+\s*([ぁ-ゖァ-ヺっッー]+[" + MARKS + "]*)", text)
        tail = _reply(_kana(m[2])) if m else ""
        if tail:
            return {"あ": "Ah", "え": "Eh", "う": "Uh", "ん": "Mm", "は": "Ah"}[m[1]] + "... " + _dressed(m[2], tail).lstrip(".")
        s = sound(text)
        return _dressed(text, s) if s and not re.search("[？?]", text) else ""
    out = _dressed(clean, words)
    return stutter(out) if clean != text else out


# くっさ, すっげ, でっか: an adjective cut short and stressed. The translator knows the word itself.
_PLAIN = (("くっさ", "くさい"), ("すっげぇ", "すごい"), ("すっげえ", "すごい"), ("すっげ", "すごい"), ("すげぇ", "すごい"), ("すげえ", "すごい"), ("でっか", "でかい"), ("ちっさ", "小さい"), ("おっも", "重い"),
          ("はっず", "恥ずかしい"), ("きっつ", "きつい"), ("うっま", "うまい"), ("さっむ", "寒い"), ("あっつ", "熱い"), ("こっわ", "怖い"),
          ("やっば", "やばい"), ("やば", "やばい"), ("なっが", "長い"), ("えっろ", "エロい"), ("はずい", "恥ずかしい"))


# Sayings the built-in AI takes word for word: asked 88 common ones it got about 30 wrong
# (YOU SMELL LIKE WATER for 水くさいぞ, MIA LOSES HER EYES for ミアの目がなくなる; 2026-12-24).
# When one is on the page, the AI is told what it means. Endings stay open: 腕が鳴る, 鳴った.
IDIOMS = [(re.compile(a), b) for a, b in (
    (r"の目[がもは](?:なくな|無くな|ない|無い|なけれ|なかっ)", "that person is not watching"),
    (r"の目が(?:ある|あっ|あれば|光)", "that person is watching"),
    (r"目をかけ(?:て|る|た)", "to favor and look after someone"),
    (r"大目に見", "to let it slide, to overlook it"),
    (r"目が回る(?:よう|ほど|忙)", "extremely busy"),
    (r"猫の手も借り", "so busy that any help would do"),
    (r"骨が折れ(?:る(?:仕事|作業|な|よ|ぜ)|そう)", "it is hard work"),
    (r"耳が痛(?:い|く)", "that hits home, true but hard to hear"),
    (r"手[がは]離せな", "to be too busy right now"),
    (r"手[がは]足り(?:な|て)", "to be short of helpers"),
    (r"腕が鳴", "to be eager to show what one can do"),
    (r"腕[をが]上(?:げ[たてる]|が)", "to have become better at it (or simply to raise the arm)"),
    (r"腹を(?:くく|括)", "to make up one's mind, to be ready for the worst"),
    (r"胸が(?:躍|踊|高鳴)", "to be excited"),
    (r"肩を落と", "to be disappointed"),
    (r"首を長くし", "to look forward to it, to wait eagerly"),
    (r"舌を巻", "to be amazed"),
    (r"歯が立た", "to be no match for it"),
    (r"気が利[くいか]", "to be thoughtful"),
    (r"息[がを](?:合っ|合わせ|ぴったり)", "to be perfectly in sync"),
    (r"水に流", "to let bygones be bygones"),
    (r"水[くぐ臭]さ?い", "to be too distant for a friend"),
    (r"油を売", "to waste time, to slack off"),
    (r"(?:釘|くぎ|クギ)を(?:刺|さ)", "to give a clear warning"),
    (r"棚に(?:上げ|あげ)", "to ignore one's own faults"),
    (r"馬が合", "to get along well"),
    (r"猫を?(?:かぶ|被)", "to pretend to be nice and harmless"),
    (r"虫が(?:いい|良い|よすぎ|良すぎ)", "to ask too much, to be selfish"),
    (r"お茶を(?:濁|にご)", "to dodge the question"),
    (r"さばを読|サバを読|鯖を読", "to lie about a number or one's age"),
    (r"白黒(?:つけ|付け|はっきり)", "to settle who is right"),
    (r"一肌(?:脱|ぬ)", "to help out"),
    (r"尻に(?:敷|し)か", "to be bossed around by one's partner"),
    (r"尻(?:ぬぐ|拭)い", "to clean up someone else's mess"),
    (r"顔を立て", "to let someone save face"),
    (r"顔から火", "to be terribly embarrassed"),
    (r"合わせる顔[がも]", "to be too ashamed to face someone"),
    (r"話が早(?:い|く)", "that makes things easy"),
    (r"(?:しら|シラ|白)を切", "to play dumb"),
    (r"(?:かま|カマ|鎌)を(?:かけ|掛け)", "to trick someone into telling"),
    (r"けじめを", "to take responsibility"),
    (r"足を洗(?:う|っ(?:た|て[たいる]))", "to quit the shady life (or simply to wash the feet)"),
    (r"足[がも]つ(?:く|か|い)", "to be traced, to leave a trail (or to reach the ground)"),
    (r"頭[がも](?:上が|あが)ら", "to be no match for someone, to owe them a lot"),
    (r"(?:けり|ケリ)を(?:つけ|付け)", "to settle it once and for all"),
    (r"^[．.…\s]*やられたっ?(?=[ー～〜！!．.…っッ\s]*$)", "they got me, I have been beaten"),
    (r"手も足も出", "to be helpless against it"),
    # everyday turns it takes the wrong way round (a third artist's book, 2026-12-24): YOU SHOULDN'T
    # HAVE COME for 来るんじゃ無かった, DON'T WEAR IT for 着ない, WE'RE DISMISSED for 解散
    (r"^[\s．.…]*来るんじゃ(?:な|無)かった(?!ら|の?\s*[？?])", "I shouldn't have come"),
    (r"(?<!来る)んじゃ(?:な|無)かった(?!ら|の?\s*[？?])", "the speaker regrets it: I shouldn't have ..., never 'you'"),
    (r"[ばら](?:良|よ)かった(?=[\s．.…！!のな]*$)", "a wish that came too late: I should have, if only"),
    (r"^[\s．.…]*(?:着|来|行か|し|やら|見|食べ|飲ま|言わ|帰ら|待た|使わ|買わ|寝|負け|逃げ|泣か|会わ|聞か|教え)(?:な|無)い(?=[\s．.…！!。]*$)",
     "the speaker about themselves: I don't or I won't, never an order"),
    (r"そんな(?:に)?待ってな", "I have not been waiting long"),
    (r"付き合いたて", "a couple who only just started dating"),
    (r"^[\s．.…]*付き合う(?=[よわぜ]?[っ\s．.…！!。]*$)", "I'll come along (not: to date)"),
    (r"付き合わせ", "to drag someone along, to make them sit through it"),
    (r"(?:くらい|ぐらい|ちょっと|少し|買い物に?)付き合(?=[っえい])", "to come along and keep someone company (not: to date)"),
    (r"(?:これ|コレ|ここ|今日は|こと)で解散", "let's call it a day"),
    (r"勝手に(?:し|やっ)て(?![るい])", "do as you like, suit yourself"),
    (r"別に(?:どこで|何で|なんで|どっちで|どれで)も(?:い|良)い", "I don't mind, any is fine with me"),
    (r"胸を?(?:潰|つぶ)し", "to bind one's chest flat"),
    (r"臭そう", "it probably stinks there"),
    (r"(?:お)?世辞の(?:一つ|ひとつ)", "at least a word of polite praise"),
    (r"だっけ(?=[\s．.…？?]*$)", "trying to remember: what was it again?"),
    (r"調子に乗", "to get cocky"), (r"空気[をが]?読", "to read the room"), (r"面倒を?見", "to look after someone"),
    (r"顔が広", "to know many people"), (r"口が(?:すべ|滑)", "to let something slip"), (r"口が(?:堅|固)", "to be able to keep a secret"),
    (r"根に持", "to hold a grudge"), (r"図星", "right on the mark"), (r"八つ当たり", "to take one's anger out on someone else"),
    (r"自業自得", "it is one's own fault"), (r"ドタキャン", "to cancel at the last minute"), (r"割り勘", "to split the bill"),
    (r"お(?:互|たが)い(?:様|さま)", "that goes for both of us, we are even"), (r"お(?:先|さき)に失礼", "I am leaving now, see you"),
    (r"お疲れ(?:様|さま)", "good work today (a greeting)"), (r"お邪魔します", "said when entering a home: excuse me for coming in"),
    (r"^[\s．.…]*いただきます", "said before a meal: let's eat"), (r"ごちそう(?:様|さま)", "said after a meal: thank you, that was good"),
    (r"(?:行|い)ってきます", "said when leaving home: I'm off"), (r"(?:行|い)ってらっしゃい", "said to someone leaving home: see you later"),
    (r"ただいま(?=[\s．.…！!ー～〜]*$)", "said when coming home: I'm home"), (r"おかえり", "said to someone coming home: welcome back"),
)]


def idioms(lines):
    """{the words on the page: what they mean}"""
    found = {}
    if enabled():
        for line in lines:
            for pattern, means in IDIOMS:
                m = pattern.search(line)
                if m:
                    found.setdefault(m.group(0), means)
        # お腹空いてないですか？ - 空いてない: the answer says only "am not"
        if any(re.search(r"(?:腹|おなか).{0,3}(?:空|す)[いか]", x) for x in lines):
            for line in lines:
                m = re.match(r"[\s．.…]*(空いて(?:な|無)い)", line)
                if m:
                    found.setdefault(m.group(1), "the answer about being hungry: I'm not hungry")
    return found


def _unstretched(text):
    """や－ら－れ－た－っ！ -> やられたっ！  Three or more different letters, each held: うーうーうー stays."""
    def short(m):
        letters = re.sub("[ー〜～]", "", m.group(0))
        return letters if len(set(letters)) >= 3 else m.group(0)
    return re.sub("(?:[ぁ-ゖァ-ヺ][ー〜～]+){3,}", short, text)


def plain(text):
    """くっさ．．． -> くさい．．．  Only as a word of its own, so やばかった stays."""
    if not enabled():
        return text
    text = _unstretched(re.sub("([っッ])[っッ]+", r"\1", text)).replace("バイプ", "バイブ").replace("ベンギン", "ペンギン")          # no such words: a misread mark
    text = re.sub(r"^([\s．.…]*空いて(?:な|無)い)(?=[ァ-ヺ一-龯])(?!席|部屋|場所|所|時間|日|店|椅子|穴)", r"\1。", text)      # not hungry. I had popcorn
    for short, word in _PLAIN:
        either = "".join("[%s%s]" % (c, chr(ord(c) + 96)) if "ぁ" <= c <= "ゖ" else c for c in short)
        text = re.sub(r"(?<![ぁ-ゖァ-ヺ一-龯])(?:%s)[っッ]?(?=[%s]|$)" % (either, MARKS), word, text)
    return text


_KNOWN = set("haha ahaha hehe hahaha hehehe senpai sensei manga anime hentai otaku oni ninja samurai sake ramen sushi yukata kimono "
             "onsen futon tatami bento katana shogun dojo karate judo sumo tofu miso udon soba mochi matcha konbini kohai "
             "emoji karaoke tsunami haiku origami geisha ronin yakuza yokai kami doujinshi cosplay hai baka are sore kore come to no so".split())


def _squeezed(word):
    return re.sub(r"(.)\1+", r"\1", re.sub("[^a-z]", "", word.lower())).replace("ou", "o").replace("uu", "u")


def romaji(text, answer, names=()):
    """The answer's words that only spell the Japanese in Latin letters: かくれんぼ -> KAKURENBO.
    Words with Chinese letters are not looked at: there it is a name (優斗 -> Yuto)."""
    import mt_context
    spelled, own = {}, {_squeezed(p) for n in names for p in str(n).split()}
    for part in re.findall("[ぁ-ゖァ-ヺー]+(?:[．.…っッ]+[ぁ-ゖァ-ヺー]+)*", text or ""):
        bits = [part] + re.split("[．.…]+", part)
        try:
            toks = mt_context._tag(part)
            own |= {_squeezed(str(getattr(w.feature, "lemma", "") or "").split("-")[-1]) for w in toks}      # ゼロ-zero
            toks = [w.surface for w in toks]
            bits += toks + ["".join(toks[a:b]) for a in range(len(toks)) for b in range(a + 2, min(len(toks), a + 4) + 1)]
        except Exception:
            pass
        for b in bits:
            if len(b) > 1:
                spelled.setdefault(_squeezed(mt_context.romaji(b.replace("っ", "").replace("ッ", ""))), b)
    found = []
    for word in re.findall(r"[A-Za-z][A-Za-z'-]*", answer or ""):
        w = _squeezed(re.sub(r"(?i)-(san|kun|chan|sama|senpai|sensei|dono)$", "", word))
        w = w if w in own else _squeezed(word)
        if len(w) >= 4 and w in spelled and w not in own and word.lower() not in _KNOWN and w not in _KNOWN:
            found.append((word, spelled[w]))
    return found


_WORDS = {"すけべ": "エロい人", "すいつく": "吸い付く"}


def _soft(word):
    """Without the two little strokes: Maeda and Maeta are the same."""
    return _squeezed(word).translate(str.maketrans("dgzbpj", "tkshhs"))


def english(text, answer, again, names=(), raw=""):
    """The answer without Japanese spelled out in Latin letters. again(line): asks the
    translator once more. "" = the line is only such sounds: it stays as it is drawn."""
    if not enabled():
        return answer
    alone = _BARE.sub("", text or "")                          # ゆん -> YUN: too short for romaji() below
    if re.fullmatch("[ぁ-ゖ]{2}", alone) and _squeezed(answer or "") not in {_squeezed(str(n)) for n in names} | _KNOWN | {"yo", "hi"}:
        import mt_context
        if _squeezed(answer or "") == _squeezed(mt_context.romaji(alone)):
            return ""
    if "先輩" in (text or ""):                                 # THE CUTE SENIOR
        answer = re.sub(r"\b(?:(?:the|my|your) (?=senior|upperclass))?(?:seniors?|upperclass(?:man|men))\b(?! (?:year|citizen))",
                        lambda m: "SENPAI" if m[0].isupper() else "senpai", answer or "", flags=re.I)
    left = romaji(text, answer, names) or (romaji(raw, answer, names) if raw else [])      # raw: as it was read
    for word, kana in left:
        name = next((n for n in names if len(_squeezed(str(n))) > 3 and _soft(str(n)) == _soft(word)), None)
        known = name or laugh(kana) or _reply(_kana(kana)) or sound(kana)
        if known:
            answer = answer.replace(word, known, 1)
    left = romaji(text, answer, names)
    if not left:
        return answer
    line = text
    try:
        import mt_context
        for _word, kana in left:                              # かくれんぼ -> 隠れん坊: that one it knows
            w = mt_context._tag(kana)
            if (kana not in _WORDS and not mt_context._just_sound(kana, [text]) and _kana(kana) not in _WORDS and re.fullmatch("[ァ-ヺー]+", kana)
                    and (len(kana) > 3 or len(w) == 1 and not getattr(w[0], "is_unk", False))):
                return answer                             # one word in katakana: a name (ネム -> Nemu)
            form = _WORDS.get(_kana(kana)) or (
                str(getattr(w[0].feature, "lemma", "") or "").split("-")[0] if len(w) == 1 else "")
            if form and re.search("[一-龯]", form):
                line = line.replace(kana, form)
    except Exception:
        pass
    new = again(line) if again and line != text else ""
    if new and not romaji(text, new, names):
        return new
    letters = len(re.sub("[^A-Za-z]", "", answer))
    spoken = bool(re.search("[一-龯]", text or ""))           # with a real word in it the line is no sound (MA-MA, WAIT.)
    if sum(len(w) for w, _k in left) * 2 >= letters and not spoken:
        return ""
    for word, _kana_ in left:                                 # GOOD... GIMO... YES -> GOOD... YES
        cut = re.sub(r"(^|[.…!?♥~,]\s*)\*?%s\*?(?:[.…!?♥~,]+\s*|$)" % re.escape(word), r"\1", answer, count=1).strip()
        if re.search("[A-Za-z]{2}", cut) or not spoken:
            answer = cut
    return answer
