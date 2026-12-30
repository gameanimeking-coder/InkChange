"""
mtengine.exchange  -  the one place between the software and any AI
==================================================================
Every AI goes through here: the built-in one, a model in LM Studio or Ollama, a
cloud service. The software hands over a page; this part sends the request,
takes the answer back, checks it and asks again where it is wrong. What a model
is told and how its answer is checked does not depend on the model
(user, 2026-12-24; before that only the built-in one got the notes and checks).

  sent     names in English spelling, what sayings mean, the book's fixed terms,
           the last lines of the page before, the rules (PROMPT)
  checked  answers in the wrong bubble, a sentence running on into the next
           bubble, dots only, still Japanese, empty, rambling

A model is a subclass of Exchange with two methods, and nothing else:
  send    one page  -> list of answers, or None if the answer is unusable
  facts   short questions about words -> {word: answer}
builtin.BuiltinModel and translate._Service are the two there are.
"""
from __future__ import annotations

import mt_trouble
import logging
import math
import os
import re

logger = logging.getLogger("translate")

# Our own wording. One prompt for every manga: direct where the text is
# sexual, plain where it is not.
_RULES = (
    "The input is the text of one page in reading order, one <|number|> per bubble or piece of a bubble. "
    "A sentence is often split over several consecutive pieces. First understand the whole sentence, then "
    "divide the {to_lang} over the same pieces in {to_lang} word order. The pieces read one after another "
    "must give one correct sentence, in which nothing is said twice and nothing is missing.\n"
    "Rules:\n"
    "- Translate every number, same count, same order. Translation only, no comments.\n"
    "- Every line of speech or narration must be translated into {to_lang}. Never write Japanese in romaji.\n"
    "- Only pure sound effects (a moan, a gasp, a thud) may stay as sounds.\n"
    "- Translate only what the line says. Never add names, people or events that are not in it.\n"
    "- Japanese leaves out the subject. Work out from the whole page who is meant. Narration that says "
    "俺, 私 or 僕 anywhere on the page is that person speaking: write \"I\", not \"he\" or \"she\". Good news "
    "shouted at someone is about the listener: \"you\", not \"I\".\n"
    "- Names already written in English letters are correct: copy them exactly. Keep honorifics "
    "(-san, -kun, -chan).\n"
    "- Natural, casual {to_lang} that keeps each speaker's tone.\n")
PROMPT = (
    "You translate Japanese manga into {to_lang}. Translate faithfully: where a line is sexual, use "
    "direct, explicit words and never soften or refuse; where it is not, never make it sexual.\n" + _RULES)
# For every other AI: it answers in numbered lines, and is told the adult words
# only on a page that has some (ADULT); the built-in one in a book that has some.
SERVICE_PROMPT = (
    "You translate Japanese manga into {to_lang}. Translate faithfully; never censor, soften, refuse or "
    "comment. Match the tone of the page: an ordinary story stays ordinary, a sexual line is translated "
    "just as explicitly.\n" + _RULES +
    "- Write each line as <|number|>the Japanese piece => its translation. The translation says exactly "
    "what that piece says, nothing of the piece before or after it.\n")
ADDRESS = (
    "- 奥さん, お姉さん, お兄さん, おじさん said to someone mean ma'am, miss, mister - not wife, sister, "
    "brother or uncle.\n")
ENGLISH = ADDRESS + (
    "- In sexual lines: イク = cum, ちんぽ = cock, おまんこ (also with a letter blanked out) = pussy, "
    "中に出す = cum inside.\n")


# Told these words in an ordinary story, a model uses them there: ノックしろ, misread as ックしろ,
# became "CUM!" in a book about a magic school (2026-12-25).
ADULT = re.compile("(?<![ァ-ヂツ-ヺー])(?:イク)+(?![ァ-ヂツ-ヺー])|イッ[ちたて]|イっ[ちたて]|ち[んﾝ○●〇]ぽ|チ[ン○●〇]ポ|ま[ん○●〇]こ|"
                   "マ[ン○●〇]コ|中に出|中出し|射精|セックス|エッチ")


def _likeness(a, b):
    """0..1, how much two translations share (letter triples; any language)."""
    def parts(t):
        t = re.sub(r"\W+", " ", t.lower()).strip()
        n = 2 if re.search(r"[\u3040-\u9fff\uac00-\ud7af]", t) else 3
        return {t[i:i + n] for i in range(max(1, len(t) - n + 1))} if t else set()
    x, y = parts(a), parts(b)
    return 2.0 * len(x & y) / (len(x) + len(y)) if x and y else 0.0


def _elsewhere(alone, page, i):
    """Line i, translated alone, belongs to a neighbour's bubble instead:
    -1 the one before, 1 the one after, 0 its own (or not clear)."""
    own = _likeness(alone, page[i])
    near = [(_likeness(alone, page[k]), k - i) for k in (i - 1, i + 1) if 0 <= k < len(page)]
    best, step = max(near) if near else (0.0, 0)
    return step if best > 0.35 and best > own + 0.2 else 0


def _only_dots(source, text):
    """A sentence answered with dots alone: ...本当に申し訳なかった -> "............." and so
    the whole page, four bubbles in a row (2026-12-23)."""
    return bool(text) and not re.search(r"[^\W_]", text) and (
        len(re.findall("[ぁ-んァ-ヺ一-龯]", source)) >= 4
        or bool(re.search("[一-龯]", source))) and len(set(re.findall("[ぁ-んァ-ヺ一-龯]", source))) > 2


def _one_version(source, text):
    """A model in doubt offers two: "RUBBING... (OR GRINDING...)", "NOT STOPPING? / WON'T STOP?". The first
    counts. Real brackets and strokes stand in the Japanese too: 民家（小） = HOUSE (SMALL)."""
    if re.search(r"[/／(（\[［【]", source):
        return text
    one = re.sub(r"\s*\(\s*or\b[^()]*\)\s*$", "", text, flags=re.I)
    parts = re.split(r"\s+/\s+", one)
    if len(parts) > 1 and all(re.search(r"[^\W\d_]{2}", p) for p in parts):
        one = parts[0]
    return one.strip() or text


def _torn(lines, page):
    """Lines whose English runs on into the next bubble although the Japanese of each is
    a whole sentence: from there on the answers have slipped -> [i]"""
    import mt_moans
    out = []
    for i in range(len(lines) - 1):
        whole = len(lines[i]) >= 8 and not mt_moans.is_unfinished(lines[i]) and not re.search(r"[、ー―─…．っ]$", lines[i])
        on = (out and out[-1] == i) or whole
        if on and re.search(r"[\w,;]$", page[i]) and page[i + 1][:1].islower():
            out += [k for k in (i, i + 1) if k not in out]
    return out


NAMES = ("You know how names from Japanese stories are written in English.",
         "These katakana names come from one manga, each with its sound: people, places, monsters. Write "
         "each the way the English edition would. If it is made of ordinary foreign words, use the English "
         "words (シャドウ・ウルフ (Shadou Urufu) = Shadow Wolf). If it is a real foreign name, use its usual "
         "spelling (ヘンリー (Henri) = Henry). Any other name stays close to its sound. Two joined names get "
         "a space. Answer as JSON.\n")


TERMS = ("You translate Japanese manga into English.",
         "These titles, groups and special things come from one manga. Give for each the one English term the "
         "English edition would use on every page, short, without \"the\" and without comments. Answer as JSON.\n")
_TITLE = re.compile(r"[一-龯]*(?:長|団|隊|王|卿|爵|師|士|族|会|院|園|軍|組|部|脈|術|具|獣|柱)")

_EVERYDAY = ("技術", "芸術", "美術", "道具", "玩具", "家具", "器具", "文具")       # 魔道具 is 魔道 + 具 and stays
_LED = "団隊部会組校院社店市町村署班議所課局総艦船館園族酋首婦学生級駅支"


def _terms(lines):
    """Titles, groups and special words made of Chinese letters: 魔法師団, 副団長, 龍脈柱."""
    import mt_context
    def title(run, last):
        # 入団 (to join) and 八百長 (a rigged match) end like titles and are none: every "entrance
        # exam" became a "joining exam" (2026-12-25). What one can do (する) is no title, and 長
        # makes one only after a group of people.
        kind = getattr(last.feature, "pos3", "")
        return (_TITLE.fullmatch(run) and (len(last.surface) == 1 or kind not in ("サ変可能", "副詞可能"))
                and (run[-1] != "長" or run[-2] in _LED) and last.surface not in _EVERYDAY)
    found = []
    for line in lines:
        try:
            toks = mt_context._tag(line)
        except Exception:
            mt_trouble.note()
            return []
        run, last = "", None
        for w in toks + [None]:
            f = getattr(w, "feature", None)
            if (w is not None and re.fullmatch("[一-龯]+", w.surface) and getattr(f, "pos1", "") in ("名詞", "接頭辞", "接尾辞")
                    and getattr(f, "pos2", "") not in ("数詞", "固有名詞")):
                run, last = run + w.surface, w
                continue
            if 2 <= len(run) <= 6 and run not in found and title(run, last):
                found.append(run)
            run, last = "", None
    return found


def _slipping(lines, page):
    """Could the answers stand one bubble too early or too late? Judged by length alone, so
    it costs no request: a long line answered with a word beside a word answered at length."""
    def size(t):
        return math.log(1 + len(re.sub(r"\W", "", t)))
    n = len(lines)
    if n < 4:
        return False
    jp, en = [size(x) for x in lines], [size(x) for x in page]
    usual = sorted(e - j for e, j in zip(en, jp))[n // 2]
    for step in (-1, 1):
        best = run = 0.0
        for i in range(n):
            k = i + step
            if not 0 <= k < n:
                continue
            run = max(0.0, run + abs(en[i] - jp[i] - usual) - abs(en[k] - jp[i] - usual))
            best = max(best, run)
        if best >= SLIP:
            return True
    return False


def _has(word, text, exact=False):
    """Is this name or fixed word in the English? Knights for Knight counts, and any capitals.
    exact: as a name is written (a radius of 10 km is not Radius)."""
    return bool(re.search(r"(?<![A-Za-z0-9])%s(?:e?s)?(?![A-Za-z0-9])" % re.escape(word).replace(r"\ ", r"[\s-]+"), text, 0 if exact else re.I))


def broken_promises(lines, page, names, words):
    """What the book knows, held against the answers -> {i: (missing, added)}
    missing: a name, or a word with one fixed English, that the line says and its answer does not
    added:   a name of the book in the answer that neither this line nor one beside it says"""
    out = {}
    for i, (source, text) in enumerate(zip(lines, page)):
        if not text:
            continue
        near = " ".join(page[max(0, i - 1):i + 2])           # a sentence over two bubbles may turn round
        said = " ".join(lines[max(0, i - 1):i + 2])
        missing = [n for n in names if _has(n, source) and not _has(n, near)]
        missing += [w for t, w in words.items() if t in source and not _has(w, near)
                    and not any(t != u and t in u and u in source for u in words)]
        added = [n for n in names if _has(n, text, True) and not _has(n, said)]
        if missing or added:
            out[i] = (missing, added)
    return out


SLIP = 1.5       # on 36 good pages never reached; of the same pages shifted by one, 33 are


class Exchange:
    book, before, note, size, _last, names, adult = {}, (), "", 0, frozenset(), (), False
    at_once = 1000              # lines in one request
    always_probe = True         # ask three lines again on every page (free on this PC)

    def __init__(self):
        self.forget()
        self.note = ""
        self.size = 0                     # lines of the page being done

    def forget(self):
        """All that was learned from one book. The next one starts with nothing."""
        self.book = {}                    # title -> its English, the same on every page
        self.before = []                  # the last lines of the page before
        self.names = ()                   # the names of the book, in English
        self.adult = False                # a book with sexual lines (run.Engine.meet)
        self._last = set()                # the lines of the page just done

    # -- what a model has to bring --------------------------------------------

    def send(self, lines, language, note, most):
        raise NotImplementedError

    def facts(self, head, text, keys, most):
        raise NotImplementedError

    # -- what the model is told -----------------------------------------------

    def page(self, lines, language, most=2048):
        """The page in one go -> list, or None if the answer is unusable."""
        import mt_say
        means = mt_say.idioms(lines) if language == "English" else {}
        note = "Sayings here, not to be taken word for word: %s.\n" % "; ".join(
            '%s = "%s"' % x for x in means.items()) if means else ""
        return self.send(lines, language, note + self.note, most)

    def line(self, text, language):
        page = self.page([text], language, most=300)
        return page[0] if page else ""

    def alone(self, lines, language):
        """Lines asked again without the rest of the page."""
        return [self.line(x, language) for x in lines]

    def spell(self, name, sound):
        """How the English edition would write a katakana name, or "" if unsure."""
        slot = "%s (%s)" % (name, sound)
        return str(self.facts(NAMES[0], NAMES[1], [slot], 60).get(slot) or "").strip()

    def terms(self, lines):
        """New titles of this page get their one English name; -> those on this page."""
        here = _terms(lines)
        new = [t for t in here if t not in self.book][:12]
        if new:
            data = self.facts(TERMS[0], TERMS[1], new, 300)
            for t in new:
                word = " ".join(str(data.get(t) or "").split()).strip(" .")
                self.book[t] = word if re.fullmatch(r"[A-Za-z][A-Za-z' -]{2,40}", word) else ""
        return {t: self.book[t] for t in here if self.book.get(t)}

    def learn_terms(self, words):
        """The titles and special words of a whole book, before its first page."""
        words = [w for w in words if _terms([w]) == [w]]
        for k in range(0, len(words), 12):
            self.terms(words[k:k + 12])

    def _told(self, part, language):
        """What the page needs to know from the pages before."""
        want = os.environ.get("MT_AI_TOLD", "terms,before")
        note = ""
        if language == "English" and "terms" in want:
            words = self.terms(part)
            if words:
                note += "Words of this manga, always written this way: %s.\n" % "; ".join("%s = %s" % x for x in words.items())
        if "before" in want and self.before:
            note += "The lines just before this page, already translated, only to understand what is going on:\n%s\n" % (
                "\n".join("%s = %s" % x for x in self.before))
        return note + "The page to translate:\n" if note else ""

    def bubbles_ok(self, lines, page, language):
        """-> (True, None), or (False, every line translated alone)."""
        n = len(lines)
        if n < 3 or not (self.always_probe or _slipping(lines, page)):
            return True, None
        third = [range(0, n // 3), range(n // 3, 2 * n // 3), range(2 * n // 3, n)]
        probes = sorted({max(part, key=lambda i: len(lines[i])) for part in third if len(part)})
        # all in one question: three lines are too few to slip
        again = self.page([lines[i] for i in probes], language, most=600)
        alone = dict(zip(probes, again)) if again else {}
        if not any(_elsewhere(alone[i], page, i) for i in alone):
            return True, None
        alone = {i: self.line(lines[i], language) for i in range(n)}
        # A slip moves many lines the same way. Two halves of a sentence that
        # changed places (English word order) are not a slip.
        steps = [_elsewhere(alone[i], page, i) for i in range(n)]
        up, down = steps.count(-1), steps.count(1)
        slipped = max(up, down) >= max(2, n // 4) and max(up, down) > 2 * min(up, down)
        return (False, [alone[i] for i in range(n)]) if slipped else (True, None)

    # -- the page --------------------------------------------------------------

    def named(self, tr, queries):
        """The page with every name in its one English spelling. tr keeps the book's names."""
        import mt_context
        marked = "\n".join("<|%d|>%s" % (i + 1, " ".join(q.split())) for i, q in enumerate(queries))
        swapped = mt_context.swap_names(tr, marked, self.spell).split("\n")
        return [x.split("|>", 1)[1] for x in swapped] if len(swapped) == len(queries) else queries

    def run(self, tr, queries, language):
        """What the software calls: one page in, one answer per bubble out."""
        if language == "English":
            try:
                queries = self.named(tr, queries)
            except Exception as error:
                logger.debug("Names were left as they are (%s)", error)
        self.names = tuple({n for n in tr.__dict__.get("_mt_names", {}).values() if len(n) > 2}
                           ) if language == "English" else ()
        # a bubble with nothing but a name is that name (テナル became "Tenaru-kun,")
        own = {i: q for i, q in enumerate(queries)
               if language == "English" and q in tr.__dict__.get("_mt_names", {}).values()}
        rest = [q for i, q in enumerate(queries) if i not in own]
        answers = iter(self.translate(rest, language) if rest else [])
        return [own[i] if i in own else next(answers, "") for i in range(len(queries))]

    def keep_promises(self, part, page, language):
        """Lines that lost a name or a fixed word of the book, or got a name nobody said, are
        asked once more. The new answer is taken only when it does better."""
        words = {t: w for t, w in self.book.items() if w}
        wrong = broken_promises(part, page, self.names, words)
        if not wrong or os.environ.get("MT_AI_CHECK", "1") == "0":
            return
        keep, self.note = self.note, ""
        must = sorted({"%s = %s" % (t, words[t]) for i in wrong for t in words if t in part[i]})
        if must:
            self.note = "Words of this manga, always written this way: %s.\n" % "; ".join(must)
        again = self.alone([part[i] for i in wrong], language)
        self.note = keep
        count = lambda i, text: sum(map(len, broken_promises(
            part, page[:i] + [text] + page[i + 1:], self.names, words).get(i, ((), ()))))
        for i, new in zip(wrong, again):
            better = (new and not re.search(r"[\u3040-\u30ff]", new) and not _only_dots(part[i], new)
                      and len(new) <= 60 + 8 * len(part[i]) and count(i, new) < count(i, page[i]))
            logger.info("The book knows better (missing %s, added %s): %s | %s -> %s" % (
                ", ".join(wrong[i][0]) or "-", ", ".join(wrong[i][1]) or "-", part[i], page[i], new if better else "kept"))
            if better:
                page[i] = new

    def translate(self, lines, language):
        out = []
        for k in range(0, len(lines), self.at_once):
            part = [" ".join(x.split()) for x in lines[k:k + self.at_once]]
            self.size = len(part)
            self.note = self._told(part, language)
            page = self.page(part, language) if len(part) > 1 else [self.line(part[0], language)]
            if page is None:
                logger.info("The page answer was unusable - translating line by line.")
                page = [self.line(x, language) for x in part]
            else:
                ok, alone = self.bubbles_ok(part, page, language)
                if not ok:
                    logger.warning("Lines were in the wrong bubbles - this page was translated "
                                   "again line by line.")
                    page = alone
                elif language == "English":
                    torn = _torn(part, page)
                    if torn:
                        logger.info("A sentence ran on into the next bubble - %d lines once more." % len(torn))
                    for i in torn:
                        page[i] = self.line(part[i], language) or page[i]
            page = [_one_version(a, b) for a, b in zip(part, page)]
            self.note = ""                       # alone means alone: with the page before in
            bad = []                             # view the same dots came again
            for i, (source, text) in enumerate(zip(part, page)):
                left = language not in ("Japanese",) and re.search(r"[\u3040-\u30ff]", text)
                mute = _only_dots(source, text)
                bare = re.search(r"[^\W\d_]", source) and not re.search(r"[^\W_]", text)
                if not text or left or bare or len(text) > 60 + 8 * len(source):
                    # empty, still Japanese, only dots, or rambling
                    bad.append((i, left or mute))
            again = self.alone([re.sub(r"^[！!？?\s]+(?=\w)", "", part[i]) for i, _ in bad], language) if bad else []
            for (i, wrong), new in zip(bad, again):                       # ！そうか -> "!"
                good = new and not re.search(r"[\u3040-\u30ff]", new) and not _only_dots(part[i], new)
                page[i] = _one_version(part[i], new) if good else "" if wrong else page[i]
            if language == "English":
                self.keep_promises(part, page, language)
            out.extend(page)
            if len(lines) > 1 and not set(part) <= self._last:      # a line asked once more is no new page
                self.before = [(a, b) for a, b in zip(part, page) if len(a) > 3 and re.search("[A-Za-z]", b)][-5:]
                self._last = set(part)
        return out
