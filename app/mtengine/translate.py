"""Synchronous translation for the manga engine.

Parts:
    Language registry and translator factory.
    Shared filtering, rate limiting, retries and output cleaning.
    The built-in AI (mtengine.builtin).
    Response parsing and romaji recovery. What every AI is told and how its
    answers are checked: mtengine.exchange.
    OpenAI-compatible and native Gemini REST clients.
"""

import mt_trouble
import logging
import os
import re
import time
import unicodedata
from urllib.parse import quote

import requests

from .exchange import ADDRESS, ADULT, NAMES as _ASK_NAMES, SERVICE_PROMPT, Exchange
from .merge import is_valuable_text

try:
    import mt_context
except ImportError:
    try:
        from . import mt_context
    except ImportError:
        mt_context = None


logger = logging.getLogger("translate")


class TranslateError(Exception):
    """A translation request could not be completed."""


class LanguageUnsupportedException(TranslateError):
    """A valid engine language is unavailable on this backend."""


NAMES = ("builtin", "custom_openai", "gemini", "none", "original")

LANGUAGES = {
    "JPN": "Japanese",
    "ENG": "English",
    "CHS": "Chinese (Simplified)",
    "CHT": "Chinese (Traditional)",
    "KOR": "Korean",
    "VIN": "Vietnamese",
    "CSY": "Czech",
    "NLD": "Dutch",
    "FRA": "French",
    "DEU": "German",
    "HUN": "Hungarian",
    "ITA": "Italian",
    "POL": "Polish",
    "PTB": "Portuguese (Brazil)",
    "ROM": "Romanian",
    "RUS": "Russian",
    "ESP": "Spanish",
    "TRK": "Turkish",
    "UKR": "Ukrainian",
    "ARA": "Arabic",
    "SRP": "Serbian",
    "HRV": "Croatian",
    "THA": "Thai",
    "IND": "Indonesian",
    "FIL": "Filipino (Tagalog)",
    "CNR": "Montenegrin",
}

_CODES = {
    "CHS": "zh-CN", "CHT": "zh-TW", "JPN": "ja", "ENG": "en",
    "KOR": "ko", "VIN": "vi", "CSY": "cs", "NLD": "nl", "FRA": "fr",
    "DEU": "de", "HUN": "hu", "ITA": "it", "POL": "pl", "PTB": "pt",
    "ROM": "ro", "RUS": "ru", "ESP": "es", "TRK": "tr", "UKR": "uk",
    "ARA": "ar", "SRP": "sr", "HRV": "hr", "THA": "th", "IND": "id",
    "FIL": "tl",
}

_LANGUAGE_TAGS = {
    **_CODES,
    "CHS": "zh-Hans",
    "CHT": "zh-Hant",
    "PTB": "pt-BR",
    "FIL": "fil",
    "CNR": "cnr",
}


# ---------------------------------------------------------------------------
# Shared translation wrapper
# ---------------------------------------------------------------------------

def _redact(value, *extra_secrets):
    """Keep credentials out of diagnostics, including echoed server errors."""
    text = str(value)
    secrets = (
        os.environ.get("CUSTOM_OPENAI_API_KEY"),
        os.environ.get("GEMINI_API_KEY"),
        *extra_secrets,
    )
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
            text = text.replace(quote(secret, safe=""), "[redacted]")
    return text


def _repeating_sequence(text):
    """Return the shortest prefix that repeats exactly to form the text."""
    if not text:
        return ""
    size = (text + text).find(text, 1)
    return text[:size] if 0 < size < len(text) else text


def _invalid_result(source, result):
    if not source:
        return False
    if not result:
        return True
    distinct = len(set(result))
    return (
        len(set(source)) > 6
        and distinct < 6
        and distinct < len(result) * 0.25
    )


def _clean_result(source, result, target):
    if not source or not result:
        return ""

    # some models escape punctuation as in Markdown: "SO HAPPY... \\!"
    result = re.sub(r"\\+(?=[^\w\s])", "", result)
    result = re.sub(r"\s+", " ", result)
    result = re.sub(r"(?<![.,;!?])([.,;!?])(?=\w)(?!(?<=\d[.,])\d)", r"\1 ", result)   # not 1,000
    result = re.sub(r"([.,;!?])\s+(?=[.,;!?]|$)", r"\1", result)

    if target != "ARA":
        result = re.sub(r"(?<=[\w.,;!?])\s+(?=[.,;!?])", "", result)
        result = re.sub(r"(?<!\S)(\.+)\s+(?=\w)", r"\1", result)

    if len(result) < len(source):
        lower = result.lower()
        sequence = _repeating_sequence(lower)
        if sequence and len(sequence) * 2 <= len(lower):
            count = max(1, len(source) // len(sequence))
            chars = list(sequence * count)
            for i, char in enumerate(source[:len(chars)]):
                if char.isupper():
                    chars[i] = chars[i].upper()
            result = "".join(chars)

    return result


def _aligned(results, count):
    """Keep backend response lengths from disturbing page alignment."""
    items = list(results or [])[:count]
    items.extend([""] * (count - len(items)))
    return [item if isinstance(item, str) else "" for item in items]


class _Translator:
    _LANGUAGE_CODE_MAP = LANGUAGES
    _MAX_REQUESTS_PER_MINUTE = 0
    _INVALID_RESULT_RETRIES = 0

    def __init__(self):
        self.logger = logger
        self._last_request_time = None

    def _language(self, code):
        if code == "auto":
            return "auto"
        try:
            return self._LANGUAGE_CODE_MAP[code]
        except KeyError:
            raise LanguageUnsupportedException(
                f"{LANGUAGES[code]} ({code}) is not supported by "
                f"{type(self).__name__}."
            ) from None

    def _wait_for_request(self):
        rpm = self._MAX_REQUESTS_PER_MINUTE
        if not rpm:
            return

        if self._last_request_time is not None:
            delay = 60.0 / rpm - (time.time() - self._last_request_time)
            if delay > 0:
                time.sleep(delay)

        self._last_request_time = time.time()

    def translate(self, queries, target="ENG", source="auto"):
        if not queries:
            return queries if isinstance(queries, list) else []

        if target not in LANGUAGES:
            raise ValueError(f"Invalid target language: {target!r}")
        if source != "auto" and source not in LANGUAGES:
            raise ValueError(f"Invalid source language: {source!r}")

        if source == target:
            return queries if isinstance(queries, list) else list(queries)

        output = list(queries)
        positions = [
            i for i, text in enumerate(output) if is_valuable_text(text)
        ]
        accepted = [output[i] for i in positions]

        from_lang = self._language(source)
        to_lang = self._language(target)
        results = self._attempts(accepted, from_lang, to_lang)

        for i, text, result in zip(positions, accepted, results):
            output[i] = self._clean(text, result, target)

        return output

    def _clean(self, source, result, target):
        return _clean_result(source, result, target)

    def _attempts(self, queries, from_lang, to_lang):
        count = len(queries)
        results = [""] * count
        all_indices = list(range(count))
        unresolved = all_indices

        for attempt in range(self._INVALID_RESULT_RETRIES + 1):
            if attempt:
                time.sleep(0.1)
                retry_all = len(unresolved) * 2 > count
                indices = all_indices if retry_all else unresolved
                self.logger.info(
                    "Invalid-result retry %d/%d: %d of %d lines invalid; "
                    "sending %s (%d lines).",
                    attempt,
                    self._INVALID_RESULT_RETRIES,
                    len(unresolved),
                    count,
                    "all queries" if retry_all else "only invalid queries",
                    len(indices),
                )
            else:
                indices = all_indices

            self._wait_for_request()
            submitted = [queries[i] for i in indices]
            received = self._translate(from_lang, to_lang, submitted)
            received = _aligned(received, len(indices))

            # A full retry must not replace an already valid translation.
            pending = set(unresolved)
            for i, result in zip(indices, received):
                if i in pending:
                    results[i] = result

            if not self._INVALID_RESULT_RETRIES:
                break

            unresolved = [
                i for i in unresolved
                if _invalid_result(queries[i], results[i])
            ]
            if not unresolved:
                break

        return results

    def _translate(self, from_lang, to_lang, queries):
        raise NotImplementedError


class _NoneTranslator(_Translator):
    def _translate(self, from_lang, to_lang, queries):
        return [""] * len(queries)


class _OriginalTranslator(_Translator):
    def _translate(self, from_lang, to_lang, queries):
        return list(queries)

    def _clean(self, source, result, target):
        # Original mode must not change punctuation or whitespace.
        return source


# ---------------------------------------------------------------------------
# Manga prompts and response processing
# ---------------------------------------------------------------------------

_DEFAULT_SYSTEM = SERVICE_PROMPT

_PROMPT_TEMPLATE = (
    "Translate these manga lines into {to_lang}. Keep text already in "
    "{to_lang} unchanged. Preserve gibberish, sound effects and all numbered "
    "prefixes. Return one translated piece for each prefix."
)

# Shows what small models get wrong when only told: a sentence over several
# boxes, the narrator as "I", news about the listener, "have him do it".
_DEFAULT_SAMPLES = {
    "English": (
        "<|1|>この町で一番古い店の\n"
        "<|2|>三代目として生まれた俺は\n"
        "<|3|>金がないので店を直すこともできない\n"
        "<|4|>合格したぞ！！\n"
        "<|5|>『太郎に掃除をさせろ』\n"
        "<|6|>……一つ\n"
        "<|7|>方法がある",
        "<|1|>I was born the third-generation heir\n"
        "<|2|>to the oldest shop in this town, but\n"
        "<|3|>I have no money, so I can't even fix the place up.\n"
        "<|4|>You passed!!\n"
        "<|5|>\"Have Taro do the cleaning.\"\n"
        "<|6|>...There is one\n"
        "<|7|>way.",
    )
}

# Sent only with a page that has such words: told about them on every page, a
# model turns an ordinary story into something it is not.
_ADULT_WORDS = (
    "\n- In sexual lines use the wording of English adult manga: イク = cum, "
    "ちんぽ = cock, おまんこ (also with a letter blanked out) = pussy, "
    "中に出す = cum inside.\n"
)

_ROMAJI_CORRECTION = (
    "Translate the following lines again into natural {to_lang}. "
    "The previous answer spelled out Japanese sounds instead of translating "
    "their meaning. Do not romanize the dialogue. Keep the numbered markers "
    "and return only the corrected translations."
)

_STRONG_ROMAJI = frozenset(
    "desu masu kara kedo nani dame yatte suru shite imasu deshita mashita "
    "janai iie arigato arigatou gomen nasai sumimasen oyasumi ohayo ohayou "
    "moshi etto sugoi suggoi kimochi yada nanda honto hontou yamete itte "
    "kudasai chotto mada watashi boku anata kimi ikimasu wakarimashita "
    "wakatta hora sorosoro ashita omotte iku tabete tabesase yaru hai "
    "darou daro soseji kirei oishii dekita".split()
)

_WEAK_ROMAJI = frozenset(
    "wa ga wo ni mo ne yo ka shi un ja na no te".split()
)

_MARKER = re.compile(r"<\|(\d+)\|>")
_OWN_NUMBER = re.compile(r"^[ \t]*\**(\d{1,3})[.):]\**[ \t]+", re.MULTILINE)
_LOOSE_MARKER = re.compile(r"<\|?(\d+)\|?>")
_THINK = re.compile(
    r"<think\b[^>]*>.*?</think\s*>", re.IGNORECASE | re.DOTALL
)


def _without_thinking(reply):
    """Only the answer of a model that thinks aloud. Some servers leave out the
    opening tag; a reply cut off while thinking has no closing one."""
    reply = _THINK.sub("", reply)
    reply = re.sub(r"^.*</think\s*>", "", reply, flags=re.IGNORECASE | re.DOTALL)
    return re.sub(r"<think\b[^>]*>.*$", "", reply, flags=re.IGNORECASE | re.DOTALL)


_REFUSAL = "I'm sorry, but I can't assist with that request"


def _looks_like_romaji(text):
    normalized = unicodedata.normalize("NFKD", text.lower())
    normalized = "".join(
        char for char in normalized if not unicodedata.combining(char)
    )
    tokens = re.findall(r"[a-z]+", normalized)
    if not tokens:
        return False

    strong = sum(token in _STRONG_ROMAJI for token in tokens)
    if not strong:
        return False

    weak = sum(token in _WEAK_ROMAJI for token in tokens)
    return (strong + weak) / len(tokens) >= 0.30


def _numbered(queries):
    return "\n".join(
        f"<|{i}|>{query}" for i, query in enumerate(queries, 1)
    )


def _said_twice(queries, results):
    """[i]: piece i and i + 1 say nearly the same although the Japanese does not"""
    from .exchange import _likeness
    return [
        i for i in range(min(len(queries), len(results)) - 1)
        if min(len(results[i] or ""), len(results[i + 1] or "")) >= 15
        and _likeness(results[i], results[i + 1]) >= 0.6
        and _likeness(queries[i], queries[i + 1]) < 0.4
    ]


def _named_sample(sample):
    """The example in the form asked for: <|1|>あと => Also,"""
    asked, told = _numbered_parts(sample[0]), dict(_numbered_parts(sample[1]))
    if not asked or any(n not in told for n, _ in asked):
        return sample
    return sample[0], "\n".join("<|%d|>%s => %s" % (n, text, told[n]) for n, text in asked)


def _without_name(query, text):
    """"あと => Also," -> "Also,". Naming the Japanese keeps a model from losing count: with
    numbers alone a whole page stood one bubble too early (2026-12-24). A model that does
    not do it is fine too."""
    if "=>" in text and "=>" not in query:
        return text.split("=>", 1)[1].strip()
    return text[len(query):].strip(" =>") if len(text) > len(query) > 3 and text.startswith(query) else text


def _capture_reply(reply, pattern):
    if not reply:
        return ""

    reply = _THINK.sub("", reply)
    pieces = []
    for match in pattern.finditer(reply):
        if pattern.groups:
            pieces.extend(group or "" for group in match.groups())
        else:
            pieces.append(match.group(0))

    captured = "\n".join(pieces).strip()
    captured = _LOOSE_MARKER.sub(r"<|\1|>", captured)
    if not _MARKER.search(captured):        # "1. Captain": some models number in their own way
        captured = _OWN_NUMBER.sub(r"<|\1|>", captured)
    return captured


def _numbered_parts(text):
    """Return marker numbers and their text, without the preamble."""
    matches = list(_MARKER.finditer(text))
    parts = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        try:
            number = int(match.group(1))
        except ValueError:
            number = -1
        parts.append((number, text[match.end():end].strip()))
    return parts


def _split_reply(text, count):
    if not text or not count:
        return [""] * count

    parts = _numbered_parts(text)
    if parts:
        numbers = [number for number, _ in parts]
        if (
            len(set(numbers)) == len(numbers)
            and all(1 <= number <= count for number in numbers)
        ):
            # Missing numbers leave holes rather than shifting later bubbles.
            results = [""] * count
            for number, value in parts:
                results[number - 1] = value
            return results

        segments = [value for _, value in parts]
    else:
        segments = [text.strip()]

    if segments and not segments[0]:
        segments.pop(0)

    if len(segments) <= 1 and count > 1:
        segments = [line.strip() for line in text.split("\n")]

    return _aligned(segments, count)


def _repair_parts(text, count):
    """A repair may only replace the line identified by its marker."""
    results = [""] * count
    parts = _numbered_parts(text)

    if not parts and count == 1:
        results[0] = text.strip()
        return results

    for number, value in parts:
        if 1 <= number <= count:
            results[number - 1] = value
    return results


def _language_tag(name):
    name = str(name).strip()
    lowered = name.casefold()

    for code, display in LANGUAGES.items():
        if lowered in (code.casefold(), display.casefold()):
            return _LANGUAGE_TAGS[code]

    aliases = {
        "simplified chinese": "zh-Hans",
        "traditional chinese": "zh-Hant",
        "chinese": "zh",
        "chinese (simplified)": "zh-Hans",
        "chinese (traditional)": "zh-Hant",
        "brazilian portuguese": "pt-BR",
        "portuguese": "pt",
        "filipino": "fil",
        "tagalog": "fil",
    }
    if lowered in aliases:
        return aliases[lowered]

    if re.fullmatch(r"[a-zA-Z]{2,3}(?:[-_][a-zA-Z0-9]{2,8})*", name):
        return name.replace("_", "-")

    try:
        import langcodes

        return langcodes.find(name).to_tag()
    except (ImportError, LookupError, ValueError):
        return None


def _sample_key(samples, to_lang):
    for name in samples:
        if str(name).casefold() == to_lang.casefold():
            return name

    target = _language_tag(to_lang)
    if not target:
        return None

    try:
        import langcodes
    except ImportError:
        langcodes = None

    best = None
    best_distance = 6
    for name in samples:
        tag = _language_tag(name)
        if not tag:
            continue

        if tag.casefold() == target.casefold():
            return name

        if langcodes is not None:
            try:
                distance = langcodes.tag_distance(target, tag)
            except (LookupError, ValueError):
                continue
        else:
            # Exact language matches still work without optional langcodes.
            if target.split("-")[0].lower() != tag.split("-")[0].lower():
                continue
            if target.startswith("zh-") and tag.lower() in {
                "zh-cn", "zh-tw", "zh-hans", "zh-hant"
            }:
                traditional = tag.lower() in {"zh-tw", "zh-hant"}
                if traditional != (target == "zh-Hant"):
                    continue
            distance = 1

        if distance < best_distance:
            best = name
            best_distance = distance

    return best


def _select_sample(samples, to_lang):
    if not isinstance(samples, dict) or not samples:
        return ()

    key = _sample_key(samples, to_lang)
    if key is None:
        return ()

    pair = samples[key]
    if isinstance(pair, dict):
        pair = (
            pair.get("user", pair.get("input")),
            pair.get("assistant", pair.get("output")),
        )

    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        return ()
    if not all(isinstance(item, str) and item for item in pair):
        return ()

    return tuple(item.replace("\\n", "\n") for item in pair)


# ---------------------------------------------------------------------------
# Shared language-model client
# ---------------------------------------------------------------------------

class _Service(Exchange):
    """What Exchange needs to know of a service that answers in numbered lines
    (LM Studio, Ollama, every cloud). Requests can cost money here, so a page
    that looks right is not probed, and bad lines are asked again together."""
    always_probe = False

    def __init__(self, service):
        super().__init__()
        self.service = service

    def send(self, lines, language, note, most):
        return self.service._send(lines, language, note)

    def alone(self, lines, language):
        if self.size > 4 and 2 * len(lines) > self.size:
            return [""] * len(lines)            # nothing came: the caller asks for the whole page again
        try:
            return self.send(lines, language, self.note, 0)
        except TranslateError as error:         # the rest of the page is good
            logger.warning("Asking again failed: %s", error)
            return [""] * len(lines)

    def facts(self, head, text, keys, most):
        """Short questions about words -> {word: answer}. Without an answer the page goes on."""
        ask = text.replace(" Answer as JSON.", " Answer with the numbered lines only.") + _numbered(keys)
        try:
            reply, _usage = self.service._complete(
                [{"role": "system", "content": head}, {"role": "user", "content": ask}])
        except TranslateError as error:
            logger.warning("A question about names was not answered: %s", error)
            return {}
        said = _split_reply(_capture_reply(reply, re.compile("(.*)", re.DOTALL)), len(keys))
        # "ヘルマン (Heruman) = Herman", **Herman**
        return {k: re.sub(r"^.*(?:=>|=|\u2192)|[*\"]", "", s.split("\n")[0]).strip() for k, s in zip(keys, said)}

    def named(self, tr, queries):
        """All new names of a page in one question, not one question each."""
        import types
        seen = []
        trial = types.SimpleNamespace(_mt_names=dict(tr.__dict__.get("_mt_names", {})),
                                      _mt_pairs=set(tr.__dict__.get("_mt_pairs", ())))
        self.spell = lambda name, sound: seen.append((name, sound)) or ""
        try:
            super().named(trial, queries)
            slots = list(dict.fromkeys("%s (%s)" % x for x in seen))
            told = self.facts(_ASK_NAMES[0], _ASK_NAMES[1], slots, 0) if slots else {}
            self.spell = lambda name, sound: str(told.get("%s (%s)" % (name, sound)) or "").strip()
            return super().named(tr, queries)
        finally:
            del self.spell


class _ChatTranslator(_Translator):
    _MAX_REQUESTS_PER_MINUTE = 40
    _INVALID_RESULT_RETRIES = 1        # Exchange has asked for the bad lines once by then
    _CONFIG_SECTIONS = ()
    _TIMEOUTS = (300, 450, 600)

    def __init__(self, gpt_config=None):
        super().__init__()
        self.total_tokens = 0
        self.last_tokens = 0
        self._sample = None
        self._config = None
        self.exchange = _Service(self)
        self.configure(gpt_config or {})

    def _wait_for_request(self):
        """Every request waits for its turn in _complete, the small ones too."""

    def configure(self, config):
        if config is None:
            return
        if not isinstance(config, dict):
            raise TranslateError("gpt_config must be a dictionary.")
        if self._config == config:
            return

        self._config = config
        self.temperature = self._setting("temperature", 0.5)
        self.top_p = self._setting("top_p", 1)
        self.chat_system_template = self._setting(
            "chat_system_template", _DEFAULT_SYSTEM
        )
        self.chat_sample = self._setting("chat_sample", _DEFAULT_SAMPLES)
        self.prompt_template = self._setting("prompt_template", _PROMPT_TEMPLATE)
        self._sample = None

        capture = self._setting("rgx_capture", "(.*)")
        try:
            self._capture = re.compile(capture, re.DOTALL)
        except (re.error, TypeError, ValueError) as exc:
            self._config = None
            raise TranslateError(
                f"Invalid rgx_capture: {_redact(exc)}"
            ) from None

    def _setting(self, key, default):
        for section in self._CONFIG_SECTIONS:
            values = self._config.get(section)
            if not isinstance(values, dict):
                continue

            if section == "ollama":
                model_conf = os.environ.get("CUSTOM_OPENAI_MODEL_CONF", "")
                nested = values
                levels = []
                for part in model_conf.split("."):
                    if not part or not isinstance(nested, dict):
                        break
                    nested = nested.get(part)
                    if isinstance(nested, dict):
                        levels.append(nested)
                for level in reversed(levels):
                    if level.get(key) is not None:
                        return level[key]

            if values.get(key) is not None:
                return values[key]

        value = self._config.get(key)
        return default if value is None else value

    def _system(self, to_lang):
        return str(self.chat_system_template).replace("{to_lang}", to_lang)

    def _get_sample(self, to_lang):
        # The first target selects the sample for this configuration.
        if self._sample is None:
            self._sample = _select_sample(self.chat_sample, to_lang)
        return self._sample

    def _chunks(self, queries, to_lang):
        """Split according to the remaining input size, not the prompt size."""
        remaining = sum(len(query) for query in queries)
        lines = []
        chunk = []
        prefix = ""

        for query in queries:
            remaining -= len(query)
            chunk.append(query)
            lines.append(f"<|{len(chunk)}|>{query}")

            if remaining > 4096:
                prompt = (prefix + "\n" + "\n".join(lines)).lstrip()
                yield chunk, prompt

                chunk = []
                lines = []
                prefix = str(self.prompt_template).replace(
                    "{to_lang}", to_lang
                )

        if chunk:
            prompt = (prefix + "\n" + "\n".join(lines)).lstrip()
            yield chunk, prompt

    def _swap_names(self, prompt):
        """Names are swapped before the page comes here (Exchange.named); this
        is for the languages that are not English."""
        if mt_context is not None:
            try:
                return mt_context.swap_names(self, prompt)
            except Exception:
                # Book context is optional and must not stop translation.
                mt_trouble.note()
                return prompt
        return prompt

    def _messages(self, prompt, to_lang, *, repair=False, note=""):
        system = self._system(to_lang)
        if to_lang == "English":
            system += ADDRESS
        if to_lang == "English" and ADULT.search(prompt):
            system += _ADULT_WORDS
        messages = []

        if repair:
            system += "\n\n" + _ROMAJI_CORRECTION.replace(
                "{to_lang}", to_lang
            )

        messages.append({"role": "system", "content": system})

        if not repair:
            sample = self._get_sample(to_lang)
            if sample:
                sample = _named_sample(sample)
                messages.append({"role": "user", "content": sample[0]})
                messages.append({"role": "assistant", "content": sample[1]})

        messages.append({
            "role": "user",
            "content": note + self._swap_names(prompt),
        })
        return messages

    def _translate(self, from_lang, to_lang, queries):
        self.last_tokens = 0
        results = self.exchange.run(self, queries, to_lang)
        if self.last_tokens:
            self.logger.info(
                "Used %d tokens (Total: %d)",
                self.last_tokens,
                self.total_tokens,
            )
        return results

    def _sent(self, queries):
        """The lines as the model saw them (names swapped)."""
        lines = [x for _, x in _numbered_parts(self._swap_names(_numbered(queries)))]
        return lines if len(lines) == len(queries) else queries

    def _count(self, usage):
        self.last_tokens += usage
        self.total_tokens += usage

    def _send(self, queries, to_lang, note=""):
        """One page to the service -> one answer per line."""
        output = []
        for chunk, prompt in self._chunks(queries, to_lang):
            messages = self._messages(prompt, to_lang, note=note)
            reply, _usage = self._complete(messages)
            captured = _capture_reply(reply, self._capture)
            results = _split_reply(captured, len(chunk))
            results = [_without_name(q, r) for q, r in zip(self._sent(chunk), results)]
            results = self._repair_twice(chunk, results, messages, reply)
            self._repair_romaji(chunk, results, to_lang)
            output.extend(results)
        return output

    def _repair_twice(self, queries, results, messages, reply):
        """Two neighbouring boxes that say the same thing: the lines slipped a
        box and the last one was filled up. Ask once more, keep the better."""
        before = _said_twice(queries, results)
        if not before:
            return results
        self.logger.info("Two boxes said the same thing - asking for this page once more.")
        try:
            again, _usage = self._complete(messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": (
                    "Pieces %s say the same thing, so the sentence was divided wrongly. Give all "
                    "numbered pieces again: each part of the sentence once, in order, nothing "
                    "repeated." % " and ".join("<|%d|>" % (i + 1) for i in (before[0], before[0] + 1)))},
            ])
            new = _split_reply(_capture_reply(again, self._capture), len(queries))
            new = [_without_name(q, r) for q, r in zip(self._sent(queries), new)]
        except Exception as exc:
            self.logger.warning("Asking again failed: %s", self._safe(exc))
            return results
        return new if all(new) and len(_said_twice(queries, new)) < len(before) else results

    def _repair_romaji(self, queries, results, to_lang):
        enabled = os.environ.get("MT_ROMAJI_RETRY", "1").strip().lower()
        if enabled in {"0", "false", "no"}:
            return

        flagged = [
            i for i, result in enumerate(results)
            if _looks_like_romaji(result)
        ]
        if not flagged:
            return

        self.logger.info(
            "Retrying %d line(s) that look like romaji.", len(flagged)
        )
        self._repair_group(queries, results, flagged, to_lang)

        remaining = [i for i in flagged if _looks_like_romaji(results[i])]
        for i in remaining[:20]:
            self._repair_group(queries, results, [i], to_lang)

    def _repair_group(self, queries, results, indices, to_lang):
        prompt = _numbered([queries[i] for i in indices])
        try:
            messages = self._messages(prompt, to_lang, repair=True)
            reply, _usage = self._complete(messages)
            captured = _capture_reply(reply, self._capture)
            replacements = _repair_parts(captured, len(indices))
            replacements = [_without_name(queries[i], r or "") for i, r in zip(indices, replacements)]
        except Exception as exc:
            self.logger.warning(
                "Romaji retry failed: %s", self._safe(exc)
            )
            return

        for i, replacement in zip(indices, replacements):
            if replacement and not _looks_like_romaji(replacement):
                results[i] = replacement

    def _safe(self, text):
        return _redact(text, getattr(self, "api_key", None))

    def _complete(self, messages):
        super()._wait_for_request()
        self.logger.debug("Translation prompt: %s", self._safe(messages))
        payload = self._payload(messages)
        data = self._request(payload)
        reply, usage = self._read_response(data)

        if not isinstance(reply, str):
            reply = ""
        reply = _without_thinking(reply)

        self.logger.debug("Translation reply: %s", self._safe(reply))
        self._count(_token_count(usage))

        if _REFUSAL in reply:
            raise TranslateError("The translation model refused the request.")

        return reply, _token_count(usage)

    def _request(self, payload):
        """Retry timeouts, rate limits and other API failures independently."""
        timeouts = 0
        rate_errors = 0
        api_errors = 0
        adjusted = 0

        while True:
            try:
                response = requests.post(
                    self.url,
                    headers=self._headers(),
                    json=payload,
                    timeout=self._TIMEOUTS[timeouts],
                    allow_redirects=False,
                )
            except requests.exceptions.Timeout:
                timeouts += 1
                if timeouts >= len(self._TIMEOUTS):
                    raise TranslateError("Translation request timed out.") from None

                self.logger.warning(
                    "Translation request timed out after %d seconds; "
                    "retrying with a %d-second timeout.",
                    self._TIMEOUTS[timeouts - 1],
                    self._TIMEOUTS[timeouts],
                )
                continue
            except requests.exceptions.ConnectionError:
                raise TranslateError(self._connection_error()) from None
            except requests.exceptions.RequestException as exc:
                raise TranslateError(
                    f"Translation request failed: {self._safe(exc)}"
                ) from None

            status = response.status_code

            if 200 <= status < 300:
                try:
                    data = response.json()
                except (ValueError, TypeError):
                    data = None

                if isinstance(data, dict):
                    return data

                message = "The translation server returned invalid JSON."
            else:
                message = self._server_error(response)

            # A service names one setting it dislikes at a time, so newer
            # models can take several rounds.
            if status in (400, 422) and adjusted < 3:
                changed = self._adjust_payload(payload, message)
                if changed is not None:
                    adjusted += 1
                    payload = changed
                    self.logger.info(
                        "Retrying with compatible chat completion parameters."
                    )
                    continue

            if status in (401, 403):
                raise TranslateError(message)

            if status == 429:
                rate_errors += 1
                if rate_errors >= 3:
                    raise TranslateError(message)

                self.logger.warning(
                    "Translation rate limit reached; retrying in 2 seconds "
                    "(%d/2).",
                    rate_errors,
                )
                time.sleep(2)
                continue

            # Malformed requests and invalid endpoints will not improve
            # merely by sending the same request again.
            if 400 <= status < 500 and status not in (408, 409):
                raise TranslateError(message)
            if 300 <= status < 400:
                raise TranslateError(message)

            api_errors += 1
            if api_errors >= 3:
                raise TranslateError(message)

            self.logger.warning(
                "Translation API error: %s Retrying in 1 second (%d/2).",
                message,
                api_errors,
            )
            time.sleep(1)

    def _server_error(self, response):
        message = ""
        try:
            data = response.json()
            if isinstance(data, dict):
                error = data.get("error") or data
                if isinstance(error, dict):
                    message = error.get("message") or error.get("detail") or ""
                    param = error.get("param")
                    if param and str(param) not in str(message):
                        message = f"{message} ({param})"
                elif isinstance(error, str):
                    message = error
        except (ValueError, TypeError):
            pass

        if not message:
            message = getattr(response, "text", "") or ""

        message = re.sub(r"\s+", " ", self._safe(message)).strip()
        if not message:
            message = "Translation server rejected the request."

        return f"HTTP {response.status_code}: {message[:400]}"

    def _adjust_payload(self, payload, message):
        return None

    def _connection_error(self):
        return "Cannot reach the translation server."

    def _headers(self):
        raise NotImplementedError

    def _payload(self, messages):
        raise NotImplementedError

    def _read_response(self, data):
        raise NotImplementedError


def _token_count(value):
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError, OverflowError):
        return 0


# ---------------------------------------------------------------------------
# OpenAI-compatible REST API (LM Studio, Ollama and similar servers)
# ---------------------------------------------------------------------------

def _cut_while_thinking(data):
    """The reply hit the size limit, and thinking is what filled it. A model
    that only rambles is left alone: more room would just take longer."""
    try:
        choice = data["choices"][0]
        message = choice.get("message") or {}
        if choice.get("finish_reason") != "length":
            return False
        details = (data.get("usage") or {}).get("completion_tokens_details") or {}
        content = message.get("content") or ""
        return bool(message.get("reasoning_content") or message.get("reasoning")
                    or details.get("reasoning_tokens") or "think>" in content.lower()
                    or not content.strip())
    except (KeyError, IndexError, TypeError, AttributeError):
        return False


class CustomOpenAITranslator(_ChatTranslator):
    _CONFIG_SECTIONS = ("custom_openai", "ollama")

    MAX_TOKENS = 2048
    MAX_TOKENS_THINKING = 8192

    def __init__(self, gpt_config=None, key="", base="", model=""):
        # What the service turned out to need; kept for the pages after it.
        self._max_tokens = self.MAX_TOKENS
        self._max_name = "max_tokens"
        self._sampling = True
        self.api_key = key or os.environ.get("CUSTOM_OPENAI_API_KEY") or "ollama"
        self.base = (
            base
            or os.environ.get("CUSTOM_OPENAI_API_BASE")
            or "http://localhost:11434/v1"
        ).strip().rstrip("/")
        self.model = (
            model or os.environ.get("CUSTOM_OPENAI_MODEL") or "local-model"
        ).strip()
        self.url = f"{self.base}/chat/completions"
        super().__init__(gpt_config)

    def _headers(self):
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _payload(self, messages):
        payload = {
            "model": self.model,
            "messages": messages,
            self._max_name: self._max_tokens,
            "stream": False,         # some servers stream unless told not to
        }
        if self._sampling:
            payload["temperature"] = self.temperature
            payload["top_p"] = self.top_p
        return payload

    def _adjust_payload(self, payload, message):
        reason = message.lower()
        changed = dict(payload)

        if "max_tokens" in reason and "max_tokens" in changed:
            changed["max_completion_tokens"] = changed.pop("max_tokens")
            self._max_name = "max_completion_tokens"

        if ("temperature" in reason or "top_p" in reason) and self._sampling:
            changed.pop("temperature", None)
            changed.pop("top_p", None)
            self._sampling = False

        return changed if changed != payload else None

    def _request(self, payload):
        data = super()._request(payload)
        if self._max_tokens >= self.MAX_TOKENS_THINKING or not _cut_while_thinking(data):
            return data
        self.logger.info("The model used its room for thinking; asking again with more room.")
        self._max_tokens = self.MAX_TOKENS_THINKING
        bigger = {k: v for k, v in payload.items()
                  if k not in ("max_tokens", "max_completion_tokens")}
        bigger[self._max_name] = self._max_tokens
        if not self._sampling:
            bigger.pop("temperature", None)
            bigger.pop("top_p", None)
        try:
            return super()._request(bigger)
        except TranslateError as error:      # the model has no more room to give
            self.logger.warning("More room was refused: %s", self._safe(error))
            self._max_tokens = self.MAX_TOKENS
            return data

    def _connection_error(self):
        return (
            f"Cannot reach {self._safe(self.base)}. "
            "Is that program or service running?"
        )

    def _read_response(self, data):
        if data.get("error"):
            error = data["error"]
            if isinstance(error, dict):
                error = error.get("message") or "Chat completion failed."
            raise TranslateError(self._safe(error)[:400])

        choices = data.get("choices") or []
        reply = ""
        if isinstance(choices, list) and choices:
            choice = choices[0]
            if isinstance(choice, dict):
                message = choice.get("message") or {}
                if isinstance(message, dict):
                    reply = message.get("content") or ""

        usage = data.get("usage") or {}
        tokens = usage.get("total_tokens", 0) if isinstance(usage, dict) else 0
        return reply, tokens


# ---------------------------------------------------------------------------
# Gemini native REST API
# ---------------------------------------------------------------------------

class GeminiTranslator(_ChatTranslator):
    _CONFIG_SECTIONS = ("gemini",)

    _HARM_CATEGORIES = (
        "HARM_CATEGORY_HARASSMENT",
        "HARM_CATEGORY_HATE_SPEECH",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "HARM_CATEGORY_DANGEROUS_CONTENT",
    )

    def __init__(self, gpt_config=None, key="", model=""):
        self.api_key = (key or os.environ.get("GEMINI_API_KEY", "")).strip()
        self.model = (
            model or os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash"
        ).strip().removeprefix("models/")
        self.url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{quote(self.model, safe='')}:generateContent"
        )
        super().__init__(gpt_config)

    def _headers(self):
        if not self.api_key:
            raise TranslateError(
                "GEMINI_API_KEY is not set. Set it before using Gemini."
            )
        return {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    def _payload(self, messages):
        system = messages[0]["content"]
        contents = []

        for message in messages[1:]:
            role = "model" if message["role"] == "assistant" else "user"
            contents.append({
                "role": role,
                "parts": [{"text": message["content"]}],
            })

        return {
            "systemInstruction": {
                "parts": [{"text": system}],
            },
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "topP": self.top_p,
                "maxOutputTokens": 8192,
            },
            "safetySettings": [
                {"category": category, "threshold": "BLOCK_NONE"}
                for category in self._HARM_CATEGORIES
            ],
        }

    def _connection_error(self):
        return "Cannot reach the Gemini API. Check your internet connection."

    def _read_response(self, data):
        if data.get("error"):
            error = data["error"]
            if isinstance(error, dict):
                error = error.get("message") or "Gemini request failed."
            raise TranslateError(self._safe(error)[:400])

        feedback = data.get("promptFeedback") or {}
        if isinstance(feedback, dict):
            reason = feedback.get("blockReason")
            if reason and reason != "BLOCK_REASON_UNSPECIFIED":
                detail = feedback.get("blockReasonMessage") or ""
                message = f"Gemini blocked the prompt: {reason}"
                if detail:
                    message += f". {detail}"
                raise TranslateError(self._safe(message)[:400])

        reply = ""
        candidates = data.get("candidates") or []
        if isinstance(candidates, list) and candidates:
            candidate = candidates[0]
            if isinstance(candidate, dict):
                reason = candidate.get("finishReason")
                if reason in {
                    "SAFETY",
                    "BLOCKLIST",
                    "PROHIBITED_CONTENT",
                    "SPII",
                    "RECITATION",
                }:
                    raise TranslateError(
                        f"Gemini blocked the response: {self._safe(reason)}"
                    )

                content = candidate.get("content") or {}
                if isinstance(content, dict):
                    parts = content.get("parts") or []
                    reply = "".join(
                        part["text"]
                        for part in parts
                        if isinstance(part, dict)
                        and isinstance(part.get("text"), str)
                        and not part.get("thought")
                    )

        usage = data.get("usageMetadata") or {}
        tokens = (
            usage.get("totalTokenCount", 0)
            if isinstance(usage, dict)
            else 0
        )
        return reply, tokens


# ---------------------------------------------------------------------------
# Translator registry
# ---------------------------------------------------------------------------

class BuiltinTranslator(_Translator):
    """The model inside the app (mtengine.builtin)."""

    def __init__(self):
        super().__init__()
        from .builtin import BuiltinModel

        self._model = self.exchange = BuiltinModel()

    def _translate(self, from_lang, to_lang, queries):
        from .builtin import BuiltinError

        try:
            return self._model.run(self, queries, to_lang)
        except BuiltinError as error:
            raise TranslateError(str(error)) from None

    def close(self):
        self._model.close()


_TRANSLATORS = {
    "builtin": BuiltinTranslator,
    "custom_openai": CustomOpenAITranslator,
    "gemini": GeminiTranslator,
    "none": _NoneTranslator,
    "original": _OriginalTranslator,
}

def make(name, gpt_config=None):
    """A new translator with the settings as they are now (environment + config)."""
    if name not in NAMES:
        raise TranslateError(
            f"Unknown translator {name!r}. Choose one of: {', '.join(NAMES)}."
        )

    cls = _TRANSLATORS[name]
    return cls(gpt_config) if issubclass(cls, _ChatTranslator) else cls()

