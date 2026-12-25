"""The AI services the app can translate with, besides its built-in one.

No window code here: this is what mt_aisetup.py (the window), manga_gui.py and
the tests share. A service the user set up is a plain dict in
gui_settings.json, under "providers":

    {"name": "LM Studio", "base": "http://127.0.0.1:1234/v1",
     "model": "...", "key": "", "kind": "openai"}

kind is "openai" (the OpenAI chat API, which nearly everything speaks) or
"gemini" (Google's own API: only there can its content filter be opened).
Entries saved before 2026-12-21 have no kind and mean "openai".

Rules:
  * a key goes to the address it was typed for and nowhere else: redirects are
    not followed, and looking for programs on this PC never sends one;
  * a key never goes over plain http to the internet (problem()).
"""

from __future__ import annotations

import ipaddress
import re
import threading
import time
from urllib.parse import urlsplit

import requests

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
OTHER = "Other  (any OpenAI-compatible address)"
_AGENT = ("Hermes is an agent: slower, and it may add words of its own. If you can, "
          "choose the program that runs its model instead.")

# label: (short name, address, where to get a key / how to switch it on, note)
LOCAL = {
    "LM Studio  (this PC)": ("LM Studio", "http://127.0.0.1:1234/v1",
                             "In LM Studio: Developer > start the server.", ""),
    "Jan  (this PC)": ("Jan", "http://127.0.0.1:1337/v1",
                       "In Jan: Settings > Local API Server. Set an API key there, start the "
                       "server, and type the same key here.", ""),
    "Ollama  (this PC)": ("Ollama", "http://127.0.0.1:11434/v1",
                          "Ollama answers as soon as it is running.", ""),
    "Unsloth Studio  (this PC)": ("Unsloth", "http://127.0.0.1:8888/v1",
                                  "In Unsloth Studio: make an API key (sk-unsloth-...), load a "
                                  "model, and paste the key here.", ""),
    "Hermes  (this PC)": ("Hermes", "http://127.0.0.1:8642/v1",
                          "Hermes needs its API server switched on, with the same key as "
                          "API_SERVER_KEY there.", _AGENT),
    "llama.cpp server  (this PC)": ("llama.cpp", "http://127.0.0.1:8080/v1",
                                    "Start llama-server with your model.", ""),
    "KoboldCpp  (this PC)": ("KoboldCpp", "http://127.0.0.1:5001/v1",
                             "KoboldCpp answers as soon as a model is loaded.", ""),
    "vLLM  (this PC)": ("vLLM", "http://127.0.0.1:8000/v1",
                        "Start vLLM's OpenAI-compatible server.", ""),
}
CLOUD = {
    "OpenAI": ("OpenAI", "https://api.openai.com/v1",
               "https://platform.openai.com/api-keys", ""),
    "Claude  (Anthropic)": ("Claude", "https://api.anthropic.com/v1",
                            "https://platform.claude.com/settings/keys", ""),
    "Gemini  (Google)": ("Gemini", GEMINI_BASE, "https://aistudio.google.com/apikey", ""),
    "Grok  (xAI)": ("Grok", "https://api.x.ai/v1", "https://console.x.ai", ""),
    "DeepSeek": ("DeepSeek", "https://api.deepseek.com/v1",
                 "https://platform.deepseek.com/api_keys", ""),
    "OpenRouter  (many models, one key)": ("OpenRouter", "https://openrouter.ai/api/v1",
                                           "https://openrouter.ai/settings/keys", ""),
    "Groq": ("Groq", "https://api.groq.com/openai/v1", "https://console.groq.com/keys", ""),
    "Mistral": ("Mistral", "https://api.mistral.ai/v1",
                "https://console.mistral.ai/api-keys", ""),
}
PRESETS = {**LOCAL, **CLOUD, OTHER: ("My AI", "", "", "")}

# In a service's list, but not able to translate a page of text.
_NOT_CHAT = re.compile(
    r"embed|whisper|tts|dall-e|moderation|transcri|realtime|rerank|guard|"
    r"(^|[-/_.])(image|audio|sora|imagen|veo|ocr|aqa|lyria)([-/_.]|$)", re.I)


class ServiceError(Exception):
    """A message that can be shown to the user as it is. Never holds a key."""


class KeyNeeded(ServiceError):
    """The service is there, but wants a (different) key."""


def is_local_base(url):
    """On this PC or in this house: needs no key unless the program asks."""
    try:
        host = (urlsplit((url or "").strip()).hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return "." not in host or host.endswith((".local", ".localhost"))
    return (ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_unspecified
            or ip in ipaddress.ip_network("100.64.0.0/10"))      # Tailscale


def clean_base(url):
    """What people paste (a web address, the full chat address) -> the base."""
    url = (url or "").strip().rstrip("/")
    if url and "://" not in url:
        url = ("http://" if is_local_base("http://" + url) else "https://") + url
    url = re.sub(r"/(chat/completions|completions|models)$", "", url)
    if url and not urlsplit(url).path:
        url += "/v1"
    return url


def kind_of(service):
    return "gemini" if service.get("kind") == "gemini" else "openai"


def engine_key(service):
    """The engine's name for the translator that serves this service."""
    return "gemini" if kind_of(service) == "gemini" else "custom_openai"


def engine_env(service):
    """What the engine needs to know, as environment variables."""
    key, model = service.get("key", "").strip(), service.get("model", "").strip()
    if kind_of(service) == "gemini":
        return {"GEMINI_API_KEY": key, "GEMINI_MODEL": model}
    return {"CUSTOM_OPENAI_API_KEY": key or "not-needed",
            "CUSTOM_OPENAI_API_BASE": service.get("base", "").strip(),
            "CUSTOM_OPENAI_MODEL": model}


def preset_for(service):
    """The label in PRESETS this service was made from, else OTHER."""
    if kind_of(service) == "gemini":
        return "Gemini  (Google)"
    base = (service.get("base") or "").replace("//localhost:", "//127.0.0.1:").rstrip("/")
    for label, (_name, address, _help, _note) in PRESETS.items():
        if address and address == base:
            return label
    return OTHER


def problem(service, need_model=True):
    """Why this cannot be used yet, in one sentence, or ""."""
    base, key = service.get("base", ""), service.get("key", "").strip()
    if kind_of(service) != "gemini":
        try:
            parts = urlsplit(base)
            good = parts.scheme in ("http", "https") and parts.hostname
        except ValueError:
            good = False
        if not good:
            return "Fill in the address first. It usually ends in /v1."
        if key and parts.scheme == "http" and not is_local_base(base):
            return ("This address starts with http://, so your key would travel unprotected "
                    "over the internet. Use https://.")
    if not key and not is_local_base(base):
        return "This service is on the internet, so it needs an API key."
    if any(ord(c) < 33 or ord(c) > 126 for c in key):
        return "The key holds a space or a character that keys never have. Paste it again."
    if need_model and not service.get("model", "").strip():
        return "Choose a model first."
    return ""


def _get(url, headers, params, timeout):
    try:
        reply = requests.get(url, headers=headers, params=params, timeout=timeout,
                             allow_redirects=False)
    except requests.exceptions.Timeout:
        raise ServiceError("No answer. Is it running?") from None
    except (requests.exceptions.RequestException, ValueError):
        raise ServiceError("Cannot reach it. Is it running, and is the address right?") from None
    if reply.status_code in (401, 403):
        raise KeyNeeded("It answers, but does not accept this key."
                        if headers else "It answers, but needs an API key.")
    if reply.status_code != 200:
        # Google says 400 for a wrong key
        if reply.status_code == 400 and "api key" in reply.text.lower():
            raise KeyNeeded("It answers, but does not accept this key.")
        raise ServiceError("It answers, but gives no model list (HTTP %d). You can type the "
                           "model name yourself." % reply.status_code)
    try:
        return reply.json()
    except ValueError:
        raise ServiceError("Something answers there, but it is not an AI service.") from None


def list_models(service, timeout=20):
    """The models this service offers for text, sorted by name."""
    key, base = service.get("key", "").strip(), service.get("base", "").rstrip("/")
    names = []
    if kind_of(service) == "gemini":
        params = {"pageSize": 1000}
        for _ in range(10):
            data = _get(GEMINI_BASE + "/models", {"x-goog-api-key": key}, params, timeout)
            for m in (data.get("models") or []) if isinstance(data, dict) else []:
                if "generateContent" in (m.get("supportedGenerationMethods") or []):
                    names.append(str(m.get("name", "")).removeprefix("models/"))
            if not isinstance(data, dict) or not data.get("nextPageToken"):
                break
            params["pageToken"] = data["nextPageToken"]
    else:
        params = {}
        headers = {"Authorization": "Bearer " + key} if key else {}
        if urlsplit(base).hostname == "api.anthropic.com":
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
            params = {"limit": 1000}
        data = _get(base + "/models", headers, params, timeout)
        rows = data.get("data") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise ServiceError("Something answers there, but it is not an AI service.")
        names = [str(m["id"]) for m in rows if isinstance(m, dict) and m.get("id")]
    names = sorted(set(filter(None, names)), key=str.lower)
    return [n for n in names if not _NOT_CHAT.search(n)] or names


def find_local(presets=None, timeout=3):
    """Ask every known program on this PC at once. Sends no key.

    Returns [(label, state, models)]; state is "ready", "key", "empty" (runs,
    but offers no model) or "off"."""
    presets = LOCAL if presets is None else presets
    found = {}

    def ask(label, base):
        try:
            models = list_models({"base": base}, timeout)
            found[label] = ("ready" if models else "empty", models)
        except KeyNeeded:
            found[label] = ("key", [])
        except Exception:                      # one odd program must not hide the rest
            found[label] = ("off", [])

    threads = [threading.Thread(target=ask, args=(label, p[1]), daemon=True)
               for label, p in presets.items()]
    for t in threads:
        t.start()
    end = time.time() + timeout * 2 + 1
    for t in threads:
        t.join(max(0, end - time.time()))
    return [(label, *found.get(label, ("off", []))) for label in presets]


TEST_LINE = "おはよう、今日はいい天気だね。"


def try_translation(service, target="ENG"):
    """Translate one line exactly as a real run would. -> (text, seconds)"""
    from mtengine import translate as engine
    key, model = service.get("key", "").strip(), service.get("model", "").strip()
    if kind_of(service) == "gemini":
        translator = engine.GeminiTranslator(key=key, model=model)
    else:
        translator = engine.CustomOpenAITranslator(
            key=key or "not-needed", model=model, base=service.get("base", ""))
    translator._TIMEOUTS = (180,)              # a local model may have to load first
    translator._INVALID_RESULT_RETRIES = 0
    start = time.time()
    try:
        text = (translator.translate([TEST_LINE], target) or [""])[0].strip()
    except engine.TranslateError as error:
        raise ServiceError(str(error)) from None
    if not text or text == TEST_LINE:
        raise ServiceError("It answered, but did not translate the test line. "
                           "Try another model.")
    return text, time.time() - start


def free_name(wanted, taken):
    name, n = wanted, 2
    while name in taken:
        name, n = "%s %d" % (wanted, n), n + 1
    return name


OLD_KEYS = ("api_key", "model", "base_url", "gemini_key", "gemini_model")


def migrate(settings, prefix):
    """Settings from the three old windows -> the one list. Changes `settings`.

    Safe to run at every start: it does nothing once the old names are gone."""
    if not any(k in settings for k in OLD_KEYS):
        return False
    old = {k: str(settings.pop(k, "") or "").strip() for k in OLD_KEYS}
    services = [p for p in (settings.get("providers") or [])
                if isinstance(p, dict) and p.get("name")]
    chosen = str(settings.get("translator", ""))

    def add(entry, was):
        for p in services:
            if all(p.get(k, "") == entry[k] for k in ("base", "model", "key")):
                entry = p
                break
        else:
            entry["name"] = free_name(PRESETS[preset_for(entry)][0],
                                      {p["name"] for p in services})
            services.append(entry)
        if chosen.startswith(was):
            settings["translator"] = prefix + entry["name"]

    base = old["base_url"] or "https://api.x.ai/v1"
    if old["api_key"] or is_local_base(base):
        add({"name": "", "kind": "openai", "base": base,
             "model": old["model"] or "grok-4.5", "key": old["api_key"]}, "Custom API")
    if old["gemini_key"]:
        add({"name": "", "kind": "gemini", "base": GEMINI_BASE,
             "model": old["gemini_model"] or "gemini-2.5-flash",
             "key": old["gemini_key"]}, "Gemini")
    settings["providers"] = services
    return True
