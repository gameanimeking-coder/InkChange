# Translation Engine — Behaviour Specification

## 1. Scope and dispatch

Expose two translator identifiers: `google` and `custom_openai`. Cache one instance per identifier, retaining rate-limit timestamps, configuration, sample selection and token counters across calls.

Dispatch returns an empty input list unchanged. Otherwise, apply translator configuration before translation and normally use source language `auto`. Batch dispatch flattens lists in order, translates once, then reconstructs the original grouping.

**Reference discrepancy:** The registry actually binds `google` to `GoogleFreeTranslator` from `google_free.py`, which was not supplied. Section 3 specifies the supplied `google.py` implementation instead. Its exact equivalence to the registered backend cannot be established.

## 2. Shared translation wrapper

### Validation and filtering

- Validate target against the internal language table; validate source against that table plus `auto`. Invalid codes raise `ValueError`.
- Identical source and target return the original queries unchanged.
- Evaluate each query with the shared `is_valuable_text` predicate. Preserve rejected queries verbatim, including whitespace, in their original positions. Translate only accepted queries.
- The predicate implementation is absent from the supplied sources; its exact character exclusions cannot be established.
- Resolve accepted language codes through the backend's mapping. Unsupported backend languages raise `LanguageUnsupportedException`.
- **Quirk:** An entirely filtered list can still reach the backend as an empty list.

### Attempts and result alignment

| Setting | google | custom_openai |
|---|---:|---:|
| Invalid-result retries | 0 | 2 |
| Maximum wrapper attempts | 1 | 3 |
| Requests/minute | Unlimited | 40 |

Before each wrapper attempt, enforce the rate limit by spacing request starts at least `60 / RPM` seconds apart, measured using wall-clock time. Record the timestamp after sleeping. For `custom_openai`, this means 1.5 seconds between wrapper starts, not between individual API requests.

Before each invalid-result retry, additionally sleep 0.1 seconds and log the attempt number.

Every attempt submits the **entire filtered query list**, even when only some translations remain invalid. Right-pad short responses with empty strings; truncate excess responses. Overwrite only unresolved positions.

A translation is invalid when:

- The source is nonempty and the translation is empty; or
- Both are nonempty, the source contains more than six distinct characters, and the translation contains fewer than six distinct characters and fewer distinct characters than 25% of its total length.

Do not modify queries between attempts. Stop when all results are valid or attempts are exhausted. Retain the last result even if invalid. Google bypasses invalidity testing entirely.

### English output cleaning

Apply these operations sequentially to translated positions only:

1. Empty source or result produces an empty string.
2. Collapse consecutive whitespace to one ASCII space.
3. For punctuation in `.,;!?`, insert a space after a mark immediately followed by a Unicode word character, unless immediately preceded by another listed mark.
4. Remove whitespace following such punctuation when followed by another listed mark or end-of-string.
5. Remove whitespace preceding listed punctuation when preceded by a word character or listed punctuation.
6. Remove whitespace between a run of periods beginning at string start or after whitespace and a following word character.
7. Obtain the repeating sequence of the lowercase result using the shared `repeating_sequence` helper (implementation unavailable). If the result is shorter than the source and the sequence is shorter than half the result, repeat that sequence `max(1, floor(source length / sequence length))` times. Transfer uppercase positions from the source, stopping at the shorter length.

**Quirks:** No general final trim in the wrapper. The repetition correction can lengthen output. Steps 5–6 are omitted for Arabic.

Optionally perform interactive post-editing, then merge translations into their original positions.

## 3. Google web RPC

### Language mapping

`JPN→ja`, `ENG→en`, `CHS→zh-CN`, `CHT→zh-TW`, `KOR→ko`, `VIN→vi`, `CSY→cs`, `NLD→nl`, `FRA→fr`, `DEU→de`, `HUN→hu`, `ITA→it`, `POL→pl`, `PTB→pt`, `ROM→ro`, `RUS→ru`, `ESP→es`, `TRK→tr`, `UKR→uk`, `ARA→ar`, `SRP→sr`, `HRV→hr`, `THA→th`, `IND→id`, `FIL→tl`.

Preserve `auto`. Lowercase wire codes and discard everything from the first underscore onward. Validate using googletrans language tables, resolving special cases and language-name aliases. `CNR` is globally valid but unsupported here.

### Batching

Restrict py3langid temporarily to English and Japanese. Classify each query independently, group by detected language, then restore unrestricted classification.

Process English first, Japanese second. Join each nonempty group with LF and submit one request per group. Classification does **not** override the requested source language.

Split translated group text on LF. Redistribute in original order using FIFO consumption per group. Missing lines become empty strings; discard surplus lines. Strip each result.

### HTTP request

- Method: POST, HTTP/2 enabled by default.
- RPC endpoint: googletrans `TRANSLATE_RPC`, conventionally `https://{host}/_/TranslateWebserverUi/data/batchexecute`.
- Host: randomly select from configured service URLs, otherwise googletrans `DEFAULT_CLIENT_SERVICE_URLS`; fallback mode substitutes `DEFAULT_FALLBACK_SERVICE_URLS`.
- Headers: `Referer: https://translate.google.com`; `User-Agent` from googletrans `DEFAULT_USER_AGENT` unless overridden.
- Exact default host lists, endpoint constant and user-agent literal are external dependencies, not supplied.
- Prefer system HTTP proxy for both protocols; otherwise use `OPENAI_HTTP_PROXY` with HTTP scheme.

Query parameters:

| Name | Value |
|---|---|
| rpcids | MkEWBc |
| bl | boq_translate-webserver_20201207.13_p0 |
| soc-app | 1 |
| soc-platform | 1 |
| soc-device | 1 |
| rt | c |

Form-encode field `f.req`. Its value is compact JSON containing three nested arrays, with innermost elements `"MkEWBc"`, an inner JSON **string**, `null`, `"generic"`.

The inner string serializes `[[text,source,target,true],[null]]`. Use compact separators and ASCII Unicode escaping at both serialization levels.

### Parsing and retries

Skip response lines until quoted `MkEWBc` appears within a line's first 30 characters. Concatenate lines without LF until cumulative opening and closing square-bracket counts match, ignoring brackets inside quoted strings. Toggle quoting on quotes not immediately preceded by backslash; reset quoting each line.

Decode outer JSON. A falsy `[0][2]` means no translation. Otherwise JSON-decode that field. Iterate `[1][0][0][5]`; prefer each part's `[4][1][0]`, falling back to `[0]` on index/type errors. Missing outer indices contribute an empty string. Join parts with single spaces.

Retry request/parsing exceptions up to three total attempts, blocking one second after every failure, then rethrow. Non-200 status raises directly only when exception mode is enabled.

> 2026-12-24: what a model is told and how its answers are checked is in `exchange.py`, the same for every AI.

## 4. custom_openai

### Configuration and request

Use `TranslatorConfig.chatgpt_config`. Look up each setting through OmegaConf, starting at `ollama.<CUSTOM_OPENAI_MODEL_CONF>` if configured, then progressively removing rightmost path components through `ollama` and finally root. First non-null value wins.

Use constructor overrides before `CUSTOM_OPENAI_MODEL`, `CUSTOM_OPENAI_API_BASE`, `CUSTOM_OPENAI_API_KEY`; final key fallback is `ollama`.

Use asynchronous OpenAI-compatible chat completions, `max_tokens=2048`, `temperature=0.5`, `top_p=1` (last two configurable). Map language codes to English display names, including `ENG→English`, `JPN→Japanese`, `CHS→Chinese (Simplified)`, `CHT→Chinese (Traditional)`, `PTB→Portuguese (Brazil)`, `FIL→Filipino (Tagalog)`, `CNR→Montenegrin`.

### Messages

1. System: configurable `chat_system_template`, substituting `{to_lang}`. Default establishes an unrestricted professional manga translator, requests literal analysis followed by contextual interpretation and natural refinement, preserves voice, emotion, markers, sound effects and gibberish, avoids invented pronouns, and requires numbered translations only.
2. Optional sample user message.
3. Optional sample assistant message.
4. Actual user prompt.

Default English sample exchange, each line prefixed consecutively with `<|1|>`, `<|2|>`, `<|3|>`:

| User | Assistant |
|---|---|
| 恥ずかしい… 目立ちたくない… 私が消えたい… | I'm embarrassed... I don't want to stand out... I want to disappear... |
| きみ… 大丈夫⁉ | Are you okay? |
| なんだこいつ 空気読めて ないのか…？ | What's wrong with this guy? Can't he read the situation...? |

Also provide Simplified Chinese and Korean equivalents. Configurable `chat_sample` maps language names to input/output pairs; convert literal backslash-n to LF. Select closest langcodes match within distance 5.

**Quirk:** Cache the first selection, even an empty selection, without distinguishing subsequent targets.

### Prompt chunking

Append LF, `<|N|>`, then unmodified query; number from one. Left-strip completed prompts.

After each append, emit immediately if the **remaining queries' combined character count** exceeds 4096. Restart numbering and initialize subsequent prompts with formatted `prompt_template`, requesting manga translation, preserving already-target-language text, gibberish and prefixes.

**Quirk:** First prompt omits this template regardless of configured `include_template`; later prompts include it. Large inputs can produce many single-query requests. Optional `mt_context.swap_names` runs before submission.

### Response processing

Read first choice's message content. Apply configurable `rgx_capture` (default `(.*)`) with DOTALL, concatenate matches and individual capture groups with LF, then strip. Empty extraction returns null and can cause subsequent processing failure.

Normalize angle-bracketed decimal numbers with independently optional inner pipes to `<|N|>`. Split on canonical markers, discard preamble, ignore numeric values. Without markers use entire captured response. Strip segments and remove one empty leading segment. If at most one segment remains for multiple queries, split the normalized response on LF instead. Truncate or right-pad with empty strings.

### Romaji recovery

Lowercase, NFKD-normalize, remove combining marks, tokenize contiguous ASCII letters. Require at least one strong hit and combined strong/weak hits covering ≥30% of tokens.

Strong: `desu masu kara kedo nani dame yatte suru shite imasu deshita mashita janai iie arigato arigatou gomen nasai sumimasen oyasumi ohayo ohayou moshi etto sugoi suggoi kimochi yada nanda honto hontou yamete itte kudasai chotto mada watashi boku anata kimi ikimasu wakarimashita wakatta hora sorosoro ashita omotte iku tabete tabesase yaru hai darou daro soseji kirei oishii dekita`.

Weak: `wa ga wo ni mo ne yo ka shi un ja na no te`.

Unless `MT_ROMAJI_RETRY` equals `0`, `false` or `no`, reask flagged source lines together, renumbered, using system and user messages only, appending a correction requesting natural target-language translation rather than romanization. Retry the first 20 remaining failures individually. Parse repaired markers by numeric ID, allowing unnumbered singleton responses. Accept only nonempty non-romaji replacements. Warn on exceptions and retain existing results.

### Errors and accounting

Per chunk, poll every 0.1 seconds. Cancel and restart after 300 then 450 seconds; raise generic timeout after 600 seconds. Independently retry `RateLimitError` after two seconds and `APIError` after one second; third occurrence of either propagates. Other exceptions propagate.

Reject results containing `I'm sorry, but I can't assist with that request`.

Accumulate successful primary responses' `usage.total_tokens`, retaining latest usage separately. Romaji calls are excluded. After processing all chunks, when latest usage is nonzero, log:

`Used {last} tokens (Total: {cumulative})`

**Quirk:** Latest means last primary request, not the whole batch.
