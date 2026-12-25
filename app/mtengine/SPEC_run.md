# Behaviour specification: local manga translation

## 0. The order of a run (ours, 2026-12-25; it comes before what is said below)

1. `mt_works.py` sorts the pages into books: by folder (chapter folders stay together), then by the words in the file names.
   Each book goes through 2 to 5 by itself; `Engine.forget()` empties names, terms and words before the next one.
2. `rounds.py` reads the whole book: the text of all pages is found, then read (`tails.closer` reads what was nearly sure once
   more, closer up), then unclear texts are read again with `memory.py`, then lines are joined to speeches.
   Before and after the joining `faults.py`, the book's fault list, looks for what cannot be right in print and gives each fault one
   remedy; what stays unsettled is left as drawn. It works in this section only and lives as long as the book's memory.
3. `Engine.meet()` hands names, fixed terms and "is this an adult book" to the translator's `exchange`, whichever model it is.
4. Page by page: translate, erase, letter, save. `exchange.keep_promises` holds each answer against the book.
5. The files in `cache/reading` go when the whole book is done; after a power cut they are read instead of the pages.

`MT_BOOK=0` = page by page, `MT_CLOSER=0`, `MT_FAULTS=0`, `MT_AI_CHECK=0` turn single parts off.

## 1. Scope and CLI

This specification describes the supplied source excerpts, particularly the default sequential local processing path. **Unspecified** means the implementation is absent from the references; compatibility must not be inferred.

| Option | Default | Behaviour |
|---|---|---|
| `-i`, `--input` | Required | One or more existing paths. |
| `-o`, `--dest` | Empty | Destination path. |
| `-v`, `--verbose` | False | Debug information, intermediate images and exception tracebacks. |
| `--config-file` | None | UTF-8 JSON or TOML configuration; otherwise default configuration. |
| `--ignore-errors` | False | Enables stage fallbacks and suppresses exhausted file errors. |
| `--overwrite` | False | Process existing destinations. |
| `--font-path` | Empty | Existing font path. |
| `--pre-dict`, `--post-dict` | None | Existing dictionary paths. |
| `--context-size` | 0 | Number of preceding context pages. |
| `--attempts` | 0 | Additional file attempts; −1 means unlimited. |
| `-f`, `--format` | None | Output extension override. |
| `--save-quality` | 100 | JPEG quality integer; advertised range 0–100, not parser-enforced. |
| `--skip-no-text` | False | Suppress saving pages without regions. |
| `--kernel-size` | 3 | Mask refinement convolution kernel size. |
| `--batch-size` | 1 | Above one selects separate folder-batch processing. |
| `--model-dir` | None | Default project models directory. |

Other switches default false: mutually exclusive `--use-gpu`/`--use-gpu-limited`, `--batch-concurrent`, `--disable-memory-optimization`, `--use-mtpe`, `--prep-manual`, `--save-text`, `--load-text`. `--save-text-file` defaults empty; the three text persistence options are mutually exclusive.

Input/font/dictionary validators expand home notation, URL-decode, remove the `file://` portion of `file:///`, and check existence, not object type.

**Quirk:** General options are registered on the parent parser. A separate reparsing helper exists, but the entrypoint handling general options after `local`, as in the requested invocation, is missing.

## 2. Collection, ordering and destinations

Each path-processing invocation checks existence, expands home notation and converts source and nonempty destination to absolute paths. Configuration is loaded per invocation; extension matching is case-insensitive.

**Multiple inputs:** The CLI collects an ordered list, but its dispatch loop is missing. Whether inputs are reordered, combined, or assigned individual destinations is unspecified. Do not assume flattening or automatic basename preservation.

### Directory input

Recursively walk directories, processing each directory’s naturally sorted files before descending. Subdirectory order is not explicitly sorted. Exact natural-sort comparison is unspecified.

- Mirror relative directory structure beneath the destination, creating directories even when empty.
- Default destination: source directory name suffixed `-translated`.
- Reject an existing non-directory destination.
- Ignore only filenames equal to `.thumb`, case-insensitively.
- No image-extension whitelist or explicit destination-subtree exclusion.
- Preserve filenames and extensions unless format overridden.

Lowercase `.txt` inputs are UTF-8 text, split on newline, translated directly, joined with newline and written with `.txt` extension. Other files undergo Pillow open, verification and reopening. Unreadable files produce a warning and failure without retry.

### Individual file input

- No destination: sibling `stem-translated.extension`.
- Destination with empty basename: use source basename in another directory, or append `-translated` in the source directory.
- Otherwise treat destination as a filename; use its stem and its extension unless overridden.

**Quirk:** Absolute-path normalization normally removes trailing separators. An ordinary directory destination therefore enters the filename branch even when it exists. An extensionless destination produces a trailing dot. Multiple calls receiving the same destination can consequently collide. Entrypoint compensation is unspecified.

### Saving

Before opening the input, skip an existing computed destination unless overwriting. Report terminal `saved` and return success.

Quality below 100 implicitly selects `jpg` when no format is supplied; explicit formats other than exactly `jpg` raise an error.

Output extension lookup is case-sensitive:

- `png`, `webp`: Pillow default saving.
- `jpg`, `jpeg`: convert to RGB; JPEG encoding with supplied quality.
- `xcf`, `psd`, `pdf`: delegate to GIMP rendering.
- Anything else: `Format {fmt} is not supported.`

**Quirks:** Text destination correction occurs after the existence check. Existing-output skips count as successful translations in sequential folder totals.

## 3. Image pipeline and progress

Progress identifiers below are literal. **Terminal** means the progress call carries its completion flag.

1. Optional `colorizing`; otherwise retain input.
2. Optional `upscaling` when ratio is truthy; otherwise retain preceding image.
3. Extract RGB and alpha.
4. `detection`: obtain lines, raw mask and optional final mask.
5. No lines → terminal `skip-no-regions`.
6. `ocr`: recognize lines.
7. No remaining lines → terminal `skip-no-text`.
8. `textline_merge`: merge lines, then apply custom shape splitting.
9. Apply pre-dictionary.
10. `translating`: translate and postprocess regions.
11. `after-translating`, including after suppressed translation exceptions.
12. Empty regions → terminal `error-translating`; cancellation sentinel → terminal `cancelled`.
13. `mask-generation` only when final mask is absent; refine using surviving regions.
14. `inpainting`; construct GIMP mask from inpainted BGR plus mask.
15. `rendering`; optionally `rendering_folder:{folder_name}` when hooks and image context exist.
16. Terminal `finished`; reconstruct image using rendered RGB and saved alpha.
17. If configured to revert upscaling, `downscaling` and resize to original dimensions.
18. Save result; terminal `saved`.

All four early exits use the **current colorized/upscaled intermediate image**, not necessarily the original. They still perform optional resizing and verbose final-image saving. Normally they write output even on translation failure. `--skip-no-text` suppresses saving when regions are empty, returning success without `saved`.

The page wrapper records surviving final translations keyed by raw source text when available, otherwise current text, plus indexed originals, unless context saving is disabled. Duplicate source keys collapse. Context selection and dispatch internals are unspecified.

## 4. Dictionaries

Load the pre-dictionary after merging/splitting and replace each region’s source text before translation. Load the post-dictionary after case and punctuation correction, before validation and filtering.

Log only changed pairs, or a no-replacements message.

**Unspecified:** Dictionary encoding, line grammar, comments, delimiters, escaping, regex semantics, replacement ordering and missing-dictionary handling. Neither dictionary helper is supplied.

## 5. Translation postprocessing

Empty input returns no regions. Manual preparation forces translator `none`. Translator `none` assigns empty translations and rendering metadata and immediately retains every region, bypassing subsequent processing, allowing blank inpainted regions.

Otherwise dispatch current source texts with context. Associate results positionally, stopping at the shorter sequence. Uppercase takes precedence over lowercase. Assign target language, alignment and direction.

### Punctuation

Only process nonempty source/translation pairs targeting `CHS`, `CHT` or `JPN`.

Select the first complete source pair in priority order `『』`, `「」`, `【】`. If source opening count equals the destination’s total ASCII double-quote count or fullwidth double-quote count, and destination is non-ASCII, wrap ASCII double-quoted spans in the selected pair.

**Quirk:** Counts compare opening marks against individual quotes, not pairs; fullwidth quotes trigger testing but are not themselves substituted here.

Then process the following standards in order, with corresponding closing marks treated symmetrically:

| Standard | Alternatives |
|---|---|
| `(` | `（「【` |
| `（` | `(「【` |
| `[` | `［【「` |
| `［` | `[【「` |
| `「` | `“‘『【` |
| `『` | `“‘「【` |
| `【` | `(（「『[` |

Process both parenthesis opening standards before their closings, likewise square brackets; remaining standards alternate opening and closing. Replace all alternatives with the standard when its source count is positive, differs from summed source alternative counts, and equals summed destination standard-plus-alternative counts. Changes accumulate.

Finally force `“‘` to `「`, `”’` to `」`, and ASCII square brackets to `【】`.

Apply post-dictionary.

### Checks and filtering

**Checks disabled: no validation retries in this routine.** Independent file retries and translator-internal behaviour are separate.

When enabled, check nonblank regions for repetitive hallucinations and individually retry failures. For more than five regions, check target-language ratio against 0.5; retry the entire page up to configured maximum, replacing only truthy returned entries and rechecking. Exhaustion alone does not discard regions.

**Quirk:** Both checks precede filtering despite comments. Batch replacements do not visibly repeat case, punctuation or dictionary processing.

Filter in original order, first matching reason wins:

1. Whitespace-only/empty: `Translation contain blank areas` — silently drop.
2. Entire untrimmed translation numeric: `Numeric translation`.
3. Configured regex search matches: `Matched filter text: {filter_text}`.
4. Unless translator is `original`, custom equality helper returns true: `Translation identical to original`.

Equality-helper semantics are unspecified. Retain all others without additional trimming.

## 6. Errors and termination

Stage exceptions log traceback and rethrow unless ignoring errors.

| Stage | Ignored-error fallback |
|---|---|
| Colorizing | Original input |
| Upscaling | Colorized/input image |
| Detection | Empty lines, absent masks |
| OCR | Empty lines |
| Merge/splitting | Empty regions |
| Translation/postprocessing | Empty regions |
| Mask generation | Raw mask, otherwise zero mask |
| Inpainting | Original working RGB |
| Rendering | Inpainted image |

Other exceptions reaching file handling report terminal `error-lang` for unsupported language, otherwise `error`. Retry according to attempts; exhausted ignored errors return failure. Translation interruption stops attempts silently. Configuration/path errors outside file handling propagate.

Normal process exit codes are unspecified without the entrypoint. Standard argparse errors normally exit 2. `--save-text` explicitly exits −1 after writing raw translations.

## 7. Observable messages and debug artifacts

Exact message bodies below; braces denote substitutions. Logger prefixes, timestamps, streams and progress-to-log mapping are unspecified. Local logger name: `local`.

**INFO**

- `Translating: "{path}"`
- `Skipping as already translated: "{dest}". Use --overwrite to overwrite existing translations.`
- `Retrying translation! Attempt {attempt}` — append ` of {attempts}` unless unlimited.
- `Saving "{dest}"`
- `Pre-translation replacements:`
- `Post-translation replacements:`
- `{original} => {replacement}`
- `No pre-translation replacements made.`
- `No post-translation replacements made.`
- `Filtered out: {translation}`
- `Reason: {filter_reason}`
- `No further untranslated files found. Use --overwrite to write over existing translations.`
- `Done. Translated {count} image{s} in {time}`
- `Results saved to: "{destination}"`

Plural suffix absent for one. Time uses one decimal and `seconds`, `minutes`, or `hours` at 60/3600-second boundaries. Positive folder totals trigger completion sound.

**WARNING**

- `Failed to open image: {path}`
- `Failed to save debug image: {path}`

**ERROR**

- `Error during {stage}:\n{traceback}` — actual newline; stage identifiers as above, including `textline_merge` and `mask-generation`.
- `{ExceptionClass}: {message}`
- `Error saving {filename} debug image: {message}`

**DEBUG**

- `Not saving due to --skip-no-text`
- `Exception details: {traceback}`
- `Failed to play completion sound: {message}`

**Direct configuration-error prints:** `Couldnt read file`; `Failed to load configuration file`.

Verbose debug PNGs, in production order when applicable:

- `mask_raw.png` — raw mask available.
- `bboxes_unfiltered.png` — detected lines.
- `bboxes.png` — merged regions.
- `inpaint_input.png`, `mask_final.png` — final mask available.
- `inpainted.png` — inpainting result.
- `final.png` — final result after optional resizing, including early exits.

All use the engine’s result-path helper. **Exact debug root and per-image folder naming are unspecified**; only the current-context subfolder progress identifier is visible. Debug writes for the last two images explicitly catch failures; earlier debug operations lack equivalent protection.
