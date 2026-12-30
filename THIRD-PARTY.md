# What is ours and what others made

**InkChange:** ink, because most manga is drawn with it; change, because the words are changed into another language.

## Made for InkChange

Our own work, under the GNU AGPL 3.0 (`LICENSE`), the font under the SIL Open Font License 1.1.

| Name | What it does | Where |
|---|---|---|
| **InkChange Engine** | reads the whole book first, remembers its names, then translates page by page | `app/mtengine` |
| **InkChange Lines** | finds panels, bubbles and text with straight lines; panels and bubbles without a trained model, the text together with QIC | `app/mtengine/lines.py`, `see.py`, `piles.py`, `frames.py`, `ours.py`, `rooms.py`, `texts.py`, `finder.py` |
| **InkChange Cutter** | says for every point of a page whether it is part of a letter; a small model of our own, trained from nothing on 2026-12-29 on pages made by our own code (no page of any book) | `app/mtengine/cutter.py`, `models/letters/letters.onnx`, training in `app/parity/letters` |
| **InkChange Eraser** | fills paper and soft shading where the Japanese was | `app/mtengine/fill.py` |
| **InkChange Lettering** | fits the new words into the bubbles | `app/mt_typeset.py`, `mt_place.py` |
| **InkChange Clean** | finds the names of web sites printed on the pages and takes them out | `app/mtengine/stamps.py` |
| **QIC** (Qwen Ink Change) | sees where writing stands on a page, whether a place is writing or drawing, and whether a person is behind it. Our judges and our small word list on top of Qwen3.5-0.8B, whose weights are unchanged (see below) | `app/mtengine/eye.py`, `eye.npz`, `models/judge` |
| **InkChange Font** | Narrow, Regular, Slim, Tall; Latin and Russian | `fonts/InkChange-*.ttf`, drawn by `Tools/font` |
| **InkChange window, logo, installer** | | `app/mt_screens.py`, `mt_look.py`, `Tools/dev/logo`, `Tools/installer` |

# What others made

Everything below belongs to its authors, keeps its name and stays under its licence. InkChange would not exist without them. Thank you.

## AI models

| File | Made by | Licence |
|---|---|---|
| `models/translator/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf` | Google (Gemma 4), changed by HauhauCS: huggingface.co/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive | listed as "gemma"; Google's original is Apache-2.0 |
| `models/translator/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q6_K.gguf` | Qwen team, Alibaba (Qwen3.5-4B), changed by HauhauCS: huggingface.co/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive. Not packed; fetched only when it is chosen | Apache 2.0 |
| `models/inpainting/lama-ink.onnx` | LaMa (advimman, Apache-2.0) for manga by dreMaz (AnimeMangaInpainting, MIT), exported by ogkalu: huggingface.co/ogkalu/lama-manga-onnx-dynamic. **Changed by InkChange:** trained further on 2026-12-27 on drawings made by our own code, and a fault of the exported file is put right while loading | Apache-2.0 |
| `models/ocr/ink/*` | Baberu OCR v1.2 (huggingface.co/genshiai-daichi/baberu-ocr); its author trained it with Manga109-s and COO. **Changed by InkChange:** trained further on 2026-12-28 on lettering made by our own code (no page of any book), mixed half and half with the original weights, decoders exported again for batches | Apache-2.0, see the LICENSE file there |
| `models/judge/qic_page.onnx` (part of QIC) | the vision encoder of Qwen3.5-0.8B by the Qwen team, Alibaba (huggingface.co/Qwen/Qwen3.5-0.8B, GGUF by Unsloth), cut out and written as ONNX by `Tools/dev/converters/cut_qwen_eye.py`; weights unchanged. The judge on top (`app/mtengine/eye.npz`) is our own | Apache-2.0 |
| `models/judge/qic.gguf`, `qic_eyes.gguf` (part of QIC) | built on Qwen3.5-0.8B by the Qwen team, Alibaba (GGUF by Unsloth). All layers unchanged; only the word list is cut to the words of our own questions by `Tools/dev/converters/fewer_words.py` | Apache-2.0 |

## Fonts

| File | Licence |
|---|---|
| `NotoSansMonoCJK-VF.ttf.ttc` | SIL Open Font License 1.1, (c) Adobe |
| `InkChange-Narrow.ttf`, `InkChange-Regular.ttf`, `InkChange-Slim.ttf`, `InkChange-Tall.ttf` | our own, drawn by `Tools/font` (the default): SIL Open Font License 1.1, `fonts/InkChange-LICENSE.txt` |
| `comic shanns 2.ttf` | MIT, (c) 2020 Shannon Miwa |

## Programs

| Part | Licence |
|---|---|
| `runtime/llama` (llama.cpp b13559) | MIT, (c) the ggml authors |
| `runtime/python` (Python 3.12) | PSF License |
| `app/thinning` (one file of scikit-image 0.26.0) | BSD-3-Clause, see the licence file there |

## Methods we learned from

| Project | What | Licence |
|---|---|---|
| Kumiko, njean42 and contributors: github.com/njean42/kumiko | how much of a panel border has to be drawn, straight edges instead of lines (`app/mtengine/frames.py`; the code is our own) | AGPL-3.0 |
| Panelizer, Matthias Humt: github.com/hummat/panelizer | a gutter is known by being even, not by being white | MIT |
| Manga Panel Extractor, Eren (adenzu): github.com/adenzu/Manga-Panel-Extractor | studied: gutter lines that go on until they meet; the tone of the page read at its edge. Nothing of it is used so far | MIT |
| Pang, Cao, Lau, Chan: "A Robust Panel Extraction Method for Manga", ACM Multimedia 2014 (paper) | the white that hangs together with the page's edge as gutter, the largest four-sided figure in a piece, the share of a cut that runs in the gutter | paper; the code is our own |

## Python packages (`venv`)

| Package | Licence |
|---|---|
| certifi 2026.7.22 | Mozilla Public License 2.0 (MPL 2.0) |
| charset-normalizer 3.4.9 | MIT |
| flatbuffers 25.12.19 | Apache Software License |
| fugashi 1.5.2 | MIT AND BSD-3-Clause |
| idna 3.18 | BSD-3-Clause |
| numpy 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| onnxruntime 1.31.0 | MIT License |
| onnxruntime-ep-webgpu 0.6.0 | MIT |
| opencv-python 5.0.0.93 | Apache Software License; with FFmpeg, LGPL-2.1 (texts in the package) |
| packaging 26.3 | Apache-2.0 OR BSD-2-Clause |
| pillow 12.3.0 | MIT-CMU |
| pip 26.2.1 | MIT |
| protobuf 7.36.2 | 3-Clause BSD License |
| pyclipper 1.4.0 | OSI Approved |
| pydensecrf 1.0 | MIT License |
| requests 2.34.2 | Apache Software License |
| shapely 2.2.0 | BSD-3-Clause; with GEOS, LGPL-2.1 (texts in the package) |
| tkinterdnd2 0.6.2 | MIT License |
| unidic-lite 1.0.8 | MIT License; the dictionary itself BSD, LGPL or GPL, as you like |
| urllib3 2.7.0 | MIT |
