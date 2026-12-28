"""
mt_baberu.py  -  Baberu OCR on the GPU through Vulkan
=====================================================
Baberu OCR v1.2 (genshiai-daichi/baberu-ocr, Apache-2.0, Oct 2026): a 115M
manga OCR (DINOv2 encoder + small decoder) that its author reports reads
manga better than Manga-OCR, sound effects especially. JP / ZH / EN.

Files (models/ocr/baberu):
  vision_fp16.onnx            the published image encoder
  decoder_prefill_batched.onnx  exported from the author's weights by
  decoder_step_batched.onnx     Tools/dev/converters/convert_baberu_decoder.py
  vocab.json

Decode = the author's published one (onnx_infer.py): greedy, repetition
penalty 1.2, run caps 12 (letters) / 16 (symbols).

Batched (2026-12-20): read_batch() decodes all of a page's crops together
with decoders re-exported from the author's weights by
Tools/dev/converters/convert_baberu_decoder.py (decoder_*_batched.onnx); one GPU step then
serves every crop. All crops share the prompt length (256 image tokens +
<bos>), so they stay in step - identical text to reading them one by one.
"""
from __future__ import annotations

import json
import os
import unicodedata

import numpy as np

import mt_words

HERE = os.path.dirname(os.path.abspath(__file__))
# models/ocr/ink: trained further by us (parity/read, 2026-12-28), where it is there; MT_READER=borrowed leaves it out
OURS = os.path.join(HERE, "..", "models", "ocr", "ink")
MODEL_DIR = os.environ.get("MT_BABERU_DIR") or next(
    (d for d in ([] if os.environ.get("MT_READER") == "borrowed" else [OURS])
     + [os.path.join(HERE, "..", "models", "ocr", "baberu"), os.path.join(HERE, "models", "ocr", "baberu")]
     if os.path.isfile(os.path.join(d, "vocab.json"))),
    os.path.join(HERE, "models", "ocr", "baberu"))

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_PAST = [f"past_k{i}" for i in range(6)] + [f"past_v{i}" for i in range(6)]


SIZES = (16, 32, 64)       # crops read together; each size needs its own GPU session


class BaberuReader:
    def __init__(self, model_dir=MODEL_DIR):
        import mt_vulkan          # GPU only - stops the run rather than use the CPU
        d = model_dir
        self.vis = mt_vulkan.session(os.path.join(d, "vision_fp16.onnx"), "OCR (Baberu) image", dims={"batch": 1})
        self.dir = d
        self._bsess = {}
        with open(os.path.join(d, "vocab.json"), encoding="utf-8") as f:
            charset = json.load(f)
        self.id2ch = {i + 4: ch for i, ch in enumerate(charset)}
        mt_words.set_letters(charset)
        self.bos, self.eos = 1, 2
        self.content_ids = {i + 4 for i, ch in enumerate(charset)
                            if len(ch) == 1 and ch not in "ーｰ〜~" and unicodedata.category(ch)[0] in "LN"}

    @staticmethod
    def _prep(pil_image):
        from PIL import Image
        img = pil_image.convert("RGB").resize((224, 224), Image.BICUBIC)
        x = (np.asarray(img, np.float32) / 255.0 - _MEAN) / _STD
        return x.transpose(2, 0, 1)[None]

    def __call__(self, pil_image):
        """Read one crop."""
        return self.read_batch([pil_image])[0]

    # ------------------------------------------------------------ batched
    def _batched(self, kind, n):
        """Batched prefill/step session for n crops (batch size fixed per session)."""
        import mt_vulkan
        key = (kind, n)
        if key not in self._bsess:
            if len(self._bsess) >= 8:
                self._bsess.pop(next(iter(self._bsess)))
            self._bsess[key] = mt_vulkan.session(
                os.path.join(self.dir, "decoder_%s_batched.onnx" % kind),
                "OCR (Baberu) %s x%d" % (kind, n), dims={"batch": n})
        return self._bsess[key]

    def read_batch(self, pil_images, max_new_tokens=256, repetition_penalty=1.2,
                   max_content_run=12, max_symbol_run=16, with_confidence=False):
        """Read several crops at once -> list of strings (same decode as __call__).

        with_confidence: also return, per crop, how sure the model was - the
        geometric mean of the probability of each character it chose (from
        the raw scores, before the repetition penalty). 0 for empty text.
        """
        real = len(pil_images)
        if real == 0:
            return ([], []) if with_confidence else []
        # Low memory (mt_perf): a few at a time. Each crop is read on its own
        # either way, so the text does not change.
        most = int(os.environ.get("MT_OCR_BATCH") or 0)
        if most and real > most:
            parts = [self.read_batch(pil_images[i:i + most], max_new_tokens, repetition_penalty,
                                     max_content_run, max_symbol_run, with_confidence)
                     for i in range(0, real, most)]
            if with_confidence:
                return [t for p in parts for t in p[0]], [c for p in parts for c in p[1]]
            return [t for p in parts for t in p]
        vis = np.concatenate([self.vis.run(["vision_embeds"], {"pixel_values": self._prep(im)})[0]
                              for im in pil_images], axis=0)
        # Round the batch up to a fixed size: every new size meant a new GPU
        # session (~1.7 s each, measured 2026-12-20). Spare rows repeat the
        # first crop and their output is dropped.
        # Low memory loads the sessions anew for every page, so a small one is
        # a pure gain there (3.93 -> 3.63 s a page, 2026-12-21). In full mode
        # it would hold 460 MB more for 0.2 s.
        sizes = (8,) + SIZES if most else SIZES
        n = next((b for b in sizes if b >= real), real)
        if n > real:
            vis = np.concatenate([vis, np.repeat(vis[:1], n - real, axis=0)], axis=0)
        out = self._batched("prefill", n).run(None, {
            "vision_embeds": vis, "input_ids": np.full((n, 1), self.bos, np.int64)})
        logits, present = out[0].astype(np.float64), out[1:]
        V = logits.shape[1]
        seen = np.zeros((n, V), bool); seen[:, self.bos] = True
        content = np.zeros(V, bool); content[list(self.content_ids)] = True
        toks = [[] for _ in range(n)]
        last = np.zeros(n, np.int64); run = np.zeros(n, np.int64)
        done = np.zeros(n, bool)
        done[real:] = True                 # padding rows: never collected
        pos = vis.shape[1] + 1
        rows = np.arange(n)
        step = self._batched("step", n)
        logp = np.zeros(n); cnt = np.zeros(n)
        second = [[] for _ in range(n)]     # per sign: the reader's next best ones, and how likely
        for _ in range(max_new_tokens):
            raw = logits
            pen = np.where(logits < 0, logits * repetition_penalty, logits / repetition_penalty)
            logits = np.where(seen, pen, logits)
            cap = np.where(content[last], max_content_run, np.where(last > 3, max_symbol_run, 0))
            capped = (cap > 0) & (run >= cap)
            logits[rows[capped], last[capped]] = -np.inf
            nxt = logits.argmax(axis=1)
            if with_confidence:
                mx = raw.max(axis=1, keepdims=True)
                lse = (mx + np.log(np.exp(raw - mx).sum(axis=1, keepdims=True)))[:, 0]
                live = ~done & (nxt != self.eos)
                logp[live] += raw[rows[live], nxt[live]] - lse[live]
                cnt[live] += 1
                best = np.argpartition(raw, -40, axis=1)[:, -40:]
                for i in np.nonzero(live)[0]:
                    second[i].append([(self.id2ch.get(int(t), ""), float(np.exp(raw[i, t] - lse[i])))
                                      for t in best[i]])
            for i in range(n):
                if done[i]:
                    continue
                if nxt[i] == self.eos:
                    done[i] = True
                    continue
                toks[i].append(int(nxt[i]))
            if done.all():
                break
            run = np.where(nxt == last, run + 1, 1)
            last = nxt
            seen[rows, nxt] = True
            feed = {"input_ids": nxt.reshape(n, 1).astype(np.int64),
                    "position_ids": np.full((n, 1), pos, np.int64)}
            feed.update(dict(zip(_PAST, present)))
            out = step.run(None, feed)
            logits, present = out[0].astype(np.float64), out[1:]
            pos += 1
        texts = ["".join(self.id2ch.get(t, "") for t in tk) for tk in toks[:real]]
        if not with_confidence:
            return texts
        conf = [float(np.exp(logp[i] / cnt[i])) if cnt[i] else 0.0 for i in range(real)]
        for i in range(real):
            texts[i] = mt_words.real_words([self.id2ch.get(t, "") for t in toks[i]], second[i])
        return texts, conf
