"""
convert_baberu_decoder.py  -  one-time: Baberu OCR's text decoder -> batched ONNX
==================================================================================
The published ONNX decoders read ONE crop at a time (batch fixed at 1) and the
prefill hands back scores for all 257 positions (~15 MB per crop, all but one
thrown away). One GPU call per character per crop made OCR ~2 s per crop.

This exports the decoder from the author's own weights (model.safetensors)
using the author's own layers, with:
  - any number of crops per call (batch dimension), so a page's crops are
    decoded together and each GPU step serves all of them;
  - prefill returning only the last position's scores;
  - float weights (Vulkan has no int8 matmul).
All crops share the prompt length (256 image tokens + <bos>), so they stay in
step and need no padding mask: the step's all-zero attention mask is built
from the cache's own shape.

    python convert_baberu_decoder.py <dir with modeling_baberu.py, configuration_baberu.py,
                                      config.json, model.safetensors> <out dir>
"""
import json
import os
import sys

import torch
import torch.nn as nn


def main(src, out):
    sys.path.insert(0, src)
    from configuration_baberu import BaberuOCRConfig
    import modeling_baberu as MB
    from safetensors.torch import load_file

    cfg_d = json.load(open(os.path.join(src, "config.json")))
    cfg = BaberuOCRConfig(**{k: v for k, v in cfg_d.items() if k not in ("architectures", "auto_map")})
    dec = MB.BaberuModel(cfg)
    sd = load_file(os.path.join(src, "model.safetensors"))
    missing, unexpected = dec.load_state_dict(
        {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}, strict=False)
    if missing:
        raise SystemExit("missing decoder weights: %s" % missing[:5])
    dec.eval()
    for prm in dec.parameters():
        prm.requires_grad_(False)
    dec.rotary_emb._build_cache(cfg.max_position_embeddings, device=torch.device("cpu"))
    cap = cfg.final_logit_softcap
    L = cfg.num_hidden_layers

    def head(h):                       # tied lm_head + final soft-cap
        logits = h @ dec.embed_tokens.weight.t()
        return torch.tanh(logits / cap) * cap if cap else logits

    class Prefill(nn.Module):
        def __init__(self):
            super().__init__()
            self.dec = dec               # weights become part of the export

        def forward(self, vision_embeds, input_ids):
            x = torch.cat([vision_embeds, dec.embed_tokens(input_ids)], dim=1)
            o = dec(inputs_embeds=x, use_cache=True, return_dict=True)
            ks = [p[0] for p in o.past_key_values]
            vs = [p[1] for p in o.past_key_values]
            return (head(o.last_hidden_state[:, -1, :]), *ks, *vs)

    class Step(nn.Module):
        def __init__(self):
            super().__init__()
            self.dec = dec

        def forward(self, input_ids, position_ids, *past):
            pk, pv = past[:L], past[L:]
            h = dec.embed_tokens(input_ids)
            cos, sin = dec.rotary_emb(h, position_ids)
            zero = (pk[0][:, :1, :, :1] * 0).transpose(2, 3)          # [B,1,1,past]
            mask = torch.cat([zero, zero[:, :, :, :1]], dim=3)         # [B,1,1,past+1]
            ks, vs = [], []
            for i, layer in enumerate(dec.layers):
                h, (k, v) = layer(hidden_states=h, cos=cos, sin=sin, attention_mask=mask,
                                  past_key_value=(pk[i], pv[i]), use_cache=True)
                ks.append(k); vs.append(v)
            return (head(dec.norm(h)[:, -1, :]), *ks, *vs)

    os.makedirs(out, exist_ok=True)
    B, NV, H = 2, 256, cfg.hidden_size
    kvh, hd = cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
    names_k = [f"present_k{i}" for i in range(L)]; names_v = [f"present_v{i}" for i in range(L)]
    with torch.no_grad():
        ve = torch.randn(B, NV, H); ids = torch.ones(B, 1, dtype=torch.long)
        dyn = {"vision_embeds": {0: "batch"}, "input_ids": {0: "batch"}, "logits": {0: "batch"}}
        dyn.update({n: {0: "batch"} for n in names_k + names_v})
        torch.onnx.export(Prefill(), (ve, ids), os.path.join(out, "decoder_prefill_batched.onnx"),
                          input_names=["vision_embeds", "input_ids"], output_names=["logits"] + names_k + names_v,
                          dynamic_axes=dyn, opset_version=17, dynamo=False)
        past = [torch.randn(B, kvh, NV + 3, hd) for _ in range(2 * L)]
        pin = [f"past_k{i}" for i in range(L)] + [f"past_v{i}" for i in range(L)]
        dyn = {"input_ids": {0: "batch"}, "position_ids": {0: "batch"}, "logits": {0: "batch"}}
        dyn.update({n: {0: "batch", 2: "past_len"} for n in pin})
        dyn.update({n: {0: "batch", 2: "total_len"} for n in names_k + names_v})
        torch.onnx.export(Step(), (ids, torch.full((B, 1), NV + 4, dtype=torch.long), *past),
                          os.path.join(out, "decoder_step_batched.onnx"),
                          input_names=["input_ids", "position_ids"] + pin, output_names=["logits"] + names_k + names_v,
                          dynamic_axes=dyn, opset_version=17, dynamo=False)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
