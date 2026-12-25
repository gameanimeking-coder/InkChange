"""
mtengine  -  InkChange's own translation engine
=====================================================
Written from scratch for InkChange (2026-12-20). Every model runs on the
GPU through Vulkan (ONNX Runtime + WebGPU plugin, see ../mt_vulkan.py);
there is no PyTorch. The upstream manga-image-translator engine served only
as a behaviour reference and as the yardstick results were checked against.

Stages
  detect      text lines from the DBNet probability map (DB algorithm)
  read        Baberu OCR + colours measured from the page
  group       lines -> speech regions
  translate   the built-in AI / any OpenAI-compatible service / Gemini
  mask        what to erase
  inpaint     manga LaMa
  letter      mt_typeset (ours)
"""
