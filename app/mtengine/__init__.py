"""
mtengine  -  InkChange's own translation engine
=====================================================
Written from scratch for InkChange (2026-12-20). Every model runs on the
GPU through Vulkan (ONNX Runtime + WebGPU plugin, see ../mt_vulkan.py);
there is no PyTorch. The upstream manga-image-translator engine served only
as a behaviour reference and as the yardstick results were checked against.

Stages
  finder      text lines by the line method (texts.py), judged by QIC (eye.py)
  read        Baberu OCR + colours measured from the page
  group       lines -> speech regions
  translate   the built-in AI / any OpenAI-compatible service / Gemini
  mask        what to erase
  inpaint     manga LaMa
  letter      mt_typeset (ours)
"""
