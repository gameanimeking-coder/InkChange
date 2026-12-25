"""
convert_dbnet_to_onnx.py  -  one-time: the engine's text detector -> ONNX
=========================================================================
The engine's default detector (DBNet ResNet-34, detect-20241225.ckpt) is a
PyTorch model. Vulkan runs ONNX, so this exports it once to
    manga-image-translator/models/detection/detect-20241225.onnx
which the engine's "default_vulkan" detector then runs on the GPU.

Outputs keep the engine's meaning exactly: "db" are the raw scores (the
engine applies the sigmoid afterwards), "mask" is the text mask.
Re-run only if detect-20241225.ckpt itself changes.

    venv\\Scripts\\python.exe Tools\\dev\\converters\\convert_dbnet_to_onnx.py
"""
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
REPO = os.path.join(ROOT, "manga-image-translator")
sys.path.insert(0, REPO)
from manga_translator.detection.default_utils.DBNet_resnet34 import TextDetection  # noqa: E402

CKPT = os.path.join(REPO, "models", "detection", "detect-20241225.ckpt")
OUT = os.path.join(REPO, "models", "detection", "detect-20241225.onnx")


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = TextDetection()
    sd = torch.load(CKPT, map_location="cpu")
    m.load_state_dict(sd["model"] if "model" in sd else sd)
    m.eval().to(dev)
    x = torch.zeros(1, 3, 1536, 1024, device=dev)
    torch.onnx.export(m, (x,), OUT, input_names=["image"], output_names=["db", "mask"],
                      dynamic_axes={"image": {0: "batch", 2: "h", 3: "w"},
                                    "db": {0: "batch", 2: "dh", 3: "dw"},
                                    "mask": {0: "batch", 2: "mh", 3: "mw"}},
                      opset_version=17, dynamo=False)
    print("wrote", OUT, "%.0f MB" % (os.path.getsize(OUT) / 1e6))


if __name__ == "__main__":
    main()
