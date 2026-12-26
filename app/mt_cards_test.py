"""Cards we do not have, and models in half precision. Made-up lists: no card is needed."""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mt_cards as C
import mt_widen as W

ok = True


def check(name, cond, more=""):
    global ok
    ok = ok and bool(cond)
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond or not more else "  -> %s" % (more,)))


def card(name, kind, gb, index=0, half=True):
    return {"name": name, "kind": kind, "memory_mb": int(gb * 1024), "index": index, "half": half, "luid": index + 1, "driver": "1", "vulkan": "1.3.0",
            "biggest_buffer_mb": 4095, "vendor": 1}


iris, rtx, gtx, big = card("Intel Iris Xe", "built-in", 16), card("NVIDIA RTX 3050", "separate", 4, 1), card("NVIDIA GTX 1060", "separate", 6, 1, half=False), card("NVIDIA RTX 4090", "separate", 24, 2)
print("\nwhich card")
check("a laptop with two: the strong one, though the built-in chip says it has more memory", C.choose([iris, rtx]) is rtx and C.choose([rtx, iris]) is rtx)
check("saving power: the built-in chip", C.choose([iris, rtx], saving=True) is iris)
check("saving power without one: the card there is", C.choose([rtx], saving=True) is rtx)
check("only a built-in chip: that one", C.choose([iris]) is iris)
check("two separate cards: the one with more memory", C.choose([rtx, big]) is big)
check("no card at all", C.choose([]) is None)
kept = C._CACHE, os.environ.pop("MT_CARD", None), os.environ.pop("MT_GPU_LIKE", None)
C._CACHE = [iris, gtx]
check("a GTX 10: no half precision", C.best() is gtx and not C.half())
os.environ["MT_CARD"] = "saving"
check("the chip beside it can", C.best() is iris and C.half())
del os.environ["MT_CARD"]
C._CACHE = []
check("nothing known about the card: as before", C.half() and C.best() is None and "No card" in C.report())
C._CACHE = [iris, gtx]
check("the report names every card and marks ours", "* NVIDIA GTX 1060" in C.report() and "- Intel Iris Xe" in C.report() and "half precision no" in C.report())

C._CACHE = [gtx, big]
check("two separate cards, one without half precision: the safe way", C.best() is big and not C.half())

print("\nthe translator gets the same card")
from mtengine import builtin
C._CACHE = [iris, gtx]
check("with two cards it is told which", builtin._one_card().get("GGML_VK_VISIBLE_DEVICES") == "1")
C._CACHE = [rtx]
check("with one card nothing is set, as before", "GGML_VK_VISIBLE_DEVICES" not in builtin._one_card())

print("\nmemory of a built-in chip")
import mt_hardware as H
import mt_perf
import mt_vulkan


class Dev:
    def __init__(self, **m):
        self.device = type("D", (), {"metadata": m, "vendor": "Intel"})()


real = mt_vulkan._device, H.ram
C._CACHE = [iris]
mt_vulkan._device, H.ram = lambda: Dev(Description="Intel Iris Xe", Discrete="0", DxgiVideoMemory="128 MB", LUID="1"), lambda: {"total_mb": 16000, "free_mb": 9000}
g = H.gpu()
check("it works in the PC's memory, not in the 128 MB Windows names", g["free_mb"] == 9000 and g["total_mb"] == 16384 and not g["discrete"], g)
check("9 GB free is enough", mt_perf.shortage() == "", mt_perf.shortage())
H.ram = lambda: {"total_mb": 8000, "free_mb": 5000}
check("5 GB for both together is not, and it is said", "RAM" in mt_perf.shortage(), mt_perf.shortage())
mt_vulkan._device, H.ram = real
C._CACHE = kept[0]
for n, v in (("MT_CARD", kept[1]), ("MT_GPU_LIKE", kept[2])):
    if v is not None:
        os.environ[n] = v

print("\nhalf precision written in full")
b, v = W._block, lambda n, x: W._put(n << 3) + W._put(x)                      # noqa: E731
nums = np.array([0, 1, -2.5, 65504, 6e-8, np.inf], "<f2")
raw = b(5, v(1, 6) + v(2, 10) + b(8, b"weights") + b(9, nums.tobytes()))
listed = b(5, v(1, 6) + v(2, 10) + b(8, b"listed") + b(5, b"".join(W._put(int(x)) for x in nums.view("<u2"))))
whole = b(5, v(1, 1) + v(2, 7) + b(9, struct.pack("<q", 10)))
cast = b(1, b(1, b"x") + b(2, b"y") + b(4, b"Cast") + b(5, b(1, b"to") + v(3, 10) + v(20, 2)))
axis = b(1, b(1, b"y") + b(2, b"z") + b(4, b"Softmax") + b(5, b(1, b"axis") + v(3, 10) + v(20, 2)))
inp = b(11, b(1, b"x") + b(2, b(1, v(1, 10) + b(2, b(1, v(1, 10))))))
model = v(1, 8) + b(7, cast + axis + raw + listed + whole + inp) + b(8, v(2, 17))
new = W.wide(model)
check("every place is found, none is left", W.halves(model) == 4 and W.halves(new) == 0, (W.halves(model), W.halves(new)))
graph = next(x for n, _k, x, _r in W._fields(new) if n == 7)
tensors = [{n: x for n, _k, x, _r in W._fields(t)} for n, _k, t, _r in W._fields(graph) if n == 5]
check("the values are the same", all(np.array_equal(np.frombuffer(t[9], "<f4"), nums.astype("<f4")) and t[2] == 1 for t in tensors[:2]))
check("whole numbers, an axis and a size that happen to be 10 stay", tensors[2][2] == 7 and v(3, 10) in bytes(graph) and b(2, b(1, v(1, 10))) in bytes(graph))
check("a model without any is not touched, to the byte", W.wide(new) == new)
try:
    W.wide(model[:-3])
    check("a file that is cut off is refused", False)
except (ValueError, IndexError):
    check("a file that is cut off is refused", True)

print("\nthe report holds nothing private")
from mt_screens import clean_of_names as clean
for line, bad in ((r"STOPPED: D:\Some Name\My Book\01.png cannot run", ("Some", "Book", "01.png")), ("Error in 'secret title 05.webp' at step 2", ("05.webp", "secret", "title")),
                  ("ERROR page my secret book 7.jpg failed", ("secret", "7.jpg")),
                  ("error 401 https://api.example.com/v1?key=abc key sk-" + "abcdefgh" * 4, ("example", "abcdefgh")), ("ERROR \u9b54\u529b\u30bc\u30ed\u306e", ("\u9b54",)),
                  (r"\\server\share\x failed", ("server",))):
    check("cleaned: " + clean(line).encode("ascii", "replace").decode(), not any(x in clean(line) for x in bad))
check("the reason after a path stays", "cannot run" in clean(r"STOPPED: D:\Some Name\My Book\01.png cannot run"))
check("the reason itself stays", "graphics card may be full" in clean("ERROR the graphics card may be full"))
print("\nALL PASS" if ok else "\nFAILURES")
raise SystemExit(0 if ok else 1)
