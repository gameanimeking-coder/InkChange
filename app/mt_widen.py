"""A model in half precision, rewritten in full precision, for cards that cannot do the half.

Only the kind of number changes: every half-precision weight becomes the same value as a normal
float, every "make it half" step makes it a float. Nothing is lost, the file only gets bigger, so
it is made in memory when needed. No onnx package: an ONNX file is protobuf, and the few places
that name a number kind are easy to find.

  wide(bytes) -> bytes          the same model without half precision
  halves(bytes) -> int          how many places name half precision
"""
from __future__ import annotations

import numpy as np

HALF, FULL = 10, 1
# where to look, by the field numbers of onnx.proto:  message -> {field: message inside}
_INSIDE = {"Model": {7: "Graph", 25: "Function"}, "Graph": {1: "Node", 5: "Tensor", 11: "Value", 12: "Value", 13: "Value"},
           "Function": {7: "Node", 12: "Value"}, "Node": {5: "Attribute"},
           "Attribute": {5: "Tensor", 6: "Graph", 10: "Tensor", 11: "Graph", 14: "Type", 15: "Type"},
           "Value": {2: "Type"}, "Type": {1: "Elem", 8: "Elem", 4: "Sequence", 9: "Sequence"}, "Sequence": {1: "Type"}}


def _varint(b, i):
    n = shift = 0
    while True:
        c = b[i]
        i += 1
        n |= (c & 127) << shift
        if c < 128:
            return n, i
        shift += 7


def _put(n):
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def _fields(b):
    """(number, kind, value, the bytes as they stand)"""
    i, end = 0, len(b)
    while i < end:
        start = i
        key, i = _varint(b, i)
        kind = key & 7
        if kind == 0:
            v, i = _varint(b, i)
        elif kind == 2:
            n, i = _varint(b, i)
            v = b[i:i + n]
            i += n
        elif kind in (1, 5):
            n = 8 if kind == 1 else 4
            v = b[i:i + n]
            i += n
        else:
            raise ValueError("not an ONNX file")
        if i > end:
            raise ValueError("the model file is cut off")
        yield key >> 3, kind, v, b[start:i]


def _block(number, data):
    return _put(number << 3 | 2) + _put(len(data)) + bytes(data)


def _tensor(b, seen):
    fields = list(_fields(b))
    if not any(n == 2 and k == 0 and v == HALF for n, k, v, _r in fields):
        return bytes(b)
    if any(n in (13, 14) for n, _k, _v, _r in fields):
        raise ValueError("a model with its weights in a second file")
    seen[0] += 1
    out, loose = [], []
    for n, k, v, raw in fields:
        if n == 2:
            out.append(_put(2 << 3) + _put(FULL))
        elif n == 9:
            out.append(_block(9, np.frombuffer(v, "<f2").astype("<f4").tobytes()))
        elif n == 5:                                    # half floats as whole numbers, one by one or packed
            if k == 0:
                loose.append(v)
            else:
                i = 0
                while i < len(v):
                    x, i = _varint(v, i)
                    loose.append(x)
        else:
            out.append(bytes(raw))
    if loose:
        out.append(_block(9, np.array(loose, "<u2").view("<f2").astype("<f4").tobytes()))
    return b"".join(out)


def _attribute(b, seen, op):
    """`to` of Cast, `dtype` of the makers of numbers"""
    fields = list(_fields(b))
    name = next((bytes(v) for n, _k, v, _r in fields if n == 1), b"")
    out = []
    for n, k, v, raw in fields:
        if n == 3 and k == 0 and v == HALF and (name, op) in _KINDS:
            seen[0] += 1
            out.append(_put(3 << 3) + _put(FULL))
        elif k == 2 and n in _INSIDE["Attribute"]:
            out.append(_block(n, _walk(v, _INSIDE["Attribute"][n], seen)))
        else:
            out.append(bytes(raw))
    return b"".join(out)


_KINDS = {(b"to", b"Cast")} | {(b"dtype", op) for op in (b"RandomNormal", b"RandomUniform", b"RandomNormalLike", b"RandomUniformLike", b"EyeLike", b"Bernoulli",
                                                       b"Multinomial")} | {(b"output_datatype", b"BlackmanWindow"), (b"output_datatype", b"HannWindow"),
                                                                           (b"output_datatype", b"HammingWindow"), (b"stash_type", b"LayerNormalization")}


def _walk(b, what, seen):
    if what == "Tensor":
        return _tensor(b, seen)
    inside, out = _INSIDE.get(what, {}), []
    op = next((bytes(v) for n, k, v, _r in _fields(b) if n == 4 and k == 2), b"") if what == "Node" else b""
    for n, k, v, raw in _fields(b):
        if what == "Elem" and n == 1 and k == 0 and v == HALF:
            seen[0] += 1
            out.append(_put(1 << 3) + _put(FULL))
        elif k == 2 and n in inside:
            out.append(_block(n, _attribute(v, seen, op) if inside[n] == "Attribute" else _walk(v, inside[n], seen)))
        else:
            out.append(bytes(raw))
    return b"".join(out)


def wide(data):
    return _walk(memoryview(data), "Model", [0])


def halves(data):
    seen = [0]
    _walk(memoryview(data), "Model", seen)
    return seen[0]
