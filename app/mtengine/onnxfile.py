"""Reads an .onnx file without any library, and writes changed numbers back into the same places of a copy.

straight(): the borrowed LaMa file has a fault (found 2026-12-26). Its layers that see the whole picture at once turn the
picture into waves and back. On the way back the mirrored half of the waves stands one place too far, and one wave counts
twice: whoever turned it into this format wrote the way back by hand and forgot that an even width has a middle. Dots, nets
and hatching came out as smudge. One number per place puts it right (parity/paint/lama.py: exactly LaMa as its makers meant it)."""
import os
import struct
import numpy as np

KINDS = {1: np.float32, 6: np.int32, 7: np.int64, 9: np.bool_, 10: np.float16, 11: np.float64}


def _int(b, i):
    v = s = 0
    while True:
        c = b[i]; i += 1; v |= (c & 127) << s; s += 7
        if c < 128: return v, i


def fields(b, i, end):
    """-> (number, value or (from, to))"""
    while i < end:
        k, i = _int(b, i); n, w = k >> 3, k & 7
        if w == 0: v, i = _int(b, i); yield n, v
        elif w == 1: yield n, (i, i + 8); i += 8
        elif w == 5: yield n, (i, i + 4); i += 4
        else: l, i = _int(b, i); yield n, (i, i + l); i += l


def signed(v): return v - (1 << 64) if v >> 63 else v


def ints(b, v):
    if isinstance(v, int): return [signed(v)]
    out, i = [], v[0]
    while i < v[1]: x, i = _int(b, i); out.append(signed(x))
    return out


def tensor(b, a, e):
    dims, kind, name, raw, num = [], 1, "", None, []
    for n, v in fields(b, a, e):
        if n == 1: dims += ints(b, v)
        elif n == 2: kind = v
        elif n == 8: name = bytes(b[v[0]:v[1]]).decode()
        elif n == 9: raw = v
        elif n == 4: num.append(np.frombuffer(b[v[0]:v[1]], np.float32))
        elif n in (5, 7): num.append(np.array(ints(b, v)))
    x = np.frombuffer(b[raw[0]:raw[1]], KINDS[kind]) if raw else (np.concatenate(num).astype(KINDS[kind]) if num else np.zeros(0, KINDS[kind]))
    return name, x.reshape(dims), raw


def load(path):
    """-> bytes, nodes [(op, inputs, outputs, attributes)], numbers {name: (array, place in the file)}, inputs, outputs"""
    b = memoryview(open(path, "rb").read()); text = lambda v: bytes(b[v[0]:v[1]]).decode(); nodes, held, ins, outs = [], {}, [], []
    g = next(v for n, v in fields(b, 0, len(b)) if n == 7)
    for n, v in fields(b, *g):
        if n == 5: name, x, raw = tensor(b, *v); held[name] = (x, raw)
        elif n in (11, 12): (ins if n == 11 else outs).append(text(next(w for m, w in fields(b, *v) if m == 1)))
        elif n == 1:
            i, o, op, at = [], [], "", {}
            for m, w in fields(b, *v):
                if m == 1: i.append(text(w))
                elif m == 2: o.append(text(w))
                elif m == 4: op = text(w)
                elif m == 5:
                    name, val, many = "", None, []
                    for q, z in fields(b, *w):
                        if q == 1: name = text(z)
                        elif q == 2: val = struct.unpack("<f", b[z[0]:z[1]])[0]
                        elif q == 3: val = signed(z)
                        elif q == 4: val = text(z)
                        elif q == 5: val = tensor(b, *z)[1]
                        elif q == 7: many += list(np.frombuffer(b[z[0]:z[1]], np.float32))
                        elif q == 8: many += ints(b, z)
                    at[name] = many if many else val
            nodes.append((op, i, o, at))
    return b, nodes, held, ins, outs


_ENDS = {}                   # path -> where the number stands that says where the mirrored half ends


def straight(path, width):
    """The LaMa file for pictures of this width, its fault put right -> bytes. Another file is handed back as it is."""
    b = bytearray(open(path, "rb").read()); known = (os.path.getsize(path), os.path.getmtime(path))
    if _ENDS.get(path, (None,))[0] != known:
        view = memoryview(b); g = next(v for n, v in fields(view, 0, len(view)) if n == 7); at, wanted = {}, []; text = lambda v: bytes(view[v[0]:v[1]]).decode()
        for n, v in fields(view, *g):
            if n != 1: continue
            i, o, op, value = [], "", "", None
            for m, w in fields(view, *v):
                if m == 1: i.append(text(w))
                elif m == 2: o = text(w)
                elif m == 4: op = text(w)
                elif m == 5 and value is None: value = next((z for q, z in fields(view, *w) if q == 5), None)
            if op == "Constant" and value: at[o] = value
            elif op == "Sub" and "/convg2g/fu/Sub_" in o and len(i) == 2: wanted.append(i[1])
        places = []
        wanted = [n for n in wanted if n in at]
        for name in wanted:
            _n, x, raw = tensor(view, *at[name])
            if raw and x.dtype == np.int64 and x.size == 1 and int(x.reshape(-1)[0]) == 1: places.append(raw)
            del x
        view.release(); _ENDS[path] = (known, places if len(places) == len(wanted) else [])
    if width // 8 % 2 == 0:                      # an odd width has no middle: there the file is right
        for a, e in _ENDS[path][1]: b[a:e] = (2).to_bytes(8, "little")
    return bytes(b)


def save(b, held, new, path):
    """The same file with other numbers"""
    c = bytearray(b)
    for name, x in new.items():
        old, raw = held[name]; assert raw and old.shape == x.shape, name; c[raw[0]:raw[1]] = x.astype(old.dtype).tobytes()
    open(path, "wb").write(c)


if __name__ == "__main__":
    import collections, sys
    b, nodes, held, ins, outs = load(sys.argv[1]); print(collections.Counter(n[0] for n in nodes)); print(ins, outs, len(held), sum(x.size for x, _ in held.values()) / 1e6, "million", collections.Counter(str(x.dtype) for x, _ in held.values()))
    seen = {}
    for op, i, o, at in nodes:
        if seen.setdefault(op, 0) < 2: seen[op] += 1; print(op, [(q, held[q][0].shape) if q in held else q for q in i], o, {k: (v if not hasattr(v, "shape") or v.size < 6 else v.shape) for k, v in at.items()})
