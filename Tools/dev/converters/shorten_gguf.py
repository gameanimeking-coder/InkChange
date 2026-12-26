"""A GGUF language model with only its first layers. python shorten_gguf.py <in.gguf> <out.gguf> <layers>
The tensors are copied byte for byte; only the number of layers in the head changes. For taking what a
model thinks after a few layers, not for writing texts."""
import re, struct, sys

SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def shorten(src, out, keep):
    m = open(src, "rb").read()
    n, k = struct.unpack_from("<QQ", m, 8)
    p, align, blocks = 24, 32, None

    def text(p):
        l = struct.unpack_from("<Q", m, p)[0]
        return m[p + 8:p + 8 + l], p + 8 + l

    def skip(p, t):
        if t == 8:
            return text(p)[1]
        if t == 9:
            e, c = struct.unpack_from("<IQ", m, p)
            p += 12
            for _ in range(c) if e in (8, 9) else ():
                p = skip(p, e)
            return p if e in (8, 9) else p + c * SIZE[e]
        return p + SIZE[t]
    for _ in range(k):
        key, p = text(p)
        t = struct.unpack_from("<I", m, p)[0]
        p += 4
        if key.endswith(b".block_count"):
            blocks = p
        if key == b"general.alignment":
            align = struct.unpack_from("<I", m, p)[0]
        p = skip(p, t)
    head = bytearray(m[:p])
    struct.pack_into("<I", head, blocks, keep)
    parts = []
    for _ in range(n):
        name, p = text(p)
        d = struct.unpack_from("<I", m, p)[0]
        info = m[p:p + 4 + 8 * d + 4]
        p += 4 + 8 * d + 4
        parts.append((name, info, struct.unpack_from("<Q", m, p)[0]))
        p += 8
    base = (p + align - 1) // align * align
    order = sorted(q[2] for q in parts) + [len(m) - base]
    end = {a: b for a, b in zip(order, order[1:])}
    parts = [q for q in parts if not (re.match(rb"blk\.(\d+)\.", q[0]) and int(re.match(rb"blk\.(\d+)\.", q[0])[1]) >= keep)]
    struct.pack_into("<Q", head, 8, len(parts))
    at, infos, data = 0, b"", []
    for name, info, off in parts:
        infos += struct.pack("<Q", len(name)) + name + info + struct.pack("<Q", at)
        part = m[base + off:base + end[off]]
        part += bytes(-len(part) % align)
        data.append(part)
        at += len(part)
    with open(out, "wb") as f:
        f.write(head + infos + bytes(-(len(head) + len(infos)) % align))
        for part in data:
            f.write(part)
    return sum(map(len, data)) / 1e6


if __name__ == "__main__":
    print("%.0f MB" % shorten(sys.argv[1], sys.argv[2], int(sys.argv[3])))
