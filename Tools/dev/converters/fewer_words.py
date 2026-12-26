"""A GGUF language model that knows only the words of given texts. python fewer_words.py <in> <out> <texts.txt>

For asking a model always the same questions: the layers stay as they are, byte for byte. Of the word list
stay the 256 single bytes, the special signs, and the words these texts are made of with the steps that
join them; the rows of the word table go along. texts.txt: the texts, parted by a line with ----."""
import re, struct, sys

ROW = {0: (1, 4), 1: (1, 2), 2: (32, 18), 8: (32, 34), 12: (256, 144), 14: (256, 210), 13: (256, 176)}      # values, bytes of a block
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FORM = {4: "<I", 5: "<i", 6: "<f", 10: "<Q"}
PIECES = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\w]?[^\W\d_]+|\d| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def cut(src, out, texts):
    m = open(src, "rb").read()
    n, k = struct.unpack_from("<QQ", m, 8)
    p = 24

    def text(p):
        l = struct.unpack_from("<Q", m, p)[0]
        return m[p + 8:p + 8 + l], p + 8 + l
    head = []                                        # (key, type, element type, values as raw parts)
    for _ in range(k):
        key, p = text(p)
        t = struct.unpack_from("<I", m, p)[0]
        p += 4
        e, count = None, 1
        if t == 9:
            e, count = struct.unpack_from("<IQ", m, p)
            p += 12
        vals = []
        for _ in range(count):
            if (e if t == 9 else t) == 8:
                v, p = text(p)
            else:
                z = SIZE[e if t == 9 else t]
                v, p = m[p:p + z], p + z
            vals.append(v)
        head.append([key, t, e, vals])
    H = {q[0]: q for q in head}
    words = [w.decode("utf-8") for w in H[b"tokenizer.ggml.tokens"][3]]
    kinds = [struct.unpack("<i", v)[0] for v in H[b"tokenizer.ggml.token_type"][3]]
    number = {w: i for i, w in enumerate(words)}
    merges = [v.decode("utf-8") for v in H[b"tokenizer.ggml.merges"][3]]
    rank = {tuple(v.split(" ", 1)): i for i, v in enumerate(merges)}
    signs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    byte, extra = {b: chr(b) for b in signs}, 0
    for b in range(256):
        if b not in byte:
            byte[b] = chr(256 + extra)
            extra += 1
    special = [i for i, t in enumerate(kinds) if t in (3, 4)]
    keep, steps = set(special) | {number[c] for c in byte.values() if c in number}, set()
    for t in texts:
        for part in re.split("(" + "|".join(sorted((re.escape(words[i]) for i in special), key=len, reverse=True)) + ")", t):
            if part in number and number[part] in special:
                continue
            for piece in PIECES.findall(part):
                w = [byte[b] for b in piece.encode("utf-8")]
                while len(w) > 1:                    # the pair that was joined first in training, again and again
                    r, i = min((rank.get((w[i], w[i + 1]), 1 << 30), i) for i in range(len(w) - 1))
                    if r == 1 << 30:
                        break
                    steps.add(r)
                    w[i:i + 2] = [w[i] + w[i + 1]]
                    keep.add(number[w[i]])
                keep.update(number[c] for c in w)
    keep = sorted(keep)
    new = {old: i for i, old in enumerate(keep)}
    H[b"tokenizer.ggml.tokens"][3] = [words[i].encode("utf-8") for i in keep]
    H[b"tokenizer.ggml.token_type"][3] = [struct.pack("<i", kinds[i]) for i in keep]
    H[b"tokenizer.ggml.merges"][3] = [merges[r].encode("utf-8") for r in sorted(steps)]
    if b"tokenizer.ggml.scores" in H:
        H[b"tokenizer.ggml.scores"][3] = [H[b"tokenizer.ggml.scores"][3][i] for i in keep]
    for q in head:
        if re.match(rb"tokenizer\.ggml\..*_token_id$", q[0]):
            old = struct.unpack(FORM[q[1]], q[3][0])[0]
            q[3][0] = struct.pack(FORM[q[1]], new[old])
        elif q[0].endswith(b".vocab_size"):
            q[3][0] = struct.pack(FORM[q[1]], len(keep))
    align = struct.unpack("<I", H[b"general.alignment"][3][0])[0] if b"general.alignment" in H else 32
    parts = []
    for _ in range(n):
        name, p = text(p)
        d = struct.unpack_from("<I", m, p)[0]
        dims = list(struct.unpack_from("<%dQ" % d, m, p + 4))
        ty, off = struct.unpack_from("<IQ", m, p + 4 + 8 * d)
        p += 4 + 8 * d + 12
        parts.append([name, dims, ty, off])
    base = (p + align - 1) // align * align
    s = lambda b: struct.pack("<Q", len(b)) + b
    blob = bytearray(m[:24])
    for key, t, e, vals in head:
        blob += s(key) + struct.pack("<I", t)
        if t == 9:
            blob += struct.pack("<IQ", e, len(vals))
        blob += b"".join(s(v) for v in vals) if (e if t == 9 else t) == 8 else b"".join(vals)
    at, infos, data = 0, b"", []
    for name, dims, ty, off in parts:
        block, z = ROW[ty]
        row = dims[0] // block * z
        size = row
        for x in dims[1:]:
            size *= x
        raw = m[base + off:base + off + size]
        if len(dims) == 2 and dims[1] == len(words):
            raw, dims = b"".join(raw[i * row:(i + 1) * row] for i in keep), [dims[0], len(keep)]
        infos += s(name) + struct.pack("<I%dQIQ" % len(dims), len(dims), *dims, ty, at)
        raw += bytes(-len(raw) % align)
        data.append(raw)
        at += len(raw)
    with open(out, "wb") as f:
        f.write(blob + infos + bytes(-(len(blob) + len(infos)) % align) + b"".join(data))
    return len(words), len(keep), (len(blob) + at) / 1e6


if __name__ == "__main__":
    print("words %d -> %d, %.0f MB" % cut(sys.argv[1], sys.argv[2], open(sys.argv[3], encoding="utf-8").read().split("\n----\n")))
