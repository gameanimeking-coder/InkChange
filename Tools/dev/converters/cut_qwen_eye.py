"""Cuts the eyes out of Qwen3.5-0.8B: its vision encoder alone, as an ONNX file. No language part, no PyTorch.

    python cut_qwen_eye.py <mmproj-F16.gguf> <out.onnx> [layers] [side]

The weights come from the published file (Qwen team, Apache-2.0; GGUF by Unsloth) and are not changed. The
network is written here from its description: patches of 16, learned places (48 x 48, stretched to the
picture), 12 layers of attention with turned places (2-D RoPE) and a GELU layer each. layers: only the
first ones. Output "eye": 768 numbers for each patch, in rows. With all layers also "merged", what Qwen's
language part would get (1024 numbers for 2 x 2 patches), to compare with the original."""
import struct,mmap,numpy as np
T={0:("<B",1),1:("<b",1),2:("<H",2),3:("<h",2),4:("<I",4),5:("<i",4),6:("<f",4),7:("<?",1),10:("<Q",8),11:("<q",8),12:("<d",8)}
def load(path):
    import mmap
    f=open(path,"rb"); m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ); p=8; n,k=struct.unpack_from("<QQ",m,p); p+=16
    def s():
        nonlocal p; l=struct.unpack_from("<Q",m,p)[0]; p+=8; v=m[p:p+l].decode("utf-8","replace"); p+=l; return v
    def val(t):
        nonlocal p
        if t==8: return s()
        if t==9:
            e,c=struct.unpack_from("<IQ",m,p); p+=12; return [val(e) for _ in range(c)]
        v=struct.unpack_from(T[t][0],m,p)[0]; p+=T[t][1]; return v
    meta={}
    for _ in range(k): key=s(); t=struct.unpack_from("<I",m,p)[0]; p+=4; meta[key]=val(t)
    ten={}
    for _ in range(n):
        name=s(); d=struct.unpack_from("<I",m,p)[0]; p+=4; dims=struct.unpack_from("<%dQ"%d,m,p); p+=8*d; ty,off=struct.unpack_from("<IQ",m,p); p+=12; ten[name]=(dims,ty,off)
    a=meta.get("general.alignment",32); base=(p+a-1)//a*a
    def get(name):
        dims,ty,off=ten[name]; dt={0:np.float32,1:np.float16}[ty]; return np.frombuffer(m,dt,int(np.prod(dims)),base+off).reshape(dims[::-1])
    return meta,ten,get


# ---- ONNX by hand: a file of numbered fields (protobuf), nothing more
def _v(n):
    out = b""
    n &= (1 << 64) - 1
    while n > 127:
        out += bytes([n & 127 | 128]); n >>= 7
    return out + bytes([n])


def _b(field, data):
    data = data.encode() if isinstance(data, str) else data
    return _v(field << 3 | 2) + _v(len(data)) + data


def _i(field, n):
    return _v(field << 3) + _v(n)


KIND = {np.dtype("float32"): 1, np.dtype("float16"): 10, np.dtype("int64"): 7}


class Net:
    def __init__(self):
        self.nodes, self.parts, self.n = [], [], 0

    def const(self, a, name=None):
        a = np.ascontiguousarray(a)
        self.n += 1
        name = name or "c%d" % self.n
        self.parts.append(_b(5, b"".join(_i(1, d) for d in a.shape) + _i(2, KIND[a.dtype]) + _b(8, name) + _b(9, a.tobytes())))
        return name

    def weight(self, a, name):
        """Kept in half precision in the file, counted with in full"""
        return self("Cast", self.const(a.astype(np.float16), name + "_h"), to=1)

    def __call__(self, op, *ins, out=None, **at):
        self.n += 1
        out = out or "t%d" % self.n
        a = b""
        for k, v in at.items():
            if isinstance(v, float):
                body = _b(1, k) + _v(2 << 3 | 5) + struct.pack("<f", v) + _i(20, 1)
            elif isinstance(v, int):
                body = _b(1, k) + _i(3, v) + _i(20, 2)
            else:
                body = _b(1, k) + b"".join(_i(8, x) for x in v) + _i(20, 7)
            a += _b(5, body)
        self.nodes.append(_b(1, b"".join(_b(1, x) for x in ins) + _b(2, out) + _b(4, op) + a))
        return out

    def save(self, path, ins, outs):
        def info(name, shape):
            dims = b"".join(_b(1, _i(1, d) if isinstance(d, int) else _b(2, d)) for d in shape)
            return _b(1, name) + _b(2, _b(1, _i(1, 1) + _b(2, dims)))
        g = b"".join(self.nodes) + _b(2, "qwen_eye") + b"".join(self.parts) + b"".join(_b(11, info(*x)) for x in ins) + b"".join(_b(12, info(*x)) for x in outs)
        with open(path, "wb") as f:
            f.write(_i(1, 8) + _b(2, "InkChange") + _b(7, g) + _b(8, _i(2, 17)))


def cut(src, out, layers=12, side=384, each=False):
    meta, _t, get = load(src)
    wide, heads = meta["clip.vision.embedding_length"], meta["clip.vision.attention.head_count"]
    grid, one = side // 16, wide // heads
    n = Net()
    def norm(x, name):
        return n("LayerNormalization", x, n.const(get(name + ".weight").astype(np.float32)), n.const(get(name + ".bias").astype(np.float32)), axis=-1, epsilon=1e-6)
    def line(x, name):
        return n("Add", n("MatMul", x, n.weight(get(name + ".weight").T, name)), n.const(get(name + ".bias").astype(np.float32)))
    def gelu(x):                                     # the tanh form, as it was trained
        c = lambda v: n.const(np.array(v, np.float32))
        cube = n("Mul", n("Mul", x, x), x)
        return n("Mul", n("Mul", x, c(0.5)), n("Add", c(1.0), n("Tanh", n("Mul", c(np.sqrt(2 / np.pi)), n("Add", x, n("Mul", c(0.044715), cube))))))
    # patches: the film kernel is two pictures deep; a still is the same picture twice
    kernel = get("v.patch_embd.weight").astype(np.float32) + get("v.patch_embd.weight.1").astype(np.float32)
    x = n("Conv", "picture", n.weight(kernel, "patch"), n.const(get("v.patch_embd.bias").astype(np.float32)), strides=[16, 16], kernel_shape=[16, 16])
    x = n("Transpose", n("Reshape", x, n.const(np.array([0, wide, -1], np.int64))), perm=[0, 2, 1])
    # places: 48 x 48 stretched to this grid
    old = get("v.position_embd.weight").astype(np.float64).reshape(48, 48, wide)
    at = np.linspace(0, 47, grid); lo = np.floor(at).astype(int); hi = np.minimum(lo + 1, 47); f = at - lo
    rows = old[lo] * (1 - f)[:, None, None] + old[hi] * f[:, None, None]
    place = rows[:, lo] * (1 - f)[None, :, None] + rows[:, hi] * f[None, :, None]
    x = n("Add", x, n.const(place.reshape(1, -1, wide).astype(np.float32)))
    # turned places: half of each head turns with the row, half with the column
    turn = 1.0 / 10000 ** (np.arange(0, one // 2, 2) / (one // 2))
    r, c = (v.ravel() for v in np.mgrid[:grid, :grid])
    ang = np.concatenate([r[:, None] * turn, c[:, None] * turn], 1); ang = np.concatenate([ang, ang], 1)
    cos, sin = n.const(np.cos(ang)[None, None].astype(np.float32)), n.const(np.sin(ang)[None, None].astype(np.float32))
    half = [n.const(np.array([v], np.int64)) for v in (0, one // 2, one)]
    last = n.const(np.array([-1], np.int64))
    def turned(q):
        a, b = n("Slice", q, half[0], half[1], last), n("Slice", q, half[1], half[2], last)
        return n("Add", n("Mul", q, cos), n("Mul", n("Concat", n("Neg", b), a, axis=-1), sin))
    split = n.const(np.array([0, -1, heads, one], np.int64))
    join = n.const(np.array([0, -1, wide], np.int64))
    outs = []
    for k in range(layers):
        p = "v.blk.%d." % k
        h = norm(x, p + "ln1")
        w, b = get(p + "attn_qkv.weight").T, get(p + "attn_qkv.bias").astype(np.float32)
        q, key, v = (n("Transpose", n("Reshape", n("Add", n("MatMul", h, n.weight(w[:, i * wide:(i + 1) * wide], p + "qkv%d" % i)), n.const(b[i * wide:(i + 1) * wide])), split), perm=[0, 2, 1, 3]) for i in range(3))
        a = n("Softmax", n("Mul", n("MatMul", turned(q), n("Transpose", turned(key), perm=[0, 1, 3, 2])), n.const(np.array(one ** -0.5, np.float32))), axis=-1)
        a = n("Reshape", n("Transpose", n("MatMul", a, v), perm=[0, 2, 1, 3]), join)
        x = n("Add", x, line(a, p + "attn_out"))
        x = n("Add", x, line(gelu(line(norm(x, p + "ln2"), p + "ffn_up")), p + "ffn_down"), out="layer%d" % (k + 1))
        if each:
            outs.append(("layer%d" % (k + 1), ["n", grid * grid, wide]))
    if layers == meta["clip.vision.block_count"]:
        x = norm(x, "v.post_ln")
        if each:
            m = n("Reshape", x, n.const(np.array([0, grid // 2, 2, grid // 2, 2, wide], np.int64)))
            m = n("Reshape", n("Transpose", m, perm=[0, 1, 3, 2, 4, 5]), n.const(np.array([0, grid * grid // 4, 4 * wide], np.int64)))
            n("Identity", line(gelu(line(m, "mm.0")), "mm.2"), out="merged")
            outs.append(("merged", ["n", grid * grid // 4, 1024]))
    n("Identity", x, out="eye")
    n.save(out, [("picture", ["n", 3, side, side])], outs + [("eye", ["n", grid * grid, wide])])


if __name__ == "__main__":
    import os, sys
    cut(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12, int(sys.argv[4]) if len(sys.argv) > 4 else 384, "--each" in sys.argv)
    print("%.0f MB" % (os.path.getsize(sys.argv[2]) / 1e6))
