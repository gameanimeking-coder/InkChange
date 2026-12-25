"""
convert_int8_to_float.py  -  make an int8-quantised ONNX model GPU-friendly
===========================================================================
The Vulkan (WebGPU) runtime has no int8 matrix multiply, so in a dynamically
quantised model every MatMulInteger - the actual compute - runs on the CPU
(Baberu OCR's decoder: 45 ms per character). This rewrites each

    DynamicQuantizeLinear(x) -> MatMulInteger(xq, Wq, xzp, Wzp) -> Cast -> Mul(scales)

into one plain   MatMul(x, W)   with W restored exactly from the stored int8
weights:  W = (Wq - Wzp) * Wscale  (per output column). The result is the
model's float form - the author's own "fp32 decoder" configuration, which
scores the same or slightly better than int8 in their published table.

    python convert_int8_to_float.py in.onnx out.onnx
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper


def convert(src, dst):
    m = onnx.load(src)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)

    drop, new_inits, replaced = set(), [], 0
    for n in [x for x in g.node if x.op_type == "MatMulInteger"]:
        xq, wq_name, _xzp, wzp_name = n.input
        dql = prod[xq]
        x_float = dql.input[0]
        cast = cons[n.output[0]][0]
        outmul = cons[cast.output[0]][0]
        scales_name = [i for i in outmul.input if i != cast.output[0]][0]
        smul = prod[scales_name]
        w_scale_name = [i for i in smul.input if i in inits][0]

        wq = numpy_helper.to_array(inits[wq_name]).astype(np.float32)
        wzp = numpy_helper.to_array(inits[wzp_name]).astype(np.float32)
        ws = numpy_helper.to_array(inits[w_scale_name]).astype(np.float32)
        w = (wq - wzp.reshape(1, -1)) * ws.reshape(1, -1) if wzp.ndim else (wq - wzp) * ws
        w_name = wq_name.replace("_quantized", "") + "_float"
        new_inits.append(numpy_helper.from_array(w.astype(np.float32), w_name))

        g.node.append(helper.make_node("MatMul", [x_float, w_name], [outmul.output[0]],
                                       name=n.name.replace("_quant", "") + "_float"))
        drop.update({id(n), id(cast), id(outmul), id(smul)})
        replaced += 1

    keep = [n for n in g.node if id(n) not in drop]
    used = {i for n in keep for i in n.input}
    # quantize nodes no longer feeding anything
    keep = [n for n in keep if not (n.op_type == "DynamicQuantizeLinear"
                                    and not any(o in used for o in n.output))]
    del g.node[:]
    g.node.extend(keep)
    # topological order: new MatMuls were appended at the end
    order, done, pending = [], {i.name for i in g.input} | set(inits) | {i.name for i in new_inits}, list(g.node)
    while pending:
        progress = False
        for n in list(pending):
            if all((not i) or i in done for i in n.input):
                order.append(n); done.update(n.output); pending.remove(n); progress = True
        if not progress:
            raise RuntimeError("could not order the graph")
    del g.node[:]
    g.node.extend(order)
    g.initializer.extend(new_inits)
    used = {i for n in g.node for i in n.input}
    for i in [x for x in g.initializer if x.name not in used]:
        g.initializer.remove(i)
    onnx.save(m, dst)
    print("%s: %d int8 matmuls -> float, wrote %s" % (src, replaced, dst))


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
