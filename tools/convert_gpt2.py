#!/usr/bin/env python3
"""convert_gpt2.py: the ONNX file the v2 compiler reads, made from OpenAI's GPT-2 release alone
by a pinned script with pinned tools.

  convert_gpt2.py release [--release DIR]
        check the release's seven files against their pinned sha256 digests and sizes (below);
        print them
  convert_gpt2.py make N --out FILE [--release DIR]
        write the `n + n` graph gpt2-v6-<N>x<N>.onnx (T = 2N fed tokens, the LM head at positions
        N−1 … 2N−2), built here node by node, every parameter read from model.safetensors
  convert_gpt2.py check N --against FILE [--release DIR]
        build the same graph in memory and compare it with FILE: md5 first; if the bytes differ,
        every initializer by value (dtype, shape, bits), every node (name, op, inputs, outputs,
        attributes), the inputs and outputs, and the model header

Where the graph comes from. The graph is the one of the Spain artifact's `gpt2-seq-32.onnx`
(Zenodo; torch.onnx.export by the artifact's authors, `producer pytorch 2.5.1`, opset 18; their
export script is not in their repository), resized to T fed tokens: four sequence-length
initializers and the LM head's row list change, and `wpe` comes from the release. This script
writes that graph without reading the artifact: the 389 nodes and 158 initializers of that file,
in its order and with its names, the graph's constants as literals, and every parameter from the
release:

  - `transformer.<name>` for every vector and for `wte` (the lookup's table), as stored;
  - `onnx::MatMul_<1444 + 23·l + {0, 20, 21, 22}>`: layer l's c_attn, attn.c_proj, mlp.c_fc,
    mlp.c_proj weights as stored (HF's Conv1D keeps (in, out), the MatMul's right factor);
  - `onnx::MatMul_1720`: `wte` transposed (the LM head);
  - `onnx::Add_1443`: `wpe` rows 0 … T−1.

The graph's function is the artifact's: GELU by erf, LayerNorm ε = float32(1e−5), the score scale
float32(1/√8) on q and on k, the causal mask added as −10 above the diagonal (the compiler detects
the mask and leaves the masked entries out exactly). The header (ir_version 8, producer "pytorch"
"2.5.1", graph "main_graph") is copied as literal text so that the bytes equal the artifact-derived
file: it carries no value the compiler reads. No float arithmetic touches a parameter: each is the
release's float32 bits.

Pinned tools: tools/convert_gpt2.lock (Python 3.11, numpy 2.3.3, onnx 1.18.0, protobuf 7.36.2).
The script refuses to run under other versions of onnx or protobuf (the serialization is theirs).
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

LOCK = Path(__file__).resolve().with_name("convert_gpt2.lock")
REPO, REV = "openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"
DEFAULT_RELEASE = Path.home() / ".cache/huggingface/hub/models--openai-community--gpt2/snapshots" / REV
# The seven files of openai-community/gpt2 at revision REV: sha256 digest and size in bytes.
RELEASE_FILES = {
    "config.json": ("0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4", 665),
    "generation_config.json": ("ed0b32ac72c0f5f44a719abb2d7786ea5146c871f83717b7f2018065954de02b", 124),
    "merges.txt": ("1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5", 456318),
    "model.safetensors": ("248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707", 548105171),
    "tokenizer.json": ("8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6", 1355256),
    "tokenizer_config.json": ("5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f", 26),
    "vocab.json": ("196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783", 1042301),
}
V, D, L, H = 50257, 768, 12, 12
EPS_LN = float(np.float32(1e-5))
HEADER = {"ir_version": 8, "producer_name": "pytorch", "producer_version": "2.5.1", "graph": "main_graph", "opset": 18}


def pinned_tools():
    import google.protobuf
    import onnx
    want = dict(l.split("==") for l in LOCK.read_text().split() if "==" in l and not l.startswith("#"))
    have = {"numpy": np.__version__, "onnx": onnx.__version__, "protobuf": google.protobuf.__version__}
    bad = {k: (have[k], want.get(k)) for k in have if want.get(k) != have[k]}
    py = "%d.%d" % sys.version_info[:2]
    if bad or not LOCK.read_text().count(f"python=={py}"):
        raise SystemExit(f"convert_gpt2.py: tools differ from {LOCK.name}: {bad}, python {py}")
    return {**have, "python": sys.version.split()[0]}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def check_release(rel):
    out = {}
    for name, (digest, size) in RELEASE_FILES.items():
        p = Path(rel) / name
        got, n = sha256(p), p.stat().st_size
        if got != digest or n != size:
            raise SystemExit(f"{p}: sha256 {got} / {n} B, expected {digest} / {size} B")
        out[name] = {"sha256": got, "bytes": n}
    return out


def read_safetensors(path):
    """Every tensor of the release as float32 (its own dtype), by name; `h.N.attn.bias` (the
    causal-mask buffers, not parameters) is skipped."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        data = f.read()
    w = {}
    for k, e in head.items():
        if k == "__metadata__" or k.endswith(".attn.bias"):
            continue
        assert e["dtype"] == "F32", (k, e["dtype"])
        a, b = e["data_offsets"]
        w[k] = np.frombuffer(data[a:b], dtype="<f4").reshape(e["shape"])
    return w


def build(n, rel):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    T = 2 * n
    W = read_safetensors(Path(rel) / "model.safetensors")
    assert W["wte.weight"].shape == (V, D) and W["wpe.weight"].shape == (1024, D) and T <= 1024
    nodes, inits = [], []

    def node(op, name, ins, outs=None, **attrs):
        outs = outs or [f"{name}_output_0"]
        nodes.append(helper.make_node(op, ins, outs, name=name, **attrs))
        return outs[0]

    def init(name, a):
        inits.append(numpy_helper.from_array(np.require(a, requirements="C"), name))  # keeps 0-d arrays 0-d

    c_split, c_heads, c_merge = "/h.0/attn/Constant_output_0", "/h.0/attn/Constant_1_output_0", "/h.0/attn/Constant_13_output_0"
    g_sqrt2, g_one, g_half = "/h.0/mlp/gelu/Constant_output_0", "/h.0/mlp/gelu/Constant_1_output_0", "/h.0/mlp/gelu/Constant_2_output_0"
    mask, scale, rows, wpe = "/h.0/attn/Where_output_0", "/h.0/attn/Sqrt_1_output_0", "onnx::Gather_1439", "onnx::Add_1443"
    mm = lambda l, k: f"onnx::MatMul_{1444 + 23 * l + k}"  # k: 0 c_attn, 20 attn.c_proj, 21 c_fc, 22 mlp.c_proj

    # Nodes: the artifact's order.
    x = node("Gather", "/wte/Gather", ["transformer.wte.weight", "input.1"])
    x = node("Add", "/Add", [x, wpe])
    for l in range(L):
        p, t = f"/h.{l}", f"transformer.h.{l}"
        ln1 = node("LayerNormalization", f"{p}/ln_1/LayerNormalization", [x, f"{t}.ln_1.weight", f"{t}.ln_1.bias"], axis=-1, epsilon=EPS_LN)
        qkv = node("MatMul", f"{p}/attn/c_attn/MatMul", [ln1, mm(l, 0)])
        qkv = node("Add", f"{p}/attn/c_attn/Add", [f"{t}.attn.c_attn.bias", qkv])
        q, k, v = (f"{p}/attn/Split_output_{i}" for i in range(3))
        node("Split", f"{p}/attn/Split", [qkv, c_split], [q, k, v], axis=2)
        k = node("Reshape", f"{p}/attn/Reshape", [k, c_heads], allowzero=0)
        q = node("Reshape", f"{p}/attn/Reshape_1", [q, c_heads], allowzero=0)
        q = node("Transpose", f"{p}/attn/Transpose_1", [q], perm=[0, 2, 1, 3])
        v = node("Reshape", f"{p}/attn/Reshape_2", [v, c_heads], allowzero=0)
        v = node("Transpose", f"{p}/attn/Transpose_2", [v], perm=[0, 2, 1, 3])
        k = node("Transpose", f"{p}/attn/Transpose_3", [k], perm=[0, 2, 3, 1])
        q = node("Mul", f"{p}/attn/Mul", [q, scale])
        k = node("Mul", f"{p}/attn/Mul_1", [k, scale])
        s = node("MatMul", f"{p}/attn/MatMul", [q, k])
        s = node("Add", f"{p}/attn/Add", [s, mask])
        s = node("Softmax", f"{p}/attn/Softmax", [s], axis=-1)
        a = node("MatMul", f"{p}/attn/MatMul_1", [s, v])
        a = node("Transpose", f"{p}/attn/Transpose_4", [a], perm=[0, 2, 1, 3])
        a = node("Reshape", f"{p}/attn/Reshape_3", [a, c_merge], allowzero=0)
        a = node("MatMul", f"{p}/attn/c_proj/MatMul", [a, mm(l, 20)])
        a = node("Add", f"{p}/attn/c_proj/Add", [f"{t}.attn.c_proj.bias", a])
        x = node("Add", f"{p}/Add", [x, a])
        ln2 = node("LayerNormalization", f"{p}/ln_2/LayerNormalization", [x, f"{t}.ln_2.weight", f"{t}.ln_2.bias"], axis=-1, epsilon=EPS_LN)
        h = node("MatMul", f"{p}/mlp/c_fc/MatMul", [ln2, mm(l, 21)])
        h = node("Add", f"{p}/mlp/c_fc/Add", [f"{t}.mlp.c_fc.bias", h])
        e = node("Div", f"{p}/mlp/gelu/Div", [h, g_sqrt2])
        e = node("Erf", f"{p}/mlp/gelu/Erf", [e])
        e = node("Add", f"{p}/mlp/gelu/Add", [e, g_one])
        e = node("Mul", f"{p}/mlp/gelu/Mul", [h, e])
        e = node("Mul", f"{p}/mlp/gelu/Mul_1", [e, g_half])
        m = node("MatMul", f"{p}/mlp/c_proj/MatMul", [e, mm(l, 22)])
        m = node("Add", f"{p}/mlp/c_proj/Add", [f"{t}.mlp.c_proj.bias", m])
        x = node("Add", f"{p}/Add_1", [x, m])
    x = node("LayerNormalization", "/ln_f/LayerNormalization", [x, "transformer.ln_f.weight", "transformer.ln_f.bias"], axis=-1, epsilon=EPS_LN)
    x = node("Gather", "/Gather", [x, rows], axis=1)
    node("MatMul", "/lm_head/MatMul", [x, "onnx::MatMul_1720"], ["1442"])

    # Initializers: the artifact's order. Parameters are the release's float32 arrays, untouched.
    init("transformer.wte.weight", W["wte.weight"])
    for l in range(L):
        for s in ("ln_1.weight", "ln_1.bias", "attn.c_attn.bias", "attn.c_proj.bias", "ln_2.weight", "ln_2.bias", "mlp.c_fc.bias", "mlp.c_proj.bias"):
            init(f"transformer.h.{l}.{s}", W[f"h.{l}.{s}"])
    init("transformer.ln_f.weight", W["ln_f.weight"])
    init("transformer.ln_f.bias", W["ln_f.bias"])
    init(wpe, W["wpe.weight"][:T])
    for l in range(L):
        for k, s in ((0, "attn.c_attn.weight"), (20, "attn.c_proj.weight"), (21, "mlp.c_fc.weight"), (22, "mlp.c_proj.weight")):
            init(mm(l, k), W[f"h.{l}.{s}"])
    init("onnx::MatMul_1720", W["wte.weight"].T)
    init(c_split, np.array([D, D, D], dtype=np.int64))
    init(c_heads, np.array([1, T, H, D // H], dtype=np.int64))
    init(c_merge, np.array([1, T, D], dtype=np.int64))
    init(g_sqrt2, np.array(np.sqrt(2.0), dtype=np.float32))
    init(g_one, np.array(1.0, dtype=np.float32))
    init(g_half, np.array(0.5, dtype=np.float32))
    init(rows, np.arange(n - 1, 2 * n - 1, dtype=np.int64))
    init(mask, np.where(np.tril(np.ones((T, T), bool)), np.float32(0.0), np.float32(-10.0)).astype(np.float32))
    init(scale, np.array([1.0 / np.sqrt(np.sqrt(64.0))], dtype=np.float32))

    graph = helper.make_graph(nodes, HEADER["graph"], [helper.make_tensor_value_info("input.1", TensorProto.INT64, [1, T])],
                              [helper.make_tensor_value_info("1442", TensorProto.FLOAT, [1, n, V])], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", HEADER["opset"])],
                              producer_name=HEADER["producer_name"], producer_version=HEADER["producer_version"])
    model.ir_version = HEADER["ir_version"]
    return model


def compare(mine, path):
    """Every difference between the built model and the file at `path`, by value."""
    import onnx
    from onnx import numpy_helper
    ref = onnx.load(str(path))
    diff = []
    for f in ("ir_version", "producer_name", "producer_version", "domain", "model_version", "doc_string"):
        if getattr(ref, f) != getattr(mine, f):
            diff.append(f"header {f}: {getattr(ref, f)!r} vs {getattr(mine, f)!r}")
    if list(ref.opset_import) != list(mine.opset_import):
        diff.append("opset_import")
    a, b = ref.graph, mine.graph
    if a.name != b.name:
        diff.append("graph name")
    if list(a.input) != list(b.input) or list(a.output) != list(b.output):
        diff.append("graph inputs or outputs")
    if len(a.value_info) or len(b.value_info):
        diff.append(f"value_info {len(a.value_info)} vs {len(b.value_info)}")
    na, nb = list(a.node), list(b.node)
    if len(na) != len(nb):
        diff.append(f"{len(na)} vs {len(nb)} nodes")
    diff += [f"node {i} {x.name}" for i, (x, y) in enumerate(zip(na, nb)) if x != y]
    ia, ib = [i.name for i in a.initializer], [i.name for i in b.initializer]
    if ia != ib:
        diff.append(f"initializer names or order differ ({len(ia)} vs {len(ib)})")
    ra = {i.name: numpy_helper.to_array(i) for i in a.initializer}
    rb = {i.name: numpy_helper.to_array(i) for i in b.initializer}
    values = 0
    for k in ra:
        x, y = ra[k], rb.get(k)
        if y is None or x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
            diff.append(f"initializer {k}: values differ")
        else:
            values += x.size
    return diff, {"nodes": len(na), "initializers": len(ia), "values_compared_bitwise": values}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["release", "make", "check"])
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("--release", default=str(DEFAULT_RELEASE))
    ap.add_argument("--out")
    ap.add_argument("--against")
    a = ap.parse_args()
    tools = pinned_tools()
    rel = check_release(a.release)
    rec = {"release": {"repo": REPO, "revision": REV, "files": rel}, "tools": tools, "script_sha256": sha256(__file__)}
    if a.cmd == "release":
        print(json.dumps(rec, indent=1))
        return
    if not a.n or not 1 <= a.n <= 512:
        raise SystemExit("n + n tokens with 1 ≤ n ≤ 512")
    model = build(a.n, a.release)
    data = model.SerializeToString()
    rec.update({"n": a.n, "T": 2 * a.n, "bytes": len(data), "md5": hashlib.md5(data).hexdigest(), "sha256": hashlib.sha256(data).hexdigest()})
    if a.cmd == "make":
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        rec["written"] = str(out)
    else:
        ref = Path(a.against).read_bytes()
        rec.update({"against": a.against, "against_md5": hashlib.md5(ref).hexdigest(), "md5_equal": hashlib.md5(ref).hexdigest() == rec["md5"]})
        diff, counts = compare(model, a.against)
        rec.update({"differences_by_value": diff, **counts, "equal_by_value": not diff})
    print(json.dumps(rec, indent=1))
    if a.cmd == "check" and not (rec["md5_equal"] or rec["equal_by_value"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
