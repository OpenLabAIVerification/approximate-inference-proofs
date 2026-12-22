"""The layout of z's public block and the build's prompt (who builds the instance:
docs/PROTOCOL.md §3.8).

The verifier computes every entry of `in` itself. To do so it
needs to know what each public entry is. This module writes two files into an export:

- public_layout.json: segments that tile the public block in order, each
  {"kind", "name", "offset", "len"} with kind one of
    "one"       the constant 1 (offset 0, len 1);
    "input"     a graph input, in graph order;
    "lookup"    the output of a Gather from a constant table indexed by a graph input (GPT-2's
                wte[ids]), listed in public_lookups.json;
    "output"    an output of the original model (the prover's claim `out`);
    "unhandled" the output of any other op the compiler leaves unconstrained. The verifier cannot
                derive it, so it refuses such an instance.
- prompt.json: the user-level input the export was built for (the graph inputs, read from Z.bin):
  {"version": 1, "inputs": [{"name", "shape", "values"}]}. A verifier may use it as the user's
  input, or be given another file of the same form.

The public block is [1] + the graph inputs + the outputs labelled "public", in the primary model's
output order (R1CS.eval_primary_model). Graph outputs carry no shapes, so sizes come from the
compiler when it calls this at export time (`sizes`), and otherwise from public_lookups.json plus
the remainder of num_public_values, which works when at most one public output is not a lookup.
Several of unknown size, one of them unhandled, are folded into one "unhandled" segment: such an
instance is refused anyway.

Usage on an existing export: python public_layout.py <export_dir> [<export_dir> ...]
"""
import json
import os
import sys

import numpy as np
import onnx

Z_HEADER_BYTES = 4 + 60 + 3 * 8


def _shape(value_info):
    dims = value_info.type.tensor_type.shape.dim
    if not all(d.HasField("dim_value") for d in dims):
        raise ValueError(f"input {value_info.name}: shape is not static")
    return [int(d.dim_value) for d in dims]


def write_public_layout(export_dir, sizes=None):
    """sizes: optional {output name: number of entries} for the public outputs."""
    meta = json.load(open(os.path.join(export_dir, "meta.json")))
    pub_len = meta["num_public_values"]
    primary = onnx.load(os.path.join(export_dir, "primary_model.onnx"), load_external_data=False).graph
    original = onnx.load(os.path.join(export_dir, "original_model.onnx"), load_external_data=False).graph
    lk_path = os.path.join(export_dir, "public_lookups.json")
    lookups = json.load(open(lk_path))["lookups"] if os.path.exists(lk_path) else []
    producer = {o: n.name for n in primary.node for o in n.output}
    lookup_by_node = {lk["node"]: lk for lk in lookups}
    original_outputs = {o.name for o in original.output}

    segments = [{"kind": "one", "name": "1", "offset": 0, "len": 1}]
    off = 1  # inputs only; outputs get their offsets in the second pass
    inputs = []
    for inp in primary.input:
        shape = _shape(inp)
        n = int(np.prod(shape)) if shape else 1
        segments.append({"kind": "input", "name": inp.name, "offset": off, "len": n})
        inputs.append((inp.name, shape, off, n))
        off += n
    for out in primary.output:
        if "public" not in out.doc_string:
            continue
        lk = lookup_by_node.get(producer.get(out.name))
        if lk is not None:
            # Its offset is the compiler's; the second pass checks it against the layout.
            seg = {"kind": "lookup", "name": lk["node"], "offset": lk["out_offset"], "len": lk["count"] * lk["cols"]}
        else:
            kind = "output" if out.name in original_outputs else "unhandled"
            n = sizes.get(out.name) if sizes else None
            seg = {"kind": kind, "name": out.name, "offset": off, "len": n}
        segments.append(seg)
    unknown = [s for s in segments if s["len"] is None]
    if len(unknown) > 1 and any(s["kind"] == "unhandled" for s in unknown):
        # Without the compiler's sizes they cannot be split. The instance is out of scope anyway
        # (a verifier refuses any "unhandled" entry), so fold everything from the first unknown
        # output to the end into one "unhandled" segment.
        first = segments.index(unknown[0])
        if any(s["kind"] == "lookup" for s in segments[first:]):
            raise ValueError("unhandled public outputs before a lookup: re-export with sizes")
        names = [s["name"] for s in segments[first:]]
        segments[first:] = [{"kind": "unhandled", "name": " + ".join(names), "offset": None, "len": None}]
        unknown = [segments[first]]
    if len(unknown) > 1:
        raise ValueError("more than one public output of unknown size: re-export with sizes")
    if unknown:
        # The remainder; every offset is recomputed below.
        known = sum(s["len"] for s in segments if s["len"] is not None)
        unknown[0]["len"] = pub_len - known
        if unknown[0]["len"] <= 0:
            raise ValueError("no room for the public output of unknown size")
    off = 0
    for s in segments:
        if s["kind"] == "lookup" and s["offset"] != off:
            raise ValueError(f"{s['name']}: lookup offset {s['offset']} ≠ {off}")
        s["offset"] = off
        off += s["len"]
    if off != pub_len:
        raise ValueError(f"segments cover {off} entries, num_public_values = {pub_len}")
    with open(os.path.join(export_dir, "public_layout.json"), "w") as f:
        json.dump({"version": 1, "pub_len": pub_len, "segments": segments}, f, indent=1)

    in_len = sum(n for (_, _, _, n) in inputs)
    z = np.fromfile(os.path.join(export_dir, "Z.bin"), dtype="<f8", count=1 + in_len, offset=Z_HEADER_BYTES)
    if z.shape[0] != 1 + in_len or z[0] != 1.0:
        raise ValueError("Z.bin: does not start with the constant 1 and the inputs")
    prompt = {"version": 1, "inputs": []}
    for name, shape, o, n in inputs:
        vals = z[o:o + n]
        # Integer-valued inputs (token ids) as JSON integers; others as shortest-repr floats.
        if np.all(vals == np.round(vals)) and np.all(np.abs(vals) < 2**53):
            vals = [int(v) for v in vals]
        else:
            vals = [float(v) for v in vals]
        prompt["inputs"].append({"name": name, "shape": shape, "values": vals})
    with open(os.path.join(export_dir, "prompt.json"), "w") as f:
        json.dump(prompt, f)
    return segments


if __name__ == "__main__":
    for d in sys.argv[1:]:
        segs = write_public_layout(d)
        print(json.dumps({"export": d, "segments": [(s["kind"], s["name"], s["offset"], s["len"]) for s in segs]}))
