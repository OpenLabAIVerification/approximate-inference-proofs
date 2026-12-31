"""Everything a GPT-2 proof needs, from the model's sizes: the instance with its constraints as
templates, and the executor's inputs. No matrix file and no witness map are written.

  python3 -m script.generate --out DIR --theta-store STORE --prompt 796,5199 --reply-len 2 --onnx GPT2.onnx

DIR/F<F_x>/instance.json   one per parameter set, with a link `exec` to
DIR/exec/                  primary_model.onnx and exec.json, for `ni-v2-witness`

The model depends on the two lengths and the store only: for another prompt of the same shape,
`--graph-from DIR/exec` links the one there instead of making it again (about 10 GB of memory).
The verifier needs no model: `--no-model` writes DIR/F<F_x>/instance.json alone, and of the store it
reads `cm.json` only.
"""
import argparse
import os
import time
import json
from fractions import Fraction
from pathlib import Path

import onnx

from v2.store import Store
from v3 import graph, write
from v3.gpt2 import GPT2, walk


def thresholds(text):
    """47:2^-12,63:1/8192 as {F_x: T}."""
    out = {}
    for item in text.split(","):
        f_x, t = item.split(":")
        if int(f_x) in out:
            raise ValueError(f"F_x = {f_x} twice")
        out[int(f_x)] = Fraction(2) ** int(t[2:]) if t.startswith("2^") else Fraction(t)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="a new directory")
    ap.add_argument("--theta-store", required=True, help="the weight store")
    ap.add_argument("--prompt", required=True, help="token ids, comma-separated")
    ap.add_argument("--reply-len", required=True, type=int, help="prompt and reply together: a power of two, at most 1024")
    ap.add_argument("--margin-t", default="47:2^-12,63:2^-13", type=thresholds, help="the parameter sets F_x, each with its margin threshold T (default %(default)s)")
    model = ap.add_mutually_exclusive_group(required=True)
    model.add_argument("--onnx", type=Path, help="GPT-2's float32 graph, exported at any length")
    model.add_argument("--graph-from", type=Path, help="an exec/ directory with a finished model of this shape and store")
    model.add_argument("--no-model", action="store_true", help="the instance alone, for the verifier: no exec/, and no weights are read")
    ap.add_argument("--map-file", action="store_true", help="also exec/witness_map.bin, for the reference executor: 8 bytes per value (22 GB at 1024 tokens)")
    a = ap.parse_args()
    if a.no_model and a.map_file:
        ap.error("--map-file writes to exec/, which --no-model leaves out")

    t0 = time.time()
    prompt = [int(x) for x in a.prompt.split(",")]
    g = walk(GPT2(), Store(a.theta_store), len(prompt), a.reply_len)
    texts = {f_x: write.instance_text(write.instance(g, prompt, f_x, T), g.templates) for f_x, T in a.margin_t.items()}
    execj = write.executor(g)
    t1 = time.time()

    ex = a.out / "exec"
    a.out.mkdir(parents=True)
    if not a.no_model:
        ex.mkdir()
    for f_x, text in texts.items():
        d = a.out / f"F{f_x}"
        d.mkdir()
        (d / "instance.json").write_text(text)
        if not a.no_model:
            os.symlink("../exec", d / "exec")
    if not a.no_model:
        (ex / "exec.json").write_text(json.dumps(execj, indent=1) + "\n")
    if a.map_file:
        write.write_map(ex / "witness_map.bin", execj)
    t2 = time.time()

    if a.onnx:
        made = graph.make(a.onnx, g.store, g.n_prompt, g.lay.n_dec)
        graph.check(made, g)
        onnx.save_model(made, str(ex / "primary_model.onnx"))
    elif a.graph_from:
        done = (a.graph_from / "primary_model.onnx").resolve()
        graph.check(onnx.load(str(done)), g)
        os.link(done, ex / "primary_model.onnx")
    print(json.dumps({"written": str(a.out), "templates": len(g.templates), "values": len(g.values), "n_w_used": g.lay.w.end, **g.structures,
                      "seconds": {"describe": round(t1 - t0, 1), "write": round(t2 - t1, 1), "model": round(time.time() - t2, 1)}}))


if __name__ == "__main__":
    main()
