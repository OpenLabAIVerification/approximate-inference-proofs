"""`python3 -m script.serialize <model> --protocol-v2 --out DIR [options]`: the v2 export.

Writes DIR/exec/ (the executor's inputs), DIR/mats-<form>/ (the six matrices), and one instance
directory DIR/F<F_x>[-a6]/ per parameter set and form (docs/FORMAT.md), each with `exec` linked. The
prover's files (witness.bin, statement.bin) are written by `ni-v2-witness` from DIR/exec/.

Options:
  --theta-store DIR   the weight store (required); `none` for the dummy oracle of an instance with
                      no weights (docs/PROTOCOL.md §3.9: the micro-benchmarks)
  --input-npy F       the model's input (the token ids of a GPT-2 export)
  --input-json F      a v1 export's prompt.json (a micro-benchmark's input values)
  --f-x 47,63         the parameter sets (b_w = F_x + 25, ε = 2^−(F_x − 23)); the run uses 47
  --forms tril[,a6]   A·V's masked entries: the support tril(0) (default), exact rows forcing them
                      (docs/PROTOCOL.md §3.3), or both
  --stage DIR         where the staged rows go (default DIR/stage)
  --margin-t T        add the margin block (docs/PROTOCOL.md §3.7) with the threshold T,
                      written 2^-13 or as a fraction 1/8192: the same T at every parameter set (T is
                      chosen first, from the decision margins; ε ≤ T/(4·(g + 1)) follows). T
                      must be a multiple of 1/D_x. Without the option the instance has no margin
                      block.
                      Or one T per parameter set:
                      F_x, written 47:2^-12,63:2^-13 (every F_x of --f-x once). Each instance
                      directory F<F_x>[-a6] gets its own; compile.json records T, T_float and
                      T_over_eps per F_x.
  --packed-tril       the masked attention
                      entries leave the instance. The scores of Q·Kᵀ get a supported rounding block
                      (support tril(0); rows and Ŷ placed by the rule dyadic-tril), and P becomes a
                      packed factor of A·V; the product block Q·Kᵀ stays whole. Per head and layer
                      that is T(T−1)/2 approximate rows and T(T−1) committed values fewer. Only with
                      --forms tril (the a6 form forces masked positions that no longer exist;
                      docs/PROTOCOL.md §3.4.2, §3.6.2).
  --lean              the compiler in bounded memory, for long sequences. A node's rows go to
                      the stage every 2^18 rows instead of when the node is done; a node's output is
                      dropped after its last reader is constrained; the export writes one matrix at a
                      time from the stage files in chunks, checks the W layout segment by segment and
                      writes the witness map in chunks. Every file (the matrices, instance.json,
                      exec/, diag/, compile.json but its timings) is byte for byte the one written
                      with --no-lean. The default.
  --no-lean           the compiler that holds every row and node output until the export,
                      the six matrices built at once).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from eval import load_onnx_model

from .compiler import get_r1cs_v2
from .export import StageV2, export
from .store import Store


def main(argv):
    ap = argparse.ArgumentParser(description="protocol v2 export")
    ap.add_argument("model")
    ap.add_argument("--protocol-v2", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--theta-store", required=True, help="the weight store directory, or none")
    ap.add_argument("--input-npy")
    ap.add_argument("--input-json")
    ap.add_argument("--f-x", default="47,63")
    ap.add_argument("--forms", default="tril")
    ap.add_argument("--stage")
    ap.add_argument("--onnx", help="the ONNX file (default onnx/<model>.onnx)")
    ap.add_argument("--margin-t")
    ap.add_argument("--packed-tril", action="store_true")
    ap.add_argument("--lean", action=argparse.BooleanOptionalAction, default=True)  # on by default
    a = ap.parse_args(argv)
    t0 = time.time()
    timings = {}
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    store = None if a.theta_store == "none" else Store(a.theta_store)
    model = load_onnx_model(a.onnx or f"onnx/{a.model}.onnx")
    inp = None
    if a.input_npy:
        inp = np.load(Path(a.input_npy).expanduser()).ravel()
    elif a.input_json:
        p = json.loads(Path(a.input_json).expanduser().read_text())
        inp = np.concatenate([np.asarray(i["values"], dtype=np.float64).ravel() for i in p["inputs"]])
    forms = [f for f in a.forms.split(",") if f]
    cfg = {"store": store, "out": str(out), "f_x": [int(x) for x in a.f_x.split(",")], "forms": forms}
    if a.packed_tril:
        # The key is set only with the flag: without it nothing the compiler does changes.
        if forms != ["tril"]:
            raise SystemExit("--packed-tril: only with --forms tril (the a6 form's exact rows force the masked positions of P, which a packed P does not have)")
        cfg["packed_tril"] = True
    if a.lean:
        # The key is set unless --no-lean is given, and no file records it.
        cfg["lean"] = True
    if a.margin_t is not None:
        from fractions import Fraction

        def parse_t(t):
            t = t.strip()
            return Fraction(2) ** int(t[2:]) if t.startswith("2^") else Fraction(t)
        if ":" in a.margin_t:
            # One T per parameter set, keyed by F_x.
            by = {}
            for x in a.margin_t.split(","):
                if x.strip():
                    k, v = x.split(":", 1)
                    if int(k) in by:
                        raise SystemExit(f"--margin-t: F_x = {k} twice")
                    by[int(k)] = parse_t(v)
            if sorted(by) != sorted(cfg["f_x"]):
                raise SystemExit(f"--margin-t: one T for each F_x of --f-x {cfg['f_x']}, got {sorted(by)}")
            if any(T <= 0 for T in by.values()):
                raise SystemExit("--margin-t: a positive threshold")
            cfg["margin"] = {"T_by_fx": by}
        else:
            T = parse_t(a.margin_t)
            if T <= 0:
                raise SystemExit("--margin-t: a positive threshold")
            cfg["margin"] = {"T": T}
    stage = StageV2(Path(a.stage).expanduser() if a.stage else out / "stage")
    r1cs = get_r1cs_v2(model, a.model, cfg, stage)
    timings["graph"] = time.time() - t0
    if r1cs.tokens:
        if inp is None:
            raise SystemExit("a token model needs --input-npy (the prompt's token ids)")
        assert inp.size == r1cs.tokens["T"]
        cfg["prompt"] = [int(x) for x in inp]
        values = None
    else:
        values = inp
    t1 = time.time()
    r1cs.constrain()
    timings["constrain"] = time.time() - t1
    s = export(r1cs, cfg, values, timings)
    timings["total"] = time.time() - t0
    if cfg.get("margin") and "margin" not in s:
        raise SystemExit("--margin-t: the model has no selected logit (no token ids), so no margin block")
    print(json.dumps({k: s[k] for k in ("m", "m_explicit_approx", "m_rounding", "m_ex_with_a6", "a6_rows", "n_exec", "n_w_used", "P", "kappa", "forms", "margin") if k in s}))
    print(f"elapsed: {time.time() - t0:.1f} s")
