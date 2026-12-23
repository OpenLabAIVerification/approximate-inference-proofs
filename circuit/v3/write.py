"""The files: `instance.json` of one parameter set, and `exec.json` (version 2), whose rules place the
executor's values in W. `witness_map.bin`, the same map as a list, is written on request.
"""
import json
from fractions import Fraction

import numpy as np

from v2 import packed
from v2.compiler import D_C, F_C, ceil_log2

N_X = 1 << 96


# ------------------------------------------------------------------------------------ the instance
def instance(g, prompt, f_x, threshold):
    """instance.json without its templates, which do not depend on the parameter set. `threshold`: the
    margin threshold T, a Fraction."""
    store, a_T, eps = g.store, threshold * D_C, Fraction(1, 1 << (f_x - 23))
    if threshold <= eps:
        raise ValueError(f"T = {threshold} is not above ε = {eps} at F_x = {f_x}")
    if a_T.denominator != 1 or a_T > N_X or a_T % (1 << (F_C - f_x)):
        raise ValueError(f"T = {threshold} is no multiple of 1/D_x at F_x = {f_x}, or T·D_c is above 2^96")
    if len(prompt) != g.n_prompt or not all(0 <= x < g.cfg.vocab for x in prompt):
        raise ValueError(f"the prompt is not {g.n_prompt} token ids below {g.cfg.vocab}")
    return {
        "format": "spain-v2-instance", "version": 1,
        "grids": {"F_x": f_x, "F_theta": store.f, "F_c": F_C},
        "b_w": f_x + 25, "b_theta": store.b,
        "eps": {"num": "1", "den": str(eps.denominator)},
        "theta_split": "6/10",
        "layout": g.layout,
        "theta": {"pin": str(store.record_path)},
        "structures": g.structures,
        "public": [{"kind": "one", "name": "1", "col0": 0, "len": 1}, {"kind": "range", "name": "R_w", "col0": g.margin["c_R"], "len": 1}],
        "tokens": {"prompt": list(prompt), "reply_len": g.lay.n_dec},
        "products": g.products,
        "rounding": g.rounding,
        "kappa": max(ceil_log2(b["K"]) for b in g.products),
        "margin": {**g.margin, "T": str(int(a_T))},
    }


def lines(items, indent):
    return "[\n" + ",\n".join(" " * indent + json.dumps(x, ensure_ascii=False) for x in items) + "]"


def templates_text(templates):
    """The value of the key `templates`, one kind and one entry on a line."""
    out = []
    for t in templates:
        head = json.dumps({k: t[k] for k in ("name", "axes", "pair")}, ensure_ascii=False)[1:-1]
        out.append("  {" + head + "".join(f',\n   "{k}": {lines(t[k], 4)}' for k in ("rows", "cols", "entries")) + "}")
    return '{"remainder": "none",\n "list": [\n' + ",\n".join(out) + "]}"


def instance_text(inst, templates):
    """The compiler's text of the other keys, then the templates."""
    return json.dumps(inst, indent=1).removesuffix("\n}") + f',\n "templates": {templates_text(templates)}\n}}\n'


# ----------------------------------------------------------------------------- the executor's inputs
def executor(g):
    """exec.json: what the executor lists, in its order, each with its length and the rule that places it
    in W; then the values derived from the logits, which the model does not list."""
    listed, start, n = [], {}, 0
    for t in g.values:
        size, place = t.place()
        listed.append({"name": t.name, "kind": "primary", "len": size, "place": place})
        start[t.name] = n
        n += size
    *outputs, u, margin = listed
    T, H, V, logits = g.lay.T, g.cfg.heads, g.cfg.vocab, start["1442"]
    derived = [
        {"kind": "selected-logit", "exec_start": start["<u>"], "count": u["len"], "logits_exec_start": logits, "vocab": V, "place": u["place"]},
        {"kind": "margin", "exec_start": start["<margin>"], "count": margin["len"], "n_dec": g.lay.n_dec, "vocab": V, "logits_exec_start": logits,
         "u_exec_start": start["<u>"], "place": margin["place"]}]
    return {"format": "spain-v2-exec", "version": 2, "model": f"gpt2-{g.n_prompt}x{g.lay.n_dec}", "n_exec": n, "n_exec_executor": start["<u>"],
            "n_w_used": g.lay.w.end, "outputs": outputs, "inputs": [{"name": "input.1", "size": T, "kind": "tokens"}], "derived": derived,
            "onehot_first": [{"kind": "onehot-first", "node": s, "exec_start": start[f"{s}.is_max"], "rows": H * T, "len": T} for s in g.onehot],
            "tokens": True, "input_file": None}


def positions(size, p):
    """Where the rule `p` puts the `size` values of a tensor (−1: computed and not committed)."""
    e, rule = np.arange(size, dtype=np.int64), p["rule"]
    if rule == "seq":
        return p["base"] + e
    if rule == "tm":
        r, c = np.divmod(e, p["cols"])
        return p["base"] + (c << p["a"]) + r
    if rule == "dm":
        r, c = np.divmod(e, p["cols"])
        return p["base"] + (r << p["a"]) + c
    if rule == "window":
        h, r = np.divmod(e, p["rows"] * p["cols"])
        i, j = np.divmod(r, p["cols"])
        return p["base"] + ((h * p["cols"] + j) << p["a"]) + i
    assert rule == "ptril", rule
    h, r = np.divmod(e, p["n"] ** 2)
    delta = packed.rel_positions(p["n"], p["n"], 0, p["inner"])[0].reshape(-1)[r]
    return np.where(delta < 0, -1, p["base"] + p["stride"] * h + delta)


def write_map(path, execj):
    """witness_map.bin, 8 bytes per value: the reference executor reads it."""
    with open(path, "wb") as f:
        f.write(b"SV2X" + (1).to_bytes(4, "little") + execj["n_exec"].to_bytes(8, "little") + execj["n_w_used"].to_bytes(8, "little"))
        for o in execj["outputs"]:
            positions(o["len"], o["place"]).astype("<i8").tofile(f)
        for d in execj["derived"]:
            positions(d["count"], d["place"]).astype("<i8").tofile(f)
