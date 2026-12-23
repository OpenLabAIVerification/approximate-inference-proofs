"""Sizes of one generated instance, for the website's figures (src/data/circuit.json).

    python3 website/scripts/instance_stats.py <instance.json>

Standard library only. The rows are counted from the instance's templates and blocks and must add up
to the row counts the instance states. The proof's size is computed from the encodings in
nizk/ni/src/v2/proof.rs and nizk/bitz/src/pcs/codec.rs with the expected number of distinct opened
rows and Merkle siblings; every column sum is counted at 16 bytes, which overstates it a little.
"""

import json
import math
import sys
from collections import Counter

QUERIES = 148
GADGETS = {"Erf": "gelu", "Div": "gelu", "Mul": "gelu", "Softmax": "softmax"}


def ceil_log2(x):
    return (x - 1).bit_length()


def row_counts(inst):
    """Rows per gadget, and the scalar multiplications inside the matrix products."""
    rows = Counter()
    for t in inst["templates"]["list"]:
        gadget = GADGETS.get(t["name"].split("/")[-1], "layernorm")
        pair = t["pair"]
        for kind in t["rows"]:
            at, count = kind["at"], 1
            if at["mode"] == "packed":
                count = sum(min(pair["C"], i + pair["d"] + 1) for i in range(pair["R"]))
            for coord in {x[0] for x in at["strided"] + at.get("digits", [])}:
                extents = t["axes"] + ([pair["R"], pair["C"]] if pair else [])
                count *= extents[coord]
            rows[gadget] += count
    products = inst["products"]
    for r in inst["rounding"]:
        p = products[r["p"]]
        whole = isinstance(r["rows"], list)
        rows["matrix_products"] += p["M"] * p["N"] if whole else p["M"] * (p["M"] + 1) // 2
    rows["margin"] = inst["margin"]["n_dec"] * inst["margin"]["V"]
    assert sum(rows.values()) == sum(inst["structures"].values()), "the rows do not add up"
    return dict(rows), sum(p["M"] * p["K"] * p["N"] for p in products)


def merkle(log_n):
    """Expected distinct opened rows, and expected sibling digests, for QUERIES random queries."""

    def distinct(h):
        m = 2.0 ** (log_n - h)
        return m * (1 - (1 - 1 / m) ** QUERIES)

    return distinct(0), sum(2 * distinct(h + 1) - distinct(h) for h in range(log_n))


def compact_shape(n):
    """nizk/bitz/src/ligerito.rs, compact_shape."""
    best = []
    for k in range(n + 1):
        cand = (math.inf, [])
        for c in range(1, min(k, 7) + 1):
            kk = k - c
            if kk + 2 > 28 and n + 2 <= 35:
                continue
            opened, siblings = merkle(kk + 2)
            level = c * 48 + opened * 16 * 2**c + 32 * siblings
            if level + 16 * 2**kk < cand[0]:
                cand = (level + 16 * 2**kk, [(c, kk)])
            if kk >= 1 and level + 32 + 16 * QUERIES + best[kk][0] < cand[0]:
                cand = (level + 32 + 16 * QUERIES + best[kk][0], [(c, kk)] + best[kk][1])
        best.append(cand)
    return best[n][1]


def opening(b, n_used):
    """docs/PROTOCOL.md 5.1.2: the shape of an opening."""
    l0 = ceil_log2(n_used * b)
    r1 = (6 * l0 + 9) // 10 - 1
    slots = -(-n_used // 2**r1)
    r2 = max(7, ceil_log2(slots * b))
    n = r1 + r2 - 7
    return {"b": b, "r1": r1, "r2": r2, "slots": slots, "n": n, "grind": max(0, r1 - 18), "levels": compact_shape(n)}


def opening_bytes(o):
    b, r1, r2, n, levels = o["b"], o["r1"], o["r2"], o["n"], o["levels"]
    used = o["slots"] * b
    out = Counter()
    out["column_sums"] = 8 + 37 + 1 + (8 if o["grind"] else 0) + 5 + 4 + used * 21 + (2**r2 - used) * 5
    out["sumchecks"] = 4 + sum(8 + (i + r2) * 68 + 32 for i in range(r1))
    out["sumchecks"] += 8 + (n + 7) * 52 + 16 + 4 + 128 * 16 + n * 52 + 16
    out["folding"] = 4 + sum(8 + c * 52 for c, _ in levels) + (len(levels) - 1) * (32 + 4 + 16 * QUERIES)
    out["folding"] += 8 + 4 + 16 * 2 ** levels[-1][1]
    for c, k in levels:
        opened, siblings = merkle(k + 2)
        out["opened_rows"] += 4 + opened * (4 + 16 * 2**c)
        out["merkle_paths"] += 4 + 32 * siblings
    return out


def error_budget(o, tag):
    """nizk/bitz/src/params.rs, error_budget: log2 of each round's error, after grinding."""
    first = math.log2(5 * math.log(2) / 3 * (257 + o["n"] + 7)) + o["r1"] - 127 - o["grind"]
    last = len(o["levels"]) - 1
    return [
        [f"{tag}: first round, small prime", first],
        [f"{tag}: GKR sum-check", math.log2(3) - 128],
        [f"{tag}: ring switch", math.log2(7) - 128],
        [f"{tag}: Ligerito sum-check, level 0", o["levels"][0][1] + 2 - 128],
        [f"{tag}: Ligerito queries, levels 0 to {last}", QUERIES * math.log2(5 / 8)],
    ]


def main():
    with open(sys.argv[1]) as f:
        inst = json.load(f)
    lay, kappa = inst["layout"], inst["kappa"]
    s = ceil_log2(max(inst["structures"].values()))
    rows, mults = row_counts(inst)
    theta = opening(inst["b_theta"], lay["theta"]["n_used"])
    w = opening(inst["b_w"], lay["w"]["n_used"])
    factors = sum(p[side]["kind"] != "public" for p in inst["products"] for side in ("left", "right"))
    linear = lay["k"] + kappa + lay["theta"]["k"] + lay["w"]["k"]
    parts = opening_bytes(theta) + opening_bytes(w)
    parts["constraints"] = 8 + 36 + 36 + 5 + 56 + 6 * 4 + s * 84 + 96 + 144 + linear * 52 + 16 * factors + 32 + 16
    f_g = max(inst["grids"]["F_x"], inst["grids"]["F_theta"])
    t = (544 + 4 * (f_g + inst["b_w"] - 1 - inst["grids"]["F_x"])) // 127
    budget = [
        ["Constraints: drawing the prime q", math.log2(t) + math.log2(146.72) - 127],
        ["Constraints: zero-check", math.log2(s + 1) - 127],
        ["Constraints: first sum-check", 2 - 127],
        ["Constraints: second sum-check", 1 - 127],
        ["Products: sum-check and claim reductions", 1 - 127],
    ]
    out = {
        "tokens": [len(inst["tokens"]["prompt"]), inst["tokens"]["reply_len"]],
        "rows": rows,
        "structures": inst["structures"],
        "multiplications": mults,
        "committed_values": lay["w"]["n_used"],
        "sizes": {"s": s, "k": lay["k"], "kappa": kappa, "k_theta": lay["theta"]["k"], "k_w": lay["w"]["k"]},
        "openings": {"theta": theta, "w": w},
        "proof_bytes_computed": {k: round(v) for k, v in parts.items()},
        "error_budget_log2": [
            [n, round(v, 2)] for n, v in budget + error_budget(theta, "Weights") + error_budget(w, "Witness")
        ],
    }
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
