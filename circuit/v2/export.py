"""The v2 compiler's output: docs/FORMAT.md's instance files, and the executor's
inputs (`exec/`).

`StageV2` replaces v1's serializer while the gadgets run: every constraint goes, with the class it
carries, to the approximate or the exact structure (its row is its rank in its class), its terms
kept symbolically (public index, executor index, or Θ position). `export` then fixes the layout
(W positions, product columns, rounding rows), infers every placement from the W positions, maps
the columns, writes the six matrix files and one `instance.json` per parameter set and form.

Choices the protocol leaves open, made here:
- the column cube: public columns from 0 (c_one = 0), then the product blocks in the order of p,
  each one token-minor piece aligned to 2^⌈log M⌉; then the two oracle blocks, the smaller first,
  each at the first aligned position (the loader's `Layout::first_fit`, with the products before them);
- the approximate structure: the explicit rows in the compiler's order, then the rounding blocks
  in the order of p, each one piece [0, M, 0, N, row, ⌈log M⌉, base], aligned (zero rows between);
- W: executor values in the executor's order, a value laid out by its rule (token-minor,
  decision-major, the c_proj window, aligned sequential), aligned where its piece needs it.
"""
import array
import json
import os
import re
import shutil
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from ir import VarType

from . import packed
from .compiler import D_C, F_C, MARGIN_LABEL, PACKED_INNER, ceil_log2

KIND = {VarType.PUBLIC: 0, VarType.PRIMARY: 1, VarType.THETA: 2}
LN_KINDS = ("x_output", "reduce_mean_var_sqrt", "reduce_mean", "centered_squared", "inv_std", "normalized", "positive_root", "output")


def label_key(label):
    """A row's gadget label as `Gadget:constraint`."""
    if label == "masked P (A6)":
        return "MatMul:masked P (A6)"
    if label.startswith("erf"):
        return "Erf:" + label
    if label.startswith("softmax") or label in ("max check0", "max check1", "max check2", "scale check", "scale factor sum", "sum check"):
        return "Softmax:" + label
    m = re.match(r"^.*?_(" + "|".join(LN_KINDS) + r")_\(", label)
    if m:
        return "LayerNormalization:" + m.group(1)
    if re.search(r"_div_\(", label):
        return "Div:div"
    if re.search(r"_mul_\(", label):
        return "Mul:mul"
    if "_Final_" in label:
        return "public output copy"
    return "other:" + label[:40]


class StageV2:
    """Rows staged by class while the gadgets run (the `serializer` of an `R1CSV2`)."""

    FLUSH = 1 << 22

    def __init__(self, workdir):
        self.dir = Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        for f in self.dir.glob("stage-*.bin"):
            f.unlink()
        self.rows = [0, 0]
        self.a6 = array.array("q")  # exact ordinals of the a6 form's rows
        self.by_label = Counter()  # (label key, class) -> rows
        self.codes = {}  # label key -> code
        self.row_label = [array.array("H"), array.array("H")]  # per class, the code of each row
        self.nnz = Counter()
        self.buf = [[self._new() for _ in range(3)] for _ in range(2)]
        self.num_primary_constraints = 0  # v1's serializer field (unused by v2)

    def code(self, key):
        if key not in self.codes:
            self.codes[key] = len(self.codes)
        return self.codes[key]

    @staticmethod
    def _new():
        return (array.array("I"), array.array("b"), array.array("q"), array.array("d"))

    def serialize_node_constraints(self, node):
        for con in node.constraints:
            cls = con.cls
            r = self.rows[cls]
            self.rows[cls] += 1
            if con.rule == "masked":
                self.a6.append(r)
            key = label_key(con.label)
            self.by_label[(key, cls)] += 1
            self.row_label[cls].append(self.code(key))
            for mi, lc in enumerate((con.a, con.b, con.c)):
                rows, kinds, idxs, coefs = self.buf[cls][mi]
                for coeff, var in lc.terms:
                    if coeff == 0:
                        continue
                    rows.append(r)
                    kinds.append(KIND[var.var_type])
                    idxs.append(var.idx)
                    coefs.append(float(coeff))
                if len(rows) >= self.FLUSH:
                    self._flush(cls, mi)
        node.constraints.clear()
        node.secondary_constraints.clear()

    def _flush(self, cls, mi):
        rows, kinds, idxs, coefs = self.buf[cls][mi]
        if not rows:
            return
        for name, arr in (("row", rows), ("kind", kinds), ("idx", idxs), ("coef", coefs)):
            with open(self.dir / f"stage-{cls}{mi}-{name}.bin", "ab") as f:
                arr.tofile(f)
        self.nnz[(cls, mi)] += len(rows)
        self.buf[cls][mi] = self._new()

    def flush(self):
        for cls in range(2):
            for mi in range(3):
                self._flush(cls, mi)

    def load(self, cls, mi):
        def rd(name, dt):
            p = self.dir / f"stage-{cls}{mi}-{name}.bin"
            return np.fromfile(p, dtype=dt) if p.exists() else np.zeros(0, dtype=dt)
        return rd("row", np.uint32), rd("kind", np.int8), rd("idx", np.int64), rd("coef", np.float64)

    def load_chunks(self, cls, mi, chunk):
        """--lean: the staged entries of one structure and matrix, in file order, `chunk`
        entries at a time (the same arrays as `load`, cut)."""
        n = self.nnz[(cls, mi)]
        names = (("row", np.uint32), ("kind", np.int8), ("idx", np.int64), ("coef", np.float64))
        paths = [self.dir / f"stage-{cls}{mi}-{name}.bin" for name, _ in names]
        if n == 0:
            return
        fs = [open(p, "rb") for p in paths]
        try:
            done = 0
            while done < n:
                k = min(chunk, n - done)
                out = tuple(np.fromfile(f, dtype=dt, count=k) for f, (_, dt) in zip(fs, names))
                assert all(a.size == k for a in out), "a stage file is shorter than its count"
                yield out
                done += k
            assert all(f.read(1) == b"" for f in fs), "a stage file is longer than its count"
        finally:
            for f in fs:
                f.close()


# ------------------------------------------------------------------------------- layout
def align_up(x, a):
    return -(-x // a) * a


def layout_w(n_exec, rules, lean=False):
    """Executor index -> W position (int64), and n_w^used.

    With `lean`, the injectivity check is made segment by segment instead of on a sorted
    copy of every position. A run of values with no rule takes `[cursor, cursor + len)`; a rule
    takes positions in `[base, base + span)` with `base ≥ cursor`, and the cursor moves to
    `base + span`: the segments' ranges are disjoint and increasing. So the map is injective iff
    each rule's kept positions are in its range and distinct, which is what is checked (the range
    holds by construction for every kind of rule and is asserted too). Same map, same verdict."""
    exec2w = np.empty(n_exec, dtype=np.int64)
    cursor, e = 0, 0
    starts = sorted(rules)
    for s in starts + [n_exec]:
        if e < s:
            exec2w[e:s] = cursor + np.arange(s - e, dtype=np.int64)
            cursor += s - e
            e = s
        if s == n_exec:
            break
        size, rule = rules[s]
        x = np.arange(size, dtype=np.int64)
        kind = rule[0]
        if kind == "seq":
            _, _, al = rule
            base, rel, span = align_up(cursor, al), x, size
        elif kind == "tm":
            _, M, N, a = rule
            m, n = np.divmod(x, N)
            base, rel, span = align_up(cursor, 1 << a), (n << a) + m, N << a
        elif kind == "dm":
            _, P, V, a = rule
            p, v = np.divmod(x, V)
            base, rel, span = align_up(cursor, 1 << a), (p << a) + v, P << a
        elif kind == "window":
            _, H, M, D, a = rule
            h, r = np.divmod(x, M * D)
            i, j = np.divmod(r, D)
            base, rel, span = align_up(cursor, 1 << a), ((h * D + j) << a) + i, (H * D) << a
        elif kind == "htm":
            # Token-minor per head: (h, i, k) of an H × M × K tensor at (h·K + k)·2^a + i.
            _, H, M, K, a = rule
            h, r = np.divmod(x, M * K)
            i, k = np.divmod(r, K)
            base, rel, span = align_up(cursor, 1 << a), ((h * K + k) << a) + i, (H * K) << a
        elif kind == "ptril":
            # Packed (docs/PROTOCOL.md §3.4.2): per head, the kept entries of tril(0) of an M × K matrix where the
            # rule dyadic-tril(M, K, 0, inner, 0, B_h) puts them; the masked entries get no W
            # position (−1). B_h is a multiple of 2^a_max, and the heads go back to back (with no
            # gap when M = K is a power of two: |S| = (M + 1)·M/2 is then a multiple of M/2).
            _, H, M, K, inner = rule
            prel, S, amax = packed.rel_positions(M, K, 0, inner)
            stride = align_up(S, 1 << amax)
            h, r = np.divmod(x, M * K)
            pr = prel.reshape(-1)[r]
            base, span = align_up(cursor, 1 << amax), (H - 1) * stride + S
            rel = np.where(pr >= 0, h * stride + pr, -1 - base)
        elif kind == "keep":
            # Only the kept entries are committed; the others get no W position (−1).
            mask = rule[1]
            kept = np.cumsum(mask) - 1
            base, span = cursor, int(mask.sum())
            rel = np.where(mask, kept, -1 - base)
        else:
            raise ValueError(rule)
        exec2w[s:s + size] = base + rel
        if lean:
            v = exec2w[s:s + size]
            v = v[v >= 0]
            assert v.size == 0 or (int(v.min()) >= base and int(v.max()) < base + span), "a layout rule outside its range"
            assert np.unique(v).size == v.size, "the W layout is not injective"
        cursor = base + span
        e = s + size
    if not lean:
        used = exec2w[exec2w >= 0]
        assert np.unique(used).size == used.size, "the W layout is not injective"
    return exec2w, int(cursor)


def infer_pieces(pos, hint=None):
    """The piece form of a placement from its positions (R × C int64): the given pieces' shapes,
    or one piece, token-minor (`inner = row`, `a = ⌈log R⌉`) or `inner = col` (`a = ⌈log C⌉`)."""
    R, C = pos.shape

    def fit(sub, inner, a, i0, j0):
        r, c = sub.shape
        b0 = int(sub[0, 0])
        if b0 % (1 << a):
            return None
        base = b0 >> a
        rr = np.arange(r, dtype=np.int64)[:, None]
        cc = np.arange(c, dtype=np.int64)[None, :]
        exp = (((base + cc) << a) + rr) if inner == "row" else (((base + rr) << a) + cc)
        if r > (1 << a) and inner == "row" or c > (1 << a) and inner == "col":
            return None
        return base if np.array_equal(sub, exp) else None

    if hint:
        out = []
        for (i0, i1, j0, j1, inner, a) in hint:
            base = fit(pos[i0:i1, j0:j1], inner, a, i0, j0)
            if base is None:
                raise AssertionError(f"positions do not have the piece form {(i0, i1, j0, j1, inner, a)}")
            out.append([i0, i1, j0, j1, inner, a, base])
        return out
    for inner, a in (("row", ceil_log2(R)), ("col", ceil_log2(C))):
        base = fit(pos, inner, a, 0, 0)
        if base is not None:
            return [[0, R, 0, C, inner, a, base]]
    raise AssertionError(f"a {R} × {C} placement in neither piece form (first positions {pos.ravel()[:4]})")


def piece_positions(pieces, R, C):
    pos = np.full((R, C), -1, dtype=np.int64)
    for (i0, i1, j0, j1, inner, a, base) in pieces:
        r = np.arange(i1 - i0, dtype=np.int64)[:, None]
        c = np.arange(j1 - j0, dtype=np.int64)[None, :]
        pos[i0:i1, j0:j1] = (((base + c) << a) + r) if inner == "row" else (((base + r) << a) + c)
    return pos


def first_fit(start, theta, w):
    """The loader's `Layout::first_fit` with `start` in place of pub_len (the products come first)."""
    place = lambda end, k: -(-end // (1 << k))  # noqa: E731
    if theta[0] <= w[0]:
        c_t = place(start, theta[0])
        c_w = place((c_t + 1) << theta[0], w[0])
    else:
        c_w = place(start, w[0])
        c_t = place((c_w + 1) << w[0], theta[0])
    end = max((c_t + 1) << theta[0], (c_w + 1) << w[0], start, 2)
    return {"k": ceil_log2(end), "theta": {"c_star": c_t, "k": theta[0], "n_used": theta[1]},
            "w": {"c_star": c_w, "k": w[0], "n_used": w[1]}, "c_one": 0}


# ------------------------------------------------------------------------------- files
def numerators(coef):
    """round_half_even(c·2^75) of every coefficient, exactly (v1's loader rounds the same way):
    (lo u64, hi i64) arrays of the i128."""
    u, inv = np.unique(coef, return_inverse=True)
    lo = np.empty(u.size, dtype=np.uint64)
    hi = np.empty(u.size, dtype=np.int64)
    mx = 0
    for i, c in enumerate(u):
        n = round(Fraction(float(c)) * D_C)
        mx = max(mx, abs(n))
        lo[i] = n & ((1 << 64) - 1)
        hi[i] = n >> 64
    assert mx <= 1 << 96, "a numerator exceeds N_X = 2^96"
    return lo[inv], hi[inv]


def write_matrix(path, label, rows, r, c, lo, hi):
    with open(path, "wb") as f:
        f.write(b"SV2M")
        f.write((1).to_bytes(4, "little"))
        f.write(label.encode().ljust(8, b"\0"))
        f.write(int(rows).to_bytes(8, "little"))
        f.write(int(r.size).to_bytes(8, "little"))
        r.astype("<u4").tofile(f)
        c.astype("<u4").tofile(f)
        lo.astype("<u8").tofile(f)
        hi.astype("<i8").tofile(f)


# ------------------------------------------------------------------------------------ --lean
# Entries per chunk when the export streams the stage files (8.4·10⁶ entries: about 0.6 GiB of
# arrays per chunk at once). SPAIN_V2_LEAN_CHUNK overrides it, for tests only (the files must not
# change with the chunk size).
LEAN_CHUNK = int(os.environ.get("SPAIN_V2_LEAN_CHUNK", 1 << 23))


def numerators_cached(coef, cache):
    """`numerators` of one chunk, with the float → (lo, hi) conversions kept across chunks: each
    entry gets the integers `numerators` gives it on the whole array (the conversion is per value),
    and the N_X bound is checked on every distinct value, as there."""
    u, inv = np.unique(coef, return_inverse=True)
    lo = np.empty(u.size, dtype=np.uint64)
    hi = np.empty(u.size, dtype=np.int64)
    for i, c in enumerate(u):
        c = float(c)
        v = cache.get(c)
        if v is None:
            n = round(Fraction(c) * D_C)
            assert abs(n) <= 1 << 96, "a numerator exceeds N_X = 2^96"
            v = cache[c] = (n & ((1 << 64) - 1), n >> 64)
        lo[i], hi[i] = v
    return lo[inv.reshape(-1)], hi[inv.reshape(-1)]


class MatrixWriter:
    """`write_matrix`'s file written chunk by chunk: the header with the entry count known in
    advance, then each chunk's rows, columns, lo and hi at their places in the four arrays. The
    bytes are those of `write_matrix` on the concatenated chunks."""

    def __init__(self, path, label, rows, nnz):
        self.f = open(path, "wb")
        self.f.write(b"SV2M")
        self.f.write((1).to_bytes(4, "little"))
        self.f.write(label.encode().ljust(8, b"\0"))
        self.f.write(int(rows).to_bytes(8, "little"))
        self.f.write(int(nnz).to_bytes(8, "little"))
        h = self.f.tell()
        self.n, self.done = int(nnz), 0
        self.off = (h, h + 4 * self.n, h + 8 * self.n, h + 16 * self.n)  # row, col, lo, hi
        self.f.truncate(h + 24 * self.n)

    def append(self, r, c, lo, hi):
        k = r.size
        assert c.size == lo.size == hi.size == k and self.done + k <= self.n, "a matrix chunk past its count"
        for (off, w), (arr, dt) in zip(zip(self.off, (4, 4, 8, 8)), ((r, "<u4"), (c, "<u4"), (lo, "<u8"), (hi, "<i8"))):
            self.f.seek(off + w * self.done)
            arr.astype(dt).tofile(self.f)
        self.done += k

    def close(self):
        assert self.done == self.n, f"a matrix file with {self.done} of its {self.n} entries"
        self.f.close()


def write_matrices_lean(st, forms, md_of, rows_of, exec2w, wcol0, tcol0, pub_len, prod_end, is_a6, shift):
    """The six matrices of every form, one matrix at a time, read from the stage in chunks: the
    same column map, checks and numerators as the whole-array path, entry for entry, and the same
    files (`MatrixWriter`). The exact structure's tril form drops the a6 form's rows and renumbers
    the others, chunk by chunk, as the whole-array path does."""
    cache = {}
    for cls in range(2):
        for mi, lab in enumerate("ABC"):
            lab = lab + ("ex" if cls else "")
            n = st.nnz[(cls, mi)]
            count = {form: n for form in forms}
            if cls == 1 and "tril" in forms:
                kept = 0
                for r, _, _, _ in st.load_chunks(cls, mi, LEAN_CHUNK):
                    kept += int(np.count_nonzero(~is_a6[r]))
                count["tril"] = kept
            ws = {form: MatrixWriter(md_of[form] / f"{lab}.bin", lab, rows_of[(cls, form)], count[form]) for form in forms}
            for r, kind, idx, coef in st.load_chunks(cls, mi, LEAN_CHUNK):
                col = np.empty(idx.size, dtype=np.int64)
                for kd, base in ((0, 0), (2, tcol0)):
                    sel = kind == kd
                    col[sel] = base + idx[sel]
                sel = kind == 1
                col[sel] = wcol0 + exec2w[idx[sel]]
                assert np.all(exec2w[idx[sel]] >= 0), "an explicit entry reads a value the layout drops"
                assert np.all((col < pub_len) | (col >= prod_end)), "(S1): an explicit entry on a product column"
                if np.any(kind == 0):
                    assert idx[kind == 0].max() < pub_len
                lo, hi = numerators_cached(coef, cache)
                for form, w in ws.items():
                    if cls == 1 and form == "tril":
                        keep = ~is_a6[r]
                        rr = (r[keep].astype(np.int64) - shift[r[keep]]).astype(np.uint32)
                        w.append(rr, col[keep], lo[keep], hi[keep])
                    else:
                        w.append(r, col, lo, hi)
                del col, lo, hi
            for w in ws.values():
                w.close()


def write_i64_chunked(f, a, chunk=None):
    """`a.astype("<i8").tofile(f)` without a whole copy of `a`."""
    chunk = chunk or LEAN_CHUNK
    for i in range(0, a.size, chunk):
        a[i:i + chunk].astype("<i8").tofile(f)


def rhe_scaled(x, f):
    """round_half_even(x·2^f) of a float, exactly."""
    return round(Fraction(float(x)) * (1 << f))


def margin_t(cfg, fx):
    """The margin threshold T of the parameter set F_x: the one T, or the set's own from
    --margin-t 47:2^-12,63:2^-13."""
    m = cfg["margin"]
    return m["T_by_fx"][fx] if "T_by_fx" in m else m["T"]


def margin_t_record(cfg):
    """compile.json's record of T. One T: three keys. One T per set:
    the same keys, each a map F_x → value, and `T_per_parameter_set`."""
    m = cfg["margin"]
    if "T_by_fx" not in m:
        T = m["T"]
        return {"T": str(T), "T_float": float(T), "T_over_eps": {str(fx): str(T * (1 << (fx - 23))) for fx in cfg["f_x"]}}
    by = m["T_by_fx"]
    return {"T": {str(fx): str(by[fx]) for fx in cfg["f_x"]}, "T_float": {str(fx): float(by[fx]) for fx in cfg["f_x"]},
            "T_over_eps": {str(fx): str(by[fx] * (1 << (fx - 23))) for fx in cfg["f_x"]}, "T_per_parameter_set": True}


def export(r1cs, cfg, input_values, timings):
    """Write `<root>/exec/`, `<root>/mats-<form>/`, and `<root>/F<F_x>[-a6]/` per parameter set."""
    t0 = time.time()
    st = r1cs.serializer
    st.flush()
    root = Path(cfg["out"])
    store = cfg["store"]
    n_exec = r1cs.num_witness_variables
    end = n_exec
    for d in reversed(r1cs.derived):
        # Derived values are the last executor indices, one run after the other: the executor lists
        # everything before them.
        assert d["exec_start"] + d["count"] == end, "a derived value that is not last"
        end = d["exec_start"]
    margin = getattr(r1cs, "margin", None)
    lean = bool(cfg.get("lean"))  # --lean: bounded memory, the same files
    exec2w, n_w_used = layout_w(n_exec, r1cs.rules, lean)
    k_w = max(1, ceil_log2(n_w_used))
    pub_len = r1cs.num_public_variables
    # The range column c_R of a margin block (docs/PROTOCOL.md §3.7), the public column after the
    # others. No variable of the R1CS is there: no explicit entry reads it.
    c_R = pub_len if margin else None
    # Product blocks in the column cube, after the public columns.
    cursor = pub_len + (1 if margin else 0)
    for b in r1cs.blocks:
        a = ceil_log2(b["M"])
        base = -(-cursor // (1 << a))
        b["block_piece"] = [0, b["M"], 0, b["N"], "row", a, base]
        cursor = (base + b["N"]) << a
    prod_end = cursor
    theta = (store.k, store.n_used) if store else (12, 4096)
    lay = first_fit(prod_end, theta, (k_w, n_w_used))
    if lay["k"] > 32:
        raise AssertionError(f"n = 2^{lay['k']} > 2^32")
    wcol0 = lay["w"]["c_star"] << k_w
    tcol0 = lay["theta"]["c_star"] << theta[0]
    # Placements.
    prods, rounds = [], []
    m_explicit, m_ex_all = st.rows
    rcur = m_explicit
    n_supported = 0  # the rounding rows (a supported block has rows on its support only)
    for p, b in enumerate(r1cs.blocks):
        def factor(f, R, C):
            if f["kind"] == "public":
                return {k: f[k] for k in ("kind", "rule", "first", "count", "stride")}
            if f["kind"] == "theta":
                pieces = store.matrix_pieces(f["param"], f["transposed"])
                return {"kind": "theta", "param": f["param"], "pieces": pieces}
            pos = exec2w[f["ex"]]
            if f.get("packed"):
                # A packed factor (docs/PROTOCOL.md §3.5.4). The rule's base is read off the positions and
                # the rule is checked against them entry by entry; no piece is written.
                return {"kind": "w", "packed": packed.rule_from_positions(pos, f["packed"][1], PACKED_INNER)}
            out = {"kind": "w", "pieces": infer_pieces(pos, f.get("pieces_hint"))}
            if f.get("support"):
                out["support"] = {"rule": f["support"][0], "d": f["support"][1]}
            return out
        prods.append({"M": b["M"], "K": b["K"], "N": b["N"], "left": factor(b["left"], b["M"], b["K"]),
                      "right": factor(b["right"], b["K"], b["N"]), "block": b["block_piece"]})
        if b.get("round_support"):
                # A supported rounding block (docs/PROTOCOL.md §3.6.2). Its rows are placed by the rule in the
            # row cube, at the next multiple of 2^a_max; its Ŷ by the same rule in W (the base read
            # off the positions, the rule checked entry by entry). Both use the same inner.
            d = b["round_support"][1]
            S, amax = packed.support_size(b["M"], b["N"], d), packed.amax(b["M"], b["N"], d, PACKED_INNER)
            base = align_up(rcur, 1 << amax)
            rcur = base + S
            n_supported += S
            assert not b["bias"]
            rounds.append({"p": p, "support": {"rule": b["round_support"][0], "d": d},
                           "rows": {"packed": packed.rule_json(b["M"], b["N"], d, PACKED_INNER, base)}, "g": str(b["g"]), "bias": None,
                           "out": {"packed": packed.rule_from_positions(exec2w[b["out"]], d, PACKED_INNER)}})
            continue
        a = ceil_log2(b["M"])
        base = -(-rcur // (1 << a))
        rows = [0, b["M"], 0, b["N"], "row", a, base]
        rcur = (base + b["N"]) << a
        n_supported += b["M"] * b["N"]
        rb = {"p": p, "rows": rows, "g": str(b["g"]), "bias": None, "out": {"pieces": infer_pieces(exec2w[b["out"]], b.get("out_hint"))}}
        if b["bias"]:
            off, n = store.vector(b["bias"])
            assert n == b["N"]
            rb["bias"] = {"param": b["bias"], "pieces": [[0, 1, 0, n, "row", 0, off]]}
        rounds.append(rb)
    m = rcur
    kappa = max((ceil_log2(b["K"]) for b in r1cs.blocks), default=0)
    timings["layout"] = time.time() - t0

    # The six matrices, in each form.
    t1 = time.time()
    a6 = np.frombuffer(st.a6, dtype=np.int64) if len(st.a6) else np.zeros(0, np.int64)
    forms = cfg["forms"]
    assert set(forms) <= {"tril", "a6"} and forms, forms
    is_a6 = np.zeros(m_ex_all, dtype=bool)
    is_a6[a6] = True
    shift = np.cumsum(is_a6) - is_a6  # a6 rows before each exact ordinal
    col_max = {}
    mats = {}
    for cls in (range(2) if not lean else ()):
        for mi, lab in enumerate("ABC"):
            r, kind, idx, coef = st.load(cls, mi)
            col = np.empty(idx.size, dtype=np.int64)
            for kd, base in ((0, 0), (2, tcol0)):
                sel = kind == kd
                col[sel] = base + idx[sel]
            sel = kind == 1
            col[sel] = wcol0 + exec2w[idx[sel]]
            assert np.all(exec2w[idx[sel]] >= 0), "an explicit entry reads a value the layout drops"
            assert np.all((col < pub_len) | (col >= prod_end)), "(S1): an explicit entry on a product column"
            if np.any(kind == 0):
                assert idx[kind == 0].max() < pub_len
            lo, hi = numerators(coef)
            mats[(cls, mi)] = (r, col, lo, hi)
    out_dirs = {}
    # The margin rows follow the explicit exact rows of each form, one piece
    # [0, n_dec, 0, V, row, ⌈log n_dec⌉, base] aligned (zero rows between). They are zero rows of
    # the explicit lists (docs/PROTOCOL.md §3.7): the matrix files only count them.
    m_ex_of, margin_rows = {}, {}
    for form in forms:
        m_ex_explicit = m_ex_all - (a6.size if form == "tril" else 0)
        if margin:
            a = margin["a"]
            base = -(-m_ex_explicit // (1 << a))
            margin_rows[form] = [0, margin["n_dec"], 0, margin["V"], "row", a, base]
            m_ex_of[form] = (base + margin["V"]) << a
        else:
            m_ex_of[form] = m_ex_explicit
    if lean:
        # One matrix at a time, from the stage files in chunks (write_matrices_lean).
        for form in forms:
            out_dirs[form] = root / f"mats-{form}"
            out_dirs[form].mkdir(parents=True, exist_ok=True)
        rows_of = {(cls, form): (m if cls == 0 else m_ex_of[form]) for cls in range(2) for form in forms}
        write_matrices_lean(st, forms, out_dirs, rows_of, exec2w, wcol0, tcol0, pub_len, prod_end, is_a6, shift)
    for form in (forms if not lean else ()):
        md = root / f"mats-{form}"
        md.mkdir(parents=True, exist_ok=True)
        for (cls, mi), (r, col, lo, hi) in mats.items():
            lab = "ABC"[mi] + ("ex" if cls else "")
            if cls == 1 and form == "tril":
                keep = ~is_a6[r]
                rr = (r[keep].astype(np.int64) - shift[r[keep]]).astype(np.uint32)
                write_matrix(md / f"{lab}.bin", lab, m_ex_of[form], rr, col[keep], lo[keep], hi[keep])
            else:
                write_matrix(md / f"{lab}.bin", lab, m if cls == 0 else m_ex_of[form], r, col, lo, hi)
        out_dirs[form] = md
    timings["matrices"] = time.time() - t1

    # exec/: the executor's inputs.
    ex = root / "exec"
    ex.mkdir(parents=True, exist_ok=True)
    import onnx
    onnx.save_model(r1cs.primary_model, str(ex / "primary_model.onnx"), save_as_external_data=False)
    with open(ex / "witness_map.bin", "wb") as f:
        f.write(b"SV2X")
        f.write((1).to_bytes(4, "little"))
        f.write(int(n_exec).to_bytes(8, "little"))
        f.write(int(n_w_used).to_bytes(8, "little"))
        if lean:
            write_i64_chunked(f, exec2w)
        else:
            exec2w.astype("<i8").tofile(f)
    outs = []
    for o in r1cs.primary_model.graph.output:
        kind = "public" if "public" in o.doc_string else "primary"
        outs.append({"name": o.name, "kind": kind})
    inputs = []
    for i in r1cs.primary_model.graph.input:
        n = int(np.prod([d.dim_value for d in i.type.tensor_type.shape.dim]))
        inputs.append({"name": i.name, "size": n, "kind": "tokens" if r1cs.tokens and i.name == r1cs.tokens["input"] else "in"})
    if input_values is not None:
        np.asarray(input_values, dtype="<f8").tofile(ex / "input.f64")
    execj = {"format": "spain-v2-exec", "version": 1, "model": r1cs.name, "n_exec": int(n_exec),
             "n_exec_executor": int(n_exec - sum(d["count"] for d in r1cs.derived)), "n_w_used": int(n_w_used),
             "outputs": outs, "inputs": inputs, "derived": r1cs.derived, "onehot_first": r1cs.onehot_first, "tokens": r1cs.tokens is not None,
             "input_file": "input.f64" if input_values is not None else None}
    (ex / "exec.json").write_text(json.dumps(execj, indent=1) + "\n")

    # One instance per parameter set and form.
    public = [{"kind": "one", "name": "1", "col0": 0, "len": 1}]
    col = 1
    n_in = sum(i["size"] for i in inputs if i["kind"] == "in")
    if n_in:
        public.append({"kind": "in", "name": inputs[0]["name"], "col0": col, "len": n_in})
        col += n_in
    n_out = pub_len - col
    if n_out:
        public.append({"kind": "out", "name": [o["name"] for o in outs if o["kind"] == "public"][-1], "col0": col, "len": n_out})
    if margin:
        public.append({"kind": "range", "name": "R_w", "col0": c_R, "len": 1})
        # The margin descriptor's placements, from the W positions (checked piece by piece).
        nd, V = margin["n_dec"], margin["V"]
        margin_w = {
            "logits": infer_pieces(exec2w[margin["logits_ex"]], [(0, nd, 0, V, "col", ceil_log2(V))])[0],
            "values": infer_pieces(exec2w[margin["v_ex"]], [(0, nd, 0, V, "row", margin["a"])])[0],
            "u": {"pieces": rounds[margin["p"]]["out"]["pieces"]},
        }
        assert prods[margin["p"]]["K"] == nd * V and prods[margin["p"]]["right"].get("rule") == "onehot-cols"
    summary = {"m": m, "m_explicit_approx": m_explicit, "m_rounding": n_supported,
               "m_ex_with_a6": m_ex_all, "a6_rows": int(a6.size), "n_exec": int(n_exec), "n_w_used": int(n_w_used),
               "committed_values": int(np.count_nonzero(exec2w >= 0)), "dropped_values_Q16": int(np.count_nonzero(exec2w < 0)),
               "layout": lay, "P": len(r1cs.blocks), "kappa": kappa, "pub_len": pub_len, "product_columns_end": prod_end,
               "forms": {}}
    for form in forms:
        m_ex = m_ex_of[form]
        pr = json.loads(json.dumps(prods))
        if form == "a6":
            for b in pr:
                b["left"].pop("support", None)
        for fx in cfg["f_x"]:
            d = root / (f"F{fx}" + ("" if form == "tril" else "-a6"))
            d.mkdir(parents=True, exist_ok=True)
            for lab in ("A", "B", "C", "Aex", "Bex", "Cex"):
                tgt = d / f"{lab}.bin"
                if tgt.exists():
                    tgt.unlink()
                os.link(out_dirs[form] / f"{lab}.bin", tgt)
            f_g = max(fx, store.f) if store else fx
            pubj = json.loads(json.dumps(public))
            for s in pubj:
                if s["kind"] == "in":
                    s["values"] = [str(rhe_scaled(x, f_g)) for x in input_values]
            inst = {
                "format": "spain-v2-instance", "version": 1,
                "grids": {"F_x": fx, "F_theta": store.f if store else fx, "F_c": F_C},
                "b_w": fx + 25, "b_theta": store.b if store else 8,
                "eps": {"num": "1", "den": str(1 << (fx - 23))},
                "theta_split": "6/10",
                "layout": lay,
                "theta": {"pin": str(store.record_path)} if store else {"dummy": True},
                "structures": {"approx_rows": m, "exact_rows": m_ex},
                "public": pubj,
                # The prompt's ids: the fed tokens before the first reply id (all of them for one
                # decision, whose reply id is not fed; the first n for n + n fed as one pass).
                "tokens": {"prompt": [int(x) for x in cfg.get("prompt", [])][:r1cs.n_prompt], "reply_len": r1cs.n_dec},
                "products": pr,
                "rounding": rounds,
                "kappa": kappa,
            }
            if margin:
                # a_T = T·D_c, with 0 < a_T ≤ N_X and T a multiple of 1/D_x (docs/PROTOCOL.md §3.11).
                T_fx = margin_t(cfg, fx)
                a_T = T_fx * D_C
                if a_T.denominator != 1 or not 0 < a_T <= 1 << 96 or int(a_T) % (1 << (F_C - fx)) != 0:
                    raise AssertionError(f"T = {T_fx} is not a multiple of 1/D_x at F_x = {fx}, or T·D_c is not in (0, 2^96]")
                # The loader refuses T ≤ ε (ε = 2^−(F_x − 23); docs/PROTOCOL.md §3.11); so does the
                # compiler, rather than write an instance nobody can load.
                if T_fx <= Fraction(1, 1 << (fx - 23)):
                    raise AssertionError(f"T = {T_fx} is not above ε = 2^-{fx - 23} at F_x = {fx} (docs/PROTOCOL.md §3.11)")
                a_T = int(a_T)
                inst["margin"] = {"n_dec": margin["n_dec"], "V": margin["V"], "p": margin["p"], "T": str(a_T),
                                  "rows": margin_rows[form], "logits": margin_w["logits"], "u": margin_w["u"],
                                  "values": margin_w["values"], "c_R": c_R}
            (d / "instance.json").write_text(json.dumps(inst, indent=1) + "\n")
            if (d / "exec").is_symlink():
                (d / "exec").unlink()
            os.symlink("../exec", d / "exec")
        summary["forms"][form] = {"m_ex": int(m_ex)}
    # diag/: one label code per row of each structure (docs/FORMAT.md §1: read by nobody; the census
    # and the attribution of ‖E‖₂ use them). Approximate: the explicit rows, then each rounding
    # block's rows by its kind, "padding" for the zero rows between; exact: per form.
    def block_kind(name):
        for pat, k in (("/attn/c_attn/", "c_attn"), ("/attn/c_proj/", "attn.c_proj"), ("/mlp/c_fc/", "c_fc"), ("/mlp/c_proj/", "mlp.c_proj"),
                       ("/lm_head/", "lm_head"), ("selected-logit", "selected-logit"), ("Gather", "lookup"), ("MatMul_1[", "AV"), ("MatMul[", "QKt")):
            if pat in name:
                return "rounding:" + k
        return "rounding:" + name
    diag = root / "diag"
    diag.mkdir(exist_ok=True)
    lab_a = np.full(m, st.code("padding"), dtype="<u2")
    lab_a[:m_explicit] = np.frombuffer(st.row_label[0], dtype=np.uint16)
    for b, rb in zip(r1cs.blocks, rounds):
        if "support" in rb:
            # The rows of a supported block, where the rule puts them.
            q = rb["rows"]["packed"]
            pos = packed.positions(q["R"], q["C"], q["d"], q["inner"], q["B"])
            pos = pos[pos >= 0]
        else:
            pos = piece_positions([rb["rows"]], b["M"], b["N"])
        lab_a[pos.ravel()] = st.code(block_kind(b["name"]))
        st.by_label[(block_kind(b["name"]), 0)] += pos.size
    lab_a.tofile(diag / "labels-approx.u16")
    lab_e = np.frombuffer(st.row_label[1], dtype=np.uint16)
    key_m = "MatMul:" + MARGIN_LABEL
    for form, sel in (("a6", lab_e), ("tril", lab_e[~is_a6])):
        if margin and form in forms:
            # The exact structure with its margin rows: padding up to the piece, then the block.
            full = np.full(m_ex_of[form], st.code("padding"), dtype="<u2")
            full[:sel.size] = sel
            full[piece_positions([margin_rows[form]], margin["n_dec"], margin["V"]).ravel()] = st.code(key_m)
            sel = full
        sel.astype("<u2").tofile(diag / f"labels-exact-{form}.u16")
    if margin:
        st.by_label[(key_m, 1)] += margin["n_dec"] * margin["V"]
        summary["margin"] = {"n_dec": margin["n_dec"], "V": margin["V"], "rows": margin["n_dec"] * margin["V"], "selected_logit_block": margin["p"],
                             "c_R": c_R, **margin_t_record(cfg), "rule": margin["rule"], "gadget": margin["op"],
                             "row_pieces": margin_rows, "placements": margin_w}
    if cfg.get("packed_tril"):
        # What the flag --packed-tril did (the key is absent without the flag, so that
        # compile.json keeps its bytes).
        sup = [(b, rb) for b, rb in zip(r1cs.blocks, rounds) if "support" in rb]
        pf = [pb for pb in prods if "packed" in pb["left"] or "packed" in pb["right"]]
        summary["packed_tril"] = {
            "rule": packed.RULE, "inner": PACKED_INNER,
            "supported_rounding_blocks": len(sup), "packed_factors": len(pf),
            "rounding_rows_removed": sum(b["M"] * b["N"] - packed.support_size(b["M"], b["N"], rb["support"]["d"]) for b, rb in sup),
            "masked_scores_not_committed": sum(b["M"] * b["N"] - packed.support_size(b["M"], b["N"], rb["support"]["d"]) for b, rb in sup),
            "masked_P_not_committed": sum(pb["M"] * pb["K"] - packed.support_size(pb["M"], pb["K"], pb["left"]["packed"]["d"]) for pb in pf if "packed" in pb["left"]),
        }
    summary["label_codes"] = {v: k for k, v in st.codes.items()}
    summary["rows_by_label"] = {f"{k}|{'exact' if c else 'approx'}": v for (k, c), v in sorted(st.by_label.items())}
    summary["nnz_staged"] = {f"{'exact' if c else 'approx'} {'ABC'[mi]}": v for (c, mi), v in st.nnz.items()}
    summary["timings"] = timings
    summary["weight_check"] = getattr(r1cs, "weight_check", {})
    (root / "compile.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary
