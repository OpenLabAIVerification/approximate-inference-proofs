"""GPT-2's blocks. Each reserves its ranges, in the executor's order in W and node by node in the rows,
and describes its explicit rows by templates.
"""
from math import isqrt

from v2.compiler import D_C, PACKED_INNER, ceil_log2
from v2.export import first_fit

from . import gadgets
from .layout import Layout, Tensor, per_entry, row_major, token_minor
from .probe import ONE

PER_QUERY = {".reduce_max", ".reduce_sum", "scale factor sum", "sum check"}  # softmax's kinds without a key


class State:
    """What the walk over the model has reserved and described so far."""

    def __init__(self, cfg, store, n_prompt, n_dec):
        self.cfg, self.store, self.n_prompt = cfg, store, n_prompt
        self.lay = Layout(n_prompt + n_dec, n_dec)
        self.values = []  # the tensors of W, in the executor's order
        self.templates = []
        self.products, self.rounding = [], []  # as in instance.json
        self.onehot = []  # the softmaxes' indicators, for the executor
        self.margin = None  # as in instance.json; its threshold T comes with the parameter set

    def value(self, name, form):
        self.values.append(Tensor(name, form, self.lay.w.reserve(form)))
        return self.values[-1]

    def theta(self, name, rows=1):
        """A vector of the store, or the first rows of `wpe`."""
        offset, n = self.store.vector(name)
        form = row_major(rows, self.cfg.d)
        assert form.span <= n if rows > 1 else form.span == n, name
        return Tensor(name, form, offset, theta=True)

    def weight(self, name, transposed=False):
        """A matrix of the store, as a factor."""
        return {"kind": "theta", "param": name, "pieces": self.store.matrix_pieces(name, transposed)}

    def product(self, M, K, N, left, right, out, g=D_C, bias=None):
        """A product block and its rounding block (g/D_c)·left·right + bias ≈ out, whose rows are reserved
        by `finish`. A factor without a kind is a placement in W."""
        form = token_minor(M, N)
        left, right = (f if "kind" in f else {"kind": "w", **f} for f in (left, right))
        self.products.append({"M": M, "K": K, "N": N, "left": left, "right": right, "block": Tensor("", form, self.lay.prod.reserve(form)).piece()})
        if bias:
            offset, n = self.store.vector(bias)
            assert n == N, bias
            bias = {"param": bias, "pieces": [[0, 1, 0, n, "row", 0, offset]]}
        self.rounding.append({"g": str(g), "bias": bias, "out": out})

    def template(self, name, element, axes, tensors, form, pair=None):
        """`element` repeated over `axes` ({coordinate: extent}) and `pair`: its operand k is `tensors[k]`,
        its row kind r has the form `form(r)`."""
        axes = {c: n for c, n in axes.items() if n > 1}
        coords = [*axes, "i", "j"] if pair else [*axes]
        rows = []
        for r in element.rows:
            f = form(r)
            rows.append({"name": r.name, "structure": r.structure, "at": f.at(self.lay.rows[r.structure].reserve(f), coords)})
        used = {k for r in element.rows for _, k, _ in r.entries}
        order = sorted(used - {ONE}, key=lambda k: (tensors[k].theta, k))  # W, then Θ, then the constant 1
        cols = []
        for t in (tensors[k] for k in order):
            cols.append({"name": t.name, "space": "theta" if t.theta else "w", "at": t.form.at(t.base, coords)})
            if t.theta:
                cols[-1]["param"] = t.name
        if ONE in used:
            order.append(ONE)
            cols.append({"name": "1", "space": "one"})
        entries = sorted((m, r, order.index(k), g) for r, kind in enumerate(element.rows) for m, k, g in kind.entries)
        self.templates.append({"name": name, "axes": list(axes.values()), "pair": pair, "rows": rows, "cols": cols,
                               "entries": [[m, r, c, str(g)] for m, r, c, g in entries]})

    def node(self, name, element, axes, given, form, pair=None):
        """One ONNX node: its own tensors, then its template. Returns the last tensor, its output."""
        own = [self.value(name + o.name, form(o)) for o in element.operands if o.own]
        self.template(name, element, axes, given + own, form, pair)
        return own[-1]

    def finish(self):
        """The rounding rows, after every explicit row; then the sizes."""
        for p, (b, r) in enumerate(zip(self.products, self.rounding)):
            supported = "packed" in r["out"]
            form = per_entry(b["M"], 1) if supported else token_minor(b["M"], b["N"])
            rows = Tensor("", form, self.lay.rows["approx"].reserve(form))
            if supported:
                self.rounding[p] = {"p": p, "support": {"rule": "tril", "d": 0}, "rows": rows.head(0), **r}
            else:
                self.rounding[p] = {"p": p, "rows": rows.piece(), **r}
        n_w = self.lay.w.end
        self.layout = first_fit(self.lay.prod.end, (self.store.k, self.store.n_used), (max(1, ceil_log2(n_w)), n_w))
        if self.layout["k"] > 32:
            raise ValueError(f"n = 2^{self.layout['k']} > 2^32")
        self.structures = {"approx_rows": self.lay.rows["approx"].end, "exact_rows": self.lay.rows["exact"].end}


def embedding(g):
    """The residual stream's first two terms: the lookup's output and `wpe`."""
    T, d = g.lay.T, g.cfg.d
    out = g.value("/wte/Gather_output_0", g.lay.tokens(d))
    ids = {"kind": "public", "rule": "onehot-rows", "first": 0, "count": T, "stride": 0}
    g.product(T, g.cfg.vocab, d, ids, g.weight("wte.weight", transposed=True), out.pieces())
    return [out, g.theta("wpe.weight", T)]


def layer_norm(g, name, resid, last=False):
    """`last`: only the decision rows of the output are committed."""
    lay, d = g.lay, g.cfg.d
    body, output = gadgets.layer_norm([t.theta for t in resid], d, g.cfg.epsilon)
    form = lambda k: lay.tokens(d if k.wide else 1)  # noqa: E731
    *own, y_op = [o for o in body.operands if o.own]
    own = [g.value(f"{name}/LayerNormalization{o.name}", form(o)) for o in own]
    y = g.value("/Gather_output_0" if last else f"{name}/LayerNormalization{y_op.name}", lay.decisions(d) if last else lay.tokens(d))
    param = name[1:].replace("/", ".")  # /h.0/ln_1 is h.0.ln_1 in the store
    tensors = [*resid, g.theta(f"{param}.weight"), g.theta(f"{param}.bias"), *own, y]
    g.template(name, body, {"d": d, "t": lay.T}, tensors, form)
    if last:  # decision r reads the token n_prompt − 1 + r
        tensors = [t.tokens(g.n_prompt - 1, lay.n_dec) if t.name.endswith(".normalized") else t for t in tensors]
    g.template(f"{name}/output", output, {"d": d, "t": lay.n_dec if last else lay.T}, tensors, lambda k: lay.decision_rows(d) if last else form(k))
    return y


def attention(g, name, y):
    T, H, d = g.lay.T, g.cfg.heads, g.cfg.d
    dh = d // H
    param = name[1:].replace("/", ".")
    entry, query = per_entry(T, H), token_minor(T, H, names="ih", order="seq")
    qkv = g.value(f"{name}/c_attn/Add_output_0", g.lay.tokens(3 * d))
    g.product(T, d, 3 * d, y.pieces(), g.weight(f"{param}.c_attn.weight"), qkv.pieces(), bias=f"{param}.c_attn.bias")
    scores = g.value(f"{name}/MatMul_output_0", entry)
    for h in range(H):  # the scores are Q·Kᵀ/√dh
        g.product(T, dh, T, qkv.pieces(h * dh, dh), qkv.pieces(d + h * dh, dh, transposed=True), scores.head(h), g=D_C // isqrt(dh))
    P = g.node(f"{name}/Softmax", gadgets.softmax(), {"h": H}, [scores], lambda k: query if k.name in PER_QUERY else entry,
               pair={"R": T, "C": T, "d": 0, "inner": PACKED_INNER})
    g.onehot.append(f"{name}/Softmax")
    av = g.value(f"{name}/MatMul_1_output_0", token_minor(T, d, order="window", heads=H))  # (h, i, j) at (64h + j)·2^μ + i
    for h in range(H):
        g.product(T, T, dh, P.head(h), qkv.pieces(2 * d + h * dh, dh), av.pieces(h * dh, dh))
    out = g.value(f"{name}/c_proj/Add_output_0", g.lay.tokens(d))
    g.product(T, d, d, av.pieces(), g.weight(f"{param}.c_proj.weight"), out.pieces(), bias=f"{param}.c_proj.bias")
    return out


def mlp(g, name, y):
    T, d, d_ff = g.lay.T, g.cfg.d, g.cfg.d_ff
    param = name[1:].replace("/", ".")
    axes, form = {"d": d_ff, "t": T}, lambda k: g.lay.tokens(d_ff)
    x = g.value(f"{name}/c_fc/Add_output_0", g.lay.tokens(d_ff))
    g.product(T, d, d_ff, y.pieces(), g.weight(f"{param}.c_fc.weight"), x.pieces(), bias=f"{param}.c_fc.bias")
    z = g.node(f"{name}/gelu/Div", gadgets.div(g.cfg.gelu_div), axes, [x], form)
    sigma = g.node(f"{name}/gelu/Erf", gadgets.erf(), axes, [z], form)
    m = g.node(f"{name}/gelu/Mul", gadgets.mul(), axes, [x, sigma], form)
    out = g.value(f"{name}/c_proj/Add_output_0", g.lay.tokens(d))
    # GELU's factor 1/2 is in g: m is x·(erf + 1).
    g.product(T, d_ff, d, m.pieces(), g.weight(f"{param}.c_proj.weight", transposed=True), out.pieces(), g=D_C // 2, bias=f"{param}.c_proj.bias")
    return out


def lm_head(g, y):
    """The logits (decision-major: decision r's V values from r·2^16), the selected logits u, the margin block."""
    n, V = g.lay.n_dec, g.cfg.vocab
    logits = g.value("1442", token_minor(V, n, order="dm"))
    g.product(n, g.cfg.d, V, y.pieces(), g.weight("wte.weight"), logits.pieces(transposed=True))
    u = g.value("<u>", token_minor(1, n, order="seq"))
    *_, a, b = logits.piece()
    reply = {"kind": "public", "rule": "onehot-cols", "first": g.n_prompt, "count": n, "stride": V}
    g.product(1, n * V, n, {"pieces": [[0, 1, r * V, (r + 1) * V, "col", a, b + r] for r in range(n)]}, reply, u.pieces())
    values = g.value("<margin>", g.lay.decisions(V))
    rows = Tensor("", values.form, g.lay.rows["exact"].reserve(values.form))
    g.margin = {"n_dec": n, "V": V, "p": len(g.products) - 1, "T": None, "rows": rows.piece(), "logits": logits.piece(transposed=True), "u": u.pieces(), "values": values.piece(), "c_R": 1}
