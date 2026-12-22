"""The v2 form of the circuit (docs/PROTOCOL.md §3.10, docs/FORMAT.md §13).

Three kinds of variable (`ir.VarType`): PUBLIC (the constant 1, and a micro-benchmark's `in` and
`out`), PRIMARY (a committed value of the witness oracle W) and THETA (a model parameter, by its
position in the weight store). PRIMARY indices are *executor indices*: the order in which the
executor lists its witness outputs, as in v1. Where a value sits in W is decided at export by the
layout rules this module records (`R1CSV2.rules`), so that the executor's output order never has to
follow the W layout: a token-minor factor needs no Transpose and no filler (v1's direct blocks
needed both).

What changes against v1:
- every parameter of the pinned model is a THETA variable by name (matrices as product factors in
  the store's two pieces, as stored or transposed; biases, LayerNorm's gain and bias and `wpe` as
  explicit Θ columns); every other initializer stays a constant;
- every matrix product is a product block (no committed product), read by one rounding block
  `(g·Y + bias)·1 ≈ Ŷ`; the bias moves from the linear combinations into the rounding row;
- `Q·Kᵀ` binds g = 1/8 (the model's constant, not the float32 (1/√8)² of the ONNX file; docs/PROTOCOL.md §3.6.1), the
  MLP projection g = 1/2 (it reads GELU's m, not 0.5·m), every other block g = 1;
- LayerNorm's output is committed by the row `γ·n = y − β` (γ, β in Θ), token-minor where a block
  reads it; GELU's m, the attention output (A·V's Ŷ, placed in c_proj's window) likewise;
- `A·V`: the support tril(0) on P (default), or exact rows `P[i,k]·1 = 0` (docs/PROTOCOL.md §3.3; both are
  staged; the export writes either form);
- the embedding lookup is a product block with the public one-hot left factor; the logits are
  committed decision-major; the selected logit is one block with the public one-hot of the reply;
  the token ids are not values of z (`out` is empty; docs/PROTOCOL.md §3.10).
- each constraint carries its class when it is appended ([`classify`]: the rules below, the 720-row
  variant).

Packed attention (`cfg["packed_tril"]`, the flag `--packed-tril`; docs/PROTOCOL.md §3.4.2,
§3.6.2): the masked attention entries leave the instance. The scores
of `Q·Kᵀ` get a supported rounding block (support tril(0); its rows and its Ŷ placed by the rule
`dyadic-tril`), and `P` becomes a packed factor of `A·V`; the product block `Q·Kᵀ` stays whole.
The executor still lists both tensors in full; their masked entries get no W position. Without
the flag nothing here changes.
"""
import copy
import math
import os
import re
from fractions import Fraction

import numpy as np
import onnx
from onnx import helper, numpy_helper

import nodes
from graph import PRIMARY_LABEL, PUBLIC_LABEL, append_graph_output, collect_initialier_dims, collect_input_dims, convert_model_to_precision
from ir import LinearCombo, VarIdx, VarType
from r1cs import R1CS, Constraint, R1CSNode

from .store import Store, round_half_even_scaled

F_C = 75
D_C = 1 << F_C
# The `inner` of every placement by the rule dyadic-tril that the compiler writes (the
# scores' rows, their Ŷ, and P). The protocol allows either; a supported block's rows and Ŷ must
# share it (docs/PROTOCOL.md §3.6.2). `row` keeps the query index on the low bits of each square, as the
# token-minor pieces do.
PACKED_INNER = "row"
# Bounded memory (`cfg["lean"]`, the flag `--lean`): rows are flushed to
# the stage inside a node every LEAN_FLUSH_ROWS rows, a node's output is dropped after its last
# reader is constrained, and the export writes one matrix at a time in chunks of LEAN_CHUNK
# entries. Every file it writes is byte for byte the one written without the flag.
# SPAIN_V2_LEAN_FLUSH_ROWS overrides it, for tests only (a small value makes small models flush inside
# their nodes; the files must not change).
LEAN_FLUSH_ROWS = int(os.environ.get("SPAIN_V2_LEAN_FLUSH_ROWS", 1 << 18))


class _Freed:
    """The output of a node after its last reader (--lean): any use raises."""

    def _fail(self, *a, **k):
        raise RuntimeError("--lean: a node output read after its last reader (the liveness rule missed a reader)")

    __getitem__ = __setitem__ = __iter__ = __len__ = __array__ = __getattr__ = reshape = _fail

    def __repr__(self):
        return "FREED"


FREED = _Freed()

# ----------------------------------------------------------------------------------------- classes
# The exactness rules, 720-row variant: a row is exact when its gadget makes
# the honest residual 0 on every input. Under v2 the rules that survive are by label alone: the
# copy rows into c_proj are gone (A·V's output is placed in the window), the one-term sums of A·V
# are rounding rows (approximate), the P[0,0]·V products are gone with the had rows, and
# the 720 query-0 rows (pos0, the softmax sum1) are approximate in the 720-row variant.
#
# The rules are keyed by the gadget that writes the
# row (the R1CS node's `op`: `Erf` for nodes/erf.py, `Softmax` for nodes/softmax.py, `V2ProdMatMul`
# for the a6 form's rows) and the label. A row is exact only if its gadget and its label are both listed:
# another gadget that writes one of these labels gets an approximate row (always sound) until
# someone decides otherwise and lists it here.
EXACT_RULES = {
    ("Erf", "erf: b is 0 or 1"): "bool",
    ("Erf", "erf: tau_c is tau or V0"): "select",
    ("Erf", "erf: pi = b * w"): "bitprod",
    ("Softmax", "max check2"): "bool",
    ("Softmax", "max check1"): "maxsel",
    ("Softmax", "sum check"): "onehot",
    ("V2ProdMatMul", "masked P (A6)"): "masked",
    # The margin rows (docs/PROTOCOL.md §3.7) `u_p − z_{p,k} − T·[k ≠ y_p] − R_w =
    # v_{p,k}`, written by the LM head's gadget (the weight MatMul that builds the selected logit).
    # They are held as a descriptor, never staged; the gadget asks this table for their class.
    ("V2WeightMatMul", "margin: u - z - T[k != y] - R_w = v"): "margin",
}
MARGIN_LABEL = "margin: u - z - T[k != y] - R_w = v"


def classify(op, label):
    """`(class, rule)` of a row that gadget `op` writes with `label`: class 1 = exact, 0 =
    approximate."""
    rule = EXACT_RULES.get((op, label))
    return (1, rule) if rule else (0, None)


def ceil_log2(x):
    return max(0, (int(x) - 1).bit_length())


class ConstraintV2(Constraint):
    pass


class R1CSNodeV2(R1CSNode):
    def append_labeled_constraint(self, a, b, c, label=""):
        con = ConstraintV2(a, b, c, label)
        con.cls, con.rule = classify(self.op, label)
        self.r1cs.num_constraints += 1
        self.constraints.append(con)
        if len(self.constraints) >= LEAN_FLUSH_ROWS and getattr(self.r1cs, "lean", False):
            # --lean: a node's rows go to the stage every LEAN_FLUSH_ROWS rows instead
            # of when the node is done. The stage ranks rows in the order they reach it, which is
            # the order they were appended either way, and a row's terms are final when it is
            # appended (LinearCombo's operations return new objects): the files are the same.
            self.r1cs.lean_inner_flushes += 1
            self.r1cs.process_constrained_node(self)

    def append_secondary_constraint(self, a, b, c, label=""):
        raise RuntimeError("protocol v2 has no secondary (Freivalds) constraints")


# --------------------------------------------------------------------------------- the v2 R1CS
class R1CSV2(R1CS):
    """v1's R1CS with the v2 bookkeeping: layout rules on executor indices, product blocks, the
    parameters, the staged rows (in `serializer`, a `export.StageV2`)."""

    def v2_init(self, cfg, stage):
        self.cfg = cfg
        self.serializer = stage
        self.export_constraints_continuously = True
        self.rules = {}  # executor index start -> (size, rule tuple)
        self.blocks = []  # product blocks (symbolic, see `add_block`)
        self.derived = []  # values of W the executor does not list (the selected logits)
        self.onehot_first = []  # softmax indicators: keep the first maximal entry per row (a tied maximum)
        self.params = {}  # initializer name -> {"param", "kind": "matrix"|"vector"|"wpe", ...}
        self.pass_of = {}  # node name -> the R1CS key whose output it passes on
        self.scale_of = {}  # MatMul node name -> Fraction g (docs/PROTOCOL.md §3.6.1)
        self.bias_of = {}  # weight MatMul node name -> bias parameter name (fused Add)
        self.ln_rows = {}  # LayerNorm node name -> token rows of y to commit (None: all)
        self.tokens = None  # {"input", "T"} when the graph's input is the token ids
        self.n_dec = 0
        self.softmax_alloc = {}  # Softmax output key -> (exec base, keep mask)
        self.lm_head = None  # the MatMul node name of the LM head (tokens mode)
        self.n_prompt = None  # len(prompt): the token-list index of the first reply id
        self.margin = None  # the margin block, when cfg["margin"] asks for it
        self.dropped_check = []  # executor ranges in which values may be dropped
        self.packed_p = set()  # softmax outputs P laid out by the rule dyadic-tril
        self.lean = bool(cfg.get("lean"))  # --lean: bounded memory, the same files
        self.lean_freed = 0  # node outputs dropped by liveness
        self.lean_inner_flushes = 0  # flushes of a node's rows before the node is done

    # ---------------------------------------------------------------- layout rules
    def set_rule(self, start, size, rule):
        for s, (n, _) in self.rules.items():
            if start < s + n and s < start + size:
                raise AssertionError(f"layout rules overlap at executor index {start}")
        self.rules[start] = (size, rule)

    def has_rule(self, start):
        return any(s <= start < s + n for s, (n, _) in self.rules.items())

    def request_token_minor(self, ex):
        """A factor read token-minor: if its executor indices are one contiguous row-major range
        with no rule yet, lay it out token-minor (`(t, k)` at `k·2^a + t`)."""
        m, k = ex.shape
        e0 = int(ex[0, 0])
        if np.array_equal(ex, e0 + np.arange(m * k, dtype=np.int64).reshape(m, k)) and not self.has_rule(e0):
            self.set_rule(e0, m * k, ("tm", m, k, ceil_log2(m)))

    def alloc(self, shape, rule=None):
        """Executor indices for a tensor of `shape` (row-major), with an optional layout rule."""
        size = int(np.prod(shape))
        base = self.reserve_vars(size, VarType.PRIMARY)
        if rule is not None:
            self.set_rule(base, size, rule)
        return base, base + np.arange(size, dtype=np.int64).reshape(shape)

    def add_block(self, **b):
        self.blocks.append(b)

    def theta_lc(self, pos):
        return LinearCombo.from_var(VarIdx(int(pos), VarType.THETA))

    # ---------------------------------------------------------------- constraints
    def constrain(self):
        if self.lean:
            return self.constrain_lean()
        for node in self.nodes.values():
            self.constrain_node(node)
            self.process_constrained_node(node)
        last = list(self.nodes.values())[-1]
        if self.tokens is None and not last.in_wit:
            nodes.constrain_generic(self, last)
            self.process_constrained_node(last)

    def constrain_lean(self):
        """`constrain` with each node's output dropped after its last reader (--lean).

        The nodes are constrained in the same order as `constrain` (a node registered under
        several outputs, a Split, comes once per output, as there). A node's readers are the nodes
        whose ONNX inputs name one of its outputs (every gadget reads its operands through its
        inputs; V2Pass's operand is one of them, and is added explicitly in case it is not). After
        the last position that constrains or reads a node, its output is replaced by `FREED`,
        which raises on any use, so a reader this rule missed stops the compile rather than
        changing a file. The last node is kept (the micro-benchmarks' `constrain_generic` reads
        it). Nothing else changes: the rows, their order and every staged value are those of
        `constrain`."""
        seq = list(self.nodes.values())
        last_use = {}
        for i, meta in enumerate(seq):
            last_use[id(meta)] = i
            reads = []
            if isinstance(meta.node, onnx.NodeProto):
                reads = [self.nodes.get(x) for x in meta.node.input]
                if meta.op == "V2Pass":
                    reads.append(self.nodes[self.pass_of[meta.node.name]])
            for pred in reads:
                if pred is not None:
                    last_use[id(pred)] = i
        free_at = {}
        for meta in seq:
            free_at.setdefault(last_use[id(meta)], {})[id(meta)] = meta
        keep = id(seq[-1])
        for i, node in enumerate(seq):
            self.constrain_node(node)
            self.process_constrained_node(node)
            for k, meta in free_at.pop(i, {}).items():
                if k != keep and meta.output is not FREED:
                    meta.output = FREED
                    self.lean_freed += 1
        last = seq[-1]
        if self.tokens is None and not last.in_wit:
            nodes.constrain_generic(self, last)
            self.process_constrained_node(last)
        print(f"lean: {self.lean_freed} node outputs dropped after their last reader, {self.lean_inner_flushes} flushes inside a node (every {LEAN_FLUSH_ROWS} rows)")

    def constrain_node(self, node):
        op = node.op
        if op == "V2Tokens":
            node.output = None
            return
        if op == "Initializer":
            return constrain_initializer_v2(self, node)
        if op == "V2Pass":
            node.output = self.get_output(self.nodes[self.pass_of[node.node.name]])
            return
        if op == "V2Lookup":
            return constrain_lookup_v2(self, node)
        if op == "V2WeightMatMul":
            return constrain_weight_matmul_v2(self, node)
        if op == "V2ProdMatMul":
            return constrain_prod_matmul_v2(self, node)
        if op == "LayerNormalization":
            return constrain_layer_norm_v2(self, node)
        if op == "Softmax":
            n0 = self.num_witness_variables  # the gadget's first primary variable
            nodes.constrain_softmax(self, node)
            record_softmax(self, node, n0)
            return
        return R1CS.constrain_node(self, node)


# ------------------------------------------------------------------------- graph rewriting
def _consumers(graph):
    out = {}
    for n in graph.node:
        for i in n.input:
            out.setdefault(i, []).append(n)
    return out


def _scalar_init(inits, name):
    if name in inits:
        a = numpy_helper.to_array(inits[name])
        if a.size == 1:
            return float(a.ravel()[0])
    return None


def rewrite_attention_scale(graph, scale_of, pass_of):
    """`MatMul(q·c, k·c)` with `c² ≈ 1/8` becomes `MatMul(q, k)·(1/8)`: the model's constant goes
    into g (docs/PROTOCOL.md §3.6.1) and the executor computes the scores as (q·kᵀ)/8, which is the
    function the instance binds."""
    inits = {i.name: i for i in graph.initializer}
    prod = {o: n for n in graph.node for o in n.output}
    cons = _consumers(graph)
    order = list(graph.node)
    for mm in [n for n in order if n.op_type == "MatMul"]:
        ins = [prod.get(i) for i in mm.input]
        if not all(x is not None and x.op_type == "Mul" for x in ins):
            continue
        cs, xs = [], []
        for m in ins:
            c = [_scalar_init(inits, i) for i in m.input]
            if c[1] is not None and c[0] is None:
                cs.append(c[1]); xs.append(m.input[0])
            elif c[0] is not None and c[1] is None:
                cs.append(c[0]); xs.append(m.input[1])
        if len(cs) != 2:
            continue
        g = cs[0] * cs[1]
        if abs(g - 0.125) > 1e-6:
            raise NotImplementedError(f"{mm.name}: a product of two scaled factors with scale {g}, not the model's 1/8")
        out = mm.output[0]
        raw = f"{out}.raw"
        gname = f"{mm.name}.g"
        graph.initializer.append(numpy_helper.from_array(np.array(0.125, dtype=np.float32), gname))
        mul = helper.make_node("Mul", [raw, gname], [out], name=f"{mm.name}.scale")
        new_mm = helper.make_node("MatMul", xs, [raw], name=mm.name)
        idx = list(graph.node).index(mm)
        graph.node.remove(mm)
        graph.node.insert(idx, new_mm)
        graph.node.insert(idx + 1, mul)
        for m in ins:
            if len(cons.get(m.output[0], [])) == 1:
                graph.node.remove(m)
        scale_of[mm.name] = Fraction(1, 8)
        pass_of[mul.name] = raw


WEIGHT_RE = re.compile(r"^/h\.(\d+)/(attn|mlp)/(c_attn|c_proj|c_fc)/MatMul$")


def map_parameters(graph, store, T):
    """Initializer name -> the parameter of the pinned model it holds (by name; the store's layout):
    `{"param", "kind": "matrix", "transposed"}` for a weight factor, `{"param", "kind": "vector"}`
    for a bias or a LayerNorm gain/bias, `{"param": "wpe.weight", "kind": "wpe", "rows": T}` for the
    position embedding the ONNX file folds into a (T, 768) constant. Returns the map and the fused
    bias of every weight MatMul."""
    inits = {i.name: i for i in graph.initializer}
    cons = _consumers(graph)
    params, bias_of = {}, {}
    for n in graph.node:
        if n.op_type == "MatMul" and n.input[1] in inits:
            m = WEIGHT_RE.match(n.name)
            if m:
                l, blk, kind = m.groups()
                name = f"h.{l}.{blk}.{kind}.weight"
                params[n.input[1]] = {"param": name, "kind": "matrix", "transposed": blk == "mlp" and kind == "c_proj"}
            elif n.name == "/lm_head/MatMul":
                params[n.input[1]] = {"param": "wte.weight", "kind": "matrix", "transposed": False}
            else:
                raise NotImplementedError(f"{n.name}: a weight MatMul of no known parameter")
            # The bias: the one consumer, an Add with a parameter vector.
            c = cons.get(n.output[0], [])
            if len(c) == 1 and c[0].op_type == "Add":
                other = [i for i in c[0].input if i != n.output[0]][0]
                if other.startswith("transformer.") and other[len("transformer."):] in store.vectors:
                    bias_of[n.name] = (other[len("transformer."):], c[0])
                    params[other] = {"param": other[len("transformer."):], "kind": "vector"}
        if n.op_type == "Gather" and n.input[0] in inits and n.input[0] == "transformer.wte.weight":
            params[n.input[0]] = {"param": "wte.weight", "kind": "matrix", "transposed": True}
            # wpe: the constant added to the lookup's output.
            for a in cons.get(n.output[0], []):
                if a.op_type == "Add":
                    other = [i for i in a.input if i != n.output[0]][0]
                    if other in inits:
                        params[other] = {"param": "wpe.weight", "kind": "wpe", "rows": T}
        if n.op_type == "LayerNormalization":
            for i in n.input[1:3]:
                if i.startswith("transformer.") and i[len("transformer."):] in store.vectors:
                    params[i] = {"param": i[len("transformer."):], "kind": "vector"}
    return params, bias_of


def param_t(store, info, shape):
    """The store's t of an initializer of `shape` (the ONNX orientation), int64."""
    if info["kind"] == "matrix":
        t = store.matrix_t(info["param"])  # M[d][o], 768 × N
        if info["param"] == "wte.weight" and info["transposed"]:
            t = t.T  # (V, 768): the lookup's table
        elif info["transposed"]:
            t = t.T
        return t.reshape(shape)
    if info["kind"] == "vector":
        return store.vector_t(info["param"]).reshape(shape)
    off, _ = store.vector("wpe.weight")
    n = int(np.prod(shape))
    return store.t_at(np.arange(off, off + n, dtype=np.int64)).reshape(shape)


def param_positions(store, info, shape):
    """Θ positions of an initializer's entries (vectors and wpe only)."""
    if info["kind"] == "vector":
        off, n = store.vector(info["param"])
        assert int(np.prod(shape)) == n, (info, shape)
        return (off + np.arange(n, dtype=np.int64)).reshape(shape)
    off, _ = store.vector("wpe.weight")
    return (off + np.arange(int(np.prod(shape)), dtype=np.int64)).reshape(shape)


# ------------------------------------------------------------------------- the graph in v2 form
def get_r1cs_v2(model, name, cfg, stage):
    original_model = copy.deepcopy(model)
    r1cs = R1CSV2(name, None, None, None)
    r1cs.v2_init(cfg, stage)
    r1cs.unhandled_ops = ["Gather"]
    r1cs.full_variable_matmul = True
    r1cs.direct_weight_matmul = False
    graph = model.graph
    r1cs.softmax_masks = nodes.detect_causal_masks(graph)
    rewrite_attention_scale(graph, r1cs.scale_of, r1cs.pass_of)
    model = onnx.shape_inference.infer_shapes(model)
    graph = model.graph
    store = cfg["store"]
    inits = {i.name: i for i in graph.initializer}
    cons = _consumers(graph)

    # The token ids: a graph input read only by the embedding lookup.
    for inp in graph.input:
        users = cons.get(inp.name, [])
        if users and all(u.op_type == "Gather" and u.input[1] == inp.name and u.input[0] in inits for u in users):
            r1cs.tokens = {"input": inp.name, "T": int(np.prod(collect_input_dims(inp)))}
    if r1cs.tokens is not None and store is None:
        raise ValueError("a model with token ids needs the weight store (--theta-store)")
    if store is not None:
        T = r1cs.tokens["T"] if r1cs.tokens else None
        r1cs.params, bias = map_parameters(graph, store, T)
        r1cs.bias_of = {k: v[0] for k, v in bias.items()}
        for mm, (_, add) in bias.items():
            r1cs.pass_of[add.name] = mm_output(graph, mm)
        # Weights: every parameter checked against the store (round half to even of D_θ·w equals
        # the stored t), then replaced by t/D_θ, the model cm denotes.
        r1cs.weight_check = {}
        for iname, info in r1cs.params.items():
            a = numpy_helper.to_array(inits[iname])
            t = param_t(store, info, a.shape)
            mism = int(np.count_nonzero(round_half_even_scaled(a, store.f) != t))
            r1cs.weight_check[iname] = {"param": info["param"], "entries": int(a.size), "mismatches": mism}
            if mism:
                raise AssertionError(f"{iname} ({info['param']}): {mism} entries differ from the store's rounding")
    # The rows of y each LayerNorm must commit: all, or the rows a constant-index Gather selects.
    for n in graph.node:
        if n.op_type == "LayerNormalization":
            users = cons.get(n.output[0], [])
            rows = None
            if len(users) == 1 and users[0].op_type == "Gather" and users[0].input[1] in inits:
                idx = numpy_helper.to_array(inits[users[0].input[1]]).astype(np.int64).ravel()
                axis = next((a.i for a in users[0].attribute if a.name == "axis"), 0)
                if axis != 1:
                    raise NotImplementedError(f"{users[0].name}: a selection along axis {axis}")
                rows = [int(i) for i in idx]
                r1cs.ln_rows[n.name] = (rows, users[0].output[0])
            if rows is None:
                r1cs.ln_rows[n.name] = (None, n.output[0])

    shapes = {}
    for o in graph.output:
        shapes[o.name] = collect_input_dims(o)
    while len(graph.output) > 0:
        graph.output.pop()
    for vi in graph.value_info:
        shapes[vi.name] = collect_input_dims(vi)
    for init in graph.initializer:
        meta = R1CSNodeV2(r1cs)
        meta.is_var = False
        meta.in_wit = False
        meta.node = init
        meta.shape = collect_initialier_dims(init)
        meta.op = "Initializer"
        r1cs.nodes[init.name] = meta
    for inp in graph.input:
        meta = R1CSNodeV2(r1cs)
        meta.is_var = True
        meta.node = inp
        meta.shape = collect_input_dims(inp)
        if r1cs.tokens and inp.name == r1cs.tokens["input"]:
            meta.op = "V2Tokens"
            meta.in_wit = False
        else:
            meta.op = "Input"
            meta.in_wit = True
            r1cs.input_offsets[inp.name] = r1cs.num_pretermined_public_variables
            r1cs.num_pretermined_public_variables += int(np.prod(meta.shape))
        r1cs.nodes[inp.name] = meta

    for node in list(graph.node):
        inputs, outputs = node.input, node.output
        for inp in inputs:
            pred = r1cs.nodes.get(inp)
            for _ in outputs:
                pred.successors.append(node.name)
        op = node.op_type
        meta = R1CSNodeV2(r1cs)
        meta.node = node
        meta.op = op
        meta.shape = shapes[outputs[0]]
        intermediate = []
        if node.name in r1cs.pass_of:
            meta.op = "V2Pass"
            meta.is_var = True
            meta.in_wit = False
        elif op == "Gather" and nodes.is_constant_index_gather(r1cs, inputs):
            meta.op = "GatherSelect"
            meta.is_var = True
            meta.in_wit = False
        elif op == "Gather":
            if store is None or inputs[0] not in r1cs.params or not r1cs.tokens or inputs[1] != r1cs.tokens["input"]:
                raise NotImplementedError(f"{node.name}: a Gather that is not the embedding lookup")
            meta.op = "V2Lookup"
            meta.is_var = True
            meta.in_wit = True
        elif op == "MatMul":
            a, b = r1cs.nodes.get(inputs[0]), r1cs.nodes.get(inputs[1])
            meta.is_var = True
            meta.in_wit = True
            if not b.is_var:
                if store is None or inputs[1] not in r1cs.params:
                    raise NotImplementedError(f"{node.name}: a constant matrix factor that is no model parameter")
                meta.op = "V2WeightMatMul"
                if node.name in r1cs.bias_of:
                    meta.witness_outputs = [[n for n in graph.node if n.name in r1cs.pass_of and r1cs.pass_of[n.name] == outputs[0]][0].output[0]]
                if node.name == "/lm_head/MatMul":
                    r1cs.lm_head = node.name
            else:
                meta.op = "V2ProdMatMul"
                scaled = [n for n in graph.node if n.name in r1cs.pass_of and r1cs.pass_of[n.name] == outputs[0]]
                if scaled:
                    meta.witness_outputs = [scaled[0].output[0]]
        elif op == "Erf":
            _, intermediate = nodes.wire_erf(node, graph)
            meta.is_var = True
            meta.in_wit = False
        elif op in ("Add", "Sub"):
            l, r = r1cs.nodes.get(inputs[0]), r1cs.nodes.get(inputs[1])
            meta.is_var = l.is_var or r.is_var
            meta.in_wit = False
        elif op == "Identity":
            meta.is_var = r1cs.nodes.get(inputs[0]).is_var
            meta.in_wit = False
        elif op == "Mul":
            l, r = r1cs.nodes.get(inputs[0]), r1cs.nodes.get(inputs[1])
            meta.is_var = l.is_var or r.is_var
            meta.in_wit = l.is_var and r.is_var
        elif op == "Div":
            l, r = r1cs.nodes.get(inputs[0]), r1cs.nodes.get(inputs[1])
            if r.is_var:
                raise ValueError("Div by a variable")
            meta.is_var = l.is_var
            meta.in_wit = True
        elif op == "LayerNormalization":
            meta.is_var = True
            meta.in_wit = False
            _, intermediate = nodes.wire_layer_norm(node, graph)
        elif op == "Softmax":
            meta.is_var = True
            meta.in_wit = True
            _, intermediate = nodes.wire_softmax(node, graph, r1cs.softmax_masks.get(node.name))
        elif op == "Constant":
            pass
        elif op in ("Split", "Transpose", "Reshape", "Flatten"):
            meta.is_var = True
            meta.in_wit = False
        else:
            raise Exception(f"Unhandled node {node.op_type} (protocol v2)")
        for output in outputs:
            r1cs.nodes[output] = meta
        for inter in intermediate:
            append_graph_output(graph, inter.output[0])
        if op == "LayerNormalization":
            # y, committed by the rows γ·n = y − β: the LN's output, or the rows a Gather selects.
            append_graph_output(graph, r1cs.ln_rows[node.name][1], PRIMARY_LABEL)
        if meta.in_wit:
            for output in meta.witness_outputs or node.output:
                append_graph_output(graph, output, PRIMARY_LABEL)

    last = list(r1cs.nodes.values())[-1]
    if r1cs.tokens is None:
        # A micro-benchmark: its last output is public (`out`), as in v1. When the last node only
        # passes on a value another node committed (attn-32: the fused bias Add passes c_proj's
        # Ŷ), the executor lists that tensor twice, once as a witness output and once, through
        # an Identity, as the public one. When the last node lists its own output (softmax-32x32),
        # v1's behaviour stays: the output becomes public and the gadget allocates it so.
        last.var_type = VarType.PUBLIC
        r1cs.num_pretermined_public_variables += int(np.prod(last.shape))
        name_out = last.node.output[0]
        if not last.in_wit and any(o.name == name_out for o in graph.output):
            copy_name = f"{name_out}.public"
            graph.node.append(helper.make_node("Identity", [name_out], [copy_name], name=copy_name))
            name_out = copy_name
        append_graph_output(graph, name_out, PUBLIC_LABEL)
    elif last.node.name != r1cs.lm_head:
        raise NotImplementedError("a token model whose last node is not the LM head")

    model = convert_model_to_precision(model)
    if store is not None:
        # The executor computes with the weights cm denotes: t/D_θ, exact in float64.
        new_inits = []
        for init in list(model.graph.initializer):
            info = r1cs.params.get(init.name)
            if info is None:
                continue
            a = numpy_helper.to_array(init)
            t = param_t(store, info, a.shape)
            new_inits.append(numpy_helper.from_array(t.astype(np.float64) / float(2 ** store.f), init.name))
            model.graph.initializer.remove(init)
        model.graph.initializer.extend(new_inits)
    r1cs.original_model = original_model
    r1cs.primary_model = model
    r1cs.secondary_model = None
    return r1cs


def mm_output(graph, mm_name):
    return [n for n in graph.node if n.name == mm_name][0].output[0]


# ------------------------------------------------------------------------- node handlers
def single_vars(arr, what, allow_zero=False):
    """The executor indices of an array of single-PRIMARY-variable linear combinations, and their
    common coefficient. With `allow_zero`, constant-zero entries give −1 (masked entries)."""
    ex = np.empty(arr.shape, dtype=np.int64)
    coef = set()
    for idx in np.ndindex(arr.shape):
        lc = arr[idx]
        if allow_zero and isinstance(lc, LinearCombo) and lc.is_zero():
            ex[idx] = -1
            continue
        if not isinstance(lc, LinearCombo) or len(lc.terms) != 1 or lc.terms[0][1].var_type != VarType.PRIMARY:
            # A factor position the model fixes to a constant (or any non-variable
            # entry) needs an exact row or a support (docs/PROTOCOL.md §3.3). The compiler knows of one such case, the
            # masked attention weights, and refuses every other.
            raise AssertionError(f"{what}: factor entry {idx} is not a committed variable ({lc}); docs/PROTOCOL.md §3.3")
        c, v = lc.terms[0]
        coef.add(float(c))
        ex[idx] = v.idx
    return ex, coef


def g_numerator(c):
    """g = c, a dyadic constant of the model, as a numerator over D_c (exact, never a float
    product; docs/PROTOCOL.md §3.6.1)."""
    n = Fraction(c) * D_C
    if n.denominator != 1:
        raise AssertionError(f"g = {c} is not on the grid D_c")
    return int(n)


def constrain_initializer_v2(r1cs, rnode):
    name = rnode.node.name
    info = r1cs.params.get(name)
    if info is None:
        return nodes.constrain_initializer(r1cs, rnode)
    if info["kind"] == "matrix":
        rnode.output = None  # a product factor: read through its placement, never as values
        return
    shape = collect_initialier_dims(rnode.node)
    pos = param_positions(r1cs.cfg["store"], info, shape)
    out = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        out[idx] = r1cs.theta_lc(pos[idx])
    rnode.output = out


def constrain_lookup_v2(r1cs, rnode):
    """The embedding lookup: `onehot-rows(ids) (T × V) · wte (Θ, V × 768)`, g = 1, no bias."""
    T = r1cs.tokens["T"]
    V, D = 50257, 768
    shape = tuple(rnode.shape)
    assert int(np.prod(shape)) == T * D, shape
    base, ex = r1cs.alloc(shape, ("tm", T, D, ceil_log2(T)))
    r1cs.add_block(
        name=rnode.node.name, M=T, K=V, N=D,
        left={"kind": "public", "rule": "onehot-rows", "first": 0, "count": T, "stride": 0},
        right={"kind": "theta", "param": "wte.weight", "transposed": True},
        g=D_C, bias=None, out=ex.reshape(T, D),
    )
    out = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        out[idx] = LinearCombo.from_var(VarIdx(int(ex[idx]), VarType.PRIMARY))
    rnode.output = out


def constrain_weight_matmul_v2(r1cs, rnode):
    """A weight block: `X (W, token-minor) · W (Θ, two pieces)`, the bias in the rounding row,
    `g` the common coefficient of X's entries (0.5 for the MLP projection, which reads 0.5·m)."""
    a_name, w_name = rnode.node.input
    A = r1cs.get_output(r1cs.nodes[a_name])
    info = r1cs.params[w_name]
    K, N = collect_initialier_dims(r1cs.nodes[w_name].node)
    batch = tuple(A.shape[:-1])
    M = int(np.prod(batch))
    assert A.shape[-1] == K
    ex, coef = single_vars(A.reshape(M, K), rnode.node.name)
    if len(coef) != 1:
        raise AssertionError(f"{rnode.node.name}: the left factor's entries have several coefficients {coef}")
    g = g_numerator(coef.pop())
    r1cs.request_token_minor(ex)
    lm = rnode.node.name == r1cs.lm_head
    if lm:
        rule = ("dm", M, N, ceil_log2(N))  # decision-major logits (docs/PROTOCOL.md §3.10)
    else:
        rule = ("tm", M, N, ceil_log2(M))
    base, out = r1cs.alloc(batch + (N,), rule)
    r1cs.add_block(
        name=rnode.node.name, M=M, K=K, N=N,
        left={"kind": "w", "ex": ex},
        right={"kind": "theta", "param": info["param"], "transposed": info["transposed"]},
        g=g, bias=r1cs.bias_of.get(rnode.node.name), out=out.reshape(M, N),
        # The logits' placement as docs/FORMAT.md §13 writes it (decision-major, inner = col), also
        # for one decision, where a contiguous row piece would place them the same way.
        out_hint=[(0, M, 0, N, "col", ceil_log2(N))] if lm else None,
    )
    res = np.empty(batch + (N,), dtype=object)
    for idx in np.ndindex(res.shape):
        res[idx] = LinearCombo.from_var(VarIdx(int(out[idx]), VarType.PRIMARY))
    rnode.output = res
    if lm:
        # The compiler's duty (docs/PROTOCOL.md §3.11): decision p reads the logits of position
        # len(prompt) − 1 + p. The decision rows are the rows the constant-index Gather selects
        # from ln_f's output; the token the first decision claims is the one after its row.
        T = r1cs.tokens["T"]
        rows = next(r for r, o in r1cs.ln_rows.values() if r is not None and o == a_name)
        rows = [r % T for r in rows]
        if rows != [rows[0] + p for p in range(M)]:
            raise NotImplementedError(f"decision positions {rows}: not consecutive")
        first = rows[0] + 1
        if first + M < T:
            raise NotImplementedError(f"{T} fed tokens, but the prompt ({first}) and the reply ({M}) hold fewer")
        r1cs.n_prompt = first
        selected_logit(r1cs, out.reshape(M, N), first, rnode.op)


def selected_logit(r1cs, logits_ex, first, op):
    """The selected logit (docs/PROTOCOL.md §3.7, §3.10): M = 1, K = n_dec·V, N = n_dec; the left factor the
    logits read as 1 × K, one piece per decision; the right factor the public one-hot of the reply
    (onehot-cols, first = len(prompt), stride = V); u committed in W. The witness writer fills u
    from the committed logits (the executor does not list it).

    When the compile asks for the margin block (`cfg["margin"]`; docs/PROTOCOL.md
    §3.7): the margin values v (n_dec × V, token-minor) are allocated after u, as derived values
    the witness writer fills (`v = u − z − T·[k ≠ y] − R_w`). The rows are a descriptor: the export
    places them in the exact structure and writes no entry for them."""
    n_dec, V = logits_ex.shape
    r1cs.n_dec = n_dec
    base, u = r1cs.alloc((1, n_dec), ("seq", n_dec, 1))
    r1cs.derived.append({"kind": "selected-logit", "exec_start": int(base), "count": n_dec,
                         "logits_exec_start": int(logits_ex[0, 0]), "vocab": V})
    assert np.array_equal(logits_ex, logits_ex[0, 0] + np.arange(n_dec * V).reshape(n_dec, V))
    r1cs.add_block(
        name="selected-logit", M=1, K=n_dec * V, N=n_dec,
        left={"kind": "w", "ex": logits_ex.reshape(1, n_dec * V), "pieces_hint": [(0, 1, p * V, (p + 1) * V, "col", ceil_log2(V)) for p in range(n_dec)]},
        right={"kind": "public", "rule": "onehot-cols", "first": first, "count": n_dec, "stride": V},
        g=D_C, bias=None, out=u.reshape(1, n_dec),
    )
    if r1cs.cfg.get("margin"):
        cls, rule = classify(op, MARGIN_LABEL)
        if cls != 1:
            raise AssertionError(f"the margin rows of gadget {op} are not in EXACT_RULES: they must be exact (docs/PROTOCOL.md §3.7)")
        a = ceil_log2(n_dec)
        vbase, v = r1cs.alloc((n_dec, V), ("tm", n_dec, V, a))
        r1cs.derived.append({"kind": "margin", "exec_start": int(vbase), "count": n_dec * V, "n_dec": n_dec, "vocab": V,
                             "logits_exec_start": int(logits_ex[0, 0]), "u_exec_start": int(base)})
        r1cs.margin = {"n_dec": n_dec, "V": V, "p": len(r1cs.blocks) - 1, "logits_ex": logits_ex, "v_ex": v, "a": a, "rule": rule, "op": op}


def record_softmax(r1cs, rnode, n0):
    """Where the softmax output P sits (executor indices of the full tensor, masked entries
    included: they stay allocated and hold 0, docs/PROTOCOL.md §4.9), and its keep mask. P is laid out token-minor
    per head (docs/FORMAT.md §13: (h, i, k) at (h·T + k)·2^a + i), the left factor of A·V.

    The gadget's ten other tensors of the input's shape (t, the exponential's seven
    values, the roots, the indicators) are allocated in full by nodes/softmax.py, but their
    masked entries are in no row. Their layout rule drops them: the executor still computes them,
    and they are not committed (W positions only for the kept entries). The export checks that
    no explicit entry reads a dropped value."""
    from nodes import exp_approx
    out = rnode.output
    keep = r1cs.softmax_masks.get(rnode.node.name)
    shape = out.shape
    keep_full = np.ones(shape, bool) if keep is None else np.broadcast_to(keep, shape)
    flat = out.reshape(-1)
    i0 = next(i for i in range(flat.size) if not flat[i].is_zero())
    base = flat[i0].terms[0][1].idx - i0
    for i in range(flat.size):
        if keep_full.reshape(-1)[i]:
            assert flat[i].terms[0][1].idx == base + i and flat[i].terms[0][0] == 1
        else:
            assert flat[i].is_zero()
    r1cs.softmax_alloc[rnode.node.output[0]] = (base, keep_full)
    # nodes/softmax.py's allocation order, from the gadget's first primary variable n0: t,
    # exp_vars (NUM_VARS), maxes (one per row), roots, indicators, scale_factors (one per row), P
    # (primary unless it is the graph's public output, as in softmax-32x32).
    from nodes.softmax import _axis
    axis = _axis(rnode.node)
    assert axis in (-1, len(shape) - 1), f"{rnode.node.name}: a softmax over axis {axis}, not the last"
    S, it = flat.size, flat.size // shape[-1]
    nv = exp_approx.NUM_VARS
    ind_b = n0 + (nv + 2) * S + it
    scale_b = ind_b + S
    if flat[i0].terms[0][1].var_type == VarType.PRIMARY:
        assert base == scale_b + it, f"{rnode.node.name}: P at {base}, expected {scale_b + it}"
    # The executor sets ι = 1 at every kept entry
    # equal to its row's maximum, so a tied maximum gives Σι = 2 and the exact row `sum check`
    # fails. The witness writer keeps the first maximal kept entry of each row only (a derived rule
    # on the indicators' executor range, like the selected logit). nodes/softmax.py is shared with
    # v1 and stays as it is.
    r1cs.onehot_first.append({"kind": "onehot-first", "node": rnode.node.name, "exec_start": int(ind_b), "rows": int(it), "len": int(shape[-1])})
    if keep is None or len(shape) < 3:
        return
    *batch, M, K = shape
    H = int(np.prod(batch))
    assert it == H * M
    if r1cs.cfg.get("packed_tril"):
        # Packed attention (docs/PROTOCOL.md §3.5.4): P is a packed factor. Per head its kept entries go where the rule
        # dyadic-tril(M, K, 0, inner, 0, B_h) puts them, the heads back to back; the masked entries
        # get no W position. The scores this softmax reads get a supported rounding block.
        km = keep_full.reshape(H, M, K)
        if not all(np.array_equal(km[h], np.tril(np.ones((M, K), bool))) for h in range(H)):
            raise NotImplementedError(f"{rnode.node.name}: --packed-tril with a mask other than the causal one")
        r1cs.set_rule(base, flat.size, ("ptril", H, M, K, PACKED_INNER))
        r1cs.packed_p.add(base)
        pack_scores(r1cs, rnode, H, M, K)
    else:
        r1cs.set_rule(base, flat.size, ("htm", H, M, K, ceil_log2(M)))
    if not r1cs.cfg.get("drop_masked_softmax", True):
        return
    roots_b = ind_b - S
    maxes_b = roots_b - it
    exp_b = [maxes_b - (nv - i) * S for i in range(nv)]
    t_b = exp_b[0] - S
    mask = keep_full.reshape(-1).copy()
    for b in [t_b] + exp_b + [roots_b, ind_b]:
        r1cs.set_rule(b, S, ("keep", mask))
    r1cs.dropped_check.append((t_b, base + S))


def pack_scores(r1cs, rnode, H, M, K):
    """Packed attention (docs/PROTOCOL.md §3.6.2): the scores that a causally masked softmax reads become the output
    of supported rounding blocks. The softmax gadget puts the masked scores in no row
    (nodes/softmax.py: a masked entry is left out of every constraint), so with the support
    tril(0) they have no rounding row either and are not committed: their executor range is laid
    out by the rule dyadic-tril per head, and each head's block is marked. The product block
    `Q·Kᵀ` stays whole (docs/PROTOCOL.md §3.6.3). The export asserts that no explicit row and no factor
    reads a value that has no W position."""
    x = r1cs.get_output(r1cs.nodes[rnode.node.input[0]])
    flat = np.asarray(x, dtype=object).reshape(-1)
    ex = np.empty(flat.size, dtype=np.int64)
    for i, lc in enumerate(flat):
        terms = [(c, v) for c, v in lc.terms if c != 0]
        if len(terms) != 1 or terms[0][0] != 1 or terms[0][1].var_type != VarType.PRIMARY:
            raise NotImplementedError(f"{rnode.node.name}: --packed-tril needs the softmax input to be the scores themselves, not {lc}")
        ex[i] = terms[0][1].idx
    e0 = int(ex[0])
    if not np.array_equal(ex, e0 + np.arange(H * M * K, dtype=np.int64)):
        raise NotImplementedError(f"{rnode.node.name}: --packed-tril needs the scores in one executor range")
    size, rule = r1cs.rules.get(e0, (None, None))
    if size != H * M * K or rule is None or rule[0] != "seq":
        raise NotImplementedError(f"{rnode.node.name}: --packed-tril: the softmax input is not the output of H score blocks ({rule})")
    by_out = {int(b["out"][0, 0]): b for b in r1cs.blocks if b["out"].shape == (M, K) and b["left"]["kind"] == "w" and b["right"]["kind"] == "w"}
    exh = ex.reshape(H, M, K)
    for h in range(H):
        b = by_out.get(int(exh[h, 0, 0]))
        if b is None or not np.array_equal(b["out"], exh[h]) or b["bias"] is not None or b.get("round_support"):
            raise NotImplementedError(f"{rnode.node.name}: --packed-tril: head {h}'s scores are not one product block's rounding output")
        b["round_support"] = ("tril", 0)
    r1cs.rules[e0] = (size, ("ptril", H, M, K, PACKED_INNER))


def constrain_prod_matmul_v2(r1cs, rnode):
    """Activation × activation, one product block per head: `Q·Kᵀ` (g = 1/8) and `A·V` (g = 1, P
    with the support tril(0), or the a6 form's exact rows)."""
    a_name, b_name = rnode.node.input
    A = r1cs.get_output(r1cs.nodes[a_name])
    B = r1cs.get_output(r1cs.nodes[b_name])
    batch = tuple(A.shape[:-2])
    assert tuple(B.shape[:-2]) == batch
    M, K = A.shape[-2:]
    N = B.shape[-1]
    g = g_numerator(r1cs.scale_of.get(rnode.node.name, Fraction(1)))
    heads = list(np.ndindex(batch))
    H = len(heads)
    is_av = a_name in r1cs.softmax_alloc
    if is_av:
        # A·V's output goes straight into c_proj's window: (h, i, j) at (h·D + j)·2^a + i.
        rule = ("window", H, M, N, ceil_log2(M))
    else:
        rule = ("seq", H * M * N, 1 << ceil_log2(M))
    base, out = r1cs.alloc(batch + (M, N), rule)
    if not is_av and M != (1 << ceil_log2(M)):
        raise NotImplementedError("Q·Kᵀ with a token count that is not a power of two")
    res = np.empty(batch + (M, N), dtype=object)
    for h, hb in enumerate(heads):
        if is_av:
            pbase, keep = r1cs.softmax_alloc[a_name]
            kp = keep[hb]
            tril = np.tril(np.ones((M, K), bool))
            if not np.array_equal(kp, tril):
                raise NotImplementedError(f"{rnode.node.name}: a mask other than the causal one")
            flat_off = np.ravel_multi_index(hb + (0, 0), A.shape) if batch else 0
            exl = pbase + flat_off + np.arange(M * K, dtype=np.int64).reshape(M, K)
            exa, _ = single_vars(A[hb], rnode.node.name + " (P)", allow_zero=True)
            assert np.array_equal(exa[kp], exl[kp]) and np.all(exa[~kp] == -1)
            if pbase in r1cs.packed_p:
                # P is a packed factor (docs/PROTOCOL.md §3.5.4). Its support is the rule's set, it has
                # no masked position, and the a6 form's rows have nothing to force.
                left = {"kind": "w", "ex": exl, "packed": ("tril", 0), "masked": exl[~kp]}
            else:
                left = {"kind": "w", "ex": exl, "support": ("tril", 0), "masked": exl[~kp]}
                # The a6 form, staged in both exports' order and written only in the a6 form:
                # one exact row P[i,k]·1 = 0 per masked entry.
                for i, k in zip(*np.nonzero(~kp)):
                    rnode.append_labeled_constraint(LinearCombo.from_var(VarIdx(int(exl[i, k]), VarType.PRIMARY)), LinearCombo.one(), LinearCombo.zero(), "masked P (A6)")
        else:
            exa, ca = single_vars(A[hb], rnode.node.name + " (left)")
            assert ca == {1.0}, ca
            left = {"kind": "w", "ex": exa}
        exb, cb = single_vars(B[hb], rnode.node.name + " (right)")
        assert cb == {1.0}, cb
        r1cs.add_block(name=f"{rnode.node.name}[{h}]", M=M, K=K, N=N, left=left, right={"kind": "w", "ex": exb},
                       g=g, bias=None, out=out[hb])
        for i in range(M):
            for j in range(N):
                res[hb + (i, j)] = LinearCombo.from_var(VarIdx(int(out[hb + (i, j)]), VarType.PRIMARY))
    rnode.output = res


def constrain_layer_norm_v2(r1cs, rnode):
    """v1's LayerNorm gadget up to `n` (unchanged rows), then the output committed by
    `γ_d·n_td = y_td − β_d` with γ, β in Θ: y has no constant term, so it carries no float64 coefficient."""
    import ir
    inputs = rnode.node.input
    x = r1cs.nodes.get(inputs[0])
    axis = epsilon = None
    for attr in rnode.node.attribute:
        if attr.name == "axis":
            axis = attr.i
        elif attr.name == "epsilon":
            epsilon = attr.f
    x_output_symb = r1cs.get_output(x)
    x_output = r1cs.allocate_tensor(x_output_symb.shape)
    for idx in np.ndindex(x_output.shape):
        rnode.append_labeled_constraint(x_output_symb[idx], ir.LinearCombo.one(), x_output[idx], f"{rnode.node.name}_x_output_{idx}")
    axis = axis % x_output.ndim
    reduce_mean_shape = tuple(1 if i == axis else d for i, d in enumerate(x.shape))
    reduce_sum_x = np.empty(reduce_mean_shape, dtype=object)
    np.sum(x_output, axis=axis, keepdims=True, out=reduce_sum_x)
    reduce_mean_x_condensed = r1cs.allocate_tensor(reduce_sum_x.shape)
    for idx in np.ndindex(reduce_sum_x.shape):
        rnode.append_labeled_constraint(reduce_mean_x_condensed[idx], ir.LinearCombo.from_const(float(x_output.shape[axis])), reduce_sum_x[idx], f"{rnode.node.name}_reduce_mean_{idx}")
    centered = np.empty(x.shape, dtype=object)
    np.subtract(x_output, reduce_mean_x_condensed, out=centered, casting="unsafe")
    centered_squared = r1cs.allocate_tensor(centered.shape)
    for idx in np.ndindex(centered.shape):
        rnode.append_labeled_constraint(centered[idx], centered[idx], centered_squared[idx], f"{rnode.node.name}_centered_squared_{idx}")
    reduce_mean_variance = np.sum(centered_squared, axis=axis, keepdims=True) + ir.LinearCombo.from_const(epsilon * centered_squared.shape[axis])
    reduce_mean_var_sqrt = r1cs.allocate_tensor(reduce_mean_variance.shape)
    for idx in np.ndindex(reduce_mean_variance.shape):
        rnode.append_labeled_constraint(reduce_mean_var_sqrt[idx], reduce_mean_var_sqrt[idx] * centered_squared.shape[axis], reduce_mean_variance[idx], f"{rnode.node.name}_reduce_mean_var_sqrt_{idx}")
    inv_std = r1cs.allocate_tensor(reduce_mean_var_sqrt.shape)
    for idx in np.ndindex(reduce_mean_var_sqrt.shape):
        rnode.append_labeled_constraint(reduce_mean_var_sqrt[idx], inv_std[idx], ir.LinearCombo.one(), f"{rnode.node.name}_inv_std_{idx}")
    broadcasted_inv_std = np.broadcast_to(inv_std, centered.shape)
    normalized = r1cs.allocate_tensor(centered.shape)
    for idx in np.ndindex(centered.shape):
        rnode.append_labeled_constraint(centered[idx], broadcasted_inv_std[idx], normalized[idx], f"{rnode.node.name}_normalized_{idx}")
    root_std = r1cs.allocate_tensor(reduce_mean_var_sqrt.shape)
    for idx in np.ndindex(reduce_mean_var_sqrt.shape):
        rnode.append_labeled_constraint(root_std[idx], root_std[idx], reduce_mean_var_sqrt[idx], f"{rnode.node.name}_positive_root_{idx}")
    # The output y = γ·n + β, committed: the rows γ_d·n_td = y_td − β_d.
    gamma = r1cs.get_output(r1cs.nodes.get(inputs[1]))
    beta = r1cs.get_output(r1cs.nodes.get(inputs[2]))
    if axis != x_output.ndim - 1 or x_output.shape[0] != 1:
        raise NotImplementedError("LayerNorm over an axis other than the last, or a batch")
    T, D = x_output.shape[1], x_output.shape[2]
    rows, _ = r1cs.ln_rows[rnode.node.name]
    sel = list(range(T)) if rows is None else rows
    R = len(sel)
    base, y = r1cs.alloc((1, R, D), ("tm", R, D, ceil_log2(R)))
    out = np.empty(x_output.shape, dtype=object)
    for r, t in enumerate(sel):
        for d in range(D):
            yv = LinearCombo.from_var(VarIdx(int(y[0, r, d]), VarType.PRIMARY))
            g_lc = gamma[d] if isinstance(gamma[d], LinearCombo) else ir.LinearCombo.from_const(float(gamma[d]))
            b_lc = beta[d] if isinstance(beta[d], LinearCombo) else ir.LinearCombo.from_const(float(beta[d]))
            rnode.append_labeled_constraint(g_lc, normalized[0, t, d], yv - b_lc, f"{rnode.node.name}_output_{(0, t, d)}")
            out[0, t, d] = yv
    rnode.output = out
