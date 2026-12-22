import numpy as np
from onnx import helper, numpy_helper

import ir
from eval import INFERENCE_TYPE

from . import exp_approx

# e^t is evaluated with the half-line rational approximation in exp_approx.py (max error 1.1e-7 on
# all of t <= 0). The degree [3/3] fit used before was accurate only on about [-10, 0] and became
# negative below t = -9.87.

MASK_PENALTY = 1e9  # witness generation only: excludes masked entries from the max

# Optional, off by default: make the normalization row "scale factor sum" exact.
# The witness generator then rounds each e^t to the witness grid 2^-EXACT_SUM_BITS (round half to
# even) before anything uses it, and that rounded value is the committed e^t (the last squaring's
# variable). Z = sum of the rounded terms is then exact in binary128 (at most 32 terms below 1.1 on
# the 2^-75 grid need about 81 bits of the 113), so trunc(Z * 2^75) = sum of the committed e's and
# the row's honest residual is 0. Only the witness changes: A, B, C are the same matrices. The row
# is exact for D = 2^EXACT_SUM_BITS and the witness grid of the export; a coarser witness grid
# re-rounds each value separately and breaks it.
EXACT_SUM = False
EXACT_SUM_BITS = 75


def _axis(node):
    for attr in node.attribute:
        if attr.name == "axis":
            return attr.i
    raise Exception("Softmax node is missing the 'axis' attribute.")


def detect_causal_masks(graph):
    """Find constant masks added right before a Softmax: GPT-2's causal mask, stored as -inf or as the
    -10 of a preprocessed export.

    Returns {Softmax node name: keep}, where keep is a boolean array (True = attended) broadcastable
    to the Softmax input. The masked entries of each mask constant are then set to 0, so the Softmax
    receives the raw scores and its gadget leaves masked entries out exactly.
    """
    inits = {i.name: i for i in graph.initializer}
    producers = {o: n for n in graph.node for o in n.output}
    masks, keeps = {}, {}
    for s in graph.node:
        if s.op_type != "Softmax":
            continue
        add = producers.get(s.input[0])
        if add is None or add.op_type != "Add":
            continue
        for operand in add.input:
            if operand not in inits:
                continue
            if operand not in keeps:
                m = numpy_helper.to_array(inits[operand])
                masked = np.isneginf(m) | (m <= -9.99)
                keeps[operand] = ~masked if masked.any() and np.all((m == 0) | masked) else None
            if keeps[operand] is not None:
                masks[s.name] = keeps[operand]
                break
    for name, keep in keeps.items():
        if keep is not None:
            m = numpy_helper.to_array(inits[name])
            inits[name].CopyFrom(numpy_helper.from_array(np.zeros_like(m), name))
    return masks


def wire_softmax(node, graph, keep=None):
    axis = _axis(node)
    name, x, output_id = node.name, node.input[0], node.output[0]
    new_nodes = []

    def add(op, inputs, out, **attrs):
        n = helper.make_node(op, inputs, [out], name=out, **attrs)
        new_nodes.append(n)
        return n

    def const(cname, value):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=np.float64), cname))
        return cname

    def masked(op, inputs, out, **attrs):  # op(...) * keep: masked entries become exactly 0
        if keep is None:
            return add(op, inputs, out, **attrs)
        raw = add(op, inputs, f"{out}_all", **attrs)
        return add("Mul", [raw.output[0], kept], out)

    axes = f"{name}.axes_const"
    add("Constant", [], axes, value=numpy_helper.from_array(np.array([axis], dtype=np.int64), name=axes))
    x_for_max = x
    if keep is not None:
        kept = const(f"{name}.keep", keep.astype(np.float64))
        penalty = const(f"{name}.mask_penalty", (keep.astype(np.float64) - 1.0) * MASK_PENALTY)
        x_for_max = add("Add", [x, penalty], f"{name}.x_for_max").output[0]
    reduce_max = add("ReduceMax", [x_for_max, axes], f"{name}.reduce_max", keepdims=1)
    max_mask = add("Equal", [x, reduce_max.output[0]], f"{name}.max_mask")
    is_max = masked("Cast", [max_mask.output[0]], f"{name}.is_max", to=INFERENCE_TYPE)
    diff = masked("Sub", [x, reduce_max.output[0]], f"{name}.input_minux_max")
    max_minus_input = masked("Sub", [reduce_max.output[0], x], f"{name}.max_minus_input")
    roots = add("Sqrt", [max_minus_input.output[0]], f"{name}.sqrt_max_minus_inputs")
    exp_nodes, exp_witness, e_name = exp_approx.wire(graph, f"{name}.exp", diff.output[0])
    new_nodes.extend(exp_nodes)
    if EXACT_SUM:
        # e <- round(e * 2^bits) * 2^-bits, and that node replaces the last squaring as e's witness.
        assert exp_witness[-1].output[0] == e_name
        up = add("Mul", [e_name, const(f"{name}.sum_grid_up", 2.0 ** EXACT_SUM_BITS)], f"{name}.exp_up").output[0]
        rnd = add("Round", [up], f"{name}.exp_round").output[0]
        e_node = add("Mul", [rnd, const(f"{name}.sum_grid_down", 2.0 ** -EXACT_SUM_BITS)], f"{name}.exp_on_grid")
        exp_witness = exp_witness[:-1] + [e_node]
        e_name = e_node.output[0]
    if keep is not None:
        e_name = add("Mul", [e_name, kept], f"{name}.exp_kept").output[0]
    reduce_sum = add("ReduceSum", [e_name, axes], f"{name}.reduce_sum", keepdims=1)
    output_node = helper.make_node("Div", [e_name, reduce_sum.output[0]], [output_id], name=name)
    new_nodes.append(output_node)

    graph.node.remove(node)
    graph.node.extend(new_nodes)
    # Witness variables, in the order constrain_softmax allocates them.
    witness_nodes = [diff] + exp_witness + [reduce_max, roots, is_max, reduce_sum]
    return output_node, witness_nodes


def constrain_softmax(r1cs, rnode):
    axis = _axis(rnode.node)
    if axis < 0:
        axis += len(rnode.shape)
    input_linmap, linmap_output = r1cs.get_node(rnode.node.input[0])
    if not input_linmap.is_var:
        raise Exception("expected variable input, constant not implemented")
    in_dims = tuple(input_linmap.shape)
    iterating_shape = tuple(1 if i == axis else d for i, d in enumerate(in_dims))
    keep = r1cs.softmax_masks.get(rnode.node.name)
    keep_full = np.ones(in_dims, bool) if keep is None else np.broadcast_to(keep, in_dims)

    # Variables, in the order of the witness nodes listed by wire_softmax. Variables at masked
    # entries are allocated (the witness layout is unchanged) but appear in no constraint.
    normalized_input = r1cs.allocate_tensor(in_dims, virtual=True)
    exp_vars = [r1cs.allocate_tensor(in_dims, virtual=True) for _ in range(exp_approx.NUM_VARS)]
    maxes = r1cs.allocate_tensor(iterating_shape)
    roots = r1cs.allocate_tensor(in_dims, virtual=True)
    indicators = r1cs.allocate_tensor(in_dims, virtual=True)
    scale_factors = r1cs.allocate_tensor(iterating_shape)
    approx_softmax = r1cs.allocate_tensor(in_dims, virtual=True, var_type=rnode.var_type)

    one, zero = ir.LinearCombo.one(), ir.LinearCombo.zero()
    for it_coords in np.ndindex(iterating_shape):
        idx = tuple(slice(None) if i == axis else c for i, c in enumerate(it_coords))
        xs = np.atleast_1d(linmap_output[idx])
        kept = np.atleast_1d(keep_full[idx])
        ts = list(normalized_input[idx].iter_values())
        evs = [list(v[idx].iter_values()) for v in exp_vars]
        rs = list(roots[idx].iter_values())
        inds = list(indicators[idx].iter_values())
        outs = list(approx_softmax[idx].iter_values())
        max_val, scale = maxes[it_coords], scale_factors[it_coords]
        scale_sum, ind_sum = zero, zero
        for k, x in enumerate(xs):
            if not kept[k]:
                continue  # masked: weight exactly 0, left out of the max and the normalizer
            # The approximation is evaluated on t, which must equal x - max.
            rnode.append_labeled_constraint(ts[k], one, x - max_val, "softmax input link")
            e = exp_approx.constrain(rnode, ts[k], evs[0][k], [ev[k] for ev in evs[1:]], "softmax exp")
            # max >= x (square root of max - x), and x = max where the indicator is 1.
            rnode.append_labeled_constraint(rs[k], rs[k], max_val - x, "max check0")
            rnode.append_labeled_constraint(x - max_val, inds[k], zero, "max check1")
            rnode.append_labeled_constraint(inds[k], inds[k] - one, zero, "max check2")
            ind_sum = ind_sum + inds[k]
            scale_sum = scale_sum + e
            # scale * softmax = e^t
            rnode.append_labeled_constraint(scale, outs[k], e, "scale check")
        rnode.append_labeled_constraint(scale, one, scale_sum, "scale factor sum")
        rnode.append_labeled_constraint(ind_sum, one, one, "sum check")
        r1cs.process_constrained_node(rnode)
    output = approx_softmax.materialize()
    for pos in zip(*np.nonzero(~keep_full)):
        output[pos] = ir.LinearCombo.zero()
    rnode.output = output
