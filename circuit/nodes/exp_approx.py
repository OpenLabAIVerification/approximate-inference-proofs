"""Rational approximation of e^t on the whole half-line t <= 0.

Near-minimax degree [7/7] approximation on (-inf, 0], with max |R(t) - e^t| = 1.09e-7 (the best
possible for this degree is about 1.09e-7). Written in partial-fraction form:

    R(t) = R_INF + sum_j (ALPHA_j t + BETA_j) / (t^2 + GAMMA_j t + DELTA_j) + sum_k C_k / (t - P_k)

Encoding: one product constraint t2 = t * t, then one division constraint per term,
y_j * (t2 + GAMMA_j t + DELTA_j) = ALPHA_j t + BETA_j and y_k * (t - P_k) = C_k. For t <= 0 every
quadratic denominator is >= 11.6 and every linear one has magnitude >= 2.94, so each constraint
determines its variable to within eps / 2.94. No witness value is larger than t^2.

The approximation replaces the degree [3/3] fit used before, which was accurate only on about
[-10, 0] and negative below t = -9.87 (tending to -0.033).

ARGUMENT REDUCTION (K). The rational is evaluated at t / 2^K and the result squared K times, using
e^t = (e^{t/2^K})^(2^K). This matters because an honest prover must round each division witness onto
the 2^-SCALE_FACTOR_BITS grid, and the residual that rounding leaves on the row is |denominator| *
2^-(bits+1): the error a division row contributes is PROPORTIONAL TO ITS DENOMINATOR. Reduction
divides every denominator by 4^K at a cost of K product rows, whose own values lie in (0, 1] and so
contribute only 2^-(bits+1) each. The price is accuracy: squaring multiplies the relative error by
2^K, so max |R - e^t| goes 1.09e-7 -> 2.15e-7 (K=1) -> 4.29e-7 (K=2). It also removes the negative
tail, since an even power cannot be negative: min R goes from -1.09e-7 to +6.9e-46 at K=2.
"""
import numpy as np
from onnx import helper, numpy_helper

import ir

R_INF = -1.09271459661413e-07
PAIRS = [  # (alpha, beta, gamma, delta)
    (0.07982586614949123, 0.9924732332386556, 5.144144896506898, 62.60845267503902),
    (-1.812451044522804, -5.804786216757142, -1.5213393796979282, 24.052002831595875),
    (8.941133110722108, -14.20885741802024, -4.851868758954534, 11.61498483873514),
]
REALS = [  # (c, p), p > 0
    (-7.208645303289114, 2.9437309834099366),
]
K = 2  # argument halvings (see ARGUMENT REDUCTION above); K = 0 is the plain rational
NUM_TERMS = len(PAIRS) + len(REALS)
NUM_VARS = 1 + NUM_TERMS + K  # t2, one variable per term, one per squaring
SCALE = 2.0 ** -K


def _const(graph, name, value):
    graph.initializer.append(numpy_helper.from_array(np.array(value, dtype=np.float64), name))
    return name


def wire(graph, prefix, t_name):
    """Witness nodes computing R(t) for the tensor t_name.

    Returns (nodes, witness_nodes, e_name): all new nodes in evaluation order, the nodes whose
    outputs are witness variables (t2, then one per term, then one per squaring, in the order
    constrain() expects), and the tensor holding the approximation of e^t.
    """
    nodes, witness = [], []

    def node(op, inputs, out, is_witness=False):
        n = helper.make_node(op, inputs, [out], name=out)
        nodes.append(n)
        if is_witness:
            witness.append(n)
        return out

    # The rational is evaluated at the reduced argument tr = t / 2^K.
    tr = t_name if K == 0 else node("Mul", [t_name, _const(graph, f"{prefix}.scale", SCALE)], f"{prefix}.tr")
    t2 = node("Mul", [tr, tr], f"{prefix}.t2", True)
    terms = []
    for j, (alpha, beta, gamma, delta) in enumerate(PAIRS):
        den = node("Add", [node("Add", [t2, node("Mul", [tr, _const(graph, f"{prefix}.g{j}", gamma)], f"{prefix}.gt{j}")], f"{prefix}.d0{j}"),
                           _const(graph, f"{prefix}.d{j}", delta)], f"{prefix}.den{j}")
        num = node("Add", [node("Mul", [tr, _const(graph, f"{prefix}.a{j}", alpha)], f"{prefix}.at{j}"),
                           _const(graph, f"{prefix}.b{j}", beta)], f"{prefix}.num{j}")
        rec = node("Reciprocal", [den], f"{prefix}.rden{j}")
        terms.append(node("Mul", [num, rec], f"{prefix}.y{j}", True))
    for k, (c, p) in enumerate(REALS):
        shifted = node("Sub", [tr, _const(graph, f"{prefix}.p{k}", p)], f"{prefix}.tp{k}")
        rec = node("Reciprocal", [shifted], f"{prefix}.rtp{k}")
        terms.append(node("Mul", [rec, _const(graph, f"{prefix}.c{k}", c)], f"{prefix}.yr{k}", True))
    acc = _const(graph, f"{prefix}.rinf", R_INF)
    for j, term in enumerate(terms):
        acc = node("Add", [acc, term], f"{prefix}.e{j}")
    # Undo the reduction: K squarings, each a product row whose value is in (0, 1].
    for i in range(K):
        acc = node("Mul", [acc, acc], f"{prefix}.sq{i}", True)
    return nodes, witness, acc


def constrain(rnode, t, t2, ys, label="exp"):
    """Constraints for the approximation of e^t, given the linear combination t and the variables
    t2 and ys (one per term in the order of PAIRS then REALS, then one per squaring). Returns the
    approximation as a linear combination."""
    tr = t if K == 0 else t * SCALE
    rnode.append_labeled_constraint(tr, tr, t2, f"{label}: t2 = tr * tr")
    e = ir.LinearCombo.from_const(R_INF)
    for (alpha, beta, gamma, delta), y in zip(PAIRS, ys):
        den = t2 + tr * gamma + delta
        num = tr * alpha + beta
        rnode.append_labeled_constraint(y, den, num, f"{label}: quadratic term")
        e = e + y
    for (c, p), y in zip(REALS, ys[len(PAIRS):NUM_TERMS]):
        rnode.append_labeled_constraint(y, tr + (-p), ir.LinearCombo.from_const(c), f"{label}: linear term")
        e = e + y
    for sq in ys[NUM_TERMS:]:
        rnode.append_labeled_constraint(e, e, sq, f"{label}: squaring")
        e = sq
    return e
