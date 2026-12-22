import math

import numpy as np
from onnx import helper, numpy_helper

import ir
from eval import INFERENCE_TYPE

from . import exp_approx

# erf(z) is evaluated as tanh((2/sqrt(pi)) (z + 2*0.044715 z^3)) = 2 sigma(v) - 1 with
# v = A z + B z^3. This is the approximation behind GPT-2's own activation: inside the exported
# GELU, x * 0.5 * (1 + erf(x / sqrt(2))), it gives exactly
# gelu_new(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))). As a stand-alone erf its error is
# at most 3.6e-4. The clamp(z, -1, 1) used before was off by up to 0.16 (0.11 in GELU).
#
# sigma(v) = (b + (1 - b) w) / (1 + w), where w = e^-|v| comes from the half-line exponential in
# exp_approx.py and b = [v >= 0], |v| come from the comparison gadget of section 5:
# b (1 - b) = 0, (2b - 1) v = tau, s * s = tau.
#
# SATURATION. v = A z + B z^3 grows like z^3, so GPT-2's largest GELU inputs (|x| ~ 63, i.e.
# |z| ~ 45) give |v| ~ 1.8e4 and exp denominators ~ (v/2^K)^2 ~ 1e8. An honest prover rounds each
# division witness onto the 2^-SCALE_FACTOR_BITS grid, leaving |denominator| * 2^-(bits+1) of
# residual on that row, so the honest constraint error grew like |x|^6 -- unbounded in the input,
# and the reason the patched GELU reported ||E||_2 = 6.2e-16 against 1.5e-20 for the clamp it
# replaced. But tanh saturates: |tanh(v) - sign(v)| < 2 e^-V0 = 1.9e-13 for |v| >= V0 = 30, which is
# nine orders below this gadget's own 3.6e-4 error as an erf. So the rational is evaluated at
# min(|v|, V0), which caps every denominator at ~1e2 REGARDLESS OF THE INPUT.
#
# The clamp is two rows, with tau_c = min(tau, V0) as the variable and no boolean selector:
#     (tau_c - V0) (tau - tau_c) = 0   pins tau_c to tau or to V0
#     r * r = tau + V0 - 2 tau_c       forces tau_c <= (tau + V0) / 2, which picks the right one
# (tau > V0 rules out tau_c = tau, tau < V0 rules out tau_c = V0, and at tau = V0 they agree).
# Both rows are exact for an honest prover: one factor of the first is zero on the grid, and the
# second only rounds r. Where the branches meet the second row is degenerate, but that is exactly
# where the clamped function is flat (d w / d tau_c = -w = -e^-V0), so the slack buys nothing.
#
# tau_c must be a VARIABLE, not the linear combination (tau + V0 - m) / 2 that an |tau - V0| gadget
# would give. A linear combination carrying a constant term is multiplied by this file's and
# exp_approx's coefficients when the rows are built, and the compiler does that in Python floats:
# a constant V0 = 30 turns into 30 * ALPHA, whose float64 rounding (~3.5e-15) lands on the division
# rows, 7 orders above the 2^-76 the honest prover would otherwise leave. Keeping materialized
# values free of constant terms keeps every coefficient in these gadgets exactly representable.
A = 4.0 / math.sqrt(math.pi)
B = A * 2 * 0.044715
V0 = 30.0  # saturation threshold on |v| (see SATURATION above)


def wire_erf(node, graph):
    name, z, output_name = node.name, node.input[0], node.output[0]
    new_nodes, witness = [], []

    def add(op, inputs, out, is_witness=False, **attrs):
        n = helper.make_node(op, inputs, [out], name=out, **attrs)
        new_nodes.append(n)
        if is_witness:
            witness.append(n)
        return out

    def const(cname, value):
        graph.initializer.append(numpy_helper.from_array(np.array(value, dtype=np.float64), cname))
        return cname

    one = const(f"{name}.one", 1.0)
    two = const(f"{name}.two", 2.0)
    minus_one = const(f"{name}.minus_one", -1.0)
    z2 = add("Mul", [z, z], f"{name}.z2", True)
    z3 = add("Mul", [z2, z], f"{name}.z3", True)
    v = add("Add", [add("Mul", [z, const(f"{name}.A", A)], f"{name}.az"),
                    add("Mul", [z3, const(f"{name}.B", B)], f"{name}.bz3")], f"{name}.v")
    gt = add("Greater", [v, const(f"{name}.zero", 0.0)], f"{name}.gt")
    b = add("Cast", [gt], f"{name}.b", True, to=INFERENCE_TYPE)
    sign = add("Sub", [add("Mul", [b, two], f"{name}.twob"), one], f"{name}.sign")
    tau = add("Mul", [sign, v], f"{name}.tau", True)
    add("Sqrt", [tau], f"{name}.s", True)
    # Saturate tau at V0, so the exponential never sees a large argument. tau_c and r are the
    # witness variables; the comparison is only how the honest prover picks the branch. The
    # selection is written cf * V0 + (1 - cf) * tau rather than tau + cf * (V0 - tau) so that
    # tau_c comes out as EXACTLY tau or EXACTLY V0, which is what makes the first row exact.
    v0 = const(f"{name}.v0", V0)
    gt_c = add("Greater", [tau, v0], f"{name}.gt_c")
    cf = add("Cast", [gt_c], f"{name}.cf", to=INFERENCE_TYPE)
    tau_c = add("Add", [add("Mul", [cf, v0], f"{name}.cv0"),
                        add("Mul", [add("Sub", [one, cf], f"{name}.ncf"), tau], f"{name}.ntau")],
                f"{name}.tau_c", True)
    add("Sqrt", [add("Sub", [add("Add", [tau, v0], f"{name}.tau_plus_v0"),
                             add("Mul", [tau_c, two], f"{name}.two_tau_c")], f"{name}.r2")],
        f"{name}.r", True)
    neg_tau = add("Mul", [tau_c, minus_one], f"{name}.neg_tau")
    exp_nodes, exp_witness, w = exp_approx.wire(graph, f"{name}.exp", neg_tau)
    new_nodes.extend(exp_nodes)
    witness.extend(exp_witness)
    pi = add("Mul", [b, w], f"{name}.pi", True)
    num = add("Sub", [add("Add", [b, w], f"{name}.b_plus_w"), pi], f"{name}.sigma_num")
    den = add("Reciprocal", [add("Add", [one, w], f"{name}.one_plus_w")], f"{name}.sigma_rden")
    sigma = add("Mul", [num, den], f"{name}.sigma", True)
    output_node = helper.make_node(
        "Sub", [add("Mul", [sigma, const(f"{name}.two_out", 2.0)], f"{name}.two_sigma"), one],
        [output_name], name=name,
    )
    new_nodes.append(output_node)

    graph.node.remove(node)
    graph.node.extend(new_nodes)
    # Witness variables, in the order constrain_erf allocates them.
    return output_node, witness


def constrain_erf(r1cs, rnode):
    inp = r1cs.nodes.get(rnode.node.input[0])
    if not inp.is_var:
        raise Exception("Input to erf must be a variable")
    dims = rnode.shape
    # Variables, in the order of the witness nodes listed by wire_erf.
    z2, z3, b, tau, s = (r1cs.allocate_tensor(dims, virtual=True) for _ in range(5))
    tau_c, r = (r1cs.allocate_tensor(dims, virtual=True) for _ in range(2))
    exp_vars = [r1cs.allocate_tensor(dims, virtual=True) for _ in range(exp_approx.NUM_VARS)]
    pi, sigma = (r1cs.allocate_tensor(dims, virtual=True) for _ in range(2))

    one, zero = ir.LinearCombo.one(), ir.LinearCombo.zero()
    res = np.empty(dims, dtype=object)
    for count, idx in enumerate(np.ndindex(dims)):
        z = inp.output[idx]
        z2_, z3_, b_, tau_, s_ = z2[idx], z3[idx], b[idx], tau[idx], s[idx]
        rnode.append_labeled_constraint(z, z, z2_, "erf: z2 = z * z")
        rnode.append_labeled_constraint(z2_, z, z3_, "erf: z3 = z2 * z")
        v = z * A + z3_ * B
        # Comparison gadget: b = [v >= 0] and tau = |v|.
        rnode.append_labeled_constraint(b_, one - b_, zero, "erf: b is 0 or 1")
        rnode.append_labeled_constraint(b_ * 2 + (-1.0), v, tau_, "erf: (2b - 1) v = tau")
        rnode.append_labeled_constraint(s_, s_, tau_, "erf: s * s = tau")
        # Saturation: tau_c = min(tau, V0).
        tc_, r_ = tau_c[idx], r[idx]
        rnode.append_labeled_constraint(tc_ + (-V0), tau_ - tc_, zero, "erf: tau_c is tau or V0")
        rnode.append_labeled_constraint(r_, r_, tau_ + V0 - tc_ * 2, "erf: r * r = tau + V0 - 2 tau_c")
        # w = e^-tau_c
        w = exp_approx.constrain(rnode, tc_ * -1.0, exp_vars[0][idx], [ev[idx] for ev in exp_vars[1:]], "erf exp")
        # sigma (1 + w) = b + (1 - b) w, with pi = b w
        rnode.append_labeled_constraint(b_, w, pi[idx], "erf: pi = b * w")
        rnode.append_labeled_constraint(sigma[idx], one + w, b_ + w - pi[idx], "erf: sigma")
        res[idx] = sigma[idx] * 2 + (-1.0)
        if count % 10000 == 9999:
            r1cs.process_constrained_node(rnode)
    rnode.output = res
