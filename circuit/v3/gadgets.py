"""GPT-2's five gadgets, each on one element: the functions of `nodes/` and `v2/compiler.py`, called
as the compiler calls them. The names of a gadget's own tensors are the executor's, after the
node's name.
"""
from dataclasses import replace
from functools import reduce
from operator import add

import numpy as np

import nodes
from v2.compiler import constrain_layer_norm_v2

from .probe import Probe

EXP = tuple(f".exp.{x}" for x in ("t2", "y0", "y1", "y2", "yr0", "sq0", "sq1"))


def softmax():
    """One query with one kept key."""
    p = Probe()
    own = (".input_minux_max", *EXP, ".reduce_max", ".sqrt_max_minus_inputs", ".is_max", ".reduce_sum", "_output_0")
    return p.run("Softmax", nodes.constrain_softmax, [p.var("scores", (1, 1, 1, 1))], own, axis=-1)


def layer_norm(in_theta, d_model, epsilon):
    """One token at the real width (the coefficients contain it). `in_theta`: for each term of the
    input, whether it is a parameter. Returns the body and the output row as two elements with
    the same operands: the terms, γ, β, the gadget's tensors, y last."""
    p = Probe(d_model)
    x = reduce(add, [p.var(f"x{k}", (1, 1, d_model), theta) for k, theta in enumerate(in_theta)])
    gamma, beta = p.var("gamma", (d_model,), True), p.var("beta", (d_model,), True)
    own = (".identity", ".reduce_mean", ".squared", ".std", ".inv_std", ".normalized", ".sqrt_std", "_output_0")
    e = p.run("LayerNormalization", constrain_layer_norm_v2, [x, gamma, beta], own, axis=-1, epsilon=epsilon)
    assert e.rows[-1].name == "output"
    return replace(e, rows=e.rows[:-1]), replace(e, rows=e.rows[-1:])


def div(c):
    p = Probe()
    return p.run("Div", nodes.constrain_div, [p.var("x", (1,)), np.array([c])], ("_output_0",))


def erf():
    p = Probe()
    own = (".z2", ".z3", ".b", ".tau", ".s", ".tau_c", ".r", *EXP, ".pi", ".sigma")
    return p.run("Erf", nodes.constrain_erf, [p.var("z", (1,))], own)


def mul():
    """x · (erf + 1), with erf = 2σ − 1 as `constrain_erf` returns it."""
    p = Probe()
    x, sigma = p.var("x", (1,)), p.var("sigma", (1,))
    return p.run("Mul", nodes.constrain_mul, [x, (sigma * 2 + (-1.0)) + 1.0], ("_output_0",))
