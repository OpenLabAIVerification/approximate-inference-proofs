"""The executor's model: the graph step of the v2 compiler, without its constraints. It needs the
weights; the instance does not.
"""
import onnx
import numpy as np
from onnx import TensorProto, helper, numpy_helper

from v2.compiler import get_r1cs_v2

WPE, ROWS = "onnx::Add_1443", "onnx::Gather_1439"  # the position embedding; the rows the LM head reads


def wpe(store, T):
    """Its first T rows as the commitment denotes them, t/D_θ in float64."""
    offset, n = store.vector("wpe.weight")
    return store.t_at(np.arange(offset, offset + T * 768)).reshape(T, 768) / 2.0**store.f


def resized(path, store, n_prompt, n_dec):
    """GPT-2's float32 graph (torch's export, at any length) for T = n_prompt + n_dec fed tokens, the LM
    head reading the decision rows. The length sits in five initializers and the shapes."""
    T = n_prompt + n_dec
    model = onnx.load(str(path))
    g = model.graph
    rows = wpe(store, T)
    # A float32 weight rounded to D_θ = 2^32 is a float32: exact from 2^−8 up, below 2^24 units under it.
    assert np.array_equal(rows.astype(np.float32), rows), "wpe: a stored weight is no float32"
    new = {
        WPE: rows.astype(np.float32),
        "/h.0/attn/Constant_1_output_0": np.array([1, T, 12, 64], dtype=np.int64),
        "/h.0/attn/Constant_13_output_0": np.array([1, T, 768], dtype=np.int64),
        "/h.0/attn/Where_output_0": np.where(np.tri(T, dtype=bool), 0, -10).astype(np.float32),
        ROWS: np.arange(n_prompt - 1, T - 1, dtype=np.int64),
    }
    for init in g.initializer:
        if init.name in new:
            old, a = numpy_helper.to_array(init), new.pop(init.name)
            if (old.dtype, old.ndim) != (a.dtype, a.ndim):
                raise ValueError(f"{path}: {init.name} is not the initializer of GPT-2's graph")
            init.CopyFrom(numpy_helper.from_array(a, init.name))
    if new:
        raise ValueError(f"{path}: not GPT-2's graph, it has no {sorted(new)}")
    g.input[0].CopyFrom(helper.make_tensor_value_info(g.input[0].name, TensorProto.INT64, [1, T]))
    g.output[0].CopyFrom(helper.make_tensor_value_info(g.output[0].name, TensorProto.FLOAT, [1, n_dec, 50257]))
    del g.value_info[:]  # shapes of the old length; the compiler infers them again
    return model


def make(path, store, n_prompt, n_dec):
    return get_r1cs_v2(resized(path, store, n_prompt, n_dec), "gpt2", {"store": store}, None).primary_model


def check(model, g):
    """A finished model against the generator: the outputs and their order, the shape, the constants that
    the templates contain. Of the weights only `wpe` is compared."""
    graph, T = model.graph, g.lay.T
    inits = {i.name: i for i in graph.initializer}
    made = {n.output[0]: n for n in graph.node if n.op_type == "Constant"}

    def constant(name):
        return numpy_helper.to_array(inits[name] if name in inits else made[name].attribute[0].t)

    def need(ok, what):
        if not ok:
            raise ValueError(f"the executor's model: {what}")
    names = [t.name for t in g.values[:-2]]
    need([o.name for o in graph.output] == names, f"its outputs are not the generator's {len(names)} values, in order")
    need([d.dim_value for d in graph.input[0].type.tensor_type.shape.dim] == [1, T], f"it does not take {T} tokens")
    need(np.array_equal(constant(ROWS), np.arange(g.n_prompt - 1, T - 1)), f"the LM head does not read the {g.lay.n_dec} decision rows")
    need(np.array_equal(constant(WPE), wpe(g.store, T)), "wpe is not the weight store's")
    div = [constant(n.input[1]) for n in graph.node if n.name.endswith("/gelu/Div")]
    need(len(div) == g.cfg.layers and all(x == g.cfg.gelu_div for x in div), f"GELU's divisor is not {g.cfg.gelu_div}")
    eps = [constant(x) for x in made if x.endswith("LayerNormalization.epsilon")]
    need(len(eps) == 2 * g.cfg.layers + 1 and all(x == g.cfg.epsilon for x in eps), f"a LayerNorm's epsilon is not {g.cfg.epsilon}")
