"""GPT-2: its sizes, its constants and its wiring."""
from dataclasses import dataclass

import numpy as np

from . import blocks


@dataclass(frozen=True)
class GPT2:
    layers: int = 12
    heads: int = 12
    d: int = 768
    d_ff: int = 3072
    vocab: int = 50257
    positions: int = 1024
    # As the ONNX file has them, in float32.
    epsilon: float = float(np.float32(1e-5))
    gelu_div: float = float(np.float32(2**0.5))


def walk(cfg, store, n_prompt, n_dec):
    """The whole model once: every range reserved, every explicit row described."""
    T = n_prompt + n_dec
    if n_prompt < 1 or n_dec < 1:
        raise ValueError("an empty prompt or reply")
    if not 2 <= T <= cfg.positions or T & (T - 1):
        raise ValueError(f"{n_prompt} + {n_dec} tokens: not a power of two from 2 to {cfg.positions}")
    g = blocks.State(cfg, store, n_prompt, n_dec)
    resid = blocks.embedding(g)
    for l in range(cfg.layers):
        y = blocks.layer_norm(g, f"/h.{l}/ln_1", resid)
        resid = [*resid, blocks.attention(g, f"/h.{l}/attn", y)]
        y = blocks.layer_norm(g, f"/h.{l}/ln_2", resid)
        resid = [*resid, blocks.mlp(g, f"/h.{l}/mlp", y)]
    blocks.lm_head(g, blocks.layer_norm(g, "/ln_f", resid, last=True))
    g.finish()
    return g
