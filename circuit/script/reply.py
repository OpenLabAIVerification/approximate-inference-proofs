"""GPT-2's greedy reply to a prompt, for the `--reply` of `ni-v2-witness`.

  python3 -m script.reply --theta-store STORE --prompt 796,5199 --reply-len 2

prints the reply's token ids, comma-separated. The model is the one the store's `cm` denotes (t/D_θ),
in float64, one token at a time with the keys and values kept. No proof rests on this script:
`ni-v2-witness` runs the model again in binary128, and refuses a reply that is not the committed argmax.
"""
import argparse
import math

import numpy as np

from v2.store import Store
from v3.gpt2 import GPT2


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Model:
    """The forward pass, with the constants of `GPT2`."""

    def __init__(self, cfg, store):
        self.cfg = cfg
        self.w = {name: store.matrix_t(name) / 2.0**store.f for name in store.matrices}  # M[d][o], d the 768-index
        self.w |= {name: store.vector_t(name) / 2.0**store.f for name in store.vectors}
        self.wpe = self.w["wpe.weight"].reshape(-1, cfg.d)
        self.past = [(np.empty((cfg.heads, 0, cfg.d // cfg.heads)),) * 2 for _ in range(cfg.layers)]  # keys and values

    def layer_norm(self, name, x):
        x = x - x.mean(axis=-1, keepdims=True)
        x = x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + self.cfg.epsilon)
        return x * self.w[f"{name}.weight"] + self.w[f"{name}.bias"]

    def attention(self, l, x):
        name, n, H = f"h.{l}.attn", len(x), self.cfg.heads
        qkv = x @ self.w[f"{name}.c_attn.weight"] + self.w[f"{name}.c_attn.bias"]
        q, k, v = (a.reshape(n, H, -1).transpose(1, 0, 2) for a in np.split(qkv, 3, axis=1))
        k, v = (np.concatenate(a, axis=1) for a in zip(self.past[l], (k, v)))
        self.past[l] = k, v
        T = k.shape[1]
        scores = q @ k.transpose(0, 2, 1) / math.sqrt(q.shape[2])
        P = softmax(np.where(np.tri(n, T, T - n, dtype=bool), scores, -np.inf))
        out = (P @ v).transpose(1, 0, 2).reshape(n, -1)
        return out @ self.w[f"{name}.c_proj.weight"] + self.w[f"{name}.c_proj.bias"]

    def mlp(self, l, x):
        name = f"h.{l}.mlp"
        x = x @ self.w[f"{name}.c_fc.weight"] + self.w[f"{name}.c_fc.bias"]
        z = x / self.cfg.gelu_div
        x = x * (np.tanh(2 / math.sqrt(math.pi) * (z + 2 * 0.044715 * z**3)) + 1) / 2  # gelu_new, as nodes/erf.py has it
        return x @ self.w[f"{name}.c_proj.weight"].T + self.w[f"{name}.c_proj.bias"]

    def next_token(self, ids):
        """Feeds `ids` after what was fed before; the argmax after the last one, the lowest index on ties."""
        start = self.past[0][0].shape[1]
        x = self.w["wte.weight"].T[ids] + self.wpe[start : start + len(ids)]
        for l in range(self.cfg.layers):
            x = x + self.attention(l, self.layer_norm(f"h.{l}.ln_1", x))
            x = x + self.mlp(l, self.layer_norm(f"h.{l}.ln_2", x))
        return int(np.argmax(self.layer_norm("ln_f", x[-1]) @ self.w["wte.weight"]))


def greedy(cfg, store, prompt, n):
    if not prompt or not all(0 <= x < cfg.vocab for x in prompt):
        raise ValueError(f"the prompt is not token ids below {cfg.vocab}")
    if n < 1 or len(prompt) + n > cfg.positions:
        raise ValueError(f"{len(prompt)} + {n} tokens: a reply has at least one, and both together at most {cfg.positions}")
    model = Model(cfg, store)
    reply = [model.next_token(prompt)]
    while len(reply) < n:
        reply.append(model.next_token(reply[-1:]))
    return reply


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theta-store", required=True, help="the weight store")
    ap.add_argument("--prompt", required=True, help="token ids, comma-separated")
    ap.add_argument("--reply-len", required=True, type=int, help="prompt and reply together: at most 1024")
    a = ap.parse_args()
    print(*greedy(GPT2(), Store(a.theta_store), [int(x) for x in a.prompt.split(",")], a.reply_len), sep=",")


if __name__ == "__main__":
    main()
