"""The weight oracle's store, as the v2 compiler reads it (docs/FORMAT.md §8).

A store directory (written by `theta-commit`, named by the caller) holds `cm.json` (the pin
record, with the explicit layout table) and `t_plus.u64` (t⁺ = t + 2^{b_θ−1} at every position of
the used slots). The compiler takes from it:

- the placement of every parameter: a matrix M[d][o] (d its 768-index) as its two pieces, a
  vector as its run [offset, offset + len);
- the weight integers t on D_θ = 2^{F_θ}: the model that cm denotes. The executor computes with
  t/D_θ (exact in float64: |t| < 2^37), never with the float32 weights of the ONNX file.

Positions are those of the committed vector (docs/FORMAT.md §8: position x of Θ is position x of the
store).
"""
import json
from pathlib import Path

import numpy as np


class Store:
    def __init__(self, directory):
        self.dir = Path(directory).expanduser()
        self.record_path = self.dir / "cm.json"
        self.rec = json.loads(self.record_path.read_text())
        p = self.rec["params"]
        self.b = int(p["b"])
        self.f = int(p["f_bits"])
        self.k = int(p["k"])
        self.n_used = int(p["n_used"])
        self.cm = self.rec["cm"]
        lay = self.rec["layout"]
        self.matrices = {m["name"]: m for m in lay["matrices"]}
        self.vectors = {v["name"]: v for v in lay["vectors"]}
        self._tp = None

    # ------------------------------------------------------------------ values
    @property
    def t_plus(self):
        if self._tp is None:
            self._tp = np.memmap(self.dir / "t_plus.u64", dtype="<u8", mode="r")
        return self._tp

    def t_at(self, pos):
        """t[pos] (int64) for an array of positions."""
        half = np.uint64(1) << np.uint64(self.b - 1)
        return (self.t_plus[pos].astype(np.uint64) - half).astype(np.int64) if self.b <= 63 else None

    # ------------------------------------------------------------------ placements
    def matrix_pieces(self, name, transposed=False):
        """The pieces (i0, i1, j0, j1, inner, a, base) of a stored matrix M[d][o] with r = d,
        c = o; transposed, the placement of Mᵀ (r = o, c = d)."""
        ps = [list(p) for p in self.matrices[name]["pieces"]]
        if not transposed:
            return ps
        out = []
        for (i0, i1, j0, j1, inner, a, base) in ps:
            out.append([j0, j1, i0, i1, "col" if inner == "row" else "row", a, base])
        return out

    def matrix_shape(self, name):
        """(rows, cols) of M[d][o]: (768, N)."""
        m = self.matrices[name]
        return 768, int(m["N"])

    def vector(self, name):
        v = self.vectors[name]
        return int(v["offset"]), int(v["len"])

    def matrix_positions(self, name):
        """The position of every entry of M[d][o] (768 × N), as an int64 array."""
        rows, cols = self.matrix_shape(name)
        pos = np.empty((rows, cols), dtype=np.int64)
        for (i0, i1, j0, j1, inner, a, base) in self.matrix_pieces(name):
            r = np.arange(i0, i1, dtype=np.int64)[:, None]
            c = np.arange(j0, j1, dtype=np.int64)[None, :]
            if inner == "row":
                pos[i0:i1, j0:j1] = ((base + (c - j0)) << a) + (r - i0)
            else:
                pos[i0:i1, j0:j1] = ((base + (r - i0)) << a) + (c - j0)
        return pos

    def matrix_t(self, name):
        """t of M[d][o] as a 768 × N int64 array."""
        return self.t_at(self.matrix_positions(name))

    def vector_t(self, name):
        off, n = self.vector(name)
        return self.t_at(np.arange(off, off + n, dtype=np.int64))


def round_half_even_scaled(x, f):
    """round_half_even(x·2^f) of float32/float64 values, exactly (x·2^f is exact in float64 for
    |x| < 2^(53−f) … the scaling by a power of two is exact; np.rint rounds half to even)."""
    return np.rint(np.asarray(x, dtype=np.float64) * float(2 ** f)).astype(np.int64)
