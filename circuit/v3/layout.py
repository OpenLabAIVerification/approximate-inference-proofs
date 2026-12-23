"""Where things sit: index forms, tensors, and one cursor per space.

A form turns a tensor's index into an offset from its base. The coordinates are named: `t` a token
(or a decision), `d` a feature, `h` a head, `i` and `j` a query and a key. A coordinate of extent 1 is
left out. A range of rows has the same forms as a tensor.

A tensor of W also has a *place*: the rule by which the executor puts the values it lists for that
tensor, in its own order, into W (`exec.json`).
"""
from dataclasses import dataclass

from v2 import packed
from v2.compiler import PACKED_INNER, ceil_log2
from v2.export import align_up


@dataclass(frozen=True)
class Form:
    rows: int
    cols: int
    span: int
    align: int
    a: int = 0  # token-minor: the stride is 2^a
    strided: tuple = ()  # (coordinate, stride)
    digits: tuple = ()  # (coordinate, shift), shifts increasing
    packed: bool = False
    order: str = "tm"  # the executor's order of the values, by the name of the rule that places them
    heads: int = 1  # for the rules `window` and `ptril`

    def at(self, base, coords):
        """The address, for a template with the coordinates `coords`."""
        at = {"mode": "packed" if self.packed else "digits", "B": base, "strided": [[coords.index(c), x] for c, x in self.strided]}
        if not self.packed:
            at["digits"] = [[coords.index(c), p] for c, p in self.digits]
        return at


def token_minor(rows, cols, a=None, names="td", order="tm", heads=1):
    """(t, d) at d·2^a + t."""
    a = ceil_log2(rows) if a is None else a
    digits = tuple((c, p) for c, p, n in zip(names, (0, a), (rows, cols)) if n > 1)
    return Form(rows, cols, cols << a, 1 << a, a, digits=digits, order=order, heads=heads)


def row_major(rows, cols):
    """(t, d) at cols·t + d, dense."""
    return Form(rows, cols, rows * cols, 1, strided=(("t", cols),) if rows > 1 else (), digits=(("d", 0),))


def per_entry(T, heads):
    """(h, i, j), j ≤ i: each head packed by dyadic-tril, the heads back to back."""
    size, align = packed.support_size(T, T, 0), 1 << packed.amax(T, T, 0, PACKED_INNER)
    assert size % align == 0
    return Form(T, T, heads * size, align, strided=(("h", size),), packed=True, order="ptril", heads=heads)


@dataclass(frozen=True)
class Tensor:
    name: str
    form: Form
    base: int  # the first position in its space
    theta: bool = False

    def tokens(self, first, count):
        """The rows [first, first + count) of a token-minor tensor."""
        return Tensor(self.name, token_minor(count, self.form.cols, self.form.a), self.base + first)

    def piece(self, first=0, cols=None, transposed=False):
        """The columns [first, first + cols) of a token-minor tensor, as a piece of FORMAT.md §4."""
        f, n = self.form, self.form.cols if cols is None else cols
        b = (self.base >> f.a) + first
        return [0, n, 0, f.rows, "col", f.a, b] if transposed else [0, f.rows, 0, n, "row", f.a, b]

    def pieces(self, *args, **kwargs):
        """The same as a placement."""
        return {"pieces": [self.piece(*args, **kwargs)]}

    def head(self, h):
        """One head of a packed tensor, as a placement."""
        return {"packed": packed.rule_json(self.form.rows, self.form.cols, 0, PACKED_INNER, self.base + h * self.form.strided[0][1])}


    def place(self):
        """(how many values the executor lists for it, where it puts them)."""
        f, base = self.form, {"base": self.base}
        if f.order == "tm":  # e = (t, d)
            return f.rows * f.cols, {"rule": "tm", **base, "rows": f.rows, "cols": f.cols, "a": f.a}
        if f.order == "dm":  # e = (d, t)
            return f.rows * f.cols, {"rule": "dm", **base, "rows": f.cols, "cols": f.rows, "a": f.a}
        if f.order == "window":  # e = (h, t, d within the head)
            return f.rows * f.cols, {"rule": "window", **base, "heads": f.heads, "rows": f.rows, "cols": f.cols // f.heads, "a": f.a}
        if f.order == "ptril":  # e = (h, i, j), the masked ones too
            return f.heads * f.rows**2, {"rule": "ptril", **base, "heads": f.heads, "n": f.rows, "stride": f.strided[0][1], "inner": PACKED_INNER}
        assert f.order == "seq" and f.span == f.rows * f.cols
        return f.span, {"rule": "seq", **base}


class Space:
    """A cursor over positions, rows or columns."""

    def __init__(self, start=0):
        self.end = start

    def reserve(self, form):
        base = align_up(self.end, form.align)
        self.end = base + form.span
        return base


class Layout:
    def __init__(self, T, n_dec):
        self.T, self.n_dec = T, n_dec
        self.w = Space()
        self.rows = {"approx": Space(), "exact": Space()}
        self.prod = Space(2)  # after the public columns 1 and R_w

    def tokens(self, cols):
        return token_minor(self.T, cols)

    def decisions(self, cols):
        return token_minor(self.n_dec, cols)

    def decision_rows(self, cols):
        """The rows of the last LayerNorm's output. Token-minor ones would leave gaps, and move every
        row after them, unless the number of decisions is a power of two."""
        f = self.decisions(cols)
        return f if f.align == self.n_dec else row_major(self.n_dec, cols)
