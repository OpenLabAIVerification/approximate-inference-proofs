"""A gadget run on one element, its rows folded into row kinds.

The gadget functions run unmodified on a stub of the v2 R1CS. The stub records every tensor they
allocate (an *operand*), so a variable reads as (operand, offset). An element may have one inner
index d (LayerNorm's feature, `width` values): the rows a gadget appends for every d become one
*wide* row kind, once every d is seen to give the same local entries.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import groupby

import numpy as np
from onnx import helper

from ir import LinearCombo, VarType, VirtualTensor
from v2.compiler import D_C, R1CSNodeV2, R1CSV2
from v2.export import label_key

ONE = -1  # the constant 1, in place of an operand's index
N_X = 1 << 96


@dataclass(frozen=True)
class Operand:
    name: str
    wide: bool  # it has the inner index d
    own: bool  # the gadget allocates it; otherwise it is given to the gadget


@dataclass(frozen=True)
class RowKind:
    name: str
    wide: bool
    structure: str  # "approx" or "exact"
    entries: tuple  # (matrix, operand index or ONE, numerator over D_c)


@dataclass(frozen=True)
class Element:
    operands: tuple  # the given ones in the caller's order, then the gadget's in its order
    rows: tuple  # in the order in which the gadget appends them


@cache
def numerator(c):
    """`v2.export.numerators`, for one coefficient."""
    n = round(Fraction(float(c)) * D_C)
    if abs(n) > N_X:
        raise ValueError(f"the numerator of {c} exceeds N_X = 2^96")
    return n


class Collect:
    """The serializer of the stub: it keeps the rows."""

    def __init__(self):
        self.rows = []

    def serialize_node_constraints(self, node):
        self.rows += node.constraints
        node.constraints.clear()


class Probe(R1CSV2):
    """Use: allocate the inputs with `var`, then `run` the gadget once."""

    def __init__(self, width=1):
        super().__init__("probe", None, None, None)
        self.v2_init({}, Collect())
        self.width = width
        self.given = []  # names of the inputs
        self.sizes = []  # of each operand
        self.owner = {VarType.PRIMARY: [], VarType.THETA: []}  # variable -> (operand, offset)

    def _operand(self, var_type, n):
        self.owner[var_type] += [(len(self.sizes), x) for x in range(n)]
        self.sizes.append(n)

    def reserve_vars(self, n, var_type=VarType.PRIMARY):
        self._operand(var_type, n)
        return super().reserve_vars(n, var_type)

    def allocate_tensor(self, dims, var_type=VarType.PRIMARY, virtual=False):
        t = super().allocate_tensor(dims, var_type, virtual=True)  # one `reserve_vars` per tensor
        return t if virtual else t.materialize()

    def var(self, name, shape, theta=False):
        """An input: an array of new variables."""
        self.given.append(name)
        if not theta:
            return self.allocate_tensor(shape)
        base = len(self.owner[VarType.THETA])
        self._operand(VarType.THETA, int(np.prod(shape)))
        return VirtualTensor(base, shape, VarType.THETA).materialize()

    def run(self, op, constrain, inputs, own, **attrs):
        """`constrain` on `inputs` (arrays of linear combinations, or of floats for a constant).
        `own` names the tensors it allocates, in order."""
        names = [f"in{i}" for i in range(len(inputs))]
        for name, x in zip(names, inputs):
            self.nodes[name] = R1CSNodeV2(self, output=x, op="Given", is_var=isinstance(x.flat[0], LinearCombo), shape=x.shape)
        self.ln_rows["probe"] = (None, "y")  # LayerNorm: every token's row of y is committed
        node = R1CSNodeV2(self, op=op, is_var=True, shape=inputs[0].shape, node=helper.make_node(op, names, ["y"], name="probe", **attrs))
        constrain(self, node)
        self.process_constrained_node(node)
        if len(self.sizes) != len(self.given) + len(own):
            raise ValueError(f"{op}: {len(self.sizes) - len(self.given)} tensors allocated, {len(own)} names")
        if not set(self.sizes) <= {1, self.width}:
            raise ValueError(f"{op}: tensors of {set(self.sizes)} values for one element of width {self.width}")
        operands = [Operand(name, n > 1, k >= len(self.given)) for k, (name, n) in enumerate(zip([*self.given, *own], self.sizes))]
        return Element(tuple(operands), tuple(self._kinds()))

    # ------------------------------------------------------------------------------- the fold
    def _kinds(self):
        rows = self.serializer.rows
        groups = [[r] for r in rows] if self.width == 1 else [list(g) for _, g in groupby(rows, key=lambda r: label_key(r.label))]
        for g in groups:
            name = label_key(g[0].label).split(":", 1)[1]
            if len(g) not in (1, self.width):
                raise ValueError(f"{name}: {len(g)} rows for one element of width {self.width}")
            wide = len(g) > 1
            forms = {(r.cls, self._entries(r, d if wide else None)) for d, r in enumerate(g)}
            if len(forms) != 1:
                raise ValueError(f"{name}: the rows of one element differ")
            cls, entries = forms.pop()
            yield RowKind(name, wide, "exact" if cls else "approx", entries)

    def _entries(self, row, d):
        """The local entries of a row: joined on d in a wide row, summed over d in a narrow one."""
        out = []
        for matrix, lc in zip("ABC", (row.a, row.b, row.c)):
            terms = {}
            for c, v in lc.terms:
                k, offset = self._where(v)
                terms.setdefault(k, []).append((offset, numerator(c)))
            for k, read in terms.items():
                wide = k != ONE and self.sizes[k] > 1
                want = [0] if not wide else range(self.width) if d is None else [d]
                nums = {g for _, g in read}
                if sorted(x for x, _ in read) != list(want) or len(nums) != 1:
                    raise ValueError(f"{row.label}: its entries in {matrix} have no template form")
                g = nums.pop()
                if g:  # GELU's (2σ − 1) + 1 leaves a term 0·1; the loader refuses a zero numerator
                    out.append((matrix, k, g))
        return tuple(out)

    def _where(self, v):
        if v.var_type == VarType.PUBLIC:
            if v.idx != 0:
                raise ValueError("a public variable other than the constant 1")
            return ONE, 0
        return self.owner[v.var_type][v.idx]
