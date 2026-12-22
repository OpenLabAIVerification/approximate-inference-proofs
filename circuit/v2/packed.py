"""The placement rule `dyadic-tril` for the v2 compiler (docs/PROTOCOL.md §3.4.2, which gives the
rule's normative code).

The rule places the support `tril(d) = {(i, j) : j <= i + d}` of an R x C matrix with no gap, at
the positions `[B, B + |S|)`: it cuts the support into its diagonal and rectangles whose inner
extent is exactly a power of two, each of the piece form of docs/FORMAT.md §4, and packs them in the
order of decreasing `a`. The verifier generates the same pieces from the six parameters
`(R, C, d, inner, tau, B)` (`nizk/ni/src/v2/place.rs`, `DyadicTril::pieces`); a piece is never
written to a file.

`tri`, `split`, `shapes` and `dyadic_tril` are that normative code as it stands. They were tested
against the code block of the protocol's text itself, against brute
force, and against the Rust implementation.

What the compiler uses: `rel_positions` (where each kept entry goes, relative to the base),
`positions` (the same from the pieces, for the entry-by-entry check of an inferred rule), `check`
(docs/PROTOCOL.md §3.11) and `rule_json` (the descriptor of docs/FORMAT.md, "Changes", 2026-12-19).
"""
import numpy as np

RULE = "dyadic-tril"
OTHER = {"row": "col", "col": "row"}


def tri(L, oi, oj, inner):
    # Delta_L = {(i, j) : 0 <= j <= i < L}, shifted by (oi, oj)
    if L == 0:
        return []
    if L == 1:
        return [(oi, oi + 1, oj, oj + 1, 0)]
    h = (L - 1).bit_length() - 1          # P = 2^h, the largest power of two below L
    P = 1 << h
    Q = L - P
    if inner == "col":
        return (tri(P, oi, oj, inner) + [(oi + P, oi + L, oj, oj + P, h)]
                + tri(Q, oi + P, oj + P, inner))
    return (tri(Q, oi, oj, inner) + [(oi + Q, oi + L, oj, oj + Q, h)]
            + tri(P, oi + Q, oj + Q, inner))


def split(i0, i1, j0, j1, inner):
    # cut the inner side by its binary expansion, largest part first
    if i1 <= i0 or j1 <= j0:
        return []
    n = (i1 - i0) if inner == "row" else (j1 - j0)
    s = i0 if inner == "row" else j0
    out = []
    for e in reversed(range(n.bit_length())):
        if (n >> e) & 1:
            if inner == "row":
                out.append((s, s + (1 << e), j0, j1, e))
            else:
                out.append((i0, i1, s, s + (1 << e), e))
            s += 1 << e
    return out


def shapes(R, C, d, inner):
    ia = min(R, max(0, -d))               # rows above ia keep nothing
    ib = min(R, max(ia, C - d))           # rows from ib on keep everything
    c0 = ia + d
    return (split(ia, ib, 0, c0, inner) + tri(ib - ia, ia, c0, inner)
            + split(ib, R, 0, C, inner))


def dyadic_tril(R, C, d, inner, tau, B):
    sh = shapes(R, C, d, inner)
    amax = max(a for (_, _, _, _, a) in sh)
    if B % (1 << amax) != 0:
        raise ValueError("base not a multiple of 2^amax")
    out, o = [], 0
    for (i0, i1, j0, j1, a) in sorted(sh, key=lambda s: -s[4]):   # stable: ties keep order
        base = (B + o) >> a
        if tau == 0:
            out.append((i0, i1, j0, j1, inner, a, base))
        else:
            out.append((j0, j1, i0, i1, OTHER[inner], a, base))
        o += (i1 - i0) * (j1 - j0)
    return out


# ------------------------------------------------------------------------------- the compiler's use
def support_size(R, C, d):
    """|S|, the number of entries of tril(d) in [R] x [C]."""
    ia = min(R, max(0, -d))
    ib = min(R, max(ia, C - d))
    return (ib - ia) * (ia + ib + 1 + 2 * d) // 2 + (R - ib) * C


def amax(R, C, d, inner):
    """a_max, the largest a among the rule's pieces: the base must be a multiple of 2^a_max."""
    return max(a for (_, _, _, _, a) in shapes(R, C, d, inner))


def check(R, C, d, inner, tau, B):
    """The checks of a placement by the rule (docs/PROTOCOL.md §3.11), as the loader makes them. The compiler writes
    tau = 0 and d = 0 only (the loader refuses every other value until a circuit needs it)."""
    if inner not in OTHER:
        raise ValueError(f"inner must be row or col, not {inner!r}")
    if R < 1 or C < 1 or not -R < d <= C - 2:
        raise ValueError(f"dyadic-tril({R}, {C}, d = {d}): the support is empty or the whole rectangle (-R < d <= C - 2)")
    if tau != 0:
        raise ValueError("dyadic-tril: tau = 1 is not implemented")
    if d != 0:
        raise ValueError("dyadic-tril: d != 0 is not implemented")
    if B % (1 << amax(R, C, d, inner)) != 0:
        raise ValueError("dyadic-tril: base not a multiple of 2^amax")


def positions(R, C, d, inner, B):
    """The position of every entry of an R x C matrix under dyadic_tril(R, C, d, inner, 0, B):
    an int64 array, -1 off the support."""
    pos = np.full((R, C), -1, dtype=np.int64)
    for (i0, i1, j0, j1, inn, a, base) in dyadic_tril(R, C, d, inner, 0, B):
        r = np.arange(i1 - i0, dtype=np.int64)[:, None]
        c = np.arange(j1 - j0, dtype=np.int64)[None, :]
        assert np.all(pos[i0:i1, j0:j1] == -1), "the rule's pieces overlap"
        pos[i0:i1, j0:j1] = (((base + c) << a) + r) if inn == "row" else (((base + r) << a) + c)
    return pos


_REL = {}


def rel_positions(R, C, d, inner):
    """`(rel, |S|, a_max)`: `rel[i, j]` is the position of entry (i, j) minus the base (-1 off
    the support). The base is a multiple of 2^a_max, so the offsets do not depend on it; they
    are exactly 0 .. |S| - 1, each once."""
    key = (R, C, d, inner)
    if key not in _REL:
        rel = positions(R, C, d, inner, 0)
        S = support_size(R, C, d)
        kept = rel[rel >= 0]
        assert kept.size == S and np.array_equal(np.sort(kept), np.arange(S, dtype=np.int64)), "the rule's positions are not [B, B + |S|)"
        ii, jj = np.nonzero(rel >= 0)
        assert np.all(jj <= ii + d), "the rule places an entry off the support"
        _REL[key] = (rel, S, amax(R, C, d, inner))
    return _REL[key]


def rule_json(R, C, d, inner, B):
    """The rule's parameters as instance.json writes them (docs/FORMAT.md, "Changes", 2026-12-19)."""
    check(R, C, d, inner, 0, B)
    return {"rule": RULE, "R": int(R), "C": int(C), "d": int(d), "inner": inner, "tau": 0, "B": int(B)}


def rule_from_positions(pos, d, inner):
    """The rule that places an R x C matrix at the given positions (-1 off the support), checked
    entry by entry against the pieces the rule generates."""
    R, C = pos.shape
    if not np.any(pos >= 0):
        raise AssertionError("a packed placement with no kept entry")
    B = int(pos[pos >= 0].min())
    j = rule_json(R, C, d, inner, B)
    if not np.array_equal(pos, positions(R, C, d, inner, B)):
        raise AssertionError(f"positions are not those of dyadic-tril({R}, {C}, {d}, {inner}, 0, {B})")
    return j
