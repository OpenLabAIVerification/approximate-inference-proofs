//! Placements in piece form (docs/PROTOCOL.md §3.4), the public support of a committed factor
//! (docs/PROTOCOL.md §3.5.3), and the computations over them that the prover and
//! the verifier share.
//!
//! **Pieces.** A piece `(i0, i1, j0, j1, inner, a, base)` places the sub-matrix
//! `[i0, i1) × [j0, j1)` of an `R × C` matrix (row index `r`, column index `c`) at
//! - `inner = row`: `pos(r, c) = (base + (c − j0))·2^a + (r − i0)`, with `i1 − i0 ≤ 2^a`;
//! - `inner = col`: `pos(r, c) = (base + (r − i0))·2^a + (c − j0)`, with `j1 − j0 ≤ 2^a`.
//!
//! The low `a` bits of a position hold the inner index and the other bits `base` plus the outer
//! index, with no carry. So, for a point `u` of the index cube,
//! `eq(u, pos(r, c)) = α(r)·γ(c)` with (little-endian here):
//! - `inner = row`: `α(r) = eq(u_{<a}, r − i0)`, `γ(c) = eq(u_{≥a}, base + c − j0)`;
//! - `inner = col`: `α(r) = eq(u_{≥a}, base + r − i0)`, `γ(c) = eq(u_{<a}, c − j0)`.
//!
//! **Supports** (docs/PROTOCOL.md §3.5.3). Only `tril(d)` is implemented: `{(r, c) : c ≤ r + d}`, as row intervals
//! `lo_r = 0`, `hi_r = min(C, max(0, r + 1 + d))`. A factor is `0` outside its support and its
//! claim vector covers the support only (docs/PROTOCOL.md §4.5, §4.6).
//!
//! **The evaluation** [`eval_claim`] is docs/PROTOCOL.md §4.6: `ṽ(u)` for the vector `v[pos(r, c)] = x_r·y_c` on
//! the support, one sum over `r` and one prefix-summed sum over `c` per piece, no term `R·C`.
//! It serves the claim vectors of factors (docs/PROTOCOL.md §4.5, §4.6) and the rounding blocks' bias and output
//! parts of `Ã`, `C̃` (docs/PROTOCOL.md §4.7.2).
//!
//! **Packed placements** (docs/PROTOCOL.md §3.4.2). The rule
//! `dyadic-tril` ([`DyadicTril`]) places the support `tril(d)` of an `R × C` matrix with no gap, at
//! the positions `[B, B + |S|)`: it cuts the support into rectangles whose inner extent is exactly
//! a power of two, each of the ordinary piece form. A [`Placement`] with a `rule` holds the pieces that
//! the rule generates from its six parameters: they cover the support only, and an entry outside
//! it has no position. The verifier generates the pieces itself ([`Placement::packed`]) and never
//! takes them from the prover or from a file. Everything above works on such a placement as it
//! is, with no support argument: `eval_claim` is then docs/PROTOCOL.md §4.6, §4.7.3's sum over the generated pieces.

use ff::{FieldElem as Fe, FieldMont};
use rayon::prelude::*;

use crate::blocks::eq_range;

/// Which index of a piece is held by the low `a` bits of a position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inner {
    Row,
    Col,
}

impl Inner {
    /// `0` for row, `1` for col (the digest's encoding, docs/PROTOCOL.md §4.8).
    pub fn code(self) -> u64 {
        match self {
            Inner::Row => 0,
            Inner::Col => 1,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Inner::Row => "row",
            Inner::Col => "col",
        }
    }
    pub fn swapped(self) -> Inner {
        match self {
            Inner::Row => Inner::Col,
            Inner::Col => Inner::Row,
        }
    }
}

/// One piece of a placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub i0: u64,
    pub i1: u64,
    pub j0: u64,
    pub j1: u64,
    pub inner: Inner,
    pub a: u32,
    pub base: u64,
}

impl Piece {
    /// A piece covering a whole `r × c` matrix.
    pub fn whole(r: u64, c: u64, inner: Inner, a: u32, base: u64) -> Piece {
        Piece { i0: 0, i1: r, j0: 0, j1: c, inner, a, base }
    }

    /// The length of the inner index range (the low `a` bits) and of the outer one.
    pub fn inner_outer(&self) -> (u64, u64) {
        let (h, w) = (self.i1 - self.i0, self.j1 - self.j0);
        match self.inner {
            Inner::Row => (h, w),
            Inner::Col => (w, h),
        }
    }

    pub fn contains(&self, r: u64, c: u64) -> bool {
        (self.i0..self.i1).contains(&r) && (self.j0..self.j1).contains(&c)
    }

    /// The position of `(r, c)`, which must be inside the piece.
    #[inline(always)]
    pub fn pos(&self, r: u64, c: u64) -> u64 {
        match self.inner {
            Inner::Row => ((self.base + (c - self.j0)) << self.a) + (r - self.i0),
            Inner::Col => ((self.base + (r - self.i0)) << self.a) + (c - self.j0),
        }
    }

    /// The piece with its two indices exchanged (a transposed use, docs/PROTOCOL.md §3.2–§3.6).
    pub fn transposed(&self) -> Piece {
        Piece { i0: self.j0, i1: self.j1, j0: self.i0, j1: self.i1, inner: self.inner.swapped(), a: self.a, base: self.base }
    }

    /// The well-formedness of docs/PROTOCOL.md §3.2–§3.6 for a piece of an `rows × cols` matrix placed in a cube of
    /// `d` index bits with positions below `end`: a nonempty rectangle inside the matrix, the inner
    /// extent at most `2^a`, `a ≤ d`, and every position below `end ≤ 2^d`.
    pub fn check(&self, rows: u64, cols: u64, d: usize, end: u64) -> Result<(), String> {
        if !(self.i0 < self.i1 && self.i1 <= rows && self.j0 < self.j1 && self.j1 <= cols) {
            return Err(format!("piece {self:?}: not a nonempty rectangle inside the {rows} × {cols} matrix"));
        }
        if self.a as usize > d || d > 63 {
            return Err(format!("piece {self:?}: a = {} exceeds the {d} index bits of its cube", self.a));
        }
        let (inner, outer) = self.inner_outer();
        if inner > 1u64 << self.a {
            return Err(format!("piece {self:?}: the inner extent {inner} exceeds 2^a"));
        }
        // The last position, in u128: (base + outer − 1)·2^a + inner − 1.
        let last = ((self.base as u128 + outer as u128 - 1) << self.a) + inner as u128 - 1;
        if last >= end as u128 || end as u128 > 1u128 << d {
            return Err(format!("piece {self:?}: a position reaches {last}, past the range end {end}"));
        }
        Ok(())
    }

    /// One past the last position, `(base + outer − 1)·2^a + inner`, in `u128`, from the piece's
    /// bounds alone: `None` for an empty or inverted rectangle or `a ≥ 64`. Never allocates, so a
    /// caller may use it before [`Piece::check`].
    pub fn end_u128(&self) -> Option<u128> {
        if self.i1 <= self.i0 || self.j1 <= self.j0 || self.a >= 64 {
            return None;
        }
        let (inner, outer) = self.inner_outer();
        let hi = (self.base as u128).checked_add(outer as u128 - 1)?;
        hi.checked_mul(1u128 << self.a)?.checked_add(inner as u128)
    }

    /// The image as maximal runs `[start, start + len)`, in increasing order. Only for a piece
    /// that [`Piece::check`] accepted (it allocates one entry per outer index).
    pub fn runs(&self) -> Vec<(u64, u64)> {
        let (inner, outer) = self.inner_outer();
        if inner == 1u64 << self.a {
            return vec![(self.base << self.a, outer << self.a)];
        }
        (0..outer).map(|o| ((self.base + o) << self.a, inner)).collect()
    }

    /// `(α(r))_{r ∈ [i0, i1)}` and `(γ(c))_{c ∈ [j0, j1)}` at the point `u` (module docs).
    pub fn weights(&self, m: &FieldMont, u: &[Fe]) -> (Vec<Fe>, Vec<Fe>) {
        let a = self.a as usize;
        assert!(a <= u.len(), "piece weights: a > |u|");
        let (lo, hi) = u.split_at(a);
        let (h, w) = ((self.i1 - self.i0) as usize, (self.j1 - self.j0) as usize);
        match self.inner {
            Inner::Row => (eq_range(m, lo, 0, h), eq_range(m, hi, self.base, w)),
            Inner::Col => (eq_range(m, hi, self.base, h), eq_range(m, lo, 0, w)),
        }
    }
}

/// One rectangle `[i0, i1) × [j0, j1)` of the rule's cut of the support, with the `a` of its piece
/// (docs/PROTOCOL.md §3.4.2's `shapes`): its inner extent is exactly `2^a`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub i0: u64,
    pub i1: u64,
    pub j0: u64,
    pub j1: u64,
    pub a: u32,
}

/// The parameters of the placement rule `dyadic-tril` (docs/PROTOCOL.md §3.4.2): the support
/// `tril(d) = {(i, j) : j ≤ i + d}` of an `R × C` matrix, placed with no gap at the positions
/// `[B, B + |S|)`. `tau = 1` is the transposed use (the pieces then place the `C × R` transpose at
/// the same positions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DyadicTril {
    pub r: u64,
    pub c: u64,
    pub d: i64,
    pub inner: Inner,
    pub tau: u64,
    pub base: u64,
}

/// No cube of this implementation holds more positions (`m, n ≤ 2^32`, docs/PROTOCOL.md §3.11): a rule whose
/// support is larger is refused before any piece is generated, so that the number of pieces is
/// bounded whatever the parameters say (at most `2·√(2·2^32) + 128`).
pub const PACKED_MAX: u128 = 1 << 32;

/// docs/PROTOCOL.md §3.4.2's `tri`: `Δ_L = {(i, j) : 0 ≤ j ≤ i < L}` shifted by `(oi, oj)`, appended to `out` in the
/// order of the normative code.
fn tri(l: u64, oi: u64, oj: u64, inner: Inner, out: &mut Vec<Shape>) {
    if l == 0 {
        return;
    }
    if l == 1 {
        out.push(Shape { i0: oi, i1: oi + 1, j0: oj, j1: oj + 1, a: 0 });
        return;
    }
    // P = 2^h, the largest power of two below L (h = bit_length(L − 1) − 1).
    let h = 63 - (l - 1).leading_zeros();
    let p = 1u64 << h;
    let q = l - p;
    match inner {
        Inner::Col => {
            tri(p, oi, oj, inner, out);
            out.push(Shape { i0: oi + p, i1: oi + l, j0: oj, j1: oj + p, a: h });
            tri(q, oi + p, oj + p, inner, out);
        }
        Inner::Row => {
            tri(q, oi, oj, inner, out);
            out.push(Shape { i0: oi + q, i1: oi + l, j0: oj, j1: oj + q, a: h });
            tri(p, oi + q, oj + q, inner, out);
        }
    }
}

/// docs/PROTOCOL.md §3.4.2's `split`: the rectangle cut along its inner side by that side's binary expansion,
/// largest part first.
fn split(i0: u64, i1: u64, j0: u64, j1: u64, inner: Inner, out: &mut Vec<Shape>) {
    if i1 <= i0 || j1 <= j0 {
        return;
    }
    let n = match inner {
        Inner::Row => i1 - i0,
        Inner::Col => j1 - j0,
    };
    let mut s = match inner {
        Inner::Row => i0,
        Inner::Col => j0,
    };
    for e in (0..64 - n.leading_zeros()).rev() {
        if (n >> e) & 1 == 1 {
            match inner {
                Inner::Row => out.push(Shape { i0: s, i1: s + (1 << e), j0, j1, a: e }),
                Inner::Col => out.push(Shape { i0, i1, j0: s, j1: s + (1 << e), a: e }),
            }
            s += 1 << e;
        }
    }
}

impl DyadicTril {
    /// The rule's name in `instance.json` and in the digest (docs/PROTOCOL.md §4.8).
    pub const NAME: &'static str = "dyadic-tril";

    /// `ia`, `ib` of docs/PROTOCOL.md §3.4.2's `shapes`: the rows before `ia` keep nothing, the rows from `ib` on
    /// keep every column.
    fn bounds(&self) -> (u64, u64) {
        let (r, c, d) = (self.r as i128, self.c as i128, self.d as i128);
        let ia = r.min((-d).max(0));
        let ib = r.min(ia.max(c - d));
        (ia as u64, ib as u64)
    }

    /// `|S|`, the number of entries of `tril(d)` in `[R] × [C]`: rows `ia ≤ i < ib` keep
    /// `i + 1 + d` entries and rows `i ≥ ib` keep `C`. `None` when it does not fit a `u128`.
    pub fn count(&self) -> Option<u128> {
        let (ia, ib) = self.bounds();
        let (ia, ib, r, c, d) = (ia as i128, ib as i128, self.r as i128, self.c as i128, self.d as i128);
        let tri = (ib - ia).checked_mul(ia + ib + 1 + 2 * d)? / 2;
        let rect = (r - ib).checked_mul(c)?;
        u128::try_from(tri.checked_add(rect)?).ok()
    }

    /// docs/PROTOCOL.md §3.4.2's `shapes`: the rectangles that cut the support, in the order of the normative code.
    /// Only for parameters that [`DyadicTril::pieces`] has bounded (it allocates one entry per
    /// rectangle).
    pub fn shapes(&self) -> Vec<Shape> {
        let (ia, ib) = self.bounds();
        // c0 = ia + d ≥ 0 unless the support is empty (then ia = ib and nothing is cut).
        let c0 = (ia as i128 + self.d as i128).max(0) as u64;
        let mut out = Vec::new();
        split(ia, ib, 0, c0, self.inner, &mut out);
        tri(ib - ia, ia, c0, self.inner, &mut out);
        split(ib, self.r, 0, self.c, self.inner, &mut out);
        out
    }

    /// `a_max`, the largest `a` among the rule's pieces (`B` must be a multiple of `2^{a_max}`);
    /// `None` for an empty support.
    pub fn amax(&self) -> Option<u32> {
        if self.count().is_none_or(|n| n == 0 || n > PACKED_MAX) {
            return None;
        }
        self.shapes().iter().map(|s| s.a).max()
    }

    /// The pieces of the rule: docs/PROTOCOL.md §3.4.2's `dyadic_tril(R, C, d, inner, τ, B)`, the same list in the
    /// same order (the rectangles sorted by decreasing `a`, ties in the order of `shapes`, each at
    /// the next free position). Every piece has the ordinary form with inner extent exactly `2^a`, the
    /// pieces are disjoint and cover exactly the support, and their positions are exactly
    /// `[B, B + |S|)` (docs/PROTOCOL.md §3.4.2). An empty support, a base
    /// that is not a multiple of `2^{a_max}` and a support of more than `2^32` entries are errors.
    pub fn pieces(&self) -> Result<Vec<Piece>, String> {
        if self.tau > 1 {
            return Err(format!("dyadic-tril: τ = {} is neither 0 nor 1", self.tau));
        }
        let n = match self.count() {
            Some(n) if n <= PACKED_MAX => n,
            _ => return Err(format!("dyadic-tril: the support of {self:?} has more than 2^32 entries")),
        };
        if n == 0 {
            return Err(format!("dyadic-tril: the support tril({}) of a {} × {} matrix is empty", self.d, self.r, self.c));
        }
        let mut sh = self.shapes();
        let amax = sh.iter().map(|s| s.a).max().expect("a nonempty support has a rectangle");
        if self.base % (1u64 << amax) != 0 {
            return Err(format!("dyadic-tril: the base B = {} is not a multiple of 2^a_max = 2^{amax}", self.base));
        }
        sh.sort_by_key(|s| std::cmp::Reverse(s.a)); // stable: ties keep the order of `shapes`
        let mut out = Vec::with_capacity(sh.len());
        let mut o = 0u128;
        for s in sh {
            let at = self.base as u128 + o;
            assert!(at % (1u128 << s.a) == 0, "dyadic-tril: a piece's first position is not a multiple of 2^a");
            let base = u64::try_from(at >> s.a).map_err(|_| "dyadic-tril: a position past 2^64".to_string())?;
            out.push(match self.tau {
                0 => Piece { i0: s.i0, i1: s.i1, j0: s.j0, j1: s.j1, inner: self.inner, a: s.a, base },
                _ => Piece { i0: s.j0, i1: s.j1, j0: s.i0, j1: s.i1, inner: self.inner.swapped(), a: s.a, base },
            });
            o += (s.i1 - s.i0) as u128 * (s.j1 - s.j0) as u128;
        }
        assert_eq!(o, n, "dyadic-tril: the pieces do not cover the support");
        Ok(out)
    }

    /// docs/PROTOCOL.md §3.11's checks of a `dyadic-tril` placement of a `rows × cols` matrix in a cube of `bits`
    /// index bits, with every position below `end`: the support is neither empty nor the whole
    /// rectangle (`−R < d ≤ C − 2`), the rule's dimensions are the matrix's, `B` is a multiple of
    /// `2^{a_max}`, and the image `[B, B + |S|)` lies inside `[0, end)`. `τ = 1` and `d ≠ 0` are
    /// refused: neither is implemented beyond the rule itself (docs/PROTOCOL.md §3.11; GPT-2 needs neither). Returns
    /// the generated pieces.
    pub fn check(&self, rows: u64, cols: u64, bits: usize, end: u64) -> Result<Vec<Piece>, String> {
        let (r, c, d) = (self.r as i128, self.c as i128, self.d as i128);
        if self.tau > 1 {
            return Err(format!("dyadic-tril: τ = {} is neither 0 nor 1", self.tau));
        }
        if r < 1 || c < 1 || d <= -r {
            return Err(format!("dyadic-tril({}, {}, d = {}): the support is empty (docs/PROTOCOL.md §3.11: −R < d ≤ C − 2)", self.r, self.c, self.d));
        }
        if d > c - 2 {
            return Err(format!("dyadic-tril({}, {}, d = {}): the support is the whole rectangle (docs/PROTOCOL.md §3.11: d ≤ C − 2; the whole rectangle keeps the unpacked encoding)", self.r, self.c, self.d));
        }
        if self.tau != 0 {
            return Err("dyadic-tril: τ = 1 (the transposed use) is not implemented (docs/PROTOCOL.md §3.11); refused before the transcript".into());
        }
        if (self.r, self.c) != (rows, cols) {
            return Err(format!("dyadic-tril: the rule's dimensions {} × {} are not the matrix's {rows} × {cols}", self.r, self.c));
        }
        if self.d != 0 {
            return Err(format!("dyadic-tril: d = {} is not implemented (docs/PROTOCOL.md §3.11: d = 0 only, until a circuit needs another); refused before the transcript", self.d));
        }
        let pieces = self.pieces()?;
        let n = self.count().expect("pieces() bounded the support");
        if bits > 63 || end as u128 > 1u128 << bits || self.base as u128 + n > end as u128 {
            return Err(format!("dyadic-tril: the image [B, B + |S|) = [{}, {}) reaches past the range end {end}", self.base, self.base as u128 + n));
        }
        Ok(pieces)
    }
}

/// A placement of an `R × C` matrix: pieces whose rectangles partition it (docs/PROTOCOL.md §3.2–§3.6); or, with a
/// `rule` (docs/PROTOCOL.md §3.4.2), the pieces that the rule `dyadic-tril` generates for the support
/// `tril(d)` of the matrix. Those cover the support only: an entry outside it has no position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub pieces: Vec<Piece>,
    /// `Some` for a packed placement: the rule's parameters. `pieces` is then what the rule
    /// generates from them ([`Placement::packed`]; `assert_parameters()` checks it again).
    pub rule: Option<DyadicTril>,
}

impl Placement {
    /// A placement by pieces (docs/PROTOCOL.md §3.2–§3.6).
    pub fn new(pieces: Vec<Piece>) -> Placement {
        Placement { pieces, rule: None }
    }

    pub fn one(p: Piece) -> Placement {
        Placement { pieces: vec![p], rule: None }
    }

    /// The packed placement of a rule. Its pieces are generated here from the rule's parameters
    /// (docs/PROTOCOL.md §4.6, §4.7.3: the verifier never takes pieces from the prover).
    pub fn packed(rule: DyadicTril) -> Result<Placement, String> {
        Ok(Placement { pieces: rule.pieces()?, rule: Some(rule) })
    }

    pub fn is_packed(&self) -> bool {
        self.rule.is_some()
    }

    /// docs/PROTOCOL.md §3.11 for a packed placement of a `rows × cols` matrix ([`DyadicTril::check`]), and the
    /// pieces are the ones the rule generates. Returns the image, the one run `[B, B + |S|)`.
    pub fn check_packed(&self, rows: u64, cols: u64, d: usize, end: u64) -> Result<Vec<(u64, u64)>, String> {
        let Some(rule) = &self.rule else {
            return Err("a placement by pieces where a packed placement (dyadic-tril) is expected".into());
        };
        let pieces = rule.check(rows, cols, d, end)?;
        if pieces != self.pieces {
            return Err("a packed placement whose pieces are not the ones its rule generates".into());
        }
        let n = rule.count().expect("the rule's check bounded the support") as u64;
        Ok(vec![(rule.base, n)])
    }

    /// docs/PROTOCOL.md §3.2–§3.6 and docs/PROTOCOL.md §3.11: every piece well formed and inside the range `[0, end)` of a cube of
    /// `d` bits; the rectangles partition `[R] × [C]`; the map is injective. Returns the image as
    /// sorted, disjoint runs. A packed placement is refused here: it covers a support, not the
    /// rectangle, and is allowed only where docs/PROTOCOL.md §3.4.2, §3.5.4, §3.6.2 allows it ([`Placement::check_packed`]).
    pub fn check(&self, rows: u64, cols: u64, d: usize, end: u64) -> Result<Vec<(u64, u64)>, String> {
        if self.rule.is_some() {
            return Err("a packed placement (dyadic-tril) where a placement of the whole rectangle is required".into());
        }
        if self.pieces.is_empty() {
            return Err("a placement with no piece".into());
        }
        let mut area = 0u128;
        for (t, p) in self.pieces.iter().enumerate() {
            p.check(rows, cols, d, end)?;
            area += (p.i1 - p.i0) as u128 * (p.j1 - p.j0) as u128;
            for q in &self.pieces[..t] {
                if p.i0 < q.i1 && q.i0 < p.i1 && p.j0 < q.j1 && q.j0 < p.j1 {
                    return Err(format!("pieces {q:?} and {p:?} overlap in the matrix"));
                }
            }
        }
        if area != rows as u128 * cols as u128 {
            return Err(format!("the pieces cover {area} entries of a {rows} × {cols} matrix: they do not partition it"));
        }
        let mut runs: Vec<(u64, u64)> = self.pieces.iter().flat_map(|p| p.runs()).collect();
        runs.sort_unstable();
        for w in runs.windows(2) {
            if w[0].0 + w[0].1 > w[1].0 {
                return Err(format!("the placement is not injective: two pieces share position {}", w[1].0));
            }
        }
        Ok(runs)
    }

    /// The piece that holds `(r, c)`.
    pub fn piece_of(&self, r: u64, c: u64) -> Option<&Piece> {
        self.pieces.iter().find(|p| p.contains(r, c))
    }

    /// The placement of the transposed matrix (for a packed placement: the same rule with `τ`
    /// exchanged, docs/PROTOCOL.md §3.4.2).
    pub fn transposed(&self) -> Placement {
        Placement { pieces: self.pieces.iter().map(Piece::transposed).collect(), rule: self.rule.map(|r| DyadicTril { tau: 1 - r.tau.min(1), ..r }) }
    }
}

/// A public support of a committed factor (docs/PROTOCOL.md §3.5.3). Only `tril` is implemented (every
/// other rule name is refused).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    /// `{(r, c) : c ≤ r + d}`, `d` signed.
    Tril(i64),
}

impl Support {
    pub fn name(&self) -> &'static str {
        match self {
            Support::Tril(_) => "tril",
        }
    }

    /// The row interval `[lo_r, hi_r)` of row `r` of a factor with `cols` columns (docs/PROTOCOL.md §3.5.3: `tril(d)`
    /// is `lo_r = 0`, `hi_r = min(C, max(0, r + 1 + d))`).
    #[inline(always)]
    pub fn row_interval(&self, r: u64, cols: u64) -> (u64, u64) {
        match self {
            Support::Tril(d) => (0, (r as i128 + 1 + *d as i128).clamp(0, cols as i128) as u64),
        }
    }

    #[inline(always)]
    pub fn contains(&self, r: u64, c: u64, cols: u64) -> bool {
        let (lo, hi) = self.row_interval(r, cols);
        lo <= c && c < hi
    }

    /// docs/PROTOCOL.md §3.11: `−R ≤ d ≤ C` for an `R × C` factor, and the support is not the whole rectangle (so
    /// that the full support has one encoding, the unsupported one).
    pub fn check(&self, rows: u64, cols: u64) -> Result<(), String> {
        match self {
            Support::Tril(d) => {
                if (*d as i128) < -(rows as i128) || *d as i128 > cols as i128 {
                    return Err(format!("support tril({d}) of a {rows} × {cols} factor: d outside [−R, C]"));
                }
                // hi_r is nondecreasing in r and lo_r = 0: the support is the whole rectangle iff hi_0 = C.
                if self.row_interval(0, cols).1 == cols {
                    return Err(format!("support tril({d}) of a {rows} × {cols} factor is the whole rectangle (refused: one encoding for the full support)"));
                }
                Ok(())
            }
        }
    }

    /// The number of entries in the support of an `R × C` factor.
    pub fn count(&self, rows: u64, cols: u64) -> u128 {
        (0..rows).map(|r| {
            let (lo, hi) = self.row_interval(r, cols);
            (hi - lo) as u128
        }).sum()
    }
}

/// `[j0, j1) ∩ [lo, hi)` as `[cl(lo), cl(hi))` with the clamp `cl(m) = min(max(m, j0), j1)`
/// (docs/PROTOCOL.md §4.6).
#[inline(always)]
pub fn clamp(m: u64, j0: u64, j1: u64) -> u64 {
    m.max(j0).min(j1)
}

/// `ṽ(u)` for the vector `v[pos(r, c)] := x_r·y_c` for `(r, c)` in the support (the whole
/// `R × C` rectangle when `support` is `None`), `0` elsewhere, with the placement in a cube of
/// `u.len()` bits. `x` has `R` entries and `y` has `C`.
///
/// Per piece: the full support gives `(Σ_r x_r·α(r))·(Σ_c y_c·γ(c))`; a row-interval support gives
/// `Σ_r x_r·α(r)·(Γ(cl(hi_r)) − Γ(cl(lo_r)))` with `Γ(m) = Σ_{c∈[j0, m)} y_c·γ(c)` (docs/PROTOCOL.md §4.6). No term
/// is `R·C`.
pub fn eval_claim(m: &FieldMont, pl: &Placement, support: Option<Support>, cols: u64, x: &[Fe], y: &[Fe], u: &[Fe]) -> Fe {
    let mut total = m.zero();
    for p in &pl.pieces {
        let (alpha, gamma) = p.weights(m, u);
        let xs = &x[p.i0 as usize..p.i1 as usize];
        let ys = &y[p.j0 as usize..p.j1 as usize];
        match support {
            None => {
                let sx = xs.iter().zip(&alpha).fold(m.zero(), |s, (a, b)| m.add(s, m.mul(*a, *b)));
                let sy = ys.iter().zip(&gamma).fold(m.zero(), |s, (a, b)| m.add(s, m.mul(*a, *b)));
                total = m.add(total, m.mul(sx, sy));
            }
            Some(s) => {
                // Γ(j0 + t) for t = 0 … j1 − j0.
                let mut pre = Vec::with_capacity(ys.len() + 1);
                pre.push(m.zero());
                for (yc, g) in ys.iter().zip(&gamma) {
                    let last = *pre.last().unwrap();
                    pre.push(m.add(last, m.mul(*yc, *g)));
                }
                let gam = |mm: u64| pre[(clamp(mm, p.j0, p.j1) - p.j0) as usize];
                for (t, (xr, ar)) in xs.iter().zip(&alpha).enumerate() {
                    let (lo, hi) = s.row_interval(p.i0 + t as u64, cols);
                    let span = m.sub(gam(hi), gam(lo));
                    total = m.add(total, m.mul(m.mul(*xr, *ar), span));
                }
            }
        }
    }
    total
}

/// The naive `Σ_{(r,c) ∈ S} x_r·y_c·eq(u, pos(r, c))` (tests: docs/PROTOCOL.md §4.6).
pub fn eval_claim_naive(m: &FieldMont, pl: &Placement, support: Option<Support>, rows: u64, cols: u64, x: &[Fe], y: &[Fe], u: &[Fe]) -> Fe {
    let mut total = m.zero();
    for r in 0..rows {
        for c in 0..cols {
            if support.is_some_and(|s| !s.contains(r, c, cols)) {
                continue;
            }
            let p = pl.piece_of(r, c).expect("the pieces cover the matrix");
            let e = crate::blocks::eq_at(m, u, p.pos(r, c));
            total = m.add(total, m.mul(m.mul(x[r as usize], y[c as usize]), e));
        }
    }
    total
}

/// The columns of piece `p` that row `r` keeps, as `[c0, c1)`.
#[inline(always)]
fn kept(p: &Piece, support: Option<Support>, r: u64, cols: u64) -> (u64, u64) {
    match support {
        None => (p.j0, p.j1),
        Some(s) => {
            let (lo, hi) = s.row_interval(r, cols);
            (clamp(lo, p.j0, p.j1), clamp(hi, p.j0, p.j1))
        }
    }
}

/// `xᵀ·X` over `F_q`, with `X[r, c] = vals[pos(r, c)]` on the support and `0` elsewhere: one entry
/// per column `c < C` (the prover's `A_p` for a committed left factor, docs/PROTOCOL.md §4.5, §4.6). `vals` is a
/// prefix of the block's values (positions past its end are 0).
pub fn left_reduce(m: &FieldMont, pl: &Placement, support: Option<Support>, cols: u64, vals: &[Fe], x: &[Fe]) -> Vec<Fe> {
    if pl.is_packed() {
        // A pass over the support (docs/PROTOCOL.md §4.9), the rule's pieces in parallel (a packed
        // placement has many small pieces; the loop below starts a parallel pass per piece).
        assert!(support.is_none(), "a packed factor carries no support");
        let at = |pos: u64| vals.get(pos as usize).copied().unwrap_or(m.zero());
        let parts: Vec<Vec<Fe>> = pl
            .pieces
            .par_iter()
            .with_min_len(8)
            .map(|p| (p.j0..p.j1).map(|c| (p.i0..p.i1).fold(m.zero(), |s, r| m.add(s, m.mul(x[r as usize], at(p.pos(r, c)))))).collect())
            .collect();
        let mut out = vec![m.zero(); cols as usize];
        for (p, part) in pl.pieces.iter().zip(parts) {
            for (c, v) in (p.j0..p.j1).zip(part) {
                out[c as usize] = m.add(out[c as usize], v);
            }
        }
        return out;
    }
    let at = |pos: u64| vals.get(pos as usize).copied().unwrap_or(m.zero());
    let mut out = vec![m.zero(); cols as usize];
    for p in &pl.pieces {
        let part: Vec<Fe> = (p.j0 as usize..p.j1 as usize)
            .into_par_iter()
            .with_min_len(64)
            .map(|c| {
                let c = c as u64;
                let mut s = m.zero();
                for r in p.i0..p.i1 {
                    let (c0, c1) = kept(p, support, r, cols);
                    if c0 <= c && c < c1 {
                        s = m.add(s, m.mul(x[r as usize], at(p.pos(r, c))));
                    }
                }
                s
            })
            .collect();
        for (c, v) in (p.j0..p.j1).zip(part) {
            out[c as usize] = m.add(out[c as usize], v);
        }
    }
    out
}

/// `X·y` over `F_q`: one entry per row `r < R` (the prover's `B_p` for a committed right factor).
pub fn right_reduce(m: &FieldMont, pl: &Placement, support: Option<Support>, rows: u64, cols: u64, vals: &[Fe], y: &[Fe]) -> Vec<Fe> {
    let at = |pos: u64| vals.get(pos as usize).copied().unwrap_or(m.zero());
    let mut out = vec![m.zero(); rows as usize];
    if pl.is_packed() {
        // The rule's pieces in parallel, as in `left_reduce`.
        assert!(support.is_none(), "a packed factor carries no support");
        let parts: Vec<Vec<Fe>> = pl
            .pieces
            .par_iter()
            .with_min_len(8)
            .map(|p| (p.i0..p.i1).map(|r| (p.j0..p.j1).fold(m.zero(), |s, c| m.add(s, m.mul(at(p.pos(r, c)), y[c as usize])))).collect())
            .collect();
        for (p, part) in pl.pieces.iter().zip(parts) {
            for (r, v) in (p.i0..p.i1).zip(part) {
                out[r as usize] = m.add(out[r as usize], v);
            }
        }
        return out;
    }
    for p in &pl.pieces {
        let part: Vec<Fe> = (p.i0 as usize..p.i1 as usize)
            .into_par_iter()
            .with_min_len(16)
            .map(|r| {
                let r = r as u64;
                let (c0, c1) = kept(p, support, r, cols);
                (c0..c1).fold(m.zero(), |s, c| m.add(s, m.mul(at(p.pos(r, c)), y[c as usize])))
            })
            .collect();
        for (r, v) in (p.i0..p.i1).zip(part) {
            out[r as usize] = m.add(out[r as usize], v);
        }
    }
    out
}

/// `table[pos(r, c)] += coeff·x_r·y_c` on the support: the prover's share of a factor's claim
/// vector in the batched table `V_⋆` (docs/PROTOCOL.md §4.5, §4.6). Positions of one piece with the same outer index
/// are one run of `2^a`-aligned memory, so the runs are filled in parallel.
pub fn add_claim(m: &FieldMont, pl: &Placement, support: Option<Support>, cols: u64, x: &[Fe], y: &[Fe], coeff: Fe, table: &mut [Fe]) {
    if let Some(rule) = &pl.rule {
        // `coeff·x_i·y_k` at the packed position of each kept entry (docs/PROTOCOL.md §4.9), and nothing
        // else. The rule's pieces occupy consecutive runs of [B, B + |S|) in their order, so the
        // table is split along them and the pieces are filled in parallel.
        assert!(support.is_none(), "a packed factor carries no support");
        let mut rest = &mut table[rule.base as usize..];
        let mut at = rule.base;
        let mut regions = Vec::with_capacity(pl.pieces.len());
        for p in &pl.pieces {
            let (inner, outer) = p.inner_outer();
            assert_eq!(p.base << p.a, at, "the pieces of a packed placement are consecutive");
            let (head, tail) = std::mem::take(&mut rest).split_at_mut((inner * outer) as usize);
            regions.push((p, head));
            rest = tail;
            at += inner * outer;
        }
        regions.into_par_iter().with_min_len(8).for_each(|(p, region)| {
            for (o, chunk) in region.chunks_mut(1usize << p.a).enumerate() {
                let o = o as u64;
                match p.inner {
                    Inner::Row => {
                        let yc = m.mul(coeff, y[(p.j0 + o) as usize]);
                        for (t, slot) in chunk.iter_mut().enumerate() {
                            *slot = m.add(*slot, m.mul(yc, x[p.i0 as usize + t]));
                        }
                    }
                    Inner::Col => {
                        let xr = m.mul(coeff, x[(p.i0 + o) as usize]);
                        for (t, slot) in chunk.iter_mut().enumerate() {
                            *slot = m.add(*slot, m.mul(xr, y[p.j0 as usize + t]));
                        }
                    }
                }
            }
        });
        return;
    }
    for p in &pl.pieces {
        let (_, outer) = p.inner_outer();
        let w = 1usize << p.a;
        let start = (p.base as usize) << p.a;
        let region = &mut table[start..start + outer as usize * w];
        region.par_chunks_mut(w).enumerate().for_each(|(o, chunk)| {
            let o = o as u64;
            match p.inner {
                Inner::Row => {
                    let c = p.j0 + o;
                    let yc = m.mul(coeff, y[c as usize]);
                    for (t, slot) in chunk.iter_mut().take((p.i1 - p.i0) as usize).enumerate() {
                        let r = p.i0 + t as u64;
                        let (c0, c1) = kept(p, support, r, cols);
                        if c0 <= c && c < c1 {
                            *slot = m.add(*slot, m.mul(yc, x[r as usize]));
                        }
                    }
                }
                Inner::Col => {
                    let r = p.i0 + o;
                    let xr = m.mul(coeff, x[r as usize]);
                    let (c0, c1) = kept(p, support, r, cols);
                    for c in c0..c1 {
                        let slot = &mut chunk[(c - p.j0) as usize];
                        *slot = m.add(*slot, m.mul(xr, y[c as usize]));
                    }
                }
            }
        });
    }
}

/// The entries of a committed factor as integers, row-major `R × C`, with `0` outside the support
/// (the prover's exact products). `get(pos)` reads the oracle's integer at a position.
pub fn dense_ints<G: Fn(u64) -> i128 + Sync>(pl: &Placement, support: Option<Support>, rows: u64, cols: u64, get: G) -> Vec<i128> {
    let mut out = vec![0i128; (rows * cols) as usize];
    for p in &pl.pieces {
        let part: Vec<(usize, i128)> = (p.i0..p.i1)
            .into_par_iter()
            .flat_map_iter(|r| {
                let (c0, c1) = kept(p, support, r, cols);
                let get = &get;
                (c0..c1).map(move |c| ((r * cols + c) as usize, get(p.pos(r, c))))
            })
            .collect();
        for (i, v) in part {
            out[i] = v;
        }
    }
    out
}
