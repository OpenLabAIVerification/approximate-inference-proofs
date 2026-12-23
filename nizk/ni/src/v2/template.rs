//! Templates (docs/PROTOCOL.md §3.12) and the closed form of their part of the six `M̃_i(α, β)` (docs/PROTOCOL.md §4.7.5).
//!
//! A template states a gadget's rows once, for a symbolic element: the extents of its coordinates,
//! the addresses of its row and column kinds, and its local entries. This module holds the types
//! as plain data and evaluates them. It does **not** parse, hash or refuse a description: that is
//! the loader's work, and the loader, the digest and this evaluation must read the same
//! [`Template`] values (docs/PROTOCOL.md §6.9, requirement 12).
//!
//! **What is computed.** For a local entry `(M, r, c, g)`, docs/PROTOCOL.md §3.12.3 adds `g/D_c` at the row
//! `row_r(t)` and the column `col_c(t)` for every `t` of the index set `I_rc`: all values of the
//! coordinates of `r` and of `c` together, with `j ≤ i + d` when both `i` and `j` occur. So the
//! template adds to `M̃(α, β)`
//!
//! ```text
//! ρ(g/D_c) · sel_c(β) · S_rc,   S_rc = Σ_{t ∈ I_rc} eq(α, row_r(t)) · eq(β_⋆, col_c(t))
//! ```
//!
//! [`eval_templates`] returns the six sums of these terms, each `S_rc` computed once per pair.
//!
//! **Which bit goes with which.** Points are little-endian, as everywhere in this verifier: `u[b]`
//! belongs to bit `b` (weight `2^b`) of the index. `α[b]` is the challenge of round `b` of the
//! first sum-check and belongs to bit `b` of the row; `β[b]`, of the second one, to bit `b` of the
//! column. `β_⋆ = β[..k_⋆]` belongs to the position inside the oracle block and `β[k_⋆..]` to
//! `c*_⋆` (`claims::sigma`). It is the order of `sumcheck::eq_prefix`, `blocks::eq_at` and
//! `claims::prefix_eq_sum`; the tests compare with all three, and with the verifier's own
//! evaluation of the expanded matrices.
//!
//! **Preconditions.** The closed forms hold for addresses without carry (docs/PROTOCOL.md §3.11 "No carry"). The
//! loader refuses the others before the transcript, but nothing here relies on that: every
//! condition that a closed form uses is checked again where it is used, in release builds too.
//! - [`eq_int`], [`prefix`], [`interval`], [`shift_diag`], [`diag`] panic when an argument is out
//!   of range;
//! - [`eval_templates`] returns an error for a description that breaks a rule its value depends on.
//!
//! The other rules of docs/PROTOCOL.md §3.11 (injectivity, the ranges below `m`, `m_ex` and `n_⋆^used`, disjoint
//! kinds, no duplicate local entry, `|g| ≤ 2^96`) say which matrices are allowed, not what the sum
//! is: without them the value is still the one docs/PROTOCOL.md §3.12.3 defines, entries on one position added up.
//! They are **not** checked here.

use ff::{FieldElem as Fe, FieldMont};
use rayon::prelude::*;

use super::claims::sigma;
use super::instance::Layout;
use super::place::{DyadicTril, Inner};
use super::sumcheck::eq1;
use crate::blocks::eq_at;
use crate::field::pow2;

// ------------------------------------------------------------------------------ the types, docs/PROTOCOL.md §3.12

/// A coordinate of a template: one of its axes, or `i`, `j` of its pair. The order is docs/PROTOCOL.md §4.8's
/// numbering (the axes, then `i`, then `j`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Coord {
    Axis(usize),
    I,
    J,
}

/// The pair `(R, C, d, inner)` of docs/PROTOCOL.md §3.12.1: `i ∈ [R]`, `j ∈ [C]` and the support
/// `S = {(i, j) : j ≤ i + d}`, with `−R < d ≤ C − 2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    pub r: u64,
    pub c: u64,
    pub d: i64,
    pub inner: Inner,
}

/// What an address adds to `B + Σ_e λ_e·t_e` (docs/PROTOCOL.md §3.12.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Form {
    /// `Σ_l 2^{p_l}·t_{a_l}`: the digits `(a_l, p_l)`, with `p_1 < p_2 < … < width`.
    Digits(Vec<(Coord, u32)>),
    /// `δ(i, j)`, the position that `dyadic-tril` gives for the template's pair at base 0.
    Packed,
}

/// An address (docs/PROTOCOL.md §3.12.2). Its width is not stored: it is the length of the point it is evaluated at,
/// `s` for a row kind, `k_w` or `k_θ` for a column kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Address {
    pub base: u64,
    /// The strided coordinates `(e, λ_e)`; axes only.
    pub strided: Vec<(Coord, u64)>,
    pub form: Form,
}

/// The structure whose row cube a row kind addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Approx,
    Exact,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowKind {
    pub class: Class,
    pub addr: Address,
}

/// A column kind: an address into the block of an oracle, or the column `c_one`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColKind {
    W(Address),
    Theta(Address),
    One,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Mat {
    A,
    B,
    C,
}

/// A local entry: the numerator `g` over `D_c` in `mat`, for every index of its row kind and its
/// column kind together (docs/PROTOCOL.md §3.12.3). `row` and `col` index the template's lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalEntry {
    pub mat: Mat,
    pub row: usize,
    pub col: usize,
    pub g: i128,
}

/// A template (docs/PROTOCOL.md §3.12.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
    /// The extents `N_a ≥ 1`.
    pub axes: Vec<u64>,
    pub pair: Option<Pair>,
    pub rows: Vec<RowKind>,
    pub cols: Vec<ColKind>,
    pub entries: Vec<LocalEntry>,
}

impl Address {
    /// Whether `c` is a coordinate of this address.
    fn reads(&self, c: Coord) -> bool {
        self.strided.iter().any(|s| s.0 == c)
            || match &self.form {
                Form::Digits(d) => d.iter().any(|x| x.0 == c),
                Form::Packed => matches!(c, Coord::I | Coord::J),
            }
    }

    fn is_packed(&self) -> bool {
        self.form == Form::Packed
    }

    /// The digits; an error for a packed address.
    fn digits(&self) -> Result<&[(Coord, u32)], String> {
        match &self.form {
            Form::Digits(d) => Ok(d),
            Form::Packed => Err("a packed address where a digits address is needed".into()),
        }
    }
}

// --------------------------------------------------------------- the sums in one variable, docs/PROTOCOL.md §4.7.5

/// The field `F_q`. In the crate's tests it counts the multiplications of the closed forms.
pub struct Arith<'a> {
    m: &'a FieldMont,
    #[cfg(test)]
    muls: std::cell::Cell<u64>,
}

impl<'a> Arith<'a> {
    pub fn new(m: &'a FieldMont) -> Arith<'a> {
        Arith {
            m,
            #[cfg(test)]
            muls: std::cell::Cell::new(0),
        }
    }

    #[inline(always)]
    fn mul(&self, x: Fe, y: Fe) -> Fe {
        #[cfg(test)]
        self.muls.set(self.muls.get() + 1);
        self.m.mul(x, y)
    }

    /// The multiplications so far; always 0 outside the crate's tests.
    pub fn count(&self) -> u64 {
        #[cfg(test)]
        return self.muls.get();
        #[cfg(not(test))]
        0
    }
}

/// The widest point: `2^w` and every sum of an index and an extent that fits the width are exact
/// in `u64`. (`m, n ≤ 2^32` in this implementation.)
pub const MAX_WIDTH: usize = 62;

/// Whether `[lo, lo + n)` lies in `[0, 2^width)`, without overflow.
#[inline(always)]
fn fits(lo: u64, n: u64, width: usize) -> bool {
    width <= MAX_WIDTH && lo.checked_add(n).is_some_and(|end| end <= 1u64 << width)
}

/// `eq(u, x) = Π_b χ(u[b], bit b of x)`: `|u|` multiplications.
/// Panics unless `x < 2^|u|` (guaranteed by docs/PROTOCOL.md §3.11 "No carry").
pub fn eq_int(a: &Arith, u: &[Fe], x: u64) -> Fe {
    assert!(fits(x, 1, u.len()), "eq_int: the index {x} is not below 2^{}", u.len());
    let mut r = a.m.one();
    for (b, ub) in u.iter().enumerate() {
        r = a.mul(r, eq1(a.m, *ub, (x >> b) & 1 == 1));
    }
    r
}

/// `Σ_{0 ≤ x < n} eq(u, x)`: docs/PROTOCOL.md §4.7.5's `prefix`, at most `2·|u|` multiplications.
/// Panics unless `n ≤ 2^|u|`.
///
/// An `x < n` agrees with `n` above some bit `b` with `n_b = 1`, has a 0 there, and is free below;
/// going down, `s` is the product of the bits above `b`.
pub fn prefix(a: &Arith, u: &[Fe], n: u64) -> Fe {
    assert!(fits(0, n, u.len()), "prefix: the bound {n} is above 2^{}", u.len());
    if n == 1u64 << u.len() {
        return a.m.one();
    }
    let (mut acc, mut s) = (a.m.zero(), a.m.one());
    for b in (0..u.len()).rev() {
        let nb = (n >> b) & 1 == 1;
        if nb {
            acc = a.m.add(acc, a.mul(eq1(a.m, u[b], false), s));
        }
        s = a.mul(s, eq1(a.m, u[b], nb));
    }
    acc
}

/// `Σ_{lo ≤ x < lo + n} eq(u, x) = prefix(lo + n) − prefix(lo)`; one term directly when `n = 1`.
/// Panics unless `lo + n ≤ 2^|u|` (docs/PROTOCOL.md §3.11 "No carry").
pub fn interval(a: &Arith, u: &[Fe], lo: u64, n: u64) -> Fe {
    assert!(fits(lo, n, u.len()), "interval: [{lo}, {lo} + {n}) reaches past 2^{}", u.len());
    if n == 1 {
        return eq_int(a, u, lo);
    }
    a.m.sub(prefix(a, u, lo + n), prefix(a, u, lo))
}

/// `Σ_{e < n} eq(u, r + e)·eq(v, c + e)`: docs/PROTOCOL.md §4.7.5's `shift_diag`, the sum over a shifted diagonal,
/// for any `r`, `c`, `n`, with no alignment. At most `20·max(|u|, |v|)` multiplications.
/// Panics unless `r + n ≤ 2^|u|` and `c + n ≤ 2^|v|` (docs/PROTOCOL.md §3.11 "No carry").
///
/// It adds `r + e` and `c + e` bit by bit, from bit 0, summing over the bits of `e`. The state after
/// the bits below `b` is (the carry of `r + e`, the carry of `c + e`, whether `e ≤ n − 1` on those
/// bits). The shorter point is continued by zeros: the bits of its index there are 0 for every
/// `e < n`, and `χ(0, 0) = 1`.
pub fn shift_diag(a: &Arith, u: &[Fe], v: &[Fe], r: u64, c: u64, n: u64) -> Fe {
    assert!(fits(r, n, u.len()), "shift_diag: [{r}, {r} + {n}) reaches past 2^{}", u.len());
    assert!(fits(c, n, v.len()), "shift_diag: [{c}, {c} + {n}) reaches past 2^{}", v.len());
    let zero = a.m.zero();
    if n == 0 {
        return zero;
    }
    let last = n - 1;
    // The state (c1, c2, f) is the index c1 + 2·c2 + 4·f; `None`: no `e` reaches it.
    const DONE: usize = 4; // no carry left, e ≤ last
    let mut state: [Option<Fe>; 8] = [None; 8];
    state[DONE] = Some(a.m.one());
    for b in 0..u.len().max(v.len()) {
        let ub = u.get(b).copied().unwrap_or(zero);
        let vb = v.get(b).copied().unwrap_or(zero);
        let bit = |x: u64| (x >> b) & 1;
        let (rb, cb, nb) = (bit(r), bit(c), bit(last));
        // χ(u_b, x)·χ(v_b, y) for the four pairs of bits (x, y) = (bit 0, bit 1) of the index.
        let g: [Fe; 4] = std::array::from_fn(|xy| a.mul(eq1(a.m, ub, xy & 1 == 1), eq1(a.m, vb, xy >> 1 == 1)));
        let mut new: [Option<Fe>; 8] = [None; 8];
        for (key, val) in state.iter().enumerate() {
            let Some(val) = val else { continue };
            let (c1, c2, f) = (key as u64 & 1, key as u64 >> 1 & 1, key as u64 >> 2);
            for e in 0..2u64 {
                let (s1, s2) = (rb + e + c1, cb + e + c2);
                let f2 = match e.cmp(&nb) {
                    std::cmp::Ordering::Less => 1,
                    std::cmp::Ordering::Equal => f,
                    std::cmp::Ordering::Greater => 0,
                };
                let to = ((s1 >> 1) | (s2 >> 1) << 1 | f2 << 2) as usize;
                let t = a.mul(*val, g[((s1 & 1) | (s2 & 1) << 1) as usize]);
                new[to] = Some(new[to].map_or(t, |x| a.m.add(x, t)));
            }
        }
        state = new;
    }
    state[DONE].unwrap_or(zero)
}

/// [`shift_diag`], one term directly when `n = 1` (`|u| + |v| + 1` multiplications).
pub fn diag(a: &Arith, u: &[Fe], v: &[Fe], r: u64, c: u64, n: u64) -> Fe {
    if n == 1 {
        return a.mul(eq_int(a, u, r), eq_int(a, v, c));
    }
    shift_diag(a, u, v, r, c, n)
}

// ------------------------------------------------------------------------ one pair (r, c), docs/PROTOCOL.md §4.7.5

/// One rectangle `[i0, i1) × [j0, j1)` of a support, at the offsets `o, o + 1, …` of `δ`:
/// `δ(i, j) = o + (inner index) + 2^a·(outer index)`, the inner extent exactly `2^a`.
struct Cell {
    i0: u64,
    i1: u64,
    j0: u64,
    j1: u64,
    a: u32,
    o: u64,
}

/// A pair with what `dyadic-tril` generates for it. The only way to make one is [`Support::new`],
/// from the four parameters: the pieces never come from an input.
struct Support {
    pair: Pair,
    /// `|S|`.
    size: u64,
    amax: u32,
    cells: Vec<Cell>,
}

impl Support {
    fn new(p: &Pair) -> Result<Support, String> {
        let (r, c, d) = (p.r as i128, p.c as i128, p.d as i128);
        if r < 1 || c < 1 || d <= -r || d > c - 2 {
            return Err(format!("the pair {p:?} is not −R < d ≤ C − 2"));
        }
        let rule = DyadicTril { r: p.r, c: p.c, d: p.d, inner: p.inner, tau: 0, base: 0 };
        // At most 2^32 entries, or an error: every offset below fits.
        let pieces = rule.pieces()?;
        let size = rule.count().expect("pieces() bounded the support") as u64;
        let amax = pieces.iter().map(|q| q.a).max().expect("a support is not empty");
        let cells = pieces
            .iter()
            .map(|q| {
                assert!(q.inner == p.inner && q.inner_outer().0 == 1u64 << q.a, "dyadic-tril: the inner extent of a piece is not 2^a");
                Cell { i0: q.i0, i1: q.i1, j0: q.j0, j1: q.j1, a: q.a, o: q.base << q.a }
            })
            .collect();
        Ok(Support { pair: *p, size, amax, cells })
    }

    /// docs/PROTOCOL.md §3.11's packed mode at the base `b`: `b ≡ 0 (mod 2^{a_max})` and `b + n ≤ 2^width`.
    fn check_base(&self, b: u64, n: u64, width: usize) -> Result<(), String> {
        if b % (1u64 << self.amax) != 0 {
            return Err(format!("the packed base {b} is not a multiple of 2^a_max = 2^{}", self.amax));
        }
        if !fits(b, n, width) {
            return Err(format!("the packed range [{b}, {b} + {n}) reaches past 2^{width}"));
        }
        Ok(())
    }
}

/// An address in digits mode with its strided part added to the base, at the point `u`: the bits
/// below the first shift are the field `F_0`, and the digit `l` has the field `[p_l, p_{l+1})`, the
/// last one up to the width.
struct Digits<'a> {
    b: u64,
    digits: &'a [(Coord, u32)],
    u: &'a [Fe],
}

impl<'a> Digits<'a> {
    /// The bits `[lo, hi)`: the part of the point and the value of `b` there.
    fn bits(&self, lo: usize, hi: usize) -> (&'a [Fe], u64) {
        (&self.u[lo..hi], (self.b >> lo) & ((1u64 << (hi - lo)) - 1))
    }

    /// The field `F_0`, on which no digit lies.
    fn low(&self) -> (&'a [Fe], u64) {
        self.bits(0, self.digits.first().map_or(self.u.len(), |d| d.1 as usize))
    }

    /// The field of the digit `l`.
    fn field(&self, l: usize) -> (&'a [Fe], u64) {
        self.bits(self.digits[l].1 as usize, self.digits.get(l + 1).map_or(self.u.len(), |d| d.1 as usize))
    }

    fn find(&self, c: Coord) -> Option<usize> {
        self.digits.iter().position(|d| d.0 == c)
    }

    /// docs/PROTOCOL.md §3.11's digits mode: `b < 2^width`, and every digit's field holds its value of `b` plus
    /// the digit's extent. The shifts are increasing and below the width ([`Frame::check`]).
    fn check(&self, extent: impl Fn(Coord) -> u64) -> Result<(), String> {
        if !fits(self.b, 1, self.u.len()) {
            return Err(format!("the base {} is not below 2^{}", self.b, self.u.len()));
        }
        for (l, (c, p)) in self.digits.iter().enumerate() {
            let (u, v) = self.field(l);
            if !fits(v, extent(*c), u.len()) {
                return Err(format!("the digit {c:?} at shift {p} carries: {v} + {} > 2^{}", extent(*c), u.len()));
            }
        }
        Ok(())
    }
}

/// A product of factors; the first one costs no multiplication.
struct Product(Option<Fe>);

impl Product {
    fn times(&mut self, a: &Arith, x: Fe) {
        self.0 = Some(self.0.map_or(x, |p| a.mul(p, x)));
    }
}

/// docs/PROTOCOL.md §4.7.5's product of factors at one value of the enumerated coordinates (`fixed(c)` is the value of
/// `c`, `None` for a free coordinate): the sum over all values of the free coordinates that the two
/// addresses read, a box. Without `col`, the row's factor alone. An error if a digit carries.
fn box_sum(a: &Arith, extent: impl Fn(Coord) -> u64, fixed: impl Fn(Coord) -> Option<u64>, row: &Digits, col: Option<&Digits>) -> Result<Fe, String> {
    let mut p = Product(None);
    for ad in [Some(row), col].into_iter().flatten() {
        ad.check(&extent)?;
        // The fields that hold no free digit.
        let (u, v) = ad.low();
        if !u.is_empty() {
            p.times(a, eq_int(a, u, v));
        }
        for (l, (c, _)) in ad.digits.iter().enumerate() {
            if let Some(t) = fixed(*c) {
                let (u, v) = ad.field(l);
                p.times(a, eq_int(a, u, v + t));
            }
        }
    }
    // The free digits of the row, with the column's when it reads them too.
    for (l, (c, _)) in row.digits.iter().enumerate() {
        if fixed(*c).is_some() {
            continue;
        }
        let (u, v) = row.field(l);
        p.times(
            a,
            match col.and_then(|k| k.find(*c).map(|lc| k.field(lc))) {
                Some((uc, vc)) => diag(a, u, uc, v, vc, extent(*c)),
                None => interval(a, u, v, extent(*c)),
            },
        );
    }
    // The free digits of the column alone.
    if let Some(k) = col {
        for (l, (c, _)) in k.digits.iter().enumerate() {
            if fixed(*c).is_none() && row.find(*c).is_none() {
                let (u, v) = k.field(l);
                p.times(a, interval(a, u, v, extent(*c)));
            }
        }
    }
    Ok(p.0.unwrap_or(a.m.one()))
}

/// The coordinates of a template, checked, with its support.
pub(super) struct Frame<'a> {
    axes: &'a [u64],
    support: Option<Support>,
}

impl<'a> Frame<'a> {
    pub(super) fn new(t: &'a Template) -> Result<Frame<'a>, String> {
        if let Some(k) = t.axes.iter().position(|n| *n == 0) {
            return Err(format!("the axis {k} has extent 0"));
        }
        Ok(Frame { axes: &t.axes, support: t.pair.as_ref().map(Support::new).transpose()? })
    }

    /// The extent of a coordinate that [`Frame::check`] accepted.
    fn extent(&self, c: Coord) -> u64 {
        let pair = || &self.support.as_ref().expect("a coordinate of a pair in a template without one").pair;
        match c {
            Coord::Axis(k) => self.axes[k],
            Coord::I => pair().r,
            Coord::J => pair().c,
        }
    }

    /// The shape of an address of `width` bits (docs/PROTOCOL.md §3.12.2): its coordinates exist and occur once,
    /// `i` and `j` are not strided, the strides are positive, the shifts increase below the width,
    /// and only a template with a pair has a packed address.
    fn check(&self, ad: &Address, width: usize) -> Result<(), String> {
        if width > MAX_WIDTH {
            return Err(format!("an address of width {width} > {MAX_WIDTH}"));
        }
        let mut seen: Vec<Coord> = Vec::new();
        for (c, stride) in &ad.strided {
            if !matches!(c, Coord::Axis(_)) {
                return Err(format!("the coordinate {c:?} is strided"));
            }
            if *stride == 0 {
                return Err(format!("the coordinate {c:?} has stride 0"));
            }
            seen.push(*c);
        }
        match &ad.form {
            Form::Digits(digits) => {
                let mut next = 0;
                for (c, p) in digits {
                    if *p < next || *p as usize >= width {
                        return Err(format!("the shift {p} of {c:?} is not above the one before it and below {width}"));
                    }
                    next = p + 1;
                    seen.push(*c);
                }
            }
            Form::Packed if self.support.is_none() => return Err("a packed address in a template without a pair".into()),
            Form::Packed => {}
        }
        for (n, c) in seen.iter().enumerate() {
            match c {
                Coord::Axis(k) if *k >= self.axes.len() => return Err(format!("the axis {k} does not exist")),
                Coord::I | Coord::J if self.support.is_none() => return Err(format!("the coordinate {c:?} in a template without a pair")),
                _ => {}
            }
            if seen[..n].contains(c) {
                return Err(format!("the coordinate {c:?} occurs twice in an address"));
            }
        }
        Ok(())
    }

    /// `S_rc` (docs/PROTOCOL.md §4.7.5) for a row address at `x` and a column address at `y`, or for a row address
    /// and the column `c_one` (`col = None`: no second factor):
    ///
    /// `Σ_{t ∈ I_rc} eq(x, row(t))·eq(y, col(t))`.
    ///
    /// `Ok` is always this sum. docs/PROTOCOL.md §3.11 "No carry" guarantees that a loaded description gives no
    /// error: the shapes ([`Frame::check`]) and, at every value of the strided coordinates, no
    /// carry ([`Digits::check`], [`Support::check_base`]). The work is proportional to the number of
    /// values of the enumerated coordinates; the loader's evaluation limit bounds it.
    ///
    /// `heads`: use the shortcut for heads back to back (`Frame::heads`); the value is §4.7.5's.
    pub(super) fn pair_sum(&self, a: &Arith, row: &Address, x: &[Fe], col: Option<(&Address, &[Fe])>, heads: bool) -> Result<Fe, String> {
        self.check(row, x.len())?;
        if let Some((c, y)) = col {
            self.check(c, y.len())?;
        }
        let reads = |c: Coord| row.reads(c) || col.is_some_and(|(k, _)| k.reads(c));
        // One run of positions per value of the strided coordinates: both sides are `δ(i, j)`, or
        // the row is and the column is constant.
        let runs = row.is_packed() && col.is_none_or(|(c, _)| c.is_packed());
        // Otherwise, with both i and j present, S is cut into its rectangles.
        let pieces = !runs && reads(Coord::I) && reads(Coord::J);
        if runs && heads && let Some(v) = self.heads(a, row, x, col)? {
            return Ok(v);
        }

        // The enumerated coordinates: those strided in either address.
        let mut en: Vec<Coord> = row.strided.iter().chain(col.iter().flat_map(|(c, _)| &c.strided)).map(|s| s.0).collect();
        en.sort_unstable();
        en.dedup();
        let mut tau = vec![0u64; en.len()];
        let mut acc = a.m.zero();
        loop {
            let fixed = |c: Coord| en.iter().position(|e| *e == c).map(|k| tau[k]);
            // b = B + Σ λ_e·τ_e
            let base = |ad: &Address| -> Result<u64, String> {
                ad.strided
                    .iter()
                    .try_fold(ad.base, |b, (c, stride)| b.checked_add(stride.checked_mul(fixed(*c)?)?))
                    .ok_or_else(|| "an address passes 2^64".to_string())
            };
            let br = base(row)?;
            let cb = match col {
                Some((c, y)) => Some((c, y, base(c)?)),
                None => None,
            };
            if runs {
                let s = self.support.as_ref().expect("a packed address has a support");
                s.check_base(br, s.size, x.len())?;
                acc = a.m.add(
                    acc,
                    match cb {
                        Some((_, y, bc)) => {
                            s.check_base(bc, s.size, y.len())?;
                            diag(a, x, y, br, bc, s.size)
                        }
                        None => interval(a, x, br, s.size),
                    },
                );
            } else if pieces {
                let s = self.support.as_ref().expect("i and j are coordinates of a pair");
                self.check_whole(row, br, x)?;
                if let Some((c, y, bc)) = cb {
                    self.check_whole(c, bc, y)?;
                }
                for cell in &s.cells {
                    let extent = |c: Coord| match c {
                        Coord::I => cell.i1 - cell.i0,
                        Coord::J => cell.j1 - cell.j0,
                        _ => self.extent(c),
                    };
                    // A packed address on this cell: base b + o, digits (inner, 0), (outer, a). For
                    // a = 0 the inner extent is 1 and its digit is left out.
                    let own = match s.pair.inner {
                        Inner::Row => [(Coord::I, 0), (Coord::J, cell.a)],
                        Inner::Col => [(Coord::J, 0), (Coord::I, cell.a)],
                    };
                    let own = &own[usize::from(cell.a == 0)..];
                    let r = on_cell(row, br, x, cell, own)?;
                    let c = match cb {
                        Some((c, y, bc)) => Some(on_cell(c, bc, y, cell, own)?),
                        None => None,
                    };
                    acc = a.m.add(acc, box_sum(a, extent, fixed, &r, c.as_ref())?);
                }
            } else {
                // Neither address is packed: a packed one reads both i and j.
                let r = Digits { b: br, digits: row.digits()?, u: x };
                let c = match cb {
                    Some((c, y, bc)) => Some(Digits { b: bc, digits: c.digits()?, u: y }),
                    None => None,
                };
                acc = a.m.add(acc, box_sum(a, |c| self.extent(c), fixed, &r, c.as_ref())?);
            }
            // The next value of the enumerated coordinates.
            let Some(k) = (0..en.len()).find(|k| tau[*k] + 1 < self.extent(en[*k])) else {
                return Ok(acc);
            };
            tau[..k].fill(0);
            tau[k] += 1;
        }
    }

    /// docs/PROTOCOL.md §3.11's rule for an address on the whole index set, at the base `b` (before it is cut).
    fn check_whole(&self, ad: &Address, b: u64, u: &[Fe]) -> Result<(), String> {
        match (&ad.form, &self.support) {
            (Form::Packed, Some(s)) => s.check_base(b, s.size, u.len()),
            (Form::Packed, None) => Err("a packed address in a template without a pair".into()),
            (Form::Digits(d), _) => Digits { b, digits: d, u }.check(|c| self.extent(c)),
        }
    }

    /// A shortcut for the runs, not in docs/PROTOCOL.md (the value is the same): if the only strided coordinate is one axis with stride `|S|`
    /// in both addresses, its `N` runs are one run of `N·|S|` positions. `None` if it does not apply.
    fn heads(&self, a: &Arith, row: &Address, x: &[Fe], col: Option<(&Address, &[Fe])>) -> Result<Option<Fe>, String> {
        let s = self.support.as_ref().expect("a packed address has a support");
        let [(h, stride)] = row.strided[..] else { return Ok(None) };
        if stride != s.size || col.is_some_and(|(c, _)| c.strided != row.strided) {
            return Ok(None);
        }
        let n = self.extent(h);
        let all = n.checked_mul(s.size).ok_or("an address passes 2^64")?;
        // Every head's base is a multiple of 2^{a_max}: the first is, and so is |S| if there is a second.
        if n > 1 && s.size % (1u64 << s.amax) != 0 {
            return Err(format!("the stride |S| = {} is not a multiple of 2^a_max = 2^{}", s.size, s.amax));
        }
        s.check_base(row.base, all, x.len())?;
        Ok(Some(match col {
            Some((c, y)) => {
                s.check_base(c.base, all, y.len())?;
                diag(a, x, y, row.base, c.base, all)
            }
            None => interval(a, x, row.base, all),
        }))
    }
}

/// An address on one cell of the support, in the coordinates `i' = i − i0`, `j' = j − j0`
/// (docs/PROTOCOL.md §4.7.5, "The other pairs"): a packed one is the digits address `own` at `b + o`; one in
/// digits mode has `2^p·i0` (`2^{p'}·j0`) added to its base for its digit `i` (`j`).
fn on_cell<'a>(ad: &'a Address, b: u64, u: &'a [Fe], cell: &Cell, own: &'a [(Coord, u32)]) -> Result<Digits<'a>, String> {
    let past = || "an address passes 2^64".to_string();
    match &ad.form {
        Form::Packed => Ok(Digits { b: b.checked_add(cell.o).ok_or_else(past)?, digits: own, u }),
        Form::Digits(digits) => {
            let mut at = b;
            for (c, p) in digits {
                let first = match c {
                    Coord::I => cell.i0,
                    Coord::J => cell.j0,
                    Coord::Axis(_) => 0,
                };
                at = first.checked_mul(1u64 << p).and_then(|x| at.checked_add(x)).ok_or_else(past)?;
            }
            Ok(Digits { b: at, digits, u })
        }
    }
}

// --------------------------------------------------------------------------- the six values, docs/PROTOCOL.md §4.7.5

/// The templates' part of the six `M̃_i(α, β)`, in the order of `verifier::eval_matrices` (`A, B, C`
/// of the approximate structure, then of the exact one), with `D_c = 2^{f_c}`. The verifier adds it
/// to the value of the explicit files and of the descriptors (docs/PROTOCOL.md §4.7.5). It never expands a template.
///
/// `α` has one entry per bit of the row cube, `β` per bit of the column cube (`l.k`). An error means
/// that the description breaks docs/PROTOCOL.md §3.12's shapes or docs/PROTOCOL.md §3.11 "No carry"; the loader has refused those
/// before the transcript. A verifier must reject on it, never go on without the templates' part.
pub fn eval_templates(m: &FieldMont, l: &Layout, f_c: u32, templates: &[Template], alpha: &[Fe], beta: &[Fe]) -> Result<[Fe; 6], String> {
    eval_counted(m, l, f_c, templates, alpha, beta, true).map(|(v, _)| v)
}

/// [`eval_templates`] with the number of multiplications of the pairs' sums and of the local entries
/// (0 outside the crate's tests), and with the shortcut for heads as an option.
pub(super) fn eval_counted(
    m: &FieldMont,
    l: &Layout,
    f_c: u32,
    templates: &[Template],
    alpha: &[Fe],
    beta: &[Fe],
    heads: bool,
) -> Result<([Fe; 6], u64), String> {
    if beta.len() != l.k || l.w.k > l.k || l.theta.k > l.k {
        return Err(format!("the point β has {} entries for a column cube of {} bits with blocks of {} and {}", beta.len(), l.k, l.w.k, l.theta.k));
    }
    let frames = templates.iter().enumerate().map(|(t, x)| Frame::new(x).map_err(|e| format!("template {t}: {e}"))).collect::<Result<Vec<_>, _>>()?;
    // The distinct pairs (row kind, column kind) of each template's local entries.
    let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
    for (t, x) in templates.iter().enumerate() {
        for e in &x.entries {
            if e.row >= x.rows.len() || e.col >= x.cols.len() {
                return Err(format!("template {t}: a local entry of row kind {}, column kind {}, which do not exist", e.row, e.col));
            }
            jobs.push((t, e.row, e.col));
        }
    }
    jobs.sort_unstable();
    jobs.dedup();
    let sums = jobs
        .par_iter()
        .map(|&(t, r, c)| {
            let a = Arith::new(m);
            let col = match &templates[t].cols[c] {
                ColKind::W(ad) => Some((ad, &beta[..l.w.k])),
                ColKind::Theta(ad) => Some((ad, &beta[..l.theta.k])),
                ColKind::One => None,
            };
            let s = frames[t].pair_sum(&a, &templates[t].rows[r].addr, alpha, col, heads);
            s.map(|s| (s, a.count())).map_err(|e| format!("template {t}, row kind {r}, column kind {c}: {e}"))
        })
        .collect::<Result<Vec<(Fe, u64)>, String>>()?;

    // Σ ρ(g)·S_rc per matrix and per space of the column, then the selectors and 1/D_c.
    let a = Arith::new(m);
    let mut acc = [[m.zero(); 3]; 6];
    for (t, x) in templates.iter().enumerate() {
        for e in &x.entries {
            let at = jobs.binary_search(&(t, e.row, e.col)).expect("the pair of every local entry has its sum");
            let mat = e.mat as usize
                + match x.rows[e.row].class {
                    Class::Approx => 0,
                    Class::Exact => 3,
                };
            let space = match x.cols[e.col] {
                ColKind::W(_) => 0,
                ColKind::Theta(_) => 1,
                ColKind::One => 2,
            };
            acc[mat][space] = m.add(acc[mat][space], a.mul(m.from_i128(e.g), sums[at].0));
        }
    }
    let dc_inv = m.inv(pow2(m, f_c));
    let sel = [sigma(m, &l.w, beta), sigma(m, &l.theta, beta), eq_at(m, beta, l.c_one)].map(|x| a.mul(x, dc_inv));
    let out = acc.map(|by_space| by_space.iter().zip(&sel).fold(m.zero(), |s, (x, y)| m.add(s, a.mul(*x, *y))));
    Ok((out, sums.iter().map(|s| s.1).sum::<u64>() + a.count()))
}
