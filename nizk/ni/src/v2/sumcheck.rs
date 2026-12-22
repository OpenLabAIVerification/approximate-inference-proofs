//! The sum-checks of Π_IOR v2 (docs/PROTOCOL.md §4.3, §4.4, docs/PROTOCOL.md §4.5, §4.6), prover and verifier side.
//!
//! **Conventions** (docs/PROTOCOL.md §0.2, unchanged): variables are bound lowest first, so the
//! challenge of round `j` belongs to bit `j` of the index; a round polynomial is sent as its
//! coefficients, constant term first; `h(0) + h(1)` must equal the running claim.
//!
//! **Tables.** A multilinear polynomial over `{0,1}^n` is a `Vec` holding a prefix of its table:
//! every entry past the end is zero. Structures padded with zero rows and columns past the last
//! used one cost nothing this way.
//!
//! Two polynomial types:
//! - [`ZeroCheckPoly`], the first sum-check of docs/PROTOCOL.md §4.3, §4.4 (degree 4):
//!   `(g_A·g_B − g_C)² + λ·eq(τ, ·)·(g_Aex·g_Bex − g_Cex)`. It is a new type; the artifact's
//!   `OuterPoly` is not touched. Product columns change how the row
//!   vectors `g_A` are computed, not the polynomial.
//! - [`ProdPoly`], a sum of products `Σ_p A_p·B_p` (degree 2): the second sum-check (one pair),
//!   each claim reduction (one pair), and the product sum-check (one pair per block).

use ff::{FieldElem as Fe, FieldMont};
use rayon::prelude::*;
use transcript::Transcript;

use crate::field::{canon, from_canon, horner, interpolate};
use crate::proof::msg_fes;

/// `eq(x, bit)` for one variable: `x` if the bit is 1, `1 − x` otherwise.
#[inline(always)]
pub fn eq1(m: &FieldMont, x: Fe, bit: bool) -> Fe {
    if bit { x } else { m.sub(m.one(), x) }
}

/// `eq(a, b) = a·b + (1 − a)·(1 − b)` for two field elements.
#[inline(always)]
pub fn eq_ff(m: &FieldMont, a: Fe, b: Fe) -> Fe {
    let ab = m.mul(a, b);
    m.sub(m.add(m.add(ab, ab), m.one()), m.add(a, b))
}

/// `eq(a, b) = Π_i eq(a_i, b_i)` for two points of the same length.
pub fn eq_points(m: &FieldMont, a: &[Fe], b: &[Fe]) -> Fe {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(m.one(), |acc, (x, y)| m.mul(acc, eq_ff(m, *x, *y)))
}

/// The first `n` entries of the table `(eq(point, x))_x`, little-endian: bit `j` of `x` pairs
/// with `point[j]`.
pub fn eq_prefix(m: &FieldMont, point: &[Fe], n: usize) -> Vec<Fe> {
    assert!(point.len() >= usize::BITS as usize || n <= 1usize << point.len(), "eq_prefix: more entries than the table has");
    if n == 0 {
        return vec![];
    }
    if point.is_empty() {
        return vec![m.one()];
    }
    let hi = eq_prefix(m, &point[1..], n.div_ceil(2));
    let (x, one_x) = (point[0], m.sub(m.one(), point[0]));
    (0..n).into_par_iter().with_min_len(1 << 12).map(|i| m.mul(hi[i >> 1], if i & 1 == 1 { x } else { one_x })).collect()
}

/// Bind the lowest variable of a prefix table to `r`: `t′[i] = t[2i] + r·(t[2i+1] − t[2i])`.
pub fn bind(v: &mut Vec<Fe>, r: Fe, m: &FieldMont) {
    let len = v.len();
    let out: Vec<Fe> = (0..len.div_ceil(2))
        .into_par_iter()
        .with_min_len(1 << 12)
        .map(|i| {
            let a = v[2 * i];
            let b = if 2 * i + 1 < len { v[2 * i + 1] } else { m.zero() };
            m.add(a, m.mul(r, m.sub(b, a)))
        })
        .collect();
    *v = out;
}

/// [`bind`] in place, the same values. The table keeps its allocation and is
/// truncated to `⌈len/2⌉` (and shrunk), instead of a new half allocated before the whole is freed.
/// Output `i` reads `v[2i]`, `v[2i+1]`: the outputs are written in the ranges `[1, 2)`, `[2, 4)`,
/// `[4, 8)`, …, in parallel inside each range; a range `[a, 2a)` writes below `2a` and reads
/// `[2a, 4a)`, which no earlier range has written, and the values it overwrites were read by the
/// range before.
pub fn bind_in_place(v: &mut Vec<Fe>, r: Fe, m: &FieldMont) {
    let len = v.len();
    if len == 0 {
        return;
    }
    let half = len.div_ceil(2);
    let zero = m.zero();
    let one = |a: Fe, b: Fe| m.add(a, m.mul(r, m.sub(b, a)));
    v[0] = one(v[0], if len > 1 { v[1] } else { zero });
    let mut a = 1usize;
    while a < half {
        let end = (2 * a).min(half);
        let (lo, hi) = v.split_at_mut(2 * a);
        let hi: &[Fe] = hi;
        lo[a..end].par_iter_mut().enumerate().with_min_len(1 << 12).for_each(|(t, o)| {
            let i = a + t;
            let x1 = if 2 * i + 1 < len { hi[2 * i + 1 - 2 * a] } else { zero };
            *o = one(hi[2 * i - 2 * a], x1);
        });
        a *= 2;
    }
    v.truncate(half);
    v.shrink_to_fit();
}

/// `eq(point, i)` for `i < n` as two tables, `eq(point, i) = lo[i mod 2^h]·hi[i / 2^h]`
/// with `h = ⌊|point|/2⌋` (the same values as [`eq_prefix`], without a table of `n` entries).
pub struct EqSplit {
    pub lo: Vec<Fe>,
    pub hi: Vec<Fe>,
    pub h: u32,
}

impl EqSplit {
    pub fn new(m: &FieldMont, point: &[Fe], n: usize) -> EqSplit {
        let h = point.len() / 2;
        let lo = eq_prefix(m, &point[..h], 1usize << h);
        let hi = eq_prefix(m, &point[h..], n.div_ceil(1usize << h).max(1));
        EqSplit { lo, hi, h: h as u32 }
    }
    #[inline(always)]
    pub fn at(&self, m: &FieldMont, i: usize) -> Fe {
        m.mul(self.lo[i & ((1usize << self.h) - 1)], self.hi[i >> self.h])
    }
}

/// A polynomial the sum-check prover runs on.
pub trait RoundPoly {
    /// Variables not yet bound.
    fn vars_left(&self) -> usize;
    /// The round polynomial `h` in the lowest unbound variable, as `h(1), …, h(deg)`.
    fn evals(&self, m: &FieldMont) -> Vec<Fe>;
    fn bind(&mut self, r: Fe, m: &FieldMont);
}

#[inline(always)]
pub(super) fn pair(v: &[Fe], i: usize, zero: Fe) -> (Fe, Fe) {
    (v[2 * i], if 2 * i + 1 < v.len() { v[2 * i + 1] } else { zero })
}

/// The first sum-check's polynomial over `s` variables (docs/PROTOCOL.md §4.3, §4.4):
/// `(g_A(r)·g_B(r) − g_C(r))² + λ·eq(τ, r)·(g_Aex(r)·g_Bex(r) − g_Cex(r))`.
///
/// The exact term is not zero between Boolean points, so it is computed like any degree-3 term
/// with an `eq` factor. `eq(τ, ·)` is never tabulated in full: with the variables below `j`
/// bound to `r_0, …, r_{j−1}`, `eq(τ, (r, X, x)) = Π_{i<j} eq(τ_i, r_i)·eq(τ_j, X)·eq(τ_{>j}, x)`,
/// and only the entries `eq(τ_{>j}, x)` under the exact rows' prefix are needed.
pub struct ZeroCheckPoly {
    approx: [Vec<Fe>; 3],
    exact: [Vec<Fe>; 3],
    tau: Vec<Fe>,
    /// `λ·Π_{i<round} eq(τ_i, r_i)`.
    scale: Fe,
    round: usize,
    /// With `lean`: the tables are bound in place ([`bind_in_place`]) and
    /// `eq(τ_{>j}, ·)` is taken from two half tables ([`EqSplit`]). The same values.
    lean: bool,
}

impl ZeroCheckPoly {
    pub const DEGREE: usize = 4;

    /// `rows` are the six row vectors `g_{M_0}, …, g_{M_5}` over `F_q` (prefixes of their tables
    /// over `{0,1}^s`), `tau` has `s` coordinates.
    pub fn new(rows: [Vec<Fe>; 6], tau: &[Fe], lambda: Fe) -> Self {
        let [a, b, c, ea, eb, ec] = rows;
        assert!(a.len() == b.len() && a.len() == c.len() && ea.len() == eb.len() && ea.len() == ec.len());
        assert!(tau.len() >= usize::BITS as usize || a.len().max(ea.len()) <= 1usize << tau.len());
        ZeroCheckPoly { approx: [a, b, c], exact: [ea, eb, ec], tau: tau.to_vec(), scale: lambda, round: 0, lean: false }
    }

    /// The polynomial after `round` rounds, from its six tables bound to the first
    /// `round` challenges (prefixes of `2^{s−round}` entries) and `scale = λ·Π_{i<round} eq(τ_i, r_i)`.
    /// The later rounds bind in place. With `round = 0` and `scale = λ` it is [`ZeroCheckPoly::new`]'s
    /// polynomial.
    pub fn resume(rows: [Vec<Fe>; 6], tau: &[Fe], scale: Fe, round: usize) -> Self {
        let [a, b, c, ea, eb, ec] = rows;
        assert!(a.len() == b.len() && a.len() == c.len() && ea.len() == eb.len() && ea.len() == ec.len());
        assert!(round <= tau.len());
        let left = tau.len() - round;
        assert!(left >= usize::BITS as usize || a.len().max(ea.len()) <= 1usize << left);
        ZeroCheckPoly { approx: [a, b, c], exact: [ea, eb, ec], tau: tau.to_vec(), scale, round, lean: true }
    }

    /// The bytes the six tables hold now (the lean prover's report).
    pub fn table_bytes(&self) -> usize {
        self.approx.iter().chain(self.exact.iter()).map(|v| v.capacity() * std::mem::size_of::<Fe>()).sum()
    }

    /// `g_{M_i}(α)` for the six matrices, once every variable is bound.
    pub fn finals(&self, m: &FieldMont) -> [Fe; 6] {
        assert_eq!(self.round, self.tau.len());
        let at = |v: &Vec<Fe>| v.first().copied().unwrap_or(m.zero());
        [at(&self.approx[0]), at(&self.approx[1]), at(&self.approx[2]), at(&self.exact[0]), at(&self.exact[1]), at(&self.exact[2])]
    }
}

/// `p(1), p(2), p(3), p(4)` of the line through `p(0) = p0`, `p(1) = p1`.
#[inline(always)]
pub(super) fn line4(m: &FieldMont, p0: Fe, p1: Fe) -> [Fe; 4] {
    let t = m.sub(p1, p0);
    let e2 = m.add(p1, t);
    let e3 = m.add(e2, t);
    [p1, e2, e3, m.add(e3, t)]
}

impl RoundPoly for ZeroCheckPoly {
    fn vars_left(&self) -> usize {
        self.tau.len() - self.round
    }

    fn evals(&self, m: &FieldMont) -> Vec<Fe> {
        let z = m.zero();
        let add4 = |a: [Fe; 4], b: [Fe; 4]| -> [Fe; 4] { std::array::from_fn(|j| m.add(a[j], b[j])) };
        let [a, b, c] = &self.approx;
        let approx = (0..a.len().div_ceil(2))
            .into_par_iter()
            .with_min_len(1 << 11)
            .fold(
                || [z; 4],
                |mut acc, i| {
                    let ((a0, a1), (b0, b1), (c0, c1)) = (pair(a, i, z), pair(b, i, z), pair(c, i, z));
                    if a0 == z && a1 == z && b0 == z && b1 == z && c0 == z && c1 == z {
                        return acc;
                    }
                    let (av, bv, cv) = (line4(m, a0, a1), line4(m, b0, b1), line4(m, c0, c1));
                    for j in 0..4 {
                        acc[j] = m.add(acc[j], m.sqr(m.sub(m.mul(av[j], bv[j]), cv[j])));
                    }
                    acc
                },
            )
            .reduce(|| [z; 4], add4);
        let [ea, eb, ec] = &self.exact;
        let pairs = ea.len().div_ceil(2);
        if pairs == 0 {
            return approx.to_vec();
        }
        let j = self.round;
        // With `lean`, eq(τ_{>j}, i) from two half tables (the same values).
        let (eq_hi, eq_split) = if self.lean { (vec![], Some(EqSplit::new(m, &self.tau[j + 1..], pairs))) } else { (eq_prefix(m, &self.tau[j + 1..], pairs), None) };
        let exact = (0..pairs)
            .into_par_iter()
            .with_min_len(1 << 11)
            .fold(
                || [z; 4],
                |mut acc, i| {
                    let ((a0, a1), (b0, b1), (c0, c1)) = (pair(ea, i, z), pair(eb, i, z), pair(ec, i, z));
                    if a0 == z && a1 == z && b0 == z && b1 == z && c0 == z && c1 == z {
                        return acc;
                    }
                    let e = match &eq_split {
                        Some(s) => s.at(m, i),
                        None => eq_hi[i],
                    };
                    let (av, bv, cv) = (line4(m, a0, a1), line4(m, b0, b1), line4(m, c0, c1));
                    for t in 0..4 {
                        acc[t] = m.add(acc[t], m.mul(e, m.sub(m.mul(av[t], bv[t]), cv[t])));
                    }
                    acc
                },
            )
            .reduce(|| [z; 4], add4);
        // eq(τ_j, X) at X = 1, …, 4 is the line through eq(τ_j, 0) = 1 − τ_j and eq(τ_j, 1) = τ_j.
        let eq_x = line4(m, m.sub(m.one(), self.tau[j]), self.tau[j]);
        (0..4).map(|t| m.add(approx[t], m.mul(m.mul(self.scale, eq_x[t]), exact[t]))).collect()
    }

    fn bind(&mut self, r: Fe, m: &FieldMont) {
        for v in self.approx.iter_mut().chain(self.exact.iter_mut()) {
            if self.lean { bind_in_place(v, r, m) } else { bind(v, r, m) }
        }
        self.scale = m.mul(self.scale, eq_ff(m, self.tau[self.round], r));
        self.round += 1;
    }
}

/// `Σ_x Σ_p A_p(x)·B_p(x)` over `vars` variables, degree 2.
pub struct ProdPoly {
    pub pairs: Vec<(Vec<Fe>, Vec<Fe>)>,
    vars: usize,
}

impl ProdPoly {
    pub const DEGREE: usize = 2;

    pub fn new(pairs: Vec<(Vec<Fe>, Vec<Fe>)>, vars: usize) -> Self {
        for (a, b) in &pairs {
            assert!(vars >= usize::BITS as usize || a.len().max(b.len()) <= 1usize << vars, "ProdPoly: a table longer than 2^vars");
        }
        ProdPoly { pairs, vars }
    }

    /// `(A_p, B_p)` at the bound point, once every variable is bound.
    pub fn finals(&self, m: &FieldMont) -> Vec<(Fe, Fe)> {
        assert_eq!(self.vars, 0);
        let at = |v: &Vec<Fe>| v.first().copied().unwrap_or(m.zero());
        self.pairs.iter().map(|(a, b)| (at(a), at(b))).collect()
    }
}

impl RoundPoly for ProdPoly {
    fn vars_left(&self) -> usize {
        self.vars
    }

    fn evals(&self, m: &FieldMont) -> Vec<Fe> {
        let z = m.zero();
        let mut out = [z; 2];
        for (a, b) in &self.pairs {
            // A pair of entries contributes only where both tables are inside their prefix.
            let n = a.len().div_ceil(2).min(b.len().div_ceil(2));
            let s = (0..n)
                .into_par_iter()
                .with_min_len(1 << 12)
                .fold(
                    || [z; 2],
                    |mut acc, i| {
                        let ((a0, a1), (b0, b1)) = (pair(a, i, z), pair(b, i, z));
                        if a0 == z && a1 == z {
                            return acc;
                        }
                        // X = 1: a1·b1.  X = 2: (2a1 − a0)·(2b1 − b0).
                        acc[0] = m.add(acc[0], m.mul(a1, b1));
                        let (a2, b2) = (m.sub(m.add(a1, a1), a0), m.sub(m.add(b1, b1), b0));
                        acc[1] = m.add(acc[1], m.mul(a2, b2));
                        acc
                    },
                )
                .reduce(|| [z; 2], |x, y| [m.add(x[0], y[0]), m.add(x[1], y[1])]);
            out = [m.add(out[0], s[0]), m.add(out[1], s[1])];
        }
        out.to_vec()
    }

    fn bind(&mut self, r: Fe, m: &FieldMont) {
        assert!(self.vars > 0);
        for (a, b) in self.pairs.iter_mut() {
            bind(a, r, m);
            bind(b, r, m);
        }
        self.vars -= 1;
    }
}

/// The prover's side of one sum-check against the transcript: every round's polynomial is
/// absorbed under `<tag>/<j>` and its challenge drawn under `<tag>/<j>/r`. Returns the round
/// polynomials (canonical coefficients), the challenges and the reduced claim. A polynomial with
/// no variable left runs no round.
pub fn prove<P: RoundPoly>(p: &mut P, m: &FieldMont, q: u128, tr: &mut Transcript, tag: &str, mut claim: Fe) -> (Vec<Vec<u128>>, Vec<Fe>, Fe) {
    let (mut polys, mut rs) = (Vec::new(), Vec::new());
    while p.vars_left() > 0 {
        let j = polys.len();
        let evals = p.evals(m);
        // h(0) = claim − h(1), then the coefficients from h(0), …, h(deg).
        let mut all = Vec::with_capacity(evals.len() + 1);
        all.push(m.sub(claim, evals[0]));
        all.extend_from_slice(&evals);
        let coeffs = interpolate(m, &all);
        let c: Vec<u128> = coeffs.iter().map(|x| canon(m, *x)).collect();
        let label = format!("{tag}/{j}");
        tr.absorb(&label, &msg_fes(&c));
        let r = m.to_mont(tr.challenge_fq(&format!("{label}/r"), q));
        claim = horner(m, &coeffs, r);
        p.bind(r, m);
        polys.push(c);
        rs.push(r);
    }
    (polys, rs, claim)
}

/// The verifier's side: `rounds` polynomials of `deg + 1` canonical coefficients each, with
/// `h(0) + h(1)` equal to the running claim. Returns the challenges and the reduced claim.
#[allow(clippy::too_many_arguments)]
pub fn verify(
    m: &FieldMont,
    q: u128,
    tr: &mut Transcript,
    tag: &str,
    polys: &[Vec<u128>],
    rounds: usize,
    deg: usize,
    mut claim: Fe,
) -> Result<(Vec<Fe>, Fe), String> {
    if polys.len() != rounds {
        return Err(format!("{tag}: {} rounds, expected {rounds}", polys.len()));
    }
    let mut rs = Vec::with_capacity(rounds);
    for (j, poly) in polys.iter().enumerate() {
        if poly.len() != deg + 1 {
            return Err(format!("{tag}, round {j}: {} coefficients, expected {}", poly.len(), deg + 1));
        }
        let coeffs = poly.iter().map(|x| from_canon(m, *x)).collect::<Result<Vec<_>, _>>().map_err(|e| format!("{tag}, round {j}: {e}"))?;
        let h1 = coeffs.iter().fold(m.zero(), |a, c| m.add(a, *c));
        if m.add(coeffs[0], h1) != claim {
            return Err(format!("{tag}, round {j}: h(0) + h(1) ≠ claim"));
        }
        let label = format!("{tag}/{j}");
        tr.absorb(&label, &msg_fes(poly));
        let r = m.to_mont(tr.challenge_fq(&format!("{label}/r"), q));
        claim = horner(m, &coeffs, r);
        rs.push(r);
    }
    Ok((rs, claim))
}
