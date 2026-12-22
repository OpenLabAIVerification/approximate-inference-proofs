//! Tests of placements, supports (docs/PROTOCOL.md §3.4, §3.5.3, §4.6), the rounding blocks' closed form and
//! Π_prod against brute force on random instances whose dimensions are not powers of two, and a
//! hand-built instance with every kind of factor (committed in `W` and in `Θ` in two pieces, a
//! transposed read, `g_p = 1/8`, a `tril(0)` support, a public one-hot lookup and a decision-major
//! selected logit) on which the prover, the verifier, the cheats, the tamper sweep and the tests
//! of supports run end to end. Also the products' counterexample (Prop 5.2 of the soundness proof), the control
//! verifier of support test 2 (a verifier with the full-rectangle claim vector), and the stored weight oracle against the in-memory one.

use std::sync::Arc;

use bitz::typed::{self, Oracle, SPLIT_06};
use ff::{FieldElem as Fe, FieldMont};
use rug::{Integer, Rational};
use transcript::Transcript;

use super::claims::FULL_RECTANGLE_CLAIMS;
use super::instance::*;
use super::oracle::{ThetaOracle, ThetaPin};
use super::place::*;
use super::prod::*;
use super::prover::{Cheat, CoreOutput, Knobs, prove_core};
use super::sumcheck::{self, ProdPoly};
use super::tamper;
use super::verifier::{eval_matrices, verify};
use crate::Timings;
use crate::blocks::eq_at;
use crate::field::pow2;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn fe(&mut self, m: &FieldMont) -> Fe {
        m.to_mont(((self.next() as u128) << 64 | self.next() as u128) % m.modulus())
    }
    fn fes(&mut self, m: &FieldMont, n: usize) -> Vec<Fe> {
        (0..n).map(|_| self.fe(m)).collect()
    }
}

fn mont() -> FieldMont {
    FieldMont::new(Transcript::new(b"q", &[9; 32]).challenge_prime_p("q"))
}

fn ceil_log2(x: u64) -> u32 {
    typed::ceil_log2(x as u128) as u32
}

/// A random placement in piece form of an `rows × cols` matrix: split the rows or the columns
/// into up to three parts, give each part a random `inner` and `a`, and lay the pieces one after
/// the other from a random offset. Returns the placement and the end of its range.
fn random_placement(rng: &mut Rng, rows: u64, cols: u64) -> (Placement, u64) {
    let parts = 1 + rng.below(3);
    let split_rows = rng.below(2) == 0;
    let total = if split_rows { rows } else { cols };
    let mut cuts: Vec<u64> = (0..parts.min(total) - 1).map(|_| 1 + rng.below(total.max(2) - 1)).collect();
    cuts.push(0);
    cuts.push(total);
    cuts.sort_unstable();
    cuts.dedup();
    let mut cursor = rng.below(20);
    let mut pieces = Vec::new();
    for w in cuts.windows(2) {
        let (i0, i1, j0, j1) = if split_rows { (w[0], w[1], 0, cols) } else { (0, rows, w[0], w[1]) };
        let inner = if rng.below(2) == 0 { Inner::Row } else { Inner::Col };
        let (inn, out) = match inner {
            Inner::Row => (i1 - i0, j1 - j0),
            Inner::Col => (j1 - j0, i1 - i0),
        };
        let a = ceil_log2(inn) + rng.below(2) as u32;
        let base = cursor.div_ceil(1 << a) + rng.below(3);
        pieces.push(Piece { i0, i1, j0, j1, inner, a, base });
        cursor = (base + out) << a;
    }
    (Placement::new(pieces), cursor)
}

/// The closed form of docs/PROTOCOL.md §4.6 against the naive `Σ_{(r,c) ∈ S} x_r·y_c·eq(u, pos(r, c))`, on
/// random placements of random `R × C` factors with `tril(d)` for `d` from `−R` (empty) through
/// `C − 2`, plus the full support. The cases are counted: both `inner`, several pieces, a row
/// interval that starts before a piece, ends after it, lies outside it, or is empty, `d` negative
/// and `d` large, and right factors (a `K × N` factor with `x = e`, `y = b`).
#[test]
fn the_closed_form_of_a_supported_claim_vector_is_the_naive_sum() {
    let m = mont();
    let mut rng = Rng(0x6a09e667f3bcc908);
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    let cases = 3000;
    let mut run = 0;
    for case in 0..cases {
        let (rows, cols) = (1 + rng.below(13), 1 + rng.below(13));
        let (pl, end) = random_placement(&mut rng, rows, cols);
        let d = ceil_log2(end.max(2)) as usize + rng.below(2) as usize;
        pl.check(rows, cols, d, 1 << d).expect("the random placement is valid");
        let support = if rng.below(5) == 0 {
            None
        } else {
            let lo = -(rows as i64);
            Some(Support::Tril(lo + rng.below((cols as i64 - 2 - lo + 1).max(1) as u64) as i64))
        };
        if let Some(s) = support {
            if s.check(rows, cols).is_err() {
                continue; // a 1-column factor has no support but the whole rectangle and the empty one
            }
        }
        run += 1;
        let (x, y, u) = (rng.fes(&m, rows as usize), rng.fes(&m, cols as usize), rng.fes(&m, d));
        let closed = eval_claim(&m, &pl, support, cols, &x, &y, &u);
        let naive = eval_claim_naive(&m, &pl, support, rows, cols, &x, &y, &u);
        assert_eq!(closed, naive, "case {case}: {pl:?} {support:?} {rows}×{cols}");
        // The prover's table holds the same vector.
        let mut table = vec![m.zero(); 1 << d];
        add_claim(&m, &pl, support, cols, &x, &y, m.one(), &mut table);
        let mle = table.iter().enumerate().fold(m.zero(), |s, (i, v)| m.add(s, m.mul(*v, eq_at(&m, &u, i as u64))));
        assert_eq!(mle, closed, "case {case}: add_claim's table");
        // Coverage.
        *seen.entry(if case % 2 == 0 { "left factor (x = a, y = e)" } else { "right factor (x = e, y = b)" }).or_default() += 1;
        if pl.pieces.len() > 1 {
            *seen.entry("several pieces").or_default() += 1;
        }
        for p in &pl.pieces {
            *seen.entry(if p.inner == Inner::Row { "inner = row" } else { "inner = col" }).or_default() += 1;
            if let Some(s) = support {
                for r in p.i0..p.i1 {
                    let (lo, hi) = s.row_interval(r, cols);
                    if lo == hi {
                        *seen.entry("empty interval").or_default() += 1;
                    } else if hi <= p.j0 || lo >= p.j1 {
                        *seen.entry("interval outside the piece").or_default() += 1;
                    } else {
                        if lo < p.j0 {
                            *seen.entry("interval starts before the piece").or_default() += 1;
                        }
                        if hi > p.j1 {
                            *seen.entry("interval ends after the piece").or_default() += 1;
                        }
                    }
                }
            }
        }
        match support {
            Some(Support::Tril(d)) if d < 0 => *seen.entry("tril, d negative").or_default() += 1,
            Some(Support::Tril(d)) if d >= cols as i64 / 2 => *seen.entry("tril, d large").or_default() += 1,
            None => *seen.entry("full support").or_default() += 1,
            _ => {}
        }
    }
    for k in [
        "inner = row",
        "inner = col",
        "several pieces",
        "empty interval",
        "interval outside the piece",
        "interval starts before the piece",
        "interval ends after the piece",
        "tril, d negative",
        "tril, d large",
        "full support",
        "right factor (x = e, y = b)",
    ] {
        assert!(seen.get(k).copied().unwrap_or(0) >= 20, "case not covered enough: {k} ({seen:?})");
    }
    eprintln!("S-§9.5: {run} random cases ({cases} drawn; d in [−R, C − 2] or the full support), coverage {seen:?}");
}

#[test]
fn supports_and_placements_are_checked() {
    // tril(d) of an R × C factor: −R ≤ d ≤ C, not the whole rectangle (d ≤ C − 2), empty allowed.
    for (r, c, d, ok) in [(4, 4, 0, true), (4, 4, 2, true), (4, 4, 3, false), (4, 4, 4, false), (4, 4, 5, false), (4, 4, -4, true), (4, 4, -5, false), (3, 7, 5, true), (3, 7, 6, false)] {
        assert_eq!(Support::Tril(d).check(r, c).is_ok(), ok, "tril({d}) of {r}×{c}");
    }
    assert_eq!(Support::Tril(-4).count(4, 4), 0);
    assert_eq!(Support::Tril(0).count(12, 12), 78);
    assert_eq!(Support::Tril(0).count(12, 12) + 66, 144, "T(T−1)/2 masked entries at T = 12");
    // Pieces: a rectangle outside the matrix, an inner extent past 2^a, a position past the end.
    assert!(Placement::one(Piece::whole(3, 5, Inner::Row, 1, 0)).check(3, 5, 6, 64).is_err(), "3 rows in 2^1");
    assert!(Placement::one(Piece::whole(3, 5, Inner::Row, 2, 0)).check(3, 5, 6, 64).is_ok());
    assert!(Placement::one(Piece::whole(3, 5, Inner::Row, 2, 12)).check(3, 5, 6, 64).is_err(), "past the range end");
    assert!(Placement::one(Piece::whole(3, 5, Inner::Row, 2, 0)).check(3, 6, 6, 64).is_err(), "does not cover the matrix");
    // Two pieces that overlap in the matrix, and two that share a position.
    let two = |p: Piece, q: Piece| Placement::new(vec![p, q]);
    let a = Piece { i0: 0, i1: 2, j0: 0, j1: 4, inner: Inner::Row, a: 1, base: 0 };
    assert!(two(a, Piece { i0: 1, i1: 3, j0: 0, j1: 4, inner: Inner::Row, a: 1, base: 10 }).check(3, 4, 6, 64).is_err());
    assert!(two(a, Piece { i0: 2, i1: 3, j0: 0, j1: 4, inner: Inner::Row, a: 0, base: 3 }).check(3, 4, 6, 64).is_err(), "positions shared");
    assert!(two(a, Piece { i0: 2, i1: 3, j0: 0, j1: 4, inner: Inner::Row, a: 0, base: 8 }).check(3, 4, 6, 64).is_ok());
}

/// Brute force on random instances with dimensions that are not powers of two: the prover's
/// `A_p = aᵀX` and `B_p = W·b` from the placements, the product sum-check's claim
/// `Σ_x Σ_p A_p(x)·B_p(x) = aᵀ·X·W·b`, the factor values `â = aᵀ·X·e`, `b̂ = eᵀ·W·b`, and the claim
/// vectors' `ṽ(ϱ)` against the sum over every entry.
#[test]
fn pi_prod_against_brute_force_on_random_shapes() {
    let m = mont();
    let q = m.modulus();
    let mut rng = Rng(0xbb67ae8584caa73b);
    let cases = 400;
    for case in 0..cases {
        let (mm, kk, nn) = (1 + rng.below(7), 1 + rng.below(11), 1 + rng.below(7));
        let (pl, el) = random_placement(&mut rng, mm, kk);
        let (pr, er) = random_placement(&mut rng, kk, nn);
        let d = ceil_log2(el.max(er).max(2)) as usize;
        let sl = if rng.below(2) == 0 { None } else { Some(Support::Tril(rng.below(kk.max(2) - 1) as i64 - 1)).filter(|s| s.check(mm, kk).is_ok()) };
        let vals = rng.fes(&m, 1 << d);
        let (a, b) = (rng.fes(&m, mm as usize), rng.fes(&m, nn as usize));
        let xe = |i: u64, k: u64| if sl.is_some_and(|s| !s.contains(i, k, kk)) { m.zero() } else { vals[pl.piece_of(i, k).unwrap().pos(i, k) as usize] };
        let we = |k: u64, j: u64| vals[pr.piece_of(k, j).unwrap().pos(k, j) as usize];
        let av = left_reduce(&m, &pl, sl, kk, &vals, &a);
        let bv = right_reduce(&m, &pr, None, kk, nn, &vals, &b);
        for k in 0..kk {
            let want_a = (0..mm).fold(m.zero(), |s, i| m.add(s, m.mul(a[i as usize], xe(i, k))));
            let want_b = (0..nn).fold(m.zero(), |s, j| m.add(s, m.mul(we(k, j), b[j as usize])));
            assert_eq!((av[k as usize], bv[k as usize]), (want_a, want_b), "case {case}, k = {k}");
        }
        // aᵀ·X·W·b by its definition, and the product sum-check over κ variables.
        let axwb = (0..mm).fold(m.zero(), |s, i| {
            (0..nn).fold(s, |s, j| {
                let y = (0..kk).fold(m.zero(), |t, k| m.add(t, m.mul(xe(i, k), we(k, j))));
                m.add(s, m.mul(m.mul(a[i as usize], y), b[j as usize]))
            })
        });
        let kappa = ceil_log2(kk) as usize;
        let mut tr = Transcript::new(b"t", &[case as u8; 32]);
        let mut tv = tr.clone();
        let mut poly = ProdPoly::new(vec![(av.clone(), bv.clone())], kappa);
        let (polys, rho, c_k) = sumcheck::prove(&mut poly, &m, q, &mut tr, "prod/sc", axwb);
        let (rho_v, c_v) = sumcheck::verify(&m, q, &mut tv, "prod/sc", &polys, kappa, 2, axwb).unwrap();
        assert_eq!((rho_v, c_v), (rho.clone(), c_k));
        let e = crate::blocks::eq_range(&m, &rho, 0, kk as usize);
        let ahat = (0..mm).fold(m.zero(), |s, i| (0..kk).fold(s, |s, k| m.add(s, m.mul(m.mul(a[i as usize], xe(i, k)), e[k as usize]))));
        let bhat = (0..kk).fold(m.zero(), |s, k| (0..nn).fold(s, |s, j| m.add(s, m.mul(m.mul(e[k as usize], we(k, j)), b[j as usize]))));
        assert_eq!(poly.finals(&m)[0], (ahat, bhat), "case {case}: the finals are â, b̂");
        assert_eq!(c_k, m.mul(ahat, bhat), "case {case}: c_κ = â·b̂");
        // The factor claims hold: ⟨v, z⟩ = â, and ṽ(ϱ′) is the sum over every entry.
        let u = rng.fes(&m, d);
        let full = |pl: &Placement, s: Option<Support>, rows: u64, cols: u64, x: &[Fe], y: &[Fe]| -> (Fe, Fe) {
            let mut ip = m.zero();
            let mut ev = m.zero();
            for r in 0..rows {
                for c in 0..cols {
                    if s.is_some_and(|s| !s.contains(r, c, cols)) {
                        continue;
                    }
                    let pos = pl.piece_of(r, c).unwrap().pos(r, c);
                    let w = m.mul(x[r as usize], y[c as usize]);
                    ip = m.add(ip, m.mul(w, vals[pos as usize]));
                    ev = m.add(ev, m.mul(w, eq_at(&m, &u, pos)));
                }
            }
            (ip, ev)
        };
        let (ip, ev) = full(&pl, sl, mm, kk, &a, &e);
        assert_eq!(ip, ahat);
        assert_eq!(ev, eval_claim(&m, &pl, sl, kk, &a, &e, &u));
        let (ip, ev) = full(&pr, None, kk, nn, &e, &b);
        assert_eq!(ip, bhat);
        assert_eq!(ev, eval_claim(&m, &pr, None, nn, &e, &b, &u));
    }
    eprintln!("Π_prod against brute force: {cases} random instances");
}

// --------------------------------------------------------------------- the hand-built instance

const F_X: u32 = 20;
const F_TH: u32 = 16;
const F_C: u32 = 10;
const B_W: u32 = 30;
const B_TH: u32 = 24;
const D_X: i128 = 1 << F_X;
const D_TH: i128 = 1 << F_TH;
const DC: i128 = 1 << F_C;
const N_SQ: usize = 40;

/// Round half to even of `num / 2^sh` (`sh ≥ 0`).
fn rhe(num: i128, sh: u32) -> i128 {
    if sh == 0 {
        return num;
    }
    let q = num >> sh; // floor
    let r = num - (q << sh);
    let half = 1i128 << (sh - 1);
    if r > half || (r == half && q & 1 == 1) { q + 1 } else { q }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Masked {
    /// The masked entries of P hold 0 (docs/PROTOCOL.md §4.9's recommended layout).
    Zero,
    /// Random values in range at every masked entry (support test 1).
    Random,
    /// One masked entry nonzero and the outputs computed from the full rectangle (support test 2,
    /// the cheat that attends to a later token).
    AttendFull,
}

#[derive(Clone, Copy)]
pub(super) struct Opts {
    /// the a6 form: no support, an exact row `P[i,k]·1 = 0` per masked entry.
    pub(super) a6_rows: bool,
    masked: Masked,
    /// Add one grid unit to a factor entry and recompute the outputs: `(block, i, k)`.
    change: Option<(usize, u64, u64)>,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { a6_rows: false, masked: Masked::Zero, change: None }
    }
}

pub(super) struct Toy3 {
    pub(super) inst: Instance,
    pub(super) st: Statement,
    pub(super) f: Vec<i128>,
    pub(super) t: Vec<i128>,
}

/// Witness positions of the hand-built instance (in `W`; see `toy3`).
mod pos {
    pub const X0: u64 = 0; // X0 (3 × 5), token-minor a = 2: (0 + k)·4 + i; i = 3 is free
    pub const Y0: u64 = 5; // Ŷ0 (3 × 4), base 5
    pub const PM: u64 = 9; // P (4 × 4), base 9, tril(0)
    pub const VS: u64 = 13; // V stored (3 × 4) token-minor, read transposed
    pub const Y1: u64 = 17; // Ŷ1 (4 × 3), base 17
    pub const Y2: u64 = 40; // Ŷ2 (2 × 4), a = 1, base 40 → [80, 88)
    pub const L: u64 = 22; // the logits (2 decisions × 3), decision-major, a = 2: [88, 91), [92, 95)
    pub const Y3: u64 = 96; // u (1 × 2), a = 0
    pub const EXTRA: u64 = 98; // the extra variables: the Boolean, the copy, the product, squares
}

fn wpos_x0(i: u64, k: u64) -> u64 {
    (pos::X0 + k) * 4 + i
}

/// The hand-built instance: four product blocks and their rounding blocks, explicit rows of both
/// classes, an `in` and an `out` segment, two prompt ids and two reply ids.
///
/// - **p0** `X0 (W, 3 × 5, token-minor) · W0 (Θ, 5 × 4, two pieces 4 + 1)`, bias in `Θ`, `g = 1`;
/// - **p1** `P (W, 4 × 4, tril(0)) · V (W, 4 × 3, read transposed from its 3 × 4 storage)`,
///   `g = 1/8` (the model's constant);
/// - **p2** `onehot-rows(prompt) (2 × 5) · W0 (Θ)`: the lookup, `g = 1`;
/// - **p3** `L (W, 1 × 6, decision-major, one piece per decision) · onehot-cols(reply, stride 3)`:
///   the selected logit, `g = 1`.
///
/// Explicit rows: exact `b·(1 − b) = 0`, exact `X0[1,1]·1 = cpy`; approximate `x_in·γ ≈ w_p`,
/// `(Ŷ0[0,0] + Ŷ1[0,0])·1 ≈ out`, `Σ_{k ≤ i} P[i,k]·1 ≈ 1` per row of P, and squares for an
/// honest error. In the a6 form P has the full support and six more exact rows.
pub(super) fn toy3(o: Opts) -> Toy3 {
    let mut rng = Rng(0x3c6ef372fe94f82b);
    let one = DC;
    let (n_w, n_th) = (pos::EXTRA + 3 + 2 * N_SQ as u64, 27u64);
    let theta_params = typed::Params::new(Oracle::Theta, B_TH, n_th, 5, F_TH, SPLIT_06).unwrap();
    // Weights: W0 (5 × 4) at the pieces [0,4,0,4,row,2,0] and [4,5,0,4,row,0,16]; bias at [20, 24);
    // γ at 24..27.
    let w0_pl = Placement::new(vec![Piece { i0: 0, i1: 4, j0: 0, j1: 4, inner: Inner::Row, a: 2, base: 0 }, Piece { i0: 4, i1: 5, j0: 0, j1: 4, inner: Inner::Row, a: 0, base: 16 }]);
    let bias_pl = Placement::one(Piece::whole(1, 4, Inner::Row, 0, 20));
    let mut t = vec![0i128; n_th as usize];
    for v in t.iter_mut() {
        *v = rng.below(2 * D_TH as u64) as i128 - D_TH; // |w| < 1
    }
    let w0 = |k: u64, j: u64| t[w0_pl.piece_of(k, j).unwrap().pos(k, j) as usize];
    // Witness.
    let mut f = vec![0i128; n_w as usize];
    let x_pl = Placement::one(Piece::whole(3, 5, Inner::Row, 2, pos::X0));
    let p_pl = Placement::one(Piece::whole(4, 4, Inner::Row, 2, pos::PM));
    let v_pl = Placement::one(Piece::whole(4, 3, Inner::Col, 2, pos::VS)); // V = V_storedᵀ
    let l_pl = Placement::new((0..2).map(|p| Piece { i0: 0, i1: 1, j0: 3 * p, j1: 3 * (p + 1), inner: Inner::Col, a: 2, base: pos::L + p }).collect());
    for i in 0..3 {
        for k in 0..5 {
            f[wpos_x0(i, k) as usize] = rng.below(4 * D_X as u64) as i128 - 2 * D_X;
        }
    }
    // The masked values come from their own generator, so that every other value is the same in
    // every form of the instance.
    let mut rng_masked = Rng(0x9b05688c2b3e6c1f);
    for i in 0..4u64 {
        // A causal attention row: positive weights on k ≤ i summing to about 1.
        let w: Vec<i128> = (0..=i).map(|_| 1 + rng.below(1000) as i128).collect();
        let tot: i128 = w.iter().sum();
        for k in 0..4u64 {
            let x = p_pl.pieces[0].pos(i, k) as usize;
            f[x] = if k <= i {
                w[k as usize] * D_X / tot
            } else {
                match o.masked {
                    Masked::Zero => 0,
                    Masked::Random => rng_masked.below(1 << (B_W - 1)) as i128 - (1 << (B_W - 2)),
                    Masked::AttendFull => {
                        if (i, k) == (0, 3) {
                            D_X / 2
                        } else {
                            0
                        }
                    }
                }
            };
        }
    }
    for k in 0..4 {
        for j in 0..3 {
            f[v_pl.pieces[0].pos(k, j) as usize] = rng.below(2 * D_X as u64) as i128 - D_X;
        }
    }
    for p in 0..2u64 {
        for j in 0..3u64 {
            f[l_pl.piece_of(0, 3 * p + j).unwrap().pos(0, 3 * p + j) as usize] = rng.below(8 * D_X as u64) as i128 - 4 * D_X;
        }
    }
    if let Some((blk, i, k)) = o.change {
        let x = match blk {
            0 => x_pl.pieces[0].pos(i, k),
            1 => p_pl.pieces[0].pos(i, k),
            _ => unreachable!(),
        };
        f[x as usize] += 1;
    }
    let prompt = vec![3u64, 1];
    // The reply: the argmax of each decision's three logits.
    let reply: Vec<u64> = (0..2u64).map(|p| (0..3u64).max_by_key(|j| f[l_pl.piece_of(0, 3 * p + j).unwrap().pos(0, 3 * p + j) as usize]).unwrap()).collect();
    // The outputs, computed independently of the prover (naive sums, exact integers). P is read on
    // its support (tril(0)), on the full rectangle in the a6 form (its masked entries hold 0 there)
    // and by the cheat that attends to a later token.
    let full_p = o.a6_rows || o.masked == Masked::AttendFull;
    let pval = |i: u64, k: u64| if full_p || k <= i { f[p_pl.pieces[0].pos(i, k) as usize] } else { 0 };
    let y0_pl = Placement::one(Piece::whole(3, 4, Inner::Row, 2, pos::Y0));
    let y1_pl = Placement::one(Piece::whole(4, 3, Inner::Row, 2, pos::Y1));
    let y2_pl = Placement::one(Piece::whole(2, 4, Inner::Row, 1, pos::Y2));
    let y3_pl = Placement::one(Piece::whole(1, 2, Inner::Row, 0, pos::Y3));
    let mut y0 = vec![0i128; 12];
    for i in 0..3 {
        for j in 0..4 {
            // Y over 2^{F_x + F_θ}; plus the bias; rounded to D_x.
            let y: i128 = (0..5).map(|k| f[wpos_x0(i, k) as usize] * w0(k, j)).sum();
            y0[(i * 4 + j) as usize] = rhe(y + (t[20 + j as usize] << F_X), F_TH);
        }
    }
    let mut y1 = vec![0i128; 12];
    for i in 0..4 {
        for j in 0..3 {
            let y: i128 = (0..4).map(|k| pval(i, k) * f[v_pl.pieces[0].pos(k, j) as usize]).sum();
            y1[(i * 3 + j) as usize] = rhe(y, F_X + 3); // g = 1/8
        }
    }
    for i in 0..3 {
        for j in 0..4 {
            f[y0_pl.pieces[0].pos(i, j) as usize] = y0[(i * 4 + j) as usize];
        }
    }
    for i in 0..4 {
        for j in 0..3 {
            f[y1_pl.pieces[0].pos(i, j) as usize] = y1[(i * 3 + j) as usize];
        }
    }
    for i in 0..2 {
        for j in 0..4 {
            f[y2_pl.pieces[0].pos(i, j) as usize] = rhe(w0(prompt[i as usize], j) << F_X, F_TH);
        }
    }
    for p in 0..2u64 {
        let c = 3 * p + reply[p as usize];
        f[y3_pl.pieces[0].pos(0, p) as usize] = f[l_pl.piece_of(0, c).unwrap().pos(0, c) as usize];
    }
    // Explicit rows' variables.
    let (eb, ecp, ewp, esq) = (pos::EXTRA, pos::EXTRA + 1, pos::EXTRA + 2, pos::EXTRA + 3);
    f[eb as usize] = D_X; // b = 1
    f[ecp as usize] = f[wpos_x0(1, 1) as usize] - if o.change == Some((0, 1, 1)) { 1 } else { 0 };
    let x_in = 3 * D_X / 4;
    f[ewp as usize] = rhe(x_in * t[24], F_TH);
    // Layout: public [0, 4), Θ at c* = 1 (k_θ = 5), W at c* = 1 (k_w = 9), the products from 1024.
    let layout = Layout { k: 11, theta: Block { c_star: 1, k: 5, n_used: n_th }, w: Block { c_star: 1, k: 9, n_used: n_w }, c_one: 0 };
    let wc = |x: u64| layout.w.col(x) as u32;
    let tc = |x: u64| layout.theta.col(x) as u32;
    let (c_one, c_in, c_out) = (0u32, 1u32, 3u32);
    // Rounding rows first (aligned pieces), then the explicit approximate rows from row 38.
    let rows_p = [Piece::whole(3, 4, Inner::Row, 2, 0), Piece::whole(4, 3, Inner::Row, 2, 4), Piece::whole(2, 4, Inner::Row, 1, 14), Piece::whole(1, 2, Inner::Row, 0, 36)];
    let blocks_p = [Piece::whole(3, 4, Inner::Row, 2, 256), Piece::whole(4, 3, Inner::Row, 2, 260), Piece::whole(2, 4, Inner::Row, 1, 528), Piece::whole(1, 2, Inner::Row, 0, 1064)];
    type Row = [Vec<(u32, i128)>; 3];
    let mut approx: Vec<Row> = vec![Default::default(); 38];
    approx.push([vec![(c_in, one)], vec![(tc(24), one)], vec![(wc(ewp), one)]]);
    approx.push([vec![(wc(y0_pl.pieces[0].pos(0, 0)), one), (wc(y1_pl.pieces[0].pos(0, 0)), one)], vec![(c_one, one)], vec![(c_out, one)]]);
    for i in 0..4u64 {
        let a: Vec<(u32, i128)> = (0..=i).map(|k| (wc(p_pl.pieces[0].pos(i, k)), one)).collect();
        approx.push([a, vec![(c_one, one)], vec![(c_one, one)]]);
    }
    for j in 0..N_SQ as u64 {
        let (pa, ps) = (esq + 2 * j, esq + 2 * j + 1);
        let a = rng.below(1 << 22) as i128 - (1 << 21);
        f[pa as usize] = a;
        f[ps as usize] = (a * a + D_X / 2) / D_X;
        approx.push([vec![(wc(pa), one)], vec![(wc(pa), one)], vec![(wc(ps), one)]]);
    }
    let mut exact: Vec<Row> = vec![
        [vec![(wc(eb), one)], vec![(c_one, one), (wc(eb), -one)], vec![]],
        [vec![(wc(wpos_x0(1, 1)), one)], vec![(c_one, one)], vec![(wc(ecp), one)]],
    ];
    if o.a6_rows {
        for i in 0..4u64 {
            for k in i + 1..4 {
                exact.push([vec![(wc(p_pl.pieces[0].pos(i, k)), one)], vec![(c_one, one)], vec![]]);
            }
        }
    }
    let out_v = y0[0] + y1[0];
    let build = |rows: &Vec<Row>| -> Structure {
        let mut e: [Vec<(u32, u32, i128)>; 3] = Default::default();
        for (r, row) in rows.iter().enumerate() {
            for (i, side) in row.iter().enumerate() {
                e[i].extend(side.iter().map(|(c, v)| (r as u32, *c, *v)));
            }
        }
        let [a, b, c] = e.map(|x| Csr::from_entries(rows.len(), x).unwrap());
        Structure { a, b, c }
    };
    let pubsegs = vec![
        PubSegment { kind: PubKind::One, name: "1".into(), col0: 0, len: 1 },
        PubSegment { kind: PubKind::In, name: "x".into(), col0: 1, len: 2 },
        PubSegment { kind: PubKind::Out, name: "y".into(), col0: 3, len: 1 },
    ];
    let par = RunParams { grids: Grids { f_x: F_X, f_theta: F_TH, f_c: F_C }, b_w: B_W, eps: Rational::from((Integer::from(1), Integer::from(1) << 8)), split: SPLIT_06 };
    let cm = ThetaOracle::memory(&theta_params, t.clone()).unwrap().cm();
    let pin = ThetaPin { params: theta_params, cm, dummy: false };
    let prod = vec![
        ProdBlock { m: 3, k: 5, n: 4, left: Factor::Committed { oracle: Oracle::W, place: x_pl, support: None, param: None }, right: Factor::Committed { oracle: Oracle::Theta, place: w0_pl.clone(), support: None, param: None }, block: blocks_p[0] },
        ProdBlock {
            m: 4,
            k: 4,
            n: 3,
            left: Factor::Committed { oracle: Oracle::W, place: p_pl, support: if o.a6_rows { None } else { Some(Support::Tril(0)) }, param: None },
            right: Factor::Committed { oracle: Oracle::W, place: v_pl, support: None, param: None },
            block: blocks_p[1],
        },
        ProdBlock { m: 2, k: 5, n: 4, left: Factor::Public { rule: PublicRule::OnehotRows, first: 0, count: 2, stride: 0 }, right: Factor::Committed { oracle: Oracle::Theta, place: w0_pl, support: None, param: None }, block: blocks_p[2] },
        ProdBlock { m: 1, k: 6, n: 2, left: Factor::Committed { oracle: Oracle::W, place: l_pl, support: None, param: None }, right: Factor::Public { rule: PublicRule::OnehotCols, first: 2, count: 2, stride: 3 }, block: blocks_p[3] },
    ];
    let round = vec![
        RoundBlock { p: 0, rows: Placement::one(rows_p[0]), g: one, bias: Some(bias_pl), bias_param: None, out: y0_pl, support: None },
        RoundBlock { p: 1, rows: Placement::one(rows_p[1]), g: one / 8, bias: None, bias_param: None, out: y1_pl, support: None },
        RoundBlock { p: 2, rows: Placement::one(rows_p[2]), g: one, bias: None, bias_param: None, out: y2_pl, support: None },
        RoundBlock { p: 3, rows: Placement::one(rows_p[3]), g: one, bias: None, bias_param: None, out: y3_pl, support: None },
    ];
    let mut inst = Instance::from_parts(par, layout, pubsegs, build(&approx), build(&exact), pin).unwrap().with_products(prod, round);
    inst.prompt_ids = prompt.clone();
    inst.reply_len = 2;
    inst.in_values = vec![None, Some(vec![x_in, D_X / 3]), None];
    let st = Statement { public: vec![D_X, x_in, D_X / 3, out_v], prompt_ids: prompt, reply_ids: reply };
    Toy3 { inst, st, f, t }
}

pub(super) fn run3(t: &Toy3, knobs: &Knobs) -> Result<CoreOutput, String> {
    let theta = ThetaOracle::memory(&t.inst.theta.params, t.t.clone()).unwrap();
    prove_core(&t.inst, &t.st, &t.f, &theta, knobs, &mut Timings::default())
}

#[test]
fn the_hand_built_instance_is_proved_and_its_rounding_rows_evaluate_in_closed_form() {
    let t = toy3(Opts::default());
    t.inst.assert_parameters().unwrap();
    assert_eq!((t.inst.kappa(), t.inst.committed_factors(), t.inst.m(), t.inst.m_ex()), (3, 6, 38 + 6 + N_SQ, 2));
    let o = run3(&t, &Knobs::default()).unwrap();
    assert!(o.true_s > 0 && t.inst.eps_ok(&o.true_s));
    assert_eq!((o.proof.stage.prod_sc.len(), o.proof.stage.factors.len()), (3, 6));
    verify(&t.inst, &t.st, &o.proof).unwrap();
    assert_eq!(run3(&t, &Knobs::default()).unwrap().proof.to_bytes(), o.proof.to_bytes(), "deterministic");
    // The rounding blocks' part of (Ã, B̃, C̃)(α, β) against the sum over every entry.
    let m = mont();
    let mut rng = Rng(0x510e527fade682d1);
    let (alpha, beta) = (rng.fes(&m, t.inst.s), rng.fes(&m, t.inst.layout.k));
    let r = rounding_eval(&m, &t.inst, &alpha, &beta);
    let dc_inv = m.inv(pow2(&m, F_C));
    let mut want = [m.zero(); 3];
    let l = &t.inst.layout;
    for rb in &t.inst.round {
        let b = &t.inst.prod[rb.p];
        for i in 0..b.m {
            for j in 0..b.n {
                let ea = eq_at(&m, &alpha, rb.rows.pieces[0].pos(i, j));
                let g = m.mul(m.from_i128(rb.g), dc_inv);
                let mut a = m.mul(g, eq_at(&m, &beta, b.block.pos(i, j)));
                if let Some(bp) = &rb.bias {
                    a = m.add(a, eq_at(&m, &beta, l.theta.col(bp.piece_of(0, j).unwrap().pos(0, j))));
                }
                want[0] = m.add(want[0], m.mul(ea, a));
                want[1] = m.add(want[1], m.mul(ea, eq_at(&m, &beta, l.c_one)));
                want[2] = m.add(want[2], m.mul(ea, eq_at(&m, &beta, l.w.col(rb.out.piece_of(i, j).unwrap().pos(i, j)))));
            }
        }
    }
    assert_eq!(r, want);
    // The six u_i include them.
    let u = eval_matrices(&m, &t.inst, &alpha, &beta);
    assert_ne!(u[0], want[0]);
}

#[test]
fn every_tamper_of_a_proof_with_products_is_rejected() {
    let mut t = toy3(Opts::default());
    let o = run3(&t, &Knobs::default()).unwrap();
    let bytes = o.proof.to_bytes();
    let out = tamper::sweep(&mut t.inst, &t.st, &o.proof, &bytes, &tamper::Options { stride: 1, opening_flips: 60 });
    assert_eq!(out["all_rejected"], serde_json::json!(true), "{}", out["accepted_tampers"]);
    assert_eq!(out["prod_sc_rounds"], serde_json::json!(3));
    assert_eq!(out["factor_values"], serde_json::json!(6));
    for k in ["above (2^24·D_g + 1)", "below (−2^24·D_g − 1)", "at the bound (2^24·D_g)", "at the bound (−2^24·D_g)"] {
        assert_eq!(out["format_check"][k]["as_expected"], serde_json::json!(true), "{k}");
    }
    eprintln!("tamper sweep with products: {} named, {} byte flips", out["named_tampers"], out["byte_flips"]);
    verify(&t.inst, &t.st, &o.proof).unwrap();
}

#[test]
fn provers_that_cheat_on_products_weights_or_phi_are_rejected() {
    let t = toy3(Opts::default());
    let honest = run3(&t, &Knobs::default()).unwrap();
    for cheat in [Cheat::Tau, Cheat::Lambda, Cheat::PhiW, Cheat::PhiTheta, Cheat::ProductValue] {
        let o = run3(&t, &Knobs { cheat, ..Knobs::default() }).unwrap();
        assert_ne!(o.proof, honest.proof, "{cheat:?}");
        let e = verify(&t.inst, &t.st, &o.proof).unwrap_err();
        eprintln!("{cheat:?}: {e}");
        if cheat == Cheat::ProductValue {
            assert!(t.inst.eps_ok(&o.true_s), "the chosen product value keeps ‖E‖₂ ≤ ε");
            assert!(e.starts_with("Π_prod"), "{e}");
        }
    }
    // One weight entry different from the committed one, cm unchanged (a weight test).
    let theta = ThetaOracle::memory(&t.inst.theta.params, t.t.clone()).unwrap();
    let bad = theta.with_override(0, t.t[0] + 1);
    assert_eq!(bad.cm(), t.inst.theta.cm);
    let o = prove_core(&t.inst, &t.st, &t.f, &bad, &Knobs { cheat: Cheat::ThetaEntry, ..Knobs::default() }, &mut Timings::default()).unwrap();
    let e = verify(&t.inst, &t.st, &o.proof).unwrap_err();
    eprintln!("a weight entry ≠ the committed one: {e}");
    // A false S.
    let o = run3(&t, &Knobs { claim_s: Some(Integer::from(&honest.true_s + 1)), ..Knobs::default() }).unwrap();
    assert!(verify(&t.inst, &t.st, &o.proof).is_err());
}

/// change one committed factor entry, recompute Y, the rounded outputs, E and
/// S from the changed values: accepted exactly when every row still holds.
#[test]
fn a_changed_factor_entry_is_accepted_exactly_when_every_row_holds() {
    // X0[0, 0] is read by p0 only: the changed instance still holds.
    let t = toy3(Opts { change: Some((0, 0, 0)), ..Opts::default() });
    let o = run3(&t, &Knobs::default()).unwrap();
    verify(&t.inst, &t.st, &o.proof).unwrap();
    // X0[1, 1] is also read by the exact copy row, which no longer holds.
    let t = toy3(Opts { change: Some((0, 1, 1)), ..Opts::default() });
    let e = run3(&t, &Knobs::default()).err().unwrap();
    assert!(e.starts_with("exactness: exact row 1 "), "{e}");
    let o = run3(&t, &Knobs { no_exact_abort: true, ..Knobs::default() }).unwrap();
    assert!(t.inst.eps_ok(&o.true_s));
    assert!(verify(&t.inst, &t.st, &o.proof).unwrap_err().starts_with("sum-check 1"));
}

/// support tests 1, 2 and 4 on the hand-built instance (the micro-benchmark prod-masked runs them
/// through the binaries).
#[test]
fn the_support_tests_of_s9() {
    let base = toy3(Opts::default());
    let honest = run3(&base, &Knobs::default()).unwrap();
    // 1. Random values at the masked positions: accepted; the same digest, outputs and products.
    let rnd = toy3(Opts { masked: Masked::Random, ..Opts::default() });
    assert_ne!(rnd.f, base.f);
    let o = run3(&rnd, &Knobs::default()).unwrap();
    verify(&rnd.inst, &rnd.st, &o.proof).unwrap();
    assert_eq!(rnd.inst.digest(&rnd.st), base.inst.digest(&base.st));
    assert_eq!(rnd.st, base.st);
    assert_eq!(o.product_digest, honest.product_digest);
    assert_eq!(o.true_s, honest.true_s);
    assert_ne!(o.proof.root_w, honest.proof.root_w);
    // 2. A prover that attends to a later token (the full rectangle everywhere): rejected; the
    //    control, a verifier that ignores the support (full-rectangle claim vectors), passes it: the support is what rejects it.
    let att = toy3(Opts { masked: Masked::AttendFull, ..Opts::default() });
    let o = run3(&att, &Knobs { cheat: Cheat::FullRectangle, ..Knobs::default() }).unwrap();
    assert!(att.inst.eps_ok(&o.true_s), "the full-rectangle relation holds");
    assert_ne!(o.product_digest, honest.product_digest);
    let e = verify(&att.inst, &att.st, &o.proof).unwrap_err();
    eprintln!("S-§9.2, attends to a later token: {e}");
    FULL_RECTANGLE_CLAIMS.with(|f| f.set(true));
    let control = verify(&att.inst, &att.st, &o.proof);
    FULL_RECTANGLE_CLAIMS.with(|f| f.set(false));
    control.expect("the control (a verifier with full-rectangle claim vectors) passes the cheat");
    //    The variant: honest outputs (the supported product), A_p and â_p from the full rectangle
    //    with nonzero masked entries.
    let o = run3(&rnd, &Knobs { cheat: Cheat::FullRectangleProd, ..Knobs::default() }).unwrap();
    let e = verify(&rnd.inst, &rnd.st, &o.proof).unwrap_err();
    eprintln!("S-§9.2, variant: {e}");
    // 4. the a6 form's exact rows against the support: identical outputs, m_ex larger by the masked count.
    let a6 = toy3(Opts { a6_rows: true, ..Opts::default() });
    assert_eq!(a6.st, base.st);
    assert_eq!(a6.f, base.f);
    assert_eq!(a6.inst.m_ex(), base.inst.m_ex() + 6);
    assert_ne!(a6.inst.digest(&a6.st), base.inst.digest(&base.st));
    let o = run3(&a6, &Knobs::default()).unwrap();
    verify(&a6.inst, &a6.st, &o.proof).unwrap();
    assert_eq!(o.product_digest, honest.product_digest);
    //    In the a6 form a masked entry changed by one unit is rejected; with the support it is free.
    let a6c = toy3(Opts { a6_rows: true, change: Some((1, 0, 2)), ..Opts::default() });
    assert!(run3(&a6c, &Knobs::default()).err().unwrap().starts_with("exactness"));
    let o = run3(&a6c, &Knobs { no_exact_abort: true, ..Knobs::default() }).unwrap();
    assert!(verify(&a6c.inst, &a6c.st, &o.proof).is_err());
    let sc = toy3(Opts { change: Some((1, 0, 2)), ..Opts::default() });
    let o = run3(&sc, &Knobs::default()).unwrap();
    verify(&sc.inst, &sc.st, &o.proof).unwrap();
    // 3. A support equal to the whole rectangle is refused.
    let mut whole = toy3(Opts::default());
    if let Factor::Committed { support, .. } = &mut whole.inst.prod[1].left {
        *support = Some(Support::Tril(3));
    }
    assert!(whole.inst.assert_parameters().unwrap_err().contains("whole rectangle"));
}

/// Prop 5.2 of the products' soundness proof: with `K = 3` the position `3` of both factors' subcubes is an
/// ordinary entry. A prover that proves the product of the padded subcubes (entries at the
/// padding positions, evaluation claims in place of claim vectors: its claim vectors cover the
/// subcube) is rejected by v2's verifier, whose claim vectors cover the factor's positions only.
#[test]
fn the_counterexample_of_prop_5_2_is_rejected() {
    let par = RunParams { grids: Grids { f_x: F_X, f_theta: F_TH, f_c: F_C }, b_w: B_W, eps: Rational::from((Integer::from(1), Integer::from(1) << 8)), split: SPLIT_06 };
    let tp = typed::Params::new(Oracle::Theta, B_TH, 4, 7, F_TH, SPLIT_06).unwrap();
    let t: Vec<i128> = vec![D_TH / 2, -D_TH / 4, D_TH / 8, -(D_TH - 1)]; // t[3]: the padding, nonzero
    let mut f = vec![D_X / 3, D_X / 5, -D_X / 7, -(D_X - 3), 0, 0]; // f[3]: the padding; f[4] = Ŷ
    let layout = Layout { k: 10, theta: Block { c_star: 1, k: 7, n_used: 4 }, w: Block { c_star: 1, k: 8, n_used: 6 }, c_one: 0 };
    let block = |kk: u64| ProdBlock {
        m: 1,
        k: kk,
        n: 1,
        left: Factor::Committed { oracle: Oracle::W, place: Placement::one(Piece::whole(1, kk, Inner::Col, 2, 0)), support: None, param: None },
        right: Factor::Committed { oracle: Oracle::Theta, place: Placement::one(Piece::whole(kk, 1, Inner::Row, 2, 0)), support: None, param: None },
        block: Piece::whole(1, 1, Inner::Row, 0, 768),
    };
    let rb = RoundBlock { p: 0, rows: Placement::one(Piece::whole(1, 1, Inner::Row, 0, 0)), g: DC, bias: None, bias_param: None, out: Placement::one(Piece::whole(1, 1, Inner::Row, 0, 4)), support: None };
    let empty = |rows| Structure { a: Csr::from_entries(rows, vec![]).unwrap(), b: Csr::from_entries(rows, vec![]).unwrap(), c: Csr::from_entries(rows, vec![]).unwrap() };
    let pubs = vec![PubSegment { kind: PubKind::One, name: "1".into(), col0: 0, len: 1 }];
    let cm = ThetaOracle::memory(&tp, t.clone()).unwrap().cm();
    let mk = |kk: u64| -> Instance {
        Instance::from_parts(par.clone(), layout, pubs.clone(), empty(1), empty(0), ThetaPin { params: tp.clone(), cm, dummy: false }).unwrap().with_products(vec![block(kk)], vec![rb.clone()])
    };
    let (real, padded) = (mk(3), mk(4));
    real.assert_parameters().unwrap();
    padded.assert_parameters().unwrap();
    assert_eq!((real.kappa(), padded.kappa()), (2, 2));
    // The cheater's Ŷ is the padded product, rounded; the honest Ŷ the real one.
    let ycheat: i128 = (0..4).map(|k| f[k] * t[k]).sum();
    let yreal: i128 = (0..3).map(|k| f[k] * t[k]).sum();
    let st = Statement { public: vec![D_X], prompt_ids: vec![], reply_ids: vec![] };
    let theta = ThetaOracle::memory(&tp, t.clone()).unwrap();
    f[4] = rhe(yreal, F_TH);
    let o = prove_core(&real, &st, &f, &theta, &Knobs::default(), &mut Timings::default()).unwrap();
    verify(&real, &st, &o.proof).unwrap();
    f[4] = rhe(ycheat, F_TH);
    let o = prove_core(&real, &st, &f, &theta, &Knobs { view: Some(Arc::new(padded)), ..Knobs::default() }, &mut Timings::default()).unwrap();
    assert!(real.eps_ok(&o.true_s), "the padded product's rounding row holds");
    let e = verify(&real, &st, &o.proof).unwrap_err();
    eprintln!("Prop 5.2's prover: {e}");
    assert!(e.starts_with("red/"), "{e}");
}

/// The stored weight oracle gives the same proof as the in-memory one.
#[test]
fn the_stored_weight_oracle_proves_like_the_in_memory_one() {
    let t = toy3(Opts::default());
    let p = &t.inst.theta.params;
    let dir = std::env::temp_dir().join(format!("v3-store-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let packed = typed::pack_signed(p, &t.t).unwrap();
    let (root, committed) = typed::commit(p, &p.lig.twiddles(), packed);
    let t_plus = typed::offset_u64(p, &t.t).unwrap();
    typed::store::write(&dir, p, &root, &t_plus, &committed, serde_json::json!({})).unwrap();
    let stored = ThetaOracle::stored(&dir).unwrap();
    assert_eq!(stored.cm(), t.inst.theta.cm);
    let a = prove_core(&t.inst, &t.st, &t.f, &stored, &Knobs::default(), &mut Timings::default()).unwrap();
    let b = run3(&t, &Knobs::default()).unwrap();
    assert_eq!(a.proof.to_bytes(), b.proof.to_bytes());
    let (pin, _) = ThetaPin::from_record(&dir.join("cm.json")).unwrap();
    assert_eq!(pin, t.inst.theta);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn assert_parameters_refuses_the_structures_v3_excludes() {
    type Change = Box<dyn Fn(&mut Instance)>;
    let cases: Vec<(&str, Change)> = vec![
        (
            "an exact row on a product column (S1)",
            Box::new(|i| {
                let c = i.prod[0].block.pos(0, 0) as u32;
                i.exact.a = Csr::from_entries(i.exact.a.rows, vec![(0, c, 1)]).unwrap();
            }),
        ),
        (
            "a rounding row with a second entry in B (S2)",
            Box::new(|i| {
                let mut e: Vec<(u32, u32, i128)> = (0..i.approx.b.rows)
                    .flat_map(|r| {
                        let (c, v) = i.approx.b.row(r);
                        c.iter().zip(v).map(move |(c, v)| (r as u32, *c, *v)).collect::<Vec<_>>()
                    })
                    .collect();
                e.push((1, 7, 3));
                i.approx.b = Csr::from_entries(i.approx.b.rows, e).unwrap();
            }),
        ),
        ("two product blocks overlap", Box::new(|i| i.prod[1].block.base = 256)),
        ("a product block in the witness block", Box::new(|i| i.prod[3].block.base = 600)),
        (
            "a factor outside n_w^used",
            Box::new(|i| {
                if let Factor::Committed { place, .. } = &mut i.prod[0].left {
                    place.pieces[0].base = 500
                }
            }),
        ),
        ("a factor placement that does not cover the factor", Box::new(|i| i.prod[0].k = 6)),
        ("the rounding blocks out of order", Box::new(|i| i.round.swap(0, 1))),
        (
            "a missing rounding block",
            Box::new(|i| {
                i.round.pop();
            }),
        ),
        ("two rounding blocks share rows", Box::new(|i| i.round[1].rows.pieces[0].base = 0)),
        ("|g| > N_X", Box::new(|i| i.round[0].g = (1i128 << 96) + 1)),
        (
            "a bias outside Θ's used positions",
            Box::new(|i| {
                if let Some(b) = &mut i.round[0].bias {
                    b.pieces[0].base = 26
                }
            }),
        ),
        (
            "a support out of range",
            Box::new(|i| {
                if let Factor::Committed { support, .. } = &mut i.prod[1].left {
                    *support = Some(Support::Tril(-5))
                }
            }),
        ),
        (
            "a support equal to the whole rectangle",
            Box::new(|i| {
                if let Factor::Committed { support, .. } = &mut i.prod[1].left {
                    *support = Some(Support::Tril(4))
                }
            }),
        ),
        ("a public rule with the wrong count", Box::new(|i| i.prod[2].left = Factor::Public { rule: PublicRule::OnehotRows, first: 0, count: 1, stride: 0 })),
        ("a public rule past the token list", Box::new(|i| i.prod[3].right = Factor::Public { rule: PublicRule::OnehotCols, first: 3, count: 2, stride: 3 })),
        (
            "(A6^ty): K·R_X·R_W > 2^58",
            Box::new(|i| {
                i.par.b_w = F_X + 59;
                i.w = typed::Params::new(Oracle::W, F_X + 59, i.w.n_used, i.w.k, F_X, SPLIT_06).unwrap();
            }),
        ),
        ("public segments out of order", Box::new(|i| i.pubsegs.swap(1, 2))),
        ("a public segment on a product column", Box::new(|i| i.pubsegs[2].col0 = 1024)),
        (
            "κ > 32",
            Box::new(|i| {
                i.prod[2].k = (1u64 << 32) + 1;
                i.prod[2].right = Factor::Public { rule: PublicRule::OnehotRows, first: 0, count: (1u64 << 32) + 1, stride: 0 };
            }),
        ),
    ];
    let ok = toy3(Opts::default());
    ok.inst.assert_parameters().unwrap();
    for (what, change) in cases {
        let mut t = toy3(Opts::default());
        change(&mut t.inst);
        let r = t.inst.assert_parameters();
        assert!(r.is_err(), "{what}: accepted");
        eprintln!("{what}: {}", r.unwrap_err());
    }
}

#[test]
fn the_statement_checks_run_before_the_transcript() {
    let t = toy3(Opts::default());
    t.inst.check_statement(&t.st).unwrap();
    let o = run3(&t, &Knobs::default()).unwrap();
    type Change = Box<dyn Fn(&mut Statement)>;
    let cases: Vec<(&str, Change)> = vec![
        ("a reply id past the stride", Box::new(|s| s.reply_ids[0] = 3)),
        ("a prompt id past the vocabulary", Box::new(|s| s.prompt_ids[1] = 5)),
        ("another prompt", Box::new(|s| s.prompt_ids[0] = 0)),
        ("a longer reply", Box::new(|s| s.reply_ids.push(0))),
        ("another `in`", Box::new(|s| s.public[1] += 1)),
    ];
    for (what, change) in cases {
        let mut s = t.st.clone();
        change(&mut s);
        let e = t.inst.check_statement(&s).unwrap_err();
        assert!(e.contains("before the transcript"), "{what}: {e}");
        assert!(verify(&t.inst, &s, &o.proof).unwrap_err().contains("before the transcript"), "{what}");
    }
}

/// Items 3, 4 and 5 of `H(instance)` bind every field of the descriptors (docs/PROTOCOL.md §4.8 for supports).
#[test]
fn the_digest_binds_every_field_of_the_blocks() {
    let t = toy3(Opts::default());
    let base = t.inst.digest(&t.st);
    type Change = Box<dyn Fn(&mut Instance)>;
    let cases: Vec<(&str, Change)> = vec![
        ("M", Box::new(|i| i.prod[0].m += 1)),
        ("K", Box::new(|i| i.prod[0].k += 1)),
        ("N", Box::new(|i| i.prod[0].n += 1)),
        (
            "a factor's oracle",
            Box::new(|i| {
                if let Factor::Committed { oracle, .. } = &mut i.prod[1].right {
                    *oracle = Oracle::Theta
                }
            }),
        ),
        (
            "a piece's i0",
            Box::new(|i| {
                if let Factor::Committed { place, .. } = &mut i.prod[0].right {
                    place.pieces[1].i0 += 1
                }
            }),
        ),
        (
            "a piece's inner",
            Box::new(|i| {
                if let Factor::Committed { place, .. } = &mut i.prod[0].left {
                    place.pieces[0].inner = Inner::Col
                }
            }),
        ),
        (
            "a piece's a",
            Box::new(|i| {
                if let Factor::Committed { place, .. } = &mut i.prod[0].left {
                    place.pieces[0].a += 1
                }
            }),
        ),
        (
            "a piece's base",
            Box::new(|i| {
                if let Factor::Committed { place, .. } = &mut i.prod[0].left {
                    place.pieces[0].base += 1
                }
            }),
        ),
        (
            "a support's d",
            Box::new(|i| {
                if let Factor::Committed { support, .. } = &mut i.prod[1].left {
                    *support = Some(Support::Tril(1))
                }
            }),
        ),
        (
            "a support removed",
            Box::new(|i| {
                if let Factor::Committed { support, .. } = &mut i.prod[1].left {
                    *support = None
                }
            }),
        ),
        ("a public rule", Box::new(|i| i.prod[2].left = Factor::Public { rule: PublicRule::OnehotCols, first: 0, count: 2, stride: 0 })),
        ("a public rule's first", Box::new(|i| i.prod[2].left = Factor::Public { rule: PublicRule::OnehotRows, first: 1, count: 2, stride: 0 })),
        ("a public rule's stride", Box::new(|i| i.prod[3].right = Factor::Public { rule: PublicRule::OnehotCols, first: 2, count: 2, stride: 4 })),
        ("a block's placement", Box::new(|i| i.prod[3].block.base += 1)),
        ("a rounding block's p", Box::new(|i| i.round[3].p = 2)),
        ("a rounding block's rows", Box::new(|i| i.round[0].rows.pieces[0].base += 64)),
        ("g", Box::new(|i| i.round[1].g += 1)),
        ("the bias removed", Box::new(|i| i.round[0].bias = None)),
        (
            "the bias moved",
            Box::new(|i| {
                if let Some(b) = &mut i.round[0].bias {
                    b.pieces[0].base += 1
                }
            }),
        ),
        ("Ŷ moved", Box::new(|i| i.round[2].out.pieces[0].base += 1)),
        (
            "a block removed",
            Box::new(|i| {
                i.prod.pop();
                i.round.pop();
            }),
        ),
    ];
    for (what, change) in cases {
        let mut u = toy3(Opts::default());
        change(&mut u.inst);
        assert_ne!(u.inst.digest(&t.st), base, "{what}");
    }
    // A support is the tag w-supp, then the placement, then "tril" and d as an i64 (docs/PROTOCOL.md §4.8).
    let items = t.inst.digest_items(&t.st);
    let item3 = &items[2].1;
    let find = |s: &[u8]| item3.windows(s.len()).position(|w| w == s);
    assert!(find(b"w-supp").is_some() && find(b"tril").is_some() && find(b"onehot-rows").is_some() && find(b"onehot-cols").is_some());
    let mut e = Enc::default();
    e.u64(3);
    assert_eq!(items[4].1, e.0, "item 5 is κ");
}
