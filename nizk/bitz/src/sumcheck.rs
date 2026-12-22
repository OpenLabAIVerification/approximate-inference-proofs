//! The generic product sum-check over `K` (docs/PROTOCOL.md §0.2): proves `Σ_x Π_t f_t(x) = claim`
//! for multilinear `f_t` given by their tables over `{0,1}^n`, of degree `d` = the number of
//! factors. Variables are bound lowest first (`X_0` first, pairing entries `2m` and `2m+1`). Round
//! `j` sends `h_j` as its `d+1` coefficients, constant term first; the verifier checks
//! `h_j(0) + h_j(1)` against the running claim. Over `K` the evaluation points `0, 1, …, d` are the
//! field elements with those bit patterns.
//!
//! Transcript labels: `<label>/<j>` for the round polynomial, `<label>/<j>/r` for its challenge.

use gf128::{Gf128 as K, K4, Wide256, Wide4};
use rayon::prelude::*;
use transcript::Transcript;

use crate::util::{eq_table, vec_huge};

fn point(i: usize) -> K {
    K(i as u128)
}

/// Coefficients, constant first, of the polynomial of degree `≤ d` with `p(point(i)) = evals[i]`.
pub fn interpolate(evals: &[K]) -> Vec<K> {
    let d = evals.len() - 1;
    let mut coeffs = vec![K::ZERO; d + 1];
    for (i, &yi) in evals.iter().enumerate() {
        let mut num = vec![K::ONE];
        let mut den = K::ONE;
        for j in 0..=d {
            if j == i {
                continue;
            }
            let pj = point(j);
            let mut next = vec![K::ZERO; num.len() + 1];
            for (k, &c) in num.iter().enumerate() {
                next[k + 1] += c;
                next[k] += c * pj; // −pj = pj in characteristic 2
            }
            num = next;
            den *= point(i) + pj;
        }
        let scale = yi * den.inv();
        for (c, n) in coeffs.iter_mut().zip(&num) {
            *c += *n * scale;
        }
    }
    coeffs
}

pub fn horner(coeffs: &[K], r: K) -> K {
    coeffs.iter().rev().fold(K::ZERO, |acc, c| acc * r + *c)
}

pub fn coeff_bytes(coeffs: &[K]) -> Vec<u8> {
    coeffs.iter().flat_map(|c| c.to_le_bytes()).collect()
}

/// The pair `(x0, x1)` of entries that pair `m` combines when the variable being bound is at
/// stride `w` (a power of two): pair `m = b·w + c` is entries `2b·w + c` and `2b·w + c + w`.
/// `ROWS = false` is the usual `w = 1`, written as `2m, 2m + 1` so that it compiles to the loop of
/// a fixed stride (a run-time stride made the generic sum-check 1.7× slower, `bitz-bench`).
#[inline(always)]
fn pair<const ROWS: bool>(m: usize, w: usize) -> (usize, usize) {
    if ROWS {
        let x0 = m + (m & !(w - 1));
        (x0, x0 + w)
    } else {
        (2 * m, 2 * m + 1)
    }
}

/// Pair indices per parallel task (and the size below which a round runs on one thread).
const MIN_PAR: usize = 1 << 12;
/// The generic round evaluates at most this many points (degree ≤ 7).
const MAX_POINTS: usize = 8;

/// The coefficients of round polynomial over the pairs of stride `w`: [`deg2_coeffs`] for two
/// tables, else `interpolate(round_evals(…))`. Both give the same polynomial.
fn round_coeffs<T: AsRef<[K]> + Sync>(tables: &[T], w: usize) -> Vec<K> {
    match (tables.len(), w == 1) {
        (2, true) => deg2_coeffs::<false>(tables[0].as_ref(), tables[1].as_ref(), 1),
        (2, false) => deg2_coeffs::<true>(tables[0].as_ref(), tables[1].as_ref(), w),
        _ => interpolate(&round_evals(tables, w)),
    }
}

/// Degree 2: with `(a0, a1)`, `(b0, b1)` the pair of each
/// table, `h(Z) = Σ (a0 + Z·(a0+a1))·(b0 + Z·(b0+b1))` has `c0 = Σ a0·b0`,
/// `c2 = Σ (a0+a1)·(b0+b1)` and `h(1) = Σ a1·b1 = c0 + c1 + c2`. Three products per pair,
/// accumulated unreduced, no allocation; the coefficients `interpolate` would give.
fn deg2_coeffs<const ROWS: bool>(t0: &[K], t1: &[K], w: usize) -> Vec<K> {
    let half = t0.len() / 2;
    let one = |mut s: [Wide256; 3], m: usize| {
        let (x0, x1) = pair::<ROWS>(m, w);
        let (a0, a1, b0, b1) = (t0[x0], t0[x1], t1[x0], t1[x1]);
        s[0] = s[0].add_mul(a0, b0);
        s[1] = s[1].add_mul(a1, b1);
        s[2] = s[2].add_mul(a0 + a1, b0 + b1);
        s
    };
    let s = if half >= MIN_PAR {
        (0..half).into_par_iter().with_min_len(MIN_PAR).fold(|| [Wide256::ZERO; 3], one).reduce(|| [Wide256::ZERO; 3], add_wide3)
    } else {
        (0..half).fold([Wide256::ZERO; 3], one)
    };
    let (c0, h1, c2) = (s[0].reduce(), s[1].reduce(), s[2].reduce());
    vec![c0, c0 + h1 + c2, c2]
}

fn add_wide3(a: [Wide256; 3], b: [Wide256; 3]) -> [Wide256; 3] {
    [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])]
}

/// `h(point(z))` for `z = 0..=d`: `Σ_m Π_t (f_t[x0] + z·(f_t[x0] + f_t[x1]))` over the pairs of
/// stride `w`. The reference for the specialised rounds.
fn round_evals<T: AsRef<[K]> + Sync>(tables: &[T], w: usize) -> Vec<K> {
    if w == 1 { round_evals_at::<false, T>(tables, 1) } else { round_evals_at::<true, T>(tables, w) }
}

fn round_evals_at<const ROWS: bool, T: AsRef<[K]> + Sync>(tables: &[T], w: usize) -> Vec<K> {
    let d = tables.len();
    assert!(d < MAX_POINTS, "sum-check: degree {d} above {}", MAX_POINTS - 1);
    let half = tables[0].as_ref().len() / 2;
    // A fixed-size array per pair (no heap `Vec` per pair).
    let one = |mut acc: [K; MAX_POINTS], m: usize| {
        let (x0, x1) = pair::<ROWS>(m, w);
        let mut prod = [K::ONE; MAX_POINTS];
        for t in tables {
            let t = t.as_ref();
            let (a, b) = (t[x0], t[x1]);
            let diff = a + b;
            for (z, x) in prod[..=d].iter_mut().enumerate() {
                *x *= a + point(z) * diff;
            }
        }
        for (x, p) in acc[..=d].iter_mut().zip(prod) {
            *x += p;
        }
        acc
    };
    let add = |mut x: [K; MAX_POINTS], y: [K; MAX_POINTS]| {
        for (a, b) in x.iter_mut().zip(y) {
            *a += b;
        }
        x
    };
    let acc = if half >= MIN_PAR {
        (0..half).into_par_iter().with_min_len(MIN_PAR).fold(|| [K::ZERO; MAX_POINTS], one).reduce(|| [K::ZERO; MAX_POINTS], add)
    } else {
        (0..half).fold([K::ZERO; MAX_POINTS], one)
    };
    acc[..=d].to_vec()
}

/// Bind `t`'s variable of stride `w` at `r`: the result is written into `spare`, and the two are
/// swapped, so that the old table is the next round's spare. After a sequence's first round
/// nothing is allocated. (For GKR's rounds this saved little: the cost was the separate
/// write pass, not the allocation; `prove_eq_rounds` binds in place instead.)
fn bind(t: &mut Vec<K>, r: K, w: usize, spare: &mut Vec<K>) {
    let half = t.len() / 2;
    if spare.capacity() < half {
        *spare = vec_huge(half);
    }
    if w == 1 { bind_at::<false>(t, r, 1, spare) } else { bind_at::<true>(t, r, w, spare) }
    std::mem::swap(t, spare);
}

fn bind_at<const ROWS: bool>(t: &[K], r: K, w: usize, out: &mut Vec<K>) {
    let half = t.len() / 2;
    let one = |m: usize| {
        let (x0, x1) = pair::<ROWS>(m, w);
        t[x0] + r * (t[x0] + t[x1])
    };
    if half >= MIN_PAR {
        (0..half).into_par_iter().map(one).collect_into_vec(out);
    } else {
        out.clear();
        out.extend((0..half).map(one));
    }
}

pub struct ProverOutput {
    /// Round polynomials, `d+1` coefficients each.
    pub polys: Vec<Vec<K>>,
    pub challenges: Vec<K>,
    /// `f_t(r)` for each factor.
    pub finals: Vec<K>,
}

/// The messages of some sum-check rounds: the round polynomials and, when the rounds are
/// ground, one nonce per round.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rounds {
    pub polys: Vec<Vec<K>>,
    pub nonces: Vec<u64>,
}

impl Rounds {
    pub fn size_bytes(&self) -> usize {
        self.polys.iter().map(|p| 16 * p.len()).sum::<usize>() + 8 * self.nonces.len()
    }
}

/// Run the first `rounds` rounds, binding the lowest variables of every table in place (a
/// partial sum-check, as Ligerito's levels use). Each round polynomial is absorbed as
/// `<label>/<j>`. With `grind > 0` bits, the round is then ground (§6.4: pow label `<label>/<j>`,
/// nonce absorbed as `<label>/<j>/nonce`). Then the challenge `<label>/<j>/r` is drawn.
pub fn prove_rounds(
    tables: &mut [Vec<K>],
    rounds: usize,
    grind: u32,
    tr: &mut Transcript,
    label: &str,
) -> (Rounds, Vec<K>) {
    prove_rounds_from(tables, rounds, grind, tr, label, 0)
}

/// [`prove_rounds`] for rounds numbered from `first` in the labels: a prover that computed its
/// first rounds another way (streaming, or off packed bits) finishes with this one, and the
/// transcript is the same as if one prover had run every round.
pub fn prove_rounds_from(
    tables: &mut [Vec<K>],
    rounds: usize,
    grind: u32,
    tr: &mut Transcript,
    label: &str,
    first: usize,
) -> (Rounds, Vec<K>) {
    rounds_at_stride(tables, 1, rounds, grind, tr, label, first)
}

/// [`prove_rounds_from`] (no grinding) for tables stored as rows of `w` entries (`w` a power of
/// two) whose next `rounds` variables are the row bits, lowest first: each round pairs row `2b`
/// with row `2b + 1` and halves the number of rows. The messages are those of the same rounds on
/// the tables in variable order (the round sums do not depend on the storage order); GKR stores
/// its bound tables row-major so that they are written in order.
pub fn prove_row_rounds_from(tables: &mut [Vec<K>], w: usize, rounds: usize, tr: &mut Transcript, label: &str, first: usize) -> (Rounds, Vec<K>) {
    assert!(w.is_power_of_two() && rounds <= (tables[0].len() / w).trailing_zeros() as usize, "row rounds: shape");
    rounds_at_stride(tables, w, rounds, 0, tr, label, first)
}

fn rounds_at_stride(
    tables: &mut [Vec<K>],
    w: usize,
    rounds: usize,
    grind: u32,
    tr: &mut Transcript,
    label: &str,
    first: usize,
) -> (Rounds, Vec<K>) {
    assert!(!tables.is_empty());
    let len = tables[0].len();
    assert!(len.is_power_of_two() && tables.iter().all(|t| t.len() == len));
    assert!(rounds <= len.trailing_zeros() as usize);
    let mut out = Rounds::default();
    let mut challenges = Vec::with_capacity(rounds);
    let mut spares: Vec<Vec<K>> = tables.iter().map(|_| Vec::new()).collect();
    for j in first..first + rounds {
        let r = send_round(tables, w, grind, tr, label, j, &mut out);
        for (t, s) in tables.iter_mut().zip(&mut spares) {
            bind(t, r, w, s);
        }
        challenges.push(r);
    }
    (out, challenges)
}

/// Round `j`'s message from the tables: absorbed (and ground) and pushed to `out`; returns the
/// challenge.
fn send_round<T: AsRef<[K]> + Sync>(tables: &[T], w: usize, grind: u32, tr: &mut Transcript, label: &str, j: usize, out: &mut Rounds) -> K {
    let coeffs = round_coeffs(tables, w);
    tr.absorb(&format!("{label}/{j}"), &coeff_bytes(&coeffs));
    if grind > 0 {
        out.nonces.push(tr.grind(&format!("{label}/{j}"), grind));
    }
    out.polys.push(coeffs);
    K(tr.challenge_k(&format!("{label}/{j}/r")))
}

/// [`prove_rounds`] on borrowed tables, returning the bound tables: the first round reads the
/// caller's tables and binds into new ones, so they are not copied first (Ligerito's level 0
/// would copy two 1 GiB tables, serially, at `ℓ = 2^33`). `rounds ≥ 1`.
pub fn prove_rounds_borrowed(tables: &[&[K]], rounds: usize, grind: u32, tr: &mut Transcript, label: &str) -> (Rounds, Vec<K>, Vec<Vec<K>>) {
    assert!(!tables.is_empty() && rounds >= 1, "borrowed rounds: at least one table and one round");
    let len = tables[0].len();
    assert!(len.is_power_of_two() && tables.iter().all(|t| t.len() == len) && rounds <= len.trailing_zeros() as usize);
    let mut out = Rounds::default();
    let r = send_round(tables, 1, grind, tr, label, 0, &mut out);
    let mut owned: Vec<Vec<K>> = tables
        .iter()
        .map(|t| {
            let mut b = vec_huge(len / 2);
            bind_at::<false>(t, r, 1, &mut b);
            b
        })
        .collect();
    let (rest, mut challenges) = rounds_at_stride(&mut owned, 1, rounds - 1, grind, tr, label, 1);
    out.polys.extend(rest.polys);
    out.nonces.extend(rest.nonces);
    challenges.insert(0, r);
    (out, challenges, owned)
}

/// The table `e` that [`prove_eq_rounds`] starts from, for tables of `len` entries stored as rows
/// of `w` and `alpha` the eq point of their variables in binding order (the row variables, then
/// the `log w` column variables): `eq` over every variable but the first, indexed as the first
/// round's pairs are (column bits low, the other row bits above). Empty when `len = 1`.
pub fn eq_rounds_table(alpha: &[K], w: usize, len: usize) -> Vec<K> {
    let nv = len.trailing_zeros() as usize;
    assert!(len.is_power_of_two() && w.is_power_of_two() && w <= len && alpha.len() == nv, "eq rounds: shape");
    if nv == 0 {
        return Vec::new();
    }
    let rr = (len / w).trailing_zeros() as usize;
    let point: Vec<K> = if rr > 0 { alpha[rr..].iter().chain(&alpha[1..rr]).copied().collect() } else { alpha[1..].to_vec() };
    eq_table(&point)
}

/// Every round of `Σ_x pref·eq(alpha, x)·T0[x]·T1[x]` (GKR's layer sum-check, materialized part),
/// with Gruen's factoring. The tables are stored as rows of
/// `w` entries (`w = len` for a single row); the row variables are bound first, pairing row `2b`
/// with `2b + 1` (as [`prove_row_rounds_from`]), then the column variables (as
/// [`prove_rounds_from`]); `alpha` lists the eq point in that binding order and `e` is
/// [`eq_rounds_table`]`(alpha, w, len)`.
///
/// Round `j` binds variable `X_j`. With `e` the eq table of the variables after it,
/// `q0 = Σ e·T0[x0]·T1[x0]`, `q1 = Σ e·T0[x1]·T1[x1]` and `q2 = Σ e·(T0[x0]+T0[x1])·(T1[x0]+T1[x1])`
/// over the pairs give `q(Z) = q0 + (q0+q1+q2)·Z + q2·Z²`, and the round polynomial is
/// `pref·(1 + α_j + Z)·q(Z)`: the polynomial the generic round computes from the tables `T0, T1`
/// and `pref·eq(alpha, ·)`, so the coefficients sent are the same. Then `pref *= eq(α_j, r) =
/// 1 + α_j + r`, `T0`, `T1` are bound at `r`, and `e` drops its next variable by
/// `e′[m] = e[x0] + e[x1]` (the two eq factors of one variable sum to 1). Five products per pair,
/// against 24 for the generic round on three tables. The finals are `T0[0]`, `T1[0]`.
///
/// **Row rounds in place.** Binding rows `2b` and `2b + 1` writes the result over row `2b`, and
/// halving `e` likewise, so after `s` row rounds the live rows are `2^s` rows apart and the region
/// of each pair (`w·2^{s+1}` entries) is its own: no allocation and no separate pass to write a
/// new table (binding into new tables took about 3× the round sums).
#[allow(clippy::too_many_arguments)]
pub fn prove_eq_rounds(
    t0: &mut Vec<K>,
    t1: &mut Vec<K>,
    mut e: Vec<K>,
    w: usize,
    alpha: &[K],
    mut pref: K,
    tr: &mut Transcript,
    label: &str,
    first: usize,
) -> (Rounds, Vec<K>) {
    let len = t0.len();
    let nv = len.trailing_zeros() as usize;
    assert!(len.is_power_of_two() && t1.len() == len && w.is_power_of_two() && w <= len && alpha.len() == nv, "eq rounds: shape");
    assert_eq!(e.len(), len / 2, "eq rounds: e");
    let rr = (len / w).trailing_zeros() as usize;
    let mut out = Rounds::default();
    let mut challenges = Vec::with_capacity(nv);
    // The message of round jj from its sums; returns the challenge.
    let mut send = |q: [K; 3], pref: &mut K, jj: usize, tr: &mut Transcript| -> K {
        let (q0, q1, q2) = (q[0], q[0] + q[1] + q[2], q[2]);
        let c = *pref * (K::ONE + alpha[jj]);
        let coeffs = vec![c * q0, c * q1 + *pref * q0, c * q2 + *pref * q1, *pref * q2];
        let j = first + jj;
        tr.absorb(&format!("{label}/{j}"), &coeff_bytes(&coeffs));
        let r = K(tr.challenge_k(&format!("{label}/{j}/r")));
        *pref *= K::ONE + alpha[jj] + r;
        out.polys.push(coeffs);
        challenges.push(r);
        r
    };
    // Row rounds: in round s the live rows of T (R/2^s of them) and of e (R/2^{s+1}) are 2^s
    // rows apart. Round 0's sums are a pass of their own; after each challenge but the last row
    // round's, one fused pass binds T, halves e and sums the next round (`fused_rows`).
    if rr > 0 {
        let sp = crate::timing::span("gkr/rounds/1_sums");
        let mut q = gruen_rows(t0, t1, &e, w, 0, (len / w) >> 1);
        drop(sp);
        for s in 0..rr {
            let r = send(q, &mut pref, s, tr);
            if s + 1 < rr {
                let _sp = crate::timing::span("gkr/rounds/4_fused");
                q = fused_rows(t0, t1, &mut e, w, s, r);
            } else {
                let _sp = crate::timing::span("gkr/rounds/2_bind");
                bind_rows(t0, r, w, s, 1);
                bind_rows(t1, r, w, s, 1);
            }
        }
        // One live row left, row 0; e is now eq over the column variables.
        t0.truncate(w);
        t1.truncate(w);
        e.truncate(w);
        if nv > rr {
            halve(&mut e, &mut Vec::new());
        }
    }
    // Column rounds (pairs 2m, 2m + 1), on at most `w` entries.
    let (mut s0, mut s1, mut se) = (Vec::new(), Vec::new(), Vec::new());
    for jj in rr..nv {
        let sp = crate::timing::span("gkr/rounds/1_sums");
        let q = gruen_cols(t0, t1, &e);
        drop(sp);
        let r = send(q, &mut pref, jj, tr);
        let sp = crate::timing::span("gkr/rounds/2_bind");
        bind(t0, r, 1, &mut s0);
        bind(t1, r, 1, &mut s1);
        drop(sp);
        let _sp = crate::timing::span("gkr/rounds/3_halve");
        if jj + 1 < nv {
            halve(&mut e, &mut se);
        }
    }
    (out, challenges)
}

/// `[q0, q1, q2]` of [`prove_eq_rounds`] in row round `s`: pair `m = c + w·b` is live rows `2b`,
/// `2b + 1` (physical rows `2b·2^s`, `(2b+1)·2^s`) with `e`'s live row `b` (physical `b·2^s`).
/// For `w ≥ 4`, four columns at a time in [`K4`]: `y_z = e·a_z` (two reduced products) and three
/// unreduced ones.
fn gruen_rows(t0: &[K], t1: &[K], e: &[K], w: usize, s: usize, pairs: usize) -> [K; 3] {
    let lw = w.trailing_zeros() as usize;
    let n = pairs * w;
    let at = move |m: usize| {
        let (b, c) = (m >> lw, m & (w - 1));
        let x0 = (b << (s + 1 + lw)) + c;
        (x0, x0 + (w << s), (b << (s + lw)) + c)
    };
    if w >= 4 {
        let ld = |t: &[K], x: usize| K4::load(t[x..x + 4].try_into().unwrap());
        let one = |mut acc: [Wide4; 3], m4: usize| {
            let (x0, x1, xe) = at(4 * m4);
            let em = ld(e, xe);
            let (y0, y1) = (em * ld(t0, x0), em * ld(t0, x1));
            let (b0, b1) = (ld(t1, x0), ld(t1, x1));
            acc[0] = acc[0].add_mul(y0, b0);
            acc[1] = acc[1].add_mul(y1, b1);
            acc[2] = acc[2].add_mul(y0 + y1, b0 + b1);
            acc
        };
        let fin = |a: [Wide4; 3]| [a[0].reduce_sum(), a[1].reduce_sum(), a[2].reduce_sum()];
        return if n >= MIN_PAR {
            (0..n / 4).into_par_iter().with_min_len(MIN_PAR / 4).fold(|| [Wide4::ZERO; 3], one).map(fin).reduce(|| [K::ZERO; 3], add3)
        } else {
            fin((0..n / 4).fold([Wide4::ZERO; 3], one))
        };
    }
    // w < 4 (r₂ < 2): small tables only.
    let one = |acc: [Wide256; 3], m: usize| {
        let (x0, x1, xe) = at(m);
        gruen_pair(acc, e[xe], t0[x0], t0[x1], t1[x0], t1[x1])
    };
    let a = (0..n).fold([Wide256::ZERO; 3], one);
    [a[0].reduce(), a[1].reduce(), a[2].reduce()]
}

/// `[q0, q1, q2]` of a column round: pairs `2m`, `2m + 1`.
fn gruen_cols(t0: &[K], t1: &[K], e: &[K]) -> [K; 3] {
    let half = t0.len() / 2;
    let one = |acc: [Wide256; 3], m: usize| gruen_pair(acc, e[m], t0[2 * m], t0[2 * m + 1], t1[2 * m], t1[2 * m + 1]);
    let a = if half >= MIN_PAR {
        (0..half).into_par_iter().with_min_len(MIN_PAR).fold(|| [Wide256::ZERO; 3], one).reduce(|| [Wide256::ZERO; 3], add_wide3)
    } else {
        (0..half).fold([Wide256::ZERO; 3], one)
    };
    [a[0].reduce(), a[1].reduce(), a[2].reduce()]
}

#[inline(always)]
fn gruen_pair(mut acc: [Wide256; 3], em: K, a0: K, a1: K, b0: K, b1: K) -> [Wide256; 3] {
    let (y0, y1) = (em * a0, em * a1);
    acc[0] = acc[0].add_mul(y0, b0);
    acc[1] = acc[1].add_mul(y1, b1);
    acc[2] = acc[2].add_mul(y0 + y1, b0 + b1);
    acc
}

fn add3(a: [K; 3], b: [K; 3]) -> [K; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Row round `s` in place: live row `2b` (physical `2b·2^s`) becomes
/// `row_{2b} + r·(row_{2b} + row_{2b+1})`, the new live row `b` (physical `b·2^{s+1}`). The region
/// of each pair, `w·2^{s+1}` entries, holds its two live rows and no other.
fn bind_rows(t: &mut [K], r: K, w: usize, s: usize, pairs: usize) {
    let chunk = w << (s + 1);
    let one = |ch: &mut [K]| {
        let (lo, hi) = ch.split_at_mut(w << s);
        bind_row(&mut lo[..w], &hi[..w], r);
    };
    let region = &mut t[..pairs * chunk];
    if pairs * w >= MIN_PAR {
        region.par_chunks_mut(chunk).for_each(one);
    } else {
        region.chunks_mut(chunk).for_each(one);
    }
}

/// `a += r·(a + b)`, four at a time in [`K4`].
#[inline]
fn bind_row(a: &mut [K], b: &[K], r: K) {
    let n4 = a.len() - a.len() % 4;
    let r4 = K4::load(&[r; 4]);
    for (x, y) in a[..n4].chunks_exact_mut(4).zip(b[..n4].chunks_exact(4)) {
        let xv = K4::load((&*x).try_into().unwrap());
        let yv = K4::load(y.try_into().unwrap());
        x.copy_from_slice(&(xv + r4 * (xv + yv)).to_array());
    }
    for (x, y) in a[n4..].iter_mut().zip(&b[n4..]) {
        *x += r * (*x + *y);
    }
}

/// After row round `s` (challenge `r`, and round `s + 1` a row round too), in one pass: bind `T0`
/// and `T1` at `r` ([`bind_rows`]), drop `e`'s next row variable, and return round `s + 1`'s
/// `[q0, q1, q2]` ([`gruen_rows`]) from the values just computed. Round `s + 1`'s pair `b′` comes
/// from live rows `4b′ … 4b′+3` of round `s` (physical `(4b′ + i)·2^s`): rows `4b′, 4b′+1` bind
/// into the new row `2b′` (over row `4b′`) and `4b′+2, 4b′+3` into `2b′+1` (over `4b′+2`); `e`'s
/// rows `2b′, 2b′+1` sum into its new row `b′` (over `2b′`). Each `b′` owns `w·2^{s+2}` entries
/// of each table and `w·2^{s+1}` of `e`. Products as in the separate passes; one read of each
/// table per round instead of two, and no pass of its own for `e`.
fn fused_rows(t0: &mut [K], t1: &mut [K], e: &mut [K], w: usize, s: usize, r: K) -> [K; 3] {
    let st = w << s; // physical distance between consecutive live rows
    let n4 = w - w % 4;
    let r4 = K4::load(&[r; 4]);
    let ld = |t: &[K], x: usize| K4::load(t[x..x + 4].try_into().unwrap());
    let put = |t: &mut [K], x: usize, v: K4| t[x..x + 4].copy_from_slice(&v.to_array());
    let one = |(mut a4, mut a1): ([Wide4; 3], [Wide256; 3]), ((x, y), ee): ((&mut [K], &mut [K]), &mut [K])| {
        for c in (0..n4).step_by(4) {
            let bind2 = |t: &mut [K]| {
                let (v0, v1, v2, v3) = (ld(t, c), ld(t, st + c), ld(t, 2 * st + c), ld(t, 3 * st + c));
                let (n0, n1) = (v0 + r4 * (v0 + v1), v2 + r4 * (v2 + v3));
                put(t, c, n0);
                put(t, 2 * st + c, n1);
                (n0, n1)
            };
            let (p0, p1) = bind2(&mut *x);
            let (q0, q1) = bind2(&mut *y);
            let em = ld(ee, c) + ld(ee, st + c);
            put(ee, c, em);
            let (y0, y1) = (em * p0, em * p1);
            a4[0] = a4[0].add_mul(y0, q0);
            a4[1] = a4[1].add_mul(y1, q1);
            a4[2] = a4[2].add_mul(y0 + y1, q0 + q1);
        }
        for c in n4..w {
            let bind2 = |t: &mut [K]| {
                let (n0, n1) = (t[c] + r * (t[c] + t[st + c]), t[2 * st + c] + r * (t[2 * st + c] + t[3 * st + c]));
                t[c] = n0;
                t[2 * st + c] = n1;
                (n0, n1)
            };
            let (p0, p1) = bind2(&mut *x);
            let (q0, q1) = bind2(&mut *y);
            let em = ee[c] + ee[st + c];
            ee[c] = em;
            a1 = gruen_pair(a1, em, p0, p1, q0, q1);
        }
        (a4, a1)
    };
    let fin = |(a4, a1): ([Wide4; 3], [Wide256; 3])| -> [K; 3] { std::array::from_fn(|i| a4[i].reduce_sum() + a1[i].reduce()) };
    let zero = || ([Wide4::ZERO; 3], [Wide256::ZERO; 3]);
    let (ct, ce) = (4 * st, 2 * st);
    if t0.len() >= 2 * MIN_PAR {
        t0.par_chunks_mut(ct).zip(t1.par_chunks_mut(ct)).zip(e.par_chunks_mut(ce)).fold(zero, one).map(fin).reduce(|| [K::ZERO; 3], add3)
    } else {
        fin(t0.chunks_mut(ct).zip(t1.chunks_mut(ct)).zip(e.chunks_mut(ce)).fold(zero(), one))
    }
}

/// `e′[m] = e[2m] + e[2m+1]`: `e` without its lowest variable. Written into `spare` and swapped,
/// as [`bind`].
fn halve(e: &mut Vec<K>, spare: &mut Vec<K>) {
    let half = e.len() / 2;
    if spare.capacity() < half {
        *spare = vec_huge(half);
    }
    let src: &[K] = e;
    if half >= MIN_PAR {
        (0..half).into_par_iter().map(|m| src[2 * m] + src[2 * m + 1]).collect_into_vec(spare);
    } else {
        spare.clear();
        spare.extend((0..half).map(|m| src[2 * m] + src[2 * m + 1]));
    }
    std::mem::swap(e, spare);
}

/// Check `rounds` rounds of degree `≤ d` against `claim`, with `grind` bits per round. Returns
/// the challenges and the reduced claim, which the caller must check.
pub fn verify_rounds(
    rounds: usize,
    d: usize,
    mut claim: K,
    sent: &Rounds,
    grind: u32,
    tr: &mut Transcript,
    label: &str,
) -> Result<(Vec<K>, K), String> {
    if sent.polys.len() != rounds {
        return Err(format!("{label}: {} rounds, expected {rounds}", sent.polys.len()));
    }
    if sent.nonces.len() != if grind > 0 { rounds } else { 0 } {
        return Err(format!("{label}: {} nonces for {rounds} rounds at {grind} grinding bits", sent.nonces.len()));
    }
    let mut challenges = Vec::with_capacity(rounds);
    for (j, coeffs) in sent.polys.iter().enumerate() {
        if coeffs.len() != d + 1 {
            return Err(format!("{label}, round {j}: {} coefficients, expected {}", coeffs.len(), d + 1));
        }
        let h1 = coeffs.iter().fold(K::ZERO, |a, c| a + *c);
        if coeffs[0] + h1 != claim {
            return Err(format!("{label}, round {j}: h(0) + h(1) ≠ claim"));
        }
        tr.absorb(&format!("{label}/{j}"), &coeff_bytes(coeffs));
        if grind > 0 {
            tr.verify_grind(&format!("{label}/{j}"), grind, sent.nonces[j])?;
        }
        let r = K(tr.challenge_k(&format!("{label}/{j}/r")));
        claim = horner(coeffs, r);
        challenges.push(r);
    }
    Ok((challenges, claim))
}

/// Run the prover over all variables; each round polynomial is absorbed before its challenge.
pub fn prove(mut tables: Vec<Vec<K>>, tr: &mut Transcript, label: &str) -> ProverOutput {
    let n = tables[0].len().trailing_zeros() as usize;
    let (rounds, challenges) = prove_rounds(&mut tables, n, 0, tr, label);
    let finals = tables.iter().map(|t| t[0]).collect();
    ProverOutput { polys: rounds.polys, challenges, finals }
}

/// Check `n` rounds of degree `≤ d` against `claim`. Returns the challenges and the reduced
/// claim, which the caller must check against the factors' values at the challenges.
pub fn verify(
    n: usize,
    d: usize,
    claim: K,
    polys: &[Vec<K>],
    tr: &mut Transcript,
    label: &str,
) -> Result<(Vec<K>, K), String> {
    let sent = Rounds { polys: polys.to_vec(), nonces: vec![] };
    verify_rounds(n, d, claim, &sent, 0, tr, label)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn k(&mut self) -> K {
            K(((self.u64() as u128) << 64) | self.u64() as u128)
        }
    }

    /// `f̃(r) = Σ_x f[x]·eq(r, x)`, with `eq = Π (x_i ? r_i : 1 + r_i)`, little-endian.
    fn mle(f: &[K], r: &[K]) -> K {
        f.iter()
            .enumerate()
            .map(|(x, v)| {
                let e = r.iter().enumerate().fold(K::ONE, |a, (i, ri)| a * if (x >> i) & 1 == 1 { *ri } else { K::ONE + *ri });
                *v * e
            })
            .fold(K::ZERO, |a, b| a + b)
    }

    fn instance(rng: &mut Rng, d: usize, n: usize) -> (Vec<Vec<K>>, K) {
        let tables: Vec<Vec<K>> = (0..d).map(|_| (0..1 << n).map(|_| rng.k()).collect()).collect();
        let claim = (0..1 << n).fold(K::ZERO, |a, x| a + tables.iter().fold(K::ONE, |p, t| p * t[x]));
        (tables, claim)
    }

    #[test]
    fn interpolation_round_trips() {
        let mut rng = Rng(1);
        for d in 1..=4 {
            let c: Vec<K> = (0..=d).map(|_| rng.k()).collect();
            let ev: Vec<K> = (0..=d).map(|z| horner(&c, point(z))).collect();
            assert_eq!(interpolate(&ev), c);
        }
    }

    #[test]
    fn every_sumcheck_is_complete() {
        let mut rng = Rng(2);
        for d in 1..=4 {
            for n in 1..=8 {
                let (tables, claim) = instance(&mut rng, d, n);
                let mut tp = Transcript::new(b"t", &[0; 32]);
                let mut tv = tp.clone();
                let out = prove(tables.clone(), &mut tp, "sc");
                let (r, reduced) = verify(n, d, claim, &out.polys, &mut tv, "sc").unwrap();
                assert_eq!(r, out.challenges);
                for (t, f) in tables.iter().zip(&out.finals) {
                    assert_eq!(mle(t, &r), *f);
                }
                assert_eq!(reduced, out.finals.iter().fold(K::ONE, |a, b| a * *b));
                assert_eq!(tp, tv, "prover and verifier transcripts agree");
            }
        }
    }

    /// The rounds the reference way: `interpolate(round_evals(…))` for every degree.
    fn rounds_generic(tables: &mut [Vec<K>], w: usize, rounds: usize, grind: u32, tr: &mut Transcript, first: usize) -> (Rounds, Vec<K>) {
        let mut out = Rounds::default();
        let mut ch = Vec::new();
        for j in first..first + rounds {
            let coeffs = interpolate(&round_evals(tables, w));
            tr.absorb(&format!("sc/{j}"), &coeff_bytes(&coeffs));
            if grind > 0 {
                out.nonces.push(tr.grind(&format!("sc/{j}"), grind));
            }
            let r = K(tr.challenge_k(&format!("sc/{j}/r")));
            for t in tables.iter_mut() {
                bind(t, r, w, &mut Vec::new());
            }
            out.polys.push(coeffs);
            ch.push(r);
        }
        (out, ch)
    }

    #[test]
    fn degree_2_rounds_match_the_generic_ones() {
        // The degree-2 path, n = 1 … 14 (the parallel path from n = 13), with grinding on small n, and in
        // row order (stride w) on row-major tables.
        let mut rng = Rng(5);
        for n in 1..=14 {
            let tables: Vec<Vec<K>> = (0..2).map(|_| (0..1usize << n).map(|_| rng.k()).collect()).collect();
            let grind = if n <= 4 { 3 } else { 0 };
            let (mut a, mut b) = (tables.clone(), tables.clone());
            let (mut t1, mut t2) = (Transcript::new(b"d2", &[n as u8; 32]), Transcript::new(b"d2", &[n as u8; 32]));
            let want = rounds_generic(&mut a, 1, n, grind, &mut t1, 2);
            let got = rounds_at_stride(&mut b, 1, n, grind, &mut t2, "sc", 2);
            assert_eq!(got, want, "n {n}");
            assert_eq!(t1, t2);
            assert_eq!(a, b);
            for wb in [1usize, 2, 7].into_iter().filter(|wb| *wb < n) {
                let (mut a, mut b) = (tables.clone(), tables.clone());
                let (mut t1, mut t2) = (Transcript::new(b"d2r", &[n as u8; 32]), Transcript::new(b"d2r", &[n as u8; 32]));
                let want = rounds_generic(&mut a, 1 << wb, n - wb, 0, &mut t1, 0);
                let got = rounds_at_stride(&mut b, 1 << wb, n - wb, 0, &mut t2, "sc", 0);
                assert_eq!(got, want, "n {n}, rows of 2^{wb}");
                assert_eq!(t1, t2);
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn borrowed_tables_give_the_same_rounds() {
        // `prove_rounds_borrowed` against `prove_rounds` on copies, degree 2 and 3, with and
        // without grinding, from one round to all of them (the parallel path at n = 14).
        let mut rng = Rng(6);
        for d in [2usize, 3] {
            for n in [1usize, 2, 5, 14] {
                let tables: Vec<Vec<K>> = (0..d).map(|_| (0..1usize << n).map(|_| rng.k()).collect()).collect();
                let refs: Vec<&[K]> = tables.iter().map(Vec::as_slice).collect();
                for rounds in [1, n.div_ceil(2), n] {
                    for grind in [0u32, 2] {
                        let mut copies = tables.clone();
                        let (mut t1, mut t2) = (Transcript::new(b"b", &[d as u8; 32]), Transcript::new(b"b", &[d as u8; 32]));
                        let (want, wch) = prove_rounds(&mut copies, rounds, grind, &mut t1, "lig/0/sc");
                        let (got, gch, bound) = prove_rounds_borrowed(&refs, rounds, grind, &mut t2, "lig/0/sc");
                        assert_eq!((got, gch), (want, wch), "d {d}, n {n}, rounds {rounds}, grind {grind}");
                        assert_eq!(bound, copies);
                        assert_eq!(t1, t2);
                    }
                }
            }
        }
    }

    #[test]
    fn row_rounds_on_row_major_tables_give_the_same_transcript() {
        // Variables: rb row bits, then wb column bits. In variable order a table's index is
        // row + 2^rb·col; row-major it is col + 2^wb·row.
        let mut rng = Rng(4);
        for (rb, wb) in [(1usize, 0usize), (3, 2), (2, 5), (4, 13)] {
            let (rows, w) = (1usize << rb, 1usize << wb);
            let std: Vec<Vec<K>> = (0..3).map(|_| (0..rows * w).map(|_| rng.k()).collect()).collect();
            let mut rm: Vec<Vec<K>> =
                std.iter().map(|t| (0..rows * w).map(|x| t[(x >> wb) + rows * (x & (w - 1))]).collect()).collect();
            let mut st = std.clone();
            let (mut t1, mut t2) = (Transcript::new(b"rows", &[0; 32]), Transcript::new(b"rows", &[0; 32]));
            let (want, wch) = prove_rounds_from(&mut st, rb + wb, 0, &mut t1, "sc", 3);
            let (mut got, mut gch) = prove_row_rounds_from(&mut rm, w, rb, &mut t2, "sc", 3);
            let (rest, rch) = prove_rounds_from(&mut rm, wb, 0, &mut t2, "sc", 3 + rb);
            got.polys.extend(rest.polys);
            gch.extend(rch);
            assert_eq!(got, want, "(rb, wb) = ({rb}, {wb})");
            assert_eq!(gch, wch);
            assert_eq!(t1, t2);
            assert_eq!(rm.iter().map(|t| t[0]).collect::<Vec<_>>(), st.iter().map(|t| t[0]).collect::<Vec<_>>());
        }
    }

    #[test]
    fn tampering_with_any_round_polynomial_is_rejected() {
        let mut rng = Rng(3);
        for d in 2..=4 {
            let n = 6;
            let (tables, claim) = instance(&mut rng, d, n);
            let out = prove(tables.clone(), &mut Transcript::new(b"t", &[0; 32]), "sc");
            for j in 0..n {
                for c in 0..=d {
                    let mut polys = out.polys.clone();
                    polys[j][c] += K(1 + (rng.u64() as u128));
                    let mut tv = Transcript::new(b"t", &[0; 32]);
                    let accepted = match verify(n, d, claim, &polys, &mut tv, "sc") {
                        Err(_) => false,
                        Ok((r, reduced)) => {
                            reduced == tables.iter().fold(K::ONE, |a, t| a * mle(t, &r))
                        }
                    };
                    assert!(!accepted, "d {d}: tampered round {j} coefficient {c} accepted");
                }
            }
            // A wrong claim is rejected too, and so are missing or extra rounds and coefficients.
            let mut tv = Transcript::new(b"t", &[0; 32]);
            assert!(verify(n, d, claim + K::ONE, &out.polys, &mut tv, "sc").is_err());
            assert!(verify(n, d, claim, &out.polys[..n - 1], &mut Transcript::new(b"t", &[0; 32]), "sc").is_err());
            let mut long = out.polys.clone();
            long[0].push(K::ZERO);
            assert!(verify(n, d, claim, &long, &mut Transcript::new(b"t", &[0; 32]), "sc").is_err());
        }
    }
}
