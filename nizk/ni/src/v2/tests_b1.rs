//! Tests of packed placements and supported rounding blocks (docs/PROTOCOL.md §3.4.2, §3.5.4,
//! §3.6.2), the packed-placement tests 1 to 6.
//!
//! 1. The rule `dyadic-tril` against brute force, for `R, C ≤ 22`, every `d` whose support is
//!    neither empty nor whole, both `inner`, both `τ`, and for square `T` from 1 to 2048. With
//!    `B1_PIECES_OUT=FILE` the test writes one line per case (the parameters, the number of pieces
//!    and a SHA-256 of the list), to compare with the lines of the
//!    normative code of docs/PROTOCOL.md §3.4.2: the lists must be identical, in order.
//! 2. The closed forms against brute force: a packed factor's claim vector (and the prover's
//!    reductions and tables over it), and a supported rounding block's parts of `Ã, B̃, C̃` against
//!    the sum over its explicit entries, with and without a bias, rows and `Ŷ` packed or whole.
//! 3. (No new feature, no new byte: the pinned digests and proofs of the earlier phases' tests and
//!    of the gate.)
//! 4. Cheats gain nothing: garbage at the masked positions of a whole placement changes nothing;
//!    a masked score moved into a kept one and a `P` that attends to a later token are rejected.
//!    (The control, a verifier that evaluates fewer rows, is not part of this repository.)
//! 5. Old and new form of the same pass on a hand-built instance.
//! 6. Format: what docs/PROTOCOL.md §3.11 refuses is refused by `assert_parameters()`.

use std::collections::HashMap;

use bitz::typed::{self, Oracle, SPLIT_06};
use ff::{FieldElem as Fe, FieldMont};
use rug::{Integer, Rational};
use transcript::Transcript;

use super::fast;
use super::instance::*;
use super::oracle::{ThetaOracle, ThetaPin};
use super::place::*;
use super::prod::*;
use super::prover::{Cheat, CoreOutput, Knobs, prove_core};
use super::sumcheck::eq_prefix;
use super::tamper;
use super::verifier::verify;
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
    FieldMont::new(Transcript::new(b"q", &[11; 32]).challenge_prime_p("q"))
}

fn ceil_log2(x: u64) -> u32 {
    typed::ceil_log2(x as u128) as u32
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn align_up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

// ------------------------------------------------------------------------------ packed-placement test 1

/// One line per case: `R C d inner τ B n H`, `H` the SHA-256 of the u64-framed list (per piece the
/// seven `u64` `i0 i1 j0 j1 inner a base`, little-endian), as the checker of the normative code writes it.
fn case_line(rule: &DyadicTril, pieces: &[Piece]) -> String {
    let mut body = Vec::with_capacity(pieces.len() * 56);
    for p in pieces {
        for x in [p.i0, p.i1, p.j0, p.j1, p.inner.code(), p.a as u64, p.base] {
            body.extend_from_slice(&x.to_le_bytes());
        }
    }
    format!("{} {} {} {} {} {} {} {}", rule.r, rule.c, rule.d, rule.inner.name(), rule.tau, rule.base, pieces.len(), hex(&transcript::hash_frames(&[&body])))
}

/// Entry by entry: the pieces are inside the matrix, disjoint, of inner extent exactly `2^a`, cover
/// exactly `tril(d)` (`triu(−d)` of the transpose for `τ = 1`), and their positions are exactly
/// `[B, B + |S|)`. Returns the position of every kept entry.
fn brute(rule: &DyadicTril, pieces: &[Piece]) -> HashMap<(u64, u64), u64> {
    let (rows, cols) = if rule.tau == 0 { (rule.r, rule.c) } else { (rule.c, rule.r) };
    let mut seen = HashMap::new();
    for p in pieces {
        assert!(p.i0 < p.i1 && p.i1 <= rows && p.j0 < p.j1 && p.j1 <= cols, "{rule:?}: {p:?} outside the matrix");
        assert_eq!(p.inner, if rule.tau == 0 { rule.inner } else { rule.inner.swapped() });
        assert_eq!(p.inner_outer().0, 1u64 << p.a, "{rule:?}: the inner extent of {p:?} is not 2^a");
        for i in p.i0..p.i1 {
            for j in p.j0..p.j1 {
                assert!(seen.insert((i, j), p.pos(i, j)).is_none(), "{rule:?}: pieces overlap at ({i}, {j})");
            }
        }
    }
    // τ = 0: j ≤ i + d. τ = 1: the entry (r, c) of the transpose is (c, r) of the matrix: r ≤ c + d.
    let kept = |i: u64, j: u64| if rule.tau == 0 { j as i64 <= i as i64 + rule.d } else { i as i64 <= j as i64 + rule.d };
    let mut n = 0u128;
    for i in 0..rows {
        for j in 0..cols {
            assert_eq!(seen.contains_key(&(i, j)), kept(i, j), "{rule:?}: entry ({i}, {j})");
            n += kept(i, j) as u128;
        }
    }
    assert_eq!(Some(n), rule.count(), "{rule:?}: |S| in closed form");
    let mut ps: Vec<u64> = seen.values().copied().collect();
    ps.sort_unstable();
    assert!(ps.iter().enumerate().all(|(t, x)| *x == rule.base + t as u64), "{rule:?}: the positions are not exactly [B, B + |S|)");
    seen
}

/// Packed-placement test 1. The enumeration and the order of the lines are those of the normative code's checker.
#[test]
fn the_rule_dyadic_tril_against_brute_force() {
    let mut lines: Vec<String> = Vec::new();
    let (mut small, mut square, mut npieces) = (0u64, 0u64, 0u64);
    for r in 1..=22u64 {
        for c in 1..=22u64 {
            for d in (-(r as i64) + 1)..=(c as i64 - 2) {
                for inner in [Inner::Row, Inner::Col] {
                    let amax = DyadicTril { r, c, d, inner, tau: 0, base: 0 }.amax().unwrap();
                    for base in [0u64, 5 << amax] {
                        let mut pos: Vec<HashMap<(u64, u64), u64>> = Vec::new();
                        for tau in [0u64, 1] {
                            let rule = DyadicTril { r, c, d, inner, tau, base };
                            let pieces = rule.pieces().unwrap();
                            pos.push(brute(&rule, &pieces));
                            lines.push(case_line(&rule, &pieces));
                            small += 1;
                            npieces += pieces.len() as u64;
                            // The placement's own transposition is the rule with τ exchanged.
                            let pl = Placement::packed(rule).unwrap();
                            assert_eq!(pl.transposed().pieces, DyadicTril { tau: 1 - tau, ..rule }.pieces().unwrap());
                        }
                        // τ = 1 places the transpose at the same positions.
                        assert!(pos[0].iter().all(|((i, j), x)| pos[1][&(*j, *i)] == *x), "τ = 1 is not the transpose at the same positions");
                    }
                    // A base that is not a multiple of 2^a_max is refused.
                    if amax > 0 {
                        assert!(DyadicTril { r, c, d, inner, tau: 0, base: 1 }.pieces().is_err());
                    }
                }
            }
        }
    }
    let mut pow2_all_squares = 0;
    for t in 1..=2048u64 {
        for inner in [Inner::Row, Inner::Col] {
            let amax = DyadicTril { r: t, c: t, d: 0, inner, tau: 0, base: 0 }.amax().unwrap();
            for (bi, base) in [0u64, 3 << amax].into_iter().enumerate() {
                let rule = DyadicTril { r: t, c: t, d: 0, inner, tau: 0, base };
                let pieces = rule.pieces().unwrap();
                let s = t * (t + 1) / 2;
                // The positions as runs (each piece is one run: its inner extent is 2^a).
                let mut runs: Vec<(u64, u64)> = Vec::with_capacity(pieces.len());
                let mut squares = true;
                for p in &pieces {
                    assert_eq!((p.inner, p.inner_outer().0), (inner, 1u64 << p.a));
                    runs.push((p.base << p.a, (p.i1 - p.i0) * (p.j1 - p.j0)));
                    squares &= p.i1 - p.i0 == p.j1 - p.j0;
                }
                runs.sort_unstable();
                let mut at = base;
                for (st, n) in &runs {
                    assert_eq!(*st, at, "T = {t}: the positions are not exactly [B, B + |S|)");
                    at += n;
                }
                assert_eq!(at, base + s);
                // The cover, as a grid (once per T and inner: it does not depend on the base).
                if bi == 0 {
                    let mut grid = vec![0u8; (t * t) as usize];
                    for p in &pieces {
                        for i in p.i0..p.i1 {
                            for g in &mut grid[(i * t + p.j0) as usize..(i * t + p.j1) as usize] {
                                *g += 1;
                            }
                        }
                    }
                    assert!((0..t).all(|i| (0..t).all(|j| grid[(i * t + j) as usize] == (j <= i) as u8)), "T = {t}: the pieces do not cover exactly tril(0)");
                }
                assert!(pieces.len() as u64 <= 2 * t - 1, "T = {t}: more than 2T − 1 pieces");
                if t.is_power_of_two() {
                    assert!(pieces.len() as u64 == 2 * t - 1 && squares, "T = 2^t: 2T − 1 pieces, all squares");
                    pow2_all_squares += 1;
                    if t > 1 {
                        // a_max = t − 1, and one head's triangle is a multiple of T/2: back to back.
                        assert_eq!((1u64 << amax, s % (t / 2)), (t / 2, 0));
                    }
                }
                lines.push(case_line(&rule, &pieces));
                square += 1;
                npieces += pieces.len() as u64;
            }
        }
    }
    // T = 2^t: the two orientations give the same rectangles.
    for e in 0..=11 {
        let t = 1u64 << e;
        let rects = |inner| {
            let mut v: Vec<(u64, u64, u64, u64)> = DyadicTril { r: t, c: t, d: 0, inner, tau: 0, base: 0 }.pieces().unwrap().iter().map(|p| (p.i0, p.i1, p.j0, p.j1)).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(rects(Inner::Row), rects(Inner::Col), "T = {t}");
    }
    // 144 heads at T = 1024 back to back: 2,047 pieces and 524,800 positions per head.
    let (t, s) = (1024u64, 524_800u64);
    for h in [0u64, 1, 143] {
        let ps = DyadicTril { r: t, c: t, d: 0, inner: Inner::Row, tau: 0, base: h * s }.pieces().unwrap();
        assert_eq!((ps.len(), ps.iter().map(|p| p.base << p.a).min()), (2047, Some(h * s)));
    }
    if let Ok(path) = std::env::var("B1_PIECES_OUT") {
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
        eprintln!("R-§6 test 1: {} lines written to {path}", lines.len());
    }
    eprintln!("R-§6 test 1: {small} cases with R, C ≤ 22 (every d, both inner, both τ, two bases), {square} square cases T = 1..2048, {npieces} pieces; {pow2_all_squares} power-of-two cases with 2T − 1 squares");
}

/// docs/PROTOCOL.md §3.11 on the rule alone: what [`DyadicTril::check`] and [`DyadicTril::pieces`] refuse.
#[test]
fn the_rule_refuses_what_r3_refuses() {
    let ok = DyadicTril { r: 8, c: 8, d: 0, inner: Inner::Row, tau: 0, base: 16 };
    assert_eq!(ok.check(8, 8, 10, 1024).unwrap().len(), 15);
    assert_eq!((ok.count(), ok.amax()), (Some(36), Some(2)));
    let refused = |r: DyadicTril, rows: u64, cols: u64, bits: usize, end: u64, what: &str| {
        let e = r.check(rows, cols, bits, end).expect_err(what);
        assert!(e.contains(what), "{r:?}: {e} (expected: {what})");
    };
    // The support is empty (d ≤ −R) or the whole rectangle (d ≥ C − 1).
    refused(DyadicTril { d: -8, ..ok }, 8, 8, 10, 1024, "the support is empty");
    refused(DyadicTril { d: -9, ..ok }, 8, 8, 10, 1024, "the support is empty");
    refused(DyadicTril { d: 7, ..ok }, 8, 8, 10, 1024, "the whole rectangle");
    refused(DyadicTril { d: 100, ..ok }, 8, 8, 10, 1024, "the whole rectangle");
    // The base is not a multiple of 2^a_max (a_max = 2 at T = 8).
    refused(DyadicTril { base: 18, ..ok }, 8, 8, 10, 1024, "not a multiple of 2^a_max");
    // The image [B, B + |S|) reaches past its range, or the range past its cube.
    refused(ok, 8, 8, 10, 51, "reaches past the range end");
    assert!(ok.check(8, 8, 10, 52).is_ok());
    refused(ok, 8, 8, 5, 64, "reaches past the range end");
    // The rule's dimensions are not the matrix's.
    refused(ok, 8, 9, 10, 1024, "are not the matrix's");
    refused(ok, 9, 8, 10, 1024, "are not the matrix's");
    // τ = 1 and d ≠ 0 are not implemented beyond the rule itself; τ ≥ 2 is no rule.
    refused(DyadicTril { tau: 1, ..ok }, 8, 8, 10, 1024, "τ = 1 (the transposed use) is not implemented");
    refused(DyadicTril { tau: 2, ..ok }, 8, 8, 10, 1024, "neither 0 nor 1");
    refused(DyadicTril { d: -1, ..ok }, 8, 8, 10, 1024, "is not implemented");
    refused(DyadicTril { d: 3, ..ok }, 8, 8, 10, 1024, "is not implemented");
    // The rule itself places τ = 1 and every d; an empty support and a huge one are errors, and
    // nothing is allocated for the huge one.
    assert!(DyadicTril { tau: 1, d: -3, ..ok }.pieces().is_ok());
    assert!(DyadicTril { d: -8, ..ok }.pieces().unwrap_err().contains("is empty"));
    assert!(DyadicTril { r: 0, ..ok }.pieces().is_err());
    for (r, c, d) in [(1u64 << 40, 1u64 << 40, 0i64), (u64::MAX, u64::MAX, 0), (u64::MAX, u64::MAX, i64::MIN + 1), (1 << 33, 3, 1), (70_000, 70_000, 69_998)] {
        let e = DyadicTril { r, c, d, inner: Inner::Col, tau: 0, base: 0 }.pieces().unwrap_err();
        assert!(e.contains("more than 2^32 entries") || e.contains("is empty"), "{e}");
    }
    // A placement that carries pieces other than its rule's is refused.
    let mut pl = Placement::packed(ok).unwrap();
    assert_eq!(pl.check_packed(8, 8, 10, 1024).unwrap(), vec![(16, 36)]);
    assert!(pl.check(8, 8, 10, 1024).unwrap_err().contains("a packed placement"), "the whole-rectangle check refuses a packed placement");
    pl.pieces.swap(0, 1);
    assert!(pl.check_packed(8, 8, 10, 1024).unwrap_err().contains("not the ones its rule generates"));
    assert!(Placement::one(Piece::whole(8, 8, Inner::Row, 3, 0)).check_packed(8, 8, 10, 1024).is_err());
}

// ------------------------------------------------------------------------------ packed-placement test 2

/// packed-placement test 2, first half: a packed factor's `ṽ` (docs/PROTOCOL.md §4.6, §4.7.3: the sum over the rule's pieces) against
/// `Σ_{(i,j) ∈ S} x_i·y_j·eq(ϱ, pos(i, j))`, with both `inner`, both `τ` and every `d`; and the
/// prover's passes over the same placement (`aᵀX`, `W·b`, the claim vector's table, the integers).
#[test]
fn a_packed_factors_claim_and_reductions_are_the_naive_sums() {
    let m = mont();
    let mut rng = Rng(0x243f6a8885a308d3);
    let cases = 800;
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    for case in 0..cases {
        let (r, c) = (1 + rng.below(14), 2 + rng.below(13));
        let d = -(r as i64) + 1 + rng.below(r + c - 2) as i64;
        let inner = if rng.below(2) == 0 { Inner::Row } else { Inner::Col };
        let tau = rng.below(2);
        let amax = DyadicTril { r, c, d, inner, tau: 0, base: 0 }.amax().unwrap();
        let rule = DyadicTril { r, c, d, inner, tau, base: rng.below(6) << amax };
        let pl = Placement::packed(rule).unwrap();
        let (rows, cols) = if tau == 0 { (r, c) } else { (c, r) };
        let n = rule.count().unwrap() as u64;
        let bits = ceil_log2((rule.base + n).max(2)) as usize + rng.below(2) as usize;
        let (x, y, u) = (rng.fes(&m, rows as usize), rng.fes(&m, cols as usize), rng.fes(&m, bits));
        let vals = rng.fes(&m, 1 << bits);
        let kept = |i: u64, j: u64| if tau == 0 { j as i64 <= i as i64 + d } else { i as i64 <= j as i64 + d };
        let zero = m.zero();
        let (mut naive, mut table_want) = (zero, vec![zero; 1 << bits]);
        let (mut left_want, mut right_want) = (vec![zero; cols as usize], vec![zero; rows as usize]);
        let mut ints_want = vec![0i128; (rows * cols) as usize];
        for i in 0..rows {
            for j in 0..cols {
                assert_eq!(pl.piece_of(i, j).is_some(), kept(i, j), "case {case}");
                if !kept(i, j) {
                    continue;
                }
                let pos = pl.piece_of(i, j).unwrap().pos(i, j);
                let w = m.mul(x[i as usize], y[j as usize]);
                naive = m.add(naive, m.mul(w, eq_at(&m, &u, pos)));
                table_want[pos as usize] = w;
                left_want[j as usize] = m.add(left_want[j as usize], m.mul(x[i as usize], vals[pos as usize]));
                right_want[i as usize] = m.add(right_want[i as usize], m.mul(vals[pos as usize], y[j as usize]));
                ints_want[(i * cols + j) as usize] = pos as i128 + 1;
            }
        }
        assert_eq!(eval_claim(&m, &pl, None, cols, &x, &y, &u), naive, "case {case}: {rule:?}");
        let mut table = vec![zero; 1 << bits];
        add_claim(&m, &pl, None, cols, &x, &y, m.one(), &mut table);
        assert_eq!(table, table_want, "case {case}: the claim vector's table");
        assert_eq!(left_reduce(&m, &pl, None, cols, &vals, &x), left_want, "case {case}: aᵀX");
        assert_eq!(right_reduce(&m, &pl, None, rows, cols, &vals, &y), right_want, "case {case}: W·b");
        assert_eq!(fast::right_reduce(&m, &pl, None, rows, cols, &vals, &y), right_want, "case {case}: W·b (fast)");
        assert_eq!(dense_ints(&pl, None, rows, cols, |p| p as i128 + 1), ints_want, "case {case}: the factor's integers");
        // docs/PROTOCOL.md §3.11 accepts the placement exactly when τ = 0 and d = 0.
        assert_eq!(pl.check_packed(rows, cols, bits, 1 << bits).is_ok(), tau == 0 && d == 0, "case {case}");
        *seen.entry(if inner == Inner::Row { "inner = row" } else { "inner = col" }).or_default() += 1;
        *seen.entry(if tau == 0 { "τ = 0" } else { "τ = 1 (the transposed use)" }).or_default() += 1;
        *seen.entry(if d < 0 { "d < 0" } else if d == 0 { "d = 0" } else { "d > 0" }).or_default() += 1;
        if !r.is_power_of_two() || r != c {
            *seen.entry("not a power-of-two square").or_default() += 1;
        }
    }
    for k in ["inner = row", "inner = col", "τ = 0", "τ = 1 (the transposed use)", "d < 0", "d = 0", "d > 0", "not a power-of-two square"] {
        assert!(seen.get(k).copied().unwrap_or(0) >= 20, "case not covered enough: {k} ({seen:?})");
    }
    eprintln!("R-§6 test 2, packed factors: {cases} random cases, coverage {seen:?}");
}

/// A skeleton instance for the evaluation tests: a row cube of `2^12` rows, `Θ` (the dummy) at
/// columns `[4096, 8192)`, `W` at `[8192, 12288)`, the product columns from `12288`.
fn skeleton(prod: Vec<ProdBlock>, round: Vec<RoundBlock>) -> Instance {
    let empty = |rows: usize| {
        let z = || Csr::from_entries(rows, vec![]).unwrap();
        Structure { a: z(), b: z(), c: z() }
    };
    let par = RunParams { grids: Grids { f_x: 20, f_theta: 20, f_c: 10 }, b_w: 30, eps: Rational::from((Integer::from(1), Integer::from(1) << 8)), split: SPLIT_06 };
    let layout = Layout { k: 14, theta: Block { c_star: 1, k: 12, n_used: 4096 }, w: Block { c_star: 2, k: 12, n_used: 4096 }, c_one: 0 };
    let pubsegs = vec![PubSegment { kind: PubKind::One, name: "1".into(), col0: 0, len: 1 }];
    Instance::from_parts(par, layout, pubsegs, empty(4096), empty(0), ThetaPin::dummy(20, SPLIT_06).unwrap()).unwrap().with_products(prod, round)
}

/// A random placement by pieces of a `rows × cols` matrix from position `start`: one piece, or two
/// along the rows or the columns, each with its own `inner` and `a`. Returns it with its end.
fn random_whole(rng: &mut Rng, rows: u64, cols: u64, start: u64) -> (Placement, u64) {
    let split_rows = rng.below(2) == 0;
    let total = if split_rows { rows } else { cols };
    let cut = if total >= 2 && rng.below(2) == 0 { Some(1 + rng.below(total - 1)) } else { None };
    let mut bounds = vec![0];
    bounds.extend(cut);
    bounds.push(total);
    let mut cursor = start;
    let mut pieces = Vec::new();
    for w in bounds.windows(2) {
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

/// packed-placement test 2, second half: a supported rounding block's parts of `Ã, B̃, C̃` at `(α, β)` against
/// the multilinear extension of its explicit entries (row `(i, j)` of the support: `g_p` at the
/// product column and `1` at the bias in `A`, `1` at `c_one` in `B`, `1` at `Ŷ_ij` in `C`). With
/// and without a bias; the rows and `Ŷ` each packed or whole; every `d` (the evaluation is over
/// the cells, whatever `d` is; the loader accepts `d = 0` only for a packed placement). The
/// prover's column table of the second sum-check, by its reference and by the hot path, has the
/// same extension.
#[test]
fn a_supported_rounding_blocks_closed_form_is_the_sum_over_its_entries() {
    let m = mont();
    let mut rng = Rng(0x13198a2e03707344);
    let cases = 600;
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    let dc_inv = m.inv(pow2(&m, 10));
    for case in 0..cases {
        let (mm, nn, kk) = (1 + rng.below(9), 2 + rng.below(8), 1 + rng.below(4));
        let d = if rng.below(3) == 0 { 0 } else { -(mm as i64) + 1 + rng.below(mm + nn - 2) as i64 };
        let (rows_packed, out_packed, bias) = (rng.below(2) == 0, rng.below(2) == 0, rng.below(2) == 0);
        let inner = if rng.below(2) == 0 { Inner::Row } else { Inner::Col };
        let amax = DyadicTril { r: mm, c: nn, d, inner, tau: 0, base: 0 }.amax().unwrap();
        let packed = |rng: &mut Rng, start: u64| Placement::packed(DyadicTril { r: mm, c: nn, d, inner, tau: 0, base: align_up(start, 1 << amax) + (rng.below(3) << amax) }).unwrap();
        // Rows from a random start; Ŷ in W after some other values; the bias in Θ; the block.
        let rows = if rows_packed {
            packed(&mut rng, 7)
        } else {
            let (inn, a) = if rng.below(2) == 0 { (Inner::Row, ceil_log2(mm)) } else { (Inner::Col, ceil_log2(nn)) };
            Placement::one(Piece::whole(mm, nn, inn, a + rng.below(2) as u32, 1 + rng.below(5)))
        };
        let (out_start, bias_start) = (100 + rng.below(40), 50 + rng.below(100));
        let out = if out_packed { packed(&mut rng, 100) } else { random_whole(&mut rng, mm, nn, out_start).0 };
        let bias_pl = bias.then(|| random_whole(&mut rng, 1, nn, bias_start).0);
        let (binner, ba) = if rng.below(2) == 0 { (Inner::Row, ceil_log2(mm)) } else { (Inner::Col, ceil_log2(nn)) };
        let block = Piece::whole(mm, nn, binner, ba + rng.below(2) as u32, (12288u64 >> (ba + 1)) + 3 + rng.below(4));
        let g = (rng.below(1 << 12) as i128) - (1 << 11);
        let pb = ProdBlock {
            m: mm,
            k: kk,
            n: nn,
            left: Factor::Committed { oracle: Oracle::W, place: Placement::one(Piece::whole(mm, kk, Inner::Row, ceil_log2(mm), 600)), support: None, param: None },
            right: Factor::Committed { oracle: Oracle::W, place: Placement::one(Piece::whole(kk, nn, Inner::Col, ceil_log2(nn), 700)), support: None, param: None },
            block,
        };
        let rb = RoundBlock { p: 0, rows, g, bias: bias_pl, bias_param: None, out, support: Some(Support::Tril(d)) };
        let inst = skeleton(vec![pb], vec![rb]);
        let (rb, b, l) = (&inst.round[0], &inst.prod[0], &inst.layout);
        let (alpha, beta) = (rng.fes(&m, inst.s), rng.fes(&m, l.k));
        // The explicit entries of the block's rows, one row per entry of the support.
        let gf = m.mul(m.from_i128(g), dc_inv);
        let mut want = [m.zero(); 3];
        let mut count = 0u64;
        for i in 0..mm {
            for j in 0..nn {
                if !Support::Tril(d).contains(i, j, nn) {
                    continue;
                }
                count += 1;
                let ea = eq_at(&m, &alpha, rb.rows.piece_of(i, j).unwrap().pos(i, j));
                let mut a = m.mul(gf, eq_at(&m, &beta, b.block.pos(i, j)));
                if let Some(bp) = &rb.bias {
                    a = m.add(a, eq_at(&m, &beta, l.theta.col(bp.piece_of(0, j).unwrap().pos(0, j))));
                }
                want[0] = m.add(want[0], m.mul(ea, a));
                want[1] = m.add(want[1], m.mul(ea, eq_at(&m, &beta, l.c_one)));
                want[2] = m.add(want[2], m.mul(ea, eq_at(&m, &beta, l.w.col(rb.out.piece_of(i, j).unwrap().pos(i, j)))));
            }
        }
        assert_eq!(supported_eval(&m, &inst, rb, &alpha, &beta), want, "case {case}: {rb:?}");
        assert_eq!(rounding_eval(&m, &inst, &alpha, &beta), want, "case {case}");
        assert_eq!(rb.row_count(b), count);
        // The cells are disjoint and cover exactly the support.
        let cells = rb.cells(b);
        assert_eq!(cells.iter().map(|c| (c.i1 - c.i0) * (c.j1 - c.j0)).sum::<u64>(), count);
        assert!(cells.iter().all(|c| (c.i0..c.i1).all(|i| (c.j0..c.j1).all(|j| Support::Tril(d).contains(i, j, nn) && c.rows.contains(i, j) && c.out.contains(i, j)))));
        // The prover's column table T(c) = Σ_i γ^i·M̃_i(α, c): Σ_c T(c)·eq(β, c) = A + γ·B + γ²·C.
        let gamma = rng.fe(&m);
        let ea = eq_prefix(&m, &alpha, inst.m());
        let mut table = vec![m.zero(); inst.col_span];
        add_rounding_to_table(&m, &inst, &ea, gamma, &mut table);
        let mle = |t: &[Fe]| t.iter().enumerate().fold(m.zero(), |s, (c, v)| if *v == m.zero() { s } else { m.add(s, m.mul(*v, eq_at(&m, &beta, c as u64))) });
        let comb = m.add(want[0], m.add(m.mul(gamma, want[1]), m.mul(m.sqr(gamma), want[2])));
        assert_eq!(mle(&table), comb, "case {case}: the reference column table");
        let sct = fast::sc2_table(&m, &inst, None, &ea, gamma, 4);
        let mut dense = vec![m.zero(); sct.nseg << sct.c];
        for (i, s) in sct.live.iter().enumerate() {
            dense[s << sct.c..(s + 1) << sct.c].copy_from_slice(&sct.tl[i << sct.c..(i + 1) << sct.c]);
        }
        dense.truncate(table.len().max(1));
        dense.resize(table.len(), m.zero());
        assert_eq!(dense, table, "case {case}: the hot path's column table");
        *seen.entry(format!("rows {}, Ŷ {}", if rows_packed { "packed" } else { "whole" }, if out_packed { "packed" } else { "whole" })).or_default() += 1;
        *seen.entry((if bias { "with a bias" } else { "without a bias" }).to_string()).or_default() += 1;
        *seen.entry((if d == 0 { "d = 0" } else { "d ≠ 0" }).to_string()).or_default() += 1;
    }
    for k in ["rows packed, Ŷ packed", "rows packed, Ŷ whole", "rows whole, Ŷ packed", "rows whole, Ŷ whole", "with a bias", "without a bias", "d = 0", "d ≠ 0"] {
        assert!(seen.get(k).copied().unwrap_or(0) >= 40, "case not covered enough: {k} ({seen:?})");
    }
    eprintln!("R-§6 test 2, supported rounding blocks: {cases} random cases, coverage {seen:?}");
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
const H: u64 = 2;
const DQ: u64 = 3;
const DV: u64 = 3;
const N_SQ: u64 = 12;

/// Round half to even of `num / 2^sh`.
fn rhe(num: i128, sh: u32) -> i128 {
    let q = num >> sh;
    let r = num - (q << sh);
    let half = 1i128 << (sh - 1);
    if r > half || (r == half && q & 1 == 1) { q + 1 } else { q }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fill {
    /// The masked positions of a whole placement hold 0.
    Zero,
    /// Random values in range there (packed-placement test 4 (a)).
    Random,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Wit {
    Honest,
    /// `Ŷ_0[1, 0]` rounded from the masked product entry `Y_0[0, 1]` (packed-placement test 4 (b)).
    Moved,
    /// The outputs of `A·V` computed from a `P_0` with `P_0[0, 1] := P_0[0, 0]` (packed-placement test 4 (b)).
    Attend,
}

#[derive(Clone, Copy, Debug)]
struct Form {
    t: u64,
    /// The scores' rounding blocks: `None` is the unsupported form (the whole `[T] × [T]`); `Some((rows
    /// packed, Ŷ packed))` a supported block with the support `tril(0)`.
    scores: Option<(bool, bool)>,
    /// `P` as a packed factor; otherwise whole, with the support `tril(0)`.
    p_packed: bool,
    /// The scores' rounding blocks carry a bias in `Θ`.
    bias: bool,
    fill: Fill,
    wit: Wit,
}

impl Form {
    fn new(t: u64) -> Form {
        Form { t, scores: Some((true, true)), p_packed: true, bias: false, fill: Fill::Zero, wit: Wit::Honest }
    }
    fn old(t: u64) -> Form {
        Form { scores: None, p_packed: false, ..Form::new(t) }
    }
}

struct ToyB {
    inst: Instance,
    st: Statement,
    f: Vec<i128>,
    t: Vec<i128>,
    /// `Σ e²` over the masked scores' rows of the unsupported form, `e = G·E` (the exact integers).
    masked_scores_s: Integer,
    /// Per head, the positions in `W` of the kept scores and of the kept `P`, row-major over
    /// `j ≤ i`: what the old and the new form must agree on.
    kept: Vec<(Vec<u64>, Vec<u64>)>,
    /// The other positions that every form shares, by name.
    shared: Vec<u64>,
}

/// The hand-built attention instance of this file: per head `h < 2`, the scores
/// `Q_h (W, T × 3) · K_hᵀ (W, read transposed)`, `g = 1/8`, with an optional bias in `Θ`, and
/// `P_h (W, T × T) · V_h (W, T × 3)`, `g = 1`. Explicit rows: approximate `Σ_{k ≤ i} P[i,k]·1 ≈ 1`
/// and `(Σ_{j ≤ i} Ŷ[i,j])·1 ≈ s_i` (they read the kept entries where the form puts them),
/// `Ŷ2_0[0,0]·1 ≈ out`, squares; exact: two Booleans and a copy. Every random value is drawn in
/// the same order whatever the form, so that two forms describe the same pass.
fn toyb(o: Form) -> ToyB {
    let t = o.t;
    let a = ceil_log2(t);
    let one = DC;
    let mut rng = Rng(0xa4093822299f31d0);
    let mut rng_masked = Rng(0x082efa98ec4e6c89);
    let tril_rule = |base: u64| DyadicTril { r: t, c: t, d: 0, inner: Inner::Row, tau: 0, base };
    let amax = tril_rule(0).amax().unwrap();
    let s_tri = t * (t + 1) / 2;
    // W: per head Q, K (stored T × 3 token-minor; Kᵀ is read with inner = col), V; then the scores,
    // P and the outputs of A·V; then the explicit rows' variables.
    let mut cursor = 0u64;
    let mut region = |outer: u64, a: u32| -> u64 {
        let base = cursor.div_ceil(1 << a);
        cursor = (base + outer) << a;
        base
    };
    let mut q_pl = vec![];
    let mut kt_pl = vec![];
    let mut v_pl = vec![];
    for _ in 0..H {
        q_pl.push(Piece::whole(t, DQ, Inner::Row, a, region(DQ, a)));
        kt_pl.push(Piece { i0: 0, i1: DQ, j0: 0, j1: t, inner: Inner::Col, a, base: region(DQ, a) });
        v_pl.push(Piece::whole(t, DV, Inner::Row, a, region(DV, a)));
    }
    let mut place_tri = |packed: bool| -> Placement {
        if packed {
            let base = align_up(cursor, 1 << amax);
            cursor = base + s_tri;
            Placement::packed(tril_rule(base)).unwrap()
        } else {
            let base = cursor.div_ceil(1 << a);
            cursor = (base + t) << a;
            Placement::one(Piece::whole(t, t, Inner::Row, a, base))
        }
    };
    let out_packed = o.scores.is_some_and(|(_, y)| y);
    let sc_pl: Vec<Placement> = (0..H).map(|_| place_tri(out_packed)).collect();
    let p_pl: Vec<Placement> = (0..H).map(|_| place_tri(o.p_packed)).collect();
    let y2_pl: Vec<Piece> = (0..H).map(|_| {
        let base = cursor.div_ceil(1 << a);
        cursor = (base + DV) << a;
        Piece::whole(t, DV, Inner::Row, a, base)
    }).collect();
    let extra = cursor;
    let n_extra = H * t + 3 + 2 * N_SQ;
    let n_w = extra + n_extra;
    assert!(n_w <= 2048);
    let sum_pos = |h: u64, i: u64| extra + h * t + i;
    let (eb0, eb1, ecp, esq) = (extra + H * t, extra + H * t + 1, extra + H * t + 2, extra + H * t + 3);
    // Weights: a bias of T entries per head at [8h, 8h + T), the rest unused.
    let n_th = 32u64;
    let theta_params = typed::Params::new(Oracle::Theta, B_TH, n_th, 5, F_TH, SPLIT_06).unwrap();
    let tv: Vec<i128> = (0..n_th).map(|_| rng.below(2 * D_TH as u64) as i128 - D_TH).collect();
    let bias_pl = |h: u64| Placement::one(Piece::whole(1, t, Inner::Row, 0, 8 * h));
    // Witness values.
    let mut f = vec![0i128; n_w as usize];
    let draw = |rng: &mut Rng| rng.below(4 * D_X as u64) as i128 - 2 * D_X;
    for h in 0..H as usize {
        for i in 0..t {
            for k in 0..DQ {
                f[q_pl[h].pos(i, k) as usize] = draw(&mut rng);
            }
        }
        for d in 0..DQ {
            for j in 0..t {
                f[kt_pl[h].pos(d, j) as usize] = draw(&mut rng);
            }
        }
        for k in 0..t {
            for j in 0..DV {
                f[v_pl[h].pos(k, j) as usize] = draw(&mut rng);
            }
        }
    }
    // The scores: Y = Q·Kᵀ over 2^{2F_x}; Ŷ = round_half_even((Y/8 + bias)·D_x).
    let score = |f: &[i128], h: usize, i: u64, j: u64| -> i128 { (0..DQ).map(|k| f[q_pl[h].pos(i, k) as usize] * f[kt_pl[h].pos(k, j) as usize]).sum() };
    let bias_t = |h: usize, j: u64| if o.bias { tv[8 * h + j as usize] } else { 0 };
    let hat = |y: i128, bt: i128| rhe((one / 8) * y * D_TH + bt * one * D_X * D_X, F_C + F_X + F_TH);
    let f_g = F_X.max(F_TH);
    let mut masked_scores_s = Integer::new();
    for h in 0..H as usize {
        for i in 0..t {
            for j in 0..t {
                let y = score(&f, h, i, j);
                let v = hat(y, bias_t(h, j));
                if j <= i {
                    f[sc_pl[h].piece_of(i, j).unwrap().pos(i, j) as usize] = v;
                    continue;
                }
                // A masked score. Today's form rounds it (its row exists); a supported block with a
                // whole Ŷ leaves its position to no row; a packed Ŷ has no position for it.
                // e = G·E = g·Y·2^{F_c + 2F_g − 2F_x} + t·2^{2F_c + 2F_g − F_θ} − f·2^{2F_c + 2F_g − F_x}.
                let e = (Integer::from((one / 8) * y) << (F_C + 2 * f_g - 2 * F_X)) + (Integer::from(bias_t(h, j)) << (2 * F_C + 2 * f_g - F_TH)) - (Integer::from(v) << (2 * F_C + 2 * f_g - F_X));
                masked_scores_s += e.square();
                let garbage = rng_masked.below(1 << (B_W - 1)) as i128 - (1 << (B_W - 2));
                if let Some(p) = sc_pl[h].piece_of(i, j) {
                    f[p.pos(i, j) as usize] = match (o.scores, o.fill) {
                        (None, _) => v,
                        (Some(_), Fill::Zero) => 0,
                        (Some(_), Fill::Random) => garbage,
                    };
                }
            }
        }
    }
    if o.wit == Wit::Moved {
        // The kept Ŷ_0[1, 0] rounded from the masked product entry Y_0[0, 1].
        f[sc_pl[0].piece_of(1, 0).unwrap().pos(1, 0) as usize] = hat(score(&f, 0, 0, 1), bias_t(0, 0));
    }
    // P: a causal attention row, positive weights on k ≤ i summing to about 1.
    for h in 0..H as usize {
        for i in 0..t {
            let w: Vec<i128> = (0..=i).map(|_| 1 + rng.below(1000) as i128).collect();
            let tot: i128 = w.iter().sum();
            for k in 0..t {
                let garbage = rng_masked.below(1 << (B_W - 1)) as i128 - (1 << (B_W - 2));
                if let Some(p) = p_pl[h].piece_of(i, k) {
                    f[p.pos(i, k) as usize] = if k <= i { w[k as usize] * D_X / tot } else if o.fill == Fill::Random { garbage } else { 0 };
                }
            }
        }
    }
    // A·V over the support; the cheat that attends to a later token reads P_0[0, 1] := P_0[0, 0].
    let pv = |f: &[i128], h: usize, i: u64, k: u64| if k <= i { f[p_pl[h].piece_of(i, k).unwrap().pos(i, k) as usize] } else if o.wit == Wit::Attend && (h, i, k) == (0, 0, 1) { f[p_pl[0].piece_of(0, 0).unwrap().pos(0, 0) as usize] } else { 0 };
    for h in 0..H as usize {
        for i in 0..t {
            for j in 0..DV {
                let y: i128 = (0..t).map(|k| pv(&f, h, i, k) * f[v_pl[h].pos(k, j) as usize]).sum();
                f[y2_pl[h].pos(i, j) as usize] = rhe(y, F_X);
            }
        }
    }
    // The explicit rows' variables: the kept scores' row sums, two Booleans, a copy, squares.
    for h in 0..H as usize {
        for i in 0..t {
            f[sum_pos(h as u64, i) as usize] = (0..=i).map(|j| f[sc_pl[h].piece_of(i, j).unwrap().pos(i, j) as usize]).sum();
        }
    }
    f[eb0 as usize] = D_X;
    f[eb1 as usize] = 0;
    f[ecp as usize] = f[q_pl[0].pos(1, 1) as usize];
    // Layout: public [0, 2); Θ at columns [32, 64); W at [2048, 4096); the product blocks from 4096.
    let k_w = 11usize;
    let wc = |x: u64| (2048 + x) as u32;
    let (c_one, c_out) = (0u32, 1u32);
    let mut ccur = 4096u64;
    let mut col_piece = |n: u64| -> Piece {
        let base = ccur.div_ceil(1 << a);
        ccur = (base + n) << a;
        Piece::whole(t, n, Inner::Row, a, base)
    };
    let sc_block: Vec<Piece> = (0..H).map(|_| col_piece(t)).collect();
    let av_block: Vec<Piece> = (0..H).map(|_| col_piece(DV)).collect();
    let k = ceil_log2(ccur) as usize;
    // Rows: the scores' rounding rows (packed by the rule, or one piece), A·V's, then the explicit ones.
    let mut rcur = 0u64;
    let rows_packed = o.scores.is_some_and(|(r, _)| r);
    let sc_rows: Vec<Placement> = (0..H)
        .map(|_| {
            if rows_packed {
                let base = align_up(rcur, 1 << amax);
                rcur = base + s_tri;
                Placement::packed(tril_rule(base)).unwrap()
            } else {
                let base = rcur.div_ceil(1 << a);
                rcur = (base + t) << a;
                Placement::one(Piece::whole(t, t, Inner::Row, a, base))
            }
        })
        .collect();
    let av_rows: Vec<Piece> = (0..H)
        .map(|_| {
            let base = rcur.div_ceil(1 << a);
            rcur = (base + DV) << a;
            Piece::whole(t, DV, Inner::Row, a, base)
        })
        .collect();
    type Row = [Vec<(u32, i128)>; 3];
    let mut approx: Vec<Row> = vec![Default::default(); rcur as usize];
    for h in 0..H as usize {
        for i in 0..t {
            let pa: Vec<(u32, i128)> = (0..=i).map(|kk| (wc(p_pl[h].piece_of(i, kk).unwrap().pos(i, kk)), one)).collect();
            approx.push([pa, vec![(c_one, one)], vec![(c_one, one)]]);
            let sa: Vec<(u32, i128)> = (0..=i).map(|j| (wc(sc_pl[h].piece_of(i, j).unwrap().pos(i, j)), one)).collect();
            approx.push([sa, vec![(c_one, one)], vec![(wc(sum_pos(h as u64, i)), one)]]);
        }
    }
    approx.push([vec![(wc(y2_pl[0].pos(0, 0)), one)], vec![(c_one, one)], vec![(c_out, one)]]);
    for j in 0..N_SQ {
        let (pa, ps) = (esq + 2 * j, esq + 2 * j + 1);
        let x = rng.below(1 << 22) as i128 - (1 << 21);
        f[pa as usize] = x;
        f[ps as usize] = (x * x + D_X / 2) / D_X;
        approx.push([vec![(wc(pa), one)], vec![(wc(pa), one)], vec![(wc(ps), one)]]);
    }
    let exact: Vec<Row> = vec![
        [vec![(wc(eb0), one)], vec![(c_one, one), (wc(eb0), -one)], vec![]],
        [vec![(wc(eb1), one)], vec![(c_one, one), (wc(eb1), -one)], vec![]],
        [vec![(wc(q_pl[0].pos(1, 1)), one)], vec![(c_one, one)], vec![(wc(ecp), one)]],
    ];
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
    let out_v = f[y2_pl[0].pos(0, 0) as usize];
    let layout = Layout { k, theta: Block { c_star: 1, k: 5, n_used: n_th }, w: Block { c_star: 1, k: k_w, n_used: n_w }, c_one: 0 };
    let pubsegs = vec![PubSegment { kind: PubKind::One, name: "1".into(), col0: 0, len: 1 }, PubSegment { kind: PubKind::Out, name: "y".into(), col0: 1, len: 1 }];
    let par = RunParams { grids: Grids { f_x: F_X, f_theta: F_TH, f_c: F_C }, b_w: B_W, eps: Rational::from((Integer::from(1), Integer::from(1) << 8)), split: SPLIT_06 };
    let cm = ThetaOracle::memory(&theta_params, tv.clone()).unwrap().cm();
    let pin = ThetaPin { params: theta_params, cm, dummy: false };
    let wf = |place: Placement, support: Option<Support>| Factor::Committed { oracle: Oracle::W, place, support, param: None };
    let mut prod = vec![];
    let mut round = vec![];
    for h in 0..H as usize {
        prod.push(ProdBlock { m: t, k: DQ, n: t, left: wf(Placement::one(q_pl[h]), None), right: wf(Placement::one(kt_pl[h]), None), block: sc_block[h] });
        round.push(RoundBlock { p: h, rows: sc_rows[h].clone(), g: one / 8, bias: o.bias.then(|| bias_pl(h as u64)), bias_param: None, out: sc_pl[h].clone(), support: o.scores.map(|_| Support::Tril(0)) });
    }
    for h in 0..H as usize {
        let support = if o.p_packed { None } else { Some(Support::Tril(0)) };
        prod.push(ProdBlock { m: t, k: t, n: DV, left: wf(p_pl[h].clone(), support), right: wf(Placement::one(v_pl[h]), None), block: av_block[h] });
        round.push(RoundBlock { p: H as usize + h, rows: Placement::one(av_rows[h]), g: one, bias: None, bias_param: None, out: Placement::one(y2_pl[h]), support: None });
    }
    let inst = Instance::from_parts(par, layout, pubsegs, build(&approx), build(&exact), pin).unwrap().with_products(prod, round);
    let st = Statement { public: vec![D_X, out_v], prompt_ids: vec![], reply_ids: vec![] };
    let kept = (0..H as usize)
        .map(|h| {
            let ij = || (0..t).flat_map(|i| (0..=i).map(move |j| (i, j)));
            (ij().map(|(i, j)| sc_pl[h].piece_of(i, j).unwrap().pos(i, j)).collect(), ij().map(|(i, j)| p_pl[h].piece_of(i, j).unwrap().pos(i, j)).collect())
        })
        .collect();
    let mut shared = vec![];
    for h in 0..H as usize {
        shared.extend(q_pl[h].runs().iter().chain(&kt_pl[h].runs()).chain(&v_pl[h].runs()).chain(&y2_pl[h].runs()).flat_map(|(s, n)| *s..*s + *n));
    }
    shared.extend(extra..n_w);
    ToyB { inst, st, f, t: tv, masked_scores_s, kept, shared }
}

fn run(t: &ToyB, knobs: &Knobs) -> Result<CoreOutput, String> {
    let theta = ThetaOracle::memory(&t.inst.theta.params, t.t.clone()).unwrap();
    prove_core(&t.inst, &t.st, &t.f, &theta, knobs, &mut Timings::default())
}

/// Completeness in every form: the scores' block in the unsupported form or supported, with its rows and
/// its `Ŷ` packed or whole; `P` packed or whole with `tril(0)`; with and without a bias; `T = 8`
/// (a power of two: the heads back to back, no gap) and `T = 6`. The sizes are those the form
/// predicts, and no two forms have the same digest.
#[test]
fn every_form_of_the_hand_built_attention_instance_is_proved_and_accepted() {
    let mut digests = std::collections::BTreeSet::new();
    let mut n = 0;
    for t in [8u64, 6] {
        let old = toyb(Form::old(t));
        let masked = H * t * (t - 1) / 2;
        for scores in [None, Some((true, true)), Some((true, false)), Some((false, true)), Some((false, false))] {
            for p_packed in [true, false] {
                for bias in [false, true] {
                    let form = Form { scores, p_packed, bias, ..Form::new(t) };
                    let b = toyb(form);
                    b.inst.assert_parameters().unwrap_or_else(|e| panic!("{form:?}: {e}"));
                    let o = run(&b, &Knobs::default()).unwrap_or_else(|e| panic!("{form:?}: {e}"));
                    assert!(b.inst.eps_ok(&o.true_s), "{form:?}: ‖E‖₂ ≤ ε");
                    verify(&b.inst, &b.st, &o.proof).unwrap_or_else(|e| panic!("{form:?}: {e}"));
                    assert!(digests.insert(b.inst.digest(&b.st)), "{form:?}: a digest seen before");
                    // Sizes: packed rows remove the masked rows, a packed Ŷ and a packed P remove
                    // the masked values; whole placements keep them allocated.
                    let rows_packed = scores.is_some_and(|(r, _)| r);
                    let out_packed = scores.is_some_and(|(_, y)| y);
                    // (At T = 6 a whole placement also reserves the gaps of its 8-row slots, so the
                    // differences are larger there; the rounding rows below are exact at every T.)
                    if t.is_power_of_two() {
                        assert_eq!(old.inst.m() - b.inst.m(), if rows_packed { masked as usize } else { 0 }, "{form:?}: approximate rows");
                        assert_eq!(old.inst.layout.w.n_used - b.inst.layout.w.n_used, masked * (out_packed as u64 + p_packed as u64), "{form:?}: committed values");
                    } else {
                        assert!(old.inst.m() - b.inst.m() >= if rows_packed { masked as usize } else { 0 } && old.inst.layout.w.n_used - b.inst.layout.w.n_used >= masked * (out_packed as u64 + p_packed as u64), "{form:?}");
                    }
                    let rr: u64 = b.inst.round.iter().map(|rb| rb.row_count(&b.inst.prod[rb.p])).sum();
                    assert_eq!(H * t * t + H * t * DV - rr, if scores.is_some() { masked } else { 0 }, "{form:?}: rounding rows");
                    assert_eq!(b.st, old.st, "{form:?}: the public outputs do not depend on the form");
                    n += 1;
                }
            }
        }
    }
    // The fast and the reference paths give the same proof on the packed form.
    let b = toyb(Form::new(8));
    let a = run(&b, &Knobs::default()).unwrap();
    fast::set_reference(true);
    let r = run(&b, &Knobs::default());
    let vr = verify(&b.inst, &b.st, &a.proof);
    fast::set_reference(false);
    assert_eq!(r.unwrap().proof.to_bytes(), a.proof.to_bytes(), "--reference-paths gives the same proof");
    vr.unwrap();
    assert_eq!(run(&b, &Knobs::default()).unwrap().proof.to_bytes(), a.proof.to_bytes(), "deterministic");
    eprintln!("the hand-built attention instance: {n} forms proved and accepted, {} distinct digests", digests.len());
}

/// packed-placement test 5 on the hand-built instance: the unsupported form against the supported and packed form of
/// the same pass. Identical outputs and kept values; `H·T(T−1)` committed values and `H·T(T−1)/2`
/// approximate rows fewer; `S` lower by exactly the masked scores' squared residuals; other digests.
#[test]
fn the_old_and_the_new_form_of_one_pass() {
    for t in [8u64, 6] {
        for bias in [false, true] {
            let (old, new) = (toyb(Form { bias, ..Form::old(t) }), toyb(Form { bias, ..Form::new(t) }));
            let (oo, on) = (run(&old, &Knobs::default()).unwrap(), run(&new, &Knobs::default()).unwrap());
            verify(&old.inst, &old.st, &oo.proof).unwrap();
            verify(&new.inst, &new.st, &on.proof).unwrap();
            assert_eq!(old.st, new.st, "identical outputs");
            for h in 0..H as usize {
                for (x, y) in old.kept[h].0.iter().zip(&new.kept[h].0).chain(old.kept[h].1.iter().zip(&new.kept[h].1)) {
                    assert_eq!(old.f[*x as usize], new.f[*y as usize], "a kept value differs");
                }
            }
            assert!(old.shared.iter().zip(&new.shared).all(|(x, y)| old.f[*x as usize] == new.f[*y as usize]), "another value differs");
            let masked = H * t * (t - 1) / 2;
            if t == 8 {
                assert_eq!(old.inst.layout.w.n_used - new.inst.layout.w.n_used, 2 * masked, "committed values");
            }
            assert_eq!(old.f.iter().filter(|x| **x != 0).count() - new.f.iter().filter(|x| **x != 0).count(), masked as usize, "the masked scores are the only committed nonzero values that leave");
            if t == 8 {
                assert_eq!(old.inst.m() - new.inst.m(), masked as usize, "approximate rows");
            }
            let rr = |b: &ToyB| b.inst.round.iter().map(|rb| rb.row_count(&b.inst.prod[rb.p])).sum::<u64>();
            assert_eq!(rr(&old) - rr(&new), masked, "rounding rows");
            assert_eq!(Integer::from(&oo.true_s - &on.true_s), old.masked_scores_s, "S differs by the masked scores' squared residuals (Prop 3.4)");
            assert_eq!(old.masked_scores_s, new.masked_scores_s);
            assert_eq!(oo.product_digest, on.product_digest, "the product values are the same (P-full)");
            assert_ne!(old.inst.digest(&old.st), new.inst.digest(&new.st));
        }
    }
}

/// packed-placement test 4 (a): with a whole `Ŷ` placement or a whole placement of `P`, garbage in range at
/// the masked positions changes nothing: both proofs verify, with the same digest, outputs and
/// product values.
#[test]
fn garbage_at_the_masked_positions_of_a_whole_placement_changes_nothing() {
    let mut n = 0;
    for (scores, p_packed) in [(Some((true, false)), true), (Some((false, false)), true), (Some((true, true)), false), (Some((false, false)), false), (Some((true, false)), false)] {
        for t in [8u64, 6] {
            let form = Form { scores, p_packed, ..Form::new(t) };
            let (zero, rnd) = (toyb(form), toyb(Form { fill: Fill::Random, ..form }));
            assert_ne!(zero.f, rnd.f, "{form:?}: the witnesses differ");
            let (oz, or) = (run(&zero, &Knobs::default()).unwrap(), run(&rnd, &Knobs::default()).unwrap());
            verify(&zero.inst, &zero.st, &oz.proof).unwrap();
            verify(&rnd.inst, &rnd.st, &or.proof).unwrap();
            assert_eq!(zero.inst.digest(&zero.st), rnd.inst.digest(&rnd.st), "{form:?}: the same digest");
            assert_eq!(zero.st, rnd.st, "{form:?}: the same outputs");
            assert_eq!(oz.product_digest, or.product_digest, "{form:?}: the same product values");
            assert_eq!(oz.true_s, or.true_s, "{form:?}: the same S");
            assert_ne!(oz.proof, or.proof, "{form:?}: the proofs differ (another witness oracle)");
            n += 1;
        }
    }
    // With everything packed there is no masked position: the two witnesses are the same.
    assert_eq!(toyb(Form::new(8)).f, toyb(Form { fill: Fill::Random, ..Form::new(8) }).f);
    eprintln!("R-§6 test 4 (a): {n} forms with a whole Ŷ or a whole P, garbage at the masked positions: accepted, the same digest, outputs, product values and S");
}

/// packed-placement test 4 (b): a prover that rounds a kept `Ŷ_ij` from a different product entry (a masked
/// score moved into a kept one), and a prover that computes `A·V` from a `P` that attends to a
/// later token, are rejected.
#[test]
fn a_moved_score_and_a_p_that_attends_to_a_later_token_are_rejected() {
    for t in [8u64, 6] {
        for scores in [Some((true, true)), Some((true, false)), Some((false, true)), Some((false, false))] {
            // The witness with Ŷ_0[1, 0] rounded from Y_0[0, 1]. The honest prover's S is then far
            // above ε² (the row of (1, 0) reads Y_0[1, 0]); the cheating prover puts Y_0[0, 1] into
            // the product column of (1, 0), keeps ‖E‖₂ ≤ ε, and is rejected by Π_prod: the product
            // columns are the products of the factors, on the masked entries too (P-full).
            let moved = toyb(Form { scores, wit: Wit::Moved, ..Form::new(t) });
            let honest = run(&moved, &Knobs::default()).unwrap();
            assert!(!moved.inst.eps_ok(&honest.true_s), "T = {t}, {scores:?}: the moved score breaks its row");
            assert!(verify(&moved.inst, &moved.st, &honest.proof).unwrap_err().starts_with("ε check"));
            let o = run(&moved, &Knobs { cheat: Cheat::MovedScore, ..Knobs::default() }).unwrap();
            assert!(moved.inst.eps_ok(&o.true_s), "T = {t}, {scores:?}: the cheating prover's ‖E‖₂ ≤ ε");
            let e = verify(&moved.inst, &moved.st, &o.proof).unwrap_err();
            assert!(e.starts_with("Π_prod"), "T = {t}, {scores:?}: {e}");
        }
        // On the unsupported form the cheat has nothing to use: no supported rounding block.
        assert!(run(&toyb(Form::old(t)), &Knobs { cheat: Cheat::MovedScore, ..Knobs::default() }).is_err());
        // A P that attends to a later token: P_0[0, 1] := P_0[0, 0], the outputs of A·V computed
        // from it (‖E‖₂ ≤ ε for that relation). The claim vector of a packed factor covers the
        // kept positions only, so the claim on W is false and the reduction rejects.
        for scores in [Some((true, true)), None] {
            let att = toyb(Form { scores, wit: Wit::Attend, ..Form::new(t) });
            let honest = run(&att, &Knobs::default()).unwrap();
            assert!(!att.inst.eps_ok(&honest.true_s), "T = {t}: the outputs of the cheat are not the honest ones");
            let o = run(&att, &Knobs { cheat: Cheat::AttendLater, ..Knobs::default() }).unwrap();
            assert!(att.inst.eps_ok(&o.true_s), "T = {t}: the cheating prover's ‖E‖₂ ≤ ε");
            let e = verify(&att.inst, &att.st, &o.proof).unwrap_err();
            assert!(e.starts_with("red/w"), "T = {t}: {e}");
            // The variant: honest outputs, A_p and â_p with the extra entry.
            let hon = toyb(Form { scores, ..Form::new(t) });
            let o = run(&hon, &Knobs { cheat: Cheat::AttendLaterProd, ..Knobs::default() }).unwrap();
            let e = verify(&hon.inst, &hon.st, &o.proof).unwrap_err();
            assert!(e.starts_with("Π_prod") || e.starts_with("prod/sc"), "T = {t}: {e}");
        }
        // With P whole (tril(0) on the whole rectangle) the cheat is the support tests'; this one needs a packed P.
        assert!(run(&toyb(Form { p_packed: false, ..Form::new(t) }), &Knobs { cheat: Cheat::AttendLater, ..Knobs::default() }).is_err());
    }
}

/// The other test provers and the tamper sweep on the packed form: every one is rejected.
#[test]
fn cheats_and_tampers_on_the_packed_form_are_rejected() {
    let mut b = toyb(Form { bias: true, ..Form::new(8) });
    let honest = run(&b, &Knobs::default()).unwrap();
    verify(&b.inst, &b.st, &honest.proof).unwrap();
    for cheat in [Cheat::Tau, Cheat::Lambda, Cheat::PhiW, Cheat::PhiTheta, Cheat::ProductValue] {
        let o = run(&b, &Knobs { cheat, ..Knobs::default() }).unwrap();
        assert_ne!(o.proof, honest.proof, "{cheat:?}");
        let e = verify(&b.inst, &b.st, &o.proof).unwrap_err();
        eprintln!("{cheat:?} on the packed form: {e}");
    }
    // A product value of the prover's choice at a masked product column (read by no row): S does
    // not move, and Π_prod rejects all the same.
    let o = run(&b, &Knobs { claim_s: Some(Integer::from(&honest.true_s + 1)), ..Knobs::default() }).unwrap();
    assert!(verify(&b.inst, &b.st, &o.proof).is_err());
    let bytes = honest.proof.to_bytes();
    let out = tamper::sweep(&mut b.inst, &b.st, &honest.proof, &bytes, &tamper::Options { stride: 1, opening_flips: 60 });
    assert_eq!(out["all_rejected"], serde_json::json!(true), "{}", out["accepted_tampers"]);
    eprintln!("tamper sweep on the packed form: {} named, {} byte flips, all rejected", out["named_tampers"], out["byte_flips"]);
    verify(&b.inst, &b.st, &honest.proof).unwrap();
}

/// packed-placement test 6 and docs/PROTOCOL.md §3.11 at `assert_parameters()`: every malformed use of the new descriptors is
/// refused before the transcript.
#[test]
fn assert_parameters_refuses_what_r3_refuses() {
    let base = toyb(Form::new(8));
    base.inst.assert_parameters().unwrap();
    let rule_of = |pl: &Placement| pl.rule.unwrap();
    let repack = |r: DyadicTril| Placement::packed(r).unwrap();
    let pf = |i: &mut Instance, f: &dyn Fn(DyadicTril) -> DyadicTril| {
        let Factor::Committed { place, .. } = &mut i.prod[2].left else { unreachable!() };
        *place = Placement::packed(f(place.rule.unwrap())).unwrap();
    };
    type Mut = Box<dyn Fn(&mut Instance)>;
    let cases: Vec<(&str, Mut, &str)> = vec![
        ("a packed factor with d ≥ C − 1", Box::new(move |i| pf(i, &|r| DyadicTril { d: 7, base: 0, ..r })), "the whole rectangle"),
        ("a packed factor with d ≠ 0", Box::new(move |i| pf(i, &|r| DyadicTril { d: -1, ..r })), "is not implemented"),
        ("a packed factor with τ = 1", Box::new(move |i| pf(i, &|r| DyadicTril { tau: 1, ..r })), "τ = 1 (the transposed use) is not implemented"),
        ("a packed factor whose image is past n_w^used", Box::new(move |i| pf(i, &|r| DyadicTril { base: 2032, ..r })), "reaches past the range end"),
        ("a packed factor whose rule's dimensions differ from the factor's", Box::new(move |i| pf(i, &|r| DyadicTril { r: 9, ..r })), "are not the matrix's"),
        (
            "a packed factor with a support",
            Box::new(|i| {
                let Factor::Committed { support, .. } = &mut i.prod[2].left else { unreachable!() };
                *support = Some(Support::Tril(0));
            }),
            "carries no separate support",
        ),
        (
            "a packed factor whose pieces are not its rule's",
            Box::new(|i| {
                let Factor::Committed { place, .. } = &mut i.prod[2].left else { unreachable!() };
                place.pieces.pop();
            }),
            "not the ones its rule generates",
        ),
        ("packed rows past m", Box::new(move |i| i.round[0].rows = repack(DyadicTril { base: 1 << 12, ..rule_of(&i.round[0].rows) })), "reaches past the range end"),
        ("packed rows on another rounding block's rows", Box::new(move |i| i.round[1].rows = repack(DyadicTril { base: rule_of(&i.round[0].rows).base + 4, ..rule_of(&i.round[1].rows) })), "two rounding blocks share the row"),
        ("packed rows on an explicit row", Box::new(move |i| i.round[1].rows = repack(DyadicTril { base: align_up(i.m() as u64 - 44, 4), ..rule_of(&i.round[1].rows) })), "an explicit entry in a rounding row"),
        ("packed rows and a packed Ŷ with different inner", Box::new(move |i| i.round[0].out = repack(DyadicTril { inner: Inner::Col, ..rule_of(&i.round[0].out) })), "different (R, C, d, inner)"),
        ("a packed Ŷ whose d is not the support's", Box::new(move |i| i.round[0].out = repack(DyadicTril { d: -1, ..rule_of(&i.round[0].out) })), "the block's support is tril(0)"),
        ("a packed Ŷ of other dimensions", Box::new(move |i| i.round[0].out = repack(DyadicTril { c: 9, ..rule_of(&i.round[0].out) })), "are not the matrix's"),
        ("a packed Ŷ past n_w^used", Box::new(move |i| i.round[0].out = repack(DyadicTril { base: 2032, ..rule_of(&i.round[0].out) })), "reaches past the range end"),
        ("a supported rounding block whose support is the whole rectangle", Box::new(|i| i.round[0].support = Some(Support::Tril(7))), "is the whole rectangle"),
        ("a supported rounding block with d out of the support's range", Box::new(|i| i.round[0].support = Some(Support::Tril(-9))), "d outside [−R, C]"),
        ("packed placements on a rounding block without a support", Box::new(|i| i.round[0].support = None), "a packed placement needs the block's support"),
        ("a packed bias", Box::new(move |i| i.round[2].bias = Some(repack(DyadicTril { r: 1, c: 3, d: 1, inner: Inner::Row, tau: 0, base: 0 }))), "a packed placement (dyadic-tril) where a placement of the whole rectangle is required"),
        ("a supported block with two row pieces", Box::new(|i| {
            let rb = &mut i.round[0];
            rb.rows = Placement::new(vec![Piece::whole(8, 8, Inner::Row, 3, 0), Piece::whole(8, 8, Inner::Row, 3, 8)]);
        }), "a one-piece placement of [M] × [N], or the rule dyadic-tril"),
    ];
    for (name, change, what) in &cases {
        let mut i = base.inst.clone();
        change(&mut i);
        let e = i.assert_parameters().expect_err(name);
        assert!(e.contains(what), "{name}: {e} (expected: {what})");
        // The verifier refuses it before the transcript, whatever the proof.
        assert!(verify(&i, &base.st, &run(&base, &Knobs::default()).unwrap().proof).is_err(), "{name}");
    }
    // What the rule itself refuses never becomes a placement: an empty support, a base that is not
    // a multiple of 2^a_max (the loader reports both before assert_parameters()).
    let r = rule_of(&base.inst.round[0].rows);
    assert!(Placement::packed(DyadicTril { d: -8, ..r }).unwrap_err().contains("is empty"));
    assert!(Placement::packed(DyadicTril { base: r.base + 1, ..r }).unwrap_err().contains("not a multiple of 2^a_max"));
    // The margin block's selected-logit block may be neither packed nor supported (docs/PROTOCOL.md §7); a
    // supported block with whole placements and an empty support (d = −R) is allowed, as docs/PROTOCOL.md §3.11 is.
    let mut i = toyb(Form { scores: Some((false, false)), ..Form::new(8) }).inst;
    i.round[0].support = Some(Support::Tril(-8));
    i.assert_parameters().unwrap();
    eprintln!("R-§6 test 6: {} malformed instances refused by assert_parameters()", cases.len());
}

/// docs/PROTOCOL.md §4.8: the digest binds every new field, the new items are told from the old ones by their first
/// field, and an instance without the new features has the unchanged bytes.
#[test]
fn the_digest_binds_the_new_descriptors() {
    let b = toyb(Form { bias: true, ..Form::new(8) });
    let d0 = b.inst.digest(&b.st);
    let rule_of = |pl: &Placement| pl.rule.unwrap();
    let repack = |r: DyadicTril| Placement::packed(r).unwrap();
    type Mut = Box<dyn Fn(&mut Instance)>;
    let changes: Vec<(&str, Mut)> = vec![
        ("the rows' base", Box::new(move |i| i.round[0].rows = repack(DyadicTril { base: rule_of(&i.round[0].rows).base + 4, ..rule_of(&i.round[0].rows) }))),
        ("the rows' inner", Box::new(move |i| i.round[0].rows = repack(DyadicTril { inner: Inner::Col, ..rule_of(&i.round[0].rows) }))),
        ("the rows' d", Box::new(move |i| i.round[0].rows = repack(DyadicTril { d: 1, ..rule_of(&i.round[0].rows) }))),
        ("the rows' R", Box::new(move |i| i.round[0].rows = repack(DyadicTril { r: 9, ..rule_of(&i.round[0].rows) }))),
        ("the rows' C", Box::new(move |i| i.round[0].rows = repack(DyadicTril { c: 9, ..rule_of(&i.round[0].rows) }))),
        ("the rows' τ", Box::new(move |i| i.round[0].rows = repack(DyadicTril { tau: 1, ..rule_of(&i.round[0].rows) }))),
        ("Ŷ's base", Box::new(move |i| i.round[0].out = repack(DyadicTril { base: rule_of(&i.round[0].out).base + 4, ..rule_of(&i.round[0].out) }))),
        ("Ŷ's inner", Box::new(move |i| i.round[0].out = repack(DyadicTril { inner: Inner::Col, ..rule_of(&i.round[0].out) }))),
        ("the support's d", Box::new(|i| i.round[0].support = Some(Support::Tril(1)))),
        ("the rows whole in place of packed", Box::new(|i| i.round[0].rows = Placement::one(Piece::whole(8, 8, Inner::Row, 3, 0)))),
        ("Ŷ whole in place of packed", Box::new(|i| i.round[0].out = Placement::one(Piece::whole(8, 8, Inner::Row, 3, 0)))),
        ("g", Box::new(|i| i.round[0].g += 1)),
        ("the bias", Box::new(|i| i.round[0].bias = None)),
        (
            "the packed factor's base",
            Box::new(|i| {
                let Factor::Committed { place, .. } = &mut i.prod[2].left else { unreachable!() };
                *place = Placement::packed(DyadicTril { base: place.rule.unwrap().base + 4, ..place.rule.unwrap() }).unwrap();
            }),
        ),
        (
            "the packed factor's inner",
            Box::new(|i| {
                let Factor::Committed { place, .. } = &mut i.prod[2].left else { unreachable!() };
                *place = Placement::packed(DyadicTril { inner: Inner::Col, ..place.rule.unwrap() }).unwrap();
            }),
        ),
        (
            "the packed factor's oracle",
            Box::new(|i| {
                let Factor::Committed { oracle, .. } = &mut i.prod[2].left else { unreachable!() };
                *oracle = Oracle::Theta;
            }),
        ),
    ];
    let mut seen = std::collections::BTreeSet::from([d0]);
    for (name, change) in &changes {
        let mut i = b.inst.clone();
        change(&mut i);
        assert!(seen.insert(i.digest(&b.st)), "{name}: the digest did not change, or two changes collide");
    }
    // The bytes of items 3 and 4 (docs/PROTOCOL.md §4.8), field by field.
    let items = b.inst.digest_items(&b.st);
    let item = |name: &str| items.iter().find(|(n, _)| *n == name).unwrap().1.clone();
    let field = |x: &[u8]| -> Vec<u8> { (x.len() as u64).to_le_bytes().into_iter().chain(x.iter().copied()).collect() };
    let u = |x: u64| field(&x.to_le_bytes());
    let rule_bytes = |r: &DyadicTril| -> Vec<u8> { [u(r.r), u(r.c), field(&r.d.to_le_bytes()), u(r.inner.code()), u(r.tau), u(r.base)].concat() };
    // Item 4: the count, then block 0: `rounding-supp`, p, `tril`, d, the rows (kind, rule), g, the
    // bias flag and its placement as before, Ŷ (kind, rule).
    let rb = &b.inst.round[0];
    let bias_piece = rb.bias.as_ref().unwrap().pieces[0];
    let mut want = [u(4), field(b"rounding-supp"), u(0), field(b"tril"), field(&0i64.to_le_bytes()), field(b"dyadic-tril"), rule_bytes(&rb.rows.rule.unwrap()), field(&rb.g.to_le_bytes())].concat();
    want.extend([u(1), u(1), u(bias_piece.i0), u(bias_piece.i1), u(bias_piece.j0), u(bias_piece.j1), u(0), u(0), u(bias_piece.base)].concat());
    want.extend([field(b"dyadic-tril"), rule_bytes(&rb.out.rule.unwrap())].concat());
    let i4 = item("4 rounding blocks");
    assert_eq!(&i4[..want.len()], &want[..], "item 4, the first supported rounding block");
    // A whole placement inside a supported block is the kind `pieces` and the unsupported placement.
    let w = toyb(Form { scores: Some((false, false)), bias: true, ..Form::new(8) });
    let rp = w.inst.round[0].rows.pieces[0];
    let pieces = |p: &Piece| [field(b"pieces"), u(1), u(p.i0), u(p.i1), u(p.j0), u(p.j1), u(p.inner.code()), u(p.a as u64), u(p.base)].concat();
    let i4w = w.inst.digest_items(&w.st).into_iter().find(|(n, _)| *n == "4 rounding blocks").unwrap().1;
    let head = [u(4), field(b"rounding-supp"), u(0), field(b"tril"), field(&0i64.to_le_bytes()), pieces(&rp)].concat();
    assert_eq!(&i4w[..head.len()], &head[..], "item 4, whole rows in a supported block");
    // Item 3: the packed factor of block 2 is `w-packed`, `dyadic-tril` and the six parameters.
    let Factor::Committed { place, .. } = &b.inst.prod[2].left else { unreachable!() };
    let packed = [field(b"w-packed"), field(b"dyadic-tril"), rule_bytes(&place.rule.unwrap())].concat();
    let i3 = item("3 product blocks");
    assert!(i3.windows(packed.len()).any(|x| x == &packed[..]), "item 3 holds the packed factor's encoding");
    assert_eq!(b.inst.prod[2].left.tag(), "w-packed");
    // Today's form: no new tag anywhere, and the unsupported blocks start with p.
    let old = toyb(Form::old(8));
    for (_, bytes) in old.inst.digest_items(&old.st) {
        for tag in [&b"rounding-supp"[..], b"dyadic-tril", b"w-packed", b"theta-packed", b"pieces"] {
            assert!(!bytes.windows(tag.len()).any(|x| x == tag), "the unsupported form has no new tag");
        }
    }
    let i4o = old.inst.digest_items(&old.st).into_iter().find(|(n, _)| *n == "4 rounding blocks").unwrap().1;
    assert_eq!(&i4o[..32], &[u(4), u(0)].concat()[..], "an unsupported block starts with p");
    eprintln!("R-§2: {} changes of the new descriptors each change H(instance); items 3 and 4 have the addendum's bytes", changes.len());
}

/// The verifier's added work at `T = 1024` (docs/PROTOCOL.md §4.6, §4.7.3's table), measured: 144 heads, each with a packed
/// `P` claim and a supported, packed scores' block, against the unsupported forms. Ignored by default (it
/// is a timing, not a check): `cargo test --release -p ni --lib b1_verifier_cost -- --ignored --nocapture`.
#[test]
#[ignore]
fn b1_verifier_cost_at_t_1024() {
    let m = mont();
    let mut rng = Rng(0x452821e638d01377);
    let (t, heads, a) = (1024u64, 144u64, 10u32);
    let s_tri = t * (t + 1) / 2;
    let par = RunParams { grids: Grids { f_x: 47, f_theta: 32, f_c: 75 }, b_w: 72, eps: Rational::from((Integer::from(1), Integer::from(1) << 24)), split: SPLIT_06 };
    // k = 32, s = 31, k_w = 31, as docs/PROTOCOL.md §3.4.2, §3.6.2's table has them at T = 1024.
    let layout = Layout { k: 32, theta: Block { c_star: 2, k: 27, n_used: 124_439_808 }, w: Block { c_star: 1, k: 31, n_used: 1 << 31 }, c_one: 0 };
    let empty = || {
        let z = || Csr::from_entries(0, vec![]).unwrap();
        Structure { a: z(), b: z(), c: z() }
    };
    let theta = ThetaPin { params: typed::Params::new(Oracle::Theta, 38, 124_439_808, 27, 32, SPLIT_06).unwrap(), cm: [0; 32], dummy: false };
    let build = |packed: bool| -> Instance {
        let mut prod = vec![];
        let mut round = vec![];
        for h in 0..heads {
            let block = Piece::whole(t, t, Inner::Row, a, (1u64 << 21) + h * t);
            let q = Factor::Committed { oracle: Oracle::W, place: Placement::one(Piece::whole(t, 64, Inner::Row, a, 1 << 20)), support: None, param: None };
            prod.push(ProdBlock { m: t, k: 64, n: t, left: q.clone(), right: q, block });
            let (rows, out, support) = if packed {
                (Placement::packed(DyadicTril { r: t, c: t, d: 0, inner: Inner::Row, tau: 0, base: h * s_tri }).unwrap(), Placement::packed(DyadicTril { r: t, c: t, d: 0, inner: Inner::Row, tau: 0, base: h * s_tri }).unwrap(), Some(Support::Tril(0)))
            } else {
                (Placement::one(Piece::whole(t, t, Inner::Row, a, h * t)), Placement::one(Piece::whole(t, t, Inner::Row, a, h * t)), None)
            };
            round.push(RoundBlock { p: h as usize, rows, g: 1 << 72, bias: None, bias_param: None, out, support });
        }
        Instance::from_parts(par.clone(), layout, vec![], empty(), empty(), theta.clone()).unwrap().with_products(prod, round)
    };
    let (alpha, beta, rho) = (rng.fes(&m, 31), rng.fes(&m, 32), rng.fes(&m, 31));
    let (x, y) = (rng.fes(&m, t as usize), rng.fes(&m, t as usize));
    let time = |f: &mut dyn FnMut() -> Fe| -> (f64, Fe) {
        let mut best = f64::MAX;
        let mut v = m.zero();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            v = f();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        (best, v)
    };
    let (old, new) = (build(false), build(true));
    let sum3 = |r: [Fe; 3]| m.add(r[0], m.add(r[1], r[2]));
    let (t_old, _) = time(&mut || sum3(rounding_eval(&m, &old, &alpha, &beta)));
    let (t_new, _) = time(&mut || sum3(rounding_eval(&m, &new, &alpha, &beta)));
    // P's claim: unpacked, one token-minor piece with tril(0) (docs/PROTOCOL.md §4.6's prefix sums); packed, the rule's pieces.
    let whole: Vec<Placement> = (0..heads).map(|h| Placement::one(Piece::whole(t, t, Inner::Row, a, (1u64 << 19) + h * t))).collect();
    let packed: Vec<Placement> = (0..heads).map(|h| Placement::packed(DyadicTril { r: t, c: t, d: 0, inner: Inner::Row, tau: 0, base: (1u64 << 29) + h * s_tri }).unwrap()).collect();
    let (p_old, _) = time(&mut || whole.iter().fold(m.zero(), |s, pl| m.add(s, eval_claim(&m, pl, Some(Support::Tril(0)), t, &x, &y, &rho))));
    let (p_new, _) = time(&mut || packed.iter().fold(m.zero(), |s, pl| m.add(s, eval_claim(&m, pl, None, t, &x, &y, &rho))));
    let t_start = std::time::Instant::now();
    let n_pieces: usize = (0..3 * heads).map(|h| DyadicTril { r: t, c: t, d: 0, inner: Inner::Row, tau: 0, base: h * s_tri }.pieces().unwrap().len()).sum();
    let t_gen = t_start.elapsed().as_secs_f64();
    println!(
        "{}",
        serde_json::json!({"T": t, "heads": heads, "threads": rayon::current_num_threads(),
            "scores_blocks_today_s": t_old, "scores_blocks_supported_packed_s": t_new, "P_claims_today_s": p_old, "P_claims_packed_s": p_new,
            "generate_pieces_3x144_placements_s": t_gen, "pieces_generated": n_pieces,
            "added_s": (t_new - t_old) + (p_new - p_old) + t_gen})
    );
}

/// For the lean prover's tests (`tests_b4a.rs`): the hand-built attention instance in every form of
/// `every_form_of_the_hand_built_attention_instance_is_proved_and_accepted`, as `(instance,
/// statement, witness, weights)`.
pub(super) fn b4a_attention_forms() -> Vec<(Instance, Statement, Vec<i128>, Vec<i128>)> {
    let mut out = vec![];
    for t in [8u64, 6] {
        for scores in [None, Some((true, true)), Some((true, false)), Some((false, true)), Some((false, false))] {
            for p_packed in [true, false] {
                for bias in [false, true] {
                    let b = toyb(Form { scores, p_packed, bias, ..Form::new(t) });
                    out.push((b.inst, b.st, b.f, b.t));
                }
            }
        }
    }
    out
}
