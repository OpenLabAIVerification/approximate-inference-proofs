//! Tests of the v2 path that need no export: the offsets and sums against brute force, the
//! sum-check polynomials, and a hand-built instance (public columns in all three matrices, exact
//! Boolean, product and linear rows, approximate rows with honest error) on which the prover and
//! the verifier, the exactness check, the cheats, the format check, the digest and the tamper
//! sweep run end to end with the dummy weight oracle.

use bitz::fq::Fq;
use bitz::typed::{self, Oracle, SPLIT_05, SPLIT_06};
use ff::{FieldElem as Fe, FieldMont};
use rug::{Integer, Rational};
use transcript::{DOMAIN_V2, Transcript};

use super::budget;
use super::claims::{omega, prefix_eq_sum};
use super::instance::*;
use super::oracle::{DUMMY_CM, ThetaOracle, ThetaPin};
use super::proof::Proof;
use super::prover::{Cheat, CoreOutput, Knobs, prove_core};
use super::sumcheck::{self, ProdPoly, RoundPoly, ZeroCheckPoly, bind, eq_points, eq_prefix};
use super::tamper;
use super::verifier::{verify, zero_check_final};
use crate::Timings;
use crate::field::{canon, eq_table};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn fe(&mut self, m: &FieldMont) -> Fe {
        m.to_mont(((self.next() as u128) << 64 | self.next() as u128) % m.modulus())
    }
}

fn mont() -> FieldMont {
    FieldMont::new(Transcript::new(b"q", &[7; 32]).challenge_prime_p("q"))
}

#[test]
fn prefix_sums_of_eq_match_brute_force() {
    let m = mont();
    let mut rng = Rng(0x9e3779b97f4a7c15);
    for n in 0..=6usize {
        let x: Vec<Fe> = (0..n).map(|_| rng.fe(&m)).collect();
        let tbl = eq_table(&m, &x);
        let mut acc = m.zero();
        for c in 0..=(1u64 << n) {
            assert_eq!(prefix_eq_sum(&m, &x, c), acc, "n = {n}, c = {c}");
            if (c as usize) < tbl.len() {
                acc = m.add(acc, tbl[c as usize]);
            }
        }
        assert_eq!(acc, m.one(), "the whole table sums to 1");
        for len in [0usize, 1, 3, tbl.len() / 2 + 1, tbl.len()] {
            let len = len.min(tbl.len());
            assert_eq!(eq_prefix(&m, &x, len), tbl[..len].to_vec());
        }
        let y: Vec<Fe> = (0..n).map(|_| rng.fe(&m)).collect();
        let want = tbl.iter().zip(eq_table(&m, &y)).fold(m.zero(), |a, (s, t)| m.add(a, m.mul(*s, t)));
        // Σ_p eq(x, p)·eq(y, p) is the multilinear extension of eq(x, ·) at y.
        assert_eq!(eq_points(&m, &x, &y), want);
    }
}

/// `ω_⋆(ρ)` is exactly what `bitz::typed`'s claim exceeds the block's multilinear extension by
/// (docs/PROTOCOL.md §4.3, §4.4 with the rows on the low bits): for shapes with `b` not a power of two, `n_used` not
/// a multiple of `ℓ₁`, one used slot, and empty slots.
#[test]
fn omega_is_the_offset_between_the_typed_claim_and_the_block_value() {
    let m = mont();
    let q = m.modulus();
    let fq = Fq::new(q);
    let mut rng = Rng(0x243f6a8885a308d3);
    for (n_used, b, k, split, f_bits) in
        [(1000u64, 37u32, 10usize, SPLIT_06, 20u32), (200, 100, 8, SPLIT_06, 47), (1000, 37, 12, SPLIT_05, 63), (777, 72, 10, SPLIT_06, 47), (4096, 8, 12, SPLIT_06, 47)]
    {
        for oracle in [Oracle::Theta, Oracle::W] {
            let p = typed::Params::new(oracle, b, n_used, k, f_bits, split).unwrap();
            let half = 1i128 << (b - 1);
            let f: Vec<i128> = (0..n_used).map(|_| (((rng.next() as u128) << 64 | rng.next() as u128) as i128) >> (128 - b)).collect();
            let rho: Vec<Fe> = (0..k).map(|_| rng.fe(&m)).collect();
            let rho_c: Vec<u128> = rho.iter().map(|x| canon(&m, *x)).collect();
            let claim = m.to_mont(typed::claim(&p, &fq, &rho_c, |x| (f.get(x).copied().unwrap_or(0) + half) as u128));
            // The block's values: f/D below n_used, 0 from there on (docs/PROTOCOL.md §5.1.1 and the empty slots).
            let d_inv = m.inv(crate::field::pow2(&m, f_bits));
            let eq = eq_table(&m, &rho);
            let value = f.iter().zip(&eq).fold(m.zero(), |a, (x, e)| m.add(a, m.mul(m.mul(m.from_i128(*x), d_inv), *e)));
            assert_eq!(m.sub(claim, omega(&m, &p, &rho)), value, "n_used = {n_used}, b = {b}, k = {k}");
        }
    }
}

#[test]
fn prefix_tables_bind_like_dense_ones() {
    let m = mont();
    let mut rng = Rng(0x13198a2e03707344);
    for len in [0usize, 1, 2, 5, 13, 16] {
        let v: Vec<Fe> = (0..len).map(|_| rng.fe(&m)).collect();
        let mut dense = v.clone();
        dense.resize(16, m.zero());
        let r = rng.fe(&m);
        let mut pre = v.clone();
        bind(&mut pre, r, &m);
        let want: Vec<Fe> = (0..8).map(|i| m.add(dense[2 * i], m.mul(r, m.sub(dense[2 * i + 1], dense[2 * i])))).collect();
        assert_eq!(pre.len(), len.div_ceil(2));
        assert_eq!(pre, want[..pre.len()].to_vec());
        assert!(want[pre.len()..].iter().all(|x| *x == m.zero()));
    }
}

/// The first sum-check's polynomial: its round polynomials sum to the claim exactly when every
/// exact row holds, the final check is the one of docs/PROTOCOL.md §4.3, §4.4, and one broken exact row breaks it.
#[test]
fn the_zero_check_polynomial_carries_the_exact_rows() {
    let m = mont();
    let q = m.modulus();
    let mut rng = Rng(0xa4093822299f31d0);
    let s = 5usize;
    for (m_a, m_ex) in [(32usize, 32usize), (19, 7), (5, 0), (1, 23), (0, 9)] {
        let mut rows: [Vec<Fe>; 6] = Default::default();
        for row in rows.iter_mut().take(3) {
            *row = (0..m_a).map(|_| rng.fe(&m)).collect();
        }
        rows[3] = (0..m_ex).map(|_| rng.fe(&m)).collect();
        rows[4] = (0..m_ex).map(|_| rng.fe(&m)).collect();
        rows[5] = rows[3].iter().zip(&rows[4]).map(|(a, b)| m.mul(*a, *b)).collect();
        let j = (0..m_a).fold(m.zero(), |acc, r| m.add(acc, m.sqr(m.sub(m.mul(rows[0][r], rows[1][r]), rows[2][r]))));
        for broken in [false, true] {
            if broken && m_ex == 0 {
                continue;
            }
            let mut rows = rows.clone();
            if broken {
                rows[5][m_ex / 2] = m.add(rows[5][m_ex / 2], m.one());
            }
            let mut tp = Transcript::new_with_domain(DOMAIN_V2, b"t", &[1; 32]);
            let tau: Vec<Fe> = (0..s).map(|k| m.to_mont(tp.challenge_fq(&format!("ior/tau/{k}"), q))).collect();
            let lambda = m.to_mont(tp.challenge_fq("ior/lambda", q));
            let mut tv = tp.clone();
            let mut poly = ZeroCheckPoly::new(rows, &tau, lambda);
            assert_eq!(poly.evals(&m).len(), 4);
            let (polys, alpha, c_s) = sumcheck::prove(&mut poly, &m, q, &mut tp, "ior/sc1", j);
            let v = poly.finals(&m);
            let (alpha_v, c_v) = sumcheck::verify(&m, q, &mut tv, "ior/sc1", &polys, s, ZeroCheckPoly::DEGREE, j).unwrap();
            assert_eq!((alpha_v.clone(), c_v), (alpha.clone(), c_s));
            assert_eq!(tp.state(), tv.state());
            // The prover derives h(0) from the claim, so a wrong claim shows in the final check.
            assert_eq!(zero_check_final(&m, &v, lambda, &tau, &alpha) == c_s, !broken, "m_a = {m_a}, m_ex = {m_ex}, broken = {broken}");
        }
    }
}

#[test]
fn the_product_polynomial_reduces_an_inner_product() {
    let m = mont();
    let q = m.modulus();
    let mut rng = Rng(0x082efa98ec4e6c89);
    for (la, lb, vars) in [(16usize, 16usize, 4usize), (5, 16, 4), (16, 3, 4), (0, 8, 3), (1, 1, 0)] {
        let a: Vec<Fe> = (0..la).map(|_| rng.fe(&m)).collect();
        let b: Vec<Fe> = (0..lb).map(|_| rng.fe(&m)).collect();
        let claim = a.iter().zip(&b).fold(m.zero(), |acc, (x, y)| m.add(acc, m.mul(*x, *y)));
        let mut tp = Transcript::new_with_domain(DOMAIN_V2, b"t", &[2; 32]);
        let mut tv = tp.clone();
        let mut poly = ProdPoly::new(vec![(a.clone(), b.clone())], vars);
        let (polys, rho, e) = sumcheck::prove(&mut poly, &m, q, &mut tp, "red/w/sc", claim);
        let (fa, fb) = poly.finals(&m)[0];
        assert_eq!(e, m.mul(fa, fb));
        let (rho_v, e_v) = sumcheck::verify(&m, q, &mut tv, "red/w/sc", &polys, vars, ProdPoly::DEGREE, claim).unwrap();
        assert_eq!((rho_v, e_v), (rho.clone(), e));
        // The final values are the multilinear extensions at the challenge point.
        let eq = eq_table(&m, &rho);
        let ext = |v: &[Fe]| v.iter().zip(&eq).fold(m.zero(), |acc, (x, t)| m.add(acc, m.mul(*x, *t)));
        assert_eq!((fa, fb), (ext(&a), ext(&b)));
        assert!(sumcheck::verify(&m, q, &mut tv.clone(), "red/w/sc", &polys, vars + 1, 2, claim).is_err());
    }
}

// ------------------------------------------------------------------------- a hand-built instance

const F_X: u32 = 20;
const F_C: u32 = 10;
const N_PAIRS: usize = 146;
/// Witness positions.
const B: u32 = 0;
const P: u32 = 1;
const W2: u32 = 2;
const NB: u32 = 3;

struct Toy {
    inst: Instance,
    st: Statement,
    f: Vec<i128>,
}

type ToyRows = Vec<[Vec<(u32, i128)>; 3]>;

/// The circuit, with `x0, x1` public inputs and `y` a public output (columns 1, 2, 3; the
/// constant 1 at column 0):
/// - exact: `b·(1 − b) = 0`; `b·x0 = w2`; `(b + nb)·1 = 1`;
/// - approximate: `x0·x1 ≈ p`; `(p + w2)·1 ≈ y`; and `a_j·a_j ≈ s_j` for 146 random `a_j`, whose
///   rounding gives the honest error.
///
/// With `all_approx` the three exact rows are put first in the approximate structure instead,
/// which is the same circuit with every row approximate. `bump` adds grid units to one witness
/// value after the honest computation.
fn toy(all_approx: bool, bump: Option<(usize, i128)>, eps_bits: u32) -> Toy {
    let one_c = 1i128 << F_C;
    let n_used = 8 + 2 * N_PAIRS as u64;
    let theta = ThetaPin::dummy(F_X, SPLIT_06).unwrap();
    let layout = Layout::first_fit(4, (theta.params.k, theta.params.n_used), (9, n_used));
    assert_eq!((layout.k, layout.w.c_star, layout.theta.c_star), (13, 1, 1));
    let wc = |x: u32| layout.w.col(x as u64) as u32;
    let (one, x0, x1, y) = (0u32, 1u32, 2u32, 3u32);
    let exact_rows: ToyRows = vec![
        [vec![(wc(B), one_c)], vec![(one, one_c), (wc(B), -one_c)], vec![]],
        [vec![(wc(B), one_c)], vec![(x0, one_c)], vec![(wc(W2), one_c)]],
        [vec![(wc(B), one_c), (wc(NB), one_c)], vec![(one, one_c)], vec![(one, one_c)]],
    ];
    let mut approx_rows: ToyRows = vec![
        [vec![(x0, one_c)], vec![(x1, one_c)], vec![(wc(P), one_c)]],
        [vec![(wc(P), one_c), (wc(W2), one_c)], vec![(one, one_c)], vec![(y, one_c)]],
    ];
    let mut rng = Rng(0x452821e638d01377);
    let d = 1i128 << F_X;
    let mut f = vec![0i128; n_used as usize];
    let (vx0, vx1) = (3 * d / 2, -3 * d / 4);
    f[B as usize] = d;
    f[P as usize] = vx0 * vx1 / d; // −1.125, on the grid
    f[W2 as usize] = vx0;
    f[NB as usize] = 0;
    for j in 0..N_PAIRS {
        let (pa, ps) = (8 + 2 * j as u32, 9 + 2 * j as u32);
        let a = (rng.next() % (1 << 22)) as i128 - (1 << 21); // |a| < 2 on the grid
        f[pa as usize] = a;
        f[ps as usize] = (a * a + d / 2) / d; // a² rounded to the grid
        approx_rows.push([vec![(wc(pa), one_c)], vec![(wc(pa), one_c)], vec![(wc(ps), one_c)]]);
    }
    let vy = f[P as usize] + f[W2 as usize];
    if let Some((x, units)) = bump {
        f[x] += units;
    }
    let build = |rows: &ToyRows| -> Structure {
        let mut e: [Vec<(u32, u32, i128)>; 3] = Default::default();
        for (r, row) in rows.iter().enumerate() {
            for (i, side) in row.iter().enumerate() {
                e[i].extend(side.iter().map(|(c, v)| (r as u32, *c, *v)));
            }
        }
        let [a, b, c] = e.map(|x| Csr::from_entries(rows.len(), x).unwrap());
        Structure { a, b, c }
    };
    let (approx, exact) = if all_approx {
        let mut all = exact_rows.clone();
        all.extend(approx_rows);
        (build(&all), Structure::empty())
    } else {
        (build(&approx_rows), build(&exact_rows))
    };
    let pubsegs = vec![
        PubSegment { kind: PubKind::One, name: "1".into(), col0: 0, len: 1 },
        PubSegment { kind: PubKind::In, name: "x".into(), col0: 1, len: 2 },
        PubSegment { kind: PubKind::Out, name: "y".into(), col0: 3, len: 1 },
    ];
    let par = RunParams {
        grids: Grids { f_x: F_X, f_theta: F_X, f_c: F_C },
        b_w: 30,
        eps: Rational::from((Integer::from(1), Integer::from(1) << eps_bits)),
        split: SPLIT_06,
    };
    let mut inst = Instance::from_parts(par, layout, pubsegs, approx, exact, theta).unwrap();
    // The instance's own `in` (without it, assert_parameters() refuses the instance).
    inst.in_values = vec![None, Some(vec![vx0, vx1]), None];
    Toy { inst, st: Statement { public: vec![d, vx0, vx1, vy], prompt_ids: vec![], reply_ids: vec![] }, f }
}

fn run(t: &Toy, knobs: &Knobs) -> Result<CoreOutput, String> {
    let theta = ThetaOracle::dummy(F_X, SPLIT_06).unwrap();
    prove_core(&t.inst, &t.st, &t.f, &theta, knobs, &mut Timings::default())
}

#[test]
fn the_dummy_oracle_this_prover_commits_has_the_pinned_cm() {
    for split in [SPLIT_06, SPLIT_05] {
        for f_x in [20, 47, 63] {
            assert_eq!(ThetaOracle::dummy(f_x, split).unwrap().cm(), DUMMY_CM);
        }
    }
}

#[test]
fn an_honest_proof_is_accepted_and_deterministic() {
    let t = toy(false, None, 8);
    assert_eq!((t.inst.m(), t.inst.m_ex(), t.inst.s, t.inst.layout.k), (2 + N_PAIRS, 3, 8, 13));
    t.inst.assert_parameters().unwrap();
    let o = run(&t, &Knobs::default()).unwrap();
    assert!(o.true_s > 0, "the squares' rounding gives a nonzero honest error");
    assert_eq!(o.exact_nonzero.0, 0);
    assert_eq!(o.proof.s, o.true_s);
    assert_eq!((o.proof.sc1.len(), o.proof.sc2.len()), (8, 13));
    assert_eq!((o.proof.stage.red_theta.len(), o.proof.stage.red_w.len(), o.proof.stage.prod_sc.len()), (12, 9, 0));
    assert!(o.proof.stage.factors.is_empty());
    verify(&t.inst, &t.st, &o.proof).unwrap();
    let bytes = o.proof.to_bytes();
    let back = Proof::from_bytes(&bytes).unwrap();
    assert_eq!(back, o.proof);
    assert_eq!(back.to_bytes(), bytes);
    assert_eq!(run(&t, &Knobs::default()).unwrap().proof.to_bytes(), bytes);
    assert!(Proof::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(Proof::from_bytes(&longer).is_err());
    // ε is checked exactly on the integers: S ≤ ε²·G² passes, S + 1 does not.
    let mut tight = toy(false, None, 8);
    let g = Integer::from(1) << (2 * tight.inst.par.grids.row_bits());
    let root = Integer::from(o.true_s.sqrt_ref());
    tight.inst.par.eps = Rational::from((root.clone() + 1u32, g.clone()));
    assert!(tight.inst.eps_ok(&o.true_s));
    let top = (root + 1u32).square();
    assert!(tight.inst.eps_ok(&top));
    assert!(!tight.inst.eps_ok(&(top + 1u32)));
    assert!(!tight.inst.eps_ok(&Integer::from(-1)));
}

/// The exactness test in miniature: one grid unit on a value of an exact row, with
/// `‖E‖₂ ≤ ε` still true. The honest prover aborts, naming the first row; a prover that does not
/// abort is rejected by the verifier; the same witness is accepted when the same rows are
/// approximate.
#[test]
fn one_grid_unit_on_an_exact_row_is_rejected() {
    // (witness position, the first exact row it breaks): b breaks the Boolean row (0), w2 the
    // product row (1), nb the linear row (2).
    for (pos, first_row) in [(B, 0usize), (W2, 1), (NB, 2)] {
        for units in [1i128, -1] {
            let bad = toy(false, Some((pos as usize, units)), 8);
            let e = run(&bad, &Knobs::default()).err().expect("the honest prover aborts");
            assert!(e.starts_with(&format!("exactness: exact row {first_row} ")), "{e}");
            let o = run(&bad, &Knobs { no_exact_abort: true, ..Knobs::default() }).unwrap();
            assert!(o.exact_nonzero.0 >= 1 && o.exact_nonzero.1[0] == first_row);
            assert!(bad.inst.eps_ok(&o.true_s), "the approximate rows still pass ε");
            let r = verify(&bad.inst, &bad.st, &o.proof).unwrap_err();
            assert!(r.starts_with("sum-check 1: final check"), "{r}");
            // The same witness with every row approximate.
            let lax = toy(true, Some((pos as usize, units)), 8);
            let o = run(&lax, &Knobs::default()).unwrap();
            assert!(lax.inst.eps_ok(&o.true_s));
            verify(&lax.inst, &lax.st, &o.proof).unwrap();
        }
    }
    // The two structures are bound: a proof for the all-approximate split does not verify for the
    // hybrid one, although the honest witness satisfies both.
    let (hyb, lax) = (toy(false, None, 8), toy(true, None, 8));
    assert_ne!(hyb.inst.digest(&hyb.st), lax.inst.digest(&lax.st));
    let o = run(&lax, &Knobs::default()).unwrap();
    assert!(verify(&hyb.inst, &hyb.st, &o.proof).is_err());
}

#[test]
fn the_other_two_aborts_fire_in_the_encoding() {
    // A value outside its width.
    let wide = toy(false, Some((8, 1i128 << 29)), 8);
    let e = run(&wide, &Knobs::default()).err().unwrap();
    assert!(e.contains("precision error") && e.contains("position 8"), "{e}");
    // The right number of values is required (a value past n_w^used has no place).
    let mut long = toy(false, None, 8);
    long.f.push(1);
    assert!(run(&long, &Knobs::default()).is_err());
}

#[test]
fn provers_with_another_challenge_or_another_s_are_rejected() {
    let t = toy(false, None, 8);
    let honest = run(&t, &Knobs::default()).unwrap();
    for cheat in [Cheat::Tau, Cheat::Lambda, Cheat::PhiW] {
        let o = run(&t, &Knobs { cheat, ..Knobs::default() }).unwrap();
        assert_ne!(o.proof, honest.proof, "{cheat:?}");
        assert!(verify(&t.inst, &t.st, &o.proof).is_err(), "{cheat:?}");
    }
    // With the dummy weight oracle every block value is 0: the reduction on θ has the claim 0
    // and zero round polynomials for any φ, so "another φ_θ" is the honest proof.
    let o = run(&t, &Knobs { cheat: Cheat::PhiTheta, ..Knobs::default() }).unwrap();
    assert_eq!(o.proof, honest.proof);
    for s in [Integer::from(&honest.true_s + 1), Integer::new(), Integer::from(&honest.true_s * 2)] {
        let o = run(&t, &Knobs { claim_s: Some(s), ..Knobs::default() }).unwrap();
        assert!(verify(&t.inst, &t.st, &o.proof).is_err());
    }
    // Another cm: the verifier's round-1 check, before any challenge.
    let mut p = honest.proof.clone();
    p.cm[31] ^= 1;
    assert!(verify(&t.inst, &t.st, &p).unwrap_err().starts_with("round 1"));
    // A prover whose weight oracle is not the pinned one cannot start.
    let mut other = toy(false, None, 8);
    other.inst.theta.cm[0] ^= 1;
    assert!(run(&other, &Knobs::default()).err().unwrap().contains("not the one the instance pins"));
}

#[test]
fn every_tamper_of_the_hand_built_proof_is_rejected() {
    let mut t = toy(false, None, 8);
    let o = run(&t, &Knobs::default()).unwrap();
    let bytes = o.proof.to_bytes();
    let out = tamper::sweep(&mut t.inst, &t.st, &o.proof, &bytes, &tamper::Options { stride: 1, opening_flips: 60 });
    assert_eq!(out["all_rejected"], serde_json::json!(true), "{}", out["accepted_tampers"]);
    assert!(out["named_tampers"].as_u64().unwrap() > 300);
    for k in ["above (2^24·D_g + 1)", "below (−2^24·D_g − 1)", "at the bound (2^24·D_g)", "at the bound (−2^24·D_g)"] {
        assert_eq!(out["format_check"][k]["as_expected"], serde_json::json!(true), "{k}");
    }
    // The sweep restored the instance.
    verify(&t.inst, &t.st, &o.proof).unwrap();
}

#[test]
fn the_format_check_is_at_two_to_the_24() {
    for f_g in [20u32, 47, 63] {
        let b = 1i128 << (24 + f_g);
        assert!(within_r_pub(b, f_g) && within_r_pub(-b, f_g));
        assert!(!within_r_pub(b + 1, f_g) && !within_r_pub(-b - 1, f_g));
    }
    let t = toy(false, None, 8);
    let bound = 1i128 << (24 + F_X);
    for (j, kind) in [(1usize, "in"), (3, "out")] {
        for (v, ok) in [(bound, true), (-bound, true), (bound + 1, false), (-bound - 1, false)] {
            let mut st = t.st.clone();
            st.public[j] = v;
            // `in` is the instance's own: the verifier's value and the statement's
            // change together, and the format check runs on the verifier's own value.
            let mut inst = t.inst.clone();
            if kind == "in" {
                inst.in_values[1] = Some(st.public[1..3].to_vec());
            }
            let r = inst.check_statement(&st);
            assert_eq!(r.is_ok(), ok, "{kind} = {v}: {r:?}");
            if !ok {
                let e = r.unwrap_err();
                assert!(e.starts_with("format check") && e.contains("before the transcript") && e.contains(kind), "{e}");
            }
        }
    }
    // The constant, and the length.
    let mut st = t.st.clone();
    st.public[0] += 1;
    assert!(t.inst.check_statement(&st).is_err());
    st.public.pop();
    assert!(t.inst.check_statement(&st).is_err());
    // A statement file round-trips; a v1 statement file is not a v2 one.
    let mut st = t.st.clone();
    st.prompt_ids = vec![5199, 7];
    st.reply_ids = vec![13];
    assert_eq!(Statement::from_bytes(&st.to_bytes()).unwrap(), st);
    let mut v1_file = b"SBST".to_vec();
    v1_file.extend_from_slice(&1u32.to_le_bytes());
    v1_file.extend_from_slice(&0u64.to_le_bytes());
    assert!(crate::statement::Statement::public_from_bytes(&v1_file).is_ok());
    assert!(Statement::from_bytes(&v1_file).is_err());
    assert!(crate::statement::Statement::public_from_bytes(&st.to_bytes()).is_err());
}

type Change = Box<dyn Fn(&mut Instance)>;

#[test]
fn the_digest_binds_every_item() {
    let t = toy(false, None, 8);
    let base = t.inst.digest(&t.st);
    let names: Vec<&str> = t.inst.digest_items(&t.st).iter().map(|x| x.0).collect();
    assert_eq!(names.len(), 9);
    assert!(names[0].starts_with('1') && names[8].starts_with('9'));
    let differs = |i: &Instance, s: &Statement, what: &str| assert_ne!(i.digest(s), base, "{what}");
    // Item 8.
    for j in 0..4 {
        let mut s = t.st.clone();
        s.public[j] ^= 1;
        differs(&t.inst, &s, "a public value");
    }
    let mut s = t.st.clone();
    s.prompt_ids.push(0);
    differs(&t.inst, &s, "a prompt id");
    let mut s2 = t.st.clone();
    s2.reply_ids.push(0);
    differs(&t.inst, &s2, "a reply id");
    assert_ne!(t.inst.digest(&s), t.inst.digest(&s2), "an id of the prompt is not an id of the reply");
    // Items 6, 7, 9 and the segments of item 8, one field at a time.
    let cases: Vec<(&str, Change)> = vec![
        ("k", Box::new(|i| i.layout.k += 1)),
        ("c*_θ", Box::new(|i| i.layout.theta.c_star += 1)),
        ("k_θ", Box::new(|i| i.layout.theta.k += 1)),
        ("n_θ^used", Box::new(|i| i.layout.theta.n_used -= 1)),
        ("c*_w", Box::new(|i| i.layout.w.c_star += 1)),
        ("k_w", Box::new(|i| i.layout.w.k += 1)),
        ("n_w^used", Box::new(|i| i.layout.w.n_used -= 1)),
        ("c_one", Box::new(|i| i.layout.c_one += 1)),
        ("F_x", Box::new(|i| i.par.grids.f_x += 1)),
        ("F_θ", Box::new(|i| i.par.grids.f_theta += 1)),
        ("F_c", Box::new(|i| i.par.grids.f_c += 1)),
        ("b_w", Box::new(|i| i.w.b += 1)),
        ("b_θ", Box::new(|i| i.theta.params.b += 1)),
        ("ε", Box::new(|i| i.par.eps *= 2)),
        ("cm", Box::new(|i| i.theta.cm[5] ^= 1)),
        ("a segment's kind", Box::new(|i| i.pubsegs[1].kind = PubKind::Out)),
        ("a segment's column", Box::new(|i| i.pubsegs[2].col0 += 1)),
    ];
    for (what, change) in cases {
        let mut u = toy(false, None, 8);
        change(&mut u.inst);
        differs(&u.inst, &t.st, what);
    }
    // Item 1: each matrix, by one numerator, one column, its label and its width.
    for i in 0..6 {
        let mut u = toy(false, None, 8);
        let st = if i < 3 { &mut u.inst.approx } else { &mut u.inst.exact };
        let mat = match i % 3 {
            0 => &mut st.a,
            1 => &mut st.b,
            _ => &mut st.c,
        };
        mat.vals[0] += 1;
        let d1 = mat.digest(MATRIX_LABELS[i], 1 << 13);
        mat.vals[0] -= 1;
        mat.cols[0] += 1;
        let d2 = mat.digest(MATRIX_LABELS[i], 1 << 13);
        mat.cols[0] -= 1;
        assert_eq!(mat.digest(MATRIX_LABELS[i], 1 << 13), t.inst.mat_digests[i]);
        assert!(d1 != t.inst.mat_digests[i] && d2 != t.inst.mat_digests[i] && d1 != d2);
        assert_ne!(mat.digest(MATRIX_LABELS[(i + 1) % 6], 1 << 13), t.inst.mat_digests[i], "the label");
        assert_ne!(mat.digest(MATRIX_LABELS[i], 1 << 14), t.inst.mat_digests[i], "the width");
        u.inst.mat_digests[i] = d1;
        differs(&u.inst, &t.st, "a matrix");
    }
    // The parameter bytes: Π_IOR's v2 fields, then the weight block, then the witness block.
    let pb = t.inst.params_bytes();
    let head = crate::pcs::framed(&["params-v2", "hash=sha256", "rounds=coefficients", "n_x=2^96", "batching=independent", "rpub=2^24"]);
    assert!(pb.starts_with(&head));
    let (tb, wb) = (t.inst.theta.params.bytes(), t.inst.w.bytes());
    assert_eq!(&pb[head.len()..], [tb.clone(), wb.clone()].concat().as_slice());
    assert!(tb.starts_with(&crate::pcs::framed(&["bitz-v2", "oracle=theta"])) && wb.starts_with(&crate::pcs::framed(&["bitz-v2", "oracle=w"])));
    assert_ne!(pb, crate::statement::params_bytes(&wb));
}

/// A canonical matrix does not depend on the order of its entries, on split duplicates or on
/// explicit zeros.
#[test]
fn sparse_matrices_are_canonical() {
    let e = vec![(0u32, 3u32, 5i128), (2, 1, -7), (0, 1, 9), (2, 4, 1)];
    let a = Csr::from_entries(4, e.clone()).unwrap();
    assert_eq!((a.row_ptr.clone(), a.cols.clone(), a.vals.clone()), (vec![0, 2, 2, 4, 4], vec![1, 3, 1, 4], vec![9, 5, -7, 1]));
    let mut messy = e.clone();
    messy.reverse();
    messy[0].2 -= 4;
    messy.push((2, 4, 4));
    messy.push((3, 0, 6));
    messy.push((3, 0, -6));
    messy.push((1, 2, 0));
    let b = Csr::from_entries(4, messy).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.digest("A", 8), b.digest("A", 8));
    assert_eq!(a.max_abs(), 9);
    assert!(Csr::from_entries(2, e).is_err(), "an entry past the last row");
}

#[test]
fn class_files_must_cover_the_rows_in_order() {
    assert_eq!(parse_classes("# c\n# d\n0 2 a\n2 1 e\n3 3 a\n", 6).unwrap(), vec![0, 0, 1, 0, 0, 0]);
    for bad in ["0 2 a\n3 3 a\n", "0 2 a\n2 5 e\n", "0 2 a\n", "2 4 a\n", "0 2 x\n2 4 a\n", "0 0 a\n0 6 a\n", "0 6 a extra\n", "0 6\n"] {
        assert!(parse_classes(bad, 6).is_err(), "{bad:?}");
    }
}

#[test]
fn the_layout_of_an_export_is_the_first_fit() {
    // softmax-32x32, layernorm-32x768 and gelu-32x3072: (pub_len, wit_len).
    for (pub_len, wit_len, k_w, c_theta, k) in [(2049u64, 10304u64, 14usize, 1u64, 15usize), (49153, 73856, 17, 13, 18), (196609, 1769472, 21, 49, 22)] {
        let l = Layout::first_fit(pub_len, (12, 4096), (k_w, wit_len));
        assert_eq!((l.theta.c_star, l.w.c_star, l.k, l.c_one), (c_theta, 1, k, 0));
        assert!(l.theta.cols().start >= pub_len && l.theta.cols().end <= l.w.cols().start);
    }
    // A witness block smaller than the weight block goes first.
    let l = Layout::first_fit(4, (12, 4096), (9, 300));
    assert_eq!((l.w.c_star, l.theta.c_star, l.k), (1, 1, 13));
}

#[test]
fn assert_parameters_refuses_what_v2_excludes() {
    let ok = toy(false, None, 8);
    ok.inst.assert_parameters().unwrap();
    let cases: Vec<(&str, Change)> = vec![
        ("N_X", Box::new(|i| i.max_abs = (1u128 << 96) + 1)),
        ("F_c", Box::new(|i| i.par.grids.f_c = 104)),
        ("ε", Box::new(|i| i.par.eps = Rational::from(0))),
        ("s", Box::new(|i| i.s = 7)),
        ("overlap", Box::new(|i| i.layout.theta.c_star = 0)),
        ("block outside", Box::new(|i| i.layout.theta.c_star = 2)),
        ("segment in a block", Box::new(|i| i.pubsegs[2].col0 = 600)),
        ("segments overlap", Box::new(|i| i.pubsegs[2].col0 = 2)),
        ("c_one", Box::new(|i| i.layout.c_one = 1)),
        ("no constant", Box::new(|i| i.pubsegs[0].kind = PubKind::In)),
        ("unused position read", Box::new(|i| i.layout.w.n_used = 100)),
        ("grid", Box::new(|i| i.par.grids.f_x = 21)),
        (
            "a dummy wider than F_θ + 25",
            Box::new(|i| {
                i.theta.params = typed::Params::new(Oracle::Theta, 46, 4096, 12, 20, SPLIT_06).unwrap();
            }),
        ),
    ];
    for (what, change) in cases {
        let mut t = toy(false, None, 8);
        change(&mut t.inst);
        assert!(t.inst.assert_parameters().is_err(), "{what}");
    }
    // r_0 ≤ 58: b_w = F_x + 60 is refused, F_x + 59 is the limit.
    for (b_w, ok) in [(F_X + 59, true), (F_X + 60, false)] {
        let mut t = toy(false, None, 8);
        t.inst.par.b_w = b_w;
        t.inst.w = typed::Params::new(Oracle::W, b_w, t.inst.w.n_used, t.inst.w.k, F_X, SPLIT_06).unwrap();
        assert_eq!(t.inst.assert_parameters().is_ok(), ok, "b_w = {b_w}");
    }
}

#[test]
fn the_budget_is_the_table_of_v2_section_6() {
    // docs/PROTOCOL.md §6.8: at r_0 = 24 the floor is ⌊(640 + 4F_g)/127⌋: 7 at F_g = 63, 6 at 47 and 39.
    assert_eq!((budget::t_floor(63, 24), budget::t_floor(47, 24), budget::t_floor(39, 24)), (7, 6, 6));
    assert!((budget::log2_inv_p() + 119.80).abs() < 0.01);
    let t = toy(false, None, 8);
    let rows = budget::check(&t.inst).unwrap();
    let get = |name: &str| rows.iter().find(|r| r.round.starts_with(name)).unwrap_or_else(|| panic!("{name}"));
    assert_eq!(get("Π_IOR sum-check 1").count, 8);
    assert_eq!(get("Π_IOR sum-check 2").count, 13);
    assert_eq!(get("Π_prod claim reduction").count, 12 + 9);
    assert!((get("Π_IOR zero-check").log2_error - (9f64.log2() - 127.0)).abs() < 1e-9);
    assert!((get("Π_IOR q ← P").log2_error - (5f64.log2() + budget::log2_inv_p())).abs() < 1e-9, "t = 5 at F_g = 20");
    assert!(rows.iter().any(|r| r.round.starts_with("θ opening")) && rows.iter().any(|r| r.round.starts_with("w opening")));
    assert!(rows.iter().all(|r| r.after_grinding() <= -100.0));
    assert!(rows.iter().filter(|r| r.round.starts_with("Π_")).all(|r| r.grinding == 0 && r.after_grinding() < -116.0), "no IOR round is ground");
    assert!(!rows.iter().any(|r| r.round.contains("product sum-check")), "κ = 0");
}

/// `serialize(params)` and `H(instance)` byte for byte, against values computed independently in
/// Python from the written encoding on this
/// file's hand-built instance.
#[test]
fn the_digest_and_the_parameter_bytes_match_the_python_reference() {
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let t = toy(false, None, 8);
    assert_eq!(hex(&t.inst.mat_digests[0]), "49be45adf896fa9dad044ff88769e0968b4ec2ba57647c18f9bce33ebd71de1f");
    assert_eq!(hex(&t.inst.digest(&t.st)), "cba553966ed33dca2bb9210a28be20b2533cb67954f8fd49de6ab2eb24130d5e");
    let pb = t.inst.params_bytes();
    assert_eq!(pb.len(), 447);
    // The transcript crate's framed hash of the one field: SHA-256(len as u64 ‖ bytes).
    assert_eq!(hex(&transcript::hash_frames(&[&pb])), "c9b569ad92083297248b06bb3e05a7c91b84fd917e9dfb1c1e5535d7942074ce");
}

/// Domain separation: a v1 proof is not a v2 proof, nor the reverse, at the decoder already; and
/// the two transcripts start from different states for the same parameters and instance.
#[test]
fn v1_and_v2_do_not_read_each_other() {
    let t = toy(false, None, 8);
    let o = run(&t, &Knobs::default()).unwrap();
    let v2_bytes = o.proof.to_bytes();
    assert!(crate::proof::Proof::from_bytes(&v2_bytes).is_err());
    let v1 = crate::proof::Proof {
        commitment: vec![1; 32],
        s: Integer::from(5),
        sc1: vec![vec![1, 2, 3, 4, 5]],
        v: [1, 2, 3],
        sc2: vec![vec![1, 2, 3]],
        fin: [1, 2, 3, 4, 5],
        opening: vec![0; 64],
    };
    assert!(Proof::from_bytes(&v1.to_bytes()).is_err());
    let (pb, dg) = (t.inst.params_bytes(), t.inst.digest(&t.st));
    assert_ne!(Transcript::new(&pb, &dg).state(), Transcript::new_with_domain(DOMAIN_V2, &pb, &dg).state());
}
