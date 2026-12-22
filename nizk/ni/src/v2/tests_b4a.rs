//! Tests of the lean prover: every restructured function of [`super::lean`] against
//! the reference it replaces, element for element (in the style of `tests_v5.rs`), on random inputs
//! and on the hand-built instances (the plain one, both forms; the margin block's, both forms; the
//! attention instance in all 20 of its forms); then whole proofs with the switch on (`J = 0…3`,
//! the instance borrowed and owned) against the switch off: the same bytes, accepted.
//!
//! The ignored test `lean_stages_on_an_export` runs the same element-by-element checks on an
//! instance directory (`B4A_EXPORT=<dir>`, e.g. GPT-2 seq-2's), through the queue.

use ff::{FieldElem as Fe, FieldMont};
use transcript::Transcript;

use super::fast;
use super::instance::{Instance, Statement};
use super::lean;
use super::oracle::ThetaOracle;
use super::prover::{Cheat, CoreOutput, Knobs, prove_core, prove_core_owned};
use super::sumcheck::{self, EqSplit, bind, bind_in_place, eq_prefix};
use super::tests_v3::{Opts, toy3};
use super::verifier::verify;
use crate::Timings;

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

/// `(instance, statement, witness, weights, name)` of every hand-built instance.
fn instances() -> Vec<(Instance, Statement, Vec<i128>, Vec<i128>, String)> {
    let mut out = vec![];
    for a6 in [false, true] {
        let mut o = Opts::default();
        o.a6_rows = a6;
        let t = toy3(o);
        out.push((t.inst, t.st, t.f, t.t, format!("hand-built, a6 = {a6}")));
    }
    for (i, (inst, st, f, t)) in super::tests_v6::b4a_margin_toys().into_iter().enumerate() {
        out.push((inst, st, f, t, format!("margin block, a6 = {}", i == 1)));
    }
    for (i, (inst, st, f, t)) in super::tests_b1::b4a_attention_forms().into_iter().enumerate() {
        out.push((inst, st, f, t, format!("attention form {i}")));
    }
    out
}

/// `bind_in_place` against `bind`: every length up to 2,100 and some larger ones.
#[test]
fn binding_in_place_equals_bind() {
    let m = mont();
    let mut rng = Rng(0x243f6a8885a308d3);
    let mut lens: Vec<usize> = (0..=2100).collect();
    lens.extend([4095, 4096, 4097, 65_535, 65_537, 300_001]);
    for len in lens {
        let v = rng.fes(&m, len);
        let r = rng.fe(&m);
        let mut a = v.clone();
        bind(&mut a, r, &m);
        let mut b = v;
        bind_in_place(&mut b, r, &m);
        assert_eq!(a, b, "length {len}");
    }
}

/// `EqSplit` against `eq_prefix`.
#[test]
fn the_split_eq_table_equals_eq_prefix() {
    let m = mont();
    let mut rng = Rng(0x13198a2e03707344);
    for case in 0..200 {
        let k = rng.below(15) as usize;
        let n = rng.below((1u64 << k) + 1) as usize;
        let pt = rng.fes(&m, k);
        let full = eq_prefix(&m, &pt, n);
        let s = EqSplit::new(&m, &pt, n);
        for (i, e) in full.iter().enumerate() {
            assert_eq!(s.at(&m, i), *e, "case {case}: k = {k}, n = {n}, i = {i}");
        }
    }
}

/// The reduction on prefixes (`lean::PrefixPair`) against `fast::FusedPair` on the tables padded to
/// `2^k`: random prefixes of every parity, an `eq` claim first or not (and a second one), the same
/// round polynomials, challenges and finals.
#[test]
fn the_prefix_reduction_equals_the_fused_one() {
    let m = mont();
    let q = m.modulus();
    let mut rng = Rng(0xa4093822299f31d0);
    for case in 0..400u64 {
        let k = rng.below(13) as usize;
        let n = 1 + rng.below(1u64 << k) as usize;
        let mut z = rng.fes(&m, n);
        let zs = rng.below(n as u64) as usize;
        for x in z.iter_mut().skip(zs).take(rng.below(n as u64) as usize) {
            *x = m.zero();
        }
        // V = Σ φ_c·eq(β_c, ·) + a part on the prefix only.
        let neq = rng.below(3) as usize;
        let tails: Vec<(Fe, Vec<Fe>)> = (0..neq).map(|_| (rng.fe(&m), rng.fes(&m, k))).collect();
        let extra = rng.fes(&m, n);
        let full = |len: usize| -> Vec<Fe> {
            let mut v = vec![m.zero(); len];
            for (c, pt) in &tails {
                for (x, e) in v.iter_mut().zip(eq_prefix(&m, pt, len)) {
                    *x = m.add(*x, m.mul(*c, e));
                }
            }
            for (x, e) in v.iter_mut().zip(&extra) {
                *x = m.add(*x, *e);
            }
            v
        };
        let claim = rng.fe(&m);
        let mut tr1 = Transcript::new(b"t4a", &[case as u8; 32]);
        let mut tr2 = tr1.clone();
        let mut p1 = fast::FusedPair::new(&m, z.clone(), full(1 << k), k);
        let r1 = sumcheck::prove(&mut p1, &m, q, &mut tr1, "red/w/sc", claim);
        let mut p2 = lean::PrefixPair::new(z, full(n), tails, k);
        let r2 = sumcheck::prove(&mut p2, &m, q, &mut tr2, "red/w/sc", claim);
        assert_eq!(r1, r2, "case {case}: k = {k}, n = {n}");
        assert_eq!(p1.finals(&m), p2.finals(&m), "case {case}: finals");
    }
}

/// The `J`-pass zero-check against `ZeroCheckPoly` from round 0 on random structures: every `J`
/// from 0 to `s`.
#[test]
fn the_j_pass_zero_check_equals_the_resident_one_on_random_structures() {
    let n = lean::check_random_zero_checks(0x452821e638d01377, 60);
    eprintln!("B4a: the J-pass zero-check equals ZeroCheckPoly in {n} (structure, J) cases");
    assert!(n >= 60 * 2);
}

/// Every stage of the lean prover against its reference, element for element, on every hand-built
/// instance: the integer pass, `z` in blocks, the row values, sum-check 1 at `J = 0…3`, the column
/// table and sum-check 2 at three segment sizes, the final claims, `y_w`, both reductions.
#[test]
fn every_stage_equals_its_reference_on_the_hand_built_instances() {
    for (k, (inst, st, f, t, name)) in instances().into_iter().enumerate() {
        inst.assert_parameters().unwrap_or_else(|e| panic!("{name}: {e}"));
        let theta = ThetaOracle::memory(&inst.theta.params, t).unwrap();
        let js: Vec<usize> = (0..=inst.s.min(3)).collect();
        let line = lean::check_stages(&inst, &st, &f, &theta, &js, k as u64 + 1);
        eprintln!("B4a stages, {name}: {line}");
    }
}

fn prove_with(inst: &Instance, st: &Statement, f: &[i128], t: &[i128], lean_j: Option<usize>, owned: bool, knobs: &Knobs) -> Result<CoreOutput, String> {
    let theta = ThetaOracle::memory(&inst.theta.params, t.to_vec()).unwrap();
    lean::set_override(Some(lean_j));
    let r = if owned {
        let mut i = inst.clone();
        prove_core_owned(&mut i, st, f.to_vec(), &theta, knobs, &mut Timings::default())
    } else {
        prove_core(inst, st, f, &theta, knobs, &mut Timings::default())
    };
    lean::set_override(None);
    r
}

/// Whole proofs: the switch on at `J = 0, 1, 2, 3`, with the instance and the witness borrowed
/// and owned, gives the bytes of the switch off; every proof is accepted; `S`, `max |e|`, the
/// product digest and the exact rows' report are the same. With `--claim-s` and `--no-exact-abort`
/// too.
#[test]
fn the_lean_prover_gives_the_same_proof_bytes() {
    let mut n = 0;
    for (inst, st, f, t, name) in instances() {
        let off = prove_with(&inst, &st, &f, &t, None, false, &Knobs::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
        verify(&inst, &st, &off.proof).unwrap_or_else(|e| panic!("{name}: {e}"));
        let bytes = off.proof.to_bytes();
        for j in 0..=3 {
            for owned in [false, true] {
                let on = prove_with(&inst, &st, &f, &t, Some(j), owned, &Knobs::default()).unwrap_or_else(|e| panic!("{name}, J = {j}, owned = {owned}: {e}"));
                assert!(on.proof.to_bytes() == bytes, "{name}, J = {j}, owned = {owned}: the proof bytes differ");
                assert_eq!((&on.true_s, &on.max_e, on.q, &on.exact_nonzero, on.product_digest), (&off.true_s, &off.max_e, off.q, &off.exact_nonzero, off.product_digest), "{name}, J = {j}");
                assert!(on.notes.iter().any(|x| x.starts_with("lean stages ")), "{name}: the stage record");
                n += 1;
            }
        }
    }
    // The test knobs the lean prover keeps: another claimed S (rejected by the verifier), and the
    // exactness abort switched off on a witness whose exact row fails.
    let t3 = toy3(Opts::default());
    let s2 = rug::Integer::from(12345);
    let k = Knobs { claim_s: Some(s2), ..Knobs::default() };
    let a = prove_with(&t3.inst, &t3.st, &t3.f, &t3.t, None, false, &k).unwrap();
    let b = prove_with(&t3.inst, &t3.st, &t3.f, &t3.t, Some(1), true, &k).unwrap();
    assert!(a.proof.to_bytes() == b.proof.to_bytes(), "--claim-s");
    assert!(verify(&t3.inst, &t3.st, &b.proof).is_err());
    let mut f = t3.f.clone();
    let x = (0..f.len()).find(|x| { let mut g = t3.f.clone(); g[*x] += 1; prove_with(&t3.inst, &t3.st, &g, &t3.t, None, false, &Knobs::default()).is_err_and(|e| e.starts_with("exactness")) }).expect("a witness position that an exact row reads");
    f[x] += 1;
    let e1 = prove_with(&t3.inst, &t3.st, &f, &t3.t, None, false, &Knobs::default()).err().expect("an error");
    let e2 = prove_with(&t3.inst, &t3.st, &f, &t3.t, Some(2), true, &Knobs::default()).err().expect("an error");
    assert_eq!(e1, e2, "the exactness abort names the same row");
    let k = Knobs { no_exact_abort: true, ..Knobs::default() };
    let a = prove_with(&t3.inst, &t3.st, &f, &t3.t, None, false, &k).unwrap();
    let b = prove_with(&t3.inst, &t3.st, &f, &t3.t, Some(2), true, &k).unwrap();
    assert!(a.proof.to_bytes() == b.proof.to_bytes(), "--no-exact-abort");
    assert_eq!(a.exact_nonzero, b.exact_nonzero);
    // A test prover is refused with the switch on.
    let k = Knobs { cheat: Cheat::Tau, ..Knobs::default() };
    let e = prove_with(&t3.inst, &t3.st, &t3.f, &t3.t, Some(1), false, &k).err().expect("an error");
    assert!(e.contains("BITZ_LEAN"), "{e}");
    eprintln!("B4a: {n} lean proofs equal the default ones byte for byte");
}

/// The reference paths (`--reference-paths`) with the switch on give the same bytes too.
#[test]
fn the_lean_prover_with_the_reference_paths_gives_the_same_bytes() {
    let t = toy3(Opts::default());
    let a = prove_with(&t.inst, &t.st, &t.f, &t.t, None, false, &Knobs::default()).unwrap();
    fast::set_reference(true);
    let b = prove_with(&t.inst, &t.st, &t.f, &t.t, Some(1), true, &Knobs::default());
    fast::set_reference(false);
    assert!(a.proof.to_bytes() == b.unwrap().proof.to_bytes());
}

/// The element-by-element checks on an instance directory: `B4A_EXPORT=<dir>` (the directory of
/// `instance.json`, e.g. `<export>/gpt2-seq-2/F47`), `B4A_J=0,1,2` (default).
#[test]
#[ignore]
fn lean_stages_on_an_export() {
    let dir = std::path::PathBuf::from(std::env::var("B4A_EXPORT").expect("B4A_EXPORT=<instance directory>"));
    let js: Vec<usize> = std::env::var("B4A_J").unwrap_or("0,1,2".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let t = std::time::Instant::now();
    let l = super::format::load(&dir).unwrap();
    let (st, f) = super::format::prover_inputs(&dir, &l, None, None).unwrap();
    let theta = super::format::theta_oracle(&dir, &l).unwrap();
    let load = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let line = lean::check_stages(&l.instance, &st, &f, &theta, &js, 7);
    println!("B4A_EXPORT {}: {line} (load {load:.1} s, checks {:.1} s)", dir.display(), t.elapsed().as_secs_f64());
}
