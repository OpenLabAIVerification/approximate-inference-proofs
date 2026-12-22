//! The switch, and the three modes on whole openings: the standalone Π_iopp (the ring
//! switch's factored prover, then Ligerito) and v2's typed openings of `θ` and `w`, honest and
//! tampered (a bit flipped at many places of the serialized proof, and the typed tests' cheats).
//! Every verdict and message must be the same in the three modes, and `compare` must find every
//! value equal.

use super::*;
use crate::fq::Fq;
use crate::testrng::Rng;
use crate::typed::{self, Cheat, Oracle, Params, SPLIT_05, SPLIT_06};

#[test]
fn the_switch_parses_and_the_override_is_restored() {
    assert_eq!(Mode::parse(""), Ok(Some(Mode::Lean)), "empty is the default, the lean verifier");
    assert_eq!(Mode::parse("0"), Ok(None));
    assert_eq!(Mode::parse("1"), Ok(Some(Mode::Lean)));
    assert_eq!(Mode::parse("compare"), Ok(Some(Mode::Compare)));
    for bad in ["2", "yes", "true", "lean", " 1", "Compare"] {
        assert!(Mode::parse(bad).unwrap_err().contains("BITZ_VERIFY_LEAN"), "{bad}");
    }
    let outside = Mode::current();
    with_mode(Some(Mode::Lean), || {
        assert_eq!(Mode::current(), Ok(Some(Mode::Lean)));
        with_mode(None, || assert_eq!(Mode::current(), Ok(None)));
        assert_eq!(Mode::current(), Ok(Some(Mode::Lean)));
        // An unwind from inside (resume_unwind: no panic message in the test log).
        let r = std::panic::catch_unwind(|| with_mode(Some(Mode::Compare), || -> () { std::panic::resume_unwind(Box::new("inside")) }));
        assert!(r.is_err());
        assert_eq!(Mode::current(), Ok(Some(Mode::Lean)), "restored after a panic");
    });
    assert_eq!(Mode::current(), outside);
}

/// A standalone Π_iopp: `τ[128j + v] = w[j]·eq(v, a)` (Π_BitZ's form), the factored ring switch,
/// Ligerito on `t′` with `w0 = eq(r′, ·)`.
struct Iopp {
    l: usize,
    tau: Vec<K>,
    theta: K,
    p: ligerito::Params,
    tw: Twiddles,
    root: Digest,
    rs: ringswitch::Proof,
    lig: ligerito::Proof,
}

fn iopp(rng: &mut Rng, l: usize) -> Iopp {
    let n_prime = l - ringswitch::KAPPA;
    let (w, a, t_prime) = (rng.ks(1 << n_prime), rng.ks(ringswitch::KAPPA), rng.ks(1 << n_prime));
    let ea = eq_table(&a);
    let tau: Vec<K> = (0..1usize << l).map(|p| w[p >> 7] * ea[p & 127]).collect();
    let g: Vec<K> = (0..1usize << l).map(|p| K(crate::util::bit(&t_prime, p) as u128)).collect();
    let theta = dot(&tau, &g);
    let p = ligerito::Params::compact_shape(n_prime);
    let tw = p.twiddles();
    let (root, state) = ligerito::commit(&p, &tw, &t_prime);
    let mut tr = start(&root);
    let (rs, rso) = ringswitch::prove_factored(&w, &a, &t_prime, &mut tr);
    let lig = ligerito::prove(&p, &tw, &state, &t_prime, &rso.w0, &mut tr);
    Iopp { l, tau, theta, p, tw, root, rs, lig }
}

fn start(root: &Digest) -> Transcript {
    let mut t = Transcript::new(b"iopp-test", &[9; 32]);
    t.absorb("root", root);
    t
}

/// The three modes on one standalone opening: the same result, and `compare` finds every value it
/// checks equal. Returns the result and `compare`'s report.
fn three(x: &Iopp, theta: K, rs: &ringswitch::Proof, lig: &ligerito::Proof) -> (Result<(), String>, Report) {
    let tau = x.tau.clone();
    let tau_at = move |r: &[K]| crate::util::mle(&tau, r);
    let full = verify_full(x.l, theta, &tau_at, rs, &x.p, &x.tw, &x.root, lig, &mut start(&x.root));
    let lean = verify_lean(x.l, theta, &tau_at, rs, &x.p, &x.tw, &x.root, lig, &mut start(&x.root));
    let (cmp, rep) = compare(x.l, theta, &tau_at, rs, &x.p, &x.tw, &x.root, lig, &mut start(&x.root));
    assert_eq!(full, lean, "full against lean");
    assert_eq!(full, cmp, "full against compare's lean path");
    assert!(rep.differ.is_empty(), "compare: {}", rep.line());
    // The dispatcher in compare mode gives the same result when nothing differs.
    let via = verify(Mode::Compare, "test", x.l, theta, &tau_at, rs, &x.p, &x.tw, &x.root, lig, &mut start(&x.root));
    assert_eq!(via, full);
    (full, rep)
}

#[test]
fn compare_finds_every_value_equal_on_standalone_openings_honest_and_tampered() {
    let mut rng = Rng(95);
    let mut tampered = 0;
    for l in [8usize, 11, 15, 19, 21] {
        let x = iopp(&mut rng, l);
        let (res, rep) = three(&x, x.theta, &x.rs, &x.lig);
        assert_eq!(res, Ok(()), "L = {l}");
        // Every value compare checks was reached: the verdict, the transcript, e^row, c (twice),
        // w′_0 and w′_r.
        assert_eq!(rep.same.len(), 7, "L = {l}: {}", rep.line());
        eprintln!("B3.4 compare, L = {l}: {}", rep.line());
        // Tampers aimed at the values computed differently, and others.
        let mut cases: Vec<(K, ringswitch::Proof, ligerito::Proof)> = Vec::new();
        let mut rs = x.rs.clone();
        rs.s_prime += K::ONE; // the claimed evaluation (R5)
        cases.push((x.theta, rs, x.lig.clone()));
        let mut rs = x.rs.clone();
        rs.shat[9].0 ^= 1 << 40; // a column of ŝ (R3)
        cases.push((x.theta, rs, x.lig.clone()));
        if !x.rs.sc.is_empty() {
            let mut rs = x.rs.clone();
            let j = x.rs.sc.len() - 1;
            rs.sc[j][2] += K::ONE; // the last round of (R4), into (R5)
            cases.push((x.theta, rs, x.lig.clone()));
        }
        cases.push((x.theta + K::ONE, x.rs.clone(), x.lig.clone()));
        let mut lig = x.lig.clone();
        lig.f_fin[0] += K::ONE; // the folded vector (C4)
        cases.push((x.theta, x.rs.clone(), lig));
        let mut lig = x.lig.clone();
        lig.openings[0].rows[0][1] += K::ONE; // an opened row of U_0
        cases.push((x.theta, x.rs.clone(), lig));
        if !x.lig.v.is_empty() {
            let mut lig = x.lig.clone();
            lig.v[0][3] += K::ONE; // a folded value v_0
            cases.push((x.theta, x.rs.clone(), lig));
        }
        let mut lig = x.lig.clone();
        lig.sumchecks[0].polys[0][0] += K::ONE; // level 0's first round (C1), whose weights are w′_0
        cases.push((x.theta, x.rs.clone(), lig));
        for (theta, rs, lig) in &cases {
            assert!(three(&x, *theta, rs, lig).0.is_err(), "L = {l}: a tamper accepted");
        }
        tampered += cases.len();
    }
    eprintln!("B3.4 compare: {tampered} tampered standalone openings, each rejected alike in the three modes");
}

// ---------------------------------------------------------------------------- typed openings

fn q_of(seed: u8) -> u128 {
    Transcript::new(b"q", &[seed; 32]).challenge_prime_p("q")
}

/// `(n_used, b, k, split)`: shapes of the typed tests (one used slot, empty slots, b_w = 72, b = 128).
const SHAPES: [(u64, u32, usize, typed::Split); 5] =
    [(1000, 37, 10, SPLIT_06), (200, 100, 8, SPLIT_06), (1000, 37, 12, SPLIT_05), (777, 72, 10, SPLIT_06), (500, 128, 9, SPLIT_06)];

struct Typed {
    p: Params,
    tw: Twiddles,
    root: Digest,
    c: typed::Committed,
    q: u128,
    rho: Vec<u128>,
    mu: u128,
    proof: crate::pcs::Proof,
}

fn typed_run(shape: usize, oracle: Oracle, seed: u64) -> Typed {
    let (n, b, k, s) = SHAPES[shape];
    let p = Params::new(oracle, b, n, k, 47, s).unwrap();
    let mut rng = Rng(seed);
    let tw = p.lig.twiddles();
    let mut f = vec![0i128; 1 << p.k];
    for v in f.iter_mut().take(p.n_used as usize) {
        let r = rng.k().0 as i128;
        *v = if p.b == 128 { r } else { r >> (128 - p.b) };
    }
    let half = 1i128 << (p.b - 1);
    let fp: Vec<u128> = (0..p.used_len()).map(|x| (f.get(x).copied().unwrap_or(0) + half) as u128).collect();
    let (root, c) = typed::commit(&p, &tw, typed::pack_signed(&p, &f).unwrap());
    let q = q_of(seed as u8);
    let rho: Vec<u128> = (0..p.k).map(|_| rng.k().0 % q).collect();
    let mu = typed::claim(&p, &Fq::new(q), &rho, |x| fp[x]);
    let proof = typed::prove(&p, &tw, &c.t_prime, &c.state, q, &rho, &mut tstart(&root));
    Typed { p, tw, root, c, q, rho, mu, proof }
}

fn tstart(root: &Digest) -> Transcript {
    let mut t = Transcript::new_with_domain(transcript::DOMAIN_V2, b"iopp-typed", &[3u8; 32]);
    t.absorb("ior/commitment", root);
    t
}

/// `typed::verify` in the three modes (selected by [`with_mode`]); all three must agree.
fn typed_three(r: &Typed, mu: u128, proof: &crate::pcs::Proof) -> Result<(), String> {
    let v = || typed::verify(&r.p, &r.tw, &r.root, r.q, mu, &r.rho, proof, &mut tstart(&r.root));
    let full = with_mode(None, v);
    let lean = with_mode(Some(Mode::Lean), v);
    let cmp = with_mode(Some(Mode::Compare), v);
    assert_eq!(full, lean, "typed: full against lean");
    assert_eq!(full, cmp, "typed: full against compare (a difference would name itself here)");
    full
}

#[test]
fn typed_openings_verify_alike_in_the_three_modes_honest_flipped_and_cheating() {
    let (mut flips, mut decoded, mut cheats) = (0usize, 0usize, 0usize);
    for (i, oracle) in [(0usize, Oracle::Theta), (1, Oracle::W), (2, Oracle::Theta), (3, Oracle::W), (4, Oracle::W)] {
        let r = typed_run(i, oracle, 400 + i as u64);
        assert_eq!(typed_three(&r, r.mu, &r.proof), Ok(()), "shape {i}");
        assert!(typed_three(&r, (r.mu + 1) % r.q, &r.proof).is_err());
        // One bit flipped at every `stride`-th byte of the serialized opening: Rounds 1–2, GKR, the
        // ring switch and Ligerito's messages and openings.
        let bytes = r.proof.to_bytes();
        let stride = (bytes.len() / 700).max(1);
        for pos in (0..bytes.len()).step_by(stride) {
            let mut b = bytes.clone();
            b[pos] ^= 1 << (pos % 8);
            flips += 1;
            let Ok(bad) = crate::pcs::Proof::from_bytes(&b) else { continue };
            if bad.to_bytes() != b {
                continue;
            }
            decoded += 1;
            assert!(typed_three(&r, r.mu, &bad).is_err(), "shape {i}: byte {pos} flipped, accepted");
        }
        // The typed tests' cheats: bits that differ from the committed ones in one place (Rounds
        // 1–2, GKR and the ring switch on them; Ligerito opens the real commitment), with their own
        // μ and the honest one; and a proof under the other prefix.
        for pos in [5usize, r.p.l2() * (r.p.l1() - 1) + 3] {
            let mut bits = r.c.t_prime.clone();
            bits[pos >> 7].0 ^= 1u128 << (pos & 127);
            let bad = typed::prove_inner(&r.p, &r.tw, &r.c.t_prime, &r.c.state, r.q, &r.rho, &mut tstart(&r.root), Cheat::OtherBits(bits));
            // The flipped bits' own μ: Round 1 passes, the rejection comes later.
            let mu_flipped = rug::Integer::from(&bad.mu_prime % r.q).to_u128().unwrap();
            assert_ne!(mu_flipped, r.mu);
            assert!(typed_three(&r, mu_flipped, &bad).is_err());
            assert!(typed_three(&r, r.mu, &bad).is_err());
            cheats += 2;
        }
        let other = typed::prove_inner(&r.p, &r.tw, &r.c.t_prime, &r.c.state, r.q, &r.rho, &mut tstart(&r.root), Cheat::Prefix("x/"));
        assert!(typed_three(&r, r.mu, &other).is_err());
        cheats += 1;
    }
    eprintln!("B3.4 typed: {flips} flipped bits ({decoded} decoded proofs) and {cheats} cheats, each rejected alike in the three modes");
}

#[test]
fn a_refused_switch_value_rejects_the_opening() {
    // Not through the environment (tests run in parallel): through the parser, as `current` does.
    assert!(Mode::parse("on").is_err());
    let r = typed_run(1, Oracle::W, 450);
    // The dispatcher itself gives every mode the same verdict on the honest proof.
    for m in [None, Some(Mode::Lean), Some(Mode::Compare)] {
        assert_eq!(with_mode(m, || typed::verify(&r.p, &r.tw, &r.root, r.q, r.mu, &r.rho, &r.proof, &mut tstart(&r.root))), Ok(()));
    }
}
