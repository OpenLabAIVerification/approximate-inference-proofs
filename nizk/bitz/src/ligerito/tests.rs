//! Ligerito alone, for the claim `⟨w, t′⟩ = σ` with random `t′`,
//! `w`, and `r ∈ {0, 1, 2}`. Completeness, and rejection when one symbol of `U_0` is flipped in
//! many rows, `σ` is wrong, an expected symbol `v` is wrong, or `f_fin` is wrong.

use super::*;
use crate::testrng::Rng;
use crate::util::{dot, eq_table};

const N_PRIME: usize = 12;

/// The three test shapes: `r = 0` (Ligero), 1 and 2.
fn shapes() -> Vec<Params> {
    vec![
        Params::new(N_PRIME, vec![(6, 6)]).unwrap(),
        Params::new(N_PRIME, vec![(4, 8), (3, 5)]).unwrap(),
        Params::new(N_PRIME, vec![(3, 9), (3, 6), (4, 2)]).unwrap(),
    ]
}

struct Run {
    root: Digest,
    w: Vec<K>,
    sigma: K,
    proof: Proof,
}

fn run(p: &Params, tw: &Twiddles, rng: &mut Rng, u0: Option<Vec<K>>, t: &[K]) -> Run {
    let w = rng.ks(1 << p.n_prime());
    let sigma = dot(&w, t);
    let (root, state) = match u0 {
        None => commit(p, tw, t),
        Some(u) => commit_matrix(p, u),
    };
    let mut tr = Transcript::new(b"lig-test", &[0; 32]);
    tr.absorb("root", &root);
    let proof = prove(p, tw, &state, t, &w, &mut tr);
    Run { root, w, sigma, proof }
}

fn check(p: &Params, tw: &Twiddles, root: &Digest, w: &[K], sigma: K, proof: &Proof) -> Result<(), String> {
    let mut tr = Transcript::new(b"lig-test", &[0; 32]);
    tr.absorb("root", root);
    verify(p, tw, root, w, sigma, proof, &mut tr)
}

#[test]
fn ligerito_is_complete_for_r_0_1_2() {
    let mut rng = Rng(31);
    for p in shapes() {
        let tw = p.twiddles();
        let t = rng.ks(1 << N_PRIME);
        let rn = run(&p, &tw, &mut rng, None, &t);
        assert_eq!(check(&p, &tw, &rn.root, &rn.w, rn.sigma, &rn.proof), Ok(()), "r = {}", p.r());
        // The prover's and verifier's transcripts agree to the end.
        let mut tp = Transcript::new(b"lig-test", &[0; 32]);
        tp.absorb("root", &rn.root);
        let (_, state) = commit(&p, &tw, &t);
        let again = prove(&p, &tw, &state, &t, &rn.w, &mut tp);
        assert_eq!(again, rn.proof, "the prover is deterministic");
        let mut tv = Transcript::new(b"lig-test", &[0; 32]);
        tv.absorb("root", &rn.root);
        verify(&p, &tw, &rn.root, &rn.w, rn.sigma, &rn.proof, &mut tv).unwrap();
        assert_eq!(tp, tv);
    }
}

#[test]
fn ligerito_completes_with_w_an_eq_vector_and_the_default_shapes() {
    // The shape Π_BitZ uses (w_0 = eq(r′, ·)), and the default shapes for several n′.
    let mut rng = Rng(32);
    for n in [8usize, 13, 15, 19] {
        let p = Params::default_shape(n);
        let tw = p.twiddles();
        let t = rng.ks(1 << n);
        let rp = rng.ks(n);
        let w = eq_table(&rp);
        let sigma = crate::util::mle(&t, &rp);
        let (root, state) = commit(&p, &tw, &t);
        let mut tr = Transcript::new(b"lig-test", &[0; 32]);
        tr.absorb("root", &root);
        let proof = prove(&p, &tw, &state, &t, &w, &mut tr);
        assert_eq!(check(&p, &tw, &root, &w, sigma, &proof), Ok(()), "n′ = {n}, shape {:?}", p.levels);
    }
}

#[test]
fn default_shapes_are_valid() {
    for n in 1..=40 {
        let p = Params::default_shape(n);
        assert_eq!(p.n_prime(), n);
        assert!(p.k(p.r()) <= 10 || n <= 10, "n′ = {n}: f_fin too large");
        assert!(p.levels.iter().all(|(c, _)| *c <= 7));
    }
    assert_eq!(Params::default_shape(21).levels, vec![(7, 14), (4, 10)]);
    assert_eq!(Params::default_shape(26).levels, vec![(7, 19), (7, 12), (3, 9)]);
    assert_eq!(Params::default_shape(26).grind_bits(0), 0, "N_0 = 2^21");
    assert!(Params::new(12, vec![(4, 8), (3, 4)]).is_err());
    assert!(Params::new(12, vec![(5, 8)]).is_err());
}

#[test]
fn compact_shapes_are_valid_smaller_and_predicted() {
    for n in 1..=40 {
        let c = Params::compact_shape(n);
        assert_eq!(c.n_prime(), n);
        assert!(c.levels.iter().all(|(ci, _)| (1..=7).contains(ci)));
        if n <= 33 {
            assert!((0..=c.r()).all(|i| c.grind_bits(i) == 0), "n′ = {n}: no level needs grinding");
        }
        assert!(c.expected_proof_bytes() <= Params::default_shape(n).expected_proof_bytes() + 1e-6, "n′ = {n}");
    }
    // The size model against a real proof (random queries, so within a few percent).
    let mut rng = Rng(39);
    for n in [12usize, 15] {
        let p = Params::compact_shape(n);
        let tw = p.twiddles();
        let t = rng.ks(1 << n);
        let rn = run(&p, &tw, &mut rng, None, &t);
        let (got, want) = (rn.proof.size_bytes() as f64, p.expected_proof_bytes());
        assert!((got - want).abs() / want < 0.05, "n′ = {n} {:?}: {got} vs {want}", p.levels);
    }
}

#[test]
fn flipping_one_symbol_of_u0_in_many_rows_is_rejected() {
    let mut rng = Rng(33);
    for p in shapes() {
        let tw = p.twiddles();
        let t = rng.ks(1 << N_PRIME);
        let mut u0 = encode_level0(&p, &tw, &t);
        let (n0, width) = (1usize << p.log_n(0), 1usize << p.c(0));
        // Half of the rows, one symbol each: far from the code (relative distance 1/2 > δ = 3/8).
        for s in (0..n0).filter(|s| s % 2 == 0) {
            let x = (rng.u64() as usize) % width;
            u0[s * width + x] += K::ONE;
        }
        // The prover commits to the corrupted oracle and otherwise follows the protocol, taking
        // its expected symbols from the corrupted rows.
        let rn = run(&p, &tw, &mut rng, Some(u0), &t);
        let e = check(&p, &tw, &rn.root, &rn.w, rn.sigma, &rn.proof).unwrap_err();
        assert!(e.contains("(C1)") || e.contains("(C3)"), "r = {}: {e}", p.r());
    }
}

#[test]
fn a_wrong_sigma_is_rejected() {
    let mut rng = Rng(34);
    for p in shapes() {
        let tw = p.twiddles();
        let t = rng.ks(1 << N_PRIME);
        let rn = run(&p, &tw, &mut rng, None, &t);
        let e = check(&p, &tw, &rn.root, &rn.w, rn.sigma + K(5), &rn.proof).unwrap_err();
        assert!(e.contains("(C1)"), "{e}");
    }
}

#[test]
fn a_wrong_expected_symbol_is_rejected() {
    let mut rng = Rng(35);
    for p in shapes().into_iter().filter(|p| p.r() >= 1) {
        let tw = p.twiddles();
        let t = rng.ks(1 << N_PRIME);
        let rn = run(&p, &tw, &mut rng, None, &t);
        for i in 0..p.r() {
            for u in [0, p.queries[i] / 2, p.queries[i] - 1] {
                let mut bad = rn.proof.clone();
                bad.v[i][u] += K::ONE;
                assert!(check(&p, &tw, &rn.root, &rn.w, rn.sigma, &bad).is_err(), "r = {}, v[{i}][{u}]", p.r());
            }
        }
    }
}

#[test]
fn a_wrong_f_fin_is_rejected() {
    let mut rng = Rng(36);
    for p in shapes() {
        let tw = p.twiddles();
        let t = rng.ks(1 << N_PRIME);
        let rn = run(&p, &tw, &mut rng, None, &t);
        for j in [0, rn.proof.f_fin.len() - 1] {
            let mut bad = rn.proof.clone();
            bad.f_fin[j] += K::ONE;
            let e = check(&p, &tw, &rn.root, &rn.w, rn.sigma, &bad).unwrap_err();
            assert!(e.contains("(C4)"), "{e}");
        }
        // A cheating prover sends an f_fin with the right inner product ⟨w′_r, f_fin⟩ but not the
        // folded vector, and then opens honestly at the queries it gets: (C4) passes, (C3) fails.
        let (_, state) = commit(&p, &tw, &t);
        let mut tr = Transcript::new(b"lig-test", &[0; 32]);
        tr.absorb("root", &rn.root);
        let bad = prove_inner(&p, &tw, &state, &t, &rn.w, &mut tr, &mut |f, w_r| {
            let delta = K(7);
            f[0] += delta;
            f[1] += delta * w_r[0] * w_r[1].inv();
        });
        let e = check(&p, &tw, &rn.root, &rn.w, rn.sigma, &bad).unwrap_err();
        assert!(e.contains("(C3)"), "r = {}: {e}", p.r());
    }
}

#[test]
fn other_tampering_is_rejected() {
    let mut rng = Rng(37);
    let p = &shapes()[2];
    let tw = p.twiddles();
    let t = rng.ks(1 << N_PRIME);
    let rn = run(p, &tw, &mut rng, None, &t);
    let mut cases: Vec<(&str, Proof)> = Vec::new();
    let mut b = rn.proof.clone();
    b.roots[0][0] ^= 1;
    cases.push(("root of U_1", b));
    for i in 0..=p.r() {
        let mut b = rn.proof.clone();
        b.openings[i].rows[0][0] += K::ONE;
        cases.push(("opened row", b));
        // With 148 queries on N_i ≤ 148 rows every row may be opened and the path is empty.
        if !rn.proof.openings[i].path.is_empty() {
            let mut b = rn.proof.clone();
            b.openings[i].path[0][3] ^= 1;
            cases.push(("Merkle path", b));
        }
        let mut b = rn.proof.clone();
        b.sumchecks[i].polys[0][1] += K::ONE;
        cases.push(("sum-check coefficient", b));
    }
    let mut b = rn.proof.clone();
    b.f_fin.pop();
    cases.push(("short f_fin", b));
    let mut b = rn.proof.clone();
    b.openings[0].rows.pop();
    cases.push(("missing row", b));
    for (name, bad) in cases {
        assert!(check(p, &tw, &rn.root, &rn.w, rn.sigma, &bad).is_err(), "{name} accepted");
    }
    // A different committed vector under the same claim.
    let mut other = Transcript::new(b"lig-test", &[0; 32]);
    let t2 = rng.ks(1 << N_PRIME);
    let (root2, _) = commit(p, &tw, &t2);
    other.absorb("root", &root2);
    assert!(verify(p, &tw, &root2, &rn.w, rn.sigma, &rn.proof, &mut other).is_err());
}

#[test]
fn grinding_levels_verify_and_reject_bad_nonces() {
    // Only levels with N_i > 2^28 grind, too large for a unit test, so check the plumbing on the
    // partial sum-check directly, with Ligerito's labels.
    let mut rng = Rng(38);
    let tables = vec![rng.ks(1 << 6), rng.ks(1 << 6)];
    let claim = dot(&tables[0], &tables[1]);
    let mut tp = Transcript::new(b"g", &[0; 32]);
    let mut t2 = tables.clone();
    let (rounds, _) = sumcheck::prove_rounds(&mut t2, 3, 6, &mut tp, "lig/0/sc");
    assert_eq!(rounds.nonces.len(), 3);
    let mut tv = Transcript::new(b"g", &[0; 32]);
    sumcheck::verify_rounds(3, 2, claim, &rounds, 6, &mut tv, "lig/0/sc").unwrap();
    let mut bad = rounds.clone();
    bad.nonces[1] = bad.nonces[1].wrapping_add(1);
    let mut tv = Transcript::new(b"g", &[0; 32]);
    let ok = sumcheck::verify_rounds(3, 2, claim, &bad, 6, &mut tv, "lig/0/sc");
    // The next nonce passes with probability 2^{-6}; this seed does not.
    assert!(ok.is_err(), "a wrong nonce was accepted");
    let mut tv = Transcript::new(b"g", &[0; 32]);
    assert!(sumcheck::verify_rounds(3, 2, claim, &rounds, 0, &mut tv, "lig/0/sc").is_err(), "missing grinding");
}

#[test]
fn batched_generator_rows_match_the_per_position_loop() {
    // The tensor-split batch against the per-position loop, k = 0 … 12, t = 0, 1, 5, 148, with
    // a repeated position (each occurrence takes its own power of β).
    let mut rng = Rng(77);
    for k in 0..=12 {
        let tw = Twiddles::new(k + LOG_INV_RATE);
        let n = 1u64 << (k + LOG_INV_RATE);
        for t in [0usize, 1, 5, 148] {
            let mut pos: Vec<u64> = (0..t).map(|_| rng.u64() % n).collect();
            if t > 1 {
                pos[t - 1] = pos[0];
            }
            let (w, beta) = (rng.ks(1 << k), rng.k());
            let want = batch_generator_rows_reference(&tw, k, w.clone(), &pos, beta);
            assert_eq!(batch_generator_rows(&tw, k, w, &pos, beta), want, "k {k}, t {t}");
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The verifier for w0 = eq(r′, ·) given by r′ (`verify_eq`, `fold_eq`) against `verify`.

#[test]
fn fold_eq_is_bind_lows_of_the_eq_table() {
    let mut rng = Rng(93);
    for n in 0..=14usize {
        for c in 0..=n.min(8) {
            let (rp, alpha) = (rng.ks(n), rng.ks(c));
            assert_eq!(fold_eq(&rp, &alpha), crate::util::bind_lows(&eq_table(&rp), &alpha), "n′ = {n}, c_0 = {c}");
        }
    }
    // Points with zero and one coordinates (eq tables with zero entries).
    let rp: Vec<K> = (0..10).map(|i| if i % 3 == 0 { K::ZERO } else if i % 3 == 1 { K::ONE } else { K(7) }).collect();
    for alpha in [vec![K::ZERO; 4], vec![K::ONE; 4], vec![K::ONE, K::ZERO, K(2), K(u128::MAX)]] {
        assert_eq!(fold_eq(&rp, &alpha), crate::util::bind_lows(&eq_table(&rp), &alpha));
    }
}

/// Both verifiers on one proof of the claim `⟨eq(r′, ·), t′⟩ = σ`: the same result and message, the
/// same transcript, and the lean path's `w′_0` and `w′_r` equal to the full path's functions' at the
/// same challenges.
fn both_eq(p: &Params, tw: &Twiddles, root: &Digest, rp: &[K], sigma: K, proof: &Proof) -> Result<(), String> {
    let mut t1 = Transcript::new(b"lig-test", &[0; 32]);
    t1.absorb("root", root);
    let mut t2 = t1.clone();
    let full = verify(p, tw, root, &eq_table(rp), sigma, proof, &mut t1);
    let mut trace = EqTrace { keep: true, ..Default::default() };
    let lean = verify_eq_traced(p, tw, root, rp, sigma, proof, &mut t2, &mut trace);
    assert_eq!(full, lean, "the same verdict and message");
    assert_eq!(t1, t2, "the same transcript");
    if let Some(w0) = &trace.w0_folded {
        let (a, b) = reference_weights(p, tw, rp, &trace);
        assert_eq!(&a, w0, "w′_0");
        assert_eq!(b.is_some(), trace.w_r.is_some());
        if let (Some(b), Some(c)) = (b, &trace.w_r) {
            assert_eq!(&b, c, "w′_r");
        }
    }
    lean
}

#[test]
fn verify_eq_gives_the_full_verdicts_on_honest_and_tampered_proofs() {
    let mut rng = Rng(94);
    let mut ps = shapes();
    for n in [8usize, 13, 15, 19] {
        ps.push(Params::default_shape(n));
        ps.push(Params::compact_shape(n));
    }
    let mut tampers = 0;
    for p in ps {
        let n = p.n_prime();
        let tw = p.twiddles();
        let t = rng.ks(1 << n);
        let rp = rng.ks(n);
        let sigma = crate::util::mle(&t, &rp);
        let w = eq_table(&rp);
        let (root, state) = commit(&p, &tw, &t);
        let mut tr = Transcript::new(b"lig-test", &[0; 32]);
        tr.absorb("root", &root);
        let proof = prove(&p, &tw, &state, &t, &w, &mut tr);
        both_eq(&p, &tw, &root, &rp, sigma, &proof).unwrap_or_else(|e| panic!("n′ = {n} {:?}: {e}", p.levels));
        let r = p.r();
        let mut cases: Vec<(String, K, Vec<K>, Proof)> = Vec::new();
        let mut add = |name: String, s: K, rp2: Vec<K>, b: Proof| cases.push((name, s, rp2, b));
        // The claimed evaluation, and the claim's point.
        add("σ + 5".into(), sigma + K(5), rp.clone(), proof.clone());
        let mut rp2 = rp.clone();
        rp2[n / 2] += K::ONE;
        add("r′ moved".into(), sigma, rp2, proof.clone());
        for i in 0..=r {
            for j in [0, p.c(i) - 1] {
                let mut b = proof.clone();
                b.sumchecks[i].polys[j][1] += K::ONE;
                add(format!("sum-check {i}, round {j}"), sigma, rp.clone(), b);
            }
            // A changed opened row (column x of the first opened row), and in the last row.
            let mut b = proof.clone();
            b.openings[i].rows[0][0] += K::ONE;
            add(format!("opened row of level {i}"), sigma, rp.clone(), b);
            let mut b = proof.clone();
            let last = b.openings[i].rows.len() - 1;
            let x = b.openings[i].rows[last].len() - 1;
            b.openings[i].rows[last][x] += K(3);
            add(format!("last opened row of level {i}"), sigma, rp.clone(), b);
            if !proof.openings[i].path.is_empty() {
                let mut b = proof.clone();
                b.openings[i].path[0][3] ^= 1;
                add(format!("Merkle path of level {i}"), sigma, rp.clone(), b);
            }
        }
        for i in 0..r {
            // A changed folded value v (an expected symbol), first, middle and last query.
            for u in [0, p.queries[i] / 2, p.queries[i] - 1] {
                let mut b = proof.clone();
                b.v[i][u] += K::ONE;
                add(format!("v[{i}][{u}]"), sigma, rp.clone(), b);
            }
            let mut b = proof.clone();
            b.roots[i][0] ^= 1;
            add(format!("root of U_{}", i + 1), sigma, rp.clone(), b);
        }
        // A changed folded vector f_fin, and f_fin with the right inner product against w′_r but not
        // the folded vector ((C4), whose weights the lean path computes differently, passes; (C3) fails).
        for j in [0, proof.f_fin.len() - 1] {
            let mut b = proof.clone();
            b.f_fin[j] += K::ONE;
            add(format!("f_fin[{j}]"), sigma, rp.clone(), b);
        }
        let mut tc = Transcript::new(b"lig-test", &[0; 32]);
        tc.absorb("root", &root);
        let cheat = prove_inner(&p, &tw, &state, &t, &w, &mut tc, &mut |f, w_r| {
            if f.len() >= 2 {
                let delta = K(7);
                f[0] += delta;
                f[1] += delta * w_r[0] * w_r[1].inv();
            } else {
                f[0] += K::ONE;
            }
        });
        add("f_fin with ⟨w′_r, f_fin⟩ kept".into(), sigma, rp.clone(), cheat);
        // A proof for the claim at another point (the prover's weights eq(r″, ·)).
        let rq = rng.ks(n);
        let mut tq = Transcript::new(b"lig-test", &[0; 32]);
        tq.absorb("root", &root);
        let other = prove(&p, &tw, &state, &t, &eq_table(&rq), &mut tq);
        add("a proof for another point".into(), sigma, rp.clone(), other);
        let mut b = proof.clone();
        b.f_fin.pop();
        add("short f_fin".into(), sigma, rp.clone(), b);
        let mut b = proof.clone();
        b.openings[0].rows.pop();
        add("missing row".into(), sigma, rp.clone(), b);
        for (name, s, rp2, bad) in &cases {
            let e = both_eq(&p, &tw, &root, rp2, *s, bad).err().unwrap_or_else(|| panic!("n′ = {n} {:?}: {name} accepted", p.levels));
            if name == "f_fin with ⟨w′_r, f_fin⟩ kept" && proof.f_fin.len() >= 2 {
                assert!(e.contains("(C3)"), "{name}: {e}");
            }
        }
        tampers += cases.len();
    }
    // A committed vector far from the code (half of U_0's rows changed in one symbol).
    for p in shapes() {
        let tw = p.twiddles();
        let t = rng.ks(1 << N_PRIME);
        let mut u0 = encode_level0(&p, &tw, &t);
        let (n0, width) = (1usize << p.log_n(0), 1usize << p.c(0));
        for s in (0..n0).filter(|s| s % 2 == 0) {
            let x = (rng.u64() as usize) % width;
            u0[s * width + x] += K::ONE;
        }
        let rp = rng.ks(N_PRIME);
        let (root, state) = commit_matrix(&p, u0);
        let mut tr = Transcript::new(b"lig-test", &[0; 32]);
        tr.absorb("root", &root);
        let proof = prove(&p, &tw, &state, &t, &eq_table(&rp), &mut tr);
        assert!(both_eq(&p, &tw, &root, &rp, crate::util::mle(&t, &rp), &proof).is_err());
        tampers += 1;
    }
    eprintln!("B3.4 Ligerito: {tampers} tampers, each rejected by both verifiers with the same message and transcript");
}
