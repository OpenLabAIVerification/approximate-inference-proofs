//! The ring switch alone, for a random `g ∈ {0,1}^ℓ` and the claim
//! `⟨τ, g⟩ = θ`. Completeness; rejection when `ŝ` has one bit flipped, `s` is wrong or `s′` is
//! wrong; the identities (I1)–(I3) of the ring switch's soundness proof checked numerically.

use super::*;
use crate::testrng::Rng;
use crate::util::{bind_lows, eq_at, mle};

const L: usize = 13;

fn g_table(t_prime: &[K]) -> Vec<K> {
    (0..t_prime.len() * 128).map(|p| K(bit(t_prime, p) as u128)).collect()
}

struct Inst {
    tau: Vec<K>,
    t_prime: Vec<K>,
    theta: K,
}

fn instance(rng: &mut Rng, l: usize) -> Inst {
    let tau = rng.ks(1 << l);
    let t_prime = rng.ks(1 << (l - KAPPA));
    let theta = dot(&tau, &g_table(&t_prime));
    Inst { tau, t_prime, theta }
}

fn run(inst: &Inst) -> (Proof, Output) {
    let mut tr = Transcript::new(b"rs-test", &[0; 32]);
    prove(&inst.tau, &inst.t_prime, &mut tr)
}

fn check(inst: &Inst, theta: K, proof: &Proof) -> Result<Output, String> {
    let mut tr = Transcript::new(b"rs-test", &[0; 32]);
    let tau = inst.tau.clone();
    verify(L, theta, &move |rho: &[K]| mle(&tau, rho), proof, &mut tr)
}

#[test]
fn ring_switch_is_complete_and_outputs_a_true_ligerito_claim() {
    let mut rng = Rng(41);
    for l in [7usize, 8, 10, L] {
        let tau = rng.ks(1 << l);
        let t_prime = rng.ks(1 << (l - KAPPA));
        let theta = dot(&tau, &g_table(&t_prime));
        let mut tp = Transcript::new(b"rs-test", &[0; 32]);
        let (proof, out) = prove(&tau, &t_prime, &mut tp);
        let mut tv = Transcript::new(b"rs-test", &[0; 32]);
        let t2 = tau.clone();
        let vout = verify(l, theta, &move |rho: &[K]| mle(&t2, rho), &proof, &mut tv).unwrap();
        assert_eq!(vout, out);
        assert_eq!(tp, tv, "transcripts agree");
        // The output is the Ligerito claim ⟨eq(r′, ·), t′⟩ = s′, and it is true.
        assert_eq!(out.w0, eq_table(&out.r_prime));
        assert_eq!(dot(&out.w0, &t_prime), out.sigma0);
        assert_eq!(mle(&t_prime, &out.r_prime), out.sigma0);
        // s = g̃(ρ).
        assert_eq!(proof.s, mle(&g_table(&t_prime), &out.rho));
    }
}

#[test]
fn the_factored_prover_gives_the_same_proof_and_transcript() {
    // τ[128j + v] = w[j]·eq(v, a): the generic prover on the expanded τ and the factored one must
    // produce identical bytes.
    let mut rng = Rng(47);
    for l in [7usize, 8, 11, 14] {
        let n_prime = l - KAPPA;
        let w = rng.ks(1 << n_prime);
        let a = rng.ks(KAPPA);
        let t_prime = rng.ks(1 << n_prime);
        let ea = eq_table(&a);
        let tau: Vec<K> = (0..1usize << l).map(|p| w[p >> 7] * ea[p & 127]).collect();
        let mut t1 = Transcript::new(b"rs-fact", &[0; 32]);
        let mut t2 = t1.clone();
        let (p1, o1) = prove(&tau, &t_prime, &mut t1);
        let (p2, o2) = prove_factored(&w, &a, &t_prime, &mut t2);
        assert_eq!(p1, p2, "L = {l}");
        assert_eq!(o1, o2);
        assert_eq!(t1, t2);
        // The prover that takes `w` and computes round 7 from `w` and `t′` sends the same.
        let mut t3 = Transcript::new(b"rs-fact", &[0; 32]);
        let (p3, o3) = prove_factored_owned(w.clone(), &a, &t_prime, &mut t3);
        assert_eq!((&p3, &o3), (&p2, &o2), "L = {l}: round 7 without the full tables");
        assert_eq!(t3, t2);
        let theta = dot(&tau, &g_table(&t_prime));
        let mut tv = Transcript::new(b"rs-fact", &[0; 32]);
        verify(l, theta, &move |rho: &[K]| mle(&tau, rho), &p2, &mut tv).unwrap();
    }
}

#[test]
fn a_flipped_bit_of_shat_is_rejected() {
    let mut rng = Rng(42);
    let inst = instance(&mut rng, L);
    let (proof, _) = run(&inst);
    for (v, u) in [(0usize, 0u32), (5, 77), (127, 127), (64, 3)] {
        let mut bad = proof.clone();
        bad.shat[v].0 ^= 1u128 << u;
        let e = check(&inst, inst.theta, &bad).unwrap_err();
        assert!(e.contains("(R3)"), "{e}");
    }
}

#[test]
fn a_wrong_s_is_rejected() {
    let mut rng = Rng(43);
    let inst = instance(&mut rng, L);
    let (proof, _) = run(&inst);
    let mut bad = proof.clone();
    bad.s += K::ONE;
    let e = check(&inst, inst.theta, &bad).unwrap_err();
    assert!(e.contains("(R2)"), "{e}");
    // A cheater that also moves ŝ so that (R3) still holds is caught by (R2).
    let mut bad = proof.clone();
    let delta = K(3);
    let rho = run(&inst).1.rho;
    // Σ_v eq(ρ_v, v)·ŝ_v changes by eq(ρ_v, 0)·δ' when ŝ_0 += δ'; choose δ' to shift s by δ.
    let e0 = eq_at(&rho[..KAPPA], 0);
    bad.shat[0] += delta * e0.inv();
    bad.s += delta;
    let e = check(&inst, inst.theta, &bad).unwrap_err();
    assert!(e.contains("(R2)"), "{e}");
}

#[test]
fn a_wrong_s_prime_is_rejected() {
    let mut rng = Rng(44);
    let inst = instance(&mut rng, L);
    let (proof, _) = run(&inst);
    let mut bad = proof.clone();
    bad.s_prime += K::ONE;
    let e = check(&inst, inst.theta, &bad).unwrap_err();
    assert!(e.contains("(R5)"), "{e}");
}

#[test]
fn a_wrong_claim_or_round_is_rejected() {
    let mut rng = Rng(45);
    let inst = instance(&mut rng, L);
    let (proof, _) = run(&inst);
    assert!(check(&inst, inst.theta + K::ONE, &proof).unwrap_err().contains("(R1)"));
    let mut bad = proof.clone();
    bad.sc[0][2] += K::ONE;
    assert!(check(&inst, inst.theta, &bad).unwrap_err().contains("(R4)"));
    let mut bad = proof.clone();
    bad.pre[L - 1][1] += K::ONE;
    assert!(check(&inst, inst.theta, &bad).is_err());
    // A g that differs in one bit from the one τ's claim was made for.
    let mut other = inst.t_prime.clone();
    other[3].0 ^= 1 << 9;
    let mut tr = Transcript::new(b"rs-test", &[0; 32]);
    let (proof2, out2) = prove(&inst.tau, &other, &mut tr);
    // Its proof is for ⟨τ, g′⟩, so it fails against θ (R1)…
    assert!(check(&inst, inst.theta, &proof2).is_err());
    // …and its proof for its own θ′ passes the ring switch, with an output claim about g′.
    let theta2 = dot(&inst.tau, &g_table(&other));
    let out = check(&inst, theta2, &proof2).unwrap();
    assert_eq!(out, out2);
    assert_ne!(mle(&inst.t_prime, &out.r_prime), out.sigma0, "the claim is false for the original t′");
}

#[test]
fn identities_i1_i2_i3_hold() {
    let mut rng = Rng(46);
    for _ in 0..3 {
        let l = 11;
        let n_prime = l - KAPPA;
        let t_prime = rng.ks(1 << n_prime);
        let g = g_table(&t_prime);
        let rho = rng.ks(l);
        let rpp = rng.ks(KAPPA);
        let r_prime = rng.ks(n_prime);
        let e = eq_table(&rho[KAPPA..]);
        let sbar = shat_columns(&t_prime, &e);
        // (I1) s̄^col_v = t̃_g(v, ρ_w), and Σ_v eq(v, ρ_v)·s̄^col_v = t̃_g(ρ).
        for v in 0..128usize {
            let mut pt: Vec<K> = (0..KAPPA).map(|j| K(((v >> j) & 1) as u128)).collect();
            pt.extend_from_slice(&rho[KAPPA..]);
            assert_eq!(sbar[v], mle(&g, &pt), "(I1) column {v}");
        }
        assert_eq!(dot(&eq_table(&rho[..KAPPA]), &sbar), mle(&g, &rho), "(I1) sum");
        // (I2) Σ_u eq(u, r″)·s̄^row_u = Σ_w A_{r″}(w)·Pack(g)[w].
        let eq_rpp = eq_table(&rpp);
        let a = a_vector(&e, &eq_rpp);
        assert_eq!(dot(&eq_rpp, &transpose128(&sbar)), dot(&a, &t_prime), "(I2)");
        // (I3) c = Σ_u eq(u, r″)·e^row_u with e^row_u = Σ_w bit_u(E(w))·eq(w, r′), equals Ã(r′).
        let eq_rp = eq_table(&r_prime);
        let mut e_row = vec![K::ZERO; 128];
        for (w, ew) in e.iter().enumerate() {
            for (u, row) in e_row.iter_mut().enumerate() {
                if (ew.0 >> u) & 1 == 1 {
                    *row += eq_rp[w];
                }
            }
        }
        let c = dot(&eq_rpp, &e_row);
        assert_eq!(c, mle(&a, &r_prime), "(I3)");
        assert_eq!(c, bind_lows(&a, &r_prime)[0]);
    }
}

#[test]
fn shat_by_bytes_matches_the_bitwise_sum() {
    // Byte buckets against one addition per set bit, on random words, sparse and dense words,
    // and lengths below and above one parallel chunk (2^12).
    let mut rng = Rng(66);
    for n in [1usize, 3, 100, 1 << 12, (1 << 13) + 5] {
        let e = rng.ks(n);
        for kind in 0..3 {
            let t: Vec<K> = (0..n)
                .map(|_| match kind {
                    0 => rng.k(),
                    1 => K(1u128 << (rng.u64() % 128)),
                    _ => K(!0u128 ^ (1u128 << (rng.u64() % 128))),
                })
                .collect();
            assert_eq!(shat_columns(&t, &e), shat_columns_reference(&t, &e), "n {n}, kind {kind}");
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The lean verifier (`verify_lean`, `e_rows`, `a_tilde_at`) against the full one.

/// (I3)'s `e^row_u = Σ_j bit_u(E(j))·eq(r′, j)` by its definition, over the full tables.
fn e_rows_brute(rho_w: &[K], r_prime: &[K]) -> Vec<K> {
    let (e, eq_rp) = (eq_table(rho_w), eq_table(r_prime));
    let mut rows = vec![K::ZERO; 128];
    for (j, ej) in e.iter().enumerate() {
        for (u, row) in rows.iter_mut().enumerate() {
            if (ej.0 >> u) & 1 == 1 {
                *row += eq_rp[j];
            }
        }
    }
    rows
}

#[test]
fn e_rows_in_the_tensor_algebra_are_the_definition_and_c_is_the_full_paths() {
    let mut rng = Rng(91);
    let mut cases = 0;
    for n in 0..=12usize {
        for _ in 0..3 {
            let (rho_w, r_prime, rpp) = (rng.ks(n), rng.ks(n), rng.ks(KAPPA));
            let rows = e_rows(&rho_w, &r_prime);
            assert_eq!(rows, e_rows_brute(&rho_w, &r_prime), "n′ = {n}: e^row against its definition");
            assert_eq!(rows, shat_columns(&eq_table(&rho_w), &eq_table(&r_prime)), "n′ = {n}: against the byte buckets");
            let eq_rpp = eq_table(&rpp);
            let a = a_vector(&eq_table(&rho_w), &eq_rpp);
            let c = a_tilde_at(&rho_w, &eq_rpp, &r_prime);
            assert_eq!(c, dot(&eq_table(&r_prime), &a), "n′ = {n}: c as verify's (R5) computes it");
            assert_eq!(c, mle(&a, &r_prime));
            cases += 1;
        }
    }
    // Larger n′ against the byte buckets only; and points with 0, 1 and structured coordinates.
    for n in [14usize, 16] {
        let (rho_w, r_prime) = (rng.ks(n), rng.ks(n));
        assert_eq!(e_rows(&rho_w, &r_prime), shat_columns(&eq_table(&rho_w), &eq_table(&r_prime)), "n′ = {n}");
        cases += 1;
    }
    for n in [1usize, 3, 8] {
        for pat in 0..5 {
            let rho_w: Vec<K> = (0..n)
                .map(|i| match pat { 0 => K::ZERO, 1 => K::ONE, 2 => K(1u128 << (17 * i % 128)), 3 => K(u128::MAX), _ => if i % 2 == 0 { K::ZERO } else { K::ONE } })
                .collect();
            let r_prime: Vec<K> = (0..n)
                .map(|i| match pat { 0 => K::ONE, 1 => K::ZERO, 2 => K(3u128 << i), 3 => K(u128::MAX - i as u128), _ => rng.k() })
                .collect();
            assert_eq!(e_rows(&rho_w, &r_prime), e_rows_brute(&rho_w, &r_prime), "n′ = {n}, pattern {pat}");
            cases += 1;
        }
    }
    eprintln!("B3.4 e_rows: {cases} cases equal");
}

/// Both verifiers on one proof: the same result and message, the same transcript, the same claim
/// (`w0 = eq(r′, ·)`), and the lean path's `c` and `e^row` equal to the full tables'.
fn both(l: usize, theta: K, tau: &[K], proof: &Proof, label: &[u8]) -> Result<EqClaim, String> {
    let mut t1 = Transcript::new(label, &[0; 32]);
    let mut t2 = t1.clone();
    let (ta, tb) = (tau.to_vec(), tau.to_vec());
    let full = verify(l, theta, &move |rho: &[K]| mle(&ta, rho), proof, &mut t1);
    let mut trace = LeanTrace::default();
    let lean = verify_lean_traced(l, theta, &move |rho: &[K]| mle(&tb, rho), proof, &mut t2, &mut trace);
    match (&full, &lean) {
        (Ok(o), Ok(c)) => {
            assert_eq!((&o.rho, &o.r_prime, o.sigma0), (&c.rho, &c.r_prime, c.sigma0));
            assert_eq!(o.w0, eq_table(&c.r_prime));
        }
        (Err(a), Err(b)) => assert_eq!(a, b, "the same message"),
        _ => panic!("verdicts differ: full {full:?}, lean {lean:?}"),
    }
    assert_eq!(t1, t2, "the same transcript");
    if let Some(c) = trace.c {
        let e = eq_table(&trace.rho[KAPPA..]);
        let eq_rp = eq_table(&trace.r_prime);
        assert_eq!(c, dot(&eq_rp, &a_vector(&e, &eq_table(&trace.rpp))), "c");
        assert_eq!(trace.e_rows, shat_columns(&e, &eq_rp), "e^row");
    }
    lean
}

/// A cheating prover aimed at (R5), the check whose `c` the lean path computes differently: it keeps
/// the honest preliminary sum-check, moves `ŝ` in two columns so that (R3) still holds (`s0` moves),
/// sends round polynomials of (R4) that agree with every running claim, and sends `s′` chosen by
/// `pick_s_prime(reduced, c)`.
fn cheat_r5(l: usize, theta: K, honest: &Proof, rng: &mut Rng, pick_s_prime: &dyn Fn(K, K) -> K, label: &[u8]) -> Proof {
    let mut bad = honest.clone();
    let mut tr = Transcript::new(label, &[0; 32]);
    let (rho, _) = sumcheck::verify(l, 2, theta, &bad.pre, &mut tr, "rs/pre").unwrap();
    let ev = eq_table(&rho[..KAPPA]);
    let (a, b) = (5usize, 77usize);
    let x = rng.k();
    bad.shat[a] += x;
    bad.shat[b] += x * ev[a] * ev[b].inv();
    assert_eq!(dot(&ev, &bad.shat), bad.s, "(R3) still holds");
    tr.absorb("rs/s", &bad.s.to_le_bytes());
    tr.absorb("rs/shat", &k_bytes(&bad.shat));
    let rpp = draw_rpp(&mut tr);
    let eq_rpp = eq_table(&rpp);
    let mut claim = dot(&eq_rpp, &transpose128(&bad.shat));
    let mut r_prime = Vec::new();
    bad.sc.clear();
    for j in 0..l - KAPPA {
        let (c0, c2) = (rng.k(), rng.k());
        let coeffs = vec![c0, claim + c2, c2]; // h(0) + h(1) = c0 + (c0 + claim + c2 + c2) = claim
        tr.absorb(&format!("rs/sc/{j}"), &sumcheck::coeff_bytes(&coeffs));
        let r = K(tr.challenge_k(&format!("rs/sc/{j}/r")));
        claim = sumcheck::horner(&coeffs, r);
        r_prime.push(r);
        bad.sc.push(coeffs);
    }
    let c = dot(&eq_table(&r_prime), &a_vector(&eq_table(&rho[KAPPA..]), &eq_rpp));
    bad.s_prime = pick_s_prime(claim, c);
    bad
}

#[test]
fn the_lean_verifier_gives_the_full_verifiers_verdicts_claims_messages_and_transcripts() {
    let mut rng = Rng(92);
    let mut tampers = 0;
    for l in [7usize, 8, 10, 13, 15] {
        let inst = instance(&mut rng, l);
        let mut tp = Transcript::new(b"rs-lean", &[0; 32]);
        let (proof, out) = prove(&inst.tau, &inst.t_prime, &mut tp);
        let c = both(l, inst.theta, &inst.tau, &proof, b"rs-lean").unwrap();
        assert_eq!(c.r_prime, out.r_prime);
        assert_eq!(dot(&out.w0, &inst.t_prime), c.sigma0, "a true Ligerito claim");
        // Tampers: every coefficient of both sum-checks, s, s′ (the claimed evaluation), bits of ŝ,
        // ŝ moved so that (R3) holds, the shapes, θ.
        let mut cases: Vec<Proof> = Vec::new();
        for j in 0..proof.pre.len() {
            for k in 0..3 {
                let mut b = proof.clone();
                b.pre[j][k] += K::ONE;
                cases.push(b);
            }
        }
        for j in 0..proof.sc.len() {
            for k in 0..3 {
                let mut b = proof.clone();
                b.sc[j][k] += K(1u128 << (j + k));
                cases.push(b);
            }
        }
        let mut b = proof.clone();
        b.s += K::ONE;
        cases.push(b);
        let mut b = proof.clone();
        b.s_prime += K::ONE;
        cases.push(b);
        let mut b = proof.clone();
        b.s_prime = K::ZERO;
        cases.push(b);
        for (v, u) in [(0usize, 0u32), (5, 77), (127, 127), (64, 3)] {
            let mut b = proof.clone();
            b.shat[v].0 ^= 1u128 << u;
            cases.push(b);
        }
        let mut b = proof.clone();
        b.shat.pop();
        cases.push(b);
        let mut b = proof.clone();
        b.sc.push(vec![K::ZERO; 3]);
        cases.push(b);
        if !proof.sc.is_empty() {
            let mut b = proof.clone();
            b.sc.pop();
            cases.push(b);
        }
        let mut b = proof.clone();
        b.pre.pop();
        cases.push(b);
        for bad in &cases {
            assert!(both(l, inst.theta, &inst.tau, bad, b"rs-lean").is_err(), "L = {l}: a tamper accepted");
        }
        assert!(both(l, inst.theta + K::ONE, &inst.tau, &proof, b"rs-lean").unwrap_err().contains("(R1)"));
        tampers += cases.len() + 1;
        if l > KAPPA {
            // Aimed at (R5): with s′ honest, both reject at (R5); with s′ = h_{n′}/c, both accept the
            // same false claim (the ring switch alone; Ligerito catches it).
            let honest_sp = mle(&inst.t_prime, &out.r_prime);
            let bad = cheat_r5(l, inst.theta, &proof, &mut rng, &|_, _| honest_sp, b"rs-lean");
            assert!(both(l, inst.theta, &inst.tau, &bad, b"rs-lean").unwrap_err().contains("(R5)"), "L = {l}");
            let bad = cheat_r5(l, inst.theta, &proof, &mut rng, &|h, c| h * c.inv(), b"rs-lean");
            let claim = both(l, inst.theta, &inst.tau, &bad, b"rs-lean").expect("(R5) passes by construction");
            assert_ne!(mle(&inst.t_prime, &claim.r_prime), claim.sigma0, "the claim handed on is false");
            let bad = cheat_r5(l, inst.theta, &proof, &mut rng, &|h, c| h * c.inv() + K::ONE, b"rs-lean");
            assert!(both(l, inst.theta, &inst.tau, &bad, b"rs-lean").unwrap_err().contains("(R5)"));
            tampers += 3;
        }
    }
    // The factored prover's proofs (Π_BitZ's), at more sizes.
    for l in [9usize, 12, 16] {
        let n_prime = l - KAPPA;
        let (w, a, t_prime) = (rng.ks(1 << n_prime), rng.ks(KAPPA), rng.ks(1 << n_prime));
        let ea = eq_table(&a);
        let tau: Vec<K> = (0..1usize << l).map(|p| w[p >> 7] * ea[p & 127]).collect();
        let mut tp = Transcript::new(b"rs-lean", &[0; 32]);
        let (proof, _) = prove_factored(&w, &a, &t_prime, &mut tp);
        let theta = dot(&tau, &g_table(&t_prime));
        both(l, theta, &tau, &proof, b"rs-lean").unwrap();
    }
    eprintln!("B3.4 ring switch: {tampers} tampers, each rejected by both verifiers with the same message and transcript");
}
