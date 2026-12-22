//! Further tampers, each verified by the reference verifier and by the lean one (and `compare`). The verdict, the
//! message and the transcript must be the same, and `compare` must find every value equal.
//!
//! - R1: a ring switch whose every message is the cheater's (ρ, r″ and r′ all moved off any honest
//!   run), with (R5) met by `s′ = h/c` computed by the reference formula, or missed (`h/c + 1`, `0`).
//! - R2: Π_iopp on R1's cheat that passes (R5) (and on an honest ring switch), with a Ligerito proof for
//!   another vector `t″`, `t̃″(r′) = s′`: (C1)–(C4) pass at challenges no honest run reaches (the
//!   lean `w′_0` and `w′_r` feed (C4)), and the level-0 Merkle path fails. Shapes at the edges:
//!   `c_0 = n′` (`k_0 = 0`), `c_0 = 1`, chains of `c_i = 1`, three levels of 1–3 variables, odd
//!   and even `n′`.
//! - R3: Ligerito shapes that are wrong for `n′` (public parameters): both reject with one message.
//! - R4: `e_rows` and `c` at `n′ = 17 … 22` against the reference formula, and at `r′ = ρ_w`, zeros, ones.

use super::*;
use crate::ringswitch::KAPPA;
use crate::testrng::Rng;
use crate::util::{eq_at, eq_table, mle, transpose128};
use crate::{ligerito, ringswitch, sumcheck};

fn kb(v: &[K]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn start(seed: &[u8; 32]) -> Transcript {
    let mut t = Transcript::new(b"b34r", &[7; 32]);
    t.absorb("root", seed);
    t
}

/// Degree-2 rounds that agree with every running claim, random otherwise, absorbed as the verifier
/// absorbs them (no grinding). Returns the polynomials, the challenges and the last claim.
fn fake_rounds(rng: &mut Rng, n: usize, mut claim: K, tr: &mut Transcript, label: &str) -> (Vec<Vec<K>>, Vec<K>, K) {
    let (mut polys, mut ch) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for j in 0..n {
        let (c0, c2) = (rng.k(), rng.k());
        let coeffs = vec![c0, claim + c2, c2]; // h(0) + h(1) = c1 + c2 = claim
        tr.absorb(&format!("{label}/{j}"), &sumcheck::coeff_bytes(&coeffs));
        let r = K(tr.challenge_k(&format!("{label}/{j}/r")));
        claim = sumcheck::horner(&coeffs, r);
        ch.push(r);
        polys.push(coeffs);
    }
    (polys, ch, claim)
}

struct Cheat {
    proof: ringswitch::Proof,
    r_prime: Vec<K>,
    /// The verifier's transcript after the ring switch.
    tr: Transcript,
}

/// R1's cheater: the preliminary sum-check re-made from θ (ρ moves), `s = h_L/τ̃(ρ)` so that (R2)
/// holds, `ŝ` random with column 0 fitted to (R3) (r″ moves), (R4) re-made (r′ moves), and
/// `s′ = pick(h_{n′}, c)` with `c` by the reference formula (three tables of `2^{n′}`).
fn cheat_all(rng: &mut Rng, l: usize, theta: K, tau: &[K], mut tr: Transcript, pick: &dyn Fn(K, K) -> K) -> Cheat {
    let n_prime = l - KAPPA;
    let (pre, rho, h_l) = fake_rounds(rng, l, theta, &mut tr, "rs/pre");
    let s = h_l * mle(tau, &rho).inv();
    let ev = eq_table(&rho[..KAPPA]);
    let mut shat = rng.ks(128);
    let cur = dot(&ev, &shat);
    shat[0] += (s + cur) * ev[0].inv();
    assert_eq!(dot(&ev, &shat), s, "(R3) holds by construction");
    tr.absorb("rs/s", &s.to_le_bytes());
    tr.absorb("rs/shat", &kb(&shat));
    let rpp: Vec<K> = (0..KAPPA).map(|u| K(tr.challenge_k(&format!("rs/rpp/{u}")))).collect();
    let eq_rpp = eq_table(&rpp);
    let s0 = dot(&eq_rpp, &transpose128(&shat));
    let (sc, r_prime, h) = fake_rounds(rng, n_prime, s0, &mut tr, "rs/sc");
    let c_old = dot(&eq_table(&r_prime), &ringswitch::a_vector(&eq_table(&rho[KAPPA..]), &eq_rpp));
    let s_prime = pick(h, c_old);
    tr.absorb("rs/s_prime", &s_prime.to_le_bytes());
    Cheat { proof: ringswitch::Proof { pre, s, shat, sc, s_prime }, r_prime, tr }
}

/// The ring switch alone, the reference verifier against the lean one: the same verdict and message, the
/// same transcript, the same claim; the lean `c` equal to the reference formula at the lean challenges.
fn rs_both(l: usize, theta: K, tau: &[K], proof: &ringswitch::Proof, tr0: &Transcript) -> (Result<ringswitch::EqClaim, String>, Transcript) {
    let (mut t1, mut t2) = (tr0.clone(), tr0.clone());
    let (ta, tb) = (tau.to_vec(), tau.to_vec());
    let full = ringswitch::verify(l, theta, &move |r: &[K]| mle(&ta, r), proof, &mut t1);
    let mut trace = ringswitch::LeanTrace::default();
    let lean = ringswitch::verify_lean_traced(l, theta, &move |r: &[K]| mle(&tb, r), proof, &mut t2, &mut trace);
    assert_eq!(t1, t2, "the same transcript");
    match (&full, &lean) {
        (Ok(o), Ok(c)) => {
            assert_eq!((&o.rho, &o.r_prime, o.sigma0), (&c.rho, &c.r_prime, c.sigma0));
            assert_eq!(o.w0, eq_table(&c.r_prime));
        }
        (Err(a), Err(b)) => assert_eq!(a, b, "the same message"),
        _ => panic!("verdicts differ: full {full:?}, lean {lean:?}"),
    }
    if let Some(c) = trace.c {
        let c_full = dot(&eq_table(&trace.r_prime), &ringswitch::a_vector(&eq_table(&trace.rho[KAPPA..]), &eq_table(&trace.rpp)));
        assert_eq!(c, c_full, "c");
    }
    (lean, t2)
}

/// Π_iopp in the three modes from the transcript `tr0`: the same result, the same transcript at
/// the end, and `compare` with no difference.
#[allow(clippy::too_many_arguments)]
fn iopp_three(
    l: usize,
    theta: K,
    tau: &[K],
    rs: &ringswitch::Proof,
    p: &ligerito::Params,
    tw: &Twiddles,
    root: &Digest,
    lig: &ligerito::Proof,
    tr0: &Transcript,
) -> (Result<(), String>, Report) {
    let ta = tau.to_vec();
    let tau_at = move |r: &[K]| mle(&ta, r);
    let (mut t1, mut t2, mut t3, mut t4) = (tr0.clone(), tr0.clone(), tr0.clone(), tr0.clone());
    let full = verify_full(l, theta, &tau_at, rs, p, tw, root, lig, &mut t1);
    let lean = verify_lean(l, theta, &tau_at, rs, p, tw, root, lig, &mut t2);
    let (cmp, rep) = compare(l, theta, &tau_at, rs, p, tw, root, lig, &mut t3);
    let via = verify(Mode::Compare, "b34r", l, theta, &tau_at, rs, p, tw, root, lig, &mut t4);
    assert_eq!(full, lean, "full against lean");
    assert_eq!(full, cmp, "full against compare");
    assert_eq!(full, via, "full against the dispatcher in compare mode");
    assert_eq!(t1, t2, "transcript: full against lean");
    assert_eq!(t1, t3, "transcript: full against compare");
    assert!(rep.differ.is_empty(), "compare: {}", rep.line());
    (full, rep)
}

/// A standalone instance of Π_BitZ's form: `τ[128j + v] = w[j]·eq(v, a)`, `t′` random.
struct Inst {
    tau: Vec<K>,
    theta: K,
    t_prime: Vec<K>,
    w: Vec<K>,
    a: Vec<K>,
}

fn inst(rng: &mut Rng, l: usize) -> Inst {
    let n_prime = l - KAPPA;
    let (w, a, t_prime) = (rng.ks(1 << n_prime), rng.ks(KAPPA), rng.ks(1 << n_prime));
    let ea = eq_table(&a);
    let tau: Vec<K> = (0..1usize << l).map(|p| w[p >> 7] * ea[p & 127]).collect();
    let g: Vec<K> = (0..1usize << l).map(|p| K(crate::util::bit(&t_prime, p) as u128)).collect();
    let theta = dot(&tau, &g);
    Inst { tau, theta, t_prime, w, a }
}

/// Valid Ligerito shapes for `n′`, edges included: compact, default, one level with `c_0 = n′`
/// (`k_0 = 0`, `f_fin` of one element), `c_0 = 1`, and a chain of `c_i = 1`.
fn edge_shapes(n: usize) -> Vec<ligerito::Params> {
    let mut v: Vec<Vec<(usize, usize)>> = vec![
        ligerito::Params::compact_shape(n).levels,
        ligerito::Params::default_shape(n).levels,
        vec![(n, 0)],
    ];
    if n >= 2 {
        v.push(vec![(1, n - 1)]);
    }
    if n == 2 {
        v.push(vec![(1, 1), (1, 0)]);
    }
    if n >= 3 {
        v.push(vec![(1, n - 1), (1, n - 2), (n - 2, 0)]);
    }
    if n >= 6 {
        // Several variables per level after level 0 (GPT-2's openings fold 3–5 per level).
        v.push(vec![(3, n - 3), (2, n - 5), (n - 5, 0)]);
        v.push(vec![(2, n - 2), (3, n - 5), (1, n - 6)]);
    }
    v.sort();
    v.dedup();
    v.into_iter().map(|lv| ligerito::Params::new(n, lv).expect("a valid shape")).collect()
}

#[test]
fn r1_a_ring_switch_with_every_message_the_cheaters() {
    let mut rng = Rng(2101);
    let (mut accepted, mut rejected) = (0usize, 0usize);
    for l in [7usize, 8, 9, 10, 11, 13, 15, 17] {
        for rep in 0..4 {
            let x = inst(&mut rng, l);
            let tr0 = start(&[(16 * l + rep) as u8; 32]);
            for k in 0..3 {
                let pick = move |h: K, c: K| match k {
                    0 => h * c.inv(),
                    1 => h * c.inv() + K::ONE,
                    _ => K::ZERO,
                };
                let ch = cheat_all(&mut rng, l, x.theta, &x.tau, tr0.clone(), &pick);
                let (res, tr_end) = rs_both(l, x.theta, &x.tau, &ch.proof, &tr0);
                if k == 0 {
                    let claim = res.unwrap_or_else(|e| panic!("L = {l}: (R5) met by construction, rejected: {e}"));
                    assert_eq!(claim.r_prime, ch.r_prime);
                    assert_eq!(tr_end, ch.tr, "the cheater simulated the verifier's transcript");
                    assert_ne!(mle(&x.t_prime, &claim.r_prime), claim.sigma0, "the claim handed on is false");
                    accepted += 1;
                } else {
                    let e = res.err().unwrap_or_else(|| panic!("L = {l}, pick {k}: accepted"));
                    assert!(e.contains("(R5)"), "L = {l}: {e}");
                    rejected += 1;
                }
            }
        }
    }
    eprintln!("B34R R1: {accepted} cheats met (R5) in both verifiers (the same false claim), {rejected} missed it in both (the same message)");
}

#[test]
fn r2_iopp_reaches_c4_at_challenges_no_honest_run_reaches() {
    let mut rng = Rng(2102);
    let (mut cases, mut honest, mut c4) = (0usize, 0usize, 0usize);
    let mut shapes_seen: Vec<String> = Vec::new();
    let mut example = String::new();
    for l in [8usize, 9, 10, 12, 14, 16, 17, 19] {
        let n_prime = l - KAPPA;
        for p in edge_shapes(n_prime) {
            assert!((0..p.levels.len()).all(|i| p.grind_bits(i) == 0));
            shapes_seen.push(format!("n′ = {n_prime}: {:?}", p.levels));
            let tw = p.twiddles();
            let x = inst(&mut rng, l);
            let (root, state) = ligerito::commit(&p, &tw, &x.t_prime);
            let tr0 = start(&root);
            // The honest proof: accepted alike, every value compared.
            {
                let mut tr = tr0.clone();
                let (rs, rso) = ringswitch::prove_factored(&x.w, &x.a, &x.t_prime, &mut tr);
                let lig = ligerito::prove(&p, &tw, &state, &x.t_prime, &rso.w0, &mut tr);
                let (res, rep) = iopp_three(l, x.theta, &x.tau, &rs, &p, &tw, &root, &lig, &tr0);
                assert_eq!(res, Ok(()), "L = {l} {:?}", p.levels);
                assert_eq!(rep.same.len(), 7, "{}", rep.line());
                cases += 1;
                honest += 1;
                // Honest ring switch, Ligerito for another vector t″ with t̃″(r′) = s′ (every α, β
                // and query moves): (C4) passes in both, level 0's Merkle path fails in both.
                let mut t2 = rng.ks(1 << n_prime);
                let cur = mle(&t2, &rso.r_prime);
                t2[0] += (rs.s_prime + cur) * eq_at(&rso.r_prime, 0).inv();
                assert_eq!(mle(&t2, &rso.r_prime), rs.s_prime);
                let (_, st2) = ligerito::commit(&p, &tw, &t2);
                let mut tr = tr0.clone();
                let (rs_b, rso_b) = ringswitch::prove_factored(&x.w, &x.a, &x.t_prime, &mut tr);
                assert_eq!(rs_b, rs);
                let lig2 = ligerito::prove(&p, &tw, &st2, &t2, &rso_b.w0, &mut tr);
                let (res, rep) = iopp_three(l, x.theta, &x.tau, &rs, &p, &tw, &root, &lig2, &tr0);
                let e = res.unwrap_err();
                assert!(e.contains("ligerito: level 0") && !e.contains("(C"), "L = {l} {:?}: {e}", p.levels);
                assert_eq!(rep.same.len(), 7, "(C4) reached: {}", rep.line());
                cases += 1;
                c4 += 1;
                if example.is_empty() {
                    example = e.clone();
                }
            }
            // R1's cheat that passes (R5), then Ligerito for t″ with t̃″(r′) = s′ at the cheat's r′.
            let ch = cheat_all(&mut rng, l, x.theta, &x.tau, tr0.clone(), &|h, c| h * c.inv());
            let sp = ch.proof.s_prime;
            let mut t2 = rng.ks(1 << n_prime);
            let cur = mle(&t2, &ch.r_prime);
            t2[0] += (sp + cur) * eq_at(&ch.r_prime, 0).inv();
            assert_eq!(mle(&t2, &ch.r_prime), sp);
            let (_, st2) = ligerito::commit(&p, &tw, &t2);
            let mut trl = ch.tr.clone();
            let lig = ligerito::prove(&p, &tw, &st2, &t2, &eq_table(&ch.r_prime), &mut trl);
            let (res, rep) = iopp_three(l, x.theta, &x.tau, &ch.proof, &p, &tw, &root, &lig, &tr0);
            let e = res.unwrap_err();
            assert!(e.contains("ligerito: level 0") && !e.contains("(C"), "L = {l} {:?}: {e}", p.levels);
            assert_eq!(rep.same.len(), 7, "(C4) reached: {}", rep.line());
            cases += 1;
            c4 += 1;
            // The same, with f_fin moved and (C4) kept by the reference w′_r when f_fin has 2 entries or
            // more: (C3) or the Merkle path rejects in both (never (C4)).
            if lig.f_fin.len() >= 2 {
                let mut bad = lig.clone();
                let mut trace = ligerito::EqTrace { keep: true, ..Default::default() };
                let mut tt = tr0.clone();
                let _ = ringswitch::verify_lean(l, x.theta, &|r: &[K]| mle(&x.tau, r), &ch.proof, &mut tt).unwrap();
                let _ = ligerito::verify_eq_traced(&p, &tw, &root, &ch.r_prime, sp, &lig, &mut tt, &mut trace);
                let (_, wr) = ligerito::reference_weights(&p, &tw, &ch.r_prime, &trace);
                let wr = wr.expect("(C4) reached");
                let delta = K(0x1234_5678);
                bad.f_fin[0] += delta;
                bad.f_fin[1] += delta * wr[0] * wr[1].inv();
                let (res, rep) = iopp_three(l, x.theta, &x.tau, &ch.proof, &p, &tw, &root, &bad, &tr0);
                let e = res.unwrap_err();
                assert!(!e.contains("(C4)") && !e.contains("(C1)"), "L = {l} {:?}: {e}", p.levels);
                assert!(rep.same.len() == 7, "(C4) reached: {}", rep.line());
                cases += 1;
                c4 += 1;
            }
        }
    }
    eprintln!("B34R R2: {cases} Π_iopp proofs, each alike in the three modes: {honest} honest (accepted), {c4} cheats past (C4) at moved challenges (rejected after it; e.g. \"{example}\"); {} shapes: {}", shapes_seen.len(), shapes_seen.join("; "));
}

#[test]
fn r3_ligerito_shapes_wrong_for_n_prime_are_refused_alike() {
    let mut rng = Rng(2103);
    let mut cases = 0usize;
    for l in [9usize, 12, 15] {
        let n_prime = l - KAPPA;
        let x = inst(&mut rng, l);
        let p = ligerito::Params::compact_shape(n_prime);
        let tw = p.twiddles();
        let (root, state) = ligerito::commit(&p, &tw, &x.t_prime);
        let tr0 = start(&root);
        let mut tr = tr0.clone();
        let (rs, rso) = ringswitch::prove_factored(&x.w, &x.a, &x.t_prime, &mut tr);
        let lig = ligerito::prove(&p, &tw, &state, &x.t_prime, &rso.w0, &mut tr);
        assert_eq!(iopp_three(l, x.theta, &x.tau, &rs, &p, &tw, &root, &lig, &tr0).0, Ok(()));
        let n = p.levels.len();
        let bad = vec![
            ligerito::Params::compact_shape(n_prime + 1),
            ligerito::Params::compact_shape(n_prime - 1),
            ligerito::Params { levels: vec![(0, n_prime)], queries: vec![ligerito::QUERIES] },
            ligerito::Params { levels: p.levels.clone(), queries: vec![ligerito::QUERIES - 1; n] },
            ligerito::Params { levels: p.levels.clone(), queries: vec![ligerito::QUERIES; n + 1] },
            ligerito::Params { levels: vec![], queries: vec![] },
            ligerito::Params { levels: vec![(n_prime + 1, 0)], queries: vec![ligerito::QUERIES] },
        ];
        for q in &bad {
            let e = iopp_three(l, x.theta, &x.tau, &rs, q, &tw, &root, &lig, &tr0).0.unwrap_err();
            assert!(e.starts_with("ligerito"), "{:?}: {e}", q.levels);
            cases += 1;
        }
    }
    eprintln!("B34R R3: {cases} wrong Ligerito shapes, each refused alike in the three modes");
}

fn rows_and_c(rho_w: &[K], r_prime: &[K], rpp: &[K]) {
    let eq_rpp = eq_table(rpp);
    let (e, eq_rp) = (eq_table(rho_w), eq_table(r_prime));
    let rows = ringswitch::e_rows(rho_w, r_prime);
    assert_eq!(rows, ringswitch::shat_columns(&e, &eq_rp), "n′ = {}: e^row", rho_w.len());
    assert_eq!(dot(&eq_rpp, &rows), dot(&eq_rp, &ringswitch::a_vector(&e, &eq_rpp)), "n′ = {}: c", rho_w.len());
    assert_eq!(ringswitch::a_tilde_at(rho_w, &eq_rpp, r_prime), dot(&eq_rpp, &rows));
}

#[test]
fn r4_e_rows_and_c_at_larger_n_prime_and_structured_points() {
    let mut rng = Rng(2104);
    let mut cases = 0usize;
    for n in [17usize, 18, 19, 20, 21, 22] {
        let (rho_w, r_prime, rpp) = (rng.ks(n), rng.ks(n), rng.ks(KAPPA));
        rows_and_c(&rho_w, &r_prime, &rpp);
        rows_and_c(&rho_w, &rho_w, &rpp); // r′ = ρ_w
        let mixed: Vec<K> = (0..n).map(|i| if i % 3 == 0 { K::ZERO } else if i % 3 == 1 { K::ONE } else { rng.k() }).collect();
        rows_and_c(&mixed, &r_prime, &rpp);
        rows_and_c(&rho_w, &mixed, &rpp);
        rows_and_c(&vec![K::ONE; n], &vec![K::ZERO; n], &vec![K::ZERO; KAPPA]);
        cases += 5;
    }
    eprintln!("B34R R4: {cases} points, e^row and c equal to today's formula");
}
