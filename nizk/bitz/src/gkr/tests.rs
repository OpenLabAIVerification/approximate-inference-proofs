//! GKR alone, on random `λ`, `H`, with `μ_col` computed honestly.
//! Completeness, and rejection when one `μ_col` is changed by `±1` (staying in range). The output
//! claim `⟨τ, g⟩ = θ_lin` is checked directly against `g`, as Π_iopp would.

use super::*;
use crate::testrng::Rng;
use crate::util::mle;

const R1: usize = 6;
const R2: usize = 7;

struct Inst {
    lambda: Vec<u128>,
    g: Vec<K>,
    mu: Vec<u128>,
}

/// `λ < 2^{a}` with `a = 128 − r₁` as for `q′ ∈ P′`, random bits, honest column sums.
fn instance(rng: &mut Rng, r1: usize, r2: usize) -> Inst {
    let a = 128 - r1 as u32;
    let lambda: Vec<u128> = (0..1usize << r1).map(|_| rng.k().0 >> (128 - a + 1)).collect();
    let g = rng.ks((1usize << (r1 + r2)) / 128);
    let l2 = 1usize << r2;
    let mu = (0..l2)
        .map(|col| (0..1usize << r1).filter(|row| bit(&g, row * l2 + col)).map(|row| lambda[row]).sum())
        .collect();
    Inst { lambda, g, mu }
}

fn g_table(g: &[K]) -> Vec<K> {
    (0..g.len() * 128).map(|p| K(bit(g, p) as u128)).collect()
}

/// The claim on g holds.
fn final_claim_holds(out: &Output, g: &[K]) -> bool {
    dot(&out.tau_vector(), &g_table(g)) == out.theta_lin
}

#[test]
fn gkr_is_complete_and_its_output_claim_is_true() {
    let mut rng = Rng(51);
    for (r1, r2) in [(1usize, 7usize), (3, 7), (R1, R2), (4, 9)] {
        let inst = instance(&mut rng, r1, r2);
        let mut tp = Transcript::new(b"gkr-test", &[0; 32]);
        let (proof, pout) = prove(&inst.lambda, &inst.g, r2, &mut tp);
        let mut tv = Transcript::new(b"gkr-test", &[0; 32]);
        let vout = verify(&inst.lambda, &inst.mu, &proof, &mut tv).unwrap();
        assert_eq!(pout, vout);
        assert_eq!(tp, tv);
        assert!(final_claim_holds(&vout, &inst.g), "(r₁, r₂) = ({r1}, {r2})");
        // The top layer is ζ^{μ_col}: the honest prover's products match the column sums.
        let ls = layers(&vout.y, &inst.g, r2);
        let top: Vec<K> = inst.mu.iter().map(|m| zeta_pow(*m)).collect();
        assert_eq!(ls.last().unwrap(), &top);
        // τ̃(ρ) by its O(ℓ₁) formula equals the MLE of the full τ.
        let rho = rng.ks(r1 + r2);
        assert_eq!(vout.tau_at(&rho), mle(&vout.tau_vector(), &rho));
    }
}

#[test]
fn the_streaming_prover_gives_the_same_proof_as_the_direct_one() {
    // Every memory bound, from fully streamed (0) to fully materialized, on shapes with
    // ℓ₁ < 8 (partial bytes), ℓ₁ = 8 and larger.
    let mut rng = Rng(55);
    for (r1, r2) in [(1usize, 7usize), (2, 7), (3, 7), (4, 8), (6, 7), (5, 9)] {
        let inst = instance(&mut rng, r1, r2);
        let mut td = Transcript::new(b"gkr-stream", &[0; 32]);
        let (pd, od) = prove_direct(&inst.lambda, &inst.g, r2, &mut td);
        for max_log in [0usize, 3, 5, 9, 26] {
            let mut ts = Transcript::new(b"gkr-stream", &[0; 32]);
            let (ps, os) = prove_with(&inst.lambda, &inst.g, r2, &mut ts, max_log);
            assert_eq!(ps, pd, "(r₁, r₂) = ({r1}, {r2}), max_log = {max_log}");
            assert_eq!(os, od);
            assert_eq!(ts, td);
        }
        let mut tv = Transcript::new(b"gkr-stream", &[0; 32]);
        assert!(final_claim_holds(&verify(&inst.lambda, &inst.mu, &pd, &mut tv).unwrap(), &inst.g));
    }
}

#[test]
fn the_streaming_prover_gives_the_same_proof_at_every_shape_and_memory_bound() {
    // Every (d, j) class pattern of the byte tables, the buckets, the d > 3 products and the
    // stored layers. r₁ = 1 … 8 (ℓ₁ < 8 included), r₂ = 7, 8, every memory bound from fully
    // streamed (0, where rounds j ≥ i take the entry-by-entry path) to fully stored.
    let mut rng = Rng(56);
    for r2 in [7usize, 8] {
        for r1 in 1usize..=8 {
            let inst = instance(&mut rng, r1, r2);
            let mut td = Transcript::new(b"gkr-stream-all", &[0; 32]);
            let (pd, od) = prove_direct(&inst.lambda, &inst.g, r2, &mut td);
            for max_log in 0..=r1 + r2 + 1 {
                let mut ts = Transcript::new(b"gkr-stream-all", &[0; 32]);
                let (ps, os) = prove_with(&inst.lambda, &inst.g, r2, &mut ts, max_log);
                assert_eq!(ps, pd, "(r₁, r₂) = ({r1}, {r2}), max_log = {max_log}");
                assert_eq!(os, od);
                assert_eq!(ts, td);
            }
        }
    }
}

#[test]
fn gruen_rounds_match_the_generic_materialized_rounds() {
    // `sumcheck::prove_eq_rounds` against the generic sum-check on `T0`, `T1` and
    // `pref·eq` that `prove_layer` ran before, on random tables: row-major (k ≤ i: row rounds,
    // then column rounds) and single-row (k > i), rows of fewer than 4 entries and of 4 or more
    // (the 4-wide path), and tables large enough for the parallel path (`r₂ = 9`, `i − k = 5`).
    let mut rng = Rng(60);
    let mut cases = 0;
    for r2 in [0usize, 1, 2, 3, 7, 9] {
        for i in 0..=5 {
            let n = i + r2;
            for k in 0..=n {
                let len = 1usize << (n - k);
                let (t0, t1) = (rng.ks(len), rng.ks(len));
                let (alpha, pref) = (rng.ks(n), rng.k());
                let seed = [(r2 * 64 + i * 8 + k) as u8; 32];
                let mut tg = Transcript::new(b"gruen", &seed);
                let want = materialized_rounds_generic(t0.clone(), t1.clone(), i, k, r2, &alpha, pref, &mut tg);
                let (mut g0, mut g1) = (t0, t1);
                let w = if k <= i { 1 << r2 } else { len };
                let e = sumcheck::eq_rounds_table(&alpha[k..n], w, len);
                let mut tt = Transcript::new(b"gruen", &seed);
                let (rounds, ch) = sumcheck::prove_eq_rounds(&mut g0, &mut g1, e, w, &alpha[k..n], pref, &mut tt, &format!("gkr/{i}/sc"), k);
                assert_eq!((rounds.polys, ch, g0[0], g1[0]), want, "r₂ {r2}, i {i}, k {k}");
                assert_eq!(tt, tg);
                cases += 1;
            }
        }
    }
    assert_eq!(cases, (0..=5).map(|i| [0, 1, 2, 3, 7, 9].iter().map(|r2| i + r2 + 1).sum::<usize>()).sum::<usize>());
}

#[test]
fn several_column_blocks_give_the_same_proof() {
    // ℓ₂ = 2^13 is four of `runs`' column blocks; the other tests have one. r₁ = 9 reaches chunks
    // of more than `MAX_PREBUILT_GROUPS` groups, whose tables are rebuilt per block.
    let mut rng = Rng(59);
    for r1 in [2usize, 4, 5, 9] {
        let r2 = 13;
        let inst = instance(&mut rng, r1, r2);
        let leaves = leaves_for(&inst, r1, r2);
        for i in 0..r1 {
            let alpha = rng.ks(i + r2);
            let entry = |m: usize| leaves.entry(i + 1, m);
            for j in 0..i {
                let (r, pref) = (rng.ks(j), rng.k());
                let want = sumcheck::interpolate(&stream_round(i + r2, &r, &alpha, pref, &entry));
                assert_eq!(leaves.round_coeffs(i, j, r2, &r, &alpha, pref), want, "round: r₁ {r1}, i {i}, j {j}");
            }
            for k in 0..=i {
                let r = rng.ks(k);
                assert_eq!(leaves.bound_tables(i, k, r2, &r), row_major(bound_direct(&leaves, i, k, r2, &r), r2), "bound: r₁ {r1}, i {i}, k {k}");
            }
        }
        let mut td = Transcript::new(b"gkr-blocks", &[0; 32]);
        let (pd, _) = prove_direct(&inst.lambda, &inst.g, r2, &mut td);
        for max_log in [r2, r2 + 2, r1 + r2] {
            let mut ts = Transcript::new(b"gkr-blocks", &[0; 32]);
            assert_eq!(prove_with(&inst.lambda, &inst.g, r2, &mut ts, max_log).0, pd, "r₁ {r1}, max_log {max_log}");
            assert_eq!(ts, td);
        }
    }
}

fn leaves_for(inst: &Inst, r1: usize, r2: usize) -> Leaves {
    let y = y_values(&inst.lambda);
    Leaves { cb: Bytes::new(&inst.g, 1 << r1, 1 << r2), lut: luts(&y), r1 }
}

/// `bound_direct`'s tables (index `bh + rows·c`) in `bound_tables`' row-major order (`c + ℓ₂·bh`).
fn row_major((t0, t1): (Vec<K>, Vec<K>), r2: usize) -> (Vec<K>, Vec<K>) {
    let l2 = 1usize << r2;
    let rows = t0.len() / l2;
    let tr = |t: Vec<K>| (0..t.len()).map(|x| t[(x >> r2) + rows * (x & (l2 - 1))]).collect();
    (tr(t0), tr(t1))
}

#[test]
fn the_group_major_bytes_hold_the_bits() {
    let mut rng = Rng(57);
    for (r1, r2) in [(0usize, 7usize), (1, 7), (2, 7), (3, 7), (4, 8), (6, 9)] {
        let inst = instance(&mut rng, r1, r2);
        let (l1, l2) = (1usize << r1, 1usize << r2);
        let b = Bytes::new(&inst.g, l1, l2);
        assert_eq!(b.data.len(), l1.div_ceil(8) * l2);
        for grp in 0..l1.div_ceil(8) {
            for col in 0..l2 {
                let want = (0..8).filter(|k| 8 * grp + k < l1 && bit(&inst.g, (8 * grp + k) * l2 + col)).fold(0, |a, k| a | 1 << k);
                assert_eq!(b.byte(col, grp), want, "(r₁, r₂) = ({r1}, {r2}), group {grp}, column {col}");
                assert_eq!(b.group(grp)[col] as usize, want);
            }
        }
    }
}

#[test]
fn rounds_and_bound_from_byte_tables_match_the_entrywise_code() {
    // Each streamed round j < i (byte tables, buckets, d > 3 products) against `stream_round`,
    // each `bound` with k ≤ i against `bound_direct`, and the stored layers against `bound` at k = 0.
    let mut rng = Rng(58);
    for r2 in [7usize, 8] {
        for r1 in 1usize..=9 {
            let inst = instance(&mut rng, r1, r2);
            let leaves = leaves_for(&inst, r1, r2);
            for i in 0..r1 {
                let n = i + r2;
                let alpha = rng.ks(n);
                let entry = |m: usize| leaves.entry(i + 1, m);
                for j in 0..i {
                    let r = rng.ks(j);
                    let pref = rng.k();
                    let want = sumcheck::interpolate(&stream_round(n, &r, &alpha, pref, &entry));
                    assert_eq!(leaves.round_coeffs(i, j, r2, &r, &alpha, pref), want, "round: r₁ {r1}, r₂ {r2}, i {i}, j {j}");
                }
                for k in 0..=i {
                    let r = rng.ks(k);
                    assert_eq!(leaves.bound_tables(i, k, r2, &r), row_major(bound_direct(&leaves, i, k, r2, &r), r2), "bound: r₁ {r1}, r₂ {r2}, i {i}, k {k}");
                }
            }
            for top in [1, r1 / 2 + 1, r1] {
                let stored = leaves.stored_layers(top, r2);
                for (i, t) in stored.into_iter().enumerate() {
                    assert_eq!(t.unwrap(), row_major(bound_direct(&leaves, i, 0, r2, &[]), r2), "stored: r₁ {r1}, r₂ {r2}, top {top}, i {i}");
                }
            }
        }
    }
}

#[test]
fn a_column_sum_off_by_one_is_rejected() {
    let mut rng = Rng(52);
    let inst = instance(&mut rng, R1, R2);
    let mut tp = Transcript::new(b"gkr-test", &[0; 32]);
    let (proof, _) = prove(&inst.lambda, &inst.g, R2, &mut tp);
    for col in [0usize, 1, 63, (1 << R2) - 1] {
        for delta in [1i8, -1] {
            let mut mu = inst.mu.clone();
            if delta > 0 {
                mu[col] += 1;
            } else if mu[col] > 0 {
                mu[col] -= 1;
            } else {
                continue;
            }
            let mut tv = Transcript::new(b"gkr-test", &[0; 32]);
            match verify(&inst.lambda, &mu, &proof, &mut tv) {
                Err(e) => assert!(e.starts_with("gkr"), "{e}"),
                Ok(out) => assert!(!final_claim_holds(&out, &inst.g), "μ_{col} {delta:+} accepted"),
            }
        }
    }
}

#[test]
fn a_consistent_proof_for_other_bits_is_caught_only_by_the_output_claim() {
    // A prover runs GKR honestly for bits H′ (one bit flipped) and sends H′'s column sums. GKR
    // accepts, since it is consistent; the output claim is false for the committed H. In Π_BitZ the
    // ring switch and Ligerito check that claim against the commitment.
    let mut rng = Rng(53);
    let inst = instance(&mut rng, R1, R2);
    let mut g2 = inst.g.clone();
    g2[5].0 ^= 1 << 17;
    let l2 = 1usize << R2;
    let mu2: Vec<u128> = (0..l2)
        .map(|col| (0..1usize << R1).filter(|row| bit(&g2, row * l2 + col)).map(|row| inst.lambda[row]).sum())
        .collect();
    let mut tp = Transcript::new(b"gkr-test", &[0; 32]);
    let (proof, _) = prove(&inst.lambda, &g2, R2, &mut tp);
    let mut tv = Transcript::new(b"gkr-test", &[0; 32]);
    let out = verify(&inst.lambda, &mu2, &proof, &mut tv).unwrap();
    assert!(final_claim_holds(&out, &g2));
    assert!(!final_claim_holds(&out, &inst.g));
}

#[test]
fn tampered_layers_are_rejected() {
    let mut rng = Rng(54);
    let inst = instance(&mut rng, R1, R2);
    let mut tp = Transcript::new(b"gkr-test", &[0; 32]);
    let (proof, _) = prove(&inst.lambda, &inst.g, R2, &mut tp);
    let mut cases = Vec::new();
    for i in [0, R1 / 2, R1 - 1] {
        let mut b = proof.clone();
        b.layers[i].a0 += K::ONE;
        cases.push(b);
        let mut b = proof.clone();
        b.layers[i].a1 += K::ONE;
        cases.push(b);
        let mut b = proof.clone();
        b.layers[i].rounds[0][3] += K::ONE;
        cases.push(b);
    }
    let mut b = proof.clone();
    b.layers.pop();
    cases.push(b);
    for bad in cases {
        let mut tv = Transcript::new(b"gkr-test", &[0; 32]);
        match verify(&inst.lambda, &inst.mu, &bad, &mut tv) {
            Err(_) => {}
            Ok(out) => assert!(!final_claim_holds(&out, &inst.g)),
        }
    }
    // A different λ (the verifier's own, from q′) changes y and so the claim.
    let mut lam = inst.lambda.clone();
    lam[0] ^= 1;
    let mut tv = Transcript::new(b"gkr-test", &[0; 32]);
    match verify(&lam, &inst.mu, &proof, &mut tv) {
        Err(_) => {}
        Ok(out) => assert!(!final_claim_holds(&out, &inst.g)),
    }
}

#[test]
fn the_memory_target_picks_the_largest_bound_that_fits() {
    // Shapes of the witness oracle at L = 31, 34, 37, 38 (r₁ = 18, 20, 22, 22).
    for (r1, r2) in [(18usize, 13usize), (20, 14), (22, 15), (22, 16)] {
        let n_prime = r1 + r2 - 7;
        let u = 1u64 << (r1 + r2 - 3); // ℓ/8 bytes
        assert_eq!(default_max_log(r1, r2), n_prime);
        let s = |ml: usize| stage_bytes(r1, r2, ml);
        // t′ and the bytes, plus tables of 4·U, 2·U, U at the three bounds, plus the byte tables
        // (512 B per row) and y.
        let small = (512u64 << r1) + (16u64 << r1);
        assert_eq!(s(n_prime), 6 * u + small);
        assert_eq!(s(n_prime - 1), 4 * u + small);
        assert_eq!(s(n_prime - 2), 3 * u + small);
        assert_eq!(max_log_for_target(r1, r2, u64::MAX), (n_prime, true));
        assert_eq!(max_log_for_target(r1, r2, s(n_prime)), (n_prime, true));
        assert_eq!(max_log_for_target(r1, r2, s(n_prime) - 1), (n_prime - 1, true));
        assert_eq!(max_log_for_target(r1, r2, s(n_prime - 1) - 1), (n_prime - 2, true));
        assert_eq!(max_log_for_target(r1, r2, s(n_prime - 2) - 1), (n_prime - 2, false), "never below n′ − 2");
    }
    // A tiny shape: the bound never goes below r₂.
    assert_eq!(max_log_for_target(3, 9, 0), (9, false));
    assert_eq!(default_max_log(3, 9), 9);
    // With 0.7 × 180 GiB the witness oracle at L = 37 keeps the default bound and at
    // L = 38 takes n′ − 2.
    let target = (0.7 * 180.0 * (1u64 << 30) as f64) as u64;
    assert_eq!(max_log_for_target(22, 15, target), (30, true));
    assert_eq!(max_log_for_target(22, 16, target), (29, true));
}
