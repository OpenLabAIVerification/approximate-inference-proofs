//! Phase-4 costs of the three sub-protocols alone, at the sizes of the test instances (`ℓ = 2^21` for
//! softmax up to `2^28` for gelu and GPT-2 seq-2). One JSON line per measurement.
//!
//! Usage: phase4-bench [max_log_l]   (default 24; 28 needs several GB)

use std::time::Instant;

use bitz::{gkr, ligerito, ringswitch};
use gf128::Gf128 as K;
use serde_json::json;
use transcript::Transcript;

fn rng_vec(n: usize, seed: u64) -> Vec<K> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            K((z as u128) << 64 | (z ^ (z >> 31)) as u128)
        })
        .collect()
}

/// `r₁ = ⌈0.6·L⌉ − 1` and `r₂ = L − r₁` (`θ = 0.6`; docs/PROTOCOL.md §5.1.2).
fn split(l: usize) -> (usize, usize) {
    let r1 = (6 * l).div_ceil(10) - 1;
    (r1, l - r1)
}

fn main() {
    let max_log_l: usize = std::env::args().nth(1).map(|a| a.parse().unwrap()).unwrap_or(24);
    for l in [21usize, 24, 28].into_iter().filter(|l| *l <= max_log_l) {
        let n_prime = l - ringswitch::KAPPA;

        // Ligerito on t′ ∈ K^{2^{n′}}, with w_0 = eq(r′, ·) as Π_BitZ uses it.
        let p = ligerito::Params::default_shape(n_prime);
        let tw = p.twiddles();
        let t = rng_vec(1 << n_prime, l as u64);
        let rp = rng_vec(n_prime, 7);
        let w = bitz::util::eq_table(&rp);
        let sigma = bitz::util::dot(&w, &t);
        let t0 = Instant::now();
        let (root, state) = ligerito::commit(&p, &tw, &t);
        let commit_s = t0.elapsed().as_secs_f64();
        let mut tp = Transcript::new(b"bench", &[0; 32]);
        let t0 = Instant::now();
        let proof = ligerito::prove(&p, &tw, &state, &t, &w, &mut tp);
        let prove_s = t0.elapsed().as_secs_f64();
        drop(state);
        let mut tv = Transcript::new(b"bench", &[0; 32]);
        let t0 = Instant::now();
        let ok = ligerito::verify(&p, &tw, &root, &w, sigma, &proof, &mut tv).is_ok();
        let verify_s = t0.elapsed().as_secs_f64();
        println!(
            "{}",
            json!({"part": "ligerito", "log_l": l, "n_prime": n_prime, "levels": p.levels, "accepted": ok,
                   "commit_s": commit_s, "prove_s": prove_s, "verify_s": verify_s,
                   "proof_bytes": proof.size_bytes(),
                   "opening_bytes": proof.openings.iter().map(|o| o.size_bytes()).collect::<Vec<_>>()})
        );
        drop((t, w, proof));

        // Preliminary sum-check + ring switch on random τ and g.
        let tau = rng_vec(1 << l, 100 + l as u64);
        let g = rng_vec(1 << n_prime, 200 + l as u64);
        let mut tp = Transcript::new(b"bench", &[0; 32]);
        let t0 = Instant::now();
        let (proof, _) = ringswitch::prove(&tau, &g, &mut tp);
        let prove_s = t0.elapsed().as_secs_f64();
        let theta = {
            // ⟨τ, g⟩ from the proof's first round: h_1(0) + h_1(1).
            proof.pre[0].iter().fold(proof.pre[0][0], |a, c| a + *c)
        };
        let mut tv = Transcript::new(b"bench", &[0; 32]);
        let t0 = Instant::now();
        let tau_ref = &tau;
        let ok = ringswitch::verify(l, theta, &|rho: &[K]| bitz::util::mle(tau_ref, rho), &proof, &mut tv).is_ok();
        let verify_s = t0.elapsed().as_secs_f64();
        println!(
            "{}",
            json!({"part": "preliminary sum-check + ring switch", "log_l": l, "accepted": ok,
                   "prove_s": prove_s, "verify_s_including_full_tau_mle": verify_s, "proof_bytes": proof.size_bytes()})
        );
        drop((tau, proof));

        // GKR with the θ = 0.6 split.
        let (r1, r2) = split(l);
        let lambda: Vec<u128> = rng_vec(1 << r1, 300).iter().map(|x| x.0 >> (r1 + 1)).collect();
        let l2 = 1usize << r2;
        let t0 = Instant::now();
        let mut mu = vec![0u128; l2];
        for (row, lam) in lambda.iter().enumerate() {
            for (col, m) in mu.iter_mut().enumerate() {
                if bitz::util::bit(&g, row * l2 + col) {
                    *m += lam;
                }
            }
        }
        let mu_s = t0.elapsed().as_secs_f64();
        let mut tp = Transcript::new(b"bench", &[0; 32]);
        let t0 = Instant::now();
        let (proof, _) = gkr::prove(&lambda, &g, r2, &mut tp);
        let prove_s = t0.elapsed().as_secs_f64();
        let mut tv = Transcript::new(b"bench", &[0; 32]);
        let t0 = Instant::now();
        let ok = gkr::verify(&lambda, &mu, &proof, &mut tv).is_ok();
        let verify_s = t0.elapsed().as_secs_f64();
        println!(
            "{}",
            json!({"part": "gkr", "log_l": l, "r1": r1, "r2": r2, "accepted": ok, "column_sums_s": mu_s,
                   "prove_s": prove_s, "verify_s": verify_s, "proof_bytes": proof.size_bytes()})
        );
    }
}
