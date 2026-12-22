//! Π_BitZ's error budget, Ligerito shapes, and Π_BitZ end to end. One JSON line per item.
//!
//! - `phase5-bench budget`: the full budget for `ℓ = 2^21 … 2^33` (`b = 128`, `k_w = 14 … 26`),
//!   Π_IOR's rows with their uniform bounds. Exit code 1 if any round is above `2^{−100}` after
//!   grinding.
//! - `phase5-bench shapes`: expected Ligerito proof sizes, default against compact shape.
//! - `phase5-bench e2e [max_log_l]`: commit, prove and verify Π_BitZ on random `f⁺` and a random
//!   claim, at `ℓ = 2^21, 2^24, 2^28, 2^33` up to `max_log_l` (default 24); `e2e 1LL` runs `ℓ = 2^LL` only.
//! - `phase5-bench commit [max_log_l]`: the commitment alone, same sizes, with its timing spans
//!   (`commit_timing_s` under `BITZ_TIMING=1`) and the root, in hex.

use std::time::Instant;

use bitz::fq::Fq;
use bitz::params::{Params, ior_rows_uniform};
use bitz::{gkr, ligerito, pcs, timing};
use serde_json::json;
use transcript::Transcript;

fn rng_u128(n: usize, seed: u64) -> Vec<u128> {
    let mut s = seed;
    let mut next = move || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    (0..n).map(|_| ((next() as u128) << 64) | next() as u128).collect()
}

fn budget() -> bool {
    let mut ok = true;
    for k_w in 14..=26 {
        let p = Params::new(k_w, 128).expect("parameters");
        // Π_IOR's round counts depend on the instance; the per-round errors do not.
        let mut rows = ior_rows_uniform(0, k_w + 1);
        rows.extend(p.error_budget());
        let worst = rows.iter().max_by(|a, b| a.after_grinding().total_cmp(&b.after_grinding())).unwrap();
        let pass = rows.iter().all(|r| r.after_grinding() <= -100.0);
        ok &= pass;
        println!(
            "{}",
            json!({"log_l": p.l, "k_w": k_w, "r1": p.r1, "r2": p.r2, "a": p.a, "grind1": p.grind1,
                   "ligerito": p.lig.levels, "pass": pass,
                   "worst": {"round": worst.round, "log2_after_grinding": worst.after_grinding()},
                   "rows": rows.iter().map(|r| json!({"round": r.round, "log2_error": (r.log2_error * 100.0).round() / 100.0,
                                                    "grinding": r.grinding, "count": r.count})).collect::<Vec<_>>()})
        );
    }
    ok
}

fn shapes() {
    for n in 14..=26 {
        let (d, c) = (ligerito::Params::default_shape(n), ligerito::Params::compact_shape(n));
        println!(
            "{}",
            json!({"n_prime": n, "default": d.levels, "default_bytes": d.expected_proof_bytes().round(),
                   "compact": c.levels, "compact_bytes": c.expected_proof_bytes().round()})
        );
    }
}

fn e2e(max_log_l: usize, commit_only: bool) {
    let sizes: Vec<usize> = if max_log_l > 100 { vec![max_log_l - 100] } else { [21usize, 24, 28, 33].into_iter().filter(|l| *l <= max_log_l).collect() };
    for l in sizes {
        let p = Params::new(l - 7, 128).expect("parameters");
        let tw = p.lig.twiddles();
        let f_plus = rng_u128(1 << p.k_w, l as u64);
        timing::reset();
        let t0 = Instant::now();
        let (root, committed) = pcs::commit(&p, &tw, &f_plus).unwrap();
        let commit_s = t0.elapsed().as_secs_f64();
        let commit_timing = timing::json();
        if commit_only {
            println!(
                "{}",
                json!({"log_l": l, "k_w": p.k_w, "ligerito": p.lig.levels, "root": root.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                       "commit_s": commit_s, "threads": rayon::current_num_threads(), "commit_timing_s": commit_timing})
            );
            continue;
        }
        let q = Transcript::new(b"q", &[l as u8; 32]).challenge_prime_p("q");
        let fq = Fq::new(q);
        let beta_w: Vec<u128> = rng_u128(p.k_w, 99).iter().map(|x| x % q).collect();
        let e = fq.eq_table(&beta_w);
        let mu = f_plus.iter().zip(&e).fold(0, |acc, (f, w)| fq.add(acc, fq.mul(f % q, *w)));
        drop(e);

        let mut tp = Transcript::new(b"bench", &[0; 32]);
        tp.absorb("ior/commitment", &root);
        timing::reset();
        let t0 = Instant::now();
        let proof = pcs::prove(&p, &tw, &committed, q, &beta_w, &mut tp);
        let prove_s = t0.elapsed().as_secs_f64();
        let prove_timing = timing::json();
        drop(committed);
        let mut tv = Transcript::new(b"bench", &[0; 32]);
        tv.absorb("ior/commitment", &root);
        let t0 = Instant::now();
        let res = pcs::verify(&p, &tw, &root, q, mu, &beta_w, &proof, &mut tv);
        let verify_s = t0.elapsed().as_secs_f64();
        let [rounds, gkr, rs, lig] = proof.size_bytes();
        println!(
            "{}",
            json!({"log_l": l, "k_w": p.k_w, "r1": p.r1, "r2": p.r2, "ligerito": p.lig.levels,
                   "accepted": res.is_ok(), "reason": res.err(),
                   "commit_s": commit_s, "commit_timing_s": commit_timing, "prove_s": prove_s, "verify_s": verify_s,
                   "proof_bytes": rounds + gkr + rs + lig,
                   "proof_bytes_by_part": {"rounds_1_2": rounds, "gkr": gkr, "preliminary_and_ring_switch": rs, "ligerito": lig},
                   "gkr_max_log": gkr::last_max_log(), "threads": rayon::current_num_threads(), "prove_timing_s": prove_timing})
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("budget") => {
            if !budget() {
                std::process::exit(1);
            }
        }
        Some("shapes") => shapes(),
        Some("e2e") => e2e(args.get(2).map(|a| a.parse().unwrap()).unwrap_or(24), false),
        Some("commit") => e2e(args.get(2).map(|a| a.parse().unwrap()).unwrap_or(24), true),
        _ => {
            eprintln!("usage: phase5-bench budget | shapes | e2e [max_log_l] | commit [max_log_l]");
            std::process::exit(2);
        }
    }
}
