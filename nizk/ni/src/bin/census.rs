//! Census of a v1 export.
//!
//! For one exported instance, runs the artifact's own matrix import and witness generation —
//! exactly what the DARK prover does before its first message — and reports:
//! - the committed integers `f = D·w` (z's range 1): min, max, the smallest `b` with
//!   `f ∈ [−2^{b−1}, 2^{b−1})`, a bit-length histogram and the largest entries;
//! - the same for the other blocks of `z`;
//! - `N_X`: the largest numerator `|a|` over the R1CS matrices `A, B, C`;
//! - the parameters that v1 derives from these (docs/PROTOCOL.md §6.8 for the error budget).
//!
//! Usage: `census <model> <data_dir> [scale_factor_bits = 75]`.
//! A human summary goes to stderr and one JSON object to stdout.
//!
//! The randomness of GPT-2's Freivalds round is set to zero: only the committed block and the
//! public block matter here, and the BitZ path drops the Freivalds blocks.

use std::path::PathBuf;
use std::time::Instant;

use model::F128;
use parse::mat::{Matrix, MatrixData};
use serde_json::json;
use spain::executor::{SpainExecutor, build_spain_executor};
use spain::prover::{ProverState, scale_factor};

const TOP: usize = 8;

fn bitlen(x: u128) -> u32 {
    128 - x.leading_zeros()
}

#[derive(Clone)]
struct Stats {
    count: u64,
    min: i128,
    max: i128,
    max_abs: u128,
    hist: Vec<u64>,          // hist[k] = entries whose |v| has bit length k (0..=128)
    top: Vec<(u128, usize)>, // largest |v|, with their index in the block, descending
}

impl Stats {
    fn new() -> Self {
        Stats { count: 0, min: 0, max: 0, max_abs: 0, hist: vec![0; 129], top: Vec::new() }
    }

    fn push(&mut self, idx: usize, v: i128) {
        if self.count == 0 {
            self.min = v;
            self.max = v;
        }
        self.count += 1;
        self.min = self.min.min(v);
        self.max = self.max.max(v);
        let a = v.unsigned_abs();
        self.max_abs = self.max_abs.max(a);
        self.hist[bitlen(a) as usize] += 1;
        if self.top.len() < TOP || a > self.top[self.top.len() - 1].0 {
            let pos = self.top.partition_point(|&(t, _)| t >= a);
            self.top.insert(pos, (a, idx));
            self.top.truncate(TOP);
        }
    }

    /// Smallest `b ≥ 1` with every entry in `[−2^{b−1}, 2^{b−1} − 1]`.
    fn b_min(&self) -> u32 {
        let from_max = if self.max > 0 { bitlen(self.max as u128) + 1 } else { 1 };
        let from_min = if self.min < 0 { bitlen(self.min.unsigned_abs() - 1) + 1 } else { 1 };
        from_max.max(from_min)
    }

    /// Number of entries whose `|v|` needs more than `k` bits.
    fn above(&self, k: u32) -> u64 {
        self.hist[(k as usize + 1)..].iter().sum()
    }

    fn json(&self) -> serde_json::Value {
        let hist: Vec<(usize, u64)> =
            self.hist.iter().enumerate().filter(|(_, c)| **c > 0).map(|(k, c)| (k, *c)).collect();
        json!({
            "count": self.count,
            "min": self.min.to_string(),
            "max": self.max.to_string(),
            "max_abs_bits": bitlen(self.max_abs),
            "b_min": if self.count > 0 { self.b_min() } else { 0 },
            "above_63_bits": self.above(63),
            "above_64_bits": self.above(64),
            "above_96_bits": self.above(96),
            "hist_bitlen": hist,
            "top": self.top.iter().map(|(a, i)| json!({"index": i, "bits": bitlen(*a)})).collect::<Vec<_>>(),
        })
    }
}

/// Stats over the rows `rows` of a dense witness matrix (all columns).
fn witness_stats(m: &Matrix<i128>, rows: std::ops::Range<usize>) -> Stats {
    let w = m.width();
    let mut s = Stats::new();
    match m.data() {
        MatrixData::Dense(v) => {
            for r in rows.clone() {
                for c in 0..w {
                    s.push(r - rows.start, v[r * w + c]);
                }
            }
        }
        MatrixData::COO(_) => panic!("census expects a dense witness"),
    }
    s
}

/// Stats over every stored entry of an R1CS matrix.
fn matrix_stats(m: &Matrix<i128>) -> (Stats, u64) {
    let mut s = Stats::new();
    let mut nnz = 0u64;
    match m.data() {
        MatrixData::COO(v) => {
            for (i, (_, _, val)) in v.iter().enumerate() {
                if *val != 0 {
                    nnz += 1;
                }
                s.push(i, *val);
            }
        }
        MatrixData::Dense(v) => {
            for (i, val) in v.iter().enumerate() {
                if *val != 0 {
                    nnz += 1;
                    s.push(i, *val);
                }
            }
        }
    }
    (s, nnz)
}

fn log2_add(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    hi + (1.0 + (lo - hi).exp2()).log2()
}

/// The parameters for a committed block of `n_w_raw` entries.
fn derived(n_w_raw: usize, bbar: u32) -> serde_json::Value {
    let n_w = n_w_raw.next_power_of_two();
    let k_w = n_w.trailing_zeros();
    let big_l = k_w + bbar.trailing_zeros(); // L = log ℓ
    let r1 = (3 * big_l + 4) / 5 - 1; // ⌈0.6·L⌉ − 1, in integers
    let r2 = big_l - r1;
    let grinding = r1.saturating_sub(18);
    let kappa0_log2 = ((5.0 * std::f64::consts::LN_2 / 3.0) * (257.0 + big_l as f64)).log2()
        + r1 as f64
        - 127.0;
    json!({
        "bbar": bbar, "n_w": n_w, "k_w": k_w, "log2_ell": big_l,
        "r1": r1, "r2": r2, "n_prime": big_l as i64 - 7, "a_prime_bits": 128 - r1,
        "grinding_round1": grinding, "kappa0_log2": kappa0_log2,
        "kappa0_after_grinding_log2": kappa0_log2 - grinding as f64,
        "ok_ell1_le_nw": r1 <= k_w, "ok_r2_ge_7": r2 >= 7,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: census <model> <data_dir> [scale_factor_bits = 75]");
        std::process::exit(2);
    }
    let model_name = args[1].clone();
    let data_dir = PathBuf::from(&args[2]);
    let sfb: u32 = args.get(3).map(|s| s.parse().expect("scale_factor_bits")).unwrap_or(75);

    let t = Instant::now();
    let (wit_exec, metadata) = build_spain_executor::<F128>(model_name.clone(), data_dir, true);
    let mut prover: ProverState<i128, F128, SpainExecutor<F128, i128>> = ProverState::new(
        wit_exec,
        scale_factor::<F128>(sfb as usize),
        metadata.clone(),
        1,
        false,
    );
    let t_matrices = t.elapsed().as_secs_f64();

    let mats = prover.r1cs_matrices_int.as_ref().expect("matrices");
    let (m_rows, n_cols) = (mats.a.height(), mats.a.width());
    let (sa, nnz_a) = matrix_stats(&mats.a);
    let (sb, nnz_b) = matrix_stats(&mats.b);
    let (sc, nnz_c) = matrix_stats(&mats.c);
    let n_x_bits = bitlen(sa.max_abs.max(sb.max_abs).max(sc.max_abs));

    let t = Instant::now();
    prover.compute_commit_witness();
    let t_commit = t.elapsed().as_secs_f64();
    let committed = {
        let w = prover.witness.as_ref().expect("commit witness");
        witness_stats(w, 0..w.height())
    };
    let committed_rows = prover.witness.as_ref().unwrap().height();

    let t = Instant::now();
    prover.set_randomness(vec![0f64.to_bits(); metadata.num_random_values]);
    prover.compute_full_witness();
    let t_full = t.elapsed().as_secs_f64();
    let z = prover.witness.as_ref().expect("full witness");
    let ranges = metadata.get_ranges();
    let blocks: Vec<Stats> = ranges.iter().map(|r| witness_stats(z, r.clone())).collect();
    let public_only = witness_stats(z, 0..metadata.num_public_values);

    // The committed block must be the same integers whichever way it is computed.
    let same_committed = blocks.get(1).map(|b| {
        b.count == committed.count && b.min == committed.min && b.max == committed.max
    });

    let b = committed.b_min();
    let bbar_min = b.next_power_of_two();

    // U′ of docs/PROTOCOL.md §6.8, in log2, with N_max = max(N_X, 2^{b−1}, D).
    let log_nmax = (n_x_bits as f64).max((b - 1) as f64).max(sfb as f64);
    let inner = log2_add((n_cols as f64).log2() + 2.0 * log_nmax, 2.0 * sfb as f64);
    let log_u = log2_add(
        (m_rows as f64).log2() + 2.0 * (n_cols as f64).log2() + 4.0 * log_nmax + 2.0 * inner,
        8.0 * sfb as f64,
    );
    let floor_term = (log_u / 127.0).floor();
    let kappa_q_log2 = floor_term.log2() - 119.0;

    let checks = json!({
        "b_le_128": b <= 128,
        "n_x_le_2_96": n_x_bits <= 96,
        "d_le_2_96": sfb <= 96,
        "m_n_le_2_32": (m_rows as u64) <= (1u64 << 32) && (n_cols as u64) <= (1u64 << 32),
    });

    let out = json!({
        "model": model_name,
        "scale_factor_bits": sfb,
        "seconds": {"matrices": t_matrices, "commit_witness": t_commit, "full_witness": t_full},
        "metadata": {
            "num_public_values": metadata.num_public_values,
            "num_random_values": metadata.num_random_values,
            "num_witness_values": metadata.num_witness_values,
            "num_secondary_witness_values": metadata.num_secondary_witness_values,
            "num_secondary_constraint_variables": metadata.num_secondary_constraint_variables,
        },
        "r1cs": {"m": m_rows, "n": n_cols, "nnz": [nnz_a, nnz_b, nnz_c],
                 "n_x_bits": n_x_bits, "a": sa.json(), "b": sb.json(), "c": sc.json()},
        "committed": committed.json(),
        "committed_rows": committed_rows,
        "committed_matches_full_range1": same_committed,
        "z_blocks": blocks.iter().map(|s| s.json()).collect::<Vec<_>>(),
        "z_public_only": public_only.json(),
        "b": b,
        "derived_bbar_min": derived(metadata.num_witness_values, bbar_min),
        "derived_bbar_128": derived(metadata.num_witness_values, 128),
        "u_prime_log2": log_u,
        "kappa_q_log2_upper": kappa_q_log2,
        "checks": checks,
    });

    eprintln!(
        "{model_name}: committed {} entries, b_min = {b} (b̄ ≥ {bbar_min}), {} entries have |f| ≥ 2^63; \
         N_X = 2^{n_x_bits}; m = {m_rows}, n = {n_cols}; log2 U′ = {log_u:.1}; κ_q < 2^{kappa_q_log2:.1}",
        committed.count,
        committed.above(63),
    );
    println!("{}", serde_json::to_string(&out).unwrap());
}
