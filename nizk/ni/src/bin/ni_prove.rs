//! Prove one exported instance non-interactively.
//!
//! Writes `<out>/statement.bin` (z's public block: the `in` it computed on and the claimed `out`;
//! a verifier uses only `out`, and derives `in` itself) and
//! `<out>/proof.bin`, and prints one JSON summary line on stdout.

use std::path::PathBuf;

use clap::Parser;
use ni::prover::Config;
use ni::select::Pcs;
use ni::statement::{B_DEFAULT, D_BITS_DEFAULT, EPS_DEFAULT};
use rug::{Integer, Rational};
use serde_json::json;

/// The environment variables `ni-prove` reads, with their defaults (in `--help`).
const ENV_HELP: &str = "Environment (each variable is read only when its option is not given, and none changes a byte of the proof or the statement):
  BITZ_LEAN=0|1             v2: the reference (0) or the lean (1) prover; unset: lean (reference with --cheat)  [--prover]
  BITZ_LEAN_J=J             v2, lean prover: J, 0 to 8; unset: 1  [--lean-j]
  BITZ_W_STORE=disk|memory  v2: where the witness oracle's commitment is kept; unset: disk  [--w-store]
  BITZ_W_SCRATCH=DIR        v2, disk store: where its subdirectory is made; unset: the --out directory  [--w-scratch]
  BITZ_W_KEEP=1             v2, disk store, debug: keep the scratch files; unset: deleted when the proof is done
  BITZ_W_NOSYNC=1           v2, disk store: leave the flushing to the kernel; unset: each file flushed and dropped from the page cache
  BITZ_GKR_MAX_LOG=N        the openings' GKR table bound; unset: from BITZ_MEM_TARGET_GIB  [--gkr-max-log]
  BITZ_MEM_TARGET_GIB=G|auto|off  the GKR bound from a memory target; unset: auto under v2, off (n′) under v1  [--mem-target-gib]
  SPAIN_STREAM_BATCH_MIB=N  v2, streamed matrices: the reader's batch, MiB; unset: 16
  SPAIN_STREAM_KEEP_CACHE=1 v2, streamed matrices: keep the compact files' pages in the page cache; unset: dropped
  BITZ_TIMING=1             per-stage seconds in the summary (bitz_timing, prep_timing); unset: off
  BITZ_HUGE=0               no re-exec with GLIBC_TUNABLES=glibc.malloc.hugetlb=1 and no 2 MB pages for BitZ's tables; unset: both on
  GLIBC_TUNABLES            if set, left as it is (no re-exec)
  RAYON_NUM_THREADS=N       worker threads; unset: one per CPU
  V5_PROFILE                v2: a timing line per hot path on stderr; unset: none
  SPAIN_SERIAL_MATMUL       v1 only (the executor): matrix products on one thread; unset: parallel
The memory store and the matrices in memory: --w-store memory --matrices memory (or --prover reference); see docs/OPTIONS.md.";

#[derive(Parser)]
#[command(after_help = ENV_HELP)]
struct Cli {
    #[arg(long)]
    model: String,
    #[arg(long)]
    data_dir: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = D_BITS_DEFAULT)]
    d_bits: u32,
    #[arg(long, default_value_t = B_DEFAULT)]
    b: u32,
    #[arg(long, default_value_t = EPS_DEFAULT)]
    eps: f64,
    /// Act as a cheating prover that claims this S (decimal) instead of the true one.
    #[arg(long)]
    claim_s: Option<String>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    self_check: bool,
    /// The commitment scheme.
    #[arg(long, value_enum, default_value_t = Pcs::Clear)]
    pcs: Pcs,
    /// v1, measurement knob: re-round the committed witness to a multiple of 2^{−F} (F ≤ d_bits; round half to
    /// even). Default: no re-rounding (F = d_bits, the executor's truncation only).
    #[arg(long)]
    witness_grid_bits: Option<u32>,
    /// v1, measurement knob: write every row's E_r as little-endian f64 to this file.
    #[arg(long)]
    row_residuals: Option<PathBuf>,
    /// v1, measurement knob: write the bitmap of rows whose integer residual is exactly 0 (bit r%8 of byte r/8).
    #[arg(long)]
    zero_rows: Option<PathBuf>,
    /// v1, measurement knob: write the committed indices that need b > 64 (index, b) as JSON to this file.
    #[arg(long)]
    wide_out: Option<PathBuf>,
    /// The protocol: v2 (docs/PROTOCOL.md, the default) or v1. Under v2, --pcs is not read,
    /// and v1's --d-bits, --b, --eps, --witness-grid-bits, --row-residuals and --wide-out are refused.
    #[arg(long, value_enum, default_value_t = ni::v2::cli::Protocol::V2)]
    protocol: ni::v2::cli::Protocol,
    #[command(flatten)]
    v2: ni::v2::cli::V2Args,
    #[command(flatten)]
    v2_prover: ni::v2::cli::V2ProverArgs,
    /// The v2 prover's paths (--prover, --lean-j, --w-store, --w-scratch, --gkr-max-log,
    /// --mem-target-gib).
    #[command(flatten)]
    v2_paths: ni::v2::cli::V2PathArgs,
}

fn norm_e(s: &Integer, d_bits: u32) -> f64 {
    // ‖E‖₂ = √S / D^4.
    s.to_f64().sqrt() / 2f64.powi(4 * d_bits as i32)
}

/// Have glibc back malloc's large chunks with 2 MB pages (`glibc.malloc.hugetlb=1`, which
/// calls `madvise(MADV_HUGEPAGE)` on them). Transparent huge pages are `madvise`-only on some
/// kernels, so without it every large buffer is faulted in 4 KB at a time; `bitz::util` does the
/// same by hand for BitZ's own tables. Tunables are read at process start, hence one re-exec with
/// the variable set. `BITZ_HUGE=0` turns it off; an explicit `GLIBC_TUNABLES` is left alone. The
/// proof does not depend on it.
fn reexec_with_huge_pages() {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        if std::env::var_os("GLIBC_TUNABLES").is_some() || std::env::var("BITZ_HUGE").is_ok_and(|v| v == "0") {
            return;
        }
        let Ok(exe) = std::env::current_exe() else { return };
        let err = std::process::Command::new(exe)
            .args(std::env::args_os().skip(1))
            .env("GLIBC_TUNABLES", "glibc.malloc.hugetlb=1")
            .exec();
        eprintln!("ni-prove: re-exec with huge pages failed ({err}); continuing without");
    }
}

fn main() {
    reexec_with_huge_pages();
    let cli = Cli::parse();
    if cli.protocol == ni::v2::cli::Protocol::V2 {
        // v1's parameters are not read under v2: refuse them rather than ignore them.
        if cli.d_bits != D_BITS_DEFAULT || cli.b != B_DEFAULT || cli.eps != EPS_DEFAULT || cli.witness_grid_bits.is_some()
            || cli.row_residuals.is_some() || cli.wide_out.is_some()
        {
            eprintln!("ni-prove --protocol v2 does not read --d-bits, --b, --eps, --witness-grid-bits, --row-residuals or --wide-out (use --f-x, --b-w, --eps-bits, --f-c)");
            std::process::exit(2);
        }
        ni::v2::cli::prove_main(&cli.model, &cli.data_dir, &cli.out, &cli.v2, &cli.v2_prover, &cli.v2_paths, cli.claim_s.as_deref(), cli.zero_rows.as_deref());
    }
    // The matrix source and the paths are options of the v2 prover only.
    if cli.v2_prover.matrices != ni::v2::cli::MatricesMode::Auto || cli.v2_prover.shape.is_some() || cli.v2_paths.any() {
        eprintln!("--matrices, --shape, --prover, --lean-j, --w-store, --w-scratch, --gkr-max-log and --mem-target-gib are options of ni-prove --protocol v2");
        std::process::exit(2);
    }
    let cfg = Config {
        d_bits: cli.d_bits,
        b: cli.b,
        eps: Rational::from_f64(cli.eps).expect("ε"),
        claim_s: cli.claim_s.as_ref().map(|s| s.parse::<Integer>().expect("claim_s")),
        self_check: cli.self_check,
        witness_grid_bits: cli.witness_grid_bits,
        row_residuals: cli.row_residuals.clone(),
        zero_rows: cli.zero_rows.clone(),
    };
    let out = match cli.pcs.prove(&cli.model, &cli.data_dir, &cfg) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("prover aborted: {e}");
            println!("{}", json!({"model": cli.model, "pcs": cli.pcs.name(), "prover": "aborted", "reason": e}));
            std::process::exit(1);
        }
    };
    std::fs::create_dir_all(&cli.out).expect("create out dir");
    let wr = &out.witness_range;
    if let Some(p) = &cli.wide_out {
        std::fs::write(p, serde_json::to_vec(&json!({"count": wr.wide_64_count, "cap": ni::prover::WIDE_CAP, "entries": wr.wide_64})).unwrap())
            .expect("write wide_out");
    }
    let witness_range = json!({
        "witness_grid_bits": cli.witness_grid_bits.unwrap_or(cli.d_bits),
        "rounding": if wr.shift == 0 { "trunc (executor cast)" } else { "trunc, then half-even to 2^-F" },
        "shift": wr.shift, "changed": wr.changed,
        "min_scaled": wr.min.to_string(), "max_scaled": wr.max.to_string(),
        "max_abs_scaled": wr.max_abs.to_string(), "max_abs_scaled_bits": 128 - wr.max_abs.leading_zeros(),
        "max_abs_real": wr.max_abs as f64 * 2f64.powi(wr.shift as i32 - cli.d_bits as i32),
        "b_min": wr.b_min,
        "above_64_bits_b": wr.wide_64_count,
        "hist_bitlen": wr.hist.iter().enumerate().filter(|(_, c)| **c > 0).map(|(k, c)| (k, *c)).collect::<Vec<_>>(),
    });
    // The whole error budget (Π_IOR, then the commitment's rounds) and BitZ's derived sizes.
    let budget_rows = match cli.pcs.budget(&out.statement) {
        Ok(rows) => json!(rows.iter().map(|r| json!({"round": r.round, "log2_error": r.log2_error,
            "grinding": r.grinding, "count": r.count, "log2_after_grinding": r.after_grinding()})).collect::<Vec<_>>()),
        Err(e) => json!({"error": e}),
    };
    let bitz_params = match bitz::params::Params::new(out.statement.layout.k_w, cli.b) {
        Ok(p) => json!({"b": p.b, "b_bar": p.b_bar, "k_w": p.k_w, "log2_ell": p.l, "r1": p.r1, "r2": p.r2,
            "log2_ell1": p.r1, "log2_ell2": p.r2, "n_prime": p.n_prime, "a": p.a, "grind1": p.grind1,
            "ligerito_levels": p.lig.levels, "ligerito_queries": p.lig.queries}),
        Err(e) => json!({"error": e}),
    };
    let proof_bytes = out.proof.to_bytes();
    std::fs::write(cli.out.join("statement.bin"), out.statement.public_to_bytes()).expect("write");
    std::fs::write(cli.out.join("proof.bin"), &proof_bytes).expect("write");
    let summary = json!({
        "model": cli.model,
        "pcs": cli.pcs.name(),
        "budget_worst": cli.pcs.budget_json(&out.statement),
        "prover": if cfg.claim_s.is_some() { "cheating (claim_s)" } else { "honest" },
        "d_bits": cli.d_bits, "b": cli.b, "eps": cli.eps,
        "rounds": [out.proof.sc1.len(), out.proof.sc2.len()],
        "true_S_bits": out.true_s.significant_bits(),
        "true_norm_E": norm_e(&out.true_s, cli.d_bits),
        "true_S_within_eps": out.statement.eps_ok(&out.true_s),
        "true_S": out.true_s.to_string(),
        "zero_rows": out.zero_rows,
        "witness_range": witness_range,
        "public_in_realigned": match &out.public_realigned { Ok(n) => json!(n), Err(e) => json!({"skipped": e}) },
        "budget_rows": budget_rows,
        "bitz_params": bitz_params,
        "public_in": match &out.public_in_ok { Ok(()) => "ok".to_string(), Err(e) => e.clone() },
        "claimed_S": out.proof.s.to_string(),
        "q": out.q.to_string(),
        "proof_bytes": proof_bytes.len(),
        "proof_bytes_without_opening": proof_bytes.len() - out.proof.opening.len(),
        "seconds": out.timings.json(),
        "seconds_total": out.timings.total(),
        "bitz_timing": bitz::timing::json(),
        // Artifact-side and Π_IOR spans (witness, instance loading), in order, under BITZ_TIMING=1.
        "prep_timing": model::timing::entries().into_iter()
            .map(|(l, s)| serde_json::json!([l, (s * 1e4).round() / 1e4])).collect::<Vec<_>>(),
        "bitz_gkr_max_log": bitz::gkr::last_max_log(),
        "glibc_tunables": std::env::var("GLIBC_TUNABLES").ok(),
    });
    println!("{summary}");
}
