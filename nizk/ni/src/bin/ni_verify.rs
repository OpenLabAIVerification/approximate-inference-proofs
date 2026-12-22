//! Verify a non-interactive proof.
//!
//! The verifier builds the whole instance itself (who builds the instance: docs/PROTOCOL.md §3.8):
//! the matrices, blocks, tables and public layout from the export (its own build), its own `D`,
//! `b`, `ε`, and every entry of `in` from the user-level input (`--prompt`, by default the
//! export's `prompt.json`). Only `out` (from `<in>/statement.bin`) and the proof (`<in>/proof.bin`)
//! come from the prover; the `in` part of `statement.bin` must agree with the verifier's, or the
//! proof is rejected before the transcript starts. Exit code 0 = accept, 1 = reject. One JSON line
//! on stdout; on accept it carries the answer read from `out` (argmax of the single output).

use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use ni::select::Pcs;
use ni::proof::Proof;
use ni::public::load_prompt;
use ni::statement::{B_DEFAULT, D_BITS_DEFAULT, EPS_DEFAULT, Statement};
use ni::verifier::load_instance;
use rug::Rational;
use serde_json::json;

/// The environment variables `ni-verify` reads, with their defaults (in `--help`).
const ENV_HELP: &str = "Environment (none changes a verdict):
  BITZ_VERIFY_LEAN=0|1|compare  v2: the BitZ openings' verifier: 0 the reference one, 1 the lean one, compare both (tests only: about the reference one's memory); unset or empty: 1
  SPAIN_STREAM_BATCH_MIB=N  v2, streamed matrices: the reader's batch, MiB; unset: 16
  SPAIN_STREAM_KEEP_CACHE=1 v2, streamed matrices: keep the compact files' pages in the page cache; unset: dropped
  BITZ_HUGE=0               no 2 MB pages for BitZ's tables; unset: on
  RAYON_NUM_THREADS=N       worker threads; unset: one per CPU
  V5_PROFILE                v2: a timing line per hot path on stderr; unset: none
Today's matrices: --matrices memory; see docs/OPTIONS.md.";

#[derive(Parser)]
#[command(after_help = ENV_HELP)]
struct Cli {
    #[arg(long)]
    model: String,
    #[arg(long)]
    data_dir: PathBuf,
    #[arg(long = "in")]
    input: PathBuf,
    /// The user-level input (graph inputs, e.g. GPT-2's token ids). Default: the export's
    /// prompt.json.
    #[arg(long)]
    prompt: Option<PathBuf>,
    #[arg(long, default_value_t = D_BITS_DEFAULT)]
    d_bits: u32,
    #[arg(long, default_value_t = B_DEFAULT)]
    b: u32,
    #[arg(long, default_value_t = EPS_DEFAULT)]
    eps: f64,
    /// The commitment scheme.
    #[arg(long, value_enum, default_value_t = Pcs::Clear)]
    pcs: Pcs,
    /// The protocol: v2 (docs/PROTOCOL.md, the default) or v1. Under v2, --pcs is not read,
    /// and v1's --d-bits, --b and --eps are refused.
    #[arg(long, value_enum, default_value_t = ni::v2::cli::Protocol::V2)]
    protocol: ni::v2::cli::Protocol,
    #[command(flatten)]
    v2: ni::v2::cli::V2Args,
    /// The v2 verifier's matrix source (--matrices memory|stream, --shape, --report-values).
    #[command(flatten)]
    v2v: ni::v2::cli::V2VerifyArgs,
}

fn main() {
    let cli = Cli::parse();
    if cli.protocol == ni::v2::cli::Protocol::V2 {
        // v1's parameters are not read under v2: refuse them rather than ignore them.
        if cli.d_bits != D_BITS_DEFAULT || cli.b != B_DEFAULT || cli.eps != EPS_DEFAULT {
            eprintln!("ni-verify --protocol v2 does not read --d-bits, --b or --eps (use --f-x, --b-w, --eps-bits, --f-c)");
            std::process::exit(2);
        }
        ni::v2::cli::verify_main_with(&cli.model, &cli.data_dir, &cli.input, cli.prompt.as_deref(), &cli.v2, &cli.v2v);
    }
    if cli.v2v.matrices != ni::v2::cli::MatricesMode::Auto || cli.v2v.shape.is_some() || cli.v2v.report_values {
        eprintln!("--matrices, --shape and --report-values are options of ni-verify --protocol v2");
        std::process::exit(2);
    }
    let prompt_path = cli.prompt.clone().unwrap_or_else(|| cli.data_dir.join(&cli.model).join("prompt.json"));
    let t = Instant::now();
    let inst = match load_instance(&cli.model, &cli.data_dir, cli.d_bits) {
        Ok(i) => i,
        Err(e) => {
            println!("{}", json!({"model": cli.model, "verdict": "reject", "reason": format!("instance: {e}")}));
            std::process::exit(1);
        }
    };
    let load_s = t.elapsed().as_secs_f64();

    let mut proof_len = 0usize;
    let result = (|| -> Result<(ni::Timings, Statement), String> {
        let prompt = load_prompt(&prompt_path)?;
        let claimed = Statement::public_from_bytes(
            &std::fs::read(cli.input.join("statement.bin")).map_err(|e| e.to_string())?,
        )?;
        let stmt = inst.statement(cli.d_bits, cli.b, Rational::from_f64(cli.eps).ok_or("ε")?, &prompt, &claimed)?;
        let bytes = std::fs::read(cli.input.join("proof.bin")).map_err(|e| e.to_string())?;
        proof_len = bytes.len();
        let proof = Proof::from_bytes(&bytes)?;
        if proof.to_bytes() != bytes {
            return Err("proof: re-encoding differs from the input bytes".into());
        }
        Ok((cli.pcs.verify(&stmt, &inst, &proof)?, stmt))
    })();

    match result {
        Ok((tm, stmt)) => {
            println!(
                "{}",
                json!({"model": cli.model, "pcs": cli.pcs.name(), "verdict": "accept",
                       "budget_worst": cli.pcs.budget_json(&stmt),
                       "proof_bytes": proof_len,
                       "prompt": prompt_path.display().to_string(),
                       "out_argmax": inst.public.out_argmax(&stmt.public),
                       "seconds": {"load instance and digest": load_s, "verify": tm.json()},
                       "seconds_verify_total": tm.total()})
            );
        }
        Err(e) => {
            println!("{}", json!({"model": cli.model, "pcs": cli.pcs.name(), "verdict": "reject", "reason": e}));
            std::process::exit(1);
        }
    }
}
