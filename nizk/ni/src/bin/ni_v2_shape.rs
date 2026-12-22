//! `ni-v2-shape`: the shape record and the compact
//! canonical matrix files of an instance directory, made once per shape (`ni::v2::stream`,
//! docs/FORMAT.md "Changes", 2026-12-20). One JSON line on stdout; exit code 0 or 1.
//!
//! ```text
//! ni-v2-shape --instance <dir> --out <shape dir> [--compare-memory] [--statement <statement.bin>] [--force]
//! ni-v2-shape --check <shape dir>          re-hash every compact file against the record
//! ni-v2-shape --evict <file>…              drop the page cache of files (cold timed runs)
//! ```
//!
//! `--compare-memory` also loads the instance with the in-memory loader and compares item 1, `max_abs`,
//! the column span, the entry counts and the decoded matrices; with `--statement`, `H(instance)`
//! and `serialize(params)`'s SHA-256 from the record (and from the memory loader).

use std::path::PathBuf;

use clap::Parser;
use serde_json::json;

#[derive(Parser)]
struct Cli {
    /// The instance directory (docs/FORMAT.md: instance.json and the six matrix files).
    #[arg(long)]
    instance: Option<PathBuf>,
    /// The shape directory to write: the six compact files and shape.json.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Compare the record with the in-memory loader (memory: about 80 B per entry of the largest matrix).
    #[arg(long)]
    compare_memory: bool,
    /// A statement: print H(instance) from the record (and from memory with --compare-memory).
    #[arg(long)]
    statement: Option<PathBuf>,
    /// Write into a shape directory that is not empty.
    #[arg(long)]
    force: bool,
    /// Re-hash the compact files of a shape directory against its record.
    #[arg(long)]
    check: Option<PathBuf>,
    /// Drop the page cache of these files.
    #[arg(long, num_args = 1..)]
    evict: Vec<PathBuf>,
}

fn main() {
    let cli = Cli::parse();
    let out = if !cli.evict.is_empty() {
        let mut v = Vec::new();
        let mut ok = true;
        for p in &cli.evict {
            match ni::v2::stream::evict(p) {
                Ok(n) => v.push(json!({"file": p.display().to_string(), "bytes": n})),
                Err(e) => {
                    ok = false;
                    v.push(json!({"file": p.display().to_string(), "error": e}));
                }
            }
        }
        if ok { Ok(json!({"evicted": v})) } else { Err(json!({"evicted": v}).to_string()) }
    } else if let Some(c) = &cli.check {
        ni::v2::stream::check_shape(c)
    } else {
        match (&cli.instance, &cli.out) {
            (Some(i), Some(o)) => {
                let opts = ni::v2::stream::ShapeOpts { compare_memory: cli.compare_memory, statement: cli.statement.clone(), force: cli.force };
                ni::v2::stream::make_shape(i, o, &opts)
            }
            _ => Err("give --instance and --out, or --check, or --evict".into()),
        }
    };
    match out {
        Ok(mut v) => {
            v["tool"] = json!("ni-v2-shape");
            v["ok"] = json!(true);
            println!("{v}");
        }
        Err(e) => {
            println!("{}", json!({"tool": "ni-v2-shape", "ok": false, "reason": e}));
            std::process::exit(1);
        }
    }
}
