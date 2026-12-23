//! The `--protocol v2` side of `ni-prove`, `ni-verify` and `ni-tamper` (`--protocol`: v2 is the
//! default of `ni-prove` and `ni-verify`, v1 of `ni-tamper`). Each binary parses its own arguments, with [`V2Args`] flattened in, and calls
//! one function here when the protocol is v2; nothing of the v1 path runs then, and nothing here
//! runs under v1.
//!
//! Two kinds of instance: a directory in the format of docs/FORMAT.md
//! (`<data-dir>/<model>/instance.json`; the instance carries its parameters, so the run-parameter
//! options are refused), or a v1 export with a class file (`--class-file`, the parameters from
//! the options).

use std::path::{Path, PathBuf};
use std::time::Instant;

use bitz::typed::Split;
use rug::{Integer, Rational};
use serde_json::{Value, json};

use super::budget;
use super::format;
use super::instance::{Grids, Instance, RunParams, Statement};
use super::proof::Proof;
use super::prod::Factor;
use super::prover::{Cheat, Config, CoreOutput, Knobs, prove_core, prove_export};
use super::tamper;
use super::verifier::{load_instance, verify};
use crate::Timings;
use crate::prover::WitnessRange;
use crate::public::load_prompt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum Protocol {
    /// Protocol v1 (Π_IOR v1 over BitZ or the clear commitment; not described in docs/PROTOCOL.md).
    #[default]
    V1,
    /// Protocol v2 (docs/PROTOCOL.md).
    V2,
}

/// The parameters of a v2 run on a v1 export. They are ignored under `--protocol v1`,
/// and refused for an instance in the format of docs/FORMAT.md (it carries them). Under v2, `--pcs`
/// is ignored (both openings are BitZ) and the binaries refuse v1's `--d-bits`, `--b` and `--eps`
/// if they are given, so that a v1 parameter is never silently dropped.
#[derive(clap::Args, Clone, Debug)]
pub struct V2Args {
    /// v2 on a v1 export: the class file (runs of rows, `first_row length class`) that splits the export's rows into the
    /// exact and the approximate structure.
    #[arg(long)]
    pub class_file: Option<PathBuf>,
    /// v2 on a v1 export: F_x, the activation grid D_x = 2^F_x (default 47).
    #[arg(long)]
    pub f_x: Option<u32>,
    /// v2 on a v1 export: b_w, the exact width of the witness oracle. Default: F_x + 25.
    #[arg(long)]
    pub b_w: Option<u32>,
    /// v2 on a v1 export: ε = 2^−eps_bits. Default: F_x − 23 (2^−24 at F_x = 47, 2^−40 at 63).
    #[arg(long)]
    pub eps_bits: Option<u32>,
    /// v2 on a v1 export: F_c, the coefficient grid D_c = 2^F_c (default 75).
    #[arg(long)]
    pub f_c: Option<u32>,
    /// v2 on a v1 export: θ_split of both oracles' shapes, as 6/10 (default) or 5/10.
    #[arg(long)]
    pub theta_split: Option<String>,
    /// v2: compute with the reference functions instead of the hot paths of
    /// `v2::fast` (the same proof bytes and verdicts; for the byte-identity checks and the
    /// before/after timings).
    #[arg(long)]
    pub reference_paths: bool,
}

impl V2Args {
    /// The run's parameters. The weight oracle is the dummy of docs/PROTOCOL.md §3.9, on `D_θ = D_x`.
    pub fn run_params(&self) -> Result<RunParams, String> {
        let f_x = self.f_x.unwrap_or(47);
        let eps_bits = match self.eps_bits {
            Some(e) => e,
            None => f_x.checked_sub(23).ok_or("the default ε = 2^−(F_x − 23) needs F_x ≥ 23; give --eps-bits")?,
        };
        if eps_bits > 1000 {
            return Err("--eps-bits is too large".into());
        }
        Ok(RunParams {
            grids: Grids { f_x, f_theta: f_x, f_c: self.f_c.unwrap_or(75) },
            b_w: self.b_w.unwrap_or(f_x + 25),
            eps: Rational::from((Integer::from(1), Integer::from(1) << eps_bits)),
            split: Split::parse(self.theta_split.as_deref().unwrap_or("6/10"))?,
        })
    }

    pub fn class_file(&self) -> Result<&Path, String> {
        self.class_file.as_deref().ok_or_else(|| "--protocol v2 needs --class-file for a v1 export (or an instance directory with instance.json)".to_string())
    }

    /// Refuse the options of a v1 export for an instance directory, which carries them.
    fn refuse_for_format(&self) -> Result<(), String> {
        if self.class_file.is_some() || self.f_x.is_some() || self.b_w.is_some() || self.eps_bits.is_some() || self.f_c.is_some() || self.theta_split.is_some() {
            return Err("an instance in the format of docs/FORMAT.md carries its classes and parameters: --class-file, --f-x, --b-w, --eps-bits, --f-c and --theta-split are refused".into());
        }
        Ok(())
    }
}

/// How `ni-verify` and `ni-prove` (protocol v2) read the six matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum MatricesMode {
    /// The default: stream when a shape record is available (--shape, or the directory
    /// `shape` beside the instance: <data-dir>/shape/shape.json), else memory with a one-line
    /// notice on stderr.
    #[default]
    Auto,
    /// The in-memory loader: the six matrix files of the instance directory, held as CSRs (the
    /// reference).
    Memory,
    /// Streamed: the instance directory's descriptors only, the shape record (`--shape`) for
    /// item 1 and the matrix checks, and the compact files streamed once per proof.
    Stream,
}

/// The default location of the shape record of the instance `<data-dir>/<model>`: the
/// directory `shape` beside it, `<data-dir>/shape`, if it holds a `shape.json` (and the model is not
/// itself called `shape`). One record serves every instance of one set of matrix files (F47, F63,
/// `-h`, `-a13`), which an export keeps side by side in one data directory.
pub fn default_shape(data_dir: &Path, model: &str) -> Option<PathBuf> {
    let d = data_dir.join("shape");
    (model != "shape" && d.join("shape.json").is_file()).then_some(d)
}

/// `--matrices auto` resolved. `--shape S` given: stream from S (an explicit record means
/// the stream; the usual refusals apply). Else the default location ([`default_shape`]) if `eligible`
/// (the run can stream: an instance directory, and for the prover the lean prover, no `--s-only`,
/// no `--reference-paths`, no test prover): stream. Else memory, with the notice to print. An
/// explicit `memory` or `stream` is returned as it is.
pub fn resolve_matrices(mode: MatricesMode, shape: Option<&Path>, data_dir: &Path, model: &str, eligible: Result<(), String>) -> (MatricesMode, Option<PathBuf>, &'static str, Option<String>) {
    match mode {
        MatricesMode::Memory => (MatricesMode::Memory, shape.map(Path::to_path_buf), "--matrices", None),
        MatricesMode::Stream => (MatricesMode::Stream, shape.map(Path::to_path_buf), "--matrices", None),
        MatricesMode::Auto => {
            if let Some(s) = shape {
                return (MatricesMode::Stream, Some(s.to_path_buf()), "--shape", None);
            }
            match (default_shape(data_dir, model), eligible) {
                (Some(s), Ok(())) => (MatricesMode::Stream, Some(s), "default location", None),
                (Some(s), Err(why)) => (MatricesMode::Memory, None, "default", Some(format!("matrices: the six matrices are read into memory (--matrices memory): the shape record {} is not used, since {why}", s.display()))),
                (None, _) => (MatricesMode::Memory, None, "default", Some(format!(
                    "matrices: no shape record (--shape S, or {}/shape/shape.json): the six matrices are read into memory (--matrices memory)",
                    data_dir.display()
                ))),
            }
        }
    }
}

/// The verifier's `--matrices` and `--shape` for an instance with templates, before it is loaded:
/// the default reads the description (`"matrices": "templates"` in the report), whatever lies in the
/// default place of a shape record; a record given, or the stream asked for, is refused.
/// `--matrices memory` is decided once the instance is loaded ([`memory_with_templates`]).
pub fn verify_templates_check(mode: MatricesMode, shape: Option<&Path>) -> Result<(), String> {
    match (mode, shape) {
        (MatricesMode::Stream, _) => Err(format!("--matrices stream: {}", format::NO_SHAPE_RECORD)),
        (_, Some(_)) => Err(format!("--shape: {}", format::NO_SHAPE_RECORD)),
        _ => Ok(()),
    }
}

/// `ni-verify --matrices memory` on a loaded instance: refused when it has no matrix files.
fn memory_with_templates(mode: MatricesMode, inst: &Instance) -> Result<(), String> {
    if mode == MatricesMode::Memory && inst.no_remainder {
        return Err("--matrices memory: this instance has no matrix files (templates, remainder none)".into());
    }
    Ok(())
}

/// What `ni-prove` can do with an instance with templates: the lean prover and the S-only mode, with
/// the rows made from the templates (the default), or on the matrices that the templates expand to in
/// memory when `--matrices memory` asks for it.
pub fn prove_templates_check(args: &V2Args, pa: &V2ProverArgs, lean: bool) -> Result<(), String> {
    verify_templates_check(pa.matrices, pa.shape.as_deref())?;
    if !lean || pa.cheat != Cheat::None {
        return Err("an instance with templates is proved by the lean prover only: --prover reference (BITZ_LEAN=0) and --cheat are refused".into());
    }
    if args.reference_paths {
        return Err("--reference-paths reads the instance's own matrices: it is refused for an instance with templates".into());
    }
    Ok(())
}

/// Which prover `ni-prove` (protocol v2) runs (`--prover`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ProverKind {
    /// The lean prover (BITZ_LEAN=1): Π_IOR in bounded memory.
    Lean,
    /// The reference prover (BITZ_LEAN=0), the one that runs a test prover.
    Reference,
}

/// Where `ni-prove` (protocol v2) keeps the witness oracle's commitment (`--w-store`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum WStore {
    /// Level 0, the Merkle tree and t′ in a scratch directory (BITZ_W_STORE=disk).
    Disk,
    /// The commitment in memory (BITZ_W_STORE=memory), the reference.
    Memory,
}

/// The prover's paths of `ni-prove` (protocol v2; flattened into `ni-prove` only). Each
/// option, when given, wins over its environment variable; each variable, when set, wins over the
/// default. None of them changes a byte of the proof or the statement.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct V2PathArgs {
    /// v2: the prover [default: lean, or reference with --cheat; env BITZ_LEAN=1|0].
    #[arg(long, value_enum)]
    pub prover: Option<ProverKind>,
    /// v2, lean prover: J, the first sum-check's rounds done as passes over the rows, 0 to 8
    /// [default: 1; env BITZ_LEAN_J].
    #[arg(long)]
    pub lean_j: Option<usize>,
    /// v2: where the witness oracle's commitment is kept [default: disk; env BITZ_W_STORE=disk|memory].
    #[arg(long, value_enum)]
    pub w_store: Option<WStore>,
    /// v2, disk store: the directory in which the commitment makes its own subdirectory, deleted
    /// when the proof is done [default: the --out directory; env BITZ_W_SCRATCH].
    #[arg(long)]
    pub w_scratch: Option<PathBuf>,
    /// The openings' GKR table bound, log2 of elements [default: from --mem-target-gib; env
    /// BITZ_GKR_MAX_LOG].
    #[arg(long, conflicts_with = "mem_target_gib")]
    pub gkr_max_log: Option<usize>,
    /// The GKR bound from a memory target: G (GiB, for the opening's GKR stage), auto (0.8 × the
    /// cgroup's memory limit or the machine's memory, whichever is lower; it only lowers the bound
    /// below n′) or off (the bound n′) [default: auto; env BITZ_MEM_TARGET_GIB].
    #[arg(long)]
    pub mem_target_gib: Option<String>,
}

impl V2PathArgs {
    /// Whether any option was given (they are refused under v1).
    pub fn any(&self) -> bool {
        self.prover.is_some() || self.lean_j.is_some() || self.w_store.is_some() || self.w_scratch.is_some() || self.gkr_max_log.is_some() || self.mem_target_gib.is_some()
    }
}

/// The prover's paths as resolved for one run (options, environment, defaults).
pub struct Paths {
    pub lean: Option<usize>,
    pub store: Option<bitz::typed::scratch::Config>,
    pub bound: bitz::gkr::Bound,
    pub matrices: MatricesMode,
    pub shape: Option<PathBuf>,
    pub notices: Vec<String>,
    pub json: Value,
}

/// Resolve the paths of `ni-prove` (protocol v2). The lean prover, the disk store under `out`,
/// the streamed matrices when a record is available, and the automatic GKR bound are the defaults.
/// A test prover (`--cheat`) takes the reference prover by default (the lean prover is the honest
/// prover), with a notice.
pub fn resolve_paths(model: &str, data_dir: &Path, out: &Path, args: &V2Args, pa: &V2ProverArgs, pp: &V2PathArgs) -> Result<Paths, String> {
    let mut notices = vec![];
    let env = |k: &str| std::env::var(k).ok();
    let cheat = pa.cheat != Cheat::None;
    let default_lean = !cheat;
    let (lean, lean_from) = super::lean::resolve(pp.prover.map(|p| p == ProverKind::Lean), pp.lean_j, env("BITZ_LEAN").as_deref(), env("BITZ_LEAN_J").as_deref(), default_lean)?;
    if cheat && lean_from == "default" {
        notices.push("prover: the reference prover (--prover reference), since a test prover (--cheat) is not the lean prover's".into());
    }
    let (store, store_from) = bitz::typed::scratch::Config::resolve(pp.w_store.map(|s| s == WStore::Disk), pp.w_scratch.as_deref(), env("BITZ_W_STORE").as_deref(), Some(out))?;
    let (bound, bound_from) = match (pp.gkr_max_log, pp.mem_target_gib.as_deref()) {
        (Some(m), _) => (bitz::gkr::Bound::MaxLog(m), "--gkr-max-log"),
        (None, Some(t)) => (bitz::gkr::parse_target(t, &format!("--mem-target-gib {t}"))?, "--mem-target-gib"),
        (None, None) => match bitz::gkr::bound_from_env()? {
            Some(b) => (b, "BITZ_GKR_MAX_LOG / BITZ_MEM_TARGET_GIB"),
            None => (bitz::gkr::Bound::Auto, "default"),
        },
    };
    let dir = data_dir.join(model);
    let templates = format::has_templates(&dir);
    if templates {
        prove_templates_check(args, pa, lean.is_some())?;
    }
    let eligible = if !super::format::is_format_dir(&dir) {
        Err("the instance is a v1 export (only an instance directory streams)".to_string())
    } else if lean.is_none() {
        Err("the prover is the reference one (only the lean prover streams)".to_string())
    } else if pa.s_only || args.reference_paths {
        Err("--s-only and --reference-paths read the matrices from memory".to_string())
    } else {
        Ok(())
    };
    let (matrices, shape, matrices_from, note) = if templates && pa.matrices == MatricesMode::Auto {
        (MatricesMode::Auto, None, "the instance's templates", None)
    } else {
        resolve_matrices(pa.matrices, pa.shape.as_deref(), data_dir, model, eligible)
    };
    notices.extend(note);
    let limit = bitz::gkr::memory_limit();
    let json = json!({
        "prover": if lean.is_some() { "lean" } else { "reference" }, "lean_j": lean, "prover_from": lean_from,
        "w_store": if store.is_some() { "disk" } else { "memory" }, "w_scratch": store.as_ref().map(|c| c.dir.display().to_string()), "w_store_from": store_from,
        "matrices": match matrices { MatricesMode::Stream => "stream", MatricesMode::Memory => "memory", MatricesMode::Auto => "templates" }, "shape": shape.as_ref().map(|s| s.display().to_string()), "matrices_from": matrices_from,
        "gkr_bound": match &bound { bitz::gkr::Bound::Default => "n′ (off)".to_string(), bitz::gkr::Bound::MaxLog(m) => format!("{m}"),
                                    bitz::gkr::Bound::TargetGib(g, _) => format!("target {g} GiB"), bitz::gkr::Bound::Auto => format!("auto ({} × the memory limit)", bitz::gkr::AUTO_FRACTION) },
        "gkr_bound_from": bound_from,
        "memory_limit": limit.as_ref().map(|(b, what)| json!({"bytes": b, "GiB": *b as f64 / (1u64 << 30) as f64, "from": what})),
    });
    Ok(Paths { lean, store, bound, matrices, shape, notices, json })
}

/// The verifier's options of `ni-verify` (protocol v2; flattened into `ni-verify` only).
#[derive(clap::Args, Clone, Debug, Default)]
pub struct V2VerifyArgs {
    /// v2: read the six matrices from the instance directory's files (memory) or stream
    /// them from the compact files of a shape record (stream, needs a record); the default
    /// auto streams whenever a record is available (--shape, or <data-dir>/shape/shape.json) and
    /// otherwise reads them into memory with a notice.
    #[arg(long, value_enum, default_value_t = MatricesMode::Auto)]
    pub matrices: MatricesMode,
    /// v2: the shape directory (or its shape.json) that ni-v2-shape made for this
    /// instance's shape; with --matrices auto (the default) it means the stream. Default: the
    /// directory `shape` beside the instance, <data-dir>/shape, if it has a shape.json.
    #[arg(long)]
    pub shape: Option<PathBuf>,
    /// v2: add to the JSON line the six M̃_i(α, β) this verifier computed (canonical,
    /// decimal) and q, on accept and on reject after the final claims (memory against stream).
    #[arg(long)]
    pub report_values: bool,
}

/// The prover's knobs of `ni-prove --protocol v2` (tests only, except the two file options).
#[derive(clap::Args, Clone, Debug)]
pub struct V2ProverArgs {
    /// v2 test knob: switch off the honest prover's exactness check and prove on.
    #[arg(long)]
    pub no_exact_abort: bool,
    /// v2 test knob: compute with a challenge, a value or a factor that is not the protocol's.
    #[arg(long, value_enum, default_value_t = Cheat::None)]
    pub cheat: Cheat,
    /// v2, instance directory: the witness file (default <dir>/witness.bin).
    #[arg(long)]
    pub witness: Option<PathBuf>,
    /// v2, instance directory: the claimed statement (default <dir>/statement.bin).
    #[arg(long)]
    pub statement: Option<PathBuf>,
    /// v2, instance directory: the S-only mode. Load and check the instance and the
    /// statement, compute S exactly and every row's integer residual, write the zero-row bitmaps
    /// (with --zero-rows PREFIX: PREFIX.exact.bits and PREFIX.approx.bits), print one JSON line
    /// with true_S_within_eps and the first nonzero exact row, and stop before the transcript.
    #[arg(long)]
    pub s_only: bool,
    /// v2 S-only mode: write every approximate row's E_r (f64, from the exact integers) here.
    #[arg(long)]
    pub s_only_residuals: Option<PathBuf>,
    /// v2 test knob, with `--cheat theta-entry`: the position of `Θ` whose weight the
    /// test prover changes by one unit (default: the first position a factor or a bias reads).
    #[arg(long)]
    pub theta_entry_pos: Option<usize>,
    /// v2: where the lean prover reads the six matrices: memory (the instance
    /// directory's matrix files, held as CSRs) or stream (the compact files of a shape record, read
    /// in five streamed passes; no CSR is built; the lean prover only). The default auto
    /// streams whenever a record is available (--shape, or <data-dir>/shape/shape.json) and the run
    /// can stream (an instance directory, the lean prover, no --s-only, no --reference-paths), and
    /// otherwise reads them into memory with a notice. For an instance with templates auto makes the
    /// rows from the templates in every pass, and memory expands the templates first (the reference).
    #[arg(long, value_enum, default_value_t = MatricesMode::Auto)]
    pub matrices: MatricesMode,
    /// v2: the shape directory (or its shape.json) that ni-v2-shape made for this
    /// instance's shape; with --matrices auto (the default) it means the stream. Default: the
    /// directory `shape` beside the instance, <data-dir>/shape, if it has a shape.json.
    #[arg(long)]
    pub shape: Option<PathBuf>,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// `‖E‖₂ = √S / G`, `G = 2^{2·row_bits}`.
fn norm_e(s: &Integer, row_bits: u32) -> f64 {
    let (mn, ex) = s.to_f64_exp();
    let ex = ex as i64;
    let (mn, ex) = if ex % 2 != 0 { (mn * 2.0, ex - 1) } else { (mn, ex) };
    mn.sqrt() * 2f64.powi((ex / 2 - 2 * row_bits as i64) as i32)
}

fn budget_json(inst: &Instance) -> (Value, Value) {
    match budget::check(inst) {
        Ok(rows) => {
            let all = json!(rows.iter().map(|r| json!({"round": r.round, "log2_error": r.log2_error, "grinding": r.grinding,
                "count": r.count, "log2_after_grinding": r.after_grinding()})).collect::<Vec<_>>());
            let worst = budget::worst(&rows).map(|r| json!({"round": r.round, "log2_after_grinding": r.after_grinding()})).unwrap_or(Value::Null);
            (all, worst)
        }
        Err(e) => (json!({"error": e}), json!({"error": e})),
    }
}

fn instance_json(inst: &Instance) -> Value {
    let (l, g) = (&inst.layout, &inst.par.grids);
    let oracle = |p: &bitz::typed::Params| json!({"b": p.b, "n_used": p.n_used, "k": p.k, "F": p.f_bits, "theta_split": p.split.text(),
        "r1": p.r1, "r2": p.r2, "c": p.c, "L": p.l, "grind1": p.grind1, "ligerito_levels": p.lig.levels, "ligerito_queries": p.lig.queries});
    let supports: usize = inst.prod.iter().map(|b| [&b.left, &b.right].iter().filter(|f| matches!(f, Factor::Committed { support: Some(_), .. })).count()).sum();
    let mut out = json!({
        "F_x": g.f_x, "F_theta": g.f_theta, "F_c": g.f_c, "F_g": g.f_g(), "r_0": inst.r0(),
        "eps": inst.par.eps.to_f64(), "eps_log2": inst.par.eps.to_f64().log2(),
        "m": inst.m(), "m_ex": inst.m_ex(), "s": inst.s,
        "nnz": inst.matrices().map(|m| m.nnz()),
        "layout": {"k": l.k, "c_star_theta": l.theta.c_star, "k_theta": l.theta.k, "n_theta_used": l.theta.n_used,
                   "c_star_w": l.w.c_star, "k_w": l.w.k, "n_w_used": l.w.n_used, "c_one": l.c_one},
        "public_values": inst.pub_len(),
        "products": {"P": inst.prod.len(), "kappa": inst.kappa(), "committed_factors": inst.committed_factors(), "supports": supports,
                     "packed_factors": inst.prod.iter().map(|b| b.left.is_packed() as usize + b.right.is_packed() as usize).sum::<usize>(),
                     "supported_rounding_blocks": inst.round.iter().filter(|rb| rb.support.is_some()).count(),
                     "rounding_rows": inst.round.iter().map(|rb| rb.row_count(&inst.prod[rb.p])).sum::<u64>(),
                     "dims": inst.prod.iter().map(|b| [b.m, b.k, b.n]).collect::<Vec<_>>()},
        "tokens": {"prompt": inst.prompt_ids.len(), "reply_len": inst.reply_len},
        "margin": inst.margin.as_ref().map(|mb| json!({"n_dec": mb.n_dec, "V": mb.v, "rows": mb.n_g(), "selected_logit_block": mb.p,
            "a_T": mb.a_t.to_string(), "T": mb.a_t as f64 / 2f64.powi(g.f_c as i32), "T_over_eps": mb.a_t as f64 / 2f64.powi(g.f_c as i32) / inst.par.eps.to_f64(), "c_R": mb.c_r,
            "R_w_log2": inst.par.b_w as i64 - 1 - g.f_x as i64})),
        "theta": oracle(&inst.theta.params), "theta_dummy": inst.theta.dummy, "cm": hex(&inst.theta.cm),
        "w": oracle(&inst.w),
    });
    if !inst.templates.is_empty() {
        let ts = &inst.templates;
        out["templates"] = json!({"count": ts.len(), "remainder": if inst.no_remainder { "none" } else { "files" },
            "row_kinds": ts.iter().map(|t| t.rows.len()).sum::<usize>(), "column_kinds": ts.iter().map(|t| t.cols.len()).sum::<usize>(),
            "local_entries": ts.iter().map(|t| t.entries.len()).sum::<usize>(), "item_1b_bytes": super::tmpl::enc(ts).len(),
            "evaluation_bound": super::tmpl::bound(ts, &inst.template_bounds(&[], &[], &[])) as u64});
    }
    out
}

/// The values that docs/PROTOCOL.md marks "[printed by the run]" (§0.4, §2.1,
/// §5.10, Appendix B), under its names: `n_w^used`, `k_w`, `k`, `s`, `κ`; `d_θ`, the depth of the
/// weight oracle's level-0 Merkle tree (`log N_0`, one leaf per row of `U_0`), and `h_θ = 2^{d_θ+1} − 1`;
/// each opening's `L`, `r₁`, `r₂`, `c` and `ligerito_levels`; and both `error_budget()` tables in the
/// code's order (Π_IOR and Π_prod, then `θ opening: …`, then `w opening: …`). The verifier adds
/// `N_V` ([`transcript::sha256_calls`]).
fn shipped_json(inst: &Instance) -> Value {
    let l = &inst.layout;
    let d_theta = inst.theta.params.lig.log_n(0);
    let opening = |p: &bitz::typed::Params| json!({"L": p.l, "r1": p.r1, "r2": p.r2, "c": p.c, "n_prime": p.n_prime, "grind1": p.grind1, "ligerito_levels": p.lig.levels});
    let rows = |r: Vec<bitz::params::BudgetRow>| json!(r.iter().map(|r| json!({"round": r.round, "log2_error": r.log2_error, "grinding": r.grinding,
        "count": r.count, "log2_after_grinding": r.after_grinding()})).collect::<Vec<_>>());
    let mut budget = match budget::ior_rows(inst) {
        Ok(r) => r,
        Err(e) => return json!({"error": e}),
    };
    budget.extend(inst.theta.params.error_budget());
    budget.extend(inst.w.error_budget());
    json!({
        "n_w_used": l.w.n_used, "k_w": l.w.k, "k": l.k, "s": inst.s, "kappa": inst.kappa(),
        "n_theta_used": l.theta.n_used, "k_theta": l.theta.k,
        "d_theta": d_theta, "h_theta": ((1u128 << (d_theta + 1)) - 1).to_string(),
        "theta_opening": opening(&inst.theta.params), "w_opening": opening(&inst.w),
        "error_budget": rows(budget),
    })
}

/// `T > ε` is a property of the statement (docs/PROTOCOL.md §1.2): the bound
/// `z_y − z_k ≥ T − ε` says that the reply is the argmax only if `T > ε`, so every verdict prints
/// `T`, `T/ε` and whether `T > ε` (exactly: `a_T·den(ε) > num(ε)·D_c`). `null` without a margin
/// block, and when the instance did not load.
///
/// `assert_parameters()` refuses `T ≤ ε` at load (docs/PROTOCOL.md §3.11)
/// ([`super::margin::t_above_eps`], the same comparison), so every verdict on a loaded instance
/// prints `T_gt_eps: true`; the `T ≤ ε` note is kept for a summary made without the loader.
fn margin_t_json(inst: Option<&Instance>) -> Value {
    let Some((inst, mb)) = inst.and_then(|i| i.margin.as_ref().map(|mb| (i, mb))) else { return Value::Null };
    let (eps, f_c) = (&inst.par.eps, inst.par.grids.f_c);
    let t = mb.a_t as f64 / 2f64.powi(f_c as i32);
    let gt = super::margin::t_above_eps(mb.a_t, f_c, eps);
    json!({"T": t, "T_over_eps": t / eps.to_f64(), "T_over_eps_log2": (t / eps.to_f64()).log2(), "T_gt_eps": gt,
           "note": if gt { "T > ε: an accepted proof says every claimed token is the unique argmax of the committed logits (docs/PROTOCOL.md §1.2)" }
                   else { "T ≤ ε: the bound z_y − z_k ≥ T − ε is empty; an accepted proof does not say the reply is the argmax" }})
}

/// What a prover run gives the summary.
pub struct Output {
    pub instance: Instance,
    pub statement: Statement,
    pub core: CoreOutput,
    pub timings: Timings,
    /// The range of the committed integers (v1 exports only).
    pub witness_range: Option<WitnessRange>,
    pub kind: &'static str,
}

/// The first position of `Θ` that a factor or a bias reads (the weights test).
fn first_theta_position(inst: &Instance) -> Result<usize, String> {
    for b in &inst.prod {
        for f in [&b.left, &b.right] {
            if let Factor::Committed { oracle: bitz::typed::Oracle::Theta, place, .. } = f {
                return Ok(place.pieces[0].pos(place.pieces[0].i0, place.pieces[0].j0) as usize);
            }
        }
    }
    for rb in &inst.round {
        if let Some(bp) = &rb.bias {
            return Ok(bp.pieces[0].pos(0, bp.pieces[0].j0) as usize);
        }
    }
    Err("cheat theta-entry: no factor or bias reads Θ".into())
}

/// Prove an instance directory (docs/FORMAT.md).
pub fn prove_format(dir: &Path, pa: &V2ProverArgs, knobs: &Knobs) -> Result<Output, String> {
    if pa.matrices == MatricesMode::Stream {
        return prove_format_stream(dir, pa, knobs);
    }
    let mut tm = Timings::default();
    let t = Instant::now();
    let mut l = format::load(dir)?;
    tm.push("load instance", t);
    let t = Instant::now();
    let (st, f) = format::prover_inputs(dir, &l, pa.witness.as_deref(), pa.statement.as_deref())?;
    tm.push("witness", t);
    let t = Instant::now();
    let mut theta = format::theta_oracle(dir, &l)?;
    tm.push("weight oracle (commit in memory or map)", t);
    if knobs.cheat == Cheat::ThetaEntry {
        let x = match pa.theta_entry_pos {
            Some(x) if (x as u64) < l.instance.theta.params.n_used => x,
            Some(x) => return Err(format!("--theta-entry-pos {x} is not below n_θ^used")),
            None => first_theta_position(&l.instance)?,
        };
        let v = theta.t(x) + 1;
        theta = theta.with_override(x, v);
    }
    // With BITZ_LEAN=1 the owned form, so that the lean prover can drop the matrices and
    // convert f in place; otherwise the call as before.
    let core = if !l.instance.templates.is_empty() {
        let j = super::lean::config()?.ok_or("an instance with templates is proved by the lean prover only (the default, --prover lean or BITZ_LEAN=1)")?;
        if pa.matrices == MatricesMode::Memory {
            let t = Instant::now();
            let mats = super::tmpl::expand(&l.instance)?;
            tm.push("expand the templates", t);
            super::lean::prove_expanded(super::lean::InstIn::Owned(&mut l.instance), &mats, &st, super::lean::FIn::Owned(f), &theta, knobs, &mut tm, j)?
        } else {
            super::lean::prove_templates(super::lean::InstIn::Owned(&mut l.instance), &st, super::lean::FIn::Owned(f), &theta, knobs, &mut tm, j)?
        }
    } else if super::lean::config()?.is_some() {
        super::prover::prove_core_owned(&mut l.instance, &st, f, &theta, knobs, &mut tm)?
    } else {
        prove_core(&l.instance, &st, &f, &theta, knobs, &mut tm)?
    };
    Ok(Output { instance: l.instance, statement: st, core, timings: tm, witness_range: None, kind: "instance directory (docs/FORMAT.md)" })
}

/// The prover's `--matrices` and `--shape` against the run. `--matrices
/// memory` with no `--shape` passes and changes nothing. `--matrices stream` needs `--shape`,
/// `BITZ_LEAN=1` (the lean prover is the one that reads the matrices in passes), an instance
/// directory, and neither `--reference-paths` nor `--s-only` (both read the CSRs).
pub fn prove_matrices_check(dir: &Path, args: &V2Args, pa: &V2ProverArgs) -> Result<(), String> {
    match pa.matrices {
        // `auto` is resolved before the run (resolve_matrices); an explicit record means the stream.
        MatricesMode::Auto => {
            let m = if pa.shape.is_some() { MatricesMode::Stream } else { MatricesMode::Memory };
            prove_matrices_check(dir, args, &V2ProverArgs { matrices: m, ..pa.clone() })
        }
        MatricesMode::Memory if pa.shape.is_some() => Err("--shape is for --matrices stream".into()),
        MatricesMode::Memory => Ok(()),
        MatricesMode::Stream => {
            if super::lean::config()?.is_none() {
                return Err("--matrices stream is the lean prover's (the default, --prover lean or BITZ_LEAN=1, BITZ_LEAN_J=<J>, default 1): the reference prover (--prover reference, BITZ_LEAN=0, or a test prover) reads the six matrices from memory".into());
            }
            if pa.shape.is_none() {
                return Err("--matrices stream needs --shape (a shape directory made by ni-v2-shape)".into());
            }
            if !format::is_format_dir(dir) {
                return Err("--matrices stream is for an instance directory (docs/FORMAT.md)".into());
            }
            if args.reference_paths || pa.s_only {
                return Err("--matrices stream is for the lean prover's passes: --reference-paths and --s-only read the matrices from memory".into());
            }
            Ok(())
        }
    }
}

/// `ni-prove --matrices stream --shape S` (protocol v2, the lean prover): the
/// instance directory's descriptors with S's record and compact files (`stream::load_stream`: the
/// descriptor checks, the record against the instance), the witness, the statement and the weight
/// oracle as [`prove_format`] reads them, then the lean prover with the compact files as its
/// matrices (`lean::prove_stream`). No CSR is read or built. The same proof bytes.
pub fn prove_format_stream(dir: &Path, pa: &V2ProverArgs, knobs: &Knobs) -> Result<Output, String> {
    let j = super::lean::config()?.ok_or("--matrices stream needs the lean prover (the default, --prover lean or BITZ_LEAN=1)")?;
    let shape = pa.shape.as_deref().ok_or("--matrices stream needs --shape (a shape directory made by ni-v2-shape)")?;
    if knobs.cheat != Cheat::None {
        return Err("--matrices stream runs the lean prover, which is the honest prover: --cheat is refused (BITZ_LEAN; a test prover runs with --matrices memory)".into());
    }
    let mut tm = Timings::default();
    let t = Instant::now();
    let (mut l, sh, _) = super::stream::load_stream(dir, shape)?;
    tm.push("load instance", t);
    let t = Instant::now();
    let (st, f) = format::prover_inputs(dir, &l, pa.witness.as_deref(), pa.statement.as_deref())?;
    tm.push("witness", t);
    let t = Instant::now();
    let theta = format::theta_oracle(dir, &l)?;
    tm.push("weight oracle (commit in memory or map)", t);
    let core = super::lean::prove_stream(&mut l.instance, &sh, &st, f, &theta, knobs, &mut tm, j)?;
    Ok(Output { instance: l.instance, statement: st, core, timings: tm, witness_range: None, kind: "instance directory (docs/FORMAT.md), matrices streamed from a shape record" })
}

/// `ni-prove --protocol v2`: writes `<out>/statement.bin` and `<out>/proof.bin` and prints one
/// JSON line. Exit code 1 if the prover aborts.
///
/// The prover's paths (`pp`: the lean prover, the disk store, the matrices, the GKR bound)
/// are resolved first ([`resolve_paths`]), set for the whole process, noticed on stderr and
/// reported in the summary's `paths`.
#[allow(clippy::too_many_arguments)]
pub fn prove_main(model: &str, data_dir: &Path, out: &Path, args: &V2Args, pa: &V2ProverArgs, pp: &V2PathArgs, claim_s: Option<&str>, zero_rows: Option<&Path>) -> ! {
    let abort = |e: String| -> ! {
        eprintln!("prover aborted: {e}");
        println!("{}", json!({"model": model, "protocol": "v2", "prover": "aborted", "reason": e}));
        std::process::exit(1);
    };
    let claim_s = match claim_s.map(|s| s.parse::<Integer>()) {
        None => None,
        Some(Ok(s)) => Some(s),
        Some(Err(_)) => abort("--claim-s is not a decimal integer".into()),
    };
    super::fast::set_reference(args.reference_paths);
    let knobs = Knobs { claim_s, no_exact_abort: pa.no_exact_abort, cheat: pa.cheat, zero_bitmap: zero_rows.is_some(), ..Knobs::default() };
    let dir = data_dir.join(model);
    let paths = match resolve_paths(model, data_dir, out, args, pa, pp) {
        Ok(p) => p,
        Err(e) => abort(e),
    };
    for n in &paths.notices {
        eprintln!("ni-prove: {n}");
    }
    let set = super::lean::set_process(paths.lean)
        .and_then(|()| bitz::typed::scratch::set_process(paths.store.clone()))
        .and_then(|()| bitz::gkr::set_process_bound(paths.bound.clone()));
    if let Err(e) = set {
        abort(e);
    }
    let pa = &V2ProverArgs { matrices: paths.matrices, shape: paths.shape.clone(), ..pa.clone() };
    if let Err(e) = prove_matrices_check(&dir, args, pa) {
        abort(e);
    }
    if pa.s_only {
        if !format::is_format_dir(&dir) || args.refuse_for_format().is_err() || knobs.cheat != Cheat::None || pa.no_exact_abort || knobs.claim_s.is_some() {
            abort("--s-only is for an instance directory (docs/FORMAT.md), with no run-parameter option and no test knob".into());
        }
        match super::sonly::run(&dir, pa.witness.as_deref(), pa.statement.as_deref(), zero_rows, pa.s_only_residuals.as_deref(), pa.matrices == MatricesMode::Memory) {
            Ok(mut v) => {
                v["model"] = json!(model);
                v["protocol"] = json!("v2");
                println!("{v}");
                std::process::exit(0);
            }
            Err(e) => abort(e),
        }
    }
    let mut class_file = None;
    let o = if format::is_format_dir(&dir) {
        if let Err(e) = args.refuse_for_format() {
            abort(e);
        }
        if zero_rows.is_some() {
            abort("--zero-rows is for v1 exports (the bitmap of exact rows in the export's row order)".into());
        }
        prove_format(&dir, pa, &knobs)
    } else {
        if pa.witness.is_some() || pa.statement.is_some() || matches!(pa.cheat, Cheat::ThetaEntry) {
            abort("--witness, --statement and --cheat theta-entry are for instance directories (docs/FORMAT.md)".into());
        }
        let cfg = match (args.run_params(), args.class_file()) {
            (Ok(par), Ok(cf)) => Config { par, class_file: cf.to_path_buf(), knobs: knobs.clone() },
            (Err(e), _) | (_, Err(e)) => abort(e),
        };
        class_file = Some(cfg.class_file.display().to_string());
        prove_export(model, data_dir, &cfg).map(|o| Output {
            instance: o.instance,
            statement: o.statement,
            core: o.core,
            timings: o.timings,
            witness_range: Some(o.witness_range),
            kind: "v1 export and class file",
        })
    };
    let o = match o {
        Ok(o) => o,
        Err(e) => abort(e),
    };
    std::fs::create_dir_all(out).expect("create out dir");
    let (inst, core) = (&o.instance, &o.core);
    let mut zero_count = None;
    if let (Some(path), Some((bits, count))) = (zero_rows, &core.zero_bitmap) {
        std::fs::write(path, bits).expect("write zero rows");
        zero_count = Some(*count);
    }
    let proof_bytes = core.proof.to_bytes();
    std::fs::write(out.join("statement.bin"), o.statement.to_bytes()).expect("write");
    std::fs::write(out.join("proof.bin"), &proof_bytes).expect("write");
    let row_bits = inst.par.grids.row_bits();
    // For information only (docs/PROTOCOL.md §1.1 bounds ‖E‖₂): max_r |E_r| ≤ ε/√m, i.e. max e²·m ≤ ε²·G².
    let eps = &inst.par.eps;
    let g2 = Integer::from(1) << (4 * row_bits);
    let inf_ok = Integer::from(core.max_e.square_ref()) * inst.m() as u64 * eps.denom() * eps.denom() <= Integer::from(eps.numer() * eps.numer()) * &g2;
    let (budget_rows, budget_worst) = budget_json(inst);
    let st = &core.proof.stage;
    let ior_bytes = core.proof.head_len();
    let fe = 16usize;
    let sc_bytes = |sc: &Vec<Vec<u128>>| 4 + sc.iter().map(|p| 4 + fe * p.len()).sum::<usize>();
    let prod_bytes = sc_bytes(&st.prod_sc) + 4 + fe * st.factors.len();
    let red_bytes = sc_bytes(&st.red_theta) + fe + sc_bytes(&st.red_w) + fe;
    let k = &core.proof;
    let mut summary = json!({
        "model": model,
        "protocol": "v2",
        "instance_kind": o.kind,
        "prover": if knobs.honest() { "honest".to_string() } else { format!("test prover ({knobs:?})") },
        "class_file": class_file,
        "instance": instance_json(inst),
        "instance_digest": hex(&inst.digest(&o.statement)),
        "margin_T": margin_t_json(Some(inst)),
        "params_frame_sha256": hex(&transcript::hash_frames(&[&inst.params_bytes()])),
        "rounds": {"sc1": k.sc1.len(), "sc2": k.sc2.len(), "prod_sc": st.prod_sc.len(),
                   "red_theta": st.red_theta.len(), "red_w": st.red_w.len()},
        "factor_values": st.factors.len(),
        "product_values_sha256": hex(&core.product_digest),
        "fast_paths": core.notes,
        "true_S_bits": core.true_s.significant_bits(),
        "true_norm_E": norm_e(&core.true_s, row_bits),
        "true_norm_E_log2": norm_e(&core.true_s, row_bits).log2(),
        "honest_side": "‖E‖₂ ≤ ε (docs/PROTOCOL.md §1.1): true_S_within_eps",
        "true_S_within_eps": inst.eps_ok(&core.true_s),
        "norm_E_within_eps_over_16": inst.eps_ok(&Integer::from(&core.true_s * 256u32)),
        "max_abs_E": norm_e(&Integer::from(core.max_e.square_ref()), row_bits),
        "inf_norm_within_eps_over_sqrt_m_info": inf_ok,
        "true_S": core.true_s.to_string(),
        "claimed_S": k.s.to_string(),
        "exact_rows_nonzero": core.exact_nonzero.0,
        "exact_rows_nonzero_first": core.exact_nonzero.1.iter().map(|r| json!({"exact_row": r, "export_row": inst.exact_src.get(*r)})).collect::<Vec<_>>(),
        "zero_rows": zero_count,
        "budget_rows": budget_rows,
        "budget_worst": budget_worst,
        "q": core.q.to_string(),
        "proof_bytes": proof_bytes.len(),
        "proof_bytes_by_part": {"Π_IOR and reductions": ior_bytes, "opening θ": k.open_theta.len(), "opening w": k.open_w.len(),
                                "of which Π_prod": prod_bytes, "of which the reductions": red_bytes},
        "seconds": o.timings.json(),
        "seconds_total": o.timings.total(),
        "bitz_timing": bitz::timing::json(),
        "prep_timing": model::timing::entries().into_iter().map(|(l, s)| json!([l, (s * 1e4).round() / 1e4])).collect::<Vec<_>>(),
        "glibc_tunables": std::env::var("GLIBC_TUNABLES").ok(),
        "paths": paths.json,
        "shipped_values": shipped_json(inst),
    });
    if let Some(r) = &core.matrix_report {
        // The lean prover's matrix source; the entry counts are its.
        summary["instance"]["nnz"] = r["nnz"].clone();
        summary["matrices"] = r.clone();
    }
    if let Some(wr) = &o.witness_range {
        summary["witness_range"] = json!({"F_x": inst.par.grids.f_x, "rounding": "trunc(w·2^F_c), then half-even to 2^-F_x",
            "changed": wr.changed, "min": wr.min.to_string(), "max": wr.max.to_string(), "b_min": wr.b_min,
            "max_abs_real": wr.max_abs as f64 * 2f64.powi(-(inst.par.grids.f_x as i32))});
    }
    println!("{summary}");
    std::process::exit(0);
}

/// What `ni-verify` and `ni-tamper` load under v2: the verifier's instance, its statement (own
/// `in` and prompt, the prover's `out` and reply), and the proof with its bytes.
fn load_for_verifier(model: &str, data_dir: &Path, input: &Path, prompt: Option<&Path>, args: &V2Args) -> Result<(Instance, f64, Result<(Statement, Proof, Vec<u8>), String>), String> {
    let t = Instant::now();
    let dir = data_dir.join(model);
    let format_dir = format::is_format_dir(&dir);
    let inst = if format_dir {
        args.refuse_for_format()?;
        if prompt.is_some() {
            return Err("--prompt is for v1 exports; an instance directory carries its prompt's token ids".into());
        }
        format::load(&dir).map_err(|e| format!("instance: {e}"))?.instance
    } else {
        load_instance(model, data_dir, args.class_file()?, args.run_params()?).map_err(|e| format!("instance: {e}"))?
    };
    let load_s = t.elapsed().as_secs_f64();
    let rest = (|| {
        let claimed = Statement::from_bytes(&std::fs::read(input.join("statement.bin")).map_err(|e| e.to_string())?)?;
        let st = if format_dir {
            // The verifier's own `in` and prompt are checked against the claim before the
            // transcript (check_statement); the reply and `out` are the prover's.
            inst.check_statement(&claimed)?;
            claimed
        } else {
            let prompt_path = prompt.map(Path::to_path_buf).unwrap_or_else(|| data_dir.join(model).join("prompt.json"));
            let prompt = load_prompt(&prompt_path)?;
            inst.statement(&prompt, &claimed)?
        };
        let bytes = std::fs::read(input.join("proof.bin")).map_err(|e| e.to_string())?;
        let proof = Proof::from_bytes(&bytes)?;
        if proof.to_bytes() != bytes {
            return Err("proof: re-encoding differs from the input bytes".into());
        }
        Ok((st, proof, bytes))
    })();
    Ok((inst, load_s, rest))
}

/// `ni-verify --protocol v2`. Exit code 0 = accept, 1 = reject. One JSON line.
pub fn verify_main(model: &str, data_dir: &Path, input: &Path, prompt: Option<&Path>, args: &V2Args) -> ! {
    let reject = |e: String, inst: Option<&Instance>| -> ! {
        println!("{}", json!({"model": model, "protocol": "v2", "verdict": "reject", "reason": e, "margin_T": margin_t_json(inst), "N_V": transcript::sha256_calls()}));
        std::process::exit(1);
    };
    super::fast::set_reference(args.reference_paths);
    let (inst, load_s, rest) = match load_for_verifier(model, data_dir, input, prompt, args) {
        Ok(x) => x,
        Err(e) => reject(e, None),
    };
    let (st, proof, bytes) = match rest {
        Ok(x) => x,
        Err(e) => reject(e, Some(&inst)),
    };
    match verify(&inst, &st, &proof) {
        Ok(tm) => {
            let (_, worst) = budget_json(&inst);
            // A report only: the verifier's seconds for the claim vectors ṽ(ϱ) of
            // the two reductions (part of "Π_prod and reductions"), and for the one of the
            // selected-logit block's left factor: n_dec pieces of V entries, n_dec·(V + 1) terms. It
            // is the last claim on w when the last block is a selected-logit block (its right
            // factor is public).
            let claim_vectors = super::claims::CLAIM_EVAL_SECONDS.with(|s| {
                let mut out = serde_json::Map::new();
                for (o, secs) in s.borrow().iter() {
                    let total: f64 = secs.iter().sum();
                    match o {
                        bitz::typed::Oracle::Theta => {
                            out.insert("theta: claims".into(), json!(secs.len()));
                            out.insert("theta: seconds".into(), json!(total));
                        }
                        bitz::typed::Oracle::W => {
                            out.insert("w: claims".into(), json!(secs.len()));
                            out.insert("w: seconds".into(), json!(total));
                            let sel = inst.prod.last().filter(|b| b.m == 1 && b.left.is_committed() && matches!(b.right, Factor::Public { rule: super::prod::PublicRule::OnehotCols, .. }));
                            if let (Some(b), Some(x)) = (sel, secs.last()) {
                                out.insert("selected-logit block's left-factor claim: seconds".into(), json!(x));
                                out.insert("selected-logit block's left-factor claim: terms n_dec·(V + 1)".into(), json!(b.n * (b.k / b.n + 1)));
                            }
                        }
                    }
                }
                Value::Object(out)
            });
            println!(
                "{}",
                json!({"model": model, "protocol": "v2", "verdict": "accept", "margin_T": margin_t_json(Some(&inst)), "budget_worst": worst,
                       "proof_bytes": bytes.len(), "instance_digest": hex(&inst.digest(&st)),
                       "instance": instance_json(&inst),
                       "seconds": {"load instance and digest": load_s, "verify": tm.json()},
                       "claim_vectors": claim_vectors,
                       "seconds_verify_total": tm.total(),
                       "N_V": transcript::sha256_calls(),
                       "N_V_note": "SHA-256 calls on whole messages in this verification (load, H(instance), transcript, Merkle paths)",
                       "shipped_values": shipped_json(&inst)})
            );
            std::process::exit(0);
        }
        Err(e) => reject(e, Some(&inst)),
    }
}

/// The claim vectors' seconds of the JSON line (as [`verify_main`] prints them).
fn claim_vectors_json(inst: &Instance) -> Value {
    super::claims::CLAIM_EVAL_SECONDS.with(|s| {
        let mut out = serde_json::Map::new();
        for (o, secs) in s.borrow().iter() {
            let total: f64 = secs.iter().sum();
            match o {
                bitz::typed::Oracle::Theta => {
                    out.insert("theta: claims".into(), json!(secs.len()));
                    out.insert("theta: seconds".into(), json!(total));
                }
                bitz::typed::Oracle::W => {
                    out.insert("w: claims".into(), json!(secs.len()));
                    out.insert("w: seconds".into(), json!(total));
                    let sel = inst.prod.last().filter(|b| b.m == 1 && b.left.is_committed() && matches!(b.right, Factor::Public { rule: super::prod::PublicRule::OnehotCols, .. }));
                    if let (Some(b), Some(x)) = (sel, secs.last()) {
                        out.insert("selected-logit block's left-factor claim: seconds".into(), json!(x));
                        out.insert("selected-logit block's left-factor claim: terms n_dec·(V + 1)".into(), json!(b.n * (b.k / b.n + 1)));
                    }
                }
            }
        }
        Value::Object(out)
    })
}

/// The six values of the last verification on this thread, for `--report-values`.
fn matrix_values_json() -> Value {
    super::verifier::LAST_MATRIX_VALUES.with(|v| match *v.borrow() {
        Some((u, q)) => json!({"q": q.to_string(), "u": u.iter().map(|x| x.to_string()).collect::<Vec<_>>()}),
        None => Value::Null,
    })
}

/// `ni-verify` (protocol v2) with the verifier's options ([`V2VerifyArgs`]). With
/// `--matrices memory`, no `--shape` and no `--report-values` it is [`verify_main`], byte for byte.
/// `--matrices stream --shape S`: the instance directory's descriptors and S's record and compact
/// files ([`super::stream::load_stream`]), then [`super::verifier::verify_with`] with the stream.
/// The JSON line has the keys of [`verify_main`]'s, and `matrices`, the shape's inputs with their
/// bytes, the load split into the instance and the record, and (`--report-values`) the six values.
///
/// `--matrices auto` (the default) is resolved first ([`resolve_matrices`]): the stream
/// with `--shape S` or with the record beside the instance (`<data-dir>/shape`), else memory with a
/// notice on stderr.
pub fn verify_main_with(model: &str, data_dir: &Path, input: &Path, prompt: Option<&Path>, args: &V2Args, va: &V2VerifyArgs) -> ! {
    let eligible = if !format::is_format_dir(&data_dir.join(model)) {
        Err("the instance is a v1 export (only an instance directory streams)".to_string())
    } else if prompt.is_some() || args.reference_paths {
        Err("--prompt and --reference-paths read the matrices from memory".to_string())
    } else {
        Ok(())
    };
    // An instance with templates: the description is the matrices. No shape record is looked for.
    let templates = format::has_templates(&data_dir.join(model));
    let refused = if templates { verify_templates_check(va.matrices, va.shape.as_deref()).err() } else { None };
    let (matrices, shape, note) = if templates {
        (va.matrices, None, None)
    } else {
        let (matrices, shape, _, note) = resolve_matrices(va.matrices, va.shape.as_deref(), data_dir, model, eligible);
        (matrices, shape, note)
    };
    if let Some(n) = note {
        eprintln!("ni-verify: {n}");
    }
    let va = &V2VerifyArgs { matrices, shape, ..va.clone() };
    if !templates && va.matrices == MatricesMode::Memory && va.shape.is_none() && !va.report_values {
        verify_main(model, data_dir, input, prompt, args);
    }
    let mode = match va.matrices {
        MatricesMode::Stream => "stream",
        MatricesMode::Auto if templates => "templates",
        _ => "memory",
    };
    let reject = |e: String, inst: Option<&Instance>| -> ! {
        let mut v = json!({"model": model, "protocol": "v2", "verdict": "reject", "reason": e, "margin_T": margin_t_json(inst), "matrices": mode, "N_V": transcript::sha256_calls()});
        if va.report_values {
            v["matrix_values"] = matrix_values_json();
        }
        println!("{v}");
        std::process::exit(1);
    };
    if let Some(e) = refused {
        reject(e, None);
    }
    super::fast::set_reference(args.reference_paths);
    let dir = data_dir.join(model);
    let (inst, sh, load_s, rec_s, rest) = match va.matrices {
        MatricesMode::Memory | MatricesMode::Auto => {
            if va.shape.is_some() {
                reject("--shape is for --matrices stream".into(), None);
            }
            match load_for_verifier(model, data_dir, input, prompt, args) {
                Ok((inst, load_s, rest)) => {
                    if let Err(e) = memory_with_templates(va.matrices, &inst) {
                        reject(e, Some(&inst));
                    }
                    (inst, None, load_s, None, rest)
                }
                Err(e) => reject(e, None),
            }
        }
        MatricesMode::Stream => {
            let Some(shape) = va.shape.as_deref() else { reject("--matrices stream needs --shape (a shape directory made by ni-v2-shape)".into(), None) };
            if !format::is_format_dir(&dir) || prompt.is_some() || args.reference_paths {
                reject("--matrices stream is for an instance directory (docs/FORMAT.md), without --prompt and without --reference-paths".into(), None);
            }
            if let Err(e) = args.refuse_for_format() {
                reject(e, None);
            }
            let t = Instant::now();
            let (l, sh, rec_s) = match super::stream::load_stream(&dir, shape) {
                Ok(x) => x,
                Err(e) => reject(format!("instance: {e}"), None),
            };
            let load_s = t.elapsed().as_secs_f64() - rec_s;
            let inst = l.instance;
            let rest = (|| {
                let claimed = Statement::from_bytes(&std::fs::read(input.join("statement.bin")).map_err(|e| e.to_string())?)?;
                inst.check_statement(&claimed)?;
                let bytes = std::fs::read(input.join("proof.bin")).map_err(|e| e.to_string())?;
                let proof = Proof::from_bytes(&bytes)?;
                if proof.to_bytes() != bytes {
                    return Err("proof: re-encoding differs from the input bytes".to_string());
                }
                Ok((claimed, proof, bytes))
            })();
            (inst, Some(sh), load_s, Some(rec_s), rest)
        }
    };
    let (st, proof, bytes) = match rest {
        Ok(x) => x,
        Err(e) => reject(e, Some(&inst)),
    };
    match super::verifier::verify_with(&inst, &st, &proof, sh.as_ref()) {
        Ok(tm) => {
            let (_, worst) = budget_json(&inst);
            let mut ij = instance_json(&inst);
            let mut secs = json!({"load instance and digest": load_s, "verify": tm.json()});
            let mut v = json!({"model": model, "protocol": "v2", "verdict": "accept", "margin_T": margin_t_json(Some(&inst)), "budget_worst": worst,
                               "proof_bytes": bytes.len(), "instance_digest": hex(&inst.digest(&st)), "matrices": mode});
            if let Some(sh) = &sh {
                ij["nnz"] = json!(sh.rec.mats.iter().map(|r| r.nnz).collect::<Vec<_>>());
                secs["load shape record and compact files' headers"] = json!(rec_s.unwrap_or(0.0));
                v["shape"] = json!({"dir": sh.dir.display().to_string(), "inputs": sh.rec.inputs_json(), "read_per_proof_bytes": sh.compact_bytes()});
            }
            v["instance"] = ij;
            v["seconds"] = secs;
            v["claim_vectors"] = claim_vectors_json(&inst);
            v["seconds_verify_total"] = json!(tm.total());
            v["N_V"] = json!(transcript::sha256_calls());
            v["N_V_note"] = json!("SHA-256 calls on whole messages in this verification (load, the shape record and the compact files' re-hash, H(instance), transcript, Merkle paths)");
            v["shipped_values"] = shipped_json(&inst);
            if va.report_values {
                v["matrix_values"] = matrix_values_json();
            }
            println!("{v}");
            std::process::exit(0);
        }
        Err(e) => reject(e, Some(&inst)),
    }
}

/// `ni-tamper --protocol v2`. Exit code 0 iff the original is accepted and every tamper is
/// rejected. One JSON line.
pub fn tamper_main(model: &str, data_dir: &Path, input: &Path, prompt: Option<&Path>, args: &V2Args, stride: usize, opening_flips: usize) -> ! {
    let fail = |e: String| -> ! {
        println!("{}", json!({"model": model, "protocol": "v2", "original": "rejected", "reason": e}));
        std::process::exit(2);
    };
    super::fast::set_reference(args.reference_paths);
    let (mut inst, _, rest) = match load_for_verifier(model, data_dir, input, prompt, args) {
        Ok(x) => x,
        Err(e) => fail(e),
    };
    if !inst.templates.is_empty() {
        fail("ni-tamper does not take an instance with templates".into());
    }
    let (st, proof, bytes) = match rest {
        Ok(x) => x,
        Err(e) => fail(e),
    };
    let mut out = tamper::sweep(&mut inst, &st, &proof, &bytes, &tamper::Options { stride, opening_flips });
    let ok = out["all_rejected"] == json!(true);
    out["model"] = json!(model);
    out["protocol"] = json!("v2");
    println!("{out}");
    std::process::exit(if ok { 0 } else { 2 });
}

/// The resolution of the defaults (pure parts: no environment variable is read or set).
#[cfg(test)]
mod tests_d {
    use super::*;

    #[test]
    fn the_lean_prover_is_the_default_and_the_option_wins() {
        use super::super::lean::resolve;
        assert_eq!(resolve(None, None, None, None, true), Ok((Some(1), "default")));
        assert_eq!(resolve(None, None, Some(""), None, true), Ok((Some(1), "default")));
        assert_eq!(resolve(None, None, None, None, false), Ok((None, "default")), "the library's default");
        assert_eq!(resolve(None, None, Some("0"), None, true), Ok((None, "BITZ_LEAN")));
        assert_eq!(resolve(None, None, Some("1"), Some("2"), false), Ok((Some(2), "BITZ_LEAN")));
        assert_eq!(resolve(None, None, None, Some("0"), true), Ok((Some(0), "default")), "BITZ_LEAN_J alone with the lean default");
        assert_eq!(resolve(Some(false), None, Some("1"), None, true), Ok((None, "--prover")), "the option wins over BITZ_LEAN");
        assert_eq!(resolve(Some(true), Some(3), Some("0"), Some("1"), false), Ok((Some(3), "--prover")));
        for (o, e, ej) in [(None, Some("2"), None), (None, Some("1"), Some("9")), (None, Some("0"), Some("1")), (Some(false), None, Some("1")), (None, None, Some("x"))] {
            let r = resolve(o, None, e, ej, true);
            assert!(r.as_ref().is_err_and(|m| m.contains("BITZ_LEAN")), "{o:?} {e:?} {ej:?}: {r:?}");
        }
        assert!(resolve(Some(true), Some(9), None, None, true).is_err());
        assert!(resolve(Some(false), Some(1), None, None, true).is_err(), "--lean-j with the reference prover");
    }

    #[test]
    fn the_disk_store_is_the_default_of_the_binary_and_memory_of_the_library() {
        use bitz::typed::scratch::Config;
        let out = Path::new("/nowhere/out");
        let dir = Path::new("/nowhere/scratch");
        let (c, w) = Config::resolve(Some(true), Some(dir), Some("memory"), Some(out)).unwrap();
        assert_eq!((c.map(|c| c.dir), w), (Some(dir.to_path_buf()), "--w-store"), "the option wins over BITZ_W_STORE");
        assert_eq!(Config::resolve(None, None, Some("memory"), Some(out)).unwrap(), (None, "BITZ_W_STORE"));
        assert_eq!(Config::resolve(Some(false), None, Some("disk"), Some(out)).unwrap(), (None, "--w-store"));
        assert!(Config::resolve(None, None, None, Some(out)).unwrap().0.is_some(), "the binary's default: disk");
        assert!(Config::resolve(None, None, Some(""), Some(out)).unwrap().0.is_some());
        assert_eq!(Config::resolve(None, None, None, None).unwrap(), (None, "default"), "the library's default: memory");
        assert!(Config::resolve(None, None, Some("tape"), Some(out)).is_err_and(|e| e.contains("BITZ_W_STORE=tape: expected disk or memory")));
        assert!(Config::resolve(Some(false), Some(dir), None, Some(out)).is_err(), "--w-scratch with the memory store");
        if std::env::var_os("BITZ_W_SCRATCH").is_none() {
            assert_eq!(Config::resolve(None, None, None, Some(out)).unwrap().0.map(|c| c.dir), Some(out.to_path_buf()), "under --out");
        }
    }

    #[test]
    fn the_matrices_stream_when_a_record_is_available() {
        let d = std::env::temp_dir().join(format!("ni-d-matrices-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("F47")).unwrap();
        let s = Path::new("/elsewhere/shape");
        let ok = || Ok(());
        let no = || Err("not eligible".to_string());
        // No record: memory, with a notice.
        let (m, sh, from, note) = resolve_matrices(MatricesMode::Auto, None, &d, "F47", ok());
        assert_eq!((m, sh, from), (MatricesMode::Memory, None, "default"));
        assert!(note.is_some_and(|n| n.contains("no shape record")));
        // --shape given: the stream, whatever the eligibility (the refusals come later).
        assert_eq!(resolve_matrices(MatricesMode::Auto, Some(s), &d, "F47", no()).0, MatricesMode::Stream);
        // Explicit modes are kept.
        assert_eq!(resolve_matrices(MatricesMode::Memory, Some(s), &d, "F47", ok()).0, MatricesMode::Memory);
        assert_eq!(resolve_matrices(MatricesMode::Stream, None, &d, "F47", ok()).0, MatricesMode::Stream);
        // The record beside the instance.
        std::fs::create_dir_all(d.join("shape")).unwrap();
        std::fs::write(d.join("shape/shape.json"), "{}").unwrap();
        let (m, sh, from, note) = resolve_matrices(MatricesMode::Auto, None, &d, "F47", ok());
        assert_eq!((m, sh, from, note), (MatricesMode::Stream, Some(d.join("shape")), "default location", None));
        let (m, _, _, note) = resolve_matrices(MatricesMode::Auto, None, &d, "F47", no());
        assert_eq!(m, MatricesMode::Memory);
        assert!(note.is_some_and(|n| n.contains("not eligible")));
        assert_eq!(default_shape(&d, "shape"), None, "a model called shape is not its own record");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_gkr_bound_options() {
        use bitz::gkr::{Bound, bound_max_log, default_max_log, parse_target};
        assert_eq!(parse_target("auto", "x"), Ok(Bound::Auto));
        assert_eq!(parse_target("off", "x"), Ok(Bound::Default));
        assert_eq!(parse_target("1.5", "x"), Ok(Bound::TargetGib(1.5, "x".into())));
        for bad in ["0", "-1", "nan", "inf", "", "lots"] {
            assert!(parse_target(bad, "x").is_err(), "{bad}");
        }
        // n′ = r₁ + r₂ − 7 at L = 33 (r₁ = 18, r₂ = 15).
        let d = default_max_log(18, 15);
        assert_eq!(bound_max_log(&Bound::Default, 18, 15), d);
        assert_eq!(bound_max_log(&Bound::MaxLog(20), 18, 15), 20);
        assert_eq!(bound_max_log(&Bound::TargetGib(1e6, "x".into()), 18, 15), d);
        assert_eq!(bound_max_log(&Bound::TargetGib(1e-6, "x".into()), 18, 15), d - 2);
        // The automatic bound never raises the bound above n′.
        assert!(bound_max_log(&Bound::Auto, 18, 15) <= d);
    }
}
