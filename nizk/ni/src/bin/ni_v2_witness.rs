//! `ni-v2-witness --exec DIR --out INSTANCE_DIR [--out INSTANCE_DIR …]`: the v2 executor.
//! Writes `witness.bin` and `statement.bin`
//! (docs/FORMAT.md §10, §9) into each instance directory, from one run of the model.
//!
//! - **The model:** `DIR/primary_model.onnx`, which the v2 compiler wrote with the weights the
//!   commitment denotes (`t/D_θ` from the store, exact in binary64), the scores computed as
//!   `(q·kᵀ)/8` (docs/PROTOCOL.md §3.6.1) and no `had` tensors. It runs in IEEE binary128 with the artifact's
//!   unchanged executor (`model::OnnxRunner<F128>`), as v1's witness does.
//! - **One rounding per committed value:** every value the executor lists is rounded once to
//!   `D_x = 2^{F_x}`, half to even, from its binary128 value: `f = round_half_even(v·2^{F_x})`.
//!   There is no truncation at `2^−75` and no re-rounding (v1 truncates at
//!   `2^−F_c` and then re-rounds). The values are computed from the unrounded binary128 values of
//!   their inputs; only the committed copy is rounded.
//! - **Placement:** the value with executor index `e` goes to W position `witness_map[e]`
//!   (`DIR/witness_map.bin`, from the compiler); W positions no value occupies hold `0`.
//! - **Derived values:** the selected logits `u_p = z_{p, y_p}` with `y_p` the argmax (lowest index
//!   on ties) of decision `p`'s committed logits; the claimed reply is `y`.
//! - **Several reply tokens:** a model that feeds more tokens than the prompt has
//!   (`n + n` tokens fed as one pass) reads the claimed reply from `--reply id,id,…`: the fed
//!   tokens are the prompt's ids, then the reply's. `u_p` is then the committed logit of the
//!   *claimed* token, and the report gives each decision's committed argmax and margin, so that a
//!   driver can find the greedy reply (the claim is the greedy reply when every decision's argmax
//!   equals its claimed token).
//! - **The margin values** (docs/PROTOCOL.md §3.7, §4.9): for an instance with a margin
//!   block, `v_{p,k} = u_p − z_{p,k} − T·[k ≠ y_p] − R_w`. **The honest prover refuses the reply**
//!   when a committed margin `z_{p,y_p} − z_{p,k}`, `k ≠ y_p`, is below `T`: `v` would be below its
//!   width. The instance's files are then not written, a `witness.bin` and a `statement.bin` left
//!   there by an earlier run are removed, and the exit code is 3. A margin exactly `T`
//!   is accepted. The test knob `--commit-refused` writes the witness anyway, with `v = −R_w` where
//!   it would be below the width (a test of the prover the zero-check rejects).
//! - **Softmax indicators:** for each rule
//!   `onehot_first` of `exec.json` (one per softmax, its indicators `ι` by executor range), only
//!   the first maximal kept entry of a row keeps `ι = 1`; the executor marks every maximal entry,
//!   which on a tied maximum would break the exact row `Σι = 1`.
//! - **The statement:** the constant `D_g`, the instance's own `in` (from `instance.json`), `out`
//!   (the executor's public outputs rounded half to even to `D_g`), the prompt's ids (from
//!   `instance.json`), the reply.
//!
//! The honest prover's width abort is here too: a value with `|f| ≥ 2^{b_w−1}` stops the run.

use std::path::{Path, PathBuf};
use std::time::Instant;

// The executor in bounded memory (the default; --executor reference or
// BITZ_EXEC_LEAN=0 for the reference executor).
#[path = "ni_v2_witness/lean.rs"]
mod lean;

const USAGE: &str = "ni-v2-witness --exec DIR --out INSTANCE_DIR [--out …] [--reply id,id,…] [--executor reference|lean] [--commit-refused] [--compare-double-rounding]
  --executor reference|lean  the executor: lean (each tensor freed after its last reader, each
                             listed value placed as it is produced) or reference (every tensor kept to the end);
                             the same files byte for byte [default: lean; env BITZ_EXEC_LEAN=1|0]";

const ENV_HELP: &str = "Environment (read only when its option is not given; none changes a byte of witness.bin or statement.bin):
  BITZ_EXEC_LEAN=0|1        the reference (0) or the lean (1) executor; unset or empty: lean; any other value refused  [--executor]
  SPAIN_SERIAL_MATMUL       matrix products on one thread; unset: parallel
  RAYON_NUM_THREADS=N       worker threads; unset: one per CPU
See docs/OPTIONS.md.";

use model::{F128, FromPrimitive, HighPrecision, OnnxRunner, ToPrimitive};
use ni::v2::format::write_ints;
use ni::v2::instance::Statement;
use serde_json::{Value, json};

fn die(e: String) -> ! {
    println!("{}", json!({"witness": "failed", "reason": e}));
    std::process::exit(1);
}

/// The softmax indicator rules of `exec.json` (`onehot_first`): `(exec_start, rows,
/// len)` each. A rule must cover exactly the executor's output `<node>.is_max`, one value per
/// entry, `rows·len` of them; anything else stops the run. An `exec.json` without the key (an
/// older export) has no rule.
fn onehot_first_rules(ej: &Value, order: &[String], kinds: &[&str], lens: &[usize]) -> Vec<(usize, usize, usize)> {
    let Some(rules) = ej.get("onehot_first").and_then(Value::as_array) else { return vec![] };
    let mut start = std::collections::HashMap::new();
    let mut e = 0usize;
    for ((name, kind), len) in order.iter().zip(kinds).zip(lens) {
        if *kind == "primary" {
            start.insert(name.as_str(), (e, *len));
            e += len;
        }
    }
    rules
        .iter()
        .map(|r| {
            let get = |k: &str| r[k].as_u64().unwrap_or_else(|| die(format!("exec.json: onehot_first without {k}"))) as usize;
            let (s, rows, len) = (get("exec_start"), get("rows"), get("len"));
            let node = r["node"].as_str().unwrap_or_else(|| die("exec.json: onehot_first without node".into()));
            let want = format!("{node}.is_max");
            match start.get(want.as_str()) {
                Some(&(s0, n)) if s0 == s && Some(n) == rows.checked_mul(len) && len > 0 => (s, rows, len),
                other => die(format!("exec.json: the rule onehot_first of {node} (start {s}, {rows} × {len}) is not the executor's output {want} ({other:?})")),
            }
        })
        .collect()
}

fn read_json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap_or_else(|e| die(format!("{}: {e}", p.display())))).unwrap_or_else(|e| die(format!("{}: {e}", p.display())))
}

/// `round_half_even(v·2^f)` as an integer, from the binary128 value (one IEEE rounding).
fn round_to(v: &F128, scale: &F128) -> i128 {
    let x = (v.clone() * scale.clone()).round_half_even();
    if x.is_nan() {
        die("a value of the executor is not a number".into());
    }
    x.to_i128().unwrap_or_else(|| die("a value does not fit an i128".into()))
}

/// The double rounding of the same value, for the report of `--compare-double-rounding`: v1's cast
/// `trunc(v·2^{F_c})` (`F128 as i128`, truncation toward zero), then a re-rounding half to
/// even to `2^{−F}`. Returns the result and whether the truncated value lay on a tie of `2^{−F}`.
fn v2_double(v: &F128, s75: &F128, f: u32) -> (i128, bool) {
    let t = (v.clone() * s75.clone()).to_i128().unwrap();
    let sh = 75 - f;
    let q = t >> sh;
    let r = t - (q << sh);
    let half = 1i128 << (sh - 1);
    let x = if r > half || (r == half && q & 1 == 1) { q + 1 } else { q };
    (x, r == half)
}

/// `ni-v2-witness --run-onnx MODEL --ids CSV --dump NAME --dump-to FILE`: run any primary model
/// (v1's or v2's) on the token ids in binary128 and write the output `NAME` as `i128`s
/// `trunc(v·2^75)`, little-endian: v1's committed value (`F128 as i128` of `v·2^{F_c}`). For the
/// comparison of the logits.
fn dump_mode(model: &str, ids: &str, name: &str, to: &str) -> ! {
    let t = Instant::now();
    let input: Vec<f64> = ids.split(',').map(|x| x.trim().parse::<u64>().unwrap_or_else(|_| die(format!("--ids: {x:?}"))) as f64).collect();
    let mut runner = OnnxRunner::<F128>::read(model).unwrap_or_else(|e| die(format!("{model}: {e}")));
    if runner.input_vec_len() != input.len() {
        die(format!("the model takes {} input values, {} given", runner.input_vec_len(), input.len()));
    }
    let inp = runner.given_input(input);
    let out = runner.run(inp);
    let arr = out.get(name).unwrap_or_else(|| die(format!("the model has no output {name}")));
    let s75 = F128::from_f64(2f64.powi(75)).unwrap();
    let mut bytes = Vec::with_capacity(16 * arr.len());
    for v in arr.iter() {
        bytes.extend_from_slice(&(v.clone() * s75.clone()).to_i128().unwrap().to_le_bytes());
    }
    std::fs::write(to, bytes).unwrap_or_else(|e| die(format!("{to}: {e}")));
    println!("{}", json!({"dump": name, "values": arr.len(), "to": to, "scale": "trunc(v·2^75)", "seconds": t.elapsed().as_secs_f64()}));
    std::process::exit(0);
}

fn main() {
    let t0 = Instant::now();
    let mut exec: Option<PathBuf> = None;
    let mut outs: Vec<PathBuf> = vec![];
    let mut compare = false;
    let mut claimed: Option<Vec<u64>> = None;
    let mut commit_refused = false;
    let mut executor: Option<bool> = None;
    let argv: Vec<String> = std::env::args().collect();
    if argv.get(1).map(String::as_str) == Some("--run-onnx") {
        let get = |k: &str| argv.iter().position(|a| a == k).and_then(|i| argv.get(i + 1)).cloned().unwrap_or_else(|| die(format!("{k} is required")));
        dump_mode(&get("--run-onnx"), &get("--ids"), &get("--dump"), &get("--dump-to"));
    }
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--compare-double-rounding" => compare = true,
            "--commit-refused" => commit_refused = true,
            "--reply" => {
                let v = args.next().unwrap_or_else(|| die("--reply needs the token ids, comma-separated".into()));
                claimed = Some(v.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse::<u64>().unwrap_or_else(|_| die(format!("--reply: {x:?} is not a token id")))).collect());
            }
            "--exec" => exec = args.next().map(PathBuf::from),
            "--out" => outs.push(args.next().map(PathBuf::from).unwrap_or_else(|| die("--out needs a directory".into()))),
            "--executor" => {
                executor = Some(match args.next().as_deref() {
                    Some("lean") => true,
                    Some("reference") => false,
                    v => die(format!("--executor {}: reference or lean", v.unwrap_or(""))),
                })
            }
            "--help" | "-h" => {
                println!("{USAGE}\n\n{ENV_HELP}");
                std::process::exit(0);
            }
            x => die(format!("unknown argument {x}; usage: {USAGE}")),
        }
    }
    let exec = exec.unwrap_or_else(|| die("--exec DIR is required".into()));
    if outs.is_empty() {
        die("at least one --out INSTANCE_DIR".into());
    }
    // The lean executor writes the same files in bounded memory
    // (lean.rs); the reference executor is the path below, unchanged. Lean is the
    // default; the option wins over BITZ_EXEC_LEAN (unset or empty: lean; 0: reference; 1: lean).
    let lean_on = match executor {
        Some(on) => on,
        None => match std::env::var("BITZ_EXEC_LEAN") {
            Err(std::env::VarError::NotPresent) => true,
            Ok(v) if v.is_empty() || v == "1" => true,
            Ok(v) if v == "0" => false,
            Ok(v) => die(format!("BITZ_EXEC_LEAN={v}: 0 or 1 (unset: 1)")),
            Err(e) => die(format!("BITZ_EXEC_LEAN: {e}")),
        },
    };
    if lean_on {
        lean::main_lean(exec, outs, compare, claimed, commit_refused, t0);
    }
    let ej = read_json(&exec.join("exec.json"));
    let n_exec = ej["n_exec"].as_u64().unwrap() as usize;
    let n_exec_executor = ej["n_exec_executor"].as_u64().unwrap() as usize;
    let n_w_used = ej["n_w_used"].as_u64().unwrap() as usize;
    // The witness map.
    let wm = std::fs::read(exec.join("witness_map.bin")).unwrap_or_else(|e| die(format!("witness_map.bin: {e}")));
    if wm.len() < 24 || &wm[0..4] != b"SV2X" || u32::from_le_bytes(wm[4..8].try_into().unwrap()) != 1 {
        die("witness_map.bin: not a v2 witness map".into());
    }
    let (n1, n2) = (u64::from_le_bytes(wm[8..16].try_into().unwrap()) as usize, u64::from_le_bytes(wm[16..24].try_into().unwrap()) as usize);
    if (n1, n2) != (n_exec, n_w_used) || wm.len() != 24 + 8 * n_exec {
        die("witness_map.bin does not match exec.json".into());
    }
    // A negative entry: a value the executor computes and nobody commits (the masked
    // entries of the softmax gadget's internal tensors). It is skipped.
    let map: Vec<i64> = (0..n_exec).map(|i| i64::from_le_bytes(wm[24 + 8 * i..32 + 8 * i].try_into().unwrap())).collect();
    if map.iter().any(|&x| x >= n_w_used as i64) {
        die("witness_map.bin: a position at or past n_w^used".into());
    }
    // The instances, and the executor's input.
    let insts: Vec<Value> = outs.iter().map(|d| read_json(&d.join("instance.json"))).collect();
    let prompt: Vec<u64> = insts[0]["tokens"]["prompt"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    for j in &insts[1..] {
        let p: Vec<u64> = j["tokens"]["prompt"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
        if p != prompt {
            die("the instances have different prompts; run once per prompt".into());
        }
    }
    let input: Vec<f64> = if ej["tokens"].as_bool() == Some(true) {
        // The fed tokens: the prompt's ids, then as many of the claimed reply's as the model feeds
        // (none for a one-decision instance, whose reply id is read by the selected
        // logit only; n for n + n tokens fed as one pass).
        let t_fed = ej["inputs"].as_array().and_then(|a| a.iter().find(|i| i["kind"] == "tokens")).and_then(|i| i["size"].as_u64()).unwrap_or_else(|| die("exec.json: no tokens input".into())) as usize;
        let mut fed: Vec<u64> = prompt.clone();
        if t_fed > prompt.len() {
            let r = claimed.as_ref().unwrap_or_else(|| die(format!("the model feeds {t_fed} tokens and the prompt has {}: give the claimed reply with --reply (the fed tokens are the prompt's ids, then the reply's)", prompt.len())));
            if r.len() < t_fed - prompt.len() {
                die(format!("--reply has {} ids, the model feeds {} of them", r.len(), t_fed - prompt.len()));
            }
            fed.extend(&r[..t_fed - prompt.len()]);
        }
        if fed.len() != t_fed {
            die(format!("the prompt has {} ids, the model feeds {t_fed}", prompt.len()));
        }
        fed.iter().map(|x| *x as f64).collect()
    } else {
        let p = exec.join(ej["input_file"].as_str().unwrap_or_else(|| die("exec.json: no input file".into())));
        let b = std::fs::read(&p).unwrap_or_else(|e| die(format!("{}: {e}", p.display())));
        b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
    };
    // Run the model in binary128.
    let t = Instant::now();
    let mut runner = OnnxRunner::<F128>::read(exec.join("primary_model.onnx").to_str().unwrap()).unwrap_or_else(|e| die(format!("primary_model.onnx: {e}")));
    let order = runner.get_output_order();
    let names: Vec<&str> = ej["outputs"].as_array().unwrap().iter().map(|o| o["name"].as_str().unwrap()).collect();
    if order.iter().map(String::as_str).collect::<Vec<_>>() != names {
        die("the model's outputs are not the ones exec.json lists, in its order".into());
    }
    if runner.input_vec_len() != input.len() {
        die(format!("the model takes {} input values, {} given", runner.input_vec_len(), input.len()));
    }
    let inp = runner.given_input(input);
    let load_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let outv = runner.run(inp);
    let run_s = t.elapsed().as_secs_f64();
    let kinds: Vec<&str> = ej["outputs"].as_array().unwrap().iter().map(|o| o["kind"].as_str().unwrap()).collect();
    let n_listed: usize = order.iter().zip(&kinds).filter(|(_, k)| **k == "primary").map(|(n, _)| outv[n].len()).sum();
    if n_listed != n_exec_executor {
        die(format!("the executor lists {n_listed} committed values, the compiler {n_exec_executor}"));
    }
    let lens: Vec<usize> = order.iter().map(|n| outv[n].len()).collect();
    let onehot = onehot_first_rules(&ej, &order, &kinds, &lens);
    let mut report = vec![];
    let mut any_refused = false;
    for (d, j) in outs.iter().zip(&insts) {
        let t = Instant::now();
        let f_x = j["grids"]["F_x"].as_u64().unwrap() as u32;
        let f_th = j["grids"]["F_theta"].as_u64().unwrap() as u32;
        let b_w = j["b_w"].as_u64().unwrap() as u32;
        let f_g = f_x.max(f_th);
        let sx = F128::from_f64(2f64.powi(f_x as i32)).unwrap();
        let sg = F128::from_f64(2f64.powi(f_g as i32)).unwrap();
        let mut f = vec![0i128; n_w_used];
        let mut e = 0usize;
        let mut outs_pub: Vec<i128> = vec![];
        // --compare-double-rounding: values where the double rounding differs from this one.
        let s75 = F128::from_f64(2f64.powi(75)).unwrap();
        let (mut dr_diff, mut dr_ties, mut dr_diff_not_tie, mut dr_maxdiff) = (0u64, 0u64, 0u64, 0i128);
        let mut cmp = |v: &F128, direct: i128, fbits: u32| {
            if compare && fbits < 75 {
                let (x, tie) = v2_double(v, &s75, fbits);
                dr_ties += tie as u64;
                if x != direct {
                    dr_diff += 1;
                    dr_diff_not_tie += !tie as u64;
                    dr_maxdiff = dr_maxdiff.max((x - direct).abs());
                }
            }
        };
        for (name, kind) in order.iter().zip(&kinds) {
            let arr = &outv[name];
            if *kind == "primary" {
                for v in arr.iter() {
                    let x = round_to(v, &sx);
                    cmp(v, x, f_x);
                    if map[e] >= 0 {
                        f[map[e] as usize] = x;
                    }
                    e += 1;
                }
            } else {
                for v in arr.iter() {
                    let x = round_to(v, &sg);
                    cmp(v, x, f_g);
                    outs_pub.push(x);
                }
            }
        }
        // The softmax indicators. The executor sets
        // ι = 1 at every kept entry equal to its row's maximum (exactly 0 or 1 in binary128, so the
        // committed integer is 0 or D_x); keep the first such entry of each row and set the others
        // to 0, so that Σι = 1 holds on a tied maximum too. `max check1` and `max check2` hold for
        // the cleared entries (ι = 0). The instance does not change; without a tie nothing does.
        let one = 1i128 << f_x;
        let (mut oh_rows, mut oh_cleared, mut oh_tied_rows, mut oh_none) = (0u64, 0u64, 0u64, 0u64);
        for &(start, rows, len) in &onehot {
            for r in 0..rows {
                let mut seen = false;
                let mut tied = false;
                for k in 0..len {
                    let ex = map[start + r * len + k];
                    if ex < 0 {
                        continue; // a masked entry: not committed, and 0
                    }
                    let p = ex as usize;
                    if f[p] == one {
                        if seen {
                            f[p] = 0;
                            oh_cleared += 1;
                            tied = true;
                        } else {
                            seen = true;
                        }
                    } else if f[p] != 0 {
                        die(format!("an indicator of the softmax rule at executor index {} is {}, neither 0 nor D_x", start + r * len + k, f[p]));
                    }
                }
                oh_rows += 1;
                oh_tied_rows += tied as u64;
                oh_none += !seen as u64;
            }
        }
        // Derived: the selected logits, then the margin values.
        let mut reply = vec![];
        let mut b128_argmax = vec![];
        let mut committed_argmax: Vec<u64> = vec![];
        let mut margins: Vec<Value> = vec![];
        let mut margin_report = Value::Null;
        let mut refused: Vec<Value> = vec![];
        let mut refused_rows = 0u64;
        let mut u_of: Vec<i128> = vec![];
        let mut saw_margin = false;
        // The largest |value| of the committed pass, before any margin value is written (those
        // reach −R_w by design: v_{p,y_p} has f⁺ = 0).
        let maxabs_pass = f.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
        for dv in ej["derived"].as_array().unwrap() {
            if dv["kind"] == "margin" {
                // v_{p,k} = u_p − z_{p,k} − T·[k ≠ y_p] − R_w, on D_x (docs/PROTOCOL.md §3.7, §4.9).
                saw_margin = true;
                let mj = &j["margin"];
                if mj.is_null() {
                    die(format!("{}: exec.json has margin values and instance.json has no margin block", d.display()));
                }
                let f_c = j["grids"]["F_c"].as_u64().unwrap() as u32;
                let a_t: i128 = mj["T"].as_str().and_then(|x| x.parse().ok()).unwrap_or_else(|| die("instance.json: margin.T".into()));
                let t_x = if f_c >= f_x { a_t >> (f_c - f_x) } else { a_t << (f_x - f_c) };
                let half = 1i128 << (b_w - 1);
                let (start, n_dec, vocab, lstart) = (dv["exec_start"].as_u64().unwrap() as usize, dv["n_dec"].as_u64().unwrap() as usize, dv["vocab"].as_u64().unwrap() as usize, dv["logits_exec_start"].as_u64().unwrap() as usize);
                if reply.len() != n_dec || u_of.len() != n_dec {
                    die("exec.json: the margin values come after the selected logits of the same decisions".into());
                }
                for p in 0..n_dec {
                    let mut worst: Option<(i128, usize)> = None;
                    for k in 0..vocab {
                        let z = f[map[lstart + p * vocab + k] as usize];
                        let mut v = u_of[p] - z - if k as u64 != reply[p] { t_x } else { 0 } - half;
                        if v < -half {
                            // The committed margin z_y − z_k is below T: v is below its width.
                            refused_rows += 1;
                            let m = u_of[p] - z;
                            if worst.is_none_or(|(w, _)| m < w) {
                                worst = Some((m, k));
                            }
                            v = -half;
                        }
                        f[map[start + p * vocab + k] as usize] = v;
                        e += 1;
                    }
                    if let Some((m, k)) = worst {
                        refused.push(json!({"decision": p, "claimed": reply[p], "competitor": k, "committed_margin": m as f64 * 2f64.powi(-(f_x as i32)),
                            "committed_margin_units": m.to_string()}));
                    }
                }
                margin_report = json!({"T": t_x as f64 * 2f64.powi(-(f_x as i32)), "T_units_of_1_over_D_x": t_x.to_string(), "rows": n_dec * vocab,
                    "rows_below_the_width": refused_rows, "decisions_refused": refused.len(), "refused": refused.clone(),
                    "committed": if refused.is_empty() { "v = u − z − T·[k ≠ y] − R_w at every row" } else if commit_refused { "test knob --commit-refused: v = −R_w where it would be below the width" } else { "nothing: the honest prover refuses this reply" }});
                continue;
            }
            assert_eq!(dv["kind"], "selected-logit");
            let (start, count, lstart, vocab) = (dv["exec_start"].as_u64().unwrap() as usize, dv["count"].as_u64().unwrap() as usize, dv["logits_exec_start"].as_u64().unwrap() as usize, dv["vocab"].as_u64().unwrap() as usize);
            if let Some(r) = &claimed {
                if r.len() != count {
                    die(format!("--reply has {} ids, the instance has {count} decisions", r.len()));
                }
                if let Some(x) = r.iter().find(|x| **x >= vocab as u64) {
                    die(format!("--reply: token id {x} is not below the vocabulary size {vocab}"));
                }
            }
            for p in 0..count {
                let at = |v: usize| f[map[lstart + p * vocab + v] as usize];
                let mut best = 0usize;
                for v in 1..vocab {
                    if at(v) > at(best) {
                        best = v;
                    }
                }
                // The claimed token: the given one, or the committed argmax (lowest index on ties).
                let y = claimed.as_ref().map_or(best, |r| r[p] as usize);
                // The committed margin of the claimed token: min over k ≠ y of z_y − z_k.
                let (mut mmin, mut marg) = (i128::MAX, 0usize);
                for v in 0..vocab {
                    if v != y && at(y) - at(v) < mmin {
                        mmin = at(y) - at(v);
                        marg = v;
                    }
                }
                let zy = at(y);
                f[map[start + p] as usize] = zy;
                u_of.push(zy);
                reply.push(y as u64);
                committed_argmax.push(best as u64);
                margins.push(json!({"decision": p, "claimed": y, "committed_argmax": best, "nearest_competitor": marg,
                    "committed_margin": mmin as f64 * 2f64.powi(-(f_x as i32)), "committed_margin_units": mmin.to_string()}));
                e += 1;
            }
            // The argmax of the binary128 logits (before rounding), to report agreement.
            let lname = order.iter().zip(&kinds).filter(|(_, k)| **k == "primary").last().unwrap().0;
            let la: Vec<F128> = outv[lname].iter().cloned().collect();
            for p in 0..count {
                let row = &la[p * vocab..(p + 1) * vocab];
                let mut best = 0usize;
                for v in 1..vocab {
                    if row[v] > row[best] {
                        best = v;
                    }
                }
                b128_argmax.push(best as u64);
            }
        }
        if !saw_margin && !j["margin"].is_null() {
            die(format!("{}: instance.json has a margin block and exec.json has no margin values", d.display()));
        }
        if e != n_exec {
            die(format!("{} executor values placed, the map has {n_exec}", e));
        }
        let lim = 1i128 << (b_w - 1);
        let maxabs = f.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
        if let Some(x) = f.iter().position(|v| *v >= lim || *v < -lim) {
            die(format!("{}: W position {x} holds {} ≥ 2^(b_w − 1) in magnitude: the honest prover's width abort", d.display(), f[x]));
        }
        // The statement: the constant, the instance's own `in`, `out`, and the range
        // column's value R_w = 2^{b_w−1}/D_x over D_g, in the order of the instance's segments
        // (one, in, out, range).
        let mut public = vec![1i128 << f_g];
        for s in j["public"].as_array().unwrap() {
            if s["kind"] == "in" {
                public.extend(s["values"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().parse::<i128>().unwrap()));
            }
        }
        public.extend(&outs_pub);
        if j["public"].as_array().unwrap().iter().any(|s| s["kind"] == "range") {
            public.push(1i128 << (b_w - 1 + (f_g - f_x)));
        }
        let st = Statement { public, prompt_ids: prompt.clone(), reply_ids: reply.clone() };
        // The honest prover refuses a reply with a committed margin below T (docs/PROTOCOL.md §3.11, §4.9): nothing is
        // written for this instance, unless the test knob asks for the clamped witness.
        let write = refused.is_empty() || commit_refused;
        any_refused |= !refused.is_empty();
        let mut removed = vec![];
        if write {
            write_ints(&d.join("witness.bin"), b"SV2W", f_x, b_w, &f).unwrap_or_else(|e| die(e));
            std::fs::write(d.join("statement.bin"), st.to_bytes()).unwrap_or_else(|e| die(format!("statement.bin: {e}")));
        } else {
            // A refused instance directory keeps no witness or
            // statement of an earlier run, so that a driver that ignores the exit code cannot prove
            // an earlier reply. The files are unlinked (a hard link elsewhere keeps its bytes).
            for name in ["witness.bin", "statement.bin"] {
                let p = d.join(name);
                match std::fs::remove_file(&p) {
                    Ok(()) => removed.push(name),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => die(format!("{}: the reply is refused and the earlier {name} cannot be removed: {e}", d.display())),
                }
            }
        }
        report.push(json!({"dir": d.display().to_string(), "F_x": f_x, "b_w": b_w, "n_w_used": n_w_used,
            "max_abs_f_bits": 128 - maxabs.leading_zeros(), "max_abs_value_log2": if maxabs_pass == 0 { Value::Null } else { json!((maxabs_pass as f64).log2() - f_x as f64) },
            "public_values": st.public.len(), "reply": reply, "reply_given": claimed.is_some(),
            "committed_argmax": committed_argmax, "reply_is_the_committed_argmax": reply == committed_argmax,
            "decisions": margins, "margin": margin_report, "written": write, "removed_on_refusal": removed,
            "binary128_argmax": b128_argmax, "seconds_round_and_write": t.elapsed().as_secs_f64(),
            "onehot_first": if onehot.is_empty() { Value::Null } else { json!({"rule": "the first maximal kept entry of each softmax row (a tied maximum)",
                "rows": oh_rows, "rows_with_a_tie": oh_tied_rows, "indicators_cleared": oh_cleared, "rows_without_a_maximum": oh_none}) },
            "compare_double_rounding": if compare { json!({"what": "V2's trunc(v·2^75) then half-even to the grid, against one rounding",
                "values_that_differ": dr_diff, "of_which_not_at_a_tie": dr_diff_not_tie, "largest_difference_units": dr_maxdiff,
                "truncated_values_at_a_tie": dr_ties}) } else { Value::Null }}));
    }
    let refused_out = any_refused && !commit_refused;
    println!("{}", json!({"witness": if refused_out { "refused" } else { "ok" }, "exec": exec.display().to_string(), "rounding": "round_half_even(v·2^F_x) of each binary128 value, once",
        "reason": if refused_out { json!("a committed margin of the claimed reply is below T: the honest prover refuses the reply (docs/PROTOCOL.md §4.9)") } else { Value::Null },
        "n_exec": n_exec, "seconds": {"load model": load_s, "run binary128": run_s, "total": t0.elapsed().as_secs_f64()}, "instances": report}));
    if refused_out {
        std::process::exit(3);
    }
}
