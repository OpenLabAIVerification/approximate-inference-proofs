//! The executor in bounded memory,
//! `ni-v2-witness …` (the default; `--executor reference` or `BITZ_EXEC_LEAN=0` for the reference executor). The same arguments, the same files with the same
//! bytes (`witness.bin`, `statement.bin`), the same refusals and exit codes; the report on stdout has
//! the same keys plus `executor_lean` (the run's counts).
//!
//! What it does not hold, against the reference path:
//! - **Every tensor of the run:** [`model::OnnxRunner::run_lean`] drops each tensor after its last
//!   reader (liveness) and hands each listed output to the sink below when it is produced.
//! - **The result map:** no copy of the outputs. The sink rounds each listed output once to each
//!   instance's grid and writes it to its `W` positions in `f` at once (the indicator rule and the
//!   derived values run on `f` afterwards, as in the reference path). Only the last listed output, the logits, is
//!   kept to the end, for the report's binary128 argmax.
//! - **The witness map:** not read whole. It is checked in one streamed pass (every position below
//!   `n_w^used`, as in the reference path, before the model runs), and then read by slices: each output's slice when
//!   the output is placed, each rule's and each derived block's when it runs.
//! - **The witness file's second copy:** `witness.bin` is written through a buffer in the layout of
//!   `ni::v2::format::write_ints`, not built whole in memory first.
//!
//! `f` (16 B per `W` position, one per `--out` directory) is still held whole: the values arrive in
//! the executor's order and `W` is written in its own. With several `--out` directories, all their
//! `f` are held during the run (the default path holds one at a time, plus the result map).
//!
//! Placement needs an output's executor start, the sum of the lengths of the listed outputs before
//! it in `exec.json`'s order; a length is known once the output is produced. An output produced
//! before one listed earlier is held (a copy) until every earlier one has been placed. On GPT-2 the
//! held values stay under 1% of the listed ones (`executor_lean.deferred_peak_values`).

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use model::lean::ArrayD;
use model::{F128, FromPrimitive, OnnxRunner};
use ni::v2::instance::Statement;
use serde_json::{Value, json};

use super::{die, onehot_first_rules, read_json, round_to, v2_double};

/// `witness_map.bin` read by slices (docs/FORMAT.md: `SV2X`, version 1, `n_exec`, `n_w^used`, then
/// `n_exec` little-endian `i64`).
struct MapFile {
    file: std::fs::File,
    n_exec: usize,
}

impl MapFile {
    /// Open and check the header and the length as the default path does, then check every entry
    /// (below `n_w^used`) in one streamed pass.
    fn open(p: &Path, n_exec: usize, n_w_used: usize) -> MapFile {
        let file = std::fs::File::open(p).unwrap_or_else(|e| die(format!("witness_map.bin: {e}")));
        let flen = file.metadata().unwrap_or_else(|e| die(format!("witness_map.bin: {e}"))).len() as usize;
        let mut h = [0u8; 24];
        if flen < 24 || file.read_exact_at(&mut h, 0).is_err() || &h[0..4] != b"SV2X" || u32::from_le_bytes(h[4..8].try_into().unwrap()) != 1 {
            die("witness_map.bin: not a v2 witness map".into());
        }
        let (n1, n2) = (u64::from_le_bytes(h[8..16].try_into().unwrap()) as usize, u64::from_le_bytes(h[16..24].try_into().unwrap()) as usize);
        if (n1, n2) != (n_exec, n_w_used) || flen != 24 + 8 * n_exec {
            die("witness_map.bin does not match exec.json".into());
        }
        let m = MapFile { file, n_exec };
        const CHUNK: usize = 1 << 20;
        let mut at = 0usize;
        while at < n_exec {
            let len = CHUNK.min(n_exec - at);
            if m.slice(at, len).iter().any(|&x| x >= n_w_used as i64) {
                die("witness_map.bin: a position at or past n_w^used".into());
            }
            at += len;
        }
        m
    }

    /// Entries `start … start + len − 1`.
    fn slice(&self, start: usize, len: usize) -> Vec<i64> {
        if start.checked_add(len).is_none_or(|end| end > self.n_exec) {
            die(format!("witness_map.bin: entries {start} … {start} + {len} are past its {} entries", self.n_exec));
        }
        let mut b = vec![0u8; 8 * len];
        self.file.read_exact_at(&mut b, 24 + 8 * start as u64).unwrap_or_else(|e| die(format!("witness_map.bin: {e}")));
        b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
    }
}

/// `ni::v2::format::write_ints`'s file, written through a buffer: magic, `1, f, b` (`u32`), the count
/// (`u64`), the low halves (`u64`), the high halves (`i64`), little-endian.
fn write_ints_buffered(path: &Path, magic: &[u8; 4], f: u32, b: u32, v: &[i128]) -> Result<(), String> {
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut w = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(path).map_err(err)?);
    w.write_all(magic).map_err(err)?;
    for x in [1u32, f, b] {
        w.write_all(&x.to_le_bytes()).map_err(err)?;
    }
    w.write_all(&(v.len() as u64).to_le_bytes()).map_err(err)?;
    for x in v {
        w.write_all(&(*x as u64).to_le_bytes()).map_err(err)?;
    }
    for x in v {
        w.write_all(&((*x >> 64) as i64).to_le_bytes()).map_err(err)?;
    }
    w.into_inner().map_err(|e| err(e.into_error()))?;
    Ok(())
}

/// One `--out` directory's state during the run.
struct Inst {
    f_x: u32,
    f_g: u32,
    b_w: u32,
    sx: F128,
    sg: F128,
    f: Vec<i128>,
    /// The public outputs' rounded values, by output index (placed in `exec.json`'s order).
    pub_parts: Vec<Option<Vec<i128>>>,
    dr: (u64, u64, u64, i128),
}

/// The listed outputs, placed in `exec.json`'s order as they arrive.
struct Placer<'a> {
    map: &'a MapFile,
    kinds: &'a [&'a str],
    n_exec_executor: usize,
    compare: bool,
    s75: F128,
    lens: Vec<Option<usize>>,
    placed: usize,
    cursor: usize,
    deferred: HashMap<usize, ArrayD<F128>>,
    deferred_values: usize,
    deferred_peak_values: usize,
    deferred_outputs: usize,
    e: usize,
}

impl Placer<'_> {
    fn cmp(compare: bool, s75: &F128, dr: &mut (u64, u64, u64, i128), v: &F128, direct: i128, fbits: u32) {
        if compare && fbits < 75 {
            let (x, tie) = v2_double(v, s75, fbits);
            dr.1 += tie as u64;
            if x != direct {
                dr.0 += 1;
                dr.2 += !tie as u64;
                dr.3 = dr.3.max((x - direct).abs());
            }
        }
    }

    /// Place output `k` (its executor start is `self.cursor`).
    fn place(&mut self, k: usize, arr: &ArrayD<F128>, insts: &mut [Inst]) {
        if self.kinds[k] == "primary" {
            let len = arr.len();
            if self.cursor + len > self.n_exec_executor {
                die(format!("the executor lists more than the compiler's {} committed values", self.n_exec_executor));
            }
            let ms = self.map.slice(self.cursor, len);
            for it in insts.iter_mut() {
                for (v, &m) in arr.iter().zip(&ms) {
                    let x = round_to(v, &it.sx);
                    Self::cmp(self.compare, &self.s75, &mut it.dr, v, x, it.f_x);
                    if m >= 0 {
                        it.f[m as usize] = x;
                    }
                }
            }
            self.cursor += len;
            self.e += len;
        } else {
            for it in insts.iter_mut() {
                let mut part = Vec::with_capacity(arr.len());
                for v in arr.iter() {
                    let x = round_to(v, &it.sg);
                    Self::cmp(self.compare, &self.s75, &mut it.dr, v, x, it.f_g);
                    part.push(x);
                }
                it.pub_parts[k] = Some(part);
            }
        }
        self.placed += 1;
    }

    /// The sink: output `k` was produced.
    fn arrive(&mut self, k: usize, arr: &ArrayD<F128>, insts: &mut [Inst]) {
        if self.lens[k].is_some() {
            die(format!("the model produced output {k} twice"));
        }
        self.lens[k] = Some(arr.len());
        if k != self.placed {
            self.deferred.insert(k, arr.clone());
            self.deferred_values += arr.len();
            self.deferred_outputs += 1;
            self.deferred_peak_values = self.deferred_peak_values.max(self.deferred_values);
            return;
        }
        self.place(k, arr, insts);
        while let Some(a) = self.deferred.remove(&self.placed) {
            self.deferred_values -= a.len();
            let k = self.placed;
            self.place(k, &a, insts);
        }
    }
}

/// `BITZ_EXEC_LEAN=1`: the executor of the default path (`main`), in bounded memory.
pub fn main_lean(exec: PathBuf, outs: Vec<PathBuf>, compare: bool, claimed: Option<Vec<u64>>, commit_refused: bool, t0: Instant) -> ! {
    let ej = read_json(&exec.join("exec.json"));
    let n_exec = ej["n_exec"].as_u64().unwrap() as usize;
    let n_exec_executor = ej["n_exec_executor"].as_u64().unwrap() as usize;
    let n_w_used = ej["n_w_used"].as_u64().unwrap() as usize;
    // The witness map: checked whole in one streamed pass, then read by slices.
    let t_map = Instant::now();
    let map = MapFile::open(&exec.join("witness_map.bin"), n_exec, n_w_used);
    let map_check_s = t_map.elapsed().as_secs_f64();
    let mut stage_ends = vec![json!({"stage": "map check", "end_s": t0.elapsed().as_secs_f64()})];
    // The instances, and the executor's input (as the default path).
    let insts: Vec<Value> = outs.iter().map(|d| read_json(&d.join("instance.json"))).collect();
    let prompt: Vec<u64> = insts[0]["tokens"]["prompt"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    for j in &insts[1..] {
        let p: Vec<u64> = j["tokens"]["prompt"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
        if p != prompt {
            die("the instances have different prompts; run once per prompt".into());
        }
    }
    let input: Vec<f64> = if ej["tokens"].as_bool() == Some(true) {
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
    // Load the model.
    let t = Instant::now();
    let runner = OnnxRunner::<F128>::read(exec.join("primary_model.onnx").to_str().unwrap()).unwrap_or_else(|e| die(format!("primary_model.onnx: {e}")));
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
    stage_ends.push(json!({"stage": "load model", "end_s": t0.elapsed().as_secs_f64()}));
    let kinds: Vec<&str> = ej["outputs"].as_array().unwrap().iter().map(|o| o["kind"].as_str().unwrap()).collect();
    let index: HashMap<&str, usize> = order.iter().enumerate().map(|(k, n)| (n.as_str(), k)).collect();
    if index.len() != order.len() {
        die("exec.json lists an output twice".into());
    }
    // The logits (the last listed output), kept for the report's binary128 argmax.
    let lname = order.iter().zip(&kinds).filter(|(_, k)| **k == "primary").last().map(|(n, _)| n.clone());
    let keep: HashSet<String> = lname.iter().cloned().collect();
    let mut st: Vec<Inst> = insts
        .iter()
        .map(|j| {
            let f_x = j["grids"]["F_x"].as_u64().unwrap() as u32;
            let f_th = j["grids"]["F_theta"].as_u64().unwrap() as u32;
            let b_w = j["b_w"].as_u64().unwrap() as u32;
            let f_g = f_x.max(f_th);
            Inst {
                f_x,
                f_g,
                b_w,
                sx: F128::from_f64(2f64.powi(f_x as i32)).unwrap(),
                sg: F128::from_f64(2f64.powi(f_g as i32)).unwrap(),
                f: vec![0i128; n_w_used],
                pub_parts: vec![None; order.len()],
                dr: (0, 0, 0, 0),
            }
        })
        .collect();
    // Run the model in binary128; the sink places every listed output as it is produced.
    let t = Instant::now();
    let mut pl = Placer {
        map: &map,
        kinds: &kinds,
        n_exec_executor,
        compare,
        s75: F128::from_f64(2f64.powi(75)).unwrap(),
        lens: vec![None; order.len()],
        placed: 0,
        cursor: 0,
        deferred: HashMap::new(),
        deferred_values: 0,
        deferred_peak_values: 0,
        deferred_outputs: 0,
        e: 0,
    };
    let (kept, stats) = runner.run_lean(inp, &order, &keep, |name, arr| {
        let k = *index.get(name).unwrap_or_else(|| die(format!("the model produced {name}, which exec.json does not list")));
        pl.arrive(k, arr, &mut st);
    });
    let run_s = t.elapsed().as_secs_f64();
    stage_ends.push(json!({"stage": "run binary128 and place", "end_s": t0.elapsed().as_secs_f64()}));
    if let Some(k) = pl.lens.iter().position(Option::is_none) {
        die(format!("the model did not produce its output {}", order[k]));
    }
    assert!(pl.deferred.is_empty() && pl.placed == order.len());
    let lens: Vec<usize> = pl.lens.iter().map(|x| x.unwrap()).collect();
    let n_listed: usize = lens.iter().zip(&kinds).filter(|(_, k)| **k == "primary").map(|(n, _)| *n).sum();
    if n_listed != n_exec_executor {
        die(format!("the executor lists {n_listed} committed values, the compiler {n_exec_executor}"));
    }
    let onehot = onehot_first_rules(&ej, &order, &kinds, &lens);
    let e_listed = pl.e;
    let lean_report = json!({"switch": "BITZ_EXEC_LEAN=1", "ops": stats.ops, "outputs_sunk": stats.sunk, "tensors_freed": stats.freed,
        "start_live_values": stats.start_live_values, "peak_live_values": stats.peak_live_values, "peak_at": stats.peak_at,
        "listed_values": n_listed, "deferred_outputs": pl.deferred_outputs, "deferred_peak_values": pl.deferred_peak_values,
        "w_positions_per_instance": n_w_used, "map_check_seconds": map_check_s, "stage_ends": stage_ends});
    drop(pl);
    let mut report = vec![];
    let mut any_refused = false;
    for ((d, j), it) in outs.iter().zip(&insts).zip(st.iter_mut()) {
        let t = Instant::now();
        let (f_x, b_w, f_g) = (it.f_x, it.b_w, it.f_g);
        let f = &mut it.f;
        let mut e = e_listed;
        let outs_pub: Vec<i128> = it.pub_parts.iter_mut().filter_map(Option::take).flatten().collect();
        let (dr_diff, dr_ties, dr_diff_not_tie, dr_maxdiff) = it.dr;
        // The softmax indicators, as the reference path, the map read by rule.
        let one = 1i128 << f_x;
        let (mut oh_rows, mut oh_cleared, mut oh_tied_rows, mut oh_none) = (0u64, 0u64, 0u64, 0u64);
        for &(start, rows, len) in &onehot {
            let ms = map.slice(start, rows * len);
            for r in 0..rows {
                let mut seen = false;
                let mut tied = false;
                for k in 0..len {
                    let ex = ms[r * len + k];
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
        // Derived: the selected logits, then the margin values, as the reference path.
        let mut reply = vec![];
        let mut b128_argmax = vec![];
        let mut committed_argmax: Vec<u64> = vec![];
        let mut margins: Vec<Value> = vec![];
        let mut margin_report = Value::Null;
        let mut refused: Vec<Value> = vec![];
        let mut refused_rows = 0u64;
        let mut u_of: Vec<i128> = vec![];
        let mut saw_margin = false;
        let maxabs_pass = f.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
        for dv in ej["derived"].as_array().unwrap() {
            if dv["kind"] == "margin" {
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
                let lm = map.slice(lstart, n_dec * vocab);
                let vm = map.slice(start, n_dec * vocab);
                for p in 0..n_dec {
                    let mut worst: Option<(i128, usize)> = None;
                    for k in 0..vocab {
                        let z = f[lm[p * vocab + k] as usize];
                        let mut v = u_of[p] - z - if k as u64 != reply[p] { t_x } else { 0 } - half;
                        if v < -half {
                            refused_rows += 1;
                            let m = u_of[p] - z;
                            if worst.is_none_or(|(w, _)| m < w) {
                                worst = Some((m, k));
                            }
                            v = -half;
                        }
                        f[vm[p * vocab + k] as usize] = v;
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
            let lm = map.slice(lstart, count * vocab);
            let sm = map.slice(start, count);
            for p in 0..count {
                let at = |v: usize| f[lm[p * vocab + v] as usize];
                let mut best = 0usize;
                for v in 1..vocab {
                    if at(v) > at(best) {
                        best = v;
                    }
                }
                let y = claimed.as_ref().map_or(best, |r| r[p] as usize);
                let (mut mmin, mut marg) = (i128::MAX, 0usize);
                for v in 0..vocab {
                    if v != y && at(y) - at(v) < mmin {
                        mmin = at(y) - at(v);
                        marg = v;
                    }
                }
                let zy = at(y);
                f[sm[p] as usize] = zy;
                u_of.push(zy);
                reply.push(y as u64);
                committed_argmax.push(best as u64);
                margins.push(json!({"decision": p, "claimed": y, "committed_argmax": best, "nearest_competitor": marg,
                    "committed_margin": mmin as f64 * 2f64.powi(-(f_x as i32)), "committed_margin_units": mmin.to_string()}));
                e += 1;
            }
            // The argmax of the binary128 logits (before rounding), to report agreement.
            let la = &kept[lname.as_ref().unwrap()];
            let la: Vec<&F128> = la.iter().collect();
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
        let stmt = Statement { public, prompt_ids: prompt.clone(), reply_ids: reply.clone() };
        let write = refused.is_empty() || commit_refused;
        any_refused |= !refused.is_empty();
        let mut removed = vec![];
        if write {
            write_ints_buffered(&d.join("witness.bin"), b"SV2W", f_x, b_w, f).unwrap_or_else(|e| die(e));
            std::fs::write(d.join("statement.bin"), stmt.to_bytes()).unwrap_or_else(|e| die(format!("statement.bin: {e}")));
        } else {
            for name in ["witness.bin", "statement.bin"] {
                let p = d.join(name);
                match std::fs::remove_file(&p) {
                    Ok(()) => removed.push(name),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => die(format!("{}: the reply is refused and the earlier {name} cannot be removed: {e}", d.display())),
                }
            }
        }
        // This instance's f is no longer needed.
        *f = Vec::new();
        report.push(json!({"dir": d.display().to_string(), "F_x": f_x, "b_w": b_w, "n_w_used": n_w_used,
            "max_abs_f_bits": 128 - maxabs.leading_zeros(), "max_abs_value_log2": if maxabs_pass == 0 { Value::Null } else { json!((maxabs_pass as f64).log2() - f_x as f64) },
            "public_values": stmt.public.len(), "reply": reply, "reply_given": claimed.is_some(),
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
        "n_exec": n_exec, "seconds": {"load model": load_s, "run binary128": run_s, "total": t0.elapsed().as_secs_f64()}, "instances": report,
        "executor_lean": lean_report}));
    std::process::exit(if refused_out { 3 } else { 0 });
}
