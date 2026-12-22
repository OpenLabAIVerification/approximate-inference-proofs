//! `theta-commit`: protocol v2's weight commitment (docs/PROTOCOL.md §5.2), once per
//! `(F_θ, b_θ, θ_split)`.
//!
//! 1. Reads GPT-2's parameters from the pinned `model.safetensors` (float32), all 124,439,808 of
//!    them (`wte` once; the causal-mask buffers `h.<l>.attn.bias` are not parameters).
//! 2. Lays them out by the weight layout rule (docs/PROTOCOL.md §5.2, with 768 as the inner dimension of every
//!    matrix), written out in full in `cm.json` (`layout_rule`, `layout`).
//! 3. Rounds each to `t = round_half_even(2^{F_θ}·w)` (exact: `w` is float32, the product is exact
//!    in float64), sets `t⁺ = t + 2^{b_θ−1}` and `t⁺ = 2^{b_θ−1}` (`t = 0`) at the unused positions
//!    below `c·ℓ₁` (docs/PROTOCOL.md §5.1.1). The honest committer aborts if a `t` does not fit `b_θ`.
//! 4. Packs `t⁺` (rows on the low bits), encodes and commits with the weight opening's parameters,
//!    writes `t⁺`, the packed vector, `F_θ` and its tree to `--out`, and `cm.json`, and prints `cm`.
//!
//! `--dummy` commits the dummy weight oracle (docs/PROTOCOL.md §3.9) instead (4096 zeros, `b_θ = 8`, `F_θ = F_x`).
//!
//! Usage: `theta-commit --safetensors <path> --f-theta 32 --b-theta 38 --split 6/10 --out <dir>
//!   [--source-repo R --source-revision V] [--code-id S]`, or
//!   `theta-commit --dummy --f-theta <F_x> --split 6/10 --out <dir> [--code-id S]`.
//! One JSON line on stdout (`cm`, sizes, times). `BITZ_TIMING=1` adds the commitment's spans.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::PathBuf;
use std::time::Instant;

use bitz::typed::{self, Oracle, Params, Split, store};
use bitz::timing;
use memmap2::Mmap;
use rayon::prelude::*;
use serde_json::{Value, json};

const DIM: usize = 768;
const LAYERS: usize = 12;
const N_PARAMS: u64 = 124_439_808;
const K_THETA: usize = 27;

/// The layout rule, as recorded next to `cm` (docs/PROTOCOL.md §5.2).
const LAYOUT_RULE: &str = "All 124,439,808 parameters of GPT-2 (wte once; wpe with all 1024 rows; per layer the four \
matrices, their biases and both LayerNorms' gains and biases; ln_f), every position below n_used = 124,439,808 used, no gap. \
MATRICES: wte [50257,768], and per layer l = 0..11 in this order h.l.attn.c_attn.weight [768,2304], h.l.attn.c_proj.weight \
[768,768], h.l.mlp.c_fc.weight [768,3072], h.l.mlp.c_proj.weight [3072,768] (shapes as stored in model.safetensors). Each \
matrix is read as M[d][o] with d its 768-dimension index and o its other index (N = the other dimension's size): d is axis 1 \
for wte and mlp.c_proj, axis 0 for c_attn, attn.c_proj and c_fc (for the square attn.c_proj, d is the stored first index). \
With N_tot = 160,849 the sum of N over the 49 matrices in this order and base_m the sum of N over the matrices before m: \
piece A (d < 512) at position (base_m + o)*512 + d, i.e. the placement piece (i0,i1,j0,j1,inner,a,base) = \
(0,512,0,N,row,9,base_m) with i = d, j = o; piece B (512 <= d < 768) at 512*N_tot + (base_m + o)*256 + (d - 512), i.e. the \
piece (512,768,0,N,row,8,2*N_tot + base_m). All a = 9 pieces first, then all a = 8 pieces, each in model order. VECTORS from \
position 768*N_tot = 123,532,032, contiguous, row-major, in this order: wpe.weight [1024,768] (position = start + p*768 + d); \
per layer l = 0..11: h.l.ln_1.weight, h.l.ln_1.bias, h.l.attn.c_attn.bias, h.l.attn.c_proj.bias, h.l.ln_2.weight, \
h.l.ln_2.bias, h.l.mlp.c_fc.bias, h.l.mlp.c_proj.bias; then ln_f.weight, ln_f.bias. \
UNUSED POSITIONS: every position in [n_θ^used, c_θ·ℓ_{1,θ}) holds t = 0, that is t⁺ = 2^{b_θ−1} (in this record's names: the \
positions [n_used, c*2^r1) hold t+ = 2^(b_theta-1); they are the positions of the last used slot past the parameters).";

struct Args {
    safetensors: Option<PathBuf>,
    dummy: bool,
    f_theta: u32,
    b_theta: Option<u32>,
    split: Split,
    out: PathBuf,
    repo: String,
    revision: String,
    code_id: String,
}

fn args() -> Args {
    let mut a = Args {
        safetensors: None,
        dummy: false,
        f_theta: 0,
        b_theta: None,
        split: typed::SPLIT_06,
        out: PathBuf::new(),
        repo: "openai-community/gpt2".into(),
        revision: "607a30d783dfa663caf39e06633721c8d4cfcd7e".into(),
        code_id: String::new(),
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let next = |i: &mut usize| -> String {
        *i += 1;
        v.get(*i).cloned().unwrap_or_else(|| panic!("missing value after {}", v[*i - 1]))
    };
    while i < v.len() {
        match v[i].as_str() {
            "--safetensors" => a.safetensors = Some(next(&mut i).into()),
            "--dummy" => a.dummy = true,
            "--f-theta" => a.f_theta = next(&mut i).parse().expect("--f-theta"),
            "--b-theta" => a.b_theta = Some(next(&mut i).parse().expect("--b-theta")),
            "--split" => a.split = Split::parse(&next(&mut i)).expect("--split"),
            "--out" => a.out = next(&mut i).into(),
            "--source-repo" => a.repo = next(&mut i),
            "--source-revision" => a.revision = next(&mut i),
            "--code-id" => a.code_id = next(&mut i),
            x => panic!("unknown argument {x}"),
        }
        i += 1;
    }
    assert!(!a.out.as_os_str().is_empty(), "--out is required");
    assert!(a.dummy || a.safetensors.is_some(), "--safetensors or --dummy");
    a
}

/// `model.safetensors`: a `u64` header length, a JSON header (`dtype`, `shape`, `data_offsets` per
/// tensor), then the data.
struct SafeTensors {
    map: Mmap,
    data: usize,
    tensors: BTreeMap<String, (Vec<usize>, usize, usize)>,
}

impl SafeTensors {
    fn open(path: &PathBuf) -> SafeTensors {
        let f = File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        // SAFETY: read-only map of a file nobody writes while this runs.
        let map = unsafe { Mmap::map(&f) }.expect("mmap");
        let n = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&map[8..8 + n]).expect("safetensors header");
        let mut tensors = BTreeMap::new();
        for (name, t) in header.as_object().unwrap() {
            if name == "__metadata__" {
                continue;
            }
            assert_eq!(t["dtype"], "F32", "{name}: only float32 is expected");
            let shape: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let off: Vec<usize> = t["data_offsets"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(off[1] - off[0], 4 * shape.iter().product::<usize>(), "{name}: size");
            tensors.insert(name.clone(), (shape, off[0], off[1]));
        }
        SafeTensors { map, data: 8 + n, tensors }
    }

    fn get(&self, name: &str) -> (&[usize], &[u8]) {
        let (shape, a, b) = self.tensors.get(name).unwrap_or_else(|| panic!("tensor {name} missing"));
        (shape, &self.map[self.data + a..self.data + b])
    }
}

fn f32_at(bytes: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
}

/// The matrices in model order, with the axis that is the 768 dimension.
fn matrices() -> Vec<(String, usize)> {
    let mut m = vec![("wte.weight".to_string(), 1)];
    for l in 0..LAYERS {
        m.push((format!("h.{l}.attn.c_attn.weight"), 0));
        m.push((format!("h.{l}.attn.c_proj.weight"), 0));
        m.push((format!("h.{l}.mlp.c_fc.weight"), 0));
        m.push((format!("h.{l}.mlp.c_proj.weight"), 1));
    }
    m
}

/// The vectors (and `wpe`) in model order.
fn vectors() -> Vec<String> {
    let mut v = vec!["wpe.weight".to_string()];
    for l in 0..LAYERS {
        for s in ["ln_1.weight", "ln_1.bias", "attn.c_attn.bias", "attn.c_proj.bias", "ln_2.weight", "ln_2.bias", "mlp.c_fc.bias", "mlp.c_proj.bias"] {
            v.push(format!("h.{l}.{s}"));
        }
    }
    v.push("ln_f.weight".into());
    v.push("ln_f.bias".into());
    v
}

/// `round_half_even(2^F·w)`, exact: `w` is float32, so `2^F·w` is exact in float64.
fn round_to(w: f32, f: u32) -> i64 {
    let x = w as f64 * (2f64).powi(f as i32);
    assert!(x.abs() < 9.0e18, "a parameter does not fit i64 at F_θ = {f}");
    x.round_ties_even() as i64
}

/// The parameters as `w[pos]` (float32) by the layout rule, and the layout table for `cm.json`.
fn layout(st: &SafeTensors) -> (Vec<f32>, Value) {
    let mats = matrices();
    let vecs = vectors();
    let used: usize = mats.len() + vecs.len();
    let params_in_file: Vec<&String> = st.tensors.keys().filter(|k| !(k.starts_with("h.") && k.ends_with(".attn.bias"))).collect();
    assert_eq!(params_in_file.len(), used, "every parameter tensor is placed exactly once");
    let n_of = |name: &str, axis: usize| {
        let (shape, _) = st.get(name);
        assert_eq!(shape.len(), 2);
        assert_eq!(shape[axis], DIM, "{name}: axis {axis} is not 768");
        shape[1 - axis]
    };
    let n_tot: usize = mats.iter().map(|(n, a)| n_of(n, *a)).sum();
    let mut w = vec![0f32; N_PARAMS as usize];
    let mut table = Vec::new();
    let mut base = 0usize;
    let (a_region, rest) = w.split_at_mut(512 * n_tot);
    let (b_region, v_region) = rest.split_at_mut(256 * n_tot);
    for (name, axis) in &mats {
        let (shape, bytes) = st.get(name);
        let n = shape[1 - axis];
        let at = |d: usize, o: usize| if *axis == 0 { f32_at(bytes, d * n + o) } else { f32_at(bytes, o * DIM + d) };
        a_region[base * 512..(base + n) * 512].par_chunks_mut(512).enumerate().for_each(|(o, col)| {
            for (d, x) in col.iter_mut().enumerate() {
                *x = at(d, o);
            }
        });
        b_region[base * 256..(base + n) * 256].par_chunks_mut(256).enumerate().for_each(|(o, col)| {
            for (d, x) in col.iter_mut().enumerate() {
                *x = at(512 + d, o);
            }
        });
        table.push(json!({"name": name, "stored_shape": shape, "axis_768": axis, "N": n, "base": base,
            "pieces": [[0, 512, 0, n, "row", 9, base], [512, 768, 0, n, "row", 8, 2 * n_tot + base]]}));
        base += n;
    }
    let mut off = 0usize;
    let start = 768 * n_tot;
    let mut vt = Vec::new();
    for name in &vecs {
        let (shape, bytes) = st.get(name);
        let len = shape.iter().product::<usize>();
        for (i, x) in v_region[off..off + len].iter_mut().enumerate() {
            *x = f32_at(bytes, i);
        }
        vt.push(json!({"name": name, "stored_shape": shape, "offset": start + off, "len": len}));
        off += len;
    }
    assert_eq!(start + off, N_PARAMS as usize, "the vectors fill θ up to n_used");
    (w, json!({"n_matrix_columns_N_tot": n_tot, "vectors_start": start, "matrices": table, "vectors": vt}))
}

fn sha256_file(path: &PathBuf) -> String {
    let bytes = std::fs::read(path).expect("read");
    let mut h = transcript::FrameHasher::new();
    h.piece(&bytes);
    store::hex(&h.finish())
}

/// As `ni-prove`: glibc backs large allocations with 2 MB pages (`glibc.malloc.hugetlb=1`,
/// read at process start, hence one re-exec). `BITZ_HUGE=0` turns it off; an explicit
/// `GLIBC_TUNABLES` is left alone. Nothing written depends on it.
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
        eprintln!("theta-commit: re-exec with huge pages failed ({err}); continuing without");
    }
}

fn main() {
    reexec_with_huge_pages();
    let a = args();
    let t_all = Instant::now();
    let mut times = serde_json::Map::new();
    let mut lap = |name: &str, t: &mut Instant| {
        times.insert(name.to_string(), json!((t.elapsed().as_secs_f64() * 1e4).round() / 1e4));
        *t = Instant::now();
    };
    let mut t = Instant::now();

    let (p, t_values, mut record) = if a.dummy {
        let p = Params::dummy_theta(a.f_theta, a.split).expect("dummy parameters");
        let rec = json!({"what": "v2 dummy weight oracle (erratum A4, answer V2-Q5): 4096 values, all 0, b_θ = 8, D_θ = D_x",
                         "source": "none (dummy)"});
        (p, vec![0i64; typed::DUMMY_N as usize], rec)
    } else {
        let path = a.safetensors.clone().unwrap();
        let b = a.b_theta.expect("--b-theta");
        let p = Params::new(Oracle::Theta, b, N_PARAMS, K_THETA, a.f_theta, a.split).expect("parameters");
        let st = SafeTensors::open(&path);
        let (w, table) = layout(&st);
        lap("read_and_layout", &mut t);
        let tv: Vec<i64> = w.par_iter().map(|x| round_to(*x, a.f_theta)).collect();
        let max_w = w.par_iter().map(|x| x.abs()).reduce(|| 0f32, f32::max);
        let max_t = tv.par_iter().map(|x| x.unsigned_abs()).max().unwrap();
        let zeros_w = w.par_iter().filter(|x| **x == 0.0).count();
        let zeros_t = tv.par_iter().filter(|x| **x == 0).count();
        drop(w);
        lap("round", &mut t);
        let sha = sha256_file(&path);
        lap("source_sha256", &mut t);
        let rec = json!({
            "what": "v2 weight commitment (theory_to_impl_spec_v2.md v2-§2.3; answers V2-Q1 = A2, V2-Q2)",
            "b_theta": b, "F_theta": a.f_theta, "D_theta": format!("2^{}", a.f_theta), "theta_split": a.split.text(),
            "rounding": "t = round_half_even(2^F_theta * w) for each float32 parameter w (exact in float64); \
                         t+ = t + 2^(b_theta-1); t = 0, so t+ = 2^(b_theta-1), at the unused positions [n_used, c*l1) (A2)",
            "layout_rule": LAYOUT_RULE,
            "layout": table,
            "source": {"repo": a.repo, "revision": a.revision, "file": "model.safetensors",
                       "path": path.display().to_string(), "sha256": sha, "bytes": std::fs::metadata(&path).unwrap().len()},
            "stats": {"max_abs_w": max_w, "max_abs_t": max_t, "log2_max_abs_t": (max_t as f64).log2(),
                      "zero_parameters": zeros_w, "zero_after_rounding": zeros_t},
        });
        (p, tv, rec)
    };

    let tp = typed::offset_u64(&p, &t_values).unwrap_or_else(|e| panic!("honest committer abort: {e}"));
    drop(t_values);
    lap("offset", &mut t);
    let packed = typed::pack_plus(&p, &tp).expect("pack");
    lap("pack", &mut t);
    let tw = p.lig.twiddles();
    lap("twiddles", &mut t);
    timing::reset();
    let (cm, committed) = typed::commit(&p, &tw, packed);
    lap("encode_and_merkle", &mut t);
    let rec = record.as_object_mut().unwrap();
    rec.insert("code".into(), json!({"base_commit": "b12c390943ad63e92dbebae87249dc1062ab2f16", "patch": a.code_id}));
    rec.insert("commit_timing_s".into(), timing::json());
    let sizes = store::write(&a.out, &p, &cm, &tp, &committed, record.clone()).expect("write the store");
    lap("write", &mut t);
    let total = t_all.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({"cm": store::hex(&cm), "out": a.out.display().to_string(), "params": store::params_json(&p),
               "files": sizes, "bytes_on_disk": sizes.as_object().unwrap().values().map(|v| v.as_u64().unwrap()).sum::<u64>(),
               "seconds": times, "seconds_total": total, "commit_timing_s": timing::json(),
               "threads": rayon::current_num_threads(), "glibc_tunables": std::env::var("GLIBC_TUNABLES").ok()})
    );
}
