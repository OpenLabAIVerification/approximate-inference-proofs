//! A bench of the typed opening's verifier alone,
//! in its own process, so that its peak memory is the verifier's. One JSON line per run on stdout;
//! run each under `/usr/bin/time -v` for the peak.
//!
//! - `b34-bench make <n_used> <b> <split> <seed> <dir>`: random values of width `b` (the generator of
//!   `v1-bench typed-e2e`, `k = ⌈log n_used⌉`, `F = 47`, the `w` oracle), packed (rows on the low
//!   bits); the claim `μ` at a random `ρ`; the values freed; the commitment (with `BITZ_W_STORE=disk`
//!   in a scratch directory, `typed::scratch`, opened with `typed::prove_lean`; else in memory,
//!   `typed::prove`); writes `<dir>/proof.bin` (v1's codec) and `<dir>/claim.json` (the shape, the
//!   root, `q`, `μ`, `ρ`).
//! - `b34-bench verify <dir> [runs]`: reads them and runs `typed::verify` `runs` times (default 1) in
//!   the mode `BITZ_VERIFY_LEAN` gives (unset: the lean verifier, the default; `0`:
//!   the reference verifier); the verdict and the seconds of each run, the process's peak
//!   (`VmHWM`) after the runs.
//!
//! The transcript is `v1-bench`'s (`DOMAIN_V2`, `"v1-bench"`, the root absorbed as
//! `ior/commitment`). Like `v1-bench`, the binary re-runs itself with
//! `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` unless `BITZ_HUGE=0`.

use std::path::Path;
use std::time::Instant;

use bitz::fq::Fq;
use bitz::typed::{self, Oracle, Params, Split, store};
use bitz::{iopp_verify, pcs};
use serde_json::{Value, json};
use transcript::{DOMAIN_V2, Transcript};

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
        eprintln!("b34-bench: re-exec with huge pages failed ({err}); continuing without");
    }
}

/// SplitMix64 (`v1-bench`'s).
fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed;
    move || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn q_of(seed: u64) -> u128 {
    Transcript::new(b"v1-bench q", &[seed as u8; 32]).challenge_prime_p("q")
}

fn rand_fq(n: usize, q: u128, seed: u64) -> Vec<u128> {
    let mut r = rng(seed);
    (0..n).map(|_| (((r() as u128) << 64) | r() as u128) % q).collect()
}

fn secs(t: Instant) -> f64 {
    (t.elapsed().as_secs_f64() * 1e4).round() / 1e4
}

fn start(root: &[u8; 32]) -> Transcript {
    let mut tr = Transcript::new_with_domain(DOMAIN_V2, b"v1-bench", &[0u8; 32]);
    tr.absorb("ior/commitment", root);
    tr
}

/// The process's peak resident set so far (`VmHWM`), in GiB.
fn vm_hwm_gib() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: f64 = s.lines().find(|l| l.starts_with("VmHWM:"))?.split_whitespace().nth(1)?.parse().ok()?;
    Some((kb / 1048576.0 * 1000.0).round() / 1000.0)
}

fn params(n_used: u64, b: u32, split: Split) -> Params {
    Params::new(Oracle::W, b, n_used, typed::ceil_log2(n_used as u128), 47, split).expect("parameters")
}

fn shape_json(p: &Params) -> Value {
    json!({"L": p.l, "n_prime": p.n_prime, "ligerito_levels": p.lig.levels, "U_GiB": (1u64 << p.n_prime) as f64 * 16.0 / (1u64 << 30) as f64})
}

fn make(n_used: u64, b: u32, split: Split, seed: u64, dir: &Path) -> Value {
    let p = params(n_used, b, split);
    let mut out = serde_json::Map::new();
    out.insert("what".into(), json!("b34-bench make: random values, commit, open"));
    let mut r = rng(seed);
    let f: Vec<i128> = (0..n_used).map(|_| ((((r() as u128) << 64) | r() as u128) as i128) >> (128 - b)).collect();
    let packed = typed::pack_signed(&p, &f).expect("pack");
    let q = q_of(seed);
    let rho = rand_fq(p.k, q, seed + 1);
    let half = 1i128 << (b - 1);
    let mu = typed::claim(&p, &Fq::new(q), &rho, |x| (f.get(x).copied().unwrap_or(0) + half) as u128);
    drop(f);
    let tw = p.lig.twiddles();
    let disk = typed::scratch::Config::from_env().expect("BITZ_W_STORE");
    out.insert("w_store".into(), json!(if disk.is_some() { "disk" } else { "memory" }));
    let t = Instant::now();
    let (root, proof) = match &disk {
        None => {
            let (root, c) = typed::commit(&p, &tw, packed);
            out.insert("commit_s".into(), json!(secs(t)));
            let t = Instant::now();
            let proof = typed::prove(&p, &tw, &c.t_prime, &c.state, q, &rho, &mut start(&root));
            out.insert("prove_s".into(), json!(secs(t)));
            (root, proof)
        }
        Some(cfg) => {
            let (root, sc) = typed::scratch::commit(&p, &tw, packed, cfg).unwrap_or_else(|e| panic!("{e}"));
            out.insert("commit_s".into(), json!(secs(t)));
            let t = Instant::now();
            let t_prime = sc.packed().unwrap_or_else(|e| panic!("{e}"));
            let proof = typed::prove_lean(&p, &tw, &t_prime, &sc, q, &rho, &mut start(&root));
            out.insert("prove_s".into(), json!(secs(t)));
            (root, proof)
        }
    };
    std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let bytes = proof.to_bytes();
    std::fs::write(dir.join("proof.bin"), &bytes).unwrap_or_else(|e| panic!("proof.bin: {e}"));
    let claim = json!({"n_used": n_used, "b": b, "split": split.text(), "seed": seed, "root": store::hex(&root),
                       "q": q.to_string(), "mu": mu.to_string(), "rho": rho.iter().map(|x| x.to_string()).collect::<Vec<_>>()});
    std::fs::write(dir.join("claim.json"), serde_json::to_string_pretty(&claim).unwrap()).unwrap_or_else(|e| panic!("claim.json: {e}"));
    out.insert("proof_len".into(), json!(bytes.len()));
    out.insert("proof_sha256_framed".into(), json!(store::hex(&transcript::hash_frames(&[&bytes]))));
    out.insert("root".into(), json!(store::hex(&root)));
    out.insert("shape".into(), shape_json(&p));
    out.insert("gkr_max_log".into(), json!(bitz::gkr::last_max_log()));
    out.insert("peak_GiB".into(), json!(vm_hwm_gib()));
    Value::Object(out)
}

fn verify(dir: &Path, runs: usize) -> Value {
    let c: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("claim.json")).expect("claim.json")).expect("claim.json");
    let num = |k: &str| c[k].as_u64().unwrap_or_else(|| panic!("claim.json: {k}"));
    let big = |v: &Value| v.as_str().expect("a decimal string").parse::<u128>().expect("u128");
    let split = Split::parse(c["split"].as_str().expect("split")).expect("split");
    let p = params(num("n_used"), num("b") as u32, split);
    let root_hex = c["root"].as_str().expect("root");
    let mut root = [0u8; 32];
    for (i, b) in root.iter_mut().enumerate() {
        *b = u8::from_str_radix(&root_hex[2 * i..2 * i + 2], 16).expect("root");
    }
    let (q, mu) = (big(&c["q"]), big(&c["mu"]));
    let rho: Vec<u128> = c["rho"].as_array().expect("rho").iter().map(big).collect();
    let bytes = std::fs::read(dir.join("proof.bin")).expect("proof.bin");
    let proof = pcs::Proof::from_bytes(&bytes).expect("proof.bin decodes");
    let tw = p.lig.twiddles();
    let mode = iopp_verify::Mode::current();
    let mut times = Vec::new();
    let mut verdicts = Vec::new();
    let base = vm_hwm_gib();
    for _ in 0..runs.max(1) {
        let t = Instant::now();
        let res = typed::verify(&p, &tw, &root, q, mu, &rho, &proof, &mut start(&root));
        times.push(secs(t));
        verdicts.push(match res {
            Ok(()) => "accept".to_string(),
            Err(e) => format!("reject: {e}"),
        });
    }
    json!({"what": "b34-bench verify: the typed opening's verifier alone", "dir": dir.display().to_string(),
           "BITZ_VERIFY_LEAN": std::env::var("BITZ_VERIFY_LEAN").ok(), "mode": format!("{mode:?}"),
           "accepted": verdicts.iter().all(|v| v == "accept"), "verdicts": verdicts, "verify_s": times,
           "proof_len": bytes.len(), "shape": shape_json(&p), "peak_before_verify_GiB": base, "peak_GiB": vm_hwm_gib(),
           "threads": rayon::current_num_threads(), "glibc_tunables": std::env::var("GLIBC_TUNABLES").ok()})
}

fn main() {
    reexec_with_huge_pages();
    let a: Vec<String> = std::env::args().collect();
    let usage = "usage: b34-bench make <n_used> <b> <split> <seed> <dir> | verify <dir> [runs]";
    let out = match a.get(1).map(String::as_str) {
        Some("make") if a.len() == 7 => make(
            a[2].parse().expect("n_used"),
            a[3].parse().expect("b"),
            Split::parse(&a[4]).expect("split"),
            a[5].parse().expect("seed"),
            Path::new(&a[6]),
        ),
        Some("verify") if a.len() == 3 || a.len() == 4 => verify(Path::new(&a[2]), a.get(3).map_or(1, |r| r.parse().expect("runs"))),
        _ => {
            eprintln!("{usage}");
            std::process::exit(2);
        }
    };
    println!("{out}");
}
