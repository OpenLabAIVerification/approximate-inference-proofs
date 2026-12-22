//! Measurements of protocol v2's fixed per-run cost (the typed openings and the claim
//! reduction). One JSON line per run on stdout; run each under `/usr/bin/time -v` for peak memory.
//!
//! - `v1-bench typed-e2e <n_used> <b> <split> [seed] [--commit-only]`: random values of width `b`,
//!   `k = ⌈log n_used⌉`: pack (rows on the low bits), commit, the claim `y`, the typed opening,
//!   its verification.
//! - `v1-bench theta-open <dir> [seed]`: the stored weight oracle (`theta-commit`): map it, copy
//!   the packed vector into memory, `y′_θ` (one pass over `t⁺`), the opening at a random `ρ`, and
//!   its verification. The per-run cost of `θ`.
//! - `v1-bench witness-open <values.i128> <count> <b> <F> <split> [seed]`: the first `count`
//!   committed values of a dump (`i128` little-endian, on the grid `2^{−F}`): typed pack, commit,
//!   `y_w`, opening, verification.
//! - `v1-bench witness-open-v1 <values.i128> <count> [seed]`: the same values under v1: `b = b̄ =
//!   128`, `f⁺ = f + 2^127` padded to `2^{k_w}`, v1's commit and opening (`pcs`).
//! - `v1-bench reduction <log> [dir] [seed]`: the claim reduction on `θ` as a stand-alone bench: a
//!   dense degree-2 sum-check over `2^log` in `F_q` (labels `red/theta/sc/<j>`), with `z^θ` from the
//!   stored `t⁺` (or random), and `V_θ` = `λ₀·eq(β, ·)` plus one rank-one factor claim, as docs/PROTOCOL.md §4.5, §4.6
//!   builds it. Also `y_θ` from `t⁺` (the factored pass of `typed::claim`) when `dir` is given.
//!
//! `BITZ_TIMING=1` adds the opening's spans (`prove_timing_s`). Like `ni-prove`, the binary re-runs
//! itself with `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` unless `BITZ_HUGE=0`.

use std::path::Path;
use std::time::Instant;

use bitz::fq::Fq;
use bitz::typed::{self, Oracle, Params, Split, store};
use bitz::{params, pcs, timing};
use gf128::Gf128 as K;
use rayon::prelude::*;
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
        eprintln!("v1-bench: re-exec with huge pages failed ({err}); continuing without");
    }
}

/// SplitMix64.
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

fn sizes(proof: &pcs::Proof) -> Value {
    let [rounds, gkr, rs, lig] = proof.size_bytes();
    json!({"total": rounds + gkr + rs + lig, "rounds_1_2": rounds, "gkr": gkr, "preliminary_and_ring_switch": rs, "ligerito": lig})
}

fn common() -> Value {
    json!({"threads": rayon::current_num_threads(), "glibc_tunables": std::env::var("GLIBC_TUNABLES").ok()})
}

fn merge(mut a: Value, b: Value) -> Value {
    if let (Some(m), Value::Object(o)) = (a.as_object_mut(), b) {
        m.extend(o);
    }
    a
}

/// Commit to `packed`, compute the claim, prove and verify one typed opening. `f_plus(x)` gives
/// `f⁺[x]` for `x < c·ℓ₁`; it is dropped by the caller after `y` (the opening reads only the bits).
fn open_typed(p: &Params, packed: Vec<K>, f_plus: &(dyn Fn(usize) -> u128 + Sync), seed: u64, mut out: serde_json::Map<String, Value>) -> Value {
    let tw = p.lig.twiddles();
    // `BITZ_W_STORE=disk` keeps level 0, the tree and t′ in a scratch directory
    // (`typed::scratch`) and opens with `typed::prove_lean`; the default is the commitment in
    // memory, as before.
    let disk = typed::scratch::Config::from_env().expect("BITZ_W_STORE");
    out.insert("w_store".into(), json!(if disk.is_some() { "disk" } else { "memory" }));
    timing::reset();
    let t = Instant::now();
    let (root, mem, sc) = match &disk {
        None => {
            let (root, c) = typed::commit(p, &tw, packed);
            (root, Some(c), None)
        }
        Some(cfg) => {
            let (root, sc) = typed::scratch::commit(p, &tw, packed, cfg).unwrap_or_else(|e| panic!("{e}"));
            (root, None, Some(sc))
        }
    };
    out.insert("commit_s".into(), json!(secs(t)));
    out.insert("commit_timing_s".into(), timing::json());
    out.insert("root".into(), json!(store::hex(&root)));
    let q = q_of(seed);
    let fq = Fq::new(q);
    let rho = rand_fq(p.k, q, seed + 1);
    let t = Instant::now();
    let mu = typed::claim(p, &fq, &rho, f_plus);
    out.insert("claim_y_s".into(), json!(secs(t)));
    let start = || {
        let mut tr = Transcript::new_with_domain(DOMAIN_V2, b"v1-bench", &[0u8; 32]);
        tr.absorb("ior/commitment", &root);
        tr
    };
    timing::reset();
    let t = Instant::now();
    let proof = match (&mem, &sc) {
        (Some(c), _) => typed::prove(p, &tw, &c.t_prime, &c.state, q, &rho, &mut start()),
        (None, Some(sc)) => {
            // The opening's time includes reading t′ back.
            let t_prime = sc.packed().unwrap_or_else(|e| panic!("{e}"));
            out.insert("read_packed_s".into(), json!(secs(t)));
            typed::prove_lean(p, &tw, &t_prime, sc, q, &rho, &mut start())
        }
        (None, None) => unreachable!(),
    };
    out.insert("prove_s".into(), json!(secs(t)));
    out.insert("prove_timing_s".into(), timing::json());
    if let Some(sc) = &sc {
        out.insert("scratch".into(), sc.stats());
    }
    drop(mem);
    drop(sc);
    let t = Instant::now();
    let res = typed::verify(p, &tw, &root, q, mu, &rho, &proof, &mut start());
    out.insert("verify_s".into(), json!(secs(t)));
    out.insert("accepted".into(), json!(res.is_ok()));
    out.insert("reason".into(), json!(res.err()));
    out.insert("proof_bytes".into(), sizes(&proof));
    proof_record(&proof, &mut out);
    out.insert("params".into(), store::params_json(p));
    merge(Value::Object(out), common())
}

/// The proof as bytes (v1's codec): its length and SHA-256 (of the bytes as one framed field,
/// `transcript::hash_frames`), the GKR bound the prover used, and the bytes themselves in the file
/// that `--proof-out <path>` names. For comparing runs (the proof depends neither on the
/// GKR bound nor on where level 0 is kept).
fn proof_record(proof: &pcs::Proof, out: &mut serde_json::Map<String, Value>) {
    let bytes = proof.to_bytes();
    out.insert("proof_len".into(), json!(bytes.len()));
    out.insert("proof_sha256_framed".into(), json!(store::hex(&transcript::hash_frames(&[&bytes]))));
    out.insert("gkr_max_log".into(), json!(bitz::gkr::last_max_log()));
    let a: Vec<String> = std::env::args().collect();
    if let Some(i) = a.iter().position(|x| x == "--proof-out") {
        let path = a.get(i + 1).expect("--proof-out <path>");
        std::fs::write(path, &bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
        out.insert("proof_out".into(), json!(path));
    }
}

fn typed_e2e(n_used: u64, b: u32, split: Split, seed: u64, commit_only: bool) -> Value {
    let k = typed::ceil_log2(n_used as u128);
    let p = Params::new(Oracle::W, b, n_used, k, 47, split).expect("parameters");
    let mut r = rng(seed);
    let t = Instant::now();
    let f: Vec<i128> = (0..n_used).map(|_| ((((r() as u128) << 64) | r() as u128) as i128) >> (128 - b)).collect();
    let mut out = serde_json::Map::new();
    out.insert("what".into(), json!("typed-e2e: random values"));
    out.insert("gen_s".into(), json!(secs(t)));
    let t = Instant::now();
    let packed = typed::pack_signed(&p, &f).expect("pack");
    out.insert("pack_s".into(), json!(secs(t)));
    if commit_only {
        let tw = p.lig.twiddles();
        drop(f);
        timing::reset();
        let t = Instant::now();
        let root = match typed::scratch::Config::from_env().expect("BITZ_W_STORE") {
            None => typed::commit(&p, &tw, packed).0,
            Some(cfg) => {
                let (root, sc) = typed::scratch::commit(&p, &tw, packed, &cfg).unwrap_or_else(|e| panic!("{e}"));
                out.insert("scratch".into(), sc.stats());
                root
            }
        };
        out.insert("commit_s".into(), json!(secs(t)));
        out.insert("commit_timing_s".into(), timing::json());
        out.insert("root".into(), json!(store::hex(&root)));
        out.insert("params".into(), store::params_json(&p));
        return merge(Value::Object(out), common());
    }
    let half = 1i128 << (b - 1);
    let fp = |x: usize| (f.get(x).copied().unwrap_or(0) + half) as u128;
    open_typed(&p, packed, &fp, seed, out)
}

fn read_values(path: &Path, count: usize) -> Vec<i128> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(bytes.len() >= 16 * count, "{}: {} values, asked for {count}", path.display(), bytes.len() / 16);
    bytes[..16 * count].par_chunks_exact(16).map(|c| i128::from_le_bytes(c.try_into().unwrap())).collect()
}

fn witness_open(path: &Path, count: usize, b: u32, f_bits: u32, split: Split, seed: u64) -> Value {
    let f = read_values(path, count);
    let k = typed::ceil_log2(count as u128);
    let p = Params::new(Oracle::W, b, count as u64, k, f_bits, split).expect("parameters");
    let mut out = serde_json::Map::new();
    out.insert("what".into(), json!(format!("witness-open: typed, {} values of {}", count, path.display())));
    let max_abs = f.par_iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
    out.insert("max_abs_f".into(), json!(max_abs.to_string()));
    out.insert("b_min".into(), json!(129 - max_abs.leading_zeros().min(128)));
    let t = Instant::now();
    let packed = match typed::pack_signed(&p, &f) {
        Ok(x) => x,
        Err(e) => {
            out.insert("abort".into(), json!(e));
            return merge(Value::Object(out), common());
        }
    };
    out.insert("pack_s".into(), json!(secs(t)));
    let half = 1i128 << (b - 1);
    let fp = |x: usize| (f.get(x).copied().unwrap_or(0) + half) as u128;
    open_typed(&p, packed, &fp, seed, out)
}

fn witness_open_v1(path: &Path, count: usize, seed: u64) -> Value {
    let f = read_values(path, count);
    let k_w = typed::ceil_log2(count as u128);
    let p = params::Params::new(k_w, 128).expect("v1 parameters");
    let half = 1u128 << 127;
    let mut f_plus: Vec<u128> = f.par_iter().map(|x| (*x as u128).wrapping_add(half)).collect();
    f_plus.resize(1 << k_w, half);
    drop(f);
    let tw = p.lig.twiddles();
    let mut out = serde_json::Map::new();
    out.insert("what".into(), json!(format!("witness-open-v1: b = b̄ = 128, {} values of {}", count, path.display())));
    timing::reset();
    let t = Instant::now();
    let (root, c) = pcs::commit(&p, &tw, &f_plus).expect("commit");
    out.insert("commit_s".into(), json!(secs(t)));
    out.insert("commit_timing_s".into(), timing::json());
    let q = q_of(seed);
    let fq = Fq::new(q);
    let beta = rand_fq(k_w, q, seed + 1);
    let mu = {
        let e = fq.eq_table(&beta);
        f_plus.par_iter().zip(&e).map(|(x, w)| fq.mul(x % q, *w)).reduce(|| 0, |a, b| fq.add(a, b))
    };
    drop(f_plus);
    let start = || {
        let mut tr = Transcript::new(b"v1-bench", &[0u8; 32]);
        tr.absorb("ior/commitment", &root);
        tr
    };
    timing::reset();
    let t = Instant::now();
    let proof = pcs::prove(&p, &tw, &c, q, &beta, &mut start());
    out.insert("prove_s".into(), json!(secs(t)));
    out.insert("prove_timing_s".into(), timing::json());
    drop(c);
    let t = Instant::now();
    let res = pcs::verify(&p, &tw, &root, q, mu, &beta, &proof, &mut start());
    out.insert("verify_s".into(), json!(secs(t)));
    out.insert("accepted".into(), json!(res.is_ok()));
    out.insert("reason".into(), json!(res.err()));
    out.insert("proof_bytes".into(), sizes(&proof));
    out.insert("params".into(), json!({"k_w": p.k_w, "b": 128, "L": p.l, "r1": p.r1, "r2": p.r2, "grind1": p.grind1, "ligerito_levels": p.lig.levels}));
    merge(Value::Object(out), common())
}

fn theta_open(dir: &Path, seed: u64) -> Value {
    let mut out = serde_json::Map::new();
    out.insert("what".into(), json!(format!("theta-open: {}", dir.display())));
    let t = Instant::now();
    let st = store::open(dir).unwrap_or_else(|e| panic!("{e}"));
    out.insert("map_s".into(), json!(secs(t)));
    let t = Instant::now();
    let packed = st.packed();
    out.insert("packed_resident_s".into(), json!(secs(t)));
    let p = st.params.clone();
    let t = Instant::now();
    let tw = p.lig.twiddles();
    out.insert("twiddles_s".into(), json!(secs(t)));
    let q = q_of(seed);
    let fq = Fq::new(q);
    let rho = rand_fq(p.k, q, seed + 1);
    let tp = st.t_plus();
    let t = Instant::now();
    let mu = typed::claim(&p, &fq, &rho, |x| tp[x] as u128);
    out.insert("claim_y_s".into(), json!(secs(t)));
    let start = || {
        let mut tr = Transcript::new_with_domain(DOMAIN_V2, b"v1-bench", &[0u8; 32]);
        tr.absorb("ior/cm_theta", &st.cm);
        tr
    };
    timing::reset();
    let t = Instant::now();
    let proof = typed::prove(&p, &tw, &packed, &st, q, &rho, &mut start());
    out.insert("prove_s".into(), json!(secs(t)));
    out.insert("prove_timing_s".into(), timing::json());
    drop(packed);
    let t = Instant::now();
    let res = typed::verify(&p, &tw, &st.cm, q, mu, &rho, &proof, &mut start());
    out.insert("verify_s".into(), json!(secs(t)));
    out.insert("accepted".into(), json!(res.is_ok()));
    out.insert("reason".into(), json!(res.err()));
    out.insert("proof_bytes".into(), sizes(&proof));
    out.insert("cm".into(), json!(store::hex(&st.cm)));
    out.insert("params".into(), store::params_json(&p));
    merge(Value::Object(out), common())
}

/// The dense degree-2 sum-check `Σ_x z(x)·V(x)` over `2^log` in `F_q`, tables in Montgomery form;
/// variables bound lowest first (docs/PROTOCOL.md §0.2), round messages as 3 coefficients.
fn reduction(log: usize, dir: Option<&Path>, seed: u64) -> Value {
    let n = 1usize << log;
    let q = q_of(seed);
    let fq = Fq::new(q);
    let mut out = serde_json::Map::new();
    out.insert("what".into(), json!(format!("reduction: dense degree-2 sum-check over 2^{log} in F_q")));
    let st = dir.map(|d| store::open(d).unwrap_or_else(|e| panic!("{e}")));
    // z^θ[x] = (t⁺[x] − 2^{b−1})·D^{−1} for x < c·ℓ₁, else 0.
    let t = Instant::now();
    let mut z: Vec<u128> = bitz::util::vec_huge(n);
    match &st {
        Some(st) => {
            let p = &st.params;
            assert_eq!(p.k, log, "the store's k_θ");
            let tp = st.t_plus();
            let half = 1i128 << (p.b - 1);
            let dm = fq.to_mont(typed::d_inv(&fq, p.f_bits));
            z.par_extend((0..n).into_par_iter().map(|x| {
                if x >= tp.len() {
                    return 0;
                }
                let v = tp[x] as i128 - half;
                let c = if v >= 0 { v as u128 } else { q - v.unsigned_abs() };
                fq.mont_mul(fq.to_mont(c), dm)
            }));
        }
        None => z.par_extend(rand_fq(n, q, seed + 2).into_par_iter().map(|x| fq.to_mont(x))),
    }
    out.insert("build_z_s".into(), json!(secs(t)));
    // V = λ₀·eq(β, ·) + λ₁·(a ⊗ e): eq by its two halves, one product per entry each.
    let t = Instant::now();
    let beta = rand_fq(log, q, seed + 3);
    let h = log / 2;
    let m = |v: Vec<u128>| -> Vec<u128> { v.into_iter().map(|x| fq.to_mont(x)).collect() };
    let lam = m(rand_fq(2, q, seed + 4));
    let e_lo: Vec<u128> = m(fq.eq_table(&beta[..h])).into_iter().map(|x| fq.mont_mul(x, lam[0])).collect();
    let e_hi = m(fq.eq_table(&beta[h..]));
    let fa: Vec<u128> = m(rand_fq(512, q, seed + 5)).into_iter().map(|x| fq.mont_mul(x, lam[1])).collect();
    let fe = m(rand_fq(n >> 9, q, seed + 6));
    let mut v: Vec<u128> = bitz::util::vec_huge(n);
    v.par_extend((0..n).into_par_iter().map(|x| {
        fq.add(fq.mont_mul(e_lo[x & ((1 << h) - 1)], e_hi[x >> h]), fq.mont_mul(fa[x & 511], fe[x >> 9]))
    }));
    out.insert("build_v_s".into(), json!(secs(t)));
    // The claim (computed for the check only; the prover does not need it).
    let mut claim = z.par_iter().zip(&v).map(|(a, b)| fq.mont_mul(*a, *b)).reduce(|| 0, |a, b| fq.add(a, b));
    let mut tr = Transcript::new_with_domain(DOMAIN_V2, b"v1-bench reduction", &[0u8; 32]);
    let t = Instant::now();
    // Round sums for h(Z) = c0 + c1·Z + c2·Z² over pairs (a0, a1), (b0, b1) of the two tables
    // (lowest variable first): c0 = Σ a0·b0, c2 = Σ (a1 − a0)(b1 − b0), and c1 = claim − 2c0 − c2
    // from h(0) + h(1) = claim. Two products per pair.
    let sums = |a: &[u128], b: &[u128]| (fq.mont_mul(a[0], b[0]), fq.mont_mul(fq.sub(a[1], a[0]), fq.sub(b[1], b[0])));
    let add2 = |x: (u128, u128), y: (u128, u128)| (fq.add(x.0, y.0), fq.add(x.1, y.1));
    let (mut s0, mut s2) =
        z.par_chunks_exact(2).zip(v.par_chunks_exact(2)).with_min_len(1 << 12).map(|(a, b)| sums(a, b)).reduce(|| (0, 0), add2);
    for j in 0..log {
        let c1 = fq.sub(fq.sub(claim, fq.add(s0, s0)), s2);
        let coeffs: Vec<u8> = [s0, c1, s2].iter().flat_map(|c| fq.from_mont(*c).to_le_bytes()).collect();
        let label = format!("red/theta/sc/{j}");
        tr.absorb(&label, &coeffs);
        let r = fq.to_mont(tr.challenge_fq(&format!("{label}/r"), q));
        claim = fq.add(s0, fq.mont_mul(r, fq.add(c1, fq.mont_mul(r, s2))));
        let bind = |a: &[u128]| fq.add(a[0], fq.mont_mul(r, fq.sub(a[1], a[0])));
        if j + 1 == log {
            z = vec![bind(&z)];
            v = vec![bind(&v)];
            break;
        }
        // Bind this round's variable and sum the next round's pairs in one pass: four entries of
        // each table give one bound pair.
        let half = z.len() / 2;
        let (mut z2, mut v2): (Vec<u128>, Vec<u128>) = (vec![0; half], vec![0; half]);
        (s0, s2) = z
            .par_chunks_exact(4)
            .zip(v.par_chunks_exact(4))
            .zip(z2.par_chunks_exact_mut(2).zip(v2.par_chunks_exact_mut(2)))
            .with_min_len(1 << 11)
            .map(|((a, b), (za, vb))| {
                za[0] = bind(&a[..2]);
                za[1] = bind(&a[2..]);
                vb[0] = bind(&b[..2]);
                vb[1] = bind(&b[2..]);
                sums(za, vb)
            })
            .reduce(|| (0, 0), add2);
        z = z2;
        v = v2;
    }
    out.insert("rounds_s".into(), json!(secs(t)));
    let ok = fq.mont_mul(z[0], v[0]) == claim;
    out.insert("sumcheck_consistent".into(), json!(ok));
    if let Some(st) = &st {
        let p = &st.params;
        let tp = st.t_plus();
        let rho = rand_fq(p.k, q, seed + 7);
        let t = Instant::now();
        let _y = typed::claim(p, &fq, &rho, |x| tp[x] as u128);
        out.insert("y_theta_pass_s".into(), json!(secs(t)));
        out.insert("store".into(), json!(dir.unwrap().display().to_string()));
    }
    merge(Value::Object(out), common())
}

fn main() {
    reexec_with_huge_pages();
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize| a.get(i).unwrap_or_else(|| panic!("missing argument {i}; see the module doc")).as_str();
    let opt_seed = |i: usize| a.get(i).filter(|s| !s.starts_with("--")).map(|s| s.parse().unwrap()).unwrap_or(1u64);
    let v = match arg(1) {
        "typed-e2e" => typed_e2e(
            arg(2).parse().unwrap(),
            arg(3).parse().unwrap(),
            Split::parse(arg(4)).unwrap(),
            opt_seed(5),
            a.iter().any(|x| x == "--commit-only"),
        ),
        "theta-open" => theta_open(Path::new(arg(2)), opt_seed(3)),
        "witness-open" => witness_open(
            Path::new(arg(2)),
            arg(3).parse().unwrap(),
            arg(4).parse().unwrap(),
            arg(5).parse().unwrap(),
            Split::parse(arg(6)).unwrap(),
            opt_seed(7),
        ),
        "witness-open-v1" => witness_open_v1(Path::new(arg(2)), arg(3).parse().unwrap(), opt_seed(4)),
        "reduction" => {
            let dir = a.get(3).filter(|s| !s.starts_with("--") && s.parse::<u64>().is_err());
            let seed = a.get(if dir.is_some() { 4 } else { 3 }).and_then(|s| s.parse().ok()).unwrap_or(1);
            reduction(arg(2).parse().unwrap(), dir.map(Path::new), seed)
        }
        x => panic!("unknown subcommand {x}; see the module doc"),
    };
    println!("{v}");
}
