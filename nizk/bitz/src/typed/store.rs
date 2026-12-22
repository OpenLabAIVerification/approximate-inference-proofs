//! The weight oracle kept across runs (docs/PROTOCOL.md §5.2): what the committer writes once per model and
//! every proof maps at its start.
//!
//! One directory per `(F_θ, b_θ, θ_split)`, holding:
//! - `t_plus.u64`: `t⁺[x]` for `x < c·ℓ₁`, `u64` little-endian (`t = 0`, so `t⁺ = 2^{b−1}`, at the
//!   unused positions; docs/PROTOCOL.md §5.2). The exact products and `y_θ`, `y′_θ` read it;
//! - `packed.k`: the packed vector `t′` (`H_θ`), `2^{n′}` elements of `K`, 16 bytes little-endian;
//! - `level0.k`: Ligerito's level-0 oracle `F_θ = U_0`, row-major, `N_0 × 2^{c_0}` elements;
//! - `tree.dig`: every node of its Merkle tree, leaves first, root last, 32 bytes each;
//! - `cm.json`: `cm` (the root, hex), the parameters ([`Params`]) and the committer's provenance
//!   record (the binary `theta-commit` writes the weights' source, the layout rule and the code).
//!
//! [`open`] maps the four files read-only and checks their sizes and the root against `cm`. The
//! opening reads the packed vector throughout ([`Store::packed`] copies it into memory once) and
//! only `t_i ≤ 148` rows of `F_θ` and their paths ([`Store`] implements
//! [`ligerito::Level0`]).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use gf128::Gf128 as K;
use memmap2::Mmap;
use merkle::Digest;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::{Committed, Oracle, Params, Split};
use crate::ligerito;

pub const T_PLUS: &str = "t_plus.u64";
pub const PACKED: &str = "packed.k";
pub const LEVEL0: &str = "level0.k";
pub const TREE: &str = "tree.dig";
pub const META: &str = "cm.json";

#[cfg(not(target_endian = "little"))]
compile_error!("the stored oracle is little-endian and mapped as such");

pub fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Result<Digest, String> {
    if s.len() != 64 {
        return Err(format!("cm {s}: expected 64 hex digits"));
    }
    let mut d = [0u8; 32];
    for (i, x) in d.iter_mut().enumerate() {
        *x = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|e| format!("cm: {e}"))?;
    }
    Ok(d)
}

/// The parameters as `cm.json` records them.
pub fn params_json(p: &Params) -> Value {
    json!({
        "oracle": p.oracle.name(), "b": p.b, "n_used": p.n_used, "k": p.k, "f_bits": p.f_bits,
        "theta_split": p.split.text(), "r1": p.r1, "r2": p.r2, "c": p.c, "L": p.l, "n_prime": p.n_prime,
        "grind1": p.grind1, "ligerito_levels": p.lig.levels, "ligerito_queries": p.lig.queries,
        "used_len": p.used_len(), "bitz_v2_fields": p.fields(),
    })
}

fn write_ks(path: &Path, v: &[K]) -> Result<u64, String> {
    let f = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 24, f);
    let mut buf = Vec::with_capacity(1 << 22);
    for chunk in v.chunks(1 << 18) {
        buf.clear();
        for x in chunk {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        w.write_all(&buf).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    w.flush().map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(16 * v.len() as u64)
}

fn write_bytes(path: &Path, chunks: impl Iterator<Item = Vec<u8>>) -> Result<u64, String> {
    let f = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 24, f);
    let mut n = 0u64;
    for c in chunks {
        w.write_all(&c).map_err(|e| format!("{}: {e}", path.display()))?;
        n += c.len() as u64;
    }
    w.flush().map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(n)
}

/// Write a committed weight oracle to `dir` (created if missing): the four files and `cm.json`,
/// which holds `cm`, the parameters and `record` (the caller's provenance, merged in). Returns the
/// bytes written per file.
pub fn write(dir: &Path, p: &Params, cm: &Digest, t_plus: &[u64], c: &Committed, record: Value) -> Result<Value, String> {
    if t_plus.len() != p.used_len() {
        return Err(format!("t⁺ has {} values, expected c·ℓ₁ = {}", t_plus.len(), p.used_len()));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let n_tp = write_bytes(&dir.join(T_PLUS), t_plus.chunks(1 << 20).map(|ch| ch.iter().flat_map(|x| x.to_le_bytes()).collect()))?;
    let n_pk = write_ks(&dir.join(PACKED), &c.t_prime)?;
    let n_l0 = write_ks(&dir.join(LEVEL0), &c.state.u0)?;
    let layers = c.state.tree().layers();
    let n_tr = write_bytes(&dir.join(TREE), layers.iter().map(|l| l.iter().flatten().copied().collect()))?;
    let sizes = json!({ T_PLUS: n_tp, PACKED: n_pk, LEVEL0: n_l0, TREE: n_tr });
    let mut meta = json!({ "cm": hex(cm), "params": params_json(p), "files": sizes });
    if let (Some(m), Value::Object(r)) = (meta.as_object_mut(), record) {
        for (k, v) in r {
            m.insert(k, v);
        }
    }
    std::fs::write(dir.join(META), serde_json::to_string_pretty(&meta).unwrap() + "\n").map_err(|e| format!("{META}: {e}"))?;
    Ok(sizes)
}

/// A stored weight oracle, mapped read-only.
pub struct Store {
    pub params: Params,
    pub cm: Digest,
    t_plus: Mmap,
    packed: Mmap,
    level0: Mmap,
    tree: Mmap,
    log_n0: usize,
}

fn map(dir: &Path, name: &str, want: u64) -> Result<Mmap, String> {
    let path = dir.join(name);
    let f = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = f.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
    if len != want {
        return Err(format!("{}: {len} bytes, expected {want}", path.display()));
    }
    // SAFETY: the file is opened read-only and the store is never written while a proof runs
    // (the committer writes it once). A concurrent writer would be a misuse of the directory.
    unsafe { Mmap::map(&f) }.map_err(|e| format!("{}: mmap: {e}", path.display()))
}

/// Map the oracle in `dir`. Checks: the parameters re-derive from `(b, n_used, k, F, θ_split)` to
/// the recorded shape, every file has its size, and the stored root equals `cm`.
pub fn open(dir: &Path) -> Result<Store, String> {
    let meta: Value = serde_json::from_slice(&std::fs::read(dir.join(META)).map_err(|e| format!("{}: {e}", dir.join(META).display()))?)
        .map_err(|e| format!("{META}: {e}"))?;
    let pj = &meta["params"];
    let num = |k: &str| pj[k].as_u64().ok_or_else(|| format!("{META}: params.{k} missing"));
    let oracle = match pj["oracle"].as_str() {
        Some("theta") => Oracle::Theta,
        Some("w") => Oracle::W,
        o => return Err(format!("{META}: params.oracle = {o:?}")),
    };
    let split = Split::parse(pj["theta_split"].as_str().ok_or("cm.json: params.theta_split missing")?)?;
    let p = Params::new(oracle, num("b")? as u32, num("n_used")?, num("k")? as usize, num("f_bits")? as u32, split)?;
    if params_json(&p) != *pj {
        return Err(format!("{META}: the recorded shape is not the one the parameters derive"));
    }
    let cm = unhex(meta["cm"].as_str().ok_or("cm.json: cm missing")?)?;
    let log_n0 = p.lig.log_n(0);
    let st = Store {
        t_plus: map(dir, T_PLUS, 8 * p.used_len() as u64)?,
        packed: map(dir, PACKED, 16u64 << p.n_prime)?,
        level0: map(dir, LEVEL0, 16u64 << (log_n0 + p.lig.c(0)))?,
        tree: map(dir, TREE, 32 * ((2u64 << log_n0) - 1))?,
        params: p,
        cm,
        log_n0,
    };
    if st.digest(log_n0, 0) != cm {
        return Err(format!("{}: the stored tree's root is not cm", dir.display()));
    }
    Ok(st)
}

impl Store {
    /// `t⁺[x]` for `x < c·ℓ₁`, mapped.
    pub fn t_plus(&self) -> &[u64] {
        // SAFETY: u64 has no invalid bit patterns; the map is page-aligned (so the middle part is
        // all of it, checked) and lives as long as `self`.
        let (pre, mid, post) = unsafe { self.t_plus.align_to::<u64>() };
        assert!(pre.is_empty() && post.is_empty(), "t_plus.u64 is not 8-byte aligned");
        mid
    }

    /// The packed vector `t′`, copied into memory (huge pages where available): the opening reads
    /// it many times, so a resident copy is what v1's in-memory `t′` was.
    pub fn packed(&self) -> Vec<K> {
        let n = self.packed.len() / 16;
        let mut v: Vec<K> = crate::util::vec_huge(n);
        v.par_extend(self.packed.par_chunks_exact(16).map(|c| K(u128::from_le_bytes(c.try_into().unwrap()))));
        v
    }

    /// Node `idx` of level `h` of the stored tree (0 = leaves).
    fn digest(&self, h: usize, idx: u64) -> Digest {
        let at = 32 * (merkle::flat_offset(self.log_n0, h) + idx as usize);
        self.tree[at..at + 32].try_into().unwrap()
    }
}

/// Read one byte of every 4 KB page of `bytes`, so that the kernel brings it in.
fn touch(bytes: &[u8]) -> u8 {
    bytes.iter().step_by(4096).chain(bytes.last()).fold(0u8, |a, b| a ^ std::hint::black_box(*b))
}

impl ligerito::Level0 for Store {
    fn row(&self, s: u64, width: usize) -> Vec<K> {
        let at = 16 * s as usize * width;
        self.level0[at..at + 16 * width].chunks_exact(16).map(|c| K(u128::from_le_bytes(c.try_into().unwrap()))).collect()
    }

    /// The path, after reading every node it needs in parallel: which nodes a multi-opening asks
    /// for depends only on the positions, so a first pass with dummy digests lists them.
    fn path(&self, positions: &[u64]) -> Vec<Digest> {
        let _sp = crate::timing::span("store/path");
        let wanted = std::sync::Mutex::new(Vec::new());
        merkle::open_with(self.log_n0, positions, |h, i| {
            wanted.lock().unwrap().push((h, i));
            [0u8; 32]
        });
        let x = wanted.into_inner().unwrap().par_iter().map(|&(h, i)| self.digest(h, i)[0]).reduce(|| 0, |a, b| a ^ b);
        std::hint::black_box(x);
        merkle::open_with(self.log_n0, positions, |h, i| self.digest(h, i))
    }

    fn prefetch(&self, positions: &[u64], width: usize) {
        let _sp = crate::timing::span("store/prefetch_rows");
        let x = positions
            .par_iter()
            .map(|s| {
                let at = 16 * *s as usize * width;
                touch(&self.level0[at..at + 16 * width])
            })
            .reduce(|| 0, |a, b| a ^ b);
        std::hint::black_box(x);
    }
}
