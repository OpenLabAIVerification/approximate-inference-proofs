//! Π_red: GKR for the grand products in the exponent (docs/PROTOCOL.md §5.6; [BitZ] Construction 6.2).
//!
//! **Claim.** For every column `col < ℓ₂`: `Π_row ((y_row − 1)·G[row][col] + 1) = d_col` in `K`,
//! with `y_row = ζ^{λ[row]}`, `d_col = ζ^{μ_col}` and `G[row][col] = g[row·ℓ₂ + col] ∈ {0,1}`.
//!
//! **Layers.** `L_{r₁}[row][col] = (y_row − 1)·G + 1`, and `L_i[b][col] = L_{i+1}[2b][col] ·
//! L_{i+1}[2b+1][col]` up to `L_0[0][col] = d_col`. As multilinear extensions, `L_i` has variables
//! `(b, c)`: `i` row variables, then `r₂` column variables, little-endian, so its table index is
//! `b + 2^i·c`. In `L̃_{i+1}(z, b, c)`, `z` is the lowest row bit.
//!
//! **Output.** `α⁽ʳ¹⁾ = (α_row, α_col)` and the claim `⟨τ, g⟩ = θ_lin := C⁽ʳ¹⁾ + 1` with
//! `τ[row·ℓ₂ + col] = (y_row − 1)·eq(row, α_row)·eq(col, α_col)`.
//!
//! **Transcript labels** (names the protocol leaves open): `gkr/alpha0/<k>` for `k < r₂`; for each layer `i`,
//! `gkr/<i>/sc/<j>` (and `/r`), `gkr/<i>/a` (`a₀ ‖ a₁`), `gkr/<i>/beta`.
//!
//! `prove_direct` keeps every layer in memory and is the reference. `prove_with` (what `prove`
//! runs) keeps no table above `2^max_log` elements: a layer's first rounds stream from the bits,
//! in cache order from byte tables (`runs`); the layers small
//! enough to have no streamed round are built once and kept. Both give the same transcript.

use gf128::{Gf128 as K, ZETA};
use rayon::prelude::*;
use transcript::Transcript;

use crate::{sumcheck, timing};
use crate::util::{bit, dot, eq_point, eq_table, split_spare, vec_huge};

mod runs;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    /// `i + r₂` round polynomials of degree 3.
    pub rounds: Vec<Vec<K>>,
    pub a0: K,
    pub a1: K,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    pub layers: Vec<Layer>,
}

impl Proof {
    pub fn size_bytes(&self) -> usize {
        self.layers.iter().map(|l| 16 * (l.rounds.iter().map(Vec::len).sum::<usize>() + 2)).sum()
    }
}

/// The claim GKR reduces to, on the committed bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    pub alpha_row: Vec<K>,
    pub alpha_col: Vec<K>,
    pub theta_lin: K,
    /// `y_row = ζ^{λ[row]}`.
    pub y: Vec<K>,
}

impl Output {
    /// `τ̃(ρ) = eq(ρ_lo, α_col) · Σ_row (y_row − 1)·eq(row, α_row)·eq(row, ρ_hi)`, with `ρ_lo` the
    /// first `r₂` coordinates (`O(ℓ₁)`, docs/PROTOCOL.md §5.7).
    pub fn tau_at(&self, rho: &[K]) -> K {
        let r2 = self.alpha_col.len();
        assert_eq!(rho.len(), r2 + self.alpha_row.len());
        let (lo, hi) = rho.split_at(r2);
        let ea = eq_table(&self.alpha_row);
        let er = eq_table(hi);
        let t1 = self.y.iter().zip(ea.iter().zip(&er)).fold(K::ZERO, |acc, (y, (a, r))| acc + (*y + K::ONE) * *a * *r);
        eq_point(lo, &self.alpha_col) * t1
    }

    /// `τ` factored over the packed bits, for `ringswitch::prove_factored`:
    /// `τ[128j + v] = w[j]·eq(v, a)` with `a = α_col[0..7]` and
    /// `w[j] = τ1[row]·eq(c_hi, α_col[7..])` for `j = row·2^{r₂−7} + c_hi`. `2^{L−7}` entries.
    pub fn tau_factored(&self) -> (Vec<K>, Vec<K>) {
        let t1: Vec<K> = eq_table(&self.alpha_row).iter().zip(&self.y).map(|(e, y)| *e * (*y + K::ONE)).collect();
        let t2 = eq_table(&self.alpha_col[7..]);
        let w = t1.par_iter().flat_map_iter(|a| t2.iter().map(move |b| *a * *b)).collect();
        (w, self.alpha_col[..7].to_vec())
    }

    /// `τ` in full (`ℓ` entries, index `row·ℓ₂ + col`): for tests.
    pub fn tau_vector(&self) -> Vec<K> {
        let t1: Vec<K> = eq_table(&self.alpha_row).iter().zip(&self.y).map(|(e, y)| *e * (*y + K::ONE)).collect();
        let t2 = eq_table(&self.alpha_col);
        t1.par_iter().flat_map_iter(|a| t2.iter().map(move |b| *a * *b)).collect()
    }
}

pub fn zeta_pow(e: u128) -> K {
    ZETA.pow(e)
}

/// `y_row = ζ^{λ[row]}`.
pub fn y_values(lambda: &[u128]) -> Vec<K> {
    lambda.par_iter().map(|l| zeta_pow(*l)).collect()
}

fn ab_bytes(a0: K, a1: K) -> Vec<u8> {
    let mut b = a0.to_le_bytes().to_vec();
    b.extend_from_slice(&a1.to_le_bytes());
    b
}

fn draw_alpha0(tr: &mut Transcript, r2: usize) -> Vec<K> {
    (0..r2).map(|k| K(tr.challenge_k(&format!("gkr/alpha0/{k}")))).collect()
}

/// The layers `L_{r₁}, …, L_0` (index `r₁ − i` holds `L_i`), from the packed bits `g`.
pub fn layers(y: &[K], g: &[K], r2: usize) -> Vec<Vec<K>> {
    let (l1, l2) = (y.len(), 1usize << r2);
    assert!(l1.is_power_of_two() && g.len() * 128 == l1 * l2);
    let bottom: Vec<K> = (0..l1 * l2)
        .into_par_iter()
        .map(|idx| {
            let (row, col) = (idx % l1, idx / l1);
            if bit(g, row * l2 + col) { y[row] } else { K::ONE }
        })
        .collect();
    let mut out = vec![bottom];
    while out.last().unwrap().len() > l2 {
        let prev = out.last().unwrap();
        let next: Vec<K> = (0..prev.len() / 2).into_par_iter().map(|m| prev[2 * m] * prev[2 * m + 1]).collect();
        out.push(next);
    }
    out
}

/// The default memory bound: tables of at most `2^{max_log}` elements are materialized, larger
/// layers run their first rounds streaming. It is `n′ = r₁ + r₂ − 7`, so that no table is
/// larger than the packed vector `t′` (`ℓ/8` bytes), and at least `r₂` (below that, rounds over
/// column variables would stream entry by entry). A streamed round costs a pass over the `ℓ/8`
/// bytes and a materialized one grows with the bound, so the best bound grows with `ℓ`: with the
/// materialized rounds (Gruen, fused), 26 is the fastest at `ℓ = 2^33` (GKR 11.1–13.1 s against
/// 15.0–16.2 s at 24; +1.1 GiB peak) and 21 at `2^28` (0.68–0.70 s against 1.07–1.09
/// s at 24; −0.9 GiB).
pub fn default_max_log(r1: usize, r2: usize) -> usize {
    (r1 + r2).saturating_sub(7).max(r2)
}

static LAST_MAX_LOG: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How the GKR bound is chosen (a prover-side setting: the proof does not depend on it).
#[derive(Clone, Debug, PartialEq)]
pub enum Bound {
    /// [`default_max_log`], `n′` (the library's default, and `--mem-target-gib off`).
    Default,
    /// A fixed bound (`BITZ_GKR_MAX_LOG`, `--gkr-max-log`).
    MaxLog(usize),
    /// The bound for a memory target in GiB ([`max_log_for_target`]; `BITZ_MEM_TARGET_GIB`,
    /// `--mem-target-gib G`), with where it came from for the stderr line.
    TargetGib(f64, String),
    /// The bound for [`AUTO_FRACTION`] of the memory this process may use ([`memory_limit`]: the
    /// cgroup's limit, or the machine's memory if it is lower); [`default_max_log`] when no limit
    /// can be read (`--mem-target-gib auto`, the default of `ni-prove --protocol v2`). It only ever
    /// lowers the bound below `n′`, never raises it.
    Auto,
}

/// [`Bound::Auto`]'s share of the memory limit given to the opening's GKR stage as modelled by
/// [`stage_bytes`] (the rest is left for what the caller holds beside it and the page cache).
pub const AUTO_FRACTION: f64 = 0.8;

/// The bound for the whole process, as a binary resolved it (its options, then the
/// environment, then its default). `ni-prove --protocol v2` sets it once; nothing else does.
static PROCESS: std::sync::OnceLock<Bound> = std::sync::OnceLock::new();

/// Set the process's bound (once).
pub fn set_process_bound(b: Bound) -> Result<(), String> {
    PROCESS.set(b).map_err(|_| "the GKR bound is set once per process".to_string())
}

/// The bound the environment asks for: `BITZ_GKR_MAX_LOG` (a number) before
/// `BITZ_MEM_TARGET_GIB` (a positive number of GiB, or `auto`, or `off`); `None` when neither is set.
pub fn bound_from_env() -> Result<Option<Bound>, String> {
    if let Ok(v) = std::env::var("BITZ_GKR_MAX_LOG") {
        return v.parse().map(|b| Some(Bound::MaxLog(b))).map_err(|_| format!("BITZ_GKR_MAX_LOG={v}: not a number"));
    }
    match std::env::var("BITZ_MEM_TARGET_GIB") {
        Ok(v) => parse_target(&v, &format!("BITZ_MEM_TARGET_GIB={v}")).map(Some),
        Err(_) => Ok(None),
    }
}

/// A memory target as `--mem-target-gib` and `BITZ_MEM_TARGET_GIB` take it: `auto`,
/// `off` ([`Bound::Default`]) or a positive number of GiB. `from` names it in the messages.
pub fn parse_target(v: &str, from: &str) -> Result<Bound, String> {
    match v {
        "auto" => Ok(Bound::Auto),
        "off" => Ok(Bound::Default),
        _ => v
            .parse::<f64>()
            .ok()
            .filter(|g| g.is_finite() && *g > 0.0)
            .map(|g| Bound::TargetGib(g, from.to_string()))
            .ok_or_else(|| format!("{from}: not a positive number of GiB, auto or off")),
    }
}

/// The memory this process may use, in bytes, and where the figure comes from: the lowest of the
/// cgroup v2 `memory.max` of this process's cgroup and its ancestors, the cgroup v1
/// `memory.limit_in_bytes`, and `MemTotal` of `/proc/meminfo`. `None` where none can be read (not
/// Linux). Read once per process.
pub fn memory_limit() -> Option<(u64, String)> {
    static LIMIT: std::sync::OnceLock<Option<(u64, String)>> = std::sync::OnceLock::new();
    LIMIT.get_or_init(read_memory_limit).clone()
}

fn read_memory_limit() -> Option<(u64, String)> {
    let num = |p: &str| -> Option<u64> { std::fs::read_to_string(p).ok()?.trim().parse::<u64>().ok().filter(|v| *v > 0 && *v < (1u64 << 62)) };
    let mut best: Option<(u64, String)> = None;
    let mut take = |v: Option<u64>, what: String| {
        if let Some(v) = v {
            if best.as_ref().is_none_or(|(b, _)| v < *b) {
                best = Some((v, what));
            }
        }
    };
    if let Ok(cg) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in cg.lines() {
            if let Some(path) = line.strip_prefix("0::") {
                // cgroup v2: this cgroup and every ancestor up to the root of the mount.
                let mut p = std::path::PathBuf::from(format!("/sys/fs/cgroup{}", path.trim_end_matches('/')));
                loop {
                    let f = p.join("memory.max");
                    take(num(&f.to_string_lossy()), format!("cgroup {}", f.display()));
                    if p.as_os_str() == "/sys/fs/cgroup" || !p.pop() || !p.starts_with("/sys/fs/cgroup") {
                        break;
                    }
                }
            } else if let Some((_, path)) = line.split_once(":memory:") {
                for f in [format!("/sys/fs/cgroup/memory{}/memory.limit_in_bytes", path.trim_end_matches('/')), "/sys/fs/cgroup/memory/memory.limit_in_bytes".to_string()] {
                    take(num(&f), format!("cgroup {f}"));
                }
            }
        }
    }
    if let Ok(mi) = std::fs::read_to_string("/proc/meminfo") {
        let kb = mi.lines().find_map(|l| l.strip_prefix("MemTotal:")).and_then(|r| r.trim().trim_end_matches("kB").trim().parse::<u64>().ok());
        take(kb.map(|k| k * 1024), "MemTotal of /proc/meminfo".to_string());
    }
    best
}

/// The bound a [`Bound`] gives for `(r₁, r₂)`, with the stderr line of a memory target
/// and of an automatic bound below `n′`.
pub fn bound_max_log(b: &Bound, r1: usize, r2: usize) -> usize {
    let d = default_max_log(r1, r2);
    let (gib, from) = match b {
        Bound::Default => return d,
        Bound::MaxLog(m) => return *m,
        Bound::TargetGib(g, from) => (*g, from.clone()),
        Bound::Auto => match memory_limit() {
            None => return d,
            Some((lim, what)) => {
                let g = AUTO_FRACTION * lim as f64 / (1u64 << 30) as f64;
                // The automatic bound is quiet when it keeps n′ (the usual case).
                if max_log_for_target(r1, r2, (g * (1u64 << 30) as f64) as u64).0 >= d {
                    return d;
                }
                (g, format!("the automatic memory target {AUTO_FRACTION} × {:.1} GiB ({what})", lim as f64 / (1u64 << 30) as f64))
            }
        },
    };
    let (ml, fits) = max_log_for_target(r1, r2, (gib * (1u64 << 30) as f64) as u64);
    let g = |b: usize| stage_bytes(r1, r2, b) as f64 / (1u64 << 30) as f64;
    // The stages after GKR are not in the rule (the bound does not move them): measured at
    // ℓ = 2^34, about 3.5·ℓ/8 bytes with `typed::prove_lean` and 5·ℓ/8 with `typed::prove`
    // or v1's prover, the packed vector included.
    let u = (1u64 << (r1 + r2).saturating_sub(3)) as f64 / (1u64 << 30) as f64;
    eprintln!(
        "bitz: GKR bound {ml} for ℓ = 2^{} (default {d}), from {from}: the opening's GKR stage is modelled at {:.2} GiB{} (at bound {d}: {:.2} GiB); its later stages hold about {:.2} GiB (lean) or {:.2} GiB at any bound",
        r1 + r2,
        g(ml),
        if fits { "" } else { ", ABOVE the target: this is the lowest bound the rule takes" },
        g(d),
        3.5 * u,
        5.0 * u,
    );
    ml
}

/// The memory bound [`prove`] uses: the process's ([`set_process_bound`]; `ni-prove --protocol
/// v2` sets one, default [`Bound::Auto`]); else `BITZ_GKR_MAX_LOG` if set (a prover-side setting:
/// the proof does not depend on it); else the bound that the memory target `BITZ_MEM_TARGET_GIB`
/// gives ([`max_log_for_target`]), which is printed on stderr; else
/// [`default_max_log`] (the library's default). A bad value in the environment is a panic.
pub fn max_log(r1: usize, r2: usize) -> usize {
    if let Some(b) = PROCESS.get() {
        return bound_max_log(b, r1, r2);
    }
    match bound_from_env() {
        Ok(Some(b)) => bound_max_log(&b, r1, r2),
        Ok(None) => default_max_log(r1, r2),
        Err(e) => panic!("{e}"),
    }
}

/// The large structures of an opening while GKR runs with bound `max_log` (bytes;
/// a model of the stage): the packed vector `t′` that the caller
/// holds (`ℓ/8`), the bits by bytes ([`Bytes`], `ℓ/8`), the byte tables ([`luts`], 512 B per row),
/// `y`, and the tables: the stored layers, `2^{top + r₂ + 1}` elements that are all alive when
/// the first layer starts, or, once they are consumed, a streamed layer's two bound tables of
/// `2^{max_log}` elements and their `eq` table of half that. With `U = ℓ/8` bytes this is about
/// `6·U` at the default bound `n′`, `4·U` at `n′ − 1` and `3·U` at `n′ − 2`, plus the byte tables.
pub fn stage_bytes(r1: usize, r2: usize, max_log: usize) -> u64 {
    let k = 16u64; // bytes per element of K
    let u = 1u64 << (r1 + r2).saturating_sub(3);
    let fixed = 2 * u + ((1u64 << r1).div_ceil(8)) * 256 * k + (k << r1);
    let top = if max_log + 1 >= r2 { r1.min(max_log + 1 - r2) } else { 0 };
    let stored = if top > 0 { k << (top + r2 + 1) } else { 0 };
    // A streamed layer (one with i + r₂ > max_log) binds down to 2^{max_log} entries per table.
    let streamed = if r1 > 0 && r1 - 1 + r2 > max_log { (2 * k + k / 2) << max_log } else { 0 };
    // A stored layer's own eq table is half one of its two tables; the largest stored layer is
    // proved last, when the smaller ones are freed.
    let last_stored = if top > 0 { (2 * k + k / 2) << (top - 1 + r2) } else { 0 };
    fixed + stored.max(streamed).max(last_stored)
}

/// The bound for a memory target: the largest of `n′`, `n′ − 1`, `n′ − 2`
/// (never below `r₂`, as in [`default_max_log`]) whose [`stage_bytes`] is at most `target` bytes,
/// and whether one fits; when none does, the lowest of the three. Lower bounds are not taken: at
/// `n′ − 2` the tables are down to `ℓ/8` bytes, the opening's later stages (the ring switch's
/// vectors of `2^{n′}` elements) hold more than GKR does, and each unit costs 12–18% of GKR's time
/// (measured).
pub fn max_log_for_target(r1: usize, r2: usize, target: u64) -> (usize, bool) {
    let d = default_max_log(r1, r2);
    let lowest = d.saturating_sub(2).max(r2).min(d);
    for ml in (lowest..=d).rev() {
        if stage_bytes(r1, r2, ml) <= target {
            return (ml, true);
        }
    }
    (lowest, false)
}

/// The bound the last [`prove`] in this process used (0 before any), for the bench binaries' reports.
pub fn last_max_log() -> usize {
    LAST_MAX_LOG.load(std::sync::atomic::Ordering::Relaxed)
}

/// The prover. `lambda` has `ℓ₁ = 2^{r₁}` entries; `g` holds `ℓ₁·2^{r₂}` bits, packed.
pub fn prove(lambda: &[u128], g: &[K], r2: usize, tr: &mut Transcript) -> (Proof, Output) {
    let ml = max_log(lambda.len().trailing_zeros() as usize, r2);
    LAST_MAX_LOG.store(ml, std::sync::atomic::Ordering::Relaxed);
    prove_with(lambda, g, r2, tr, ml)
}

/// The bits group by group (not column by column): byte `grp·ℓ₂ + col` holds rows
/// `8·grp … 8·grp + 7` of column `col`, row `8·grp + k` at bit `k` (rows past `ℓ₁` are 0). For a
/// fixed group the columns are consecutive, so a sweep over the columns reads sequentially.
struct Bytes {
    l2: usize,
    data: Vec<u8>,
}

/// The transpose of an 8×8 bit matrix held in a `u64` (byte `i`, bit `j` ↔ byte `j`, bit `i`).
fn transpose8(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

impl Bytes {
    fn new(g: &[K], l1: usize, l2: usize) -> Self {
        let (groups, wpr) = (l1.div_ceil(8), l2 / 128);
        let mut data = vec_huge::<u8>(groups * l2);
        let (_, spare) = split_spare(&mut data, groups * l2);
        spare.par_chunks_mut(l2).enumerate().for_each(|(grp, out)| {
            let rows: [Option<&[K]>; 8] = std::array::from_fn(|k| {
                let row = 8 * grp + k;
                (row < l1).then(|| &g[row * wpr..(row + 1) * wpr])
            });
            for w in 0..wpr {
                let x: [u128; 8] = std::array::from_fn(|k| rows[k].map_or(0, |r| r[w].0));
                for h in 0..16 {
                    // Byte k of z: columns 128w + 8h … + 7 of row 8·grp + k.
                    let z = (0..8).fold(0u64, |z, k| z | (((x[k] >> (8 * h)) as u64 & 0xff) << (8 * k)));
                    for (c, b) in transpose8(z).to_le_bytes().into_iter().enumerate() {
                        out[128 * w + 8 * h + c].write(b);
                    }
                }
            }
        });
        // SAFETY: every group's chunk of `ℓ₂` bytes was written in full.
        unsafe { data.set_len(groups * l2) };
        Bytes { l2, data }
    }

    fn byte(&self, col: usize, grp: usize) -> usize {
        self.data[grp * self.l2 + col] as usize
    }

    /// The bytes of one group, column by column.
    fn group(&self, grp: usize) -> &[u8] {
        &self.data[grp * self.l2..(grp + 1) * self.l2]
    }
}

/// `lut[grp][s] = Π_{k ∈ s} y_{8·grp + k}`: the product of a group's images selected by a byte.
fn luts(y: &[K]) -> Vec<[K; 256]> {
    y.par_chunks(8)
        .map(|ys| {
            let mut t = [K::ONE; 256];
            for (k, yk) in ys.iter().enumerate() {
                let half = 1usize << k;
                for m in 0..half {
                    t[half + m] = t[m] * *yk;
                }
            }
            t
        })
        .collect()
}

/// Every entry of every layer, computed from the bits on demand.
struct Leaves {
    cb: Bytes,
    lut: Vec<[K; 256]>,
    r1: usize,
}

impl Leaves {
    /// `L_lvl[m]`, `m = b + 2^lvl·c`: the product over rows `b·2^d … (b+1)·2^d − 1` of column `c`
    /// (`d = r₁ − lvl`) of `y_row` where the bit is 1.
    fn entry(&self, lvl: usize, m: usize) -> K {
        let d = self.r1 - lvl;
        let (b, c) = (m & ((1 << lvl) - 1), m >> lvl);
        if d >= 3 {
            let g0 = b << (d - 3);
            (g0..g0 + (1 << (d - 3))).fold(K::ONE, |acc, grp| acc * self.lut[grp][self.cb.byte(c, grp)])
        } else {
            let row0 = b << d;
            let (grp, o) = (row0 >> 3, row0 & 7);
            let mask = ((1usize << (1 << d)) - 1) << o;
            self.lut[grp][self.cb.byte(c, grp) & mask]
        }
    }
}

/// The evaluations at `Z = 0, 1, 2, 3` of round `j` of the layer sum-check
/// `Σ_m T0[m]·T1[m]·eq(m, α)` over `n` variables, `T0[m] = L[2m]` and `T1[m] = L[2m+1]` given by
/// `entry`, after binding `r = (r_0 … r_{j−1})`; `pref = Π_{i<j} eq(r_i, α_i)`. Nothing of size
/// `2^n` is stored: the bound entries are recomputed from the bits, and `eq` over the remaining
/// variables is a product of two half-size tables.
fn stream_round(n: usize, r: &[K], alpha: &[K], pref: K, entry: &(dyn Fn(usize) -> K + Sync)) -> [K; 4] {
    let j = r.len();
    let eq_r = eq_table(r);
    let rest = n - j - 1;
    let h = rest / 2;
    let (lo, hi) = (eq_table(&alpha[j + 1..j + 1 + h]), eq_table(&alpha[j + 1 + h..n]));
    let lo_mask = (1usize << h) - 1;
    let pts = [K(0), K(1), K(2), K(3)];
    let sums = (0..1usize << rest)
        .into_par_iter()
        .fold(
            || [K::ZERO; 4],
            |mut acc, mp| {
                let mut a = [K::ZERO; 2];
                let mut b = [K::ZERO; 2];
                for z in 0..2 {
                    let base = (z << j) + (mp << (j + 1));
                    for (u, e) in eq_r.iter().enumerate() {
                        let m = base + u;
                        a[z] += *e * entry(2 * m);
                        b[z] += *e * entry(2 * m + 1);
                    }
                }
                let er = lo[mp & lo_mask] * hi[mp >> h];
                for (zi, zp) in pts.iter().enumerate() {
                    let t0 = a[0] + *zp * (a[0] + a[1]);
                    let t1 = b[0] + *zp * (b[0] + b[1]);
                    acc[zi] += t0 * t1 * er;
                }
                acc
            },
        )
        .reduce(|| [K::ZERO; 4], |x, y| [x[0] + y[0], x[1] + y[1], x[2] + y[2], x[3] + y[3]]);
    let mut out = [K::ZERO; 4];
    for (zi, zp) in pts.iter().enumerate() {
        out[zi] = sums[zi] * pref * (K::ONE + *zp + alpha[j]);
    }
    out
}

/// The tables of layer `i` bound at the first `k = r.len()` variables, entry by entry from the
/// bits: `T_odd[mp] = Σ_u eq_r[u]·L_{i+1}[2(u + mp·2^k) + odd]`, `mp < 2^{n−k}`. The reference for
/// [`Leaves::bound_tables`], and the path when `k > i`.
fn bound_direct(leaves: &Leaves, i: usize, k: usize, r2: usize, r: &[K]) -> (Vec<K>, Vec<K>) {
    let n = i + r2;
    let eq_r = eq_table(r);
    let entry = |m: usize| leaves.entry(i + 1, m);
    let bound = |odd: usize| -> Vec<K> {
        (0..1usize << (n - k))
            .into_par_iter()
            .map(|mp| eq_r.iter().enumerate().fold(K::ZERO, |acc, (u, e)| acc + *e * entry(2 * (u + (mp << k)) + odd)))
            .collect()
    };
    (bound(0), bound(1))
}

/// The sum-check of layer `i` (claim on `L_i`, over `L_{i+1}`'s halves). Its first rounds stream
/// while the tables would exceed `2^max_log` elements; the rest run on materialized tables:
/// `stored` (Part F) when the layer has no streamed round, else bound from the bits.
/// Returns the round polynomials, the challenges and `(a₀, a₁)`.
fn prove_layer(
    leaves: &Leaves,
    i: usize,
    r2: usize,
    alpha: &[K],
    tr: &mut Transcript,
    max_log: usize,
    stored: Option<(Vec<K>, Vec<K>)>,
) -> (Vec<Vec<K>>, Vec<K>, K, K) {
    let n = i + r2;
    let label = format!("gkr/{i}/sc");
    let entry = |m: usize| leaves.entry(i + 1, m);
    let k = n.saturating_sub(max_log);
    assert!(stored.is_none() || k == 0, "gkr: stored tables for a streamed layer");
    let (mut polys, mut r) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let mut pref = K::ONE;
    let sp = timing::span_with(|| format!("gkr/L{i:02}/1_stream_{k}"));
    for j in 0..k {
        // Rounds that bind row variables (j < i) run in cache order from byte tables; the
        // others, which only small memory bounds reach, entry by entry.
        let coeffs = if j < i {
            leaves.round_coeffs(i, j, r2, &r, alpha, pref)
        } else {
            sumcheck::interpolate(&stream_round(n, &r, alpha, pref, &entry))
        };
        tr.absorb(&format!("{label}/{j}"), &sumcheck::coeff_bytes(&coeffs));
        let rj = K(tr.challenge_k(&format!("{label}/{j}/r")));
        pref *= K::ONE + rj + alpha[j];
        r.push(rj);
        polys.push(coeffs);
    }
    drop(sp);
    // Materialize the tables bound at r (2^{n−k} entries each) and finish. When k ≤ i they are
    // row-major, index c + ℓ₂·bh over the 2^{i−k} unbound row values bh (`bound_tables`,
    // `stored_layers`), and the i − k row variables are bound by pairing rows before the r₂
    // column variables; when k > i (only memory bounds below r₂) they hold the column values
    // left, in order. Either way the binding order is α[k..n]. Gruen's factoring.
    let sp = timing::span_with(|| format!("gkr/L{i:02}/2_bound"));
    let (mut t0, mut t1) = match stored {
        Some(t) => t,
        None if k <= i => leaves.bound_tables(i, k, r2, &r),
        None => bound_direct(leaves, i, k, r2, &r),
    };
    drop(sp);
    let w = if k <= i { 1 << r2 } else { t0.len() };
    let sp = timing::span_with(|| format!("gkr/L{i:02}/3_eq"));
    let e = sumcheck::eq_rounds_table(&alpha[k..n], w, t0.len());
    drop(sp);
    let _sp = timing::span_with(|| format!("gkr/L{i:02}/4_rounds"));
    let (rounds, ch) = sumcheck::prove_eq_rounds(&mut t0, &mut t1, e, w, &alpha[k..n], pref, tr, &label, k);
    polys.extend(rounds.polys);
    r.extend(ch);
    (polys, r, t0[0], t1[0])
}

/// The materialized part of [`prove_layer`], the reference way: the generic sum-check on `T0`, `T1` and
/// `pref·eq` (24 products per pair). The reference for `prove_eq_rounds` in `gkr::tests`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn materialized_rounds_generic(
    t0: Vec<K>,
    t1: Vec<K>,
    i: usize,
    k: usize,
    r2: usize,
    alpha: &[K],
    pref: K,
    tr: &mut Transcript,
) -> (Vec<Vec<K>>, Vec<K>, K, K) {
    let n = i + r2;
    let label = format!("gkr/{i}/sc");
    let rows_log = i.saturating_sub(k);
    let eq = if k <= i {
        let point: Vec<K> = alpha[i..n].iter().chain(&alpha[k..i]).copied().collect();
        crate::util::eq_table_scaled(&point, pref)
    } else {
        crate::util::eq_table_scaled(&alpha[k..n], pref)
    };
    let mut tables = vec![t0, t1, eq];
    let (rows, rch) = sumcheck::prove_row_rounds_from(&mut tables, 1 << r2, rows_log, tr, &label, k);
    let (cols, cch) = sumcheck::prove_rounds_from(&mut tables, n - k - rows_log, 0, tr, &label, k + rows_log);
    let polys = rows.polys.into_iter().chain(cols.polys).collect();
    let r = rch.into_iter().chain(cch).collect();
    (polys, r, tables[0][0], tables[1][0])
}

/// The prover with a memory bound: no table of more than `2^max_log` elements of `K`.
pub fn prove_with(lambda: &[u128], g: &[K], r2: usize, tr: &mut Transcript, max_log: usize) -> (Proof, Output) {
    let r1 = lambda.len().trailing_zeros() as usize;
    if r1 == 0 || r2 < 7 {
        return prove_direct(lambda, g, r2, tr);
    }
    let sp = timing::span("gkr/0_y_values");
    let y = y_values(lambda);
    drop(sp);
    let sp = timing::span("gkr/1_colbytes");
    let cb = Bytes::new(g, lambda.len(), 1 << r2);
    drop(sp);
    let sp = timing::span("gkr/2_luts");
    let lut = luts(&y);
    drop(sp);
    let leaves = Leaves { cb, lut, r1 };
    // Part F: the layers with no streamed round (n = i + r₂ ≤ max_log) get their tables from
    // memory, built once: the largest from the bits, the others by pairwise products.
    let top = if max_log + 1 >= r2 { r1.min(max_log + 1 - r2) } else { 0 };
    let sp = timing::span("gkr/3_stored_layers");
    let mut stored = leaves.stored_layers(top, r2);
    drop(sp);
    let mut alpha = draw_alpha0(tr, r2);
    let mut claim_layers = Vec::with_capacity(r1);
    let mut c = K::ZERO;
    for i in 0..r1 {
        let st = if i < top { stored[i].take() } else { None };
        let (polys, ch, a0, a1) = prove_layer(&leaves, i, r2, &alpha, tr, max_log, st);
        tr.absorb(&format!("gkr/{i}/a"), &ab_bytes(a0, a1));
        let beta = K(tr.challenge_k(&format!("gkr/{i}/beta")));
        alpha = std::iter::once(beta).chain(ch).collect();
        c = a0 + beta * (a0 + a1);
        claim_layers.push(Layer { rounds: polys, a0, a1 });
    }
    let alpha_col = alpha.split_off(r1);
    (Proof { layers: claim_layers }, Output { alpha_row: alpha, alpha_col, theta_lin: c + K::ONE, y })
}

/// The direct prover: every layer in memory (`ℓ` elements of `K` at the bottom). The reference
/// for `prove_with`, which must give the same proof.
pub fn prove_direct(lambda: &[u128], g: &[K], r2: usize, tr: &mut Transcript) -> (Proof, Output) {
    let r1 = lambda.len().trailing_zeros() as usize;
    let y = y_values(lambda);
    let ls = layers(&y, g, r2);
    let mut alpha = draw_alpha0(tr, r2);
    let mut claim_layers = Vec::with_capacity(r1);
    let mut c = K::ZERO;
    for i in 0..r1 {
        let next = &ls[r1 - i - 1]; // L_{i+1}
        let t0: Vec<K> = next.iter().step_by(2).copied().collect();
        let t1: Vec<K> = next.iter().skip(1).step_by(2).copied().collect();
        let out = sumcheck::prove(vec![t0, t1, eq_table(&alpha)], tr, &format!("gkr/{i}/sc"));
        let (a0, a1) = (out.finals[0], out.finals[1]);
        tr.absorb(&format!("gkr/{i}/a"), &ab_bytes(a0, a1));
        let beta = K(tr.challenge_k(&format!("gkr/{i}/beta")));
        alpha = std::iter::once(beta).chain(out.challenges).collect();
        c = a0 + beta * (a0 + a1);
        claim_layers.push(Layer { rounds: out.polys, a0, a1 });
    }
    if r1 == 0 {
        c = dot(&ls[0], &eq_table(&alpha));
    }
    let alpha_col = alpha.split_off(r1);
    (Proof { layers: claim_layers }, Output { alpha_row: alpha, alpha_col, theta_lin: c + K::ONE, y })
}

/// The verifier, given `λ` (`ℓ₁ = 2^{r₁}` entries) and the prover's column sums `μ_col`
/// (`ℓ₂ = 2^{r₂}` of them; their range check is Round 2's).
pub fn verify(lambda: &[u128], mu_col: &[u128], proof: &Proof, tr: &mut Transcript) -> Result<Output, String> {
    if !lambda.len().is_power_of_two() || !mu_col.len().is_power_of_two() {
        return Err("gkr: ℓ₁ and ℓ₂ must be powers of two".into());
    }
    let (r1, r2) = (lambda.len().trailing_zeros() as usize, mu_col.len().trailing_zeros() as usize);
    if proof.layers.len() != r1 {
        return Err(format!("gkr: {} layers, expected {r1}", proof.layers.len()));
    }
    let y = y_values(lambda);
    let d: Vec<K> = mu_col.par_iter().map(|m| zeta_pow(*m)).collect();
    let mut alpha = draw_alpha0(tr, r2);
    let mut c = dot(&d, &eq_table(&alpha));
    for (i, layer) in proof.layers.iter().enumerate() {
        let (rbc, v) = sumcheck::verify(i + r2, 3, c, &layer.rounds, tr, &format!("gkr/{i}/sc"))
            .map_err(|e| format!("gkr: {e}"))?;
        tr.absorb(&format!("gkr/{i}/a"), &ab_bytes(layer.a0, layer.a1));
        if v != layer.a0 * layer.a1 * eq_point(&rbc, &alpha) {
            return Err(format!("gkr: layer {i}: v ≠ a₀·a₁·eq((r_b, r_c), α)"));
        }
        let beta = K(tr.challenge_k(&format!("gkr/{i}/beta")));
        alpha = std::iter::once(beta).chain(rbc).collect();
        c = layer.a0 + beta * (layer.a0 + layer.a1);
    }
    let alpha_col = alpha.split_off(r1);
    Ok(Output { alpha_row: alpha, alpha_col, theta_lin: c + K::ONE, y })
}

#[cfg(test)]
mod tests;
