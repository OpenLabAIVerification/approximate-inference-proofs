//! Protocol v2's typed encoding and its BitZ opening (docs/PROTOCOL.md §5.1–§5.3, §5.10,
//! §5.11).
//!
//! **One oracle** (`θ`, the weights, or `w`, the activations) holds `n_⋆ = 2^k` values `f[x]` of
//! one exact width `b`; the first `n^used` positions are the variables. Each is committed as
//! `f⁺ = f + 2^{b−1} ∈ [0, 2^b)`.
//!
//! **Shape** (docs/PROTOCOL.md §5.1.2), from `(b, n^used, θ_split)`: `L₀ = ⌈log(n^used·b)⌉`,
//! `r₁ = ⌈θ_split·L₀⌉ − 1`, `ℓ₁ = 2^{r₁}`, `c = ⌈n^used/ℓ₁⌉` used slots,
//! `r₂ = max(7, ⌈log(c·b)⌉)`, `L = r₁ + r₂`.
//!
//! **Bit matrix** (rows on the **low** bits of the index): `x = row + ℓ₁·j`, and
//! `H[row][j·b + t] = bit t of f⁺[row + ℓ₁·j]` for `j < c`, `t < b`; `H[row][col] = 0` for
//! `col ≥ c·b`. Slots `j ≥ c` are empty: they hold no bit, and the assignment is `0` there. At the
//! unused positions of used slots, `[n^used, c·ℓ₁)`, `f = 0`, so `f⁺ = 2^{b−1}` (docs/PROTOCOL.md §5.1.1). The vector
//! `g[row·ℓ₂ + col] = H[row][col]` is packed 128 bits to an element of `K` as in v1 (docs/PROTOCOL.md §5.1.3), so a row
//! of `H` is `ℓ₂/128` consecutive words and everything after the bit matrix is v1's.
//!
//! **Claim** `(q, μ, ρ)`, `ρ ∈ F_q^k` (docs/PROTOCOL.md §5.3): `μ = D^{−1}·Σ_{x<c·ℓ₁} f⁺[x]·eq(ρ, x) (mod q)`,
//! with `D = 2^F` the oracle's grid. The tensor split takes the low `r₁` coordinates of `ρ` for the
//! rows: `u1[row] = eq(ρ_row, row)`, `u2[j·b + t] = eq(ρ_slot, j)·D^{−1}·2^t` for `j < c`, `t < b`,
//! and `u2[col] = 0` for `col ≥ c·b`. Then `μ = Σ u1[row]·u2[col]·H[row][col]`, and Rounds 1–2,
//! GKR, the preliminary sum-check, the ring switch and Ligerito run unchanged (docs/PROTOCOL.md §5.4 on), with
//! this opening's `ℓ₁, ℓ₂, L` and every label prefixed `th/` or `w/` (docs/PROTOCOL.md §6.2).

use gf128::Gf128 as K;
use merkle::Digest;
use ntt::Twiddles;
use rayon::prelude::*;
use rug::Integer;
use transcript::Transcript;
use transcript::encode::int_bytes;

use crate::fq::Fq;
use crate::params::{self, BudgetRow};
use crate::pcs::{self, Proof};
use crate::{gkr, ligerito, ringswitch, timing};

pub mod scratch;
pub mod store;

/// Which of v2's two oracles an opening is for. It names the oracle in the parameter bytes and
/// gives the label prefix (docs/PROTOCOL.md §6.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Oracle {
    /// The weights, committed once per model.
    Theta,
    /// The per-run witness.
    W,
}

impl Oracle {
    pub fn name(self) -> &'static str {
        match self {
            Oracle::Theta => "theta",
            Oracle::W => "w",
        }
    }

    /// The prefix of every label of this oracle's opening: `th/` or `w/`.
    pub fn prefix(self) -> &'static str {
        match self {
            Oracle::Theta => "th/",
            Oracle::W => "w/",
        }
    }
}

/// `θ_split` as a fraction `num/den` (v1's `θ`, renamed in docs/PROTOCOL.md §5.1.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    pub num: usize,
    pub den: usize,
}

/// `θ_split = 0.6`, the default.
pub const SPLIT_06: Split = Split { num: 6, den: 10 };
/// `θ_split = 0.5`.
pub const SPLIT_05: Split = Split { num: 5, den: 10 };

impl Split {
    /// `"6/10"`, `"5/10"`, `"0.6"` or `"0.5"`.
    pub fn parse(s: &str) -> Result<Split, String> {
        match s {
            "0.6" => return Ok(SPLIT_06),
            "0.5" => return Ok(SPLIT_05),
            _ => {}
        }
        let (n, d) = s.split_once('/').ok_or_else(|| format!("θ_split {s}: expected num/den"))?;
        let sp = Split { num: n.parse().map_err(|e| format!("{e}"))?, den: d.parse().map_err(|e| format!("{e}"))? };
        if sp.num == 0 || sp.num >= sp.den {
            return Err(format!("θ_split {s} must lie in (0, 1)"));
        }
        Ok(sp)
    }

    /// As in the parameter bytes: `6/10`.
    pub fn text(self) -> String {
        format!("{}/{}", self.num, self.den)
    }
}

/// `⌈log₂ x⌉` for `x ≥ 1`.
pub fn ceil_log2(x: u128) -> usize {
    if x <= 1 { 0 } else { (128 - (x - 1).leading_zeros()) as usize }
}

/// The parameters of one typed oracle and its opening.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Params {
    pub oracle: Oracle,
    /// The exact width `b_⋆` (no power of two).
    pub b: u32,
    /// `n_⋆^used`: the variables sit at `x < n_used`.
    pub n_used: u64,
    /// `n_⋆ = 2^k`, the block of `z` the oracle fills.
    pub k: usize,
    /// `F_⋆`: the grid `D_⋆ = 2^F` (`D_x` for `w`, `D_θ` for `θ`). Only the claim uses it.
    pub f_bits: u32,
    pub split: Split,
    pub r1: usize,
    pub r2: usize,
    /// The number of used slots.
    pub c: u64,
    /// `L = r₁ + r₂`.
    pub l: usize,
    pub n_prime: usize,
    /// `P′` = the primes in `[2^{a−1}, 2^a)`, `a = 128 − r₁`.
    pub a: u32,
    /// Round-1 grinding bits, `max(0, r₁ − 18)`.
    pub grind1: u32,
    pub lig: ligerito::Params,
}

impl Params {
    /// The shape of docs/PROTOCOL.md §5.1.2 and the checks of §3.11 that concern one opening: `1 ≤ b ≤ 128`,
    /// `1 ≤ n_used ≤ n_⋆`, `ℓ ≤ 2^64`, `ℓ₁ ≥ 2` (`r₁ ≥ 1`), `ℓ₁ ≤ n_⋆`, `r₂ ≥ 7` (by
    /// construction), and every Ligerito block `N_i ≤ 2^28` or ground (the budget shows it).
    pub fn new(oracle: Oracle, b: u32, n_used: u64, k: usize, f_bits: u32, split: Split) -> Result<Self, String> {
        if b == 0 || b > 128 {
            return Err(format!("assert_parameters: 1 ≤ b ≤ 128 fails (b = {b})"));
        }
        if k > 63 || n_used == 0 || n_used > 1u64 << k {
            return Err(format!("assert_parameters: 1 ≤ n_used = {n_used} ≤ n = 2^{k} fails"));
        }
        if split.num == 0 || split.num >= split.den {
            return Err("assert_parameters: θ_split must lie in (0, 1)".into());
        }
        if f_bits > 127 {
            return Err(format!("assert_parameters: F = {f_bits} > 127"));
        }
        let l0 = ceil_log2(n_used as u128 * b as u128);
        let r1 = (split.num * l0).div_ceil(split.den);
        if r1 < 2 {
            return Err(format!("assert_parameters: r₁ = ⌈θ_split·L₀⌉ − 1 ≥ 1 fails (L₀ = {l0})"));
        }
        let r1 = r1 - 1;
        if r1 > k {
            return Err(format!("assert_parameters: ℓ₁ = 2^{r1} ≤ n = 2^{k} fails"));
        }
        let c = n_used.div_ceil(1u64 << r1);
        let r2 = ceil_log2(c as u128 * b as u128).max(7);
        let l = r1 + r2;
        if l > 64 {
            return Err(format!("assert_parameters: ℓ = 2^{l} ≤ 2^64 fails"));
        }
        let n_prime = l - 7;
        let lig = ligerito::Params::compact_shape(n_prime);
        Ok(Params {
            oracle,
            b,
            n_used,
            k,
            f_bits,
            split,
            r1,
            r2,
            c,
            l,
            n_prime,
            a: 128 - r1 as u32,
            grind1: r1.saturating_sub(18) as u32,
            lig,
        })
    }

    /// The dummy weight oracle (docs/PROTOCOL.md §3.9) for an instance with no model parameter:
    /// 4096 values, all `0`, `b_θ = 8`, `D_θ = D_x` (`F_θ = F_x`), so `k_θ = 12` and `L = 15`.
    pub fn dummy_theta(f_x: u32, split: Split) -> Result<Self, String> {
        let p = Params::new(Oracle::Theta, DUMMY_B, DUMMY_N, DUMMY_K, f_x, split)?;
        p.check_dummy()?;
        Ok(p)
    }

    /// A dummy weight oracle must have `b_θ ≤ F_θ + 25`, so that `r_0 = 24`
    /// (`R_θ = 2^{b_θ−1−F_θ} ≤ 2^24`; docs/PROTOCOL.md §3.9). The loader's `assert_parameters()` calls this for every dummy.
    pub fn check_dummy(&self) -> Result<(), String> {
        if self.oracle != Oracle::Theta {
            return Err("assert_parameters: a dummy oracle is a weight oracle".into());
        }
        if self.b > self.f_bits + 25 {
            return Err(format!(
                "assert_parameters: dummy weight oracle with b_θ = {} > F_θ + 25 = {} (r_0 = 24 needs it; docs/PROTOCOL.md §3.9)",
                self.b,
                self.f_bits + 25
            ));
        }
        Ok(())
    }

    /// Replace Ligerito's shape (any shape meeting docs/PROTOCOL.md §5.9's constraints is sound).
    pub fn with_ligerito(mut self, levels: Vec<(usize, usize)>) -> Result<Self, String> {
        self.lig = ligerito::Params::new(self.n_prime, levels)?;
        self.lig.check(self.n_prime)?;
        Ok(self)
    }

    pub fn l1(&self) -> usize {
        1 << self.r1
    }

    pub fn l2(&self) -> usize {
        1 << self.r2
    }

    /// `c·ℓ₁`: the positions that are encoded (used slots).
    pub fn used_len(&self) -> usize {
        self.c as usize * self.l1()
    }

    /// `log₂ R_⋆ = b − 1 − F` (docs/PROTOCOL.md §3.11: `R_⋆ = 2^{b−1−F}` bounds the oracle's values).
    pub fn log_r(&self) -> i64 {
        self.b as i64 - 1 - self.f_bits as i64
    }

    /// v1's parameter type with this opening's `ℓ₁, ℓ₂, L, n′, a`, grinding and Ligerito shape:
    /// the fields that v1's Rounds 1–2 (`pcs::round1_sum`, `pcs::column_sums`) and its error
    /// budget read. `b̄` and `k_w` are filled in but meaningless here; no v1 function that reads
    /// them is called with it.
    fn core(&self) -> params::Params {
        params::Params {
            b: self.b,
            b_bar: self.b.next_power_of_two(),
            k_w: self.k,
            l: self.l,
            r1: self.r1,
            r2: self.r2,
            n_prime: self.n_prime,
            a: self.a,
            grind1: self.grind1,
            lig: self.lig.clone(),
        }
    }

    /// The BitZ block of `serialize(params)` (docs/PROTOCOL.md §6.1), each field framed by its `u32`
    /// little-endian length: `bitz-v2`, `oracle=<theta|w>`, `field=gf2^128-ghash`, `zeta=x`,
    /// `b=`, `n_used=`, `theta_split=6/10`, `r1=`, `r2=`, `c=`, `grind1=`, `rate=1/4`, then per
    /// Ligerito level `lig<i>=c<c_i>,k<k_i>,t<t_i>,grind<bits>`.
    pub fn bytes(&self) -> Vec<u8> {
        let fields = self.fields();
        let mut out = Vec::new();
        for f in fields {
            out.extend_from_slice(&(f.len() as u32).to_le_bytes());
            out.extend_from_slice(f.as_bytes());
        }
        out
    }

    /// The fields of [`Params::bytes`], unframed.
    pub fn fields(&self) -> Vec<String> {
        let mut fields: Vec<String> = vec![
            "bitz-v2".into(),
            format!("oracle={}", self.oracle.name()),
            "field=gf2^128-ghash".into(),
            "zeta=x".into(),
            format!("b={}", self.b),
            format!("n_used={}", self.n_used),
            format!("theta_split={}", self.split.text()),
            format!("r1={}", self.r1),
            format!("r2={}", self.r2),
            format!("c={}", self.c),
            format!("grind1={}", self.grind1),
            format!("rate=1/{}", 1 << ligerito::LOG_INV_RATE),
        ];
        for (i, ((c, k), t)) in self.lig.levels.iter().zip(&self.lig.queries).enumerate() {
            fields.push(format!("lig{i}=c{c},k{k},t{t},grind{}", self.lig.grind_bits(i)));
        }
        fields
    }

    /// This opening's rows of the error budget (docs/PROTOCOL.md §6.8, Appendix B): BitZ Round 1 `< (5 ln2/3)·(257 + L)·2^{r₁−127}` with
    /// `max(0, r₁ − 18)` bits of grinding, and every round after it as there. Each row is named
    /// with the oracle (`θ opening: …`, `w opening: …`).
    pub fn error_budget(&self) -> Vec<BudgetRow> {
        let tag = match self.oracle {
            Oracle::Theta => "θ opening",
            Oracle::W => "w opening",
        };
        self.core()
            .error_budget()
            .into_iter()
            .map(|mut r| {
                r.round = format!("{tag}: {}", r.round);
                r
            })
            .collect()
    }

    /// `error_budget()`'s assertion (docs/PROTOCOL.md §6.8): every row at most `2^{−100}` after grinding.
    pub fn assert_budget(&self) -> Result<(), String> {
        for r in self.error_budget() {
            if r.after_grinding() > -100.0 {
                return Err(format!("error budget: {} at 2^{:.2} after grinding", r.round, r.after_grinding()));
            }
        }
        Ok(())
    }
}

/// The dummy weight oracle's size (docs/PROTOCOL.md §3.9): 4096 values of width 8, `k_θ = 12`.
pub const DUMMY_N: u64 = 4096;
pub const DUMMY_B: u32 = 8;
pub const DUMMY_K: usize = 12;

// ---------------------------------------------------------------------------------- encoding

/// The honest prover's two aborts (docs/PROTOCOL.md §5.1.2, §6.9) on its own values `f` (the oracle's
/// block, `f.len() ≤ 2^k`; positions past the end are `0`): a value outside
/// `[−2^{b−1}, 2^{b−1})`, and a nonzero value in an empty slot (`x ≥ c·ℓ₁`). The first offending
/// position is named.
pub fn check_values<T: Copy + Into<i128> + Sync>(p: &Params, f: &[T]) -> Result<(), String> {
    if f.len() as u128 > 1u128 << p.k {
        return Err(format!("{} values for an oracle of n = 2^{}", f.len(), p.k));
    }
    let used = p.used_len();
    let (lo, hi) = (-(1i128 << (p.b - 1)), (1i128 << (p.b - 1)) - 1);
    let bad = f.par_iter().enumerate().find_first(|(x, v)| {
        let v: i128 = (**v).into();
        v < lo || v > hi || (*x >= used && v != 0)
    });
    if let Some((x, v)) = bad {
        let v: i128 = (*v).into();
        if v < lo || v > hi {
            return Err(format!("precision error: value {v} at position {x} is outside [−2^{}, 2^{}) (b = {})", p.b - 1, p.b - 1, p.b));
        }
        return Err(format!("empty slot: position {x} ≥ c·ℓ₁ = {used} holds the nonzero value {v}"));
    }
    Ok(())
}

/// `t′ = Pack(g)` from the signed values `f` (the oracle's block; positions past the end are `0`),
/// after the two aborts of [`check_values`]. `f⁺ = f + 2^{b−1}` at every position below `c·ℓ₁`.
pub fn pack_signed<T: Copy + Into<i128> + Sync>(p: &Params, f: &[T]) -> Result<Vec<K>, String> {
    check_values(p, f)?;
    let half = 1i128 << (p.b - 1);
    Ok(pack_with(p, |x| if x < f.len() { (f[x].into() + half) as u128 } else { half as u128 }))
}

/// `f⁺ = f + 2^{b−1}` for `x < c·ℓ₁`, as `u64` (needs `b ≤ 64`): the `t⁺` the weight commitment
/// keeps (docs/PROTOCOL.md §5.2: `t = 0`, so `t⁺ = 2^{b−1}`, at unused positions). The two aborts first.
pub fn offset_u64<T: Copy + Into<i128> + Sync>(p: &Params, f: &[T]) -> Result<Vec<u64>, String> {
    if p.b > 64 {
        return Err(format!("offset_u64 needs b ≤ 64 (b = {})", p.b));
    }
    check_values(p, f)?;
    let half = 1i128 << (p.b - 1);
    Ok((0..p.used_len())
        .into_par_iter()
        .map(|x| (if x < f.len() { f[x].into() + half } else { half }) as u64)
        .collect())
}

/// `t′ = Pack(g)` from stored `f⁺` (exactly `c·ℓ₁` values, each below `2^b`).
pub fn pack_plus<T: Copy + Into<u128> + Sync>(p: &Params, f_plus: &[T]) -> Result<Vec<K>, String> {
    if f_plus.len() != p.used_len() {
        return Err(format!("{} values f⁺, expected c·ℓ₁ = {}", f_plus.len(), p.used_len()));
    }
    if p.b < 128 && f_plus.par_iter().any(|v| (*v).into() >> p.b != 0) {
        return Err(format!("a value f⁺ is not below 2^{}", p.b));
    }
    Ok(pack_with(p, |x| f_plus[x].into()))
}

/// The packing itself: row `row` of `H` is the concatenation of the `b`-bit values
/// `f⁺[row + ℓ₁·j]`, `j < c`, then zeros, as `ℓ₂/128` words of `K`. Rows are written in blocks of
/// consecutive rows, so that each slot `j` reads a contiguous run of `f⁺` and the block's words stay
/// in cache.
fn pack_with<G: Fn(usize) -> u128 + Sync>(p: &Params, get: G) -> Vec<K> {
    let words = p.l2() / 128;
    let (l1, b, c) = (p.l1(), p.b as usize, p.c as usize);
    let len = l1 * words;
    // Rows per block: about 256 KiB of output.
    let rb = (16384 / words).clamp(1, l1);
    let mut out: Vec<K> = crate::util::vec_huge(len);
    out.par_extend(rayon::iter::repeat_n(K::ZERO, len));
    out.par_chunks_mut(rb * words).enumerate().for_each(|(blk, chunk)| {
        let r0 = blk * rb;
        let rows = chunk.len() / words;
        for j in 0..c {
            let (o, base) = (j * b, r0 + l1 * j);
            let (w, sh) = (o >> 7, (o & 127) as u32);
            for i in 0..rows {
                let v = get(base + i);
                let row = &mut chunk[i * words..(i + 1) * words];
                row[w].0 |= v << sh;
                if sh as usize + b > 128 {
                    row[w + 1].0 |= v >> (128 - sh);
                }
            }
        }
    });
    out
}

/// `D^{−1} = 2^{−F} mod q`.
pub fn d_inv(fq: &Fq, f_bits: u32) -> u128 {
    let half = (fq.q >> 1) + 1; // 2^{−1} mod q, for odd q
    (0..f_bits).fold(1u128, |acc, _| fq.mul(acc, half))
}

/// The tensor split (docs/PROTOCOL.md §5.3): `u1 ∈ F_q^{ℓ₁}` and `u2 ∈ F_q^{ℓ₂}`, canonical.
pub fn tensor_split(p: &Params, fq: &Fq, rho: &[u128]) -> (Vec<u128>, Vec<u128>) {
    assert_eq!(rho.len(), p.k, "ρ has k coordinates");
    let (row, slot) = rho.split_at(p.r1);
    let u1 = fq.eq_table(row);
    let e_slot = fq.eq_table(slot);
    let dinv = d_inv(fq, p.f_bits);
    let scale: Vec<u128> = (0..p.b).scan(dinv, |s, _| {
        let v = *s;
        *s = fq.add(*s, *s);
        Some(v)
    }).collect();
    let b = p.b as usize;
    let mut u2 = vec![0u128; p.l2()];
    for (j, e) in e_slot.iter().take(p.c as usize).enumerate() {
        for (t, s) in scale.iter().enumerate() {
            u2[j * b + t] = fq.mul(*e, *s);
        }
    }
    (u1, u2)
}

/// `μ = D^{−1}·Σ_{x<c·ℓ₁} f⁺[x]·eq(ρ, x) mod q`, computed by factoring `eq(ρ, x)` over rows and
/// slots: `Σ_row eq(ρ_row, row)·Σ_{j<c} eq(ρ_slot, j)·f⁺[row + ℓ₁·j]`, one product per position.
/// `get(x)` returns `f⁺[x]` for `x < c·ℓ₁`. This is `y_⋆` and `y′_⋆` of docs/PROTOCOL.md §4.3–§4.6.
pub fn claim<G: Fn(usize) -> u128 + Sync>(p: &Params, fq: &Fq, rho: &[u128], get: G) -> u128 {
    assert_eq!(rho.len(), p.k);
    let (row, slot) = rho.split_at(p.r1);
    let to_m = |v: Vec<u128>| -> Vec<u128> { v.into_iter().map(|e| fq.to_mont(e)).collect() };
    let e_row = to_m(fq.eq_table(row));
    let mut e_slot = fq.eq_table(slot);
    e_slot.truncate(p.c as usize);
    let e_slot = to_m(e_slot);
    let l1 = p.l1();
    const RB: usize = 512;
    let total = (0..l1.div_ceil(RB))
        .into_par_iter()
        .map(|blk| {
            let (r0, r1) = (blk * RB, ((blk + 1) * RB).min(l1));
            let mut acc = [0u128; RB];
            for (j, e) in e_slot.iter().enumerate() {
                let base = l1 * j;
                for (i, a) in acc[..r1 - r0].iter_mut().enumerate() {
                    // mont_mul(e·R, f) = e·f mod q, for any f < 2^128 (e·R < q).
                    *a = fq.add(*a, fq.mont_mul(*e, get(base + r0 + i)));
                }
            }
            acc[..r1 - r0].iter().zip(&e_row[r0..r1]).fold(0u128, |s, (a, e)| fq.add(s, fq.mont_mul(*e, *a)))
        })
        .reduce(|| 0, |a, b| fq.add(a, b));
    fq.mul(total, d_inv(fq, p.f_bits))
}

/// The claim by its definition, with the full `eq(ρ, ·)` table (tests).
pub fn claim_direct(p: &Params, fq: &Fq, rho: &[u128], f_plus: &[u128]) -> u128 {
    let e = fq.eq_table(rho);
    let s = f_plus.iter().take(p.used_len()).zip(&e).fold(0u128, |acc, (f, w)| fq.add(acc, fq.mul(f % fq.q, *w)));
    fq.mul(s, d_inv(fq, p.f_bits))
}

// ---------------------------------------------------------------------------------- commit

/// A committed oracle held in memory: the packed vector `t′` and Ligerito's level-0 state.
pub struct Committed {
    pub t_prime: Vec<K>,
    pub state: ligerito::CommitState,
}

/// Commit to a packed vector (from [`pack_signed`] or [`pack_plus`]): the root of `F = U_0`.
pub fn commit(p: &Params, tw: &Twiddles, t_prime: Vec<K>) -> (Digest, Committed) {
    assert_eq!(t_prime.len(), 1 << p.n_prime, "t′ has 2^{{n′}} elements");
    let (root, state) = ligerito::commit(&p.lig, tw, &t_prime);
    (root, Committed { t_prime, state })
}

// ---------------------------------------------------------------------------------- opening

fn integer_bytes(x: &Integer) -> Vec<u8> {
    int_bytes(*x < 0, &x.to_digits::<u8>(rug::integer::Order::Lsf))
}

fn mu_col_bytes(mu_col: &[u128]) -> Vec<u8> {
    mu_col.iter().flat_map(|m| integer_bytes(&Integer::from(*m))).collect()
}

/// How a test prover departs from the protocol.
#[derive(Clone, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum Cheat {
    None,
    /// Run Rounds 1–2, GKR and the ring switch on these bits; Ligerito opens the commitment.
    OtherBits(Vec<K>),
    /// Use this label prefix instead of the oracle's.
    Prefix(&'static str),
}

/// The honest prover of the claim `(q, μ, ρ)` on the committed oracle: `t_prime` is its packed
/// vector, `level0` its level-0 oracle and tree (in memory, [`Committed::state`], or kept on disk,
/// [`store::Store`]). Every label carries the oracle's prefix; the transcript's own prefix is
/// restored afterwards. Messages and their order are v1's (docs/PROTOCOL.md §6.7, Π_BitZ).
pub fn prove(
    p: &Params,
    tw: &Twiddles,
    t_prime: &[K],
    level0: &dyn ligerito::Level0,
    q: u128,
    rho: &[u128],
    tr: &mut Transcript,
) -> Proof {
    prove_inner(p, tw, t_prime, level0, q, rho, tr, Cheat::None)
}

/// [`prove`] with a smaller ring switch: `ringswitch::prove_factored_owned` takes the
/// weights `w` and never holds the two tables of the preliminary sum-check at full size, so the
/// stage keeps two vectors of `2^{n′}` elements beside `t′` instead of four. The same messages.
/// The witness oracle kept on disk ([`scratch`]) opens with this; [`prove`] stays the reference.
pub fn prove_lean(
    p: &Params,
    tw: &Twiddles,
    t_prime: &[K],
    level0: &dyn ligerito::Level0,
    q: u128,
    rho: &[u128],
    tr: &mut Transcript,
) -> Proof {
    prove_impl(p, tw, t_prime, level0, q, rho, tr, Cheat::None, true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_inner(
    p: &Params,
    tw: &Twiddles,
    t_prime: &[K],
    level0: &dyn ligerito::Level0,
    q: u128,
    rho: &[u128],
    tr: &mut Transcript,
    cheat: Cheat,
) -> Proof {
    prove_impl(p, tw, t_prime, level0, q, rho, tr, cheat, false)
}

#[allow(clippy::too_many_arguments)]
fn prove_impl(
    p: &Params,
    tw: &Twiddles,
    t_prime: &[K],
    level0: &dyn ligerito::Level0,
    q: u128,
    rho: &[u128],
    tr: &mut Transcript,
    cheat: Cheat,
    lean: bool,
) -> Proof {
    let _total = timing::span("open/00_total");
    assert_eq!(t_prime.len(), 1 << p.n_prime);
    let saved = tr.label_prefix().to_string();
    tr.set_label_prefix(match &cheat {
        Cheat::Prefix(x) => x,
        _ => p.oracle.prefix(),
    });
    let bits: &[K] = match &cheat {
        Cheat::OtherBits(b) => b,
        _ => t_prime,
    };
    let core = p.core();
    let fq = Fq::new(q);
    let sp = timing::span("open/01_tensor_split");
    let (u1, u2) = tensor_split(p, &fq, rho);
    drop(sp);

    // Round 1.
    let sp = timing::span("open/02_round1");
    let mu_prime = pcs::round1_sum(&core, bits, &u1, &u2);
    tr.absorb("bitz/mu_prime", &integer_bytes(&mu_prime));
    drop(sp);
    let sp = timing::span("open/03_grinding");
    let nonce = (p.grind1 > 0).then(|| tr.grind("bitz/mu_prime", p.grind1));
    drop(sp);
    let sp = timing::span("open/04_qprime");
    let qp = tr.challenge_prime_bits("bitz/qprime", p.a);
    let lambda: Vec<u128> = u1.iter().map(|x| x % qp).collect();
    drop(sp);

    // Round 2.
    let sp = timing::span("open/05_round2");
    let mu_col = pcs::column_sums(&core, bits, &lambda);
    tr.absorb("bitz/mu_col", &mu_col_bytes(&mu_col));
    drop(sp);

    // GKR, then Π_iopp.
    let sp = timing::span("open/06_gkr");
    let (gkr_proof, out) = gkr::prove(&lambda, bits, p.r2, tr);
    drop(sp);
    let sp = timing::span("open/07_tau_factored");
    let (w, a) = out.tau_factored();
    drop(sp);
    let sp = timing::span("open/08_pre_and_ring_switch");
    let (rs_proof, rso) = if lean {
        ringswitch::prove_factored_owned(w, &a, bits, tr)
    } else {
        let out = ringswitch::prove_factored(&w, &a, bits, tr);
        drop(w);
        out
    };
    drop(sp);
    let sp = timing::span("open/09_ligerito");
    let lig = ligerito::prove_level0(&p.lig, tw, level0, t_prime, &rso.w0, tr);
    drop(sp);
    tr.set_label_prefix(&saved);
    Proof { mu_prime, nonce, mu_col, gkr: gkr_proof, rs: rs_proof, lig }
}

/// The verifier of the claim `(q, μ, ρ)` against the oracle's root (`cm` for `θ`, the root of
/// `F_w` for `w`). The transcript's own prefix is restored afterwards, also on rejection.
#[allow(clippy::too_many_arguments)]
pub fn verify(
    p: &Params,
    tw: &Twiddles,
    root: &Digest,
    q: u128,
    mu: u128,
    rho: &[u128],
    proof: &Proof,
    tr: &mut Transcript,
) -> Result<(), String> {
    let saved = tr.label_prefix().to_string();
    tr.set_label_prefix(p.oracle.prefix());
    let res = verify_inner(p, tw, root, q, mu, rho, proof, tr);
    tr.set_label_prefix(&saved);
    res
}

#[allow(clippy::too_many_arguments)]
fn verify_inner(
    p: &Params,
    tw: &Twiddles,
    root: &Digest,
    q: u128,
    mu: u128,
    rho: &[u128],
    proof: &Proof,
    tr: &mut Transcript,
) -> Result<(), String> {
    let who = p.oracle.name();
    // Input check (docs/PROTOCOL.md §5.3): q ∈ P, μ and ρ canonical.
    if q >> 127 != 1 || !transcript::prime::is_prime(q) {
        return Err(format!("BitZ ({who}) input: q ∉ P"));
    }
    if mu >= q || rho.len() != p.k || rho.iter().any(|x| *x >= q) {
        return Err(format!("BitZ ({who}) input: μ or ρ is not a canonical element of F_q (or ρ has the wrong length)"));
    }
    if proof.mu_col.len() != p.l2() {
        return Err(format!("BitZ ({who}): {} column sums, expected ℓ₂ = {}", proof.mu_col.len(), p.l2()));
    }
    let fq = Fq::new(q);
    let (u1, u2) = tensor_split(p, &fq, rho);

    // Round 1.
    tr.absorb("bitz/mu_prime", &integer_bytes(&proof.mu_prime));
    let n_r = u1.iter().chain(&u2).copied().max().unwrap_or(0);
    let bound = Integer::from(Integer::from(n_r) * n_r) << (p.l as u32);
    if proof.mu_prime < 0 || proof.mu_prime > bound {
        return Err(format!("BitZ ({who}) Round 1: μ′ ∉ [0, ℓ·N_R²]"));
    }
    if Integer::from(&proof.mu_prime % q) != mu {
        return Err(format!("BitZ ({who}) Round 1: μ′ ≢ μ (mod q)"));
    }
    match (p.grind1, proof.nonce) {
        (0, None) => {}
        (g, Some(n)) if g > 0 => tr.verify_grind("bitz/mu_prime", g, n).map_err(|e| format!("BitZ ({who}) Round 1: {e}"))?,
        _ => return Err(format!("BitZ ({who}) Round 1: grinding nonce missing or unexpected")),
    }
    let qp = tr.challenge_prime_bits("bitz/qprime", p.a);
    let lambda: Vec<u128> = u1.iter().map(|x| x % qp).collect();
    let mu_bar = Integer::from(&proof.mu_prime % qp).to_u128().unwrap();

    // Round 2.
    tr.absorb("bitz/mu_col", &mu_col_bytes(&proof.mu_col));
    let bound2 = (qp - 1).checked_mul(p.l1() as u128).expect("(q′−1)·ℓ₁ < 2^128 since q′ < 2^{128−r₁}");
    if let Some(c) = proof.mu_col.iter().position(|m| *m > bound2) {
        return Err(format!("BitZ ({who}) Round 2: μ_col[{c}] > (q′−1)·ℓ₁"));
    }
    let f2 = Fq::new(qp);
    let sum = proof.mu_col.iter().zip(&u2).fold(0u128, |acc, (m, u)| f2.add(acc, f2.mul(m % qp, u % qp)));
    if sum != mu_bar {
        return Err(format!("BitZ ({who}) Round 2: Σ_col (μ_col mod q′)·ū2[col] ≢ μ̄ (mod q′)"));
    }

    // GKR, then Π_iopp.
    let out = gkr::verify(&lambda, &proof.mu_col, &proof.gkr, tr).map_err(|e| format!("BitZ ({who}) {e}"))?;
    // Π_iopp is verified without its vectors of 2^{n′} by default
    // (`iopp_verify`; `BITZ_VERIFY_LEAN` unset, empty or `1`; `compare` runs both paths); with
    // `BITZ_VERIFY_LEAN=0`, the two lines below, the reference verifier.
    if let Some(mode) = crate::iopp_verify::Mode::current().map_err(|e| format!("BitZ ({who}) {e}"))? {
        return crate::iopp_verify::verify(mode, who, p.l, out.theta_lin, &|r: &[K]| out.tau_at(r), &proof.rs, &p.lig, tw, root, &proof.lig, tr)
            .map_err(|e| format!("BitZ ({who}) {e}"));
    }
    let rso = ringswitch::verify(p.l, out.theta_lin, &|r: &[K]| out.tau_at(r), &proof.rs, tr).map_err(|e| format!("BitZ ({who}) {e}"))?;
    ligerito::verify(&p.lig, tw, root, &rso.w0, rso.sigma0, &proof.lig, tr).map_err(|e| format!("BitZ ({who}) {e}"))
}

#[cfg(test)]
mod tests;
