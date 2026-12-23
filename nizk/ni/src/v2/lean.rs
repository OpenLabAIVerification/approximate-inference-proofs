//! The lean prover: the prover's Π_IOR in
//! bounded memory, with the matrices read as the instance's six CSRs (or streamed, [`prove_stream`]).
//!
//! **The switch:** `BITZ_LEAN=1`, with `BITZ_LEAN_J=<J>` (default 1) the number of the first
//! sum-check's rounds that are passes over the rows. The lean prover is **the default
//! of `ni-prove`** (protocol v2; `--prover lean|reference`, `--lean-j J`; [`resolve`]); for a
//! library caller that sets nothing (the crate tests) it stays off unless `BITZ_LEAN=1`. Off,
//! [`super::prover::prove_core`] runs as the reference. On, it calls [`prove`]
//! here. **Every message is the
//! same:** a field sum is exact, so another order of additions, another storage or another number
//! of passes gives the same field element; `S` is a sum of the same integers.
//!
//! What the lean prover does differently, stage by stage:
//! - **commit w** first, while `f` (and the matrices) are the only large structures; with
//!   `BITZ_W_STORE=disk` nothing of the commitment stays resident.
//! - **products:** as in the reference (`fast::exact_products`); the store `Products.y` lives until the
//!   product columns are over `F_q`.
//! - **compute S:** one integer pass over the rows ([`int_pass`]): the three row sums of a row, its
//!   residual and its exactness, folded at once. No `Assignment` (16 B per column) and no row sums
//!   (32 B per row and matrix) are held: the column values are read in place from `f`, `θ`'s store
//!   and the public values ([`IntCols`]).
//! - **instance over F_q:** `z` in blocks ([`ZCols`]): `z_w` converted in place from `f` when the
//!   prover owns `f`, `z_θ`, and one dense run per cluster of public and product columns. The
//!   product store is dropped. No row vector is computed yet.
//! - **sum-check 1** ([`LeanZeroCheck`]): rounds `j < J` are passes over the rows: each row's three
//!   values are recomputed from the matrices and the blocks, blocks of `2^j` consecutive rows are
//!   folded with `eq(r_0…r_{j−1}, ·)`, and the round's sums are taken from consecutive pairs. A
//!   last pass builds the six tables at `2^{s−J}`, bound in place from there on (`J = 0`: the reference's
//!   tables, bound in place).
//! - **sum-check 2:** the column table `T` built with `eq(α, ·)` from two half tables, the explicit
//!   entries bucketed per chunk of rows, the rounding rows per group of runs ([`sc2_table`]); the
//!   rounds read `z` through its blocks in round 0, then bind `T` in place beside a half-size `z′`
//!   ([`LeanSegProd`]).
//! - **final claims:** the six `M̃_i(α, β)` from the CSRs with `eq(α, ·)` from two half tables;
//!   `y_w = ⟨eq(β_w, ·), z_w⟩ + ω_w(β_w)`, which equals the oracle's claim (`typed::claim` sums
//!   `f⁺ = f + 2^{b−1}` over the used slots: the offset part is `ω_w`).
//! - **the matrices are dropped** when the prover owns the instance ([`InstIn::Owned`]): nothing of
//!   Π_IOR but the two oracle blocks is resident after the final claims.
//! - **the two claim reductions** on prefixes of `n_⋆^used` entries, bound in place
//!   ([`PrefixPair`]): the batched claim vector `V` is held on the prefix only; past it, `V` is its
//!   `eq` part alone, computed when a round needs the entry just past the prefix.
//!   `y′_w = z̃_w(ϱ) + ω_w(ϱ)` (the reduction's final `z` value; `f` is gone); `y′_θ` from `θ`'s
//!   oracle, as before.
//! - **open θ, open w** last, with nothing of Π_IOR resident.
//!
//! **Scope:** the honest prover, with `--claim-s`, `--no-exact-abort` and `--zero-rows`. A test
//! prover (`--cheat`, a view of its own) is refused: those run with the switch off.

use std::cell::{Cell, RefCell};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ff::{FieldElem as Fe, FieldMont};
use i256::I256;
use rayon::prelude::*;
use rug::Integer;
use transcript::encode::fe_bytes;
use transcript::{DOMAIN_V2, Transcript};

use super::budget;
use super::claims::{self, Claim, ClaimVec, Reduced, StageProof, batched_eval, batched_value, first_claims, omega};
use super::exact::S256;
use super::fast::Sc2Table;
use super::instance::{Csr, Instance, Statement, Structure};
use super::matgen::TmplMats;
use super::matsrc::{CmatMats, CsrMats, MatSource, RowRef, Rows3, dict_fe};
use super::stream::ShapeStream;
use super::margin::MarginBlock;
use super::oracle::{ThetaOracle, WitnessOracle};
use super::place::Piece;
use super::prod::{Products, rounding_eval, rounding_residuals, token_list};
use super::proof::Proof;
use super::prover::{Cheat, CoreOutput, Knobs};
use super::sumcheck::{self, EqSplit, ProdPoly, RoundPoly, ZeroCheckPoly, bind_in_place, eq_ff, eq_prefix, line4};
use super::verifier::{gamma_comb, zero_check_final};
use crate::Timings;
use crate::blocks::i256_to_field;
use crate::exact::i256_to_integer;
use crate::field::{canon, from_int, pow2};
use crate::proof::{msg_fes, msg_int};

// ------------------------------------------------------------------------------------ the switch

/// The largest `J` the switch accepts.
pub const J_MAX: usize = 8;

thread_local! {
    /// Per thread, for the crate tests: `Some(None)` off, `Some(Some(J))` on with `J`; `None` reads
    /// the environment. The binaries never set it.
    static OVERRIDE: Cell<Option<Option<usize>>> = const { Cell::new(None) };
}

/// Crate tests: the switch on this thread, whatever the environment says (`None`: the environment).
pub fn set_override(v: Option<Option<usize>>) {
    OVERRIDE.with(|o| o.set(v));
}

/// The switch for the whole process, as a binary resolved it ([`resolve`]: its options,
/// then the environment, then its own default). `ni-prove` (protocol v2) sets it once, before
/// anything is proved; the crate tests never do. Read after the thread's override and before the
/// environment.
static PROCESS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();

/// Set the process's switch (once).
pub fn set_process(v: Option<usize>) -> Result<(), String> {
    PROCESS.set(v).map_err(|_| "the lean prover's switch is set once per process".to_string())
}

/// The switch: `None` off, `Some(J)` on. The thread's override (crate tests), else the process's
/// ([`set_process`], `ni-prove`), else the environment with the library's default **off**:
/// `BITZ_LEAN` is `0`/unset or `1`; `BITZ_LEAN_J` is `0…J_MAX` (default 1) and only with the lean
/// prover on. Anything else is refused.
pub fn config() -> Result<Option<usize>, String> {
    if let Some(v) = OVERRIDE.with(|o| o.get()) {
        return Ok(v);
    }
    if let Some(v) = PROCESS.get() {
        return Ok(*v);
    }
    let (lean, j) = (std::env::var("BITZ_LEAN").ok(), std::env::var("BITZ_LEAN_J").ok());
    resolve(None, None, lean.as_deref(), j.as_deref(), false).map(|r| r.0)
}

/// Which prover runs, and with which `J`. The option (`--prover`, as `Some(true)` for
/// lean; `--lean-j`) if given; else the environment's `BITZ_LEAN` (`0` or `1`; unset or empty:
/// not given) and `BITZ_LEAN_J`; else `default_on` with `J = 1`. A `J` with the reference prover is
/// refused, as is a value out of range. Returns the switch and where the choice came from.
pub fn resolve(opt_lean: Option<bool>, opt_j: Option<usize>, env_lean: Option<&str>, env_j: Option<&str>, default_on: bool) -> Result<(Option<usize>, &'static str), String> {
    let (on, whence) = match opt_lean {
        Some(b) => (b, "--prover"),
        None => match env_lean {
            None | Some("") => (default_on, "default"),
            Some("0") => (false, "BITZ_LEAN"),
            Some("1") => (true, "BITZ_LEAN"),
            Some(s) => return Err(format!("BITZ_LEAN={s:?}: expected 0 or 1")),
        },
    };
    let j = match (opt_j, env_j) {
        (Some(j), _) if j <= J_MAX => Some(j),
        (Some(j), _) => return Err(format!("--lean-j {j}: expected an integer from 0 to {J_MAX} (BITZ_LEAN_J)")),
        (None, Some(s)) => Some(s.parse::<usize>().ok().filter(|j| *j <= J_MAX).ok_or_else(|| format!("BITZ_LEAN_J={s:?}: expected an integer from 0 to {J_MAX}"))?),
        (None, None) => None,
    };
    if !on {
        if j.is_some() {
            return Err("BITZ_LEAN_J (or --lean-j) is set but the prover is the reference one (BITZ_LEAN is not 1, or --prover reference)".into());
        }
        return Ok((None, whence));
    }
    Ok((Some(j.unwrap_or(1)), whence))
}

/// The instance as the prover holds it: borrowed (the matrices stay to the end), or owned by the
/// caller and lent mutably, so that the six matrices can be dropped after the final claims.
pub enum InstIn<'a> {
    Shared(&'a Instance),
    Owned(&'a mut Instance),
}

impl InstIn<'_> {
    fn get(&self) -> &Instance {
        match self {
            InstIn::Shared(i) => i,
            InstIn::Owned(i) => i,
        }
    }
    /// Replace the six CSRs with empty ones that keep their row counts (`m`, `m_ex` and every digest
    /// stay as they are). Returns the bytes released, or `None` for a borrowed instance.
    fn drop_matrices(&mut self) -> Option<usize> {
        let InstIn::Owned(i) = self else { return None };
        let mut bytes = 0;
        for c in [&mut i.approx.a, &mut i.approx.b, &mut i.approx.c, &mut i.exact.a, &mut i.exact.b, &mut i.exact.c] {
            bytes += c.row_ptr.capacity() * 8 + c.cols.capacity() * 4 + c.vals.capacity() * 16;
            *c = Csr { rows: c.rows, row_ptr: vec![], cols: vec![], vals: vec![] };
        }
        Some(bytes)
    }
}

/// The witness integers: borrowed (`z_w` is then a copy) or owned (`z_w` is `f` converted in place).
pub enum FIn<'a> {
    Shared(&'a [i128]),
    Owned(Vec<i128>),
}

impl FIn<'_> {
    fn as_slice(&self) -> &[i128] {
        match self {
            FIn::Shared(f) => f,
            FIn::Owned(f) => f,
        }
    }
}

// ----------------------------------------------------------------------------- the stage record

fn epoch() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// `(VmRSS, VmHWM)` of this process in GiB, from `/proc/self/status` (`None` elsewhere).
pub fn vm_gib() -> Option<(f64, f64)> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb = |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse::<f64>().ok());
    Some((kb("VmRSS:")? / (1u64 << 20) as f64, kb("VmHWM:")? / (1u64 << 20) as f64))
}

/// One line per stage: its name, its start and end (seconds since the epoch, to align with
/// `x8_rss.py`'s trace), VmRSS at its end and VmHWM so far.
#[derive(Default)]
struct StageLog(Vec<serde_json::Value>);

impl StageLog {
    fn push(&mut self, tm: &mut Timings, name: &'static str, t: Instant, e0: f64) {
        tm.push(name, t);
        self.mark(name, t, e0);
    }
    /// The record only (a stage whose seconds the callee pushes itself).
    fn mark(&mut self, name: &'static str, t: Instant, e0: f64) {
        let (rss, hwm) = vm_gib().unwrap_or((f64::NAN, f64::NAN));
        self.0.push(serde_json::json!({"stage": name, "start_epoch": e0, "end_epoch": epoch(), "seconds": t.elapsed().as_secs_f64(), "rss_end_gib": rss, "hwm_gib": hwm}));
    }
}

// ----------------------------------------------------------------------- the column values, exact

/// The integer value of column `c` over `D_g`, read in place: `f[x]·2^{F_g−F_x}` in `W`,
/// `t[x]·2^{F_g−F_θ}` in `Θ`, the public numerators, `0` elsewhere (the product columns among them:
/// no explicit entry names one). The values of `exact::Assignment`, without its table.
pub struct IntCols<'a> {
    w0: u64,
    f: &'a [i128],
    sw: u32,
    t0: u64,
    nt: u64,
    sth: u32,
    theta: &'a ThetaOracle,
    pubs: Vec<(u64, &'a [i128])>,
}

impl<'a> IntCols<'a> {
    pub fn new(inst: &Instance, st: &'a Statement, f: &'a [i128], theta: &'a ThetaOracle) -> Result<IntCols<'a>, String> {
        let (l, g) = (&inst.layout, &inst.par.grids);
        if f.len() as u64 != l.w.n_used {
            return Err(format!("{} witness values, the layout has n_w^used = {}", f.len(), l.w.n_used));
        }
        let mut pubs = Vec::with_capacity(inst.pubsegs.len());
        let mut off = 0;
        for s in &inst.pubsegs {
            pubs.push((s.col0, &st.public[off..off + s.len]));
            off += s.len;
        }
        Ok(IntCols { w0: l.w.col(0), f, sw: g.f_g() - g.f_x, t0: l.theta.col(0), nt: l.theta.n_used, sth: g.f_g() - g.f_theta, theta, pubs })
    }

    #[inline(always)]
    pub fn get(&self, c: u64) -> i128 {
        let x = c.wrapping_sub(self.w0);
        if x < self.f.len() as u64 {
            return self.f[x as usize] << self.sw;
        }
        let x = c.wrapping_sub(self.t0);
        if x < self.nt {
            return self.theta.t(x as usize) << self.sth;
        }
        for (s, v) in &self.pubs {
            let x = c.wrapping_sub(*s);
            if x < v.len() as u64 {
                return v[x as usize];
            }
        }
        0
    }
}

/// `N_r = Σ_c a_rc·zg_c` for one row, with `exact::row_sums`' checks and messages (the
/// row from either matrix source, its numerators from `dict` for a compact row).
#[inline]
fn row_sum(row: RowRef, dict: &[i128], ints: &IntCols) -> Result<I256, String> {
    let mut acc = S256::default();
    row.try_each_int(dict, |c, v| {
        let zc = ints.get(c as u64);
        if zc == i128::MIN || v == i128::MIN {
            return Err("exact: a factor of −2^127".to_string());
        }
        acc = acc.checked_add(S256::prod(v, zc)).ok_or("exact: a row sum overflows 256 bits")?;
        Ok(())
    })?;
    Ok(acc.to_i256())
}

/// What one integer pass over a structure gives.
pub struct IntOut {
    /// `Σ e_r²` and `max |e_r|` (every row; the honest prover uses them for the approximate rows).
    pub s: Integer,
    pub max: Integer,
    /// The rows that do not hold exactly (`e_r ≠ 0`): their number and the first 16, in order.
    pub nonzero: u64,
    pub first: Vec<usize>,
    /// Bit `r % 8` of byte `r / 8` set when row `r` holds exactly (only when asked).
    pub zero_bits: Option<Vec<u8>>,
    /// Every row's `E_r = e_r/G` as an `f64` (`sonly::e_f64`; only when asked: the S-only mode's
    /// `--s-only-residuals`).
    pub residuals: Option<Vec<f64>>,
}

/// One pass over the rows of `st`: per row the three integer row sums, its residual
/// `e_r = N^A·N^B − 2^{row_bits}·N^C` (`exact::Rows::residual`) and whether it is zero
/// (`exact::Rows::is_zero`), folded into `S`, the maximum and the list of nonzero rows. The same
/// integers as `Rows::of` followed by `s_and_max` and `nonzero_rows`, with no row sum stored.
pub fn int_pass(st: &Structure, ints: &IntCols, row_bits: u32, flags: bool) -> Result<IntOut, String> {
    int_pass_with(st, ints, row_bits, flags, None)
}

/// [`int_pass`], with every row's residual as an `f64` when `res` is `Some(row_bits)`.
pub fn int_pass_with(st: &Structure, ints: &IntCols, row_bits: u32, flags: bool, res: Option<u32>) -> Result<IntOut, String> {
    let one = CsrMats::from_matrices([&st.a, &st.b, &st.c, &st.a, &st.b, &st.c]);
    int_pass_src(&one, false, ints, row_bits, flags, res)
}

/// [`int_pass_with`] over a structure of either matrix source (pass 1): the
/// same integers, folded in the same row order (the blocks' results are merged in row order).
pub fn int_pass_src<S: MatSource>(src: &S, exact: bool, ints: &IntCols, row_bits: u32, flags: bool, res: Option<u32>) -> Result<IntOut, String> {
    let rows = src.rows(exact);
    let b = if exact { 3 } else { 0 };
    let dict = [src.dict(b), src.dict(b + 1), src.dict(b + 2)];
    let zero = I256::from_i128(0);
    type Part = (usize, Integer, Integer, u64, Vec<usize>, Vec<u8>, Vec<f64>);
    let what = if exact { "integer pass (S), exact structure" } else { "integer pass (S), approximate structure" };
    // Blocks of a multiple of 8 rows: a block's flags are whole bytes of the structure's bitmap.
    let parts: Vec<Part> = src.blocks(exact, 8, what, |blk| {
        let (r0, n) = (blk.r0, blk.rows);
        let (mut s, mut mx, mut bad, mut first) = (Integer::new(), Integer::new(), 0u64, Vec::new());
        let mut bits = if flags { vec![0u8; n.div_ceil(8)] } else { vec![] };
        let mut ef = Vec::with_capacity(if res.is_some() { n } else { 0 });
        blk.each(|r, [ra, rb, rc]| {
            let (na, nb, nc) = (row_sum(ra, dict[0], ints)?, row_sum(rb, dict[1], ints)?, row_sum(rc, dict[2], ints)?);
            let e = if (na == zero || nb == zero) && nc == zero { Integer::new() } else { i256_to_integer(na) * i256_to_integer(nb) - (i256_to_integer(nc) << row_bits) };
            if let Some(rbits) = res {
                ef.push(super::sonly::e_f64(&e, rbits));
            }
            if e != 0 {
                let a = e.clone().abs();
                if a > mx {
                    mx = a;
                }
                s += e.square();
                bad += 1;
                if first.len() < 16 {
                    first.push(r);
                }
            } else if flags {
                bits[(r - r0) / 8] |= 1 << ((r - r0) % 8);
            }
            Ok(())
        })?;
        Ok((r0, s, mx, bad, first, bits, ef))
    })?;
    let mut out = IntOut { s: Integer::new(), max: Integer::new(), nonzero: 0, first: vec![], zero_bits: flags.then(|| vec![0u8; rows.div_ceil(8)]), residuals: res.map(|_| Vec::with_capacity(rows)) };
    for (r0, s, mx, bad, first, bits, ef) in parts {
        if let Some(all) = out.residuals.as_mut() {
            all.extend(ef);
        }
        out.s += s;
        if mx > out.max {
            out.max = mx;
        }
        out.nonzero += bad;
        for r in first {
            if out.first.len() < 16 {
                out.first.push(r);
            }
        }
        if let Some(all) = out.zero_bits.as_mut() {
            // r0 is a multiple of 8: the block's bytes are whole bytes of the structure's bitmap.
            let b0 = r0 / 8;
            all[b0..b0 + bits.len()].copy_from_slice(&bits);
        }
    }
    Ok(out)
}

/// The bitmap of exact rows in the export's row order (`exact::zero_bitmap`) from the two passes' row flags.
fn zero_bitmap_from(inst: &Instance, approx: &[u8], exact: &[u8]) -> (Vec<u8>, u64) {
    let m = inst.approx_src.len() + inst.exact_src.len();
    let mut bits = vec![0u8; m.div_ceil(8)];
    let mut count = 0;
    for (flags, src) in [(approx, &inst.approx_src), (exact, &inst.exact_src)] {
        for (r, o) in src.iter().enumerate() {
            if flags[r / 8] >> (r % 8) & 1 == 1 {
                let o = *o as usize;
                bits[o / 8] |= 1 << (o % 8);
                count += 1;
            }
        }
    }
    (bits, count)
}

// ------------------------------------------------------------------------ the column values, F_q

/// `z` over `F_q` in blocks: `z_w` (the witness block's used positions), `z_θ` (the weight
/// block's), and dense runs `low` that cover the public segments and the product columns. Every
/// other column is `0`. The values of the prover's dense `z` (`asg.values()·D_g^{−1}`, then the
/// product columns), without a table to the column span.
pub struct ZCols {
    pub w0: u64,
    pub w: Vec<Fe>,
    pub t0: u64,
    pub th: Vec<Fe>,
    /// Sorted, disjoint `(first column, values)`.
    pub low: Vec<(u64, Vec<Fe>)>,
}

/// Ranges closer than this are held in one dense run.
const LOW_GAP: u64 = 1 << 16;

impl ZCols {
    #[inline(always)]
    pub fn get(&self, c: u64) -> Fe {
        let x = c.wrapping_sub(self.w0);
        if x < self.w.len() as u64 {
            return self.w[x as usize];
        }
        let x = c.wrapping_sub(self.t0);
        if x < self.th.len() as u64 {
            return self.th[x as usize];
        }
        for (s, v) in &self.low {
            let x = c.wrapping_sub(*s);
            if x < v.len() as u64 {
                return v[x as usize];
            }
        }
        Fe::default()
    }

    /// The blocks, the dense runs first: a run may span an oracle block (it then holds zeros
    /// there), and a later region wins in [`ZCols::read`], as the blocks win in [`ZCols::get`].
    fn regions(&self) -> impl Iterator<Item = (u64, &[Fe])> {
        self.low.iter().map(|(s, v)| (*s, v.as_slice())).chain([(self.t0, self.th.as_slice()), (self.w0, self.w.as_slice())])
    }

    /// `z` on `[col0, col0 + out.len())` into `out`.
    pub fn read(&self, col0: u64, out: &mut [Fe]) {
        out.fill(Fe::default());
        let end = col0 + out.len() as u64;
        for (s, v) in self.regions() {
            let (a, b) = (col0.max(s), end.min(s + v.len() as u64));
            if a < b {
                out[(a - col0) as usize..(b - col0) as usize].copy_from_slice(&v[(a - s) as usize..(b - s) as usize]);
            }
        }
    }

    /// `Σ_x e[x]·z(col0 + x)`, over the columns where `z` has a value.
    pub fn dot(&self, m: &FieldMont, col0: u64, e: &[Fe]) -> Fe {
        let zero = m.zero();
        let end = col0 + e.len() as u64;
        let mut acc = zero;
        for (s, v) in self.regions() {
            let (a, b) = (col0.max(s), end.min(s + v.len() as u64));
            for c in a..b {
                let z = v[(c - s) as usize];
                if z != zero {
                    acc = m.add(acc, m.mul(z, e[(c - col0) as usize]));
                }
            }
        }
        acc
    }

    pub fn bytes(&self) -> usize {
        16 * (self.w.capacity() + self.th.capacity() + self.low.iter().map(|(_, v)| v.capacity()).sum::<usize>())
    }
}

/// `x ↦ x·2^{sh}·scale` over `F_q` for every witness integer, in the allocation of `f` when the
/// prover owns it (both types are 16 bytes with the same alignment), else in a new vector.
fn witness_block(m: &FieldMont, f: FIn, sh: u32, scale: Fe) -> Vec<Fe> {
    let conv = move |x: i128| m.mul(m.from_i128(x << sh), scale);
    match f {
        FIn::Shared(f) => f.par_iter().with_min_len(1 << 12).map(|x| conv(*x)).collect(),
        FIn::Owned(f) => {
            assert!(std::mem::size_of::<Fe>() == std::mem::size_of::<i128>() && std::mem::align_of::<Fe>() == std::mem::align_of::<i128>());
            let mut f = std::mem::ManuallyDrop::new(f);
            let (ptr, len, cap) = (f.as_mut_ptr(), f.len(), f.capacity());
            f.par_chunks_mut(1 << 14).for_each(|ch| {
                for x in ch.iter_mut() {
                    let v = conv(*x);
                    // SAFETY: the slot is 16 bytes aligned for both types; it is read before it is
                    // written, and no other reference to it exists while it is written.
                    unsafe { (x as *mut i128 as *mut Fe).write(v) };
                }
            });
            // SAFETY: the allocation of `len` initialized 16-byte values of capacity `cap`, made by
            // the global allocator for a type of the same size and alignment; `f` is not dropped.
            unsafe { Vec::from_raw_parts(ptr as *mut Fe, len, cap) }
        }
    }
}

/// A pointer that the tasks of one pass write through, each to slots no other task writes.
#[derive(Clone, Copy)]
struct Slots<T>(*mut T);
unsafe impl<T> Send for Slots<T> {}
unsafe impl<T> Sync for Slots<T> {}

/// `z` in blocks: `z_w` from `f` (in place when owned), `z_θ` from the weight oracle,
/// the public values and the product values in dense runs; then the product store is dropped.
fn build_z(m: &FieldMont, inst: &Instance, st: &Statement, f: FIn, theta: &ThetaOracle, prods: Products) -> ZCols {
    let (l, g) = (&inst.layout, &inst.par.grids);
    let dg_inv = m.inv(pow2(m, g.f_g()));
    let w = witness_block(m, f, g.f_g() - g.f_x, dg_inv);
    let sth = g.f_g() - g.f_theta;
    let th: Vec<Fe> = (0..l.theta.n_used as usize).into_par_iter().with_min_len(1 << 12).map(|x| m.mul(m.from_i128(theta.t(x) << sth), dg_inv)).collect();
    // The ranges that hold a public value or a product column, merged into runs.
    let mut ranges: Vec<(u64, u64)> = inst.pubsegs.iter().map(|s| (s.col0, s.col0 + s.len as u64)).collect();
    for b in &inst.prod {
        ranges.push((b.block.base << b.block.a, b.block.end_u128().expect("a checked piece") as u64));
    }
    ranges.sort_unstable();
    // Two ranges join when the gap between them is short and holds no part of an oracle block.
    let cubes = [l.theta.cols(), l.w.cols()];
    let mut runs: Vec<(u64, u64)> = vec![];
    for (a, b) in ranges {
        match runs.last_mut() {
            Some((_, e)) if a <= e.saturating_add(LOW_GAP) && !cubes.iter().any(|r| r.start < a && r.end > *e) => *e = (*e).max(b),
            _ => runs.push((a, b)),
        }
    }
    let mut low: Vec<(u64, Vec<Fe>)> = runs.iter().map(|(a, b)| (*a, vec![m.zero(); (b - a) as usize])).collect();
    let run_of = |low: &[(u64, Vec<Fe>)], c: u64| -> usize { low.partition_point(|(s, _)| *s <= c) - 1 };
    let mut off = 0;
    for s in &inst.pubsegs {
        for (x, a) in st.public[off..off + s.len].iter().enumerate() {
            let c = s.col0 + x as u64;
            let i = run_of(&low, c);
            let s0 = low[i].0;
            low[i].1[(c - s0) as usize] = m.mul(m.from_i128(*a), dg_inv);
        }
        off += s.len;
    }
    // The product columns: block by block (a later block wins, as in the prover's dense z), every
    // entry of the whole rectangle (`prod::product_columns`).
    let two128 = pow2(m, 128);
    for (p, b) in inst.prod.iter().enumerate() {
        let inv = m.inv(pow2(m, prods.shift[p]));
        let y = &prods.y[p];
        let i = run_of(&low, b.block.base << b.block.a);
        let (s0, vals) = (low[i].0, &mut low[i].1);
        let slots = Slots(vals.as_mut_ptr());
        let n = b.n;
        (0..(b.m * b.n) as usize).into_par_iter().with_min_len(1 << 12).for_each(move |ij| {
            let slots = slots;
            let (ii, jj) = (ij as u64 / n, ij as u64 % n);
            let c = b.block.pos(ii, jj);
            let v = m.mul(i256_to_field(m, y[ij], two128), inv);
            // SAFETY: a piece is injective, so every (i, j) of the block writes its own slot, and
            // the block's image lies in this run.
            unsafe { *slots.0.add((c - s0) as usize) = v };
        });
    }
    drop(prods);
    ZCols { w0: l.w.col(0), w, t0: l.theta.col(0), th, low }
}

// ------------------------------------------------------------------ the rows held as descriptors

/// A run of consecutive rows of one rounding block (on one cell, one line of its rows' piece) or
/// of the margin block: row `row0 + t` is entry `(i, j + t)` when `vary_j`, else `(i + t, j)`.
#[derive(Clone, Copy, Debug)]
struct Run {
    row0: u64,
    len: u64,
    i: u64,
    j: u64,
    vary_j: bool,
    /// The rounding block (`None`: the margin block, `(i, j) = (p, k)`).
    rb: Option<u32>,
    /// `Ŷ`'s piece on the cell.
    out: Piece,
}

impl Run {
    #[inline(always)]
    fn at(&self, t: u64) -> (u64, u64) {
        if self.vary_j { (self.i, self.j + t) } else { (self.i + t, self.j) }
    }
}

/// The runs of a piece's rows on the rectangle `[i0, i1) × [j0, j1)` it contains.
fn piece_runs(rows: &Piece, i0: u64, i1: u64, j0: u64, j1: u64, rb: Option<u32>, out: Piece, into: &mut Vec<Run>) {
    match rows.inner {
        // pos(i, j) = (base + i − i0)·2^a + (j − j0): consecutive in j.
        super::place::Inner::Col => {
            for i in i0..i1 {
                into.push(Run { row0: rows.pos(i, j0), len: j1 - j0, i, j: j0, vary_j: true, rb, out });
            }
        }
        super::place::Inner::Row => {
            for j in j0..j1 {
                into.push(Run { row0: rows.pos(i0, j), len: i1 - i0, i: i0, j, vary_j: false, rb, out });
            }
        }
    }
}

/// The rows of both structures that have no explicit entry and are given by a descriptor: the
/// rounding rows (approximate structure) and the margin rows (exact structure), as sorted runs.
struct DescRows {
    approx: Vec<Run>,
    exact: Vec<Run>,
}

impl DescRows {
    fn new(inst: &Instance) -> DescRows {
        let mut approx = vec![];
        for (ri, rb) in inst.round.iter().enumerate() {
            let b = &inst.prod[rb.p];
            // The cells are the rectangles of the rows the block has (`RoundBlock::cells`: the
            // support's, or Ŷ's pieces of `[M] × [N]`); on each the rows are one piece.
            for c in rb.cells(b) {
                piece_runs(&c.rows, c.i0, c.i1, c.j0, c.j1, Some(ri as u32), c.out, &mut approx);
            }
        }
        approx.sort_unstable_by_key(|r| r.row0);
        let mut exact = vec![];
        if let Some(mb) = &inst.margin {
            piece_runs(&mb.rows, 0, mb.n_dec, 0, mb.v, None, mb.vals, &mut exact);
        }
        exact.sort_unstable_by_key(|r| r.row0);
        DescRows { approx, exact }
    }
}

/// The margin block's constants over `F_q`: `R_w` and `T + R_w` in units of `1/D_x`, times `D_x^{−1}`.
struct MarginCtx<'a> {
    mb: &'a MarginBlock,
    y: Vec<u64>,
    c_half: Fe,
    c_t_half: Fe,
}

/// Everything the row values over `F_q` are made from: the matrices (from a matrix
/// source, [`MatSource`]), `z` in blocks, and the rows held as descriptors.
struct RowSrc<'a, S: MatSource> {
    m: FieldMont,
    inst: &'a Instance,
    mats: &'a S,
    /// The six files' numerators over `F_q` (a compact source; empty for the CSRs).
    dicts: [Vec<Fe>; 6],
    z: &'a ZCols,
    desc: &'a DescRows,
    dc_inv: Fe,
    /// `g_p = g·D_c^{−1}` per rounding block.
    gf: Vec<Fe>,
    margin: Option<MarginCtx<'a>>,
}

impl<S: MatSource> RowSrc<'_, S> {
    /// `D_c^{−1}·Σ_c a_rc·z_c` for one row of one matrix.
    #[inline]
    fn ev(&self, row: RowRef, dict: &[Fe]) -> Result<Fe, String> {
        let m = &self.m;
        if row.is_empty() {
            return Ok(m.zero());
        }
        let mut s = m.zero();
        row.try_each_fe(m, dict, |c, a| s = m.add(s, m.mul(a, self.z.get(c as u64))))?;
        Ok(m.mul(s, self.dc_inv))
    }

    /// The three values `(g_A, g_B, g_C)` (exact: `g_Aex, g_Bex, g_Cex`) of the rows
    /// `[blk.r0, blk.r0 + out.len())` from a block of the matrix source (`out` at least the block's
    /// rows; a row past the block's is zero, and past the structure's end no descriptor reaches). The
    /// values of the prover's row vectors: the explicit rows from the matrices, then the rounding
    /// rows (`prod::rounding_field`: `g_p·Y_ij + bias_j`, `1`, `Ŷ_ij`) or the margin rows
    /// (`MarginBlock::rows_field`), which have no explicit entry.
    fn fill_block(&self, exact: bool, blk: &Rows3, out: &mut [[Fe; 3]]) -> Result<(), String> {
        let zero = self.m.zero();
        let d = if exact { &self.dicts[3..6] } else { &self.dicts[0..3] };
        let r0 = blk.r0;
        out.fill([zero; 3]);
        blk.each(|r, [a, b, c]| {
            out[r - r0] = [self.ev(a, &d[0])?, self.ev(b, &d[1])?, self.ev(c, &d[2])?];
            Ok(())
        })?;
        self.apply_desc(exact, r0, out);
        Ok(())
    }

    /// The CSR `fill` (tests only): the rows `[r0, r0 + out.len())` read from the instance's
    /// CSRs at any offset.
    #[cfg(test)]
    fn fill(&self, exact: bool, r0: usize, out: &mut [[Fe; 3]]) {
        let zero = self.m.zero();
        let st = if exact { &self.inst.exact } else { &self.inst.approx };
        let rows = st.rows();
        let r1 = r0 + out.len();
        let ev = |mat: &Csr, r: usize| {
            let (c, v) = mat.row(r);
            self.ev(RowRef::Csr(c, v), &[]).unwrap()
        };
        for (r, o) in (r0..r1).zip(out.iter_mut()) {
            *o = if r < rows { [ev(&st.a, r), ev(&st.b, r), ev(&st.c, r)] } else { [zero; 3] };
        }
        self.apply_desc(exact, r0, out);
    }

    /// The rows held as descriptors among `[r0, r0 + out.len())`: their values over what the
    /// matrices gave (zero: they have no explicit entry).
    fn apply_desc(&self, exact: bool, r0: usize, out: &mut [[Fe; 3]]) {
        let m = &self.m;
        let r1 = r0 + out.len();
        let runs = if exact { &self.desc.exact } else { &self.desc.approx };
        let first = runs.partition_point(|x| x.row0 + x.len <= r0 as u64);
        let z = self.z;
        for run in &runs[first..] {
            if run.row0 >= r1 as u64 {
                break;
            }
            let (a, b) = (run.row0.max(r0 as u64), (run.row0 + run.len).min(r1 as u64));
            for row in a..b {
                let (i, j) = run.at(row - run.row0);
                let v = match run.rb {
                    Some(ri) => {
                        let rb = &self.inst.round[ri as usize];
                        let blk = &self.inst.prod[rb.p];
                        let mut ga = m.mul(self.gf[ri as usize], z.get(blk.block.pos(i, j)));
                        if let Some(bp) = &rb.bias {
                            ga = m.add(ga, z.th[bp.piece_of(0, j).unwrap().pos(0, j) as usize]);
                        }
                        [ga, m.one(), z.w[run.out.pos(i, j) as usize]]
                    }
                    None => {
                        let mc = self.margin.as_ref().expect("margin runs come with the margin block");
                        let (p, k) = (i, j);
                        let c = if k != mc.y[p as usize] { mc.c_t_half } else { mc.c_half };
                        let ga = m.sub(m.sub(z.w[mc.mb.pos_u(p) as usize], z.w[mc.mb.logits.pos(p, k) as usize]), c);
                        [ga, m.one(), z.w[mc.mb.vals.pos(p, k) as usize]]
                    }
                };
                out[(row - r0 as u64) as usize] = v;
            }
        }
    }
}

// -------------------------------------------------------------------------------- sum-check 1

/// The first sum-check (docs/PROTOCOL.md §4.3) with its first `J` rounds as passes over the rows.
/// Round `j < J`: every row's values are recomputed, the
/// blocks of `2^j` consecutive rows folded with `eq(r_0…r_{j−1}, ·)` (the tables bound `j` times),
/// and the round's sums taken over consecutive pairs of folded blocks, exactly as
/// [`ZeroCheckPoly::evals`] takes them over its tables. After round `J − 1` one more pass builds
/// the six tables at `2^{s−J}` and [`ZeroCheckPoly::resume`] runs the remaining rounds, binding in
/// place. The same round polynomials, challenges and finals as `ZeroCheckPoly` from round 0.
struct LeanZeroCheck<'a, S: MatSource> {
    src: &'a RowSrc<'a, S>,
    tau: Vec<Fe>,
    scale: Fe,
    j_target: usize,
    round: usize,
    rs: Vec<Fe>,
    resident: Option<ZeroCheckPoly>,
    /// Seconds of each pass (the evaluation passes, then the pass that builds the tables).
    passes: RefCell<Vec<f64>>,
    table_bytes: usize,
    /// The first error of a pass over the matrix source (a compact file that does not
    /// decode or hash to its record). The round polynomial cannot return it, so the prover checks
    /// it after the sum-check and stops; the passes after it read nothing.
    err: RefCell<Option<String>>,
}

impl<'a, S: MatSource> LeanZeroCheck<'a, S> {
    fn new(src: &'a RowSrc<'a, S>, tau: &[Fe], lambda: Fe, j: usize) -> Self {
        let mut z = LeanZeroCheck { src, tau: tau.to_vec(), scale: lambda, j_target: j.min(tau.len()), round: 0, rs: vec![], resident: None, passes: RefCell::new(vec![]), table_bytes: 0, err: RefCell::new(None) };
        if z.j_target == 0 {
            z.materialize();
        }
        z
    }

    fn finals(&self, m: &FieldMont) -> [Fe; 6] {
        self.resident.as_ref().expect("the last round leaves the tables resident").finals(m)
    }

    /// The first error of a pass, if any (the prover stops on it).
    fn take_err(&self) -> Option<String> {
        self.err.borrow_mut().take()
    }

    fn failed(&self) -> bool {
        self.err.borrow().is_some()
    }

    fn fail(&self, e: String) {
        let mut x = self.err.borrow_mut();
        if x.is_none() {
            *x = Some(e);
        }
    }

    /// The tables bound to `r_0…r_{J−1}`: entry `t` is `Σ_{u<2^J} eq(r, u)·g[t·2^J + u]`. One pass
    /// over each structure (blocks of whole groups of `2^J` rows), each block writing its own
    /// entries of the tables.
    fn materialize(&mut self) {
        if self.failed() {
            return;
        }
        let t0 = Instant::now();
        let src = self.src;
        let m = src.m;
        let jj = self.round;
        let w = 1usize << jj;
        let eqr = eq_prefix(&m, &self.rs, w);
        let zero = m.zero();
        let mut out: Vec<Vec<Fe>> = Vec::with_capacity(6);
        for exact in [false, true] {
            let rows = src.mats.rows(exact);
            let len = rows.div_ceil(w);
            let (mut a, mut b, mut c) = (vec![zero; len], vec![zero; len], vec![zero; len]);
            let slots = (Slots(a.as_mut_ptr()), Slots(b.as_mut_ptr()), Slots(c.as_mut_ptr()));
            let eqr = &eqr;
            let what = if exact { "sum-check 1, the tables' pass, exact structure" } else { "sum-check 1, the tables' pass, approximate structure" };
            let r = src.mats.blocks(exact, w, what, move |blk| {
                let slots = slots;
                let (t0, cnt) = (blk.r0 / w, blk.rows.div_ceil(w));
                if t0 + cnt > len {
                    return Err("sum-check 1: a block past the structure's rows".into());
                }
                let mut buf = vec![[zero; 3]; cnt * w];
                src.fill_block(exact, blk, &mut buf)?;
                for t in 0..cnt {
                    let g = &buf[t * w..(t + 1) * w];
                    let v = if w == 1 {
                        g[0]
                    } else {
                        let mut s = [zero; 3];
                        for (u, v) in g.iter().enumerate() {
                            for k in 0..3 {
                                if v[k] != zero {
                                    s[k] = m.add(s[k], m.mul(eqr[u], v[k]));
                                }
                            }
                        }
                        s
                    };
                    // SAFETY: the blocks are disjoint row ranges that start at multiples of w, so
                    // block (t0, cnt) writes the entries [t0, t0 + cnt) of the tables, below len,
                    // and no other block writes them.
                    unsafe {
                        *slots.0.0.add(t0 + t) = v[0];
                        *slots.1.0.add(t0 + t) = v[1];
                        *slots.2.0.add(t0 + t) = v[2];
                    }
                }
                Ok(())
            });
            if let Err(e) = r {
                self.fail(e);
                return;
            }
            out.push(a);
            out.push(b);
            out.push(c);
        }
        let rows: [Vec<Fe>; 6] = out.try_into().unwrap();
        let zc = ZeroCheckPoly::resume(rows, &self.tau, self.scale, jj);
        self.table_bytes = zc.table_bytes();
        self.resident = Some(zc);
        self.passes.borrow_mut().push(t0.elapsed().as_secs_f64());
    }

    /// One structure's part of round `j`'s sums over consecutive pairs of blocks of `2^j` rows:
    /// `Σ (A·B − C)²` at `X = 1…4` (approximate), or `Σ eq(τ_{>j}, i)·(A·B − C)` (exact). One pass
    /// over the structure in blocks of whole pairs.
    fn struct_evals(&self, exact: bool, eqr: &[Fe], es: Option<&EqSplit>) -> Result<[Fe; 4], String> {
        let src = self.src;
        let m = src.m;
        let z = m.zero();
        let w = eqr.len();
        let add4 = |a: [Fe; 4], b: [Fe; 4]| -> [Fe; 4] { std::array::from_fn(|t| m.add(a[t], b[t])) };
        let what = if exact { "sum-check 1, a round's pass, exact structure" } else { "sum-check 1, a round's pass, approximate structure" };
        let parts = src.mats.blocks(exact, 2 * w, what, |blk| {
            let (p0, np) = (blk.r0 / (2 * w), blk.rows.div_ceil(2 * w));
            let mut buf = vec![[z; 3]; np * 2 * w];
            src.fill_block(exact, blk, &mut buf)?;
            let fold = |base: usize, k: usize| -> Fe {
                if w == 1 {
                    return buf[base][k];
                }
                buf[base..base + w].iter().zip(eqr).fold(z, |s, (v, e)| if v[k] == z { s } else { m.add(s, m.mul(*e, v[k])) })
            };
            let mut acc = [z; 4];
            for i in p0..p0 + np {
                let base = (i - p0) * 2 * w;
                let (a0, a1, b0, b1, c0, c1) = (fold(base, 0), fold(base + w, 0), fold(base, 1), fold(base + w, 1), fold(base, 2), fold(base + w, 2));
                if a0 == z && a1 == z && b0 == z && b1 == z && c0 == z && c1 == z {
                    continue;
                }
                let (av, bv, cv) = (line4(&m, a0, a1), line4(&m, b0, b1), line4(&m, c0, c1));
                match es {
                    None => {
                        for t in 0..4 {
                            acc[t] = m.add(acc[t], m.sqr(m.sub(m.mul(av[t], bv[t]), cv[t])));
                        }
                    }
                    Some(es) => {
                        let e = es.at(&m, i);
                        for t in 0..4 {
                            acc[t] = m.add(acc[t], m.mul(e, m.sub(m.mul(av[t], bv[t]), cv[t])));
                        }
                    }
                }
            }
            Ok(acc)
        })?;
        Ok(parts.into_iter().fold([z; 4], add4))
    }
}

impl<S: MatSource> RoundPoly for LeanZeroCheck<'_, S> {
    fn vars_left(&self) -> usize {
        match &self.resident {
            Some(zc) => zc.vars_left(),
            None => self.tau.len() - self.round,
        }
    }

    fn evals(&self, m: &FieldMont) -> Vec<Fe> {
        if let Some(zc) = &self.resident {
            return zc.evals(m);
        }
        if self.failed() {
            return vec![m.zero(); 4];
        }
        let t0 = Instant::now();
        let j = self.round;
        let eqr = eq_prefix(m, &self.rs, 1usize << j);
        let approx = match self.struct_evals(false, &eqr, None) {
            Ok(x) => x,
            Err(e) => {
                self.fail(e);
                return vec![m.zero(); 4];
            }
        };
        let pairs_ex = self.src.mats.rows(true).div_ceil(2usize << j);
        let out = if pairs_ex == 0 {
            approx.to_vec()
        } else {
            let es = EqSplit::new(m, &self.tau[j + 1..], pairs_ex);
            let exact = match self.struct_evals(true, &eqr, Some(&es)) {
                Ok(x) => x,
                Err(e) => {
                    self.fail(e);
                    return vec![m.zero(); 4];
                }
            };
            let eq_x = line4(m, m.sub(m.one(), self.tau[j]), self.tau[j]);
            (0..4).map(|t| m.add(approx[t], m.mul(m.mul(self.scale, eq_x[t]), exact[t]))).collect()
        };
        self.passes.borrow_mut().push(t0.elapsed().as_secs_f64());
        out
    }

    fn bind(&mut self, r: Fe, m: &FieldMont) {
        if let Some(zc) = self.resident.as_mut() {
            zc.bind(r, m);
            return;
        }
        self.scale = m.mul(self.scale, eq_ff(m, self.tau[self.round], r));
        self.rs.push(r);
        self.round += 1;
        if self.round == self.j_target {
            self.materialize();
        }
    }
}

// -------------------------------------------------------------------------------- sum-check 2

/// The column table of the second sum-check (`fast::sc2_table`'s live segments, the same values):
/// `eq(α, r)` from two half tables, the explicit entries put into buckets one batch of rows at a
/// time (the batches of the matrix source, [`MatSource::batches`]; the live segments from
/// [`MatSource::columns`]), the rounding rows' entries one group of runs at a time, the margin
/// block's one group of decisions at a time. `dicts`: the six files' numerators over `F_q` (empty for
/// the CSRs).
#[allow(clippy::too_many_arguments)]
fn sc2_table<S: MatSource>(m: &FieldMont, inst: &Instance, mats: &S, dicts: &[Vec<Fe>; 6], desc: &DescRows, margin: Option<&MarginCtx>, alpha: &[Fe], gamma: Fe, c: usize) -> Result<Sc2Table, String> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let l = &inst.layout;
    let w = 1usize << c;
    let nseg = inst.col_span.div_ceil(w).max(1);
    // The live segments: fast::sc2_table's marks, the same set. A column past the span (only a
    // changed compact file can name one) is an error, not a panic.
    let mark: Vec<AtomicBool> = (0..nseg).map(|_| AtomicBool::new(false)).collect();
    let past = AtomicBool::new(false);
    let set = |col: u64| match mark.get((col as usize) >> c) {
        Some(x) => x.store(true, Ordering::Relaxed),
        None => past.store(true, Ordering::Relaxed),
    };
    mats.columns(c, &set)?;
    if past.load(Ordering::Relaxed) {
        return Err("sum-check 2: a matrix entry names a column past the instance's column span".into());
    }
    inst.round.par_iter().for_each(|rb| {
        let b = &inst.prod[rb.p];
        if rb.support.is_some() {
            for (i, j, _, opos) in rb.supported_entries(b) {
                set(b.block.pos(i, j));
                set(l.w.col(opos));
            }
        } else {
            for i in 0..b.m {
                for j in 0..b.n {
                    set(b.block.pos(i, j));
                    set(l.w.col(rb.out.piece_of(i, j).unwrap().pos(i, j)));
                }
            }
        }
        if let Some(bp) = &rb.bias {
            for j in 0..b.n {
                set(l.theta.col(bp.piece_of(0, j).unwrap().pos(0, j)));
            }
        }
    });
    if !inst.round.is_empty() {
        set(l.c_one);
    }
    if let Some(mb) = &inst.margin {
        mb.columns(inst, &set);
    }
    let live: Vec<usize> = (0..nseg).filter(|&s| mark[s].load(Ordering::Relaxed)).collect();
    drop(mark);
    let mut idx = vec![u32::MAX; nseg];
    for (i, &s) in live.iter().enumerate() {
        idx[s] = i as u32;
    }
    let total = live.len() << c;
    let at = |col: usize| ((idx[col >> c] as usize) << c) | (col & (w - 1));
    // The same, checked: an entry's column in a live segment (always, for the instance's matrices).
    let at_checked = |col: u32| -> Result<usize, String> {
        match idx.get(col as usize >> c) {
            Some(&i) if i != u32::MAX => Ok(((i as usize) << c) | (col as usize & (w - 1))),
            _ => Err("sum-check 2: a matrix entry outside the live segments (a changed compact file)".into()),
        }
    };
    let zero = m.zero();
    let mut tl = vec![zero; total];
    let ea = EqSplit::new(m, alpha, inst.m().max(inst.m_ex()));
    // Buckets of 2^bs compact entries, as fast::sc2_table makes them; per batch of the source, its
    // tasks (row ranges) counted, then written, each phase in parallel over the tasks.
    let bs = (64 - (total.max(2) as u64 - 1).leading_zeros()).saturating_sub(12) as usize;
    let nb = total.div_ceil(1usize << bs).max(1);
    let dc_inv = m.inv(pow2(m, inst.par.grids.f_c));
    let mut coef = dc_inv;
    for i in 0..6 {
        let (dict, dn) = (&dicts[i], dicts[i].len());
        let what = format!("sum-check 2, the column table, {}", super::instance::MATRIX_LABELS[i]);
        mats.batches(i, &what, |tasks| {
            let counts: Vec<Vec<usize>> = tasks
                .par_iter()
                .map(|t| -> Result<Vec<usize>, String> {
                    let mut cnt = vec![0usize; nb];
                    t.each(|_, row| {
                        row.check_ix(dn)?;
                        let mut e = Ok(());
                        row.each_col(|col| match at_checked(col) {
                            Ok(x) => cnt[x >> bs] += 1,
                            Err(x) => e = Err(x),
                        });
                        e
                    })?;
                    Ok(cnt)
                })
                .collect::<Result<_, _>>()?;
            let mut start = vec![0usize; nb + 1];
            let mut off: Vec<Vec<usize>> = vec![vec![0; nb]; tasks.len()];
            let mut run = 0usize;
            for b in 0..nb {
                start[b] = run;
                for (t, cnt) in counts.iter().enumerate() {
                    off[t][b] = run;
                    run += cnt[b];
                }
            }
            start[nb] = run;
            drop(counts);
            let nnz = run;
            if nnz == 0 {
                return Ok(());
            }
            let mut ci = vec![0u32; nnz];
            let mut cv = vec![zero; nnz];
            let (pi, pv) = (Slots(ci.as_mut_ptr()), Slots(cv.as_mut_ptr()));
            let ea = &ea;
            tasks.par_iter().zip(off.into_par_iter()).try_for_each(move |(t, mut o)| -> Result<(), String> {
                let (pi, pv) = (pi, pv);
                t.each(|r, row| {
                    if row.is_empty() {
                        return Ok(());
                    }
                    let wr = m.mul(ea.at(m, r), coef);
                    row.try_each_fe(m, dict, |col, a| {
                        // The counting phase checked every column and index of these same bytes.
                        let x = at(col as usize);
                        let slot = &mut o[x >> bs];
                        // SAFETY: the slot ranges of different (task, bucket) pairs are disjoint
                        // and inside [0, nnz): the counts are exactly these writes (the same
                        // entries, decoded from the same bytes, both phases checked).
                        unsafe {
                            *pi.0.add(*slot) = x as u32;
                            *pv.0.add(*slot) = m.mul(wr, a);
                        }
                        *slot += 1;
                    })
                })
            })?;
            tl.par_chunks_mut(1usize << bs).enumerate().for_each(|(b, chunk)| {
                let base = b << bs;
                for k in start[b]..start[b + 1] {
                    let x = ci[k] as usize - base;
                    chunk[x] = m.add(chunk[x], cv[k]);
                }
            });
            Ok(())
        })?;
        coef = m.mul(coef, gamma);
    }
    // The rounding rows (add_rounding_to_table's entries): A gives w·g_p at the product column and
    // w at the bias, B gives γ·w at c_one, C gives γ²·w at Ŷ_ij, with w = eq(α, r). One group of
    // runs at a time; the entries of a group are added in order.
    let g2 = m.sqr(gamma);
    let mut one = zero;
    let mut gi = 0usize;
    const GROUP: u64 = 1 << 20;
    while gi < desc.approx.len() {
        let mut gj = gi;
        let mut rows = 0u64;
        while gj < desc.approx.len() && (gj == gi || rows + desc.approx[gj].len <= GROUP) {
            rows += desc.approx[gj].len;
            gj += 1;
        }
        let parts: Vec<(Vec<(u32, Fe)>, Fe)> = desc.approx[gi..gj]
            .par_iter()
            .map(|run| {
                let rb = &inst.round[run.rb.unwrap() as usize];
                let b = &inst.prod[rb.p];
                let gf = m.mul(m.from_i128(rb.g), dc_inv);
                let mut out = Vec::with_capacity(3 * run.len as usize);
                let mut o = zero;
                for t in 0..run.len {
                    let (i, j) = run.at(t);
                    let wr = ea.at(m, (run.row0 + t) as usize);
                    out.push((at(b.block.pos(i, j) as usize) as u32, m.mul(wr, gf)));
                    if let Some(bp) = &rb.bias {
                        out.push((at(l.theta.col(bp.piece_of(0, j).unwrap().pos(0, j)) as usize) as u32, wr));
                    }
                    o = m.add(o, wr);
                    out.push((at(l.w.col(run.out.pos(i, j)) as usize) as u32, m.mul(g2, wr)));
                }
                (out, o)
            })
            .collect();
        for (out, o) in parts {
            for (x, v) in out {
                tl[x as usize] = m.add(tl[x as usize], v);
            }
            one = m.add(one, o);
        }
        gi = gj;
    }
    if !inst.round.is_empty() {
        let x = at(l.c_one as usize);
        tl[x] = m.add(tl[x], m.mul(gamma, one));
    }
    if let Some(mc) = margin {
        margin_add_to(m, inst, mc, &ea, gamma, |col, v| {
            let x = at(col as usize);
            tl[x] = m.add(tl[x], v);
        });
    }
    Ok(Sc2Table { live, tl, nseg, c })
}

/// `MarginBlock::add_to` with `eq(α, ·)` from two half tables and the decisions in groups: the same
/// entries (their sum at a column does not depend on the order).
fn margin_add_to<P: FnMut(u64, Fe)>(m: &FieldMont, inst: &Instance, mc: &MarginCtx, ea: &EqSplit, gamma: Fe, mut put: P) {
    let (mb, y) = (mc.mb, &mc.y);
    let l = &inst.layout;
    let g3 = m.mul(m.sqr(gamma), gamma);
    let (g4, g5) = (m.mul(g3, gamma), m.mul(m.sqr(gamma), g3));
    let neg_g3 = m.neg(g3);
    let t = m.mul(m.from_i128(mb.a_t), m.inv(pow2(m, inst.par.grids.f_c)));
    let (mut all, mut all_y) = (m.zero(), m.zero());
    let group = (1usize << 22).div_ceil(mb.v.max(1) as usize).max(1) as u64;
    let mut p0 = 0u64;
    while p0 < mb.n_dec {
        let p1 = (p0 + group).min(mb.n_dec);
        let parts: Vec<(Vec<(u64, Fe)>, Fe, Fe)> = (p0..p1)
            .into_par_iter()
            .map(|p| {
                let yp = y[p as usize];
                let mut out = Vec::with_capacity(2 * mb.v as usize);
                let (mut s, mut wy) = (m.zero(), m.zero());
                for k in 0..mb.v {
                    let w = ea.at(m, mb.rows.pos(p, k) as usize);
                    out.push((l.w.col(mb.logits.pos(p, k)), m.mul(neg_g3, w)));
                    out.push((l.w.col(mb.vals.pos(p, k)), m.mul(g5, w)));
                    s = m.add(s, w);
                    if k == yp {
                        wy = w;
                    }
                }
                (out, s, wy)
            })
            .collect();
        for (p, (out, s, wy)) in (p0..p1).zip(parts) {
            for (c, v) in out {
                put(c, v);
            }
            put(l.w.col(mb.pos_u(p)), m.mul(g3, s));
            all = m.add(all, s);
            all_y = m.add(all_y, wy);
        }
        p0 = p1;
    }
    put(mb.c_r, m.mul(neg_g3, all));
    put(l.c_one, m.sub(m.mul(g4, all), m.mul(g3, m.mul(t, m.sub(all, all_y)))));
}

/// `h(1), h(2)` of `Σ a·b` in its lowest variable, skipping the pairs where `a` is zero (as
/// `ProdPoly::evals` does with `a` its first table).
fn pair_evals(m: &FieldMont, a: &[Fe], b: &[Fe]) -> [Fe; 2] {
    let z = m.zero();
    let n = a.len().div_ceil(2).min(b.len().div_ceil(2));
    (0..n)
        .into_par_iter()
        .with_min_len(1 << 12)
        .fold(
            || [z; 2],
            |mut acc, i| {
                let (a0, a1) = (a[2 * i], a.get(2 * i + 1).copied().unwrap_or(z));
                if a0 == z && a1 == z {
                    return acc;
                }
                let (b0, b1) = (b[2 * i], b.get(2 * i + 1).copied().unwrap_or(z));
                acc[0] = m.add(acc[0], m.mul(a1, b1));
                acc[1] = m.add(acc[1], m.mul(m.sub(m.add(a1, a1), a0), m.sub(m.add(b1, b1), b0)));
                acc
            },
        )
        .reduce(|| [z; 2], |x, y| [m.add(x[0], y[0]), m.add(x[1], y[1])])
}

/// `fast::SegProdPoly::from_live` with `z` read through its blocks: round 0 reads `T`'s live
/// segments and `z` on them in place; its bind halves `T` in place and makes `z′` (half the live
/// entries); rounds `1…c−1` bind both in place; after round `c − 1` each segment is one entry, the
/// dead ones' `z` folded from the blocks. The same round polynomials, challenges and finals as
/// `SegProdPoly` (and the dense `ProdPoly`) on `(T, z)`.
pub struct LeanSegProd<'z> {
    c: usize,
    vars: usize,
    round: usize,
    nseg: usize,
    live: Vec<usize>,
    tl: Vec<Fe>,
    zl: Vec<Fe>,
    z: &'z ZCols,
    rs: Vec<Fe>,
    p2: Option<ProdPoly>,
    pub live_entries: usize,
    pub segments: usize,
}

impl<'z> LeanSegProd<'z> {
    pub fn new(t: Sc2Table, z: &'z ZCols, vars: usize) -> LeanSegProd<'z> {
        let Sc2Table { live, tl, nseg, c } = t;
        assert!(c >= 1 && c <= vars && (nseg << c) <= 1usize << vars && tl.len() == live.len() << c);
        let live_entries = tl.len();
        LeanSegProd { c, vars, round: 0, nseg, live, tl, zl: vec![], z, rs: vec![], p2: None, live_entries, segments: nseg }
    }

    pub fn finals(&self, m: &FieldMont) -> (Fe, Fe) {
        self.p2.as_ref().expect("LeanSegProd: finals before every round").finals(m)[0]
    }

    /// The bytes held by `T` and `z′`.
    pub fn bytes(&self) -> usize {
        16 * (self.tl.capacity() + self.zl.capacity())
    }

    fn collapse(&mut self, m: &FieldMont) {
        let zero = m.zero();
        let w = 1usize << self.c;
        let eqc = eq_prefix(m, &self.rs, w);
        let mut is_live = vec![false; self.nseg];
        for &s in &self.live {
            is_live[s] = true;
        }
        let z = self.z;
        let mut z2: Vec<Fe> = (0..self.nseg).into_par_iter().with_min_len(16).map(|s| if is_live[s] { zero } else { z.dot(m, (s * w) as u64, &eqc) }).collect();
        let mut t2 = vec![zero; self.nseg];
        for (i, &s) in self.live.iter().enumerate() {
            t2[s] = self.tl.get(i).copied().unwrap_or(zero);
            z2[s] = self.zl.get(i).copied().unwrap_or(zero);
        }
        self.tl = vec![];
        self.zl = vec![];
        self.p2 = Some(ProdPoly::new(vec![(t2, z2)], self.vars));
    }
}

impl RoundPoly for LeanSegProd<'_> {
    fn vars_left(&self) -> usize {
        self.vars
    }

    fn evals(&self, m: &FieldMont) -> Vec<Fe> {
        if let Some(p2) = &self.p2 {
            return p2.evals(m);
        }
        if self.round > 0 {
            return pair_evals(m, &self.tl, &self.zl).to_vec();
        }
        // Round 0: T on its live segments, z read through the blocks.
        let z0 = m.zero();
        let w = 1usize << self.c;
        let r = self
            .live
            .par_iter()
            .enumerate()
            .with_min_len(4)
            .fold(
                || ([z0; 2], vec![z0; w]),
                |(mut acc, mut zb), (i, &s)| {
                    self.z.read((s * w) as u64, &mut zb);
                    let t = &self.tl[i * w..(i + 1) * w];
                    for u in 0..w / 2 {
                        let (a0, a1) = (t[2 * u], t[2 * u + 1]);
                        if a0 == z0 && a1 == z0 {
                            continue;
                        }
                        let (b0, b1) = (zb[2 * u], zb[2 * u + 1]);
                        acc[0] = m.add(acc[0], m.mul(a1, b1));
                        acc[1] = m.add(acc[1], m.mul(m.sub(m.add(a1, a1), a0), m.sub(m.add(b1, b1), b0)));
                    }
                    (acc, zb)
                },
            )
            .map(|(a, _)| a)
            .reduce(|| [z0; 2], |x, y| [m.add(x[0], y[0]), m.add(x[1], y[1])]);
        r.to_vec()
    }

    fn bind(&mut self, r: Fe, m: &FieldMont) {
        assert!(self.vars > 0);
        self.vars -= 1;
        if let Some(p2) = self.p2.as_mut() {
            p2.bind(r, m);
            return;
        }
        if self.round == 0 {
            let w = 1usize << self.c;
            let z0 = m.zero();
            let mut zl = vec![z0; self.live.len() * w / 2];
            let z = self.z;
            zl.par_chunks_mut(w / 2).zip(self.live.par_iter()).for_each_init(
                || vec![z0; w],
                |zb, (out, &s)| {
                    z.read((s * w) as u64, zb);
                    for (u, o) in out.iter_mut().enumerate() {
                        *o = m.add(zb[2 * u], m.mul(r, m.sub(zb[2 * u + 1], zb[2 * u])));
                    }
                },
            );
            self.zl = zl;
        } else {
            bind_in_place(&mut self.zl, r, m);
        }
        bind_in_place(&mut self.tl, r, m);
        self.rs.push(r);
        self.round += 1;
        if self.round == self.c {
            self.collapse(m);
        }
    }
}

// -------------------------------------------------------------------------------- final claims

/// The six `M̃_i(α, β)` (`fast::eval_matrices`, the same values): the explicit entries from the
/// matrix source ([`MatSource::eval6`]: the evaluation with `eq(α, ·)` from two half tables
/// for the CSRs, the streamed one for the compact files), then the rounding blocks' closed
/// form.
fn eval_matrices<S: MatSource>(m: &FieldMont, inst: &Instance, mats: &S, alpha: &[Fe], beta: &[Fe]) -> Result<[Fe; 6], String> {
    let mut u = mats.eval6(m, inst, alpha, beta)?;
    let r = rounding_eval(m, inst, alpha, beta);
    for i in 0..3 {
        u[i] = m.add(u[i], r[i]);
    }
    Ok(u)
}

/// The oracle's claim from its block: `⟨eq(ρ, ·), z⟩ + ω(ρ)`, which is
/// `D^{−1}·Σ_{x<c·ℓ₁} f⁺[x]·eq(ρ, x)` (`typed::claim`) for `z[x] = f[x]·D^{−1}`.
fn claim_from_block(m: &FieldMont, p: &bitz::typed::Params, z: &[Fe], rho: &[Fe]) -> Fe {
    let es = EqSplit::new(m, rho, z.len());
    let zero = m.zero();
    let s = z
        .par_iter()
        .enumerate()
        .with_min_len(1 << 14)
        .fold(|| zero, |acc, (x, v)| if *v == zero { acc } else { m.add(acc, m.mul(*v, es.at(m, x))) })
        .reduce(|| zero, |a, b| m.add(a, b));
    m.add(s, omega(m, p, rho))
}

// ------------------------------------------------------------------------- the claim reductions

/// `Σ_x z(x)·V(x)` over `vars` variables (degree 2) with `z` and `V` held on the prefix where `z`
/// can be nonzero (`⌈n/2^j⌉` entries in round `j`), both bound in place. Past the prefix `z` is 0
/// and `V` is its `eq` part alone, `Σ_c φ_c·Π_{l<j} eq(β_{c,l}, r_l)·eq(β_{c,≥j}, x)`: a round reads
/// it at the one index just past an odd prefix. The same round polynomials, challenges and finals
/// as `fast::FusedPair` (and `ProdPoly`) on `(z, V)` padded to `2^vars`.
pub struct PrefixPair {
    z: Vec<Fe>,
    v: Vec<Fe>,
    /// `(φ_c·Π_{l<j} eq(β_{c,l}, r_l), β_c)` for every claim `c` with an `eq` vector.
    tails: Vec<(Fe, Vec<Fe>)>,
    j: usize,
    vars: usize,
}

impl PrefixPair {
    pub fn new(z: Vec<Fe>, v: Vec<Fe>, tails: Vec<(Fe, Vec<Fe>)>, vars: usize) -> PrefixPair {
        assert!(z.len() == v.len() && (vars >= usize::BITS as usize || z.len() <= 1usize << vars), "PrefixPair: z and V on the same prefix of 2^vars");
        PrefixPair { z, v, tails, j: 0, vars }
    }

    /// `V` at index `i ≥ prefix` in the current round: its `eq` part.
    fn tail(&self, m: &FieldMont, i: u64) -> Fe {
        let left = self.vars;
        if left < 64 && i >> left != 0 {
            return m.zero();
        }
        self.tails.iter().fold(m.zero(), |s, (c, pt)| m.add(s, m.mul(*c, crate::blocks::eq_at(m, &pt[self.j..], i))))
    }

    pub fn finals(&self, m: &FieldMont) -> (Fe, Fe) {
        assert_eq!(self.vars, 0);
        let z = self.z.first().copied().unwrap_or(m.zero());
        let v = match self.v.first() {
            Some(v) => *v,
            None => self.tail(m, 0),
        };
        (z, v)
    }

    pub fn bytes(&self) -> usize {
        16 * (self.z.capacity() + self.v.capacity())
    }
}

impl RoundPoly for PrefixPair {
    fn vars_left(&self) -> usize {
        self.vars
    }

    fn evals(&self, m: &FieldMont) -> Vec<Fe> {
        let zr = m.zero();
        let p = self.z.len();
        let past = if p % 2 == 1 { self.tail(m, p as u64) } else { zr };
        let (z, v) = (&self.z, &self.v);
        (0..p.div_ceil(2))
            .into_par_iter()
            .with_min_len(1 << 12)
            .fold(
                || [zr; 2],
                |mut acc, i| {
                    let (a0, a1) = (z[2 * i], z.get(2 * i + 1).copied().unwrap_or(zr));
                    if a0 == zr && a1 == zr {
                        return acc;
                    }
                    let (b0, b1) = (v[2 * i], v.get(2 * i + 1).copied().unwrap_or(past));
                    acc[0] = m.add(acc[0], m.mul(a1, b1));
                    acc[1] = m.add(acc[1], m.mul(m.sub(m.add(a1, a1), a0), m.sub(m.add(b1, b1), b0)));
                    acc
                },
            )
            .reduce(|| [zr; 2], |x, y| [m.add(x[0], y[0]), m.add(x[1], y[1])])
            .to_vec()
    }

    fn bind(&mut self, r: Fe, m: &FieldMont) {
        assert!(self.vars > 0);
        let p = self.z.len();
        let past = if p % 2 == 1 { Some(self.tail(m, p as u64)) } else { None };
        bind_in_place(&mut self.z, r, m);
        bind_in_place(&mut self.v, r, m);
        // bind_in_place took V past the prefix as 0; the entry there is its eq part.
        if let (Some(t), Some(last)) = (past, self.v.last_mut()) {
            *last = m.add(*last, m.mul(r, t));
        }
        for (c, pt) in self.tails.iter_mut() {
            *c = m.mul(*c, eq_ff(m, pt[self.j], r));
        }
        self.j += 1;
        self.vars -= 1;
    }
}

/// `claims::reduce_prove` on a block held as a prefix of `n_⋆^used` entries ([`PrefixPair`]),
/// with `V` on the same prefix. `claim_at`: the oracle's claim at `ϱ` (`θ`); `None` takes
/// `y′ = z̃(ϱ) + ω(ϱ)` from the reduction's own final value (`w`, whose integers are gone). The
/// same messages.
#[allow(clippy::too_many_arguments)]
fn reduce_prove(
    m: &FieldMont,
    q: u128,
    tr: &mut Transcript,
    p: &bitz::typed::Params,
    list: &[Claim],
    phi: &[Fe],
    z: Vec<Fe>,
    claim_at: Option<&(dyn Fn(&[u128]) -> u128 + Sync)>,
    honest: bool,
    notes: &mut Vec<String>,
) -> Result<(Vec<Vec<u128>>, u128, Reduced), String> {
    let e0 = batched_value(m, list, phi);
    let name = claims::label(p.oracle);
    let tag = format!("{name}/sc");
    let t0 = Instant::now();
    let v = super::fast::reduction_table(m, list, phi, z.len());
    let tails: Vec<(Fe, Vec<Fe>)> = list
        .iter()
        .zip(phi)
        .filter_map(|(c, f)| match &c.vec {
            ClaimVec::Eq(pt) => Some((*f, pt.clone())),
            _ => None,
        })
        .collect();
    let mut poly = PrefixPair::new(z, v, tails, p.k);
    let bytes = poly.bytes();
    let t1 = t0.elapsed().as_secs_f64();
    let (polys, rho, e) = sumcheck::prove(&mut poly, m, q, tr, &tag, e0);
    let (z_rho, v_rho) = poly.finals(m);
    drop(poly);
    let rho_c: Vec<u128> = rho.iter().map(|x| canon(m, *x)).collect();
    let y_c = match claim_at {
        Some(f) => f(&rho_c),
        None => canon(m, m.add(z_rho, omega(m, p, &rho))),
    };
    notes.push(format!("lean {name}: z and V on {} entries ({:.3} GiB), table {t1:.3} s, rounds {:.3} s; y′ {}", bytes / 32, bytes as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64() - t1, if claim_at.is_some() { "from the oracle" } else { "= z̃(ϱ) + ω(ϱ)" }));
    let y_prime = m.to_mont(y_c);
    tr.absorb(&format!("{name}/y"), &fe_bytes(y_c));
    if honest {
        if v_rho != batched_eval(m, list, phi, &rho) {
            return Err(format!("prover self-check ({name}): Ṽ(ϱ) from the sum-check ≠ Σ φ·ṽ(ϱ)"));
        }
        if z_rho != m.sub(y_prime, omega(m, p, &rho)) || e != m.mul(v_rho, z_rho) {
            return Err(format!("prover self-check ({name}): e ≠ Ṽ(ϱ)·(y′ − ω(ϱ))"));
        }
    }
    Ok((polys, y_c, Reduced { rho, y_prime }))
}

// -------------------------------------------------------------------------------- the prover

/// The exactness abort's message (`prover::exactness_error`).
fn exactness_error(inst: &Instance, count: u64, first: usize) -> String {
    let src = match (inst.exact_src.get(first), inst.margin.as_ref().and_then(|mb| mb.row_of(first as u64))) {
        (Some(r), _) => format!(" (row {r} of the export)"),
        (None, Some((p, k))) => format!(" (the margin row of decision {p}, token {k}: u − z − T·[k ≠ y] − R_w ≠ v, docs/PROTOCOL.md §3.7)"),
        (None, None) => String::new(),
    };
    format!("exactness: exact row {first}{src} has a nonzero integer residual; {count} exact row(s) do")
}

fn gib(b: usize) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// Where the lean prover reads the six matrices.
#[derive(Clone, Copy)]
pub enum MatsIn<'a> {
    /// The instance's CSRs (`--matrices memory`).
    Memory,
    /// The compact files of a shape record, streamed in five passes (`--matrices stream --shape S`);
    /// the instance may be hollow (`stream::load_stream`): no CSR is read or built.
    Stream(&'a ShapeStream),
    /// The six matrices that an instance with templates stands for (`super::tmpl::expand`), held
    /// apart from the instance: its digest stays that of the templates.
    Expanded(&'a [Csr; 6]),
    /// An instance with templates: its rows are made from them in every pass (`super::matgen`).
    Templates,
}

/// The lean prover: `prove_core`'s messages, computed as the module docs say. `j` is `J`. The
/// matrices are the instance's CSRs.
pub fn prove(inst: InstIn, st: &Statement, f: FIn, theta: &ThetaOracle, knobs: &Knobs, tm: &mut Timings, j: usize) -> Result<CoreOutput, String> {
    prove_from(inst, MatsIn::Memory, st, f, theta, knobs, tm, j)
}

/// The lean prover on a hollow instance (`stream::load_stream`) with the shape record's
/// compact files as its matrices (`ni-prove --matrices stream --shape S`). The same messages.
#[allow(clippy::too_many_arguments)]
pub fn prove_stream(inst: &mut Instance, sh: &ShapeStream, st: &Statement, f: Vec<i128>, theta: &ThetaOracle, knobs: &Knobs, tm: &mut Timings, j: usize) -> Result<CoreOutput, String> {
    prove_from(InstIn::Owned(inst), MatsIn::Stream(sh), st, FIn::Owned(f), theta, knobs, tm, j)
}

/// The lean prover on an instance with templates, with their expansion as its matrices. The
/// same messages: the first round is over the template instance's digest.
#[allow(clippy::too_many_arguments)]
pub fn prove_expanded(inst: InstIn, mats: &[Csr; 6], st: &Statement, f: FIn, theta: &ThetaOracle, knobs: &Knobs, tm: &mut Timings, j: usize) -> Result<CoreOutput, String> {
    prove_from(inst, MatsIn::Expanded(mats), st, f, theta, knobs, tm, j)
}

/// The lean prover on an instance with templates, its rows made from them in every pass. The same
/// messages as [`prove_expanded`].
pub fn prove_templates(inst: InstIn, st: &Statement, f: FIn, theta: &ThetaOracle, knobs: &Knobs, tm: &mut Timings, j: usize) -> Result<CoreOutput, String> {
    prove_from(inst, MatsIn::Templates, st, f, theta, knobs, tm, j)
}

/// The lean prover with its matrices from `mats` ([`prove`], [`prove_stream`], [`prove_expanded`] and
/// [`prove_templates`]).
#[allow(clippy::too_many_arguments)]
pub fn prove_from(mut inst: InstIn, mats: MatsIn, st: &Statement, f: FIn, theta: &ThetaOracle, knobs: &Knobs, tm: &mut Timings, j: usize) -> Result<CoreOutput, String> {
    if knobs.cheat != Cheat::None || knobs.view.is_some() || knobs.view_prod.is_some() {
        return Err("the lean prover (BITZ_LEAN=1, --prover lean) runs the honest prover (with --claim-s, --no-exact-abort or --zero-rows); a test prover (--cheat, a view of its own) runs with the reference prover (BITZ_LEAN=0 or --prover reference; ni-prove takes it by itself for --cheat when neither is given)".into());
    }
    let mut log = StageLog::default();
    let mut notes: Vec<String> = vec![format!("lean prover (BITZ_LEAN=1): J = {j}")];
    let honest = knobs.honest();
    if matches!(mats, MatsIn::Stream(_)) && super::fast::reference() {
        return Err("--matrices stream reads the matrices through the lean passes only: --reference-paths is refused with it".into());
    }
    if matches!(mats, MatsIn::Expanded(_) | MatsIn::Templates) && super::fast::reference() {
        return Err("--reference-paths reads the instance's own matrices: it is refused for an instance with templates".into());
    }
    let i0 = inst.get();
    match mats {
        MatsIn::Memory if !i0.templates.is_empty() => {
            return Err("an instance with templates: its matrices are not the instance's CSRs; the lean prover makes them from the templates (lean::prove_templates) or takes their expansion (lean::prove_expanded)".into());
        }
        MatsIn::Memory => i0.assert_parameters()?,
        MatsIn::Expanded(x) => {
            i0.assert_parameters()?;
            if x.iter().zip(i0.matrices()).any(|(a, b)| a.rows != b.rows || a.is_hollow()) {
                return Err("the expanded matrices are not the instance's: another number of rows".into());
            }
            notes.push(format!("lean matrices: {} templates expanded into six matrices of {} entries, held in memory", i0.templates.len(), x.iter().map(|m| m.nnz()).sum::<usize>()));
        }
        MatsIn::Templates => {
            i0.assert_parameters()?;
            notes.push(format!("lean matrices: {} templates, their rows made in every pass; no matrix is held", i0.templates.len()));
        }
        MatsIn::Stream(sh) => {
            // The split of docs/FORMAT.md ("Changes", 2026-12-20, "§12 in stream mode"): the descriptor checks per
            // proof; the matrix checks ran once, when the record was made, against the frame that
            // check_instance compares with this instance's.
            i0.assert_descriptors()?;
            sh.check_instance(i0)?;
            notes.push(format!("lean matrices (--matrices stream): the compact files of the shape record {} (record_sha256 {}…), {} bytes, streamed in every pass", sh.dir.display(), &hexs(&sh.rec.record_sha256)[..16], sh.compact_bytes()));
        }
    }
    i0.check_statement(st)?;
    budget::check(i0)?;
    if *theta.params() != i0.theta.params || theta.cm() != i0.theta.cm {
        return Err("the weight oracle this prover holds is not the one the instance pins (parameters or cm differ)".into());
    }

    // ------------------------------------------------------------ Π_IOR up to the final claims
    let (a, report) = {
        let inst = inst.get();
        match mats {
            MatsIn::Memory => {
                let src = CsrMats::of(inst);
                (ior(&src, inst, st, f, theta, knobs, tm, j, honest, &mut log, &mut notes)?, src.report())
            }
            MatsIn::Expanded(x) => {
                let src = CsrMats::from_matrices(x.each_ref());
                let mut report = src.report();
                report["mode"] = "templates, expanded in memory".into();
                report["what"] = "the templates' expansion and the remainder (tmpl::expand)".into();
                (ior(&src, inst, st, f, theta, knobs, tm, j, honest, &mut log, &mut notes)?, report)
            }
            MatsIn::Templates => {
                let t = Instant::now();
                let src = TmplMats::new(inst)?;
                tm.push("the templates' row programs", t);
                (ior(&src, inst, st, f, theta, knobs, tm, j, honest, &mut log, &mut notes)?, src.report())
            }
            MatsIn::Stream(sh) => {
                let src = CmatMats::new(sh, inst)?;
                let a = ior(&src, inst, st, f, theta, knobs, tm, j, honest, &mut log, &mut notes)?;
                (a, src.report())
            }
        }
    };
    if let Some(n) = report["bytes_read"].as_u64() {
        notes.push(format!("lean matrices: {} streamed pass(es), {:.3} GB read, every compact file hashed to the record in every pass", report["passes"].as_array().map_or(0, |p| p.len()), n as f64 / 1e9));
    }

    // ------------------------------------------------------------------ the matrices go
    let (t, e0) = (Instant::now(), epoch());
    if let Some(b) = inst.drop_matrices().filter(|b| *b > 0) {
        notes.push(format!("lean: the six matrices ({:.3} GiB) dropped after the final claims", gib(b)));
    }
    log.push(tm, "drop the matrices", t, e0);
    let inst = inst.get();
    let IorA { wo, mut tr, m, q, s, true_s, max_e, exact_nonzero, bitmap, product_digest, sc1, v_c, sc2, fin, beta, c0, y_theta, y_w, zc } = a;

    // ------------------------------------------------- Π_prod, the batching, the reductions
    let ids = token_list(&st.prompt_ids, &st.reply_ids);
    let ZCols { w: z_w, th: z_theta, low, .. } = zc;
    drop(low);
    if honest && inst.prod.is_empty() && c0 != m.zero() {
        return Err("prover self-check: c_0 ≠ 0 (u_z disagrees with ℓ_pub and the two oracle blocks)".into());
    }
    let (t, e0) = (Instant::now(), epoch());
    let (prod_sc, factors, fc) = super::prod::prove_prod(&m, q, &mut tr, inst, &ids, &beta, c0, &z_theta, &z_w, honest, tm)?;
    log.mark("Π_prod (sum-check and factor values)", t, e0);
    let (mut lt, mut lw) = first_claims(&m, inst, &beta, y_theta, y_w);
    lt.extend(fc.theta);
    lw.extend(fc.w);
    let (pt, pw) = claims::batching(&m, q, &mut tr, lt.len(), lw.len());
    let (t, e0) = (Instant::now(), epoch());
    let claim_theta = |rho: &[u128]| theta.claim(q, rho);
    let (red_theta, y_theta_prime, rt) = reduce_prove(&m, q, &mut tr, &inst.theta.params, &lt, &pt, z_theta, Some(&claim_theta), honest, &mut notes)?;
    log.push(tm, "reduction θ", t, e0);
    let (t, e0) = (Instant::now(), epoch());
    let (red_w, y_w_prime, rw) = reduce_prove(&m, q, &mut tr, &inst.w, &lw, &pw, z_w, None, honest, &mut notes)?;
    log.push(tm, "reduction w", t, e0);
    let stage = StageProof { prod_sc, factors, red_theta, y_theta_prime, red_w, y_w_prime };

    // ------------------------------------------------------------------ the two openings
    let cv = |x: &[Fe]| -> Vec<u128> { x.iter().map(|e| canon(&m, *e)).collect() };
    let (t, e0) = (Instant::now(), epoch());
    let open_theta = theta.open(q, &cv(&rt.rho), &mut tr);
    log.push(tm, "open θ", t, e0);
    let (t, e0) = (Instant::now(), epoch());
    let open_w = wo.open(q, &cv(&rw.rho), &mut tr);
    log.push(tm, "open w", t, e0);
    notes.push(format!("lean stages {}", serde_json::Value::Array(log.0)));

    Ok(CoreOutput {
        proof: Proof { cm: inst.theta.cm.to_vec(), root_w: wo.root.to_vec(), s, sc1, v: v_c, sc2, fin, stage, open_theta, open_w },
        true_s,
        max_e,
        q,
        exact_nonzero,
        zero_bitmap: bitmap,
        product_digest,
        notes,
        matrix_report: Some(report),
    })
}

fn hexs(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Π_IOR up to `ior/final` with the matrices from `mats` (the integer pass, the `J + 1`
/// passes of the first sum-check, the column table, the final claims).
#[allow(clippy::too_many_arguments)]
fn ior<S: MatSource>(mats: &S, inst: &Instance, st: &Statement, f: FIn, theta: &ThetaOracle, knobs: &Knobs, tm: &mut Timings, j: usize, honest: bool, log: &mut StageLog, notes: &mut Vec<String>) -> Result<IorA, String> {
    let (l, g) = (&inst.layout, &inst.par.grids);
    let (t, e0) = (Instant::now(), epoch());
    let wo = WitnessOracle::commit(&inst.w, f.as_slice())?;
    log.push(tm, "commit w", t, e0);

    let (t, e0) = (Instant::now(), epoch());
    let ids = token_list(&st.prompt_ids, &st.reply_ids);
    let tfun = |x: u64| theta.t(x as usize);
    let prods = if super::fast::reference() {
        notes.push("reference paths (--reference-paths)".into());
        super::prod::exact_products(inst, &ids, f.as_slice(), &tfun)?
    } else {
        let (p, s) = super::fast::exact_products(inst, &ids, f.as_slice(), &tfun, theta.max_abs_bits())?;
        notes.push(format!("products: {} blocks in i128 ({} of them with i64 factors; {} multiply-adds), {} with the reference's 256-bit arithmetic", s.i128_blocks, s.i64_blocks, s.i128_macs, s.reference_blocks));
        p
    };
    let product_digest = prods.digest();
    let prod_bytes: usize = prods.y.iter().map(|y| y.capacity() * 32).sum();
    log.push(tm, "products Y = X·W", t, e0);

    // S and the exactness check: one integer pass per structure (pass 1; for the compact files, the
    // first full pass: every file re-hashed and compared with the record before the transcript).
    let (t, e0) = (Instant::now(), epoch());
    let row_bits = g.row_bits();
    let ints = IntCols::new(inst, st, f.as_slice(), theta)?;
    let (ra, re) = rayon::join(|| int_pass_src(mats, false, &ints, row_bits, knobs.zero_bitmap, None), || int_pass_src(mats, true, &ints, row_bits, knobs.zero_bitmap, None));
    let (ra, re) = (ra?, re?);
    let mut exact_nonzero = (re.nonzero, re.first.clone());
    let margin_y = match &inst.margin {
        Some(mb) => Some(mb.reply(inst, &ids)?),
        None => None,
    };
    if let (Some(mb), Some(y)) = (&inst.margin, &margin_y) {
        let (n, first) = mb.nonzero_rows(inst, y, f.as_slice(), 16);
        exact_nonzero.0 += n;
        exact_nonzero.1.extend(first);
        exact_nonzero.1.sort_unstable();
        exact_nonzero.1.truncate(16);
    }
    if exact_nonzero.0 > 0 && !knobs.no_exact_abort {
        return Err(exactness_error(inst, exact_nonzero.0, exact_nonzero.1[0]));
    }
    let (mut true_s, mut max_e) = (ra.s, ra.max);
    let (rs, rmax) = rounding_residuals(inst, &prods, f.as_slice(), &tfun);
    true_s += rs;
    if rmax > max_e {
        max_e = rmax;
    }
    let bitmap = match (&ra.zero_bits, &re.zero_bits) {
        (Some(a), Some(b)) => Some(zero_bitmap_from(inst, a, b)),
        _ => None,
    };
    let s = knobs.claim_s.clone().unwrap_or_else(|| true_s.clone());
    drop(ints);
    log.push(tm, "compute S", t, e0);

    // Round 1.
    let mut tr = Transcript::new_with_domain(DOMAIN_V2, &inst.params_bytes(), &inst.digest(st));
    tr.absorb("ior/cm_theta", &inst.theta.cm);
    tr.absorb("ior/commitment", &wo.root);
    tr.absorb("ior/S", &msg_int(&s));
    let q = tr.challenge_prime_p("ior/q");
    let m = FieldMont::new(q);

    // z in blocks; the product store goes. The files' numerators over F_q, once per proof.
    let (t, e0) = (Instant::now(), epoch());
    let zc = build_z(&m, inst, st, f, theta, prods);
    let desc = DescRows::new(inst);
    let dx_inv = m.inv(pow2(&m, g.f_x));
    let margin = match (&inst.margin, &margin_y) {
        (Some(mb), Some(y)) => {
            let (t_x, half) = (mb.t_units(inst), 1i128 << (inst.par.b_w - 1));
            Some(MarginCtx { mb, y: y.clone(), c_half: m.mul(m.from_i128(half), dx_inv), c_t_half: m.mul(m.from_i128(t_x + half), dx_inv) })
        }
        _ => None,
    };
    let dc_inv = m.inv(pow2(&m, g.f_c));
    let gf: Vec<Fe> = inst.round.iter().map(|rb| m.mul(m.from_i128(rb.g), dc_inv)).collect();
    let dicts: [Vec<Fe>; 6] = std::array::from_fn(|i| dict_fe(&m, mats.dict(i)));
    let src = RowSrc { m, inst, mats, dicts, z: &zc, desc: &desc, dc_inv, gf, margin };
    notes.push(format!(
        "lean z in blocks: {:.3} GiB (z_w {} values, z_θ {}, {} dense run(s) of public and product columns, {} entries); the product store ({:.3} GiB) dropped; {} + {} runs of rows held as descriptors",
        gib(zc.bytes()),
        zc.w.len(),
        zc.th.len(),
        zc.low.len(),
        zc.low.iter().map(|(_, v)| v.len()).sum::<usize>(),
        gib(prod_bytes),
        desc.approx.len(),
        desc.exact.len()
    ));
    if mats.mode() != "memory" {
        notes.push(format!("lean matrices: the dictionaries over F_q, {} numerators in all, converted once", src.dicts.iter().map(|d| d.len()).sum::<usize>()));
    }
    log.push(tm, "instance over F_q", t, e0);

    // The zero-check challenges, then the first sum-check.
    let (t, e0) = (Instant::now(), epoch());
    tr.absorb("ior/zc", &[]);
    let tau: Vec<Fe> = (0..inst.s).map(|k| m.to_mont(tr.challenge_fq(&format!("ior/tau/{k}"), q))).collect();
    let lambda = m.to_mont(tr.challenge_fq("ior/lambda", q));
    let row_inv = m.inv(pow2(&m, row_bits));
    let claim1 = m.mul(from_int(&m, &s), m.sqr(m.sqr(row_inv)));
    let mut zcp = LeanZeroCheck::new(&src, &tau, lambda, j);
    let (sc1, alpha, c_s) = sumcheck::prove(&mut zcp, &m, q, &mut tr, "ior/sc1", claim1);
    if let Some(e) = zcp.take_err() {
        return Err(e);
    }
    let v = zcp.finals(&m);
    notes.push(format!("lean sum-check 1: J = {}, {} pass(es) over the rows, seconds {:?}; tables at 2^(s−J) held {:.3} GiB", zcp.j_target, zcp.passes.borrow().len(), zcp.passes.borrow().iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>(), gib(zcp.table_bytes)));
    drop(zcp);
    if honest && zero_check_final(&m, &v, lambda, &tau, &alpha) != c_s {
        return Err("prover self-check: (v_A·v_B − v_C)² + λ·eq(τ, α)·(v_Aex·v_Bex − v_Cex) ≠ c_s".into());
    }
    let v_c = v.map(|x| canon(&m, x));
    tr.absorb("ior/v", &msg_fes(&v_c));
    let gamma = m.to_mont(tr.challenge_fq("ior/gamma", q));
    log.push(tm, "sum-check 1", t, e0);

    // The second sum-check.
    let (t, e0) = (Instant::now(), epoch());
    let claim2 = gamma_comb(&m, gamma, &v);
    let seg = super::fast::SegProdPoly::SEG_BITS.min(l.k);
    let t1 = Instant::now();
    let sct = sc2_table(&m, inst, mats, &src.dicts, &desc, src.margin.as_ref(), &alpha, gamma, seg.max(1))?;
    let table_s = t1.elapsed().as_secs_f64();
    let mut inner = LeanSegProd::new(sct, &zc, l.k);
    let tbytes = inner.bytes();
    let t1 = Instant::now();
    let (sc2, beta, c_k) = sumcheck::prove(&mut inner, &m, q, &mut tr, "ior/sc2", claim2);
    let (t_beta, u_z) = inner.finals(&m);
    notes.push(format!(
        "lean sum-check 2: {} of {} segments of 2^{seg} live ({} entries, T {:.3} GiB); table {table_s:.2} s, rounds {:.2} s",
        inner.live_entries >> seg,
        inner.segments,
        inner.live_entries,
        gib(tbytes),
        t1.elapsed().as_secs_f64()
    ));
    drop(inner);
    log.push(tm, "sum-check 2", t, e0);

    // The final claims.
    let (t, e0) = (Instant::now(), epoch());
    let mut u = if super::fast::reference() { super::verifier::eval_matrices(&m, inst, &alpha, &beta) } else { eval_matrices(&m, inst, mats, &alpha, &beta)? };
    if let (Some(mb), Some(y)) = (&inst.margin, &margin_y) {
        let r = mb.eval(&m, inst, y, &alpha, &beta);
        for i in 0..3 {
            u[3 + i] = m.add(u[3 + i], r[i]);
        }
    }
    let comb = gamma_comb(&m, gamma, &u);
    if t_beta != comb {
        return Err("prover self-check: Σ γ^i·M̃_i(α, β) from the sum-check ≠ Σ γ^i·u_i".into());
    }
    if honest && c_k != m.mul(comb, u_z) {
        return Err("prover self-check: c′_k ≠ (Σ γ^i·u_i)·u_z".into());
    }
    let beta_c: Vec<u128> = beta.iter().map(|x| canon(&m, *x)).collect();
    let y_theta = m.to_mont(theta.claim(q, &beta_c[..l.theta.k]));
    let y_w = claim_from_block(&m, &inst.w, &zc.w, &beta[..l.w.k]);
    let c0 = claims::c0(&m, inst, st, &beta, u_z, y_theta, y_w);
    let mut fin = [0u128; 9];
    for (x, y) in fin.iter_mut().zip(u.iter().chain([&u_z, &y_theta, &y_w])) {
        *x = canon(&m, *y);
    }
    tr.absorb("ior/final", &msg_fes(&fin));
    drop(src);
    drop(desc);
    log.push(tm, "final claims", t, e0);
    Ok(IorA { wo, tr, m, q, s, true_s, max_e, exact_nonzero, bitmap, product_digest, sc1, v_c, sc2, fin, beta, c0, y_theta, y_w, zc })
}

/// What Π_IOR leaves for the stage after `ior/final`.
struct IorA {
    wo: WitnessOracle,
    tr: Transcript,
    m: FieldMont,
    q: u128,
    s: Integer,
    true_s: Integer,
    max_e: Integer,
    exact_nonzero: (u64, Vec<usize>),
    bitmap: Option<(Vec<u8>, u64)>,
    product_digest: [u8; 32],
    sc1: Vec<Vec<u128>>,
    v_c: [u128; 6],
    sc2: Vec<Vec<u128>>,
    fin: [u128; 9],
    beta: Vec<Fe>,
    c0: Fe,
    y_theta: Fe,
    y_w: Fe,
    zc: ZCols,
}

// ------------------------------------------------------------------------- the white-box checks

/// Tests only (`tests_b4a.rs`; on GPT-2 exports through the ignored test there): every lean
/// function against the reference it replaces, element for element, on one instance with its
/// statement, witness and weight oracle. `js` are the `J` of the first sum-check to check. Panics
/// at the first difference; returns a summary line.
#[cfg(test)]
pub(super) fn check_stages(inst: &Instance, st: &Statement, f: &[i128], theta: &ThetaOracle, js: &[usize], seed: u64) -> String {
    use super::exact::{Assignment, Rows};
    use super::prod::{product_columns, rounding_field};
    let (l, g) = (&inst.layout, &inst.par.grids);
    let q = Transcript::new(b"b4a-q", &[seed as u8; 32]).challenge_prime_p("q");
    let m = FieldMont::new(q);
    let mut rng = Transcript::new(b"b4a-rng", &[seed as u8; 32]);
    let mut fe = |tag: &str| m.to_mont(rng.challenge_fq(tag, q));
    let ids = token_list(&st.prompt_ids, &st.reply_ids);
    let tfun = |x: u64| theta.t(x as usize);
    let prods = super::fast::exact_products(inst, &ids, f, &tfun, theta.max_abs_bits()).unwrap().0;
    let row_bits = g.row_bits();
    // 1. The integer pass against Rows.
    let asg = Assignment::build(inst, st, f, |x| theta.t(x)).unwrap();
    let (ra, re) = (Rows::of(&inst.approx, &asg).unwrap(), Rows::of(&inst.exact, &asg).unwrap());
    let ints = IntCols::new(inst, st, f, theta).unwrap();
    let (la, le) = (int_pass(&inst.approx, &ints, row_bits, true).unwrap(), int_pass(&inst.exact, &ints, row_bits, true).unwrap());
    let (s_ref, max_ref) = ra.s_and_max(row_bits);
    assert_eq!((&la.s, &la.max), (&s_ref, &max_ref), "the approximate rows' S and max |e|");
    assert_eq!((le.nonzero, &le.first), (re.nonzero_rows(row_bits, 16).0, &re.nonzero_rows(row_bits, 16).1), "the exact rows that do not hold");
    let bit = |b: &[u8], r: usize| b[r / 8] >> (r % 8) & 1 == 1;
    for r in 0..inst.m() {
        assert_eq!(bit(la.zero_bits.as_ref().unwrap(), r), ra.is_zero(r, row_bits), "approximate row {r}: holds exactly");
    }
    for r in 0..inst.m_ex() {
        assert_eq!(bit(le.zero_bits.as_ref().unwrap(), r), re.is_zero(r, row_bits), "exact row {r}: holds exactly");
    }
    // 2. z in blocks against the dense z.
    let dg_inv = m.inv(pow2(&m, g.f_g()));
    let mut zd: Vec<Fe> = asg.values().iter().map(|x| m.mul(m.from_i128(*x), dg_inv)).collect();
    for (c, y) in product_columns(&m, inst, &prods) {
        zd[c as usize] = y;
    }
    let prods2 = super::fast::exact_products(inst, &ids, f, &tfun, theta.max_abs_bits()).unwrap().0;
    let zc = build_z(&m, inst, st, FIn::Shared(f), theta, prods2);
    let span = inst.col_span.max(zd.len()) + 5;
    for c in 0..span {
        assert_eq!(zc.get(c as u64), zd.get(c).copied().unwrap_or(m.zero()), "z at column {c}");
    }
    for (col0, len) in [(0u64, 1usize), (3, 17), (inst.col_span as u64 / 3, 4096), (l.w.col(0).saturating_sub(5), 100), (l.theta.col(0) + l.theta.n_used - 3, 64)] {
        let mut out = vec![m.zero(); len];
        zc.read(col0, &mut out);
        let e: Vec<Fe> = (0..len).map(|x| fe(&format!("e{x}"))).collect();
        let mut want = m.zero();
        for x in 0..len {
            let v = zd.get(col0 as usize + x).copied().unwrap_or(m.zero());
            assert_eq!(out[x], v, "read at {col0} + {x}");
            want = m.add(want, m.mul(v, e[x]));
        }
        assert_eq!(zc.dot(&m, col0, &e), want, "dot at {col0}");
    }
    // 3. The row values against the prover's row vectors.
    let two128 = pow2(&m, 128);
    let row_inv = m.inv(pow2(&m, row_bits));
    let tof = |v: &Vec<I256>| -> Vec<Fe> { v.iter().map(|x| m.mul(i256_to_field(&m, *x, two128), row_inv)).collect() };
    let mut rows = [tof(&ra.a), tof(&ra.b), tof(&ra.c), tof(&re.a), tof(&re.b), tof(&re.c)];
    for (r, ga, gc) in rounding_field(&m, inst, &prods, f, &tfun) {
        let r = r as usize;
        rows[0][r] = ga;
        rows[1][r] = m.one();
        rows[2][r] = gc;
    }
    let margin_y = inst.margin.as_ref().map(|mb| mb.reply(inst, &ids).unwrap());
    if let (Some(mb), Some(y)) = (&inst.margin, &margin_y) {
        for (r, ga, gc) in mb.rows_field(&m, inst, y, f) {
            let r = r as usize;
            rows[3][r] = ga;
            rows[4][r] = m.one();
            rows[5][r] = gc;
        }
    }
    let desc = DescRows::new(inst);
    let dx_inv = m.inv(pow2(&m, g.f_x));
    let margin = match (&inst.margin, &margin_y) {
        (Some(mb), Some(y)) => {
            let (t_x, half) = (mb.t_units(inst), 1i128 << (inst.par.b_w - 1));
            Some(MarginCtx { mb, y: y.clone(), c_half: m.mul(m.from_i128(half), dx_inv), c_t_half: m.mul(m.from_i128(t_x + half), dx_inv) })
        }
        _ => None,
    };
    let dc_inv = m.inv(pow2(&m, g.f_c));
    let gf: Vec<Fe> = inst.round.iter().map(|rb| m.mul(m.from_i128(rb.g), dc_inv)).collect();
    let csr = CsrMats::of(inst);
    let src = RowSrc { m, inst, mats: &csr, dicts: Default::default(), z: &zc, desc: &desc, dc_inv, gf, margin };
    for (x, exact) in [(0usize, false), (3, true)] {
        let n = if exact { inst.m_ex() } else { inst.m() };
        for chunk in [n.max(1) + 3, 7, 1] {
            let mut r0 = 0;
            while r0 < n + 2 {
                let mut buf = vec![[m.zero(); 3]; chunk];
                src.fill(exact, r0, &mut buf);
                for (t, v) in buf.iter().enumerate() {
                    let r = r0 + t;
                    for k in 0..3 {
                        assert_eq!(v[k], rows[x + k].get(r).copied().unwrap_or(m.zero()), "row {r} of structure {}, matrix {k}, chunk {chunk}", if exact { "exact" } else { "approx" });
                    }
                }
                r0 += chunk;
            }
        }
        // The blocks of the matrix source (aligned to 1, 2^10 and 2^16 rows).
        for align in [1usize, 1 << 10, 1 << 16] {
            let blocks = csr.blocks(exact, align, "test", |blk| {
                let mut buf = vec![[m.zero(); 3]; blk.rows.div_ceil(align) * align];
                src.fill_block(exact, blk, &mut buf)?;
                for (t, v) in buf.iter().enumerate() {
                    let r = blk.r0 + t;
                    for k in 0..3 {
                        assert_eq!(v[k], rows[x + k].get(r).copied().unwrap_or(m.zero()), "row {r} of structure {}, matrix {k}, a block aligned to {align}", if exact { "exact" } else { "approx" });
                    }
                }
                Ok(blk.rows)
            })
            .unwrap();
            assert_eq!(blocks.iter().sum::<usize>(), n, "the blocks cover the structure");
        }
    }
    // 4. The first sum-check at every J against ZeroCheckPoly from round 0.
    let tau: Vec<Fe> = (0..inst.s).map(|k| fe(&format!("tau{k}"))).collect();
    let lambda = fe("lambda");
    let claim = fe("claim1");
    let mut alpha = vec![];
    for &j in js {
        let mut tr1 = Transcript::new(b"b4a-sc1", &[j as u8; 32]);
        let mut tr2 = tr1.clone();
        let mut zr = ZeroCheckPoly::new(rows.clone(), &tau, lambda);
        let r1 = sumcheck::prove(&mut zr, &m, q, &mut tr1, "ior/sc1", claim);
        let mut zl = LeanZeroCheck::new(&src, &tau, lambda, j);
        let r2 = sumcheck::prove(&mut zl, &m, q, &mut tr2, "ior/sc1", claim);
        assert_eq!(r1, r2, "sum-check 1 at J = {j}: the round polynomials, the challenges and the claim");
        assert_eq!(zr.finals(&m), zl.finals(&m), "sum-check 1 at J = {j}: the six final values");
        alpha = r1.1;
    }
    // 5. The column table and the second sum-check.
    let gamma = fe("gamma");
    let seg = super::fast::SegProdPoly::SEG_BITS.min(l.k).max(1);
    let mut stats = vec![];
    for c in [seg, 1, 3.min(l.k).max(1)] {
        let ea = eq_prefix(&m, &alpha, inst.m().max(inst.m_ex()));
        let t_ref = super::fast::sc2_table(&m, inst, margin_y.as_deref(), &ea, gamma, c);
        let t_new = sc2_table(&m, inst, &csr, &src.dicts, &desc, src.margin.as_ref(), &alpha, gamma, c).unwrap();
        assert_eq!((&t_ref.live, t_ref.nseg, t_ref.c), (&t_new.live, t_new.nseg, t_new.c), "the live segments of 2^{c}");
        assert!(t_ref.tl == t_new.tl, "the column table on its live segments of 2^{c}");
        stats.push(t_new.live.len());
        let claim2 = fe("claim2");
        let mut tr1 = Transcript::new(b"b4a-sc2", &[c as u8; 32]);
        let mut tr2 = tr1.clone();
        let mut p1 = super::fast::SegProdPoly::from_live(&m, t_ref, zd.clone(), l.k);
        let r1 = sumcheck::prove(&mut p1, &m, q, &mut tr1, "ior/sc2", claim2);
        let mut p2 = LeanSegProd::new(t_new, &zc, l.k);
        let r2 = sumcheck::prove(&mut p2, &m, q, &mut tr2, "ior/sc2", claim2);
        assert_eq!(r1, r2, "sum-check 2 with segments of 2^{c}");
        assert_eq!(p1.finals(&m), p2.finals(&m), "sum-check 2's finals, segments of 2^{c}");
    }
    // 6. The final claims.
    let beta: Vec<Fe> = (0..l.k).map(|k| fe(&format!("beta{k}"))).collect();
    assert_eq!(eval_matrices(&m, inst, &csr, &alpha, &beta).unwrap(), super::fast::eval_matrices(&m, inst, &alpha, &beta), "the six M̃_i(α, β)");
    assert_eq!(eval_matrices(&m, inst, &csr, &alpha, &beta).unwrap(), super::verifier::eval_matrices(&m, inst, &alpha, &beta), "the six M̃_i(α, β), reference");
    let half = 1i128 << (inst.w.b - 1);
    let fq = bitz::fq::Fq::new(q);
    for pt in [&beta[..l.w.k], &alpha[..l.w.k.min(alpha.len())]] {
        if pt.len() != l.w.k {
            continue;
        }
        let pc: Vec<u128> = pt.iter().map(|x| canon(&m, *x)).collect();
        let want = bitz::typed::claim(&inst.w, &fq, &pc, |x| (f.get(x).copied().unwrap_or(0) + half) as u128);
        assert_eq!(canon(&m, claim_from_block(&m, &inst.w, &zc.w, pt)), want, "y_w from z_w against typed::claim");
    }
    // 7. Π_prod's factor claims, then both reductions against claims::reduce_prove.
    let mut tr = Transcript::new(b"b4a-stage", &[seed as u8; 32]);
    let c0 = fe("c0");
    let (_, _, fc) = super::prod::prove_prod(&m, q, &mut tr, inst, &ids, &beta, c0, &zc.th, &zc.w, false, &mut Timings::default()).unwrap();
    let (mut lt, mut lw) = first_claims(&m, inst, &beta, fe("y_theta"), fe("y_w"));
    lt.extend(fc.theta);
    lw.extend(fc.w);
    let (pt, pw) = claims::batching(&m, q, &mut tr, lt.len(), lw.len());
    let claim_theta = |rho: &[u128]| theta.claim(q, rho);
    let claim_w = |rho: &[u128]| bitz::typed::claim(&inst.w, &fq, rho, |x| (f.get(x).copied().unwrap_or(0) + half) as u128);
    let mut notes = vec![];
    for (name, p, list, phi, z, own) in [("θ", &inst.theta.params, &lt, &pt, zc.th.clone(), true), ("w", &inst.w, &lw, &pw, zc.w.clone(), false)] {
        let mut tr1 = tr.clone();
        let mut tr2 = tr.clone();
        let reference: &(dyn Fn(&[u128]) -> u128 + Sync) = if own { &claim_theta } else { &claim_w };
        let (p1, y1, d1) = claims::reduce_prove(&m, q, &mut tr1, p, list, phi, z.clone(), reference, false).unwrap();
        let (p2, y2, d2) = reduce_prove(&m, q, &mut tr2, p, list, phi, z, if own { Some(&claim_theta) } else { None }, false, &mut notes).unwrap();
        assert_eq!((&p1, y1, &d1.rho, d1.y_prime), (&p2, y2, &d2.rho, d2.y_prime), "reduction {name}");
        assert_eq!(tr1.challenge_fq("after", q), tr2.challenge_fq("after", q), "reduction {name}: the transcript");
    }
    format!(
        "m = {}, m_ex = {}, s = {}, k = {}, {} + {} descriptor runs, live segments {:?}, J = {js:?}: integer pass, z in blocks, row values, sum-check 1, the column table and sum-check 2, the final claims, y_w and both reductions equal their references",
        inst.m(),
        inst.m_ex(),
        inst.s,
        l.k,
        desc.approx.len(),
        desc.exact.len(),
        stats
    )
}

/// Tests only: the `J`-pass zero-check against `ZeroCheckPoly` on random structures (no product
/// block), with row counts that are not powers of two, both structures of different sizes, and
/// every `J` from 0 to `s`. Returns the number of cases.
#[cfg(test)]
pub(super) fn check_random_zero_checks(seed: u64, cases: usize) -> usize {
    use super::instance::{Grids, Layout, PubKind, PubSegment, RunParams};
    use super::oracle::ThetaPin;
    let mut x = seed | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let q = Transcript::new(b"b4a-zc", &[seed as u8; 32]).challenge_prime_p("q");
    let m = FieldMont::new(q);
    let mut done = 0;
    for case in 0..cases {
        let rows_a = 1 + (next() % 700) as usize;
        let rows_e = (next() % 400) as usize;
        let n_w = 5000 + next() % 4000;
        let par = RunParams { grids: Grids { f_x: 47, f_theta: 47, f_c: 75 }, b_w: 72, eps: rug::Rational::from((1, 1 << 24)), split: bitz::typed::SPLIT_06 };
        let theta = ThetaPin::dummy(47, bitz::typed::SPLIT_06).unwrap();
        let k_w = bitz::typed::ceil_log2(n_w as u128).max(1);
        let layout = Layout::first_fit(2, (theta.params.k, theta.params.n_used), (k_w, n_w));
        let ncol = (layout.w.col(0) + n_w) as u32;
        let mut mat = |rows: usize| -> Csr {
            let nnz = (next() % (3 * rows as u64 + 1)) as usize;
            let e: Vec<(u32, u32, i128)> = (0..nnz).map(|_| ((next() % rows.max(1) as u64) as u32, (next() % ncol as u64) as u32, (next() % 2001) as i128 - 1000)).collect();
            Csr::from_entries(rows, e).unwrap()
        };
        let approx = Structure { a: mat(rows_a), b: mat(rows_a), c: mat(rows_a) };
        let exact = if rows_e == 0 { Structure::empty() } else { Structure { a: mat(rows_e), b: mat(rows_e), c: mat(rows_e) } };
        let pubsegs = vec![PubSegment { kind: PubKind::One, name: "1".into(), col0: 0, len: 1 }, PubSegment { kind: PubKind::Out, name: "o".into(), col0: 1, len: 1 }];
        let inst = Instance::from_parts(par, layout, pubsegs, approx, exact, theta).unwrap();
        let rnd = |n: usize, next: &mut dyn FnMut() -> u64| -> Vec<Fe> { (0..n).map(|_| m.to_mont(((next() as u128) << 64 | next() as u128) % q)).collect() };
        let zc = ZCols { w0: layout.w.col(0), w: rnd(n_w as usize, &mut next), t0: layout.theta.col(0), th: rnd(layout.theta.n_used as usize, &mut next), low: vec![(0, rnd(2, &mut next))] };
        let desc = DescRows { approx: vec![], exact: vec![] };
        let dc_inv = m.inv(pow2(&m, 75));
        let csr = CsrMats::of(&inst);
        let src = RowSrc { m, inst: &inst, mats: &csr, dicts: Default::default(), z: &zc, desc: &desc, dc_inv, gf: vec![], margin: None };
        // The reference tables, by the definition.
        let tab = |mat: &Csr| -> Vec<Fe> {
            (0..mat.rows).map(|r| m.mul(mat.row(r).0.iter().zip(mat.row(r).1).fold(m.zero(), |s, (c, a)| m.add(s, m.mul(m.from_i128(*a), zc.get(*c as u64)))), dc_inv)).collect()
        };
        let rows = [tab(&inst.approx.a), tab(&inst.approx.b), tab(&inst.approx.c), tab(&inst.exact.a), tab(&inst.exact.b), tab(&inst.exact.c)];
        let tau = rnd(inst.s, &mut next);
        let lambda = rnd(1, &mut next)[0];
        let claim = rnd(1, &mut next)[0];
        for j in 0..=inst.s {
            let mut tr1 = Transcript::new(b"b4a-rzc", &[case as u8; 32]);
            let mut tr2 = tr1.clone();
            let mut zr = ZeroCheckPoly::new(rows.clone(), &tau, lambda);
            let r1 = sumcheck::prove(&mut zr, &m, q, &mut tr1, "ior/sc1", claim);
            let mut zl = LeanZeroCheck::new(&src, &tau, lambda, j);
            let r2 = sumcheck::prove(&mut zl, &m, q, &mut tr2, "ior/sc1", claim);
            assert_eq!(r1, r2, "case {case}: m = {rows_a}, m_ex = {rows_e}, s = {}, J = {j}", inst.s);
            assert_eq!(zr.finals(&m), zl.finals(&m), "case {case}, J = {j}: finals");
            done += 1;
        }
    }
    done
}

// ------------------------------------------------------------------- the matrix stream's white-box checks

/// Tests only: a block's row values as one SHA-256 (every field element in canonical form, in row
/// order), so that two sources' blocks over the same rows are compared element for element without
/// holding a structure's values twice.
#[cfg(test)]
fn rows_digest(m: &FieldMont, v: &[[Fe; 3]]) -> [u8; 32] {
    let mut h = transcript::FrameHasher::new();
    for x in v {
        for k in x {
            h.piece(&canon(m, *k).to_le_bytes());
        }
    }
    h.finish()
}

/// Tests only (`tests_b4ap.rs`; on GPT-2 exports through the ignored test there): **every pass of
/// the compact source against the CSR source**, element for element, on one instance (holding its
/// CSRs) with its shape record `sh`: the integer pass (`S`, the maximum, the rows that do not hold,
/// every row's exactness and residual), the live segments at three segment sizes, every row value
/// of both structures (per block of `2^16` rows, the same blocks in both sources), the first
/// sum-check at every `J` of `js`, the column table at three segment sizes, the six `M̃_i(α, β)`.
/// `per_batch`: the compact source's chunks per batch (`None`: from the pass options). Panics at
/// the first difference; returns a summary line.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn check_sources(inst: &Instance, sh: &ShapeStream, st: &Statement, f: &[i128], theta: &ThetaOracle, js: &[usize], seed: u64, per_batch: Option<usize>) -> String {
    let (l, g) = (&inst.layout, &inst.par.grids);
    let q = Transcript::new(b"b4ap-q", &[seed as u8; 32]).challenge_prime_p("q");
    let m = FieldMont::new(q);
    let mut rng = Transcript::new(b"b4ap-rng", &[seed as u8; 32]);
    let mut fe = |tag: &str| m.to_mont(rng.challenge_fq(tag, q));
    let csr = CsrMats::of(inst);
    let mut cm = CmatMats::new(sh, inst).unwrap();
    cm.per_batch = per_batch;
    let row_bits = g.row_bits();
    // 1. The integer pass (pass 1), both structures.
    let ints = IntCols::new(inst, st, f, theta).unwrap();
    for exact in [false, true] {
        let a = int_pass_src(&csr, exact, &ints, row_bits, true, Some(row_bits)).unwrap();
        let b = int_pass_src(&cm, exact, &ints, row_bits, true, Some(row_bits)).unwrap();
        assert_eq!((&a.s, &a.max, a.nonzero, &a.first, &a.zero_bits), (&b.s, &b.max, b.nonzero, &b.first, &b.zero_bits), "the integer pass, exact = {exact}");
        let bits = |r: &Option<Vec<f64>>| r.as_ref().unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert!(bits(&a.residuals) == bits(&b.residuals), "every row's residual, exact = {exact}");
    }
    let seg = super::fast::SegProdPoly::SEG_BITS.min(l.k).max(1);
    // 2. The live segments.
    for c in [seg, 1, 3.min(l.k).max(1), (seg + 2).min(l.k)] {
        let nseg = inst.col_span.div_ceil(1usize << c).max(1);
        let marks = |src: &dyn Fn(&(dyn Fn(u64) + Sync)) -> Result<(), String>| -> Vec<bool> {
            let v: Vec<std::sync::atomic::AtomicBool> = (0..nseg).map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
            src(&|col: u64| v[(col as usize) >> c].store(true, std::sync::atomic::Ordering::Relaxed)).unwrap();
            v.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect()
        };
        assert!(marks(&|s| csr.columns(c, s)) == marks(&|s| cm.columns(c, s)), "the live segments of 2^{c}");
    }
    // 3. The row values, block by block.
    let ids = token_list(&st.prompt_ids, &st.reply_ids);
    let tfun = |x: u64| theta.t(x as usize);
    let prods = super::fast::exact_products(inst, &ids, f, &tfun, theta.max_abs_bits()).unwrap().0;
    let zc = build_z(&m, inst, st, FIn::Shared(f), theta, prods);
    let desc = DescRows::new(inst);
    let margin_y = inst.margin.as_ref().map(|mb| mb.reply(inst, &ids).unwrap());
    let dx_inv = m.inv(pow2(&m, g.f_x));
    let mctx = || match (&inst.margin, &margin_y) {
        (Some(mb), Some(y)) => {
            let (t_x, half) = (mb.t_units(inst), 1i128 << (inst.par.b_w - 1));
            Some(MarginCtx { mb, y: y.clone(), c_half: m.mul(m.from_i128(half), dx_inv), c_t_half: m.mul(m.from_i128(t_x + half), dx_inv) })
        }
        _ => None,
    };
    let dc_inv = m.inv(pow2(&m, g.f_c));
    let gf: Vec<Fe> = inst.round.iter().map(|rb| m.mul(m.from_i128(rb.g), dc_inv)).collect();
    let s1 = RowSrc { m, inst, mats: &csr, dicts: std::array::from_fn(|i| dict_fe(&m, csr.dict(i))), z: &zc, desc: &desc, dc_inv, gf: gf.clone(), margin: mctx() };
    let s2 = RowSrc { m, inst, mats: &cm, dicts: std::array::from_fn(|i| dict_fe(&m, cm.dict(i))), z: &zc, desc: &desc, dc_inv, gf, margin: mctx() };
    let mut blocks = [0usize; 2];
    for exact in [false, true] {
        let a = csr.blocks(exact, 1 << 16, "test", |blk| {
            let mut buf = vec![[m.zero(); 3]; blk.rows];
            s1.fill_block(exact, blk, &mut buf)?;
            Ok((blk.r0, blk.rows, rows_digest(&m, &buf)))
        });
        let b = cm.blocks(exact, 1 << 16, "test", |blk| {
            let mut buf = vec![[m.zero(); 3]; blk.rows];
            s2.fill_block(exact, blk, &mut buf)?;
            Ok((blk.r0, blk.rows, rows_digest(&m, &buf)))
        });
        let (a, b) = (a.unwrap(), b.unwrap());
        assert!(a == b, "the row values of the {} structure, block by block", if exact { "exact" } else { "approximate" });
        blocks[exact as usize] = a.len();
    }
    // 4. The first sum-check at every J.
    let tau: Vec<Fe> = (0..inst.s).map(|k| fe(&format!("tau{k}"))).collect();
    let lambda = fe("lambda");
    let claim = fe("claim1");
    let mut alpha = vec![];
    for &j in js {
        let mut tr1 = Transcript::new(b"b4ap-sc1", &[j as u8; 32]);
        let mut tr2 = tr1.clone();
        let mut z1 = LeanZeroCheck::new(&s1, &tau, lambda, j);
        let r1 = sumcheck::prove(&mut z1, &m, q, &mut tr1, "ior/sc1", claim);
        let mut z2 = LeanZeroCheck::new(&s2, &tau, lambda, j);
        let r2 = sumcheck::prove(&mut z2, &m, q, &mut tr2, "ior/sc1", claim);
        assert!(z1.take_err().is_none() && z2.take_err().is_none(), "sum-check 1 at J = {j}: a pass failed");
        assert_eq!(r1, r2, "sum-check 1 at J = {j}: the round polynomials, the challenges and the claim");
        assert_eq!(z1.finals(&m), z2.finals(&m), "sum-check 1 at J = {j}: the six final values");
        alpha = r1.1;
    }
    if alpha.is_empty() {
        alpha = (0..inst.s).map(|k| fe(&format!("alpha{k}"))).collect();
    }
    // 5. The column table.
    let gamma = fe("gamma");
    let mut live = vec![];
    for c in [seg, 1, 3.min(l.k).max(1)] {
        let t1 = sc2_table(&m, inst, &csr, &s1.dicts, &desc, s1.margin.as_ref(), &alpha, gamma, c).unwrap();
        let t2 = sc2_table(&m, inst, &cm, &s2.dicts, &desc, s2.margin.as_ref(), &alpha, gamma, c).unwrap();
        assert_eq!((&t1.live, t1.nseg, t1.c), (&t2.live, t2.nseg, t2.c), "the live segments of 2^{c}");
        assert!(t1.tl == t2.tl, "the column table on its live segments of 2^{c}");
        live.push(t1.live.len());
    }
    // 6. The final claims.
    let beta: Vec<Fe> = (0..l.k).map(|k| fe(&format!("beta{k}"))).collect();
    let (u1, u2) = (eval_matrices(&m, inst, &csr, &alpha, &beta).unwrap(), eval_matrices(&m, inst, &cm, &alpha, &beta).unwrap());
    assert_eq!(u1, u2, "the six M̃_i(α, β)");
    assert_eq!(u1, super::fast::eval_matrices(&m, inst, &alpha, &beta), "the six M̃_i(α, β) against fast::eval_matrices");
    let rep = cm.report();
    format!(
        "m = {}, m_ex = {}, {} + {} blocks of 2^16 rows, live segments {live:?}, J = {js:?}, chunks per batch {}: the integer pass, the live segments, every row value, sum-check 1, the column table and the six M̃_i(α, β) of the compact files equal the CSRs'; {} streamed passes, {} bytes read, every file hashed to the record",
        inst.m(),
        inst.m_ex(),
        blocks[0],
        blocks[1],
        per_batch.map_or("from the pass options".to_string(), |p| p.to_string()),
        rep["passes"].as_array().map_or(0, |p| p.len()),
        rep["bytes_read"]
    )
}

/// Tests only: the compact source against the CSRs on random instances of several chunks (`m` from
/// 140,000 to 330,000 rows, `m_ex` 0 or 70,000 to 140,000), with numerators from a few dozen (index
/// width 1), from thousands (width 2) and all distinct (width 16, no dictionary): the integer pass,
/// the live segments, sum-check 1 at `J = 0, 1, 3`, the column table, the six `M̃_i(α, β)`, at three
/// batchings. Returns the number of (instance, batching) cases.
#[cfg(test)]
pub(super) fn check_random_sources(seed: u64, cases: usize, dir: &std::path::Path) -> usize {
    use super::instance::{Grids, Layout, PubKind, PubSegment, RunParams};
    use super::oracle::ThetaPin;
    let mut x = seed | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let q = Transcript::new(b"b4ap-rnd", &[seed as u8; 32]).challenge_prime_p("q");
    let m = FieldMont::new(q);
    let mut done = 0;
    for case in 0..cases {
        let width_class = case % 3;
        let rows_a = 140_000 + (next() % 190_000) as usize;
        let rows_e = if case % 2 == 0 { 0 } else { 70_000 + (next() % 70_000) as usize };
        let n_w = 200_000 + next() % 100_000;
        let par = RunParams { grids: Grids { f_x: 47, f_theta: 47, f_c: 75 }, b_w: 72, eps: rug::Rational::from((1, 1 << 24)), split: bitz::typed::SPLIT_06 };
        let pin = ThetaPin::dummy(47, bitz::typed::SPLIT_06).unwrap();
        let k_w = bitz::typed::ceil_log2(n_w as u128).max(1);
        let layout = Layout::first_fit(2, (pin.params.k, pin.params.n_used), (k_w, n_w));
        let ncol = (layout.w.col(0) + n_w) as u32;
        let pool: Vec<i128> = match width_class {
            0 => (0..40).map(|_| (next() % 2001) as i128 - 1000).filter(|v| *v != 0).collect(),
            1 => (0..3000).map(|_| (next() % 200_001) as i128 - 100_000).filter(|v| *v != 0).collect(),
            _ => vec![],
        };
        let num = |next: &mut dyn FnMut() -> u64| -> i128 {
            if pool.is_empty() { ((next() >> 1) as i64) as i128 | 1 } else { pool[(next() % pool.len() as u64) as usize] }
        };
        let mat = |rows: usize, next: &mut dyn FnMut() -> u64| -> Csr {
            let nnz = rows * 2 + (next() % rows.max(1) as u64) as usize;
            // Some rows long (more than 254 entries: the length's escape), most short, some empty.
            let mut e: Vec<(u32, u32, i128)> = (0..nnz).map(|_| ((next() % rows.max(1) as u64) as u32, (next() % ncol as u64) as u32, num(&mut *next))).collect();
            for t in 0..300 {
                e.push((7, (t * 13 + 5) as u32 % ncol, num(&mut *next)));
            }
            Csr::from_entries(rows, e).unwrap()
        };
        let approx = Structure { a: mat(rows_a, &mut next), b: mat(rows_a, &mut next), c: mat(rows_a, &mut next) };
        let exact = if rows_e == 0 { Structure::empty() } else { Structure { a: mat(rows_e, &mut next), b: mat(rows_e, &mut next), c: mat(rows_e, &mut next) } };
        let pubsegs = vec![PubSegment { kind: PubKind::One, name: "1".into(), col0: 0, len: 1 }, PubSegment { kind: PubKind::Out, name: "o".into(), col0: 1, len: 1 }];
        let inst = Instance::from_parts(par, layout, pubsegs, approx, exact, pin).unwrap();
        let sdir = dir.join(format!("case-{case}"));
        let _ = std::fs::remove_dir_all(&sdir);
        let sh = super::matsrc::shape_for_test(&inst, &sdir).unwrap();
        let widths: Vec<u32> = sh.files.iter().map(|c| c.hdr.idx_width).collect();
        // The integers: the witness, the weights, the public values.
        let f: Vec<i128> = (0..n_w).map(|_| (next() % (1 << 21)) as i128 - (1 << 20)).collect();
        let tw: Vec<i128> = (0..inst.theta.params.n_used).map(|_| (next() % 256) as i128 - 128).collect();
        let theta = ThetaOracle::memory(&inst.theta.params, tw).unwrap();
        let st = Statement { public: vec![1i128 << inst.par.grids.f_g(), (next() % 1000) as i128], prompt_ids: vec![], reply_ids: vec![] };
        let ints = IntCols::new(&inst, &st, &f, &theta).unwrap();
        let rnd = |n: usize, next: &mut dyn FnMut() -> u64| -> Vec<Fe> { (0..n).map(|_| m.to_mont(((next() as u128) << 64 | next() as u128) % q)).collect() };
        let zc = ZCols { w0: layout.w.col(0), w: rnd(n_w as usize, &mut next), t0: layout.theta.col(0), th: rnd(layout.theta.n_used as usize, &mut next), low: vec![(0, rnd(2, &mut next))] };
        let desc = DescRows { approx: vec![], exact: vec![] };
        let dc_inv = m.inv(pow2(&m, 75));
        let tau = rnd(inst.s, &mut next);
        let lambda = rnd(1, &mut next)[0];
        let claim = rnd(1, &mut next)[0];
        let gamma = rnd(1, &mut next)[0];
        let beta = rnd(layout.k, &mut next);
        let csr = CsrMats::of(&inst);
        let s1 = RowSrc { m, inst: &inst, mats: &csr, dicts: Default::default(), z: &zc, desc: &desc, dc_inv, gf: vec![], margin: None };
        let row_bits = inst.par.grids.row_bits();
        let ia = [int_pass_src(&csr, false, &ints, row_bits, true, Some(row_bits)).unwrap(), int_pass_src(&csr, true, &ints, row_bits, true, Some(row_bits)).unwrap()];
        let mut alpha = vec![];
        let mut sc1_ref = vec![];
        for j in [0usize, 1, 3] {
            let mut tr = Transcript::new(b"b4ap-rsc1", &[j as u8; 32]);
            let mut z1 = LeanZeroCheck::new(&s1, &tau, lambda, j);
            let r = sumcheck::prove(&mut z1, &m, q, &mut tr, "ior/sc1", claim);
            sc1_ref.push((r.clone(), z1.finals(&m)));
            alpha = r.1;
        }
        let seg = super::fast::SegProdPoly::SEG_BITS.min(layout.k).max(1);
        let t_ref: Vec<Sc2Table> = [seg, 3].iter().map(|c| sc2_table(&m, &inst, &csr, &s1.dicts, &desc, None, &alpha, gamma, *c).unwrap()).collect();
        let u_ref = eval_matrices(&m, &inst, &csr, &alpha, &beta).unwrap();
        for pb in [None, Some(1), Some(3)] {
            let mut cm = CmatMats::new(&sh, &inst).unwrap();
            cm.per_batch = pb;
            let s2 = RowSrc { m, inst: &inst, mats: &cm, dicts: std::array::from_fn(|i| dict_fe(&m, cm.dict(i))), z: &zc, desc: &desc, dc_inv, gf: vec![], margin: None };
            for (e, a) in ia.iter().enumerate() {
                let b = int_pass_src(&cm, e == 1, &ints, row_bits, true, Some(row_bits)).unwrap();
                assert_eq!((&a.s, &a.max, a.nonzero, &a.first, &a.zero_bits), (&b.s, &b.max, b.nonzero, &b.first, &b.zero_bits), "case {case}, batching {pb:?}: the integer pass, exact = {}", e == 1);
                assert!(a.residuals.as_ref().unwrap().iter().map(|x| x.to_bits()).eq(b.residuals.as_ref().unwrap().iter().map(|x| x.to_bits())), "case {case}: the residuals");
            }
            for (t, j) in [0usize, 1, 3].iter().enumerate() {
                let mut tr = Transcript::new(b"b4ap-rsc1", &[*j as u8; 32]);
                let mut z2 = LeanZeroCheck::new(&s2, &tau, lambda, *j);
                let r = sumcheck::prove(&mut z2, &m, q, &mut tr, "ior/sc1", claim);
                assert!(z2.take_err().is_none(), "case {case}: a pass failed");
                assert_eq!((&r, z2.finals(&m)), (&sc1_ref[t].0, sc1_ref[t].1), "case {case}, batching {pb:?}: sum-check 1 at J = {j}");
            }
            for (t, c) in [seg, 3].iter().enumerate() {
                let t2 = sc2_table(&m, &inst, &cm, &s2.dicts, &desc, None, &alpha, gamma, *c).unwrap();
                assert!(t2.live == t_ref[t].live && t2.tl == t_ref[t].tl, "case {case}, batching {pb:?}: the column table at 2^{c}");
            }
            assert_eq!(eval_matrices(&m, &inst, &cm, &alpha, &beta).unwrap(), u_ref, "case {case}, batching {pb:?}: the six M̃_i(α, β)");
            done += 1;
        }
        eprintln!("random case {case}: m = {rows_a}, m_ex = {rows_e}, index widths {widths:?}, {} chunks: the compact source equals the CSRs at three batchings", sh.files[0].n_chunks());
        let _ = std::fs::remove_dir_all(&sdir);
    }
    done
}
