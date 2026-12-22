//! Structured blocks for products with a public matrix (protocol v1, token-minor layout).
//!
//! A block encodes `C = A·W` with `A` (`M×K`) and `C` (`M×N`) entries of `z`, `W` (`K×N`) public:
//! - rows `R(i,j) = r₀ + j·M′ + i`, `i < M`, `j < N`, with `M′ = 2^⌈log M⌉`;
//! - `A_R1CS[R(i,j), c_A + k·M′ + i] = W[k,j]`, `B_R1CS[R(i,j), c_one] = 1`,
//!   `C_R1CS[R(i,j), c_C + j·M′ + i] = 1`.
//!
//! Positions here are in the MLE coordinates of `z` (the public block at 0, the witness block at
//! `2^{k_w}`); `a_col`/`c_col` are the same windows in the artifact's column numbering (public,
//! then witness, contiguous), which the explicit matrices and `z` use. `c_one` is `z`'s first
//! public entry, the constant 1, in both numberings.

use std::path::Path;

use ff::{FieldElem, FieldMont};
use i256::I256;
use model::{AFloat, F128, ToPrimitiveExt};
use parse::mat::{Matrix, MatrixData};
use rayon::prelude::*;
use serde::Deserialize;
use spain::inputs::{FromF64Matrix, R1CSMatrices};
use spain::prover::scale_factor;
use stream::bigvec::BigVec;
use transcript::FrameHasher;

use crate::field::eq_table;
use crate::statement::Layout;

#[derive(Clone, Debug)]
pub struct Block {
    pub name: String,
    pub r0: usize,
    /// Windows of `A` and `C` in MLE coordinates.
    pub a_mle: usize,
    pub c_mle: usize,
    /// The same windows in the artifact's column numbering.
    pub a_col: usize,
    pub c_col: usize,
    pub m: usize,
    pub mp: usize,
    pub k: usize,
    pub n: usize,
    /// `W` as numerators over `D`, row-major `K×N`.
    pub w: Vec<i128>,
    pub w_digest: [u8; 32],
}

impl Block {
    pub fn row(&self, i: usize, j: usize) -> usize {
        self.r0 + j * self.mp + i
    }
    pub fn a_col_of(&self, i: usize, k: usize) -> usize {
        self.a_col + k * self.mp + i
    }
    pub fn c_col_of(&self, i: usize, j: usize) -> usize {
        self.c_col + j * self.mp + i
    }
    fn mu(&self) -> usize {
        self.mp.trailing_zeros() as usize
    }
}

/// `H("weights" ‖ K ‖ N ‖ numerators of W, row-major, i128 little-endian)`, framed (docs/PROTOCOL.md §6.1).
pub fn weights_digest(k: usize, n: usize, w: &[i128]) -> [u8; 32] {
    let mut h = FrameHasher::new();
    h.field(b"weights");
    h.field(&(k as u64).to_le_bytes());
    h.field(&(n as u64).to_le_bytes());
    h.begin_field(w.len() as u64 * 16);
    // The same bytes in pieces of 4096 entries (a hash of a stream does not see the piece sizes).
    let mut buf = Vec::with_capacity(4096 * 16);
    for ch in w.chunks(4096) {
        buf.clear();
        for x in ch {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        h.piece(&buf);
    }
    h.finish()
}

/// The descriptor list (framed as in docs/PROTOCOL.md §6.1): the count, then each block (sorted by `r₀`) as
/// `r₀, c_A, c_C, c_one, M, K, N` (`u64` little-endian) followed by `H(W)`.
pub fn descriptors_bytes(blocks: &[Block]) -> Vec<u8> {
    let mut out = (blocks.len() as u64).to_le_bytes().to_vec();
    for b in blocks {
        for v in [b.r0, b.a_mle, b.c_mle, 0, b.m, b.k, b.n] {
            out.extend_from_slice(&(v as u64).to_le_bytes());
        }
        out.extend_from_slice(&b.w_digest);
    }
    out
}

#[derive(Deserialize)]
struct WindowJson {
    region: String,
    offset: u64,
}

#[derive(Deserialize)]
struct BlockJson {
    name: String,
    row0: u64,
    a: WindowJson,
    c: WindowJson,
    m: u64,
    k: u64,
    n: u64,
    w_file: String,
}

#[derive(Deserialize)]
struct BlocksFile {
    version: u32,
    blocks: Vec<BlockJson>,
}

/// Map an exported window to (MLE coordinate, artifact column, region length).
fn window(l: &Layout, w: &WindowJson) -> Result<(usize, usize, usize), String> {
    let o = w.offset as usize;
    match w.region.as_str() {
        "public" => Ok((o, o, l.pub_len)),
        "witness" => Ok((l.n_w() + o, l.pub_len + o, l.wit_len)),
        r => Err(format!("blocks: unknown region {r}")),
    }
}

/// Read `<data_dir>/<model>/blocks.json` and its `W` files; no file means no blocks. `W` goes
/// through the artifact's own f64 → numerator conversion, like every explicit coefficient.
pub fn load_blocks(data_dir: &Path, model: &str, l: &Layout, d_bits: u32) -> Result<Vec<Block>, String> {
    let dir = data_dir.join(model);
    let path = dir.join("blocks.json");
    if !path.exists() {
        return Ok(vec![]);
    }
    let file: BlocksFile = serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| e.to_string())?)
        .map_err(|e| format!("blocks.json: {e}"))?;
    if file.version != 1 {
        return Err("blocks.json: unsupported version".into());
    }
    let sf = AFloat(scale_factor::<F128>(d_bits as usize).to_rug_float());
    // The blocks are independent (own file, conversion and digest), so load them in parallel;
    // `collect` keeps the export's order, and they are sorted by r₀ below as before.
    let mut blocks = file.blocks.into_par_iter().map(|bj| -> Result<Block, String> {
        let (m, k, n) = (bj.m as usize, bj.k as usize, bj.n as usize);
        let sp = model::timing::span("load/2/read (thread-s)");
        let (_, wf) = Matrix::<f64>::from_file(&dir.join(&bj.w_file)).map_err(|e| format!("{}: {e}", bj.w_file))?;
        drop(sp);
        if wf.height() != k || wf.width() != n {
            return Err(format!("{}: W is {}×{}, expected {k}×{n}", bj.name, wf.height(), wf.width()));
        }
        let sp = model::timing::span("load/2/convert (thread-s)");
        let wi = <i128 as FromF64Matrix>::f64_to_int(&wf, sf.clone(), None);
        drop(sp);
        let w: Vec<i128> = match wi.data() {
            MatrixData::Dense(v) => v.as_slice().to_vec(),
            MatrixData::COO(_) => return Err("W must be dense".into()),
        };
        let (a_mle, a_col, a_len) = window(l, &bj.a)?;
        let (c_mle, c_col, c_len) = window(l, &bj.c)?;
        let mp = m.next_power_of_two();
        let b = Block {
            name: bj.name,
            r0: bj.row0 as usize,
            a_mle,
            c_mle,
            a_col,
            c_col,
            m,
            mp,
            k,
            n,
            w_digest: {
                let _sp = model::timing::span("load/2/digest (thread-s)");
                weights_digest(k, n, &w)
            },
            w,
        };
        // Alignment and bounds.
        if m == 0 || k == 0 || n == 0 {
            return Err(format!("{}: empty block", b.name));
        }
        if b.r0 % mp != 0 || b.a_mle % mp != 0 || b.c_mle % mp != 0 {
            return Err(format!("{}: windows are not aligned to M′ = {mp}", b.name));
        }
        if b.r0 + n * mp > l.m {
            return Err(format!("{}: row window past m", b.name));
        }
        let (ao, co) = (bj.a.offset as usize, bj.c.offset as usize);
        if ao + k * mp > a_len || co + n * mp > c_len {
            return Err(format!("{}: column window past its region", b.name));
        }
        Ok(b)
    }).collect::<Result<Vec<Block>, String>>()?;
    blocks.sort_by_key(|b| b.r0);
    for w in blocks.windows(2) {
        if w[0].r0 + w[0].n * w[0].mp > w[1].r0 {
            return Err(format!("{} and {}: row windows overlap", w[0].name, w[1].name));
        }
    }
    Ok(blocks)
}

/// Exclusivity: no explicit entry in a block's rows `R(i,j)`, `i < M`, `j < N`.
pub fn check_exclusivity(blocks: &[Block], mats: &R1CSMatrices<i128>) -> Result<(), String> {
    if blocks.is_empty() {
        return Ok(());
    }
    let mut owned = vec![false; mats.a.height()];
    for b in blocks {
        for j in 0..b.n {
            for i in 0..b.m {
                owned[b.row(i, j)] = true;
            }
        }
    }
    for (name, mm) in [("A", &mats.a), ("B", &mats.b), ("C", &mats.c)] {
        if let MatrixData::COO(v) = mm.data() {
            if let Some((r, _, _)) = v.iter().find(|(r, _, x)| *x != 0 && owned[*r]) {
                return Err(format!("exclusivity: explicit {name} entry in block row {r}"));
            }
        }
    }
    Ok(())
}

/// Largest `|numerator|` over all weights.
pub fn max_abs_weight(blocks: &[Block]) -> u128 {
    blocks.iter().flat_map(|b| b.w.iter()).map(|x| x.unsigned_abs()).max().unwrap_or(0)
}

// ---------------------------------------------------------------------------------------------
// Evaluation (verifier) and the prover's sum-check inputs.

/// `eq(x, idx)` for an integer index `idx < 2^{|x|}`, little-endian.
pub fn eq_at(m: &FieldMont, x: &[FieldElem], idx: u64) -> FieldElem {
    assert!(x.len() >= 64 || idx >> x.len() == 0, "eq_at: index out of range");
    let mut acc = m.one();
    for (j, &xj) in x.iter().enumerate() {
        let f = if j < 64 && (idx >> j) & 1 == 1 { xj } else { m.sub(m.one(), xj) };
        acc = m.mul(acc, f);
    }
    acc
}

/// `(eq(x, base + t))_{t < len}`: the range is split into at most `2⌈log len⌉ + 2` dyadic
/// intervals `[u·2^e, (u+1)·2^e)`, on each of which `eq(x, u·2^e + v) = eq(x_{<e}, v)·eq(x_{≥e}, u)`.
pub fn eq_range(m: &FieldMont, x: &[FieldElem], base: u64, len: usize) -> Vec<FieldElem> {
    let end = base + len as u64;
    assert!(x.len() >= 64 || end <= 1u64 << x.len(), "eq_range: range past 2^|x|");
    let mut out = Vec::with_capacity(len);
    let mut cur = base;
    while cur < end {
        let mut e = if cur == 0 { 63 } else { cur.trailing_zeros() };
        while e > 0 && (1u64 << e) > end - cur {
            e -= 1;
        }
        let e = e as usize;
        let tbl = eq_table(m, &x[..e]);
        let hi = eq_at(m, &x[e..], cur >> e);
        out.extend(tbl.iter().map(|t| m.mul(*t, hi)));
        cur += 1u64 << e;
    }
    out
}

/// `D^{−1}·Σ_j W[k,j]·a_j` for each `k`: the block's `W·a` in the field.
fn w_times(m: &FieldMont, b: &Block, a: &[FieldElem], d_inv: FieldElem) -> Vec<FieldElem> {
    (0..b.k)
        .into_par_iter()
        .map(|k| {
            let row = &b.w[k * b.n..(k + 1) * b.n];
            let acc = row.iter().zip(a).fold(m.zero(), |acc, (w, aj)| m.add(acc, m.mul(m.from_i128(*w), *aj)));
            m.mul(acc, d_inv)
        })
        .collect()
}

struct RowSide {
    eq_lo: Vec<FieldElem>, // eq(α_lo, i), i < M
    a: Vec<FieldElem>,     // eq(α_hi, r₀/M′ + j), j < N
}

fn row_side(m: &FieldMont, b: &Block, alpha: &[FieldElem]) -> RowSide {
    let mu = b.mu();
    let mut eq_lo = eq_table(m, &alpha[..mu]);
    eq_lo.truncate(b.m);
    let a = eq_range(m, &alpha[mu..], (b.r0 / b.mp) as u64, b.n);
    RowSide { eq_lo, a }
}

fn sum(m: &FieldMont, v: &[FieldElem]) -> FieldElem {
    v.iter().fold(m.zero(), |a, x| m.add(a, *x))
}

/// `(Ã, B̃, C̃)` of the blocks at `(α, β)` (the blocks' closed forms).
pub fn eval_blocks(
    m: &FieldMont,
    blocks: &[Block],
    alpha: &[FieldElem],
    beta: &[FieldElem],
    d_inv: FieldElem,
) -> (FieldElem, FieldElem, FieldElem) {
    let (mut ea, mut eb, mut ec) = (m.zero(), m.zero(), m.zero());
    let eq_one = eq_at(m, beta, 0); // c_one = 0
    for b in blocks {
        let mu = b.mu();
        let rs = row_side(m, b, alpha);
        let mut eq_blo = eq_table(m, &beta[..mu]);
        eq_blo.truncate(b.m);
        let t = rs.eq_lo.iter().zip(&eq_blo).fold(m.zero(), |acc, (x, y)| m.add(acc, m.mul(*x, *y)));
        let s_alpha = sum(m, &rs.eq_lo);
        let bk = eq_range(m, &beta[mu..], (b.a_mle / b.mp) as u64, b.k);
        let cj = eq_range(m, &beta[mu..], (b.c_mle / b.mp) as u64, b.n);
        let wa = w_times(m, b, &rs.a, d_inv);
        let btwa = bk.iter().zip(&wa).fold(m.zero(), |acc, (x, y)| m.add(acc, m.mul(*x, *y)));
        ea = m.add(ea, m.mul(t, btwa));
        eb = m.add(eb, m.mul(eq_one, m.mul(s_alpha, sum(m, &rs.a))));
        let ac = rs.a.iter().zip(&cj).fold(m.zero(), |acc, (x, y)| m.add(acc, m.mul(*x, *y)));
        ec = m.add(ec, m.mul(t, ac));
    }
    (ea, eb, ec)
}

/// The prover's second-sum-check columns: adds each block's `cx1·M` (for `M = A, B, C`) to the
/// explicit part, in the artifact's column numbering.
pub fn add_inner_columns(
    m: &FieldMont,
    blocks: &[Block],
    alpha: &[FieldElem],
    d_inv: FieldElem,
    cols: [&mut BigVec<FieldElem>; 3],
) {
    let [ca, cb, cc] = cols;
    for b in blocks {
        let rs = row_side(m, b, alpha);
        let wa = w_times(m, b, &rs.a, d_inv);
        for i in 0..b.m {
            for (k, wk) in wa.iter().enumerate() {
                let c = b.a_col_of(i, k);
                ca[c] = m.add(ca[c], m.mul(rs.eq_lo[i], *wk));
            }
            for (j, aj) in rs.a.iter().enumerate() {
                let c = b.c_col_of(i, j);
                cc[c] = m.add(cc[c], m.mul(rs.eq_lo[i], *aj));
            }
        }
        cb[0] = m.add(cb[0], m.mul(sum(m, &rs.eq_lo), sum(m, &rs.a)));
    }
}

/// `eq(α, R(i,j))` for the first and last entry of each block, as the block code computes it, to
/// compare with the artifact's row table (`trunc_kronecker_prod`): a convention self-check.
pub fn row_eq_samples(m: &FieldMont, blocks: &[Block], alpha: &[FieldElem]) -> Vec<(usize, FieldElem)> {
    let mut out = Vec::new();
    for b in blocks {
        let rs = row_side(m, b, alpha);
        out.push((b.row(0, 0), m.mul(rs.eq_lo[0], rs.a[0])));
        out.push((b.row(b.m - 1, b.n - 1), m.mul(rs.eq_lo[b.m - 1], rs.a[b.n - 1])));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Exact products A·W (first sum-check and S).

#[inline]
fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    const M: u128 = u64::MAX as u128;
    let (a1, a0) = (a >> 64, a & M);
    let (b1, b0) = (b >> 64, b & M);
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let mid = (p00 >> 64) + (p01 & M) + (p10 & M);
    ((a1 * b1) + (p01 >> 64) + (p10 >> 64) + (mid >> 64), (p00 & M) | (mid << 64))
}

/// A signed 256-bit accumulator in two's complement (`hi`, `lo`).
#[derive(Clone, Copy, Default)]
struct Acc256 {
    lo: u128,
    hi: u128,
}

impl Acc256 {
    #[inline]
    fn add_prod(&mut self, a: i128, b: i128) {
        let (ph, pl) = mul_wide(a.unsigned_abs(), b.unsigned_abs());
        if (a < 0) == (b < 0) {
            let (lo, c) = self.lo.overflowing_add(pl);
            self.lo = lo;
            self.hi = self.hi.wrapping_add(ph).wrapping_add(c as u128);
        } else {
            let (lo, bw) = self.lo.overflowing_sub(pl);
            self.lo = lo;
            self.hi = self.hi.wrapping_sub(ph).wrapping_sub(bw as u128);
        }
    }
    fn to_i256(self) -> I256 {
        I256::from_le_limbs([self.lo as u64, (self.lo >> 64) as u64, self.hi as u64, (self.hi >> 64) as u64])
    }
}

/// `(A·W)[i,j]` as exact numerators over `D²`, index `i·N + j`. No overflow is possible under the
/// The statement's hypotheses (`|W| ≤ 2^96`, `|A| < 2^127`, `K ≤ 2^32`), which the statement checks.
pub fn exact_products(b: &Block, z: &[i128]) -> Vec<I256> {
    // All rows' chunks in one parallel loop (M = 32 rows of N = 768 gave 3 tasks at a time).
    let chunk = 256usize;
    let mut out = vec![I256::from_i128(0); b.m * b.n];
    let a_rows: Vec<Vec<i128>> = (0..b.m).map(|i| (0..b.k).map(|k| z[b.a_col_of(i, k)]).collect()).collect();
    let per_row = b.n.div_ceil(chunk);
    let mut slots: Vec<(usize, usize, &mut [I256])> = Vec::with_capacity(b.m * per_row);
    for (i, row) in out.chunks_mut(b.n).enumerate() {
        for (ci, slot) in row.chunks_mut(chunk).enumerate() {
            slots.push((i, ci, slot));
        }
    }
    slots.into_par_iter().for_each(|(i, ci, slot)| {
        let a_row = &a_rows[i];
        {
            let j0 = ci * chunk;
            let mut acc = vec![Acc256::default(); slot.len()];
            for (k, &ak) in a_row.iter().enumerate() {
                if ak == 0 {
                    continue;
                }
                let wrow = &b.w[k * b.n + j0..k * b.n + j0 + slot.len()];
                for (x, &w) in acc.iter_mut().zip(wrow) {
                    x.add_prod(w, ak);
                }
            }
            for (s, x) in slot.iter_mut().zip(acc) {
                *s = x.to_i256();
            }
        }
    });
    out
}

/// Field value of an exact numerator; `two128` is `2^128 mod q`.
pub fn i256_to_field(m: &FieldMont, x: I256, two128: FieldElem) -> FieldElem {
    let neg = x < I256::from_i128(0);
    let mag = if neg { x.wrapping_neg() } else { x };
    let l = mag.to_le_limbs();
    let lo = (l[0] as u128) | ((l[1] as u128) << 64);
    let hi = (l[2] as u128) | ((l[3] as u128) << 64);
    let v = m.add(m.to_mont(lo), m.mul(m.to_mont(hi), two128));
    if neg { m.neg(v) } else { v }
}

/// The prover's first-sum-check rows: adds each block's rows of `(Az, Bz, Cz)` over `F_q`, from
/// the exact products (`Az = (A·W)·D^{−2}`), `B = 1` on the constant, `C = 1` on `C[i,j]`.
pub fn add_outer_rows(
    m: &FieldMont,
    blocks: &[Block],
    products: &[Vec<I256>],
    z_mont: &[FieldElem],
    d_inv: FieldElem,
    rows: [&mut BigVec<FieldElem>; 3],
) {
    let [az, bz, cz] = rows;
    let d_inv2 = m.sqr(d_inv);
    let two128 = crate::field::pow2(m, 128);
    for (b, p) in blocks.iter().zip(products) {
        for i in 0..b.m {
            for j in 0..b.n {
                let r = b.row(i, j);
                az[r] = m.add(az[r], m.mul(i256_to_field(m, p[i * b.n + j], two128), d_inv2));
                bz[r] = m.add(bz[r], z_mont[0]);
                cz[r] = m.add(cz[r], z_mont[b.c_col_of(i, j)]);
            }
        }
    }
}

/// Write each block's rows of `(Az, Bz, Cz)` as exact numerators over `D²` into the row vectors
/// (the explicit part has no entries there, by exclusivity).
pub fn fill_exact_rows(
    blocks: &[Block],
    products: &[Vec<I256>],
    z: &[i128],
    d_bits: u32,
    rows: [&mut [I256]; 3],
) -> Result<(), String> {
    let [az, bz, cz] = rows;
    let d = I256::from_i128(1i128 << d_bits.min(126));
    if d_bits > 126 {
        return Err("exact: D too large".into());
    }
    let bval = d.checked_mul(I256::from_i128(z[0])).ok_or("exact: overflow")?;
    for (b, p) in blocks.iter().zip(products) {
        for i in 0..b.m {
            for j in 0..b.n {
                let r = b.row(i, j);
                az[r] = p[i * b.n + j];
                bz[r] = bval;
                cz[r] = d.checked_mul(I256::from_i128(z[b.c_col_of(i, j)])).ok_or("exact: overflow")?;
            }
        }
    }
    Ok(())
}

/// The blocks as explicit entries (for tests and for the DARK export): `W` numerators in `A`,
/// numerator `D` (the coefficient 1) in `B` and `C`.
pub fn expand(blocks: &[Block], mats: &R1CSMatrices<i128>, d_bits: u32) -> R1CSMatrices<i128> {
    let d = 1i128 << d_bits;
    let coo = |mm: &Matrix<i128>| -> Vec<(usize, usize, i128)> {
        match mm.data() {
            MatrixData::COO(v) => v.iter().copied().collect(),
            MatrixData::Dense(_) => panic!("expand: dense matrix"),
        }
    };
    let (mut ea, mut eb, mut ec) = (coo(&mats.a), coo(&mats.b), coo(&mats.c));
    for b in blocks {
        for j in 0..b.n {
            for i in 0..b.m {
                let r = b.row(i, j);
                for k in 0..b.k {
                    let w = b.w[k * b.n + j];
                    if w != 0 {
                        ea.push((r, b.a_col_of(i, k), w));
                    }
                }
                eb.push((r, 0, d));
                ec.push((r, b.c_col_of(i, j), d));
            }
        }
    }
    let mk = |v: Vec<(usize, usize, i128)>, like: &Matrix<i128>| {
        Matrix::new(MatrixData::COO(BigVec::from_vec(v)), like.width(), like.height(), None, "expanded".into())
    };
    R1CSMatrices { a: mk(ea, &mats.a), b: mk(eb, &mats.b), c: mk(ec, &mats.c) }
}

#[cfg(test)]
mod tests;
