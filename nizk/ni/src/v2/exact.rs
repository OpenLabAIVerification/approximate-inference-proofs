//! Exact integer arithmetic of the v2 prover (docs/PROTOCOL.md §4.1, §4.3, §4.4, §6.9).
//!
//! Every value of `z` is put over `D_g`: a public value is its numerator `a`, a witness value
//! `f/D_x` is `f·2^{F_g−F_x}`, a weight `t/D_θ` is `t·2^{F_g−F_θ}`. A matrix entry is `a/D_c`, so
//! a row sum `(Mz)_r` is the integer `N_r = Σ a·zg` over `D_c·D_g`, and the residual of row `r` is
//! `E_r = e_r/G` with `e_r = N^A_r·N^B_r − D_c·D_g·N^C_r` and `G = D_c²·D_g²`. So
//! `S = G²·‖E‖₂² = Σ e_r²` over the approximate rows is an integer, and an exact row holds iff
//! its `e_r` is `0`.
//!
//! Row sums fit a signed 256-bit integer under `assert_parameters()` (`|a| ≤ 2^96`,
//! `|zg| < 2^127`, at most `2^32` terms); the sums are checked anyway.

use i256::I256;
use rayon::prelude::*;
use rug::Integer;

use super::instance::{Csr, Instance, Statement, Structure};
use crate::exact::i256_to_integer;

/// The assignment `z` as numerators over `D_g`, for the columns `[0, used_cols)`; every column
/// past the end is `0`.
pub struct Assignment {
    zg: Vec<i128>,
}

impl Assignment {
    /// From the public values, the witness integers `f` (on `D_x`, the positions `x < n_w^used`)
    /// and the weight integers `t(x)` (on `D_θ`, `x < n_θ^used`).
    pub fn build<T: Fn(usize) -> i128 + Sync>(inst: &Instance, st: &Statement, f: &[i128], t: T) -> Result<Assignment, String> {
        let (l, g) = (&inst.layout, &inst.par.grids);
        if f.len() as u64 != l.w.n_used {
            return Err(format!("{} witness values, the layout has n_w^used = {}", f.len(), l.w.n_used));
        }
        let f_g = g.f_g();
        let mut zg = vec![0i128; inst.used_cols()];
        let mut off = 0;
        for s in &inst.pubsegs {
            zg[s.col0 as usize..s.col0 as usize + s.len].copy_from_slice(&st.public[off..off + s.len]);
            off += s.len;
        }
        let (sw, sth) = (f_g - g.f_x, f_g - g.f_theta);
        let w0 = l.w.col(0) as usize;
        zg[w0..w0 + f.len()].par_iter_mut().zip(f.par_iter()).for_each(|(z, x)| *z = *x << sw);
        let t0 = l.theta.col(0) as usize;
        zg[t0..t0 + l.theta.n_used as usize].par_iter_mut().enumerate().for_each(|(x, z)| *z = t(x) << sth);
        Ok(Assignment { zg })
    }

    pub fn values(&self) -> &[i128] {
        &self.zg
    }
}

/// A signed 256-bit accumulator, `hi·2^128 + lo` in two's complement (the same sums and the same
/// overflow test as checked `I256` arithmetic; v1's `exact::S256`, which is private there).
#[derive(Clone, Copy, Default)]
pub(super) struct S256 {
    hi: i128,
    lo: u128,
}

impl S256 {
    #[inline(always)]
    pub(super) fn prod(a: i128, b: i128) -> S256 {
        const M: u128 = u64::MAX as u128;
        let (x, y) = (a.unsigned_abs(), b.unsigned_abs());
        let (x1, x0, y1, y0) = (x >> 64, x & M, y >> 64, y & M);
        let (p00, p01, p10, p11) = (x0 * y0, x0 * y1, x1 * y0, x1 * y1);
        let mid = (p00 >> 64) + (p01 & M) + (p10 & M);
        let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64); // ≤ 2^126 for |a|, |b| ≤ 2^127
        let lo = (p00 & M) | (mid << 64);
        if (a < 0) != (b < 0) {
            let (nlo, borrow) = 0u128.overflowing_sub(lo);
            S256 { hi: -(hi as i128) - borrow as i128, lo: nlo }
        } else {
            S256 { hi: hi as i128, lo }
        }
    }
    #[inline(always)]
    pub(super) fn checked_add(self, p: S256) -> Option<S256> {
        let (lo, carry) = self.lo.overflowing_add(p.lo);
        let hi = self.hi.checked_add(p.hi + carry as i128)?;
        Some(S256 { hi, lo })
    }
    pub(super) fn to_i256(self) -> I256 {
        let hi = self.hi as u128;
        I256::from_le_limbs([self.lo as u64, (self.lo >> 64) as u64, hi as u64, (hi >> 64) as u64])
    }
}

/// `N_r = Σ_c a_{rc}·zg_c` for every row of `m`, in parallel over the rows.
pub fn row_sums(m: &Csr, z: &Assignment) -> Result<Vec<I256>, String> {
    let zg = z.values();
    (0..m.rows)
        .into_par_iter()
        .with_min_len(1 << 10)
        .map(|r| {
            let (cols, vals) = m.row(r);
            let mut acc = S256::default();
            for (c, v) in cols.iter().zip(vals) {
                let zc = zg.get(*c as usize).copied().unwrap_or(0);
                if zc == i128::MIN || *v == i128::MIN {
                    return Err("exact: a factor of −2^127".to_string());
                }
                acc = acc.checked_add(S256::prod(*v, zc)).ok_or("exact: a row sum overflows 256 bits")?;
            }
            Ok(acc.to_i256())
        })
        .collect()
}

/// The three row-sum vectors of one structure.
pub struct Rows {
    pub a: Vec<I256>,
    pub b: Vec<I256>,
    pub c: Vec<I256>,
}

impl Rows {
    pub fn of(st: &Structure, z: &Assignment) -> Result<Rows, String> {
        let (a, (b, c)) = rayon::join(|| row_sums(&st.a, z), || rayon::join(|| row_sums(&st.b, z), || row_sums(&st.c, z)));
        Ok(Rows { a: a?, b: b?, c: c? })
    }
    pub fn len(&self) -> usize {
        self.a.len()
    }
    pub fn is_empty(&self) -> bool {
        self.a.is_empty()
    }

    /// Whether row `r` holds exactly: `N^A·N^B = D_c·D_g·N^C` on the integers.
    pub fn is_zero(&self, r: usize, row_bits: u32) -> bool {
        let zero = I256::from_i128(0);
        if self.a[r] == zero || self.b[r] == zero {
            return self.c[r] == zero;
        }
        i256_to_integer(self.a[r]) * i256_to_integer(self.b[r]) == i256_to_integer(self.c[r]) << row_bits
    }

    /// `e_r = N^A_r·N^B_r − 2^{row_bits}·N^C_r`.
    pub fn residual(&self, r: usize, row_bits: u32) -> Integer {
        let zero = I256::from_i128(0);
        if (self.a[r] == zero || self.b[r] == zero) && self.c[r] == zero {
            return Integer::new();
        }
        i256_to_integer(self.a[r]) * i256_to_integer(self.b[r]) - (i256_to_integer(self.c[r]) << row_bits)
    }

    /// `Σ_r e_r²` and `max_r |e_r|`, in parallel over chunks of rows.
    pub fn s_and_max(&self, row_bits: u32) -> (Integer, Integer) {
        const CH: usize = 1 << 14;
        let parts: Vec<(Integer, Integer)> = (0..self.len().div_ceil(CH))
            .into_par_iter()
            .map(|p| {
                let (mut s, mut mx) = (Integer::new(), Integer::new());
                for r in p * CH..((p + 1) * CH).min(self.len()) {
                    let e = self.residual(r, row_bits);
                    if e != 0 {
                        let a = e.clone().abs();
                        if a > mx {
                            mx = a;
                        }
                        s += e.square();
                    }
                }
                (s, mx)
            })
            .collect();
        let (mut s, mut mx) = (Integer::new(), Integer::new());
        for (ps, pm) in parts {
            s += ps;
            if pm > mx {
                mx = pm;
            }
        }
        (s, mx)
    }

    /// The rows whose residual is not zero: their number and the first `cap` of them.
    pub fn nonzero_rows(&self, row_bits: u32, cap: usize) -> (u64, Vec<usize>) {
        let bad: Vec<usize> = (0..self.len()).into_par_iter().with_min_len(1 << 12).filter(|r| !self.is_zero(*r, row_bits)).collect();
        (bad.len() as u64, bad.into_iter().take(cap).collect())
    }
}

/// The bitmap of exact rows in the export's row order, for an instance built from an export: bit `r % 8` of
/// byte `r / 8` is 1 when the export's row `r` has integer residual 0 in the v2 assignment.
pub fn zero_bitmap(inst: &Instance, approx: &Rows, exact: &Rows) -> (Vec<u8>, u64) {
    let row_bits = inst.par.grids.row_bits();
    let m = inst.approx_src.len() + inst.exact_src.len();
    let mut bits = vec![0u8; m.div_ceil(8)];
    let mut count = 0;
    for (rows, src) in [(approx, &inst.approx_src), (exact, &inst.exact_src)] {
        let zero: Vec<bool> = (0..rows.len()).into_par_iter().with_min_len(1 << 12).map(|r| rows.is_zero(r, row_bits)).collect();
        for (r, z) in zero.iter().enumerate() {
            if *z {
                let o = src[r] as usize;
                bits[o / 8] |= 1 << (o % 8);
                count += 1;
            }
        }
    }
    (bits, count)
}
