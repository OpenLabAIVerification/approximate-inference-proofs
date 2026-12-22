//! Exact integer arithmetic for `S = ‖E‖₂²·D^8` (round 1 of Π_IOR; docs/PROTOCOL.md §4.1 for v2).
//!
//! Matrix entries and `z` are `i128` numerators over `D`, so `(Mz)_r = Σ a·f` is a numerator over
//! `D²`. Under the statement's hypotheses (`|a| ≤ N_X ≤ 2^96`, `|f| < 2^127`, at most `2^32` terms per
//! row) every row sum fits in a signed 256-bit integer; the arithmetic is checked anyway. The row
//! errors `E_r·D^4 = (Az)_r(Bz)_r − D²(Cz)_r` and their squares are formed in `rug` integers.
//!
//! This replaces the artifact's `compute_squared_error_hp`, which gives the same value but routes
//! every row through a decimal string.

use i256::I256;
use parse::mat::{Matrix, MatrixData};
use rug::Integer;
use rug::integer::Order;
use spain::inputs::R1CSMatrices;

pub fn i256_to_integer(x: I256) -> Integer {
    let neg = x < I256::from_i128(0);
    let mag = if neg { x.wrapping_neg() } else { x };
    let v = Integer::from_digits(&mag.to_le_limbs(), Order::Lsf);
    if neg { -v } else { v }
}

/// `M·z` over the integers for an explicit (COO) matrix. When the entries' rows are
/// non-decreasing, in parallel over chunks cut at row changes, each row summed by one thread in
/// the original order (so the same values and the same overflow errors); otherwise
/// [`mat_vec_serial`].
pub fn mat_vec(m: &Matrix<i128>, z: &[i128]) -> Result<Vec<I256>, String> {
    use rayon::prelude::*;
    let entries = match m.data() {
        MatrixData::COO(entries) => entries.as_slice(),
        MatrixData::Dense(_) => return Err("exact: expected a COO matrix".into()),
    };
    if entries.len() < (1 << 16) || !entries.par_windows(2).all(|w| w[0].0 <= w[1].0) {
        if model::timing::enabled() && entries.len() >= (1 << 16) {
            model::timing::add("path/mat_vec serial (rows unsorted)".into(), 0.0);
        }
        return mat_vec_serial(m, z);
    }
    let parts = 4 * rayon::current_num_threads();
    let mut cuts = vec![0usize];
    for p in 1..parts {
        let mut i = entries.len() * p / parts;
        let last = *cuts.last().unwrap();
        if i <= last {
            continue;
        }
        while i < entries.len() && entries[i].0 == entries[i - 1].0 {
            i += 1;
        }
        if i < entries.len() && i > last {
            cuts.push(i);
        }
    }
    cuts.push(entries.len());
    let zero = I256::from_i128(0);
    let mut out = vec![zero; m.height()];
    let sums: Vec<(usize, Vec<I256>)> = cuts
        .par_windows(2)
        .map(|w| -> Result<(usize, Vec<I256>), String> {
            let ch = &entries[w[0]..w[1]];
            let r0 = ch[0].0;
            // Two-limb signed accumulators: the same sums and the same overflow test as the
            // checked I256 arithmetic (a product of two i128 never overflows 256 bits).
            let mut acc = vec![S256::default(); ch[ch.len() - 1].0 - r0 + 1];
            for (r, c, v) in ch {
                acc[r - r0] = acc[r - r0].checked_add(S256::prod(*v, z[*c])).ok_or("exact: row sum overflows 256 bits")?;
            }
            Ok((r0, acc.into_iter().map(S256::to_i256).collect()))
        })
        .collect::<Result<_, String>>()?;
    for (r0, acc) in sums {
        out[r0..r0 + acc.len()].copy_from_slice(&acc);
    }
    Ok(out)
}

/// A signed 256-bit integer as `hi·2^128 + lo`, two's complement (`mat_vec`'s accumulator).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct S256 {
    hi: i128,
    lo: u128,
}

impl S256 {
    /// `a·b` exactly (|a·b| ≤ 2^254).
    #[inline(always)]
    fn prod(a: i128, b: i128) -> S256 {
        const M: u128 = u64::MAX as u128;
        let (x, y) = (a.unsigned_abs(), b.unsigned_abs());
        let (x1, x0, y1, y0) = (x >> 64, x & M, y >> 64, y & M);
        let (p00, p01, p10, p11) = (x0 * y0, x0 * y1, x1 * y0, x1 * y1);
        let mid = (p00 >> 64) + (p01 & M) + (p10 & M);
        let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64); // < 2^126
        let lo = (p00 & M) | (mid << 64);
        if (a < 0) != (b < 0) {
            // −(hi·2^128 + lo)
            let (nlo, borrow) = 0u128.overflowing_sub(lo);
            S256 { hi: -(hi as i128) - borrow as i128, lo: nlo }
        } else {
            S256 { hi: hi as i128, lo }
        }
    }
    /// `self + p`, or `None` if the signed 256-bit sum overflows.
    #[inline(always)]
    fn checked_add(self, p: S256) -> Option<S256> {
        let (lo, carry) = self.lo.overflowing_add(p.lo);
        // |p.hi| ≤ 2^126 for a product, so p.hi + carry cannot overflow; the 256-bit sum
        // overflows exactly when the high limbs' signed sum does.
        let hi = self.hi.checked_add(p.hi + carry as i128)?;
        Some(S256 { hi, lo })
    }
    fn to_i256(self) -> I256 {
        let hi = self.hi as u128;
        I256::from_le_limbs([self.lo as u64, (self.lo >> 64) as u64, hi as u64, (hi >> 64) as u64])
    }
}

/// The original serial [`mat_vec`] (and its reference in tests).
pub fn mat_vec_serial(m: &Matrix<i128>, z: &[i128]) -> Result<Vec<I256>, String> {
    let zero = I256::from_i128(0);
    let mut out = vec![zero; m.height()];
    match m.data() {
        MatrixData::COO(entries) => {
            for (r, c, v) in entries.iter() {
                let t = I256::from_i128(*v)
                    .checked_mul(I256::from_i128(z[*c]))
                    .ok_or("exact: product overflows 256 bits")?;
                out[*r] = out[*r].checked_add(t).ok_or("exact: row sum overflows 256 bits")?;
            }
        }
        MatrixData::Dense(_) => return Err("exact: expected a COO matrix".into()),
    }
    Ok(out)
}

/// `S = Σ_r ((Az)_r·(Bz)_r − D²·(Cz)_r)²`, given the three row-sum vectors. Partial sums over
/// row chunks in parallel, then their sum: integer addition is exact, so the same `S`.
pub fn s_from_rows(az: &[I256], bz: &[I256], cz: &[I256], d_bits: u32) -> Integer {
    use rayon::prelude::*;
    const CH: usize = 1 << 15;
    let parts: Vec<Integer> = (0..az.len().div_ceil(CH))
        .into_par_iter()
        .map(|p| {
            let lo = p * CH;
            let hi = (lo + CH).min(az.len());
            s_from_rows_serial(&az[lo..hi], &bz[lo..hi], &cz[lo..hi], d_bits)
        })
        .collect();
    let mut s = Integer::new();
    for x in parts {
        s += x;
    }
    s
}

/// The original serial [`s_from_rows`].
pub fn s_from_rows_serial(az: &[I256], bz: &[I256], cz: &[I256], d_bits: u32) -> Integer {
    let zero = I256::from_i128(0);
    let d2 = Integer::from(1) << (2 * d_bits);
    let mut s = Integer::new();
    for r in 0..az.len() {
        if az[r] == zero && cz[r] == zero {
            continue; // E_r = 0
        }
        let mut e = i256_to_integer(az[r]) * i256_to_integer(bz[r]);
        e -= Integer::from(&d2 * &i256_to_integer(cz[r]));
        s += e.square();
    }
    s
}

/// `S` for an instance with only explicit matrices.
pub fn exact_s(mats: &R1CSMatrices<i128>, z: &[i128], d_bits: u32) -> Result<Integer, String> {
    let az = mat_vec(&mats.a, z)?;
    let bz = mat_vec(&mats.b, z)?;
    let cz = mat_vec(&mats.c, z)?;
    Ok(s_from_rows(&az, &bz, &cz, d_bits))
}

/// Each row's `E_r = ((Az)_r(Bz)_r − D²(Cz)_r) / D^4` as `f64` (the exact integer, then
/// one rounding to `f64`).
pub fn row_errors(az: &[I256], bz: &[I256], cz: &[I256], d_bits: u32) -> Vec<f64> {
    use rayon::prelude::*;
    let zero = I256::from_i128(0);
    let d2 = Integer::from(1) << (2 * d_bits);
    (0..az.len())
        .into_par_iter()
        .with_min_len(1 << 12)
        .map(|r| {
            if az[r] == zero && cz[r] == zero {
                return 0.0;
            }
            let mut e = i256_to_integer(az[r]) * i256_to_integer(bz[r]);
            e -= Integer::from(&d2 * &i256_to_integer(cz[r]));
            // E·D^{−4} = m·2^{ex − 4·d_bits}, m ∈ [0.5, 1): no overflow in the conversion.
            let (m, ex) = e.to_f64_exp();
            m * 2f64.powi(ex as i32 - 4 * d_bits as i32)
        })
        .collect()
}

/// Which rows have integer residual exactly zero, `(Az)_r·(Bz)_r = D²·(Cz)_r`, decided on the
/// exact integers (no floating point). Returns a bitmap packed little-endian within each byte
/// (bit `r % 8` of byte `r / 8` is 1 when row `r` is zero; `numpy.unpackbits(..., bitorder="little")`)
/// and the number of zero rows.
pub fn row_zero_bitmap(az: &[I256], bz: &[I256], cz: &[I256], d_bits: u32) -> (Vec<u8>, u64) {
    use rayon::prelude::*;
    let zero = I256::from_i128(0);
    let d2 = Integer::from(1) << (2 * d_bits);
    let bytes: Vec<u8> = (0..az.len().div_ceil(8))
        .into_par_iter()
        .with_min_len(1 << 10)
        .map(|k| {
            let mut byte = 0u8;
            for r in 8 * k..(8 * k + 8).min(az.len()) {
                let is_zero = if az[r] == zero || bz[r] == zero {
                    cz[r] == zero
                } else {
                    let lhs = i256_to_integer(az[r]) * i256_to_integer(bz[r]);
                    lhs == Integer::from(&d2 * &i256_to_integer(cz[r]))
                };
                if is_zero {
                    byte |= 1 << (r % 8);
                }
            }
            byte
        })
        .collect();
    let count = bytes.iter().map(|b| b.count_ones() as u64).sum();
    (bytes, count)
}

/// The three exact row-sum vectors (blocks filled in) and the block products.
pub fn exact_rows_with_blocks(
    mats: &R1CSMatrices<i128>,
    blocks: &[crate::blocks::Block],
    z: &[i128],
    d_bits: u32,
) -> Result<(Vec<I256>, Vec<I256>, Vec<I256>, Vec<Vec<I256>>), String> {
    let mut az = mat_vec(&mats.a, z)?;
    let mut bz = mat_vec(&mats.b, z)?;
    let mut cz = mat_vec(&mats.c, z)?;
    let products: Vec<Vec<I256>> = blocks.iter().map(|b| crate::blocks::exact_products(b, z)).collect();
    crate::blocks::fill_exact_rows(blocks, &products, z, d_bits, [&mut az, &mut bz, &mut cz])?;
    Ok((az, bz, cz, products))
}

/// `S` for an instance with explicit matrices and structured blocks; also returns each block's exact
/// products `A·W`, which the prover reuses for the first sum-check.
pub fn exact_s_with_blocks(
    mats: &R1CSMatrices<i128>,
    blocks: &[crate::blocks::Block],
    z: &[i128],
    d_bits: u32,
) -> Result<(Integer, Vec<Vec<I256>>), String> {
    use model::timing::span;
    let sp = span("S/1 mat_vec");
    let mut az = mat_vec(&mats.a, z)?;
    let mut bz = mat_vec(&mats.b, z)?;
    let mut cz = mat_vec(&mats.c, z)?;
    drop(sp);
    let sp = span("S/2 block products");
    let products: Vec<Vec<I256>> = blocks.iter().map(|b| crate::blocks::exact_products(b, z)).collect();
    crate::blocks::fill_exact_rows(blocks, &products, z, d_bits, [&mut az, &mut bz, &mut cz])?;
    drop(sp);
    let _sp = span("S/3 s_from_rows");
    Ok((s_from_rows(&az, &bz, &cz, d_bits), products))
}

#[cfg(test)]
mod tests {
    use super::*;
    use stream::bigvec::BigVec;

    fn rnd(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// The two-limb product and checked sum against I256's.
    #[test]
    fn s256_matches_i256() {
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut vals = vec![0i128, 1, -1, i128::MAX, i128::MIN + 1, i128::MIN, 1 << 64, -(1 << 64), (1 << 64) - 1];
        for _ in 0..2000 {
            vals.push((((rnd(&mut s) as u128) << 64) | rnd(&mut s) as u128) as i128 >> (rnd(&mut s) % 127));
        }
        for &a in &vals {
            for &b in vals.iter().step_by(7) {
                let want = I256::from_i128(a).checked_mul(I256::from_i128(b)).unwrap();
                assert!(S256::prod(a, b).to_i256() == want, "{a} * {b}");
                // Sums of several products, overflow included.
                let mut acc_s = Some(S256::default());
                let mut acc_i = Some(I256::from_i128(0));
                for _ in 0..3 {
                    acc_s = acc_s.and_then(|x| x.checked_add(S256::prod(a, b)));
                    acc_i = acc_i.and_then(|x| x.checked_add(want));
                    assert_eq!(acc_s.map(S256::to_i256), acc_i);
                }
            }
        }
    }

    /// The parallel `mat_vec` and `s_from_rows` against the serial ones.
    #[test]
    fn parallel_exact_s_matches_the_serial_code() {
        let mut s = 0x2545f4914f6cdd1du64;
        let (h, w) = (20_000usize, 5_000usize);
        let z: Vec<i128> = (0..w).map(|_| (rnd(&mut s) as i64 as i128) << 40).collect();
        let mut entries = Vec::new();
        for r in 0..h {
            for _ in 0..(rnd(&mut s) % 9) {
                entries.push((r, (rnd(&mut s) as usize) % w, (rnd(&mut s) as i64 as i128) << 30));
            }
        }
        assert!(entries.len() >= 1 << 16);
        let mk = |e: Vec<(usize, usize, i128)>| Matrix::new(MatrixData::COO(BigVec::from_vec(e)), w, h, None, "t".into());
        let m = mk(entries.clone());
        let (a, b) = (mat_vec(&m, &z).unwrap(), mat_vec_serial(&m, &z).unwrap());
        assert!(a == b);
        // Unsorted rows take the serial path and agree too.
        let mut e2 = entries.clone();
        e2.reverse();
        assert!(mat_vec(&mk(e2), &z).unwrap() == b);
        // Overflow is reported by both.
        let mut e3 = entries.clone();
        e3.push((h - 1, 0, i128::MAX));
        e3.push((h - 1, 1, i128::MAX));
        e3.push((h - 1, 2, i128::MAX)); // 3·(2^127 − 1)² > 2^255: the row sum overflows
        let zbig: Vec<i128> = vec![i128::MAX; w];
        assert!(mat_vec_serial(&mk(entries.clone()), &zbig).is_ok());
        assert!(mat_vec(&mk(e3.clone()), &zbig).is_err() && mat_vec_serial(&mk(e3), &zbig).is_err());
        // S from rows, with some rows exactly satisfied.
        let cz: Vec<I256> = (0..h).map(|r| if r % 5 == 0 { I256::from_i128(0) } else { a[(r * 7) % h] }).collect();
        let mut az = a.clone();
        for r in (0..h).step_by(5) {
            az[r] = I256::from_i128(0);
        }
        assert_eq!(s_from_rows(&az, &b, &cz, 75), s_from_rows_serial(&az, &b, &cz, 75));
    }

    #[test]
    fn i256_round_trips_through_rug() {
        for v in [0i128, 1, -1, i128::MAX, i128::MIN + 1, 12345678901234567890123456789] {
            assert_eq!(i256_to_integer(I256::from_i128(v)), Integer::from(v));
        }
        let big = I256::from_i128(i128::MAX).checked_mul(I256::from_i128(-7)).unwrap();
        assert_eq!(i256_to_integer(big), Integer::from(i128::MAX) * -7);
    }
}
