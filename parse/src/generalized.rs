use crate::mat::{Matrix, MatrixData};
use ff::poly::int::MLE;
use ff::{FieldElem, FieldMont, i256_to_mont, int_to_mont};
pub use i256::I256;
use i256::I512;
use model::{HighPrecision, ToPrimitiveExt};
use rayon::prelude::*;
use rug::Integer;
use std::ops::{Add, Div, Mul, Range, Sub};
use stream::bigvec::BigVec;

/// Vector of the location of the BigVec where randomness needs to be injected, as well as the
/// index of the randomness to be injected
pub type InjectionInfo = Vec<(usize, usize)>;

pub trait HighPrecisionInt:
    Sized
    + Copy
    + PartialOrd
    + Ord
    + Eq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Default
    + Send
    + Sync
{
    fn from_hp<T: HighPrecision>(x: T) -> Self;
    fn from_f64(x: f64) -> Self;
    fn from_i128(x: i128) -> Self;
    fn to_rug_int(&self) -> Integer;
    fn is_in_bound<T: HighPrecision>(x: &T) -> bool;
    fn to_field_elem(&self, mont: &FieldMont) -> FieldElem {
        int_to_mont(&self.to_rug_int(), mont)
    }
    /// `v·2^s` rounded to the nearest integer, ties to even, when this type
    /// computes it exactly here and the result is representable; `None` otherwise (the default).
    fn from_f64_pow2_round_even(_v: f64, _s: i32) -> Option<Self> {
        None
    }
}

/// `v·2^s` rounded to the nearest integer, ties to even, if `|result| < 2^127`; `None` for
/// non-finite `v` or a larger result. Exact integer arithmetic on `v`'s bits.
pub fn f64_pow2_round_even_i128(v: f64, s: i32) -> Option<i128> {
    if !v.is_finite() {
        return None;
    }
    if v == 0.0 {
        return Some(0);
    }
    let bits = v.to_bits();
    let neg = bits >> 63 == 1;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    // v = ±m·2^e, m < 2^53
    let (m, e) = if exp == 0 { (frac, -1074) } else { (frac | (1u64 << 52), exp - 1075) };
    let sh = e as i64 + s as i64;
    let mag: u128 = if sh >= 0 {
        let len = 64 - m.leading_zeros() as i64;
        if len + sh > 127 {
            return None;
        }
        (m as u128) << sh
    } else {
        let k = -sh;
        if k >= 54 {
            0 // m·2^{−k} < 2^53·2^{−54} = 1/2
        } else {
            let k = k as u32;
            let q = m >> k;
            let r = m & ((1u64 << k) - 1);
            let half = 1u64 << (k - 1);
            (if r > half || (r == half && q & 1 == 1) { q + 1 } else { q }) as u128
        }
    };
    let x = mag as i128; // mag < 2^127
    Some(if neg { -x } else { x })
}

impl<M: HighPrecisionInt> Matrix<M> {
    pub fn from_hp<T: HighPrecision>(matrix: &Matrix<T>, scale_factor: T) -> Self {
        let data = match &matrix.data() {
            MatrixData::Dense(values) => {
                // Element-wise, so in parallel (the same function per entry).
                let mut scaled_values = BigVec::new(values.len()).unwrap();
                scaled_values
                    .as_mut_slice()
                    .par_iter_mut()
                    .zip(values.as_slice().par_iter())
                    .with_min_len(1 << 12)
                    .for_each(|(o, v)| *o = M::from_hp(v.clone() * scale_factor.clone()));
                MatrixData::Dense(scaled_values)
            }
            _ => {
                panic!("COO not implemented yet");
            }
        };
        Matrix::new(
            data,
            matrix.width(),
            matrix.height(),
            matrix.ranges().cloned(),
            matrix.comment().to_string(),
        )
    }

    pub fn from_f64<T: HighPrecision>(
        matrix: &Matrix<f64>,
        scale_factor: T,
        col_shift: Option<usize>,
    ) -> Self {
        let col_shift = col_shift.unwrap_or(0);
        // When the scale is exactly 2^s and `T` rounds to nearest-even (AFloat),
        // integer arithmetic on the f64 bits gives the same numerator; anything it cannot do
        // exactly goes through `T` as before.
        let pow2 = scale_factor.exact_pow2_round_even();
        fn scale_f64<T: HighPrecision, M: HighPrecisionInt>(v: f64, sf: &T, pow2: Option<i32>) -> M {
            if let Some(x) = pow2.and_then(|s| M::from_f64_pow2_round_even(v, s)) {
                return x;
            }
            M::from_hp(T::from_f64(v).unwrap() * sf.clone())
        }
        let data = match &matrix.data() {
            MatrixData::Dense(values) => {
                if col_shift > 0 {
                    panic!("Column shifts only supported for COO matrices");
                }
                // Element-wise, so in parallel (the same function per entry).
                let mut scaled_values = BigVec::new(values.len()).unwrap();
                scaled_values
                    .as_mut_slice()
                    .par_iter_mut()
                    .zip(values.as_slice().par_iter())
                    .with_min_len(1 << 12)
                    .for_each(|(o, &v)| *o = scale_f64(v, &scale_factor, pow2));
                MatrixData::Dense(scaled_values)
            }
            MatrixData::COO(entries) => {
                let mut scaled_entries = BigVec::new(entries.len()).unwrap();
                scaled_entries
                    .as_mut_slice()
                    .par_iter_mut()
                    .zip(entries.as_slice().par_iter())
                    .with_min_len(1 << 12)
                    .for_each(|(o, &(r, c, v))| {
                        let shifted_c = c
                            .checked_add(col_shift)
                            .expect("Column index overflowing when applying shift");
                        *o = (r, shifted_c, scale_f64(v, &scale_factor, pow2));
                    });
                MatrixData::COO(scaled_entries)
            }
        };
        Matrix::new(
            data,
            matrix.width(),
            matrix.height(),
            matrix.ranges().cloned(),
            matrix.comment().to_string(),
        )
    }

    pub fn from_f64_index(matrix: &Matrix<f64>, table: &[M], shift: usize) -> Self {
        let data = match &matrix.data() {
            MatrixData::COO(entries) => {
                let mut scaled_entries = BigVec::new(entries.len()).unwrap();
                for (i, &(r, c, v)) in entries.iter().enumerate() {
                    let idx = v as usize + shift;
                    if v.fract() != 0.0 {
                        panic!("Value is not an integer: {}", v);
                    }
                    if idx >= table.len() {
                        panic!("Index out of bounds: {}", idx);
                    }
                    scaled_entries[i] = (r, c, table[idx]);
                }
                MatrixData::COO(scaled_entries)
            }
            _ => panic!("Expected COO matrix for from_f64_index"),
        };
        Matrix::new(
            data,
            matrix.width(),
            matrix.height(),
            matrix.ranges().cloned(),
            matrix.comment().to_string(),
        )
    }

    pub fn from_f64_inject(matrix: &Matrix<f64>, shift: usize) -> (Self, InjectionInfo) {
        let mut inject_info: InjectionInfo = vec![];
        let data = match &matrix.data() {
            MatrixData::COO(entries) => {
                let mut scaled_entries = BigVec::new(entries.len()).unwrap();
                for (i, &(r, c, v)) in entries.iter().enumerate() {
                    let idx = v as usize + shift;
                    if v.fract() != 0.0 {
                        panic!("Value is not an integer: {}", v);
                    }
                    scaled_entries[i] = (r, c, M::from_f64(0.));
                    inject_info.push((i, idx));
                }
                MatrixData::COO(scaled_entries)
            }
            _ => panic!("Expected COO matrix for from_f64_inject"),
        };
        (
            Matrix::new(
                data,
                matrix.width(),
                matrix.height(),
                matrix.ranges().cloned(),
                matrix.comment().to_string(),
            ),
            inject_info,
        )
    }

    pub fn to_m64(&self, den: FieldElem, mont: &FieldMont) -> Matrix<FieldElem> {
        let data = match &self.data() {
            MatrixData::Dense(values) => MatrixData::Dense({
                let mut new_values = BigVec::new(values.len()).unwrap();
                for (v, w) in values.iter().zip(new_values.iter_mut()) {
                    *w = mont.mul(v.to_field_elem(mont), den);
                }
                new_values
            }),
            MatrixData::COO(entries) => MatrixData::COO({
                let mut new_entries = BigVec::new(entries.len()).unwrap();
                for ((r1, c1, v1), (r2, c2, v2)) in entries.iter().zip(new_entries.iter_mut()) {
                    *r2 = *r1;
                    *c2 = *c1;
                    *v2 = mont.mul(v1.to_field_elem(mont), den);
                }
                new_entries
            }),
        };
        Matrix::new(
            data,
            self.width(),
            self.height(),
            self.ranges().cloned(),
            self.comment().to_string(),
        )
    }

    pub fn extract_rows_to_mle(&self, rows: Option<&Range<usize>>) -> MLE {
        let tmp = 0..self.height();
        let rows = rows.unwrap_or(&tmp);
        let h = rows.len();
        let w = self.width();
        assert!(h > 0 && w > 0, "MLE cannot be empty");
        let num_row_vars = h.next_power_of_two().trailing_zeros() as usize;
        let num_col_vars = w.next_power_of_two().trailing_zeros() as usize;
        let num_vars = num_row_vars + num_col_vars;
        let num_evals = 1 << num_vars;
        let start = rows.start * self.width();
        let mut evals = vec![Integer::from(0); num_evals];

        match &self.data() {
            MatrixData::Dense(values) => {
                for r in 0..h {
                    for c in 0..w {
                        let v = values[start + r * w + c];
                        let idx = (r << num_col_vars) | c;
                        evals[idx] = v.to_rug_int();
                    }
                }
            }
            MatrixData::COO(_) => {
                panic!("Only dense matrix (witness) can be turned into a set of MLE evals")
            }
        }
        MLE::from_buffer(evals, num_vars)
    }
}

impl HighPrecisionInt for I256 {
    fn from_hp<T: HighPrecision>(x: T) -> Self {
        x.to_i256()
    }

    fn from_f64(x: f64) -> Self {
        x.to_i256()
    }

    fn from_i128(x: i128) -> Self {
        Self::from(x)
    }

    fn to_rug_int(&self) -> Integer {
        Integer::from_str_radix(self.to_string().as_str(), 10).unwrap()
    }

    fn is_in_bound<T: HighPrecision>(x: &T) -> bool {
        let x_int = x.to_rug_integer();
        !(x_int <= Self::MIN.to_rug_int() || x_int >= Self::MAX.to_rug_int() || x.is_nan())
    }

    fn to_field_elem(&self, mont: &FieldMont) -> FieldElem {
        i256_to_mont(self, mont)
    }
}

impl HighPrecisionInt for I512 {
    fn from_hp<T: HighPrecision>(x: T) -> Self {
        x.to_i512()
    }

    fn from_f64(x: f64) -> Self {
        x.to_i512()
    }

    fn from_i128(x: i128) -> Self {
        Self::from(x)
    }

    fn to_rug_int(&self) -> Integer {
        Integer::from_str_radix(self.to_string().as_str(), 10).unwrap()
    }

    fn is_in_bound<T: HighPrecision>(x: &T) -> bool {
        let x_int = x.to_rug_integer();
        !(x_int <= Self::MIN.to_rug_int() || x_int >= Self::MAX.to_rug_int() || x.is_nan())
    }
}

impl HighPrecisionInt for i128 {
    fn from_hp<T: HighPrecision>(x: T) -> Self {
        x.to_i128().unwrap()
    }

    fn from_f64_pow2_round_even(v: f64, s: i32) -> Option<Self> {
        f64_pow2_round_even_i128(v, s)
    }

    fn from_f64(x: f64) -> Self {
        x as i128
    }

    fn from_i128(x: i128) -> Self {
        x
    }

    fn to_rug_int(&self) -> Integer {
        Integer::from_str_radix(self.to_string().as_str(), 10).unwrap()
    }

    fn is_in_bound<T: HighPrecision>(x: &T) -> bool {
        let x_int = x.to_rug_integer();
        !(x_int <= Self::MIN.to_rug_int() || x_int >= Self::MAX.to_rug_int() || x.is_nan())
    }

    fn to_field_elem(&self, mont: &FieldMont) -> FieldElem {
        mont.from_i128(*self)
    }
}

impl HighPrecisionInt for i64 {
    fn from_hp<T: HighPrecision>(x: T) -> Self {
        x.to_i64().unwrap()
    }

    fn from_f64(x: f64) -> Self {
        x as i64
    }

    fn from_i128(x: i128) -> Self {
        Self::try_from(x).unwrap()
    }

    fn to_rug_int(&self) -> Integer {
        Integer::from(*self)
    }

    fn is_in_bound<T: HighPrecision>(x: &T) -> bool {
        let x_int = x.to_rug_integer();
        !(x_int <= Self::MIN.to_rug_int() || x_int >= Self::MAX.to_rug_int() || x.is_nan())
    }

    fn to_field_elem(&self, mont: &FieldMont) -> FieldElem {
        mont.from_i128(*self as i128)
    }
}

#[cfg(test)]
mod b5_tests {
    //! The integer fast path of `from_f64` against the artifact's AFloat route.
    use super::*;
    use model::AFloat;
    use model::FromPrimitive;

    fn slow(v: f64, sf: &AFloat) -> Option<i128> {
        let x = AFloat::from_f64(v).unwrap() * sf.clone();
        x.0.to_integer().and_then(|i| i.to_i128())
    }

    #[test]
    fn pow2_fast_path_matches_rug() {
        let mut st = 0x853c49e6748fea9bu64;
        let mut rnd = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let mut checked = 0usize;
        for s in [75, 0, 1, 30, 52, 53, 54, 100, 126, -1, -5, -60] {
            let sf = AFloat(rug::Float::with_val(model::FBITS, 1) << s);
            assert_eq!(sf.exact_pow2_round_even(), Some(s));
            let mut vals: Vec<f64> = vec![0.0, -0.0, 0.5, -0.5, 1.5, 2.5, -2.5, 3.5, f64::MIN_POSITIVE, f64::from_bits(1), -f64::from_bits(1)];
            for _ in 0..20000 {
                let b = rnd();
                vals.push(f64::from_bits(b));
                // Exponents near the interesting window: |v·2^s| around 2^-60 … 2^130.
                let e = (rnd() % 190) as i32 - 60 - s;
                let m = (rnd() >> 11) as f64; // < 2^53, exact
                vals.push(m * 2f64.powi(e - 52));
                // Exact ties: (q + 1/2)·2^{−s}.
                let q = (rnd() >> 13) as f64;
                let t = (q + 0.5) * 2f64.powi(-s);
                vals.push(t);
                vals.push(-t);
            }
            for v in vals {
                if !v.is_finite() {
                    assert_eq!(f64_pow2_round_even_i128(v, s), None);
                    continue;
                }
                match f64_pow2_round_even_i128(v, s) {
                    Some(x) => {
                        assert_eq!(Some(x), slow(v, &sf), "v = {v:e} ({:#x}), s = {s}", v.to_bits());
                        checked += 1;
                    }
                    // The fast path declines only results of 2^127 or more in magnitude.
                    None => assert!(v.abs() * 2f64.powi(s) >= 2f64.powi(126), "declined v = {v:e}, s = {s}"),
                }
            }
        }
        assert!(checked > 500_000, "{checked}");
        // Scales that are not powers of two (or not AFloat's rounding) take the slow path.
        assert_eq!(AFloat(rug::Float::with_val(model::FBITS, 3)).exact_pow2_round_even(), None);
        assert_eq!(AFloat(rug::Float::with_val(model::FBITS, -4)).exact_pow2_round_even(), None);
        assert_eq!(model::F128::from_f64(4.0).unwrap().exact_pow2_round_even(), None);
    }

    #[test]
    fn from_f64_is_the_same_with_and_without_the_fast_path() {
        // The whole conversion, through the public entry point, against the per-entry slow route.
        let vals: Vec<f64> = (0..5000).map(|i| ((i as f64) - 2500.5) * 1.37e-13 * (i % 7) as f64).collect();
        let sf = AFloat(rug::Float::with_val(model::FBITS, 1) << 75);
        let m = Matrix::new(MatrixData::Dense(BigVec::from_vec(vals.clone())), 50, 100, None, "t".into());
        let got = Matrix::<i128>::from_f64(&m, sf.clone(), None);
        let MatrixData::Dense(g) = got.data() else { panic!() };
        for (v, x) in vals.iter().zip(g.iter()) {
            assert_eq!(Some(*x), slow(*v, &sf));
        }
    }
}
