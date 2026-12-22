use super::{FBITS, HighPrecision, ToPrimitiveExt};
use core::fmt;
use i256::{I256, I512};
use num_traits::{FromPrimitive, ToPrimitive, Zero};
use rug::{Float, Integer};
use std::cmp::{Ordering, PartialEq, PartialOrd};
use std::default::Default;
use std::fmt::{Debug, Display, Formatter};
use std::ops::{Add, Div, Mul, Sub};

#[derive(Debug, Clone)]
pub struct F128(f128);

impl F128 {
    /// The IEEE binary128 bit pattern (bitwise comparisons in tests).
    pub fn to_bits(&self) -> u128 {
        self.0.to_bits()
    }
}

impl Add for F128 {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

impl Sub for F128 {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0)
    }
}

impl Mul for F128 {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self(self.0 * other.0)
    }
}

impl Div for F128 {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        Self(self.0 / other.0)
    }
}

impl Zero for F128 {
    fn zero() -> Self {
        Self(0_f128)
    }

    fn is_zero(&self) -> bool {
        self.0 == 0_f128
    }
}

impl FromPrimitive for F128 {
    fn from_i64(n: i64) -> Option<Self> {
        Some(F128(n as f128))
    }

    fn from_i128(n: i128) -> Option<Self> {
        Some(F128(n as f128))
    }

    fn from_u64(n: u64) -> Option<Self> {
        Some(F128(n as f128))
    }

    fn from_f64(n: f64) -> Option<Self> {
        Some(F128(n as f128))
    }

    fn from_f32(n: f32) -> Option<Self> {
        Some(F128(n as f128))
    }
}

impl ToPrimitive for F128 {
    fn to_i64(&self) -> Option<i64> {
        Some(self.0 as i64)
    }

    fn to_i128(&self) -> Option<i128> {
        Some(self.0 as i128)
    }

    fn to_u64(&self) -> Option<u64> {
        Some(self.0 as u64)
    }

    fn to_f32(&self) -> Option<f32> {
        Some(self.0 as f32)
    }

    fn to_f64(&self) -> Option<f64> {
        Some(self.0 as f64)
    }
}

impl PartialEq for F128 {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl PartialOrd for F128 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.0.partial_cmp(&other.0)
    }
}

impl Default for F128 {
    fn default() -> Self {
        Self::from_f64(0_f64).unwrap()
    }
}

impl Display for F128 {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0 as f64)
    }
}

impl ToPrimitiveExt for F128 {
    fn to_i256(&self) -> I256 {
        I256::from_str_radix(self.to_rug_integer().to_string_radix(10).as_str(), 10).unwrap()
    }

    fn to_i512(&self) -> I512 {
        I512::from_str_radix(self.to_rug_integer().to_string_radix(10).as_str(), 10).unwrap()
    }

    fn to_rug_integer(&self) -> Integer {
        self.to_rug_float().to_integer().unwrap()
    }

    fn to_rug_float(&self) -> Float {
        // use f128::f128;
        Float::with_val(FBITS, self.0 as i128)
    }
}

/// `x` rounded to the nearest integer, ties to even, in binary128 (exact: one IEEE rounding).
pub fn f128_round_half_even(x: f128) -> f128 {
    let two112: f128 = 5192296858534827628530496329220096.0; // 2^112
    if !(x.abs() < two112) {
        return x; // already an integer (or not finite)
    }
    let r = if x >= 0.0 { (x + two112) - two112 } else { (x - two112) + two112 };
    if r == 0.0 { 0.0 } else { r }
}

impl HighPrecision for F128 {
    fn sqrt(&self) -> Self {
        F128(self.0.sqrt())
    }

    fn is_nan(&self) -> bool {
        self.0.is_nan()
    }

    fn powf(&self, x: f64) -> Self {
        F128(self.0.powf(x as f128))
    }

    fn max(&self, other: &Self) -> Self {
        F128(f128::max(self.0, other.0))
    }

    fn recip(&self) -> Self {
        F128(f128::recip(self.0))
    }

    fn round_half_even(&self) -> Self {
        F128(f128_round_half_even(self.0))
    }

    #[inline(always)]
    fn mul_add_acc(acc: Self, a: &Self, b: &Self) -> Self {
        F128(F128::mul_add_acc_fast(acc.0, a.0, b.0))
    }
}

// ---------------------------------------------------------------------------------------------
// Binary128 multiply and add in integer arithmetic for the common case (normal
// operands, normal result), correctly rounded to nearest-even like the native (soft-float) ops;
// everything else (zeros, subnormals, infinities, NaNs, overflow, underflow, exact cancellation)
// goes to the native op. `F128::mul_add_acc` uses them for the witness's matrix products; the
// tests compare them bit for bit with the native ops.

const MANT: u32 = 112;
const EXP_MASK: u128 = 0x7fff;
const FRAC_MASK: u128 = (1u128 << MANT) - 1;

#[inline(always)]
fn split(x: u128) -> (u128, i32, u128) {
    (x >> 127, ((x >> MANT) & EXP_MASK) as i32, x & FRAC_MASK)
}

/// The 256-bit product of two values below 2^113, as (hi, lo).
#[inline(always)]
fn mul_113(a: u128, b: u128) -> (u128, u128) {
    const M: u128 = u64::MAX as u128;
    let (a1, a0) = (a >> 64, a & M);
    let (b1, b0) = (b >> 64, b & M);
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 64) + (p01 & M) + (p10 & M);
    (p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64), (p00 & M) | (mid << 64))
}

/// `a·b` rounded to nearest-even, or `None` when the native op must decide.
#[inline(always)]
pub fn mul_fast(a: f128, b: f128) -> Option<f128> {
    let (sa, ea, fa) = split(a.to_bits());
    let (sb, eb, fb) = split(b.to_bits());
    if ea == 0 || eb == 0 || ea == 0x7fff || eb == 0x7fff {
        return None;
    }
    let (ma, mb) = (fa | (1u128 << MANT), fb | (1u128 << MANT));
    let (hi, lo) = mul_113(ma, mb); // in [2^224, 2^226)
    // Keep 113 bits: shift right by 112 or 113.
    let top = hi >> 97 != 0; // bit 225 set
    let sh = if top { 113 } else { 112 };
    let mut e = ea + eb - 16383 + top as i32;
    // P = hi·2^128 + lo with sh < 128: m = P >> sh (< 2^113), and the remainder is lo mod 2^sh.
    let m = (hi << (128 - sh)) | (lo >> sh);
    let rem = lo & ((1u128 << sh) - 1);
    let half = 1u128 << (sh - 1);
    let mut m = if rem > half || (rem == half && m & 1 == 1) { m + 1 } else { m };
    if m >> 113 != 0 {
        m >>= 1;
        e += 1;
    }
    if e <= 0 || e >= 0x7fff {
        return None;
    }
    Some(f128::from_bits(((sa ^ sb) << 127) | ((e as u128) << MANT) | (m & FRAC_MASK)))
}

/// `x + y` rounded to nearest-even, or `None` when the native op must decide.
#[inline(always)]
pub fn add_fast(x: f128, y: f128) -> Option<f128> {
    const G: u32 = 13; // guard bits; the sticky bit is jammed into the lowest
    let (xb, yb) = (x.to_bits(), y.to_bits());
    let (mut sx, mut ex, mut fx) = split(xb);
    let (mut sy, mut ey, mut fy) = split(yb);
    if ex == 0 || ey == 0 || ex == 0x7fff || ey == 0x7fff {
        return None;
    }
    // |x| ≥ |y| (the magnitudes order as their bit patterns without the sign).
    if (xb & !(1u128 << 127)) < (yb & !(1u128 << 127)) {
        std::mem::swap(&mut sx, &mut sy);
        std::mem::swap(&mut ex, &mut ey);
        std::mem::swap(&mut fx, &mut fy);
    }
    let d = (ex - ey) as u32;
    let mx = (fx | (1u128 << MANT)) << G; // < 2^126
    let my = (fy | (1u128 << MANT)) << G;
    let my = if d == 0 {
        my
    } else if d < 126 {
        (my >> d) | ((my & ((1u128 << d) - 1) != 0) as u128)
    } else {
        1 // all of it below the sticky position
    };
    let mut e = ex;
    let mut s = if sx == sy {
        mx + my // < 2^127
    } else {
        let s = mx - my;
        if s == 0 {
            return None; // exact cancellation: the native op gives the signed zero
        }
        s
    };
    // Normalize to bit 125 (= 112 + G) as the leading one.
    let lead = 127 - s.leading_zeros() as i32; // position of the leading one
    let target = (MANT + G) as i32;
    if lead > target {
        // only by one (a carry)
        let k = (lead - target) as u32;
        s = (s >> k) | ((s & ((1u128 << k) - 1) != 0) as u128);
        e += k as i32;
    } else if lead < target {
        let k = (target - lead) as u32;
        s <<= k;
        e -= k as i32;
    }
    // Round away the G guard bits.
    let m = s >> G;
    let rem = s & ((1u128 << G) - 1);
    let half = 1u128 << (G - 1);
    let mut m = if rem > half || (rem == half && m & 1 == 1) { m + 1 } else { m };
    if m >> 113 != 0 {
        m >>= 1;
        e += 1;
    }
    if e <= 0 || e >= 0x7fff {
        return None;
    }
    Some(f128::from_bits((sx << 127) | ((e as u128) << MANT) | (m & FRAC_MASK)))
}

impl F128 {
    /// `acc + a·b` with the native ops' two roundings, through the integer fast paths.
    #[inline(always)]
    pub fn mul_add_acc_fast(acc: f128, a: f128, b: f128) -> f128 {
        let p = mul_fast(a, b).unwrap_or_else(|| a * b);
        add_fast(acc, p).unwrap_or_else(|| acc + p)
    }
}

#[cfg(test)]
mod b5_tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn u128(&mut self) -> u128 {
            ((self.next() as u128) << 64) | self.next() as u128
        }
        /// A binary128 value: mantissa dense or sparse (few bits, so that products and sums hit
        /// exact ties), exponent in a window around `e0` of width `w`, either sign; sometimes a
        /// special (zero, subnormal, infinity, NaN) or an extreme exponent.
        fn val(&mut self, e0: i32, w: i32) -> f128 {
            let s = (self.next() & 1) as u128;
            let frac = match self.next() % 3 {
                0 => self.u128() & FRAC_MASK,
                _ => {
                    let mut f = 0u128;
                    for _ in 0..(self.next() % 4) {
                        f |= 1u128 << (self.next() % 112);
                    }
                    f
                }
            };
            let e = match self.next() % 64 {
                0 => 0,
                1 => 0x7fff,
                2 => 1 + (self.next() % 3) as i32,
                3 => 0x7ffe - (self.next() % 3) as i32,
                _ => (e0 + (self.next() % (2 * w as u64 + 1)) as i32 - w).clamp(1, 0x7ffe),
            };
            f128::from_bits((s << 127) | ((e as u128) << MANT) | frac)
        }
    }

    fn same(a: f128, b: f128) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    #[test]
    fn fast_mul_and_add_are_the_native_ops_bit_for_bit() {
        let mut r = Rng(0x9e3779b97f4a7c15);
        let (mut nm, mut na, mut fm, mut fa) = (0u64, 0u64, 0u64, 0u64);
        for round in 0..4_000_000u64 {
            // Windows: everyday exponents, wide ones, near underflow, near overflow.
            let (e0, w) = match round % 4 {
                0 => (16383, 8),
                1 => (16383, 130),
                2 => (60, 60),
                _ => (0x7ffe - 60, 60),
            };
            let (a, b) = (r.val(e0, w), r.val(e0, w));
            match mul_fast(a, b) {
                Some(p) => {
                    assert!(same(p, a * b), "mul {:#x} {:#x}", a.to_bits(), b.to_bits());
                    fm += 1;
                }
                None => nm += 1,
            }
            match add_fast(a, b) {
                Some(s) => {
                    assert!(same(s, a + b), "add {:#x} {:#x}", a.to_bits(), b.to_bits());
                    fa += 1;
                }
                None => na += 1,
            }
            // Near-cancellation: b close to −a.
            let c = f128::from_bits((a.to_bits() ^ (1u128 << 127)) ^ (r.next() as u128 & 0xffff));
            if let Some(s) = add_fast(a, c) {
                assert!(same(s, a + c), "cancel {:#x} {:#x}", a.to_bits(), c.to_bits());
            }
        }
        assert!(fm > 1_500_000 && fa > 3_000_000, "fast paths taken: mul {fm}, add {fa}; declined {nm}, {na}");
        // Hand-made ties.
        let one = 1.0f128;
        let ulp = f128::from_bits(((16383u128 - 112) << MANT) as u128);
        let half = ulp / 2.0;
        for (x, y) in [(one, half), (one + ulp, half), (one, -half / 2.0), (one + ulp, -half)] {
            assert!(same(add_fast(x, y).unwrap(), x + y));
        }
        let a = one + f128::from_bits((16383u128 - 56) << MANT);
        let b = one + f128::from_bits((16383u128 - 57) << MANT);
        assert!(same(mul_fast(a, b).unwrap(), a * b));
        assert!(same(mul_fast(a, b + ulp).unwrap(), a * (b + ulp)));
    }

    #[test]
    fn fast_accumulation_matches_the_operators() {
        let mut r = Rng(0x2545f4914f6cdd1d);
        for _ in 0..2000 {
            let (mut acc_fast, mut acc_ref) = (0.0f128, 0.0f128);
            for _ in 0..300 {
                let (a, b) = (r.val(16383, 20), r.val(16383, 20));
                acc_fast = F128::mul_add_acc_fast(acc_fast, a, b);
                acc_ref = acc_ref + a * b;
                assert!(same(acc_fast, acc_ref));
            }
        }
    }
}

#[cfg(test)]
mod x3_round_tests {
    use super::f128_round_half_even as r;

    #[test]
    fn round_half_even_f128() {
        let cases: [(f128, f128); 12] = [
            (0.0, 0.0), (0.4, 0.0), (0.5, 0.0), (0.6, 1.0), (1.5, 2.0), (2.5, 2.0),
            (-0.5, 0.0), (-1.5, -2.0), (-2.5, -2.0), (-2.6, -3.0), (3.0, 3.0), (1e40, 1e40),
        ];
        for (x, want) in cases {
            assert!(r(x) == want, "{:?}", x as f64);
        }
        // A value with bits below 2^-75, scaled by 2^75: rounds to the nearest integer.
        let two75: f128 = 37778931862957161709568.0;
        let e: f128 = 0.75 + 3.0 / two75 / 4.0; // 0.75 + 0.75·2^-75
        assert!(r(e * two75) == 0.75 * two75 + 1.0);
        assert!(r(-0.3) == 0.0 && (r(-0.3)).is_sign_positive());
    }
}
