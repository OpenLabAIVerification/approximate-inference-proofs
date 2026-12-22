//! `K = GF(2^128)` in GHASH form (docs/PROTOCOL.md §0.1): the field `F₂[x]/(x^128 + x^7 + x^2 + x + 1)`.
//!
//! An element is a `u128` whose bit `i` is the coefficient of `x^i`. Addition is XOR.
//! Multiplication is carry-less multiplication followed by reduction. Built with PCLMULQDQ as a
//! static target feature (the default build sets `+pclmulqdq`, `.cargo/config.toml`), it inlines into vector
//! registers (`simd`); otherwise PCLMULQDQ is detected at run time, with a portable fallback. All
//! paths are tested against the portable one. `Wide256` accumulates products unreduced.
//! `ZETA` is the generator `ζ` of `K^×` that the protocol fixes: the smallest `u128 ≥ 2` of order
//! `2^128 − 1`.
//!
//! Must not depend on any `spain` crate.

use std::ops::{Add, AddAssign, Mul, MulAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Gf128(pub u128);

/// The primes dividing `2^128 − 1 = 3·5·17·257·641·65537·274177·6700417·67280421310721`.
pub const ORDER_PRIMES: [u128; 9] = [3, 5, 17, 257, 641, 65537, 274177, 6700417, 67280421310721];

/// `ζ`, the smallest `u128 ≥ 2` with `ζ^((2^128−1)/p) ≠ 1` for every prime `p` above
/// (docs/PROTOCOL.md §0.1). Checked by `tests::zeta_is_the_smallest_generator`.
pub const ZETA: Gf128 = Gf128(2);

impl Gf128 {
    pub const ZERO: Gf128 = Gf128(0);
    pub const ONE: Gf128 = Gf128(1);

    /// With PCLMULQDQ as a static target feature (the default build's `+pclmulqdq`, in
    /// `.cargo/config.toml`), the product inlines and stays in vector registers (`simd::mul`).
    /// Otherwise it goes through `clmul` (run-time detection) and `reduce`.
    #[inline(always)]
    pub fn mul(self, rhs: Gf128) -> Gf128 {
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        {
            Gf128(simd::mul(self.0, rhs.0))
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
        {
            self.mul_generic(rhs)
        }
    }

    /// The product through `clmul` (run-time PCLMULQDQ detection) and the `u128` reduction: the
    /// path of builds without the target feature, kept as a reference for `mul`.
    #[inline]
    pub fn mul_generic(self, rhs: Gf128) -> Gf128 {
        let (hi, lo) = clmul(self.0, rhs.0);
        Gf128(reduce(hi, lo))
    }

    /// The product bit by bit: the portable reference.
    pub fn mul_portable(self, rhs: Gf128) -> Gf128 {
        let (hi, lo) = clmul_portable(self.0, rhs.0);
        Gf128(reduce(hi, lo))
    }

    /// `x·self`: shift left one bit and, if bit 127 fell out, add `x^128 ≡ x^7 + x^2 + x + 1`.
    /// Equals `self * Gf128(2)`.
    #[inline(always)]
    pub fn mul_x(self) -> Gf128 {
        Gf128((self.0 << 1) ^ ((self.0 >> 127) * 0x87))
    }

    #[inline]
    pub fn square(self) -> Gf128 {
        self.mul(self)
    }

    pub fn pow(self, mut e: u128) -> Gf128 {
        let mut acc = Gf128::ONE;
        let mut b = self;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(b);
            }
            b = b.square();
            e >>= 1;
        }
        acc
    }

    /// `a^{2^128 − 2}`; the inverse of 0 is 0.
    pub fn inv(self) -> Gf128 {
        self.pow(u128::MAX - 1)
    }

    pub fn to_le_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    pub fn from_le_bytes(b: [u8; 16]) -> Gf128 {
        Gf128(u128::from_le_bytes(b))
    }
}

impl Add for Gf128 {
    type Output = Gf128;
    /// XOR. In the native build it is a vector XOR, so that a chain of products and sums stays in
    /// vector registers (a `u128` XOR would move each value to general registers and back).
    #[inline(always)]
    fn add(self, rhs: Gf128) -> Gf128 {
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        {
            Gf128(simd::add(self.0, rhs.0))
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
        {
            Gf128(self.0 ^ rhs.0)
        }
    }
}

impl AddAssign for Gf128 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Gf128) {
        *self = *self + rhs;
    }
}

impl Mul for Gf128 {
    type Output = Gf128;
    #[inline(always)]
    fn mul(self, rhs: Gf128) -> Gf128 {
        Gf128::mul(self, rhs)
    }
}

impl MulAssign for Gf128 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Gf128) {
        *self = Gf128::mul(*self, rhs);
    }
}

/// Reduce `hi·x^128 + lo` modulo `x^128 + x^7 + x^2 + x + 1`, using `x^128 ≡ x^7 + x^2 + x + 1`:
/// `hi·(x^7+x^2+x+1)` overflows by at most 7 bits, which are folded back once more.
#[inline]
pub fn reduce(hi: u128, lo: u128) -> u128 {
    let t = hi ^ (hi >> 127) ^ (hi >> 126) ^ (hi >> 121);
    lo ^ t ^ (t << 1) ^ (t << 2) ^ (t << 7)
}

/// Carry-less product of two 128-bit polynomials, as `(hi, lo)`.
#[inline]
pub fn clmul(a: u128, b: u128) -> (u128, u128) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("pclmulqdq") {
            // SAFETY: the CPU supports PCLMULQDQ, checked just above.
            return unsafe { clmul_pclmul(a, b) };
        }
    }
    clmul_portable(a, b)
}

/// Carry-less product, bit by bit: the reference implementation.
pub fn clmul_portable(a: u128, b: u128) -> (u128, u128) {
    let (mut hi, mut lo) = (0u128, 0u128);
    for i in 0..128 {
        if (b >> i) & 1 == 1 {
            lo ^= a << i;
            if i > 0 {
                hi ^= a >> (128 - i);
            }
        }
    }
    (hi, lo)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
unsafe fn clmul_pclmul(a: u128, b: u128) -> (u128, u128) {
    use std::arch::x86_64::*;
    let av = _mm_set_epi64x((a >> 64) as i64, a as i64);
    let bv = _mm_set_epi64x((b >> 64) as i64, b as i64);
    let lo = _mm_clmulepi64_si128(av, bv, 0x00); // a0·b0
    let hi = _mm_clmulepi64_si128(av, bv, 0x11); // a1·b1
    let m1 = _mm_clmulepi64_si128(av, bv, 0x10); // a0·b1
    let m2 = _mm_clmulepi64_si128(av, bv, 0x01); // a1·b0
    let mid = _mm_xor_si128(m1, m2);
    let to_u128 = |v: __m128i| -> u128 {
        let mut out = [0u8; 16];
        // SAFETY: `out` is 16 bytes.
        unsafe { _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, v) };
        u128::from_le_bytes(out)
    };
    let (lo, hi, mid) = (to_u128(lo), to_u128(hi), to_u128(mid));
    (hi ^ (mid >> 64), lo ^ (mid << 64))
}

/// An unreduced sum of products: `Σ a_i·b_i` as a 255-bit polynomial, reduced once by `reduce()`.
/// Use it to accumulate many products (a dot product, a sum-check round) at the cost of the
/// carry-less multiplies alone. `Wide256::ZERO.add_mul(a, b).reduce() == a * b`.
#[derive(Clone, Copy, Debug)]
pub struct Wide256 {
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    w: simd::Acc,
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    w: (u128, u128),
}

impl Wide256 {
    pub const ZERO: Wide256 = Wide256 {
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        w: simd::Acc::ZERO,
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
        w: (0, 0),
    };

    /// `self + a·b`, unreduced.
    #[inline(always)]
    pub fn add_mul(mut self, a: Gf128, b: Gf128) -> Wide256 {
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        {
            self.w.add_mul(a.0, b.0);
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
        {
            let (hi, lo) = clmul(a.0, b.0);
            self.w = (self.w.0 ^ hi, self.w.1 ^ lo);
        }
        self
    }

    /// The sum of two unreduced values.
    #[inline(always)]
    pub fn add(mut self, other: Wide256) -> Wide256 {
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        {
            self.w.add(&other.w);
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
        {
            self.w = (self.w.0 ^ other.w.0, self.w.1 ^ other.w.1);
        }
        self
    }

    /// The element of `K` this sum represents.
    #[inline(always)]
    pub fn reduce(self) -> Gf128 {
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        {
            Gf128(self.w.reduce())
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
        {
            Gf128(reduce(self.w.0, self.w.1))
        }
    }
}

impl Default for Wide256 {
    fn default() -> Self {
        Wide256::ZERO
    }
}

/// Four elements at once, for loops of independent products (GKR's Part B). With AVX-512 and
/// VPCLMULQDQ as static target features (the AVX-512 build of docs/BUILD.md), a `K4` is one
/// 512-bit register and `*` is four reduced products in the instructions of one (`x4`), about 4×
/// the scalar throughput in cache (`bitz-bench`). Otherwise it is four scalars. Lane `i` of
/// `a * b` is `a[i] * b[i]`; `+` is lane-wise XOR. Tested lane by lane against `Gf128::mul`.
#[derive(Clone, Copy, Debug)]
pub struct K4(
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
    std::arch::x86_64::__m512i,
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
    [Gf128; 4],
);

/// `Σ a_i·b_i` over the lanes of many `K4` pairs, unreduced (as [`Wide256`], four lanes wide);
/// `reduce_sum` adds the lanes and reduces once.
#[derive(Clone, Copy, Debug)]
pub struct Wide4(
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
    x4::Acc,
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
    Wide256,
);

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
impl K4 {
    #[inline(always)]
    pub fn load(a: &[Gf128; 4]) -> K4 {
        // SAFETY: 64 readable bytes; AVX-512F is a static target feature (cfg).
        K4(unsafe { std::arch::x86_64::_mm512_loadu_si512(a.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [Gf128; 4] {
        // SAFETY: `__m512i` and `[Gf128; 4]` are both 64 plain bytes, lane `i` at bytes 16i….
        unsafe { std::mem::transmute::<std::arch::x86_64::__m512i, [Gf128; 4]>(self.0) }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
impl K4 {
    #[inline(always)]
    pub fn load(a: &[Gf128; 4]) -> K4 {
        K4(*a)
    }

    #[inline(always)]
    pub fn to_array(self) -> [Gf128; 4] {
        self.0
    }
}

impl Add for K4 {
    type Output = K4;
    #[inline(always)]
    fn add(self, rhs: K4) -> K4 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
        {
            // SAFETY: AVX-512F is a static target feature (cfg).
            K4(unsafe { std::arch::x86_64::_mm512_xor_si512(self.0, rhs.0) })
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
        {
            K4(std::array::from_fn(|i| self.0[i] + rhs.0[i]))
        }
    }
}

impl Mul for K4 {
    type Output = K4;
    #[inline(always)]
    fn mul(self, rhs: K4) -> K4 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
        {
            K4(x4::mul(self.0, rhs.0))
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
        {
            K4(std::array::from_fn(|i| self.0[i] * rhs.0[i]))
        }
    }
}

impl Wide4 {
    pub const ZERO: Wide4 = Wide4(
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
        x4::Acc::ZERO,
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
        Wide256::ZERO,
    );

    /// `self + Σ_lanes a_i·b_i`, unreduced.
    #[inline(always)]
    pub fn add_mul(self, a: K4, b: K4) -> Wide4 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
        {
            let mut w = self.0;
            w.add_mul(a.0, b.0);
            Wide4(w)
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
        {
            Wide4((0..4).fold(self.0, |w, i| w.add_mul(a.0[i], b.0[i])))
        }
    }

    /// The element of `K` the sum (over every lane) represents.
    #[inline(always)]
    pub fn reduce_sum(self) -> Gf128 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
        {
            Gf128(self.0.reduce_sum())
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
        {
            self.0.reduce()
        }
    }
}

/// [`K4`] and [`Wide4`] on 512-bit registers: `simd`'s Karatsuba product and reduction by `0x87`,
/// in each 128-bit lane (`vpclmulqdq` and the byte shifts work lane by lane).
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
mod x4 {
    use std::arch::x86_64::*;

    // SAFETY (every `unsafe` block below): the module is compiled only when AVX-512F/BW and
    // VPCLMULQDQ are static target features, so these intrinsics are valid on every CPU it runs on.

    /// `0x87` in the low quadword of every lane.
    #[inline(always)]
    fn poly() -> __m512i {
        unsafe { _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87) }
    }

    /// `hi·x^128 + lo` modulo the field polynomial, per lane (as `simd::reduce`).
    #[inline(always)]
    fn reduce(hi: __m512i, lo: __m512i) -> __m512i {
        unsafe {
            let p = poly();
            let t = _mm512_clmulepi64_epi128(hi, p, 0x01);
            let lo = _mm512_xor_si512(lo, _mm512_bslli_epi128(t, 8));
            let hi = _mm512_xor_si512(hi, _mm512_bsrli_epi128(t, 8));
            _mm512_xor_si512(lo, _mm512_clmulepi64_epi128(hi, p, 0x00))
        }
    }

    /// Four reduced products, Karatsuba per lane.
    #[inline(always)]
    pub fn mul(a: __m512i, b: __m512i) -> __m512i {
        unsafe {
            let lo = _mm512_clmulepi64_epi128(a, b, 0x00);
            let hi = _mm512_clmulepi64_epi128(a, b, 0x11);
            let a01 = _mm512_xor_si512(a, _mm512_shuffle_epi32(a, 0x4E)); // low quadword: a0 + a1
            let b01 = _mm512_xor_si512(b, _mm512_shuffle_epi32(b, 0x4E));
            let mid = _mm512_ternarylogic_epi64(_mm512_clmulepi64_epi128(a01, b01, 0x00), lo, hi, 0x96);
            reduce(_mm512_xor_si512(hi, _mm512_bsrli_epi128(mid, 8)), _mm512_xor_si512(lo, _mm512_bslli_epi128(mid, 8)))
        }
    }

    /// Low, middle and high partial products, summed separately per lane.
    #[derive(Clone, Copy, Debug)]
    pub struct Acc {
        lo: __m512i,
        mid: __m512i,
        hi: __m512i,
    }

    impl Acc {
        // SAFETY: an all-zero `__m512i` is valid.
        pub const ZERO: Acc = unsafe { std::mem::zeroed() };

        #[inline(always)]
        pub fn add_mul(&mut self, a: __m512i, b: __m512i) {
            unsafe {
                self.lo = _mm512_xor_si512(self.lo, _mm512_clmulepi64_epi128(a, b, 0x00));
                self.hi = _mm512_xor_si512(self.hi, _mm512_clmulepi64_epi128(a, b, 0x11));
                self.mid =
                    _mm512_ternarylogic_epi64(self.mid, _mm512_clmulepi64_epi128(a, b, 0x01), _mm512_clmulepi64_epi128(a, b, 0x10), 0x96);
            }
        }

        /// The four lanes added, combined and reduced.
        #[inline(always)]
        pub fn reduce_sum(&self) -> u128 {
            let lanes = |v: __m512i| -> u128 {
                // SAFETY: `__m512i` is 64 plain bytes, four `u128` lanes.
                let l: [u128; 4] = unsafe { std::mem::transmute(v) };
                l[0] ^ l[1] ^ l[2] ^ l[3]
            };
            let (l, m, h) = (lanes(self.lo), lanes(self.mid), lanes(self.hi));
            crate::reduce(h ^ (m >> 64), l ^ (m << 64))
        }
    }
}

/// The product in `__m128i` registers, compiled only when PCLMULQDQ is a static target feature
/// (so everything inlines). Public so that `bitz-bench` can time both variants.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
pub mod simd {
    use std::arch::x86_64::*;

    #[inline(always)]
    fn load(a: u128) -> __m128i {
        // SAFETY: `u128` and `__m128i` are both 16 plain bytes; bit `i` stays bit `i` (little-endian).
        unsafe { std::mem::transmute::<u128, __m128i>(a) }
    }

    #[inline(always)]
    fn store(v: __m128i) -> u128 {
        // SAFETY: as in `load`.
        unsafe { std::mem::transmute::<__m128i, u128>(v) }
    }

    /// Reduce `hi·x^128 + lo` by two carry-less multiplies with `0x87` (`x^128 ≡ x^7+x^2+x+1`).
    /// With `hi = h1·x^64 + h0`: `h1·x^192 ≡ (h1·0x87)·x^64`, a 71-bit `t` shifted by 64 whose
    /// bits 128…134 land in `h0`; then `h0′·x^128 ≡ h0′·0x87`, at most 71 bits, added to `lo`.
    // SAFETY (every `unsafe` block below): the module is compiled only when `pclmulqdq` is a static
    // target feature, which implies SSE2; the intrinsics are then valid on every CPU it runs on.

    #[inline(always)]
    fn reduce(hi: __m128i, lo: __m128i) -> __m128i {
        unsafe {
            let p = _mm_set_epi64x(0, 0x87);
            let t = _mm_clmulepi64_si128(hi, p, 0x01); // h1·0x87
            let lo = _mm_xor_si128(lo, _mm_slli_si128(t, 8));
            let hi = _mm_xor_si128(hi, _mm_srli_si128(t, 8)); // low lane: h0 + (t >> 64)
            _mm_xor_si128(lo, _mm_clmulepi64_si128(hi, p, 0x00))
        }
    }

    /// Schoolbook: four 64×64 products. Returns `(hi, lo)` of the 255-bit product.
    #[inline(always)]
    fn clmul_school(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
        unsafe {
            let lo = _mm_clmulepi64_si128(a, b, 0x00);
            let hi = _mm_clmulepi64_si128(a, b, 0x11);
            let mid = _mm_xor_si128(_mm_clmulepi64_si128(a, b, 0x10), _mm_clmulepi64_si128(a, b, 0x01));
            (_mm_xor_si128(hi, _mm_srli_si128(mid, 8)), _mm_xor_si128(lo, _mm_slli_si128(mid, 8)))
        }
    }

    /// Karatsuba: three 64×64 products, `mid = (a0+a1)(b0+b1) + lo + hi`.
    #[inline(always)]
    fn clmul_kara(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
        unsafe {
            let lo = _mm_clmulepi64_si128(a, b, 0x00);
            let hi = _mm_clmulepi64_si128(a, b, 0x11);
            let a01 = _mm_xor_si128(a, _mm_shuffle_epi32(a, 0x4E)); // low lane: a0 + a1
            let b01 = _mm_xor_si128(b, _mm_shuffle_epi32(b, 0x4E));
            let mid = _mm_xor_si128(_mm_clmulepi64_si128(a01, b01, 0x00), _mm_xor_si128(lo, hi));
            (_mm_xor_si128(hi, _mm_srli_si128(mid, 8)), _mm_xor_si128(lo, _mm_slli_si128(mid, 8)))
        }
    }

    /// The product `Gf128::mul` uses: the faster variant on `bitz-bench`.
    #[inline(always)]
    pub fn mul(a: u128, b: u128) -> u128 {
        mul_karatsuba(a, b)
    }

    /// `a + b` (XOR) in a vector register.
    #[inline(always)]
    pub fn add(a: u128, b: u128) -> u128 {
        store(unsafe { _mm_xor_si128(load(a), load(b)) })
    }

    #[inline(always)]
    pub fn mul_schoolbook(a: u128, b: u128) -> u128 {
        let (hi, lo) = clmul_school(load(a), load(b));
        store(reduce(hi, lo))
    }

    #[inline(always)]
    pub fn mul_karatsuba(a: u128, b: u128) -> u128 {
        let (hi, lo) = clmul_kara(load(a), load(b));
        store(reduce(hi, lo))
    }

    /// `Wide256`'s accumulator: the low, middle and high 64×64 partial products are summed
    /// separately and combined once, in `reduce`.
    #[derive(Clone, Copy, Debug)]
    pub struct Acc {
        lo: __m128i,
        mid: __m128i,
        hi: __m128i,
    }

    impl Acc {
        // SAFETY: an all-zero `__m128i` is valid.
        pub const ZERO: Acc = unsafe { std::mem::zeroed() };

        #[inline(always)]
        pub fn add_mul(&mut self, a: u128, b: u128) {
            let (a, b) = (load(a), load(b));
            unsafe {
                self.lo = _mm_xor_si128(self.lo, _mm_clmulepi64_si128(a, b, 0x00));
                self.hi = _mm_xor_si128(self.hi, _mm_clmulepi64_si128(a, b, 0x11));
                self.mid = _mm_xor_si128(self.mid, _mm_clmulepi64_si128(a, b, 0x10));
                self.mid = _mm_xor_si128(self.mid, _mm_clmulepi64_si128(a, b, 0x01));
            }
        }

        #[inline(always)]
        pub fn add(&mut self, o: &Acc) {
            unsafe {
                self.lo = _mm_xor_si128(self.lo, o.lo);
                self.mid = _mm_xor_si128(self.mid, o.mid);
                self.hi = _mm_xor_si128(self.hi, o.hi);
            }
        }

        #[inline(always)]
        pub fn reduce(&self) -> u128 {
            let (hi, lo) = unsafe {
                (_mm_xor_si128(self.hi, _mm_srli_si128(self.mid, 8)), _mm_xor_si128(self.lo, _mm_slli_si128(self.mid, 8)))
            };
            store(reduce(hi, lo))
        }
    }
}

/// The search of docs/PROTOCOL.md §0.1, for the test that pins `ZETA`.
pub fn find_generator() -> Gf128 {
    let mut c = 2u128;
    loop {
        let z = Gf128(c);
        if ORDER_PRIMES.iter().all(|p| z.pow(u128::MAX / p) != Gf128::ONE) {
            return z;
        }
        c += 1;
    }
}

#[cfg(test)]
mod tests;
