//! Arithmetic modulo an odd modulus below `2^128`: Π_IOR's prime `q ∈ P` and BitZ's `q′ ∈ P′`
//! (docs/PROTOCOL.md §5.3–§5.5). Montgomery form with `R = 2^128`; values are canonical in `[0, q)`
//! at the interface. Kept here, rather than taken from the artifact's `ff`, so that `bitz` has no
//! dependency on the Spain crates.

/// `a·b` as `(hi, lo)`.
pub fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    let (a1, a0) = (a >> 64, a & u64::MAX as u128);
    let (b1, b0) = (b >> 64, b & u64::MAX as u128);
    let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    let mid = (p00 >> 64) + (p01 & u64::MAX as u128) + (p10 & u64::MAX as u128);
    let lo = (p00 & u64::MAX as u128) | (mid << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    (hi, lo)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fq {
    pub q: u128,
    /// `−q^{−1} mod 2^128`.
    qinv_neg: u128,
    /// `R² mod q`.
    r2: u128,
}

impl Fq {
    pub fn new(q: u128) -> Self {
        assert!(q > 2 && q & 1 == 1, "the modulus must be odd and greater than 2");
        // Newton iteration for q^{−1} mod 2^128: each step doubles the correct low bits.
        let mut inv: u128 = q; // correct to 3 bits for odd q
        for _ in 0..7 {
            inv = inv.wrapping_mul(2u128.wrapping_sub(q.wrapping_mul(inv)));
        }
        debug_assert_eq!(q.wrapping_mul(inv), 1);
        let r_mod = (u128::MAX % q + 1) % q; // 2^128 mod q
        let mut fq = Fq { q, qinv_neg: inv.wrapping_neg(), r2: 0 };
        let mut x = r_mod;
        for _ in 0..128 {
            x = fq.add(x, x);
        }
        fq.r2 = x;
        fq
    }

    /// `t·R^{−1} mod q` for `t = hi·2^128 + lo < q·2^128`.
    fn redc(&self, hi: u128, lo: u128) -> u128 {
        let m = lo.wrapping_mul(self.qinv_neg);
        let (mh, ml) = mul_wide(m, self.q);
        let (_, c1) = lo.overflowing_add(ml); // the low half becomes 0
        let (s, c2) = hi.overflowing_add(mh);
        let (s, c3) = s.overflowing_add(c1 as u128);
        if c2 || c3 || s >= self.q { s.wrapping_sub(self.q) } else { s }
    }

    pub fn add(&self, a: u128, b: u128) -> u128 {
        let (s, c) = a.overflowing_add(b);
        if c || s >= self.q { s.wrapping_sub(self.q) } else { s }
    }

    pub fn sub(&self, a: u128, b: u128) -> u128 {
        if a >= b { a - b } else { a.wrapping_sub(b).wrapping_add(self.q) }
    }

    /// Montgomery product.
    pub fn mont_mul(&self, a: u128, b: u128) -> u128 {
        let (hi, lo) = mul_wide(a, b);
        self.redc(hi, lo)
    }

    pub fn to_mont(&self, a: u128) -> u128 {
        self.mont_mul(a % self.q, self.r2)
    }

    pub fn from_mont(&self, a: u128) -> u128 {
        self.redc(0, a)
    }

    /// `a·b mod q` for canonical `a`, `b`.
    pub fn mul(&self, a: u128, b: u128) -> u128 {
        self.from_mont(self.mont_mul(self.to_mont(a), self.to_mont(b)))
    }

    pub fn one_mont(&self) -> u128 {
        self.to_mont(1)
    }

    /// `eq(point, p) mod q` for every `p ∈ [0, 2^n)`, canonical; `point` canonical, little-endian.
    pub fn eq_table(&self, point: &[u128]) -> Vec<u128> {
        let mut t = Vec::with_capacity(1 << point.len());
        t.push(self.one_mont());
        for &x in point {
            let xm = self.to_mont(x);
            let one_x = self.sub(self.one_mont(), xm);
            let len = t.len();
            for j in 0..len {
                let e = t[j];
                t.push(self.mont_mul(e, xm));
                t[j] = self.mont_mul(e, one_x);
            }
        }
        t.into_iter().map(|e| self.from_mont(e)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testrng::Rng;
    use rug::Integer;

    #[test]
    fn montgomery_arithmetic_matches_big_integers() {
        let mut rng = Rng(61);
        // A prime in P, a 100-bit odd modulus, and small ones.
        for q in [(1u128 << 127) + 45, (1u128 << 127) - 1, (1u128 << 100) + 277, 1_000_003, u128::MAX - 158] {
            let f = Fq::new(q);
            for _ in 0..2000 {
                let (a, b) = (rng.k().0 % q, rng.k().0 % q);
                let want = Integer::from(a) * Integer::from(b) % Integer::from(q);
                assert_eq!(Integer::from(f.mul(a, b)), want, "q = {q}");
                assert_eq!(Integer::from(f.add(a, b)), (Integer::from(a) + b) % q);
                assert_eq!(Integer::from(f.sub(a, b)), (Integer::from(a) - b + q) % q);
                assert_eq!(f.from_mont(f.to_mont(a)), a);
            }
            let (hi, lo) = mul_wide(u128::MAX, u128::MAX);
            assert_eq!((Integer::from(hi) << 128) + lo, Integer::from(u128::MAX) * u128::MAX);
        }
    }

    #[test]
    fn eq_table_mod_q_matches_the_definition() {
        let q = (1u128 << 127) + 45;
        let f = Fq::new(q);
        let mut rng = Rng(62);
        let pt: Vec<u128> = (0..5).map(|_| rng.k().0 % q).collect();
        let t = f.eq_table(&pt);
        let mut sum = 0u128;
        for (p, v) in t.iter().enumerate() {
            let mut want = 1u128;
            for (j, x) in pt.iter().enumerate() {
                want = f.mul(want, if (p >> j) & 1 == 1 { *x } else { f.sub(1, *x) });
            }
            assert_eq!(*v, want);
            sum = f.add(sum, *v);
        }
        assert_eq!(sum, 1, "Σ_p eq(x, p) = 1");
    }
}
