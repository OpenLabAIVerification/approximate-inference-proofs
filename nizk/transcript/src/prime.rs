//! Deterministic Baillie–PSW primality test on `u128` (docs/PROTOCOL.md §6.3).
//!
//! Trial division by the primes below 1000, then a strong Miller–Rabin test to base 2, then a
//! strong Lucas test with Selfridge's parameters (method A: the first `D` in 5, −7, 9, −11, …
//! with Jacobi symbol `(D/n) = −1`, `P = 1`, `Q = (1 − D)/4`).
//!
//! No counterexample to Baillie–PSW is known, but it is not proved correct for 128-bit inputs.
//! docs/PROTOCOL.md §2.3 and §6.3 state this deviation and how the bound carries it.
//!
//! Arithmetic is Montgomery multiplication modulo an odd `n < 2^128` with `R = 2^128`.

/// `(hi, lo)` of the 256-bit product `a·b`.
#[inline]
pub(crate) fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    const M: u128 = u64::MAX as u128;
    let (a1, a0) = (a >> 64, a & M);
    let (b1, b0) = (b >> 64, b & M);
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    // mid < 3·2^64, so it fits.
    let mid = (p00 >> 64) + (p01 & M) + (p10 & M);
    let lo = (p00 & M) | (mid << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    (hi, lo)
}

/// Montgomery context for an odd modulus `n > 1`. Values live in `[0, n)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mont {
    n: u128,
    ninv: u128, // −n^{−1} mod 2^128
    r2: u128,   // R² mod n
    one: u128,  // R mod n
}

impl Mont {
    pub(crate) fn new(n: u128) -> Self {
        assert!(n > 1 && n & 1 == 1, "Montgomery modulus must be odd and > 1");
        // Newton iteration: correct to 3 bits at start (n·n ≡ 1 mod 8), doubling each step.
        let mut inv = n;
        for _ in 0..7 {
            inv = inv.wrapping_mul(2u128.wrapping_sub(n.wrapping_mul(inv)));
        }
        debug_assert_eq!(n.wrapping_mul(inv), 1);
        let one = n.wrapping_neg() % n; // 2^128 mod n
        let mut r2 = one;
        let mut m = Mont { n, ninv: inv.wrapping_neg(), r2: 0, one };
        for _ in 0..128 {
            r2 = m.add(r2, r2);
        }
        m.r2 = r2;
        m
    }

    #[inline]
    fn redc(&self, hi: u128, lo: u128) -> u128 {
        let m = lo.wrapping_mul(self.ninv);
        let (mh, ml) = mul_wide(m, self.n);
        let (_, c1) = lo.overflowing_add(ml); // the low half sums to 0 mod 2^128
        let (t, c2) = hi.overflowing_add(mh);
        let (t, c3) = t.overflowing_add(c1 as u128);
        // The true value is < 2n, which may exceed 2^128 when n > 2^127.
        if c2 || c3 || t >= self.n { t.wrapping_sub(self.n) } else { t }
    }

    #[inline]
    pub(crate) fn mul(&self, a: u128, b: u128) -> u128 {
        let (h, l) = mul_wide(a, b);
        self.redc(h, l)
    }

    #[inline]
    pub(crate) fn add(&self, a: u128, b: u128) -> u128 {
        let (s, c) = a.overflowing_add(b);
        if c || s >= self.n { s.wrapping_sub(self.n) } else { s }
    }

    #[inline]
    pub(crate) fn sub(&self, a: u128, b: u128) -> u128 {
        if a >= b { a - b } else { a.wrapping_sub(b).wrapping_add(self.n) }
    }

    /// `a/2 mod n`; valid on Montgomery representatives because halving commutes with `·R`.
    #[inline]
    fn half(&self, a: u128) -> u128 {
        if a & 1 == 0 { a >> 1 } else { (a >> 1) + (self.n >> 1) + 1 }
    }

    pub(crate) fn to_mont(&self, a: u128) -> u128 {
        self.mul(a % self.n, self.r2)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn from_mont(&self, a: u128) -> u128 {
        self.redc(0, a)
    }

    fn pow(&self, base: u128, mut e: u128) -> u128 {
        let mut acc = self.one;
        let mut b = base;
        while e > 0 {
            if e & 1 == 1 {
                acc = self.mul(acc, b);
            }
            b = self.mul(b, b);
            e >>= 1;
        }
        acc
    }

    /// Montgomery form of a small signed integer.
    fn small(&self, v: i64) -> u128 {
        let m = self.to_mont(v.unsigned_abs() as u128);
        if v < 0 { self.sub(0, m) } else { m }
    }
}

const SMALL_PRIMES: [u32; 168] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307,
    311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421,
    431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547,
    557, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659,
    661, 673, 677, 683, 691, 701, 709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797,
    809, 811, 821, 823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919, 929,
    937, 941, 947, 953, 967, 971, 977, 983, 991, 997,
];

/// Integer square root (floor), by Newton's method from above.
pub(crate) fn isqrt(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let bits = 128 - n.leading_zeros();
    let mut x: u128 = 1u128 << bits.div_ceil(2); // ≥ √n, and ≤ 2^64
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Jacobi symbol `(a/n)` for odd `n > 0`.
pub(crate) fn jacobi(a: i64, n: u128) -> i32 {
    debug_assert!(n & 1 == 1);
    let mut a: u128 = if a >= 0 {
        (a as u128) % n
    } else {
        let r = (a.unsigned_abs() as u128) % n;
        if r == 0 { 0 } else { n - r }
    };
    let mut n = n;
    let mut t = 1i32;
    while a != 0 {
        while a & 1 == 0 {
            a >>= 1;
            let r = n & 7;
            if r == 3 || r == 5 {
                t = -t;
            }
        }
        std::mem::swap(&mut a, &mut n);
        if a & 3 == 3 && n & 3 == 3 {
            t = -t;
        }
        a %= n;
    }
    if n == 1 { t } else { 0 }
}

/// Strong probable-prime test to base 2. Requires odd `n > 2`.
fn strong_mr_base2(m: &Mont, n: u128) -> bool {
    let nm1 = n - 1;
    let s = nm1.trailing_zeros();
    let d = nm1 >> s;
    let one = m.one;
    let minus_one = m.sub(0, one);
    let mut x = m.pow(m.to_mont(2), d);
    if x == one || x == minus_one {
        return true;
    }
    for _ in 1..s {
        x = m.mul(x, x);
        if x == minus_one {
            return true;
        }
        if x == one {
            return false;
        }
    }
    false
}

/// Strong Lucas probable-prime test with Selfridge's method A. Requires odd `n > 2`, `n` not a
/// perfect square and `n < 2^128 − 1`.
fn strong_lucas_selfridge(m: &Mont, n: u128) -> bool {
    // Choose D.
    let mut d: i64 = 5;
    loop {
        match jacobi(d, n) {
            -1 => break,
            0 => {
                if (d.unsigned_abs() as u128) != n {
                    return false; // gcd(|D|, n) > 1
                }
            }
            _ => {}
        }
        d = if d > 0 { -(d + 2) } else { -(d - 2) };
        assert!(d.unsigned_abs() < 1 << 40, "no Selfridge parameter found; n is a square?");
    }
    let q_small = (1 - d) / 4; // exact: D ≡ 1 (mod 4)
    let dm = m.small(d);
    let qm = m.small(q_small);

    // n + 1 = dd · 2^s with dd odd.
    let np1 = n + 1;
    let s = np1.trailing_zeros();
    let dd = np1 >> s;

    // Binary ladder over the bits of dd, from the top: U_k, V_k, Q^k for P = 1.
    let mut u = m.one; // U_1
    let mut v = m.one; // V_1 = P
    let mut qk = qm; // Q^1
    let top = 127 - dd.leading_zeros();
    for i in (0..top).rev() {
        // Doubling: U_2k = U_k V_k, V_2k = V_k² − 2 Q^k, Q^2k = (Q^k)².
        u = m.mul(u, v);
        v = m.sub(m.mul(v, v), m.add(qk, qk));
        qk = m.mul(qk, qk);
        if (dd >> i) & 1 == 1 {
            // Increment: U_{k+1} = (P U_k + V_k)/2, V_{k+1} = (D U_k + P V_k)/2.
            let u_next = m.half(m.add(u, v));
            let v_next = m.half(m.add(m.mul(dm, u), v));
            u = u_next;
            v = v_next;
            qk = m.mul(qk, qm);
        }
    }
    if u == 0 || v == 0 {
        return true;
    }
    for _ in 1..s {
        v = m.sub(m.mul(v, v), m.add(qk, qk));
        if v == 0 {
            return true;
        }
        qk = m.mul(qk, qk);
    }
    false
}

/// Baillie–PSW: `true` iff `n` is prime, for every `n` where no BPSW pseudoprime exists (none is
/// known). Deterministic.
pub fn is_prime(n: u128) -> bool {
    if n < 2 {
        return false;
    }
    for &p in SMALL_PRIMES.iter() {
        let p = p as u128;
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    if n < 997 * 997 {
        return true;
    }
    // n is odd here, and n ≠ 2^128 − 1 (divisible by 3).
    let m = Mont::new(n);
    if !strong_mr_base2(&m, n) {
        return false;
    }
    let r = isqrt(n);
    if r * r == n {
        return false;
    }
    strong_lucas_selfridge(&m, n)
}
