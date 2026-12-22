//! Field axioms on random elements, PCLMULQDQ against the portable
//! reference, the reduction against a slow polynomial remainder, and the order of `ζ`.

use super::*;

struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn k(&mut self) -> Gf128 {
        Gf128(((self.u64() as u128) << 64) | self.u64() as u128)
    }
}

/// Remainder of a 256-bit polynomial by the modulus, by long division: the reference reduction.
fn slow_reduce(mut hi: u128, mut lo: u128) -> u128 {
    // modulus = x^128 + r, r = x^7 + x^2 + x + 1; clear bits from 255 down to 128.
    let r: u128 = 0b1000_0111;
    for i in (0..128).rev() {
        if (hi >> i) & 1 == 1 {
            // subtract x^i · modulus = x^{128+i} + x^i·r
            hi ^= 1u128 << i;
            let (sh, sl) = if i == 0 { (0, r) } else { (r >> (128 - i), r << i) };
            hi ^= sh;
            lo ^= sl;
        }
    }
    lo
}

#[test]
fn pclmul_matches_portable() {
    let mut rng = Rng(1);
    for _ in 0..20_000 {
        let (a, b) = (rng.k().0, rng.k().0);
        assert_eq!(clmul(a, b), clmul_portable(a, b));
    }
    for (a, b) in [(u128::MAX, u128::MAX), (1 << 127, 1 << 127), (0, u128::MAX)] {
        assert_eq!(clmul(a, b), clmul_portable(a, b));
    }
}

#[test]
fn reduction_matches_long_division() {
    let mut rng = Rng(2);
    for _ in 0..20_000 {
        let (hi, lo) = (rng.k().0, rng.k().0);
        assert_eq!(reduce(hi, lo), slow_reduce(hi, lo));
    }
    assert_eq!(reduce(u128::MAX, u128::MAX), slow_reduce(u128::MAX, u128::MAX));
    // x^127 · x = x^128 = x^7 + x^2 + x + 1.
    assert_eq!(Gf128(1 << 127) * Gf128(2), Gf128(0b1000_0111));
}

#[test]
fn field_axioms_on_random_elements() {
    let mut rng = Rng(3);
    for _ in 0..5_000 {
        let (a, b, c) = (rng.k(), rng.k(), rng.k());
        assert_eq!(a + b, b + a);
        assert_eq!(a * b, b * a);
        assert_eq!((a + b) + c, a + (b + c));
        assert_eq!((a * b) * c, a * (b * c));
        assert_eq!(a * (b + c), a * b + a * c);
        assert_eq!(a + Gf128::ZERO, a);
        assert_eq!(a * Gf128::ONE, a);
        assert_eq!(a + a, Gf128::ZERO);
        assert_eq!(a * Gf128::ZERO, Gf128::ZERO);
        if a != Gf128::ZERO {
            assert_eq!(a * a.inv(), Gf128::ONE);
        }
        // Frobenius is additive in characteristic 2.
        assert_eq!((a + b).square(), a.square() + b.square());
    }
}

#[test]
fn every_element_satisfies_the_group_order() {
    let mut rng = Rng(4);
    for _ in 0..200 {
        let a = rng.k();
        if a != Gf128::ZERO {
            assert_eq!(a.pow(u128::MAX), Gf128::ONE);
        }
    }
}

#[test]
fn zeta_is_the_smallest_generator() {
    // The primes multiply to 2^128 − 1.
    let mut prod: u128 = 1;
    for p in ORDER_PRIMES {
        prod = prod.checked_mul(p).expect("overflow");
    }
    assert_eq!(prod, u128::MAX);
    assert_eq!(find_generator(), ZETA);
    assert_eq!(ZETA.pow(u128::MAX), Gf128::ONE);
    for p in ORDER_PRIMES {
        assert_ne!(ZETA.pow(u128::MAX / p), Gf128::ONE, "ζ^((2^128−1)/{p}) = 1");
    }
}

/// Edge cases for the multiply: zero, one, `x`, the top bit, all ones, single high bits.
fn edge_pairs() -> Vec<(Gf128, Gf128)> {
    let e = [0u128, 1, 2, 0x87, 1 << 63, 1 << 64, 1 << 127, u128::MAX, u128::MAX >> 1, (1 << 127) | 1];
    e.iter().flat_map(|a| e.iter().map(move |b| (Gf128(*a), Gf128(*b)))).collect()
}

#[test]
fn mul_matches_portable_and_generic() {
    let mut rng = Rng(5);
    let pairs: Vec<(Gf128, Gf128)> = (0..50_000).map(|_| (rng.k(), rng.k())).chain(edge_pairs()).collect();
    for (a, b) in pairs {
        let want = a.mul_portable(b);
        assert_eq!(a * b, want, "{a:?} · {b:?}");
        assert_eq!(a.mul_generic(b), want);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
#[test]
fn simd_schoolbook_and_karatsuba_match_portable() {
    let mut rng = Rng(6);
    let pairs: Vec<(Gf128, Gf128)> = (0..50_000).map(|_| (rng.k(), rng.k())).chain(edge_pairs()).collect();
    for (a, b) in pairs {
        let want = a.mul_portable(b).0;
        assert_eq!(simd::mul_schoolbook(a.0, b.0), want);
        assert_eq!(simd::mul_karatsuba(a.0, b.0), want);
    }
}

#[test]
fn mul_x_is_multiplication_by_two() {
    let mut rng = Rng(7);
    for _ in 0..20_000 {
        let a = rng.k();
        assert_eq!(a.mul_x(), a * Gf128(2));
        let top = Gf128(a.0 | 1 << 127);
        assert_eq!(top.mul_x(), top * Gf128(2));
    }
    for (a, _) in edge_pairs() {
        assert_eq!(a.mul_x(), a.mul_portable(Gf128(2)));
    }
}

#[test]
fn four_lane_products_and_sums_match_the_scalar_ones() {
    // K4 lane by lane against Gf128::mul (and so against the portable product), on random and
    // edge pairs; Wide4 against the sum of reduced products.
    let mut rng = Rng(9);
    let mut pairs: Vec<(Gf128, Gf128)> = (0..20_000).map(|_| (rng.k(), rng.k())).collect();
    pairs.extend(edge_pairs());
    while pairs.len() % 4 != 0 {
        pairs.push((rng.k(), rng.k()));
    }
    let mut w = Wide4::ZERO;
    let mut want = Gf128::ZERO;
    for q in pairs.chunks_exact(4) {
        let a: [Gf128; 4] = std::array::from_fn(|i| q[i].0);
        let b: [Gf128; 4] = std::array::from_fn(|i| q[i].1);
        let (ka, kb) = (K4::load(&a), K4::load(&b));
        assert_eq!(ka.to_array(), a);
        let p = (ka * kb).to_array();
        let s = (ka + kb).to_array();
        for i in 0..4 {
            assert_eq!(p[i], a[i].mul_portable(b[i]), "{:x} · {:x}", a[i].0, b[i].0);
            assert_eq!(s[i], Gf128(a[i].0 ^ b[i].0));
            want += a[i] * b[i];
        }
        w = w.add_mul(ka, kb);
    }
    assert_eq!(w.reduce_sum(), want);
    assert_eq!(Wide4::ZERO.reduce_sum(), Gf128::ZERO);
}

#[test]
fn wide_accumulation_matches_reduced_sums() {
    let mut rng = Rng(8);
    for n in [0usize, 1, 2, 3, 17, 1000] {
        let xs: Vec<(Gf128, Gf128)> = (0..n).map(|_| (rng.k(), rng.k())).collect();
        let want = xs.iter().fold(Gf128::ZERO, |acc, (a, b)| acc + a.mul_portable(*b));
        let w = xs.iter().fold(Wide256::ZERO, |w, (a, b)| w.add_mul(*a, *b));
        assert_eq!(w.reduce(), want, "n = {n}");
        // Split into two halves, summed unreduced.
        let (l, r) = xs.split_at(n / 2);
        let wl = l.iter().fold(Wide256::ZERO, |w, (a, b)| w.add_mul(*a, *b));
        let wr = r.iter().fold(Wide256::default(), |w, (a, b)| w.add_mul(*a, *b));
        assert_eq!(wl.add(wr).reduce(), want);
    }
    for (a, b) in edge_pairs() {
        assert_eq!(Wide256::ZERO.add_mul(a, b).reduce(), a.mul_portable(b));
    }
}
