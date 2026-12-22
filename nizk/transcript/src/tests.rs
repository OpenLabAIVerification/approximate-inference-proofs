use super::encode::{Reader, int_bytes};
use super::prime::{Mont, is_prime, isqrt, jacobi, mul_wide};
use super::*;
use rug::Integer;
use rug::integer::IsPrime;

/// splitmix64, so the tests need no RNG crate and are reproducible.
struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn u128(&mut self) -> u128 {
        ((self.u64() as u128) << 64) | self.u64() as u128
    }
}

fn gmp_prime(n: u128) -> bool {
    Integer::from(n).is_probably_prime(40) != IsPrime::No
}

#[test]
fn mul_wide_matches_gmp() {
    let mut r = Rng(1);
    for _ in 0..10_000 {
        let (a, b) = (r.u128(), r.u128());
        let (hi, lo) = mul_wide(a, b);
        let got = (Integer::from(hi) << 128) + Integer::from(lo);
        assert_eq!(got, Integer::from(a) * Integer::from(b));
    }
    assert_eq!(mul_wide(u128::MAX, u128::MAX), (u128::MAX - 1, 1));
}

#[test]
fn montgomery_matches_gmp() {
    let mut r = Rng(2);
    for i in 0..5_000 {
        // Moduli across the range, including above 2^127 where redc's carry matters.
        let mut n = r.u128() | 1;
        if i % 3 == 0 {
            n |= 1 << 127;
        }
        if n < 3 {
            continue;
        }
        let m = Mont::new(n);
        let (a, b) = (r.u128() % n, r.u128() % n);
        let want = (Integer::from(a) * Integer::from(b)) % Integer::from(n);
        let got = m.from_mont(m.mul(m.to_mont(a), m.to_mont(b)));
        assert_eq!(Integer::from(got), want, "n = {n}");
        let want_add = (Integer::from(a) + Integer::from(b)) % Integer::from(n);
        assert_eq!(Integer::from(m.from_mont(m.add(m.to_mont(a), m.to_mont(b)))), want_add);
        let ni = Integer::from(n);
        let want_sub = ((Integer::from(a) - Integer::from(b)) % &ni + &ni) % &ni;
        assert_eq!(Integer::from(m.from_mont(m.sub(m.to_mont(a), m.to_mont(b)))), want_sub);
    }
}

#[test]
fn isqrt_and_jacobi() {
    let mut r = Rng(3);
    for _ in 0..10_000 {
        let n = r.u128() >> (r.u64() % 120);
        let s = isqrt(n);
        assert!(s * s <= n);
        assert!((s + 1).checked_mul(s + 1).is_none_or(|t| t > n));
    }
    assert_eq!(isqrt(u128::MAX), u64::MAX as u128);
    for _ in 0..5_000 {
        let n = (r.u128() >> 1) | 1;
        let a = (r.u64() >> 20) as i64 * if r.u64() & 1 == 0 { 1 } else { -1 };
        let want = Integer::from(a).jacobi(&Integer::from(n));
        assert_eq!(jacobi(a, n), want, "a = {a}, n = {n}");
    }
}

#[test]
fn bpsw_matches_sieve_below_2_pow_20() {
    let lim = 1usize << 20;
    let mut sieve = vec![true; lim];
    sieve[0] = false;
    sieve[1] = false;
    let mut i = 2;
    while i * i < lim {
        if sieve[i] {
            let mut j = i * i;
            while j < lim {
                sieve[j] = false;
                j += i;
            }
        }
        i += 1;
    }
    for (n, &p) in sieve.iter().enumerate() {
        assert_eq!(is_prime(n as u128), p, "n = {n}");
    }
}

#[test]
fn bpsw_rejects_known_pseudoprimes() {
    // Strong pseudoprimes to base 2 (the Lucas half must catch them).
    let spsp2: [u128; 18] = [
        2047, 3277, 4033, 4681, 8321, 15841, 29341, 42799, 49141, 52633, 65281, 74665, 80581,
        85489, 88357, 90751, 3_215_031_751, 3_825_123_056_546_413_051,
    ];
    // Strong Lucas pseudoprimes with Selfridge parameters (the base-2 half must catch them).
    let slpsp: [u128; 12] =
        [5459, 5777, 10877, 16109, 18971, 22499, 24569, 25199, 40309, 58519, 75077, 97439];
    // Carmichael numbers.
    let carmichael: [u128; 8] =
        [561, 41041, 825265, 321_197_185, 5_394_826_801, 232_250_619_601, 9_746_347_772_161, 1_436_697_831_295_441];
    for n in spsp2.iter().chain(&slpsp).chain(&carmichael) {
        assert!(!gmp_prime(*n), "{n} is composite");
        assert!(!is_prime(*n), "BPSW accepted the pseudoprime {n}");
    }
}

#[test]
fn bpsw_matches_gmp_on_random_128_bit() {
    let mut r = Rng(4);
    let (mut primes, mut total) = (0, 0);
    for _ in 0..200_000 {
        let n = r.u128() | 1;
        let p = is_prime(n);
        assert_eq!(p, gmp_prime(n), "n = {n}");
        primes += p as u32;
        total += 1;
    }
    // About 2/ln(2^128) ≈ 2.25% of odd 128-bit numbers are prime.
    assert!(primes > total / 60 && primes < total / 30, "{primes} primes in {total}");
}

#[test]
fn bpsw_on_structured_inputs() {
    let mut r = Rng(5);
    // Products of two 64-bit primes: never prime.
    for _ in 0..2_000 {
        let p = Integer::from(r.u64()).next_prime();
        let q = Integer::from(r.u64()).next_prime();
        let n = Integer::from(&p * &q);
        if n.significant_bits() <= 128 {
            assert!(!is_prime(n.to_u128().unwrap()));
        }
    }
    // Primes around the ends of P and near powers of two.
    for &n in &[(1u128 << 127) - 1, (1u128 << 89) - 1, (1u128 << 61) - 1, u128::MAX - 158] {
        assert_eq!(is_prime(n), gmp_prime(n), "n = {n}");
        assert!(is_prime(n), "{n} is prime");
    }
    let mut x: Integer = Integer::from(1) << 127u32;
    for _ in 0..200 {
        x = x.next_prime();
        let v = x.to_u128().unwrap();
        assert!(is_prime(v));
        assert!(!is_prime(v + 2) || gmp_prime(v + 2));
    }
    assert!(!is_prime(u128::MAX));
    // Squares of primes (the perfect-square guard).
    for p in [1_000_003u128, 4_294_967_311, 18_446_744_073_709_551_557] {
        assert!(!is_prime(p * p));
    }
}

#[test]
fn transcript_is_deterministic_and_order_sensitive() {
    let d = [7u8; 32];
    let mut a = Transcript::new(b"params", &d);
    let mut b = Transcript::new(b"params", &d);
    a.absorb("m1", b"hello");
    b.absorb("m1", b"hello");
    assert_eq!(a.challenge_k("c"), b.challenge_k("c"));
    let mut c = Transcript::new(b"params", &d);
    c.absorb("m1", b"hellp");
    assert_ne!(a.state(), c.state());
    // Framing: moving bytes between label and message changes the state.
    let mut e = Transcript::new(b"params", &d);
    let mut f = Transcript::new(b"params", &d);
    e.absorb("ab", b"c");
    f.absorb("a", b"bc");
    assert_ne!(e.state(), f.state());
    // A challenge changes the state ("after").
    let s0 = a.state();
    a.challenge_k("x");
    assert_ne!(a.state(), s0);
}

#[test]
fn prime_samplers_land_in_their_sets() {
    let d = [1u8; 32];
    let mut t = Transcript::new(b"p", &d);
    for i in 0..300 {
        t.absorb("i", &(i as u64).to_le_bytes());
        let q = t.challenge_prime_p("q");
        assert!(q >> 127 == 1 && gmp_prime(q));
        for a in [6u32, 40, 109, 112, 127, 128] {
            let qp = t.challenge_prime_bits("qp", a);
            assert!(gmp_prime(qp));
            assert!(qp >> (a - 1) == 1);
            assert!(a == 128 || qp >> a == 0);
        }
    }
}

#[test]
fn fq_sampler_is_in_range_and_unbiased() {
    let d = [2u8; 32];
    let mut t = Transcript::new(b"p", &d);
    // q just above 2^127, so about half the 16-byte candidates are rejected.
    let q = (1u128 << 127) + 45;
    let buckets = 16u128;
    let mut counts = [0u64; 16];
    let n = 64_000;
    for i in 0..n {
        t.absorb("i", &(i as u64).to_le_bytes());
        let c = t.challenge_fq("x", q);
        assert!(c < q);
        counts[(c / (q / buckets + 1)) as usize] += 1;
    }
    let e = n as f64 / buckets as f64;
    let chi2: f64 = counts.iter().map(|&c| (c as f64 - e).powi(2) / e).sum();
    // 15 degrees of freedom: P(χ² > 44.3) ≈ 1e-4.
    assert!(chi2 < 44.3, "chi2 = {chi2}, counts = {counts:?}");
}

#[test]
fn integer_encoding_is_canonical() {
    assert_eq!(int_bytes(false, &[]), vec![0, 0, 0, 0, 0]);
    assert_eq!(int_bytes(true, &[0, 0]), vec![0, 0, 0, 0, 0]); // −0 is 0
    assert_eq!(int_bytes(true, &[5, 0]), vec![1, 0, 0, 0, 1, 5]);
    let mut r = Reader::new(&[1, 0, 0, 0, 0, 0]);
    assert!(r.int().is_err()); // leading zero
    let mut r = Reader::new(&[0, 0, 0, 0, 1]);
    assert!(r.int().is_err()); // negative zero
    let mut r = Reader::new(&[1, 0, 0, 0, 2, 5]);
    assert!(r.int().is_err()); // bad sign
    let enc = int_bytes(true, &[1, 2, 3]);
    let mut r = Reader::new(&enc);
    assert_eq!(r.int().unwrap(), (true, &[1u8, 2, 3][..]));
    r.finished().unwrap();
}

/// Known-answer test: the values below were computed independently in Python (`hashlib`) from the
/// text of docs/PROTOCOL.md §6.1, §6.2 ("Encoding of hash inputs"): every field length-prefixed as `u64`
/// little-endian, tags `init`, `absorb`, `chal`, `after`, `ctr` as `u64` little-endian.
#[test]
fn transcript_matches_spec_encoding() {
    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }
    let mut t = Transcript::new(b"params", &[7u8; 32]);
    assert_eq!(hex(&t.state()), "caba779bdc15d765404146b73b541da0f191f5cd375d856157be280231a87d34");
    t.absorb("m1", b"hello");
    assert_eq!(hex(&t.state()), "50d8c2e78a7d03303f9ce86a04224ca10853ec75f1857cbb630709d44b1367c4");
    assert_eq!(t.challenge_k("c"), 195371398097143758961766333016866288419);
    assert_eq!(hex(&t.state()), "b4601b43ff205329d71d10f7134bdca16476203dca1c6b325909c4698920cb6b");
}

#[test]
fn positions_are_in_range_uniform_and_absorbed() {
    let d = [3u8; 32];
    let mut t = Transcript::new(b"p", &d);
    let log_n = 4u32;
    let mut counts = [0u64; 16];
    for i in 0..4000 {
        t.absorb("i", &(i as u64).to_le_bytes());
        let s0 = t.state();
        let pos = t.challenge_positions("q", log_n, 16);
        assert_ne!(t.state(), s0, "positions are absorbed");
        for p in pos {
            assert!(p < 16);
            counts[p as usize] += 1;
        }
    }
    let n: u64 = counts.iter().sum();
    let e = n as f64 / 16.0;
    let chi2: f64 = counts.iter().map(|&c| (c as f64 - e).powi(2) / e).sum();
    assert!(chi2 < 44.3, "chi2 = {chi2}"); // 15 degrees of freedom, P ≈ 1e-4
    // Deterministic, and repeats are possible (with replacement).
    let mut a = Transcript::new(b"p", &d);
    let mut b = Transcript::new(b"p", &d);
    assert_eq!(a.challenge_positions("q", 3, 50), b.challenge_positions("q", 3, 50));
    let p = a.challenge_positions("q", 3, 50);
    assert!(p.len() > distinct(&p), "with 50 draws in 8 positions some repeat");
}

fn distinct(v: &[u64]) -> usize {
    let mut w = v.to_vec();
    w.sort_unstable();
    w.dedup();
    w.len()
}

#[test]
fn grinding_is_verified_and_wrong_nonces_are_rejected() {
    let d = [4u8; 32];
    for bits in [1u32, 4, 8, 12] {
        let mut p = Transcript::new(b"p", &d);
        p.absorb("m", b"message");
        let mut v = p.clone();
        let nonce = p.grind("g", bits);
        assert!(v.clone().verify_grind("g", bits, nonce).is_ok());
        // The nonce really meets the bits.
        let h = hash_frames(&[&v.state(), b"pow", b"g", &nonce.to_le_bytes()]);
        assert!(u128::from_le_bytes(h[..16].try_into().unwrap()).trailing_zeros() >= bits);
        // Every smaller nonce fails (the prover takes the smallest), and so do they at the verifier.
        for wrong in 0..nonce {
            assert!(v.clone().verify_grind("g", bits, wrong).is_err());
        }
        // Minimality is the reference prover's choice only (docs/PROTOCOL.md §6.4): the verifier
        // accepts any larger nonce that passes, and the transcript then follows that nonce.
        let larger = (nonce + 1..).find(|n| v.clone().verify_grind("g", bits, *n).is_ok()).unwrap();
        let mut v2 = v.clone();
        v2.verify_grind("g", bits, larger).unwrap();
        let mut p2 = v.clone();
        p2.absorb("g/nonce", &larger.to_le_bytes());
        assert_eq!(p2.challenge_k("c"), v2.challenge_k("c"));
        // A nonce that fails is rejected; after the right one, prover and verifier agree.
        let bad = (nonce + 1..).find(|n| v.clone().verify_grind("g", bits, *n).is_err()).unwrap();
        assert!(v.clone().verify_grind("g", bits, bad).is_err());
        v.verify_grind("g", bits, nonce).unwrap();
        assert_eq!(p.challenge_k("c"), v.challenge_k("c"));
        // The same nonce under a different state is (almost surely) wrong at 12 bits.
        if bits == 12 {
            let mut other = Transcript::new(b"p", &d);
            other.absorb("m", b"messagf");
            assert!(other.verify_grind("g", bits, nonce).is_err());
        }
    }
}

/// Known-answer test for the grinding hash input (§6.4 with the §6.1, §6.2 encoding), computed in
/// Python: H(len‖st, len‖"pow", len‖label, len‖nonce).
#[test]
fn grinding_hash_matches_spec_encoding() {
    let t = Transcript::new(b"params", &[7u8; 32]);
    let h = hash_frames(&[&t.state(), b"pow", b"g", &5u64.to_le_bytes()]);
    let mut manual = Vec::new();
    for f in [&t.state()[..], b"pow", b"g", &5u64.to_le_bytes()] {
        manual.extend_from_slice(&(f.len() as u64).to_le_bytes());
        manual.extend_from_slice(f);
    }
    use sha2::{Digest, Sha256};
    let want: [u8; 32] = Sha256::digest(&manual).into();
    assert_eq!(h, want);
}

/// docs/PROTOCOL.md §6.1: `new` is `new_with_domain(DOMAIN, …)`, and the v2 tag gives another state.
#[test]
fn new_is_the_v1_domain_and_v2_differs() {
    let d = [9u8; 32];
    assert_eq!(Transcript::new(b"p", &d), Transcript::new_with_domain(DOMAIN, b"p", &d));
    assert_eq!(Transcript::new(b"p", &d).label_prefix(), "");
    assert_ne!(Transcript::new(b"p", &d).state(), Transcript::new_with_domain(DOMAIN_V2, b"p", &d).state());
    assert_eq!(DOMAIN_V2, b"spain-bitz-nizk-v2");
}

/// The prefix is the same as writing it into every label by hand: absorb, every challenge function
/// (stream and "after"), and grinding (the "pow" hash and the absorbed nonce label).
#[test]
fn label_prefix_equals_prefixed_labels() {
    let d = [5u8; 32];
    let q = (1u128 << 127) + 45;
    for pre in ["th/", "w/"] {
        let mut a = Transcript::new_with_domain(DOMAIN_V2, b"p", &d);
        let mut b = a.clone();
        a.set_label_prefix(pre);
        a.absorb("bitz/mu_prime", b"m");
        b.absorb(&format!("{pre}bitz/mu_prime"), b"m");
        assert_eq!(a.state(), b.state());
        let (na, nb) = (a.grind("bitz/mu_prime", 6), b.grind(&format!("{pre}bitz/mu_prime"), 6));
        assert_eq!((na, a.state()), (nb, b.state()), "grinding under the prefix");
        let mut v = Transcript::new_with_domain(DOMAIN_V2, b"p", &d);
        v.set_label_prefix(pre);
        v.absorb("bitz/mu_prime", b"m");
        v.verify_grind("bitz/mu_prime", 6, na).unwrap();
        assert_eq!(v.state(), a.state(), "the verifier side of grinding under the prefix");
        assert_eq!(a.challenge_prime_bits("bitz/qprime", 109), b.challenge_prime_bits(&format!("{pre}bitz/qprime"), 109));
        assert_eq!(a.challenge_k("gkr/alpha0/0"), b.challenge_k(&format!("{pre}gkr/alpha0/0")));
        assert_eq!(a.challenge_fq("x", q), b.challenge_fq(&format!("{pre}x"), q));
        assert_eq!(a.challenge_prime_p("q"), b.challenge_prime_p(&format!("{pre}q")));
        assert_eq!(a.challenge_positions("lig/0/queries", 10, 20), b.challenge_positions(&format!("{pre}lig/0/queries"), 10, 20));
        assert_eq!(a.state(), b.state());
        // Back to no prefix.
        a.set_label_prefix("");
        a.absorb("ior/v", b"z");
        b.absorb("ior/v", b"z");
        assert_eq!(a.state(), b.state());
    }
    // The two prefixes give different transcripts.
    let mut x = Transcript::new_with_domain(DOMAIN_V2, b"p", &d);
    let mut y = x.clone();
    x.set_label_prefix("th/");
    y.set_label_prefix("w/");
    x.absorb("bitz/mu_prime", b"m");
    y.absorb("bitz/mu_prime", b"m");
    assert_ne!(x.state(), y.state());
}

/// Known-answer test for v2 (docs/PROTOCOL.md §6.1, §6.2): the values were computed independently in Python
/// (`hashlib`) from docs/PROTOCOL.md §6.1, §6.2, §6.3, §6.4 with the
/// v2 domain tag and the prefix written into each label.
#[test]
fn transcript_v2_matches_spec_encoding() {
    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }
    let mut t = Transcript::new_with_domain(DOMAIN_V2, b"params", &[7u8; 32]);
    assert_eq!(hex(&t.state()), "ac4017cc692b0a7cc7048ed8af291f5186b4ada800fb121c66507eed459038f5");
    t.set_label_prefix("th/");
    t.absorb("bitz/mu_prime", b"hello");
    assert_eq!(hex(&t.state()), "c0f55a9fa6ebb38c42f75bd8b0f29f5e5b1e8d71137acdd406a0b31552b608ea");
    assert_eq!(t.grind("bitz/mu_prime", 8), 1038);
    assert_eq!(hex(&t.state()), "0c65def904ebcd8b47a90700a0d5933b546b8f9b5c8c1f554d9233cc0bc7e52d");
    assert_eq!(t.challenge_fq("x", (1u128 << 127) + 45), 73865279753132050304302647946016987975);
    assert_eq!(t.challenge_k("gkr/alpha0/0"), 109741609498991781688271248409062965541);
    assert_eq!(hex(&t.state()), "773de3f630ebff23baab3d6a17931fc9ba757550dd17054ded25511e15fe9430");
    t.set_label_prefix("");
    t.absorb("m", b"x");
    assert_eq!(hex(&t.state()), "fbec76be578410b0ad889413587e4f8af6b3751df98f115d4c6502ad9618dc7c");
}
