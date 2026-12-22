//! The parallel sum-check pieces against the artifact's serial ones.

use crate::inner2::InnerPoly;
use crate::outer::OuterPoly;
use crate::poly::cmont::MLE;
use crate::poly::mont::MLE as DenseMLE;
use crate::prime_128::{rand_elem, rand_prime};
use crate::{FieldElem, FieldMont};
use rand::{Rng, SeedableRng};
use std::ops::Range;
use stream::bigvec::BigVec;

fn vals(mont: &FieldMont, n: usize, rng: &mut rand::rngs::StdRng) -> Vec<FieldElem> {
    (0..n)
        .map(|_| if rng.random::<u8>() < 60 { mont.zero() } else { mont.to_mont(rand_elem(mont.modulus(), rng)) })
        .collect()
}

fn mle(mont: &FieldMont, ranges: &[Range<usize>], rng: &mut rand::rngs::StdRng) -> MLE {
    let n = ranges.iter().map(|r| r.len()).sum();
    MLE::from_buffer(BigVec::from_vec(vals(mont, n, rng)), ranges.to_vec())
}

fn layouts() -> Vec<Vec<Range<usize>>> {
    vec![
        vec![0..1 << 17],
        vec![0..50_000, 65_536..65_536 + 40_002, 131_072..131_072 + 6],
        vec![2..10, 12..70_000, 100_000..131_070],
    ]
}

#[test]
fn ranged_bind_matches_the_serial_one() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(5);
    let mont = FieldMont::new(rand_prime(&mut rng));
    for ranges in layouts() {
        let mut a = mle(&mont, &ranges, &mut rng);
        let mut b = a.clone();
        while a.num_vars() > 0 {
            let x = mont.to_mont(rand_elem(mont.modulus(), &mut rng));
            a.bind(x, &mont);
            b.bind_serial(x, &mont);
            assert_eq!(a.ranges, b.ranges);
            assert!(a.evals.iter().eq(b.evals.iter()));
        }
    }
}

#[test]
fn outer_and_inner_rounds_match_the_serial_ones() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(6);
    let mont = FieldMont::new(rand_prime(&mut rng));
    for ranges in layouts() {
        let mut outer = OuterPoly::from_buffers(mle(&mont, &ranges, &mut rng), mle(&mont, &ranges, &mut rng), mle(&mont, &ranges, &mut rng));
        let (a, b, c, z) = (mle(&mont, &ranges, &mut rng), mle(&mont, &ranges, &mut rng), mle(&mont, &ranges, &mut rng), mle(&mont, &ranges, &mut rng));
        let (r1, r2) = (mont.to_mont(rand_elem(mont.modulus(), &mut rng)), mont.to_mont(rand_elem(mont.modulus(), &mut rng)));
        // from_buffers against its formula, entry by entry.
        let mut inner = InnerPoly::from_buffers(a.clone(), &b, &c, z, r1, r2, &mont);
        let comb: Vec<FieldElem> = (0..a.evals.len())
            .map(|i| mont.add(mont.add(a.evals[i], mont.mul(b.evals[i], r1)), mont.mul(c.evals[i], r2)))
            .collect();
        assert!(inner.combined().evals.iter().eq(comb.iter()));
        while outer.num_vars() > 1 {
            assert_eq!(outer.as_poly(&mont), outer.as_poly_serial(&mont));
            assert_eq!(inner.as_poly(&mont), inner.as_poly_serial(&mont));
            let x = mont.to_mont(rand_elem(mont.modulus(), &mut rng));
            outer.bind(x, &mont);
            inner.bind(x, &mont);
        }
    }
}

#[test]
fn dense_bind_matches_the_serial_one() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let mont = FieldMont::new(rand_prime(&mut rng));
    let mut a = DenseMLE::from_buffer(BigVec::from_vec(vals(&mont, 1 << 17, &mut rng)), 17);
    let mut b = a.clone();
    while a.num_vars() > 0 {
        let x = mont.to_mont(rand_elem(mont.modulus(), &mut rng));
        a.bind(x, &mont);
        b.bind_serial(x, &mont);
        assert!(a.evals.iter().eq(b.evals.iter()));
    }
}
