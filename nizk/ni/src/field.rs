//! `F_q` helpers on top of the artifact's Montgomery field (`ff::FieldMont`, `ff::FieldElem`).
//!
//! Elements travel as their canonical lift in `[0, q)` (docs/PROTOCOL.md §0.3) and are computed on
//! in Montgomery form.

use ff::{FieldElem, FieldMont};
use rug::Integer;

pub fn canon(m: &FieldMont, x: FieldElem) -> u128 {
    m.to_normal(x)
}

/// A received element; rejects non-canonical encodings (`x ≥ q`).
pub fn from_canon(m: &FieldMont, x: u128) -> Result<FieldElem, String> {
    if x >= m.modulus() {
        return Err(format!("non-canonical field element {x} ≥ q"));
    }
    Ok(m.to_mont(x))
}

pub fn small(m: &FieldMont, v: i64) -> FieldElem {
    m.from_i128(v as i128)
}

pub fn from_int(m: &FieldMont, x: &Integer) -> FieldElem {
    m.from_bigint(x.clone())
}

/// `2^e mod q` in Montgomery form.
pub fn pow2(m: &FieldMont, e: u32) -> FieldElem {
    from_int(m, &(Integer::from(1) << e))
}

/// Coefficients, constant term first, of the polynomial of degree `≤ d` that takes the value
/// `evals[i]` at `i`, for `i = 0..=d`.
pub fn interpolate(m: &FieldMont, evals: &[FieldElem]) -> Vec<FieldElem> {
    let d = evals.len() - 1;
    let mut coeffs = vec![m.zero(); d + 1];
    for (i, &yi) in evals.iter().enumerate() {
        let mut num = vec![m.one()]; // Π_{j≠i} (X − j)
        let mut den = m.one(); // Π_{j≠i} (i − j)
        for j in 0..=d {
            if j == i {
                continue;
            }
            let mut next = vec![m.zero(); num.len() + 1];
            for (k, &c) in num.iter().enumerate() {
                next[k + 1] = m.add(next[k + 1], c);
                next[k] = m.sub(next[k], m.mul(c, small(m, j as i64)));
            }
            num = next;
            den = m.mul(den, small(m, i as i64 - j as i64));
        }
        let scale = m.mul(yi, m.inv(den));
        for (c, n) in coeffs.iter_mut().zip(num.iter()) {
            *c = m.add(*c, m.mul(*n, scale));
        }
    }
    coeffs
}

pub fn horner(m: &FieldMont, coeffs: &[FieldElem], r: FieldElem) -> FieldElem {
    let mut acc = m.zero();
    for &c in coeffs.iter().rev() {
        acc = m.add(m.mul(acc, r), c);
    }
    acc
}

/// `(eq(r, x))_{x < 2^{|r|}}`, little-endian: bit `j` of `x` pairs with `r[j]` (docs/PROTOCOL.md §0.2).
pub fn eq_table(m: &FieldMont, r: &[FieldElem]) -> Vec<FieldElem> {
    let mut tbl = Vec::with_capacity(1 << r.len());
    tbl.push(m.one());
    for &rj in r {
        let one_minus = m.sub(m.one(), rj);
        let len = tbl.len();
        tbl.resize(2 * len, m.zero());
        // The two halves in parallel (the same two products per entry).
        use rayon::prelude::*;
        let (lo, hi) = tbl.split_at_mut(len);
        lo.par_iter_mut().zip(hi.par_iter_mut()).with_min_len(1 << 12).for_each(|(a, b)| {
            let t = *a;
            *b = m.mul(t, rj);
            *a = m.mul(t, one_minus);
        });
    }
    tbl
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mont() -> FieldMont {
        FieldMont::new((1u128 << 127) + 45)
    }

    #[test]
    fn interpolation_round_trips() {
        let m = mont();
        for d in 1..=4usize {
            let coeffs: Vec<_> = (0..=d).map(|i| small(&m, 7 * i as i64 - 3)).collect();
            let evals: Vec<_> = (0..=d).map(|x| horner(&m, &coeffs, small(&m, x as i64))).collect();
            assert_eq!(interpolate(&m, &evals), coeffs);
        }
    }

    #[test]
    fn eq_table_is_little_endian_and_sums_to_one() {
        let m = mont();
        let r: Vec<_> = (0..5).map(|i| small(&m, 3 + 2 * i)).collect();
        let t = eq_table(&m, &r);
        let mut sum = m.zero();
        for (x, &v) in t.iter().enumerate() {
            let mut want = m.one();
            for (j, &rj) in r.iter().enumerate() {
                let f = if (x >> j) & 1 == 1 { rj } else { m.sub(m.one(), rj) };
                want = m.mul(want, f);
            }
            assert_eq!(v, want);
            sum = m.add(sum, v);
        }
        assert_eq!(sum, m.one());
    }

    #[test]
    fn eq_table_matches_artifact_mle_evaluation() {
        // ff::poly::mont::MLE binds its lowest variable first; evaluating it must agree with
        // the eq table, which is the convention y and z̃(β) use.
        use stream::bigvec::BigVec;
        let m = mont();
        let n = 6;
        let vals: Vec<_> = (0..1 << n).map(|i| small(&m, (i * i + 1) as i64)).collect();
        let r: Vec<_> = (0..n).map(|i| small(&m, 11 + 5 * i as i64)).collect();
        let t = eq_table(&m, &r);
        let want = vals.iter().zip(&t).fold(m.zero(), |a, (v, e)| m.add(a, m.mul(*v, *e)));
        let mut mle = ff::poly::mont::MLE::from_buffer(BigVec::from_vec(vals), n);
        assert_eq!(mle.eval(&r, &m), want);
    }
}
