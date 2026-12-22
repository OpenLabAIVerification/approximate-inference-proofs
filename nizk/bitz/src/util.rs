//! Small helpers over `K` shared by the sub-protocols: equality tables, multilinear evaluation,
//! folding, and the 128×128 bit transpose of the tensor algebra.
//!
//! Conventions (docs/PROTOCOL.md §0.1, §0.2): indices are little-endian, so variable `j` of an index
//! `p` is bit `j` of `p`; in characteristic 2, `eq(a, b) = Π (1 + a_j + b_j)`.

use std::mem::MaybeUninit;
use std::sync::OnceLock;

use gf128::Gf128 as K;
use gf128::Wide256;
use rayon::prelude::*;

/// `eq(point, p)` for every `p ∈ [0, 2^n)`, `n = point.len()`.
pub fn eq_table(point: &[K]) -> Vec<K> {
    eq_table_scaled(point, K::ONE)
}

/// `scale · eq(point, p)` for every `p ∈ [0, 2^n)`. Each doubling writes `t[j + len] = t[j]·x`
/// and then `t[j] += t[j + len]` (`= t[j]·(1 + x)`): one product per new entry, in place, the new
/// half written in parallel straight into the reserved capacity (no copy; the first touch of the
/// fresh pages is spread over the threads). The values are those of `scale · eq_table(point)`.
pub fn eq_table_scaled(point: &[K], scale: K) -> Vec<K> {
    let mut t = vec_huge::<K>(1 << point.len());
    t.push(scale);
    for &x in point {
        let len = t.len();
        let (lo, hi) = split_spare(&mut t, len);
        if len >= 1 << 14 {
            lo.par_iter_mut().zip(hi.par_iter_mut()).with_min_len(1 << 12).for_each(|(a, b)| {
                let p = *a * x;
                b.write(p);
                *a += p;
            });
        } else {
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                let p = *a * x;
                b.write(p);
                *a += p;
            }
        }
        // SAFETY: the `len` slots after the first `len` elements were all written just above.
        unsafe { t.set_len(2 * len) };
    }
    t
}

/// The initialized elements of `v` and the next `n` slots of its spare capacity.
pub fn split_spare<T>(v: &mut Vec<T>, n: usize) -> (&mut [T], &mut [MaybeUninit<T>]) {
    let len = v.len();
    assert!(v.capacity() - len >= n, "split_spare: capacity");
    let p = v.as_mut_ptr();
    // SAFETY: `[0, len)` is initialized; `[len, len + n)` lies in the allocation (checked) and is
    // disjoint from it; `MaybeUninit<T>` has `T`'s layout.
    unsafe { (std::slice::from_raw_parts_mut(p, len), std::slice::from_raw_parts_mut(p.add(len) as *mut MaybeUninit<T>, n)) }
}

/// Whether [`vec_huge`] asks for 2 MB pages: `BITZ_HUGE=0` turns it off (prover-side setting, for
/// measurements; the proof does not depend on it).
pub fn huge_pages() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BITZ_HUGE").map_or(true, |v| v != "0"))
}

/// `Vec::with_capacity(n)`, with the kernel asked (`madvise(MADV_HUGEPAGE)`) to back the 2 MB-aligned
/// part of it with huge pages before anything touches it. Transparent huge pages are
/// `madvise`-only on some kernels, so without the call every large table is built
/// from 4 KB pages: one page fault per 4 KB on first touch, and TLB misses after.
pub fn vec_huge<T>(n: usize) -> Vec<T> {
    let v = Vec::with_capacity(n);
    advise_huge(v.as_ptr() as usize, n * std::mem::size_of::<T>());
    v
}

#[cfg(target_os = "linux")]
fn advise_huge(addr: usize, len: usize) {
    const HUGE: usize = 2 << 20;
    if len < 2 * HUGE || !huge_pages() {
        return;
    }
    let (start, end) = (addr.next_multiple_of(HUGE), (addr + len) / HUGE * HUGE);
    if end > start {
        unsafe extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14;
        // SAFETY: `[start, end)` lies inside the allocation just made; the call only changes how
        // the kernel backs those pages, not their contents or validity.
        unsafe { madvise(start as *mut std::ffi::c_void, end - start, MADV_HUGEPAGE) };
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_huge(_addr: usize, _len: usize) {}

/// `eq(a, b) = Π_j (1 + a_j + b_j)` for two points of the same length.
pub fn eq_point(a: &[K], b: &[K]) -> K {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(K::ONE, |acc, (x, y)| acc * (K::ONE + *x + *y))
}

/// `eq(point, p)` for one index `p`.
pub fn eq_at(point: &[K], p: u64) -> K {
    point
        .iter()
        .enumerate()
        .fold(K::ONE, |acc, (j, x)| acc * if (p >> j) & 1 == 1 { *x } else { K::ONE + *x })
}

/// Bind the lowest variable of a table at `r`: `t'[m] = t[2m] + r·(t[2m] + t[2m+1])`.
pub fn bind_low(t: &[K], r: K) -> Vec<K> {
    let half = t.len() / 2;
    if half >= 1 << 12 {
        (0..half).into_par_iter().map(|m| t[2 * m] + r * (t[2 * m] + t[2 * m + 1])).collect()
    } else {
        (0..half).map(|m| t[2 * m] + r * (t[2 * m] + t[2 * m + 1])).collect()
    }
}

/// Bind the lowest `r.len()` variables, in order.
pub fn bind_lows(t: &[K], r: &[K]) -> Vec<K> {
    let mut cur = t.to_vec();
    for x in r {
        cur = bind_low(&cur, *x);
    }
    cur
}

/// `t̃(point)`, the multilinear extension at a point with `log t.len()` coordinates.
pub fn mle(t: &[K], point: &[K]) -> K {
    assert_eq!(t.len(), 1 << point.len());
    let v = bind_lows(t, point);
    v[0]
}

/// `Σ a_i·b_i`, accumulated unreduced (`Wide256`) and reduced once.
pub fn dot(a: &[K], b: &[K]) -> K {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(Wide256::ZERO, |w, (x, y)| w.add_mul(*x, *y)).reduce()
}

/// `dot` with every product reduced: the reference for `dot`'s test.
pub fn dot_reduced(a: &[K], b: &[K]) -> K {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(K::ZERO, |acc, (x, y)| acc + *x * *y)
}

/// `Σ_x eq(α, x)·row[x]` for every row of a row-major matrix of width `2^{α.len()}`: `Fold(U, α)`
/// of docs/PROTOCOL.md §0.2, applied to the given rows.
pub fn fold_rows(matrix: &[K], alpha: &[K]) -> Vec<K> {
    let e = eq_table(alpha);
    matrix.par_chunks(e.len()).map(|row| dot(row, &e)).collect()
}

/// The 128×128 bit transpose: `bit_v(out[u]) = bit_u(cols[v])`. Converts the columns of an
/// element of the tensor algebra `K ⊗ K` to its rows and back (docs/PROTOCOL.md §5.8).
pub fn transpose128(cols: &[K]) -> Vec<K> {
    assert_eq!(cols.len(), 128);
    let mut rows = vec![0u128; 128];
    for (v, c) in cols.iter().enumerate() {
        let mut bits = c.0;
        while bits != 0 {
            let u = bits.trailing_zeros() as usize;
            rows[u] |= 1u128 << v;
            bits &= bits - 1;
        }
    }
    rows.into_iter().map(K).collect()
}

/// `Σ_{u : bit u of x is set} table[u]` for a 128-entry table: the `F₂`-masked inner product
/// `Σ_u bit_u(x)·table[u]`.
pub fn masked_sum(x: K, table: &[K]) -> K {
    let mut acc = K::ZERO;
    let mut bits = x.0;
    while bits != 0 {
        acc += table[bits.trailing_zeros() as usize];
        bits &= bits - 1;
    }
    acc
}

/// `masked_sum` for many `x` against one 128-entry table: 16 tables of the 256 subset sums of
/// each byte's 8 entries, so one sum costs 16 lookups.
pub struct MaskedSum {
    t: Vec<[K; 256]>,
}

impl MaskedSum {
    pub fn new(table: &[K]) -> Self {
        assert_eq!(table.len(), 128);
        let t = (0..16)
            .map(|k| {
                let mut s = [K::ZERO; 256];
                for i in 0..8 {
                    let half = 1usize << i;
                    for m in 0..half {
                        s[half + m] = s[m] + table[8 * k + i];
                    }
                }
                s
            })
            .collect();
        MaskedSum { t }
    }

    pub fn at(&self, x: K) -> K {
        let mut acc = K::ZERO;
        for (k, tk) in self.t.iter().enumerate() {
            acc += tk[((x.0 >> (8 * k)) & 0xff) as usize];
        }
        acc
    }
}

/// Bit `p` of a packed bit vector (`g[128j + v]` is bit `v` of word `j`, docs/PROTOCOL.md §5.1.3).
pub fn bit(words: &[K], p: usize) -> bool {
    (words[p >> 7].0 >> (p & 127)) & 1 == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testrng::Rng;

    #[test]
    fn eq_table_matches_the_definition() {
        let mut rng = Rng(11);
        let pt: Vec<K> = (0..6).map(|_| rng.k()).collect();
        let t = eq_table(&pt);
        for p in 0..64u64 {
            assert_eq!(t[p as usize], eq_at(&pt, p));
            let bits: Vec<K> = (0..6).map(|j| K(((p >> j) & 1) as u128)).collect();
            assert_eq!(t[p as usize], eq_point(&pt, &bits));
        }
        assert_eq!(t.iter().fold(K::ZERO, |a, b| a + *b), K::ONE, "Σ_p eq(x, p) = 1");
        let f: Vec<K> = (0..64).map(|_| rng.k()).collect();
        assert_eq!(mle(&f, &pt), dot(&f, &t));
    }

    #[test]
    fn eq_table_scaled_matches_the_two_product_definition() {
        // The simple construction: t[j] ← t[j]·(1+x), t[j+len] ← t[j]·x, then times the scale.
        let mut rng = Rng(15);
        for n in [0usize, 1, 5, 13, 15, 17] {
            let pt: Vec<K> = (0..n).map(|_| rng.k()).collect();
            let s = rng.k();
            let mut want = vec![K::ONE];
            for &x in &pt {
                let hi: Vec<K> = want.iter().map(|e| *e * x).collect();
                want.iter_mut().for_each(|e| *e *= K::ONE + x);
                want.extend(hi);
            }
            let want: Vec<K> = want.into_iter().map(|e| e * s).collect();
            assert_eq!(eq_table_scaled(&pt, s), want, "n = {n}");
            assert_eq!(eq_table_scaled(&pt, K::ONE), eq_table(&pt));
        }
    }

    #[test]
    fn dot_matches_the_sum_of_reduced_products() {
        let mut rng = Rng(14);
        for n in [0usize, 1, 5, 1000, 1 << 14] {
            let a: Vec<K> = (0..n).map(|_| rng.k()).collect();
            let b: Vec<K> = (0..n).map(|_| rng.k()).collect();
            let want = a.iter().zip(&b).fold(K::ZERO, |acc, (x, y)| acc + x.mul_portable(*y));
            assert_eq!(dot(&a, &b), want);
            assert_eq!(dot_reduced(&a, &b), want);
        }
    }

    #[test]
    fn masked_sum_tables_match_the_bitwise_sum() {
        let mut rng = Rng(13);
        let table: Vec<K> = (0..128).map(|_| rng.k()).collect();
        let ms = MaskedSum::new(&table);
        for _ in 0..500 {
            let x = rng.k();
            assert_eq!(ms.at(x), masked_sum(x, &table));
        }
        assert_eq!(ms.at(K::ZERO), K::ZERO);
        assert_eq!(ms.at(K(u128::MAX)), table.iter().fold(K::ZERO, |a, b| a + *b));
    }

    #[test]
    fn transpose_is_an_involution_and_swaps_bits() {
        let mut rng = Rng(12);
        let cols: Vec<K> = (0..128).map(|_| rng.k()).collect();
        let rows = transpose128(&cols);
        for _ in 0..200 {
            let (u, v) = ((rng.u64() % 128) as usize, (rng.u64() % 128) as usize);
            assert_eq!((rows[u].0 >> v) & 1, (cols[v].0 >> u) & 1);
        }
        assert_eq!(transpose128(&rows), cols);
    }
}
