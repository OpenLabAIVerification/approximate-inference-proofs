//! Reed–Solomon codes over F₂-subspaces of `K`: the additive NTT in the Lin–Chung–Han novel
//! polynomial basis (docs/PROTOCOL.md §5.1.4, "Reed–Solomon codes").
//!
//! **Domain.** `L = span(v_0, …, v_{n−1})` with `v_l = x^l`, so the `s`-th domain point `t_s` is the
//! field element whose bits are those of `s` (the spec allows any fixed basis).
//!
//! **Basis.** `W_0(x) = x`, `W_{i+1}(x) = W_i(x)·(W_i(x) + W_i(v_i))` (the subspace polynomial of
//! `span(v_0, …, v_i)`), `Ŵ_i = W_i / W_i(v_i)`, and `X_j = Π_{i ∈ bits(j)} Ŵ_i`, of degree `j`. A
//! message `f ∈ K^{2^k}` is the polynomial `P = Σ_j f_j X_j`, so the code is Reed–Solomon:
//! evaluations of polynomials of degree `< 2^k`.
//!
//! **Encoding.** `Enc(f)[s] = P(t_s)` for `s < 2^{k+r}` (rate `2^{−r}`), coset by coset with the
//! LCH butterfly. Every `Ŵ_i` is F₂-linear, so `Ŵ_i(t_s) = Σ_{l ∈ bits(s)} Ŵ_i(v_l)`.
//!
//! **Generator rows.** `g_s = (1, Ŵ_0(t_s)) ⊗ … ⊗ (1, Ŵ_{k−1}(t_s))`, little-endian, so
//! `g_s[j] = X_j(t_s)` and `Enc(f)[s] = ⟨g_s, f⟩`.
//!
//! Must not depend on any `spain` crate.

use gf128::{Gf128 as K, K4};
use rayon::prelude::*;

/// `Ŵ_i(v_l)` for `i, l < log_n`.
#[derive(Clone, Debug)]
pub struct Twiddles {
    log_n: usize,
    what: Vec<Vec<K>>, // what[i][l] = Ŵ_i(v_l)
}

impl Twiddles {
    pub fn new(log_n: usize) -> Self {
        assert!(log_n <= 64, "domain too large");
        let mut w: Vec<K> = (0..log_n).map(|l| K(1u128 << l)).collect(); // W_0(v_l) = v_l
        let mut what = Vec::with_capacity(log_n);
        for i in 0..log_n {
            let wi_vi = w[i];
            assert!(wi_vi != K::ZERO, "v_i lies in span(v_0..v_{{i-1}})");
            let norm = wi_vi.inv();
            what.push(w.iter().map(|y| *y * norm).collect());
            w = w.iter().map(|y| *y * (*y + wi_vi)).collect();
        }
        Twiddles { log_n, what }
    }

    pub fn log_n(&self) -> usize {
        self.log_n
    }

    /// `Ŵ_i(t_s)`.
    pub fn what_at(&self, i: usize, s: u64) -> K {
        let mut acc = K::ZERO;
        let mut bits = s;
        while bits != 0 {
            let l = bits.trailing_zeros() as usize;
            acc += self.what[i][l];
            bits &= bits - 1;
        }
        acc
    }

    /// `g_s ∈ K^{2^k}` with `g_s[j] = X_j(t_s)`.
    pub fn generator_row(&self, k: usize, s: u64) -> Vec<K> {
        let mut g = Vec::with_capacity(1 << k);
        g.push(K::ONE);
        for i in 0..k {
            let w = self.what_at(i, s);
            let len = g.len();
            for j in 0..len {
                let v = g[j] * w;
                g.push(v);
            }
        }
        g
    }
}

/// Elements of `K` per task of the blocked encoding (256 KB): two tasks per core stay in its L2.
const TASK_ELEMS: usize = 1 << 14;
/// In the passes over high layers, a task gathers pieces of consecutive rows of at least this many
/// elements (1 KB), so that its reads and writes come in runs.
const PIECE_ELEMS: usize = 64;

/// Encode every column of a row-major `2^k × width` message matrix: returns the row-major
/// `2^{k+log_inv_rate} × width` matrix of evaluations, row `s` holding `P_col(t_s)` per column.
///
/// The butterflies of [`encode_rows_reference`], blocked for the cache and in parallel:
/// the `k` layers are cut into a few *passes* of
/// consecutive layers. In a pass over layers `[lo, hi)`, the rows that differ only in bits
/// `lo … hi − 1` form a closed set; a task gathers one such set (with `2^a` neighbouring sets, so
/// that it reads runs of consecutive rows) into a buffer of about [`TASK_ELEMS`] elements, runs the
/// pass's layers there, and writes it back. The first pass reads the message directly. Each output
/// is the same sequence of operations on the same values as in the reference, so the codeword is
/// the same; only the order between independent butterflies changes.
pub fn encode_rows(tw: &Twiddles, msg: &[K], k: usize, width: usize, log_inv_rate: usize) -> Vec<K> {
    encode_rows_blocked(tw, msg, k, width, log_inv_rate, TASK_ELEMS)
}

/// The passes `(lo, hi, a)` of the blocked encoding, in the order they run (highest layers
/// first): layers `hi − 1 … lo`, on tasks of `2^{hi−lo}` pieces of `2^a` consecutive rows.
fn plan(k: usize, width: usize, task_elems: usize) -> Vec<(usize, usize, usize)> {
    let mut passes = Vec::new();
    let mut lo = 0;
    while lo < k {
        let mut a = 0;
        while lo > 0 && a < lo && width << a < PIECE_ELEMS {
            a += 1;
        }
        let g = (task_elems / (width << a)).max(2).ilog2() as usize;
        let hi = (lo + g).min(k);
        passes.push((lo, hi, a));
        lo = hi;
    }
    passes.reverse();
    passes
}

/// The output matrix, shared by the tasks of one pass: each reads and writes only its own rows.
#[derive(Clone, Copy)]
struct OutPtr(*mut K);

// SAFETY: only used for disjoint rows of one live allocation, one pass at a time (see below).
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

/// One coset of [`encode_rows`]: rows `coset·2^k … (coset + 1)·2^k − 1` of its output (the code's
/// domain is `2^{log_inv_rate}` cosets of `span(v_0, …, v_{k−1})`, and each coset's evaluations
/// depend on the message alone). `out` is cleared and refilled, so a caller that encodes the cosets
/// one after the other reuses one buffer of `width·2^k` elements (the
/// witness oracle's level 0 goes to disk coset by coset). The values are those of [`encode_rows`].
pub fn encode_rows_coset_into(tw: &Twiddles, msg: &[K], k: usize, width: usize, log_inv_rate: usize, coset: usize, out: &mut Vec<K>) {
    assert!(coset < 1 << log_inv_rate, "coset out of range");
    encode_cosets_blocked(tw, msg, k, width, log_inv_rate, coset, 1, TASK_ELEMS, out)
}

/// [`encode_rows`] with a given task size (tests use small ones, to get many passes).
fn encode_rows_blocked(tw: &Twiddles, msg: &[K], k: usize, width: usize, log_inv_rate: usize, task_elems: usize) -> Vec<K> {
    let mut out = Vec::new();
    encode_cosets_blocked(tw, msg, k, width, log_inv_rate, 0, 1 << log_inv_rate, task_elems, &mut out);
    out
}

/// The blocked encoding of the `cosets` cosets from `first` on, into `out` (cleared first; its
/// capacity is reused when it suffices). [`encode_rows`] is `first = 0` with every coset.
#[allow(clippy::too_many_arguments)]
fn encode_cosets_blocked(
    tw: &Twiddles,
    msg: &[K],
    k: usize,
    width: usize,
    log_inv_rate: usize,
    first: usize,
    cosets: usize,
    task_elems: usize,
    out: &mut Vec<K>,
) {
    assert_eq!(msg.len(), width << k);
    assert!(k + log_inv_rate <= tw.log_n(), "twiddles too small");
    assert!(first + cosets <= 1 << log_inv_rate, "cosets out of range");
    let coset = width << k;
    let len = coset * cosets;
    out.clear();
    if len == 0 {
        return;
    }
    // Not initialized here: the first pass writes every element (for a struct, `vec![K::ZERO; n]`
    // is a serial fill, 2–3 s of page faults and writes at 4 GiB).
    out.reserve_exact(len);
    let base = OutPtr(out.as_mut_ptr());
    let passes = plan(k, width, task_elems);
    if passes.is_empty() {
        // k = 0: a constant polynomial, the message in every coset.
        (0..cosets).into_par_iter().for_each(|c| {
            let base = base;
            // SAFETY: coset c's `coset` slots lie in the allocation and are written by this task only.
            unsafe { std::ptr::copy_nonoverlapping(msg.as_ptr(), base.0.add(c * coset), coset) };
        });
        // SAFETY: every slot was written just above.
        unsafe { out.set_len(len) };
        return;
    }
    for (pi, &(lo, hi, a)) in passes.iter().enumerate() {
        let (nx, piece) = (1usize << (hi - lo), width << a);
        // Within a coset: `2^{k−hi}` values of the bits above `hi`, times `2^{lo−a}` groups of
        // pieces below `lo`.
        let groups = 1usize << (lo - a);
        let per_coset = (1usize << (k - hi)) * groups;
        (0..cosets * per_coset).into_par_iter().for_each_init(Vec::new, |buf: &mut Vec<K>, task| {
            let base = base;
            let (c, t) = (task / per_coset, task % per_coset);
            let (high, g) = (t / groups, t % groups);
            let row0 = (high << hi) + (g << a);
            // Element offset, within a coset, of piece `x` (rows `row0 + x·2^lo …`, `2^a` of them).
            let off = |x: usize| (row0 + (x << lo)) * width;
            buf.clear();
            for x in 0..nx {
                if pi == 0 {
                    buf.extend_from_slice(&msg[off(x)..off(x) + piece]);
                } else {
                    // SAFETY: in bounds (`off(x) + piece ≤ coset`); the rows of this task's pieces
                    // belong to it alone in this pass, and no other thread writes them meanwhile.
                    buf.extend_from_slice(unsafe { std::slice::from_raw_parts(base.0.add(c * coset + off(x)), piece) });
                }
            }
            // Layer i pairs piece x with x + 2^{i−lo} (rows 2^i apart); its twiddle depends on the
            // row bits above i: the coset, the bits above `hi`, and those of x above i − lo. `c`
            // counts the cosets being encoded, from `first`.
            let srow = ((first + c) << k) | (high << hi);
            for i in (lo..hi).rev() {
                let h = 1usize << (i - lo);
                for xb in (0..nx).step_by(2 * h) {
                    let t = tw.what_at(i, (srow | (xb << lo)) as u64);
                    let (pa, pb) = buf[xb * piece..(xb + 2 * h) * piece].split_at_mut(h * piece);
                    butterflies(pa, pb, t);
                }
            }
            for x in 0..nx {
                // SAFETY: as for the reads above; `buf` holds `nx·piece` elements.
                unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr().add(x * piece), base.0.add(c * coset + off(x)), piece) };
            }
        });
    }
    // SAFETY: the first pass's tasks cover every (coset, row) and wrote each element; later
    // passes read only what it wrote.
    unsafe { out.set_len(len) };
}

/// `a += t·b; b += a`, element by element; four at a time in [`K4`] (one 512-bit register in
/// the AVX-512 build), whose lanes are `Gf128`'s products and sums.
#[inline]
fn butterflies(a: &mut [K], b: &mut [K], t: K) {
    let n4 = a.len() - a.len() % 4;
    let (a4, ar) = a.split_at_mut(n4);
    let (b4, br) = b.split_at_mut(n4);
    let t4 = K4::load(&[t; 4]);
    for (x, y) in a4.chunks_exact_mut(4).zip(b4.chunks_exact_mut(4)) {
        let xv = K4::load((&*x).try_into().unwrap());
        let yv = K4::load((&*y).try_into().unwrap());
        let xn = xv + t4 * yv;
        x.copy_from_slice(&xn.to_array());
        y.copy_from_slice(&(yv + xn).to_array());
    }
    for (x, y) in ar.iter_mut().zip(br.iter_mut()) {
        *x += t * *y;
        *y += *x;
    }
}

/// The serial encoding, layer by layer over the whole matrix: the reference for [`encode_rows`]
/// (the serial code).
pub fn encode_rows_reference(tw: &Twiddles, msg: &[K], k: usize, width: usize, log_inv_rate: usize) -> Vec<K> {
    assert_eq!(msg.len(), width << k);
    assert!(k + log_inv_rate <= tw.log_n(), "twiddles too small");
    let coset = width << k;
    let mut out = vec![K::ZERO; coset << log_inv_rate];
    for c in 0..(1usize << log_inv_rate) {
        let block = &mut out[c * coset..(c + 1) * coset];
        block.copy_from_slice(msg);
        for i in (0..k).rev() {
            let half = 1usize << i;
            for u in 0..(1usize << (k - i - 1)) {
                let base = u << (i + 1);
                let t = tw.what_at(i, ((c << k) | base) as u64);
                for j in 0..half {
                    let (lo, hi) = block.split_at_mut((base + j + half) * width);
                    let ra = &mut lo[(base + j) * width..(base + j + 1) * width];
                    let rb = &mut hi[..width];
                    for (a, b) in ra.iter_mut().zip(rb.iter_mut()) {
                        *a += t * *b;
                        *b += *a;
                    }
                }
            }
        }
    }
    out
}

/// `Enc(f)` for one message vector.
pub fn encode(tw: &Twiddles, f: &[K], log_inv_rate: usize) -> Vec<K> {
    let k = f.len().trailing_zeros() as usize;
    assert_eq!(f.len(), 1 << k, "message length must be a power of two");
    encode_rows(tw, f, k, 1, log_inv_rate)
}

// ---------------------------------------------------------------------------------------------
// Unique decoding, for tests only: Berlekamp–Welch, then a solve against the generator rows.

/// Solve `A·x = b` over `K` (any solution); `None` if inconsistent.
fn solve(mut a: Vec<Vec<K>>, mut b: Vec<K>) -> Option<Vec<K>> {
    let (rows, cols) = (a.len(), a[0].len());
    let mut pivots = Vec::new();
    let mut r = 0;
    for c in 0..cols {
        let Some(p) = (r..rows).find(|&i| a[i][c] != K::ZERO) else { continue };
        a.swap(r, p);
        b.swap(r, p);
        let inv = a[r][c].inv();
        for x in a[r].iter_mut() {
            *x *= inv;
        }
        b[r] *= inv;
        for i in 0..rows {
            if i != r && a[i][c] != K::ZERO {
                let f = a[i][c];
                for j in 0..cols {
                    let v = f * a[r][j];
                    a[i][j] += v;
                }
                let v = f * b[r];
                b[i] += v;
            }
        }
        pivots.push(c);
        r += 1;
        if r == rows {
            break;
        }
    }
    if b[r..].iter().any(|x| *x != K::ZERO) {
        return None;
    }
    let mut x = vec![K::ZERO; cols];
    for (i, &c) in pivots.iter().enumerate() {
        x[c] = b[i];
    }
    Some(x)
}

fn poly_eval(p: &[K], t: K) -> K {
    p.iter().rev().fold(K::ZERO, |acc, c| acc * t + *c)
}

/// Decode a received word of the rate-`2^{−r}` code with message length `2^k`, correcting up to
/// `⌊(N − 2^k)/2⌋` errors. Test utility.
pub fn decode_unique(tw: &Twiddles, y: &[K], k: usize) -> Option<Vec<K>> {
    let n = y.len();
    let d = 1usize << k;
    let e = (n - d) / 2;
    let pts: Vec<K> = (0..n).map(|s| K(s as u128)).collect();
    // Unknowns: Q_0..Q_{d+e−1}, E_0..E_{e−1}; E monic of degree e.
    // Q(t_s) + y_s·Σ E_i t_s^i = y_s·t_s^e  (characteristic 2).
    let cols = d + 2 * e;
    let mut a = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    for s in 0..n {
        let mut row = Vec::with_capacity(cols);
        let mut p = K::ONE;
        let mut powers = Vec::with_capacity(d + e + 1);
        for _ in 0..=d + e {
            powers.push(p);
            p *= pts[s];
        }
        row.extend_from_slice(&powers[..d + e]);
        row.extend(powers[..e].iter().map(|x| *x * y[s]));
        a.push(row);
        b.push(y[s] * powers[e]);
    }
    let sol = solve(a, b)?;
    let q: Vec<K> = sol[..d + e].to_vec();
    let mut ep: Vec<K> = sol[d + e..].to_vec();
    ep.push(K::ONE);
    // P = Q / E by long division.
    let mut rem = q;
    let mut quot = vec![K::ZERO; d + e];
    for i in (e..rem.len()).rev() {
        let c = rem[i];
        if c != K::ZERO {
            quot[i - e] = c;
            for (j, ej) in ep.iter().enumerate() {
                rem[i - e + j] += c * *ej;
            }
        }
    }
    if rem.iter().any(|x| *x != K::ZERO) || quot[d..].iter().any(|x| *x != K::ZERO) {
        return None;
    }
    // Corrected codeword on the first d points, then f from G·f = c.
    let g: Vec<Vec<K>> = (0..d).map(|s| tw.generator_row(k, s as u64)).collect();
    let c: Vec<K> = (0..d).map(|s| poly_eval(&quot, pts[s])).collect();
    solve(g, c)
}

#[cfg(test)]
mod tests;
