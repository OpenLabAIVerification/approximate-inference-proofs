//! The prover's hot paths at GPT-2 size.
//!
//! Every function here computes exactly what an older function computes, faster. The older one is
//! kept unchanged as the reference and named in each doc comment; `tests_v5.rs` compares the two
//! on random inputs, and the proofs of GPT-2 seq-2 and seq-32 are byte-identical with and without
//! these paths (`ni-prove --reference-paths`). Field arithmetic is exact, so a
//! different order of additions gives the same field element; integer products are exact sums.
//!
//! - [`SegProdPoly`]: the second sum-check `Σ_c T(c)·z(c)` over `k = 28` variables, where the
//!   batched column table `T` is zero on most of `Θ` (only LayerNorm's gains and biases, `wpe`
//!   and the rounding blocks' biases are explicit columns there; the weight matrices are read by
//!   Π_prod). Reference: [`super::sumcheck::ProdPoly`] on `(T, z)`.
//! - [`exact_products`]: `Y = X·W` over the integers, streamed from the weight oracle in its
//!   storage order, in `i128` when the factors' actual bit lengths allow it, else in 256 bits.
//!   Reference: [`super::prod::exact_products`].
//! - [`right_reduce`]: `X·y` over `F_q` for a committed right factor, in storage order for pieces
//!   whose inner index is the row (the transposed weights: MLP `c_proj`, the LM head's `wteᵀ`).
//!   Reference: [`super::place::right_reduce`].
//! - [`eval_matrices`]: the six `M̃_i(α, β)` with `eq(β, c) = lo[c mod 2^h]·hi[c / 2^h]` from two
//!   tables of `2^{k/2}` entries, instead of a table of `2^k`. Reference:
//!   [`super::verifier::eval_matrices`].
//!
//! The switch: [`set_reference`] (the prover's `--reference-paths`) makes the prover use the
//! references, for the byte-identity checks and the before/after timings.

use std::cell::Cell;

use ff::{FieldElem as Fe, FieldMont};
use i256::I256;
use rayon::prelude::*;

use super::exact::S256;
use super::instance::{Csr, Instance};
use super::place::{Inner, Placement, Support, dense_ints};
use super::prod::{Factor, Products, public_entries};
use super::sumcheck::{ProdPoly, RoundPoly, eq_prefix};
use bitz::typed::Oracle;
use crate::field::pow2;

thread_local! {
    /// Per thread: the prover and the verifier read it on the thread that calls them, never inside
    /// a parallel section, so the crate tests that set it cannot disturb each other.
    static REFERENCE: Cell<bool> = const { Cell::new(false) };
}

/// Use the reference functions instead of this module's on this thread (the binaries'
/// `--reference-paths`).
pub fn set_reference(on: bool) {
    REFERENCE.with(|r| r.set(on));
}

/// A timing line on stderr when `V5_PROFILE` is set (profiling only; no output changes).
pub fn profile(s: &str) {
    if std::env::var_os("V5_PROFILE").is_some() {
        eprintln!("V5_PROFILE {s}");
    }
}

pub fn reference() -> bool {
    REFERENCE.with(|r| r.get())
}

// ------------------------------------------------------------------------------------ SegProdPoly

/// `Σ_x T(x)·z(x)` over `vars` variables (degree 2), for a table `T` that is zero on whole
/// aligned segments of `2^c` entries.
///
/// Rounds `0 … c−1` bind only inside segments, so they run on the *live* segments alone (those
/// where `T` has a nonzero entry), copied next to each other: a dead segment adds nothing to a
/// round polynomial, since every product there has the factor `T = 0`. After round `c − 1` each
/// segment is one entry: a live one holds its bound `(T, z)`; a dead one holds `T = 0` and
/// `z = Σ_{x < 2^c} eq(r_{<c}, x)·z[s·2^c + x]`, the same value binding would give. The remaining
/// `vars − c` rounds run on those `⌈len/2^c⌉` entries with [`ProdPoly`]. Every round polynomial,
/// challenge and final value equals the dense [`ProdPoly`]'s on `(T, z)`.
pub struct SegProdPoly {
    c: usize,
    vars: usize,
    round: usize,
    nseg: usize,
    live: Vec<usize>,
    /// The whole `z`, until round `c` (the dead segments' values are computed from it then).
    z: Vec<Fe>,
    rs: Vec<Fe>,
    p1: Option<ProdPoly>,
    p2: Option<ProdPoly>,
    /// Entries of `T` in live segments, of all segments (for the report).
    pub live_entries: usize,
    pub segments: usize,
}

impl SegProdPoly {
    /// The segment size of the second sum-check: `2^12` entries.
    pub const SEG_BITS: usize = 12;

    pub fn new(m: &FieldMont, table: Vec<Fe>, z: Vec<Fe>, vars: usize, seg_bits: usize) -> SegProdPoly {
        let len = table.len().max(z.len());
        assert!(vars >= usize::BITS as usize || len <= 1usize << vars, "SegProdPoly: a table longer than 2^vars");
        let c = seg_bits.min(vars);
        if c == 0 {
            let p2 = ProdPoly::new(vec![(table, z)], vars);
            return SegProdPoly { c, vars, round: 0, nseg: 1, live: vec![], z: vec![], rs: vec![], p1: None, p2: Some(p2), live_entries: len, segments: 1 };
        }
        let w = 1usize << c;
        let zero = m.zero();
        let nseg = len.div_ceil(w).max(1);
        let live: Vec<usize> = (0..nseg)
            .into_par_iter()
            .with_min_len(64)
            .filter(|&s| {
                let (lo, hi) = (s * w, ((s + 1) * w).min(table.len()));
                lo < hi && table[lo..hi].iter().any(|x| *x != zero)
            })
            .collect();
        let mut tl = vec![zero; live.len() * w];
        let mut zl = vec![zero; live.len() * w];
        tl.par_chunks_mut(w).zip(zl.par_chunks_mut(w)).zip(live.par_iter()).for_each(|((tc, zc), &s)| {
            let lo = s * w;
            let th = ((s + 1) * w).min(table.len());
            if lo < th {
                tc[..th - lo].copy_from_slice(&table[lo..th]);
            }
            let zh = ((s + 1) * w).min(z.len());
            if lo < zh {
                zc[..zh - lo].copy_from_slice(&z[lo..zh]);
            }
        });
        drop(table);
        let live_entries = live.len() * w;
        let p1 = ProdPoly::new(vec![(tl, zl)], vars);
        SegProdPoly { c, vars, round: 0, nseg, live, z, rs: vec![], p1: Some(p1), p2: None, live_entries, segments: nseg }
    }

    /// The same polynomial from a table given on its live segments only ([`sc2_table`]): `tl`
    /// holds segment `live[i]` at `[i·2^c, (i+1)·2^c)`, every other segment of `T` is zero.
    pub fn from_live(m: &FieldMont, t: Sc2Table, z: Vec<Fe>, vars: usize) -> SegProdPoly {
        let Sc2Table { live, tl, nseg, c } = t;
        assert!(c >= 1 && c <= vars && (nseg << c) <= 1usize << vars && tl.len() == live.len() << c && z.len() <= nseg << c);
        let w = 1usize << c;
        let zero = m.zero();
        let mut zl = vec![zero; tl.len()];
        zl.par_chunks_mut(w).zip(live.par_iter()).for_each(|(zc, &s)| {
            let (lo, zh) = (s * w, ((s + 1) * w).min(z.len()));
            if lo < zh {
                zc[..zh - lo].copy_from_slice(&z[lo..zh]);
            }
        });
        let live_entries = tl.len();
        let p1 = ProdPoly::new(vec![(tl, zl)], vars);
        SegProdPoly { c, vars, round: 0, nseg, live, z, rs: vec![], p1: Some(p1), p2: None, live_entries, segments: nseg }
    }

    /// `(T, z)` at the bound point, once every variable is bound.
    pub fn finals(&self, m: &FieldMont) -> (Fe, Fe) {
        self.p2.as_ref().expect("SegProdPoly: finals before every round").finals(m)[0]
    }

    /// After round `c − 1`: one entry per segment.
    fn collapse(&mut self, m: &FieldMont) {
        let mut p1 = self.p1.take().unwrap();
        let (tl, zl) = std::mem::take(&mut p1.pairs[0]);
        drop(p1);
        let zero = m.zero();
        let w = 1usize << self.c;
        let eqc = eq_prefix(m, &self.rs, w);
        let z = std::mem::take(&mut self.z);
        let mut is_live = vec![false; self.nseg];
        for &s in &self.live {
            is_live[s] = true;
        }
        let mut z2: Vec<Fe> = (0..self.nseg)
            .into_par_iter()
            .with_min_len(16)
            .map(|s| {
                if is_live[s] {
                    return zero;
                }
                let (lo, hi) = (s * w, ((s + 1) * w).min(z.len()));
                if lo >= hi {
                    return zero;
                }
                z[lo..hi].iter().zip(&eqc).fold(zero, |acc, (v, e)| if *v == zero { acc } else { m.add(acc, m.mul(*v, *e)) })
            })
            .collect();
        drop(z);
        let mut t2 = vec![zero; self.nseg];
        for (i, &s) in self.live.iter().enumerate() {
            t2[s] = tl.get(i).copied().unwrap_or(zero);
            z2[s] = zl.get(i).copied().unwrap_or(zero);
        }
        self.p2 = Some(ProdPoly::new(vec![(t2, z2)], self.vars));
    }
}

impl RoundPoly for SegProdPoly {
    fn vars_left(&self) -> usize {
        self.vars
    }

    fn evals(&self, m: &FieldMont) -> Vec<Fe> {
        match &self.p1 {
            Some(p) => p.evals(m),
            None => self.p2.as_ref().unwrap().evals(m),
        }
    }

    fn bind(&mut self, r: Fe, m: &FieldMont) {
        assert!(self.vars > 0);
        self.vars -= 1;
        self.round += 1;
        match self.p1.as_mut() {
            Some(p) => {
                p.bind(r, m);
                self.rs.push(r);
                if self.round == self.c {
                    self.collapse(m);
                }
            }
            None => self.p2.as_mut().unwrap().bind(r, m),
        }
    }
}

/// The second sum-check's column table `T(c) = Σ_i γ^i·M̃_i(α, c)` on its live segments of `2^c`
/// columns (the segments that hold a column of an explicit entry or of a rounding block; every
/// other segment of `T` is zero).
pub struct Sc2Table {
    pub live: Vec<usize>,
    pub tl: Vec<Fe>,
    pub nseg: usize,
    pub c: usize,
}

/// A pointer that the tasks of one pass write through, each to slots no other task writes.
#[derive(Clone, Copy)]
struct Slots<T>(*mut T);
unsafe impl<T> Send for Slots<T> {}
unsafe impl<T> Sync for Slots<T> {}

/// The column table of the second sum-check, as the prover's reference loop builds it (the six
/// matrices with `ea[r]·D_c^{−1}·γ^i`, then [`super::prod::add_rounding_to_table`]'s entries), but
/// only on the live segments and with the additions in parallel: the entries are put into buckets
/// of the compact table in a first pass and added bucket by bucket in a second (field addition is
/// exact, so the order does not change a value). `ea[r] = eq(α, r)`.
///
/// `margin_y` is the claimed reply when the instance has a margin block; the block's
/// columns are live and its entries ([`super::margin::MarginBlock::add_to`], the same function the
/// reference loop calls) are added last.
pub fn sc2_table(m: &FieldMont, inst: &Instance, margin_y: Option<&[u64]>, ea: &[Fe], gamma: Fe, c: usize) -> Sc2Table {
    use std::sync::atomic::{AtomicBool, Ordering};
    let l = &inst.layout;
    let w = 1usize << c;
    let nseg = inst.col_span.div_ceil(w).max(1);
    let mark: Vec<AtomicBool> = (0..nseg).map(|_| AtomicBool::new(false)).collect();
    let set = |col: u64| mark[(col as usize) >> c].store(true, Ordering::Relaxed);
    for mat in inst.matrices() {
        mat.cols.par_iter().with_min_len(1 << 14).for_each(|col| set(*col as u64));
    }
    inst.round.par_iter().for_each(|rb| {
        let b = &inst.prod[rb.p];
        if rb.support.is_some() {
            // A supported block (docs/PROTOCOL.md §3.6.2): the rows of the support only. A product column off the support
            // has no entry in any row, so it is live only if another entry shares its segment.
            for (i, j, _, opos) in rb.supported_entries(b) {
                set(b.block.pos(i, j));
                set(l.w.col(opos));
            }
        } else {
            for i in 0..b.m {
                for j in 0..b.n {
                    set(b.block.pos(i, j));
                    set(l.w.col(rb.out.piece_of(i, j).unwrap().pos(i, j)));
                }
            }
        }
        if let Some(bp) = &rb.bias {
            for j in 0..b.n {
                set(l.theta.col(bp.piece_of(0, j).unwrap().pos(0, j)));
            }
        }
    });
    if !inst.round.is_empty() {
        set(l.c_one);
    }
    if let Some(mb) = &inst.margin {
        mb.columns(inst, &set);
    }
    let live: Vec<usize> = (0..nseg).filter(|&s| mark[s].load(Ordering::Relaxed)).collect();
    drop(mark);
    let mut idx = vec![u32::MAX; nseg];
    for (i, &s) in live.iter().enumerate() {
        idx[s] = i as u32;
    }
    let total = live.len() << c;
    let at = |col: usize| ((idx[col >> c] as usize) << c) | (col & (w - 1));
    let zero = m.zero();
    let mut tl = vec![zero; total];
    // Buckets of 2^bs compact entries; tasks over row ranges of about equal entry counts.
    let bs = (64 - (total.max(2) as u64 - 1).leading_zeros()).saturating_sub(12) as usize;
    let nb = total.div_ceil(1usize << bs).max(1);
    let dc_inv = m.inv(pow2(m, inst.par.grids.f_c));
    let mut coef = dc_inv;
    for mat in inst.matrices() {
        let nnz = mat.cols.len();
        if nnz > 0 {
            let tasks = 256usize.min(mat.rows.max(1));
            let mut bounds = vec![0usize];
            for t in 1..tasks {
                let target = (nnz as u128 * t as u128 / tasks as u128) as u64;
                bounds.push(mat.row_ptr.partition_point(|&p| p < target).min(mat.rows));
            }
            bounds.push(mat.rows);
            bounds.dedup();
            let ranges: Vec<(usize, usize)> = bounds.windows(2).map(|x| (x[0], x[1])).collect();
            let counts: Vec<Vec<u32>> = ranges
                .par_iter()
                .map(|&(r0, r1)| {
                    let mut cnt = vec![0u32; nb];
                    for col in &mat.cols[mat.row_ptr[r0] as usize..mat.row_ptr[r1] as usize] {
                        cnt[at(*col as usize) >> bs] += 1;
                    }
                    cnt
                })
                .collect();
            // Slots: bucket-major, task-minor.
            let mut start = vec![0usize; nb + 1];
            let mut off: Vec<Vec<usize>> = vec![vec![0; nb]; ranges.len()];
            let mut run = 0usize;
            for b in 0..nb {
                start[b] = run;
                for (t, cnt) in counts.iter().enumerate() {
                    off[t][b] = run;
                    run += cnt[b] as usize;
                }
            }
            start[nb] = run;
            drop(counts);
            let mut ci = vec![0u32; nnz];
            let mut cv = vec![zero; nnz];
            let (pi, pv) = (Slots(ci.as_mut_ptr()), Slots(cv.as_mut_ptr()));
            ranges.par_iter().zip(off.into_par_iter()).for_each(move |(&(r0, r1), mut o)| {
                let (pi, pv) = (pi, pv);
                for r in r0..r1 {
                    let (cols, vals) = mat.row(r);
                    if cols.is_empty() {
                        continue;
                    }
                    let wr = m.mul(ea[r], coef);
                    for (col, a) in cols.iter().zip(vals) {
                        let x = at(*col as usize);
                        let slot = &mut o[x >> bs];
                        // SAFETY: slot ranges of different (task, bucket) pairs are disjoint and
                        // inside [0, nnz): the counts of the first pass are exactly these writes.
                        unsafe {
                            *pi.0.add(*slot) = x as u32;
                            *pv.0.add(*slot) = m.mul(wr, m.from_i128(*a));
                        }
                        *slot += 1;
                    }
                }
            });
            tl.par_chunks_mut(1usize << bs).enumerate().for_each(|(b, chunk)| {
                let base = b << bs;
                for k in start[b]..start[b + 1] {
                    let x = ci[k] as usize - base;
                    chunk[x] = m.add(chunk[x], cv[k]);
                }
            });
        }
        coef = m.mul(coef, gamma);
    }
    // The rounding blocks (add_rounding_to_table): A gives w·g_p at the product column and w at
    // the bias, B gives γ·w at c_one, C gives γ²·w at Ŷ_ij, with w = eq(α, r).
    let dc_inv = m.inv(pow2(m, inst.par.grids.f_c));
    let g2 = m.sqr(gamma);
    let parts: Vec<(Vec<(u32, Fe)>, Fe)> = inst
        .round
        .par_iter()
        .map(|rb| {
            let b = &inst.prod[rb.p];
            let gf = m.mul(m.from_i128(rb.g), dc_inv);
            let mut out = Vec::with_capacity((3 * rb.row_count(b)) as usize);
            let mut one = zero;
            let mut put = |i: u64, j: u64, row: u64, opos: u64| {
                let wr = ea[row as usize];
                out.push((at(b.block.pos(i, j) as usize) as u32, m.mul(wr, gf)));
                if let Some(bp) = &rb.bias {
                    out.push((at(l.theta.col(bp.piece_of(0, j).unwrap().pos(0, j)) as usize) as u32, wr));
                }
                one = m.add(one, wr);
                out.push((at(l.w.col(opos) as usize) as u32, m.mul(g2, wr)));
            };
            if rb.support.is_some() {
                // A supported block: the rows of the support only.
                for (i, j, row, opos) in rb.supported_entries(b) {
                    put(i, j, row, opos);
                }
            } else {
                let rp = rb.rows.pieces[0];
                for i in 0..b.m {
                    for j in 0..b.n {
                        put(i, j, rp.pos(i, j), rb.out.piece_of(i, j).unwrap().pos(i, j));
                    }
                }
            }
            (out, one)
        })
        .collect();
    let mut one = zero;
    for (out, o) in parts {
        for (x, v) in out {
            tl[x as usize] = m.add(tl[x as usize], v);
        }
        one = m.add(one, o);
    }
    if !inst.round.is_empty() {
        let x = at(l.c_one as usize);
        tl[x] = m.add(tl[x], m.mul(gamma, one));
    }
    if let (Some(mb), Some(y)) = (&inst.margin, margin_y) {
        mb.add_to(m, inst, y, ea, gamma, |col, v| {
            let x = at(col as usize);
            tl[x] = m.add(tl[x], v);
        });
    }
    Sc2Table { live, tl, nseg, c }
}

// ------------------------------------------------------------------------- the claim reductions

/// `Σ_x a(x)·b(x)` over `vars` variables for one pair of dense tables (degree 2): the same round
/// polynomials, challenges and finals as [`ProdPoly`] on `(a, b)` (the reference), with each
/// bind and the next round's two evaluations done in one pass over the tables, and two buffers
/// reused across rounds instead of a new allocation per round.
pub struct FusedPair {
    a: Vec<Fe>,
    b: Vec<Fe>,
    a2: Vec<Fe>,
    b2: Vec<Fe>,
    vars: usize,
    next: [Fe; 2],
}

impl FusedPair {
    pub fn new(m: &FieldMont, mut a: Vec<Fe>, mut b: Vec<Fe>, vars: usize) -> FusedPair {
        let len = a.len().max(b.len());
        assert!(vars >= usize::BITS as usize || len <= 1usize << vars, "FusedPair: a table longer than 2^vars");
        a.resize(len, m.zero());
        b.resize(len, m.zero());
        let next = pair_evals(m, &a, &b);
        FusedPair { a, b, a2: vec![], b2: vec![], vars, next }
    }

    pub fn finals(&self, m: &FieldMont) -> (Fe, Fe) {
        assert_eq!(self.vars, 0);
        (self.a.first().copied().unwrap_or(m.zero()), self.b.first().copied().unwrap_or(m.zero()))
    }
}

/// `h(1), h(2)` of `Σ a·b` in its lowest variable, as [`ProdPoly::evals`] computes them.
fn pair_evals(m: &FieldMont, a: &[Fe], b: &[Fe]) -> [Fe; 2] {
    let z = m.zero();
    let n = a.len().div_ceil(2);
    (0..n)
        .into_par_iter()
        .with_min_len(1 << 12)
        .fold(
            || [z; 2],
            |mut acc, i| {
                let (a0, a1) = (a[2 * i], a.get(2 * i + 1).copied().unwrap_or(z));
                if a0 == z && a1 == z {
                    return acc;
                }
                let (b0, b1) = (b[2 * i], b.get(2 * i + 1).copied().unwrap_or(z));
                acc[0] = m.add(acc[0], m.mul(a1, b1));
                acc[1] = m.add(acc[1], m.mul(m.sub(m.add(a1, a1), a0), m.sub(m.add(b1, b1), b0)));
                acc
            },
        )
        .reduce(|| [z; 2], |x, y| [m.add(x[0], y[0]), m.add(x[1], y[1])])
}

impl RoundPoly for FusedPair {
    fn vars_left(&self) -> usize {
        self.vars
    }

    fn evals(&self, _m: &FieldMont) -> Vec<Fe> {
        self.next.to_vec()
    }

    fn bind(&mut self, r: Fe, m: &FieldMont) {
        assert!(self.vars > 0);
        let z = m.zero();
        let len = self.a.len();
        let nl = len.div_ceil(2);
        self.a2.clear();
        self.a2.resize(nl, z);
        self.b2.clear();
        self.b2.resize(nl, z);
        let (a, b) = (&self.a, &self.b);
        let old = |v: &Vec<Fe>, t: usize| -> Fe {
            let x0 = v[2 * t];
            let x1 = v.get(2 * t + 1).copied().unwrap_or(z);
            m.add(x0, m.mul(r, m.sub(x1, x0)))
        };
        const CH: usize = 1 << 13;
        let next = self
            .a2
            .par_chunks_mut(CH)
            .zip(self.b2.par_chunks_mut(CH))
            .enumerate()
            .map(|(ci, (ac, bc))| {
                let base = ci * CH;
                for (u, (x, y)) in ac.iter_mut().zip(bc.iter_mut()).enumerate() {
                    *x = old(a, base + u);
                    *y = old(b, base + u);
                }
                let mut acc = [z; 2];
                for u in (0..ac.len()).step_by(2) {
                    let (a0, a1) = (ac[u], ac.get(u + 1).copied().unwrap_or(z));
                    if a0 == z && a1 == z {
                        continue;
                    }
                    let (b0, b1) = (bc[u], bc.get(u + 1).copied().unwrap_or(z));
                    acc[0] = m.add(acc[0], m.mul(a1, b1));
                    acc[1] = m.add(acc[1], m.mul(m.sub(m.add(a1, a1), a0), m.sub(m.add(b1, b1), b0)));
                }
                acc
            })
            .reduce(|| [z; 2], |x, y| [m.add(x[0], y[0]), m.add(x[1], y[1])]);
        std::mem::swap(&mut self.a, &mut self.a2);
        std::mem::swap(&mut self.b, &mut self.b2);
        self.vars -= 1;
        self.next = next;
    }
}

/// The batched claim vector `V = Σ_c φ_c·v_c` over `len` positions, as `reduce_prove` builds it
/// (a table of zeros, then each claim added), with the first claim, when it is `eq(β_⋆, ·)`,
/// written as `φ_0·eq(β_⋆, x)` directly instead of added to zeros (`0 + y = y` in the field).
pub fn reduction_table(m: &FieldMont, list: &[super::claims::Claim], phi: &[Fe], len: usize) -> Vec<Fe> {
    use super::claims::ClaimVec;
    let mut it = list.iter().zip(phi).peekable();
    let mut v = match it.peek() {
        Some((super::claims::Claim { vec: ClaimVec::Eq(point), .. }, f)) => {
            let f = **f;
            let mut v = eq_prefix(m, point, len);
            v.par_iter_mut().with_min_len(1 << 12).for_each(|x| *x = m.mul(f, *x));
            it.next();
            v
        }
        _ => vec![m.zero(); len],
    };
    for (c, f) in it {
        c.vec.add_to(m, *f, &mut v);
    }
    v
}

// ------------------------------------------------------------------------------- exact products

fn ceil_log2(x: u64) -> u32 {
    if x <= 1 { 0 } else { 64 - (x - 1).leading_zeros() }
}

/// The bit length of `|v|`, `0` for `0`.
#[inline(always)]
fn bitlen(v: i128) -> u32 {
    128 - v.unsigned_abs().leading_zeros()
}

/// The products `Y^(p) = X^(p)·W^(p)` over the integers: the same values as
/// [`super::prod::exact_products`] (the reference).
///
/// For a block with a committed left factor and a right factor in `Θ` with no support (the 49
/// weight matrices and the LM head), the weights are read once each, in the order of their
/// storage: for a piece whose inner index is the column (a row of `W` is contiguous), per chunk of
/// columns, row by row; for a piece whose inner index is the row (a column is contiguous), column
/// by column. The sums are `i128` when `bits(X) + bits(W) + ⌈log₂ K⌉ ≤ 126`, with `bits(X)` the
/// largest bit length among the left factor's entries and `bits(W) = theta_bits`, a bound on every
/// weight the oracle returns ([`super::oracle::ThetaOracle::max_abs_bits`]); then no product and no
/// partial sum leaves `i128`. Otherwise, and for every other block, the reference's arithmetic.
pub fn exact_products<T: Fn(u64) -> i128 + Sync>(inst: &Instance, ids: &[u64], f: &[i128], t: &T, theta_bits: u32) -> Result<(Products, ExactStats), String> {
    let get = |o: Oracle, pos: u64| -> i128 {
        match o {
            Oracle::W => f.get(pos as usize).copied().unwrap_or(0),
            Oracle::Theta => t(pos),
        }
    };
    let g = &inst.par.grids;
    let gb = |fa: &Factor| match fa.oracle() {
        Some(Oracle::W) => g.f_x,
        Some(Oracle::Theta) => g.f_theta,
        None => 0,
    };
    // The blocks in parallel (288 of GPT-2's 339 are small attention blocks; each is also
    // parallel inside), the results in the order of p.
    let shift: Vec<u32> = inst.prod.iter().map(|b| gb(&b.left) + gb(&b.right)).collect();
    let one = |b: &super::prod::ProdBlock| -> Result<(Vec<I256>, ExactStats), String> {
        let mut st = ExactStats::default();
        if let (Factor::Committed { oracle: ol, place: pl, support: sl, .. }, Factor::Committed { oracle: Oracle::Theta, place: pr, support: None, .. }) = (&b.left, &b.right)
            && !pr.is_packed()
        {
            let x = dense_ints(pl, *sl, b.m, b.k, |p| get(*ol, p));
            let bx = x.par_iter().map(|v| bitlen(*v)).max().unwrap_or(0);
            if bx + theta_bits + ceil_log2(b.k) <= 126 {
                st.i128_blocks = 1;
                st.i128_macs = b.m as u128 * b.k as u128 * b.n as u128;
                if bx <= 63 && theta_bits <= 63 {
                    // Both factors fit in i64: one widening multiply per term.
                    st.i64_blocks = 1;
                    let x64: Vec<i64> = x.iter().map(|v| *v as i64).collect();
                    return Ok((theta_block(&x64, b.m, b.k, b.n, pr, &|p: u64| t(p) as i64), st));
                }
                return Ok((theta_block(&x, b.m, b.k, b.n, pr, t), st));
            }
        }
        st.reference_blocks = 1;
        Ok((block_reference(b, ids, &get)?, st))
    };
    let res: Vec<(Vec<I256>, ExactStats)> = inst.prod.par_iter().with_max_len(1).map(one).collect::<Result<_, _>>()?;
    let mut stats = ExactStats::default();
    let mut ys = Vec::with_capacity(res.len());
    for (y, st) in res {
        stats.i128_blocks += st.i128_blocks;
        stats.i64_blocks += st.i64_blocks;
        stats.i128_macs += st.i128_macs;
        stats.reference_blocks += st.reference_blocks;
        ys.push(y);
    }
    Ok((Products { y: ys, shift }, stats))
}

/// What [`exact_products`] did (the prover's report).
#[derive(Clone, Copy, Debug, Default)]
pub struct ExactStats {
    pub i128_blocks: usize,
    /// Of those, the blocks whose factors fit in i64 (one widening multiply per term).
    pub i64_blocks: usize,
    pub i128_macs: u128,
    pub reference_blocks: usize,
}

/// `Y = X·W` for `X` dense `M × K` (row-major) and `W` in `Θ` at the placement `pr`, every partial
/// sum in `i128` (the caller checked the bound).
fn theta_block<X, W, T>(x: &[X], mm: u64, kk: u64, nn: u64, pr: &Placement, t: &T) -> Vec<I256>
where
    X: Copy + Into<i128> + Default + PartialEq + Sync,
    W: Copy + Into<i128> + Default + Send + Sync,
    T: Fn(u64) -> W + Sync,
{
    let (m, k, n) = (mm as usize, kk as usize, nn as usize);
    let mut y = vec![0i128; m * n];
    for p in &pr.pieces {
        let (i0, i1, j0, j1) = (p.i0 as usize, p.i1 as usize, p.j0 as usize, p.j1 as usize);
        match p.inner {
            // pos(kr, j) = (base + kr − i0)·2^a + (j − j0): row kr of the piece is contiguous.
            // Tiles of CH columns × KT rows of W (about 128 of them or more); partial sums are
            // bounded by the same K·2^{bits(X)+bits(W)} ≤ 2^126 as the whole sum.
            Inner::Col => {
                const CH: usize = 128;
                let col_tiles = (j1 - j0).div_ceil(CH);
                let kt = ((i1 - i0) * col_tiles / 128).max(32);
                let tiles: Vec<(usize, usize)> = (j0..j1).step_by(CH).flat_map(|ja| (i0..i1).step_by(kt).map(move |ka| (ja, ka))).collect();
                let parts: Vec<(usize, Vec<i128>)> = tiles
                    .into_par_iter()
                    .map(|(ja, ka)| {
                        let jb = (ja + CH).min(j1);
                        let kb = (ka + kt).min(i1);
                        let w = jb - ja;
                        let mut acc = vec![0i128; m * w];
                        let mut row = vec![W::default(); w];
                        for kr in ka..kb {
                            let base = p.pos(kr as u64, ja as u64);
                            for (jj, slot) in row.iter_mut().enumerate() {
                                *slot = t(base + jj as u64);
                            }
                            for i in 0..m {
                                let xv = x[i * k + kr];
                                if xv == X::default() {
                                    continue;
                                }
                                let xv: i128 = xv.into();
                                let a = &mut acc[i * w..(i + 1) * w];
                                for (s, wv) in a.iter_mut().zip(&row) {
                                    *s += xv * (*wv).into();
                                }
                            }
                        }
                        (ja, acc)
                    })
                    .collect();
                for (ja, acc) in parts {
                    let w = acc.len() / m.max(1);
                    for i in 0..m {
                        for jj in 0..w {
                            y[i * n + ja + jj] += acc[i * w + jj];
                        }
                    }
                }
            }
            // pos(kr, j) = (base + j − j0)·2^a + (kr − i0): column j of the piece is contiguous.
            Inner::Row => {
                let parts: Vec<Vec<i128>> = (j0..j1)
                    .into_par_iter()
                    .with_min_len(8)
                    .map(|j| {
                        let base = p.pos(i0 as u64, j as u64);
                        let col: Vec<W> = (0..i1 - i0).map(|d| t(base + d as u64)).collect();
                        (0..m)
                            .map(|i| {
                                let xr = &x[i * k + i0..i * k + i1];
                                xr.iter().zip(&col).fold(0i128, |s, (a, b)| s + (*a).into() * (*b).into())
                            })
                            .collect()
                    })
                    .collect();
                for (j, col) in (j0..j1).zip(parts) {
                    for (i, v) in col.into_iter().enumerate() {
                        y[i * n + j] += v;
                    }
                }
            }
        }
    }
    y.into_par_iter().map(I256::from_i128).collect()
}

/// One block exactly as [`super::prod::exact_products`] computes it (the reference's arithmetic).
fn block_reference<G: Fn(Oracle, u64) -> i128 + Sync>(b: &super::prod::ProdBlock, ids: &[u64], get: &G) -> Result<Vec<I256>, String> {
    let (mm, kk, nn) = (b.m, b.k, b.n);
    let zero = I256::from_i128(0);
    let dot = |a: &[i128], w: &[i128]| -> Result<I256, String> {
        let mut acc = S256::default();
        for (x, y) in a.iter().zip(w) {
            if *x == i128::MIN || *y == i128::MIN {
                return Err("product: a factor of −2^127".into());
            }
            acc = acc.checked_add(S256::prod(*x, *y)).ok_or("product: a sum overflows 256 bits")?;
        }
        Ok(acc.to_i256())
    };
    Ok(match (&b.left, &b.right) {
        (Factor::Committed { oracle: ol, place: pl, support: sl, .. }, Factor::Committed { oracle: or, place: pr, support: sr, .. }) => {
            let x = dense_ints(pl, *sl, mm, kk, |p| get(*ol, p));
            let w = dense_ints(pr, *sr, kk, nn, |p| get(*or, p));
            let wt: Vec<i128> = (0..(nn * kk) as usize).into_par_iter().map(|i| w[(i % kk as usize) * nn as usize + i / kk as usize]).collect();
            (0..(mm * nn) as usize)
                .into_par_iter()
                .map(|ij| {
                    let (i, j) = (ij / nn as usize, ij % nn as usize);
                    dot(&x[i * kk as usize..(i + 1) * kk as usize], &wt[j * kk as usize..(j + 1) * kk as usize])
                })
                .collect::<Result<_, _>>()?
        }
        (Factor::Public { rule, first, count, stride }, Factor::Committed { oracle: or, place: pr, support: sr, .. }) => {
            let ent = public_entries(*rule, *first, *count, *stride, mm, kk, ids)?;
            let mut y = vec![zero; (mm * nn) as usize];
            for (r, c) in ent {
                for j in 0..nn {
                    let v = match pr.piece_of(c, j) {
                        Some(p) if !sr.is_some_and(|s| !s.contains(c, j, nn)) => get(*or, p.pos(c, j)),
                        _ => 0,
                    };
                    let cell = &mut y[(r * nn + j) as usize];
                    *cell = cell.checked_add(I256::from_i128(v)).ok_or("product overflow")?;
                }
            }
            y
        }
        (Factor::Committed { oracle: ol, place: pl, support: sl, .. }, Factor::Public { rule, first, count, stride }) => {
            let ent = public_entries(*rule, *first, *count, *stride, kk, nn, ids)?;
            let mut y = vec![zero; (mm * nn) as usize];
            for (r, c) in ent {
                for i in 0..mm {
                    let v = match pl.piece_of(i, r) {
                        Some(p) if !sl.is_some_and(|s| !s.contains(i, r, kk)) => get(*ol, p.pos(i, r)),
                        _ => 0,
                    };
                    let cell = &mut y[(i * nn + c) as usize];
                    *cell = cell.checked_add(I256::from_i128(v)).ok_or("product overflow")?;
                }
            }
            y
        }
        (Factor::Public { rule: rl, first: fl, count: cl, stride: sl }, Factor::Public { rule: rr, first: fr, count: cr, stride: sr }) => {
            let el = public_entries(*rl, *fl, *cl, *sl, mm, kk, ids)?;
            let er = public_entries(*rr, *fr, *cr, *sr, kk, nn, ids)?;
            let mut y = vec![zero; (mm * nn) as usize];
            for (i, k) in &el {
                for (k2, j) in &er {
                    if k == k2 {
                        let cell = &mut y[(i * nn + j) as usize];
                        *cell = cell.checked_add(I256::from_i128(1)).ok_or("product overflow")?;
                    }
                }
            }
            y
        }
    })
}

// --------------------------------------------------------------------------------- right_reduce

/// `X·y` over `F_q`: the same values as [`super::place::right_reduce`] (the reference). A piece
/// with no support whose inner index is the row (`pos(r, c) = (base + c − j0)·2^a + (r − i0)`)
/// is read in storage order: per tile of rows × columns, column by column, each column's run
/// contiguous; the tiles' partial sums are added. Every other piece as the reference reads it.
pub fn right_reduce(m: &FieldMont, pl: &Placement, support: Option<Support>, rows: u64, cols: u64, vals: &[Fe], y: &[Fe]) -> Vec<Fe> {
    if pl.is_packed() {
        // A packed factor has many small pieces; the reference reads them in parallel.
        return super::place::right_reduce(m, pl, support, rows, cols, vals, y);
    }
    let zero = m.zero();
    let at = |pos: u64| vals.get(pos as usize).copied().unwrap_or(zero);
    let mut out = vec![zero; rows as usize];
    for p in &pl.pieces {
        if p.inner == Inner::Row && support.is_none() {
            // Tiles of up to CH rows and CC columns, about 256 of them or more for a large piece.
            const CH: u64 = 1024;
            let row_tiles = (p.i1 - p.i0).div_ceil(CH);
            let cc = ((p.j1 - p.j0) * row_tiles / 256).max(16);
            let tiles: Vec<(u64, u64)> = (p.i0..p.i1).step_by(CH as usize).flat_map(|ra| (p.j0..p.j1).step_by(cc as usize).map(move |ca| (ra, ca))).collect();
            let parts: Vec<(u64, Vec<Fe>)> = tiles
                .into_par_iter()
                .map(|(ra, ca)| {
                    let rb = (ra + CH).min(p.i1);
                    let cb = (ca + cc).min(p.j1);
                    let mut acc = vec![zero; (rb - ra) as usize];
                    for c in ca..cb {
                        let yc = y[c as usize];
                        let base = p.pos(ra, c);
                        for (t, s) in acc.iter_mut().enumerate() {
                            *s = m.add(*s, m.mul(at(base + t as u64), yc));
                        }
                    }
                    (ra, acc)
                })
                .collect();
            for (ra, acc) in parts {
                for (t, v) in acc.into_iter().enumerate() {
                    let r = ra as usize + t;
                    out[r] = m.add(out[r], v);
                }
            }
        } else {
            let part: Vec<Fe> = (p.i0 as usize..p.i1 as usize)
                .into_par_iter()
                .with_min_len(16)
                .map(|r| {
                    let r = r as u64;
                    let (c0, c1) = match support {
                        None => (p.j0, p.j1),
                        Some(s) => {
                            let (lo, hi) = s.row_interval(r, cols);
                            (super::place::clamp(lo, p.j0, p.j1), super::place::clamp(hi, p.j0, p.j1))
                        }
                    };
                    (c0..c1).fold(zero, |s, c| m.add(s, m.mul(at(p.pos(r, c)), y[c as usize])))
                })
                .collect();
            for (r, v) in (p.i0..p.i1).zip(part) {
                out[r as usize] = m.add(out[r as usize], v);
            }
        }
    }
    out
}

// -------------------------------------------------------------------------------- eval_matrices

/// `Σ_r ea[r]·Σ_c a_{rc}·eq(β, c)` for one matrix, `eq(β, c) = lo[c mod 2^h]·hi[c / 2^h]`.
pub fn eval_matrix_split(m: &FieldMont, mat: &Csr, ea: &[Fe], lo: &[Fe], hi: &[Fe], h: u32) -> Fe {
    let mask = (1usize << h) - 1;
    (0..mat.rows)
        .into_par_iter()
        .with_min_len(1 << 10)
        .fold(
            || m.zero(),
            |acc, r| {
                let (cols, vals) = mat.row(r);
                if cols.is_empty() {
                    return acc;
                }
                let s = cols.iter().zip(vals).fold(m.zero(), |s, (c, v)| {
                    let c = *c as usize;
                    m.add(s, m.mul(m.from_i128(*v), m.mul(lo[c & mask], hi[c >> h])))
                });
                m.add(acc, m.mul(ea[r], s))
            },
        )
        .reduce(|| m.zero(), |a, b| m.add(a, b))
}

/// The six `M̃_i(α, β)`: the same values as [`super::verifier::eval_matrices`] (the reference),
/// without the table of `eq(β, ·)` over the whole column span.
pub fn eval_matrices(m: &FieldMont, inst: &Instance, alpha: &[Fe], beta: &[Fe]) -> [Fe; 6] {
    let ea = eq_prefix(m, alpha, inst.m().max(inst.m_ex()));
    let k = beta.len();
    let h = k / 2;
    let lo = eq_prefix(m, &beta[..h], 1usize << h);
    let hi = eq_prefix(m, &beta[h..], inst.col_span.div_ceil(1usize << h).max(1));
    let dc_inv = m.inv(pow2(m, inst.par.grids.f_c));
    let mut u = inst.matrices().map(|mat| m.mul(eval_matrix_split(m, mat, &ea, &lo, &hi, h as u32), dc_inv));
    let r = super::prod::rounding_eval(m, inst, alpha, beta);
    for i in 0..3 {
        u[i] = m.add(u[i], r[i]);
    }
    u
}
