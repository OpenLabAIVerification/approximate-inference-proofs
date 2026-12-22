//! GKR's streamed rounds and `bound` tables from byte tables, in cache order.
//! They give the values of `stream_round` and `bound_direct`,
//! which stay as the reference (`gkr::tests`) and as the path for rounds that bind column
//! variables (`j ≥ i`, reached only by memory bounds below `r₂`).
//!
//! **Runs.** Fix a level `lvl` (`d = r₁ − lvl`: an entry of `L_lvl` covers `2^d` rows) and
//! `E = 2^e`. Run `bh` is entries `bh·E … bh·E + E − 1` of `L_lvl` (rows `bh·2^{e+d} …`), in every
//! column. What the prover needs per `(bh, c)` is a few weighted sums
//! `S_cls(bh, c) = Σ_{s of class cls} w_s · L_lvl[bh·E + s][c]`:
//! - streamed round `j < i` of layer `i`: `lvl = i + 1`, `E = 2^{j+2}`, `s = odd + 2u + z·2^{j+1}`,
//!   `w_s = eq_r[u]`, class `odd + 2z`. Then `a_z = S_{2z}` and `b_z = S_{2z+1}` are `T0` and `T1`
//!   bound at `r` and `X_j = z`, at index `mp = bh + 2^{i−j−1}·c`, and
//!   `eq(α[j+1..n], mp) = eqB[bh]·eqC[c]` (Part A);
//! - `bound` after `k ≤ i` rounds: `E = 2^{k+1}`, `s = odd + 2u`, class `odd`, stored row-major
//!   at `T_odd[c + ℓ₂·bh]` so that each run's outputs are written in order (Part D; `bound_direct`
//!   has them at `bh + 2^{i−k}·c`).
//!
//! **Byte tables** (`d ≤ 3`, Part C). An entry lies inside one byte of `Bytes` (`2^{3−d}`
//! entries per byte, entry `t` at bits `t·2^d …`). For a group and a *slot* (a run of the chunk and
//! a class), `Tb[β] = Σ_{entries t of the byte in the slot} w_t · lut[grp][β & mask_t]`; then `S` is
//! a sum of one lookup per byte of the run, with no product. For `d > 3` an entry is the product of
//! `2^{d−3}` lookups, the first one in `lut` pre-multiplied by `w_s`.
//!
//! **Loop order.** Parallel over chunks (one run, or the runs that share a byte). Per chunk,
//! columns in blocks of [`BLOCK`]; per block, group by group, sweep the block's columns
//! (consecutive bytes) and add table values into per-column accumulators. The swept group's tables
//! stay in L1 and the block's accumulators in L2.
//!
//! **Rounds whose run fits in a byte** (`j + 2 + d ≤ 3`, Part E): `(a_z, b_z)` depend only on the
//! run's bits, so the sweep adds `eqC[c]` into one bucket per run, keyed by those bits, and the
//! products happen once per bucket.

use gf128::{Gf128 as K, K4, Wide4, Wide256};
use rayon::prelude::*;

use super::Leaves;
use crate::util::{eq_table, vec_huge};

/// Columns per block. At 2^33, 2048 makes the streamed rounds 1.7× faster than 4096 with the
/// 4-wide Part B (5.2 s against 8.6 s; 1024 and 512 no better): a block's four accumulator rows
/// (128 KB), its slice of `eqC` and the run's tables then stay in L2 with two threads per core.
const BLOCK: usize = 1 << 11;
/// A chunk's byte tables are built once when it spans at most this many groups, else per block.
const MAX_PREBUILT_GROUPS: usize = 32;

/// Weighted sums over runs: runs of `2^e` entries of `L_lvl`; entry `s` of a run has weight `w[s]`
/// and class `cls[s] < classes`.
pub(super) struct Spec<'a> {
    pub lvl: usize,
    pub e: usize,
    pub w: &'a [K],
    pub cls: &'a [u8],
    pub classes: usize,
}

/// How a [`Spec`] maps onto groups and parallel chunks.
#[derive(Clone, Copy, Debug)]
struct Geo {
    d: usize,
    /// Runs per chunk (more than one only when a run is shorter than a byte).
    rpc: usize,
    /// Groups (bytes) per chunk.
    gpc: usize,
    chunks: usize,
    /// Entries per byte, when `d ≤ 3`.
    epb: usize,
    /// Columns per block.
    block: usize,
}

/// Per-thread buffers, reused across the chunks of one call.
#[derive(Default)]
struct Scratch {
    tabs: Vec<[K; 256]>,
    /// The slot of each table in `tabs` (`run_local·classes + class`).
    slots: Vec<usize>,
    /// Per group of the chunk: its first table in `tabs` and how many.
    per_group: Vec<(usize, usize)>,
    acc: Vec<K>,
    tmp: Vec<K>,
    wl: Vec<K>,
}

/// The output tables of [`Leaves::bound_tables`], written from several threads at disjoint
/// indices.
#[derive(Clone, Copy)]
struct SharedOut(*mut K);

// SAFETY: only used to write disjoint indices of one live allocation (see `bound_tables`).
unsafe impl Send for SharedOut {}
unsafe impl Sync for SharedOut {}

impl SharedOut {
    /// # Safety
    /// `m` is within the allocation's capacity and no other thread writes index `m`.
    unsafe fn write(self, m: usize, v: K) {
        unsafe { self.0.add(m).write(v) }
    }
}

fn add3(a: [K; 3], b: [K; 3]) -> [K; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Part B for one run and one block: `q_x += eqB[bh] · Σ_c` of `(eqC[c]·a0)·b0`, `(eqC[c]·a1)·b1`
/// and `(eqC[c]·(a0 + a1))·(b0 + b1)`, from the block's sums (classes 0–3 = `a0, b0, a1, b1`).
/// Five products per column, accumulated unreduced, four columns at a time ([`K4`]: one 512-bit
/// VPCLMULQDQ product does four).
fn part_b(q: &mut [K; 3], eb: K, eqc: &[K], acc: &[K]) {
    let bl = acc.len() / 4;
    let (a0, b0, a1, b1) = (&acc[..bl], &acc[bl..2 * bl], &acc[2 * bl..3 * bl], &acc[3 * bl..4 * bl]);
    let eqc = &eqc[..bl];
    let at = |s: &[K], i: usize| K4::load(s[i..i + 4].try_into().unwrap());
    let n4 = bl - bl % 4;
    let mut w4 = [Wide4::ZERO; 3];
    for ci in (0..n4).step_by(4) {
        let e = at(eqc, ci);
        let (x0, x1) = (e * at(a0, ci), e * at(a1, ci));
        let (y0, y1) = (at(b0, ci), at(b1, ci));
        w4[0] = w4[0].add_mul(x0, y0);
        w4[1] = w4[1].add_mul(x1, y1);
        w4[2] = w4[2].add_mul(x0 + x1, y0 + y1);
    }
    let mut w = [Wide256::ZERO; 3];
    for ci in n4..bl {
        let (x0, x1) = (eqc[ci] * a0[ci], eqc[ci] * a1[ci]);
        w[0] = w[0].add_mul(x0, b0[ci]);
        w[1] = w[1].add_mul(x1, b1[ci]);
        w[2] = w[2].add_mul(x0 + x1, b0[ci] + b1[ci]);
    }
    for ((qx, wx), w4x) in q.iter_mut().zip(w).zip(w4) {
        *qx += eb * (wx.reduce() + w4x.reduce_sum());
    }
}

/// `acc[slot·bl + ci] += tab[bytes[ci]]` for each (table, slot) pair.
fn sweep(bytes: &[u8], tabs: &[[K; 256]], slots: &[usize], acc: &mut [K], bl: usize) {
    match tabs.len() {
        1 => sweep_n::<1>(bytes, tabs, slots, acc, bl),
        2 => sweep_n::<2>(bytes, tabs, slots, acc, bl),
        4 => sweep_n::<4>(bytes, tabs, slots, acc, bl),
        8 => sweep_n::<8>(bytes, tabs, slots, acc, bl),
        p => {
            for q in 0..p {
                sweep_n::<1>(bytes, &tabs[q..q + 1], &slots[q..q + 1], acc, bl);
            }
        }
    }
}

#[inline(always)]
fn sweep_n<const P: usize>(bytes: &[u8], tabs: &[[K; 256]], slots: &[usize], acc: &mut [K], bl: usize) {
    let n = bytes.len();
    let ranges: [std::ops::Range<usize>; P] = std::array::from_fn(|p| slots[p] * bl..slots[p] * bl + n);
    let outs = acc.get_disjoint_mut(ranges).expect("sweep: two tables with one slot");
    let tabs: [&[K; 256]; P] = std::array::from_fn(|p| &tabs[p]);
    for ci in 0..n {
        let b = bytes[ci] as usize;
        for p in 0..P {
            outs[p][ci] += tabs[p][b];
        }
    }
}

impl Leaves {
    fn geo(&self, sp: &Spec) -> Geo {
        assert!(sp.lvl <= self.r1 && sp.e <= sp.lvl, "runs: level");
        assert!(sp.w.len() == 1 << sp.e && sp.cls.len() == 1 << sp.e, "runs: weights");
        let d = self.r1 - sp.lvl;
        let runs = 1usize << (sp.lvl - sp.e);
        let rows_log = sp.e + d;
        let (rpc, gpc) = if rows_log >= 3 { (1, 1usize << (rows_log - 3)) } else { ((1usize << (3 - rows_log)).min(runs), 1) };
        // With ℓ₁ < 8 the one byte holds only 2^lvl entries.
        let epb = if d <= 3 { (8usize >> d).min(1 << sp.lvl) } else { 0 };
        Geo { d, rpc, gpc, chunks: runs / rpc, epb, block: self.cb.l2.min(BLOCK) }
    }

    /// Appends to `tabs` the byte tables of group `grp` (in the chunk whose first run is
    /// `first_run`), one per slot present in the byte, and their slots to `slots`:
    /// `Tb[β] = Σ_{entries t in the slot} w_t · lut[grp][β & mask_t]`. Built field by field
    /// (`2^d` bits per entry): `epb·2^{2^d}` products and about 512 additions per table.
    fn group_tables(&self, sp: &Spec, geo: &Geo, grp: usize, first_run: usize, tabs: &mut Vec<[K; 256]>, slots: &mut Vec<usize>) {
        let width = 1usize << geo.d;
        let nv = 1usize << width;
        let lut = &self.lut[grp];
        let base = slots.len();
        let (mut slot_of, mut wt) = ([0usize; 8], [K::ZERO; 8]);
        for t in 0..geo.epb {
            let b = grp * (8 >> geo.d) + t;
            let (run, s) = (b >> sp.e, b & ((1 << sp.e) - 1));
            slot_of[t] = (run - first_run) * sp.classes + sp.cls[s] as usize;
            wt[t] = sp.w[s];
            if !slots[base..].contains(&slot_of[t]) {
                slots.push(slot_of[t]);
            }
        }
        for si in base..slots.len() {
            let slot = slots[si];
            let mut tab = [K::ZERO; 256];
            let mut size = 1;
            for t in 0..geo.epb {
                let in_slot = slot_of[t] == slot;
                // tab[v·size + low] = tab[low] + f_t(v); v = 0 last, so tab[low] is read first.
                for v in (0..nv).rev() {
                    let add = if in_slot { wt[t] * lut[v << (t * width)] } else { K::ZERO };
                    for low in 0..size {
                        tab[v * size + low] = tab[low] + add;
                    }
                }
                size *= nv;
            }
            for beta in size..256 {
                tab[beta] = tab[beta & (size - 1)];
            }
            tabs.push(tab);
        }
    }

    /// A chunk when `d ≤ 3`: byte tables and sweeps.
    fn chunk_small(&self, sp: &Spec, geo: &Geo, ch: usize, scr: &mut Scratch, sink: &mut dyn FnMut(usize, usize, &[K])) {
        let (g0, first_run, bl) = (ch * geo.gpc, ch * geo.rpc, geo.block);
        let per_run = sp.classes * bl;
        let prebuilt = geo.gpc <= MAX_PREBUILT_GROUPS;
        scr.tabs.clear();
        scr.slots.clear();
        scr.per_group.clear();
        if prebuilt {
            for g in 0..geo.gpc {
                let st = scr.slots.len();
                self.group_tables(sp, geo, g0 + g, first_run, &mut scr.tabs, &mut scr.slots);
                scr.per_group.push((st, scr.slots.len() - st));
            }
        }
        scr.acc.resize(geo.rpc * per_run, K::ZERO);
        for c0 in (0..self.cb.l2).step_by(bl) {
            scr.acc.fill(K::ZERO);
            for g in 0..geo.gpc {
                let (st, cnt) = if prebuilt {
                    scr.per_group[g]
                } else {
                    scr.tabs.clear();
                    scr.slots.clear();
                    self.group_tables(sp, geo, g0 + g, first_run, &mut scr.tabs, &mut scr.slots);
                    (0, scr.slots.len())
                };
                let bytes = &self.cb.group(g0 + g)[c0..c0 + bl];
                sweep(bytes, &scr.tabs[st..st + cnt], &scr.slots[st..st + cnt], &mut scr.acc, bl);
            }
            for rl in 0..geo.rpc {
                sink(first_run + rl, c0, &scr.acc[rl * per_run..(rl + 1) * per_run]);
            }
        }
    }

    /// A chunk (one run) when `d > 3`: each entry is a product of `2^{d−3}` lookups.
    fn chunk_large(&self, sp: &Spec, geo: &Geo, run: usize, scr: &mut Scratch, sink: &mut dyn FnMut(usize, usize, &[K])) {
        let bl = geo.block;
        let gpe = 1usize << (geo.d - 3);
        let es = 1usize << sp.e;
        scr.acc.resize(sp.classes * bl, K::ZERO);
        scr.tmp.resize(bl, K::ZERO);
        scr.wl.resize(256, K::ZERO);
        let Scratch { acc, tmp, wl, .. } = scr;
        let wl: &mut [K; 256] = (&mut wl[..256]).try_into().unwrap();
        for c0 in (0..self.cb.l2).step_by(bl) {
            acc.fill(K::ZERO);
            for s in 0..es {
                let grp0 = (run * es + s) * gpe;
                let w = sp.w[s];
                let first: &[K; 256] = if w == K::ONE {
                    &self.lut[grp0]
                } else {
                    for (o, v) in wl.iter_mut().zip(self.lut[grp0].iter()) {
                        *o = w * *v;
                    }
                    &*wl
                };
                for (t, &b) in tmp.iter_mut().zip(&self.cb.group(grp0)[c0..c0 + bl]) {
                    *t = first[b as usize];
                }
                for g in grp0 + 1..grp0 + gpe {
                    let l = &self.lut[g];
                    for (t, &b) in tmp.iter_mut().zip(&self.cb.group(g)[c0..c0 + bl]) {
                        *t *= l[b as usize];
                    }
                }
                let out = &mut acc[sp.cls[s] as usize * bl..][..bl];
                for (o, t) in out.iter_mut().zip(tmp.iter()) {
                    *o += *t;
                }
            }
            sink(run, c0, acc);
        }
    }

    /// For every run `bh` and block of columns from `c0`, `sink(&mut acc, bh, c0, sums)` with
    /// `sums[cls·bl + ci] = S_cls(bh, c0 + ci)`; the per-thread accumulators are then combined.
    fn run_sums<R: Send>(
        &self,
        sp: &Spec,
        identity: impl Fn() -> R + Sync + Send,
        sink: impl Fn(&mut R, usize, usize, &[K]) + Sync + Send,
        combine: impl Fn(R, R) -> R + Sync + Send,
    ) -> R {
        let geo = self.geo(sp);
        (0..geo.chunks)
            .into_par_iter()
            .fold(
                || (Scratch::default(), identity()),
                |(mut scr, mut r), ch| {
                    let mut f = |run: usize, c0: usize, sums: &[K]| sink(&mut r, run, c0, sums);
                    if geo.d <= 3 {
                        self.chunk_small(sp, &geo, ch, &mut scr, &mut f);
                    } else {
                        self.chunk_large(sp, &geo, ch, &mut scr, &mut f);
                    }
                    (scr, r)
                },
            )
            .map(|(_, r)| r)
            .reduce(&identity, &combine)
    }

    /// Streamed round `j < i` of layer `i` after binding `r` (`pref = Π_{t<j} eq(r_t, α_t)`): the
    /// four coefficients of the round polynomial, `interpolate(stream_round(…))`.
    pub(super) fn round_coeffs(&self, i: usize, j: usize, r2: usize, r: &[K], alpha: &[K], pref: K) -> Vec<K> {
        assert!(j < i && i < self.r1 && r.len() == j, "round_coeffs: j < i");
        let n = i + r2;
        let eq_r = eq_table(r);
        let (eqb, eqc) = (eq_table(&alpha[j + 1..i]), eq_table(&alpha[i..n]));
        let es = 1usize << (j + 2);
        let w: Vec<K> = (0..es).map(|s| eq_r[(s >> 1) & ((1 << j) - 1)]).collect();
        let cls: Vec<u8> = (0..es).map(|s| ((s & 1) | (((s >> (j + 1)) & 1) << 1)) as u8).collect();
        let sp = Spec { lvl: i + 1, e: j + 2, w: &w, cls: &cls, classes: 4 };
        let d = self.r1 - i - 1;
        let q = if j + 2 + d <= 3 {
            self.round_buckets(&sp, &eqb, &eqc)
        } else {
            self.run_sums(&sp, || [K::ZERO; 3], |q, run, c0, sums| part_b(q, eqb[run], &eqc[c0..], sums), add3)
        };
        // h(Z) = pref·(1 + α_j + Z)·q(Z) with q(Z) = q0 + (q0 + q1 + q2)·Z + q2·Z².
        let (q0, q1, q2) = (q[0], q[0] + q[1] + q[2], q[2]);
        let c = pref * (K::ONE + alpha[j]);
        vec![c * q0, c * q1 + pref * q0, c * q2 + pref * q1, pref * q2]
    }

    /// Part E: round sums when a run lies within one byte (`bits ≤ 8` rows per run).
    fn round_buckets(&self, sp: &Spec, eqb: &[K], eqc: &[K]) -> [K; 3] {
        let geo = self.geo(sp);
        let bits = 1usize << (sp.e + geo.d);
        assert!(geo.d <= 3 && geo.gpc == 1 && bits <= 8 && sp.classes == 4, "round_buckets: {geo:?}");
        let nb = 1usize << bits;
        (0..geo.chunks)
            .into_par_iter()
            .fold(
                || (Scratch::default(), [K::ZERO; 3]),
                |(mut scr, mut q), grp| {
                    let first_run = grp * geo.rpc;
                    scr.tabs.clear();
                    scr.slots.clear();
                    self.group_tables(sp, &geo, grp, first_run, &mut scr.tabs, &mut scr.slots);
                    scr.acc.clear();
                    scr.acc.resize(geo.rpc * nb, K::ZERO);
                    let bk = &mut scr.acc;
                    let bytes = self.cb.group(grp);
                    match (geo.rpc, bits) {
                        (1, 8) => {
                            for (&b, e) in bytes.iter().zip(eqc) {
                                bk[b as usize] += *e;
                            }
                        }
                        (2, 4) => {
                            let (lo, hi) = bk.split_at_mut(16);
                            for (&b, e) in bytes.iter().zip(eqc) {
                                lo[(b & 15) as usize] += *e;
                                hi[(b >> 4) as usize] += *e;
                            }
                        }
                        _ => {
                            for (&b, e) in bytes.iter().zip(eqc) {
                                for rl in 0..geo.rpc {
                                    bk[rl * nb + ((b as usize >> (rl * bits)) & (nb - 1))] += *e;
                                }
                            }
                        }
                    }
                    for rl in 0..geo.rpc {
                        let tab: [&[K; 256]; 4] = std::array::from_fn(|cl| {
                            let at = scr.slots.iter().position(|&s| s == rl * 4 + cl).expect("every class in every run");
                            &scr.tabs[at]
                        });
                        let mut w = [Wide256::ZERO; 3];
                        for p in 0..nb {
                            let (e, beta) = (scr.acc[rl * nb + p], p << (rl * bits));
                            let (a0, b0, a1, b1) = (tab[0][beta], tab[1][beta], tab[2][beta], tab[3][beta]);
                            let (x0, x1) = (e * a0, e * a1);
                            w[0] = w[0].add_mul(x0, b0);
                            w[1] = w[1].add_mul(x1, b1);
                            w[2] = w[2].add_mul(x0 + x1, b0 + b1);
                        }
                        let eb = eqb[first_run + rl];
                        for (qx, wx) in q.iter_mut().zip(w) {
                            *qx += eb * wx.reduce();
                        }
                    }
                    (scr, q)
                },
            )
            .map(|(_, q)| q)
            .reduce(|| [K::ZERO; 3], add3)
    }

    /// `bound` after `k ≤ i` streamed rounds (Part D): the values of `bound_direct`,
    /// `Σ_u eq_r[u]·L_{i+1}[odd + 2u + bh·2^{k+1}][c]`, but stored **row-major**, at
    /// `T_odd[c + ℓ₂·bh]` (`bound_direct` has them at `bh + 2^{i−k}·c`). Each run's outputs are
    /// then consecutive, so the writes go in order; in `bound_direct`'s order they would be
    /// `2^{i−k}` elements apart, and cost 6× as much (`bitz-bench writes`). The sum-check binds
    /// the `bh` variables first by pairing rows (`sumcheck::prove_row_rounds_from`).
    pub(super) fn bound_tables(&self, i: usize, k: usize, r2: usize, r: &[K]) -> (Vec<K>, Vec<K>) {
        assert!(k <= i && i < self.r1 && r.len() == k, "bound_tables: k ≤ i");
        let eq_r = eq_table(r);
        let es = 1usize << (k + 1);
        let w: Vec<K> = (0..es).map(|s| eq_r[s >> 1]).collect();
        let cls: Vec<u8> = (0..es).map(|s| (s & 1) as u8).collect();
        let sp = Spec { lvl: i + 1, e: k + 1, w: &w, cls: &cls, classes: 2 };
        let len = 1usize << (i - k + r2);
        let (mut t0, mut t1) = (vec_huge::<K>(len), vec_huge::<K>(len));
        let (o0, o1) = (SharedOut(t0.as_mut_ptr()), SharedOut(t1.as_mut_ptr()));
        self.run_sums(
            &sp,
            || (),
            |_, run, c0, sums| {
                let bl = sums.len() / 2;
                let m0 = (run << r2) + c0;
                for ci in 0..bl {
                    // SAFETY: m0 + ci < 2^{i−k}·ℓ₂ = len ≤ capacity; each (run, column) is in one
                    // chunk and one block, so it is written once, by one thread.
                    unsafe {
                        o0.write(m0 + ci, sums[ci]);
                        o1.write(m0 + ci, sums[bl + ci]);
                    }
                }
            },
            |_, _| (),
        );
        // SAFETY: the runs × columns cover [0, len), and each index was written above.
        unsafe {
            t0.set_len(len);
            t1.set_len(len);
        }
        (t0, t1)
    }

    /// Part F: `(T0, T1)` of every layer `i < top`, none of which streams, row-major as
    /// `bound_tables` stores them. Layer `top − 1`'s come from the bytes (`bound` with `k = 0`);
    /// each lower layer's by pairwise products of rows, `T_odd⁽ⁱ⁾[c + ℓ₂·b] =
    /// T0⁽ⁱ⁺¹⁾[c + ℓ₂·(2b + odd)]·T1⁽ⁱ⁺¹⁾[c + ℓ₂·(2b + odd)]` (both sides are
    /// `L_{i+1}[2b + odd][c]`). `2^{top + r₂ + 1}` elements in all.
    pub(super) fn stored_layers(&self, top: usize, r2: usize) -> Vec<Option<(Vec<K>, Vec<K>)>> {
        let mut out: Vec<Option<(Vec<K>, Vec<K>)>> = (0..top).map(|_| None).collect();
        if top == 0 {
            return out;
        }
        let mut cur = self.bound_tables(top - 1, 0, r2, &[]);
        let l2 = 1usize << r2;
        for i in (0..top - 1).rev() {
            let half = cur.0.len() / 2;
            let next = |odd: usize| -> Vec<K> {
                let mut t = vec_huge(half);
                (0..half)
                    .into_par_iter()
                    .map(|p| {
                        let x = (p & (l2 - 1)) + l2 * (2 * (p >> r2) + odd);
                        cur.0[x] * cur.1[x]
                    })
                    .collect_into_vec(&mut t);
                t
            };
            let lower = (next(0), next(1));
            out[i + 1] = Some(std::mem::replace(&mut cur, lower));
        }
        out[0] = Some(cur);
        out
    }
}
