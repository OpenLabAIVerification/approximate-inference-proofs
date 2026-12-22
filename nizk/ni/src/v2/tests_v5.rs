//! Tests of the hot paths: each hot path of [`super::fast`] against the reference it replaces, on random inputs
//! whose sizes are not powers of two, and the hand-built instance proved with and without
//! the hot paths: the same proof bytes.

use ff::{FieldElem as Fe, FieldMont};
use transcript::Transcript;

use super::fast;
use super::instance::Csr;
use super::place::*;
use super::prod::*;
use super::prover::Knobs;
use super::sumcheck::{self, ProdPoly, eq_prefix};
use super::tests_v3::{Opts, run3, toy3};
use super::verifier::{eval_matrices, verify};
use crate::blocks::eq_at;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn fe(&mut self, m: &FieldMont) -> Fe {
        m.to_mont(((self.next() as u128) << 64 | self.next() as u128) % m.modulus())
    }
    fn fes(&mut self, m: &FieldMont, n: usize) -> Vec<Fe> {
        (0..n).map(|_| self.fe(m)).collect()
    }
    /// A signed integer of at most `bits` bits.
    fn int(&mut self, bits: u32) -> i128 {
        let v = ((self.next() as u128) << 64 | self.next() as u128) >> (128 - bits.min(127));
        if self.below(2) == 0 { v as i128 } else { -(v as i128) }
    }
}

fn mont() -> FieldMont {
    FieldMont::new(Transcript::new(b"q", &[9; 32]).challenge_prime_p("q"))
}

fn ceil_log2(x: u64) -> u32 {
    if x <= 1 { 0 } else { 64 - (x - 1).leading_zeros() }
}

/// A random placement of an `rows × cols` matrix in up to three pieces (as `tests_v3.rs` makes
/// them), with `inner` forced if asked. Returns the placement and the end of its range.
fn random_placement(rng: &mut Rng, rows: u64, cols: u64, inner: Option<Inner>) -> (Placement, u64) {
    let parts = 1 + rng.below(3);
    let split_rows = rng.below(2) == 0;
    let total = if split_rows { rows } else { cols };
    let mut cuts: Vec<u64> = (0..parts.min(total) - 1).map(|_| 1 + rng.below(total.max(2) - 1)).collect();
    cuts.push(0);
    cuts.push(total);
    cuts.sort_unstable();
    cuts.dedup();
    let mut cursor = rng.below(20);
    let mut pieces = Vec::new();
    for w in cuts.windows(2) {
        let (i0, i1, j0, j1) = if split_rows { (w[0], w[1], 0, cols) } else { (0, rows, w[0], w[1]) };
        let inner = inner.unwrap_or(if rng.below(2) == 0 { Inner::Row } else { Inner::Col });
        let (inn, out) = match inner {
            Inner::Row => (i1 - i0, j1 - j0),
            Inner::Col => (j1 - j0, i1 - i0),
        };
        let a = ceil_log2(inn) + rng.below(2) as u32;
        let base = cursor.div_ceil(1 << a) + rng.below(3);
        pieces.push(Piece { i0, i1, j0, j1, inner, a, base });
        cursor = (base + out) << a;
    }
    (Placement::new(pieces), cursor)
}

/// H1. `SegProdPoly` against the dense `ProdPoly` on `(T, z)`: tables whose length is not a power
/// of two, `T` zero on random segments (and on random single entries), `z` with zero runs, every
/// segment size from 1 to more than the number of variables. The same round polynomials,
/// challenges, reduced claim and finals.
#[test]
fn seg_prod_poly_equals_the_dense_prod_poly() {
    let m = mont();
    let q = m.modulus();
    let mut rng = Rng(0x6a09e667f3bcc908);
    let mut cases = 0;
    for case in 0..300u64 {
        let k = 1 + rng.below(12) as usize;
        let len_t = 1 + rng.below(1 << k) as usize;
        let len_z = 1 + rng.below(1 << k) as usize;
        let seg = rng.below(k as u64 + 3) as usize;
        let w = 1usize << seg.min(k);
        let mut t = rng.fes(&m, len_t);
        let mut z = rng.fes(&m, len_z);
        // Kill whole segments of T (most of them), and runs of z.
        for s in 0..len_t.div_ceil(w) {
            if rng.below(4) != 0 {
                for x in t.iter_mut().skip(s * w).take(w) {
                    *x = m.zero();
                }
            }
        }
        for x in t.iter_mut() {
            if rng.below(5) == 0 {
                *x = m.zero();
            }
        }
        let zs = rng.below(len_z as u64) as usize;
        for x in z.iter_mut().skip(zs).take(rng.below(len_z as u64) as usize) {
            *x = m.zero();
        }
        let claim = t.iter().zip(&z).fold(m.zero(), |s, (a, b)| m.add(s, m.mul(*a, *b)));
        let mut tr1 = Transcript::new(b"t5", &[case as u8; 32]);
        let mut tr2 = tr1.clone();
        let mut dense = ProdPoly::new(vec![(t.clone(), z.clone())], k);
        let (p1, r1, c1) = sumcheck::prove(&mut dense, &m, q, &mut tr1, "ior/sc2", claim);
        let mut seg_p = fast::SegProdPoly::new(&m, t, z, k, seg);
        let (p2, r2, c2) = sumcheck::prove(&mut seg_p, &m, q, &mut tr2, "ior/sc2", claim);
        assert_eq!((&p1, &r1, c1), (&p2, &r2, c2), "case {case}: k = {k}, segments of 2^{seg}");
        assert_eq!(dense.finals(&m)[0], seg_p.finals(&m), "case {case}: finals");
        assert_eq!(tr1.challenge_fq("after", q), tr2.challenge_fq("after", q));
        cases += 1;
    }
    println!("V5 H1: SegProdPoly = ProdPoly on {cases} random tables");
}

/// H4. `fast::eval_matrices` against the reference on the hand-built instance (both forms), and
/// `eval_matrix_split` against the definition `Σ_r eq(α, r)·Σ_c a_rc·eq(β, c)` on random sparse
/// matrices.
#[test]
fn split_eval_matrices_equal_the_reference() {
    let m = mont();
    let mut rng = Rng(0xbb67ae8584caa73b);
    for o in [Opts::default(), a6()] {
        let t = toy3(o);
        for _ in 0..20 {
            let (alpha, beta) = (rng.fes(&m, t.inst.s), rng.fes(&m, t.inst.layout.k));
            assert_eq!(fast::eval_matrices(&m, &t.inst, &alpha, &beta), eval_matrices(&m, &t.inst, &alpha, &beta));
        }
    }
    for case in 0..200u64 {
        let k = 1 + rng.below(14) as usize;
        let rows = 1 + rng.below(40) as usize;
        let ncol = 1 + rng.below(1 << k);
        let nnz = rng.below(120) as usize;
        let e: Vec<(u32, u32, i128)> = (0..nnz).map(|_| (rng.below(rows as u64) as u32, rng.below(ncol) as u32, rng.int(96))).collect();
        let mat = Csr::from_entries(rows, e).unwrap();
        let s = ceil_log2(rows as u64).max(1) as usize;
        let (alpha, beta) = (rng.fes(&m, s), rng.fes(&m, k));
        let ea = eq_prefix(&m, &alpha, rows);
        let h = k / 2;
        let lo = eq_prefix(&m, &beta[..h], 1 << h);
        let hi = eq_prefix(&m, &beta[h..], (ncol as usize).div_ceil(1 << h));
        let got = fast::eval_matrix_split(&m, &mat, &ea, &lo, &hi, h as u32);
        let mut want = m.zero();
        for r in 0..rows {
            let (cols, vals) = mat.row(r);
            for (c, v) in cols.iter().zip(vals) {
                want = m.add(want, m.mul(m.mul(ea[r], m.from_i128(*v)), eq_at(&m, &beta, *c as u64)));
            }
        }
        assert_eq!(got, want, "case {case}");
    }
}

/// H3. `fast::right_reduce` against the reference `place::right_reduce`, with pieces of both kinds
/// (the storage-order path is the `inner = row` piece with no support), with and without `tril`.
#[test]
fn fast_right_reduce_equals_the_reference() {
    let m = mont();
    let mut rng = Rng(0x3c6ef372fe94f82b);
    for case in 0..400u64 {
        let (rows, cols) = (1 + rng.below(2100), 1 + rng.below(9));
        let force = match rng.below(3) {
            0 => Some(Inner::Row),
            1 => Some(Inner::Col),
            _ => None,
        };
        let (pl, end) = random_placement(&mut rng, rows, cols, force);
        let support = if rng.below(3) == 0 { Some(Support::Tril(rng.below(cols + 1) as i64 - 1)).filter(|s| s.check(rows, cols).is_ok()) } else { None };
        let cut = rng.below(3) as usize;
        let vals = rng.fes(&m, (end as usize).saturating_sub(cut));
        let y = rng.fes(&m, cols as usize);
        assert_eq!(fast::right_reduce(&m, &pl, support, rows, cols, &vals, &y), right_reduce(&m, &pl, support, rows, cols, &vals, &y), "case {case}");
    }
}

/// H2. `fast::exact_products` against the reference `prod::exact_products`: random blocks `X (W) ·
/// W (Θ)` with placements of both kinds, sizes that are not powers of two, entries small enough
/// for the `i128` path and large enough to force the reference's 256-bit arithmetic; and every
/// block of the hand-built instance (a W·W block with a support, the public one-hot blocks).
#[test]
fn fast_exact_products_equal_the_reference() {
    let mut rng = Rng(0xa54ff53a5f1d36f1);
    let base = toy3(Opts::default());
    let (mut n_i128, mut n_ref) = (0usize, 0usize);
    for case in 0..200u64 {
        let mut inst = base.inst.clone();
        inst.prod.clear();
        let nb = 1 + rng.below(3);
        let mut wcur = 0u64;
        let mut tcur = 0u64;
        let mut blocks = vec![];
        for _ in 0..nb {
            let (mm, kk, nn) = (1 + rng.below(5), 1 + rng.below(70), 1 + rng.below(600));
            let (mut pl, el) = random_placement(&mut rng, mm, kk, None);
            let (mut pr, er) = random_placement(&mut rng, kk, nn, None);
            // Shift the placements past the previous blocks' (the values are only read).
            for p in pl.pieces.iter_mut() {
                p.base += wcur.div_ceil(1 << p.a);
            }
            for p in pr.pieces.iter_mut() {
                p.base += tcur.div_ceil(1 << p.a);
            }
            wcur += el + (1 << 12);
            tcur += er + (1 << 12);
            let support = if rng.below(4) == 0 { Some(Support::Tril(rng.below(kk) as i64)).filter(|s| s.check(mm, kk).is_ok()) } else { None };
            blocks.push(ProdBlock {
                m: mm,
                k: kk,
                n: nn,
                left: Factor::Committed { oracle: bitz::typed::Oracle::W, place: pl, support, param: None },
                right: Factor::Committed { oracle: bitz::typed::Oracle::Theta, place: pr, support: None, param: None },
                block: Piece::whole(mm, nn, Inner::Row, ceil_log2(mm), 0),
            });
        }
        inst.prod = blocks;
        // Entry sizes: x of bx bits, t of tb bits; the i128 path needs bx + tb + ⌈log K⌉ ≤ 126.
        let bx = [20, 60, 71, 87, 100][rng.below(5) as usize];
        let tb = [8, 38][rng.below(2) as usize];
        let f: Vec<i128> = (0..wcur).map(|_| rng.int(bx)).collect();
        let tv: Vec<i128> = (0..tcur).map(|_| rng.int(tb - 1)).collect();
        let t = |x: u64| tv.get(x as usize).copied().unwrap_or(0);
        let want = exact_products(&inst, &[], &f, &t).unwrap();
        let (got, st) = fast::exact_products(&inst, &[], &f, &t, tb).unwrap();
        assert_eq!((got.y, got.shift), (want.y, want.shift), "case {case}: bx {bx}, tb {tb}");
        n_i128 += st.i128_blocks;
        n_ref += st.reference_blocks;
    }
    assert!(n_i128 > 50 && n_ref > 50, "both paths exercised: {n_i128} in i128, {n_ref} in 256 bits");
    // The hand-built instance's blocks, with its own values.
    for o in [Opts::default(), a6()] {
        let t = toy3(o);
        let ids = token_list(&t.st.prompt_ids, &t.st.reply_ids);
        let tf = |x: u64| t.t.get(x as usize).copied().unwrap_or(0);
        let want = exact_products(&t.inst, &ids, &t.f, &tf).unwrap();
        let (got, _) = fast::exact_products(&t.inst, &ids, &t.f, &tf, 38).unwrap();
        assert_eq!((got.y, got.shift), (want.y, want.shift));
    }
    println!("V5 H2: exact products equal on 200 random instances ({n_i128} blocks in i128, {n_ref} in 256 bits) and on the hand-built instance");
}

/// The hand-built instance proved with the hot paths and with `--reference-paths`: the same proof
/// bytes, both accepted by the verifier in both modes.
#[test]
fn the_hand_built_instance_has_the_same_proof_with_and_without_the_hot_paths() {
    for o in [Opts::default(), a6()] {
        let t = toy3(o);
        fast::set_reference(true);
        let a = run3(&t, &Knobs::default()).unwrap();
        verify(&t.inst, &t.st, &a.proof).unwrap();
        fast::set_reference(false);
        let b = run3(&t, &Knobs::default()).unwrap();
        verify(&t.inst, &t.st, &b.proof).unwrap();
        assert_eq!(a.proof.to_bytes(), b.proof.to_bytes());
        assert_eq!(a.product_digest, b.product_digest);
    }
}

/// The options of the hand-built instance in the a6 form (exact rows on the masked entries).
fn a6() -> Opts {
    let mut o = Opts::default();
    o.a6_rows = true;
    o
}

/// H1, the table. `fast::sc2_table` against the prover's reference loop (the six matrices with
/// `ea[r]·D_c^{−1}·γ^i`, then `add_rounding_to_table`) on the hand-built instance, both forms:
/// equal on every live segment, and zero on every other segment of the dense table.
#[test]
fn the_live_segment_table_equals_the_dense_table() {
    let m = mont();
    let mut rng = Rng(0x1f83d9abfb41bd6b);
    for o in [Opts::default(), a6()] {
        let t = toy3(o);
        let inst = &t.inst;
        for c in [1usize, 2, 3, 5] {
            let alpha = rng.fes(&m, inst.s);
            let gamma = rng.fe(&m);
            let ea = eq_prefix(&m, &alpha, inst.m().max(inst.m_ex()));
            let dc_inv = m.inv(crate::field::pow2(&m, inst.par.grids.f_c));
            let mut dense = vec![m.zero(); inst.col_span];
            let mut coef = dc_inv;
            for mat in inst.matrices() {
                for r in 0..mat.rows {
                    let (cols, vals) = mat.row(r);
                    for (col, a) in cols.iter().zip(vals) {
                        dense[*col as usize] = m.add(dense[*col as usize], m.mul(m.mul(ea[r], coef), m.from_i128(*a)));
                    }
                }
                coef = m.mul(coef, gamma);
            }
            add_rounding_to_table(&m, inst, &ea, gamma, &mut dense);
            let st = fast::sc2_table(&m, inst, None, &ea, gamma, c);
            let w = 1usize << c;
            let mut seen = vec![false; st.nseg];
            for (i, &s) in st.live.iter().enumerate() {
                seen[s] = true;
                for x in 0..w {
                    let want = dense.get(s * w + x).copied().unwrap_or(m.zero());
                    assert_eq!(st.tl[i * w + x], want, "segment {s}, entry {x}, c = {c}");
                }
            }
            for (s, live) in seen.iter().enumerate() {
                if !live {
                    assert!(dense.iter().skip(s * w).take(w).all(|v| *v == m.zero()), "a dead segment {s} with a nonzero entry, c = {c}");
                }
            }
        }
    }
}

/// The claim reductions. `fast::FusedPair` against the `ProdPoly` on random pairs of tables of
/// different lengths (the same rounds, challenges and finals); `fast::reduction_table` against the
/// reference loop (zeros, then `add_to` per claim) on random claim lists: an `eq` claim first
/// (as `first_claims` makes it) or not, then factor claims with and without `tril`.
#[test]
fn the_fused_reduction_equals_the_reference() {
    use super::claims::{Claim, ClaimVec};
    let m = mont();
    let q = m.modulus();
    let mut rng = Rng(0x5be0cd19137e2179);
    for case in 0..300u64 {
        let k = rng.below(13) as usize;
        let (la, lb) = (1 + rng.below(1 << k) as usize, 1 + rng.below(1 << k) as usize);
        let mut a = rng.fes(&m, la);
        let b = rng.fes(&m, lb);
        let zs = rng.below(la as u64) as usize;
        for x in a.iter_mut().skip(zs).take(rng.below(la as u64) as usize) {
            *x = m.zero();
        }
        let claim = a.iter().zip(&b).fold(m.zero(), |s, (x, y)| m.add(s, m.mul(*x, *y)));
        let mut tr1 = Transcript::new(b"t5r", &[case as u8; 32]);
        let mut tr2 = tr1.clone();
        let mut p1 = ProdPoly::new(vec![(a.clone(), b.clone())], k);
        let r1 = sumcheck::prove(&mut p1, &m, q, &mut tr1, "red/theta/sc", claim);
        let mut p2 = fast::FusedPair::new(&m, a, b, k);
        let r2 = sumcheck::prove(&mut p2, &m, q, &mut tr2, "red/theta/sc", claim);
        assert_eq!(r1, r2, "case {case}");
        assert_eq!(p1.finals(&m)[0], p2.finals(&m), "case {case}");
    }
    for case in 0..200u64 {
        let k = 4 + rng.below(9) as usize;
        let len = 1usize << k;
        let mut list = vec![];
        if rng.below(4) != 0 {
            list.push(Claim { vec: ClaimVec::Eq(rng.fes(&m, k)), value: m.zero() });
        }
        for _ in 0..rng.below(5) {
            let (rows, cols) = (1 + rng.below(9), 1 + rng.below(9));
            let (mut pl, end) = random_placement(&mut rng, rows, cols, None);
            if end > len as u64 {
                pl = Placement::one(Piece::whole(rows, cols, Inner::Col, ceil_log2(cols), 0));
                if (rows << ceil_log2(cols)) > len as u64 {
                    continue;
                }
            }
            let support = if rng.below(3) == 0 { Some(Support::Tril(rng.below(cols) as i64 - 1)).filter(|s| s.check(rows, cols).is_ok()) } else { None };
            list.push(Claim { vec: ClaimVec::Factor { place: pl, support, cols, x: rng.fes(&m, rows as usize), y: rng.fes(&m, cols as usize) }, value: m.zero() });
        }
        let phi = rng.fes(&m, list.len());
        let mut want = vec![m.zero(); len];
        for (c, f) in list.iter().zip(&phi) {
            c.vec.add_to(&m, *f, &mut want);
        }
        assert_eq!(fast::reduction_table(&m, &list, &phi, len), want, "case {case}");
    }
}
