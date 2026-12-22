//! Differential tests: every block computation against the same instance expanded to explicit
//! entries and run through the artifact's own routines. Small random instances, `M ∈ {1, 2, 3, 4}`, unaligned `K`, `N`.

use super::*;
use crate::exact;
use crate::field::small;
use parse::mat::{Matrix, MatrixData};
use spain::traits::MatrixIntOps;
use spain::verifier::smart_r1cs_eval;

struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn small(&mut self, bound: i128) -> i128 {
        (self.u64() % (2 * bound as u64 + 1)) as i128 - bound
    }
}

const D_BITS: u32 = 8;

fn mont() -> FieldMont {
    FieldMont::new((1u128 << 127) - 1) // a Mersenne prime
}

struct Inst {
    l: Layout,
    mats: R1CSMatrices<i128>,
    blocks: Vec<Block>,
    z: Vec<i128>,
}

/// Explicit rows first, then the blocks' row windows (aligned, with gaps); witness windows
/// aligned, with filler between them; random explicit entries outside the block rows.
fn instance(rng: &mut Rng, shapes: &[(usize, usize, usize)]) -> Inst {
    let d = 1i128 << D_BITS;
    let pub_len = 3;
    let (mut row, mut woff) = (5usize, 3usize);
    let mut specs = Vec::new();
    for &(m, k, n) in shapes {
        let mp = m.next_power_of_two();
        row = row.next_multiple_of(mp) + mp; // a gap of empty rows
        woff = woff.next_multiple_of(mp) + 1; // misalign, then realign below
        woff = woff.next_multiple_of(mp);
        let a_off = woff;
        woff += k * mp;
        let c_off = woff;
        woff += n * mp + 2;
        specs.push((m, mp, k, n, row, a_off, c_off));
        row += n * mp;
    }
    let m_rows = row + 4;
    let wit_len = woff + 3;
    let n_cols = pub_len + wit_len;
    let k_w = pub_len.max(wit_len).next_power_of_two().trailing_zeros() as usize;
    let l = Layout {
        m: m_rows,
        n: n_cols,
        pub_len,
        wit_len,
        k_w,
        s: m_rows.next_power_of_two().trailing_zeros() as usize,
        k: k_w + 1,
    };
    let blocks: Vec<Block> = specs
        .iter()
        .enumerate()
        .map(|(bi, &(m, mp, k, n, r0, a_off, c_off))| {
            let w: Vec<i128> = (0..k * n).map(|_| rng.small(1000)).collect();
            Block {
                name: format!("b{bi}"),
                r0,
                a_mle: l.n_w() + a_off,
                c_mle: l.n_w() + c_off,
                a_col: pub_len + a_off,
                c_col: pub_len + c_off,
                m,
                mp,
                k,
                n,
                w_digest: weights_digest(k, n, &w),
                w,
            }
        })
        .collect();
    let mut owned = vec![false; m_rows];
    for b in &blocks {
        for j in 0..b.n {
            for i in 0..b.m {
                owned[b.row(i, j)] = true;
            }
        }
    }
    let coo = |rng: &mut Rng| {
        let mut v = Vec::new();
        for r in (0..m_rows).filter(|r| !owned[*r]) {
            for _ in 0..3 {
                v.push((r, (rng.u64() as usize) % n_cols, rng.small(1 << 20)));
            }
        }
        Matrix::new(MatrixData::COO(BigVec::from_vec(v)), n_cols, m_rows, None, String::new())
    };
    let mats = R1CSMatrices { a: coo(rng), b: coo(rng), c: coo(rng) };
    let mut z: Vec<i128> = (0..n_cols).map(|_| rng.small(1 << 30)).collect();
    z[0] = d;
    Inst { l, mats, blocks, z }
}

fn z_matrix(inst: &Inst) -> Matrix<i128> {
    let mut zm = Matrix::new(
        MatrixData::Dense(BigVec::from_vec(inst.z.clone())),
        1,
        inst.z.len(),
        None,
        String::new(),
    );
    zm.set_ranges(&inst.l.ranges());
    zm
}

fn to_mont(mats: &R1CSMatrices<i128>, d_inv: FieldElem, m: &FieldMont) -> R1CSMatrices<FieldElem> {
    R1CSMatrices { a: mats.a.rat_to_mont(d_inv, m), b: mats.b.rat_to_mont(d_inv, m), c: mats.c.rat_to_mont(d_inv, m) }
}

fn dense(mm: &Matrix<FieldElem>) -> Vec<FieldElem> {
    mm.as_dense_vector().iter().copied().collect()
}

const SHAPES: &[&[(usize, usize, usize)]] = &[&[(1, 5, 7)], &[(2, 3, 9), (4, 6, 5)], &[(3, 7, 4), (1, 2, 2)]];

#[test]
fn eq_range_matches_pointwise() {
    let m = mont();
    let mut rng = Rng(11);
    let x: Vec<FieldElem> = (0..10).map(|_| m.to_mont(rng.u64() as u128)).collect();
    for _ in 0..300 {
        let len = 1 + (rng.u64() % 300) as usize;
        let base = rng.u64() % (1024 - len as u64);
        let v = eq_range(&m, &x, base, len);
        assert_eq!(v.len(), len);
        for (t, val) in v.iter().enumerate() {
            assert_eq!(*val, eq_at(&m, &x, base + t as u64), "base {base} len {len} t {t}");
        }
    }
}

#[test]
fn evaluation_equals_explicit() {
    let m = mont();
    let mut rng = Rng(12);
    for shapes in SHAPES {
        let inst = instance(&mut rng, shapes);
        let d_inv = m.inv(small(&m, 1 << D_BITS));
        let expanded = expand(&inst.blocks, &inst.mats, D_BITS);
        check_exclusivity(&inst.blocks, &inst.mats).unwrap();
        assert!(check_exclusivity(&inst.blocks, &expanded).is_err());
        let (me, mx) = (to_mont(&expanded, d_inv, &m), to_mont(&inst.mats, d_inv, &m));
        for _ in 0..5 {
            let alpha: Vec<_> = (0..inst.l.s).map(|_| m.to_mont(rng.u64() as u128)).collect();
            let beta: Vec<_> = (0..inst.l.k).map(|_| m.to_mont(rng.u64() as u128)).collect();
            let want = smart_r1cs_eval(&m, &me, &alpha, &beta, &inst.l.ranges());
            let (xa, xb, xc) = smart_r1cs_eval(&m, &mx, &alpha, &beta, &inst.l.ranges());
            let (ba, bb, bc) = eval_blocks(&m, &inst.blocks, &alpha, &beta, d_inv);
            assert_eq!(want, (m.add(xa, ba), m.add(xb, bb), m.add(xc, bc)), "shapes {shapes:?}");
        }
    }
}

#[test]
fn exact_s_equals_explicit() {
    let mut rng = Rng(13);
    for shapes in SHAPES {
        let inst = instance(&mut rng, shapes);
        let expanded = expand(&inst.blocks, &inst.mats, D_BITS);
        let want = exact::exact_s(&expanded, &inst.z, D_BITS).unwrap();
        let mut az = exact::mat_vec(&inst.mats.a, &inst.z).unwrap();
        let mut bz = exact::mat_vec(&inst.mats.b, &inst.z).unwrap();
        let mut cz = exact::mat_vec(&inst.mats.c, &inst.z).unwrap();
        let prods: Vec<_> = inst.blocks.iter().map(|b| exact_products(b, &inst.z)).collect();
        fill_exact_rows(&inst.blocks, &prods, &inst.z, D_BITS, [&mut az, &mut bz, &mut cz]).unwrap();
        assert_eq!(exact::s_from_rows(&az, &bz, &cz, D_BITS), want);
        assert!(want > 0);
    }
}

#[test]
fn sumcheck_inputs_equal_explicit() {
    let m = mont();
    let mut rng = Rng(14);
    for shapes in SHAPES {
        let inst = instance(&mut rng, shapes);
        let d_inv = m.inv(small(&m, 1 << D_BITS));
        let expanded = expand(&inst.blocks, &inst.mats, D_BITS);
        let (me, mx) = (to_mont(&expanded, d_inv, &m), to_mont(&inst.mats, d_inv, &m));
        let zm = z_matrix(&inst).rat_to_mont(d_inv, &m);
        let z_mont = dense(&zm);

        // First sum-check: rows of (Az, Bz, Cz).
        let prods: Vec<_> = inst.blocks.iter().map(|b| exact_products(b, &inst.z)).collect();
        let mut rows = [mx.a.mont_mul(&zm, &m), mx.b.mont_mul(&zm, &m), mx.c.mont_mul(&zm, &m)];
        {
            let [ra, rb, rc] = &mut rows;
            let vs = [ra, rb, rc].map(|r| match r.mut_data() {
                MatrixData::Dense(v) => v,
                _ => unreachable!(),
            });
            add_outer_rows(&m, &inst.blocks, &prods, &z_mont, d_inv, vs);
        }
        for (got, mm) in rows.iter().zip([&me.a, &me.b, &me.c]) {
            assert_eq!(dense(got), dense(&mm.mont_mul(&zm, &m)), "rows, shapes {shapes:?}");
        }

        // Second sum-check: columns of cx1·M.
        let alpha: Vec<_> = (0..inst.l.s).map(|_| m.to_mont(rng.u64() as u128)).collect();
        let cx1 = Matrix::<FieldElem>::trunc_kronecker_prod(&alpha, inst.l.m, false, &m);
        for (r, v) in row_eq_samples(&m, &inst.blocks, &alpha) {
            assert_eq!(cx1.as_dense_vector()[r], v, "row table convention");
        }
        let mut cols = [cx1.mont_mul(&mx.a, &m), cx1.mont_mul(&mx.b, &m), cx1.mont_mul(&mx.c, &m)];
        {
            let [ca, cb, cc] = &mut cols;
            let vs = [ca, cb, cc].map(|c| match c.mut_data() {
                MatrixData::Dense(v) => v,
                _ => unreachable!(),
            });
            add_inner_columns(&m, &inst.blocks, &alpha, d_inv, vs);
        }
        for (got, mm) in cols.iter().zip([&me.a, &me.b, &me.c]) {
            assert_eq!(dense(got), dense(&cx1.mont_mul(mm, &m)), "columns, shapes {shapes:?}");
        }
    }
}

#[test]
fn descriptor_digest_is_order_and_content_sensitive() {
    let mut rng = Rng(15);
    let inst = instance(&mut rng, SHAPES[1]);
    let base = descriptors_bytes(&inst.blocks);
    assert_eq!(&base[..8], &2u64.to_le_bytes());
    let mut b2 = inst.blocks.clone();
    b2[1].w[0] += 1;
    b2[1].w_digest = weights_digest(b2[1].k, b2[1].n, &b2[1].w);
    assert_ne!(descriptors_bytes(&b2), base);
    let mut b3 = inst.blocks.clone();
    b3[0].r0 += b3[0].mp;
    assert_ne!(descriptors_bytes(&b3), base);
}
