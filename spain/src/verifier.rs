use std::ops::Range;

use ff::{FieldElem, FieldMont};
use parse::mat::{Matrix, MatrixData};

use crate::inputs::R1CSMatrices;

pub fn remap_ranges(ranges: &[Range<usize>]) -> Vec<Range<usize>> {
    let subrange_len = ranges
        .iter()
        .map(|r| r.len())
        .max()
        .unwrap_or(0)
        .next_power_of_two();

    ranges
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let start = i * subrange_len;
            let end = start + r.len();
            start..end
        })
        .collect::<Vec<_>>()
}

fn smart_mat_eval(
    mont: &FieldMont,
    mat: &Matrix<FieldElem>,
    r_row_tbl: &[FieldElem],
    r_col_tbl: &[FieldElem],
) -> FieldElem {
    // sum val * eq(r_row, row) * eq(r_col, col)
    match &mat.data() {
        MatrixData::Dense(values) => {
            // compute the evaluation
            let mut res = mont.zero();
            for r in 0..mat.height() {
                for c in 0..mat.width() {
                    res = mont.add(
                        res,
                        mont.mul(
                            values[r * mat.width() + c],
                            mont.mul(r_row_tbl[r], r_col_tbl[c]),
                        ),
                    );
                }
            }
            res
        }
        MatrixData::COO(entries) => {
            // compute the evaluation; In parallel (field sums are exact and
            // canonical, so the grouping does not change the value)
            use rayon::prelude::*;
            entries
                .as_slice()
                .par_iter()
                .with_min_len(1 << 14)
                .fold(
                    || mont.zero(),
                    |res, (r, c, v)| mont.add(res, mont.mul(*v, mont.mul(r_row_tbl[*r], r_col_tbl[*c]))),
                )
                .reduce(|| mont.zero(), |a, b| mont.add(a, b))
        }
    }
}

fn build_compressed_eval_tbl(
    mont: &FieldMont,
    r: &[FieldElem],
    ranges: &[Range<usize>],
) -> Vec<FieldElem> {
    // build eval table for r
    let tbl = build_eval_tbl(mont, r);
    // compress it according to ranges
    let mut new_evals = Vec::with_capacity(ranges.iter().map(|r| r.len()).sum::<usize>());
    for range in ranges.iter() {
        for i in range.clone() {
            new_evals.push(tbl[i]);
        }
    }
    // return the compressed evals
    new_evals
}

fn build_eval_tbl(mont: &FieldMont, r: &[FieldElem]) -> Vec<FieldElem> {
    let n = r.len();
    let final_len = 1usize << n;
    let mut tbl = vec![mont.zero(); final_len];

    tbl[0] = mont.one();
    let mut cur_len = 1;

    // Each doubling step from a copy of the current prefix, in parallel; the same
    // products as the in-place loop.
    use rayon::prelude::*;
    for &ri in r.iter().rev() {
        let one = mont.one();
        let omr = mont.sub(one, ri); // 1 - ri

        let prev: Vec<FieldElem> = tbl[..cur_len].to_vec();
        tbl[..2 * cur_len]
            .par_chunks_mut(2)
            .zip(prev.par_iter())
            .with_min_len(1 << 12)
            .for_each(|(o, &t)| {
                o[0] = mont.mul(t, omr); // t * (1 - ri)
                o[1] = mont.mul(t, ri); // t * ri
            });

        cur_len <<= 1;
    }

    tbl
}

// Verifier uses "smart" mat evaluation to compute eval points specified by row and column challenges of A/B/C matrices
pub fn smart_r1cs_eval(
    mont: &FieldMont,
    tensors_mont: &R1CSMatrices<FieldElem>,
    r_row: &[FieldElem],
    r_col: &[FieldElem],
    ranges: &[Range<usize>],
) -> (FieldElem, FieldElem, FieldElem) {
    let sp = model::timing::span("fin/1/tables");
    let r_row_tbl = build_eval_tbl(mont, r_row);
    let r_col_tbl = build_compressed_eval_tbl(mont, r_col, &remap_ranges(ranges));
    drop(sp);
    let _sp = model::timing::span("fin/1/evals");
    let a_eval = smart_mat_eval(mont, &tensors_mont.a, &r_row_tbl, &r_col_tbl);
    let b_eval = smart_mat_eval(mont, &tensors_mont.b, &r_row_tbl, &r_col_tbl);
    let c_eval = smart_mat_eval(mont, &tensors_mont.c, &r_row_tbl, &r_col_tbl);
    (a_eval, b_eval, c_eval)
}

#[cfg(test)]
mod b5_tests {
    //! The parallel table and evaluation against straightforward serial code.
    use super::*;
    use stream::bigvec::BigVec;

    #[test]
    fn eval_table_and_smart_eval_match_serial_code() {
        let mont = FieldMont::new((1u128 << 127) - 1);
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let r: Vec<FieldElem> = (0..15).map(|_| mont.to_mont(rnd() as u128)).collect();
        // The artifact's in-place doubling, as it was.
        let mut want = vec![mont.zero(); 1 << r.len()];
        want[0] = mont.one();
        let mut cur = 1;
        for &ri in r.iter().rev() {
            let omr = mont.sub(mont.one(), ri);
            for j in (0..cur).rev() {
                let t = want[j];
                want[2 * j] = mont.mul(t, omr);
                want[2 * j + 1] = mont.mul(t, ri);
            }
            cur <<= 1;
        }
        let tbl = build_eval_tbl(&mont, &r);
        assert_eq!(tbl, want);
        // smart_mat_eval on a COO matrix against the serial sum.
        let (h, w) = (1usize << 15, 1usize << 15);
        let entries: Vec<(usize, usize, FieldElem)> =
            (0..200_000).map(|_| ((rnd() as usize) % h, (rnd() as usize) % w, mont.to_mont(rnd() as u128))).collect();
        let mut serial = mont.zero();
        for (r_, c, v) in &entries {
            serial = mont.add(serial, mont.mul(*v, mont.mul(tbl[*r_], tbl[*c])));
        }
        let m = Matrix::new(MatrixData::COO(BigVec::from_vec(entries)), w, h, None, "t".into());
        assert_eq!(smart_mat_eval(&mont, &m, &tbl, &tbl), serial);
    }
}
