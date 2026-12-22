// outer polynomial
// The polynomial: (Az(x) * Bz(x) - Cz(x))^2

use crate::{
    FieldElem, FieldMont,
    poly::cmont::{MLE, lagrange_interpolate, lin_batch_eval},
};

#[derive(Clone, Debug)]
pub struct OuterPoly {
    // MLEs
    az: MLE,
    bz: MLE,
    cz: MLE,
    // number of variables
    num_vars: usize,
}

impl OuterPoly {
    // constructor from explicit buffer
    pub fn from_buffers(az: MLE, bz: MLE, cz: MLE) -> Self {
        assert!(az.num_vars() == bz.num_vars());
        assert!(az.num_vars() == cz.num_vars());
        let num_vars = az.num_vars();
        Self {
            az,
            bz,
            cz,
            num_vars,
        }
    }
    pub fn degree(&self) -> usize {
        4
    }
    pub fn num_vars(&self) -> usize {
        self.num_vars
    }
    // as a univariate degree 4 polynomial in outer variable
    // as evaluations at 1, 2, 3, 4 (0 is omitted)
    //
    // In parallel, without a heap vector per index. Field sums are exact and
    // canonical, so any grouping gives the same values; `as_poly_serial` is the reference.
    pub fn as_poly(&self, mont: &FieldMont) -> Vec<FieldElem> {
        use rayon::prelude::*;
        let z = mont.zero();
        let (az, bz, cz) = (self.az.evals.as_slice(), self.bz.evals.as_slice(), self.cz.evals.as_slice());
        let lin = |p0: FieldElem, p1: FieldElem| {
            // lin_batch_eval(p0, p1, 4): p(1), p(2), p(3), p(4)
            let t = mont.sub(p1, p0);
            let e1 = mont.add(p1, t);
            let e2 = mont.add(e1, t);
            [p1, e1, e2, mont.add(e2, t)]
        };
        let res = (0..az.len() / 2)
            .into_par_iter()
            .with_min_len(1 << 12)
            .fold(
                || [z; 4],
                |mut res, i| {
                    let (a0, a1, b0, b1, c0, c1) = (az[2 * i], az[2 * i + 1], bz[2 * i], bz[2 * i + 1], cz[2 * i], cz[2 * i + 1]);
                    if a0 == z && a1 == z && b0 == z && b1 == z && c0 == z && c1 == z {
                        return res;
                    }
                    let (av, bv, cv) = (lin(a0, a1), lin(b0, b1), lin(c0, c1));
                    for j in 0..4 {
                        let s = mont.sub(mont.mul(av[j], bv[j]), cv[j]);
                        res[j] = mont.add(res[j], mont.sqr(s));
                    }
                    res
                },
            )
            .reduce(|| [z; 4], |a, b| std::array::from_fn(|j| mont.add(a[j], b[j])));
        res.to_vec()
    }
    /// The artifact's original `as_poly` (the reference for the parallel one).
    pub fn as_poly_serial(&self, mont: &FieldMont) -> Vec<FieldElem> {
        let mut res = vec![mont.zero(); 4];
        for i in 0..self.az.evals.len() / 2 {
            // if all evaluations are zero, skip
            if self.az.evals[2 * i] == mont.zero()
                && self.az.evals[2 * i + 1] == mont.zero()
                && self.bz.evals[2 * i] == mont.zero()
                && self.bz.evals[2 * i + 1] == mont.zero()
                && self.cz.evals[2 * i] == mont.zero()
                && self.cz.evals[2 * i + 1] == mont.zero()
            {
                continue;
            }
            // get evaluations of MLEs at 0 through 4
            let az_vals = lin_batch_eval(self.az.evals[2 * i], self.az.evals[2 * i + 1], 4, mont);
            let bz_vals = lin_batch_eval(self.bz.evals[2 * i], self.bz.evals[2 * i + 1], 4, mont);
            let cz_vals = lin_batch_eval(self.cz.evals[2 * i], self.cz.evals[2 * i + 1], 4, mont);
            // combine evaluations
            for j in 0..4 {
                // poly[i] = (az_vals[i] * bz_vals[i] - cz_vals[i])^2
                let d = mont.mul(az_vals[j], bz_vals[j]);
                let s = mont.sub(d, cz_vals[j]);
                res[j] = mont.add(res[j], mont.sqr(s));
            }
        }
        res
    }
    // bind outer variable to the value x (in montgomery form)
    pub fn bind(&mut self, x: FieldElem, mont: &FieldMont) {
        // assert there is a variable to bind
        assert!(self.num_vars > 0);
        // bind each of the MLEs
        self.az.bind(x, mont);
        self.bz.bind(x, mont);
        self.cz.bind(x, mont);
        // decrement number of variables
        self.num_vars -= 1;
    }
    // returns az, bz, cz at random point at the end of the protocol
    pub fn final_evals(&self) -> Vec<FieldElem> {
        // assert there are no variables to bind
        assert!(self.num_vars == 0);
        vec![self.az.evals[0], self.bz.evals[0], self.cz.evals[0]]
    }
    // check final evals
    pub fn check_final_evals(
        mont: &FieldMont,
        p: &[FieldElem],
        r: FieldElem,
        _aux: &[FieldElem],
        evals: &[FieldElem],
    ) -> Result<(), String> {
        // check that p(r) = (evals[0] * evals[1] - evals[2])^2
        let actual = mont.sqr(mont.sub(mont.mul(evals[0], evals[1]), evals[2]));
        let expected = lagrange_interpolate(p, r, mont);
        if actual == expected {
            Ok(())
        } else {
            Err(format!(
                "Final evaluations did not match: expected {:?}, got {:?}",
                expected, actual
            ))
        }
    }
}
