pub mod inputs;
pub mod prover;
pub mod traits;
pub mod verifier;
pub mod witness_gen;

use model::HighPrecision;
use parse::{
    generalized::HighPrecisionInt,
    mat::{Matrix, MatrixData},
};
use stream::bigvec::BigVec;

#[derive(Debug, Clone, Default)]
pub struct Witness<T: HighPrecision> {
    pub inputs: Vec<(T, String)>,
    pub outputs: Vec<(T, String)>,
    pub random_vars: Vec<(T, String)>,
    pub primary_witness: Vec<(T, String)>,
    pub secondary_witness: Vec<(T, String)>,
    pub secondary_constraints: Vec<(T, String)>,
}

#[allow(clippy::len_without_is_empty)]
impl<T: HighPrecision> Witness<T> {
    pub fn len(&self) -> usize {
        self.inputs.len()
            + self.outputs.len()
            + self.random_vars.len()
            + self.primary_witness.len()
            + self.secondary_witness.len()
            + self.secondary_constraints.len()
    }

    pub fn extend(&mut self, label: &str, value: T, comment: &str) {
        if label == "witness" {
            self.secondary_witness.push((value, comment.to_string()));
        } else if label.contains("primary") {
            self.primary_witness.push((value, comment.to_string()));
        } else if label == "secondary_constraint" {
            self.secondary_constraints
                .push((value, comment.to_string()));
        } else if label.contains("public") {
            self.outputs.push((value, comment.to_string()));
        } else if label == "input" {
            self.inputs.push((value, comment.to_string()));
        } else if label == "random" {
            self.random_vars.push((value, comment.to_string()));
        } else {
            panic!("unknown value label");
        }
    }

    pub fn into_matrix(self) -> (Matrix<T>, Vec<String>) {
        let len = self.len() + 1;
        let mut names = Vec::new();
        let mut values = BigVec::new(len).unwrap();
        let mut index = 1;
        values[0] = T::from_f64(1_f64).unwrap();
        names.push("one".to_string());
        self.inputs.into_iter().for_each(|(v, name)| {
            names.push(name);
            values[index] = v;
            index += 1;
        });
        self.outputs.into_iter().for_each(|(v, name)| {
            names.push(name);
            values[index] = v;
            index += 1;
        });
        self.random_vars.into_iter().for_each(|(v, name)| {
            names.push(name);
            values[index] = v;
            index += 1;
        });
        self.primary_witness.into_iter().for_each(|(v, name)| {
            names.push(name);
            values[index] = v;
            index += 1;
        });
        self.secondary_witness.into_iter().for_each(|(v, name)| {
            names.push(name);
            values[index] = v;
            index += 1;
        });
        self.secondary_constraints
            .into_iter()
            .for_each(|(v, name)| {
                names.push(name);
                values[index] = v;
                index += 1;
            });
        (
            Matrix::new(
                MatrixData::Dense(values),
                1,
                len,
                None,
                "HighPrecision Witness".to_string(),
            ),
            names,
        )
    }

    pub fn to_scaled_primary_matrix<TI: HighPrecisionInt>(&self, scale_factor: T) -> Matrix<TI> {
        let len = self.primary_witness.len();
        let mut values = BigVec::new(len).unwrap();
        // Element-wise, so in parallel (the same function per entry).
        use rayon::prelude::*;
        values
            .as_mut_slice()
            .par_iter_mut()
            .zip(self.primary_witness.par_iter())
            .with_min_len(1 << 12)
            .for_each(|(val, (wit, _))| *val = TI::from_hp(wit.clone() * scale_factor.clone()));
        Matrix::new(
            MatrixData::Dense(values),
            1,
            len,
            None,
            "HighPrecision Primary Witness (for commit)".to_string(),
        )
    }
}
