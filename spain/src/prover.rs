use crate::{
    inputs::{Metadata, R1CSMatrices},
    traits::R1CSInstance,
};
use model::HighPrecision;
use parse::{generalized::HighPrecisionInt, mat::Matrix};

/// Loads the matrices of an export and computes its witness.
pub struct ProverState<T, P, E>
where
    T: HighPrecisionInt,
    P: HighPrecision,
    E: R1CSInstance<P, T>,
{
    pub scale_factor: P,
    pub batch_size: usize,
    pub metadata: Metadata,
    pub r1cs_matrices_int: Option<R1CSMatrices<T>>,
    pub wit_exec: E,
    pub witness: Option<Matrix<T>>,
    pub randomness: Option<Vec<P>>,
}

impl<T, P, E> ProverState<T, P, E>
where
    T: HighPrecisionInt,
    P: HighPrecision,
    E: R1CSInstance<P, T>,
{
    pub fn new(wit_exec: E, scale_factor: P, metadata: Metadata, batch_size: usize) -> Self {
        let (matrices, _) = wit_exec.get_matrices(scale_factor.clone(), None);
        Self {
            scale_factor,
            batch_size,
            metadata,
            r1cs_matrices_int: Some(matrices),
            wit_exec,
            witness: None,
            randomness: None,
        }
    }

    pub fn compute_commit_witness(&mut self) {
        self.witness = Some(
            self.wit_exec
                .compute_commit_witness(self.scale_factor.clone(), self.batch_size),
        );
    }

    pub fn set_randomness(&mut self, randomness: Vec<u64>) {
        let randomness = randomness
            .into_iter()
            .map(|v| P::from_f64(f64::from_bits(v)).unwrap())
            .collect::<Vec<_>>();
        self.randomness = Some(randomness);
    }

    pub fn compute_full_witness(&mut self) {
        let witness = self.wit_exec.compute_full_witness(
            &self.metadata,
            self.randomness.to_owned().unwrap(),
            self.scale_factor.clone(),
        );
        self.witness = Some(witness);
    }
}

pub fn scale_factor<P: HighPrecision>(scale_factor_bits: usize) -> P {
    P::from_i128(2_i128.pow(scale_factor_bits as u32)).unwrap()
}
