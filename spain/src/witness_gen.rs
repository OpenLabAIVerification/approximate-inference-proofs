use crate::{
    Witness,
    inputs::{FromF64Matrix, Metadata, R1CSMatrices, data_file, import_full_r1cs, import_metadata},
    traits::R1CSInstance,
};
use model::{AFloat, HighPrecision, OnnxRunner, Tensor};
use ndarray::ArrayD;
use parse::{
    generalized::{HighPrecisionInt, InjectionInfo},
    mat::Matrix,
};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

#[derive(Clone)]
pub struct OnnxExecutor<P: HighPrecision> {
    pub model: String,
    pub data_dir: PathBuf,
    pub metadata: Metadata,
    pub use_same_input: bool,
    pub partial_witness: Option<Vec<Witness<P>>>,
    pub primary_output: Option<Vec<HashMap<String, ArrayD<P>>>>,
    pub primary_output_order: Option<Vec<String>>,
}

impl<P, T> R1CSInstance<P, T> for OnnxExecutor<P>
where
    P: HighPrecision,
    T: HighPrecisionInt + FromF64Matrix,
{
    // This executor never reads the witness's per-value names (`to_scaled_primary_matrix`
    // and `into_matrix().0` drop them), so it records them empty: one fewer allocation per value.
    fn compute_commit_witness(
        &mut self,
        scale_factor: P,
        batch_size: usize,
        // TODO should add input given from verifier here
    ) -> Matrix<T> {
        // TODO potentially, improve batch witness computing speed by moving batching inside onnx
        self.partial_witness = Some(vec![]);
        self.primary_output = Some(vec![]);
        let mut ret = vec![];
        let mut runner_primary = OnnxRunner::<P>::read(
            data_file(
                &self.data_dir,
                format!("{}/primary_model.onnx", &self.model).as_str(),
            )
            .to_str()
            .unwrap(),
        )
        .unwrap();
        let primary_output_order = runner_primary.get_output_order();
        for _ in 0..batch_size {
            let mut witness = Witness::<P>::default();

            // Honor --use-same-input here, so the
            // prover proves the inputs stored in Z.bin at export time instead of fresh
            // Uniform(0, 10) values (which turn GPT-2's token ids into non-integers).
            let primary_input = if self.use_same_input {
                runner_primary.given_input(get_precomputed_input(
                    &self.data_dir,
                    &self.model,
                    runner_primary.input_vec_len(),
                ))
            } else {
                runner_primary.rand_input()
            };
            let primary_input_order = runner_primary.get_input_order();
            let sp = model::timing::span("wit/run primary");
            let primary_output = runner_primary.run(primary_input.clone());
            drop(sp);
            let sp = model::timing::span("wit/extend primary");
            primary_input_order.iter().for_each(|name| {
                primary_input[name]
                    .data
                    .as_ref()
                    .unwrap()
                    .iter()
                    .for_each(|value| witness.extend("input", value.clone(), ""));
            });
            primary_output_order
                .iter()
                .zip(self.metadata.primary_output_labels.iter())
                .for_each(|(name, label)| {
                    primary_output[name]
                        .iter()
                        .for_each(|value| witness.extend(label, value.clone(), ""));
                });
            drop(sp);
            let sp = model::timing::span("wit/scaled primary");
            ret.push(witness.to_scaled_primary_matrix::<T>(scale_factor.clone()));
            drop(sp);
            self.primary_output.as_mut().unwrap().push(primary_output);
            self.partial_witness.as_mut().unwrap().push(witness);
        }
        self.primary_output_order = Some(primary_output_order);
        Matrix::stack_dense_matrices_horizontally(ret.iter().collect())
    }

    fn get_matrices(
        &self,
        scale_factor: P,
        randomness: Option<&Vec<T>>,
    ) -> (R1CSMatrices<T>, Option<InjectionInfo>) {
        import_full_r1cs(
            &self.data_dir,
            &self.model,
            AFloat(scale_factor.to_rug_float()),
            &self.metadata,
            randomness,
            true,
        )
    }

    fn compute_full_witness(
        &mut self,
        metadata: &Metadata, // TODO: consider remove metadata b/c already in struct
        random_values: Vec<P>,
        scale_factor: P,
    ) -> Matrix<T> {
        let mut partial_witness = self
            .partial_witness
            .take()
            .expect("cannot calculate full witness before primary witness");
        let primary_output = self
            .primary_output
            .take()
            .expect("cannot calculate full witness before primary witness");
        let primary_output_order = self
            .primary_output_order
            .take()
            .expect("cannot calculate full witness before primary witness");
        let mut runner_secondary = OnnxRunner::<P>::read(
            data_file(
                &self.data_dir,
                format!("{}/secondary_model.onnx", &self.model).as_str(),
            )
            .to_str()
            .unwrap(),
        )
        .unwrap();
        for i in 0..partial_witness.len() {
            let mut secondary_input = HashMap::<String, Tensor<P>>::new();
            let randomness_shape = runner_secondary
                .get_randomness_shape()
                .expect("randomness is not part of secondary model input");
            secondary_input.insert(
                "R".to_string(),
                Tensor {
                    name: "R".to_string(),
                    data: Some(
                        ArrayD::from_shape_vec(randomness_shape.clone(), random_values.clone())
                            .unwrap(),
                    ),
                    dim: randomness_shape,
                },
            );
            primary_output_order
                .iter()
                .zip(metadata.primary_output_labels.iter())
                .filter(|(_name, label)| label.contains("second"))
                .enumerate()
                .for_each(|(index, (name, _label))| {
                    secondary_input.insert(
                        format!("Input_{}", index),
                        Tensor {
                            name: format!("Input_{}", index),
                            data: Some(primary_output[i][name].clone()),
                            dim: primary_output[i][name].shape().to_vec(),
                        },
                    );
                });
            let secondary_output_order = runner_secondary.get_output_order();
            let secondary_output = runner_secondary.run(secondary_input.clone());

            secondary_output_order
                .iter()
                .zip(metadata.secondary_output_labels.iter())
                .for_each(|(name, label)| {
                    secondary_output[name]
                        .iter()
                        .for_each(|value| partial_witness[i].extend(label, value.clone(), ""));
                });
            secondary_input["R"]
                .data
                .as_ref()
                .unwrap()
                .iter()
                .for_each(|value| partial_witness[i].extend("random", value.clone(), ""));
        }
        let sp = model::timing::span("wit/into matrix");
        let ret = partial_witness
            .into_iter()
            .map(|v| v.into_matrix().0)
            .collect::<Vec<_>>();
        let mut ret = Matrix::stack_dense_matrices_horizontally(ret.iter().collect());
        ret.set_ranges(&metadata.get_ranges());
        drop(sp);
        let _sp = model::timing::span("wit/from hp");
        Matrix::from_hp(&ret, scale_factor)
    }
}

impl<P: HighPrecision> OnnxExecutor<P> {
    pub fn new(model: String, data_dir: PathBuf, metadata: Metadata, use_same_input: bool) -> Self {
        Self {
            model,
            data_dir,
            metadata,
            use_same_input,
            primary_output: None,
            primary_output_order: None,
            partial_witness: None,
        }
    }
}

pub fn get_precomputed_input(data_dir: &Path, model: &str, len: usize) -> Vec<f64> {
    let z = data_file(data_dir, format!("{}/Z.bin", model).as_str());
    let (_, z) = Matrix::<f64>::from_file(&z).expect("Failed to read Z");
    z.as_dense_vector()
        .iter()
        .skip(1)
        .take(len)
        .cloned()
        .collect()
}

pub fn build_executor<P: HighPrecision>(
    model: String,
    data_dir: PathBuf,
    use_same_input: bool,
) -> (OnnxExecutor<P>, Metadata) {
    let metadata = import_metadata(&data_dir, &model);
    let exec = OnnxExecutor::new(model, data_dir, metadata.clone(), use_same_input);
    (exec, metadata)
}
