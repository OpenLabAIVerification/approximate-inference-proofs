//! One run of the model in bounded
//! memory, for the v2 executor (`ni-v2-witness`, the default; `--executor reference` or `BITZ_EXEC_LEAN=0` for the reference).
//!
//! [`OnnxRunner::run_lean`] runs the same operations, in the same order
//! (`OnnxModel::execution_order`), through the same functions of `ops.rs` as
//! [`OnnxRunner::run_with_perf_breakdown_retain`], so every tensor it computes has the same value.
//! It differs in what it keeps:
//!
//! - **Liveness:** a tensor (a weight, an input, or an operation's output) is dropped after the
//!   last operation that reads it has run, unless the caller asks to keep it. An output that no
//!   operation reads is dropped as soon as it is produced and handed to the sink.
//! - **The sink:** every tensor whose name is in `sink_names` is handed to `sink` exactly once, as a
//!   borrowed array, right after it is produced (in the order of production, which need not be the
//!   order of `sink_names`); a tensor that is no operation's output (a weight or an input named
//!   there) is handed over before the first operation. Nothing is copied into a result map.
//!
//! v1's `run` and `run_with_perf_breakdown_retain` are not changed. The operation dispatch below is
//! a copy of theirs (the `match` of `lib.rs`); the two must be kept in step. An operation that only
//! the old dispatch knows panics here with the same message.
//!
//! The runner is consumed: its weights are freed as the run goes, so it cannot run again.

use crate::ops::*;
use crate::{HighPrecision, OnnxRunner, Tensor, timing};
pub use ndarray::ArrayD;
use onnx_extractor::OnnxOperation;
use std::collections::{HashMap, HashSet};
use std::ops::{Add, Div, Mul, Sub};
use std::time::Instant;

/// What [`OnnxRunner::run_lean`] saw: counts only, no value.
#[derive(Debug, Clone, Default)]
pub struct LeanStats {
    /// Operations run.
    pub ops: usize,
    /// Tensors handed to the sink.
    pub sunk: usize,
    /// Tensors dropped by liveness.
    pub freed: usize,
    /// The largest number of values held by the runner's tensors at once (weights included), after
    /// an operation's outputs were added and before its dead inputs were dropped.
    pub peak_live_values: usize,
    /// The operation at which that peak was reached (`op_type name`).
    pub peak_at: String,
    /// The values held when the run starts (weights and inputs).
    pub start_live_values: usize,
}

fn len_of<T: HighPrecision>(t: &Tensor<T>) -> usize {
    t.data.as_ref().map_or(0, |a| a.len())
}

/// One operation, as `run_with_perf_breakdown_retain` dispatches it (a copy of its `match`).
fn dispatch<T>(tensors: &mut HashMap<String, Tensor<T>>, op: &OnnxOperation)
where
    T: HighPrecision + Div<Output = T> + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    match op.op_type() {
        "Slice" => {
            op_slice(
                tensors,
                &op.inputs()[0],
                &op.inputs()[1],
                &op.inputs()[2],
                if let Some(axes) = op.inputs().get(3) {
                    Some(axes.as_str())
                } else {
                    None
                },
                if let Some(steps) = op.inputs().get(4) {
                    Some(steps.as_str())
                } else {
                    None
                },
                &op.outputs()[0],
            );
        }
        "Add" => op_add(tensors, &op.inputs()[0], &op.inputs()[1], &op.outputs()[0]),
        "Mul" => op_mul(tensors, &op.inputs()[0], &op.inputs()[1], &op.outputs()[0]),
        "Sub" => op_sub(tensors, &op.inputs()[0], &op.inputs()[1], &op.outputs()[0]),
        "Div" => op_div(tensors, &op.inputs()[0], &op.inputs()[1], &op.outputs()[0]),
        "Identity" => op_identity(tensors, &op.inputs()[0], &op.outputs()[0]),
        "Constant" => op_constant(tensors, op.attributes()["value"].as_tensor().unwrap(), &op.outputs()[0]),
        "ReduceMean" => op_reduce_mean(
            tensors,
            &op.inputs()[0],
            &op.inputs()[1],
            op.attributes()["keepdims"].as_int().unwrap() != 0,
            &op.outputs()[0],
        ),
        "ReduceSum" => op_reduce_sum(
            tensors,
            &op.inputs()[0],
            &op.inputs()[1],
            op.attributes()["keepdims"].as_int().unwrap() != 0,
            &op.outputs()[0],
        ),
        "ReduceMax" => op_reduce_max(
            tensors,
            &op.inputs()[0],
            &op.inputs()[1],
            op.attributes()["keepdims"].as_int().unwrap() != 0,
            &op.outputs()[0],
        ),
        "Sqrt" => op_sqrt(tensors, &op.inputs()[0], &op.outputs()[0]),
        "Round" => op_round(tensors, &op.inputs()[0], &op.outputs()[0]),
        "Reciprocal" => op_reciprocal(tensors, &op.inputs()[0], &op.outputs()[0]),
        "MatMul" => op_matmul(tensors, &op.inputs()[0], &op.inputs()[1], &op.outputs()[0]),
        "Equal" => op_equal(tensors, &op.inputs()[0], &op.inputs()[1], &op.outputs()[0]),
        "Less" => op_less(tensors, &op.inputs()[0], &op.inputs()[1], &op.outputs()[0]),
        "Greater" => op_greater(tensors, &op.inputs()[0], &op.inputs()[1], &op.outputs()[0]),
        // we treat cast as noop because all tensor types are defined by us (T)
        "Cast" => op_identity(tensors, &op.inputs()[0], &op.outputs()[0]),
        "Gather" => op_gather(
            tensors,
            &op.inputs()[0],
            &op.inputs()[1],
            if let Some(value) = op.attributes().get("axis") { value.as_int().unwrap() } else { 0 },
            &op.outputs()[0],
        ),
        "Split" => op_split(
            tensors,
            &op.inputs()[0],
            &op.inputs()[1],
            if let Some(value) = op.attributes().get("axis") { value.as_int().unwrap() } else { 0 },
            &op.outputs().iter().map(|v| v.as_str()).collect::<Vec<&str>>(),
        ),
        "Reshape" => op_reshape(
            tensors,
            &op.inputs()[0],
            &op.inputs()[1],
            if let Some(value) = op.attributes().get("allow_zero") { value.as_int().unwrap() == 1 } else { false },
            &op.outputs()[0],
        ),
        "Transpose" => op_transpose(
            tensors,
            &op.inputs()[0],
            if let Some(value) = op.attributes().get("perm") { Some(value.as_ints().unwrap()) } else { None },
            &op.outputs()[0],
        ),
        "Unsqueeze" => op_unsqueeze(tensors, &op.inputs()[0], &op.inputs()[1], &op.outputs()[0]),
        _ => {
            panic!("unkown operation: {:?}", op);
        }
    }
}

impl<T> OnnxRunner<T>
where
    T: HighPrecision,
{
    /// Run the model once on `input`, handing each tensor named in `sink_names` to `sink` when it
    /// is produced and dropping every tensor after its last reader (see the module's comment).
    /// Returns the tensors named in `keep` (each must exist at the end) and the run's counts.
    pub fn run_lean<F>(
        mut self,
        input: HashMap<String, Tensor<T>>,
        sink_names: &[String],
        keep: &HashSet<String>,
        mut sink: F,
    ) -> (HashMap<String, ArrayD<T>>, LeanStats)
    where
        T: HighPrecision + Div<Output = T> + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
        F: FnMut(&str, &ArrayD<T>),
    {
        for tensor in self.model.get_input_tensors() {
            let tensor_name: String = tensor.name().to_string();
            let input_tensor = self.tensors.get_mut(&tensor_name).unwrap();
            input_tensor.data = input.get(&tensor_name).unwrap().data.clone();
        }
        drop(input);
        let ops: Vec<&OnnxOperation> = self.model.execution_order().unwrap().into_iter().collect();
        // The last operation that reads each tensor, and the tensors some operation produces.
        let mut last: HashMap<&str, usize> = HashMap::new();
        let mut produced: HashSet<&str> = HashSet::new();
        for (s, op) in ops.iter().enumerate() {
            for x in op.inputs().iter().filter(|x| !x.is_empty()) {
                last.insert(x.as_str(), s);
            }
            for o in op.outputs().iter().filter(|o| !o.is_empty()) {
                produced.insert(o.as_str());
            }
        }
        let to_sink: HashSet<&str> = sink_names.iter().map(String::as_str).collect();
        let mut sunk: HashSet<&str> = HashSet::new();
        let mut st = LeanStats::default();
        let mut live: usize = self.tensors.values().map(len_of).sum();
        st.start_live_values = live;
        st.peak_live_values = live;
        st.peak_at = "start".into();
        // A named tensor that no operation produces (a weight or an input) goes to the sink first.
        for name in sink_names {
            if !produced.contains(name.as_str()) {
                if let Some(a) = self.tensors.get(name).and_then(|t| t.data.as_ref()) {
                    sink(name, a);
                    sunk.insert(name.as_str());
                    st.sunk += 1;
                }
            }
        }
        for (s, op) in ops.iter().enumerate() {
            let op_timer = Instant::now();
            dispatch(&mut self.tensors, op);
            if timing::enabled() {
                timing::add(format!("op/{}", op.op_type()), op_timer.elapsed().as_secs_f64());
            }
            st.ops += 1;
            for o in op.outputs().iter().filter(|o| !o.is_empty()) {
                live += self.tensors.get(o.as_str()).map_or(0, len_of);
            }
            if live > st.peak_live_values {
                st.peak_live_values = live;
                st.peak_at = format!("{} {}", op.op_type(), op.name());
            }
            for o in op.outputs().iter().filter(|o| !o.is_empty()) {
                if to_sink.contains(o.as_str()) && !sunk.contains(o.as_str()) {
                    let a = self.tensors[o.as_str()].data.as_ref().expect("an operation left its output empty");
                    sink(o, a);
                    sunk.insert(o.as_str());
                    st.sunk += 1;
                }
            }
            // Drop the inputs this operation read last, and the outputs nobody reads.
            let mut dead: Vec<&str> = op
                .inputs()
                .iter()
                .filter(|x| !x.is_empty() && last.get(x.as_str()) == Some(&s))
                .map(String::as_str)
                .collect();
            dead.extend(op.outputs().iter().filter(|o| !o.is_empty() && !last.contains_key(o.as_str())).map(String::as_str));
            for x in dead {
                if keep.contains(x) {
                    continue;
                }
                if let Some(t) = self.tensors.get_mut(x) {
                    if let Some(a) = t.data.take() {
                        live -= a.len();
                        st.freed += 1;
                    }
                }
            }
        }
        let mut kept = HashMap::new();
        for name in keep {
            let a = self
                .tensors
                .get_mut(name)
                .and_then(|t| t.data.take())
                .unwrap_or_else(|| panic!("run_lean: the kept tensor {name} does not exist at the end of the run"));
            kept.insert(name.clone(), a);
        }
        (kept, st)
    }
}
