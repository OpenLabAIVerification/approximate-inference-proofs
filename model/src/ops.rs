use anyhow::{Result, ensure};
use ndarray::{Array, ArrayD, ArrayViewD, Axis, Slice, concatenate, stack};
use rayon::prelude::*;
use onnx_extractor::{DataType, OnnxTensor};
use std::collections::HashMap;
use std::ops::{Add, Div, Mul, Sub};

#[allow(unused)]
use crate::{AFloat, HighPrecision, Tensor};

fn manual_co_broadcast<'a, T>(
    x: &'a ArrayD<T>,
    y: &'a ArrayD<T>,
    except: usize,
) -> (ArrayViewD<'a, T>, ArrayViewD<'a, T>) {
    fn fill_with_one(shape: &[usize], len: usize) -> Vec<usize> {
        let mut ret = vec![1; len - shape.len()];
        ret.extend_from_slice(shape);
        ret
    }
    let mut x_shape = x.shape().to_vec();
    let mut y_shape = y.shape().to_vec();
    if x_shape.len() < y_shape.len() {
        x_shape = fill_with_one(&x_shape, y_shape.len());
    } else if x_shape.len() > y_shape.len() {
        y_shape = fill_with_one(&y_shape, x_shape.len());
    }
    x_shape.truncate(x_shape.len() - except);
    y_shape.truncate(y_shape.len() - except);
    let broadcast_shape =
        x_shape
            .iter()
            .zip(y_shape.iter())
            .fold(Vec::new(), |mut acc, (&xi, &yi)| {
                assert!(
                    xi == yi || xi == 1 || yi == 1,
                    "invalid broadcast shape: {:?}, {:?}",
                    x_shape,
                    y_shape
                );
                acc.push(xi.max(yi));
                acc
            });
    x_shape = broadcast_shape.clone();
    y_shape = broadcast_shape.clone();
    x_shape.extend_from_slice(&x.shape()[(x.shape().len() - except)..]);
    y_shape.extend_from_slice(&y.shape()[(y.shape().len() - except)..]);
    (x.broadcast(x_shape).unwrap(), y.broadcast(y_shape).unwrap())
}

pub fn op_add<T: HighPrecision>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    in2_: &str,
    out_: &str,
) where
    ArrayD<T>: Add<Output = ArrayD<T>>,
{
    let in1 = &tensors[in1_];
    let in2 = &tensors[in2_];
    let data = in1.data.as_ref().unwrap() + in2.data.as_ref().unwrap();
    let shape = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim: shape,
        },
    );
}

pub fn op_sub<T: HighPrecision>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    in2_: &str,
    out_: &str,
) where
    ArrayD<T>: Sub<Output = ArrayD<T>>,
{
    let in1 = &tensors[in1_];
    let in2 = &tensors[in2_];
    let data = in1.data.as_ref().unwrap() - in2.data.as_ref().unwrap();
    let shape = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim: shape,
        },
    );
}

pub fn op_mul<T: HighPrecision>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    in2_: &str,
    out_: &str,
) where
    ArrayD<T>: Mul<Output = ArrayD<T>>,
{
    let in1 = &tensors[in1_];
    let in2 = &tensors[in2_];
    let data = in1.data.as_ref().unwrap() * in2.data.as_ref().unwrap();
    let shape = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim: shape,
        },
    );
}

pub fn op_div<T: HighPrecision>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    in2_: &str,
    out_: &str,
) where
    ArrayD<T>: Div<Output = ArrayD<T>>,
{
    let in1 = &tensors[in1_];
    let in2 = &tensors[in2_];
    let data = in1.data.as_ref().unwrap() / in2.data.as_ref().unwrap();
    let shape = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim: shape,
        },
    );
}

pub fn op_identity<T: HighPrecision>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    out_: &str,
) {
    let in1 = &tensors[in1_];
    let data = in1.data.clone().unwrap();
    let shape = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim: shape,
        },
    );
}

/// The values of a tensor stored in the ONNX file, one per `N` bytes. ONNX stores raw data in
/// little-endian order, so `from_le` is `f32::from_le_bytes` or the same function of another type.
pub(crate) fn tensor_values<const N: usize, E>(
    tensor: &OnnxTensor,
    from_le: fn([u8; N]) -> E,
) -> Result<Vec<E>> {
    let data = tensor.data()?;
    let bytes = data.as_slice()?;
    ensure!(
        bytes.len().is_multiple_of(N),
        "tensor {}: {} bytes of data is not a multiple of {N}",
        tensor.name(),
        bytes.len()
    );
    Ok(bytes
        .chunks_exact(N)
        .map(|c| from_le(c.try_into().unwrap()))
        .collect())
}

// constant will be stored in type T no matter what onnx file says
pub fn op_constant<T: HighPrecision>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1: &OnnxTensor,
    out_: &str,
) {
    let shape = in1.shape().iter().map(|v| *v as usize).collect::<Vec<_>>();
    let data = match in1.data_type() {
        DataType::Int64 => tensor_values(in1, i64::from_le_bytes)
            .unwrap()
            .iter()
            .map(|v| T::from_i64(*v).unwrap())
            .collect(),
        DataType::Double => tensor_values(in1, f64::from_le_bytes)
            .unwrap()
            .iter()
            .map(|v| T::from_f64(*v).unwrap())
            .collect(),
        DataType::Float => tensor_values(in1, f32::from_le_bytes)
            .unwrap()
            .iter()
            .map(|v| T::from_f32(*v).unwrap())
            .collect(),
        _ => panic!("have not implemented op_constant for {:?}", in1.data_type()),
    };
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(Array::from_shape_vec(shape.clone(), data).unwrap()),
            dim: shape,
        },
    );
}

pub fn op_reduce_mean<T>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    axes_: &str,
    keepdims: bool,
    out_: &str,
) where
    T: HighPrecision + Div<Output = T>,
{
    let in1 = &tensors[in1_];
    let axes = &tensors[axes_];
    assert_eq!(
        axes.dim,
        vec![1],
        "only implemtned reduce over one explicit axis"
    );
    let x = axes.data.clone().unwrap()[[0]].to_i64().unwrap();
    let real_axis = if x < 0 {
        (in1.dim.len() as i64 + x) as usize
    } else {
        axes.data.clone().unwrap()[[0]].to_usize().unwrap()
    };
    let mut data = in1
        .data
        .as_ref()
        .unwrap()
        .view()
        .mean_axis(Axis(real_axis))
        .unwrap();
    if keepdims {
        data.insert_axis_inplace(Axis(real_axis));
    }
    let shape = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim: shape,
        },
    );
}

pub fn op_reduce_sum<T>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    axes_: &str,
    keepdims: bool,
    out_: &str,
) where
    T: HighPrecision + Div<Output = T>,
{
    let in1 = &tensors[in1_];
    let axes = &tensors[axes_];
    assert_eq!(
        axes.dim,
        vec![1],
        "only implemtned reduce over one explicit axis"
    );
    let x = axes.data.clone().unwrap()[[0]].to_i64().unwrap();
    let real_axis = if x < 0 {
        (in1.dim.len() as i64 + x) as usize
    } else {
        axes.data.clone().unwrap()[[0]].to_usize().unwrap()
    };
    let mut data = in1.data.as_ref().unwrap().view().sum_axis(Axis(real_axis));
    if keepdims {
        data.insert_axis_inplace(Axis(real_axis));
    }
    let shape = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim: shape,
        },
    );
}

pub fn op_reduce_max<T>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    axes_: &str,
    keepdims: bool,
    out_: &str,
) where
    T: HighPrecision + Div<Output = T>,
{
    let in1 = &tensors[in1_];
    let axes = &tensors[axes_];
    assert_eq!(
        axes.dim,
        vec![1],
        "only implemtned reduce over one explicit axis"
    );
    let x = axes.data.clone().unwrap()[[0]].to_i64().unwrap();
    let real_axis = if x < 0 {
        (in1.dim.len() as i64 + x) as usize
    } else {
        axes.data.clone().unwrap()[[0]].to_usize().unwrap()
    };
    let mut data = in1
        .data
        .as_ref()
        .unwrap()
        .view()
        .map_axis(Axis(real_axis), |view| {
            let ret = view.iter().cloned().reduce(|acc, e| acc.max(&e)).unwrap();
            ret.clone()
        });
    // NOTE potentially inefficient here, everything is copied when comparing max
    if keepdims {
        data.insert_axis_inplace(Axis(real_axis));
    }
    let shape = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim: shape,
        },
    );
}

/// ONNX `Round` (nearest integer, ties to even).
pub fn op_round<T: HighPrecision>(tensors: &mut HashMap<String, Tensor<T>>, in1_: &str, out_: &str) {
    let in1 = &tensors[in1_];
    let mut data = in1.data.clone().unwrap();
    data.mapv_inplace(|v| v.round_half_even());
    let shape = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim: shape,
        },
    );
}

pub fn op_sqrt<T: HighPrecision>(tensors: &mut HashMap<String, Tensor<T>>, in1_: &str, out_: &str) {
    let in1 = &tensors[in1_];
    let mut data = in1.data.clone().unwrap();
    data.mapv_inplace(|v| v.sqrt());
    let shape = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim: shape,
        },
    );
}

// NOTE potentially slow, create AFloat for each array element
pub fn op_reciprocal<T>(tensors: &mut HashMap<String, Tensor<T>>, in1_: &str, out_: &str)
where
    T: HighPrecision + Div<Output = T>,
{
    let in1 = &tensors[in1_];
    let mut data = in1.data.clone().unwrap();
    data.mapv_inplace(|v| v.recip());
    let shape = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim: shape,
        },
    );
}

/// The artifact's original 2-D product, kept as the reference for [`do_matmul_par`]
///: `out[i,j] = ((0 + a[i,0]·b[0,j]) + a[i,1]·b[1,j]) + …`, in `T`'s arithmetic.
/// `SPAIN_SERIAL_MATMUL` selects it at run time.
pub fn do_matmul_serial<T: HighPrecision>(in1: ArrayViewD<'_, T>, in2: ArrayViewD<'_, T>) -> ArrayD<T> {
    let shape = [in1.shape()[0], in2.shape()[1]];
    let len = shape.iter().product();
    let common_len = in1.shape()[1];
    let mut data = Vec::<T>::with_capacity(len);
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            let mut acc = T::zero();
            for k in 0..common_len {
                acc = acc + in1[[i, k]].clone() * in2[[k, j]].clone();
            }
            data.push(acc);
        }
    }
    ArrayD::from_shape_vec(shape.to_vec(), data).unwrap()
}

/// The same product, the same operations per output entry in the same order (so the same value
/// bit for bit, whatever the thread count): in parallel over blocks of `JB` output columns, each
/// block keeping its `M×JB` accumulators and streaming the rows of `in2` once.
pub fn do_matmul_par<T: HighPrecision>(in1: ArrayViewD<'_, T>, in2: ArrayViewD<'_, T>) -> ArrayD<T> {
    const JB: usize = 16;
    let (m, kk, n) = (in1.shape()[0], in1.shape()[1], in2.shape()[1]);
    assert_eq!(in2.shape()[0], kk);
    // Row-major slices; copy only views that are not already standard layout.
    let (a_own, b_own);
    let a: &[T] = match in1.as_slice() {
        Some(s) => s,
        None => {
            a_own = in1.iter().cloned().collect::<Vec<T>>();
            &a_own
        }
    };
    let b: &[T] = match in2.as_slice() {
        Some(s) => s,
        None => {
            b_own = in2.iter().cloned().collect::<Vec<T>>();
            &b_own
        }
    };
    let blocks: Vec<(usize, Vec<T>)> = (0..n.div_ceil(JB))
        .into_par_iter()
        .map(|blk| {
            let j0 = blk * JB;
            let w = JB.min(n - j0);
            let mut acc: Vec<T> = vec![T::zero(); m * w];
            for k in 0..kk {
                let brow = &b[k * n + j0..k * n + j0 + w];
                for i in 0..m {
                    let aik = &a[i * kk + k];
                    for (x, bkj) in acc[i * w..(i + 1) * w].iter_mut().zip(brow) {
                        *x = T::mul_add_acc(std::mem::take(x), aik, bkj);
                    }
                }
            }
            (j0, acc)
        })
        .collect();
    let mut data: Vec<T> = vec![T::zero(); m * n];
    for (j0, acc) in blocks {
        let w = acc.len() / m.max(1);
        for i in 0..m {
            data[i * n + j0..i * n + j0 + w].clone_from_slice(&acc[i * w..(i + 1) * w]);
        }
    }
    ArrayD::from_shape_vec(vec![m, n], data).unwrap()
}

pub fn op_matmul<T>(tensors: &mut HashMap<String, Tensor<T>>, in1_: &str, in2_: &str, out_: &str)
where
    T: HighPrecision + Mul<Output = T> + Add<Output = T>,
{
    // NOTE: the dot product provided by ndarray does not work because it only works with rust
    // primitives. Attempts to use AFloat/TFloat will result in atrocious compiler errors.
    // In fact, the dot product feature itself for arrayd is added no long ago... not stable
    // Suspect the problem is custom types dont implement copy, etc...
    // Here, using a very unoptimized n^3 matmul by hand
    let in1 = tensors[in1_].data.as_ref().unwrap();
    let in2 = tensors[in2_].data.as_ref().unwrap();
    assert!(in1.ndim() >= 2 && in2.ndim() >= 2);
    assert_eq!(
        in1.shape().last().unwrap().to_owned(),
        in2.shape()[in2.ndim() - 2],
        "matmul require the last and second to last dims of in1 and in2 to match"
    );
    // implementing co-broadcasting by hand, not supported by ndarray
    // SEE: https://docs.rs/ndarray/latest/ndarray/doc/ndarray_for_numpy_users/index.html
    let (in1, in2) = manual_co_broadcast(in1, in2, 2);

    fn do_matmul<'a, T: HighPrecision>(
        in1: ArrayViewD<'a, T>,
        in2: ArrayViewD<'a, T>,
    ) -> ArrayD<T> {
        assert!(in1.ndim() == in2.ndim());
        if in1.ndim() == 2 {
            if std::env::var_os("SPAIN_SERIAL_MATMUL").is_some() {
                return do_matmul_serial(in1, in2);
            }
            do_matmul_par(in1, in2)
        } else {
            assert_eq!(in1.shape()[0], in2.shape()[0]);
            let mut ret = Vec::with_capacity(in1.shape()[0]);
            for (in1_layer, in2_layer) in in1.axis_iter(Axis(0)).zip(in2.axis_iter(Axis(0))) {
                ret.push(do_matmul(in1_layer, in2_layer));
            }
            stack(Axis(0), &ret.iter().map(|v| v.view()).collect::<Vec<_>>()).unwrap()
        }
    }

    let data = {
        let _sp = crate::timing::span_with(|| format!("matmul/{:?}x{:?}", in1.shape(), in2.shape()));
        do_matmul(in1, in2)
    };
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            dim: data.shape().to_vec(),
            data: Some(data),
        },
    );
}

// NOTE ndarray support limited broadcasting
pub fn op_equal<T>(tensors: &mut HashMap<String, Tensor<T>>, in1_: &str, in2_: &str, out_: &str)
where
    T: HighPrecision + Sub<Output = T>,
{
    let in1 = tensors[in1_].data.as_ref().unwrap();
    let in2 = tensors[in2_].data.as_ref().unwrap();
    // note here we treat bool as float
    let data = (in1 - in2).mapv_into(|v| T::from_f64((v == T::zero()) as i64 as f64).unwrap());
    let dim = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim,
        },
    );
}

pub fn op_greater<T>(tensors: &mut HashMap<String, Tensor<T>>, in1_: &str, in2_: &str, out_: &str)
where
    T: HighPrecision + Sub<Output = T>,
{
    let in1 = tensors[in1_].data.as_ref().unwrap();
    let in2 = tensors[in2_].data.as_ref().unwrap();
    // note here we treat bool as float
    let data = (in1 - in2).mapv_into(|v| T::from_f64((v > T::zero()) as i64 as f64).unwrap());
    let dim = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim,
        },
    );
}

pub fn op_less<T>(tensors: &mut HashMap<String, Tensor<T>>, in1_: &str, in2_: &str, out_: &str)
where
    T: HighPrecision + Sub<Output = T>,
{
    let in1 = tensors[in1_].data.as_ref().unwrap();
    let in2 = tensors[in2_].data.as_ref().unwrap();
    // note here we treat bool as float
    let data = (in1 - in2).mapv_into(|v| T::from_f64((v < T::zero()) as i64 as f64).unwrap());
    let dim = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim,
        },
    );
}

pub fn op_gather<T: HighPrecision>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    in2_: &str,
    axis: i64,
    out_: &str,
) {
    let in1 = &tensors[in1_];
    let in2 = &tensors[in2_];

    let axis = if axis < 0 {
        (in1.dim.len() as i64 + axis) as usize
    } else {
        axis as usize
    };
    let indices = in2.data.as_ref().unwrap().map(|v| {
        let v = v.to_i64().unwrap();
        if v < 0 {
            (in1.dim[axis] as i64 + v) as usize
        } else {
            v as usize
        }
    });

    fn do_gather<T: HighPrecision>(
        indices: ArrayD<usize>,
        data: &ArrayD<T>,
        axis: usize,
    ) -> ArrayD<T> {
        if indices.ndim() == 1 {
            let indices = indices.as_slice().unwrap();
            data.select(Axis(axis), indices)
        } else {
            let mut ret = Vec::new();
            for layer in indices.axis_iter(Axis(0)) {
                ret.push(do_gather(layer.into_owned(), data, axis).insert_axis(Axis(axis)))
            }
            concatenate(
                Axis(axis),
                &ret.iter().map(|v| v.view()).collect::<Vec<_>>(),
            )
            .unwrap()
        }
    }

    let data = in1.data.as_ref().unwrap();
    let data = do_gather(indices, data, axis);
    let dim = data.shape().to_vec();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim,
        },
    );
}

pub fn op_split<T: HighPrecision>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    in2_: &str,
    axis: i64,
    outputs_: &[&str],
) {
    let input = tensors[in1_].data.as_ref().unwrap().clone();
    let split: Vec<_> = tensors[in2_]
        .data
        .as_ref()
        .unwrap()
        .iter()
        .map(|v| v.to_i64().unwrap() as usize)
        .collect();

    let r = input.ndim();
    let real_axis = if axis < 0 {
        (r as i64 + axis) as usize
    } else {
        axis as usize
    };
    let mut start_idx = 0;
    for (i, size) in split.iter().enumerate() {
        let end_idx = start_idx + size;
        let slice = input.slice_axis(Axis(real_axis), (start_idx..end_idx).into());
        let out_shape = slice.shape().to_vec();
        tensors.insert(
            outputs_[i].to_string(),
            Tensor {
                name: outputs_[i].to_string(),
                data: Some(slice.to_owned()),
                dim: out_shape,
            },
        );
        start_idx = end_idx;
    }
}

pub fn op_reshape<T: HighPrecision>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    in2_: &str,
    allow_zero: bool,
    out_: &str,
) {
    if allow_zero {
        panic!("did not implement allow zero");
    }
    let in1 = &tensors[in1_];
    let in2 = &tensors[in2_];

    let mut new_shape: Vec<i64> = in2
        .data
        .as_ref()
        .unwrap()
        .iter()
        .map(|v| v.to_i64().unwrap())
        .collect();

    let total_elements: usize = in1.dim.iter().product();
    if let Some(neg_idx) = new_shape.iter().position(|&x| x == -1) {
        let known_product: usize = new_shape
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != neg_idx)
            .map(|(_, &x)| x as usize)
            .product();
        new_shape[neg_idx] = (total_elements / known_product) as i64;
    }

    let new_shape_usize: Vec<usize> = new_shape.iter().map(|&x| x as usize).collect();
    let data = in1
        .data
        .to_owned()
        .unwrap()
        .into_shape_clone(new_shape_usize.clone())
        .unwrap();

    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            data: Some(data),
            dim: new_shape_usize,
        },
    );
}

pub fn op_transpose<T: HighPrecision>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    perm_: Option<&[i64]>,
    out_: &str,
) {
    let in1 = &tensors[in1_];

    let perm = match perm_ {
        Some(value) => value
            .iter()
            .map(|&v| {
                if v < 0 {
                    (in1.dim.len() as i64 + v) as usize
                } else {
                    v as usize
                }
            })
            .collect::<Vec<_>>(),
        None => (0..in1.dim.len()).rev().collect(),
    };

    let data = in1.data.to_owned().unwrap().permuted_axes(perm).to_owned();
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            dim: data.shape().to_vec(),
            data: Some(data),
        },
    );
}

pub fn op_unsqueeze<T: HighPrecision>(
    tensors: &mut HashMap<String, Tensor<T>>,
    data_: &str,
    axes_: &str,
    out_: &str,
) {
    let data = tensors[data_].data.to_owned().unwrap();
    let axes = tensors[axes_]
        .data
        .as_ref()
        .unwrap()
        .iter()
        .map(|v| v.to_i64().unwrap())
        .map(|v| {
            if v < 0 {
                (v + data.ndim() as i64) as usize
            } else {
                v as usize
            }
        })
        .collect::<Vec<_>>();
    let mut shape_iter = data.shape().iter();
    let mut new_shape = Vec::new();
    for i in 0..data.ndim() + axes.len() {
        if axes.contains(&i) {
            new_shape.push(1_usize);
        } else {
            new_shape.push(shape_iter.next().unwrap().to_owned());
        }
    }
    assert!(
        shape_iter.next().is_none(),
        "did not consume all shape iteration when calculating new shape"
    );

    let data = data.into_shape_clone(new_shape).unwrap();

    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            dim: data.shape().to_vec(),
            data: Some(data),
        },
    );
}

pub fn op_slice<T: HighPrecision>(
    tensors: &mut HashMap<String, Tensor<T>>,
    in1_: &str,
    starts_: &str,
    ends_: &str,
    axes_: Option<&str>,
    steps_: Option<&str>,
    out_: &str,
) {
    let mut data = tensors[in1_].data.to_owned().unwrap();
    let rank = data.ndim();
    assert!(tensors[starts_].dim.len() <= rank);
    assert!(tensors[ends_].dim.len() <= rank);
    let axes: &[usize] = if let Some(x) = axes_ {
        &tensors[x]
            .data
            .as_ref()
            .unwrap()
            .iter()
            .map(|v| {
                let x = v.to_i64().unwrap();
                if x < 0 {
                    (x + rank as i64) as usize
                } else {
                    x as usize
                }
            })
            .collect::<Vec<_>>()
    } else {
        &(0..rank).collect::<Vec<_>>()
    };
    let starts: &[usize] = &tensors[starts_]
        .data
        .as_ref()
        .unwrap()
        .iter()
        .zip(axes.iter())
        .map(|(v, &i)| {
            let mut x = v.to_i64().unwrap();
            if x < 0 {
                x += data.shape()[i] as i64;
            }
            x.clamp(0, data.shape()[i] as i64) as usize
        })
        .collect::<Vec<_>>();
    let ends: &[usize] = &tensors[ends_]
        .data
        .as_ref()
        .unwrap()
        .iter()
        .zip(axes.iter())
        .map(|(v, &i)| {
            let mut x = v.to_i64().unwrap();
            if x < 0 {
                x += data.shape()[i] as i64;
            }
            x.clamp(0, data.shape()[i] as i64) as usize
        })
        .collect::<Vec<_>>();
    let steps: &[isize] = if let Some(x) = steps_ {
        &tensors[x].data.as_ref().unwrap().iter().map(|v| {
            let x = v.to_i64().unwrap();
            assert!(x > 0, "negative steps for op_slice not implemented, because ndarray behaves differently from numpy with negative steps");
            x as isize
        }).collect::<Vec<_>>()
    } else {
        &vec![1; rank]
    };
    assert_eq!(axes.len(), rank);
    assert_eq!(starts.len(), ends.len());
    assert!(steps.len() == rank || steps.len() == starts.len()); // sanity
    for (((&ax, &start), &end), &step) in axes
        .iter()
        .zip(starts.iter())
        .zip(ends.iter())
        .zip(steps.iter())
    {
        data = data.slice_axis_move(Axis(ax), Slice::from(start..end).step_by(step))
    }
    tensors.insert(
        out_.to_string(),
        Tensor {
            name: out_.to_string(),
            dim: data.shape().to_vec(),
            data: Some(data),
        },
    );
}

#[cfg(test)]
mod b5_tests {
    //! The parallel product against the artifact's serial one, bit for bit.
    use super::*;
    use crate::F128;
    use num_traits::FromPrimitive;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// A full-precision f128 of either sign over a wide range (a quotient of two f64), with
        /// some exact zeros and some values that cancel.
        fn val(&mut self) -> F128 {
            match self.next() % 16 {
                0 => F128::from_f64(0.0).unwrap(),
                1 => F128::from_f64(-0.0).unwrap(),
                2 => F128::from_f64(1.0).unwrap(),
                _ => {
                    let a = (self.next() >> 11) as f64 * if self.next() & 1 == 1 { -1.0 } else { 1.0 };
                    let b = ((self.next() >> 11) | 1) as f64 / 2f64.powi((self.next() % 120) as i32 - 60);
                    F128::from_f64(a).unwrap() / F128::from_f64(b).unwrap()
                }
            }
        }
    }

    fn bits(a: &ArrayD<F128>) -> Vec<u128> {
        a.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn parallel_matmul_is_bitwise_the_serial_one() {
        let mut rng = Rng(0x9e3779b97f4a7c15);
        for &(m, k, n) in &[(1, 1, 1), (1, 7, 15), (2, 5, 16), (3, 9, 17), (32, 33, 50), (5, 64, 100), (1, 3, 1000), (7, 0, 5)] {
            let a = ArrayD::from_shape_vec(vec![m, k], (0..m * k).map(|_| rng.val()).collect()).unwrap();
            let b = ArrayD::from_shape_vec(vec![k, n], (0..k * n).map(|_| rng.val()).collect()).unwrap();
            let want = do_matmul_serial(a.view(), b.view());
            let got = do_matmul_par(a.view(), b.view());
            assert_eq!(got.shape(), want.shape());
            assert_eq!(bits(&got), bits(&want), "{m}x{k}x{n}");
            // Non-standard layouts (transposed views) take the copying path.
            let at = ArrayD::from_shape_vec(vec![k, m], (0..m * k).map(|_| rng.val()).collect()).unwrap();
            let bt = ArrayD::from_shape_vec(vec![n, k], (0..k * n).map(|_| rng.val()).collect()).unwrap();
            let (av, bv) = (at.view().reversed_axes(), bt.view().reversed_axes());
            assert_eq!(bits(&do_matmul_par(av.clone(), bv.clone())), bits(&do_matmul_serial(av, bv)), "T {m}x{k}x{n}");
        }
    }
}

#[cfg(test)]
mod tensor_values_tests {
    //! The values read from an ONNX file, for both ways it can store them.
    use super::*;
    use onnx_extractor::OnnxModel;

    /// A protobuf field that holds bytes. Every length in these tests is below 128.
    fn field(number: u8, body: &[u8]) -> Vec<u8> {
        assert!(body.len() < 128);
        [&[number << 3 | 2, body.len() as u8], body].concat()
    }

    /// A model with one initializer "t" of `len` values, its data in the field `number`.
    fn model(data_type: u8, len: u8, number: u8, data: &[u8]) -> OnnxModel {
        let tensor = [
            vec![1 << 3, len, 2 << 3, data_type],
            field(8, b"t"),
            field(number, data),
        ]
        .concat();
        OnnxModel::load_from_bytes(field(7, &field(5, &tensor))).unwrap()
    }

    const RAW: u8 = 9;

    #[test]
    fn raw_and_typed_data_give_the_stored_values() {
        let f = [1.5f32, -0.0, f32::MIN_POSITIVE];
        let bytes: Vec<u8> = f.iter().flat_map(|v| v.to_le_bytes()).collect();
        for number in [RAW, 4] {
            let m = model(1, 3, number, &bytes);
            let got = tensor_values(&m.tensors()["t"], f32::from_le_bytes).unwrap();
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), f.map(f32::to_bits));
        }
        let d = [0.1f64, -0.0, 1e300];
        let bytes: Vec<u8> = d.iter().flat_map(|v| v.to_le_bytes()).collect();
        for number in [RAW, 10] {
            let m = model(11, 3, number, &bytes);
            let got = tensor_values(&m.tensors()["t"], f64::from_le_bytes).unwrap();
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), d.map(f64::to_bits));
        }
        let i = [-1i64, 0, i64::MAX];
        let bytes: Vec<u8> = i.iter().flat_map(|v| v.to_le_bytes()).collect();
        let m = model(7, 3, RAW, &bytes);
        assert_eq!(tensor_values(&m.tensors()["t"], i64::from_le_bytes).unwrap(), i);
        // The typed field stores integers as varints.
        let m = model(7, 3, 7, &[5, 0, 0xac, 0x02]);
        assert_eq!(tensor_values(&m.tensors()["t"], i64::from_le_bytes).unwrap(), [5, 0, 300]);
    }

    #[test]
    fn data_that_ends_inside_a_value_is_an_error() {
        let m = model(1, 2, RAW, &[0; 7]);
        assert!(tensor_values(&m.tensors()["t"], f32::from_le_bytes).is_err());
    }
}
