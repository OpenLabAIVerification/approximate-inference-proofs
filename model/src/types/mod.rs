pub mod afloat;
pub mod hp_f128;
pub mod tfloat;
pub use afloat::*;
pub use hp_f128::*;
pub use tfloat::*;

use i256::{I256, I512};
use num_traits::{FromPrimitive, ToPrimitive, Zero};
use rug::{Float, Integer};
use std::cmp::{PartialEq, PartialOrd};
use std::default::Default;
use std::fmt::{Debug, Display};
use std::ops::{Add, Div, Mul, Sub};

pub trait ToPrimitiveExt {
    fn to_i256(&self) -> I256;
    fn to_i512(&self) -> I512;
    fn to_rug_integer(&self) -> Integer;
    fn to_rug_float(&self) -> Float;
}

pub trait HighPrecision:
    Sized
    + Display
    + Clone
    + Debug
    + ToPrimitive
    + FromPrimitive
    + ToPrimitiveExt
    + Zero
    + Div<Output = Self>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Default
    + PartialEq
    + PartialOrd
    + Send
    + Sync
{
    fn sqrt(&self) -> Self;
    fn is_nan(&self) -> bool;
    fn powf(&self, x: f64) -> Self;
    fn max(&self, other: &Self) -> Self;
    fn recip(&self) -> Self;
    /// ONNX `Round`, to the nearest integer with ties to even. Used only
    /// by the compiler's `--exact-softmax-sum` variant; types that do not need it panic.
    fn round_half_even(&self) -> Self {
        unimplemented!("Round (round_half_even) is not implemented for this number type")
    }
    /// `Some(s)` when `self` is exactly `2^s` and, for every finite `f64` `v`,
    /// `(Self::from_f64(v) * self).to_i128()` is `v·2^s` rounded to the nearest integer, ties to
    /// even (exact product, then that rounding). Lets integer code skip the arithmetic of `Self`.
    /// `None` (the default) promises nothing.
    fn exact_pow2_round_even(&self) -> Option<i32> {
        None
    }
    /// `acc + a·b`, exactly as the operators compute it (two roundings).
    #[inline(always)]
    fn mul_add_acc(acc: Self, a: &Self, b: &Self) -> Self {
        acc + a.clone() * b.clone()
    }
}

macro_rules! default_implement_to_primitive_ext {
    ($t:ty) => {
        impl ToPrimitiveExt for $t {
            // NOTE potentially exploding i128 here, but fine for our import
            fn to_i256(&self) -> I256 {
                I256::from(*self as i128)
            }

            fn to_i512(&self) -> I512 {
                I512::from(*self as i128)
            }

            fn to_rug_integer(&self) -> Integer {
                Integer::from(*self as i128)
            }

            fn to_rug_float(&self) -> Float {
                Float::with_val(FBITS, *self)
            }
        }
    };
}

macro_rules! default_implement_high_precision {
    ($t:ty) => {
        impl HighPrecision for $t {
            fn sqrt(&self) -> Self {
                Self::sqrt(*self)
            }

            fn is_nan(&self) -> bool {
                Self::is_nan(*self)
            }

            fn powf(&self, x: f64) -> Self {
                (*self).powf(x as Self)
            }

            fn max(&self, other: &Self) -> Self {
                Self::max(*self, *other)
            }

            fn recip(&self) -> Self {
                Self::recip(*self)
            }

            fn round_half_even(&self) -> Self {
                Self::round_ties_even(*self)
            }
        }
    };
}

default_implement_to_primitive_ext!(f64);
default_implement_to_primitive_ext!(f32);
default_implement_high_precision!(f32);
default_implement_high_precision!(f64);
