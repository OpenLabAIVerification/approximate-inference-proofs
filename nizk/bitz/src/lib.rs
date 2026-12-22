//! Π_BitZ: the BitZ opening of a linear claim `(q, μ, β_w)` on the committed bits.
//!
//! Spec: docs/PROTOCOL.md §5 (section numbers below are that document's): the tensor split (§5.3), Round 1
//! (§5.4), Round 2 (§5.5), the GKR grand products (§5.6), and Π_iopp = preliminary sum-check,
//! ring switch and normalized Ligerito (§5.7–§5.9).
//!
//! The generic product sum-check over `K` (`sumcheck`); the three
//! sub-protocols, each usable alone: `ligerito` (§5.9), `ringswitch` (§5.7 and §5.8) and
//! `gkr` (§5.6); Π_BitZ composed of them (`pcs`), with the derived parameters, the
//! error budget (`params`) and arithmetic modulo `q` and `q′` (`fq`). Protocol v2 adds the
//! typed encoding with rows on the low index bits, its opening and the weight oracle kept on disk
//! (`typed`), and the verifier of Π_iopp without its vectors of `2^{n′}`
//! (`iopp_verify`), the default of the typed openings (`BITZ_VERIFY_LEAN=0` gives the
//! reference verifier). Must not depend on any `spain` crate.

pub mod fq;
pub mod gkr;
pub mod iopp_verify;
pub mod ligerito;
pub mod params;
pub mod pcs;
pub mod ringswitch;
pub mod sumcheck;
pub mod timing;
pub mod typed;
pub mod util;

/// A deterministic generator for tests (SplitMix64).
#[cfg(test)]
pub(crate) mod testrng {
    use gf128::Gf128 as K;

    pub struct Rng(pub u64);

    impl Rng {
        pub fn u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        pub fn k(&mut self) -> K {
            K(((self.u64() as u128) << 64) | self.u64() as u128)
        }
        pub fn ks(&mut self, n: usize) -> Vec<K> {
            (0..n).map(|_| self.k()).collect()
        }
    }
}
