//! The commitment interface of the non-interactive pipeline: `ClearPcs` and `BitzPcs`.
//!
//! A commitment scheme here commits to `f⁺ ∈ [0, 2^b − 1]^{n_w}` and proves the claim
//! `(q, μ, β_w)`: `μ = Σ_x (f⁺_x mod q)·eq(β_w, x)` in `F_q` (the end of Π_IOR v1's
//! last round).

use bitz::params::{BudgetRow, Params as BitzParams};
use ff::FieldMont;
use ntt::Twiddles;
use transcript::{FrameHasher, Transcript};

use crate::field::{eq_table, from_canon};

/// Framed fields, as `serialize(params)` uses them.
pub fn framed(fields: &[&str]) -> Vec<u8> {
    let mut h = Vec::new();
    for f in fields {
        h.extend_from_slice(&(f.len() as u32).to_le_bytes());
        h.extend_from_slice(f.as_bytes());
    }
    h
}

pub trait ClaimPcs {
    type State;
    /// A short name (`clear`, `bitz`).
    fn name(&self) -> &'static str;
    /// The commitment's part of `serialize(params)` (docs/PROTOCOL.md §6.1: after Π_IOR's), after checking its
    /// parameter hypotheses for this `b` and `n_w = 2^{log_nw}`.
    fn params_fields(&self, b: u32, log_nw: usize) -> Result<Vec<u8>, String>;
    /// The commitment's rounds of the error budget (docs/PROTOCOL.md §6.8).
    fn budget(&self, b: u32, log_nw: usize) -> Result<Vec<BudgetRow>, String>;
    /// Commit to `f⁺` (length `2^{log_nw}`, entries `< 2^b`); returns the commitment bytes.
    /// Call `params_fields` first: an instance outside the scheme's hypotheses panics here.
    fn commit(&self, f_plus: Vec<u128>, b: u32, log_nw: usize) -> (Vec<u8>, Self::State);
    /// Prove the claim `(q, μ, β_w)`; may draw challenges from `tr`.
    fn open(&self, st: Self::State, q: u128, beta_w: &[u128], mu: u128, tr: &mut Transcript)
    -> Vec<u8>;
    #[allow(clippy::too_many_arguments)]
    fn verify(
        &self,
        commitment: &[u8],
        b: u32,
        log_nw: usize,
        q: u128,
        beta_w: &[u128],
        mu: u128,
        opening: &[u8],
        tr: &mut Transcript,
    ) -> Result<(), String>;
}

/// A scaffold, not a contribution: the commitment is a hash of `f⁺`, and the opening is `f⁺`
/// itself. The verifier checks the hash, the range `[0, 2^b − 1]` (which BitZ's exact binding
/// guarantees), and recomputes `μ`. It makes the Spain side testable before BitZ exists, and
/// later serves as a differential oracle for BitZ.
pub struct ClearPcs;

const CLEAR_ID: &str = "clear-pcs-v1";

fn clear_digest(b: u32, log_nw: usize, f_plus: &[u128]) -> [u8; 32] {
    let mut h = FrameHasher::new();
    h.field(CLEAR_ID.as_bytes());
    h.field(&b.to_le_bytes());
    h.field(&(log_nw as u64).to_le_bytes());
    h.begin_field(f_plus.len() as u64 * 16);
    for x in f_plus {
        h.piece(&x.to_le_bytes());
    }
    h.finish()
}

/// `Σ_x (f⁺_x mod q)·eq(β_w, x)` in `F_q`, canonical.
pub fn claim_value(q: u128, beta_w: &[u128], f_plus: &[u128]) -> Result<u128, String> {
    let m = FieldMont::new(q);
    let beta: Vec<_> = beta_w.iter().map(|x| from_canon(&m, *x)).collect::<Result<_, _>>()?;
    let eq = eq_table(&m, &beta);
    if eq.len() != f_plus.len() {
        return Err("claim: length mismatch".into());
    }
    let acc = f_plus.iter().zip(&eq).fold(m.zero(), |a, (f, e)| m.add(a, m.mul(m.to_mont(*f), *e)));
    Ok(m.to_normal(acc))
}

impl ClaimPcs for ClearPcs {
    type State = Vec<u128>;

    fn name(&self) -> &'static str {
        "clear"
    }

    fn params_fields(&self, b: u32, _log_nw: usize) -> Result<Vec<u8>, String> {
        if b == 0 || b > 128 {
            return Err(format!("hypothesis: 1 ≤ b ≤ 128 (b = {b})"));
        }
        Ok(framed(&[CLEAR_ID]))
    }

    /// A scaffold with no soundness error of its own: the opening is the witness.
    fn budget(&self, _b: u32, _log_nw: usize) -> Result<Vec<BudgetRow>, String> {
        Ok(vec![])
    }

    fn commit(&self, f_plus: Vec<u128>, b: u32, log_nw: usize) -> (Vec<u8>, Vec<u128>) {
        assert_eq!(f_plus.len(), 1 << log_nw);
        (clear_digest(b, log_nw, &f_plus).to_vec(), f_plus)
    }

    fn open(&self, st: Vec<u128>, _q: u128, _beta_w: &[u128], _mu: u128, _tr: &mut Transcript) -> Vec<u8> {
        st.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn verify(
        &self,
        commitment: &[u8],
        b: u32,
        log_nw: usize,
        q: u128,
        beta_w: &[u128],
        mu: u128,
        opening: &[u8],
        _tr: &mut Transcript,
    ) -> Result<(), String> {
        let n_w = 1usize << log_nw;
        if opening.len() != n_w * 16 {
            return Err(format!("clear-pcs: opening has {} bytes, expected {}", opening.len(), n_w * 16));
        }
        if beta_w.len() != log_nw {
            return Err("clear-pcs: β_w has the wrong length".into());
        }
        let f_plus: Vec<u128> =
            opening.chunks_exact(16).map(|c| u128::from_le_bytes(c.try_into().unwrap())).collect();
        if b < 128 && f_plus.iter().any(|x| x >> b != 0) {
            return Err("clear-pcs: an entry of f⁺ is outside [0, 2^b − 1]".into());
        }
        if clear_digest(b, log_nw, &f_plus).as_slice() != commitment {
            return Err("clear-pcs: opening does not match the commitment".into());
        }
        if claim_value(q, beta_w, &f_plus)? != mu {
            return Err("clear-pcs: μ ≠ Σ f⁺_x·eq(β_w, x)".into());
        }
        Ok(())
    }
}

/// BitZ (docs/PROTOCOL.md §5; the `bitz` crate). The commitment is the Merkle root of
/// Ligerito's level-0 oracle `F` (32 bytes); the opening is the Π_BitZ proof in its canonical
/// bytes (`bitz::pcs::Proof::to_bytes`).
pub struct BitzPcs;

pub struct BitzState {
    params: BitzParams,
    tw: Twiddles,
    committed: bitz::pcs::Committed,
}

impl ClaimPcs for BitzPcs {
    type State = BitzState;

    fn name(&self) -> &'static str {
        "bitz"
    }

    /// BitZ's `serialize(params)` fields (docs/PROTOCOL.md §6.1), after `assert_parameters()`.
    fn params_fields(&self, b: u32, log_nw: usize) -> Result<Vec<u8>, String> {
        Ok(BitzParams::new(log_nw, b)?.bytes())
    }

    fn budget(&self, b: u32, log_nw: usize) -> Result<Vec<BudgetRow>, String> {
        Ok(BitzParams::new(log_nw, b)?.error_budget())
    }

    fn commit(&self, f_plus: Vec<u128>, b: u32, log_nw: usize) -> (Vec<u8>, BitzState) {
        let params = BitzParams::new(log_nw, b).expect("BitZ parameters (checked by params_fields)");
        let tw = params.lig.twiddles();
        let (root, committed) = bitz::pcs::commit(&params, &tw, &f_plus).expect("f⁺ in range (checked by the prover)");
        (root.to_vec(), BitzState { params, tw, committed })
    }

    fn open(&self, st: BitzState, q: u128, beta_w: &[u128], _mu: u128, tr: &mut Transcript) -> Vec<u8> {
        bitz::pcs::prove(&st.params, &st.tw, &st.committed, q, beta_w, tr).to_bytes()
    }

    fn verify(
        &self,
        commitment: &[u8],
        b: u32,
        log_nw: usize,
        q: u128,
        beta_w: &[u128],
        mu: u128,
        opening: &[u8],
        tr: &mut Transcript,
    ) -> Result<(), String> {
        let params = BitzParams::new(log_nw, b)?;
        let root: [u8; 32] = commitment.try_into().map_err(|_| "bitz: the commitment is not a 32-byte root".to_string())?;
        let proof = bitz::pcs::Proof::from_bytes(opening)?;
        bitz::pcs::verify(&params, &params.lig.twiddles(), &root, q, mu, beta_w, &proof, tr)
    }
}
