//! The non-interactive Spain pipeline: Π_IOR (Spain's back-end with DARK removed) followed by a
//! commitment opening, compiled with Fiat–Shamir.
//!
//! Protocol v1 (Π_IOR v1) is not described in docs/PROTOCOL.md, which specifies v2 (`v2`, the
//! default of `ni-prove` and `ni-verify`); both share the transcript (docs/PROTOCOL.md §6) and the
//! BitZ commitment (docs/PROTOCOL.md §5). This crate reuses the
//! artifact's witness generation, matrices, field and sum-check code, and leaves the interactive
//! DARK pipeline untouched. It holds the commitment
//! interface with its implementations (`ClearPcs`, `BitzPcs`).

pub mod blocks;
pub mod budget;
pub mod exact;
pub mod field;
pub mod public;
pub mod pcs;
pub mod proof;
pub mod prover;
pub mod select;
pub mod statement;
pub mod v2;
pub mod verifier;

use std::time::Instant;

/// Wall-clock seconds per named phase, in order.
#[derive(Clone, Debug, Default)]
pub struct Timings(pub Vec<(&'static str, f64)>);

impl Timings {
    pub fn push(&mut self, name: &'static str, since: Instant) {
        self.0.push((name, since.elapsed().as_secs_f64()));
    }
    pub fn total(&self) -> f64 {
        self.0.iter().map(|(_, s)| s).sum()
    }
    pub fn json(&self) -> serde_json::Value {
        serde_json::Value::Object(
            self.0.iter().map(|(k, v)| (k.to_string(), serde_json::json!(v))).collect(),
        )
    }
}
