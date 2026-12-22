//! `--pcs clear|bitz`: the commitment used by the binaries under protocol v1.

use std::path::Path;

use bitz::params::BudgetRow;

use crate::Timings;
use crate::pcs::{BitzPcs, ClearPcs};
use crate::proof::Proof;
use crate::prover::{Config, ProverOutput};
use crate::statement::Statement;
use crate::verifier::Instance;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Pcs {
    /// The scaffold: the opening is `f⁺` itself.
    Clear,
    /// BitZ (docs/PROTOCOL.md §5).
    Bitz,
}

impl Pcs {
    pub fn name(self) -> &'static str {
        match self {
            Pcs::Clear => "clear",
            Pcs::Bitz => "bitz",
        }
    }

    pub fn prove(self, model: &str, data_dir: &Path, cfg: &Config) -> Result<ProverOutput, String> {
        match self {
            Pcs::Clear => crate::prover::prove(model, data_dir, cfg, &ClearPcs),
            Pcs::Bitz => crate::prover::prove(model, data_dir, cfg, &BitzPcs),
        }
    }

    pub fn verify(self, stmt: &Statement, inst: &Instance, proof: &Proof) -> Result<Timings, String> {
        match self {
            Pcs::Clear => crate::verifier::verify(stmt, inst, proof, &ClearPcs),
            Pcs::Bitz => crate::verifier::verify(stmt, inst, proof, &BitzPcs),
        }
    }

    /// The instance's whole error budget (Π_IOR, then the commitment), asserted.
    pub fn budget(self, stmt: &Statement) -> Result<Vec<BudgetRow>, String> {
        match self {
            Pcs::Clear => crate::budget::check(stmt, &ClearPcs),
            Pcs::Bitz => crate::budget::check(stmt, &BitzPcs),
        }
    }

    /// For the binaries' output: the tightest round of the budget under BitZ. Proofs under the
    /// ClearPcs scaffold are not covered by the 100-bit statement, so none is reported.
    pub fn budget_json(self, stmt: &Statement) -> serde_json::Value {
        match self {
            Pcs::Clear => serde_json::json!("not covered: ClearPcs is a scaffold, outside the 100-bit statement"),
            Pcs::Bitz => match self.budget(stmt) {
                Ok(rows) => crate::budget::worst(&rows)
                    .map(|r| serde_json::json!({"round": r.round, "log2_after_grinding": r.after_grinding()}))
                    .unwrap_or(serde_json::Value::Null),
                Err(e) => serde_json::json!({"error": e}),
            },
        }
    }
}
