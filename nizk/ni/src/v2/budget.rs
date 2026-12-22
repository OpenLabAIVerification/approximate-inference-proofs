//! `error_budget()` of v2 (docs/PROTOCOL.md §6.8): Π_IOR's and Π_prod's rows, then the rows of the two BitZ
//! openings, weights first. Prover and verifier assert, before the transcript, that every row is
//! at most `2^{−100}` after grinding.
//!
//! The bounds are **uniform over the admissible class** (docs/PROTOCOL.md §2.6): the `q ← P` row is
//! `t(F_g, r_0)/|P|` with `t = ⌊(544 + 4·(F_g + r_0))/127⌋`, a function of the parameters only,
//! never of an instance's own sizes. `1/|P|` is the proved bound `146.72·2^{−127}`, not the
//! estimate from the prime number theorem that v1's `error_budget()` uses.

use bitz::params::BudgetRow;

use super::instance::Instance;

/// `log₂` of the proved bound `1/|P| < 146.72·2^{−127}` (`|P| > 2^{119.80}`).
pub fn log2_inv_p() -> f64 {
    146.72f64.log2() - 127.0
}

/// `t = ⌊(544 + 4·(F_g + r_0))/127⌋` (docs/PROTOCOL.md §6.8, Appendix B), valid for
/// `24 ≤ r_0 ≤ 58`.
pub fn t_floor(f_g: u32, r0: i64) -> u64 {
    ((544 + 4 * (f_g as i64 + r0)) / 127) as u64
}

fn row(round: impl Into<String>, log2_error: f64, count: usize) -> BudgetRow {
    BudgetRow { round: round.into(), log2_error, grinding: 0, count }
}

/// Π_IOR's and Π_prod's rows of the error budget (docs/PROTOCOL.md §6.8, Appendix B) for this instance's parameters. No IOR round is
/// ground.
pub fn ior_rows(inst: &Instance) -> Result<Vec<BudgetRow>, String> {
    let (f_g, r0) = (inst.par.grids.f_g(), inst.r0());
    if !(24..=58).contains(&r0) {
        return Err(format!("error budget: the q ← P row needs 24 ≤ r_0 ≤ 58 (r_0 = {r0})"));
    }
    let t = t_floor(f_g, r0);
    let l = &inst.layout;
    let mut rows = vec![
        row(format!("Π_IOR q ← P (t = {t} at F_g = {f_g}, r_0 = {r0})"), (t as f64).log2() + log2_inv_p(), 1),
        row("Π_IOR zero-check (τ, λ)", ((inst.s + 1) as f64).log2() - 127.0, 1),
        row("Π_IOR sum-check 1 round", 4f64.log2() - 127.0, inst.s),
        row("Π_IOR γ", 5f64.log2() - 127.0, 1),
        row("Π_IOR sum-check 2 round", 2f64.log2() - 127.0, l.k),
    ];
    if inst.kappa() > 0 {
        rows.push(row("Π_prod product sum-check round", 2f64.log2() - 127.0, inst.kappa()));
    }
    rows.push(row("Π_prod batching φ", -127.0, 1));
    rows.push(row("Π_prod claim reduction round", 2f64.log2() - 127.0, l.theta.k + l.w.k));
    Ok(rows)
}

/// The whole budget, asserted: every row at most `2^{−100}` after grinding, both openings
/// included.
pub fn check(inst: &Instance) -> Result<Vec<BudgetRow>, String> {
    let mut rows = ior_rows(inst)?;
    rows.extend(inst.theta.params.error_budget());
    rows.extend(inst.w.error_budget());
    if let Some(r) = rows.iter().find(|r| r.after_grinding() > -100.0) {
        return Err(format!("error budget: {} at 2^{:.2} after grinding", r.round, r.after_grinding()));
    }
    Ok(rows)
}

/// The tightest row after grinding.
pub fn worst(rows: &[BudgetRow]) -> Option<&BudgetRow> {
    rows.iter().max_by(|a, b| a.after_grinding().total_cmp(&b.after_grinding()))
}
