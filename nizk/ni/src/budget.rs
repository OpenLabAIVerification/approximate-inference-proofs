//! `error_budget()` for one instance (docs/PROTOCOL.md §6.8): Π_IOR's rounds, with the instance's own
//! `κ_q = ⌊log_{2^127} U′⌋/|P|` (Theorem 5.1, Cor 6.3(a)), then the commitment's rounds. Prover
//! and verifier both assert, before the transcript, that every round is at most `2^{−100}` after
//! grinding.

use bitz::params::{BudgetRow, log2_p_lower};
use rug::Integer;

use crate::pcs::ClaimPcs;
use crate::statement::{N_X_BITS, Statement};

/// `⌊log_{2^127} U′⌋` with `U′ = m·n²·N_max⁴·(n·N_max² + D²)² + D^8` and
/// `N_max = max(N_X, 2^{b−1}, D)`. Since `min P > 2^127`, this bounds `⌊log_{min P} U′⌋`.
pub fn log_p_u_prime(m: usize, n: usize, b: u32, d_bits: u32) -> u32 {
    let nmax_bits = N_X_BITS.max(b - 1).max(d_bits);
    let nmax = Integer::from(1) << nmax_bits;
    let d = Integer::from(1) << d_bits;
    let n_i = Integer::from(n);
    let nm2 = Integer::from(&nmax * &nmax);
    let inner = Integer::from(&n_i * &nm2) + Integer::from(&d * &d);
    let u = Integer::from(m) * &n_i * &n_i * &nm2 * &nm2 * Integer::from(&inner * &inner) + (Integer::from(1) << (8 * d_bits));
    (u.significant_bits() - 1) / 127
}

/// Π_IOR's rows for this statement: `q ← P` with the instance's `κ_q`, the first sum-check
/// (`s` rounds, degree 4), `γ`, and the second sum-check (`k` rounds, degree 2).
pub fn ior_rows(stmt: &Statement) -> Vec<BudgetRow> {
    let l = &stmt.layout;
    let e = log_p_u_prime(l.m, l.n, stmt.b, stmt.d_bits);
    let mut rows = bitz::params::ior_rows_uniform(l.s, l.k);
    rows[0] = BudgetRow {
        round: format!("Π_IOR q ← P (instance: ⌊log_{{2^127}} U′⌋ = {e})"),
        log2_error: (e as f64).log2() - log2_p_lower(),
        grinding: 0,
        count: 1,
    };
    rows
}

/// The whole budget, asserted: every round `≤ 2^{−100}` after grinding.
pub fn check<P: ClaimPcs>(stmt: &Statement, pcs: &P) -> Result<Vec<BudgetRow>, String> {
    let mut rows = ior_rows(stmt);
    rows.extend(pcs.budget(stmt.b, stmt.layout.k_w)?);
    if let Some(r) = rows.iter().find(|r| r.after_grinding() > -100.0) {
        return Err(format!("error budget: {} at 2^{:.2} after grinding", r.round, r.after_grinding()));
    }
    Ok(rows)
}

/// The tightest round after grinding.
pub fn worst(rows: &[BudgetRow]) -> Option<&BudgetRow> {
    rows.iter().max_by(|a, b| a.after_grinding().total_cmp(&b.after_grinding()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kappa_q_exponent_is_at_most_9_under_the_hypotheses() {
        // With b ≤ 128, ⌊log_{min P} U′⌋ ≤ 9, at the largest m, n.
        assert!(log_p_u_prime(1 << 32, 1 << 32, 128, 96) <= 9);
        // GPT-2 seq-2's sizes at b = 128, D = 2^75.
        let e = log_p_u_prime(1 << 22, 1 << 22, 128, 75);
        assert!((7..=9).contains(&e), "{e}");
        assert!(((e as f64).log2() - log2_p_lower()) < -116.6);
    }
}
