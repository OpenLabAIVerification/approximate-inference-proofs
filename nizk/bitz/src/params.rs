//! Π_BitZ's derived sizes, `assert_parameters()` and `error_budget()` (docs/PROTOCOL.md §3.11,
//! §5.1.2, §6.8).
//!
//! From the committed witness count `n_w = 2^{k_w}` and the bit width `b`: `b̄` (the smallest power
//! of two `≥ b`), `ℓ = n_w·b̄`, `L = log ℓ`, `r₁ = ⌈θ·L⌉ − 1` with `θ = 0.6`, `r₂ = L − r₁`,
//! `a = 128 − r₁`, `n′ = L − 7`, the Round-1 grinding `max(0, r₁ − 18)`, and Ligerito's shape
//! (`ligerito::Params::compact_shape`, the smallest expected proof).

use crate::ligerito;

/// `θ = 6/10`.
pub const THETA_NUM: usize = 6;
pub const THETA_DEN: usize = 10;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Params {
    pub b: u32,
    pub b_bar: u32,
    /// `n_w = 2^{k_w}`.
    pub k_w: usize,
    /// `L = log ℓ`.
    pub l: usize,
    pub r1: usize,
    pub r2: usize,
    pub n_prime: usize,
    /// `P′` = the primes in `[2^{a−1}, 2^a)`.
    pub a: u32,
    /// Round-1 grinding bits.
    pub grind1: u32,
    pub lig: ligerito::Params,
}

impl Params {
    /// Derive the parameters and check the hypotheses (docs/PROTOCOL.md §3.11) that concern Π_BitZ:
    /// `b ≤ 128`, `ℓ ≤ 2^64`, `ℓ₁ ≤ n_w`, `r₂ ≥ 7`, and every Ligerito block either
    /// `N_i ≤ 2^28` or ground. The Spain-side ones (`m, n ≤ 2^32`, `N_X, D ≤ 2^96`) are checked by
    /// Π_IOR's statement.
    pub fn new(k_w: usize, b: u32) -> Result<Self, String> {
        if b == 0 || b > 128 {
            return Err(format!("assert_parameters: 1 ≤ b ≤ 128 fails (b = {b})"));
        }
        let b_bar = b.next_power_of_two();
        let l = k_w + b_bar.trailing_zeros() as usize;
        if l > 64 {
            return Err("assert_parameters: ℓ ≤ 2^64 fails".into());
        }
        let r1 = (THETA_NUM * l).div_ceil(THETA_DEN).saturating_sub(1);
        let r2 = l - r1;
        if r1 > k_w {
            return Err(format!("assert_parameters: ℓ₁ = 2^{r1} ≤ n_w = 2^{k_w} fails"));
        }
        if r2 < 7 || l < 8 {
            return Err(format!("assert_parameters: r₂ ≥ 7 fails (L = {l}, r₂ = {r2})"));
        }
        if r1 == 0 {
            return Err("assert_parameters: r₁ ≥ 1 (at least one GKR layer)".into());
        }
        let n_prime = l - 7;
        let lig = ligerito::Params::compact_shape(n_prime);
        Ok(Params {
            b,
            b_bar,
            k_w,
            l,
            r1,
            r2,
            n_prime,
            a: 128 - r1 as u32,
            grind1: r1.saturating_sub(18) as u32,
            lig,
        })
    }

    /// Replace Ligerito's shape. Any shape meeting §5.9's constraints is sound; it must fold
    /// `n′` variables. Levels with `N_i > 2^28` grind, and the budget shows it.
    pub fn with_ligerito(mut self, levels: Vec<(usize, usize)>) -> Result<Self, String> {
        self.lig = ligerito::Params::new(self.n_prime, levels)?;
        self.lig.check(self.n_prime)?;
        Ok(self)
    }

    pub fn l1(&self) -> usize {
        1 << self.r1
    }

    pub fn l2(&self) -> usize {
        1 << self.r2
    }

    /// `serialize(params)` for `st₀`: every parameter that changes the transcript.
    pub fn bytes(&self) -> Vec<u8> {
        let mut fields: Vec<String> = vec![
            "bitz-v1".into(),
            "field=gf2^128-ghash".into(),
            "zeta=x".into(),
            format!("b={}", self.b),
            format!("b_bar={}", self.b_bar),
            format!("k_w={}", self.k_w),
            format!("theta={THETA_NUM}/{THETA_DEN}"),
            format!("r1={}", self.r1),
            format!("r2={}", self.r2),
            format!("grind1={}", self.grind1),
            format!("rate=1/{}", 1 << ligerito::LOG_INV_RATE),
        ];
        for (i, ((c, k), t)) in self.lig.levels.iter().zip(&self.lig.queries).enumerate() {
            fields.push(format!("lig{i}=c{c},k{k},t{t},grind{}", self.lig.grind_bits(i)));
        }
        let mut out = Vec::new();
        for f in fields {
            out.extend_from_slice(&(f.len() as u32).to_le_bytes());
            out.extend_from_slice(f.as_bytes());
        }
        out
    }
}

/// One round of the error budget (docs/PROTOCOL.md §6.8): `log₂` of its error before grinding, its
/// grinding bits, and how many rounds of this kind there are.
#[derive(Clone, Debug, PartialEq)]
pub struct BudgetRow {
    pub round: String,
    pub log2_error: f64,
    pub grinding: u32,
    pub count: usize,
}

impl BudgetRow {
    pub fn after_grinding(&self) -> f64 {
        self.log2_error - self.grinding as f64
    }
}

fn row(round: impl Into<String>, log2_error: f64, grinding: u32, count: usize) -> BudgetRow {
    BudgetRow { round: round.into(), log2_error, grinding, count }
}

/// A lower bound on `log₂|P|`, `|P| = π(2^128) − π(2^127)`, from Dusart's bounds
/// `x/ln x·(1 + 1/ln x) ≤ π(x) ≤ x/ln x·(1 + 1/ln x + 2.51/ln²x)` (`x ≥ 355991`).
pub fn log2_p_lower() -> f64 {
    let pi_lo = |lx: f64, x_log2: f64| x_log2 - lx.log2() + (1.0 + 1.0 / lx).log2();
    let pi_hi = |lx: f64, x_log2: f64| x_log2 - lx.log2() + (1.0 + 1.0 / lx + 2.51 / (lx * lx)).log2();
    let (l128, l127) = (128.0 * std::f64::consts::LN_2, 127.0 * std::f64::consts::LN_2);
    let lo = pi_lo(l128, 128.0);
    let hi = pi_hi(l127, 127.0);
    // log₂(2^lo − 2^hi) = lo + log₂(1 − 2^{hi−lo})
    lo + (1.0 - 2f64.powf(hi - lo)).log2()
}

/// Π_IOR's rows with the instance-independent bounds of §6.8. The `q ← P` row uses the uniform
/// bound `9/|P|`; Π_IOR's own budget may replace it by the instance's `⌊log_{2^127} U′⌋/|P|`.
pub fn ior_rows_uniform(sumcheck1_rounds: usize, sumcheck2_rounds: usize) -> Vec<BudgetRow> {
    vec![
        row("Π_IOR q ← P (uniform bound 9/|P|)", 9f64.log2() - log2_p_lower(), 0, 1),
        row("Π_IOR sum-check 1 round", 4f64.log2() - 127.0, 0, sumcheck1_rounds),
        row("Π_IOR γ", -126.0, 0, 1),
        row("Π_IOR sum-check 2 round", -126.0, 0, sumcheck2_rounds),
    ]
}

impl Params {
    /// The rounds of Π_BitZ (docs/PROTOCOL.md §6.8).
    pub fn error_budget(&self) -> Vec<BudgetRow> {
        let l = self.l as f64;
        let kappa0 = (5.0 * std::f64::consts::LN_2 / 3.0 * (257.0 + l)).log2() + self.r1 as f64 - 127.0;
        let mut rows = vec![
            row("BitZ Round 1 q′ ← P′ (κ₀)", kappa0, self.grind1, 1),
            row("GKR α⁽⁰⁾", (self.r2 as f64).log2() - 128.0, 0, 1),
            row("GKR sum-check round", 3f64.log2() - 128.0, 0, (0..self.r1).map(|i| i + self.r2).sum()),
            row("GKR unification β⁽ⁱ⁾", -128.0, 0, self.r1),
            row("preliminary sum-check round", -127.0, 0, self.l),
            row("ring-switch batching r″", 7f64.log2() - 128.0, 0, 1),
            row("ring-switch sum-check round", -127.0, 0, self.n_prime),
        ];
        let lig = &self.lig;
        for i in 0..=lig.r() {
            let n_i = lig.log_n(i) as f64;
            rows.push(row(format!("Ligerito level {i} sum-check round"), n_i.max(1.0) - 128.0, lig.grind_bits(i), lig.c(i)));
            if i >= 1 {
                rows.push(row(format!("Ligerito batching β_{i}"), (lig.queries[i - 1] as f64).log2() - 128.0, 0, 1));
            }
            rows.push(row(format!("Ligerito queries, level {i}"), lig.queries[i] as f64 * (5f64 / 8.0).log2(), 0, 1));
        }
        rows
    }

    /// `error_budget()`'s assertion: every round at most `2^{−100}` after grinding.
    pub fn assert_budget(&self) -> Result<(), String> {
        for r in self.error_budget() {
            if r.after_grinding() > -100.0 {
                return Err(format!("error budget: {} at 2^{:.2} after grinding", r.round, r.after_grinding()));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derived_sizes_match_the_plan_table() {
        // (n_w, ℓ, r₁, r₂, grinding) for four sizes.
        for (k_w, l, r1, r2, g) in [(14, 21, 12, 9, 0), (17, 24, 14, 10, 0), (21, 28, 16, 12, 0), (26, 33, 19, 14, 1)] {
            let p = Params::new(k_w, 128).unwrap();
            assert_eq!((p.l, p.r1, p.r2, p.grind1), (l, r1, r2, g), "k_w = {k_w}");
            assert_eq!(p.n_prime, l - 7);
            assert_eq!(p.a, 128 - r1 as u32);
        }
        // §6.8: at L = 32, r₁ = 19 and γ = 1.
        let p = Params::new(25, 128).unwrap();
        assert_eq!((p.r1, p.grind1), (19, 1));
        // b̄ < 128.
        let p = Params::new(10, 64).unwrap();
        assert_eq!((p.b_bar, p.l), (64, 16));
        assert_eq!(Params::new(10, 81).unwrap().b_bar, 128);
    }

    #[test]
    fn assert_parameters_rejects_what_the_hypotheses_exclude() {
        assert!(Params::new(10, 129).is_err());
        assert!(Params::new(10, 0).is_err());
        assert!(Params::new(2, 128).is_err(), "r₂ ≥ 7 or ℓ₁ ≤ n_w");
        assert!(Params::new(58, 128).is_err(), "ℓ > 2^64");
        assert!(Params::new(57, 128).is_ok(), "ℓ = 2^64 is allowed");
    }

    #[test]
    fn every_round_is_within_2_to_the_minus_100_from_2_21_to_2_33() {
        assert!(log2_p_lower() > 120.0 && log2_p_lower() < 121.0, "{}", log2_p_lower());
        for r in ior_rows_uniform(30, 22) {
            assert!(r.after_grinding() <= -100.0, "{r:?}");
        }
        assert!(ior_rows_uniform(1, 1)[0].log2_error < -116.6, "9/|P| < 2^−116.6");
        for k_w in 14..=26 {
            let p = Params::new(k_w, 128).unwrap();
            p.assert_budget().unwrap_or_else(|e| panic!("k_w = {k_w}: {e}"));
        }
        // A shape with a level N_0 = 2^29 > 2^28: allowed, and the budget shows its
        // grinding, which keeps it within 2^−100.
        let p = Params::new(28, 128).unwrap().with_ligerito(vec![(1, 27), (7, 20), (7, 13), (3, 10)]).unwrap();
        assert_eq!(p.lig.grind_bits(0), 1);
        let row = p.error_budget().into_iter().find(|r| r.round == "Ligerito level 0 sum-check round").unwrap();
        assert_eq!((row.log2_error, row.grinding), (-99.0, 1));
        p.assert_budget().unwrap();
        assert!(p.bytes().windows(6).any(|w| w == b"grind1"), "the grinding bits are in the parameter bytes");
        // A shape breaking the constraints, or too few queries, is refused before use.
        assert!(Params::new(28, 128).unwrap().with_ligerito(vec![(0, 28)]).is_err());
        let mut bad = Params::new(14, 128).unwrap().lig;
        bad.queries[0] = 147;
        assert!(bad.check(14).is_err());
        assert!(Params::new(14, 128).unwrap().lig.check(14).is_ok());
        assert!(Params::new(14, 128).unwrap().lig.check(15).is_err(), "n′ must match");
        // κ₀ needs its grinding at L = 33: without it the round is above 2^−100.
        let p = Params::new(26, 128).unwrap();
        let r1 = &p.error_budget()[0];
        assert!(r1.log2_error > -100.0 && r1.after_grinding() <= -100.0, "{r1:?}");
    }
}
