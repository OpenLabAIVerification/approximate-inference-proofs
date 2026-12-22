//! Π_BitZ end to end (docs/PROTOCOL.md §5; [BitZ] Construction 4.3): commit to
//! `f⁺ ∈ [0, 2^b)^{n_w}` through its bits, and prove the claim `(q, μ, β_w)`, i.e.
//! `f̃⁺(β_w) ≡ μ (mod q)`.
//!
//! **Commitment** (§5.1.2–§5.1.4; section numbers are docs/PROTOCOL.md's): the bits `g[x·b̄ + t]` of `f⁺`, packed 128 to an element of `K` (`t′`), then
//! Ligerito's level-0 oracle `F = U_0`. Π_IOR absorbs its root as `ior/commitment`.
//!
//! **Opening**, in §6.7's order:
//! 1. the tensor split (§5.3), no messages: `u1[row] = eq(β_hi, row)`,
//!    `u2[col] = eq(β_lo, x_lo)·2^t` (`t < b`) over `F_q`;
//! 2. Round 1 (§5.4): `μ′` (`bitz/mu_prime`), grinding `max(0, r₁ − 18)` bits under that label,
//!    `q′ ← P′` (`bitz/qprime`);
//! 3. Round 2 (§5.5): the column sums `μ_col` (`bitz/mu_col`, one message of `ℓ₂` integers);
//! 4. GKR (§5.6), giving `⟨τ, g⟩ = θ_lin`;
//! 5. the preliminary sum-check and the ring switch (§5.7–§5.8), giving `t̃′(r′) = s′`;
//! 6. Ligerito (§5.9) on the committed `t′`.
//!
//! Labels are those of docs/PROTOCOL.md §6.6.

use gf128::Gf128 as K;
use merkle::Digest;
use ntt::Twiddles;
use rayon::prelude::*;
use rug::Integer;
use transcript::Transcript;
use transcript::encode::int_bytes;

use crate::fq::Fq;
use crate::params::Params;
use crate::{gkr, ligerito, ringswitch, timing};

/// `t′ = Pack(g)` (§5.1.3). Every `f⁺[x]` must be below `2^b`.
pub fn pack(p: &Params, f_plus: &[u128]) -> Result<Vec<K>, String> {
    if f_plus.len() != 1 << p.k_w {
        return Err(format!("Π_BitZ: {} committed values, expected n_w = 2^{}", f_plus.len(), p.k_w));
    }
    if p.b < 128 && f_plus.par_iter().any(|x| x >> p.b != 0) {
        return Err(format!("Π_BitZ: a committed value is not below 2^{}", p.b));
    }
    if p.b_bar == 128 {
        return Ok(f_plus.par_iter().map(|x| K(*x)).collect());
    }
    let per = 128 / p.b_bar as usize;
    Ok(f_plus
        .par_chunks(per)
        .map(|xs| K(xs.iter().enumerate().fold(0u128, |w, (i, x)| w | (x << (i * p.b_bar as usize)))))
        .collect())
}

/// The prover's state after committing.
pub struct Committed {
    pub t_prime: Vec<K>,
    state: ligerito::CommitState,
}

pub fn commit(p: &Params, tw: &Twiddles, f_plus: &[u128]) -> Result<(Digest, Committed), String> {
    let _total = timing::span("commit/0_total");
    let sp = timing::span("commit/1_pack");
    let t_prime = pack(p, f_plus)?;
    drop(sp);
    Ok(commit_packed(p, tw, t_prime))
}

pub fn commit_packed(p: &Params, tw: &Twiddles, t_prime: Vec<K>) -> (Digest, Committed) {
    let (root, state) = ligerito::commit(&p.lig, tw, &t_prime);
    (root, Committed { t_prime, state })
}

/// The tensor split (§5.3): `u1 ∈ F_q^{ℓ₁}` and `u2 ∈ F_q^{ℓ₂}`, canonical.
pub fn tensor_split(p: &Params, fq: &Fq, beta_w: &[u128]) -> (Vec<u128>, Vec<u128>) {
    let (lo, hi) = beta_w.split_at(p.k_w - p.r1);
    let u1 = fq.eq_table(hi);
    let e_lo = fq.eq_table(lo);
    let log_bbar = p.b_bar.trailing_zeros();
    let u2 = (0..p.l2())
        .map(|col| {
            let (x_lo, t) = (col >> log_bbar, (col & (p.b_bar as usize - 1)) as u32);
            if t < p.b { fq.mul(e_lo[x_lo], 1u128 << t) } else { 0 }
        })
        .collect();
    (u1, u2)
}

/// The words of row `row` of `H` (`ℓ₂/128` of them; `r₂ ≥ 7`).
fn row_words<'a>(p: &Params, bits: &'a [K], row: usize) -> &'a [K] {
    let w = p.l2() / 128;
    &bits[row * w..(row + 1) * w]
}

/// `μ′ = Σ_{row,col} lift(u1[row])·lift(u2[col])·H[row][col]` (§5.4).
pub fn round1_sum(p: &Params, bits: &[K], u1: &[u128], u2: &[u128]) -> Integer {
    let rows: Vec<(u128, u128)> = (0..p.l1())
        .into_par_iter()
        .map(|row| {
            // Σ_col u2[col]·H[row][col] < ℓ₂·2^128, as (hi, lo).
            let (mut hi, mut lo) = (0u128, 0u128);
            for (j, w) in row_words(p, bits, row).iter().enumerate() {
                let mut b = w.0;
                while b != 0 {
                    let col = j * 128 + b.trailing_zeros() as usize;
                    let (s, c) = lo.overflowing_add(u2[col]);
                    lo = s;
                    hi += c as u128;
                    b &= b - 1;
                }
            }
            (hi, lo)
        })
        .collect();
    rows.iter()
        .zip(u1)
        .fold(Integer::new(), |acc, ((hi, lo), u)| acc + Integer::from(*u) * ((Integer::from(*hi) << 128) + *lo))
}

/// `μ_col = Σ_row λ[row]·H[row][col]` (§5.5). Each is below `(q′−1)·ℓ₁ < 2^128`.
pub fn column_sums(p: &Params, bits: &[K], lambda: &[u128]) -> Vec<u128> {
    let words_per_row = p.l2() / 128;
    (0..words_per_row)
        .into_par_iter()
        .flat_map_iter(|j| {
            let mut acc = [0u128; 128];
            for (row, lam) in lambda.iter().enumerate() {
                let mut b = bits[row * words_per_row + j].0;
                while b != 0 {
                    acc[b.trailing_zeros() as usize] += *lam;
                    b &= b - 1;
                }
            }
            acc.into_iter()
        })
        .collect()
}

fn integer_bytes(x: &Integer) -> Vec<u8> {
    int_bytes(*x < 0, &x.to_digits::<u8>(rug::integer::Order::Lsf))
}

fn mu_col_bytes(mu_col: &[u128]) -> Vec<u8> {
    mu_col.iter().flat_map(|m| integer_bytes(&Integer::from(*m))).collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    pub mu_prime: Integer,
    /// The Round-1 grinding nonce, present iff `r₁ > 18`.
    pub nonce: Option<u64>,
    pub mu_col: Vec<u128>,
    pub gkr: gkr::Proof,
    pub rs: ringswitch::Proof,
    pub lig: ligerito::Proof,
}

impl Proof {
    /// Sizes in bytes by part: Rounds 1–2, GKR, ring switch (with the preliminary sum-check),
    /// Ligerito.
    pub fn size_bytes(&self) -> [usize; 4] {
        let rounds = integer_bytes(&self.mu_prime).len() + 8 * self.nonce.is_some() as usize + mu_col_bytes(&self.mu_col).len();
        [rounds, self.gkr.size_bytes(), self.rs.size_bytes(), self.lig.size_bytes()]
    }
}

/// How a test prover departs from the protocol. The honest prover uses [`Cheat::None`].
#[derive(Clone, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum Cheat {
    None,
    /// Send `μ′ + δ` and continue consistently.
    MuPrimePlus(Integer),
    /// Add `q′` to `μ_col[col]` (which keeps the Round-2 sum, and here stays in range) and continue.
    MuColPlusQPrime { col: usize },
    /// Replace `μ_col[col]` by the smallest value `≡ μ_col[col] (mod q′)` above `(q′−1)·ℓ₁`.
    MuColAboveRange { col: usize },
    /// Run Rounds 1–2, GKR and the ring switch on these bits instead of the committed ones;
    /// Ligerito still opens the commitment.
    OtherBits(Vec<K>),
}

/// The honest prover.
pub fn prove(p: &Params, tw: &Twiddles, c: &Committed, q: u128, beta_w: &[u128], tr: &mut Transcript) -> Proof {
    prove_inner(p, tw, c, q, beta_w, tr, Cheat::None)
}

pub(crate) fn prove_inner(
    p: &Params,
    tw: &Twiddles,
    c: &Committed,
    q: u128,
    beta_w: &[u128],
    tr: &mut Transcript,
    cheat: Cheat,
) -> Proof {
    let _total = timing::span("open/00_total");
    let bits: &[K] = match &cheat {
        Cheat::OtherBits(b) => b,
        _ => &c.t_prime,
    };
    let fq = Fq::new(q);
    let sp = timing::span("open/01_tensor_split");
    let (u1, u2) = tensor_split(p, &fq, beta_w);
    drop(sp);

    // Round 1.
    let sp = timing::span("open/02_round1");
    let mut mu_prime = round1_sum(p, bits, &u1, &u2);
    if let Cheat::MuPrimePlus(d) = &cheat {
        mu_prime += d;
    }
    tr.absorb("bitz/mu_prime", &integer_bytes(&mu_prime));
    drop(sp);
    let sp = timing::span("open/03_grinding");
    let nonce = (p.grind1 > 0).then(|| tr.grind("bitz/mu_prime", p.grind1));
    drop(sp);
    let sp = timing::span("open/04_qprime");
    let qp = tr.challenge_prime_bits("bitz/qprime", p.a);
    let lambda: Vec<u128> = u1.iter().map(|x| x % qp).collect();
    drop(sp);

    // Round 2.
    let sp = timing::span("open/05_round2");
    let mut mu_col = column_sums(p, bits, &lambda);
    match &cheat {
        Cheat::MuColPlusQPrime { col } => mu_col[*col] = mu_col[*col].checked_add(qp).expect("μ_col + q′ fits"),
        Cheat::MuColAboveRange { col } => {
            mu_col[*col] = (mu_col[*col] % qp).checked_add(qp * p.l1() as u128).expect("fits in u128 for this test")
        }
        _ => {}
    }
    tr.absorb("bitz/mu_col", &mu_col_bytes(&mu_col));
    drop(sp);

    // GKR, then Π_iopp.
    let sp = timing::span("open/06_gkr");
    let (gkr_proof, out) = gkr::prove(&lambda, bits, p.r2, tr);
    drop(sp);
    let sp = timing::span("open/07_tau_factored");
    let (w, a) = out.tau_factored();
    drop(sp);
    let sp = timing::span("open/08_pre_and_ring_switch");
    let (rs_proof, rso) = ringswitch::prove_factored(&w, &a, bits, tr);
    drop(w);
    drop(sp);
    let sp = timing::span("open/09_ligerito");
    let lig = ligerito::prove(&p.lig, tw, &c.state, &c.t_prime, &rso.w0, tr);
    drop(sp);
    Proof { mu_prime, nonce, mu_col, gkr: gkr_proof, rs: rs_proof, lig }
}

/// The verifier of the claim `(q, μ, β_w)` against the commitment `root`.
pub fn verify(
    p: &Params,
    tw: &Twiddles,
    root: &Digest,
    q: u128,
    mu: u128,
    beta_w: &[u128],
    proof: &Proof,
    tr: &mut Transcript,
) -> Result<(), String> {
    // Input check (§5).
    if q >> 127 != 1 || !transcript::prime::is_prime(q) {
        return Err("Π_BitZ input: q ∉ P".into());
    }
    if mu >= q || beta_w.len() != p.k_w || beta_w.iter().any(|x| *x >= q) {
        return Err("Π_BitZ input: μ or β_w is not a canonical element of F_q".into());
    }
    if proof.mu_col.len() != p.l2() {
        return Err(format!("Π_BitZ: {} column sums, expected ℓ₂ = {}", proof.mu_col.len(), p.l2()));
    }
    let fq = Fq::new(q);
    let (u1, u2) = tensor_split(p, &fq, beta_w);

    // Round 1.
    tr.absorb("bitz/mu_prime", &integer_bytes(&proof.mu_prime));
    let n_r = u1.iter().chain(&u2).copied().max().unwrap_or(0);
    let bound = Integer::from(Integer::from(n_r) * n_r) << (p.l as u32);
    if proof.mu_prime < 0 || proof.mu_prime > bound {
        return Err("Π_BitZ Round 1: μ′ ∉ [0, ℓ·N_R²]".into());
    }
    if Integer::from(&proof.mu_prime % q) != mu {
        return Err("Π_BitZ Round 1: μ′ ≢ μ (mod q)".into());
    }
    match (p.grind1, proof.nonce) {
        (0, None) => {}
        (g, Some(n)) if g > 0 => tr.verify_grind("bitz/mu_prime", g, n).map_err(|e| format!("Π_BitZ Round 1: {e}"))?,
        _ => return Err("Π_BitZ Round 1: grinding nonce missing or unexpected".into()),
    }
    let qp = tr.challenge_prime_bits("bitz/qprime", p.a);
    let lambda: Vec<u128> = u1.iter().map(|x| x % qp).collect();
    let mu_bar = Integer::from(&proof.mu_prime % qp).to_u128().unwrap();

    // Round 2.
    tr.absorb("bitz/mu_col", &mu_col_bytes(&proof.mu_col));
    let bound2 = (qp - 1).checked_mul(p.l1() as u128).expect("(q′−1)·ℓ₁ < 2^128 since q′ < 2^{128−r₁}");
    if let Some(c) = proof.mu_col.iter().position(|m| *m > bound2) {
        return Err(format!("Π_BitZ Round 2: μ_col[{c}] > (q′−1)·ℓ₁"));
    }
    let f2 = Fq::new(qp);
    let sum = proof.mu_col.iter().zip(&u2).fold(0u128, |acc, (m, u)| f2.add(acc, f2.mul(m % qp, u % qp)));
    if sum != mu_bar {
        return Err("Π_BitZ Round 2: Σ_col (μ_col mod q′)·ū2[col] ≢ μ̄ (mod q′)".into());
    }

    // GKR, then Π_iopp.
    let out = gkr::verify(&lambda, &proof.mu_col, &proof.gkr, tr)?;
    let rso = ringswitch::verify(p.l, out.theta_lin, &|rho: &[K]| out.tau_at(rho), &proof.rs, tr)?;
    ligerito::verify(&p.lig, tw, root, &rso.w0, rso.sigma0, &proof.lig, tr)
}

mod codec;

#[cfg(test)]
mod tests;
