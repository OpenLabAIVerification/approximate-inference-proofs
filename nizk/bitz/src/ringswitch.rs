//! The preliminary sum-check and the ring switch (docs/PROTOCOL.md §5.7, §5.8;
//! [DP24]). They reduce the claim `⟨τ, g⟩ = θ` on the bits
//! `g ∈ {0,1}^ℓ` to the claim `t̃′(r′) = s′` on the packed vector `t′ = Pack(g) ∈ K^{2^{n′}}`,
//! which Ligerito then proves with `w_0 = eq(r′, ·)` and `σ_0 = s′`.
//!
//! **Packing** (docs/PROTOCOL.md §5.1.3): `g[128j + v]` is bit `v` of `t′[j]`; the packed variables are the low 7 bits of
//! a position. So `ρ = (ρ_v, ρ_w)` with `ρ_v = ρ_0..ρ_6`.
//!
//! **The tensor algebra** `A = K ⊗ K` is stored as 128 columns `ŝ^col_v`; its rows are the bit
//! transpose (`util::transpose128`).
//!
//! **Checks:** (R1) the preliminary sum-check; (R2) `τ̃(ρ)·s = h_L(ρ_{L−1})`; (R3)
//! `s = Σ_v eq(ρ_v, v)·ŝ^col_v`; (R4) the ring-switch sum-check from `s₀`; (R5)
//! `h_{n′}(r′_{n′−1}) = c·s′`.
//!
//! **Transcript labels** (names the protocol leaves open): `rs/pre/<j>` (and `/r`), `rs/s`, `rs/shat`,
//! `rs/rpp/<u>` for `r″_u`, `rs/sc/<j>` (and `/r`), `rs/s_prime`.
//!
//! [`verify`] computes `c` with the direct `O(2^{n′}·128)` loop the protocol allows;
//! [`verify_lean`] (the default verifier of v2's typed openings, `iopp_verify`)
//! computes it in `O(n′·128)` by DP24 Rem 3.4 ([`e_rows`]). v1's `pcs::verify` keeps [`verify`].

use gf128::{Gf128 as K, Wide256};
use rayon::prelude::*;
use transcript::Transcript;

use crate::{sumcheck, timing};
use crate::util::{MaskedSum, bit, dot, eq_table, transpose128, vec_huge};

/// The number of packed variables: 128 bits per element of `K`.
pub const KAPPA: usize = 7;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    /// The preliminary sum-check: `L` polynomials of degree 2.
    pub pre: Vec<Vec<K>>,
    pub s: K,
    /// `ŝ` as its 128 columns.
    pub shat: Vec<K>,
    /// The ring-switch sum-check: `n′` polynomials of degree 2.
    pub sc: Vec<Vec<K>>,
    pub s_prime: K,
}

impl Proof {
    pub fn size_bytes(&self) -> usize {
        16 * (self.pre.iter().map(Vec::len).sum::<usize>() + 1 + self.shat.len() + self.sc.iter().map(Vec::len).sum::<usize>() + 1)
    }
}

/// The claim handed to Ligerito: `⟨w0, t′⟩ = sigma0` with `w0 = eq(r′, ·)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    pub rho: Vec<K>,
    pub r_prime: Vec<K>,
    pub w0: Vec<K>,
    pub sigma0: K,
}

/// `ŝ^col_v = Σ_j bit_v(t′[j])·E(j)`, the honest first message (`ℓ` additions).
///
/// By bytes: `bucket[p][β] = Σ_{j : byte p of t′[j] is β} E(j)`, 16 additions per word
/// (not one per set bit), then `ŝ^col_{8p+k} = Σ_{β with bit k} bucket[p][β]`. Field sums are
/// exact, so the values are those of [`shat_columns_reference`].
pub fn shat_columns(t_prime: &[K], e: &[K]) -> Vec<K> {
    assert_eq!(t_prime.len(), e.len());
    type Buckets = Box<[[K; 256]; 16]>;
    let fresh = || -> Buckets { Box::new([[K::ZERO; 256]; 16]) };
    let buckets = t_prime
        .par_chunks(1 << 12)
        .zip(e.par_chunks(1 << 12))
        .fold(fresh, |mut b, (ts, es)| {
            for (t, ej) in ts.iter().zip(es) {
                let x = t.0;
                for (p, bp) in b.iter_mut().enumerate() {
                    bp[((x >> (8 * p)) & 0xff) as usize] += *ej;
                }
            }
            b
        })
        .reduce(fresh, |mut a, b| {
            for (x, y) in a.iter_mut().flatten().zip(b.iter().flatten()) {
                *x += *y;
            }
            a
        });
    let mut out = vec![K::ZERO; 128];
    for (p, bp) in buckets.iter().enumerate() {
        for (beta, v) in bp.iter().enumerate() {
            let mut bits = beta;
            while bits != 0 {
                out[8 * p + bits.trailing_zeros() as usize] += *v;
                bits &= bits - 1;
            }
        }
    }
    out
}

/// `shat_columns` the simple way, one addition per set bit: the reference for its test.
#[cfg(test)]
pub fn shat_columns_reference(t_prime: &[K], e: &[K]) -> Vec<K> {
    let mut acc = vec![K::ZERO; 128];
    for (t, ej) in t_prime.iter().zip(e) {
        let mut bits = t.0;
        while bits != 0 {
            acc[bits.trailing_zeros() as usize] += *ej;
            bits &= bits - 1;
        }
    }
    acc
}

/// `A(j) = Σ_u eq(r″, u)·bit_u(E(j))` for every `j`.
pub fn a_vector(e: &[K], eq_rpp: &[K]) -> Vec<K> {
    let ms = MaskedSum::new(eq_rpp);
    e.par_iter().map(|x| ms.at(*x)).collect()
}

fn k_bytes(v: &[K]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn draw_rpp(tr: &mut Transcript) -> Vec<K> {
    (0..KAPPA).map(|u| K(tr.challenge_k(&format!("rs/rpp/{u}")))).collect()
}

/// The prover, for `⟨tau, g⟩ = θ` with `g` given packed as `t_prime` (`ℓ = tau.len()` bits).
pub fn prove(tau: &[K], t_prime: &[K], tr: &mut Transcript) -> (Proof, Output) {
    let l = tau.len().trailing_zeros() as usize;
    assert!(tau.len().is_power_of_two() && l >= KAPPA);
    assert_eq!(t_prime.len(), 1 << (l - KAPPA));
    // Preliminary sum-check over L variables of τ̃·g̃.
    let g: Vec<K> = (0..tau.len()).into_par_iter().map(|p| K(bit(t_prime, p) as u128)).collect();
    let pre = sumcheck::prove(vec![tau.to_vec(), g], tr, "rs/pre");
    let s = pre.finals[1];
    finish(pre.polys, pre.challenges, s, t_prime, tr)
}

/// The same prover, with the same transcript and proof, when `τ` factors over the packed bits:
/// `τ[128j + v] = w[j]·eq(v, a)` with `a ∈ K^7` (Π_BitZ's `τ = τ1 ⊗ τ2` always does, since the
/// packed bits are the low bits of the column). Neither `τ` nor `g` is expanded to `ℓ` elements.
///
/// - **Rounds 0–6** bind the packed bits. With `P_j = Π_{i<j} eq(ρ_i, a_i)` and
///   `T_b[v] = [v_j = b]·eq(ρ_{<j}, v_{<j})·Π_{i>j} eq(v_i, a_i)`, the round polynomial is
///   `h_j(Z) = P_j·(1 + a_j + Z)·(A_0 + Z·(A_0 + A_1))` with `A_b = Σ_j w[j]·Σ_v T_b[v]·bit_v(t′[j])
///   = Σ_v T_b[v]·S[v]`, `S[v] = Σ_j w[j]·bit_v(t′[j])`. `S` does not depend on the round, so it
///   is one pass over the words (`shat_columns(t′, w)`), and each round a sum of 128 terms (not
///   two masked sums per word and round).
/// - **Rounds 7…L−1** are the usual product sum-check on two `2^{n′}` tables:
///   `w·P_7` and `G[j] = g̃(ρ_v, j) = Σ_v eq(ρ_v, v)·bit_v(t′[j])`.
pub fn prove_factored(w: &[K], a: &[K], t_prime: &[K], tr: &mut Transcript) -> (Proof, Output) {
    let (polys, rho, pref) = pre_rounds_0_6(w, a, t_prime, tr);
    let sp = timing::span("rs/2_pre_tables");
    let ms = MaskedSum::new(&eq_table(&rho));
    let g: Vec<K> = t_prime.par_iter().map(|x| ms.at(*x)).collect();
    let wv: Vec<K> = w.par_iter().map(|x| *x * pref).collect();
    drop(sp);
    pre_rounds_7_l(wv, g, polys, rho, t_prime, tr)
}

/// [`prove_factored`] for a caller that gives `w` away: the two tables of rounds
/// 7…L−1, `w·P_7` and `G`, are never held at their full size of `2^{n′}` elements.
///
/// Round 7 is computed from `w` and `t′` directly. Its polynomial over the pairs `(a0, a1)` of
/// `w·P_7` and `(b0, b1)` of `G` is `c0 = Σ a0·b0`, `h(1) = Σ a1·b1`, `c2 = Σ (a0+a1)·(b0+b1)`
/// (`sumcheck`'s degree-2 round), and `P_7` is a common factor of the three sums; `G[j]` is a
/// masked sum of 16 table entries per word, computed again in the pass that binds. The tables
/// bound at `ρ_7` are written at half size, `w` is freed, and rounds 8…L−1 run as before. Field
/// sums are exact, so every coefficient and every bound entry is the one [`prove_factored`]
/// computes: the same transcript and proof. The stage holds `w` and the two half tables beside
/// `t′` (two vectors of `2^{n′}` elements, against four: `w`, `w·P_7`, `G` and the first halves).
pub fn prove_factored_owned(w: Vec<K>, a: &[K], t_prime: &[K], tr: &mut Transcript) -> (Proof, Output) {
    if w.len() < 2 {
        return prove_factored(&w, a, t_prime, tr);
    }
    let n_prime = w.len().trailing_zeros() as usize;
    let (mut polys, mut rho, pref) = pre_rounds_0_6(&w, a, t_prime, tr);
    let ms = MaskedSum::new(&eq_table(&rho));
    let sp = timing::span("rs/3_pre_rounds_7_L");
    let zero = || [Wide256::ZERO; 3];
    let s = w
        .par_chunks_exact(2)
        .zip(t_prime.par_chunks_exact(2))
        .with_min_len(1 << 12)
        .fold(zero, |mut s, (wp, tp)| {
            let (b0, b1) = (ms.at(tp[0]), ms.at(tp[1]));
            s[0] = s[0].add_mul(wp[0], b0);
            s[1] = s[1].add_mul(wp[1], b1);
            s[2] = s[2].add_mul(wp[0] + wp[1], b0 + b1);
            s
        })
        .reduce(zero, |x, y| [x[0].add(y[0]), x[1].add(y[1]), x[2].add(y[2])]);
    let (c0, h1, c2) = (pref * s[0].reduce(), pref * s[1].reduce(), pref * s[2].reduce());
    let coeffs = vec![c0, c0 + h1 + c2, c2];
    tr.absorb(&format!("rs/pre/{KAPPA}"), &sumcheck::coeff_bytes(&coeffs));
    let r = K(tr.challenge_k(&format!("rs/pre/{KAPPA}/r")));
    polys.push(coeffs);
    rho.push(r);
    drop(sp);
    // The two tables bound at ρ_7: t[m] = t[2m] + r·(t[2m] + t[2m+1]).
    let sp = timing::span("rs/2_pre_tables");
    let half = w.len() / 2;
    let (mut wv, mut g): (Vec<K>, Vec<K>) = (vec_huge(half), vec_huge(half));
    w.par_chunks_exact(2).map(|wp| pref * (wp[0] + r * (wp[0] + wp[1]))).collect_into_vec(&mut wv);
    drop(w);
    t_prime
        .par_chunks_exact(2)
        .map(|tp| {
            let (b0, b1) = (ms.at(tp[0]), ms.at(tp[1]));
            b0 + r * (b0 + b1)
        })
        .collect_into_vec(&mut g);
    drop(sp);
    let mut tables = vec![wv, g];
    let sp = timing::span("rs/3_pre_rounds_7_L");
    let (rounds, ch) = sumcheck::prove_rounds_from(&mut tables, n_prime - 1, 0, tr, "rs/pre", KAPPA + 1);
    polys.extend(rounds.polys);
    rho.extend(ch);
    let s = tables[1][0];
    drop(tables);
    drop(sp);
    finish(polys, rho, s, t_prime, tr)
}

/// Rounds 0–6 of [`prove_factored`]: the round polynomials, `ρ_0 … ρ_6` and `P_7`.
fn pre_rounds_0_6(w: &[K], a: &[K], t_prime: &[K], tr: &mut Transcript) -> (Vec<Vec<K>>, Vec<K>, K) {
    assert_eq!(a.len(), KAPPA);
    assert!(w.len().is_power_of_two() && w.len() == t_prime.len());
    let n_prime = w.len().trailing_zeros() as usize;
    let mut polys: Vec<Vec<K>> = Vec::with_capacity(n_prime + KAPPA);
    let mut rho: Vec<K> = Vec::with_capacity(n_prime + KAPPA);
    let mut pref = K::ONE;
    let sp = timing::span("rs/1_pre_rounds_0_6");
    let sv = shat_columns(t_prime, w);
    for j in 0..KAPPA {
        let eq_lo = eq_table(&rho);
        let (mut t0, mut t1) = (vec![K::ZERO; 128], vec![K::ZERO; 128]);
        for v in 0..128usize {
            let hi = ((j + 1)..KAPPA).fold(K::ONE, |acc, i| acc * if (v >> i) & 1 == 1 { a[i] } else { K::ONE + a[i] });
            let val = eq_lo[v & ((1 << j) - 1)] * hi;
            if (v >> j) & 1 == 0 { t0[v] = val } else { t1[v] = val }
        }
        let (a0, a1) = (dot(&t0, &sv), dot(&t1, &sv));
        let (c, d) = (K::ONE + a[j], a0 + a1);
        let coeffs = vec![pref * c * a0, pref * (c * d + a0), pref * d];
        tr.absorb(&format!("rs/pre/{j}"), &crate::sumcheck::coeff_bytes(&coeffs));
        let r = K(tr.challenge_k(&format!("rs/pre/{j}/r")));
        pref *= K::ONE + r + a[j];
        rho.push(r);
        polys.push(coeffs);
    }
    drop(sp);
    (polys, rho, pref)
}

/// Rounds 7…L−1 of [`prove_factored`] on the two tables `w·P_7` and `G`, then the ring switch
/// proper.
fn pre_rounds_7_l(wv: Vec<K>, g: Vec<K>, mut polys: Vec<Vec<K>>, mut rho: Vec<K>, t_prime: &[K], tr: &mut Transcript) -> (Proof, Output) {
    let n_prime = t_prime.len().trailing_zeros() as usize;
    let mut tables = vec![wv, g];
    let sp = timing::span("rs/3_pre_rounds_7_L");
    let (rounds, ch) = sumcheck::prove_rounds_from(&mut tables, n_prime, 0, tr, "rs/pre", KAPPA);
    polys.extend(rounds.polys);
    rho.extend(ch);
    let s = tables[1][0];
    drop(tables);
    drop(sp);
    finish(polys, rho, s, t_prime, tr)
}

/// The ring switch proper (docs/PROTOCOL.md §5.8), after the preliminary sum-check ended at `ρ` with `s = g̃(ρ)`.
fn finish(pre: Vec<Vec<K>>, rho: Vec<K>, s: K, t_prime: &[K], tr: &mut Transcript) -> (Proof, Output) {
    let sp = timing::span("rs/4_shat_columns");
    let e = eq_table(&rho[KAPPA..]);
    let shat = shat_columns(t_prime, &e);
    tr.absorb("rs/s", &s.to_le_bytes());
    tr.absorb("rs/shat", &k_bytes(&shat));
    drop(sp);
    let sp = timing::span("rs/5_a_vector");
    let rpp = draw_rpp(tr);
    let a = a_vector(&e, &eq_table(&rpp));
    drop(e);
    drop(sp);
    let sp = timing::span("rs/6_sc");
    // t′ is read in place (a copy would be 1 GiB at ℓ = 2^33).
    let (sc_polys, r_prime, s_prime) = if t_prime.len() > 1 {
        let n = t_prime.len().trailing_zeros() as usize;
        let (rounds, ch, bound) = sumcheck::prove_rounds_borrowed(&[&a, t_prime], n, 0, tr, "rs/sc");
        (rounds.polys, ch, bound[1][0])
    } else {
        let sc = sumcheck::prove(vec![a, t_prime.to_vec()], tr, "rs/sc");
        (sc.polys, sc.challenges, sc.finals[1])
    };
    tr.absorb("rs/s_prime", &s_prime.to_le_bytes());
    drop(sp);
    let sp = timing::span("rs/7_w0");
    let w0 = eq_table(&r_prime);
    drop(sp);
    let proof = Proof { pre, s, shat, sc: sc_polys, s_prime };
    (proof, Output { rho, r_prime, w0, sigma0: s_prime })
}

/// The verifier for `⟨τ, g⟩ = θ` over `l = log ℓ` variables; `tau_at(ρ)` evaluates `τ̃`.
pub fn verify(
    l: usize,
    theta: K,
    tau_at: &dyn Fn(&[K]) -> K,
    proof: &Proof,
    tr: &mut Transcript,
) -> Result<Output, String> {
    if l < KAPPA || proof.shat.len() != 128 {
        return Err("ring switch: wrong shape".into());
    }
    let n_prime = l - KAPPA;
    // (R1)
    let (rho, reduced) = sumcheck::verify(l, 2, theta, &proof.pre, tr, "rs/pre").map_err(|e| format!("(R1) {e}"))?;
    tr.absorb("rs/s", &proof.s.to_le_bytes());
    tr.absorb("rs/shat", &k_bytes(&proof.shat));
    // (R2)
    if tau_at(&rho) * proof.s != reduced {
        return Err("ring switch (R2): τ̃(ρ)·s ≠ h_L(ρ_{L−1})".into());
    }
    // (R3)
    if proof.s != dot(&eq_table(&rho[..KAPPA]), &proof.shat) {
        return Err("ring switch (R3): s ≠ Σ_v eq(ρ_v, v)·ŝ^col_v".into());
    }
    let rpp = draw_rpp(tr);
    let eq_rpp = eq_table(&rpp);
    let s0 = dot(&eq_rpp, &transpose128(&proof.shat));
    // (R4)
    let (r_prime, reduced) =
        sumcheck::verify(n_prime, 2, s0, &proof.sc, tr, "rs/sc").map_err(|e| format!("(R4) {e}"))?;
    tr.absorb("rs/s_prime", &proof.s_prime.to_le_bytes());
    // (R5): c = Ã(r′) = Σ_j eq(r′, j)·A(j), by the identity (I3) below.
    let e = eq_table(&rho[KAPPA..]);
    let c = dot(&eq_table(&r_prime), &a_vector(&e, &eq_rpp));
    if reduced != c * proof.s_prime {
        return Err("ring switch (R5): h_{n′}(r′_{n′−1}) ≠ c·s′".into());
    }
    let w0 = eq_table(&r_prime);
    Ok(Output { rho, r_prime, w0, sigma0: proof.s_prime })
}

// ------------------------------------------------------------------------------------------------
// The lean verifier ([DP24] Remark 3.4):
// the verifier without its three vectors of 2^{n′} elements. [`verify`] above is unchanged and is
// the reference; `bitz::iopp_verify` chooses between the two (`BITZ_VERIFY_LEAN`).

/// The Ligerito claim the ring switch hands on, `⟨eq(r′, ·), t′⟩ = sigma0`, given by `r′` alone
/// [`Output`] with `w0 = eq_table(&r_prime)` is the same claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EqClaim {
    pub rho: Vec<K>,
    pub r_prime: Vec<K>,
    pub sigma0: K,
}

/// What [`verify_lean_traced`] computed, for `bitz::iopp_verify`'s comparison with [`verify`]:
/// `r″` and `ρ` once drawn, `r′` and the two values of (R5) once (R4) has passed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LeanTrace {
    pub rho: Vec<K>,
    pub rpp: Vec<K>,
    pub r_prime: Vec<K>,
    /// `e^row_u` for `u < 128` ([`e_rows`]).
    pub e_rows: Vec<K>,
    /// `c = Ã(r′)`.
    pub c: Option<K>,
}

/// `e^row_u = Σ_j bit_u(eq(ρ_w, j))·eq(r′, j)` for `u < 128` (docs/PROTOCOL.md §5.8, step 6),
/// in `O(n′·128)` products and nothing of size `2^{n′}`.
///
/// In the tensor algebra `A = K ⊗_{F₂} K`, with an element stored as its 128 columns `T_u`
/// (`t = Σ_u T_u ⊗ X^u`, `X^u` the element with only bit `u` set, so that `x ⊗ y` has columns
/// `x·bit_u(y)`), `e^row` is the column vector of `t = Σ_j eq(r′, j) ⊗ eq(ρ_w, j)`. Both tables are
/// products over the variables (`eq(x, j) = Π_i eq(x_i, j_i)`, `eq(x, 0) = 1 + x`, `eq(x, 1) = x`),
/// and `(a ⊗ b)(c ⊗ d) = ac ⊗ bd`, so
/// `t = Π_i [(1 + r′_i) ⊗ (1 + ρ_i) + r′_i ⊗ ρ_i] = Π_i [1 ⊗ 1 + r′_i ⊗ 1 + 1 ⊗ ρ_i]` (char 2).
/// Multiplying by `a ⊗ 1` multiplies each column by `a`; multiplying by `1 ⊗ b` multiplies each
/// row by `b` (the rows `R = transpose128(T)`, `t = Σ_w X^w ⊗ R_w`). Field and tensor arithmetic
/// are exact, so the value is the sum that defines `e^row`, entry for entry.
///
/// Naming: docs/PROTOCOL.md §5.8 step 6 (and [DP24] Remark 3.4) writes
/// `e = eq̃(φ₀(ρ_w), φ₁(r′))`, with `ρ_w` in the left factor; this code's `t` is the image of that
/// `e` under the flip `x ⊗ y ↦ y ⊗ x`. So the protocol's rows `e^row_u` are this code's columns `T_u`
/// (the 128 values returned here); "rows" and "columns" swap, the values are the same.
pub fn e_rows(rho_w: &[K], r_prime: &[K]) -> Vec<K> {
    assert_eq!(rho_w.len(), r_prime.len(), "e_rows: ρ_w and r′ have the same length n′");
    let mut t = vec![K::ZERO; 128];
    t[0] = K::ONE; // 1 ⊗ 1
    for (&a, &b) in r_prime.iter().zip(rho_w) {
        let rows: Vec<K> = transpose128(&t).into_iter().map(|x| x * b).collect();
        let tb = transpose128(&rows); // t·(1 ⊗ b)
        for (x, y) in t.iter_mut().zip(&tb) {
            *x = *x + a * *x + *y; // t + t·(a ⊗ 1) + t·(1 ⊗ b)
        }
    }
    t
}

/// `c = Ã(r′) = Σ_j eq(r′, j)·A(j)` with `A(j) = Σ_u eq(r″, u)·bit_u(eq(ρ_w, j))` ([`a_vector`]), by
/// Identity (I3): `c = Σ_u eq(r″, u)·e^row_u` ([`e_rows`]). The value [`verify`]'s (R5) computes from three
/// tables of `2^{n′}`.
pub fn a_tilde_at(rho_w: &[K], eq_rpp: &[K], r_prime: &[K]) -> K {
    dot(eq_rpp, &e_rows(rho_w, r_prime))
}

/// [`verify`] without its three vectors of `2^{n′}` elements: the same transcript, the
/// same checks (R1)–(R5) on the same values and the same messages; `c` of (R5) is [`a_tilde_at`],
/// and the claim is returned as `r′` ([`EqClaim`]) instead of `w0 = eq_table(&r′)`.
pub fn verify_lean(l: usize, theta: K, tau_at: &dyn Fn(&[K]) -> K, proof: &Proof, tr: &mut Transcript) -> Result<EqClaim, String> {
    verify_lean_traced(l, theta, tau_at, proof, tr, &mut LeanTrace::default())
}

/// [`verify_lean`], recording what it computed in `trace` as it goes (also on rejection).
pub fn verify_lean_traced(
    l: usize,
    theta: K,
    tau_at: &dyn Fn(&[K]) -> K,
    proof: &Proof,
    tr: &mut Transcript,
    trace: &mut LeanTrace,
) -> Result<EqClaim, String> {
    if l < KAPPA || proof.shat.len() != 128 {
        return Err("ring switch: wrong shape".into());
    }
    let n_prime = l - KAPPA;
    // (R1)
    let (rho, reduced) = sumcheck::verify(l, 2, theta, &proof.pre, tr, "rs/pre").map_err(|e| format!("(R1) {e}"))?;
    trace.rho = rho.clone();
    tr.absorb("rs/s", &proof.s.to_le_bytes());
    tr.absorb("rs/shat", &k_bytes(&proof.shat));
    // (R2)
    if tau_at(&rho) * proof.s != reduced {
        return Err("ring switch (R2): τ̃(ρ)·s ≠ h_L(ρ_{L−1})".into());
    }
    // (R3)
    if proof.s != dot(&eq_table(&rho[..KAPPA]), &proof.shat) {
        return Err("ring switch (R3): s ≠ Σ_v eq(ρ_v, v)·ŝ^col_v".into());
    }
    let rpp = draw_rpp(tr);
    trace.rpp = rpp.clone();
    let eq_rpp = eq_table(&rpp);
    let s0 = dot(&eq_rpp, &transpose128(&proof.shat));
    // (R4)
    let (r_prime, reduced) =
        sumcheck::verify(n_prime, 2, s0, &proof.sc, tr, "rs/sc").map_err(|e| format!("(R4) {e}"))?;
    trace.r_prime = r_prime.clone();
    tr.absorb("rs/s_prime", &proof.s_prime.to_le_bytes());
    // (R5): c = Ã(r′) = Σ_u eq(r″, u)·e^row_u, in K ⊗ K.
    let rows = e_rows(&rho[KAPPA..], &r_prime);
    let c = dot(&eq_rpp, &rows);
    trace.e_rows = rows;
    trace.c = Some(c);
    if reduced != c * proof.s_prime {
        return Err("ring switch (R5): h_{n′}(r′_{n′−1}) ≠ c·s′".into());
    }
    Ok(EqClaim { rho, r_prime, sigma0: proof.s_prime })
}

#[cfg(test)]
mod tests;
