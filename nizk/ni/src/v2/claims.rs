//! What follows the second sum-check (docs/PROTOCOL.md §4.4 "Final claims", §4.5, §4.6): the
//! offsets `ω_⋆`, the block selectors `σ_⋆`, `ℓ_pub`, the value `c_0`, the claim lists on the two
//! oracles, the batching `φ` and the two claim reductions.
//!
//! **The stage after `ior/final`** is [`stage_prove`] / [`stage_verify`]: Π_prod (the product
//! sum-check over `κ` variables from `c_0`, the factor values `prod/factors`; `super::prod`), the
//! two claim lists with the factor claims appended, one challenge `φ` per claim, the reduction on
//! `θ` then `y′_θ`, the reduction on `w` then `y′_w`. With no product block (`κ = 0`, docs/PROTOCOL.md §4.5)
//! the product sum-check has no round, its check is `c_0 = 0`, and `prod/factors` is empty.
//!
//! **Claims are linear claims on block values**, `⟨v, z^⋆⟩ = α` with
//! `z^⋆[x] = z_{c*_⋆·n_⋆ + x}` (docs/PROTOCOL.md §5.1.2), never evaluations of an oracle at a point (docs/PROTOCOL.md §6.9).
//! The first claim of each list has `v = eq(β_⋆, ·)` and `α = y_⋆ − ω_⋆(β_⋆)`.

use bitz::typed::{Oracle, Params};
use ff::{FieldElem as Fe, FieldMont};
use transcript::Transcript;
use transcript::encode::fe_bytes;

use super::instance::{Block, Instance, Statement};
use super::place::{Placement, Support, add_claim, eval_claim};
use super::prod::{prove_prod, token_list, verify_prod};
use super::sumcheck::{self, ProdPoly, eq_points, eq_prefix};
use crate::blocks::{eq_at, eq_range};
use crate::field::{canon, from_canon, pow2};

/// `Σ_{j<c} eq(x, j)` for `0 ≤ c ≤ 2^{|x|}`, by dyadic intervals: for every set bit `i` of `c`,
/// the indices that agree with `c` above bit `i` and have a 0 there form one interval, whose `eq`
/// sum is `Π_{l>i} eq(x_l, c_l)·(1 − x_i)`.
pub fn prefix_eq_sum(m: &FieldMont, x: &[Fe], c: u64) -> Fe {
    let n = x.len();
    if n < 64 && c >> n != 0 {
        assert_eq!(c, 1u64 << n, "prefix_eq_sum: c > 2^|x|");
        return m.one();
    }
    let (mut acc, mut pre) = (m.zero(), m.one());
    for i in (0..n).rev() {
        let one_x = m.sub(m.one(), x[i]);
        if i < 64 && (c >> i) & 1 == 1 {
            acc = m.add(acc, m.mul(pre, one_x));
            pre = m.mul(pre, x[i]);
        } else {
            pre = m.mul(pre, one_x);
        }
    }
    acc
}

/// The offset term of an oracle at `ρ ∈ F_q^{k_⋆}` (docs/PROTOCOL.md §4.4):
/// `ω_⋆(ρ) = 2^{b_⋆−1}·D_⋆^{−1}·Σ_{j<c_⋆} eq(ρ_slot, j)`, `ρ_slot` being the coordinates
/// of `ρ` from `r₁` on. It is what the claim `D^{−1}·Σ f⁺·eq` exceeds the block's value by.
pub fn omega(m: &FieldMont, p: &Params, rho: &[Fe]) -> Fe {
    assert_eq!(rho.len(), p.k, "ω: ρ has k coordinates");
    let slots = prefix_eq_sum(m, &rho[p.r1..], p.c);
    let scale = m.mul(pow2(m, p.b - 1), m.inv(pow2(m, p.f_bits)));
    m.mul(scale, slots)
}

/// `σ_⋆(β) = eq(β_{≥k_⋆}, c*_⋆)`: the weight of the block's subcube at `β`.
pub fn sigma(m: &FieldMont, b: &Block, beta: &[Fe]) -> Fe {
    eq_at(m, &beta[b.k..], b.c_star)
}

/// `ℓ_pub(β) = Σ_{c public} eq(β, c)·z_c`, from the statement's public values.
pub fn l_pub(m: &FieldMont, inst: &Instance, st: &Statement, beta: &[Fe]) -> Fe {
    let mut acc = m.zero();
    let mut off = 0;
    for s in &inst.pubsegs {
        let eq = eq_range(m, beta, s.col0, s.len);
        for (e, a) in eq.iter().zip(&st.public[off..off + s.len]) {
            acc = m.add(acc, m.mul(*e, m.from_i128(*a)));
        }
        off += s.len;
    }
    m.mul(acc, m.inv(pow2(m, inst.par.grids.f_g())))
}

/// `c_0 = u_z − ℓ_pub(β) − σ_θ(β)·(y_θ − ω_θ(β_θ)) − σ_w(β)·(y_w − ω_w(β_w))` (docs/PROTOCOL.md §4.3, §4.4): what
/// the product blocks contribute to `z̃(β)`, hence `0` without them.
pub fn c0(m: &FieldMont, inst: &Instance, st: &Statement, beta: &[Fe], u_z: Fe, y_theta: Fe, y_w: Fe) -> Fe {
    let l = &inst.layout;
    let th = m.mul(sigma(m, &l.theta, beta), m.sub(y_theta, omega(m, &inst.theta.params, &beta[..l.theta.k])));
    let w = m.mul(sigma(m, &l.w, beta), m.sub(y_w, omega(m, &inst.w, &beta[..l.w.k])));
    m.sub(m.sub(m.sub(u_z, l_pub(m, inst, st, beta)), th), w)
}

/// The vector of a linear claim on an oracle's block values.
pub enum ClaimVec {
    /// `v[x] = eq(point, x)`: the block's own claim at `β_⋆`.
    Eq(Vec<Fe>),
    /// The claim vector of a committed factor (docs/PROTOCOL.md §4.5, §4.6): `v[pos(r, c)] = x_r·y_c` for
    /// `(r, c)` in the support (the whole `R × C` rectangle without one), `0` at every other
    /// position of the block, the masked positions included. `x = a^(p)`, `y = e^(p)` for a left
    /// factor; `x = e^(p)`, `y = b^(p)` for a right one; `cols = C`.
    Factor { place: Placement, support: Option<Support>, cols: u64, x: Vec<Fe>, y: Vec<Fe> },
}

#[cfg(test)]
thread_local! {
    /// Crate tests only (the control of the support test): when
    /// set, the claim vectors ignore the supports, as a verifier patched to use the
    /// full-rectangle claim vector would. Never set outside the tests; the binaries cannot reach it.
    pub static FULL_RECTANGLE_CLAIMS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn effective(support: Option<Support>) -> Option<Support> {
    if FULL_RECTANGLE_CLAIMS.with(|f| f.get()) { None } else { support }
}

#[cfg(not(test))]
#[inline(always)]
fn effective(support: Option<Support>) -> Option<Support> {
    support
}

impl ClaimVec {
    /// Add `coeff·v` to a table over the block's `2^k` positions.
    pub fn add_to(&self, m: &FieldMont, coeff: Fe, table: &mut [Fe]) {
        use rayon::prelude::*;
        match self {
            ClaimVec::Eq(point) => {
                let eq = eq_prefix(m, point, table.len());
                table.par_iter_mut().zip(eq.par_iter()).with_min_len(1 << 12).for_each(|(t, e)| *t = m.add(*t, m.mul(coeff, *e)));
            }
            ClaimVec::Factor { place, support, cols, x, y } => add_claim(m, place, *support, *cols, x, y, coeff, table),
        }
    }

    /// `ṽ(ϱ)`, which the verifier computes itself from the instance and its own challenges
    /// (docs/PROTOCOL.md §6.9).
    pub fn eval(&self, m: &FieldMont, rho: &[Fe]) -> Fe {
        match self {
            ClaimVec::Eq(point) => eq_points(m, point, rho),
            ClaimVec::Factor { place, support, cols, x, y } => eval_claim(m, place, effective(*support), *cols, x, y, rho),
        }
    }
}

/// One linear claim `⟨vec, z^⋆⟩ = value`.
pub struct Claim {
    pub vec: ClaimVec,
    pub value: Fe,
}

/// The two claim lists `L_θ`, `L_w` with their first entries (docs/PROTOCOL.md §4.6, "Claim lists", item 1).
pub fn first_claims(m: &FieldMont, inst: &Instance, beta: &[Fe], y_theta: Fe, y_w: Fe) -> (Vec<Claim>, Vec<Claim>) {
    let l = &inst.layout;
    let (bt, bw) = (&beta[..l.theta.k], &beta[..l.w.k]);
    (
        vec![Claim { vec: ClaimVec::Eq(bt.to_vec()), value: m.sub(y_theta, omega(m, &inst.theta.params, bt)) }],
        vec![Claim { vec: ClaimVec::Eq(bw.to_vec()), value: m.sub(y_w, omega(m, &inst.w, bw)) }],
    )
}

/// The batching coefficients: `prod/phi/theta/<c>` for `c < |L_θ|`, then `prod/phi/w/<c>` for
/// `c < |L_w|`, each an independent `F_q` challenge (docs/PROTOCOL.md §4.6, §6.9). Call it after
/// `prod/factors` is absorbed.
pub fn batching(m: &FieldMont, q: u128, tr: &mut Transcript, n_theta: usize, n_w: usize) -> (Vec<Fe>, Vec<Fe>) {
    let mut draw = |name: &str, n: usize| -> Vec<Fe> { (0..n).map(|c| m.to_mont(tr.challenge_fq(&format!("prod/phi/{name}/{c}"), q))).collect() };
    let th = draw("theta", n_theta);
    let w = draw("w", n_w);
    (th, w)
}

pub(super) fn label(o: Oracle) -> &'static str {
    match o {
        Oracle::Theta => "red/theta",
        Oracle::W => "red/w",
    }
}

/// `e_0 = Σ_c φ_c·α_c`.
pub(super) fn batched_value(m: &FieldMont, list: &[Claim], phi: &[Fe]) -> Fe {
    list.iter().zip(phi).fold(m.zero(), |a, (c, f)| m.add(a, m.mul(*f, c.value)))
}

/// `Ṽ(ϱ) = Σ_c φ_c·ṽ_c(ϱ)`.
pub(super) fn batched_eval(m: &FieldMont, list: &[Claim], phi: &[Fe], rho: &[Fe]) -> Fe {
    list.iter().zip(phi).fold(m.zero(), |a, (c, f)| m.add(a, m.mul(*f, c.vec.eval(m, rho))))
}

thread_local! {
    /// A report only: the verifier's seconds per claim of
    /// the last reduction it checked on this thread, `ṽ_c(ϱ)` for `c = 0, 1, …` in the list's
    /// order. The verifier's summary reads it; no value of the protocol depends on it.
    pub static CLAIM_EVAL_SECONDS: std::cell::RefCell<Vec<(Oracle, Vec<f64>)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`batched_eval`] with each claim's evaluation timed into [`CLAIM_EVAL_SECONDS`] (the verifier).
fn batched_eval_timed(m: &FieldMont, oracle: Oracle, list: &[Claim], phi: &[Fe], rho: &[Fe]) -> Fe {
    let mut secs = Vec::with_capacity(list.len());
    let v = list.iter().zip(phi).fold(m.zero(), |a, (c, f)| {
        let t = std::time::Instant::now();
        let e = c.vec.eval(m, rho);
        secs.push(t.elapsed().as_secs_f64());
        m.add(a, m.mul(*f, e))
    });
    CLAIM_EVAL_SECONDS.with(|s| s.borrow_mut().push((oracle, secs)));
    v
}

/// What one reduction leaves: the point `ϱ^⋆` and the claim `y′_⋆` for the opening.
pub struct Reduced {
    pub rho: Vec<Fe>,
    pub y_prime: Fe,
}

/// The prover's claim reduction on one oracle (docs/PROTOCOL.md §4.5, §4.6): the sum-check
/// `e_0 = Σ_x z̃^⋆(x)·Ṽ_⋆(x)` over `k_⋆` variables under `red/<⋆>/sc/<j>`, then `y′_⋆` under
/// `red/<⋆>/y`. `z` is the prefix of the block's values over `F_q`; `claim_at(ϱ)` returns
/// `D_⋆^{−1}·Σ_{x<c·ℓ₁} (f⁺[x] mod q)·eq(ϱ, x)` (canonical in, canonical out). `phi` are the
/// coefficients the prover uses, which a test prover may choose not to be the transcript's.
#[allow(clippy::too_many_arguments)]
pub fn reduce_prove<C: Fn(&[u128]) -> u128>(
    m: &FieldMont,
    q: u128,
    tr: &mut Transcript,
    p: &Params,
    list: &[Claim],
    phi: &[Fe],
    z: Vec<Fe>,
    claim_at: C,
    honest: bool,
) -> Result<(Vec<Vec<u128>>, u128, Reduced), String> {
    let e0 = batched_value(m, list, phi);
    let tag = format!("{}/sc", label(p.oracle));
    // The batched table with its eq term written directly, and the rounds fused
    // (`fast::reduction_table`, `fast::FusedPair`); the reference is the loop of additions and the
    // ProdPoly (`--reference-paths`). The same table, rounds and finals either way.
    let (polys, rho, e, z_rho, v_rho) = if super::fast::reference() {
        let mut v = vec![m.zero(); 1usize << p.k];
        for (c, f) in list.iter().zip(phi) {
            c.vec.add_to(m, *f, &mut v);
        }
        let mut poly = ProdPoly::new(vec![(z, v)], p.k);
        let (polys, rho, e) = sumcheck::prove(&mut poly, m, q, tr, &tag, e0);
        let (z_rho, v_rho) = poly.finals(m)[0];
        (polys, rho, e, z_rho, v_rho)
    } else {
        let t0 = std::time::Instant::now();
        let v = super::fast::reduction_table(m, list, phi, 1usize << p.k);
        let t1 = t0.elapsed().as_secs_f64();
        let mut poly = super::fast::FusedPair::new(m, z, v, p.k);
        let t2 = t0.elapsed().as_secs_f64();
        let (polys, rho, e) = sumcheck::prove(&mut poly, m, q, tr, &tag, e0);
        let (z_rho, v_rho) = poly.finals(m);
        super::fast::profile(&format!("{tag}: table {t1:.3} s, first evals {:.3} s, rounds {:.3} s ({} claims)", t2 - t1, t0.elapsed().as_secs_f64() - t2, list.len()));
        (polys, rho, e, z_rho, v_rho)
    };
    let rho_c: Vec<u128> = rho.iter().map(|x| canon(m, *x)).collect();
    let t0 = std::time::Instant::now();
    let y_c = claim_at(&rho_c);
    super::fast::profile(&format!("{tag}: y′ {:.3} s", t0.elapsed().as_secs_f64()));
    let y_prime = m.to_mont(y_c);
    tr.absorb(&format!("{}/y", label(p.oracle)), &fe_bytes(y_c));
    if honest {
        if v_rho != batched_eval(m, list, phi, &rho) {
            return Err(format!("prover self-check ({}): Ṽ(ϱ) from the sum-check ≠ Σ φ·ṽ(ϱ)", label(p.oracle)));
        }
        if z_rho != m.sub(y_prime, omega(m, p, &rho)) || e != m.mul(v_rho, z_rho) {
            return Err(format!("prover self-check ({}): e ≠ Ṽ(ϱ)·(y′ − ω(ϱ))", label(p.oracle)));
        }
    }
    Ok((polys, y_c, Reduced { rho, y_prime }))
}

/// The verifier's side of one reduction: the rounds, `y′_⋆`, and the check
/// `e^⋆ = Ṽ_⋆(ϱ^⋆)·(y′_⋆ − ω_⋆(ϱ^⋆))`.
#[allow(clippy::too_many_arguments)]
pub fn reduce_verify(
    m: &FieldMont,
    q: u128,
    tr: &mut Transcript,
    p: &Params,
    list: &[Claim],
    phi: &[Fe],
    polys: &[Vec<u128>],
    y_prime: u128,
) -> Result<Reduced, String> {
    let name = label(p.oracle);
    let e0 = batched_value(m, list, phi);
    let (rho, e) = sumcheck::verify(m, q, tr, &format!("{name}/sc"), polys, p.k, ProdPoly::DEGREE, e0)?;
    let y = from_canon(m, y_prime).map_err(|e| format!("{name}/y: {e}"))?;
    tr.absorb(&format!("{name}/y"), &fe_bytes(y_prime));
    if e != m.mul(batched_eval_timed(m, p.oracle, list, phi, &rho), m.sub(y, omega(m, p, &rho))) {
        return Err(format!("{name}: final check e ≠ Ṽ(ϱ)·(y′ − ω(ϱ))"));
    }
    Ok(Reduced { rho, y_prime: y })
}

/// The messages of the stage after `ior/final`, in transcript order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageProof {
    /// The product sum-check's rounds: `κ` of them, none without product blocks.
    pub prod_sc: Vec<Vec<u128>>,
    /// `prod/factors`: the committed factor values, none without product blocks.
    pub factors: Vec<u128>,
    pub red_theta: Vec<Vec<u128>>,
    pub y_theta_prime: u128,
    pub red_w: Vec<Vec<u128>>,
    pub y_w_prime: u128,
}

/// How a test prover departs from the protocol in this stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum StageCheat {
    #[default]
    None,
    /// Use `φ_{θ,0} + 1` in the reduction on `θ`.
    PhiTheta,
    /// Use `φ_{w,0} + 1` in the reduction on `w`.
    PhiW,
}

/// The prover's values the stage reads: the block values over `F_q` (prefixes) and the two
/// claim functions.
pub struct StageWitness<'a> {
    pub z_theta: Vec<Fe>,
    pub z_w: Vec<Fe>,
    pub claim_theta: &'a (dyn Fn(&[u128]) -> u128 + Sync),
    pub claim_w: &'a (dyn Fn(&[u128]) -> u128 + Sync),
}

/// The prover's stage after `ior/final` (the transcript has just absorbed it): Π_prod (the
/// product sum-check from `c_0`, then `prod/factors`), the claim lists with the factor claims,
/// `φ`, and the two reductions (docs/PROTOCOL.md §4.5, §4.6; with `P = 0`: no round, `c_0 = 0`, an empty
/// `prod/factors`). `view` is the instance whose factors the prover reads in Π_prod: the instance
/// itself for the honest prover, another one for a test prover (the transcript is always
/// `inst`'s). Returns the messages and the two reduced claims `(ϱ^θ, y′_θ)`, `(ϱ^w, y′_w)`.
#[allow(clippy::too_many_arguments)]
pub fn stage_prove(
    m: &FieldMont,
    q: u128,
    tr: &mut Transcript,
    inst: &Instance,
    view: &Instance,
    st: &Statement,
    beta: &[Fe],
    c0: Fe,
    y_theta: Fe,
    y_w: Fe,
    wit: StageWitness,
    cheat: StageCheat,
    honest: bool,
    tm: &mut crate::Timings,
) -> Result<(StageProof, Reduced, Reduced), String> {
    let ok = honest && cheat == StageCheat::None;
    let ids = token_list(&st.prompt_ids, &st.reply_ids);
    if ok && view.prod.is_empty() && c0 != m.zero() {
        return Err("prover self-check: c_0 ≠ 0 (u_z disagrees with ℓ_pub and the two oracle blocks)".into());
    }
    let (prod_sc, factors, fc) = prove_prod(m, q, tr, view, &ids, beta, c0, &wit.z_theta, &wit.z_w, ok, tm)?;
    let (mut lt, mut lw) = first_claims(m, inst, beta, y_theta, y_w);
    lt.extend(fc.theta);
    lw.extend(fc.w);
    let (mut pt, mut pw) = batching(m, q, tr, lt.len(), lw.len());
    match cheat {
        StageCheat::None => {}
        StageCheat::PhiTheta => pt[0] = m.add(pt[0], m.one()),
        StageCheat::PhiW => pw[0] = m.add(pw[0], m.one()),
    }
    let t = std::time::Instant::now();
    let (red_theta, y_theta_prime, rt) = reduce_prove(m, q, tr, &inst.theta.params, &lt, &pt, wit.z_theta, wit.claim_theta, ok)?;
    tm.push("reduction θ", t);
    let t = std::time::Instant::now();
    let (red_w, y_w_prime, rw) = reduce_prove(m, q, tr, &inst.w, &lw, &pw, wit.z_w, wit.claim_w, ok)?;
    tm.push("reduction w", t);
    Ok((StageProof { prod_sc, factors, red_theta, y_theta_prime, red_w, y_w_prime }, rt, rw))
}

/// The verifier's stage after `ior/final`: Π_prod (the product sum-check, the factor values, the
/// check `c_κ = Σ_p â_p·b̂_p`, `prod/factors`), then the batching and both reductions. Returns the
/// two reduced claims for the openings.
#[allow(clippy::too_many_arguments)]
pub fn stage_verify(
    m: &FieldMont,
    q: u128,
    tr: &mut Transcript,
    inst: &Instance,
    st: &Statement,
    beta: &[Fe],
    c0: Fe,
    y_theta: Fe,
    y_w: Fe,
    proof: &StageProof,
) -> Result<(Reduced, Reduced), String> {
    let ids = token_list(&st.prompt_ids, &st.reply_ids);
    let fc = verify_prod(m, q, tr, inst, &ids, beta, c0, &proof.prod_sc, &proof.factors)?;
    let (mut lt, mut lw) = first_claims(m, inst, beta, y_theta, y_w);
    lt.extend(fc.theta);
    lw.extend(fc.w);
    let (pt, pw) = batching(m, q, tr, lt.len(), lw.len());
    let rt = reduce_verify(m, q, tr, &inst.theta.params, &lt, &pt, &proof.red_theta, proof.y_theta_prime)?;
    let rw = reduce_verify(m, q, tr, &inst.w, &lw, &pw, &proof.red_w, proof.y_w_prime)?;
    Ok((rt, rw))
}
