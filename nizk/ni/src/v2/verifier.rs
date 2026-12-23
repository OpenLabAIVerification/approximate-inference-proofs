//! The v2 verifier (docs/PROTOCOL.md §4, §5, §6), and the loader of the verifier's own build.
//!
//! The verifier recomputes every challenge from the transcript. It builds both structures, the
//! layout and its own `in` itself, holds the pinned `cm`, and takes from the prover only `out`
//! and the proof. Every received field element must be canonical.

use std::path::Path;
use std::time::Instant;

use ff::{FieldElem as Fe, FieldMont};
use model::F128;
use rayon::prelude::*;
use spain::executor::build_spain_executor;
use spain::prover::scale_factor;
use spain::traits::R1CSInstance;
use transcript::{DOMAIN_V2, Transcript};

use super::budget;
use super::claims;
use super::instance::{Csr, Instance, RunParams, Statement, read_class_file};
use super::oracle::{ThetaPin, verify_opening};
use super::prod::rounding_eval;
use super::proof::Proof;
use super::sumcheck::{self, ProdPoly, ZeroCheckPoly, eq_points, eq_prefix};
use crate::Timings;
use crate::field::{canon, from_canon, from_int, pow2};
use crate::proof::{msg_fes, msg_int};
use crate::public::load_public_layout;

/// What the loader of a v1 export refuses: v1's weight blocks and public lookups (both are product
/// blocks in an instance directory).
pub fn refuse_v1_blocks(data_dir: &Path, model: &str) -> Result<(), String> {
    for (file, what) in [("blocks.json", "v1 weight blocks"), ("public_lookups.json", "public lookups")] {
        if data_dir.join(model).join(file).exists() {
            return Err(format!("out of scope for a v1 export: the export has {what} ({file}); they are product blocks in an instance directory (docs/FORMAT.md)"));
        }
    }
    Ok(())
}

/// The verifier's instance for a v1 export, a class file and the run's parameters, with the
/// dummy weight oracle (docs/PROTOCOL.md §3.9): no witness is generated.
pub fn load_instance(model: &str, data_dir: &Path, class_file: &Path, par: RunParams) -> Result<Instance, String> {
    refuse_v1_blocks(data_dir, model)?;
    let (exec, metadata) = build_spain_executor::<F128>(model.to_string(), data_dir.to_path_buf(), true);
    let (mats, _) = exec.get_matrices(scale_factor::<F128>(par.grids.f_c as usize), None);
    let public = load_public_layout(data_dir, model, metadata.num_public_values, &[])?;
    let class = read_class_file(class_file, mats.a.height())?;
    let theta = ThetaPin::dummy(par.grids.f_x, par.split)?;
    Instance::from_v1_export(&mats, &metadata, public, &class, par, theta)
}

/// `Σ_r ea[r]·Σ_c a_{rc}·eb[c]` for one matrix (numerators, without the `D_c^{−1}`).
fn eval_matrix(m: &FieldMont, mat: &Csr, ea: &[Fe], eb: &[Fe]) -> Fe {
    (0..mat.rows)
        .into_par_iter()
        .with_min_len(1 << 10)
        .fold(
            || m.zero(),
            |acc, r| {
                let (cols, vals) = mat.row(r);
                if cols.is_empty() {
                    return acc;
                }
                let s = cols.iter().zip(vals).fold(m.zero(), |s, (c, v)| m.add(s, m.mul(m.from_i128(*v), eb[*c as usize])));
                m.add(acc, m.mul(ea[r], s))
            },
        )
        .reduce(|| m.zero(), |a, b| m.add(a, b))
}

/// The six `M̃_i(α, β)`: the explicit lists, plus the rounding blocks' closed form in `A`, `B`, `C`
/// (docs/PROTOCOL.md §4.7.2; `super::prod::rounding_eval`).
pub fn eval_matrices(m: &FieldMont, inst: &Instance, alpha: &[Fe], beta: &[Fe]) -> [Fe; 6] {
    let ea = eq_prefix(m, alpha, inst.m().max(inst.m_ex()));
    let eb = eq_prefix(m, beta, inst.col_span);
    let dc_inv = m.inv(pow2(m, inst.par.grids.f_c));
    let mut u = inst.matrices().map(|mat| m.mul(eval_matrix(m, mat, &ea, &eb), dc_inv));
    let r = rounding_eval(m, inst, alpha, beta);
    for i in 0..3 {
        u[i] = m.add(u[i], r[i]);
    }
    u
}

/// `Σ_i γ^i·x_i`.
pub fn gamma_comb(m: &FieldMont, gamma: Fe, x: &[Fe]) -> Fe {
    x.iter().rev().fold(m.zero(), |acc, v| m.add(m.mul(acc, gamma), *v))
}

/// The first sum-check's final check (docs/PROTOCOL.md §4.3, §4.4, "Batching"):
/// `(v_0·v_1 − v_2)² + λ·eq(τ, α)·(v_3·v_4 − v_5)`.
pub fn zero_check_final(m: &FieldMont, v: &[Fe; 6], lambda: Fe, tau: &[Fe], alpha: &[Fe]) -> Fe {
    let approx = m.sqr(m.sub(m.mul(v[0], v[1]), v[2]));
    let exact = m.sub(m.mul(v[3], v[4]), v[5]);
    m.add(approx, m.mul(m.mul(lambda, eq_points(m, tau, alpha)), exact))
}

thread_local! {
    /// The six `M̃_i(α, β)` (canonical) and `q` of the last verification on this thread
    /// that reached the final claims, for `ni-verify --report-values` (memory against stream).
    pub static LAST_MATRIX_VALUES: std::cell::RefCell<Option<([u128; 6], u128)>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Test builds only: the templates this verifier evaluates instead of the ones
    /// it hashed and checked.
    pub(super) static OTHER_TEMPLATES: std::cell::RefCell<Option<Vec<super::template::Template>>> = const { std::cell::RefCell::new(None) };
}

pub fn verify(inst: &Instance, st: &Statement, proof: &Proof) -> Result<Timings, String> {
    verify_with(inst, st, proof, None)
}

/// [`verify`] with the matrices in memory (`stream = None`, the
/// reference) or streamed from a shape's compact files (`super::stream`). Every check,
/// every message read and every challenge is the same in both modes; what differs:
/// - before the transcript, a hollow instance runs the descriptor checks of `assert_parameters()`
///   and the record must be the instance's (its dimensions and frame,
///   `super::stream::ShapeStream::check_instance`); its item 1 is the record's;
/// - at the final claims the six explicit sums are one streamed pass over the six files
///   (`super::stream::eval_matrices`), which re-hashes each file and refuses the proof, before any
///   `u_i` is compared, if a file is not the record's; the rounding blocks' closed form is added
///   as in memory mode.
pub fn verify_with(inst: &Instance, st: &Statement, proof: &Proof, stream: Option<&super::stream::ShapeStream>) -> Result<Timings, String> {
    LAST_MATRIX_VALUES.with(|v| *v.borrow_mut() = None);
    let mut tm = Timings::default();
    let t = Instant::now();
    // Before the transcript: the hypotheses, the statement with the tightened format check, and
    // the error budget (docs/PROTOCOL.md §3.11, docs/PROTOCOL.md §3.5.2, §3.8, docs/PROTOCOL.md §6.8; docs/PROTOCOL.md §6.9 item 10).
    match stream {
        None => inst.assert_parameters()?,
        Some(sh) => {
            inst.assert_descriptors()?;
            sh.check_instance(inst)?;
        }
    }
    inst.check_statement(st)?;
    budget::check(inst)?;
    let (l, g) = (&inst.layout, &inst.par.grids);
    let mut tr = Transcript::new_with_domain(DOMAIN_V2, &inst.params_bytes(), &inst.digest(st));

    // Round 1 (docs/PROTOCOL.md §4.1): cm, the root of F_w and S, all before q.
    if proof.cm.as_slice() != inst.theta.cm {
        return Err("round 1: the proof's cm is not the pinned weight commitment".into());
    }
    let root_w: [u8; 32] = proof.root_w.as_slice().try_into().map_err(|_| "round 1: the witness commitment is not a 32-byte root".to_string())?;
    tr.absorb("ior/cm_theta", &proof.cm);
    tr.absorb("ior/commitment", &proof.root_w);
    if !inst.eps_ok(&proof.s) {
        return Err("ε check: J = S/G² is not in [0, ε²]".into());
    }
    tr.absorb("ior/S", &msg_int(&proof.s));
    let q = tr.challenge_prime_p("ior/q");
    let m = FieldMont::new(q);

    // Zero-check challenge (docs/PROTOCOL.md §4.2): an empty message, then τ_0 … τ_{s−1}, then λ.
    tr.absorb("ior/zc", &[]);
    let tau: Vec<Fe> = (0..inst.s).map(|k| m.to_mont(tr.challenge_fq(&format!("ior/tau/{k}"), q))).collect();
    let lambda = m.to_mont(tr.challenge_fq("ior/lambda", q));
    tm.push("statement, digest, S, q", t);

    // First sum-check: J mod q = S·G^{−2}.
    let t = Instant::now();
    let row_inv = m.inv(pow2(&m, g.row_bits()));
    let g_inv2 = m.sqr(m.sqr(row_inv));
    let claim1 = m.mul(from_int(&m, &proof.s), g_inv2);
    let (alpha, c_s) = sumcheck::verify(&m, q, &mut tr, "ior/sc1", &proof.sc1, inst.s, ZeroCheckPoly::DEGREE, claim1)?;
    let mut v = [m.zero(); 6];
    for (x, c) in v.iter_mut().zip(&proof.v) {
        *x = from_canon(&m, *c).map_err(|e| format!("ior/v: {e}"))?;
    }
    if zero_check_final(&m, &v, lambda, &tau, &alpha) != c_s {
        return Err("sum-check 1: final check (v_A·v_B − v_C)² + λ·eq(τ, α)·(v_Aex·v_Bex − v_Cex) ≠ c_s".into());
    }
    tr.absorb("ior/v", &msg_fes(&proof.v));
    let gamma = m.to_mont(tr.challenge_fq("ior/gamma", q));
    tm.push("sum-check 1", t);

    // Second sum-check: Σ_i γ^i·v_i = Σ_c (Σ_i γ^i·M̃_i(α, c))·z̃(c).
    let t = Instant::now();
    let claim2 = gamma_comb(&m, gamma, &v);
    let (beta, c_k) = sumcheck::verify(&m, q, &mut tr, "ior/sc2", &proof.sc2, l.k, ProdPoly::DEGREE, claim2)?;
    let mut fin = [m.zero(); 9];
    for (x, c) in fin.iter_mut().zip(&proof.fin) {
        *x = from_canon(&m, *c).map_err(|e| format!("ior/final: {e}"))?;
    }
    tr.absorb("ior/final", &msg_fes(&proof.fin));
    tm.push("sum-check 2", t);

    // Final claims (docs/PROTOCOL.md §4.3, §4.4): the six matrices at (α, β), the second sum-check's final check.
    let t = Instant::now();
    // Without the table of eq(β, ·) over the column span (`fast::eval_matrices`); the
    // reference is `eval_matrices` (`--reference-paths`). The same six values either way.
    let mut u = match stream {
        None if inst.no_remainder => {
            // Six matrices without an entry (and without row pointers to walk): the rounding
            // blocks' closed form alone.
            let mut u = [m.zero(); 6];
            u[..3].copy_from_slice(&rounding_eval(&m, inst, &alpha, &beta));
            tm.push("evaluate the six matrices: rounding blocks, closed form", t);
            u
        }
        None => {
            let u = if super::fast::reference() { eval_matrices(&m, inst, &alpha, &beta) } else { super::fast::eval_matrices(&m, inst, &alpha, &beta) };
            tm.push("evaluate the six matrices", t);
            u
        }
        Some(sh) => {
            // The six files in one streamed pass, each re-hashed against the record.
            let (mut u, _) = super::stream::eval_matrices(&m, inst, sh, &alpha, &beta)?;
            tm.push("evaluate the six matrices: streamed pass and re-hash", t);
            let t = Instant::now();
            let r = rounding_eval(&m, inst, &alpha, &beta);
            for i in 0..3 {
                u[i] = m.add(u[i], r[i]);
            }
            tm.push("evaluate the six matrices: rounding blocks, closed form", t);
            u
        }
    };
    // The templates' part of the six (docs/PROTOCOL.md §4.7.5), in closed form, from the list that item 1b hashed and
    // `assert_parameters()` checked. An error rejects.
    if !inst.templates.is_empty() {
        let t = Instant::now();
        #[cfg(not(test))]
        let templates = &inst.templates;
        #[cfg(test)]
        let templates = &OTHER_TEMPLATES.with(|o| o.borrow().clone()).unwrap_or_else(|| inst.templates.clone());
        let r = super::template::eval_templates(&m, l, g.f_c, templates, &alpha, &beta).map_err(|e| format!("templates: {e}"))?;
        for i in 0..6 {
            u[i] = m.add(u[i], r[i]);
        }
        tm.push("templates, closed form", t);
    }
    // The margin block's part of Ã^ex, B̃^ex, C̃^ex at (α, β) in closed form (docs/PROTOCOL.md §4.7.4): the
    // verifier never expands the block. The entries that depend on the reply (the absent −T on
    // c_one in the rows (p, y_p)) come from the statement's reply, which item 8 hashes.
    if let Some(mb) = &inst.margin {
        let t = Instant::now();
        let ids = super::prod::token_list(&st.prompt_ids, &st.reply_ids);
        let y = mb.reply(inst, &ids)?;
        let r = mb.eval(&m, inst, &y, &alpha, &beta);
        for i in 0..3 {
            u[3 + i] = m.add(u[3 + i], r[i]);
        }
        tm.push("margin block, closed form", t);
    }
    LAST_MATRIX_VALUES.with(|v| *v.borrow_mut() = Some((u.map(|x| canon(&m, x)), q)));
    let t = Instant::now();
    if u[..] != fin[..6] {
        return Err("final claims: a u_i differs from M̃_i(α, β)".into());
    }
    let (u_z, y_theta, y_w) = (fin[6], fin[7], fin[8]);
    if c_k != m.mul(gamma_comb(&m, gamma, &u), u_z) {
        return Err("sum-check 2: final check c′_k ≠ (Σ γ^i·u_i)·u_z".into());
    }
    let c0 = claims::c0(&m, inst, st, &beta, u_z, y_theta, y_w);
    tm.push("z̃(β): ℓ_pub, σ, ω, c_0", t);

    // After ior/final: Π_prod (with P = 0: c_0 = 0, docs/PROTOCOL.md §4.5), the batching and the two claim
    // reductions.
    let t = Instant::now();
    claims::CLAIM_EVAL_SECONDS.with(|s| s.borrow_mut().clear());
    let (rt, rw) = claims::stage_verify(&m, q, &mut tr, inst, st, &beta, c0, y_theta, y_w, &proof.stage)?;
    tm.push("Π_prod and reductions", t);

    // The two openings, weights first (docs/PROTOCOL.md §5.3, §5.10, §5.11): (q, μ_θ = y′_θ, ϱ^θ) against the pinned cm, then
    // (q, μ_w = y′_w, ϱ^w) against the root of F_w.
    let cv = |x: &[Fe]| -> Vec<u128> { x.iter().map(|e| canon(&m, *e)).collect() };
    let t = Instant::now();
    verify_opening(&inst.theta.params, &inst.theta.cm, q, canon(&m, rt.y_prime), &cv(&rt.rho), &proof.open_theta, &mut tr)?;
    tm.push("opening θ", t);
    let t = Instant::now();
    verify_opening(&inst.w, &root_w, q, canon(&m, rw.y_prime), &cv(&rw.rho), &proof.open_w, &mut tr)?;
    tm.push("opening w", t);
    Ok(tm)
}
