//! The verifier of the non-interactive argument under protocol v1 (v2's is in `v2`).
//!
//! It recomputes every challenge from the transcript, so a proof is a byte string the verifier
//! checks alone. Every received field element must be canonical (`< q`).

use std::path::Path;
use std::time::Instant;

use ff::{FieldElem, FieldMont};
use model::F128;
use spain::executor::build_spain_executor;
use spain::inputs::R1CSMatrices;
use spain::prover::scale_factor;
use spain::traits::{MatrixIntOps, R1CSInstance};
use spain::verifier::smart_r1cs_eval;
use transcript::Transcript;

use crate::blocks::{Block, check_exclusivity, eval_blocks, load_blocks};
use crate::public::{Lookup, Prompt, PublicLayout, load_lookups, load_public_layout};
use crate::field::{canon, eq_table, from_canon, from_int, horner, pow2};
use crate::pcs::ClaimPcs;
use crate::proof::{Proof, msg_fes, msg_int};
use crate::statement::{InstanceDigest, Layout, Statement, params_bytes};
use crate::Timings;

/// The verifier's side of the instance, from the export (its own build) and without any witness
/// generation: the explicit matrices, the structured blocks, the public lookups and the public block's
/// layout (from which it builds `in`), the layout of `z`, and the digest.
pub struct Instance {
    pub mats: R1CSMatrices<i128>,
    pub blocks: Vec<Block>,
    pub lookups: Vec<Lookup>,
    pub public: PublicLayout,
    pub layout: Layout,
    pub digest: InstanceDigest,
}

pub fn load_instance(model_name: &str, data_dir: &Path, d_bits: u32) -> Result<Instance, String> {
    let (exec, metadata) =
        build_spain_executor::<F128>(model_name.to_string(), data_dir.to_path_buf(), true);
    let (mats, _) = exec.get_matrices(scale_factor::<F128>(d_bits as usize), None);
    let layout = Layout::new(&metadata, mats.a.height(), mats.a.width())?;
    let blocks = load_blocks(data_dir, model_name, &layout, d_bits)?;
    check_exclusivity(&blocks, &mats)?;
    let lookups = load_lookups(data_dir, model_name, d_bits)?;
    let public = load_public_layout(data_dir, model_name, layout.pub_len, &lookups)?;
    let digest = InstanceDigest::of(&mats, &blocks);
    Ok(Instance { mats, blocks, lookups, public, layout, digest })
}

impl Instance {
    /// The statement the verifier checks (who builds the instance: docs/PROTOCOL.md §3.8): its own
    /// `D`, `b`, `ε`, `in` derived from the user-level input, and the prover's `out`, taken from
    /// `claimed` (the prover's public block, whose `in` part must agree).
    pub fn statement(&self, d_bits: u32, b: u32, eps: rug::Rational, prompt: &Prompt, claimed: &[i128]) -> Result<Statement, String> {
        let public = self.public.statement_public(&self.lookups, prompt, claimed, d_bits)?;
        Ok(Statement { d_bits, b, eps, layout: self.layout.clone(), public })
    }
}

/// One received round polynomial: `deg + 1` canonical coefficients with `h(0) + h(1) = claim`.
fn check_round(
    m: &FieldMont,
    poly: &[u128],
    deg: usize,
    claim: FieldElem,
) -> Result<Vec<FieldElem>, String> {
    if poly.len() != deg + 1 {
        return Err(format!("{} coefficients, expected {}", poly.len(), deg + 1));
    }
    let coeffs = poly.iter().map(|x| from_canon(m, *x)).collect::<Result<Vec<_>, _>>()?;
    let h1 = coeffs.iter().fold(m.zero(), |a, c| m.add(a, *c));
    if m.add(coeffs[0], h1) != claim {
        return Err("h(0) + h(1) ≠ claim".into());
    }
    Ok(coeffs)
}

pub fn verify<P: ClaimPcs>(
    stmt: &Statement,
    inst: &Instance,
    proof: &Proof,
    pcs: &P,
) -> Result<Timings, String> {
    let (mats, blocks, idg) = (&inst.mats, &inst.blocks, &inst.digest);
    let mut tm = Timings::default();
    let t = Instant::now();
    let l = &stmt.layout;
    if *l != inst.layout {
        return Err("statement: layout differs from the instance".into());
    }
    stmt.check_hypotheses(idg)?;
    // `in` is the verifier's own (Instance::statement). Second line of defence for any other
    // caller: the constant 1, and each lookup output (GPT-2's embeddings) is table[id] for the
    // block's own ids.
    inst.public.check_block(&inst.lookups, &stmt.public, stmt.d_bits)?;
    if mats.a.height() != l.m || mats.a.width() != l.n {
        return Err("statement: matrices do not match the layout".into());
    }
    // The commitment's parameters (its hypotheses checked) and the error budget (docs/PROTOCOL.md §6.8).
    let pcs_fields = pcs.params_fields(stmt.b, l.k_w)?;
    crate::budget::check(stmt, pcs)?;
    let mut tr = Transcript::new(&params_bytes(&pcs_fields), &stmt.digest(idg));

    // Round 1.
    tr.absorb("ior/commitment", &proof.commitment);
    if !stmt.eps_ok(&proof.s) {
        return Err("ε check: J = S/D^8 is not in [0, ε²]".into());
    }
    tr.absorb("ior/S", &msg_int(&proof.s));
    let q = tr.challenge_prime_p("ior/q");
    let m = FieldMont::new(q);
    let d_inv = m.inv(pow2(&m, stmt.d_bits));
    let mut d_inv8 = d_inv;
    for _ in 0..3 {
        d_inv8 = m.sqr(d_inv8);
    }
    let mut claim = m.mul(from_int(&m, &proof.s), d_inv8);
    tm.push("statement, S, q", t);

    // First sum-check.
    let t = Instant::now();
    if proof.sc1.len() != l.s {
        return Err(format!("sum-check 1: {} rounds, expected {}", proof.sc1.len(), l.s));
    }
    let mut alpha = Vec::with_capacity(l.s);
    for (j, poly) in proof.sc1.iter().enumerate() {
        let coeffs = check_round(&m, poly, 4, claim).map_err(|e| format!("sum-check 1, round {j}: {e}"))?;
        let label = format!("ior/sc1/{j}");
        tr.absorb(&label, &msg_fes(poly));
        let r = m.to_mont(tr.challenge_fq(&format!("{label}/r"), q));
        claim = horner(&m, &coeffs, r);
        alpha.push(r);
    }
    let v: Vec<FieldElem> = proof.v.iter().map(|x| from_canon(&m, *x)).collect::<Result<_, _>>()?;
    if m.sqr(m.sub(m.mul(v[0], v[1]), v[2])) != claim {
        return Err("sum-check 1: final check (v_a·v_b − v_c)² ≠ c_s".into());
    }
    tr.absorb("ior/v", &msg_fes(&proof.v));
    let gamma = m.to_mont(tr.challenge_fq("ior/gamma", q));
    let gamma2 = m.sqr(gamma);
    tm.push("sum-check 1", t);

    // Second sum-check.
    let t = Instant::now();
    if proof.sc2.len() != l.k {
        return Err(format!("sum-check 2: {} rounds, expected {}", proof.sc2.len(), l.k));
    }
    claim = m.add(m.add(v[0], m.mul(gamma, v[1])), m.mul(gamma2, v[2]));
    let mut beta = Vec::with_capacity(l.k);
    for (j, poly) in proof.sc2.iter().enumerate() {
        let coeffs = check_round(&m, poly, 2, claim).map_err(|e| format!("sum-check 2, round {j}: {e}"))?;
        let label = format!("ior/sc2/{j}");
        tr.absorb(&label, &msg_fes(poly));
        let r = m.to_mont(tr.challenge_fq(&format!("{label}/r"), q));
        claim = horner(&m, &coeffs, r);
        beta.push(r);
    }
    let fin: Vec<FieldElem> = proof.fin.iter().map(|x| from_canon(&m, *x)).collect::<Result<_, _>>()?;
    let (ua, ub, uc, uz, y) = (fin[0], fin[1], fin[2], fin[3], fin[4]);
    tr.absorb("ior/final", &msg_fes(&proof.fin));
    tm.push("sum-check 2", t);

    // Final claims: the matrices at (α, β), the second sum-check's final check, and z̃(β).
    let t = Instant::now();
    let mats_mont = R1CSMatrices {
        a: mats.a.rat_to_mont(d_inv, &m),
        b: mats.b.rat_to_mont(d_inv, &m),
        c: mats.c.rat_to_mont(d_inv, &m),
    };
    let (xa, xb, xc) = smart_r1cs_eval(&m, &mats_mont, &alpha, &beta, &l.ranges());
    let (ba, bb, bc) = eval_blocks(&m, blocks, &alpha, &beta, d_inv);
    let (ea, eb, ec) = (m.add(xa, ba), m.add(xb, bb), m.add(xc, bc));
    tm.push("evaluate Ã, B̃, C̃", t);
    let t = Instant::now();
    if (ua, ub, uc) != (ea, eb, ec) {
        return Err("final claims: u_a, u_b, u_c differ from Ã, B̃, C̃ at (α, β)".into());
    }
    let comb = m.add(m.add(ua, m.mul(gamma, ub)), m.mul(gamma2, uc));
    if claim != m.mul(comb, uz) {
        return Err("sum-check 2: final check c′_k ≠ (u_a + γu_b + γ²u_c)·u_z".into());
    }
    let (beta_w, beta_top) = (&beta[..l.k_w], beta[l.k_w]);
    let eq = eq_table(&m, beta_w);
    let ez0 = stmt.public.iter().zip(&eq).fold(m.zero(), |a, (x, e)| m.add(a, m.mul(m.from_i128(*x), *e)));
    let uz_want = m.add(
        m.mul(m.sub(m.one(), beta_top), m.mul(ez0, d_inv)),
        m.mul(beta_top, m.mul(d_inv, y)),
    );
    if uz != uz_want {
        return Err("final claims: u_z ≠ ℓ_pub(β) + σ(β)·D^{−1}·y".into());
    }
    let mu = m.add(y, pow2(&m, stmt.b - 1));
    tm.push("z̃(β)", t);

    // The commitment opening.
    let t = Instant::now();
    let beta_w_c: Vec<u128> = beta_w.iter().map(|x| canon(&m, *x)).collect();
    pcs.verify(&proof.commitment, stmt.b, l.k_w, q, &beta_w_c, canon(&m, mu), &proof.opening, &mut tr)?;
    tm.push("opening", t);
    Ok(tm)
}
