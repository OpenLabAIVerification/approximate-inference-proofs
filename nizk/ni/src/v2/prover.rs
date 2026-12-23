//! The v2 prover (docs/PROTOCOL.md §4, §5, §6): Π_IOR v2 with the zero-check, then the stage after
//! `ior/final` (no product block: the batching and the two claim reductions), then the weight
//! opening and the witness opening.
//!
//! [`prove_core`] runs on any instance, statement and witness; the hand-built
//! micro-benchmarks call it directly. [`prove_export`] is the front for a v1 export: the
//! artifact's executor computes the witness as for v1 (binary128, one cast `trunc(w·2^{F_c})`),
//! a re-rounding puts it on `D_x` (round half to even), and the public values are put on
//! `D_g`: `in` as the verifier derives it, `out` by rounding the executor's value.
//!
//! **The honest prover aborts** (docs/PROTOCOL.md §6.9) on a value outside its width and on a nonzero
//! value in an empty slot (both in `bitz::typed`, when the witness is encoded), and on a nonzero
//! exact residual, naming the first such row (here).

use std::path::{Path, PathBuf};
use std::time::Instant;

use ff::{FieldElem as Fe, FieldMont};
use model::F128;
use rayon::prelude::*;
use rug::Integer;
use spain::executor::{SpainExecutor, build_spain_executor};
use spain::prover::{ProverState, scale_factor};
use transcript::{DOMAIN_V2, Transcript};

use std::sync::Arc;

use super::budget;
use super::claims::{self, StageCheat, StageWitness};
use super::exact::{Assignment, Rows, zero_bitmap};
use super::instance::{Instance, RunParams, Statement, read_class_file};
use super::oracle::{ThetaOracle, ThetaPin, WitnessOracle};
use super::prod::{add_rounding_to_table, exact_products, product_columns, rounding_field, rounding_residuals, token_list};
use super::proof::Proof;
use super::sumcheck::{self, ProdPoly, ZeroCheckPoly, eq_prefix};
use super::verifier::{eval_matrices, gamma_comb, refuse_v1_blocks, zero_check_final};
use crate::Timings;
use crate::blocks::i256_to_field;
use crate::field::{canon, from_int, pow2};
use crate::proof::{msg_fes, msg_int};
use crate::prover::{WitnessRange, regrid_witness, round_to_grid};
use crate::public::{load_prompt, load_public_layout};

/// How a test prover departs from the protocol. Each variant computes with a challenge, a value
/// or a factor that is not the protocol's, and otherwise follows the protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum Cheat {
    #[default]
    None,
    /// `τ_0 + 1` in the first sum-check.
    Tau,
    /// `λ + 1` in the first sum-check.
    Lambda,
    /// `φ_{θ,0} + 1` in the reduction on `θ`.
    PhiTheta,
    /// `φ_{w,0} + 1` in the reduction on `w`.
    PhiW,
    /// A product value of the prover's choice in the first stage: `Y^(0)_{00}` plus one unit of
    /// its grid, with `S` computed from it.
    ProductValue,
    /// One weight entry different from the committed one, `cm` unchanged: the
    /// first position of `Θ` that a factor or a bias reads, plus one unit.
    ThetaEntry,
    /// A test prover for supports, first cheat: every supported factor read on its full rectangle (the masked
    /// entries in `Y`, the rounded output, `E`, `S`, `A_p`, `â_p` and the claim vectors).
    FullRectangle,
    /// The same, variant: honest first stage, but `A_p` and `â_p` (and the claim vectors) from
    /// the full rectangle.
    FullRectangleProd,
    /// A test prover for packed placements: a masked product entry moved into a kept one. In the first
    /// supported rounding block, the prover puts the product value of the masked entry `(0, 1)`
    /// into the product column of the kept entry `(1, 0)` (and the reverse), so that the row of
    /// `(1, 0)` rounds `Ŷ_{10}` from another product entry. `S` is computed from those values.
    MovedScore,
    /// A test prover for packed placements: it computes `A·V` from a `P` that attends to a
    /// later token. The first packed left factor is read with one more entry, the masked
    /// `(0, 1)` (which has no position), taken from the position of `(0, 0)`: in `Y`, the rounded
    /// output, `E`, `S`, `A_p`, `â_p` and the claim vector.
    AttendLater,
    /// The variant: honest first stage, but `A_p`, `â_p` and the claim vector with that entry.
    AttendLaterProd,
}

/// The instance as the `Cheat::AttendLater` prover reads it: the first packed left
/// factor with one more entry, the masked `(0, 1)`, read from the position of the kept `(0, 0)`.
/// A packed factor has no masked position, so the cheating prover takes the value from a
/// committed position of its choice.
pub fn attend_later_view(inst: &Instance) -> Result<Instance, String> {
    use super::place::{Inner, Piece, Placement};
    use super::prod::Factor;
    let mut v = inst.clone();
    for b in v.prod.iter_mut() {
        if let Factor::Committed { oracle, place, param, .. } = &b.left {
            if place.is_packed() && b.k >= 2 && place.piece_of(0, 1).is_none() {
                let p00 = place.piece_of(0, 0).ok_or("cheat attend-later: the packed factor does not keep (0, 0)")?.pos(0, 0);
                let mut pieces = place.pieces.clone();
                pieces.push(Piece { i0: 0, i1: 1, j0: 1, j1: 2, inner: Inner::Row, a: 0, base: p00 });
                b.left = Factor::Committed { oracle: *oracle, place: Placement::new(pieces), support: None, param: param.clone() };
                return Ok(v);
            }
        }
    }
    Err("cheat attend-later: the instance has no packed left factor that masks (0, 1)".into())
}

/// Test knobs. The honest prover is `Knobs::default()`.
#[derive(Clone, Default)]
pub struct Knobs {
    /// Claim this `S` instead of the true one.
    pub claim_s: Option<Integer>,
    /// Switch off the honest prover's exactness check: prove on with a nonzero exact residual.
    pub no_exact_abort: bool,
    pub cheat: Cheat,
    /// Also return the bitmap of the rows with integer residual 0, in the export's row order.
    pub zero_bitmap: bool,
    /// A test prover's own reading of the instance: it computes the products of the first stage
    /// (`view`) and Π_prod's tables and claims (`view_prod`, default `view`) with these instead of
    /// the instance, and hashes the true instance into the transcript. The tests'
    /// cheating provers on products and supports are such provers.
    pub view: Option<Arc<Instance>>,
    pub view_prod: Option<Arc<Instance>>,
}

impl std::fmt::Debug for Knobs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Knobs")
            .field("claim_s", &self.claim_s)
            .field("no_exact_abort", &self.no_exact_abort)
            .field("cheat", &self.cheat)
            .field("view", &self.view.is_some())
            .field("view_prod", &self.view_prod.is_some())
            .finish()
    }
}

impl Knobs {
    pub fn honest(&self) -> bool {
        self.claim_s.is_none() && !self.no_exact_abort && self.cheat == Cheat::None && self.view.is_none() && self.view_prod.is_none()
    }
}

pub struct CoreOutput {
    pub proof: Proof,
    /// The true `S` of the witness over the approximate rows (the rounding rows included).
    pub true_s: Integer,
    /// `max_r |e_r|` over the approximate rows (`E_r = e_r/G`).
    pub max_e: Integer,
    pub q: u128,
    /// Exact rows with a nonzero integer residual: their number and the first of them (only
    /// nonzero under `no_exact_abort`).
    pub exact_nonzero: (u64, Vec<usize>),
    pub zero_bitmap: Option<(Vec<u8>, u64)>,
    /// SHA-256 over every product value the prover put into the first stage.
    pub product_digest: [u8; 32],
    /// What the hot paths did (for the report).
    pub notes: Vec<String>,
    /// The lean prover's matrix source (`super::matsrc`): the mode (`memory`, the
    /// instance's CSRs; `stream`, the compact files of a shape record), the six entry counts (the
    /// summary's `instance.nnz`, which the instance no longer holds once the lean prover dropped or
    /// never built its matrices), and for the stream its passes, bytes and the files'
    /// hashes. `None` for the default prover (the summary reads the CSRs as before).
    pub matrix_report: Option<serde_json::Value>,
}

/// The exactness abort's message: the first exact row with a nonzero residual.
fn exactness_error(inst: &Instance, count: u64, first: usize) -> String {
    let src = match (inst.exact_src.get(first), inst.margin.as_ref().and_then(|mb| mb.row_of(first as u64))) {
        (Some(r), _) => format!(" (row {r} of the export)"),
        (None, Some((p, k))) => format!(" (the margin row of decision {p}, token {k}: u − z − T·[k ≠ y] − R_w ≠ v, docs/PROTOCOL.md §3.7)"),
        (None, None) => String::new(),
    };
    format!("exactness: exact row {first}{src} has a nonzero integer residual; {count} exact row(s) do")
}

/// [`prove_core`] for a caller that owns the instance and the witness integers. With
/// `BITZ_LEAN=1` the lean prover ([`super::lean::prove`]) converts `f` in place to `z_w` and drops
/// the six matrices after the final claims; otherwise this is `prove_core(inst, st, &f, …)`.
/// The same proof either way.
pub fn prove_core_owned(inst: &mut Instance, st: &Statement, f: Vec<i128>, theta: &ThetaOracle, knobs: &Knobs, tm: &mut Timings) -> Result<CoreOutput, String> {
    match super::lean::config()? {
        Some(j) => super::lean::prove(super::lean::InstIn::Owned(inst), st, super::lean::FIn::Owned(f), theta, knobs, tm, j),
        None => prove_core(inst, st, &f, theta, knobs, tm),
    }
}

/// Prove `st` for `inst` with the witness integers `f` on `D_x` (the positions `x < n_w^used`)
/// and the weight oracle `theta`.
///
/// With `BITZ_LEAN=1` this runs the lean prover on the borrowed instance and witness
/// ([`super::lean::prove`]: the same proof; the matrices and `f` stay the caller's).
pub fn prove_core(inst: &Instance, st: &Statement, f: &[i128], theta: &ThetaOracle, knobs: &Knobs, tm: &mut Timings) -> Result<CoreOutput, String> {
    if let Some(j) = super::lean::config()? {
        return super::lean::prove(super::lean::InstIn::Shared(inst), st, super::lean::FIn::Shared(f), theta, knobs, tm, j);
    }
    if !inst.templates.is_empty() {
        return Err("the reference prover (BITZ_LEAN=0, --prover reference) and the test provers read the instance's explicit matrices: an instance with templates is refused; the lean prover proves it".into());
    }
    let honest = knobs.honest();
    // Before the transcript: the hypotheses, the statement with the format check, the budget.
    inst.assert_parameters()?;
    inst.check_statement(st)?;
    budget::check(inst)?;
    let (l, g) = (&inst.layout, &inst.par.grids);
    if *theta.params() != inst.theta.params || theta.cm() != inst.theta.cm {
        return Err("the weight oracle this prover holds is not the one the instance pins (parameters or cm differ)".into());
    }

    // The witness oracle: encoding (two of the three aborts) and commitment.
    let t = Instant::now();
    let wo = WitnessOracle::commit(&inst.w, f)?;
    tm.push("commit w", t);

    // The products Y = X·W over the integers (docs/PROTOCOL.md §3.5, §4.5), from the factors as this prover
    // reads them: the instance's, or a test prover's view.
    let full = match knobs.cheat {
        Cheat::FullRectangle | Cheat::FullRectangleProd => Some(inst.without_supports()),
        Cheat::AttendLater | Cheat::AttendLaterProd => Some(attend_later_view(inst)?),
        _ => None,
    };
    let view = knobs.view.as_deref().or(full.as_ref().filter(|_| matches!(knobs.cheat, Cheat::FullRectangle | Cheat::AttendLater))).unwrap_or(inst);
    let view_prod = knobs.view_prod.as_deref().or(knobs.view.as_deref()).or(full.as_ref()).unwrap_or(inst);
    let tfun = |x: u64| theta.t(x as usize);
    let t = Instant::now();
    let ids = token_list(&st.prompt_ids, &st.reply_ids);
    // The products streamed from the weight oracle (`fast::exact_products`); the
    // reference is `exact_products` (`--reference-paths`). The same integers either way.
    let mut notes: Vec<String> = vec![];
    let mut prods = if super::fast::reference() {
        notes.push("reference paths (--reference-paths)".into());
        exact_products(view, &ids, f, &tfun)?
    } else {
        let (p, st) = super::fast::exact_products(view, &ids, f, &tfun, theta.max_abs_bits())?;
        notes.push(format!("products: {} blocks in i128 ({} of them with i64 factors; {} multiply-adds), {} with the reference's 256-bit arithmetic", st.i128_blocks, st.i64_blocks, st.i128_macs, st.reference_blocks));
        p
    };
    if knobs.cheat == Cheat::ProductValue {
        let y = prods.y.first_mut().and_then(|y| y.first_mut()).ok_or("cheat product-value: the instance has no product block")?;
        *y = y.checked_add(i256::I256::from_i128(1)).ok_or("overflow")?;
    }
    if knobs.cheat == Cheat::MovedScore {
        // Y[1, 0] (kept) and Y[0, 1] (masked) of the first supported
        // rounding block's product exchanged.
        let rb = inst
            .round
            .iter()
            .find(|rb| {
                let b = &inst.prod[rb.p];
                b.m >= 2 && b.n >= 2 && rb.support.is_some_and(|s| s.contains(1, 0, b.n) && !s.contains(0, 1, b.n))
            })
            .ok_or("cheat moved-score: no supported rounding block that keeps (1, 0) and masks (0, 1)")?;
        let n = inst.prod[rb.p].n as usize;
        prods.y[rb.p].swap(n, 1);
    }
    let product_digest = prods.digest();
    tm.push("products Y = X·W", t);

    // Exact integers: the row sums of both structures, the exactness check, and S (the explicit
    // approximate rows, then the rounding rows).
    let t = Instant::now();
    let row_bits = g.row_bits();
    let asg = Assignment::build(inst, st, f, |x| theta.t(x))?;
    let (ra, re) = rayon::join(|| Rows::of(&inst.approx, &asg), || Rows::of(&inst.exact, &asg));
    let (ra, re) = (ra?, re?);
    let mut exact_nonzero = re.nonzero_rows(row_bits, 16);
    // The margin rows are exact rows held as a descriptor (zero rows of the explicit
    // lists); their integer residuals are decided here (docs/PROTOCOL.md §3.7, §4.9).
    let margin_y = match &inst.margin {
        Some(mb) => Some(mb.reply(inst, &ids)?),
        None => None,
    };
    if let (Some(mb), Some(y)) = (&inst.margin, &margin_y) {
        let (n, first) = mb.nonzero_rows(inst, y, f, 16);
        exact_nonzero.0 += n;
        exact_nonzero.1.extend(first);
        exact_nonzero.1.sort_unstable();
        exact_nonzero.1.truncate(16);
    }
    if exact_nonzero.0 > 0 && !knobs.no_exact_abort {
        return Err(exactness_error(inst, exact_nonzero.0, exact_nonzero.1[0]));
    }
    let (mut true_s, mut max_e) = ra.s_and_max(row_bits);
    let (rs, rmax) = rounding_residuals(inst, &prods, f, &tfun);
    true_s += rs;
    if rmax > max_e {
        max_e = rmax;
    }
    let bitmap = knobs.zero_bitmap.then(|| zero_bitmap(inst, &ra, &re));
    let s = knobs.claim_s.clone().unwrap_or_else(|| true_s.clone());
    tm.push("compute S", t);

    // Round 1 (docs/PROTOCOL.md §4.1).
    let mut tr = Transcript::new_with_domain(DOMAIN_V2, &inst.params_bytes(), &inst.digest(st));
    tr.absorb("ior/cm_theta", &inst.theta.cm);
    tr.absorb("ior/commitment", &wo.root);
    tr.absorb("ior/S", &msg_int(&s));
    let q = tr.challenge_prime_p("ior/q");
    let m = FieldMont::new(q);

    // The instance over F_q: the six row vectors g_M = N·(D_c·D_g)^{−1} from the exact row sums,
    // and z = zg·D_g^{−1}.
    let t = Instant::now();
    let two128 = pow2(&m, 128);
    let row_inv = m.inv(pow2(&m, row_bits));
    let to_field = |v: &Vec<i256::I256>| -> Vec<Fe> {
        v.par_iter().with_min_len(1 << 12).map(|x| m.mul(i256_to_field(&m, *x, two128), row_inv)).collect()
    };
    let mut rows = [to_field(&ra.a), to_field(&ra.b), to_field(&ra.c), to_field(&re.a), to_field(&re.b), to_field(&re.c)];
    drop((ra, re));
    // The rounding rows: g_A = g_p·Y_ij + bias_j, g_B = 1, g_C = Ŷ_ij (they have no explicit entry).
    for (r, ga, gc) in rounding_field(&m, inst, &prods, f, &tfun) {
        let r = r as usize;
        rows[0][r] = ga;
        rows[1][r] = m.one();
        rows[2][r] = gc;
    }
    // The margin rows: g_Aex = u_p − z_{p,k} − T·[k ≠ y_p] − R_w, g_Bex = 1, g_Cex = v_{p,k}.
    if let (Some(mb), Some(y)) = (&inst.margin, &margin_y) {
        for (r, ga, gc) in mb.rows_field(&m, inst, y, f) {
            let r = r as usize;
            rows[3][r] = ga;
            rows[4][r] = m.one();
            rows[5][r] = gc;
        }
    }
    let dg_inv = m.inv(pow2(&m, g.f_g()));
    let mut z: Vec<Fe> = asg.values().par_iter().with_min_len(1 << 12).map(|x| m.mul(m.from_i128(*x), dg_inv)).collect();
    drop(asg);
    // The product columns hold Y (never committed or sent).
    for (c, y) in product_columns(&m, inst, &prods) {
        z[c as usize] = y;
    }
    drop(prods);
    let block = |b: &super::instance::Block| z[b.col(0) as usize..(b.col(0) + b.n_used) as usize].to_vec();
    let (z_theta, z_w) = (block(&l.theta), block(&l.w));
    tm.push("instance over F_q", t);

    // Zero-check challenge (docs/PROTOCOL.md §4.2), then the first sum-check (docs/PROTOCOL.md §4.3, §4.4).
    let t = Instant::now();
    tr.absorb("ior/zc", &[]);
    let tau: Vec<Fe> = (0..inst.s).map(|k| m.to_mont(tr.challenge_fq(&format!("ior/tau/{k}"), q))).collect();
    let lambda = m.to_mont(tr.challenge_fq("ior/lambda", q));
    let (mut tau_p, mut lambda_p) = (tau.clone(), lambda);
    match knobs.cheat {
        Cheat::Tau => tau_p[0] = m.add(tau_p[0], m.one()),
        Cheat::Lambda => lambda_p = m.add(lambda_p, m.one()),
        _ => {}
    }
    let claim1 = m.mul(from_int(&m, &s), m.sqr(m.sqr(row_inv)));
    let mut zc = ZeroCheckPoly::new(rows, &tau_p, lambda_p);
    let (sc1, alpha, c_s) = sumcheck::prove(&mut zc, &m, q, &mut tr, "ior/sc1", claim1);
    let v = zc.finals(&m);
    drop(zc);
    if honest && zero_check_final(&m, &v, lambda, &tau, &alpha) != c_s {
        return Err("prover self-check: (v_A·v_B − v_C)² + λ·eq(τ, α)·(v_Aex·v_Bex − v_Cex) ≠ c_s".into());
    }
    let v_c = v.map(|x| canon(&m, x));
    tr.absorb("ior/v", &msg_fes(&v_c));
    let gamma = m.to_mont(tr.challenge_fq("ior/gamma", q));
    tm.push("sum-check 1", t);

    // Second sum-check: the column table T(c) = Σ_i γ^i·M̃_i(α, c), against z̃.
    let t = Instant::now();
    let ea = eq_prefix(&m, &alpha, inst.m().max(inst.m_ex()));
    let claim2 = gamma_comb(&m, gamma, &v);
    // The table on its live segments only, the rounds skipping the segments where the
    // batched column is zero (most of Θ: `fast::sc2_table`, `fast::SegProdPoly`); the reference is
    // the dense table and the dense ProdPoly (`--reference-paths`). The same round polynomials,
    // challenges and finals either way.
    let (sc2, beta, c_k, t_beta, u_z) = if super::fast::reference() {
        let dc_inv = m.inv(pow2(&m, g.f_c));
        let mut table = vec![m.zero(); inst.col_span];
        let mut coef = dc_inv;
        for mat in inst.matrices() {
            // The products in parallel, in the order of the entries; then one pass of additions.
            let prods: Vec<Fe> = (0..mat.rows)
                .into_par_iter()
                .with_min_len(1 << 10)
                .flat_map_iter(|r| {
                    let w = m.mul(ea[r], coef);
                    mat.row(r).1.iter().map(move |a| m.mul(w, m.from_i128(*a)))
                })
                .collect();
            for (c, p) in mat.cols.iter().zip(prods) {
                table[*c as usize] = m.add(table[*c as usize], p);
            }
            coef = m.mul(coef, gamma);
        }
        add_rounding_to_table(&m, inst, &ea, gamma, &mut table);
        if let (Some(mb), Some(y)) = (&inst.margin, &margin_y) {
            mb.add_to(&m, inst, y, &ea, gamma, |c, v| table[c as usize] = m.add(table[c as usize], v));
        }
        drop(ea);
        let mut inner = ProdPoly::new(vec![(table, z)], l.k);
        let (sc2, beta, c_k) = sumcheck::prove(&mut inner, &m, q, &mut tr, "ior/sc2", claim2);
        let (t_beta, u_z) = inner.finals(&m)[0];
        (sc2, beta, c_k, t_beta, u_z)
    } else {
        let seg = super::fast::SegProdPoly::SEG_BITS.min(l.k);
        let t1 = Instant::now();
        let sct = super::fast::sc2_table(&m, inst, margin_y.as_deref(), &ea, gamma, seg.max(1));
        drop(ea);
        let table_s = t1.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let mut inner = super::fast::SegProdPoly::from_live(&m, sct, z, l.k);
        let seg_s = t1.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let (sc2, beta, c_k) = sumcheck::prove(&mut inner, &m, q, &mut tr, "ior/sc2", claim2);
        let (t_beta, u_z) = inner.finals(&m);
        notes.push(format!("sum-check 2: {} of {} segments of 2^{seg} live ({} entries of 2^{}); table {table_s:.2} s, segments {seg_s:.2} s, rounds {:.2} s",
            inner.live_entries >> seg, inner.segments, inner.live_entries, l.k, t1.elapsed().as_secs_f64()));
        (sc2, beta, c_k, t_beta, u_z)
    };
    tm.push("sum-check 2", t);

    // Final claims (docs/PROTOCOL.md §4.4): the six u_i, u_z, y_θ and y_w, one message.
    let t = Instant::now();
    let mut u = if super::fast::reference() { eval_matrices(&m, inst, &alpha, &beta) } else { super::fast::eval_matrices(&m, inst, &alpha, &beta) };
    // The margin block's closed form (docs/PROTOCOL.md §4.7.4) joins Ã^ex, B̃^ex, C̃^ex.
    if let (Some(mb), Some(y)) = (&inst.margin, &margin_y) {
        let r = mb.eval(&m, inst, y, &alpha, &beta);
        for i in 0..3 {
            u[3 + i] = m.add(u[3 + i], r[i]);
        }
    }
    let comb = gamma_comb(&m, gamma, &u);
    if t_beta != comb {
        return Err("prover self-check: Σ γ^i·M̃_i(α, β) from the sum-check ≠ Σ γ^i·u_i".into());
    }
    if honest && c_k != m.mul(comb, u_z) {
        return Err("prover self-check: c′_k ≠ (Σ γ^i·u_i)·u_z".into());
    }
    let beta_c: Vec<u128> = beta.iter().map(|x| canon(&m, *x)).collect();
    let y_theta = m.to_mont(theta.claim(q, &beta_c[..l.theta.k]));
    let y_w = m.to_mont(wo.claim(q, &beta_c[..l.w.k], f));
    let c0 = claims::c0(&m, inst, st, &beta, u_z, y_theta, y_w);
    let mut fin = [0u128; 9];
    for (x, y) in fin.iter_mut().zip(u.iter().chain([&u_z, &y_theta, &y_w])) {
        *x = canon(&m, *y);
    }
    tr.absorb("ior/final", &msg_fes(&fin));
    tm.push("final claims", t);

    // After ior/final: Π_prod (the product sum-check from c_0, prod/factors), φ, and the two claim
    // reductions.
    let stage_cheat = match knobs.cheat {
        Cheat::PhiTheta => StageCheat::PhiTheta,
        Cheat::PhiW => StageCheat::PhiW,
        _ => StageCheat::None,
    };
    let claim_theta = |rho: &[u128]| theta.claim(q, rho);
    let claim_w = |rho: &[u128]| wo.claim(q, rho, f);
    let wit = StageWitness { z_theta, z_w, claim_theta: &claim_theta, claim_w: &claim_w };
    let (stage, rt, rw) = claims::stage_prove(&m, q, &mut tr, inst, view_prod, st, &beta, c0, y_theta, y_w, wit, stage_cheat, honest, tm)?;

    // The two openings, weights first (docs/PROTOCOL.md §5.3, §5.10, §5.11).
    let cv = |x: &[Fe]| -> Vec<u128> { x.iter().map(|e| canon(&m, *e)).collect() };
    let t = Instant::now();
    let open_theta = theta.open(q, &cv(&rt.rho), &mut tr);
    tm.push("open θ", t);
    let t = Instant::now();
    let open_w = wo.open(q, &cv(&rw.rho), &mut tr);
    tm.push("open w", t);

    Ok(CoreOutput {
        proof: Proof { cm: inst.theta.cm.to_vec(), root_w: wo.root.to_vec(), s, sc1, v: v_c, sc2, fin, stage, open_theta, open_w },
        true_s,
        max_e,
        q,
        exact_nonzero,
        zero_bitmap: bitmap,
        product_digest,
        notes,
        matrix_report: None,
    })
}

/// What [`prove_export`] is asked to do.
pub struct Config {
    pub par: RunParams,
    pub class_file: PathBuf,
    pub knobs: Knobs,
}

pub struct Output {
    pub instance: Instance,
    pub statement: Statement,
    pub core: CoreOutput,
    pub timings: Timings,
    /// The range of the committed integers on `D_x`.
    pub witness_range: WitnessRange,
}

/// Prove a v1 export under v2, with the dummy weight oracle.
pub fn prove_export(model: &str, data_dir: &Path, cfg: &Config) -> Result<Output, String> {
    let mut tm = Timings::default();
    let g = cfg.par.grids;
    let f_g = g.f_g();
    if g.f_x > g.f_c || f_g > g.f_c {
        return Err(format!("this loader computes the witness at 2^-{} and re-rounds it: it needs F_x, F_g ≤ F_c", g.f_c));
    }
    refuse_v1_blocks(data_dir, model)?;

    // The instance, as the verifier builds it.
    let t = Instant::now();
    let (wit_exec, metadata) = build_spain_executor::<F128>(model.to_string(), data_dir.to_path_buf(), true);
    let scale: F128 = scale_factor::<F128>(g.f_c as usize);
    let mut ps: ProverState<i128, F128, SpainExecutor<F128, i128>> = ProverState::new(wit_exec, scale, metadata.clone(), 1, false);
    let mats = ps.r1cs_matrices_int.take().ok_or("no matrices")?;
    let public = load_public_layout(data_dir, model, metadata.num_public_values, &[])?;
    let class = read_class_file(&cfg.class_file, mats.a.height())?;
    let theta_pin = ThetaPin::dummy(g.f_x, cfg.par.split)?;
    let inst = Instance::from_v1_export(&mats, &metadata, public.clone(), &class, cfg.par.clone(), theta_pin)?;
    drop(mats);
    tm.push("load instance", t);

    // The witness, as v1 computes it: trunc(w·2^{F_c}) of the binary128 values.
    let t = Instant::now();
    ps.compute_commit_witness();
    ps.set_randomness(vec![]);
    ps.compute_full_witness();
    let mut z = ps.witness.take().ok_or("no witness")?;
    drop(ps);
    tm.push("witness", t);
    let pub_len = metadata.num_public_values;
    let zs = match z.mut_data() {
        parse::mat::MatrixData::Dense(v) => v.as_mut_slice(),
        parse::mat::MatrixData::COO(_) => return Err("expected a dense witness".into()),
    };
    if zs.len() != pub_len + metadata.num_witness_values {
        return Err("the witness has the wrong length".into());
    }
    // On D_x: the re-rounding (round half to even on the integers), then the exact division.
    let witness_range = regrid_witness(zs, pub_len, g.f_c, Some(g.f_x))?;
    let sh = g.f_c - g.f_x;
    let f: Vec<i128> = zs[pub_len..].par_iter().map(|x| *x >> sh).collect();
    // The public values on D_g: `in` as the verifier derives it from the export's prompt, `out`
    // from the executor's value, rounded half to even.
    let prompt = load_prompt(&data_dir.join(model).join("prompt.json"))?;
    let derived = public.derive_in(&[], &prompt, f_g)?;
    let shp = g.f_c - f_g;
    let public_vals: Vec<i128> = derived.iter().enumerate().map(|(j, d)| d.unwrap_or_else(|| round_to_grid(zs[j], shp) >> shp)).collect();
    let st = Statement { public: public_vals, prompt_ids: vec![], reply_ids: vec![] };

    // The dummy weight oracle is committed here, per run (4096 zeros). A model's weight oracle is
    // committed once and mapped; nothing of it is computed per run before the transcript.
    let t = Instant::now();
    let theta = ThetaOracle::dummy(g.f_x, cfg.par.split)?;
    tm.push("commit θ (dummy)", t);
    let core = prove_core(&inst, &st, &f, &theta, &cfg.knobs, &mut tm)?;
    Ok(Output { instance: inst, statement: st, core, timings: tm, witness_range })
}
