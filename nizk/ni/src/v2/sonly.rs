//! The S-only mode of the v2 prover: `ni-prove --protocol v2 --s-only` on an instance
//! directory (docs/FORMAT.md). It does what the prover does before the transcript and stops there:
//!
//! 1. loads and checks the instance (`format::load`: the parse, the matrix files, the weight pin,
//!    `assert_parameters()`, the `param` names, the budget) and the statement (`check_statement`);
//! 2. maps the weight oracle (the store) and checks it is the pinned one;
//! 3. checks the witness's width (`|f| < 2^{b_w−1}`, the honest prover's first abort);
//! 4. computes the products `Y = X·W` over the integers, every row sum of both structures, and
//!    `S = G²·‖E‖₂²` exactly over the approximate rows (the explicit rows and the rounding rows);
//! 5. decides every exact row on the integers (`e_r = 0`), and every approximate row too;
//! 6. writes the zero-row bitmaps (`--zero-rows PREFIX`: `PREFIX.exact.bits` and
//!    `PREFIX.approx.bits`, bit `r % 8` of byte `r / 8` set when row `r` of that structure has
//!    integer residual 0) and optionally every approximate row's `E_r` as an `f64`
//!    (`--s-only-residuals FILE`, from the same exact integers, never from a float64 witness);
//! 7. prints one JSON line with `true_S`, `‖E‖₂`, `true_S_within_eps` (the honest side, docs/PROTOCOL.md §1.1),
//!    `norm_E_within_eps_over_16`, the number of exact rows with a
//!    nonzero residual and the first of them.
//!
//! It never commits the witness, never starts the transcript and never aborts on a nonzero exact
//! row (it reports it). The prover's code is called as it is (`exact`, `prod`), so the numbers are
//! the prover's.

use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;
use rug::Integer;
use serde_json::{Value, json};

use super::exact::{Assignment, Rows};
use super::format;
use super::instance::Instance;
use super::prod::{Products, exact_products, token_list};
use crate::exact::i256_to_integer;

/// Each rounding row's residual `e = G·E` (an integer; `prod::rounding_residuals`'s terms), by
/// its row in the approximate structure.
fn rounding_rows<T: Fn(u64) -> i128 + Sync>(inst: &Instance, prods: &Products, f: &[i128], t: &T) -> Vec<(u64, Integer)> {
    let g = &inst.par.grids;
    let (fc, fg) = (g.f_c, g.f_g());
    inst.round
        .par_iter()
        .flat_map_iter(|rb| -> Box<dyn Iterator<Item = (u64, Integer)> + '_> {
            let b = &inst.prod[rb.p];
            let (sh_y, sh_t, sh_f) = (fc + 2 * fg - prods.shift[rb.p], 2 * fc + 2 * fg - g.f_theta, 2 * fc + 2 * fg - g.f_x);
            let y = &prods.y[rb.p];
            let entry = move |i: u64, j: u64, row: u64, opos: u64| {
                let mut e = Integer::from(rb.g) * i256_to_integer(y[(i * b.n + j) as usize]) << sh_y;
                if let Some(bp) = &rb.bias {
                    e += Integer::from(t(bp.piece_of(0, j).unwrap().pos(0, j))) << sh_t;
                }
                e -= Integer::from(f[opos as usize]) << sh_f;
                (row, e)
            };
            if rb.support.is_some() {
                // A supported rounding block (docs/PROTOCOL.md §3.6.2) has rows on its support only.
                return Box::new(rb.supported_entries(b).map(move |(i, j, row, opos)| entry(i, j, row, opos)));
            }
            let rp = rb.rows.pieces[0];
            Box::new((0..b.m).flat_map(move |i| (0..b.n).map(move |j| entry(i, j, rp.pos(i, j), rb.out.piece_of(i, j).unwrap().pos(i, j)))))
        })
        .collect()
}

/// The explicit rows' integers, as the row sums of both structures (reference) or as the
/// lean integer passes' results (`BITZ_LEAN=1`: per row only whether it holds and, if asked, the
/// approximate row's residual). Each accessor gives the same value either way.
enum RowsOf {
    Today(Rows, Rows),
    Lean(super::lean::IntOut, super::lean::IntOut),
}

impl RowsOf {
    fn exact_nonzero(&self, row_bits: u32) -> (u64, Vec<usize>) {
        match self {
            RowsOf::Today(_, re) => re.nonzero_rows(row_bits, 16),
            RowsOf::Lean(_, le) => (le.nonzero, le.first.clone()),
        }
    }
    fn s_and_max(&self, row_bits: u32) -> (Integer, Integer) {
        match self {
            RowsOf::Today(ra, _) => ra.s_and_max(row_bits),
            RowsOf::Lean(la, _) => (la.s.clone(), la.max.clone()),
        }
    }
    fn bit(b: &Option<Vec<u8>>, r: usize) -> bool {
        b.as_ref().is_some_and(|b| b[r / 8] >> (r % 8) & 1 == 1)
    }
    fn exact_zero(&self, r: usize, row_bits: u32) -> bool {
        match self {
            RowsOf::Today(_, re) => re.is_zero(r, row_bits),
            RowsOf::Lean(_, le) => Self::bit(&le.zero_bits, r),
        }
    }
    fn approx_zero(&self, r: usize, row_bits: u32) -> bool {
        match self {
            RowsOf::Today(ra, _) => ra.is_zero(r, row_bits),
            RowsOf::Lean(la, _) => Self::bit(&la.zero_bits, r),
        }
    }
    fn approx_res(&self, r: usize, row_bits: u32) -> f64 {
        match self {
            RowsOf::Today(ra, _) => e_f64(&ra.residual(r, row_bits), row_bits),
            RowsOf::Lean(la, _) => la.residuals.as_ref().expect("residuals were asked for")[r],
        }
    }
}

/// The integer passes over both structures of a matrix source; the approximate rows' residuals if asked.
fn both<S: super::matsrc::MatSource>(src: &S, ints: &super::lean::IntCols, row_bits: u32, want: Option<u32>) -> (Result<super::lean::IntOut, String>, Result<super::lean::IntOut, String>) {
    rayon::join(|| super::lean::int_pass_src(src, false, ints, row_bits, true, want), || super::lean::int_pass_src(src, true, ints, row_bits, true, None))
}

fn set_bit(bits: &mut [u8], r: usize) {
    bits[r / 8] |= 1 << (r % 8);
}

/// `e / 2^{2·row_bits}` as an `f64`.
pub(super) fn e_f64(e: &Integer, row_bits: u32) -> f64 {
    let (m, x) = e.to_f64_exp();
    m * 2f64.powi(x as i32 - 2 * row_bits as i32)
}

/// `expand`: for an instance with templates, expand them into the six matrices first (`--matrices
/// memory`), instead of making the rows from them.
pub fn run(dir: &Path, witness: Option<&Path>, statement: Option<&Path>, zero_prefix: Option<&Path>, residuals: Option<&Path>, expand: bool) -> Result<Value, String> {
    let t_all = Instant::now();
    let mut secs = serde_json::Map::new();
    let mut tick = |name: &str, t: Instant| {
        secs.insert(name.to_string(), json!(t.elapsed().as_secs_f64()));
    };
    let t = Instant::now();
    let l = format::load(dir)?;
    if !l.instance.templates.is_empty() && super::lean::config()?.is_none() {
        return Err("--s-only reads templates with the lean prover only (the default, --prover lean or BITZ_LEAN=1)".into());
    }
    tick("load and check the instance", t);
    let t = Instant::now();
    let (st, f) = format::prover_inputs(dir, &l, witness, statement)?;
    let inst = &l.instance;
    inst.check_statement(&st)?;
    tick("read the witness and the statement", t);
    let t = Instant::now();
    let theta = format::theta_oracle(dir, &l)?;
    if *theta.params() != inst.theta.params || theta.cm() != inst.theta.cm {
        return Err("the weight oracle is not the one the instance pins (parameters or cm differ)".into());
    }
    tick("weight oracle (map the store or commit in memory)", t);
    // The honest prover's width abort (docs/PROTOCOL.md §6.9 item 11): every value inside its width.
    let lim = 1i128 << (inst.par.b_w - 1);
    if let Some(x) = f.iter().position(|v| *v >= lim || *v < -lim) {
        return Err(format!("witness: position {x} holds a value outside [−2^(b_w−1), 2^(b_w−1)): the honest prover's width abort"));
    }
    if f.len() as u64 != inst.layout.w.n_used {
        return Err(format!("witness: {} values, n_w^used = {}", f.len(), inst.layout.w.n_used));
    }
    let tfun = |x: u64| theta.t(x as usize);
    let t = Instant::now();
    let ids = token_list(&st.prompt_ids, &st.reply_ids);
    let prods = exact_products(inst, &ids, &f, &tfun)?;
    tick("products Y = X·W", t);
    let t = Instant::now();
    let row_bits = inst.par.grids.row_bits();
    // With BITZ_LEAN=1 one integer pass per structure (`lean::int_pass`: the row sums
    // folded into S, the exactness and the residual of each row, none held); the same integers.
    let rows = if super::lean::config()?.is_some() {
        let ints = super::lean::IntCols::new(inst, &st, &f, &theta)?;
        let want = residuals.is_some().then_some(row_bits);
        let (la, le) = if inst.templates.is_empty() {
            rayon::join(|| super::lean::int_pass_with(&inst.approx, &ints, row_bits, true, want), || super::lean::int_pass(&inst.exact, &ints, row_bits, true))
        } else if expand {
            let mats = super::tmpl::expand(inst)?;
            both(&super::matsrc::CsrMats::from_matrices(mats.each_ref()), &ints, row_bits, want)
        } else {
            both(&super::matgen::TmplMats::new(inst)?, &ints, row_bits, want)
        };
        RowsOf::Lean(la?, le?)
    } else {
        let asg = Assignment::build(inst, &st, &f, |x| theta.t(x))?;
        let (ra, re) = rayon::join(|| Rows::of(&inst.approx, &asg), || Rows::of(&inst.exact, &asg));
        let (ra, re) = (ra?, re?);
        drop(asg);
        RowsOf::Today(ra, re)
    };
    tick("row sums of both structures", t);
    let t = Instant::now();
    let mut exact_nonzero = rows.exact_nonzero(row_bits);
    // The margin rows (exact rows held as a descriptor), decided on the integers.
    let margin_y = match &inst.margin {
        Some(mb) => Some(mb.reply(inst, &ids)?),
        None => None,
    };
    let margin_flags = match (&inst.margin, &margin_y) {
        (Some(mb), Some(y)) => {
            let (n, first) = mb.nonzero_rows(inst, y, &f, 16);
            exact_nonzero.0 += n;
            exact_nonzero.1.extend(first);
            exact_nonzero.1.sort_unstable();
            exact_nonzero.1.truncate(16);
            mb.zero_flags(inst, y, &f)
        }
        _ => vec![],
    };
    let (s_explicit, max_explicit) = rows.s_and_max(row_bits);
    let rr = rounding_rows(inst, &prods, &f, &tfun);
    let mut s_round = Integer::new();
    let mut max_round = Integer::new();
    for (_, e) in &rr {
        if *e != 0 {
            s_round += Integer::from(e.square_ref());
            let a = Integer::from(e.abs_ref());
            if a > max_round {
                max_round = a;
            }
        }
    }
    let true_s = Integer::from(&s_explicit + &s_round);
    tick("S, the exact rows' residuals", t);
    // Bitmaps and residuals.
    let t = Instant::now();
    let (m, m_ex) = (inst.m(), inst.m_ex());
    let mut zero_approx_count = 0u64;
    let mut ebits = vec![0u8; m_ex.div_ceil(8)];
    let mut zex: Vec<bool> = (0..m_ex).into_par_iter().with_min_len(1 << 12).map(|r| rows.exact_zero(r, row_bits)).collect();
    // A margin row is a zero row of the explicit lists; its own residual decides it.
    for (r, z) in &margin_flags {
        zex[*r as usize] = *z;
    }
    for (r, z) in zex.iter().enumerate() {
        if *z {
            set_bit(&mut ebits, r);
        }
    }
    let mut abits = vec![0u8; m.div_ceil(8)];
    let mut is_round = vec![false; m];
    for (r, e) in &rr {
        is_round[*r as usize] = true;
        if *e == 0 {
            set_bit(&mut abits, *r as usize);
            zero_approx_count += 1;
        }
    }
    let za: Vec<bool> = (0..m).into_par_iter().with_min_len(1 << 12).map(|r| !is_round[r] && rows.approx_zero(r, row_bits)).collect();
    for (r, z) in za.iter().enumerate() {
        if *z {
            set_bit(&mut abits, r);
            zero_approx_count += 1;
        }
    }
    if let Some(p) = zero_prefix {
        std::fs::write(format!("{}.exact.bits", p.display()), &ebits).map_err(|e| e.to_string())?;
        std::fs::write(format!("{}.approx.bits", p.display()), &abits).map_err(|e| e.to_string())?;
    }
    if let Some(p) = residuals {
        let mut res: Vec<f64> = (0..m).into_par_iter().with_min_len(1 << 12).map(|r| if is_round[r] { 0.0 } else { rows.approx_res(r, row_bits) }).collect();
        for (r, e) in &rr {
            res[*r as usize] = e_f64(e, row_bits);
        }
        let bytes: Vec<u8> = res.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(p, bytes).map_err(|e| e.to_string())?;
    }
    tick("bitmaps and residuals", t);
    let norm = |s: &Integer| -> f64 {
        let (mn, ex) = s.to_f64_exp();
        let ex = ex as i32;
        let (mn, ex) = if ex % 2 != 0 { (mn * 2.0, ex - 1) } else { (mn, ex) };
        mn.sqrt() * 2f64.powi(ex / 2 - 2 * row_bits as i32)
    };
    let max_e = if max_round > max_explicit { max_round.clone() } else { max_explicit.clone() };
    // The largest |committed value| against the width abort 2^24. The margin values
    // are left out: v_{p,y_p} = −R_w by design (f⁺ = 0), and every other v is within a logit
    // difference of it.
    let skip: Option<(u64, u64)> = inst.margin.as_ref().and_then(|mb| mb.vals.end_u128().map(|e| (mb.vals.pos(0, 0), e as u64)));
    let largest: Option<f64> = f
        .iter()
        .enumerate()
        .filter(|(x, _)| skip.is_none_or(|(a, b)| (*x as u64) < a || (*x as u64) >= b))
        .map(|(_, v)| v.unsigned_abs())
        .max()
        .filter(|x| *x > 0)
        .map(|x| (x as f64).log2() - inst.par.grids.f_x as f64);
    secs.insert("total".into(), json!(t_all.elapsed().as_secs_f64()));
    Ok(json!({
        "mode": "s-only: checks, S and the exact rows' residuals; no commitment, no transcript",
        "largest_abs_value_log2": largest,
        "dir": dir.display().to_string(),
        "instance": {"m": m, "m_ex": m_ex, "s": inst.s, "k": inst.layout.k, "n_w_used": inst.layout.w.n_used, "P": inst.prod.len(), "kappa": inst.kappa(),
                     "F_x": inst.par.grids.f_x, "b_w": inst.par.b_w, "eps": inst.par.eps.to_f64(), "eps_log2": inst.par.eps.to_f64().log2()},
        "instance_digest": inst.digest(&st).iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "params_frame_sha256": transcript::hash_frames(&[&inst.params_bytes()]).iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "product_values_sha256": prods.digest().iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "true_S": true_s.to_string(),
        "true_S_explicit_rows": s_explicit.to_string(),
        "true_S_rounding_rows": s_round.to_string(),
        "true_norm_E": norm(&true_s),
        "true_norm_E_log2": norm(&true_s).log2(),
        "norm_E_explicit_rows": norm(&s_explicit),
        "norm_E_rounding_rows": norm(&s_round),
        "max_abs_E": norm(&Integer::from(max_e.square_ref())),
        "honest_side": "‖E‖₂ ≤ ε (docs/PROTOCOL.md §1.1): true_S_within_eps",
        "true_S_within_eps": inst.eps_ok(&true_s),
        "norm_E_within_eps_over_16": inst.eps_ok(&Integer::from(&true_s * 256u32)),
        "exact_rows_nonzero": exact_nonzero.0,
        "exact_rows_nonzero_first": exact_nonzero.1,
        "exact_rows_zero": zex.iter().filter(|z| **z).count(),
        "approx_rows_zero": zero_approx_count,
        "rounding_rows": rr.len(),
        "margin": match (&inst.margin, &margin_y) {
            (Some(mb), Some(y)) => {
                let cm = mb.committed_margins(y, &f);
                let dx = 2f64.powi(inst.par.grids.f_x as i32);
                let t_x = mb.t_units(inst);
                json!({
                    "statement": "z_{p,y_p} − z_{p,k} ≥ T − ε for every decision p and every k ≠ y_p (docs/PROTOCOL.md §1.2)",
                    "n_dec": mb.n_dec, "V": mb.v, "rows": margin_flags.len(),
                    "rows_zero": margin_flags.iter().filter(|(_, z)| *z).count(),
                    "T": t_x as f64 / dx, "T_log2": (t_x as f64 / dx).log2(), "T_units_of_1_over_D_x": t_x.to_string(),
                    "committed_margin_min_per_decision": cm.iter().map(|(d, _)| *d as f64 / dx).collect::<Vec<_>>(),
                    "committed_margin_argmin_token": cm.iter().map(|(_, k)| *k).collect::<Vec<_>>(),
                    "decisions_below_T": cm.iter().enumerate().filter(|(_, (d, _))| *d < t_x).map(|(p, _)| p).collect::<Vec<_>>(),
                })
            }
            _ => Value::Null,
        },
        "reply": st.reply_ids,
        "seconds": Value::Object(secs),
    }))
}
