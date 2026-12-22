//! The prover: Π_IOR (protocol v1; v2's is in `v2`) compiled with the transcript of docs/PROTOCOL.md §6, then the opening of
//! the commitment for the claim `(q, μ, β_w)`.
//!
//! The artifact's `ProverState` loads the matrices and generates the witness. This module then
//! builds the two sum-check inputs itself, with the artifact's matrix routines (`mont_mul`,
//! `trunc_kronecker_prod`, `to_mle`), and runs the artifact's unchanged sum-check polynomials
//! (`OuterPoly`, `InnerPoly`) with challenges from the transcript. Building the inputs here is
//! what lets the structured blocks add their part. Round polynomials are sent as
//! coefficients (docs/PROTOCOL.md §0.2), and the batching uses `(γ, γ²)`.

use std::path::Path;
use std::time::Instant;

use ff::inner2::InnerPoly;
use ff::outer::OuterPoly;
use ff::{FieldElem, FieldMont};
use iop::prover::ProverState as ScProver;
use iop::traits::SumCheckPoly;
use model::F128;
use parse::mat::Matrix;
use rug::{Integer, Rational};
use spain::executor::{SpainExecutor, build_spain_executor};
use spain::inputs::R1CSMatrices;
use spain::prover::{ProverState, scale_factor};
use spain::traits::MatrixIntOps;
use spain::verifier::smart_r1cs_eval;
use stream::bigvec::BigVec;
use transcript::Transcript;

use crate::Timings;
use model::timing::span;
use crate::blocks::{self, Block};
use crate::exact;
use crate::field::{canon, eq_table, from_int, horner, interpolate, pow2};
use crate::pcs::ClaimPcs;
use crate::proof::{Proof, msg_fes, msg_int};
use crate::statement::{InstanceDigest, Layout, Statement, params_bytes};

pub struct Config {
    pub d_bits: u32,
    pub b: u32,
    pub eps: Rational,
    /// Test knob: claim this `S` instead of the true one, i.e. act as a
    /// cheating prover. `None` for the honest prover.
    pub claim_s: Option<Integer>,
    /// Cross-check `y` against the artifact's own MLE evaluation of the witness.
    pub self_check: bool,
    /// Measurement knob: the witness grid `2^{−F}`, `F ≤ d_bits`. The committed part of
    /// `z` (indices `≥ pub_len`) is re-rounded to a multiple of `2^{d_bits−F}`, round half to even
    /// on the integers; the public block is never touched (the verifier derives it at `D`).
    /// `None` or `F = d_bits`: no change (the executor's truncation `trunc(w·D)` only).
    pub witness_grid_bits: Option<u32>,
    /// Write every row's `E_r = ((Az)_r(Bz)_r − D²(Cz)_r)/D^4` as little-endian `f64` here.
    pub row_residuals: Option<std::path::PathBuf>,
    /// Write the bitmap of rows with integer residual exactly 0 here (`exact::row_zero_bitmap`).
    pub zero_rows: Option<std::path::PathBuf>,
}

/// The committed integers `f` after the re-rounding, divided by the sub-grid unit
/// `2^{d_bits−F}` (exact: every `f` is a multiple of it).
#[derive(Clone, Debug, Default)]
pub struct WitnessRange {
    /// `d_bits − F`; 0 when no re-rounding was done.
    pub shift: u32,
    /// Entries whose value the re-rounding changed.
    pub changed: u64,
    pub min: i128,
    pub max: i128,
    pub max_abs: u128,
    /// Smallest `b` with every `f / 2^{shift}` in `[−2^{b−1}, 2^{b−1})`.
    pub b_min: u32,
    /// `hist[k]` = entries whose `|f / 2^{shift}|` has bit length `k`.
    pub hist: Vec<u64>,
    /// Committed indices (`z` index − `pub_len`) of the entries that need `b > 64`, with that `b`
    /// (at most `WIDE_CAP` of them).
    pub wide_64: Vec<(usize, u32)>,
    pub wide_64_count: u64,
}

pub const WIDE_CAP: usize = 200_000;

fn bitlen(x: u128) -> u32 {
    128 - x.leading_zeros()
}

/// `b` needed for one value: `x ∈ [−2^{b−1}, 2^{b−1})`.
fn b_of(x: i128) -> u32 {
    if x >= 0 { bitlen(x as u128) + 1 } else { bitlen(x.unsigned_abs() - 1) + 1 }
}

/// `round_half_even(x / 2^s) · 2^s`, exactly on the integers.
pub fn round_to_grid(x: i128, s: u32) -> i128 {
    if s == 0 {
        return x;
    }
    let q = x >> s; // floor
    let r = x - (q << s); // in [0, 2^s)
    let half = 1i128 << (s - 1);
    let q = if r > half || (r == half && (q & 1) == 1) { q + 1 } else { q };
    q.checked_shl(s).filter(|v| (v >> s) == q).expect("re-rounded witness overflows i128")
}

/// Re-round `z[pub_len..]` to the grid `2^{−f_bits}` of `D = 2^{d_bits}` in place, and measure
/// the committed range on the sub-grid.
pub fn regrid_witness(z: &mut [i128], pub_len: usize, d_bits: u32, f_bits: Option<u32>) -> Result<WitnessRange, String> {
    use rayon::prelude::*;
    let shift = match f_bits {
        None => 0,
        Some(f) if f <= d_bits => d_bits - f,
        Some(f) => return Err(format!("--witness-grid-bits {f} > d_bits {d_bits}")),
    };
    let w = &mut z[pub_len..];
    let changed: u64 = if shift == 0 {
        0
    } else {
        w.par_iter_mut()
            .with_min_len(1 << 14)
            .map(|x| {
                let y = round_to_grid(*x, shift);
                let c = (y != *x) as u64;
                *x = y;
                c
            })
            .sum()
    };
    let unit_ok = shift == 0 || w.par_iter().all(|x| x & ((1i128 << shift) - 1) == 0);
    if !unit_ok {
        return Err("regrid: an entry is not a multiple of the sub-grid unit".into());
    }
    #[derive(Clone)]
    struct Acc {
        min: i128,
        max: i128,
        hist: Vec<u64>,
        wide: Vec<(usize, u32)>,
        nwide: u64,
    }
    let new = || Acc { min: i128::MAX, max: i128::MIN, hist: vec![0; 129], wide: Vec::new(), nwide: 0 };
    let acc = w
        .par_iter()
        .enumerate()
        .with_min_len(1 << 14)
        .fold(new, |mut a, (i, x)| {
            let v = x >> shift;
            a.min = a.min.min(v);
            a.max = a.max.max(v);
            a.hist[bitlen(v.unsigned_abs()) as usize] += 1;
            let b = b_of(v);
            if b > 64 {
                a.nwide += 1;
                if a.wide.len() < WIDE_CAP {
                    a.wide.push((i, b));
                }
            }
            a
        })
        .reduce(new, |mut a, b| {
            a.min = a.min.min(b.min);
            a.max = a.max.max(b.max);
            for (x, y) in a.hist.iter_mut().zip(&b.hist) {
                *x += y;
            }
            a.wide.extend(b.wide);
            a.nwide += b.nwide;
            a
        });
    let mut wide = acc.wide;
    wide.sort_unstable();
    wide.truncate(WIDE_CAP);
    let (min, max) = if w.is_empty() { (0, 0) } else { (acc.min, acc.max) };
    Ok(WitnessRange {
        shift,
        changed,
        min,
        max,
        max_abs: min.unsigned_abs().max(max.unsigned_abs()),
        b_min: b_of(min).max(b_of(max)),
        hist: acc.hist,
        wide_64: wide,
        wide_64_count: acc.nwide,
    })
}

pub struct ProverOutput {
    pub statement: Statement,
    /// Whether the prover's `in` equals the one a verifier derives from the export's prompt and
    /// tables (an honest prover's always does; the verifier rejects otherwise).
    pub public_in_ok: Result<(), String>,
    pub proof: Proof,
    /// The true `S` of the witness (differs from `proof.s` only under `claim_s`).
    pub true_s: Integer,
    pub q: u128,
    pub timings: Timings,
    /// The committed range on the witness grid.
    pub witness_range: WitnessRange,
    /// Public `in` entries changed from the executor's `trunc(D·x)` to the protocol's
    /// `round(D·x)` (0 at `D = 2^75`), or why that step could not run.
    pub public_realigned: Result<u64, String>,
    /// The number of rows with integer residual exactly 0 (only with `zero_rows`).
    pub zero_rows: Option<u64>,
}

/// A round polynomial from the artifact's evaluations at `1..=d` and the running claim:
/// `h(0) = claim − h(1)`, then interpolation to `d+1` coefficients, constant first.
fn round_poly(m: &FieldMont, claim: FieldElem, evals: &[FieldElem]) -> (Vec<FieldElem>, Vec<u128>) {
    let mut all = Vec::with_capacity(evals.len() + 1);
    all.push(m.sub(claim, evals[0]));
    all.extend_from_slice(evals);
    let coeffs = interpolate(m, &all);
    let c = coeffs.iter().map(|x| canon(m, *x)).collect();
    (coeffs, c)
}

/// Run one sum-check against the transcript. Returns the round polynomials (canonical), the
/// challenges, the final evaluations and the reduced claim.
fn run_sumcheck<P: SumCheckPoly>(
    sc: &mut ScProver<P>,
    m: &FieldMont,
    q: u128,
    tr: &mut Transcript,
    tag: &str,
    mut claim: FieldElem,
) -> (Vec<Vec<u128>>, Vec<FieldElem>, Vec<FieldElem>, FieldElem) {
    let (mut polys, mut rs) = (Vec::new(), Vec::new());
    let mut r_prev = None;
    loop {
        let j = polys.len();
        let evals = sc.prove_round(r_prev);
        let (coeffs, c) = round_poly(m, claim, &evals);
        let label = format!("{tag}/{j}");
        tr.absorb(&label, &msg_fes(&c));
        let r = m.to_mont(tr.challenge_fq(&format!("{label}/r"), q));
        claim = horner(m, &coeffs, r);
        polys.push(c);
        rs.push(r);
        if sc.last_round() {
            let fe = sc.final_evals(r);
            return (polys, rs, fe, claim);
        }
        r_prev = Some(r);
    }
}

fn dense_mut(m: &mut Matrix<FieldElem>) -> &mut BigVec<FieldElem> {
    match m.mut_data() {
        parse::mat::MatrixData::Dense(v) => v,
        parse::mat::MatrixData::COO(_) => panic!("expected a dense vector"),
    }
}

/// Diagnostic only: would a verifier with the export's prompt (`prompt.json`) and tables derive the
/// prover's own `in`? It exercises the verifier's derivation, rounding included, on honest data.
fn public_in_check(data_dir: &Path, model: &str, stmt: &Statement) -> Result<(), String> {
    use crate::public::{load_lookups, load_prompt, load_public_layout};
    let lookups = load_lookups(data_dir, model, stmt.d_bits)?;
    let pl = load_public_layout(data_dir, model, stmt.layout.pub_len, &lookups)?;
    let prompt = load_prompt(&data_dir.join(model).join("prompt.json"))?;
    pl.statement_public(&lookups, &prompt, &stmt.public, stmt.d_bits).map(|_| ())
}

/// Put the protocol's `in` into `z`'s public block. `in` is `round(D·x)`, half to even, of the
/// user-level input and of the looked-up table rows (`public.rs`), while the executor casts
/// `trunc(D·x)`. At `D = 2^75` every such input is exact on the grid and the two agree (a no-op:
/// the recorded proofs reproduce); at a coarser `D` they differ and the verifier would reject an honest
/// proof. The committed witness is left as the executor computed it, so the rows that read `in`
/// carry the difference (at most one unit of `D^{−1}` per entry) as honest error.
/// Returns the number of entries changed, or the reason it could not run (an export without a
/// public layout: nothing is changed then).
fn align_public_in(data_dir: &Path, model: &str, pub_len: usize, d_bits: u32, z: &mut [i128]) -> Result<u64, String> {
    use crate::public::{load_lookups, load_prompt, load_public_layout};
    let lookups = load_lookups(data_dir, model, d_bits)?;
    let pl = load_public_layout(data_dir, model, pub_len, &lookups)?;
    let prompt = load_prompt(&data_dir.join(model).join("prompt.json"))?;
    let derived = pl.derive_in(&lookups, &prompt, d_bits)?;
    let mut n = 0;
    for (j, d) in derived.iter().enumerate() {
        if let Some(x) = d {
            if z[j] != *x {
                z[j] = *x;
                n += 1;
            }
        }
    }
    Ok(n)
}

pub fn prove<P: ClaimPcs>(
    model_name: &str,
    data_dir: &Path,
    cfg: &Config,
    pcs: &P,
) -> Result<ProverOutput, String> {
    let honest = cfg.claim_s.is_none();
    let mut tm = Timings::default();

    // Instance and witness, exactly as the DARK prover builds them.
    let t = Instant::now();
    let sp = span("load/1 matrices");
    let (wit_exec, metadata) =
        build_spain_executor::<F128>(model_name.to_string(), data_dir.to_path_buf(), true);
    let scale: F128 = scale_factor::<F128>(cfg.d_bits as usize);
    let mut ps: ProverState<i128, F128, SpainExecutor<F128, i128>> =
        ProverState::new(wit_exec, scale, metadata.clone(), 1, false);
    let mats: R1CSMatrices<i128> = ps.r1cs_matrices_int.take().ok_or("no matrices")?;
    let layout = Layout::new(&metadata, mats.a.height(), mats.a.width())?;
    drop(sp);
    let sp = span("load/2 blocks");
    let blks: Vec<Block> = blocks::load_blocks(data_dir, model_name, &layout, cfg.d_bits)?;
    drop(sp);
    let sp = span("load/3 exclusivity");
    blocks::check_exclusivity(&blks, &mats)?;
    drop(sp);
    let sp = span("load/4 digest");
    let idg = InstanceDigest::of(&mats, &blks);
    drop(sp);
    tm.push("load instance", t);

    let t = Instant::now();
    let sp = span("wit/1 commit witness");
    ps.compute_commit_witness(); // witness generation does not read the matrices
    drop(sp);
    let sp = span("wit/2 full witness");
    ps.set_randomness(vec![]);
    ps.compute_full_witness();
    drop(sp);
    let mut z: Matrix<i128> = ps.witness.take().ok_or("no witness")?;
    drop(ps);
    tm.push("witness", t);

    if z.width() != 1 || z.height() != layout.n {
        return Err(format!("witness is {}×{}, expected {}×1", z.height(), z.width(), layout.n));
    }
    // The witness grid 2^{−F} (a no-op when F is not given or F = d_bits). Not timed: it is
    // a measurement knob, not part of the protocol, and takes well under a second.
    let (witness_range, public_realigned) = match z.mut_data() {
        parse::mat::MatrixData::Dense(v) => {
            let zs = v.as_mut_slice();
            let n = align_public_in(data_dir, model_name, layout.pub_len, cfg.d_bits, zs);
            (regrid_witness(zs, layout.pub_len, cfg.d_bits, cfg.witness_grid_bits)?, n)
        }
        parse::mat::MatrixData::COO(_) => return Err("expected a dense witness".into()),
    };
    let zv: Vec<i128> = z.as_dense_vector().iter().copied().collect();
    let public: Vec<i128> = zv[..layout.pub_len].to_vec();
    let f: &[i128] = &zv[layout.pub_len..];
    let stmt = Statement { d_bits: cfg.d_bits, b: cfg.b, eps: cfg.eps.clone(), layout: layout.clone(), public };
    stmt.check_hypotheses(&idg)?;
    // The commitment's parameters (its hypotheses checked) and the error budget, before anything
    // is committed (docs/PROTOCOL.md §6).
    let pcs_fields = pcs.params_fields(cfg.b, layout.k_w)?;
    crate::budget::check(&stmt, pcs)?;
    let public_in_ok = public_in_check(data_dir, model_name, &stmt);

    // Witness encoding: f ∈ [−2^{b−1}, 2^{b−1}) or abort; f⁺ = f + 2^{b−1},
    // padded to n_w with f = 0.
    let b = cfg.b;
    if b < 128 {
        let lim = 1i128 << (b - 1);
        if let Some(x) = f.iter().find(|x| **x < -lim || **x >= lim) {
            return Err(format!("precision error: committed integer {x} needs more than b = {b} bits"));
        }
    }
    let half = 1u128 << (b - 1);
    let mut f_plus: Vec<u128> = f.iter().map(|x| (*x as u128).wrapping_add(half)).collect();
    f_plus.resize(layout.n_w(), half);

    // Round 1: commitment and S.
    let t = Instant::now();
    let (commitment, pcs_state) = pcs.commit(f_plus, b, layout.k_w);
    tm.push("commit", t);

    let t = Instant::now();
    let mut zero_rows = None;
    let (true_s, products) = if cfg.row_residuals.is_none() && cfg.zero_rows.is_none() {
        exact::exact_s_with_blocks(&mats, &blks, &zv, cfg.d_bits)?
    } else {
        let (az, bz, cz, products) = exact::exact_rows_with_blocks(&mats, &blks, &zv, cfg.d_bits)?;
        if let Some(path) = &cfg.row_residuals {
            let e = exact::row_errors(&az, &bz, &cz, cfg.d_bits);
            let bytes: Vec<u8> = e.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(path, bytes).map_err(|err| format!("row residuals: {err}"))?;
        }
        if let Some(path) = &cfg.zero_rows {
            let (bits, count) = exact::row_zero_bitmap(&az, &bz, &cz, cfg.d_bits);
            std::fs::write(path, bits).map_err(|err| format!("zero rows: {err}"))?;
            zero_rows = Some(count);
        }
        (exact::s_from_rows(&az, &bz, &cz, cfg.d_bits), products)
    };
    let s = cfg.claim_s.clone().unwrap_or_else(|| true_s.clone());
    tm.push("compute S", t);

    let mut tr = Transcript::new(&params_bytes(&pcs_fields), &stmt.digest(&idg));
    tr.absorb("ior/commitment", &commitment);
    tr.absorb("ior/S", &msg_int(&s));
    let q = tr.challenge_prime_p("ior/q");
    let mont = FieldMont::new(q);
    let d_inv = mont.inv(pow2(&mont, cfg.d_bits));

    // The instance over F_q.
    let t = Instant::now();
    let mats_mont = R1CSMatrices {
        a: mats.a.rat_to_mont(d_inv, &mont),
        b: mats.b.rat_to_mont(d_inv, &mont),
        c: mats.c.rat_to_mont(d_inv, &mont),
    };
    let z_mont = z.rat_to_mont(d_inv, &mont);
    tm.push("instance over F_q", t);

    // Rounds 2 … s+1: first sum-check on (Az, Bz, Cz), claim J mod q = S·D^{−8}.
    let t = Instant::now();
    let sp = span("sc1/1 Mz");
    let mut rows = [
        mats_mont.a.mont_mul(&z_mont, &mont),
        mats_mont.b.mont_mul(&z_mont, &mont),
        mats_mont.c.mont_mul(&z_mont, &mont),
    ];
    drop(sp);
    let sp = span("sc1/2 block rows");
    if !blks.is_empty() {
        let zm: Vec<FieldElem> = z_mont.as_dense_vector().iter().copied().collect();
        let [ra, rb, rc] = &mut rows;
        blocks::add_outer_rows(&mont, &blks, &products, &zm, d_inv, [ra, rb, rc].map(dense_mut));
    }
    drop(products);
    drop(sp);
    let sp = span("sc1/3 to_mle");
    let [ra, rb, rc] = rows;
    let outer = OuterPoly::from_buffers(ra.to_mle(&mont), rb.to_mle(&mont), rc.to_mle(&mont));
    let mut sc1 = ScProver::new(outer, mont);
    drop(sp);
    let sp = span("sc1/4 rounds");
    let mut d_inv8 = d_inv;
    for _ in 0..3 {
        d_inv8 = mont.sqr(d_inv8);
    }
    let claim1 = mont.mul(from_int(&mont, &s), d_inv8);
    let (sc1_polys, alpha, v, c_s) = run_sumcheck(&mut sc1, &mont, q, &mut tr, "ior/sc1", claim1);
    drop(sc1);
    drop(sp);
    if alpha.len() != layout.s {
        return Err(format!("first sum-check ran {} rounds, layout says {}", alpha.len(), layout.s));
    }
    if honest && mont.sqr(mont.sub(mont.mul(v[0], v[1]), v[2])) != c_s {
        return Err("prover self-check: (v_a·v_b − v_c)² ≠ c_s".into());
    }

    // Round s+2: v_a, v_b, v_c, then γ.
    let v_c = [canon(&mont, v[0]), canon(&mont, v[1]), canon(&mont, v[2])];
    tr.absorb("ior/v", &msg_fes(&v_c));
    let gamma = mont.to_mont(tr.challenge_fq("ior/gamma", q));
    let gamma2 = mont.sqr(gamma);
    tm.push("sum-check 1", t);

    // Rounds s+3 … s+k+2: second sum-check on Σ_c M_γ(α, c)·z̃(c).
    let t = Instant::now();
    let sp = span("sc2/1 eq rows");
    let cx1 = Matrix::<FieldElem>::trunc_kronecker_prod(&alpha, layout.m, false, &mont);
    for (r, v) in blocks::row_eq_samples(&mont, &blks, &alpha) {
        if cx1.as_dense_vector()[r] != v {
            return Err("prover self-check: block row eq disagrees with the artifact's row table".into());
        }
    }
    let ranges = layout.ranges();
    drop(sp);
    let sp = span("sc2/2 eq·M");
    let mut cols = [cx1.mont_mul(&mats_mont.a, &mont), cx1.mont_mul(&mats_mont.b, &mont), cx1.mont_mul(&mats_mont.c, &mont)];
    drop(cx1);
    drop(sp);
    let sp = span("sc2/3 block columns");
    if !blks.is_empty() {
        let [ca, cb, cc] = &mut cols;
        blocks::add_inner_columns(&mont, &blks, &alpha, d_inv, [ca, cb, cc].map(dense_mut));
    }
    drop(sp);
    let sp = span("sc2/4 to_mle");
    let [a_mle, b_mle, c_mle] = cols.map(|mut v| {
        v.set_ranges(&ranges);
        v.to_mle(&mont)
    });
    let inner = InnerPoly::from_buffers(a_mle, &b_mle, &c_mle, z_mont.to_mle(&mont), gamma, gamma2, &mont);
    drop((b_mle, c_mle));
    let mut sc2 = ScProver::new(inner, mont);
    drop(sp);
    let sp = span("sc2/5 rounds");
    let claim2 = mont.add(mont.add(v[0], mont.mul(gamma, v[1])), mont.mul(gamma2, v[2]));
    let (sc2_polys, beta, fe, c_k) = run_sumcheck(&mut sc2, &mont, q, &mut tr, "ior/sc2", claim2);
    drop(sc2);
    drop(sp);
    if beta.len() != layout.k {
        return Err(format!("second sum-check ran {} rounds, layout says {}", beta.len(), layout.k));
    }
    tm.push("sum-check 2", t);

    // Round s+k+3: final claims u_a, u_b, u_c, u_z and y.
    let t = Instant::now();
    let sp = span("fin/1 smart_r1cs_eval");
    let (xa, xb, xc) = smart_r1cs_eval(&mont, &mats_mont, &alpha, &beta, &ranges);
    drop(sp);
    let sp = span("fin/2 eval_blocks");
    let (ba, bb, bc) = blocks::eval_blocks(&mont, &blks, &alpha, &beta, d_inv);
    drop(sp);
    let sp = span("fin/3 y");
    let (ua, ub, uc) = (mont.add(xa, ba), mont.add(xb, bb), mont.add(xc, bc));
    let uz = fe[1];
    let comb = mont.add(mont.add(ua, mont.mul(gamma, ub)), mont.mul(gamma2, uc));
    if fe[0] != comb {
        return Err("prover self-check: M_γ(α, β) from the sum-check ≠ u_a + γu_b + γ²u_c".into());
    }
    if honest && c_k != mont.mul(comb, uz) {
        return Err("prover self-check: c′_k ≠ M_γ(α, β)·u_z".into());
    }
    let (beta_w, beta_top) = (&beta[..layout.k_w], beta[layout.k_w]);
    let eq = eq_table(&mont, beta_w);
    // Parallel sums (exact and canonical in F_q, so the same values).
    let dot = |v: &[i128]| {
        use rayon::prelude::*;
        v.par_iter()
            .zip(eq.par_iter())
            .with_min_len(1 << 14)
            .fold(|| mont.zero(), |a, (x, e)| mont.add(a, mont.mul(mont.from_i128(*x), *e)))
            .reduce(|| mont.zero(), |a, b| mont.add(a, b))
    };
    let y = dot(f);
    let ez0 = dot(&stmt.public);
    let uz_check = mont.add(
        mont.mul(mont.sub(mont.one(), beta_top), mont.mul(ez0, d_inv)),
        mont.mul(beta_top, mont.mul(d_inv, y)),
    );
    drop(sp);
    if uz != uz_check {
        return Err("prover self-check: u_z ≠ ℓ_pub(β) + σ(β)·D^{−1}·y (layout convention)".into());
    }
    let sp = span("fin/4 self-check");
    if cfg.self_check {
        let mut vals: Vec<FieldElem> = f.iter().map(|x| mont.mul(mont.from_i128(*x), d_inv)).collect();
        vals.resize(layout.n_w(), mont.zero());
        let mut mle = ff::poly::mont::MLE::from_buffer(BigVec::from_vec(vals), layout.k_w);
        if mle.eval(beta_w, &mont) != mont.mul(d_inv, y) {
            return Err("prover self-check: y disagrees with the artifact's MLE evaluation".into());
        }
    }
    drop(sp);
    let fin = [ua, ub, uc, uz, y].map(|x| canon(&mont, x));
    tr.absorb("ior/final", &msg_fes(&fin));
    let mu = mont.add(y, pow2(&mont, b - 1));
    tm.push("final claims", t);

    // Nothing of Π_IOR's instance or witness is needed any more: free it before the opening, which
    // has its own large tables (GPT-2 seq-32 would not fit otherwise).
    drop((mats, mats_mont, blks, z, z_mont));
    drop(zv);

    // The commitment opening for (q, μ, β_w).
    let t = Instant::now();
    let beta_w_c: Vec<u128> = beta_w.iter().map(|x| canon(&mont, *x)).collect();
    let opening = pcs.open(pcs_state, q, &beta_w_c, canon(&mont, mu), &mut tr);
    tm.push("open", t);

    Ok(ProverOutput {
        statement: stmt,
        public_in_ok,
        proof: Proof { commitment, s, sc1: sc1_polys, v: v_c, sc2: sc2_polys, fin, opening },
        true_s,
        q,
        timings: tm,
        witness_range,
        public_realigned,
        zero_rows,
    })
}

#[cfg(test)]
mod x1a_tests {
    use super::*;

    #[test]
    fn round_to_grid_is_half_even() {
        // s = 2: unit 4, half 2.
        for (x, want) in [(0, 0), (1, 0), (2, 0), (3, 4), (5, 4), (6, 8), (10, 8), (14, 16), (-1, 0), (-2, 0), (-3, -4), (-6, -8), (-10, -8)] {
            assert_eq!(round_to_grid(x, 2), want, "{x}");
        }
        assert_eq!(round_to_grid(12345, 0), 12345);
        let big = (1i128 << 100) + (1 << 34) + 1;
        assert_eq!(round_to_grid(big, 35), (1i128 << 100) + (1 << 35));
    }

    #[test]
    fn regrid_leaves_the_public_block_and_measures_the_range() {
        let mut z = vec![3i128, -5, 7, 1 << 20, -(1 << 20) - 3, 9];
        let r = regrid_witness(&mut z, 2, 10, Some(8)).unwrap(); // shift 2
        assert_eq!(&z[..2], &[3, -5]);
        assert_eq!(&z[2..], &[8, 1 << 20, -(1 << 20) - 4, 8]);
        assert_eq!(r.changed, 3);
        assert_eq!((r.min, r.max), (-(1 << 18) - 1, 1 << 18));
        assert_eq!(r.b_min, 20);
        let mut z2 = z.clone();
        let r0 = regrid_witness(&mut z2, 2, 10, None).unwrap();
        assert_eq!((r0.shift, r0.changed), (0, 0));
        assert!(regrid_witness(&mut z2, 2, 10, Some(11)).is_err());
    }
}
