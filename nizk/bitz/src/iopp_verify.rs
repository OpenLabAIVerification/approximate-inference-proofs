//! The lean verifier ([DP24] Remark 3.4 for the ring switch's `c`):
//! the verifier of Π_iopp, the ring switch then Ligerito (docs/PROTOCOL.md §5.8, §5.9), without
//! the three vectors of `2^{n′}` elements that [`ringswitch::verify`] and [`ligerito::verify`] hold
//! (`eq(ρ_w, ·)`, `eq(r′, ·)` and `A` at once in (R5), then `w0 = eq(r′, ·)` and its copy in
//! Ligerito's level 0). The switch is the environment variable **`BITZ_VERIFY_LEAN`**, read at each
//! opening ([`Mode::current`]). The lean verifier is the default:
//! - unset, empty or `1`: [`Mode::current`] gives `Some(Mode::Lean)`: [`ringswitch::verify_lean`]
//!   (`c = Ã(r′)` by (I3) in `K ⊗ K`, `O(n′·128)`), then [`ligerito::verify_eq`] (`w′_0` as a
//!   product, a table of `2^{k_0}`);
//! - `0`: [`Mode::current`] gives `None` and the caller runs its two lines, the reference verifier
//!   ([`ringswitch::verify`], then [`ligerito::verify`] with `w0`; three vectors of `2^{n′}`);
//! - `compare`: both paths, the full one on a copy of the transcript, and every value the lean path
//!   computes differently compared with the full path's at the same challenges (the 128 entries of
//!   `e^row`, `c`, the `2^{k_0}` entries of `w′_0`, the `2^{k_r}` of `w′_r`), with the verdict, its
//!   message and the transcript at the end. One line per opening on stderr; any difference rejects,
//!   naming it. For tests only: it holds both paths' vectors, so `compare` peaks at about the
//!   memory of the reference verifier (about 3·U per opening); a deployment must never set
//!   it.
//!
//! Any other value is refused: the opening is rejected with a message naming the variable. The proof,
//! the transcript and the verdict do not depend on the mode (both compute the same values at the same challenges).

#[cfg(test)]
use std::cell::Cell;

use gf128::Gf128 as K;
use merkle::Digest;
use ntt::Twiddles;
use transcript::Transcript;

use crate::util::{dot, eq_table};
use crate::{ligerito, ringswitch};

/// How Π_iopp is verified by the lean code (`None` in [`Mode::current`] is the reference verifier).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// `BITZ_VERIFY_LEAN` unset, empty or `1` (the default).
    Lean,
    /// `BITZ_VERIFY_LEAN=compare` (tests only).
    Compare,
}

#[cfg(test)]
thread_local! {
    /// `with_mode`'s setting for this thread, ahead of the environment (test builds only).
    static OVERRIDE: Cell<Option<Option<Mode>>> = const { Cell::new(None) };
}

impl Mode {
    /// The mode of this opening: `BITZ_VERIFY_LEAN`'s (in test builds, `with_mode`'s on this
    /// thread first, if set). Unset gives `Ok(Some(Mode::Lean))`, the default; `Ok(None)` (`0`) is
    /// the reference verifier.
    pub fn current() -> Result<Option<Mode>, String> {
        #[cfg(test)]
        if let Some(m) = OVERRIDE.with(Cell::get) {
            return Ok(m);
        }
        match std::env::var("BITZ_VERIFY_LEAN") {
            Err(std::env::VarError::NotPresent) => Ok(Some(Mode::Lean)),
            Err(e) => Err(format!("BITZ_VERIFY_LEAN: {e}; expected 0, 1 or compare (unset: 1)")),
            Ok(v) => Mode::parse(&v),
        }
    }

    /// A value of `BITZ_VERIFY_LEAN`: empty or `1` the lean verifier (`Some(Mode::Lean)`, the
    /// default), `0` the reference verifier (`None`), `compare` both; anything else is refused.
    pub fn parse(v: &str) -> Result<Option<Mode>, String> {
        match v {
            "" | "1" => Ok(Some(Mode::Lean)),
            "0" => Ok(None),
            "compare" => Ok(Some(Mode::Compare)),
            other => Err(format!("BITZ_VERIFY_LEAN={other:?}: expected 0, 1 or compare (unset: 1)")),
        }
    }
}

/// Run `f` with the mode of this thread set to `mode` (`None`: the reference verifier), whatever
/// the environment says; the previous setting is restored afterwards, also if `f` panics. Test
/// builds only.
#[cfg(test)]
pub fn with_mode<R>(mode: Option<Mode>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Option<Mode>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OVERRIDE.with(|o| o.set(self.0));
        }
    }
    let _restore = Restore(OVERRIDE.with(|o| o.replace(Some(mode))));
    f()
}

/// Today's verifier of Π_iopp, as `typed::verify` and `pcs::verify` call it: the reference.
#[allow(clippy::too_many_arguments)]
pub fn verify_full(
    l: usize,
    theta: K,
    tau_at: &dyn Fn(&[K]) -> K,
    rs: &ringswitch::Proof,
    lig_p: &ligerito::Params,
    tw: &Twiddles,
    root: &Digest,
    lig: &ligerito::Proof,
    tr: &mut Transcript,
) -> Result<(), String> {
    let rso = ringswitch::verify(l, theta, tau_at, rs, tr)?;
    ligerito::verify(lig_p, tw, root, &rso.w0, rso.sigma0, lig, tr)
}

/// The lean verifier of Π_iopp: [`ringswitch::verify_lean`], then [`ligerito::verify_eq`].
#[allow(clippy::too_many_arguments)]
pub fn verify_lean(
    l: usize,
    theta: K,
    tau_at: &dyn Fn(&[K]) -> K,
    rs: &ringswitch::Proof,
    lig_p: &ligerito::Params,
    tw: &Twiddles,
    root: &Digest,
    lig: &ligerito::Proof,
    tr: &mut Transcript,
) -> Result<(), String> {
    let c = ringswitch::verify_lean(l, theta, tau_at, rs, tr)?;
    ligerito::verify_eq(lig_p, tw, root, &c.r_prime, c.sigma0, lig, tr)
}

/// Π_iopp in `mode` (`who` names the opening in `compare`'s line). The messages are those of
/// [`verify_full`].
#[allow(clippy::too_many_arguments)]
pub fn verify(
    mode: Mode,
    who: &str,
    l: usize,
    theta: K,
    tau_at: &dyn Fn(&[K]) -> K,
    rs: &ringswitch::Proof,
    lig_p: &ligerito::Params,
    tw: &Twiddles,
    root: &Digest,
    lig: &ligerito::Proof,
    tr: &mut Transcript,
) -> Result<(), String> {
    match mode {
        Mode::Lean => verify_lean(l, theta, tau_at, rs, lig_p, tw, root, lig, tr),
        Mode::Compare => {
            let (res, report) = compare(l, theta, tau_at, rs, lig_p, tw, root, lig, tr);
            eprintln!("bitz BITZ_VERIFY_LEAN=compare ({who}): {}", report.line());
            if report.differ.is_empty() {
                res
            } else {
                Err(format!("BITZ_VERIFY_LEAN=compare: the lean verifier differs from the full one: {}", report.differ.join("; ")))
            }
        }
    }
}

/// What [`compare`] found: the checks that agree and those that differ, and the sizes.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub n_prime: usize,
    pub k0: usize,
    pub same: Vec<String>,
    pub differ: Vec<String>,
}

impl Report {
    pub fn line(&self) -> String {
        format!(
            "n′ = {}, k_0 = {}; equal: {}; differ: {}",
            self.n_prime,
            self.k0,
            self.same.join(", "),
            if self.differ.is_empty() { "none".to_string() } else { self.differ.join("; ") }
        )
    }
}

fn verdict_text(r: &Result<(), String>) -> String {
    match r {
        Ok(()) => "accept".into(),
        Err(e) => format!("reject: {e}"),
    }
}

/// Count the entries where two vectors differ (a length difference counts as all).
fn mismatches(a: &[K], b: &[K]) -> usize {
    if a.len() != b.len() {
        return a.len().max(b.len());
    }
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// Both paths and the comparison; the lean path's verdict and the report. `tr` ends as the lean
/// path leaves it (the full path runs on a copy).
#[allow(clippy::too_many_arguments)]
pub fn compare(
    l: usize,
    theta: K,
    tau_at: &dyn Fn(&[K]) -> K,
    rs: &ringswitch::Proof,
    lig_p: &ligerito::Params,
    tw: &Twiddles,
    root: &Digest,
    lig: &ligerito::Proof,
    tr: &mut Transcript,
) -> (Result<(), String>, Report) {
    let mut rep = Report { n_prime: l.saturating_sub(ringswitch::KAPPA), k0: lig_p.levels.first().map_or(0, |x| x.1), ..Report::default() };
    // The full path, on a copy of the transcript; its vectors are freed when it returns.
    let mut tr_full = tr.clone();
    let full = verify_full(l, theta, tau_at, rs, lig_p, tw, root, lig, &mut tr_full);
    // The lean path, recording what it computed.
    let mut rt = ringswitch::LeanTrace::default();
    let mut lt = ligerito::EqTrace { keep: true, ..Default::default() };
    let lean = (|| {
        let c = ringswitch::verify_lean_traced(l, theta, tau_at, rs, tr, &mut rt)?;
        ligerito::verify_eq_traced(lig_p, tw, root, &c.r_prime, c.sigma0, lig, tr, &mut lt)
    })();
    let mut put = |ok: bool, what: String| if ok { rep.same.push(what) } else { rep.differ.push(what) };
    put(full == lean, if full == lean { format!("verdict ({})", verdict_text(&lean)) } else { format!("verdict (full: {}; lean: {})", verdict_text(&full), verdict_text(&lean)) });
    put(tr_full == *tr, "transcript".into());
    // (R5)'s values, when the lean path reached them: the full path's, from the full tables at the
    // same ρ, r″ and r′.
    if let Some(c_lean) = rt.c {
        let e = eq_table(&rt.rho[ringswitch::KAPPA..]);
        let eq_rp = eq_table(&rt.r_prime);
        let eq_rpp = eq_table(&rt.rpp);
        // e^row_u = Σ_j bit_u(E(j))·eq(r′, j), by bytes over the full tables.
        let rows_full = ringswitch::shat_columns(&e, &eq_rp);
        // c as ringswitch::verify computes it: Σ_j eq(r′, j)·A(j), A(j) the masked sum of E(j).
        let c_full = dot(&eq_rp, &ringswitch::a_vector(&e, &eq_rpp));
        drop((e, eq_rp));
        let m = mismatches(&rows_full, &rt.e_rows);
        put(m == 0, format!("e^row ({} of 128 entries differ)", m));
        put(c_full == c_lean, "c = Ã(r′) (the masked sum over 2^{n′} against (I3) in K ⊗ K)".into());
        put(dot(&eq_rpp, &rows_full) == c_full, "c = Σ_u eq(r″, u)·e^row_u on the full tables".into());
    }
    // Ligerito's weights, when the lean path bound level 0.
    if let Some(w0_lean) = &lt.w0_folded {
        let (w0_full, wr_full) = ligerito::reference_weights(lig_p, tw, &rt.r_prime, &lt);
        let m = mismatches(&w0_full, w0_lean);
        put(m == 0, format!("w′_0 ({m} of {} entries differ)", w0_full.len()));
        if let (Some(a), Some(b)) = (&wr_full, &lt.w_r) {
            let m = mismatches(a, b);
            put(m == 0, format!("w′_r ({m} of {} entries differ)", a.len()));
        }
    }
    (lean, rep)
}

#[cfg(test)]
mod tests;

// Extra tampers, reference against lean.
#[cfg(test)]
mod review_tests;
