//! Tests of the templates around their evaluation (`super::tmpl`, the
//! parser in `super::format`, the wiring in `super::verifier` and `super::lean`).
//!
//! 1. A hand-built instance ([`toy`]): the margin instance of `tests_v6` with four templates added
//!    (heads with packed addresses, a square gadget, a copy whose rows read `i` and `j` as digits, a
//!    single row), once with the old explicit rows as the remainder and once with none. It is proved
//!    and accepted in both forms, next to the explicit form of the same rows; every tamper is
//!    rejected.
//! 2. Every refusal of the checks T1 to T7 and of the parser, each beside a twin that differs from it
//!    in that one thing and is accepted. Bases and strides near `2^64` included.
//! 3. The digest: item 1b against the bytes of a separate Python script, and
//!    every field of a description bound by it.
//! 4. A verifier that evaluates another numerator or another base than it hashed rejects.
//! 5. `no_remainder` and hollow matrices: every combination the loader does not make is refused.
//! 6. On GPT-2 (`#[ignore]`, the directories from the environment): the six real descriptions, the
//!    generator's instances through the loader, the six values against the explicit matrices, test 7 on a
//!    proof.

use std::path::{Path, PathBuf};

use bitz::typed::{self, Oracle, SPLIT_06};
use ff::{FieldElem as Fe, FieldMont};
use serde_json::{Value, json};
use transcript::Transcript;

use super::format;
use super::instance::*;
use super::lean::{self, FIn, InstIn};
use super::oracle::ThetaOracle;
use super::place::{DyadicTril, Inner, Piece, Placement, Support};
use super::prod::Factor;
use super::proof::Proof;
use super::prover::{CoreOutput, Knobs, prove_core};
use super::stream::{self, ShapeOpts, ShapeStream};
use super::tamper;
use super::template::*;
use super::tests_template::{digits, expand as direct, packed, strided};
use super::tests_v6::toy_margin;
use super::tmpl::{self, Bounds, Names};
use super::verifier::{OTHER_TEMPLATES, verify, verify_with};
use crate::Timings;

use Coord::{Axis, I, J};

// ---------------------------------------------------------------------------- the hand-built instance

/// The grids of `tests_v3`'s hand-built instance.
const F_TH: u32 = 16;
const D_X: i128 = 1 << 20;
const ONE: i128 = 1 << 10; // D_c
/// Its sizes with the margin block: 84 approximate rows (the rounding rows below 38), 8 exact rows
/// (the margin rows from 2), 188 positions of `W` (the margin values from 182).
const OLD: (usize, usize, u64) = (84, 8, 188);
/// The sizes with the templates: one past the last row of each structure and the last position of
/// `W`, all three reached by a template.
const M_NEW: usize = 281;
const M_EX_NEW: usize = 59;
const N_W_NEW: u64 = 602;

pub(super) struct Toy {
    pub(super) inst: Instance,
    pub(super) st: Statement,
    pub(super) f: Vec<i128>,
    pub(super) t: Vec<i128>,
}

fn entries(e: &[(Mat, usize, usize, i128)]) -> Vec<LocalEntry> {
    e.iter().map(|(mat, row, col, g)| LocalEntry { mat: *mat, row: *row, col: *col, g: *g }).collect()
}

fn approx(addr: Address) -> RowKind {
    RowKind { class: Class::Approx, addr }
}

fn exact(addr: Address) -> RowKind {
    RowKind { class: Class::Exact, addr }
}

/// The four templates of the hand-built instance. Between two ranges there is room for a twin.
///
/// 0. Two heads over `tril(0)` of `4 × 4`: `x[h,i,j]·γ_h ≈ y[h,i,j]` (all packed);
///    `Σ_{j ≤ i} x[h,i,j] ≈ sum[h,i]`; exactly `sum[h,i] = copy[h,i]`.
/// 1. `a² ≈ s` over a token-minor `5 × 3` for two layers, and `Σ_d a/4 ≈ mean`.
/// 2. An exact copy over `tril(0)` of `3 × 3`, inner col, from packed positions to positions and rows
///    whose digits are `i` and `j` (their bounding interval is that of the whole box).
/// 3. One row, `v·(γ_2 + 2·γ_0) ≈ v'`, under an axis of extent 1.
fn templates() -> Vec<Template> {
    use Mat::*;
    let heads = [(Axis(0), 10u64)];
    vec![
        Template {
            axes: vec![2],
            pair: Some(Pair { r: 4, c: 4, d: 0, inner: Inner::Row }),
            rows: vec![approx(packed(100, &heads)), approx(strided(140, &[(Axis(0), 4)], &[(I, 0)])), exact(digits(16, &[(I, 0), (Axis(0), 2)]))],
            cols: vec![
                ColKind::W(packed(200, &heads)),
                ColKind::W(packed(240, &heads)),
                ColKind::W(strided(280, &[(Axis(0), 4)], &[(I, 0)])),
                ColKind::W(digits(304, &[(I, 0), (Axis(0), 2)])),
                ColKind::Theta(digits(24, &[(Axis(0), 0)])),
                ColKind::One,
            ],
            entries: entries(&[(A, 0, 0, ONE), (A, 1, 0, ONE), (A, 2, 2, ONE), (B, 0, 4, ONE), (B, 1, 5, ONE), (B, 2, 5, ONE), (C, 0, 1, ONE), (C, 1, 2, ONE), (C, 2, 3, ONE)]),
        },
        Template {
            axes: vec![3, 5, 2],
            pair: None,
            rows: vec![approx(strided(160, &[(Axis(2), 24)], &[(Axis(1), 0), (Axis(0), 3)])), approx(strided(240, &[(Axis(2), 8)], &[(Axis(1), 0)]))],
            cols: vec![
                ColKind::W(strided(320, &[(Axis(2), 24)], &[(Axis(1), 0), (Axis(0), 3)])),
                ColKind::W(strided(400, &[(Axis(2), 24)], &[(Axis(1), 0), (Axis(0), 3)])),
                ColKind::W(strided(480, &[(Axis(2), 8)], &[(Axis(1), 0)])),
                ColKind::One,
            ],
            entries: entries(&[(A, 0, 0, ONE), (A, 1, 0, ONE / 4), (B, 0, 0, ONE), (B, 1, 3, ONE), (C, 0, 1, ONE), (C, 1, 2, ONE)]),
        },
        Template {
            axes: vec![],
            pair: Some(Pair { r: 3, c: 3, d: 0, inner: Inner::Col }),
            rows: vec![exact(digits(48, &[(I, 0), (J, 2)]))],
            cols: vec![ColKind::W(packed(520, &[])), ColKind::W(digits(540, &[(J, 0), (I, 2)])), ColKind::One],
            entries: entries(&[(A, 0, 0, ONE), (B, 0, 2, ONE), (C, 0, 1, ONE)]),
        },
        Template {
            axes: vec![1],
            pair: None,
            rows: vec![approx(strided(280, &[(Axis(0), 1)], &[]))],
            cols: vec![ColKind::W(digits(600, &[])), ColKind::W(strided(601, &[(Axis(0), 1)], &[])), ColKind::Theta(digits(26, &[])), ColKind::Theta(digits(24, &[]))],
            entries: entries(&[(A, 0, 0, ONE), (B, 0, 2, ONE), (B, 0, 3, 2 * ONE), (C, 0, 1, ONE)]),
        },
    ]
}

fn rhe(num: i128, sh: u32) -> i128 {
    let (q, r, half) = (num >> sh, num & ((1 << sh) - 1), 1i128 << (sh - 1));
    if r > half || (r == half && q & 1 == 1) { q + 1 } else { q }
}

/// `δ(i, j)` of a pair.
fn delta(p: Pair) -> impl Fn(u64, u64) -> usize {
    let pieces = DyadicTril { r: p.r, c: p.c, d: p.d, inner: p.inner, tau: 0, base: 0 }.pieces().unwrap();
    move |i, j| pieces.iter().find(|q| q.contains(i, j)).unwrap().pos(i, j) as usize
}

/// An instance of the hand-built sizes from its matrices (or without any), everything else from `old`.
fn assemble(old: &Instance, mats: Option<[Csr; 6]>) -> Instance {
    let mut layout = old.layout;
    layout.k = 12;
    layout.w = Block { c_star: 2, k: 10, n_used: N_W_NEW };
    assemble_at(old, mats, layout, (M_NEW, M_EX_NEW))
}

/// The same for any layout and numbers of rows.
pub(super) fn assemble_at(old: &Instance, mats: Option<[Csr; 6]>, layout: Layout, (m, m_ex): (usize, usize)) -> Instance {
    let i = match mats {
        Some([a, b, c, ax, bx, cx]) => {
            Instance::from_parts(old.par.clone(), layout, old.pubsegs.clone(), Structure { a, b, c }, Structure { a: ax, b: bx, c: cx }, old.theta.clone())
        }
        None => Instance::from_parts_facts(old.par.clone(), layout, old.pubsegs.clone(), (m, m_ex), old.theta.clone(), &MatrixFacts::empty(m, m_ex, layout.k)),
    };
    let mut i = i.unwrap().with_products(old.prod.clone(), old.round.clone());
    i.prompt_ids = old.prompt_ids.clone();
    i.reply_len = old.reply_len;
    i.in_values = old.in_values.clone();
    i.margin = old.margin.clone();
    i
}

/// The entries of the margin instance's explicit rows, with `W` moved from column 512 to 2048 (its
/// cube grows from `2^9` to `2^10` positions).
fn old_entries(old: &Instance) -> [Vec<(u32, u32, i128)>; 6] {
    old_entries_at(old, 2048)
}

/// The same with `W` at the column `w0`.
pub(super) fn old_entries_at(old: &Instance, w0: u32) -> [Vec<(u32, u32, i128)>; 6] {
    old.matrices().map(|mat| {
        let mut e = Vec::new();
        for r in 0..mat.rows {
            let (c, v) = mat.row(r);
            e.extend(c.iter().zip(v).map(|(c, v)| (r as u32, if old.layout.w.cols().contains(&(*c as u64)) { *c - 512 + w0 } else { *c }, *v)));
        }
        e
    })
}

fn csrs(e: [Vec<(u32, u32, i128)>; 6]) -> [Csr; 6] {
    let mut rows = [M_NEW, M_NEW, M_NEW, M_EX_NEW, M_EX_NEW, M_EX_NEW].into_iter();
    e.map(|e| Csr::from_entries(rows.next().unwrap(), e).unwrap())
}

/// The hand-built instance with templates; with the old explicit rows as the remainder (`files`),
/// or without them and with no remainder.
pub(super) fn toy(files: bool) -> Toy {
    let old = toy_margin(false);
    assert_eq!((old.inst.m(), old.inst.m_ex(), old.inst.layout.w.n_used), OLD);
    let mut inst = assemble(&old.inst, files.then(|| csrs(old_entries(&old.inst))));
    inst.templates = templates();
    inst.no_remainder = !files;
    // The witness of the new rows, from the gadgets' formulas.
    let mut f = old.f.clone();
    f.resize(N_W_NEW as usize, 0);
    let mut seed = 0x510e527fade682d1u64;
    let mut value = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 1) as i128 % (4 * D_X) - 2 * D_X
    };
    let ts = templates();
    let d0 = delta(ts[0].pair.unwrap());
    for h in 0..2usize {
        for i in 0..4u64 {
            let mut sum = 0;
            for j in 0..=i {
                let x = value();
                f[200 + 10 * h + d0(i, j)] = x;
                f[240 + 10 * h + d0(i, j)] = rhe(x * old.t[24 + h], F_TH);
                sum += x;
            }
            f[280 + 4 * h + i as usize] = sum;
            f[304 + 4 * h + i as usize] = sum;
        }
    }
    for u in 0..2 {
        for t in 0..5 {
            let mut sum = 0;
            for d in 0..3 {
                let a = value();
                f[320 + 24 * u + 8 * d + t] = a;
                f[400 + 24 * u + 8 * d + t] = rhe(a * a, 20);
                sum += a;
            }
            f[480 + 8 * u + t] = rhe(sum, 2);
        }
    }
    let d2 = delta(ts[2].pair.unwrap());
    for i in 0..3u64 {
        for j in 0..=i {
            let x = value();
            f[520 + d2(i, j)] = x;
            f[540 + j as usize + 4 * i as usize] = x;
        }
    }
    let v = value();
    f[600] = v;
    f[601] = rhe(v * (old.t[26] + 2 * old.t[24]), F_TH);
    Toy { inst, st: old.st, f, t: old.t }
}

/// The same rows, all explicit: what the template instance stands for, by the direct sum over the
/// index sets (`tests_template`), not by `tmpl::expand`.
fn explicit(t: &Toy) -> Instance {
    let old = toy_margin(false).inst;
    let mut e = if t.inst.no_remainder { Default::default() } else { old_entries(&old) };
    for (all, new) in e.iter_mut().zip(direct(&t.inst.layout, &t.inst.templates)) {
        all.extend(new);
    }
    let n: Vec<usize> = e.iter().map(|x| x.len()).collect();
    let mats = csrs(e);
    assert_eq!(mats.iter().map(|m| m.nnz()).collect::<Vec<_>>(), n, "two entries on one position");
    assemble(&old, Some(mats))
}

pub(super) fn theta(t: &Toy) -> ThetaOracle {
    ThetaOracle::memory(&t.inst.theta.params, t.t.clone()).unwrap()
}

fn prove(t: &Toy, knobs: &Knobs) -> Result<CoreOutput, String> {
    let mats = tmpl::expand(&t.inst)?;
    lean::prove_expanded(InstIn::Shared(&t.inst), &mats, &t.st, FIn::Shared(&t.f), &theta(t), knobs, &mut Timings::default(), 1)
}

/// Claim token `tok` at decision `p`, as the executor would: the reply, the selected logit and the
/// margin values, a value below the width as the smallest one.
fn claim(t: &mut Toy, p: u64, tok: u64) {
    let mb = t.inst.margin.clone().unwrap();
    t.st.reply_ids[p as usize] = tok;
    let (t_x, half) = (mb.t_units(&t.inst), 1i128 << (t.inst.par.b_w - 1));
    let u = t.f[mb.logits.pos(p, tok) as usize];
    t.f[mb.pos_u(p) as usize] = u;
    for k in 0..mb.v {
        let v = u - t.f[mb.logits.pos(p, k) as usize] - if k != tok { t_x } else { 0 } - half;
        t.f[mb.vals.pos(p, k) as usize] = v.max(-half);
    }
}

fn no_abort() -> Knobs {
    Knobs { no_exact_abort: true, ..Knobs::default() }
}

fn mont() -> FieldMont {
    FieldMont::new(Transcript::new(b"q", &[31; 32]).challenge_prime_p("q"))
}

fn point(m: &FieldMont, seed: u8, n: usize) -> Vec<Fe> {
    let mut tr = Transcript::new(b"point", &[seed; 32]);
    (0..n).map(|i| m.to_mont(tr.challenge_fq(&format!("p/{i}"), m.modulus()))).collect()
}

/// The addresses of a template: its row kinds', then its column kinds'.
fn addresses(t: &mut Template) -> Vec<&mut Address> {
    let cols = t.cols.iter_mut().filter_map(|c| match c {
        ColKind::W(a) | ColKind::Theta(a) => Some(a),
        ColKind::One => None,
    });
    t.rows.iter_mut().map(|r| &mut r.addr).chain(cols).collect()
}

/// The address of a column kind.
fn at(t: &mut Template, c: usize) -> &mut Address {
    match &mut t.cols[c] {
        ColKind::W(a) | ColKind::Theta(a) => a,
        ColKind::One => panic!("the column kind {c} has no address"),
    }
}

fn dig(a: &mut Address) -> &mut Vec<(Coord, u32)> {
    match &mut a.form {
        Form::Digits(d) => d,
        Form::Packed => panic!("a packed address"),
    }
}

fn refused<T>(r: Result<T, String>, needle: &str) {
    match r {
        Ok(_) => panic!("accepted, not refused with: {needle}"),
        Err(e) => assert!(e.contains(needle), "refused for another reason:\n  {e}\nnot\n  {needle}"),
    }
}

// ------------------------------------------------------------------------------- 1. proofs

#[test]
fn the_expansion_is_the_direct_one() {
    for files in [false, true] {
        let t = toy(files);
        let x = explicit(&t);
        for ((a, b), l) in tmpl::expand(&t.inst).unwrap().iter().zip(x.matrices()).zip(MATRIX_LABELS) {
            assert!(a == b, "{l}, files = {files}");
        }
        x.assert_parameters().unwrap();
    }
}

#[test]
fn a_template_instance_is_proved_and_accepted_and_every_tamper_rejected() {
    for files in [false, true] {
        let mut t = toy(files);
        let o = prove(&t, &Knobs::default()).unwrap();
        verify(&t.inst, &t.st, &o.proof).unwrap();
        // The explicit form of the same rows: accepted too, the same values, another digest, and neither
        // proof is one of the other instance.
        let x = explicit(&t);
        let ox = prove_core(&x, &t.st, &t.f, &theta(&t), &Knobs::default(), &mut Timings::default()).unwrap();
        verify(&x, &t.st, &ox.proof).unwrap();
        assert_eq!((&o.true_s, &o.max_e, o.product_digest), (&ox.true_s, &ox.max_e, ox.product_digest));
        assert_eq!((&o.proof.root_w, &o.proof.s), (&ox.proof.root_w, &ox.proof.s));
        assert!(t.inst.digest(&t.st) != x.digest(&t.st) && o.proof.to_bytes() != ox.proof.to_bytes());
        assert!(verify(&t.inst, &t.st, &ox.proof).is_err() && verify(&x, &t.st, &o.proof).is_err());
        let bytes = o.proof.to_bytes();
        let out = tamper::sweep(&mut t.inst, &t.st, &o.proof, &bytes, &tamper::Options { stride: 1, opening_flips: 60 });
        assert_eq!(out["all_rejected"], json!(true), "files = {files}: {out}");
        eprintln!("files = {files}: proof {} bytes; sweep {}", bytes.len(), out);
        // Another claimed reply, with the honest proof and with one made for it.
        let other = (t.st.reply_ids[0] + 1) % 3;
        claim(&mut t, 0, other);
        assert!(verify(&t.inst, &t.st, &o.proof).is_err());
        refused(prove(&t, &Knobs::default()), "exactness: exact row");
        let wrong = prove(&t, &no_abort()).unwrap();
        refused(verify(&t.inst, &t.st, &wrong.proof), "sum-check 1");
    }
}

/// A witness that breaks one row of each template: the prover refuses to prove it if the row is exact, and
/// the verifier rejects the proof made in spite of that.
#[test]
fn a_broken_template_row_is_rejected() {
    for files in [false, true] {
        for (x, by, is_exact) in [(304usize, 1i128, true), (520, 1, true), (240, 1 << 24, false), (480, 1 << 24, false), (601, 1 << 24, false)] {
            let mut t = toy(files);
            t.f[x] += by;
            if is_exact {
                refused(prove(&t, &Knobs::default()), "exactness: exact row");
            }
            let o = prove(&t, &no_abort()).unwrap();
            refused(verify(&t.inst, &t.st, &o.proof), if is_exact { "sum-check 1" } else { "ε check" });
        }
    }
}

// -------------------------------------------------------------------- 4. another evaluation

const DIFFERS: &str = "final claims: a u_i differs from M̃_i(α, β)";

/// `verify` with the evaluator reading `other` instead of the hashed templates.
fn verify_reading(t: &Instance, st: &Statement, p: &Proof, other: Vec<Template>) -> Result<Timings, String> {
    OTHER_TEMPLATES.with(|o| *o.borrow_mut() = Some(other));
    let r = verify(t, st, p);
    OTHER_TEMPLATES.with(|o| *o.borrow_mut() = None);
    r
}

#[test]
fn a_verifier_that_evaluates_another_description_rejects() {
    for files in [false, true] {
        let t = toy(files);
        let o = prove(&t, &Knobs::default()).unwrap();
        verify_reading(&t.inst, &t.st, &o.proof, templates()).unwrap();
        let mut n = 0;
        let mut wrong = |other: Vec<Template>, what: String| {
            let e = verify_reading(&t.inst, &t.st, &o.proof, other).err().unwrap_or_else(|| panic!("accepted: {what}"));
            assert!(e.starts_with(DIFFERS), "{what}: {e}");
            n += 1;
        };
        for nu in 0..4 {
            for i in 0..templates()[nu].entries.len() {
                for by in [1, -1, 1 << 40] {
                    let mut ts = templates();
                    ts[nu].entries[i].g += by;
                    wrong(ts, format!("template {nu}, entry {i}, numerator + {by}"));
                }
            }
            for i in 0..addresses(&mut templates()[nu]).len() {
                // By 8: no carry, and the packed bases stay even.
                let mut ts = templates();
                let base = &mut addresses(&mut ts[nu])[i].base;
                *base = if *base >= 32 { *base + 8 } else { *base - 8 };
                wrong(ts, format!("template {nu}, address {i}, another base"));
            }
            let mut ts = templates();
            ts.remove(nu);
            wrong(ts, format!("without template {nu}"));
        }
        verify(&t.inst, &t.st, &o.proof).unwrap();
        eprintln!("files = {files}: {n} other descriptions, all rejected at the final claims");
    }
}

/// An evaluation that fails rejects the proof; the verifier never goes on without the templates' part.
#[test]
fn an_error_of_the_evaluation_rejects() {
    let t = toy(false);
    let o = prove(&t, &Knobs::default()).unwrap();
    let mut ts = templates();
    addresses(&mut ts[1])[0].base += 4; // a carry
    let e = verify_reading(&t.inst, &t.st, &o.proof, ts).unwrap_err();
    assert!(e.starts_with("templates: template 1") && e.contains("carries"), "{e}");
}

// ------------------------------------------------------------------------ 2. the refusals T1 to T7

/// The honest instances, and the proof of the one without a remainder.
struct Cases {
    none: Toy,
    files: Toy,
    proof: Proof,
    n: usize,
}

type Change<'a> = &'a dyn Fn(&mut Vec<Template>);

impl Cases {
    fn new() -> Cases {
        let none = toy(false);
        let proof = prove(&none, &Knobs::default()).unwrap().proof;
        let files = toy(true);
        none.inst.assert_parameters().unwrap();
        files.inst.assert_parameters().unwrap();
        Cases { none, files, proof, n: 0 }
    }

    /// The description changed by `f` is accepted; and what is accepted has a value, which is that of
    /// its expansion.
    fn accepted(&self, files: bool, what: &str, f: Change) {
        let mut i = if files { &self.files } else { &self.none }.inst.clone();
        f(&mut i.templates);
        i.assert_parameters().unwrap_or_else(|e| panic!("the twin of `{what}` is refused: {e}"));
        let m = mont();
        let (alpha, beta) = (point(&m, 1, i.s), point(&m, 2, i.layout.k));
        let closed = eval_templates(&m, &i.layout, i.par.grids.f_c, &i.templates, &alpha, &beta).unwrap_or_else(|e| panic!("the twin of `{what}` has no value: {e}"));
        let x = tmpl::expand(&i).unwrap_or_else(|e| panic!("the twin of `{what}` has no expansion: {e}"));
        let rest = if i.no_remainder { [m.zero(); 6] } else { sparse(&m, &i, i.matrices(), &alpha, &beta) };
        for (k, (all, rest)) in sparse(&m, &i, x.each_ref(), &alpha, &beta).iter().zip(rest).enumerate() {
            assert!(*all == m.add(closed[k], rest), "the twin of `{what}`: {} is not that of the expansion", MATRIX_LABELS[k]);
        }
    }

    /// The description changed by `f` is refused with `needle` in the reason, by the checks alone and,
    /// before the transcript, by the verifier and the expansion.
    fn refused(&mut self, files: bool, what: &str, needle: &str, f: Change) {
        let t = if files { &self.files } else { &self.none };
        let mut i = t.inst.clone();
        f(&mut i.templates);
        let e = i.assert_parameters().err().unwrap_or_else(|| panic!("`{what}` is accepted"));
        assert!(e.starts_with("assert_parameters: ") && e.contains(needle), "`{what}` is refused for another reason:\n  {e}\nnot\n  {needle}");
        assert_eq!(verify(&i, &t.st, &self.proof).unwrap_err(), e, "`{what}`: the verifier");
        assert_eq!(tmpl::expand(&i).unwrap_err(), e, "`{what}`: the expansion");
        self.n += 1;
    }

    /// The case and its twin on the instance without a remainder.
    fn case(&mut self, what: &str, needle: &str, bad: Change, good: Change) {
        self.refused(false, what, needle, bad);
        self.accepted(false, what, good);
    }
}

/// Six explicit matrices at `(α, β)`, over `D_c`, without the rounding blocks.
fn sparse(m: &FieldMont, inst: &Instance, mats: [&Csr; 6], alpha: &[Fe], beta: &[Fe]) -> [Fe; 6] {
    let (ea, eb) = (super::sumcheck::eq_prefix(m, alpha, 1 << inst.s), super::sumcheck::eq_prefix(m, beta, 1 << inst.layout.k));
    let dc_inv = m.inv(crate::field::pow2(m, inst.par.grids.f_c));
    mats.map(|mat| {
        let mut s = m.zero();
        for r in 0..mat.rows {
            let (c, v) = mat.row(r);
            for (c, v) in c.iter().zip(v) {
                s = m.add(s, m.mul(m.from_i128(*v), m.mul(ea[r], eb[*c as usize])));
            }
        }
        m.mul(s, dc_inv)
    })
}

/// The honest description itself, as the twin of a case that breaks one thing of it.
fn same(_: &mut Vec<Template>) {}

#[test]
fn t1_the_shape_of_a_template() {
    let mut c = Cases::new();
    c.case("an extent 0", "template 3: axis 0 has extent 0", &|t| t[3].axes[0] = 0, &same);
    c.case("an extent 0 of an axis that no address reads", "template 1: axis 3 has extent 0", &|t| t[1].axes.push(0), &|t| t[1].axes.push(1));
    // The pair.
    let d = |d: i64| move |t: &mut Vec<Template>| t[2].pair.as_mut().unwrap().d = d;
    c.case("the whole rectangle", "template 2: pair: dyadic-tril(3, 3, d = 2): the support is the whole rectangle", &d(2), &d(0));
    c.case("an empty support", "template 2: pair: dyadic-tril(3, 3, d = -3): the support is empty", &d(-3), &d(0));
    c.case("d > 0", "template 2: pair: dyadic-tril: d = 1 is not implemented", &d(1), &d(0));
    c.case("d < 0", "template 2: pair: dyadic-tril: d = -1 is not implemented", &d(-1), &d(0));
    c.case("R = 0", "template 2: pair: dyadic-tril(0, 3, d = 0): the support is empty", &|t| t[2].pair.as_mut().unwrap().r = 0, &same);
    c.case("a pair of one column", "template 2: pair: dyadic-tril(3, 1, d = 0): the support is the whole rectangle", &|t| t[2].pair.as_mut().unwrap().c = 1, &|t| t[2].pair.as_mut().unwrap().c = 2);
    // Coordinates that do not exist: past the axes; i or j without a pair.
    c.case("an axis past the last", "template 1, column kind 2: coordinate 3 does not exist (3 axes, pair: no)", &|t| dig(at(&mut t[1], 2))[0].0 = Axis(3), &same);
    c.case("a strided axis past the last", "template 0, row kind 1: coordinate 1 does not exist (1 axes, pair: yes)", &|t| t[0].rows[1].addr.strided[0].0 = Axis(1), &same);
    c.case("i without a pair", "template 1, row kind 1: coordinate 3 (i) does not exist (3 axes, pair: no)", &|t| dig(&mut t[1].rows[1].addr)[0].0 = I, &same);
    c.case("j without a pair", "template 1, row kind 1: coordinate 4 (j) does not exist (3 axes, pair: no)", &|t| dig(&mut t[1].rows[1].addr)[0].0 = J, &same);
    // A coordinate twice: two digits, a digit and a stride, two strides.
    let mean = |s: &'static [(Coord, u64)], d: &'static [(Coord, u32)]| move |t: &mut Vec<Template>| *at(&mut t[1], 2) = strided(480, s, d);
    let twice = |n: usize| format!("template 1, column kind 2: coordinate {n} occurs twice in one address");
    c.case("two digits of one coordinate", &twice(1), &mean(&[(Axis(2), 24)], &[(Axis(1), 0), (Axis(1), 3)]), &mean(&[(Axis(2), 24)], &[(Axis(1), 0), (Axis(0), 3)]));
    c.case("strided and a digit", &twice(2), &mean(&[(Axis(2), 8)], &[(Axis(1), 0), (Axis(2), 4)]), &mean(&[], &[(Axis(1), 0), (Axis(2), 4)]));
    c.case("strided twice", &twice(2), &mean(&[(Axis(2), 8), (Axis(2), 16)], &[(Axis(1), 0)]), &mean(&[(Axis(0), 16), (Axis(2), 8)], &[(Axis(1), 0)]));
    // i and j strided.
    c.case("i strided", "template 0, row kind 1: i and j are never strided", &|t| t[0].rows[1].addr = strided(140, &[(I, 1)], &[]), &|t| t[0].rows[1].addr = digits(140, &[(I, 0)]));
    c.case("j strided", "template 2, column kind 1: i and j are never strided", &|t| *at(&mut t[2], 1) = strided(540, &[(J, 1)], &[(I, 2)]), &same);
    // The strided coordinates in order, strides above 0.
    let order = "template 1, column kind 2: the strided coordinates are not in increasing order";
    c.case("strided coordinates out of order", order, &mean(&[(Axis(2), 8), (Axis(0), 16)], &[(Axis(1), 0)]), &mean(&[(Axis(0), 16), (Axis(2), 8)], &[(Axis(1), 0)]));
    c.case("a stride of 0", "template 3, row kind 0: a stride of 0", &|t| t[3].rows[0].addr.strided[0].1 = 0, &|t| t[3].rows[0].addr.strided[0].1 = 7);
    // Shifts strictly increasing, below the width.
    let two = |p: u32, q: u32| move |t: &mut Vec<Template>| *at(&mut t[1], 2) = digits(480, &[(Axis(1), p), (Axis(2), q)]);
    let shifts = "template 1, column kind 2: the digit shifts are not strictly increasing below the width 10";
    c.case("equal shifts", shifts, &two(3, 3), &two(0, 3));
    c.case("decreasing shifts", shifts, &two(3, 0), &two(0, 4));
    c.case("a shift at the width", shifts, &two(0, 10), &two(0, 5));
    c.case("a shift of 2^32 − 1", shifts, &two(0, u32::MAX), &two(0, 5));
    let row = |a: &'static [(Coord, u32)]| move |t: &mut Vec<Template>| t[1].rows[1].addr = digits(240, a);
    c.case("a row shift at the width", "template 1, row kind 1: the digit shifts are not strictly increasing below the width 9", &row(&[(Axis(1), 0), (Axis(2), 9)]), &row(&[(Axis(1), 0), (Axis(2), 3)]));
    c.case("a theta shift at the width", "template 0, column kind 4: the digit shifts are not strictly increasing below the width 5", &|t| dig(at(&mut t[0], 4))[0].1 = 5, &same);
    // Packed without a pair.
    let pair = Pair { r: 2, c: 2, d: 0, inner: Inner::Row };
    c.case("a packed address without a pair", "template 3, column kind 0: a packed address needs a pair", &|t| *at(&mut t[3], 0) = packed(596, &[]), &|t| {
        t[3].pair = Some(pair);
        t[3].rows[0].addr = packed(270, &[]);
        *at(&mut t[3], 0) = packed(596, &[]);
    });
    c.case("a packed row without a pair", "template 3, row kind 0: a packed address needs a pair", &|t| t[3].rows[0].addr = packed(270, &[]), &|t| {
        t[3].pair = Some(pair);
        t[3].rows[0].addr = packed(270, &[]);
    });
    // The kinds and the entries.
    c.case("two kinds of space one", "template 1: two column kinds of space one", &|t| t[1].cols.push(ColKind::One), &same);
    c.case("no local entry", "template 3: no local entry", &|t| t[3].entries.clear(), &|t| t[3].entries.truncate(1));
    c.case("a row kind that does not exist", "template 1, entry 5: row kind 2 does not exist", &|t| t[1].entries[5].row = 2, &same);
    c.case("a column kind that does not exist", "template 1, entry 5: column kind 4 does not exist", &|t| t[1].entries[5].col = 4, &|t| t[1].entries[5].col = 3);
    c.case("entries not sorted", "template 1, entry 1: the local entries are not sorted by (matrix, row kind, column kind)", &|t| t[1].entries.swap(0, 1), &same);
    c.case("matrices not sorted", "template 1, entry 2: the local entries are not sorted by (matrix, row kind, column kind)", &|t| t[1].entries[1].mat = Mat::C, &same);
    c.case("a duplicate entry", "template 0, entry 1: a duplicate local entry", &|t| t[0].entries[1] = LocalEntry { g: 5, ..t[0].entries[0] }, &same);
    let g = |g: i128| move |t: &mut Vec<Template>| t[2].entries[0].g = g;
    c.case("a zero numerator", "template 2, entry 0: a zero numerator", &g(0), &g(1));
    c.case("a numerator above 2^96", "template 2, entry 0: a numerator exceeds N_X = 2^96", &g((1 << 96) + 1), &g(1 << 96));
    c.case("a numerator below −2^96", "template 2, entry 0: a numerator exceeds N_X = 2^96", &g(-(1 << 96) - 1), &g(-(1 << 96)));
    c.case("the numerator −2^127", "template 2, entry 0: a numerator exceeds N_X = 2^96", &g(i128::MIN), &g(-1));
    // Each group runs over all templates: T1 of the last one before T3 of the first.
    c.refused(false, "the order of the groups", "template 3: no local entry", &|t| {
        t[0].rows[0].addr.base += 1;
        t[3].entries.clear();
    });
    eprintln!("T1: {} cases", c.n);
}

/// A free-standing check: one template on whole cubes of `2^s` rows and `2^k` positions, nothing else in them.
fn alone(t: &Template, s: usize, k: usize) -> Result<(), String> {
    let b = Block { c_star: 1, k, n_used: 1 << k };
    let layout = Layout { k: k + 2, theta: Block { c_star: 2, ..b }, w: b, c_one: 0 };
    let bounds = Bounds { layout: &layout, s, m: 1 << s, m_ex: 1 << s, rounding: &[], margin_rows: &[], margin_values: &[], remainder: None };
    tmpl::check(std::slice::from_ref(t), &[], &bounds)
}

/// One row kind, one column kind (`one` without an address), one entry.
fn single(axes: Vec<u64>, pair: Option<Pair>, row: Address, col: Option<Address>) -> Template {
    Template { axes, pair, rows: vec![approx(row)], cols: vec![col.map_or(ColKind::One, ColKind::W)], entries: entries(&[(Mat::A, 0, 0, 1)]) }
}

#[test]
fn t1_a_pair_has_at_most_2_to_the_32_entries() {
    let of = |n: u64| single(vec![], Some(Pair { r: n, c: n, d: 0, inner: Inner::Row }), packed(0, &[]), None);
    alone(&of(92_681), 32, 10).unwrap(); // 4,294,930,221 entries
    for n in [92_682, 1 << 33, u64::MAX] {
        let e = alone(&of(n), 32, 10).unwrap_err();
        assert!(e.starts_with("assert_parameters: template 0: pair: dyadic-tril") && e.contains("2^32"), "{e}");
    }
}

#[test]
fn t2_the_two_limits() {
    // One address with 2^20 values of its strided coordinates, and one more; in one axis, in two.
    let text = "template 0, row kind 0: the strided coordinates have more than 2^20 values (implementation limit)";
    let one = |n: u64| single(vec![n], None, strided(0, &[(Axis(0), 1)], &[]), None);
    alone(&one(1 << 20), 30, 10).unwrap();
    refused(alone(&one((1 << 20) + 1), 30, 10), text);
    refused(alone(&one(u64::MAX), 30, 10), text);
    let two = |n: u64| single(vec![1 << 10, n], None, strided(0, &[(Axis(0), 1), (Axis(1), 1 << 10)], &[]), None);
    alone(&two(1 << 10), 30, 10).unwrap();
    refused(alone(&two((1 << 10) + 1), 30, 10), text);
    // Products that would wrap to 0 in 64 and in 128 bits.
    refused(alone(&single(vec![1 << 63, 2], None, strided(0, &[(Axis(0), 1), (Axis(1), 1)], &[]), None), 30, 10), text);
    refused(alone(&single(vec![1 << 63, 1 << 63, 4], None, strided(0, &[(Axis(0), 1), (Axis(1), 1), (Axis(2), 1)], &[]), None), 30, 10), text);
    // A column kind that no entry reads: there is no evaluation, only the loop of the next check.
    let unread = |n: u64| {
        let mut t = one(4);
        t.axes.push(n);
        t.cols.push(ColKind::W(strided(0, &[(Axis(1), 1)], &[])));
        t
    };
    alone(&unread(1 << 20), 30, 24).unwrap();
    refused(alone(&unread((1 << 20) + 1), 30, 24), "template 0, column kind 1: the strided coordinates have more than 2^20 values");
    // The evaluation: a row strided over 2^20, a column over n others; s + k = 34: n·2^20·34 + 2 multiplications.
    let both = |n: u64| single(vec![1 << 20, n], None, strided(0, &[(Axis(0), 1)], &[]), Some(strided(0, &[(Axis(1), 1)], &[])));
    alone(&both(1927), 20, 12).unwrap(); // 2^36 − 18,874,366
    refused(alone(&both(1928), 20, 12), "assert_parameters: templates: the evaluation bound is 68736253954 > 2^36 multiplications (implementation limit)");
    // Both addresses at the first limit: 2^40 values of the coordinates of one entry.
    refused(alone(&both(1 << 20), 20, 12), "the evaluation bound is 37383395344386 > 2^36");
    // The sum over the templates.
    let b = Block { c_star: 1, k: 12, n_used: 1 << 12 };
    let layout = Layout { k: 14, theta: Block { c_star: 2, ..b }, w: b, c_one: 0 };
    let bounds = Bounds { layout: &layout, s: 21, m: 1 << 21, m_ex: 1 << 21, rounding: &[], margin_rows: &[], margin_values: &[], remainder: None };
    let next = |n: u64| {
        let mut t = both(n);
        t.rows[0].addr.base = 1 << 20;
        t
    };
    tmpl::check(&[both(900), next(900)], &[], &bounds).unwrap();
    tmpl::check(&[both(1800)], &[], &bounds).unwrap();
    refused(tmpl::check(&[both(1800), next(900)], &[], &bounds), "templates: the evaluation bound is 99090432004 > 2^36");
}

/// The bound is above what the evaluator does, with and without its shortcut for heads.
#[test]
fn t2_the_bound_is_above_the_evaluators_count() {
    let t = toy(false).inst;
    let m = mont();
    let (alpha, beta) = (point(&m, 1, t.s), point(&m, 2, t.layout.k));
    for nu in 0..4 {
        let ts = &templates()[nu..=nu];
        for heads in [true, false] {
            let n = eval_counted(&m, &t.layout, 10, ts, &alpha, &beta, heads).unwrap().1 as u128;
            let b = tmpl::bound(ts, &t.template_bounds(&[], &[], &[]));
            // The three selectors, 1/D_c and the last eighteen products are not in the count of docs/FORMAT.md §14.4.
            assert!(n <= b + 64, "template {nu}, heads = {heads}: {n} multiplications, bound {b}");
        }
    }
}

/// docs/FORMAT.md §14.4's count, by hand on the four templates (`s = 9`, `k = 12`, so `w = 12`, `20w + 1 = 241`):
/// per distinct pair of kinds, the values of the strided coordinates times `20w` for two packed
/// addresses, `4s` for a packed row alone, and otherwise `cells·(free·241 + s + k)`, where `cells`
/// is the number of the support's pieces if `i` and `j` are both free, and 1 if not; plus 2 per entry.
#[test]
fn t2_the_bound_is_the_formula() {
    let t = toy(false).inst;
    let ts = templates();
    let b = t.template_bounds(&[], &[], &[]);
    let cells = |nu: usize| {
        let p = ts[nu].pair.unwrap();
        DyadicTril { r: p.r, c: p.c, d: p.d, inner: p.inner, tau: 0, base: 0 }.pieces().unwrap().len() as u128
    };
    let one = |free: u128| free * 241 + 21;
    let want = [
        // x·γ ≈ y: (x, y) at 2 heads by 20w, γ over the support; Σ x: over the support; the others by i.
        2 * 2 * 240 + 2 * 2 * cells(0) * one(2) + 3 * 2 * one(1) + 2 * one(2) + 2 * 9,
        3 * 2 * one(2) + 2 * 2 * one(1) + 2 * 6,
        3 * cells(2) * one(2) + 2 * 3,
        4 * one(0) + 2 * 4,
    ];
    for nu in 0..4 {
        assert_eq!(tmpl::bound(&ts[nu..=nu], &b), want[nu], "template {nu}");
    }
    assert_eq!(tmpl::bound(&ts, &b), want.iter().sum::<u128>());
    let row_alone = single(vec![3], ts[0].pair, packed(0, &[(Axis(0), 10)]), None);
    assert_eq!(tmpl::bound(&[row_alone], &b), 3 * 4 * 9 + 2);
}

#[test]
fn t3_no_address_carries() {
    let mut c = Cases::new();
    // A digit below another one: the token-minor base off its alignment.
    let carry = |kind: &str, base: u64, v: u64, n: u64| format!("template 1, {kind}: digit 0 (coordinate 1, shift 0) carries at base {base}: field value {v} + extent {n} > 2^3");
    c.case("a base that makes a digit carry", &carry("column kind 0", 324, 4, 5), &|t| at(&mut t[1], 0).base += 4, &|t| at(&mut t[1], 0).base += 3);
    c.case("a row base that makes a digit carry", &carry("row kind 0", 164, 4, 5), &|t| t[1].rows[0].addr.base += 4, &|t| t[1].rows[0].addr.base += 3);
    c.case("an extent past its field", &carry("row kind 0", 160, 0, 9), &|t| t[1].axes[1] = 9, &|t| t[1].axes[1] = 8);
    c.case("an extent of 2^64 − 1", &carry("row kind 0", 160, 0, u64::MAX), &|t| t[1].axes[1] = u64::MAX, &same);
    // Only at the second value of a strided coordinate.
    let stride = |x: u64| move |t: &mut Vec<Template>| at(&mut t[1], 1).strided[0].1 = x;
    c.case("a stride that makes a digit carry", &carry("column kind 1", 428, 4, 5), &stride(28), &stride(27));
    // A packed base off 2^{a_max}, at once and at the second head.
    let off = |kind: &str, b: u64| format!("template 0, {kind}: the packed base {b} is not a multiple of 2^a_max = 2^1");
    c.case("a packed base off its alignment", &off("column kind 0", 201), &|t| at(&mut t[0], 0).base += 1, &|t| at(&mut t[0], 0).base += 2);
    c.case("a packed row base off its alignment", &off("row kind 0", 101), &|t| t[0].rows[0].addr.base += 1, &|t| t[0].rows[0].addr.base += 2);
    c.case("a head's base off the alignment", &off("column kind 1", 251), &|t| at(&mut t[0], 1).strided[0].1 = 11, &|t| at(&mut t[0], 1).strided[0].1 = 12);
    // Past the cube; and bases and strides near 2^64, which would come back into it if they wrapped.
    let v = |b: u64| move |t: &mut Vec<Template>| at(&mut t[3], 0).base = b;
    c.case("a position past the cube", "template 3, column kind 0: the address reaches past 2^10", &v(1024), &v(599));
    c.case("the base 2^64 − 1", "template 3, column kind 0: the address reaches past 2^10", &v(u64::MAX), &v(599));
    let past = "template 1, column kind 2: the address reaches past 2^10";
    let mean = |b: u64, l: u64| move |t: &mut Vec<Template>| *at(&mut t[1], 2) = strided(b, &[(Axis(2), l)], &[(Axis(1), 0)]);
    c.case("the base 2^64 − 1 with a digit", past, &mean(u64::MAX, 8), &mean(481, 8));
    c.case("the stride 2^64 − 1", past, &mean(480, u64::MAX), &mean(480, 10));
    c.case("a base and a stride that add up to 2^64 + 380", past, &mean(480, u64::MAX - 99), &mean(480, 9));
    let half = |l: u64| {
        move |t: &mut Vec<Template>| {
            t[1].axes[2] = 3;
            mean(480, l)(t);
        }
    };
    c.case("a stride whose double is 2^64", past, &half(1 << 63), &half(8));
    c.case("the packed base 2^64 − 2", "template 0, column kind 0: the address reaches past 2^10", &|t| at(&mut t[0], 0).base = u64::MAX - 1, &same);
    c.case("a head's stride of 2^64 − 2", "template 0, column kind 0: the address reaches past 2^10", &|t| at(&mut t[0], 0).strided[0].1 = u64::MAX - 1, &same);
    c.case("a row at 2^64 − 1", "template 3, row kind 0: the address reaches past 2^9", &|t| t[3].rows[0].addr.base = u64::MAX, &same);
    eprintln!("T3: {} cases", c.n);

    // The end of a cube: the last digit (at shift 0 and higher), no digit, a packed run.
    let row = |a: Address, axes: Vec<u64>| alone(&single(axes, None, a, None), 9, 10);
    row(digits(507, &[(Axis(0), 0)]), vec![5]).unwrap();
    refused(row(digits(508, &[(Axis(0), 0)]), vec![5]), "digit 0 (coordinate 0, shift 0) carries at base 508: field value 508 + extent 5 > 2^9");
    row(digits(255, &[(Axis(0), 6)]), vec![5]).unwrap();
    refused(row(digits(256, &[(Axis(0), 6)]), vec![5]), "digit 0 (coordinate 0, shift 6) carries at base 256: field value 4 + extent 5 > 2^3");
    row(digits(511, &[]), vec![]).unwrap();
    refused(row(digits(512, &[]), vec![]), "row kind 0: the address reaches past 2^9");
    let run = |b: u64| alone(&single(vec![], Some(Pair { r: 4, c: 4, d: 0, inner: Inner::Row }), packed(b, &[]), None), 9, 10);
    run(502).unwrap();
    refused(run(504), "row kind 0: the address reaches past 2^9");
    // The base of every value of the strided coordinate is looked at: here only the fifth carries.
    let grid = |n: u64| row(strided(1, &[(Axis(0), 33)], &[(Axis(1), 0), (Axis(2), 3)]), vec![n, 4, 2]);
    grid(4).unwrap();
    refused(grid(5), "digit 0 (coordinate 1, shift 0) carries at base 133: field value 5 + extent 4 > 2^3");
}

#[test]
fn t4_addresses_are_injective() {
    let mut c = Cases::new();
    let text = |kind: &str, l: u64, e: u64, span: u64| format!("{kind}: not injective: the stride {l} of coordinate {e} is below the span {span} of what precedes it");
    let heads = |l: u64| move |t: &mut Vec<Template>| at(&mut t[0], 0).strided[0].1 = l;
    c.case("heads that overlap", &text("template 0, column kind 0", 8, 0, 10), &heads(8), &heads(12));
    c.case("row heads that overlap", &text("template 0, row kind 0", 8, 0, 10), &|t| t[0].rows[0].addr.strided[0].1 = 8, &|t| t[0].rows[0].addr.strided[0].1 = 12);
    let sum = |l: u64| move |t: &mut Vec<Template>| at(&mut t[0], 2).strided[0].1 = l;
    c.case("a stride below the digits' span", &text("template 0, column kind 2", 3, 0, 4), &sum(3), &sum(5));
    // Two strided coordinates: each steps over the ones of smaller stride, not over the ones before it.
    let two = |l0: u64, l2: u64, d: &'static [(Coord, u32)]| move |t: &mut Vec<Template>| *at(&mut t[1], 2) = strided(480, &[(Axis(0), l0), (Axis(2), l2)], d);
    c.case("a stride below the span of another one", &text("template 1, column kind 2", 5, 2, 7), &two(3, 5, &[]), &two(3, 7, &[]));
    c.case("equal strides", &text("template 1, column kind 2", 3, 2, 7), &two(3, 3, &[]), &two(3, 8, &[]));
    c.case("the larger stride first", &text("template 1, column kind 2", 8, 0, 10), &two(8, 5, &[(Axis(1), 0)]), &two(10, 5, &[(Axis(1), 0)]));
    // A coordinate of extent 1 does not move the address: its stride can be anything.
    let unit = |n: u64| {
        move |t: &mut Vec<Template>| {
            t[3].axes = vec![2, n];
            t[3].rows[0].addr.base = 270;
            *at(&mut t[3], 1) = strided(590, &[(Axis(0), 1), (Axis(1), 1)], &[]);
        }
    };
    c.case("a stride of a coordinate of extent 2", &text("template 3, column kind 1", 1, 1, 2), &unit(2), &unit(1));
    eprintln!("T4: {} cases", c.n);
}

#[test]
fn t5_addresses_end_below_their_structure_or_oracle() {
    let mut c = Cases::new();
    c.case("a row past m", "template 3, row kind 0: reaches row 281 of a structure with 281 rows", &|t| t[3].rows[0].addr.base += 1, &same);
    c.case("a row past m_ex", "template 2, row kind 0: reaches row 59 of a structure with 59 rows", &|t| t[2].rows[0].addr.base += 1, &same);
    // The two structures end at different rows.
    let there = |class: Class| {
        move |t: &mut Vec<Template>| {
            t[2].rows[0].addr.base = 256;
            t[2].rows[0].class = class;
        }
    };
    c.case("an exact row between m_ex and m", "template 2, row kind 0: reaches row 266 of a structure with 59 rows", &there(Class::Exact), &there(Class::Approx));
    c.case("a position past n_w^used", "template 3, column kind 1: reaches position 602 at or past n_w^used = 602", &|t| at(&mut t[3], 1).base += 1, &same);
    c.case("a packed position past n_w^used", "template 0, column kind 0: reaches position 603 at or past n_w^used = 602", &|t| at(&mut t[0], 0).base = 584, &|t| at(&mut t[0], 0).base = 582);
    c.case("a position past n_θ^used", "template 0, column kind 4: reaches position 27 at or past n_θ^used = 27", &|t| at(&mut t[0], 4).base = 26, &|t| at(&mut t[0], 4).base = 25);
    eprintln!("T5: {} cases", c.n);
}

#[test]
fn t6_a_row_belongs_to_one_kind() {
    let mut c = Cases::new();
    let share = |a: &str, b: &str, x: u64| format!("assert_parameters: {a} and {b} share rows (both reach {x})");
    // Two kinds of one template, of two templates, of the exact structure.
    c.case("two row kinds of a template", &share("template 0, row kind 0", "template 0, row kind 1", 119), &|t| t[0].rows[1].addr.base = 119, &|t| t[0].rows[1].addr.base = 120);
    c.case("two row kinds of two templates", &share("template 1, row kind 1", "template 3, row kind 0", 252), &|t| t[3].rows[0].addr.base = 252, &|t| t[3].rows[0].addr.base = 253);
    c.case("two exact row kinds", &share("template 0, row kind 2", "template 2, row kind 0", 20), &|t| t[2].rows[0].addr.base = 20, &|t| t[2].rows[0].addr.base = 24);
    // The ranges are bounding intervals: a row in a gap of another kind is refused, though no two entries meet.
    c.case("a row in the gap of another kind", &share("template 1, row kind 0", "template 3, row kind 0", 165), &|t| t[3].rows[0].addr.base = 165, &|t| t[3].rows[0].addr.base = 205);
    // An address that reads i and j reserves the whole box: row 56 is that of (0, 2), which is not in the support.
    c.case("a row off the support, inside the box", &share("template 2, row kind 0", "template 0, row kind 2", 56), &|t| t[0].rows[2].addr = digits(56, &[]), &|t| t[0].rows[2].addr = digits(47, &[]));
    // The two structures have their own rows.
    let both = |class: Class| {
        move |t: &mut Vec<Template>| {
            t[0].rows[1].addr.base = 40;
            t[0].rows[2] = RowKind { class, addr: digits(40, &[(I, 0), (Axis(0), 2)]) };
        }
    };
    c.case("one row number in one structure", &share("template 0, row kind 1", "template 0, row kind 2", 40), &both(Class::Approx), &both(Class::Exact));
    // The rows of the instance's other parts.
    c.case("a rounding row", "template 3, row kind 0: its range holds a rounding row (37)", &|t| t[3].rows[0].addr.base = 37, &|t| t[3].rows[0].addr.base = 38);
    c.accepted(false, "a rounding row (between two of them)", &|t| t[3].rows[0].addr.base = 3);
    c.case("a margin row", "template 2, row kind 0: its range holds a margin row (4)", &|t| t[2].rows[0].addr.base = 4, &|t| t[2].rows[0].addr.base = 24);
    let gap = |b: u64| move |t: &mut Vec<Template>| t[0].rows[2].addr = strided(b, &[(Axis(0), 7)], &[]);
    c.case("a gap over a margin row", "template 0, row kind 2: its range holds a margin row (2)", &|t| t[0].rows[2].addr = strided(0, &[(Axis(0), 8)], &[]), &gap(8));
    c.case("a margin row at the end of a range", "template 0, row kind 2: its range holds a margin row (7)", &gap(7), &gap(8));
    // The remainder: rows 38 to 83 of the old instance and its two exact rows have entries. Without a
    // remainder the same rows are free.
    let single = |b: u64| move |t: &mut Vec<Template>| t[3].rows[0].addr.base = b;
    for b in [38, 83] {
        c.refused(true, "a row of the remainder", &format!("template 3, row kind 0: its range holds row {b} of the remainder, which has an entry"), &single(b));
        c.accepted(false, "a row of the remainder", &single(b));
    }
    c.accepted(true, "a row of the remainder", &single(84));
    let run = |b: u64| move |t: &mut Vec<Template>| t[1].rows[1].addr.base = b;
    c.refused(true, "a range that starts in the remainder", "template 1, row kind 1: its range holds row 80 of the remainder, which has an entry", &run(80));
    c.accepted(false, "a range that starts in the remainder", &run(80));
    c.accepted(true, "a range that starts in the remainder", &run(208));
    let first = |t: &mut Vec<Template>| t[2].rows[0].addr = digits(0, &[]);
    c.refused(true, "an exact row of the remainder", "template 2, row kind 0: its range holds row 0 of the remainder, which has an entry", &first);
    c.accepted(false, "an exact row of the remainder", &first);
    // A row with an entry in only one of its structure's three matrices.
    for k in 0..6 {
        let (hit, nu, base) = if k < 3 { (279u32, 3, 279) } else { (40, 2, 32) };
        let mut e: [Vec<(u32, u32, i128)>; 6] = Default::default();
        e[k].push((hit, 0, 7));
        let mut i = assemble(&toy_margin(false).inst, Some(csrs(e)));
        i.templates = templates();
        i.assert_parameters().expect("the remainder's only row is no template's");
        i.templates[nu].rows[0].addr.base = base;
        refused(i.assert_parameters(), &format!("template {nu}, row kind 0: its range holds row {hit} of the remainder, which has an entry"));
        c.n += 1;
    }
    eprintln!("T6: {} cases", c.n);
}

#[test]
fn t7_a_position_belongs_to_one_kind_of_a_template() {
    let mut c = Cases::new();
    let share = |nu: usize, a: usize, b: usize, x: u64| format!("assert_parameters: template {nu}: column kind {a} and column kind {b} share positions (both reach {x})");
    let y = |b: u64| move |t: &mut Vec<Template>| at(&mut t[0], 1).base = b;
    c.case("two w kinds at the same positions", &share(0, 0, 1, 200), &y(200), &same);
    c.case("two w kinds whose ranges meet", &share(0, 0, 1, 218), &y(218), &y(220));
    let mean = |b: u64| move |t: &mut Vec<Template>| *at(&mut t[1], 2) = digits(b, &[]);
    c.case("a w kind in the gap of another one", &share(1, 0, 2, 341), &mean(341), &mean(365));
    let gamma = |b: u64| move |t: &mut Vec<Template>| at(&mut t[3], 3).base = b;
    c.case("two theta kinds", &share(3, 2, 3, 26), &gamma(26), &gamma(25));
    // Two spaces are two blocks, and two templates may read one position.
    let v = |b: u64| move |t: &mut Vec<Template>| at(&mut t[3], 0).base = b;
    c.accepted(false, "a w kind at the number of a theta kind", &v(26));
    c.accepted(false, "two templates that read one position", &v(200));
    c.case("the last margin value", "template 3, column kind 0: its range meets the margin values (187)", &v(187), &v(188));
    c.case("the first margin value", "template 3, column kind 0: its range meets the margin values (182)", &v(182), &v(181));
    let gap = |b: u64| move |t: &mut Vec<Template>| *at(&mut t[1], 2) = strided(b, &[(Axis(2), 8)], &[]);
    c.case("a gap over the margin values", "template 1, column kind 2: its range meets the margin values (182)", &gap(180), &gap(188));
    eprintln!("T7: {} cases", c.n);
}

/// A digits address may read both `i` and `j`, and its bounding interval
/// is that of the whole box `[R] × [C]`, the pairs outside the support included. Template 2 has a row
/// kind and a column kind of this form, and is proved in the test above.
#[test]
fn a_digits_address_may_read_i_and_j() {
    let c = Cases::new();
    let t2 = &templates()[2];
    assert!(matches!(&t2.rows[0].addr.form, Form::Digits(d) if d.contains(&(I, 0)) && d.contains(&(J, 2))));
    c.accepted(false, "template 2", &same);
    // With C = 4 > R = 3 the corner of the box, (2, 3), is outside the support; its row 12 + 2 counts.
    let wide = |b: u64| {
        move |t: &mut Vec<Template>| {
            t[2].pair = Some(Pair { r: 3, c: 4, d: 0, inner: Inner::Col });
            t[2].rows[0].addr.base = b;
        }
    };
    c.accepted(false, "the box", &wide(44)); // up to row 58, the last one; the support's last is 54
    let mut c = c;
    c.refused(false, "the box past the structure", "template 2, row kind 0: reaches row 62 of a structure with 59 rows", &wide(48)); // the support ends at 58
}

// ------------------------------------------------------------------------ 5. hollow matrices

#[test]
fn no_remainder_is_a_flag_and_never_a_guess() {
    let (none, files) = (toy(false).inst, toy(true).inst);
    none.assert_parameters().unwrap();
    none.assert_descriptors().unwrap();
    files.assert_parameters().unwrap();
    let hollow = "assert_parameters: the instance holds no matrices (stream mode)";
    let no_record = "an instance with templates has no shape record";
    // Hollow without the flag: refused as a streamed instance, by both entry points.
    let mut i = none.clone();
    i.no_remainder = false;
    refused(i.assert_parameters(), hollow);
    refused(i.assert_descriptors(), no_record);
    let i = files.hollow_copy();
    refused(i.assert_parameters(), hollow);
    refused(i.assert_descriptors(), no_record);
    refused(files.assert_descriptors(), no_record);
    let mut i = none.clone();
    (i.no_remainder, i.templates) = (false, vec![]);
    refused(i.assert_parameters(), hollow);
    // The flag without templates; with matrices that are held, all or one; with another item 1.
    let both = |i: &Instance, needle: &str| {
        refused(i.assert_parameters(), needle);
        refused(i.assert_descriptors(), needle);
    };
    let mut i = none.clone();
    i.templates.clear();
    both(&i, "no remainder (six matrices without an entry), and no templates");
    let held = "no remainder, but the six matrices are held, or item 1 is not that of six empty matrices";
    let mut i = files.clone();
    i.no_remainder = true;
    both(&i, held);
    let mut i = none.clone();
    i.exact.b = Csr::from_entries(M_EX_NEW, vec![(0, 0, 1)]).unwrap();
    both(&i, held);
    for k in 0..6 {
        let mut i = none.clone();
        i.mat_digests[k] = files.mat_digests[k];
        both(&i, held);
    }
    let mut i = none.clone();
    i.max_abs = 1;
    both(&i, held);
}

#[test]
fn the_digest_of_a_matrix_without_entries() {
    for (label, rows, width) in [("A", 0usize, 1u64), ("Bex", 1, 1 << 28), ("C", 70_000, 1 << 32)] {
        assert_eq!(Csr::digest_empty(label, rows, width), Csr::from_entries(rows, vec![]).unwrap().digest(label, width));
    }
    assert_ne!(Csr::digest_empty("A", 3, 8), Csr::digest_empty("A", 4, 8));
}

#[test]
fn the_other_provers_refuse_templates() {
    let t = toy(true);
    refused(prove_core(&t.inst, &t.st, &t.f, &theta(&t), &Knobs::default(), &mut Timings::default()), "an instance with templates is refused; the lean prover proves it");
    refused(
        lean::prove(InstIn::Shared(&t.inst), &t.st, FIn::Shared(&t.f), &theta(&t), &Knobs::default(), &mut Timings::default(), 1),
        "the lean prover makes them from the templates (lean::prove_templates) or takes their expansion (lean::prove_expanded)",
    );
    // Matrices of another shape.
    let mut mats = tmpl::expand(&t.inst).unwrap();
    mats[1] = Csr::from_entries(M_NEW + 1, vec![]).unwrap();
    let r = lean::prove_expanded(InstIn::Shared(&t.inst), &mats, &t.st, FIn::Shared(&t.f), &theta(&t), &Knobs::default(), &mut Timings::default(), 1);
    refused(r, "the expanded matrices are not the instance's: another number of rows");
}

// ------------------------------------------------------------------------------ 3. the digest

/// Item 1b of the hand-built description: its length and SHA-256, from a separate Python script
/// that packs the bytes of docs/FORMAT.md §14.2.
const TOY_ITEM_1B: (usize, &str) = (4703, "7ecbaf0a9da58680dbe7e1c7eca8ed910fa00f44fa317709b72864e8c20ef78c");

#[test]
fn item_1b_is_the_second_item_and_binds_every_field() {
    let t = toy(true);
    let items = t.inst.digest_items(&t.st);
    let names: Vec<&str> = items.iter().map(|x| x.0).collect();
    assert_eq!(
        names,
        ["1 matrices", "1b templates", "2 public-matrix blocks", "3 product blocks", "4 rounding blocks", "4b margin block", "5 kappa", "6 layouts", "7 grids, widths, epsilon", "8 public values, token ids", "9 cm"]
    );
    assert_eq!(items[1].1, tmpl::enc(&t.inst.templates));
    // Every other item is that of the instance without templates.
    let mut v2 = t.inst.clone();
    v2.templates.clear();
    let mut rest = items.clone();
    rest.remove(1);
    assert!(rest == v2.digest_items(&t.st) && t.inst.digest(&t.st) != v2.digest(&t.st));
    // Every single change of the description changes the item.
    let honest = tmpl::enc(&templates());
    let mut n = 0;
    let mut differs = |f: Change| {
        let mut ts = templates();
        f(&mut ts);
        assert!(ts != templates() && tmpl::enc(&ts) != honest, "change {n}");
        n += 1;
    };
    for nu in 0..4 {
        differs(&|t| drop(t.remove(nu)));
        differs(&|t| t.insert(nu, templates()[(nu + 1) % 4].clone()));
        differs(&|t| t[nu].axes.push(1));
        for a in 0..templates()[nu].axes.len() {
            differs(&|t| t[nu].axes[a] += 1);
        }
        differs(&|t| t[nu].pair = if t[nu].pair.is_some() { None } else { Some(Pair { r: 2, c: 2, d: 0, inner: Inner::Row }) });
        if templates()[nu].pair.is_some() {
            differs(&|t| t[nu].pair.as_mut().unwrap().r += 1);
            differs(&|t| t[nu].pair.as_mut().unwrap().c += 1);
            differs(&|t| t[nu].pair.as_mut().unwrap().d -= 1);
            differs(&|t| {
                let p = t[nu].pair.as_mut().unwrap();
                p.inner = p.inner.swapped();
            });
        }
        for r in 0..templates()[nu].rows.len() {
            differs(&|t| t[nu].rows[r].class = if t[nu].rows[r].class == Class::Exact { Class::Approx } else { Class::Exact });
            differs(&|t| drop(t[nu].rows.remove(r)));
        }
        for c in 0..templates()[nu].cols.len() {
            differs(&|t| {
                t[nu].cols[c] = match t[nu].cols[c].clone() {
                    ColKind::W(a) => ColKind::Theta(a),
                    ColKind::Theta(a) => ColKind::W(a),
                    ColKind::One => ColKind::W(digits(0, &[])),
                }
            });
            differs(&|t| drop(t[nu].cols.remove(c)));
        }
        for a in 0..addresses(&mut templates()[nu]).len() {
            let was = addresses(&mut templates()[nu])[a].clone();
            differs(&|t| addresses(&mut t[nu])[a].base += 1);
            differs(&|t| addresses(&mut t[nu])[a].strided.push((Axis(9), 1)));
            for s in 0..was.strided.len() {
                differs(&|t| addresses(&mut t[nu])[a].strided[s].1 += 1);
                differs(&|t| addresses(&mut t[nu])[a].strided[s].0 = Axis(7));
            }
            match &was.form {
                Form::Packed => differs(&|t| addresses(&mut t[nu])[a].form = Form::Digits(vec![])),
                Form::Digits(d) => {
                    differs(&|t| addresses(&mut t[nu])[a].form = Form::Packed);
                    for l in 0..d.len() {
                        differs(&|t| dig(addresses(&mut t[nu])[a])[l].1 += 1);
                        differs(&|t| dig(addresses(&mut t[nu])[a])[l].0 = Axis(7));
                        differs(&|t| {
                            dig(addresses(&mut t[nu])[a]).remove(l);
                        });
                    }
                }
            }
        }
        for e in 0..templates()[nu].entries.len() {
            differs(&|t| t[nu].entries[e].g += 1);
            differs(&|t| t[nu].entries[e].g = -t[nu].entries[e].g);
            differs(&|t| t[nu].entries[e].row += 1);
            differs(&|t| t[nu].entries[e].col += 1);
            differs(&|t| t[nu].entries[e].mat = if t[nu].entries[e].mat == Mat::A { Mat::B } else { Mat::A });
            differs(&|t| {
                t[nu].entries.remove(e);
            });
        }
    }
    eprintln!("item 1b: {} bytes; {n} single changes, each changes it", honest.len());
}

#[test]
fn item_1b_is_the_python_scripts() {
    let b = tmpl::enc(&templates());
    let h: String = stream::sha256(&b).iter().map(|x| format!("{x:02x}")).collect();
    assert_eq!((b.len(), h.as_str()), TOY_ITEM_1B, "another item 1b than the Python script's, on\n{}", description(&templates(), "none"));
}

// --------------------------------------------------------------- the loader: P1 to P6, T8, the files

/// The description as the file writes it (docs/FORMAT.md §14.1).
fn description(ts: &[Template], remainder: &str) -> Value {
    let one = |t: &Template, nu: usize| {
        let n = t.axes.len();
        let address = |a: &Address| {
            let strided: Vec<(u64, u64)> = a.strided.iter().map(|(c, l)| (tmpl::coord_number(*c, n), *l)).collect();
            match &a.form {
                Form::Packed => json!({"mode": "packed", "B": a.base, "strided": strided}),
                Form::Digits(d) => {
                    let d: Vec<(u64, u32)> = d.iter().map(|(c, p)| (tmpl::coord_number(*c, n), *p)).collect();
                    json!({"mode": "digits", "B": a.base, "strided": strided, "digits": d})
                }
            }
        };
        let row = |(r, k): (usize, &RowKind)| json!({"name": format!("r{r}"), "structure": if k.class == Class::Exact { "exact" } else { "approx" }, "at": address(&k.addr)});
        let col = |(c, k): (usize, &ColKind)| match k {
            ColKind::W(a) => json!({"name": format!("c{c}"), "space": "w", "at": address(a)}),
            ColKind::Theta(a) => json!({"name": format!("c{c}"), "space": "theta", "at": address(a), "param": if a.base == 26 { "gamma2" } else { "gamma" }}),
            ColKind::One => json!({"name": "1", "space": "one"}),
        };
        json!({
            "name": format!("t{nu}"),
            "axes": t.axes,
            "pair": t.pair.map(|p| json!({"R": p.r, "C": p.c, "d": p.d, "inner": p.inner.name()})),
            "rows": t.rows.iter().enumerate().map(row).collect::<Vec<_>>(),
            "cols": t.cols.iter().enumerate().map(col).collect::<Vec<_>>(),
            "entries": t.entries.iter().map(|e| json!([format!("{:?}", e.mat), e.row, e.col, e.g.to_string()])).collect::<Vec<_>>(),
        })
    };
    json!({"remainder": remainder, "list": ts.iter().enumerate().map(|(nu, t)| one(t, nu)).collect::<Vec<_>>()})
}

/// `instance.json` (docs/FORMAT.md §2) of a hand-built instance, without its templates.
fn instance_json(i: &Instance) -> Value {
    let piece = |q: &Piece| json!([q.i0, q.i1, q.j0, q.j1, q.inner.name(), q.a, q.base]);
    let place = |p: &Placement| json!({"pieces": p.pieces.iter().map(piece).collect::<Vec<_>>()});
    let factor = |f: &Factor| match f {
        Factor::Committed { oracle, place: p, support, .. } => {
            let mut v = place(p);
            v["kind"] = json!(if *oracle == Oracle::Theta { "theta" } else { "w" });
            if let Some(Support::Tril(d)) = support {
                v["support"] = json!({"rule": "tril", "d": d});
            }
            v
        }
        Factor::Public { rule, first, count, stride } => json!({"kind": "public", "rule": rule.name(), "first": first, "count": count, "stride": stride}),
    };
    let block = |b: &Block| json!({"c_star": b.c_star, "k": b.k, "n_used": b.n_used});
    let public = |(s, v): (&PubSegment, &Option<Vec<i128>>)| {
        let mut x = json!({"kind": s.kind.tag(), "name": s.name, "col0": s.col0, "len": s.len});
        if let Some(v) = v {
            x["values"] = json!(v.iter().map(|a| a.to_string()).collect::<Vec<_>>());
        }
        x
    };
    let (g, l, mb) = (&i.par.grids, &i.layout, i.margin.as_ref().unwrap());
    json!({
        "format": "spain-v2-instance",
        "version": 1,
        "grids": {"F_x": g.f_x, "F_theta": g.f_theta, "F_c": g.f_c},
        "b_w": i.par.b_w,
        "b_theta": i.theta.params.b,
        "eps": {"num": i.par.eps.numer().to_string(), "den": i.par.eps.denom().to_string()},
        "theta_split": SPLIT_06.text(),
        "layout": {"k": l.k, "theta": block(&l.theta), "w": block(&l.w), "c_one": l.c_one},
        "theta": {"pin": "theta_cm.json"},
        "structures": {"approx_rows": i.m(), "exact_rows": i.m_ex()},
        "public": i.pubsegs.iter().zip(&i.in_values).map(public).collect::<Vec<_>>(),
        "tokens": {"prompt": i.prompt_ids, "reply_len": i.reply_len},
        "products": i.prod.iter().map(|b| json!({"M": b.m, "K": b.k, "N": b.n, "left": factor(&b.left), "right": factor(&b.right), "block": piece(&b.block)})).collect::<Vec<_>>(),
        "rounding": i.round.iter().map(|r| json!({"p": r.p, "rows": piece(&r.rows.pieces[0]), "g": r.g.to_string(), "bias": r.bias.as_ref().map(place), "out": place(&r.out)})).collect::<Vec<_>>(),
        "kappa": i.kappa(),
        "margin": {"n_dec": mb.n_dec, "V": mb.v, "p": mb.p, "T": mb.a_t.to_string(), "rows": piece(&mb.rows), "logits": piece(&mb.logits), "u": place(&mb.u), "values": piece(&mb.vals), "c_R": mb.c_r},
    })
}

/// An instance directory of the hand-built instance, deleted at the end.
pub(super) struct Dir(pub(super) PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Dir {
    /// `instance.json` without templates, the weights and their pin (with a layout table of the
    /// parameters), the statement and the witness; no matrix file.
    pub(super) fn new(name: &str, t: &Toy) -> Dir {
        let d = std::env::temp_dir().join(format!("ni-tmpl-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let dir = Dir(d);
        let p = &t.inst.theta.params;
        format::write_ints(&dir.0.join("theta.bin"), b"SV2T", p.f_bits, p.b, &t.t).unwrap();
        let pieces = json!([[0, 4, 0, 4, "row", 2, 0], [4, 5, 0, 4, "row", 0, 16]]);
        let vectors = json!([{"name": "bias", "offset": 20, "len": 4}, {"name": "gamma", "offset": 24, "len": 2}, {"name": "gamma2", "offset": 26, "len": 1}]);
        std::fs::write(dir.0.join("theta_layout.json"), json!({"layout": {"matrices": [{"name": "W0", "pieces": pieces}], "vectors": vectors}}).to_string()).unwrap();
        dir.write(&instance_json(&t.inst));
        format::commit_theta(&dir.0).unwrap();
        std::fs::write(dir.0.join("statement.bin"), t.st.to_bytes()).unwrap();
        format::write_ints(&dir.0.join("witness.bin"), b"SV2W", t.inst.par.grids.f_x, t.inst.par.b_w, &t.f).unwrap();
        dir
    }

    fn write(&self, j: &Value) {
        std::fs::write(self.0.join("instance.json"), j.to_string()).unwrap();
    }

    /// The instance with its templates, and its remainder's matrix files if it has one.
    pub(super) fn write_templates(&self, t: &Toy) {
        self.write(&with(&instance_json(&t.inst), description(&t.inst.templates, if t.inst.no_remainder { "none" } else { "files" })));
        if !t.inst.no_remainder {
            self.write_matrices(t.inst.matrices());
        }
    }

    /// The six matrix files (docs/FORMAT.md §3).
    fn write_matrices(&self, mats: [&Csr; 6]) {
        for (m, label) in mats.iter().zip(MATRIX_LABELS) {
            let mut e = Vec::new();
            for r in 0..m.rows {
                let (c, v) = m.row(r);
                e.extend(c.iter().zip(v).map(|(c, v)| (r as u32, *c, *v)));
            }
            let mut out = b"SV2M".to_vec();
            out.extend_from_slice(&1u32.to_le_bytes());
            let mut l = [0u8; 8];
            l[..label.len()].copy_from_slice(label.as_bytes());
            out.extend_from_slice(&l);
            out.extend_from_slice(&(m.rows as u64).to_le_bytes());
            out.extend_from_slice(&(e.len() as u64).to_le_bytes());
            e.iter().for_each(|x| out.extend_from_slice(&x.0.to_le_bytes()));
            e.iter().for_each(|x| out.extend_from_slice(&x.1.to_le_bytes()));
            e.iter().for_each(|x| out.extend_from_slice(&(x.2 as u64).to_le_bytes()));
            e.iter().for_each(|x| out.extend_from_slice(&((x.2 >> 64) as i64).to_le_bytes()));
            std::fs::write(self.0.join(format!("{label}.bin")), out).unwrap();
        }
    }

    fn load(&self) -> Result<Instance, String> {
        format::load(&self.0).map(|l| l.instance)
    }
}

fn with(j: &Value, templates: Value) -> Value {
    let mut j = j.clone();
    j["templates"] = templates;
    j
}

#[test]
fn a_template_instance_loads_and_none_is_files_with_empty_files() {
    let (none, files) = (toy(false), toy(true));
    let dir = Dir::new("load", &none);
    let j = instance_json(&none.inst);
    // "none": no matrix file is there, and one that is there is not read.
    dir.write(&with(&j, description(&templates(), "none")));
    let a = dir.load().unwrap();
    assert!(a.no_remainder && a.is_hollow() && a.templates == templates());
    assert_eq!((a.digest(&none.st), a.params_bytes()), (none.inst.digest(&none.st), none.inst.params_bytes()));
    let some = |x: &[&str]| x.iter().map(|x| Some(x.to_string())).collect::<Vec<_>>();
    let mut params = vec![None; 6];
    params[4] = Some("gamma".to_string());
    assert_eq!(a.template_names[0], Names { template: Some("t0".into()), rows: some(&["r0", "r1", "r2"]), cols: some(&["c0", "c1", "c2", "c3", "c4", "1"]), params });
    std::fs::write(dir.0.join("A.bin"), "not a matrix").unwrap();
    assert_eq!(dir.load().unwrap().digest(&none.st), a.digest(&none.st));
    // The prover and the verifier on the directory.
    let l = format::load(&dir.0).unwrap();
    let (st, f) = format::prover_inputs(&dir.0, &l, None, None).unwrap();
    let th = format::theta_oracle(&dir.0, &l).unwrap();
    let mats = tmpl::expand(&l.instance).unwrap();
    let o = lean::prove_expanded(InstIn::Shared(&l.instance), &mats, &st, FIn::Owned(f), &th, &Knobs::default(), &mut Timings::default(), 1).unwrap();
    verify(&l.instance, &st, &o.proof).unwrap();
    // "files" with six empty files: the same digest, and the same proof is accepted.
    dir.write(&with(&j, description(&templates(), "files")));
    refused(dir.load(), "not a v2 matrix file");
    dir.write_matrices(csrs(Default::default()).each_ref());
    let b = dir.load().unwrap();
    assert!(!b.no_remainder && !b.is_hollow() && b.digest_items(&st) == a.digest_items(&st));
    verify(&b, &st, &o.proof).unwrap();
    // "files" with the old rows.
    dir.write_matrices(files.inst.matrices());
    let b = dir.load().unwrap();
    assert_eq!(b.digest(&st), files.inst.digest(&st));
    assert!(b.mat_digests != a.mat_digests && b.matrices() == files.inst.matrices());
    verify(&b, &st, &prove(&files, &Knobs::default()).unwrap().proof).unwrap();
    // Without the key: v2's instance, whose digest has no item 1b.
    dir.write(&j);
    let c = dir.load().unwrap();
    assert!(c.templates.is_empty() && !c.no_remainder && c.digest_items(&st).len() == 10 && c.mat_digests == b.mat_digests);
    // What the command line asks before it loads an instance.
    assert!(!format::has_templates(&dir.0));
    dir.write(&with(&j, description(&templates(), "none")));
    assert!(format::has_templates(&dir.0));
    // The ways that need a shape record or the six matrices.
    let no_record = "an instance with templates has no shape record";
    for facts in [None, Some(&MatrixFacts::empty(M_NEW, M_EX_NEW, 12))] {
        assert_eq!(format::load_hollow(&dir.0, facts).err().unwrap(), no_record);
    }
    let shape = dir.0.join("shape");
    refused(stream::make_shape(&dir.0, &shape, &ShapeOpts::default()), no_record);
    assert!(!shape.exists());
    refused(super::sonly::run(&dir.0, None, None, None, None, false), "--s-only reads templates with the lean prover only");
}

/// The record of the same shape does not take an instance with templates in.
#[test]
fn a_shape_record_refuses_an_instance_with_templates() {
    let (none, files) = (toy(false), toy(true));
    let dir = Dir::new("shape", &files);
    dir.write_matrices(files.inst.matrices());
    let shape = dir.0.join("shape");
    stream::make_shape(&dir.0, &shape, &ShapeOpts::default()).unwrap();
    let sh = ShapeStream::open(&shape).unwrap();
    let mut v2 = files.inst.clone();
    v2.templates.clear();
    sh.check_instance(&v2).unwrap();
    let e = "shape record: an instance with templates has no shape record";
    assert_eq!(sh.check_instance(&files.inst).unwrap_err(), e);
    assert_eq!(sh.check_instance(&none.inst).unwrap_err(), e);
    // Through the verifier.
    let o = prove(&none, &Knobs::default()).unwrap();
    assert_eq!(verify_with(&none.inst, &none.st, &o.proof, Some(&sh)).unwrap_err(), e);
    for i in [files.inst.clone(), files.inst.hollow_copy()] {
        refused(verify_with(&i, &files.st, &o.proof, Some(&sh)), "an instance with templates has no shape record");
    }
}

#[test]
fn the_parser_refuses_what_is_not_a_description() {
    let t = toy(false);
    let dir = Dir::new("parse", &t);
    let j = instance_json(&t.inst);
    let honest = description(&templates(), "none");
    dir.write(&with(&j, honest.clone()));
    dir.load().unwrap();
    let mut n = 0;
    let mut case = |what: &str, needle: &str, f: &dyn Fn(&mut Value)| {
        let mut d = honest.clone();
        f(&mut d);
        dir.write(&with(&j, d));
        let e = dir.load().err().unwrap_or_else(|| panic!("`{what}` is accepted"));
        assert!(e.contains(needle), "`{what}` is refused for another reason:\n  {e}\nnot\n  {needle}");
        assert!(e.starts_with("instance.json: ") || e.ends_with("; refused before the transcript"), "`{what}`: {e}");
        n += 1;
    };
    let del = |v: &mut Value, k: &str| drop(v.as_object_mut().unwrap().remove(k).unwrap());
    // P1: a key more, at every level; a key less; a wrong type; a number out of its type's range.
    for path in ["", "/list/0", "/list/0/pair", "/list/0/rows/0", "/list/0/rows/0/at", "/list/0/cols/0", "/list/0/cols/0/at"] {
        case(&format!("an unknown key in {path}"), "unknown field `width`", &|d| d.pointer_mut(path).unwrap()["width"] = json!(9));
    }
    for (path, key) in [
        ("", "remainder"),
        ("", "list"),
        ("/list/1", "axes"),
        ("/list/1", "pair"),
        ("/list/1", "rows"),
        ("/list/1", "cols"),
        ("/list/1", "entries"),
        ("/list/0/pair", "R"),
        ("/list/0/pair", "C"),
        ("/list/0/pair", "d"),
        ("/list/0/pair", "inner"),
        ("/list/0/rows/0", "structure"),
        ("/list/0/rows/0", "at"),
        ("/list/0/cols/0", "space"),
        ("/list/0/cols/0/at", "mode"),
        ("/list/0/cols/0/at", "B"),
        ("/list/0/cols/0/at", "strided"),
    ] {
        case(&format!("without {path}/{key}"), &format!("missing field `{key}`"), &|d| del(d.pointer_mut(path).unwrap(), key));
    }
    let set = |path: &'static str, v: Value| move |d: &mut Value| *d.pointer_mut(path).unwrap() = v.clone();
    case("a negative base", "invalid value: integer `-1`", &set("/list/0/cols/0/at/B", json!(-1)));
    case("a base of 2^64", "invalid type: floating point", &set("/list/0/cols/0/at/B", json!(18446744073709551616.0f64)));
    case("a base as a string", "invalid type: string", &set("/list/0/cols/0/at/B", json!("200")));
    case("a fractional stride", "invalid type: floating point", &set("/list/0/cols/0/at/strided/0/1", json!(10.5)));
    case("a negative extent", "invalid value: integer `-2`", &set("/list/0/axes/0", json!(-2)));
    case("a shift of 2^32", "invalid value: integer `4294967296`", &set("/list/1/cols/0/at/digits/0/1", json!(1u64 << 32)));
    case("a digit of three numbers", "instance.json: ", &set("/list/1/cols/0/at/digits/0", json!([1, 0, 0])));
    case("a digit of one number", "instance.json: ", &set("/list/1/cols/0/at/digits/0", json!([1])));
    case("an entry of three values", "instance.json: ", &set("/list/0/entries/0", json!(["A", 0, 0])));
    case("an entry of five values", "instance.json: ", &set("/list/0/entries/0", json!(["A", 0, 0, "1", 0])));
    case("a numerator as a number", "invalid type: integer `1024`", &set("/list/0/entries/0/3", json!(1024)));
    case("a negative kind", "invalid value: integer `-1`", &set("/list/0/entries/0/1", json!(-1)));
    case("the templates as null in a list", "instance.json: ", &|d| *d = json!([]));
    // P2 to P6.
    case("an empty list", "templates: an empty list (an instance without templates has no key \"templates\")", &set("/list", json!([])));
    case("an unknown remainder", "templates: unknown remainder \"file\"", &set("/remainder", json!("file")));
    case("an unknown structure", "template 0 (t0), row kind 2: unknown structure \"Exact\"", &set("/list/0/rows/2/structure", json!("Exact")));
    // Two cases cannot be written: a product column has no space, and an entry names no structure.
    case("a product column", "template 0 (t0), column kind 1: unknown space \"product\"", &set("/list/0/cols/1/space", json!("product")));
    case("a public column", "template 0 (t0), column kind 1: unknown space \"public\"", &set("/list/0/cols/1/space", json!("public")));
    case("a matrix of the other structure", "template 0 (t0), entry 0: unknown matrix \"Aex\" (A, B or C)", &set("/list/0/entries/0/0", json!("Aex")));
    case("an unknown mode", "template 0 (t0), row kind 0: unknown address mode \"dyadic\"", &set("/list/0/rows/0/at/mode", json!("dyadic")));
    case("an unknown mode with digits", "template 1 (t1), column kind 0: unknown address mode \"digit\"", &set("/list/1/cols/0/at/mode", json!("digit")));
    case("an unknown inner", "template 2 (t2), pair: inner must be \"row\" or \"col\", not \"column\"", &set("/list/2/pair/inner", json!("column")));
    case("an address on one", "template 0 (t0), column kind 5: a column kind of space one has no address", &|d| d["list"][0]["cols"][5]["at"] = d["list"][0]["cols"][0]["at"].clone());
    case("no address on w", "template 0 (t0), column kind 0: at missing", &|d| del(&mut d["list"][0]["cols"][0], "at"));
    case("no address on theta", "template 0 (t0), column kind 4: at missing", &set("/list/0/cols/4/at", Value::Null));
    case("digits of a packed address", "template 0 (t0), column kind 0: a packed address has no digits", &|d| d["list"][0]["cols"][0]["at"]["digits"] = json!([]));
    case("no digits", "template 1 (t1), row kind 0: digits missing", &|d| del(&mut d["list"][1]["rows"][0]["at"], "digits"));
    case("a parameter of a w kind", "template 0 (t0), column kind 0: param names a model parameter in Θ", &|d| d["list"][0]["cols"][0]["param"] = json!("gamma"));
    case("a parameter of one", "template 0 (t0), column kind 5: param names a model parameter in Θ", &|d| d["list"][0]["cols"][5]["param"] = json!("gamma"));
    for g in ["", "1.5", "0x10", "1e3", " 1", "170141183460469231731687303715884105728"] {
        case(&format!("the numerator {g:?}"), &format!("template 0 (t0), entry 0: {g:?} is not a decimal integer that fits an i128"), &set("/list/0/entries/0/3", json!(g)));
    }
    case("a template without a name", "template 3, entry 0: \"x\" is not a decimal integer", &|d| {
        del(&mut d["list"][3], "name");
        d["list"][3]["entries"][0][3] = json!("x");
    });
    eprintln!("the parser: {n} cases");
    // A key twice, which a JSON object of this library cannot hold.
    let text = with(&j, honest.clone()).to_string();
    let twice = text.replacen("\"remainder\":\"none\"", "\"remainder\":\"none\",\"remainder\":\"files\"", 1);
    assert_ne!(text, twice);
    std::fs::write(dir.0.join("instance.json"), twice).unwrap();
    refused(dir.load(), "duplicate field `remainder`");
    // The checks' refusals through the loader, with the names of the template and of the kind.
    let mut d = honest.clone();
    d["list"][1]["cols"][0]["at"]["B"] = json!(324);
    dir.write(&with(&j, d));
    refused(dir.load(), "assert_parameters: template 1 (t1), column kind 0 (c0): digit 0 (coordinate 1, shift 0) carries at base 324");
    // The number after j's is an axis that does not exist.
    let mut d = honest.clone();
    d["list"][0]["rows"][1]["at"]["digits"][0][0] = json!(3);
    dir.write(&with(&j, d));
    refused(dir.load(), "assert_parameters: template 0 (t0), row kind 1 (r1): coordinate 3 does not exist (1 axes, pair: yes)");
    // Without a single name or parameter: accepted, with the same digest.
    let mut d = honest.clone();
    for t in d["list"].as_array_mut().unwrap() {
        del(t, "name");
        for key in ["rows", "cols"] {
            for k in t[key].as_array_mut().unwrap() {
                del(k, "name");
                k.as_object_mut().unwrap().remove("param");
            }
        }
    }
    dir.write(&with(&j, d));
    assert_eq!(dir.load().unwrap().digest(&t.st), t.inst.digest(&t.st));
}

/// T8: a `theta` kind that names a parameter starts at its run in the weight pin's layout and stays in it.
#[test]
fn t8_a_named_parameter_is_where_the_weight_pin_has_it() {
    let t = toy(false);
    let dir = Dir::new("param", &t);
    let j = instance_json(&t.inst);
    let load = |f: &dyn Fn(&mut Value)| {
        let mut d = description(&templates(), "none");
        f(&mut d);
        dir.write(&with(&j, d));
        dir.load().map(|_| ())
    };
    load(&|_| ()).unwrap();
    let kind = "assert_parameters: template 0 (t0), column kind 4 (c4): ";
    let param = |p: &'static str| move |d: &mut Value| d["list"][0]["cols"][4]["param"] = json!(p);
    refused(load(&param("bias")), &format!("{kind}not inside the run [20, 20 + 4) of bias in the weight pin's layout, or not starting at 20"));
    refused(load(&param("gamma2")), &format!("{kind}not inside the run [26, 26 + 1) of gamma2"));
    refused(load(&param("W0")), &format!("{kind}the parameter W0 is a matrix in the weight pin's layout"));
    refused(load(&param("delta")), &format!("{kind}the parameter delta is not in the weight pin's layout"));
    // In the run, but not at its start.
    refused(load(&|d| d["list"][3]["cols"][3]["at"]["B"] = json!(25)), "template 3 (t3), column kind 3 (c3): not inside the run [24, 24 + 2) of gamma");
    // At its start, and one value too long; the twin that fits; and the same kind without the name.
    let long = |n: u64| {
        move |d: &mut Value| {
            d["list"][3]["axes"] = json!([1, n]);
            d["list"][3]["cols"][3]["at"]["digits"] = json!([[1, 0]]);
            d["list"][3]["cols"].as_array_mut().unwrap().remove(2);
            d["list"][3]["entries"].as_array_mut().unwrap().remove(2);
        }
    };
    load(&long(2)).unwrap();
    refused(load(&long(3)), "template 3 (t3), column kind 2 (c3): not inside the run [24, 24 + 2) of gamma");
    load(&|d| {
        long(3)(d);
        d["list"][3]["cols"][2].as_object_mut().unwrap().remove("param");
    })
    .unwrap();
}

// ----------------------------------------------------------------------------- the command line

#[test]
fn the_options_with_templates() {
    use super::cli::{MatricesMode, V2Args, V2ProverArgs, prove_templates_check, verify_templates_check};
    use super::prover::Cheat;
    let s = Path::new("/elsewhere/shape");
    verify_templates_check(MatricesMode::Auto, None).unwrap();
    verify_templates_check(MatricesMode::Memory, None).unwrap();
    for shape in [None, Some(s)] {
        assert_eq!(verify_templates_check(MatricesMode::Stream, shape).unwrap_err(), "--matrices stream: an instance with templates has no shape record");
    }
    for m in [MatricesMode::Auto, MatricesMode::Memory] {
        assert_eq!(verify_templates_check(m, Some(s)).unwrap_err(), "--shape: an instance with templates has no shape record");
    }
    let args = V2Args { class_file: None, f_x: None, b_w: None, eps_bits: None, f_c: None, theta_split: None, reference_paths: false };
    let pa = V2ProverArgs {
        no_exact_abort: false,
        cheat: Cheat::None,
        witness: None,
        statement: None,
        s_only: false,
        s_only_residuals: None,
        theta_entry_pos: None,
        matrices: MatricesMode::Memory,
        shape: None,
    };
    prove_templates_check(&args, &pa, true).unwrap();
    let no = |args: &V2Args, pa: V2ProverArgs, lean: bool, needle: &str| refused(prove_templates_check(args, &pa, lean), needle);
    no(&args, pa.clone(), false, "is proved by the lean prover only");
    no(&args, V2ProverArgs { cheat: Cheat::Tau, ..pa.clone() }, true, "is proved by the lean prover only");
    // The S-only mode and the default read templates.
    prove_templates_check(&args, &V2ProverArgs { s_only: true, ..pa.clone() }, true).unwrap();
    prove_templates_check(&args, &V2ProverArgs { matrices: MatricesMode::Auto, ..pa.clone() }, true).unwrap();
    no(&args, V2ProverArgs { matrices: MatricesMode::Stream, ..pa.clone() }, true, "has no shape record");
    no(&args, V2ProverArgs { shape: Some(s.into()), ..pa.clone() }, true, "has no shape record");
    no(&V2Args { reference_paths: true, ..args.clone() }, pa, true, "--reference-paths");
}

// ------------------------------------------------------------------------------- 6. on GPT-2

fn env(k: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set"))
}

/// `TMPL_DESCRIPTIONS=<dir of the descriptions and their placements>`, `TMPL_OUT=<dir>`: T1 to T7 on each of the six real
/// descriptions, with its own sizes and the rounding rows and the margin block of its placements; item 1b
/// written to `<dir>/<size>.1b`, to compare with a separate implementation.
#[test]
#[ignore]
fn gpt2_the_six_descriptions_pass() {
    let (dir, out) = (PathBuf::from(env("TMPL_DESCRIPTIONS")), PathBuf::from(env("TMPL_OUT")));
    // The totals are docs/FORMAT.md §14.4's formula on docs/PROTOCOL.md §3.10's addresses (§14.4 has the one at 512 + 512).
    let sizes = [("1x1", 7_334_454u128), ("5x3", 19_609_524), ("16x16", 68_742_618), ("32x32", 134_323_659), ("512x512", 2_401_720_020), ("1021x3", 2_401_723_088)];
    for (size, total) in sizes {
        let read = |name: String| -> Value { serde_json::from_slice(&std::fs::read(dir.join(name)).unwrap()).unwrap() };
        let (d, pl) = (read(format!("{size}.json")), read(format!("{size}.placements.json")));
        let n = |p: &str| d.pointer(p).and_then(Value::as_u64).unwrap_or_else(|| panic!("{p}"));
        let block = |b: &str| Block { c_star: n(&format!("/layout/{b}/c_star")), k: n(&format!("/layout/{b}/k")) as usize, n_used: n(&format!("/layout/{b}/n_used")) };
        let layout = Layout { k: n("/layout/k") as usize, theta: block("theta"), w: block("w"), c_one: n("/layout/c_one") };
        let (m, m_ex) = (n("/structures/approx_rows"), n("/structures/exact_rows"));
        let s = typed::ceil_log2(m.max(m_ex) as u128) as usize;
        // The runs of a block's rows: one piece, or the packed run [B, B + |S|).
        let runs = |v: &Value| -> Vec<(u64, u64)> {
            if let Some(r) = v.get("packed") {
                let g = |k: &str| r[k].as_u64().unwrap();
                let rule = DyadicTril { r: g("R"), c: g("C"), d: 0, inner: Inner::Row, tau: 0, base: g("B") };
                return vec![(rule.base, rule.count().unwrap() as u64)];
            }
            let g = |i: usize| v[i].as_u64().unwrap();
            let inner = if v[4] == json!("row") { Inner::Row } else { Inner::Col };
            Piece { i0: g(0), i1: g(1), j0: g(2), j1: g(3), inner, a: g(5) as u32, base: g(6) }.runs()
        };
        let mut rounding: Vec<(u64, u64)> = pl["products"].as_array().unwrap().iter().flat_map(|p| runs(&p["rows"])).collect();
        rounding.sort_unstable();
        let (margin_rows, margin_values) = (runs(&pl["margin"]["rows"]), runs(&pl["margin"]["values"]));
        let b = Bounds { layout: &layout, s, m, m_ex, rounding: &rounding, margin_rows: &margin_rows, margin_values: &margin_values, remainder: None };
        let (ts, names, no_remainder) = format::templates_of(d["templates"].clone()).unwrap();
        let clock = std::time::Instant::now();
        tmpl::check(&ts, &names, &b).unwrap_or_else(|e| panic!("{size}: {e}"));
        let secs = clock.elapsed().as_secs_f64();
        assert!(no_remainder && ts.len() == 98);
        assert_eq!(tmpl::bound(&ts, &b), total, "{size}");
        let bytes = tmpl::enc(&ts);
        assert_eq!(bytes.len(), if size == "1x1" { 417_816 } else { 417_928 }, "{size}");
        std::fs::write(out.join(format!("{size}.1b")), &bytes).unwrap();
        println!(
            "{size}: accepted in {:.2} ms; m = {m}, m_ex = {m_ex}, n_w = {}, s = {s}, k = {}; evaluation bound {}; {} rounding runs, {} margin row runs; item 1b {} bytes",
            secs * 1e3,
            layout.w.n_used,
            layout.k,
            tmpl::bound(&ts, &b),
            rounding.len(),
            margin_rows.len(),
            bytes.len()
        );
        // The same description with one thing wrong is refused at this size too.
        let mut bad = ts.clone();
        bad.push(ts[0].clone());
        refused(tmpl::check(&bad, &names, &b), "share rows");
        let mut bad = ts.clone();
        bad[97].rows[0].addr.base = u64::MAX;
        refused(tmpl::check(&bad, &names, &b), "template 97 (");
        for i in [0, rounding.len() - 1] {
            let last = rounding[i].0 + rounding[i].1 - 1;
            let mut bad = ts.clone();
            let t = Template { axes: vec![], pair: None, rows: vec![approx(digits(last, &[]))], cols: vec![ColKind::One], entries: entries(&[(Mat::A, 0, 0, 1)]) };
            bad.push(t);
            refused(tmpl::check(&bad, &names, &b), &format!("template 98, row kind 0: its range holds a rounding row ({last})"));
        }
    }
}

/// `TMPL_PAIRS=<template instance>:<explicit instance>,…`: the loaded template instance passes every
/// check (T8 too), and its six values at random points are those of the explicit matrices of the same compile.
#[test]
#[ignore]
fn gpt2_the_six_values_are_the_explicit_ones() {
    let m = mont();
    for pair in env("TMPL_PAIRS").split(',') {
        let (t, x) = pair.split_once(':').unwrap();
        let clock = std::time::Instant::now();
        let t = format::load(Path::new(t)).unwrap().instance;
        let load_t = clock.elapsed().as_secs_f64();
        assert!(t.no_remainder && t.templates.len() == 98);
        let x = format::load(Path::new(x)).unwrap().instance;
        let load_x = clock.elapsed().as_secs_f64() - load_t;
        assert_eq!((t.m(), t.m_ex(), t.layout, t.s), (x.m(), x.m_ex(), x.layout, x.s));
        let mut secs = [0.0; 2];
        for p in 0..3u8 {
            let (alpha, beta) = (point(&m, 10 + p, t.s), point(&m, 20 + p, t.layout.k));
            let c = std::time::Instant::now();
            let mut u = eval_templates(&m, &t.layout, t.par.grids.f_c, &t.templates, &alpha, &beta).unwrap();
            for (a, b) in u.iter_mut().zip(super::prod::rounding_eval(&m, &t, &alpha, &beta)) {
                *a = m.add(*a, b);
            }
            secs[0] += c.elapsed().as_secs_f64();
            let c = std::time::Instant::now();
            let ux = super::fast::eval_matrices(&m, &x, &alpha, &beta);
            secs[1] += c.elapsed().as_secs_f64();
            assert!(u == ux, "{pair}, point {p}");
            assert!(u.iter().all(|a| *a != m.zero()));
        }
        let nnz: usize = x.matrices().iter().map(|c| c.nnz()).sum();
        println!("{pair}: the six values agree at 3 points; {nnz} explicit entries; load {load_t:.2} s against {load_x:.2} s; evaluation {:.3} s against {:.3} s", secs[0] / 3.0, secs[1] / 3.0);
    }
}

/// `TMPL_GENERATED=<instance directory>:<description>,…`: the instances the generator wrote (the whole
/// `instance.json`, at 1,024 positions too) load, with T1 to T8 and every check of v2; their templates are
/// those of the description; one evaluation of the templates' part, timed. No proof.
#[test]
#[ignore]
fn gpt2_the_generated_instances_load() {
    let m = mont();
    for pair in env("TMPL_GENERATED").split(',') {
        let (dir, d) = pair.split_once(':').unwrap();
        let clock = std::time::Instant::now();
        let l = format::load(Path::new(dir)).unwrap_or_else(|e| panic!("{dir}: {e}"));
        let load = clock.elapsed().as_secs_f64();
        let inst = l.instance;
        let d: Value = serde_json::from_slice(&std::fs::read(d).unwrap()).unwrap();
        let (ts, _, none) = format::templates_of(d["templates"].clone()).unwrap();
        assert!(inst.no_remainder && none && inst.templates == ts && ts.len() == 98, "{dir}");
        // T8 is not skipped: the weight pin has its layout table, and the templates name GPT-2's vectors.
        assert!(l.record.is_some_and(|(_, rec)| rec["layout"]["vectors"].is_array()), "{dir}");
        let named = tmpl::param_ranges(&inst.templates, &inst.template_names).len();
        assert_eq!(named, 75, "{dir}");
        let (alpha, beta) = (point(&m, 30, inst.s), point(&m, 31, inst.layout.k));
        let clock = std::time::Instant::now();
        let u = eval_templates(&m, &inst.layout, inst.par.grids.f_c, &inst.templates, &alpha, &beta).unwrap();
        let eval = clock.elapsed().as_secs_f64();
        assert!(u.iter().all(|a| *a != m.zero()));
        println!("{dir}: loaded in {load:.2} s; m = {}, m_ex = {}, s = {}, k = {}; the description's templates, {named} parameters where the weight pin has them; one evaluation {eval:.3} s", inst.m(), inst.m_ex(), inst.s, inst.layout.k);
    }
}

/// `TMPL_INSTANCE=<template instance>`, `TMPL_PROOF=<dir of proof.bin and statement.bin>`: the honest
/// proof is accepted; a verifier that evaluates one changed numerator or one changed base rejects it, and
/// so does the verifier with another claimed reply.
#[test]
#[ignore]
fn gpt2_test_7() {
    let l = format::load(Path::new(&env("TMPL_INSTANCE"))).unwrap().instance;
    let dir = PathBuf::from(env("TMPL_PROOF"));
    let st = Statement::from_bytes(&std::fs::read(dir.join("statement.bin")).unwrap()).unwrap();
    let proof = Proof::from_bytes(&std::fs::read(dir.join("proof.bin")).unwrap()).unwrap();
    verify_reading(&l, &st, &proof, l.templates.clone()).unwrap();
    let mut n = 0;
    for nu in [0, 2, 50, 97] {
        let mut num = l.templates.clone();
        let k = num[nu].entries.len() / 2;
        num[nu].entries[k].g += 1;
        let mut base = l.templates.clone();
        // The top bit of the row index: no lower digit moves.
        addresses(&mut base[nu])[0].base ^= 1 << (l.s - 1);
        for (what, ts) in [("numerator", num), ("base", base)] {
            let e = verify_reading(&l, &st, &proof, ts).err().unwrap_or_else(|| panic!("accepted: template {nu}, {what}"));
            assert!(e.starts_with(DIFFERS), "template {nu}, {what}: {e}");
            n += 1;
        }
    }
    let mut other = st.clone();
    other.reply_ids[0] ^= 1;
    let e = verify(&l, &other, &proof).unwrap_err();
    println!("accepted; {n} other descriptions rejected at the final claims; another claimed reply rejected: {e}");
}
