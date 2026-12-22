//! Tests of the lean prover's matrix stream: the lean prover's five passes over the matrices read
//! from a shape record's compact files ([`super::matsrc::CmatMats`]) against the same passes over
//! the instance's CSRs ([`super::matsrc::CsrMats`], the reference reading, itself checked against the
//! references by `tests_b4a`), element for element; then whole proofs with the stream against the
//! default prover: the same bytes, accepted by the memory and the stream verifier; and the stream's
//! refusals.
//!
//! The ignored test `lean_stream_stages_on_an_export` runs the element-by-element checks on an
//! instance directory with its shape record (`B4AP_EXPORT=<dir>`, `B4AP_SHAPE=<shape dir>`).

use std::path::PathBuf;

use super::cli::{MatricesMode, V2Args, V2ProverArgs, prove_matrices_check};
use super::instance::{Instance, Statement};
use super::lean;
use super::matsrc::{CmatMats, MatSource, shape_for_test};
use super::oracle::ThetaOracle;
use super::prover::{Cheat, CoreOutput, Knobs, prove_core};
use super::stream::ShapeStream;
use super::tests_v3::{Opts, toy3};
use super::verifier::{verify, verify_with};
use crate::Timings;

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("b4ap-tests-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// `(instance, statement, witness, weights, name)` of every hand-built instance (as `tests_b4a`).
fn instances() -> Vec<(Instance, Statement, Vec<i128>, Vec<i128>, String)> {
    let mut out = vec![];
    for a6 in [false, true] {
        let mut o = Opts::default();
        o.a6_rows = a6;
        let t = toy3(o);
        out.push((t.inst, t.st, t.f, t.t, format!("hand-built, a6 = {a6}")));
    }
    for (i, (inst, st, f, t)) in super::tests_v6::b4a_margin_toys().into_iter().enumerate() {
        out.push((inst, st, f, t, format!("margin block, a6 = {}", i == 1)));
    }
    for (i, (inst, st, f, t)) in super::tests_b1::b4a_attention_forms().into_iter().enumerate() {
        out.push((inst, st, f, t, format!("attention form {i}")));
    }
    out
}

/// The compact source against the CSRs on random instances of several chunks of `2^16` rows, the
/// three index widths, and three batchings.
#[test]
fn the_compact_source_equals_the_csrs_on_random_instances_of_several_chunks() {
    let d = tmpdir("random");
    let n = lean::check_random_sources(0x082efa98ec4e6c89, 6, &d);
    eprintln!("B4a′: the compact source equals the CSRs in {n} (random instance, batching) cases");
    assert_eq!(n, 18);
    let _ = std::fs::remove_dir_all(&d);
}

/// Every pass of the compact source against the CSRs, element for element, on every hand-built
/// instance (the plain one in both forms, the margin block's in both forms, the attention instance in its 40
/// forms), with the pass options' batches and with one chunk per batch.
#[test]
fn the_compact_source_equals_the_csrs_on_the_hand_built_instances() {
    let d = tmpdir("hand");
    for (k, (inst, st, f, t, name)) in instances().into_iter().enumerate() {
        let sh = shape_for_test(&inst, &d.join(format!("i{k}"))).unwrap_or_else(|e| panic!("{name}: {e}"));
        let theta = ThetaOracle::memory(&inst.theta.params, t).unwrap();
        let js: Vec<usize> = (0..=inst.s.min(3)).collect();
        for pb in [None, Some(1)] {
            let line = lean::check_sources(&inst, &sh, &st, &f, &theta, &js, k as u64 + 1, pb);
            eprintln!("B4a′ sources, {name}: {line}");
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

fn prove_stream(inst: &Instance, sh: &ShapeStream, st: &Statement, f: &[i128], t: &[i128], j: usize, knobs: &Knobs) -> Result<(CoreOutput, Instance), String> {
    let theta = ThetaOracle::memory(&inst.theta.params, t.to_vec()).unwrap();
    let mut hollow = inst.hollow_copy();
    assert!(hollow.is_hollow());
    let r = lean::prove_stream(&mut hollow, sh, st, f.to_vec(), &theta, knobs, &mut Timings::default(), j)?;
    Ok((r, hollow))
}

/// Whole proofs: the lean prover on a hollow instance with the compact files (`J = 0…3`) gives the
/// default prover's bytes; every proof is accepted by the memory verifier and by the stream
/// verifier; `S`, `max |e|`, `q`, the exact rows' report and the product digest are the same, and the
/// summary's entry counts are the CSRs'. With `--claim-s` and `--no-exact-abort` too, and the
/// exactness abort names the same row.
#[test]
fn the_streamed_lean_prover_gives_the_same_proof_bytes() {
    let d = tmpdir("proofs");
    let mut n = 0;
    for (k, (inst, st, f, t, name)) in instances().into_iter().enumerate() {
        let sh = shape_for_test(&inst, &d.join(format!("i{k}"))).unwrap();
        let theta = ThetaOracle::memory(&inst.theta.params, t.clone()).unwrap();
        lean::set_override(Some(None));
        let off = prove_core(&inst, &st, &f, &theta, &Knobs::default(), &mut Timings::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
        lean::set_override(None);
        let bytes = off.proof.to_bytes();
        for j in 0..=3 {
            let (on, hollow) = prove_stream(&inst, &sh, &st, &f, &t, j, &Knobs::default()).unwrap_or_else(|e| panic!("{name}, J = {j}: {e}"));
            assert!(on.proof.to_bytes() == bytes, "{name}, J = {j}: the proof bytes differ");
            assert_eq!((&on.true_s, &on.max_e, on.q, &on.exact_nonzero, on.product_digest), (&off.true_s, &off.max_e, off.q, &off.exact_nonzero, off.product_digest), "{name}, J = {j}");
            verify(&inst, &st, &on.proof).unwrap_or_else(|e| panic!("{name}, J = {j}, memory verifier: {e}"));
            verify_with(&hollow, &st, &on.proof, Some(&sh)).unwrap_or_else(|e| panic!("{name}, J = {j}, stream verifier: {e}"));
            let rep = on.matrix_report.as_ref().expect("the lean prover reports its source");
            assert_eq!(rep["mode"], "stream");
            let nnz: Vec<u64> = inst.matrices().iter().map(|m| m.nnz() as u64).collect();
            assert_eq!(rep["nnz"], serde_json::json!(nnz), "{name}: the entry counts of the summary");
            assert!(rep["passes"].as_array().unwrap().len() >= 6 + 2 * (j + 1).min(inst.s + 1), "{name}, J = {j}: the passes");
            n += 1;
        }
    }
    // The test knobs the lean prover keeps.
    let t3 = toy3(Opts::default());
    let sh = shape_for_test(&t3.inst, &d.join("t3")).unwrap();
    let theta = ThetaOracle::memory(&t3.inst.theta.params, t3.t.clone()).unwrap();
    let k = Knobs { claim_s: Some(rug::Integer::from(12345)), ..Knobs::default() };
    lean::set_override(Some(None));
    let a = prove_core(&t3.inst, &t3.st, &t3.f, &theta, &k, &mut Timings::default()).unwrap();
    lean::set_override(None);
    let (b, _) = prove_stream(&t3.inst, &sh, &t3.st, &t3.f, &t3.t, 1, &k).unwrap();
    assert!(a.proof.to_bytes() == b.proof.to_bytes(), "--claim-s");
    assert!(verify(&t3.inst, &t3.st, &b.proof).is_err());
    let theta_of = |t: &[i128]| ThetaOracle::memory(&t3.inst.theta.params, t.to_vec()).unwrap();
    let x = (0..t3.f.len())
        .find(|x| {
            let mut g = t3.f.clone();
            g[*x] += 1;
            lean::set_override(Some(None));
            let r = prove_core(&t3.inst, &t3.st, &g, &theta_of(&t3.t), &Knobs::default(), &mut Timings::default());
            lean::set_override(None);
            r.is_err_and(|e| e.starts_with("exactness"))
        })
        .expect("a witness position that an exact row reads");
    let mut f = t3.f.clone();
    f[x] += 1;
    lean::set_override(Some(None));
    let e1 = prove_core(&t3.inst, &t3.st, &f, &theta_of(&t3.t), &Knobs::default(), &mut Timings::default()).err().expect("an error");
    lean::set_override(None);
    let e2 = prove_stream(&t3.inst, &sh, &t3.st, &f, &t3.t, 2, &Knobs::default()).err().expect("an error");
    assert_eq!(e1, e2, "the exactness abort names the same row");
    let k = Knobs { no_exact_abort: true, ..Knobs::default() };
    lean::set_override(Some(None));
    let a = prove_core(&t3.inst, &t3.st, &f, &theta_of(&t3.t), &k, &mut Timings::default()).unwrap();
    lean::set_override(None);
    let (b, _) = prove_stream(&t3.inst, &sh, &t3.st, &f, &t3.t, 2, &k).unwrap();
    assert!(a.proof.to_bytes() == b.proof.to_bytes(), "--no-exact-abort");
    assert_eq!(a.exact_nonzero, b.exact_nonzero);
    // A test prover is refused.
    let k = Knobs { cheat: Cheat::Tau, ..Knobs::default() };
    let e = prove_stream(&t3.inst, &sh, &t3.st, &t3.f, &t3.t, 1, &k).err().expect("an error");
    assert!(e.contains("BITZ_LEAN"), "{e}");
    let _ = std::fs::remove_dir_all(&d);
    eprintln!("B4a′: {n} streamed lean proofs equal the default ones byte for byte, each accepted by the memory and the stream verifier");
}

/// The stream's refusals, each before a proof exists: a changed byte in a compact file's body (the
/// integer pass's hash), a changed header byte and a truncated file (the shape's opening), a record
/// of another shape (the record against the instance), and `--matrices stream` without
/// `BITZ_LEAN=1`, without `--shape`, with `--s-only` or `--reference-paths`, or `--shape` alone.
#[test]
fn the_stream_refuses_a_changed_file_a_foreign_record_and_a_wrong_switch() {
    let d = tmpdir("refuse");
    let t3 = toy3(Opts::default());
    let good = d.join("good");
    shape_for_test(&t3.inst, &good).unwrap();
    let copy = |name: &str| -> PathBuf {
        let p = d.join(name);
        std::fs::create_dir_all(&p).unwrap();
        for e in std::fs::read_dir(&good).unwrap() {
            let e = e.unwrap();
            std::fs::copy(e.path(), p.join(e.file_name())).unwrap();
        }
        p
    };
    // A changed byte in A's body: the shape opens, the integer pass refuses.
    let p = copy("body");
    let a = p.join("A.cmat");
    let mut b = std::fs::read(&a).unwrap();
    let at = 128 + 3;
    b[at] ^= 0x10;
    std::fs::write(&a, &b).unwrap();
    let sh = ShapeStream::open(&p).unwrap();
    let e = prove_stream(&t3.inst, &sh, &t3.st, &t3.f, &t3.t, 1, &Knobs::default()).err().expect("refused");
    assert!((e.contains("hashes to") || e.contains("chunk")) && e.contains("no proof is written"), "a changed body byte: {e}");
    // Every byte of the body of B, one bit each: refused (by a decoder or by the hash).
    let p2 = copy("bodyall");
    let bp = p2.join("B.cmat");
    let orig = std::fs::read(&bp).unwrap();
    let hdr = super::stream::CmatHeader::parse(&orig).unwrap();
    let mut refused = 0;
    for o in 128..128 + hdr.body_len as usize {
        let mut x = orig.clone();
        x[o] ^= 1 << (o % 8);
        std::fs::write(&bp, &x).unwrap();
        let sh = ShapeStream::open(&p2).unwrap();
        let cm = CmatMats::new(&sh, &t3.inst).unwrap();
        // The integer pass alone (pass 1): the prover stops there, before the transcript.
        let ints_f = t3.f.clone();
        let theta = ThetaOracle::memory(&t3.inst.theta.params, t3.t.clone()).unwrap();
        let ints = lean::IntCols::new(&t3.inst, &t3.st, &ints_f, &theta).unwrap();
        let r = lean::int_pass_src(&cm, false, &ints, t3.inst.par.grids.row_bits(), false, None);
        assert!(r.is_err(), "body byte {o} of B.cmat changed: not refused");
        refused += 1;
    }
    std::fs::write(&bp, &orig).unwrap();
    // A changed header byte (A's nnz) and a truncated file: refused when the shape is opened.
    let p = copy("header");
    let a = p.join("A.cmat");
    let mut b = std::fs::read(&a).unwrap();
    b[32] ^= 1;
    std::fs::write(&a, &b).unwrap();
    assert!(ShapeStream::open(&p).is_err(), "a changed header byte");
    let p = copy("cut");
    let a = p.join("C.cmat");
    let b = std::fs::read(&a).unwrap();
    std::fs::write(&a, &b[..b.len() - 1]).unwrap();
    assert!(ShapeStream::open(&p).is_err(), "a truncated file");
    // A record of another shape: the plain instance with its a6 rows has other matrices and another frame.
    let mut o = Opts::default();
    o.a6_rows = true;
    let other = toy3(o);
    let sh_other = shape_for_test(&other.inst, &d.join("other")).unwrap();
    let e = prove_stream(&t3.inst, &sh_other, &t3.st, &t3.f, &t3.t, 1, &Knobs::default()).err().expect("refused");
    assert!(e.contains("shape record"), "a record of another shape: {e}");
    // The switch.
    let args = V2Args { class_file: None, f_x: None, b_w: None, eps_bits: None, f_c: None, theta_split: None, reference_paths: false };
    let pa = |mode: MatricesMode, shape: Option<PathBuf>, s_only: bool| V2ProverArgs {
        no_exact_abort: false,
        cheat: Cheat::None,
        witness: None,
        statement: None,
        s_only,
        s_only_residuals: None,
        theta_entry_pos: None,
        matrices: mode,
        shape,
    };
    let dir = d.join("instdir");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("instance.json"), "{}").unwrap();
    lean::set_override(Some(None));
    let e = prove_matrices_check(&dir, &args, &pa(MatricesMode::Stream, Some(good.clone()), false)).err().expect("refused");
    assert!(e.contains("BITZ_LEAN=1"), "{e}");
    assert!(prove_matrices_check(&dir, &args, &pa(MatricesMode::Memory, None, false)).is_ok(), "the default passes with the switch off");
    lean::set_override(Some(Some(1)));
    assert!(prove_matrices_check(&dir, &args, &pa(MatricesMode::Stream, Some(good.clone()), false)).is_ok());
    assert!(prove_matrices_check(&dir, &args, &pa(MatricesMode::Stream, None, false)).is_err(), "no --shape");
    assert!(prove_matrices_check(&dir, &args, &pa(MatricesMode::Stream, Some(good.clone()), true)).is_err(), "--s-only");
    assert!(prove_matrices_check(&dir, &args, &pa(MatricesMode::Memory, Some(good.clone()), false)).is_err(), "--shape alone");
    assert!(prove_matrices_check(&dir, &V2Args { reference_paths: true, ..args.clone() }, &pa(MatricesMode::Stream, Some(good.clone()), false)).is_err(), "--reference-paths");
    assert!(prove_matrices_check(&d.join("nowhere"), &args, &pa(MatricesMode::Stream, Some(good), false)).is_err(), "not an instance directory");
    lean::set_override(None);
    let _ = std::fs::remove_dir_all(&d);
    eprintln!("B4a′: the stream's refusals: {refused} changed body bytes of B.cmat each refused by the integer pass; a changed header byte, a truncated file, a record of another shape, and the switch's five misuses refused");
}

/// The element-by-element checks of the compact source against the CSRs on an instance directory:
/// `B4AP_EXPORT=<dir>` (the directory of `instance.json`), `B4AP_SHAPE=<shape dir>` (its record, made
/// by `ni-v2-shape`), `B4AP_J=0,1,2` (default), `B4AP_BATCH=<chunks per batch>` (default: the pass
/// options').
#[test]
#[ignore]
fn lean_stream_stages_on_an_export() {
    let dir = PathBuf::from(std::env::var("B4AP_EXPORT").expect("B4AP_EXPORT=<instance directory>"));
    let shape = PathBuf::from(std::env::var("B4AP_SHAPE").expect("B4AP_SHAPE=<shape directory>"));
    let js: Vec<usize> = std::env::var("B4AP_J").unwrap_or("0,1,2".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let pb: Option<usize> = std::env::var("B4AP_BATCH").ok().map(|x| x.parse().unwrap());
    let t = std::time::Instant::now();
    let l = super::format::load(&dir).unwrap();
    let (st, f) = super::format::prover_inputs(&dir, &l, None, None).unwrap();
    let theta = super::format::theta_oracle(&dir, &l).unwrap();
    let sh = ShapeStream::open(&shape).unwrap();
    let load = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let line = lean::check_sources(&l.instance, &sh, &st, &f, &theta, &js, 7, pb);
    println!("B4AP_EXPORT {}: {line} (load {load:.1} s, checks {:.1} s)", dir.display(), t.elapsed().as_secs_f64());
    let cm = CmatMats::new(&sh, &l.instance).unwrap();
    assert_eq!(cm.nnz().to_vec(), l.instance.matrices().iter().map(|m| m.nnz() as u64).collect::<Vec<_>>(), "the record's entry counts");
}
