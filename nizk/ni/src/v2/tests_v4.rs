//! Tests of the loader's hardening (findings F1 to F5 of a review), each with a minimal test, on the hand-built instance
//! ([`super::tests_v3::toy3`]). Run them with `cargo test --release`, the build in
//! which F1's unchecked sums would wrap silently.

use super::instance::*;
use super::oracle::{parse_json_strict, unhex32};
use super::place::{Inner, Piece};
use super::prover::Knobs;
use super::tests_v3::{Opts, run3, toy3};
use super::verifier::verify;

/// F1: a public segment whose `col0 + len` passes `2^64` is refused (it wrapped to `2` and passed
/// every range test, binding nothing), and so is an oracle block whose `c_star·2^k` passes `2^64`.
#[test]
fn f1_a_segment_or_a_block_past_two_to_the_64_is_refused() {
    let mut t = toy3(Opts::default());
    t.inst.assert_parameters().unwrap();
    // The `out` segment moved to col0 = 2^64 − 1, len 3.
    let out = t.inst.pubsegs.iter().position(|s| s.kind == PubKind::Out).unwrap();
    t.inst.pubsegs[out].col0 = u64::MAX;
    t.inst.pubsegs[out].len = 3;
    let e = t.inst.assert_parameters().unwrap_err();
    assert!(e.contains("2^64"), "{e}");
    eprintln!("F1, segment: {e}");
    // used_cols, which from_parts and with_products call before any check, does not wrap either.
    assert_eq!(t.inst.used_cols(), (u64::MAX as u128 + 3).min(usize::MAX as u128) as usize);
    // An oracle block whose columns c_star·2^k + [0, 2^k) pass 2^64: with k = 9, c_star = 2^55 + 1
    // the unchecked product wrapped to the columns [512, 1024).
    let mut t = toy3(Opts::default());
    t.inst.layout.w.c_star = (1u64 << (64 - t.inst.layout.w.k)) + 1;
    let e = t.inst.assert_parameters().unwrap_err();
    assert!(e.contains("aligned subcube"), "{e}");
    eprintln!("F1, block: {e}");
    let b = t.inst.layout.w;
    assert!(b.checked_cols().is_none());
}

/// F2: a token id that no public rule reads is refused at load (docs/PROTOCOL.md §3.11).
#[test]
fn f2_a_token_id_read_by_no_rule_is_refused() {
    let t = toy3(Opts::default());
    // The rules read [0, 2) (the lookup) and [2, 4) (the selected logit): the list is covered.
    t.inst.assert_parameters().unwrap();
    // One reply id more than the selected logit's count: position 4 is read by nothing.
    let mut u = toy3(Opts::default());
    u.inst.reply_len += 1;
    let e = u.inst.assert_parameters().unwrap_err();
    assert!(e.contains("read by no public rule"), "{e}");
    eprintln!("F2, a longer reply: {e}");
    // One prompt id more than the lookup's count: a gap at position 2 (the selected logit then
    // reads [2, 4), so the gap is the last reply position; shift it to make a hole).
    let mut u = toy3(Opts::default());
    u.inst.prompt_ids.push(0);
    if let super::prod::Factor::Public { first, .. } = &mut u.inst.prod[3].right {
        *first = 3;
    }
    let e = u.inst.assert_parameters().unwrap_err();
    assert!(e.contains("token id 2 of"), "{e}");
    eprintln!("F2, a hole: {e}");
}

/// F3: a block piece with `j1 < j0` and `inner = row` used to wrap its outer extent and allocate
/// one run per outer index in `with_products` (via `used_cols`), before any check. Now it is
/// refused by `assert_parameters()`, with no allocation and no panic.
#[test]
fn f3_an_inverted_block_piece_is_refused_without_allocating() {
    let t = toy3(Opts::default());
    let mut prod = t.inst.prod.clone();
    prod[0].block = Piece { i0: 0, i1: 3, j0: 5, j1: 0, inner: Inner::Row, a: 3, base: 0 };
    assert_eq!(prod[0].block.end_u128(), None);
    let inst = t.inst.clone().with_products(prod, t.inst.round.clone());
    let e = inst.assert_parameters().unwrap_err();
    eprintln!("F3: {e}");
}

/// F4: the pin record is parsed strictly where it is used: a duplicate key and a sign inside a
/// hex pair are refused.
#[test]
fn f4_the_pin_record_is_parsed_strictly() {
    let good = "9f51bf43ac37445e3a86b9a5209f3a95274463ed0b46232eaa0ff3573497bd6e";
    unhex32(good).unwrap();
    let signed = format!("+f{}", &good[2..]);
    assert_eq!(signed.len(), 64);
    let e = unhex32(&signed).unwrap_err();
    eprintln!("F4, a sign in a hex pair: {e}");
    assert!(unhex32(&good.to_uppercase()).is_ok());
    parse_json_strict(r#"{"cm": "x", "params": {"b": 1, "k": [1, 2]}}"#).unwrap();
    let e = parse_json_strict(r#"{"cm": "x", "params": {"b": 1}, "cm": "y"}"#).unwrap_err();
    assert!(e.contains("duplicate key"), "{e}");
    let e = parse_json_strict(r#"{"params": {"b": 1, "b": 2}}"#).unwrap_err();
    assert!(e.contains("duplicate key"), "{e}");
    eprintln!("F4, a duplicate key: {e}");
}

/// F5: an instance with an `in` segment and no `in` values of its own (and no v1 public layout
/// to derive them from) is refused: `verify()` would otherwise take `in` from the statement.
#[test]
fn f5_an_in_segment_without_values_of_its_own_is_refused() {
    let t = toy3(Opts::default());
    let o = run3(&t, &Knobs::default()).unwrap();
    verify(&t.inst, &t.st, &o.proof).unwrap();
    let mut u = toy3(Opts::default());
    u.inst.in_values.clear();
    assert!(u.inst.v1_public.is_none());
    let e = u.inst.assert_parameters().unwrap_err();
    assert!(e.contains("`in`"), "{e}");
    eprintln!("F5: {e}");
    // So verify refuses before the transcript, whatever `in` the statement holds.
    let mut st = t.st.clone();
    st.public[1] += 1;
    assert!(verify(&u.inst, &st, &o.proof).is_err());
}
