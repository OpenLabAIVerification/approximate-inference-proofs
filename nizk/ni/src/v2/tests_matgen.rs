//! Tests of the rows made from the templates ([`super::matgen::TmplMats`]) against the templates'
//! expansion into six matrices (`tmpl::expand`, which shares no code with it and which the tests of
//! `tests_template` and `tests_tmpl` compare with the direct sums and with the explicit exports).
//!
//! 1. [`compare`]: every method of the source against the expansion's CSRs. On the hand-built
//!    instance (`tests_tmpl`, with and without a remainder), on random templates, and on GPT-2
//!    (`#[ignore]`, the directories from the environment).
//! 2. The proof is the expansion path's, byte for byte, and is accepted; the S-only mode agrees too.
//! 3. `#[ignore]`: the speed of a pass that only reads the rows, for the three sources.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use ff::{FieldElem as Fe, FieldMont};
use rayon::prelude::*;
use transcript::Transcript;

use super::format;
use super::instance::*;
use super::lean::{self, FIn, InstIn};
use super::matgen::TmplMats;
use super::matsrc::{CmatMats, CsrMats, MatSource, RowRef};
use super::place::{DyadicTril, Inner};
use super::prover::Knobs;
use super::stream;
use super::template::*;
use super::tests_tmpl::{self, Toy, assemble_at, old_entries_at, toy};
use super::tests_v6::toy_margin;
use super::tmpl;
use super::verifier::verify;
use crate::Timings;

fn mont() -> FieldMont {
    FieldMont::new(Transcript::new(b"q", &[41; 32]).challenge_prime_p("q"))
}

fn point(m: &FieldMont, seed: u8, n: usize) -> Vec<Fe> {
    let mut tr = Transcript::new(b"matgen-point", &[seed; 32]);
    (0..n).map(|i| m.to_mont(tr.challenge_fq(&format!("p/{i}"), m.modulus()))).collect()
}

// ----------------------------------------------------------------------------- 1. row for row

/// Whether a row is the CSR's row `r`: the same positions with the same numerators, in any order.
fn same_row(row: RowRef, dict: &[i128], x: &Csr, r: usize, buf: &mut Vec<(u32, i128)>) -> Result<(), String> {
    buf.clear();
    row.try_each_int(dict, |c, v| {
        buf.push((c, v));
        Ok(())
    })?;
    buf.sort_unstable();
    let (c, v) = x.row(r);
    if row.len() != c.len() || !buf.iter().copied().eq(c.iter().copied().zip(v.iter().copied())) {
        return Err(format!("row {r}: {:?} instead of {:?}", &buf[..buf.len().min(8)], c.iter().zip(v).take(8).collect::<Vec<_>>()));
    }
    Ok(())
}

/// Every method of the source on `inst` against the CSRs `x` of its expansion. Panics at the first
/// difference; returns a summary.
fn compare(inst: &Instance, x: &[Csr; 6], what: &str) -> String {
    let src = TmplMats::new(inst).unwrap_or_else(|e| panic!("{what}: {e}"));
    let csr = CsrMats::from_matrices(x.each_ref());
    assert_eq!(src.nnz(), csr.nnz(), "{what}: nnz");
    let mut blocks = 0;
    for exact in [false, true] {
        let b = if exact { 3 } else { 0 };
        assert_eq!(src.rows(exact), x[b].rows, "{what}: rows");
        for align in [1usize, 1 << 10, 1 << 16] {
            let got = src
                .blocks(exact, align, "test", |blk| {
                    assert!(blk.r0 % align == 0 && blk.rows > 0, "{what}: a block at {} for {align}", blk.r0);
                    let (mut next, mut buf) = (blk.r0, vec![]);
                    blk.each(|r, rows| {
                        assert_eq!(r, next, "{what}: the rows of a block in order, each once");
                        next += 1;
                        for (k, row) in rows.into_iter().enumerate() {
                            same_row(row, src.dict(b + k), &x[b + k], r, &mut buf).map_err(|e| format!("{}, {e}", MATRIX_LABELS[b + k]))?;
                        }
                        Ok(())
                    })?;
                    assert_eq!(next, blk.r0 + blk.rows, "{what}: a block's rows, all");
                    Ok((blk.r0, blk.rows))
                })
                .unwrap_or_else(|e| panic!("{what}, blocks at {align}: {e}"));
            let mut next = 0;
            for (r0, rows) in &got {
                assert_eq!(*r0, next, "{what}: the blocks in order");
                next += rows;
            }
            assert_eq!(next, src.rows(exact), "{what}: every row is in a block");
            blocks += got.len();
        }
    }
    let mut tasks = 0;
    for (i, x) in x.iter().enumerate() {
        // The dictionary: the numerators of the expansion that are not the remainder's, once each.
        assert!(src.dict(i).windows(2).all(|w| w[0] < w[1]), "{what}: a sorted dictionary");
        let mut next = 0;
        src.batches(i, "test", |batch| {
            assert!(!batch.is_empty() && batch.len() <= 256);
            for t in batch {
                assert_eq!(t.r0, next, "{what}: the tasks of {} in order", MATRIX_LABELS[i]);
                next += t.rows;
                assert_eq!(t.nnz(), x.row_ptr[t.r0 + t.rows] - x.row_ptr[t.r0], "{what}: a task's entries, {}", MATRIX_LABELS[i]);
            }
            batch.par_iter().try_for_each(|t| -> Result<(), String> {
                let (mut next, mut buf) = (t.r0, vec![]);
                t.each(|r, row| {
                    assert_eq!(r, next, "{what}: the rows of a task in order, each once");
                    next += 1;
                    row.check_ix(src.dict(i).len())?;
                    same_row(row, src.dict(i), x, r, &mut buf).map_err(|e| format!("{}, {e}", MATRIX_LABELS[i]))
                })?;
                assert_eq!(next, t.r0 + t.rows, "{what}: a task's rows, all");
                Ok(())
            })?;
            tasks += batch.len();
            Ok(())
        })
        .unwrap_or_else(|e| panic!("{what}, batches: {e}"));
        assert_eq!(next, x.rows, "{what}: every row of {} is in a task", MATRIX_LABELS[i]);
    }
    let k = inst.layout.k;
    for c in [1, 3, 8, 12, 16, 18].into_iter().filter(|c| *c <= k) {
        let marks = |s: &dyn Fn(&(dyn Fn(u64) + Sync))| -> Vec<bool> {
            let v: Vec<AtomicBool> = (0..(1usize << k).div_ceil(1 << c)).map(|_| AtomicBool::new(false)).collect();
            s(&|col| v[(col >> c) as usize].store(true, Ordering::Relaxed));
            v.into_iter().map(|x| x.into_inner()).collect()
        };
        let (a, b) = (marks(&|s| src.columns(c, s).unwrap()), marks(&|s| csr.columns(c, s).unwrap()));
        if let Some(s) = (0..a.len()).find(|s| a[*s] != b[*s]) {
            panic!("{what}: the segment {s} of 2^{c} columns is marked: {}, by the CSRs: {}", a[s], b[s]);
        }
    }
    let m = mont();
    for p in 0..2u8 {
        let (alpha, beta) = (point(&m, 2 * p, inst.s), point(&m, 2 * p + 1, k));
        assert_eq!(src.eval6(&m, inst, &alpha, &beta).unwrap(), csr.eval6(&m, inst, &alpha, &beta).unwrap(), "{what}: the six values");
    }
    format!("{what}: m = {}, m_ex = {}, nnz {:?}: {blocks} blocks at alignments 1, 2^10, 2^16, {tasks} tasks, the marks and the six values equal the expansion's", inst.m(), inst.m_ex(), src.nnz())
}

/// Windows of rows that start and end anywhere, inside a run too.
fn windows(inst: &Instance, x: &[Csr; 6], rng: &mut Rng, n: usize, what: &str) {
    let src = TmplMats::new(inst).unwrap();
    for _ in 0..n {
        let exact = rng.coin();
        let b = if exact { 3 } else { 0 };
        let m = src.rows(exact) as u64;
        let r0 = rng.below(m);
        let rows = 1 + rng.below((m - r0).min(200));
        let (mut next, mut buf) = (r0 as usize, vec![]);
        src.each(exact, [0, 1, 2], r0 as usize, rows as usize, |r, three| {
            assert_eq!(r, next);
            next += 1;
            three.into_iter().enumerate().try_for_each(|(k, row)| same_row(row, src.dict(b + k), &x[b + k], r, &mut buf))
        })
        .unwrap_or_else(|e| panic!("{what}, rows {r0} + {rows}, exact = {exact}: {e}"));
        assert_eq!(next as u64, r0 + rows);
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n.max(1)
    }
    fn within(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }
    fn coin(&mut self) -> bool {
        self.below(2) == 1
    }
}

#[test]
fn the_rows_of_the_hand_built_instance_are_its_expansions() {
    let mut rng = Rng(0x243f6a8885a308d3);
    for files in [false, true] {
        let t = toy(files);
        let x = tmpl::expand(&t.inst).unwrap();
        eprintln!("{}", compare(&t.inst, &x, if files { "hand-built, with a remainder" } else { "hand-built, no remainder" }));
        windows(&t.inst, &x, &mut rng, 2000, "hand-built");
    }
}

/// An address of base 0 over some of a template's coordinates that carries nowhere and is injective,
/// with the alignment its base needs and its span; and what form it is.
fn random_shape(rng: &mut Rng, t: &Template) -> (Address, u64, u64) {
    let ext = |c: Coord| match c {
        Coord::Axis(a) => t.axes[a],
        Coord::I => t.pair.unwrap().r,
        Coord::J => t.pair.unwrap().c,
    };
    let mut axes: Vec<Coord> = (0..t.axes.len()).map(Coord::Axis).filter(|_| rng.below(4) > 0).collect();
    let (mut span, align, form);
    let mut strided = vec![];
    let packed = t.pair.is_some() && rng.below(5) < 2;
    if packed {
        let p = t.pair.unwrap();
        let rule = DyadicTril { r: p.r, c: p.c, d: p.d, inner: p.inner, tau: 0, base: 0 };
        (span, align, form) = (rule.count().unwrap() as u64, 1u64 << rule.amax().unwrap(), Form::Packed);
        strided.append(&mut axes);
    } else {
        if t.pair.is_some() {
            axes.extend([Coord::I, Coord::J].into_iter().filter(|_| rng.below(5) < 2));
        }
        for k in (1..axes.len()).rev() {
            axes.swap(k, rng.below(k as u64 + 1) as usize);
        }
        // Some axes strided, the rest digits, the lowest usually at shift 0.
        let n_st = rng.below(axes.len() as u64 + 1) as usize;
        let mut digits = vec![];
        let mut shift = if rng.below(6) == 0 { 1 } else { 0 };
        span = 1;
        for (k, c) in axes.into_iter().enumerate() {
            if k < n_st && matches!(c, Coord::Axis(_)) {
                strided.push(c);
                continue;
            }
            digits.push((c, shift));
            span += (ext(c) - 1) << shift;
            shift += (64 - (ext(c) - 1).leading_zeros() + (rng.below(4) == 0) as u32).max(1);
        }
        align = 1u64 << digits.last().map_or(0, |d| d.1);
        form = Form::Digits(digits);
    }
    let mut st: Vec<(Coord, u64)> = vec![];
    for k in (1..strided.len()).rev() {
        strided.swap(k, rng.below(k as u64 + 1) as usize);
    }
    for c in strided {
        // At least the span so far, a multiple of the alignment; often back to back.
        let stride = (span.div_ceil(align) + if rng.coin() { 0 } else { rng.below(3) }) * align;
        st.push((c, stride));
        span += stride * (ext(c) - 1);
    }
    st.sort_unstable();
    (Address { base: 0, strided: st, form }, align, span)
}

/// What a pair of a row kind and a column kind asks of the generator, for the count of the cases.
fn case_of(t: &Template, e: &LocalEntry) -> String {
    let reads = |ad: &Address| {
        let mut v: Vec<Coord> = ad.strided.iter().map(|s| s.0).collect();
        match &ad.form {
            Form::Digits(d) => v.extend(d.iter().map(|d| d.0)),
            Form::Packed => v.extend([Coord::I, Coord::J]),
        }
        v
    };
    let pair = |ad: &Address| match (&ad.form, reads(ad).contains(&Coord::I), reads(ad).contains(&Coord::J)) {
        (Form::Packed, ..) => "packed",
        (_, true, true) => "(i, j)",
        (_, true, false) => "i",
        (_, false, true) => "j",
        _ => "-",
    };
    let row = &t.rows[e.row].addr;
    let (ColKind::W(col) | ColKind::Theta(col)) = &t.cols[e.col] else { return format!("{} : one", pair(row)) };
    let own = reads(row);
    let sum = reads(col).iter().any(|c| matches!(c, Coord::Axis(_)) && !own.contains(c));
    format!("{} : {}{}", pair(row), pair(col), if sum { ", a sum over an axis" } else { "" })
}

/// A random instance: the hand-built one's descriptors, with random templates after its rows and
/// positions (some ranges across a multiple of `2^14` or `2^16` rows).
fn random_instance(rng: &mut Rng, files: bool) -> Option<Instance> {
    let old = toy_margin(false).inst;
    let mut layout = old.layout;
    layout.k = 18;
    layout.w = Block { c_star: 1, k: 17, n_used: 0 };
    let (m0, mx0, w0) = (old.m() as u64, old.m_ex() as u64, old.layout.w.n_used);
    // The next free row of each structure, the next free position of W.
    let mut free = [m0, mx0, w0];
    if rng.coin() {
        free[0] = (1 << 14) - rng.below(300);
        free[1] = (1 << rng.within(14, 16)) - rng.below(300);
    }
    let mut ts = vec![];
    for _ in 0..rng.within(1, 6) {
        let mut t = Template { axes: (0..rng.below(4)).map(|_| if rng.below(8) == 0 { rng.within(7, 40) } else { rng.within(1, 6) }).collect(), pair: None, rows: vec![], cols: vec![], entries: vec![] };
        if rng.below(4) > 0 {
            let inner = if rng.coin() { Inner::Row } else { Inner::Col };
            let (r, c) = if rng.coin() { let n = rng.within(2, 17); (n, n) } else { (rng.within(1, 9), rng.within(2, 9)) };
            let d = if r == c && rng.coin() { 0 } else { 1 - r as i64 + rng.below(r + c - 2) as i64 };
            t.pair = Some(Pair { r, c, d, inner });
        }
        while t.axes.iter().product::<u64>() > 600 {
            t.axes.pop();
        }
        let shape = |rng: &mut Rng, t: &Template| loop {
            let s = random_shape(rng, t);
            if s.2 <= 5000 {
                return s;
            }
        };
        let place = |rng: &mut Rng, next: &mut u64, (mut ad, align, span): (Address, u64, u64)| {
            let gap = if rng.coin() { 0 } else { rng.below(9) };
            ad.base = (*next + gap).next_multiple_of(align);
            *next = ad.base + span;
            ad
        };
        for _ in 0..rng.within(1, 4) {
            let shape = shape(rng, &t);
            let class = if rng.coin() { Class::Approx } else { Class::Exact };
            let addr = place(rng, &mut free[(class == Class::Exact) as usize], shape);
            t.rows.push(RowKind { class, addr });
        }
        let mut theta = 0;
        for _ in 0..rng.within(1, 5) {
            let shape = shape(rng, &t);
            let mut end = theta;
            let ad = place(rng, &mut end, shape.clone());
            if end <= layout.theta.n_used && rng.below(3) == 0 {
                theta = end;
                t.cols.push(ColKind::Theta(ad));
            } else {
                t.cols.push(ColKind::W(place(rng, &mut free[2], shape)));
            }
        }
        t.cols.push(ColKind::One);
        // Every kind has an entry; more at random.
        let (nr, nc) = (t.rows.len(), t.cols.len());
        let mats = [Mat::A, Mat::B, Mat::C];
        let mut es: BTreeMap<(Mat, usize, usize), i128> = BTreeMap::new();
        for k in 0..nr.max(nc) + rng.below(6) as usize {
            let (r, c) = if k < nr.max(nc) { (k % nr, k % nc) } else { (rng.below(nr as u64) as usize, rng.below(nc as u64) as usize) };
            let g = if rng.coin() { 1 << 10 } else { (rng.next() as i64 as i128) << rng.below(30) | 1 };
            es.insert((mats[rng.below(3) as usize], r, c), g);
        }
        t.entries = es.into_iter().map(|((mat, row, col), g)| LocalEntry { mat, row, col, g }).collect();
        ts.push(t);
    }
    if free[2] > 1 << 17 {
        return None;
    }
    let (m, m_ex) = ((free[0] + rng.below(5)) as usize, (free[1] + rng.below(5)) as usize);
    layout.w.n_used = free[2];
    let mats = files.then(|| {
        let e = old_entries_at(&old, layout.w.col(0) as u32);
        let mut rows = [m, m, m, m_ex, m_ex, m_ex].into_iter();
        e.map(|e| Csr::from_entries(rows.next().unwrap(), e).unwrap())
    });
    let mut inst = assemble_at(&old, mats, layout, (m, m_ex));
    inst.templates = ts;
    inst.no_remainder = !files;
    Some(inst)
}

/// The expansion of an instance. The loader takes pairs with `d = 0` only; for the others, which the
/// source handles too, the direct sum over the index sets (`tests_template`) with the remainder. `None`: refused
/// for another reason.
fn expansion(inst: &Instance) -> Option<[Csr; 6]> {
    match inst.assert_parameters() {
        Ok(()) => Some(tmpl::expand(inst).unwrap()),
        Err(e) if e.contains("until a circuit needs another") => {
            // What comes after that rule in the loader's order: the shapes and the carries.
            let (m, l) = (mont(), &inst.layout);
            eval_templates(&m, l, inst.par.grids.f_c, &inst.templates, &point(&m, 0, inst.s), &point(&m, 0, l.k)).ok()?;
            let mut e = super::tests_template::expand(&inst.layout, &inst.templates);
            if !inst.no_remainder {
                for (all, m) in e.iter_mut().zip(inst.matrices()) {
                    (0..m.rows).for_each(|r| all.extend(m.row(r).0.iter().zip(m.row(r).1).map(|(c, v)| (r as u32, *c, *v))));
                }
            }
            let mut rows = inst.matrices().map(|m| m.rows).into_iter();
            Some(e.map(|e| Csr::from_entries(rows.next().unwrap(), e).unwrap()))
        }
        Err(_) => None,
    }
}

#[test]
fn the_rows_of_random_templates_are_their_expansions() {
    let all: Vec<(Instance, u64, u64)> = (0..400u64)
        .into_par_iter()
        .map(|case| {
            let mut rng = Rng(0x13198a2e03707344 ^ (case + 1).wrapping_mul(0x9e3779b97f4a7c15));
            let mut tries = 0;
            let (inst, x) = loop {
                tries += 1;
                assert!(tries < 100, "case {case}: no instance is accepted");
                if let Some(inst) = random_instance(&mut rng, case % 2 == 0) {
                    if let Some(x) = expansion(&inst) {
                        break (inst, x);
                    }
                }
            };
            let what = format!("random case {case}: {:?}", inst.templates);
            compare(&inst, &x, &what);
            windows(&inst, &x, &mut rng, 30, &what);
            (inst, tries, x.iter().map(|m| m.nnz() as u64).sum())
        })
        .collect();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut forms = [0usize; 9];
    for t in all.iter().flat_map(|a| &a.0.templates) {
        t.entries.iter().for_each(|e| *seen.entry(case_of(t, e)).or_default() += 1);
        if let Some(p) = t.pair {
            forms[(p.inner == Inner::Col) as usize] += 1;
            forms[2] += (p.d < 0) as usize;
            forms[3] += (p.d > 0) as usize;
            forms[4] += (p.d == 0) as usize;
            forms[5] += (p.r != p.c) as usize;
        }
        for ad in t.rows.iter().map(|r| &r.addr) {
            forms[6] += (ad.strided.len() > 1) as usize;
            forms[7] += matches!(&ad.form, Form::Digits(d) if d.first().is_some_and(|d| d.1 > 0)) as usize;
            forms[8] += matches!(&ad.form, Form::Digits(d) if !ad.strided.is_empty() && !d.is_empty()) as usize;
        }
    }
    eprintln!(
        "random templates: {} instances of {} tried, {} entries\npairs with inner row {}, inner col {}, d < 0 {}, d > 0 {}, d = 0 {}, R ≠ C {}; row addresses with two strides {}, with a low gap {}, with digits and strides {}",
        all.len(),
        all.iter().map(|a| a.1).sum::<u64>(),
        all.iter().map(|a| a.2).sum::<u64>(),
        forms[0],
        forms[1],
        forms[2],
        forms[3],
        forms[4],
        forms[5],
        forms[6],
        forms[7],
        forms[8]
    );
    for (k, n) in &seen {
        eprintln!("  {n:5}  {k}");
    }
    // Row: packed, (i, j), i, j or neither; column: the same or `one`; with and without a sum over an axis.
    assert_eq!(seen.len(), 5 * 11, "every case came");
    assert!(seen.values().all(|n| *n >= 5) && forms.iter().all(|n| *n > 50), "{forms:?}");
}

/// Matrices of more than one task: the column table cuts a matrix's rows after `2^16` entries, or after
/// `2^18` rows without so many, and [`compare`] asks that the tasks hold every row once. Here every
/// kind of cut occurs: after a run, between two rows of a run (rows of different lengths), after many
/// rows without an entry, and at the end of the rows of no template.
#[test]
fn the_tasks_of_long_matrices_hold_every_row() {
    use Coord::{Axis, I, J};
    const ONE: i128 = 1 << 20;
    let old = toy_margin(false).inst;
    for files in [false, true] {
        let mut layout = old.layout;
        layout.k = 18;
        layout.w = Block { c_star: 1, k: 17, n_used: 0 };
        let (m0, mx0, w0) = (old.m() as u64, old.m_ex() as u64, old.layout.w.n_used);
        // 512·300 rows with one or two entries, twice; then 9 triangles of 128 queries, row by row and
        // summed over the keys.
        let (tri, w_t) = (128 * 129 / 2, w0.next_multiple_of(512));
        let (r1, x1) = (m0.next_multiple_of(512), mx0.next_multiple_of(64));
        let (r2, x2) = (r1 + 512 * 300, (x1 + 9 * tri).next_multiple_of(128));
        let (w_d, w_p) = (w_t + 512, (w_t + 512 + 300).next_multiple_of(128));
        let w_q = (w_p + 9 * tri).next_multiple_of(128);
        let digits = |base, d: &[(Coord, u32)]| Address { base, strided: vec![], form: Form::Digits(d.to_vec()) };
        let heads = |base| Address { base, strided: vec![(Axis(0), tri)], form: Form::Packed };
        let e = |mat, row, col| LocalEntry { mat, row, col, g: ONE + row as i128 + 7 * col as i128 };
        let long = Template {
            axes: vec![512, 300],
            pair: None,
            rows: [r1, r2].map(|b| RowKind { class: Class::Approx, addr: digits(b, &[(Axis(0), 0), (Axis(1), 9)]) }).to_vec(),
            cols: vec![ColKind::W(digits(w_t, &[(Axis(0), 0)])), ColKind::W(digits(w_d, &[(Axis(1), 0)])), ColKind::One],
            entries: vec![e(Mat::A, 0, 0), e(Mat::A, 0, 1), e(Mat::A, 1, 2), e(Mat::B, 1, 0)],
        };
        let sums = Template {
            axes: vec![9],
            pair: Some(Pair { r: 128, c: 128, d: 0, inner: Inner::Row }),
            rows: vec![RowKind { class: Class::Exact, addr: heads(x1) }, RowKind { class: Class::Exact, addr: digits(x2, &[(I, 0), (Axis(0), 7)]) }],
            cols: vec![ColKind::W(heads(w_p)), ColKind::W(digits(w_q, &[(J, 0), (Axis(0), 7)])), ColKind::One],
            entries: vec![e(Mat::A, 1, 0), e(Mat::B, 0, 1), e(Mat::B, 0, 2), e(Mat::C, 1, 1)],
        };
        layout.w.n_used = w_q + 9 * 128;
        let (m, m_ex) = ((r2 + 512 * 300 + 100_000) as usize, (x2 + 9 * 128 + 5) as usize);
        let mats = files.then(|| {
            let mut rows = [m, m, m, m_ex, m_ex, m_ex].into_iter();
            old_entries_at(&old, layout.w.col(0) as u32).map(|e| Csr::from_entries(rows.next().unwrap(), e).unwrap())
        });
        let mut inst = assemble_at(&old, mats, layout, (m, m_ex));
        inst.templates = vec![long, sums];
        inst.no_remainder = !files;
        inst.assert_parameters().unwrap();
        let what = if files { "long matrices, with a remainder" } else { "long matrices" };
        eprintln!("{}", compare(&inst, &tmpl::expand(&inst).unwrap(), what));
        let src = TmplMats::new(&inst).unwrap();
        let tasks = [0, 1, 2, 3, 4, 5].map(|i| {
            let mut n = 0;
            src.batches(i, "test", |b| {
                n += b.len();
                Ok(())
            })
            .unwrap();
            n
        });
        eprintln!("tasks per matrix: {tasks:?}");
        // C: the approximate rows have no entry there but the remainder's few; only the count of rows cuts.
        assert!([0, 1, 2, 3, 4, 5].iter().all(|i| tasks[*i] >= 2), "{what}: a matrix of one task: {tasks:?}");
    }
}

// --------------------------------------------------------------------------------- 2. proofs

fn proofs(t: &Toy, what: &str) {
    let theta = tests_tmpl::theta(t);
    let x = tmpl::expand(&t.inst).unwrap();
    for j in 0..=3 {
        let mut tm = Timings::default();
        let a = lean::prove_expanded(InstIn::Shared(&t.inst), &x, &t.st, FIn::Shared(&t.f), &theta, &Knobs::default(), &mut tm, j).unwrap();
        let b = lean::prove_templates(InstIn::Shared(&t.inst), &t.st, FIn::Shared(&t.f), &theta, &Knobs::default(), &mut tm, j).unwrap();
        assert!(a.proof.to_bytes() == b.proof.to_bytes(), "{what}, J = {j}: the proof's bytes");
        assert_eq!((a.true_s, a.max_e, a.exact_nonzero), (b.true_s, b.max_e, b.exact_nonzero), "{what}");
        verify(&t.inst, &t.st, &b.proof).unwrap();
        let r = b.matrix_report.unwrap();
        assert_eq!((r["mode"].as_str(), r["passes"].as_array().map(|p| p.len())), (Some("templates"), Some(2 + 2 * (j + 1) + 6 + 1)), "{what}: two structures per pass, six matrices, the final claims");
    }
}

#[test]
fn the_proof_is_the_expansions_byte_for_byte() {
    proofs(&toy(false), "no remainder");
    proofs(&toy(true), "with a remainder");
}

#[test]
fn a_row_that_does_not_hold_stops_both_provers_alike() {
    let mut t = toy(false);
    t.f[304] += 1; // the exact copy of the first query's sum
    let theta = tests_tmpl::theta(&t);
    let x = tmpl::expand(&t.inst).unwrap();
    let mut tm = Timings::default();
    let a = lean::prove_expanded(InstIn::Shared(&t.inst), &x, &t.st, FIn::Shared(&t.f), &theta, &Knobs::default(), &mut tm, 1).err().unwrap();
    let b = lean::prove_templates(InstIn::Shared(&t.inst), &t.st, FIn::Shared(&t.f), &theta, &Knobs::default(), &mut tm, 1).err().unwrap();
    assert_eq!(a, b);
}

/// The S-only mode on an instance directory: the same report from the templates' rows and from the
/// expansion, with the same bitmaps and residuals.
#[test]
fn the_s_only_mode_reads_templates() {
    for files in [false, true] {
        let t = toy(files);
        let dir = tests_tmpl::Dir::new(if files { "sonly-files" } else { "sonly-none" }, &t);
        dir.write_templates(&t);
        lean::set_override(Some(Some(1)));
        let run = |expand: bool| {
            let p = dir.0.join(format!("zero-{expand}"));
            let r = dir.0.join(format!("res-{expand}"));
            let mut v = super::sonly::run(&dir.0, None, None, Some(&p), Some(&r), expand).unwrap();
            v.as_object_mut().unwrap().remove("seconds");
            let read = |p: &Path| std::fs::read(p).unwrap();
            (v, read(&dir.0.join(format!("zero-{expand}.exact.bits"))), read(&dir.0.join(format!("zero-{expand}.approx.bits"))), read(&r))
        };
        let (a, b) = (run(true), run(false));
        lean::set_override(None);
        assert!(a == b, "files = {files}:\n{}\n{}", a.0, b.0);
        assert_eq!((a.0["exact_rows_nonzero"].as_u64(), a.0["true_S_within_eps"].as_bool()), (Some(0), Some(true)));
        assert_ne!(a.0["true_S"], "0");
    }
}

// ------------------------------------------------------------------------------- 3. on GPT-2

fn env(k: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set"))
}

/// `MATGEN_INSTANCES=<instance directory>,…`: [`compare`] on GPT-2.
#[test]
#[ignore]
fn gpt2_the_rows_are_the_expansions() {
    for dir in env("MATGEN_INSTANCES").split(',') {
        let inst = format::load(Path::new(dir)).unwrap().instance;
        let x = tmpl::expand(&inst).unwrap();
        println!("{}", compare(&inst, &x, dir));
        windows(&inst, &x, &mut Rng(0xa4093822299f31d0), 20_000, dir);
    }
}

/// `MATGEN_SIZES=<instance directory>,…`: the entries of a description by the counting formula, the
/// dictionaries and the tables; no row is made (docs/PROTOCOL.md §3.10's total at 512 + 512).
#[test]
#[ignore]
fn gpt2_the_sizes() {
    for dir in env("MATGEN_SIZES").split(',') {
        let inst = format::load(Path::new(dir)).unwrap().instance;
        let t = Instant::now();
        let src = TmplMats::new(&inst).unwrap();
        let s = t.elapsed().as_secs_f64();
        let nnz = src.nnz();
        println!("{dir}: {} entries {nnz:?}; dictionaries {:?}; tables {} bytes; made in {s:.4} s", nnz.iter().sum::<u64>(), (0..6).map(|i| src.dict(i).len()).collect::<Vec<_>>(), src.report()["table_bytes"]);
    }
}

/// One pass of each kind that only reads: the sum of the columns and of the coefficients' indices (a
/// CSR's numerators), so that every entry is touched and nothing else is done. Entries per second.
fn read_only<S: MatSource>(src: &S, what: &str, rounds: usize) {
    let nnz = src.nnz();
    let eat = |row: RowRef| -> u64 {
        match row {
            RowRef::Csr(c, v) => c.iter().zip(v).fold(0, |s, (c, v)| s.wrapping_add(*c as u64 ^ *v as u64)),
            RowRef::W1(b) => b.chunks_exact(5).fold(0, |s, e| s.wrapping_add(u32::from_le_bytes([e[0], e[1], e[2], e[3]]) as u64 ^ e[4] as u64)),
            RowRef::W2(b) => b.chunks_exact(6).fold(0, |s, e| s.wrapping_add(u32::from_le_bytes([e[0], e[1], e[2], e[3]]) as u64 ^ e[4] as u64)),
            RowRef::W16(b) => b.chunks_exact(20).fold(0, |s, e| s.wrapping_add(e[0] as u64 ^ e[4] as u64)),
            RowRef::Ix(c, i) => c.iter().zip(i).fold(0, |s, (c, i)| s.wrapping_add((*c ^ *i) as u64)),
        }
    };
    let sink = AtomicU64::new(0);
    for round in 0..rounds {
        let t = Instant::now();
        for exact in [false, true] {
            src.blocks(exact, 8, "read only", |b| {
                let mut s = 0u64;
                b.each(|_, rows| {
                    for r in rows {
                        s = s.wrapping_add(eat(r));
                    }
                    Ok(())
                })?;
                sink.fetch_add(s, Ordering::Relaxed);
                Ok(())
            })
            .unwrap();
        }
        let blocks = t.elapsed().as_secs_f64();
        let t = Instant::now();
        for i in 0..6 {
            src.batches(i, "read only", |tasks| {
                tasks.par_iter().try_for_each(|t| {
                    let mut s = 0u64;
                    t.each(|_, r| {
                        s = s.wrapping_add(eat(r));
                        Ok(())
                    })?;
                    sink.fetch_add(s, Ordering::Relaxed);
                    Ok(())
                })
            })
            .unwrap();
        }
        let batches = t.elapsed().as_secs_f64();
        let n = nnz.iter().sum::<u64>() as f64;
        println!("{what}, round {round}: {n} entries; blocks {blocks:.4} s = {:.3e} entries/s; batches {batches:.4} s = {:.3e} entries/s", n / blocks, n / batches);
    }
    assert_ne!(sink.into_inner(), 1);
}

/// `MATGEN_GEN=<template instance>`, `MATGEN_EXPLICIT=<explicit instance>`, `MATGEN_SHAPE=<its shape record>`:
/// the read-only passes of the three sources. `MATGEN_WHICH`: `templates`, `memory` or `stream`.
#[test]
#[ignore]
fn gpt2_the_speed_of_reading_rows() {
    let rounds = 6;
    match env("MATGEN_WHICH").as_str() {
        "templates" => {
            let inst = format::load(Path::new(&env("MATGEN_GEN"))).unwrap().instance;
            let src = TmplMats::new(&inst).unwrap();
            let t = Instant::now();
            (0..6).for_each(|i| src.batches(i, "cuts", |_| Ok(())).unwrap());
            println!("the tasks' cuts: {:.4} s", t.elapsed().as_secs_f64());
            read_only(&src, "templates", rounds);
        }
        "memory" => {
            let inst = format::load(Path::new(&env("MATGEN_EXPLICIT"))).unwrap().instance;
            read_only(&CsrMats::of(&inst), "memory", rounds);
        }
        _ => {
            let (l, sh, _) = stream::load_stream(Path::new(&env("MATGEN_EXPLICIT")), Path::new(&env("MATGEN_SHAPE"))).unwrap();
            read_only(&CmatMats::new(&sh, &l.instance).unwrap(), "stream", rounds);
        }
    }
}
