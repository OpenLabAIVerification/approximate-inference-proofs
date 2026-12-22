//! Tests of the streamed matrices (the compact canonical matrix files, the shape record, the
//! verifier's streamed evaluation; `super::stream`).
//!
//! 1. A compact file decodes to the matrix it was written from, entry for entry, at the three
//!    index widths; the shape tool's second pass gives item 1's digest as `Csr::digest` gives it
//!    and the file's plain SHA-256; the parallel pass hashes the same; the file is deterministic.
//! 2. The converter canonicalizes a compiler's file (docs/FORMAT.md §3: entries in any order within a
//!    row, duplicates, zeros) as the in-memory loader does, falls back to the loader for a file that is
//!    not in row order, and refuses what the loader refuses with the loader's message.
//! 3. The streamed evaluation of one file is `fast::eval_matrix_split`'s value.
//! 4. Every changed byte, a truncated and an extended compact file are refused (by the reader, by
//!    the pass, or by the SHA-256 the pass computes).
//! 5. Every changed byte of a shape record is refused.
//! 6. The split of `assert_parameters()`: on instances that fail one check each, the descriptor
//!    checks of a hollow copy and the frame's matrix checks give `assert_parameters()`'s verdict
//!    and message; a hollow instance is refused by `assert_parameters()` itself.
//! 7. The frame depends on the sets only (one rounding piece or two over the same rows give the
//!    same frame), and its digest binds each of its parts.
//! 8. For the lean prover: the aligned pass over the three files of a structure gives chunk `i` of each (the
//!    same rows), every row in order, and each file's SHA-256.

use std::path::{Path, PathBuf};

use bitz::typed::SPLIT_06;
use ff::{FieldElem as Fe, FieldMont};
use rug::{Integer, Rational};
use transcript::Transcript;

use super::fast;
use super::format;
use super::instance::*;
use super::oracle::ThetaPin;
use super::place::*;
use super::prod::*;
use super::stream::*;
use super::sumcheck::eq_prefix;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn fe(&mut self, m: &FieldMont) -> Fe {
        m.to_mont(((self.next() as u128) << 64 | self.next() as u128) % m.modulus())
    }
    fn fes(&mut self, m: &FieldMont, n: usize) -> Vec<Fe> {
        (0..n).map(|_| self.fe(m)).collect()
    }
}

fn mont() -> FieldMont {
    FieldMont::new(Transcript::new(b"q", &[11; 32]).challenge_prime_p("q"))
}

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("b3-tests-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A random matrix of `rows` rows (about a third of them empty, row 5 with 300 entries), columns
/// below `width`, numerators drawn from `ncoef` values of up to 90 bits (both signs).
fn random_csr(rng: &mut Rng, rows: usize, width: u64, ncoef: usize) -> Csr {
    let coefs: Vec<i128> = (0..ncoef).map(|i| ((((rng.next() >> 1) as i128) << 26) | (i as i128 + 1)) * if i % 2 == 0 { 1 } else { -1 }).collect();
    let mut e = Vec::new();
    for r in 0..rows {
        let n = if r == 5 { 300 } else if rng.below(3) == 0 { 0 } else { 1 + rng.below(4) as usize };
        for _ in 0..n {
            e.push((r as u32, rng.below(width) as u32, coefs[rng.below(ncoef as u64) as usize]));
        }
    }
    Csr::from_entries(rows, e).unwrap()
}

/// A frame that restricts nothing (both oracle blocks fully used, no product column, no rounding
/// or margin row).
fn open_frame(k: usize, m: u64, m_ex: u64) -> MatrixFrame {
    MatrixFrame {
        k,
        m,
        m_ex,
        theta: Block { c_star: 1, k: k - 2, n_used: 1 << (k - 2) },
        w: Block { c_star: 2, k: k - 2, n_used: 1 << (k - 2) },
        prod_runs: vec![],
        round_rows: vec![],
        margin: None,
    }
}

/// docs/FORMAT.md §3: the compiler's file, the entries in the order given.
fn write_sv2m(path: &Path, label: &str, rows: u64, e: &[(u32, u32, i128)]) {
    let mut out = b"SV2M".to_vec();
    out.extend_from_slice(&1u32.to_le_bytes());
    let mut lab = [0u8; 8];
    lab[..label.len()].copy_from_slice(label.as_bytes());
    out.extend_from_slice(&lab);
    out.extend_from_slice(&rows.to_le_bytes());
    out.extend_from_slice(&(e.len() as u64).to_le_bytes());
    for x in e {
        out.extend_from_slice(&x.0.to_le_bytes());
    }
    for x in e {
        out.extend_from_slice(&x.1.to_le_bytes());
    }
    for x in e {
        out.extend_from_slice(&(x.2 as u64).to_le_bytes());
    }
    for x in e {
        out.extend_from_slice(&((x.2 >> 64) as i64).to_le_bytes());
    }
    std::fs::write(path, out).unwrap();
}

#[test]
fn the_compact_file_round_trips_and_hashes_as_the_loader() {
    let mut rng = Rng(0x243f6a8885a308d3);
    let dir = tmpdir("roundtrip");
    // Small batches, so that a pass reads many of them.
    let opts = PassOpts { batch_bytes: 1 << 12, dontneed: false };
    for (ncoef, want_w) in [(10usize, 1u32), (300, 2), (70_000, 16)] {
        let (rows, width) = (140_000usize, 1u64 << 20);
        let csr = random_csr(&mut rng, rows, width, ncoef);
        let p = dir.join(format!("A-{ncoef}.cmat"));
        let h = write_csr(&p, "A", width, &csr).unwrap();
        assert_eq!(h.idx_width, want_w, "the least index width that fits {ncoef} numerators");
        assert_eq!(h.n_chunks, rows.div_ceil(1 << CHUNK_ROWS_LOG) as u64);
        let cm = Cmat::open(&p).unwrap();
        assert_eq!(cm.to_csr().unwrap(), csr, "the compact file decodes to its matrix");
        let sm = check_matrix(&cm, 0, &open_frame(20, rows as u64, 0), &opts).unwrap();
        assert_eq!(sm.digest, csr.digest("A", width), "item 1's digest, as Csr::digest");
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(sm.sha256, sha256(&bytes), "the pass hashes every byte of the file in order");
        assert_eq!((sm.max_abs, sm.nnz), (csr.max_abs(), csr.nnz() as u64));
        assert_eq!(sm.max_col, csr.cols.iter().max().map_or(0, |c| *c as usize + 1));
        let (sha, counts) = cm
            .pass_par(&opts, |ch| {
                let mut k = 0u64;
                cm.for_rows(ch, |_, e| {
                    k += e.len() as u64;
                    Ok(())
                })?;
                Ok(k)
            })
            .unwrap();
        assert_eq!(sha, sm.sha256, "the parallel pass hashes as the sequential one");
        assert_eq!(counts.iter().sum::<u64>(), csr.nnz() as u64);
        let p2 = dir.join(format!("A-{ncoef}-again.cmat"));
        write_csr(&p2, "A", width, &csr).unwrap();
        assert_eq!(std::fs::read(&p2).unwrap(), bytes, "the compact file is a function of the matrix");
        eprintln!("B3 test 1: {ncoef} numerators → idx_width {want_w}, {} entries, {} bytes ({:.2} B per entry)", csr.nnz(), bytes.len(), bytes.len() as f64 / csr.nnz() as f64);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// For the lean prover: the aligned pass over three files of the same rows hands out chunk `i` of each, the
/// same rows, and hashes each file as its own pass does.
#[test]
fn the_aligned_pass_reads_the_same_rows_of_every_file() {
    let mut rng = Rng(0x452821e638d01377);
    let dir = tmpdir("aligned");
    let opts = PassOpts { batch_bytes: 1 << 12, dontneed: false };
    let (rows, width) = (200_000usize, 1u64 << 18);
    let csrs: Vec<Csr> = (0..3).map(|i| random_csr(&mut rng, rows, width, [5, 300, 70_000][i])).collect();
    let cms: Vec<Cmat> = csrs
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let p = dir.join(format!("{}.cmat", ["A", "B", "C"][i]));
            write_csr(&p, ["A", "B", "C"][i], width, c).unwrap();
            Cmat::open(&p).unwrap()
        })
        .collect();
    let refs: Vec<&Cmat> = cms.iter().collect();
    for per_batch in [1usize, 3, 64] {
        let (shas, per_chunk) = pass_aligned(&refs, &opts, per_batch, |i, chunks| {
            assert_eq!(chunks.len(), 3);
            let mut out = Vec::new();
            for (t, ch) in chunks.iter().enumerate() {
                assert_eq!((ch.index, ch.row0), (i, (i as u64) << CHUNK_ROWS_LOG), "the same chunk of every file");
                let mut row_sums: Vec<(u64, i128)> = Vec::new();
                refs[t].for_rows(ch, |r, e| {
                    let mut s = 0i128;
                    for j in 0..e.len() {
                        s = s.wrapping_add(refs[t].value(&e, j)?.wrapping_mul(e.col(j) as i128 + 1));
                    }
                    row_sums.push((r, s));
                    Ok(())
                })?;
                out.push(row_sums);
            }
            Ok(out)
        })
        .unwrap();
        for t in 0..3 {
            assert_eq!(shas[t], sha256(&std::fs::read(&cms[t].path).unwrap()), "file {t} hashed in order");
            let got: Vec<(u64, i128)> = per_chunk.iter().flat_map(|c| c[t].iter().copied()).collect();
            let want: Vec<(u64, i128)> = (0..rows)
                .map(|r| {
                    let (c, v) = csrs[t].row(r);
                    (r as u64, c.iter().zip(v).fold(0i128, |s, (c, v)| s.wrapping_add(v.wrapping_mul(*c as i128 + 1))))
                })
                .collect();
            assert_eq!(got, want, "file {t}, {per_batch} chunks per batch: every row, in order");
        }
        assert_eq!(cms[0].read_chunk(2).unwrap().len() as u64, {
            let mut n = 0u64;
            cms[0].pass_seq(&opts, |ch| {
                if ch.index == 2 {
                    n = ch.bytes.len() as u64;
                }
                Ok(())
            })
            .unwrap();
            n
        });
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_converter_canonicalizes_as_the_loader_and_refuses_as_it() {
    let mut rng = Rng(0x13198a2e03707344);
    let dir = tmpdir("convert");
    let (rows, k) = (70_000u64, 18usize);
    let mut e: Vec<(u32, u32, i128)> = Vec::new();
    for r in 0..rows as u32 {
        let mut row: Vec<(u32, u32, i128)> = Vec::new();
        for _ in 0..rng.below(4) {
            let c = rng.below(1 << k) as u32;
            let v = rng.below(1 << 40) as i128 - (1 << 39);
            match rng.below(5) {
                0 => {
                    // a duplicate that sums
                    row.push((r, c, v));
                    row.push((r, c, 7));
                }
                1 => {
                    // a duplicate that cancels, and an explicit zero
                    row.push((r, c, v));
                    row.push((r, c, -v));
                    row.push((r, rng.below(1 << k) as u32, 0));
                }
                _ => row.push((r, c, v)),
            }
        }
        // any order within the row
        for i in (1..row.len()).rev() {
            row.swap(i, rng.below(i as u64 + 1) as usize);
        }
        e.extend(row);
    }
    let src = dir.join("B.bin");
    write_sv2m(&src, "B", rows, &e);
    let loader = format::read_matrix(&src, "B", rows, k).unwrap();
    let dst = dir.join("B.cmat");
    let cv = convert_matrix(&src, "B", rows, k, &dst).unwrap();
    assert!(!cv.in_memory);
    assert_eq!(Cmat::open(&dst).unwrap().to_csr().unwrap(), loader, "streamed: the loader's canonical form");
    // Not in row order: canonicalized in memory, the same matrix.
    let mut shuffled = e.clone();
    let n = shuffled.len();
    shuffled.swap(10, n - 10);
    write_sv2m(&src, "B", rows, &shuffled);
    let cv = convert_matrix(&src, "B", rows, k, &dst).unwrap();
    assert!(cv.in_memory);
    assert_eq!(Cmat::open(&dst).unwrap().to_csr().unwrap(), loader, "in memory: the same canonical form");
    // What the loader refuses, refused with its message.
    let refuse = |entries: &[(u32, u32, i128)], what: &str| {
        write_sv2m(&src, "B", rows, entries);
        let a = format::read_matrix(&src, "B", rows, k).unwrap_err();
        let b = convert_matrix(&src, "B", rows, k, &dst).unwrap_err();
        assert_eq!(a, b, "{what}");
        assert!(!dst.exists(), "{what}: no compact file is left");
        eprintln!("B3 test 2, refused as the loader refuses it ({what}): {b}");
    };
    let mut x = e.clone();
    x[n / 2].1 = 1 << k;
    refuse(&x, "a column outside the cube");
    let mut x = e.clone();
    x[n - 1].0 = rows as u32;
    refuse(&x, "a row outside the structure");
    std::fs::write(&src, b"SV2Mxxxx").unwrap();
    let a = format::read_matrix(&src, "B", rows, k).unwrap_err();
    assert_eq!(a, convert_matrix(&src, "B", rows, k, &dst).unwrap_err(), "a file that is not a matrix file");
    write_sv2m(&src, "C", rows, &e);
    assert_eq!(format::read_matrix(&src, "B", rows, k).unwrap_err(), convert_matrix(&src, "B", rows, k, &dst).unwrap_err(), "another label");
    write_sv2m(&src, "B", rows + 1, &e);
    assert_eq!(format::read_matrix(&src, "B", rows, k).unwrap_err(), convert_matrix(&src, "B", rows, k, &dst).unwrap_err(), "another row count");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_streamed_evaluation_is_the_memory_one() {
    let m = mont();
    let mut rng = Rng(0xa4093822299f31d0);
    let dir = tmpdir("eval");
    let opts = PassOpts { batch_bytes: 1 << 13, dontneed: false };
    for (case, (rows, ncoef)) in [(1usize, 3usize), (1000, 40), (70_000, 300), (200_000, 70_000)].into_iter().enumerate() {
        let k = 20usize;
        let csr = random_csr(&mut rng, rows, 1 << k, ncoef);
        let p = dir.join(format!("C-{case}.cmat"));
        write_csr(&p, "C", 1 << k, &csr).unwrap();
        let cm = Cmat::open(&p).unwrap();
        // rows_max may exceed the file's rows (the other structure is larger), and the column span
        // is at most 2^k.
        let rows_max = rows + rng.below(3000) as usize;
        let s = (usize::BITS - (rows_max.max(2) - 1).leading_zeros()) as usize;
        let col_span = (csr.cols.iter().max().map_or(0, |c| *c as usize + 1) + rng.below(100) as usize).min(1 << k);
        let (alpha, beta) = (rng.fes(&m, s), rng.fes(&m, k));
        let ea = eq_prefix(&m, &alpha, rows_max);
        let h = k / 2;
        let lo = eq_prefix(&m, &beta[..h], 1 << h);
        let hi = eq_prefix(&m, &beta[h..], col_span.div_ceil(1 << h).max(1));
        let want = fast::eval_matrix_split(&m, &csr, &ea, &lo, &hi, h as u32);
        let t = EvalTables::new(&m, &alpha, &beta, rows_max, col_span);
        let (got, sha) = eval_file(&cm, &t, &opts).unwrap();
        assert_eq!(got, want, "case {case}: the streamed value is the memory path's");
        assert_eq!(sha, sha256(&std::fs::read(&p).unwrap()));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_changed_byte_of_a_compact_file_is_refused() {
    let m = mont();
    let mut rng = Rng(0x082efa98ec4e6c89);
    let dir = tmpdir("bytes");
    let opts = PassOpts { batch_bytes: 1 << 12, dontneed: false };
    let (rows, k) = ((1usize << 16) + 300, 14usize);
    let mut e = Vec::new();
    for r in (0..rows).step_by(97) {
        for _ in 0..1 + rng.below(3) {
            e.push((r as u32, rng.below(1 << k) as u32, rng.below(9) as i128 + 1));
        }
    }
    let csr = Csr::from_entries(rows, e).unwrap();
    let p = dir.join("Aex.cmat");
    write_csr(&p, "Aex", 1 << k, &csr).unwrap();
    let good = std::fs::read(&p).unwrap();
    let sha0 = sha256(&good);
    let (alpha, beta) = (rng.fes(&m, 17), rng.fes(&m, k));
    let t = EvalTables::new(&m, &alpha, &beta, rows, 1 << k);
    let q = dir.join("bad.cmat");
    // Refused: the reader refuses the file, or the pass fails, or the pass's SHA-256 differs.
    let refused = |bytes: &[u8]| -> bool {
        std::fs::write(&q, bytes).unwrap();
        match Cmat::open(&q) {
            Err(_) => true,
            Ok(cm) => match eval_file(&cm, &t, &opts) {
                Err(_) => true,
                Ok((_, sha)) => sha != sha0,
            },
        }
    };
    assert!(!refused(&good), "the file itself passes");
    let n = good.len();
    let body_end = n - 16 * (rows.div_ceil(1 << 16) + Cmat::open(&p).unwrap().dict.len());
    let mut positions: Vec<usize> = (0..CMAT_HEADER).chain(body_end..n).collect();
    positions.extend((0..3000).map(|_| CMAT_HEADER + rng.below((body_end - CMAT_HEADER) as u64) as usize));
    for &i in &positions {
        for bit in [0u8, 7] {
            let mut b = good.clone();
            b[i] ^= 1 << bit;
            assert!(refused(&b), "a changed byte at {i} (bit {bit}) of {n} passed");
        }
    }
    for cut in [1, 16, n - CMAT_HEADER, n - 1] {
        std::fs::write(&q, &good[..n - cut]).unwrap();
        assert!(Cmat::open(&q).is_err(), "truncated by {cut} bytes");
    }
    let mut longer = good.clone();
    longer.push(0);
    std::fs::write(&q, &longer).unwrap();
    assert!(Cmat::open(&q).is_err(), "extended by a byte");
    eprintln!("B3 test 4: {} changed bytes (header, trailer, 3000 sampled body bytes; two bits each), 4 truncations and one extension refused", positions.len());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_changed_byte_of_a_shape_record_is_refused() {
    let dir = tmpdir("record");
    let mats = (0..6)
        .map(|i| RecMat {
            label: MATRIX_LABELS[i].to_string(),
            rows: 1000 + i as u64,
            nnz: 77 * i as u64,
            digest: [i as u8; 32],
            file: format!("{}.cmat", MATRIX_LABELS[i]),
            bytes: 4000 + i as u64,
            sha256: [0x40 + i as u8; 32],
            idx_width: 1,
            dict_len: 3,
            n_chunks: 1,
            source_bytes: 24 * 77 * i as u64 + 32,
        })
        .collect::<Vec<_>>();
    let rec = ShapeRecord {
        k: 14,
        width: 1 << 14,
        m: 1000,
        m_ex: 1003,
        max_abs: 1 << 90,
        max_col: 12000,
        chunk_rows_log: CHUNK_ROWS_LOG,
        frame_sha256: [9; 32],
        frame: serde_json::json!({"prod_runs": 1}),
        mats: mats.clone(),
        record_sha256: [0; 32],
        bytes: 0,
    };
    let text = rec.to_text();
    let p = dir.join(RECORD_FILE);
    std::fs::write(&p, &text).unwrap();
    let back = ShapeRecord::read(&p).unwrap();
    assert_eq!((back.mats, back.max_abs, back.frame_sha256, back.m_ex, back.bytes), (mats, rec.max_abs, rec.frame_sha256, rec.m_ex, text.len() as u64));
    let b = text.as_bytes();
    for i in 0..b.len() {
        let mut x = b.to_vec();
        x[i] ^= 1;
        std::fs::write(&p, &x).unwrap();
        assert!(ShapeRecord::read(&p).is_err(), "a changed byte at {i} of the record passed");
    }
    std::fs::write(&p, &b[..b.len() - 1]).unwrap();
    assert!(ShapeRecord::read(&p).is_err(), "the record without its last byte");
    eprintln!("B3 test 5: each of the {} bytes of a record changed, and the record cut short: refused", b.len());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A small instance with one product block (both factors in `W`) and its rounding block (rows
/// `[rows_base·2, rows_base·2 + 4)` of the approximate structure), `W` with `w_used` positions,
/// and the explicit entries `(matrix, row, column, numerator)` (matrix `0..6` in the order of
/// `MATRIX_LABELS`).
fn skel(explicit: &[(usize, u32, u32, i128)], w_used: u64, rows_base: u64) -> Instance {
    let (m, m_ex) = (64usize, 16usize);
    let mut ent: Vec<Vec<(u32, u32, i128)>> = vec![Vec::new(); 6];
    for (i, r, c, v) in explicit {
        ent[*i].push((*r, *c, *v));
    }
    let mut it = ent.into_iter().enumerate().map(|(i, e)| Csr::from_entries(if i < 3 { m } else { m_ex }, e).unwrap());
    let mut next = || it.next().unwrap();
    let approx = Structure { a: next(), b: next(), c: next() };
    let exact = Structure { a: next(), b: next(), c: next() };
    let par = RunParams { grids: Grids { f_x: 20, f_theta: 20, f_c: 10 }, b_w: 30, eps: Rational::from((Integer::from(1), Integer::from(1) << 8)), split: SPLIT_06 };
    let layout = Layout { k: 14, theta: Block { c_star: 1, k: 12, n_used: 4096 }, w: Block { c_star: 2, k: 12, n_used: w_used }, c_one: 0 };
    let pubsegs = vec![PubSegment { kind: PubKind::One, name: "1".into(), col0: 0, len: 1 }];
    let w2 = |base: u64| Placement::one(Piece::whole(2, 2, Inner::Row, 1, base));
    let pb = ProdBlock {
        m: 2,
        k: 2,
        n: 2,
        left: Factor::Committed { oracle: bitz::typed::Oracle::W, place: w2(0), support: None, param: None },
        right: Factor::Committed { oracle: bitz::typed::Oracle::W, place: w2(2), support: None, param: None },
        block: Piece::whole(2, 2, Inner::Row, 1, 6144),
    };
    let rb = RoundBlock { p: 0, rows: w2(rows_base), g: 1 << 10, bias: None, bias_param: None, out: w2(4), support: None };
    Instance::from_parts(par, layout, pubsegs, approx, exact, ThetaPin::dummy(20, SPLIT_06).unwrap()).unwrap().with_products(vec![pb], vec![rb])
}

#[test]
fn the_split_of_assert_parameters_gives_its_verdict() {
    let w = |x: u32| 8192 + x;
    let base: Vec<(usize, u32, u32, i128)> = vec![(0, 8, 0, 1024), (0, 8, w(0), 3 << 10), (1, 8, 0, 1024), (2, 8, w(1), 1024), (3, 0, w(2), 5), (4, 0, 0, 1024), (5, 0, w(3), -7), (2, 9, 4096 + 17, 1)];
    let with = |extra: (usize, u32, u32, i128)| {
        let mut v = base.clone();
        v.push(extra);
        v
    };
    let cases: Vec<(&str, Instance)> = vec![
        ("the instance itself", skel(&base, 4000, 0)),
        ("A has an entry in a rounding row", skel(&with((0, 1, w(5), 1)), 4000, 0)),
        ("C has an entry in a rounding row", skel(&with((2, 3, 0, 1)), 4000, 0)),
        ("B has an entry on a product column", skel(&with((1, 9, 12289, 1)), 4000, 0)),
        ("Bex has an entry on an unused position of W", skel(&with((4, 2, w(4050), 1)), 4000, 0)),
        ("Cex has an entry on an unused position of W (n_used = 12)", skel(&with((5, 2, w(12), 1)), 12, 0)),
        ("A has an entry outside the cube", skel(&with((0, 20, 16384, 1)), 4000, 0)),
        ("Aex has a numerator above N_X", skel(&with((3, 5, w(6), 1i128 << 97)), 4000, 0)),
        ("a descriptor check: the rounding rows past m", skel(&base, 4000, 40)),
        ("the rounding rows moved onto A's explicit row 8", skel(&base, 4000, 4)),
    ];
    let mut refused = 0;
    for (what, inst) in &cases {
        let mem = inst.assert_parameters();
        let split = inst.assert_descriptors().and_then(|_| frame_checks_on(inst));
        assert_eq!(mem, split, "{what}: the split gives assert_parameters()'s verdict and message");
        let hollow = inst.hollow_copy();
        assert!(hollow.assert_parameters().unwrap_err().contains("holds no matrices"), "{what}: a hollow instance is refused by assert_parameters()");
        assert_eq!(hollow.assert_descriptors(), inst.assert_descriptors(), "{what}: the descriptor checks on the hollow copy");
        if let Err(e) = &mem {
            refused += 1;
            eprintln!("B3 test 6, {what}: refused in both modes: {e}");
        }
    }
    assert_eq!(refused, cases.len() - 1, "every case but the first is refused");
    // Stream mode with the record of the instance itself: the last case has the same matrices and
    // descriptors that pass, but its rounding rows meet A's explicit row 8. Its frame is not the
    // record's, so the record is refused for it ("a record of another shape") although the
    // descriptor checks pass: the matrix checks are never skipped by reusing a record.
    let (base_inst, moved) = (&cases[0].1, &cases[cases.len() - 1].1);
    assert_eq!(base_inst.mat_digests, moved.mat_digests);
    assert!(moved.assert_descriptors().is_ok());
    assert_ne!(matrix_frame(moved).digest(), matrix_frame(base_inst).digest());
}

#[test]
fn the_frame_depends_on_the_sets_and_binds_each_part() {
    let inst = skel(&[(0, 8, 0, 1024)], 4000, 0);
    let fr = matrix_frame(&inst);
    assert_eq!(fr.round_rows, vec![(0, 4)]);
    assert_eq!(fr.prod_runs, vec![(12288, 4)]);
    // The same rows as two pieces (the block's two columns) are the same frame.
    let mut two = inst.clone();
    two.round[0].rows = Placement::new(vec![Piece { i0: 0, i1: 2, j0: 0, j1: 1, inner: Inner::Row, a: 1, base: 0 }, Piece { i0: 0, i1: 2, j0: 1, j1: 2, inner: Inner::Row, a: 1, base: 1 }]);
    assert_eq!(matrix_frame(&two), fr);
    assert_eq!(normalize(vec![(5, 3), (0, 2), (2, 3), (9, 0), (20, 1)]), vec![(0, 8), (20, 1)]);
    let d0 = fr.digest();
    let mut v = Vec::new();
    for change in 0..7 {
        let mut f = fr.clone();
        match change {
            0 => f.k += 1,
            1 => f.m += 1,
            2 => f.m_ex += 1,
            3 => f.w.n_used -= 1,
            4 => f.prod_runs[0].1 += 1,
            5 => f.round_rows.push((60, 1)),
            _ => f.margin = Some(MarginFrame { rows: vec![], c_r: 1, vals: vec![] }),
        }
        assert_ne!(f.digest(), d0, "change {change}");
        v.push(f.digest());
    }
    v.sort();
    v.dedup();
    assert_eq!(v.len(), 7);
}
