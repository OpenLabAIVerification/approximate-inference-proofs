//! The six matrices as
//! the lean prover (`--prover lean`, the default) reads them, behind one source ([`MatSource`]) with three
//! implementations:
//! - [`CsrMats`]: the instance's resident CSRs (`--matrices memory`,
//!   or `auto` without a shape record);
//! - [`CmatMats`]: the compact canonical files of a shape record (docs/FORMAT.md, "Changes", 2026-12-20), read in streamed passes
//!   and never held (`ni-prove --matrices stream --shape S`). The instance is then hollow: no CSR is
//!   built anywhere;
//! - [`super::matgen::TmplMats`]: an instance with templates, its rows made in every pass.
//!
//! The lean prover's five passes over the matrices are written once, against the
//! source:
//! 1. the integer pass for `S` ([`MatSource::blocks`]: a structure's three matrices row by row);
//! 2. and 3. the `J + 1` passes of the first sum-check (the same);
//! 4. the second sum-check's column table: the live segments ([`MatSource::columns`]), then each
//!    matrix's entries in batches of tasks ([`MatSource::batches`]);
//! 5. the final claims: the six `M̃_i(α, β)` ([`MatSource::eval6`]; the compact source is the
//!    streamed evaluation, `stream::eval_matrices`).
//!
//! **Every value is the same** with either source: a field sum is exact and `S` is a sum of the same
//! integers, so the order of the rows, the size of the blocks and of the batches change nothing that
//! the prover hashes or sends. What the compact source does besides:
//! - each file's numerators (34 over the six at GPT-2) are converted to `F_q` once per proof
//!   ([`dict_fe`]); a row's entries index them;
//! - every pass re-hashes every file it reads and stops the prover when a file does not hash to the
//!   shape record's SHA-256: the first full pass is the integer pass, before the transcript starts,
//!   and the later passes check again (a file changed between passes stops the prover too);
//! - the live column segments of the second sum-check are recorded during the integer pass (one more
//!   decoding of the columns already in memory), so pass 4 needs no extra read;
//! - every decoder is bounds-checked (a row's length, a chunk's bytes and entries, a dictionary
//!   index, a column used as an index): a changed file gives an error, never a panic or a write out
//!   of range;
//! - memory per pass is the pass options' (`stream::PassOpts`: about four batches per file in flight,
//!   see `stream`) plus the passes' per-block buffers.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use ff::{FieldElem as Fe, FieldMont};
use rayon::prelude::*;
use serde_json::{Value, json};

use super::fast::SegProdPoly;
use super::instance::{Csr, Instance, MATRIX_LABELS};
use super::matgen::TmplMats;
use super::stream::{self, CHUNK_ROWS_LOG, Chunk, Cmat, PassOpts, ShapeStream};
use super::sumcheck::{EqSplit, eq_prefix};
use crate::field::pow2;

const BAD_IX: &str = "a coefficient index past the file's dictionary";

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[inline(always)]
fn col_at(e: &[u8]) -> u32 {
    u32::from_le_bytes([e[0], e[1], e[2], e[3]])
}

// ----------------------------------------------------------------------------------- one row

/// One row of one matrix as a pass sees it: the CSR's columns and numerators, or a compact file's
/// entries (`u32` column, then a `u8` or `u16` index into the file's dictionary, or the `i128`), or a
/// template row's columns and indices into the matrix's dictionary.
#[derive(Clone, Copy)]
pub enum RowRef<'a> {
    Csr(&'a [u32], &'a [i128]),
    /// 5 bytes per entry: the column, a `u8` index.
    W1(&'a [u8]),
    /// 6 bytes per entry: the column, a `u16` index.
    W2(&'a [u8]),
    /// 20 bytes per entry: the column, the numerator.
    W16(&'a [u8]),
    /// The columns, and as many dictionary indices.
    Ix(&'a [u32], &'a [u32]),
}

impl<'a> RowRef<'a> {
    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            RowRef::Csr(c, _) => c.len(),
            RowRef::W1(b) => b.len() / 5,
            RowRef::W2(b) => b.len() / 6,
            RowRef::W16(b) => b.len() / 20,
            RowRef::Ix(c, _) => c.len(),
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every entry's column.
    #[inline(always)]
    pub fn each_col<F: FnMut(u32)>(&self, mut f: F) {
        match *self {
            RowRef::Csr(c, _) | RowRef::Ix(c, _) => c.iter().for_each(|x| f(*x)),
            RowRef::W1(b) => b.chunks_exact(5).for_each(|e| f(col_at(e))),
            RowRef::W2(b) => b.chunks_exact(6).for_each(|e| f(col_at(e))),
            RowRef::W16(b) => b.chunks_exact(20).for_each(|e| f(col_at(e))),
        }
    }

    /// Every entry's column and numerator (a compact row's index looked up in `dict`, the file's
    /// dictionary; an index past it is an error).
    #[inline(always)]
    pub fn try_each_int<F: FnMut(u32, i128) -> Result<(), String>>(&self, dict: &[i128], mut f: F) -> Result<(), String> {
        match *self {
            RowRef::Csr(c, v) => {
                for (x, a) in c.iter().zip(v) {
                    f(*x, *a)?;
                }
            }
            RowRef::W1(b) => {
                for e in b.chunks_exact(5) {
                    f(col_at(e), *dict.get(e[4] as usize).ok_or(BAD_IX)?)?;
                }
            }
            RowRef::W2(b) => {
                for e in b.chunks_exact(6) {
                    f(col_at(e), *dict.get(u16::from_le_bytes([e[4], e[5]]) as usize).ok_or(BAD_IX)?)?;
                }
            }
            RowRef::W16(b) => {
                for e in b.chunks_exact(20) {
                    f(col_at(e), i128::from_le_bytes(e[4..20].try_into().unwrap()))?;
                }
            }
            RowRef::Ix(c, ix) => {
                for (x, i) in c.iter().zip(ix) {
                    f(*x, *dict.get(*i as usize).ok_or(BAD_IX)?)?;
                }
            }
        }
        Ok(())
    }

    /// Every entry's column and numerator over `F_q`: the CSR's and a 16-byte row's converted entry by
    /// entry (as the reference does), a compact row's looked up in `dict` ([`dict_fe`], once per proof).
    #[inline(always)]
    pub fn try_each_fe<F: FnMut(u32, Fe)>(&self, m: &FieldMont, dict: &[Fe], mut f: F) -> Result<(), String> {
        match *self {
            RowRef::Csr(c, v) => {
                for (x, a) in c.iter().zip(v) {
                    f(*x, m.from_i128(*a));
                }
            }
            RowRef::W1(b) => {
                for e in b.chunks_exact(5) {
                    f(col_at(e), *dict.get(e[4] as usize).ok_or(BAD_IX)?);
                }
            }
            RowRef::W2(b) => {
                for e in b.chunks_exact(6) {
                    f(col_at(e), *dict.get(u16::from_le_bytes([e[4], e[5]]) as usize).ok_or(BAD_IX)?);
                }
            }
            RowRef::W16(b) => {
                for e in b.chunks_exact(20) {
                    f(col_at(e), m.from_i128(i128::from_le_bytes(e[4..20].try_into().unwrap())));
                }
            }
            RowRef::Ix(c, ix) => {
                for (x, i) in c.iter().zip(ix) {
                    f(*x, *dict.get(*i as usize).ok_or(BAD_IX)?);
                }
            }
        }
        Ok(())
    }

    /// Whether every coefficient index is inside a dictionary of `n` numerators (the counting phase
    /// of the column table: it then visits exactly the entries its writing phase writes).
    #[inline(always)]
    pub fn check_ix(&self, n: usize) -> Result<(), String> {
        let ok = match *self {
            RowRef::Csr(..) | RowRef::W16(_) => true,
            RowRef::W1(b) => b.chunks_exact(5).all(|e| (e[4] as usize) < n),
            RowRef::W2(b) => b.chunks_exact(6).all(|e| (u16::from_le_bytes([e[4], e[5]]) as usize) < n),
            RowRef::Ix(_, ix) => ix.iter().all(|i| (*i as usize) < n),
        };
        if ok { Ok(()) } else { Err(BAD_IX.into()) }
    }
}

/// A file's numerators over `F_q`, once per proof (empty for a source that converts per entry).
pub fn dict_fe(m: &FieldMont, dict: &[i128]) -> Vec<Fe> {
    dict.iter().map(|a| m.from_i128(*a)).collect()
}

// ------------------------------------------------------------------------- a compact chunk's rows

/// A row's length at `p` and where its entries start (docs/FORMAT.md, "Changes", 2026-12-20: one byte up to 254, else 255
/// and a `u32` of at least 255).
#[inline(always)]
fn row_len(b: &[u8], p: usize) -> Result<(usize, usize), &'static str> {
    match b.get(p) {
        None => Err("a row runs past its chunk"),
        Some(255) => {
            let x = b.get(p + 1..p + 5).ok_or("a row runs past its chunk")?;
            let n = u32::from_le_bytes([x[0], x[1], x[2], x[3]]) as usize;
            if n < 255 {
                return Err("a row length below 255 in the long form (not canonical)");
            }
            Ok((n, p + 5))
        }
        Some(n) => Ok((*n as usize, p + 1)),
    }
}

/// A cursor over one compact chunk, row by row.
struct Cur<'a> {
    b: &'a [u8],
    p: usize,
    seen: u64,
    w: usize,
    kind: u32,
}

impl<'a> Cur<'a> {
    fn new(cm: &Cmat, ch: &Chunk<'a>) -> Cur<'a> {
        Cur { b: ch.bytes, p: 0, seen: 0, w: cm.hdr.entry_bytes(), kind: cm.hdr.idx_width }
    }

    #[inline(always)]
    fn next(&mut self) -> Result<RowRef<'a>, &'static str> {
        let (n, q) = row_len(self.b, self.p)?;
        let end = n.checked_mul(self.w).and_then(|x| x.checked_add(q)).filter(|e| *e <= self.b.len()).ok_or("a row runs past its chunk")?;
        self.p = end;
        self.seen += n as u64;
        let e = &self.b[q..end];
        Ok(match self.kind {
            1 => RowRef::W1(e),
            2 => RowRef::W2(e),
            _ => RowRef::W16(e),
        })
    }

    fn finish(&self, ch: &Chunk) -> Result<(), &'static str> {
        if self.p != self.b.len() || self.seen != ch.nnz { Err("its rows do not use its bytes and entries exactly") } else { Ok(()) }
    }
}

fn chunk_err(cm: &Cmat, ch: &Chunk, e: &str) -> String {
    format!("stream: {}: chunk {}: {e}", cm.path.display(), ch.index)
}

// ------------------------------------------------------------------------------------- blocks

/// Consecutive rows `[r0, r0 + rows)` of one structure, its three matrices together.
pub struct Rows3<'a> {
    pub r0: usize,
    pub rows: usize,
    src: R3<'a>,
}

enum R3<'a> {
    Csr([&'a Csr; 3]),
    Cmat([&'a Cmat; 3], &'a [Chunk<'a>]),
    /// The source, and whether the structure is the exact one.
    Tmpl(&'a TmplMats<'a>, bool),
}

impl<'a> Rows3<'a> {
    pub(super) fn from_templates(t: &'a TmplMats<'a>, exact: bool, r0: usize, rows: usize) -> Rows3<'a> {
        Rows3 { r0, rows, src: R3::Tmpl(t, exact) }
    }
}

impl Rows3<'_> {
    /// The rows in order: `f(row, [A's row, B's row, C's row])`.
    #[inline]
    pub fn each<F>(&self, mut f: F) -> Result<(), String>
    where
        F: FnMut(usize, [RowRef<'_>; 3]) -> Result<(), String>,
    {
        match &self.src {
            R3::Csr(m) => {
                fn at(c: &Csr, r: usize) -> RowRef<'_> {
                    let (a, b) = c.row(r);
                    RowRef::Csr(a, b)
                }
                for r in self.r0..self.r0 + self.rows {
                    f(r, [at(m[0], r), at(m[1], r), at(m[2], r)])?;
                }
                Ok(())
            }
            R3::Tmpl(t, exact) => t.each(*exact, [0, 1, 2], self.r0, self.rows, f),
            R3::Cmat(files, chunks) => {
                let mut cur = [Cur::new(files[0], &chunks[0]), Cur::new(files[1], &chunks[1]), Cur::new(files[2], &chunks[2])];
                for t in 0..self.rows {
                    let mut rows = [RowRef::Csr(&[], &[]); 3];
                    for k in 0..3 {
                        rows[k] = cur[k].next().map_err(|e| chunk_err(files[k], &chunks[k], e))?;
                    }
                    f(self.r0 + t, rows)?;
                }
                for k in 0..3 {
                    cur[k].finish(&chunks[k]).map_err(|e| chunk_err(files[k], &chunks[k], e))?;
                }
                Ok(())
            }
        }
    }
}

/// Consecutive rows of one matrix (a task of the column table's batches).
pub struct Rows1<'a> {
    pub r0: usize,
    pub rows: usize,
    src: R1<'a>,
}

enum R1<'a> {
    Csr(&'a Csr),
    Cmat(&'a Cmat, &'a Chunk<'a>),
    /// The source, the matrix's number among the six, the rows' entries.
    Tmpl(&'a TmplMats<'a>, usize, u64),
}

impl<'a> Rows1<'a> {
    pub(super) fn from_templates(t: &'a TmplMats<'a>, i: usize, r0: usize, rows: usize, nnz: u64) -> Rows1<'a> {
        Rows1 { r0, rows, src: R1::Tmpl(t, i, nnz) }
    }
}

impl Rows1<'_> {
    /// The rows in order: `f(row, its entries)`.
    #[inline]
    pub fn each<F>(&self, mut f: F) -> Result<(), String>
    where
        F: FnMut(usize, RowRef<'_>) -> Result<(), String>,
    {
        match &self.src {
            R1::Csr(m) => {
                for r in self.r0..self.r0 + self.rows {
                    let (a, b) = m.row(r);
                    f(r, RowRef::Csr(a, b))?;
                }
                Ok(())
            }
            R1::Tmpl(t, i, _) => t.each(*i >= 3, [i % 3], self.r0, self.rows, |r, [row]| f(r, row)),
            R1::Cmat(cm, ch) => {
                let mut cur = Cur::new(cm, ch);
                for t in 0..self.rows {
                    let row = cur.next().map_err(|e| chunk_err(cm, ch, e))?;
                    f(self.r0 + t, row)?;
                }
                cur.finish(ch).map_err(|e| chunk_err(cm, ch, e))
            }
        }
    }

    /// The entries of the task (the chunk table's count, or the CSR's row pointers).
    pub fn nnz(&self) -> u64 {
        match &self.src {
            R1::Csr(m) => m.row_ptr[self.r0 + self.rows] - m.row_ptr[self.r0],
            R1::Cmat(_, ch) => ch.nnz,
            R1::Tmpl(_, _, n) => *n,
        }
    }
}

// ------------------------------------------------------------------------------------- the source

/// Where the lean prover's five passes read the six matrices.
pub trait MatSource: Sync {
    /// `"memory"` (the CSRs), `"stream"` (the compact files) or `"templates"`.
    fn mode(&self) -> &'static str;
    /// The rows of the approximate (`false`) or the exact (`true`) structure.
    fn rows(&self, exact: bool) -> usize;
    /// The entries of the six matrices `A, B, C, A^ex, B^ex, C^ex`.
    fn nnz(&self) -> [u64; 6];
    /// Matrix `i`'s numerators by index (a compact file's dictionary; empty when the rows carry
    /// their numerators).
    fn dict(&self, i: usize) -> &[i128];
    /// **Passes 1–3.** One pass over the rows of a structure, its three matrices together, in blocks
    /// of consecutive rows in parallel: every block but the last has a multiple of `align` rows (a
    /// power of two, at most `2^16`), so every block starts at a multiple of `align`. `f(block)` per
    /// block; the results in block (row) order.
    fn blocks<R, F>(&self, exact: bool, align: usize, what: &str, f: F) -> Result<Vec<R>, String>
    where
        R: Send,
        F: Fn(&Rows3<'_>) -> Result<R, String> + Sync;
    /// **Pass 4.** One pass over matrix `i`'s rows in batches of tasks (consecutive rows each, in row
    /// order): `f(tasks)` per batch, on this thread, the batches in row order. The column table puts
    /// a batch's entries into buckets in two phases (count, then write), each over the tasks in
    /// parallel.
    fn batches<F>(&self, i: usize, what: &str, f: F) -> Result<(), String>
    where
        F: FnMut(&[Rows1<'_>]) -> Result<(), String>;
    /// The column segments of `2^c` columns that hold an entry of any of the six: `set(col)` for at
    /// least one column of each such segment, and for no column of another (the live segments of
    /// the second sum-check, `fast::sc2_table`'s marks).
    fn columns(&self, c: usize, set: &(dyn Fn(u64) + Sync)) -> Result<(), String>;
    /// **Pass 5.** The six `M̃_i(α, β)` of the explicit entries, over `D_c` (`fast::eval_matrices`
    /// before the rounding blocks' closed form is added).
    fn eval6(&self, m: &FieldMont, inst: &Instance, alpha: &[Fe], beta: &[Fe]) -> Result<[Fe; 6], String>;
    /// What the source read: its passes, bytes and seconds, the files and hashes it checked.
    fn report(&self) -> Value;
}

// -------------------------------------------------------------------------------- the CSRs

/// Rows per block of [`CsrMats::blocks`] (`2^14` rows per task).
pub const CSR_BLOCK_ROWS: usize = 1 << 14;
/// Entries per batch of [`CsrMats::batches`] (`2^24`), in 256 tasks.
pub const CSR_BATCH_ENTRIES: u64 = 1 << 24;

/// The instance's resident CSRs (`--matrices memory`).
pub struct CsrMats<'a> {
    m: [&'a Csr; 6],
}

impl<'a> CsrMats<'a> {
    pub fn of(inst: &'a Instance) -> CsrMats<'a> {
        CsrMats { m: inst.matrices() }
    }

    /// Six matrices given one by one (the S-only mode's and the tests' single structures).
    pub fn from_matrices(m: [&'a Csr; 6]) -> CsrMats<'a> {
        CsrMats { m }
    }
}

impl MatSource for CsrMats<'_> {
    fn mode(&self) -> &'static str {
        "memory"
    }

    fn rows(&self, exact: bool) -> usize {
        self.m[if exact { 3 } else { 0 }].rows
    }

    fn nnz(&self) -> [u64; 6] {
        self.m.map(|c| c.nnz() as u64)
    }

    fn dict(&self, _i: usize) -> &[i128] {
        &[]
    }

    fn blocks<R, F>(&self, exact: bool, align: usize, _what: &str, f: F) -> Result<Vec<R>, String>
    where
        R: Send,
        F: Fn(&Rows3<'_>) -> Result<R, String> + Sync,
    {
        let b = if exact { 3 } else { 0 };
        let rows = self.m[b].rows;
        let l = CSR_BLOCK_ROWS.max(align.next_power_of_two());
        let mats = [self.m[b], self.m[b + 1], self.m[b + 2]];
        (0..rows.div_ceil(l))
            .into_par_iter()
            .map(|t| {
                let r0 = t * l;
                f(&Rows3 { r0, rows: l.min(rows - r0), src: R3::Csr(mats) })
            })
            .collect()
    }

    fn batches<F>(&self, i: usize, _what: &str, mut f: F) -> Result<(), String>
    where
        F: FnMut(&[Rows1<'_>]) -> Result<(), String>,
    {
        // Chunks: as many rows as hold CSR_BATCH_ENTRIES entries (at least one row), cut
        // into 256 tasks of about equal entry counts.
        let mat = self.m[i];
        let mut r_start = 0usize;
        while r_start < mat.rows {
            let p0 = mat.row_ptr[r_start];
            let r_end = mat.row_ptr.partition_point(|&p| p <= p0 + CSR_BATCH_ENTRIES).saturating_sub(1).max(r_start + 1).min(mat.rows);
            let (c0, c1) = (p0, mat.row_ptr[r_end]);
            let nnz = c1 - c0;
            if nnz > 0 {
                let tasks = 256usize.min(r_end - r_start);
                let mut bounds = vec![r_start];
                for t in 1..tasks {
                    let target = c0 + (nnz as u128 * t as u128 / tasks as u128) as u64;
                    bounds.push(mat.row_ptr.partition_point(|&p| p < target).clamp(r_start, r_end));
                }
                bounds.push(r_end);
                bounds.dedup();
                let tasks: Vec<Rows1> = bounds.windows(2).map(|x| Rows1 { r0: x[0], rows: x[1] - x[0], src: R1::Csr(mat) }).collect();
                f(&tasks)?;
            }
            r_start = r_end;
        }
        Ok(())
    }

    fn columns(&self, _c: usize, set: &(dyn Fn(u64) + Sync)) -> Result<(), String> {
        for mat in self.m {
            mat.cols.par_iter().with_min_len(1 << 14).for_each(|col| set(*col as u64));
        }
        Ok(())
    }

    fn eval6(&self, m: &FieldMont, inst: &Instance, alpha: &[Fe], beta: &[Fe]) -> Result<[Fe; 6], String> {
        // The evaluation: eq(α, ·) from two half tables, eq(β, ·) likewise.
        let ea = EqSplit::new(m, alpha, inst.m().max(inst.m_ex()));
        let k = beta.len();
        let h = k / 2;
        let lo = eq_prefix(m, &beta[..h], 1usize << h);
        let hi = eq_prefix(m, &beta[h..], inst.col_span.div_ceil(1usize << h).max(1));
        let mask = (1usize << h) - 1;
        let dc_inv = m.inv(pow2(m, inst.par.grids.f_c));
        Ok(self.m.map(|mat| {
            let s = (0..mat.rows)
                .into_par_iter()
                .with_min_len(1 << 10)
                .fold(
                    || m.zero(),
                    |acc, r| {
                        let (cols, vals) = mat.row(r);
                        if cols.is_empty() {
                            return acc;
                        }
                        let s = cols.iter().zip(vals).fold(m.zero(), |s, (c, v)| {
                            let c = *c as usize;
                            m.add(s, m.mul(m.from_i128(*v), m.mul(lo[c & mask], hi[c >> h])))
                        });
                        m.add(acc, m.mul(ea.at(m, r), s))
                    },
                )
                .reduce(|| m.zero(), |a, b| m.add(a, b));
            m.mul(s, dc_inv)
        }))
    }

    fn report(&self) -> Value {
        json!({"mode": "memory", "nnz": self.nnz(), "what": "the instance's six CSRs (the reference reading)"})
    }
}

// -------------------------------------------------------------------------- the compact files

/// One pass of the compact source, for the report.
struct PassLog {
    what: String,
    files: Vec<&'static str>,
    bytes: u64,
    seconds: f64,
}

/// The compact canonical files of a shape record, read in streamed passes
/// (`--matrices stream`). Nothing of the matrices is held but the files' headers, chunk tables and
/// dictionaries ([`ShapeStream`]) and the live-segment bitmap of the second sum-check.
pub struct CmatMats<'a> {
    sh: &'a ShapeStream,
    opts: PassOpts,
    /// The live segments of `2^seg` columns, recorded by the first pass over each structure.
    seg: usize,
    marks: Vec<AtomicU64>,
    marked: [AtomicBool; 2],
    log: Mutex<Vec<PassLog>>,
    /// Tests only: the chunks per batch of the aligned passes and of the batches (`None`: from the
    /// pass options).
    pub per_batch: Option<usize>,
}

impl<'a> CmatMats<'a> {
    /// The source for `inst` (hollow, or holding its matrices: the tests compare both sources on
    /// one instance). The record must be the instance's ([`ShapeStream::check_instance`]: its
    /// dimensions, its frame, item 1).
    pub fn new(sh: &'a ShapeStream, inst: &Instance) -> Result<CmatMats<'a>, String> {
        sh.check_instance(inst)?;
        let seg = SegProdPoly::SEG_BITS.min(inst.layout.k).max(1);
        let nseg = inst.col_span.div_ceil(1usize << seg).max(1);
        Ok(CmatMats {
            sh,
            opts: sh.opts,
            seg,
            marks: (0..nseg.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            marked: [AtomicBool::new(false), AtomicBool::new(false)],
            log: Mutex::new(vec![]),
            per_batch: None,
        })
    }

    fn check(&self, i: usize, got: &[u8; 32], what: &str) -> Result<(), String> {
        let want = &self.sh.rec.mats[i].sha256;
        if got != want {
            return Err(format!(
                "stream: the compact file {} hashes to {}…, the shape record says {}…: a changed file (found by the prover's {what}); the prover stops, no proof is written",
                self.sh.files[i].path.display(),
                &hex(got)[..16],
                &hex(want)[..16]
            ));
        }
        Ok(())
    }

    fn note(&self, what: &str, files: &[usize], t: Instant) {
        let bytes = files.iter().map(|i| self.sh.files[*i].file_len).sum();
        self.log.lock().unwrap().push(PassLog { what: what.to_string(), files: files.iter().map(|i| MATRIX_LABELS[*i]).collect(), bytes, seconds: t.elapsed().as_secs_f64() });
    }

    /// Chunks per batch: as many as the pass options' batch holds of the largest file's average
    /// chunk, and at least four per thread (so that the batch keeps every thread busy).
    fn chunks_per_batch(&self, files: &[&Cmat], factor: u64) -> usize {
        if let Some(p) = self.per_batch {
            return p.max(1);
        }
        let n = files.iter().map(|c| c.n_chunks()).max().unwrap_or(0).max(1);
        let avg = files.iter().map(|c| c.file_len / n as u64).max().unwrap_or(1).max(1);
        let by_bytes = (factor * self.opts.batch_bytes / avg).max(1) as usize;
        by_bytes.max(4 * rayon::current_num_threads()).min(n)
    }

    /// Record the segments of every column of a block (the first pass over its structure).
    fn mark_block(&self, blk: &Rows3) -> Result<(), String> {
        let mut bad = false;
        blk.each(|_, rows| {
            for x in rows {
                x.each_col(|c| {
                    let s = (c as usize) >> self.seg;
                    match self.marks.get(s >> 6) {
                        Some(w) => {
                            let bit = 1u64 << (s & 63);
                            if w.load(Ordering::Relaxed) & bit == 0 {
                                w.fetch_or(bit, Ordering::Relaxed);
                            }
                        }
                        None => bad = true,
                    }
                });
            }
            Ok(())
        })?;
        if bad { Err("stream: a column past the record's column span".into()) } else { Ok(()) }
    }

    /// The files' paths and their record digests (for the report).
    pub fn shape(&self) -> &ShapeStream {
        self.sh
    }

    /// An error of a pass, with where it happened: the pass, the chunk, the files. Every error a
    /// decoder can give on a changed file comes through here (or through the hash check).
    fn ctx(&self, what: &str, files: &[&Cmat], chunk: usize, e: String) -> String {
        if e.starts_with("stream: ") {
            return format!("{e} (the prover's {what}; the prover stops, no proof is written)");
        }
        let names: Vec<String> = files.iter().map(|c| c.path.display().to_string()).collect();
        format!("stream: {} at chunk {chunk}: {e} (the prover's {what}: a changed compact file; the prover stops, no proof is written)", names.join(", "))
    }
}

impl MatSource for CmatMats<'_> {
    fn mode(&self) -> &'static str {
        "stream"
    }

    fn rows(&self, exact: bool) -> usize {
        self.sh.files[if exact { 3 } else { 0 }].hdr.rows as usize
    }

    fn nnz(&self) -> [u64; 6] {
        std::array::from_fn(|i| self.sh.rec.mats[i].nnz)
    }

    fn dict(&self, i: usize) -> &[i128] {
        &self.sh.files[i].dict
    }

    fn blocks<R, F>(&self, exact: bool, align: usize, what: &str, f: F) -> Result<Vec<R>, String>
    where
        R: Send,
        F: Fn(&Rows3<'_>) -> Result<R, String> + Sync,
    {
        if !align.is_power_of_two() || align > 1usize << CHUNK_ROWS_LOG {
            return Err(format!("stream: blocks aligned to {align} rows (a power of two up to a chunk's 2^{CHUNK_ROWS_LOG})"));
        }
        let t = Instant::now();
        let b = if exact { 3 } else { 0 };
        let files = [&self.sh.files[b], &self.sh.files[b + 1], &self.sh.files[b + 2]];
        let mark = !self.marked[exact as usize].load(Ordering::Acquire);
        let pb = self.chunks_per_batch(&files, 1);
        let (dig, out) = stream::pass_aligned(&files, &self.opts, pb, |i, chunks| {
            let blk = Rows3 { r0: chunks[0].row0 as usize, rows: chunks[0].rows as usize, src: R3::Cmat(files, chunks) };
            let r = f(&blk).map_err(|e| self.ctx(what, &files, i, e))?;
            if mark {
                self.mark_block(&blk).map_err(|e| self.ctx(what, &files, i, e))?;
            }
            Ok(r)
        })?;
        for k in 0..3 {
            self.check(b + k, &dig[k], what)?;
        }
        if mark {
            self.marked[exact as usize].store(true, Ordering::Release);
        }
        self.note(what, &[b, b + 1, b + 2], t);
        Ok(out)
    }

    fn batches<F>(&self, i: usize, what: &str, mut f: F) -> Result<(), String>
    where
        F: FnMut(&[Rows1<'_>]) -> Result<(), String>,
    {
        let t = Instant::now();
        let cm = &self.sh.files[i];
        // Batches of four times the pass options' bytes: about 2^24 entries at GPT-2 (the CSR batch).
        let pb = self.chunks_per_batch(&[cm], 4);
        let dig = stream::pass_batches(cm, &self.opts, pb, |chunks| {
            let tasks: Vec<Rows1> = chunks.iter().map(|ch| Rows1 { r0: ch.row0 as usize, rows: ch.rows as usize, src: R1::Cmat(cm, ch) }).collect();
            f(&tasks).map_err(|e| self.ctx(what, &[cm], chunks.first().map_or(0, |c| c.index), e))
        })?;
        self.check(i, &dig, what)?;
        self.note(what, &[i], t);
        Ok(())
    }

    fn columns(&self, c: usize, set: &(dyn Fn(u64) + Sync)) -> Result<(), String> {
        if c < self.seg {
            // Finer than the recorded segments (tests only): one more read of the columns.
            for exact in [false, true] {
                self.blocks(exact, 1, "columns pass", |blk| {
                    blk.each(|_, rows| {
                        for x in rows {
                            x.each_col(|col| set(col as u64));
                        }
                        Ok(())
                    })
                })?;
            }
            return Ok(());
        }
        for exact in [false, true] {
            if !self.marked[exact as usize].load(Ordering::Acquire) {
                // The integer pass did not run (tests): a pass that records them.
                self.blocks(exact, 1, "columns pass", |_| Ok(()))?;
            }
        }
        // A recorded segment s of 2^seg columns is marked through its first column; at c ≥ seg the
        // caller's segment is that column's (col >> c).
        for (wi, w) in self.marks.iter().enumerate() {
            let mut x = w.load(Ordering::Relaxed);
            while x != 0 {
                let b = x.trailing_zeros() as usize;
                x &= x - 1;
                set(((wi * 64 + b) as u64) << self.seg);
            }
        }
        Ok(())
    }

    fn eval6(&self, m: &FieldMont, inst: &Instance, alpha: &[Fe], beta: &[Fe]) -> Result<[Fe; 6], String> {
        let t = Instant::now();
        let (u, _) = stream::eval_matrices(m, inst, self.sh, alpha, beta).map_err(|e| format!("the prover's final claims: {e}"))?;
        self.note("final claims (the six M̃_i(α, β), the streamed evaluation)", &[0, 1, 2, 3, 4, 5], t);
        Ok(u)
    }

    fn report(&self) -> Value {
        let log = self.log.lock().unwrap();
        json!({
            "mode": "stream",
            "nnz": self.nnz(),
            "shape": self.sh.dir.display().to_string(),
            "record_sha256": hex(&self.sh.rec.record_sha256),
            "compact_bytes": self.sh.compact_bytes(),
            "files": self.sh.rec.mats.iter().map(|r| json!({"file": r.file, "bytes": r.bytes, "sha256": hex(&r.sha256), "dict_len": r.dict_len, "idx_width": r.idx_width})).collect::<Vec<_>>(),
            "batch_bytes": self.opts.batch_bytes,
            "drop_cache": self.opts.dontneed,
            "passes": log.iter().map(|p| json!({"what": p.what, "files": p.files, "bytes": p.bytes, "seconds": p.seconds})).collect::<Vec<_>>(),
            "bytes_read": log.iter().map(|p| p.bytes).sum::<u64>(),
            "every_file_hashed_to_the_record": true,
        })
    }
}

// ------------------------------------------------------------------------------------- tests only

/// Tests only: a shape directory for an instance held in memory (the hand-built and random
/// instances of the crate tests, which have no instance directory for `ni-v2-shape`): the six compact
/// files written from its CSRs (`stream::write_csr`), and a record with its item 1, `max_abs`, the
/// largest column, the files' SHA-256 and the frame, as `stream::make_shape` writes it.
#[cfg(test)]
pub(super) fn shape_for_test(inst: &Instance, dir: &std::path::Path) -> Result<ShapeStream, String> {
    use super::stream::{RECORD_FILE, RecMat, ShapeRecord, matrix_frame, sha256, write_csr};
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let width = 1u64 << inst.layout.k;
    let mut mats = Vec::with_capacity(6);
    let mut max_col = 0usize;
    for (i, mat) in inst.matrices().iter().enumerate() {
        let label = MATRIX_LABELS[i];
        let file = format!("{label}.cmat");
        let p = dir.join(&file);
        let h = write_csr(&p, label, width, mat)?;
        let bytes = std::fs::read(&p).map_err(|e| e.to_string())?;
        if let Some(c) = mat.cols.iter().max() {
            max_col = max_col.max(*c as usize + 1);
        }
        mats.push(RecMat {
            label: label.to_string(),
            rows: mat.rows as u64,
            nnz: mat.nnz() as u64,
            digest: mat.digest(label, width),
            file,
            bytes: bytes.len() as u64,
            sha256: sha256(&bytes),
            idx_width: h.idx_width,
            dict_len: h.dict_len,
            n_chunks: h.n_chunks,
            source_bytes: 0,
        });
    }
    let fr = matrix_frame(inst);
    let rec = ShapeRecord {
        k: inst.layout.k,
        width,
        m: inst.m() as u64,
        m_ex: inst.m_ex() as u64,
        max_abs: inst.max_abs,
        max_col,
        chunk_rows_log: CHUNK_ROWS_LOG,
        frame_sha256: fr.digest(),
        frame: fr.summary(),
        mats,
        record_sha256: [0; 32],
        bytes: 0,
    };
    std::fs::write(dir.join(RECORD_FILE), rec.to_text()).map_err(|e| e.to_string())?;
    ShapeStream::open(dir)
}
