//! The streamed matrices: the verifier's matrices from compact files. `H(instance)` is computed once per shape,
//! kept in a **shape record**, and the six matrices are streamed from disk for each proof, from
//! **compact canonical files**, with every verdict and every message the verifier reads unchanged.
//! The format of both files is docs/FORMAT.md, "Changes", 2026-12-20.
//!
//! **The compact canonical file** (`<label>.cmat`, magic `SV2C`): one matrix, row-major, in its
//! canonical form (the loader's: rows in order, within a row the columns strictly increasing, no
//! zero entry), each entry a `u32` column and an index into a dictionary of numerators (`u8`, or
//! `u16` past 256 distinct numerators; the numerator itself, 16 bytes, past 65,536), the rows in
//! chunks of `2^16` rows that decode independently. [`CmatWriter`] writes it, [`Cmat`] reads it,
//! [`Cmat::pass_par`] and [`Cmat::pass_seq`] are the chunked passes that re-hash every byte of the
//! file in file order while they decode. The file is a deterministic function of the canonical
//! matrix: the dictionary is in order of first appearance and its width the least that fits.
//!
//! **The shape record** (`shape.json`, [`ShapeRecord`]): for the six matrices their digests as
//! [`super::instance::Csr::digest`] computes them (item 1 of `H(instance)`), the compact files'
//! SHA-256 and sizes, the dimensions, the largest numerator and column, and the digest of the
//! **frame** ([`MatrixFrame`]): the descriptors the matrix checks of `assert_parameters()` read
//! besides the matrices (the layout, the product columns, the rounding rows, the margin block's
//! rows, values and `c_R`). The record is made once per shape by [`make_shape`] (`ni-v2-shape`),
//! which runs those matrix checks on the files while it writes them; it exists only for matrices
//! that pass them. It carries its own SHA-256 (`record_sha256`), so a changed byte refuses it.
//!
//! **Per proof** ([`load_stream`], then [`eval_matrices`] inside
//! `super::verifier::verify_with`): the descriptors are loaded without the matrices
//! ([`super::format::load_hollow`]), the descriptor checks run ([`Instance::assert_descriptors`]),
//! the record's dimensions and frame must be the instance's ([`ShapeStream::check_instance`]); then
//! `H(instance)` takes item 1 from the record, the transcript runs as in memory mode, and the six
//! `M̃_i(α, β)` are one streamed pass over the six compact files, in parallel, `eq(α, r)` and
//! `eq(β, c)` as products of two half tables. Each file is re-hashed in that pass and compared
//! with the record before its value is used: a mismatch refuses the proof there, after the
//! challenges and before the verdict: the six values are the record's matrices or the proof is refused.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;

use ff::{FieldElem as Fe, FieldMont};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};
use transcript::FrameHasher;

use super::format;
use super::instance::{Block, Csr, Instance, MATRIX_LABELS, MatrixFacts, N_X_BITS};
use super::sumcheck::eq_prefix;
use crate::field::pow2;

/// The compact file's magic, version and header size.
pub const CMAT_MAGIC: &[u8; 4] = b"SV2C";
pub const CMAT_VERSION: u32 = 1;
pub const CMAT_HEADER: usize = 128;
/// `log₂` of the rows per chunk. Chunk `i` holds the rows `[i·2^16, (i+1)·2^16)` in every file, so
/// the chunks of `A`, `B`, `C` (and of `A^ex`, `B^ex`, `C^ex`) cover the same rows.
pub const CHUNK_ROWS_LOG: u32 = 16;
/// The shape record's file name in a shape directory, and its format tag.
pub const RECORD_FILE: &str = "shape.json";
pub const RECORD_FORMAT: &str = "spain-v2-shape";
pub const RECORD_VERSION: u32 = 1;
/// The converter canonicalizes a compiler's file that is not in row order in memory (the in-memory
/// loader, 80 B per entry) only up to this many entries; above it the file is refused.
pub const IN_MEMORY_MAX_NNZ: u64 = 1 << 26;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex32(s: &str, what: &str) -> Result<[u8; 32], String> {
    if s.len() != 64 || !s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
        return Err(format!("shape record: {what} is not 64 lowercase hex digits"));
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
    }
    Ok(out)
}

/// Plain SHA-256 (`FrameHasher` with pieces only is SHA-256 of their concatenation).
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut h = FrameHasher::new();
    h.piece(bytes);
    h.finish()
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

// ------------------------------------------------------------------------------------ page cache

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

/// Drop the page cache of `[off, off + len)` of `file` (`len = 0`: to its end). The streamed
/// passes read with explicit reads into their own buffers and drop the pages behind them, so the
/// files' bytes are not counted twice (reads are explicit, not mapped).
pub fn drop_cache(file: &File, off: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // POSIX_FADV_DONTNEED = 4 on Linux. Advisory: a failure changes nothing but the cache.
        unsafe {
            posix_fadvise(file.as_raw_fd(), off as i64, len as i64, 4);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, off, len);
    }
}

/// Drop the page cache of a whole file (for cold timed runs; the file is only opened for reading).
pub fn evict(path: &Path) -> Result<u64, String> {
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let n = f.metadata().map_err(|e| e.to_string())?.len();
    drop_cache(&f, 0, 0);
    Ok(n)
}

/// How a pass reads: the batch of whole chunks read at once (default 16 MiB,
/// `SPAIN_STREAM_BATCH_MIB`), and whether the pages are dropped behind (default yes;
/// `SPAIN_STREAM_KEEP_CACHE=1` keeps them).
#[derive(Clone, Copy, Debug)]
pub struct PassOpts {
    pub batch_bytes: u64,
    pub dontneed: bool,
}

impl PassOpts {
    pub fn from_env() -> PassOpts {
        let mib = std::env::var("SPAIN_STREAM_BATCH_MIB").ok().and_then(|s| s.parse::<u64>().ok()).filter(|x| *x >= 1).unwrap_or(16);
        let keep = std::env::var("SPAIN_STREAM_KEEP_CACHE").is_ok_and(|s| s == "1");
        PassOpts { batch_bytes: mib << 20, dontneed: !keep }
    }
}

// ------------------------------------------------------------------------------- the compact file

/// The header of a compact file (128 bytes, little-endian):
///
/// | offset | field |
/// |---|---|
/// | 0 | magic `SV2C` |
/// | 4 | version `u32` = 1 |
/// | 8 | label, 8 bytes ASCII, zero-padded |
/// | 16 | `rows` `u64` · 24 `width` `u64` (`2^k`) · 32 `nnz` `u64` |
/// | 40 | `chunk_rows_log` `u32` · 44 `idx_width` `u32` (1, 2 or 16) |
/// | 48 | `dict_len` `u64` · 56 `n_chunks` `u64` · 64 `body_len` `u64` |
/// | 72 | zero to 128 |
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CmatHeader {
    pub label: String,
    pub rows: u64,
    pub width: u64,
    pub nnz: u64,
    pub chunk_rows_log: u32,
    /// The bytes of an entry's coefficient: 1 (a `u8` index), 2 (a `u16` index), 16 (the `i128`).
    pub idx_width: u32,
    pub dict_len: u64,
    pub n_chunks: u64,
    pub body_len: u64,
}

impl CmatHeader {
    pub fn to_bytes(&self) -> [u8; CMAT_HEADER] {
        let mut b = [0u8; CMAT_HEADER];
        b[0..4].copy_from_slice(CMAT_MAGIC);
        b[4..8].copy_from_slice(&CMAT_VERSION.to_le_bytes());
        b[8..8 + self.label.len()].copy_from_slice(self.label.as_bytes());
        for (o, v) in [(16, self.rows), (24, self.width), (32, self.nnz)] {
            b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        }
        b[40..44].copy_from_slice(&self.chunk_rows_log.to_le_bytes());
        b[44..48].copy_from_slice(&self.idx_width.to_le_bytes());
        for (o, v) in [(48, self.dict_len), (56, self.n_chunks), (64, self.body_len)] {
            b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        }
        b
    }

    pub fn parse(b: &[u8]) -> Result<CmatHeader, String> {
        if b.len() < CMAT_HEADER || &b[0..4] != CMAT_MAGIC || u32_at(b, 4) != CMAT_VERSION {
            return Err("not a compact matrix file (magic SV2C, version 1)".into());
        }
        let lab: Vec<u8> = b[8..16].iter().copied().take_while(|x| *x != 0).collect();
        if b[8 + lab.len()..16].iter().any(|x| *x != 0) || !lab.is_ascii() || lab.is_empty() {
            return Err("the label is not ASCII, zero-padded".into());
        }
        if b[72..CMAT_HEADER].iter().any(|x| *x != 0) {
            return Err("the header's reserved bytes are not zero".into());
        }
        let h = CmatHeader {
            label: String::from_utf8(lab).unwrap(),
            rows: u64_at(b, 16),
            width: u64_at(b, 24),
            nnz: u64_at(b, 32),
            chunk_rows_log: u32_at(b, 40),
            idx_width: u32_at(b, 44),
            dict_len: u64_at(b, 48),
            n_chunks: u64_at(b, 56),
            body_len: u64_at(b, 64),
        };
        if !matches!(h.idx_width, 1 | 2 | 16) {
            return Err(format!("idx_width {} (1, 2 or 16)", h.idx_width));
        }
        let cap = match h.idx_width {
            1 => 256,
            2 => 65536,
            _ => 0,
        };
        if h.dict_len > cap {
            return Err(format!("a dictionary of {} numerators for idx_width {}", h.dict_len, h.idx_width));
        }
        if !(1..=32).contains(&h.chunk_rows_log) || h.rows > 1u64 << 32 || h.n_chunks != h.rows.div_ceil(1u64 << h.chunk_rows_log) {
            return Err(format!("rows {} in {} chunks of 2^{}: inconsistent", h.rows, h.n_chunks, h.chunk_rows_log));
        }
        if !h.width.is_power_of_two() || h.width > 1u64 << 32 {
            return Err(format!("width {} is not a power of two up to 2^32", h.width));
        }
        Ok(h)
    }

    /// Bytes per entry: the `u32` column and the coefficient.
    pub fn entry_bytes(&self) -> usize {
        4 + self.idx_width as usize
    }

    /// The chunk table and the dictionary, after the body.
    pub fn trailer_len(&self) -> u128 {
        16 * self.n_chunks as u128 + 16 * self.dict_len as u128
    }

    /// The file's length as the header gives it.
    pub fn file_len(&self) -> u128 {
        CMAT_HEADER as u128 + self.body_len as u128 + self.trailer_len()
    }
}

/// The byte encoding of a row's length: one byte up to 254, else 255 and a `u32`.
fn put_len(out: &mut Vec<u8>, n: usize) {
    if n < 255 {
        out.push(n as u8);
    } else {
        out.push(255);
        out.extend_from_slice(&(n as u32).to_le_bytes());
    }
}

/// A row's length at `p`, and where its entries start. The escape is canonical only for 255 and up.
#[inline(always)]
fn get_len(b: &[u8], p: usize) -> Result<(usize, usize), String> {
    match b.get(p) {
        None => Err("a row runs past its chunk".into()),
        Some(255) => {
            let x = b.get(p + 1..p + 5).ok_or("a row runs past its chunk")?;
            let n = u32::from_le_bytes(x.try_into().unwrap()) as usize;
            if n < 255 {
                return Err("a row length below 255 in the long form (not canonical)".into());
            }
            Ok((n, p + 5))
        }
        Some(n) => Ok((*n as usize, p + 1)),
    }
}

/// Why a row could not be written.
#[derive(Debug)]
pub enum RowErr {
    /// More distinct numerators than the index width holds: the caller writes the file again with
    /// a wider index.
    DictFull,
    Bad(String),
}

/// Writes a compact file row by row (rows in increasing order; rows not given are empty).
pub struct CmatWriter {
    path: PathBuf,
    out: BufWriter<File>,
    label: String,
    rows: u64,
    width: u64,
    idx_width: u32,
    cap: usize,
    next_row: u64,
    body_len: u64,
    nnz: u64,
    chunk_off: Vec<u64>,
    chunk_nnz0: Vec<u64>,
    dict: Vec<i128>,
    dict_ix: HashMap<i128, u32>,
    rowbuf: Vec<u8>,
}

impl CmatWriter {
    pub fn create(path: &Path, label: &str, rows: u64, width: u64, idx_width: u32) -> Result<CmatWriter, String> {
        if label.is_empty() || label.len() > 8 || !label.is_ascii() {
            return Err(format!("label {label:?}"));
        }
        if !matches!(idx_width, 1 | 2 | 16) || rows > 1u64 << 32 || !width.is_power_of_two() {
            return Err("compact writer: bad parameters".into());
        }
        let f = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut out = BufWriter::with_capacity(8 << 20, f);
        out.write_all(&[0u8; CMAT_HEADER]).map_err(|e| e.to_string())?;
        let cap = match idx_width {
            1 => 256,
            2 => 65536,
            _ => 0,
        };
        Ok(CmatWriter {
            path: path.to_path_buf(),
            out,
            label: label.to_string(),
            rows,
            width,
            idx_width,
            cap,
            next_row: 0,
            body_len: 0,
            nnz: 0,
            chunk_off: Vec::new(),
            chunk_nnz0: Vec::new(),
            dict: Vec::new(),
            dict_ix: HashMap::new(),
            rowbuf: Vec::new(),
        })
    }

    fn start_row(&mut self) {
        if self.next_row & ((1u64 << CHUNK_ROWS_LOG) - 1) == 0 {
            self.chunk_off.push(self.body_len);
            self.chunk_nnz0.push(self.nnz);
        }
    }

    fn fill_to(&mut self, r: u64) -> Result<(), String> {
        while self.next_row < r {
            self.start_row();
            self.out.write_all(&[0u8]).map_err(|e| e.to_string())?;
            self.body_len += 1;
            self.next_row += 1;
        }
        Ok(())
    }

    /// Row `r` in canonical form: `cols` strictly increasing and below the width, `vals` nonzero.
    pub fn row(&mut self, r: u64, cols: &[u32], vals: &[i128]) -> Result<(), RowErr> {
        if r < self.next_row || r >= self.rows || cols.len() != vals.len() {
            return Err(RowErr::Bad(format!("compact writer: row {r} out of order or out of range")));
        }
        self.rowbuf.clear();
        put_len(&mut self.rowbuf, cols.len());
        for (t, (c, v)) in cols.iter().zip(vals).enumerate() {
            if *v == 0 || (t > 0 && cols[t - 1] >= *c) || *c as u64 >= self.width {
                return Err(RowErr::Bad(format!("compact writer: row {r} is not canonical")));
            }
            self.rowbuf.extend_from_slice(&c.to_le_bytes());
            match self.idx_width {
                16 => self.rowbuf.extend_from_slice(&v.to_le_bytes()),
                w => {
                    let ix = match self.dict_ix.get(v) {
                        Some(ix) => *ix,
                        None => {
                            if self.dict.len() == self.cap {
                                return Err(RowErr::DictFull);
                            }
                            self.dict.push(*v);
                            self.dict_ix.insert(*v, self.dict.len() as u32 - 1);
                            self.dict.len() as u32 - 1
                        }
                    };
                    if w == 1 {
                        self.rowbuf.push(ix as u8);
                    } else {
                        self.rowbuf.extend_from_slice(&(ix as u16).to_le_bytes());
                    }
                }
            }
        }
        self.fill_to(r).map_err(RowErr::Bad)?;
        self.start_row();
        self.out.write_all(&self.rowbuf).map_err(|e| RowErr::Bad(e.to_string()))?;
        self.body_len += self.rowbuf.len() as u64;
        self.nnz += cols.len() as u64;
        self.next_row += 1;
        Ok(())
    }

    /// The remaining rows (empty), the chunk table, the dictionary, then the header.
    pub fn finish(mut self) -> Result<CmatHeader, String> {
        self.fill_to(self.rows)?;
        let io = |e: std::io::Error| format!("{}: {e}", self.path.display());
        let mut tail = Vec::with_capacity(16 * (self.chunk_off.len() + self.dict.len()));
        for (o, n) in self.chunk_off.iter().zip(&self.chunk_nnz0) {
            tail.extend_from_slice(&o.to_le_bytes());
            tail.extend_from_slice(&n.to_le_bytes());
        }
        for v in &self.dict {
            tail.extend_from_slice(&v.to_le_bytes());
        }
        self.out.write_all(&tail).map_err(io)?;
        let h = CmatHeader {
            label: self.label.clone(),
            rows: self.rows,
            width: self.width,
            nnz: self.nnz,
            chunk_rows_log: CHUNK_ROWS_LOG,
            idx_width: self.idx_width,
            dict_len: self.dict.len() as u64,
            n_chunks: self.chunk_off.len() as u64,
            body_len: self.body_len,
        };
        let mut f = self.out.into_inner().map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        f.write_all(&h.to_bytes()).map_err(|e| e.to_string())?;
        f.flush().map_err(|e| e.to_string())?;
        Ok(h)
    }
}

/// One chunk of a compact file, as a pass hands it out.
pub struct Chunk<'a> {
    pub index: usize,
    /// The chunk's first row and its number of rows.
    pub row0: u64,
    pub rows: u64,
    /// The number of entries before the chunk, and in it.
    pub nnz0: u64,
    pub nnz: u64,
    pub bytes: &'a [u8],
}

/// The entries of one row: `len()` entries of `w` bytes each (the column, then the coefficient).
#[derive(Clone, Copy)]
pub struct Entries<'a> {
    raw: &'a [u8],
    n: usize,
    w: usize,
}

impl<'a> Entries<'a> {
    pub fn len(&self) -> usize {
        self.n
    }
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
    #[inline(always)]
    pub fn col(&self, j: usize) -> u32 {
        u32_at(self.raw, j * self.w)
    }
    /// The coefficient's bytes: an index (1 or 2 bytes) or the `i128` (16 bytes).
    #[inline(always)]
    fn coef_raw(&self, j: usize) -> &'a [u8] {
        &self.raw[j * self.w + 4..(j + 1) * self.w]
    }
}

/// A compact file opened for reading: its header, chunk table and dictionary in memory.
pub struct Cmat {
    pub path: PathBuf,
    file: File,
    pub hdr: CmatHeader,
    pub file_len: u64,
    /// Body offsets of the chunks, `n_chunks + 1` (the last is `body_len`).
    off: Vec<u64>,
    /// Entries before each chunk, `n_chunks + 1` (the last is `nnz`).
    nnz0: Vec<u64>,
    pub dict: Vec<i128>,
    head: Vec<u8>,
    tail: Vec<u8>,
}

impl Cmat {
    /// Open and check the header, the length, the chunk table and the dictionary. The body is read
    /// by the passes.
    pub fn open(path: &Path) -> Result<Cmat, String> {
        let bad = |what: String| format!("{}: {what}", path.display());
        let file = File::open(path).map_err(|e| bad(e.to_string()))?;
        let file_len = file.metadata().map_err(|e| bad(e.to_string()))?.len();
        if file_len < CMAT_HEADER as u64 {
            return Err(bad(format!("{file_len} bytes, shorter than the header (a truncated file)")));
        }
        let mut head = vec![0u8; CMAT_HEADER];
        file.read_exact_at(&mut head, 0).map_err(|e| bad(e.to_string()))?;
        let hdr = CmatHeader::parse(&head).map_err(&bad)?;
        if hdr.file_len() != file_len as u128 {
            return Err(bad(format!("{file_len} bytes, its header gives {} (a truncated or extended file)", hdr.file_len())));
        }
        let tl = hdr.trailer_len() as usize;
        let mut tail = vec![0u8; tl];
        file.read_exact_at(&mut tail, CMAT_HEADER as u64 + hdr.body_len).map_err(|e| bad(e.to_string()))?;
        let n = hdr.n_chunks as usize;
        let mut off = Vec::with_capacity(n + 1);
        let mut nnz0 = Vec::with_capacity(n + 1);
        for i in 0..n {
            off.push(u64_at(&tail, 16 * i));
            nnz0.push(u64_at(&tail, 16 * i + 8));
        }
        off.push(hdr.body_len);
        nnz0.push(hdr.nnz);
        if n == 0 && (hdr.body_len != 0 || hdr.nnz != 0) {
            return Err(bad("a body without chunks".into()));
        }
        if n > 0 && (off[0] != 0 || nnz0[0] != 0) {
            return Err(bad("the chunk table does not start at 0".into()));
        }
        if off.windows(2).any(|w| w[0] > w[1]) || nnz0.windows(2).any(|w| w[0] > w[1]) {
            return Err(bad("the chunk table is not increasing".into()));
        }
        let d0 = 16 * n;
        let dict: Vec<i128> = (0..hdr.dict_len as usize).map(|j| i128::from_le_bytes(tail[d0 + 16 * j..d0 + 16 * j + 16].try_into().unwrap())).collect();
        let mut sorted = dict.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|w| w[0] == w[1]) || sorted.contains(&0) {
            return Err(bad("the dictionary has a zero or a repeated numerator".into()));
        }
        Ok(Cmat { path: path.to_path_buf(), file, hdr, file_len, off, nnz0, dict, head, tail })
    }

    pub fn n_chunks(&self) -> usize {
        self.hdr.n_chunks as usize
    }

    /// Chunk `i` over its bytes.
    pub fn chunk<'a>(&self, i: usize, bytes: &'a [u8]) -> Chunk<'a> {
        let row0 = (i as u64) << self.hdr.chunk_rows_log;
        let rows = (1u64 << self.hdr.chunk_rows_log).min(self.hdr.rows - row0);
        Chunk { index: i, row0, rows, nnz0: self.nnz0[i], nnz: self.nnz0[i + 1] - self.nnz0[i], bytes }
    }

    /// Decode chunk `ch` row by row: `f(row, entries)`. The row lengths' encoding, the chunk's
    /// bytes and its entry count must be used exactly.
    pub fn for_rows<F>(&self, ch: &Chunk, mut f: F) -> Result<(), String>
    where
        F: FnMut(u64, Entries<'_>) -> Result<(), String>,
    {
        let w = self.hdr.entry_bytes();
        let b = ch.bytes;
        let (mut p, mut seen) = (0usize, 0u64);
        for t in 0..ch.rows {
            let (n, q) = get_len(b, p).map_err(|e| format!("{}: chunk {}: {e}", self.path.display(), ch.index))?;
            let end = n.checked_mul(w).and_then(|x| x.checked_add(q)).filter(|e| *e <= b.len()).ok_or_else(|| format!("{}: chunk {}: a row runs past its chunk", self.path.display(), ch.index))?;
            f(ch.row0 + t, Entries { raw: &b[q..end], n, w })?;
            seen += n as u64;
            p = end;
        }
        if p != b.len() || seen != ch.nnz {
            return Err(format!("{}: chunk {}: its rows do not use its bytes and entries exactly", self.path.display(), ch.index));
        }
        Ok(())
    }

    /// The numerator of entry `j`.
    #[inline(always)]
    pub fn value(&self, e: &Entries, j: usize) -> Result<i128, String> {
        let c = e.coef_raw(j);
        let ix = match self.hdr.idx_width {
            16 => return Ok(i128::from_le_bytes(c.try_into().unwrap())),
            1 => c[0] as usize,
            _ => u16::from_le_bytes(c.try_into().unwrap()) as usize,
        };
        self.dict.get(ix).copied().ok_or_else(|| format!("{}: a coefficient index past the dictionary", self.path.display()))
    }

    /// Read the body in batches of whole chunks (at most `batch_bytes`, at least one chunk; or,
    /// with `per_batch > 0`, exactly `per_batch` chunks but the last batch), in order, and hash the
    /// whole file in file order: header, body, trailer. `sink(first, count, bytes)` per batch, on
    /// this thread.
    fn read_batches_by<S>(&self, opts: &PassOpts, per_batch: usize, mut sink: S) -> Result<[u8; 32], String>
    where
        S: FnMut(usize, usize, Vec<u8>) -> Result<(), String>,
    {
        let mut h = FrameHasher::new();
        h.piece(&self.head);
        let n = self.n_chunks();
        let mut c = 0;
        while c < n {
            let start = self.off[c];
            let mut e = c + 1;
            if per_batch > 0 {
                e = (c + per_batch).min(n);
            } else {
                while e < n && self.off[e + 1] - start <= opts.batch_bytes {
                    e += 1;
                }
            }
            let len = (self.off[e] - start) as usize;
            let mut buf = vec![0u8; len];
            self.file.read_exact_at(&mut buf, CMAT_HEADER as u64 + start).map_err(|x| format!("{}: {x}", self.path.display()))?;
            h.piece(&buf);
            if opts.dontneed {
                drop_cache(&self.file, CMAT_HEADER as u64 + start, len as u64);
            }
            sink(c, e - c, buf)?;
            c = e;
        }
        h.piece(&self.tail);
        Ok(h.finish())
    }

    fn read_batches<S>(&self, opts: &PassOpts, sink: S) -> Result<[u8; 32], String>
    where
        S: FnMut(usize, usize, Vec<u8>) -> Result<(), String>,
    {
        self.read_batches_by(opts, 0, sink)
    }

    /// The bytes of chunk `i`, by one positioned read (no hash: for a prover that revisits a chunk;
    /// a pass is what re-hashes a file).
    pub fn read_chunk(&self, i: usize) -> Result<Vec<u8>, String> {
        let (a, b) = (self.off[i], self.off[i + 1]);
        let mut buf = vec![0u8; (b - a) as usize];
        self.file.read_exact_at(&mut buf, CMAT_HEADER as u64 + a).map_err(|x| format!("{}: {x}", self.path.display()))?;
        Ok(buf)
    }

    /// One pass over the chunks in order, on this thread: `f(chunk)` for each. Returns the file's
    /// SHA-256 (every byte, in file order).
    pub fn pass_seq<F>(&self, opts: &PassOpts, mut f: F) -> Result<[u8; 32], String>
    where
        F: FnMut(&Chunk) -> Result<(), String>,
    {
        self.read_batches(opts, |c0, cnt, buf| {
            let base = self.off[c0];
            for i in c0..c0 + cnt {
                f(&self.chunk(i, &buf[(self.off[i] - base) as usize..(self.off[i + 1] - base) as usize]))?;
            }
            Ok(())
        })
    }

    /// One pass over the chunks: a reader thread reads the batches in order and hashes them while
    /// the chunks of the batch before are decoded on the rayon pool, `f(chunk)` each. Returns the
    /// file's SHA-256 and the results in chunk order. The first error stops the pass.
    pub fn pass_par<R, F>(&self, opts: &PassOpts, f: F) -> Result<([u8; 32], Vec<R>), String>
    where
        R: Send,
        F: Fn(&Chunk) -> Result<R, String> + Sync,
    {
        std::thread::scope(|s| {
            let (tx, rx) = mpsc::sync_channel::<(usize, usize, Vec<u8>)>(2);
            let reader = s.spawn(move || self.read_batches(opts, |c0, cnt, buf| tx.send((c0, cnt, buf)).map_err(|_| "the pass stopped".to_string())));
            let mut out: Vec<R> = Vec::with_capacity(self.n_chunks());
            let mut err: Option<String> = None;
            {
                let rx = rx;
                for (c0, cnt, buf) in rx.iter() {
                    let base = self.off[c0];
                    let part: Result<Vec<R>, String> = (c0..c0 + cnt)
                        .into_par_iter()
                        .map(|i| f(&self.chunk(i, &buf[(self.off[i] - base) as usize..(self.off[i + 1] - base) as usize])))
                        .collect();
                    match part {
                        Ok(v) => out.extend(v),
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
            }
            let digest = reader.join().map_err(|_| "the reader thread panicked".to_string())?;
            if let Some(e) = err {
                return Err(e);
            }
            Ok((digest?, out))
        })
    }

    /// Read the whole matrix back as a [`Csr`] (tests and small checks only).
    pub fn to_csr(&self) -> Result<Csr, String> {
        let mut e: Vec<(u32, u32, i128)> = Vec::with_capacity(self.hdr.nnz as usize);
        let opts = PassOpts { batch_bytes: 16 << 20, dontneed: false };
        self.pass_seq(&opts, |ch| {
            self.for_rows(ch, |r, en| {
                for j in 0..en.len() {
                    e.push((r as u32, en.col(j), self.value(&en, j)?));
                }
                Ok(())
            })
        })?;
        Csr::from_entries(self.hdr.rows as usize, e)
    }
}

/// Write a canonical [`Csr`] as a compact file, with the least index width that fits.
pub fn write_csr(path: &Path, label: &str, width: u64, csr: &Csr) -> Result<CmatHeader, String> {
    for w in [1u32, 2, 16] {
        let mut wr = CmatWriter::create(path, label, csr.rows as u64, width, w)?;
        let mut full = false;
        for r in 0..csr.rows {
            let (c, v) = csr.row(r);
            if c.is_empty() {
                continue;
            }
            match wr.row(r as u64, c, v) {
                Ok(()) => {}
                Err(RowErr::DictFull) => {
                    full = true;
                    break;
                }
                Err(RowErr::Bad(e)) => return Err(e),
            }
        }
        if !full {
            return wr.finish();
        }
    }
    unreachable!("the width 16 has no dictionary")
}

/// **For the lean prover's passes:** several compact files over the same rows (the three
/// matrices of a structure) in one pass, chunk by chunk together. One reader thread per file reads
/// batches of `per_batch` chunks in order and hashes its file; `f(i, chunks)` runs on the rayon pool
/// for every chunk index `i`, with chunk `i` of each file (the same rows in every file: a chunk is
/// `2^16` rows). Returns each file's SHA-256 and the results in chunk order. The first error stops
/// the pass.
pub fn pass_aligned<R, F>(files: &[&Cmat], opts: &PassOpts, per_batch: usize, f: F) -> Result<(Vec<[u8; 32]>, Vec<R>), String>
where
    R: Send,
    F: Fn(usize, &[Chunk]) -> Result<R, String> + Sync,
{
    let first = files.first().ok_or("pass_aligned: no file")?;
    if files.iter().any(|c| c.hdr.rows != first.hdr.rows || c.hdr.chunk_rows_log != first.hdr.chunk_rows_log) {
        return Err("pass_aligned: the files do not have the same rows and chunks".into());
    }
    let per_batch = per_batch.max(1);
    std::thread::scope(|s| {
        let mut rxs = Vec::with_capacity(files.len());
        let mut readers = Vec::with_capacity(files.len());
        for cm in files {
            let (tx, rx) = mpsc::sync_channel::<(usize, usize, Vec<u8>)>(2);
            readers.push(s.spawn(move || cm.read_batches_by(opts, per_batch, |c0, cnt, buf| tx.send((c0, cnt, buf)).map_err(|_| "the pass stopped".to_string()))));
            rxs.push(rx);
        }
        let mut out: Vec<R> = Vec::with_capacity(first.n_chunks());
        let mut err: Option<String> = None;
        'batches: loop {
            let mut batch = Vec::with_capacity(files.len());
            for rx in &rxs {
                match rx.recv() {
                    Ok(b) => batch.push(b),
                    Err(_) => break 'batches,
                }
            }
            let (c0, cnt) = (batch[0].0, batch[0].1);
            if batch.iter().any(|b| (b.0, b.1) != (c0, cnt)) {
                err = Some("pass_aligned: the files' batches are not aligned".into());
                break;
            }
            let part: Result<Vec<R>, String> = (c0..c0 + cnt)
                .into_par_iter()
                .map(|i| {
                    let chunks: Vec<Chunk> = files
                        .iter()
                        .zip(&batch)
                        .map(|(cm, (b0, _, buf))| {
                            let base = cm.off[*b0];
                            cm.chunk(i, &buf[(cm.off[i] - base) as usize..(cm.off[i + 1] - base) as usize])
                        })
                        .collect();
                    f(i, &chunks)
                })
                .collect();
            match part {
                Ok(v) => out.extend(v),
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        drop(rxs);
        let digests: Vec<Result<[u8; 32], String>> = readers.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("a reader thread panicked".into()))).collect();
        if let Some(e) = err {
            return Err(e);
        }
        Ok((digests.into_iter().collect::<Result<Vec<_>, _>>()?, out))
    })
}

// ---------------------------------------------------------------------------------- the converter

/// What the converter did with one matrix.
#[derive(Clone, Debug)]
pub struct Converted {
    pub header: CmatHeader,
    /// The compiler's file: its bytes and entries.
    pub source_bytes: u64,
    pub source_nnz: u64,
    /// The file was not in row order and was canonicalized in memory (the in-memory loader).
    pub in_memory: bool,
    /// How many times the file was written again with a wider index.
    pub restarts: u32,
}

enum ConvErr {
    DictFull,
    NotRowOrdered(u64),
    Bad(String),
}

/// One canonical row from the compiler's entries of that row: sorted by column (stable, so the
/// duplicates are summed in file order), duplicates summed (`checked_add`, as `Csr::from_entries`),
/// zeros dropped.
fn canon_row(ent: &mut Vec<(u32, i128)>, cols: &mut Vec<u32>, vals: &mut Vec<i128>, path: &Path) -> Result<(), String> {
    ent.sort_by_key(|x| x.0);
    cols.clear();
    vals.clear();
    for (c, v) in ent.drain(..) {
        if cols.last() == Some(&c) {
            let x = vals.last_mut().unwrap();
            *x = x.checked_add(v).ok_or_else(|| format!("{}: matrix entry overflow", path.display()))?;
        } else {
            cols.push(c);
            vals.push(v);
        }
    }
    let mut w = 0;
    for i in 0..vals.len() {
        if vals[i] != 0 {
            cols[w] = cols[i];
            vals[w] = vals[i];
            w += 1;
        }
    }
    cols.truncate(w);
    vals.truncate(w);
    Ok(())
}

/// The compiler's matrix file (docs/FORMAT.md §3) streamed in row order into a compact file, with the
/// loader's checks (magic, version, label, rows, `nnz` against the length, every column inside the
/// cube, every row inside the structure).
fn convert_stream(src: &Path, label: &str, rows: u64, k: usize, dst: &Path, idx_width: u32) -> Result<(CmatHeader, u64, u64), ConvErr> {
    let bad = |what: String| ConvErr::Bad(format!("{}: {what}", src.display()));
    let f = File::open(src).map_err(|e| bad(e.to_string()))?;
    let len = f.metadata().map_err(|e| bad(e.to_string()))?.len();
    let mut head = [0u8; 32];
    if len < 32 {
        return Err(bad("not a v2 matrix file (magic SV2M, version 1)".into()));
    }
    f.read_exact_at(&mut head, 0).map_err(|e| bad(e.to_string()))?;
    if &head[0..4] != b"SV2M" || u32_at(&head, 4) != 1 {
        return Err(bad("not a v2 matrix file (magic SV2M, version 1)".into()));
    }
    let lab: Vec<u8> = head[8..16].iter().copied().take_while(|b| *b != 0).collect();
    if lab != label.as_bytes() {
        return Err(bad(format!("label {:?}, expected {label}", String::from_utf8_lossy(&lab))));
    }
    let r = u64_at(&head, 16);
    let nnz = u64_at(&head, 24);
    if r != rows {
        return Err(bad(format!("{r} rows, the instance says {rows}")));
    }
    if nnz > (len - 32) / 24 {
        return Err(bad(format!("the header says nnz = {nnz}, more entries than the file's {len} bytes hold")));
    }
    if len != 32 + nnz * 24 {
        return Err(bad("length does not match nnz".into()));
    }
    let width = 1u64 << k;
    let mut wr = CmatWriter::create(dst, label, rows, width, idx_width).map_err(ConvErr::Bad)?;
    const B: u64 = 1 << 20;
    let (mut rb, mut cb, mut lb, mut hb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut cur: Option<u32> = None;
    let (mut ent, mut cols, mut vals): (Vec<(u32, i128)>, Vec<u32>, Vec<i128>) = (Vec::new(), Vec::new(), Vec::new());
    let flush = |row: u32, ent: &mut Vec<(u32, i128)>, cols: &mut Vec<u32>, vals: &mut Vec<i128>, wr: &mut CmatWriter| -> Result<(), ConvErr> {
        canon_row(ent, cols, vals, src).map_err(ConvErr::Bad)?;
        if cols.is_empty() {
            return Ok(());
        }
        wr.row(row as u64, cols, vals).map_err(|e| match e {
            RowErr::DictFull => ConvErr::DictFull,
            RowErr::Bad(x) => ConvErr::Bad(x),
        })
    };
    let mut start = 0u64;
    while start < nnz {
        let n = B.min(nnz - start) as usize;
        for (buf, base, sz) in [(&mut rb, 32 + 4 * start, 4), (&mut cb, 32 + 4 * nnz + 4 * start, 4), (&mut lb, 32 + 8 * nnz + 8 * start, 8), (&mut hb, 32 + 16 * nnz + 8 * start, 8)] {
            buf.resize(n * sz, 0);
            f.read_exact_at(buf, base).map_err(|e| bad(e.to_string()))?;
        }
        for t in 0..n {
            let i = start + t as u64;
            let (row, c) = (u32_at(&rb, 4 * t), u32_at(&cb, 4 * t));
            if k < 32 && (c as u64) >> k != 0 {
                return Err(bad(format!("entry {i}: column {c} outside the cube of 2^{k} columns")));
            }
            if row as u64 >= rows {
                return Err(bad(format!("matrix entry in row {row} of a structure with {rows} rows")));
            }
            let v = ((i64::from_le_bytes(hb[8 * t..8 * t + 8].try_into().unwrap()) as i128) << 64) | u64_at(&lb, 8 * t) as i128;
            match cur {
                Some(cr) if cr == row => ent.push((c, v)),
                Some(cr) if row < cr => return Err(ConvErr::NotRowOrdered(i)),
                _ => {
                    if let Some(cr) = cur {
                        flush(cr, &mut ent, &mut cols, &mut vals, &mut wr)?;
                    }
                    cur = Some(row);
                    ent.push((c, v));
                }
            }
        }
        start += n as u64;
    }
    if let Some(cr) = cur {
        flush(cr, &mut ent, &mut cols, &mut vals, &mut wr)?;
    }
    drop_cache(&f, 0, 0);
    let h = wr.finish().map_err(ConvErr::Bad)?;
    Ok((h, len, nnz))
}

/// Convert one of the compiler's matrix files into its compact file: streamed in row order with
/// bounded memory; a file that is not in row order (docs/FORMAT.md §3 allows any order) is
/// canonicalized in memory with the in-memory loader if it has at most [`IN_MEMORY_MAX_NNZ`] entries,
/// and refused otherwise.
pub fn convert_matrix(src: &Path, label: &str, rows: u64, k: usize, dst: &Path) -> Result<Converted, String> {
    let mut restarts = 0;
    for w in [1u32, 2, 16] {
        match convert_stream(src, label, rows, k, dst, w) {
            Ok((header, source_bytes, source_nnz)) => return Ok(Converted { header, source_bytes, source_nnz, in_memory: false, restarts }),
            Err(ConvErr::DictFull) => restarts += 1,
            Err(ConvErr::Bad(e)) => {
                let _ = std::fs::remove_file(dst);
                return Err(e);
            }
            Err(ConvErr::NotRowOrdered(i)) => {
                let _ = std::fs::remove_file(dst);
                let source_bytes = std::fs::metadata(src).map_err(|e| e.to_string())?.len();
                let source_nnz = source_bytes.saturating_sub(32) / 24;
                if source_nnz > IN_MEMORY_MAX_NNZ {
                    return Err(format!(
                        "{}: entry {i} is in an earlier row than the one before it: the file is not in row order, and with {source_nnz} entries (more than 2^26) it is not canonicalized in memory; use --matrices memory",
                        src.display()
                    ));
                }
                let csr = format::read_matrix(src, label, rows, k)?;
                let header = write_csr(dst, label, 1u64 << k, &csr)?;
                return Ok(Converted { header, source_bytes, source_nnz, in_memory: true, restarts });
            }
        }
    }
    unreachable!("the width 16 has no dictionary")
}

// -------------------------------------------------------------------------------------- the frame

/// The margin block's part of the frame: the margin rows (rows of the exact structure that must be
/// empty), the range column, and the margin values (positions of `W` no entry may name).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarginFrame {
    pub rows: Vec<(u64, u64)>,
    pub c_r: u64,
    pub vals: Vec<(u64, u64)>,
}

/// **The frame of the matrix checks**: everything the matrix checks of `assert_parameters()` (and
/// of the margin block's `check`) read besides the six matrices. A shape record's checks hold for
/// every instance with the same frame; the record binds the frame by its digest. Runs are sorted,
/// and adjacent runs merged, so that the frame depends on the sets only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixFrame {
    pub k: usize,
    pub m: u64,
    pub m_ex: u64,
    pub theta: Block,
    pub w: Block,
    /// The product columns.
    pub prod_runs: Vec<(u64, u64)>,
    /// The rounding rows (rows of the approximate structure with no explicit entry).
    pub round_rows: Vec<(u64, u64)>,
    pub margin: Option<MarginFrame>,
}

/// Sorted, with adjacent or overlapping runs merged and empty runs dropped.
pub fn normalize(mut v: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    v.retain(|r| r.1 > 0);
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (s, n) in v {
        match out.last_mut() {
            Some(l) if l.0 + l.1 >= s => l.1 = l.1.max(s + n - l.0),
            _ => out.push((s, n)),
        }
    }
    out
}

fn meets(runs: &[(u64, u64)], s: u64, len: u64) -> bool {
    let i = runs.partition_point(|(a, n)| a + n <= s);
    i < runs.len() && runs[i].0 < s + len
}

/// The frame of an instance whose descriptors passed [`Instance::assert_descriptors`].
pub fn matrix_frame(inst: &Instance) -> MatrixFrame {
    let l = &inst.layout;
    MatrixFrame {
        k: l.k,
        m: inst.m() as u64,
        m_ex: inst.m_ex() as u64,
        theta: l.theta,
        w: l.w,
        prod_runs: normalize(inst.product_runs()),
        round_rows: normalize(inst.round.iter().flat_map(|rb| rb.rows.pieces.iter().flat_map(|p| p.runs())).collect()),
        margin: inst.margin.as_ref().map(|mb| MarginFrame { rows: normalize(mb.rows.runs()), c_r: mb.c_r, vals: normalize(mb.vals.runs()) }),
    }
}

impl MatrixFrame {
    /// `SHA-256` over the framed fields: the tag `matrix-frame-v1`, `k`, `m`, `m_ex`, the two
    /// oracle blocks, then each run list as its count and its pairs, then the margin part (a flag).
    pub fn digest(&self) -> [u8; 32] {
        let mut h = FrameHasher::new();
        h.field(b"matrix-frame-v1");
        let mut e: Vec<u8> = Vec::new();
        let mut u = |x: u64| e.extend_from_slice(&x.to_le_bytes());
        u(self.k as u64);
        u(self.m);
        u(self.m_ex);
        for b in [&self.theta, &self.w] {
            u(b.c_star);
            u(b.k as u64);
            u(b.n_used);
        }
        let runs = |e: &mut Vec<u8>, v: &[(u64, u64)]| {
            e.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for (s, n) in v {
                e.extend_from_slice(&s.to_le_bytes());
                e.extend_from_slice(&n.to_le_bytes());
            }
        };
        runs(&mut e, &self.prod_runs);
        runs(&mut e, &self.round_rows);
        match &self.margin {
            None => e.extend_from_slice(&0u64.to_le_bytes()),
            Some(mf) => {
                e.extend_from_slice(&1u64.to_le_bytes());
                runs(&mut e, &mf.rows);
                e.extend_from_slice(&mf.c_r.to_le_bytes());
                runs(&mut e, &mf.vals);
            }
        }
        h.field(&e);
        h.finish()
    }

    /// The column checks of `assert_parameters()` on one entry of matrix `label` (the same tests,
    /// the same messages): inside the cube, on no oracle position at or past `n_⋆^used` (docs/PROTOCOL.md §5.1.1),
    /// on no product column (S1); with a margin block, not `c_R` and not a margin value (docs/PROTOCOL.md §3.7).
    #[inline(always)]
    pub fn check_col(&self, label: &str, c: u64) -> Result<(), String> {
        let (th, w) = (&self.theta, &self.w);
        let n = 1u64 << self.k;
        let s1 = c < n
            && !(th.cols().contains(&c) && c - th.col(0) >= th.n_used)
            && !(w.cols().contains(&c) && c - w.col(0) >= w.n_used)
            && (self.prod_runs.is_empty() || !meets(&self.prod_runs, c, 1));
        if !s1 {
            return Err(format!("assert_parameters: {label} has an entry outside the cube, on an unused oracle position, or on a product column (S1)"));
        }
        if let Some(mf) = &self.margin {
            let w0 = w.col(0);
            if c == mf.c_r || (c >= w0 && c - w0 < w.n() && meets(&mf.vals, c - w0, 1)) {
                return Err(format!("assert_parameters: margin block: {label} has an explicit entry on a margin value or on the range column c_R (docs/PROTOCOL.md §3.7: no other row reads them)"));
            }
        }
        Ok(())
    }

    /// The rows of matrix `i` (`0..6` in the order of `MATRIX_LABELS`) that must be empty.
    pub fn empty_rows(&self, i: usize) -> &[(u64, u64)] {
        if i < 3 {
            &self.round_rows
        } else {
            self.margin.as_ref().map_or(&[][..], |mf| &mf.rows[..])
        }
    }

    /// The message of a nonempty row of matrix `i` in run `s0`, as `assert_parameters()` words it.
    pub fn row_message(&self, i: usize, s0: u64) -> String {
        let label = MATRIX_LABELS[i];
        if i < 3 {
            format!("assert_parameters: {label} has an explicit entry in a rounding row (rows from {s0}): (S1)/(S2), docs/PROTOCOL.md §3.6.1")
        } else {
            format!("assert_parameters: margin block: {label} has an explicit entry in a margin row (rows from {s0}): the margin rows are zero rows of the explicit lists (docs/PROTOCOL.md §3.7)")
        }
    }

    pub fn summary(&self) -> Value {
        json!({"prod_runs": self.prod_runs.len(), "rounding_row_runs": self.round_rows.len(),
               "margin_row_runs": self.margin.as_ref().map(|m| m.rows.len()), "margin_value_runs": self.margin.as_ref().map(|m| m.vals.len()),
               "c_R": self.margin.as_ref().map(|m| m.c_r)})
    }
}

/// The matrix checks of one matrix against the frame, fed its rows in increasing order.
pub struct FrameChecker<'a> {
    fr: &'a MatrixFrame,
    i: usize,
    forbid: &'a [(u64, u64)],
    next: usize,
}

impl<'a> FrameChecker<'a> {
    pub fn new(fr: &'a MatrixFrame, i: usize) -> FrameChecker<'a> {
        FrameChecker { fr, i, forbid: fr.empty_rows(i), next: 0 }
    }

    /// Row `r` (rows in increasing order) has an explicit entry.
    #[inline(always)]
    pub fn nonempty_row(&mut self, r: u64) -> Result<(), String> {
        while self.next < self.forbid.len() && self.forbid[self.next].0 + self.forbid[self.next].1 <= r {
            self.next += 1;
        }
        if self.next < self.forbid.len() && self.forbid[self.next].0 <= r {
            return Err(self.fr.row_message(self.i, self.forbid[self.next].0));
        }
        Ok(())
    }

    #[inline(always)]
    pub fn col(&self, c: u64) -> Result<(), String> {
        self.fr.check_col(MATRIX_LABELS[self.i], c)
    }
}

/// The matrix checks of an instance that holds its matrices, made through the frame as the shape
/// tool makes them (tests: the split of `assert_parameters()` gives its verdict).
pub fn frame_checks_on(inst: &Instance) -> Result<(), String> {
    let fr = matrix_frame(inst);
    if inst.max_abs > 1u128 << N_X_BITS {
        return Err("assert_parameters: a matrix numerator exceeds N_X = 2^96".into());
    }
    for (i, mat) in inst.matrices().iter().enumerate() {
        let mut ck = FrameChecker::new(&fr, i);
        for r in 0..mat.rows {
            let (cols, _) = mat.row(r);
            if !cols.is_empty() {
                ck.nonempty_row(r as u64)?;
            }
            for c in cols {
                ck.col(*c as u64)?;
            }
        }
    }
    Ok(())
}

/// What the shape tool's second pass found in one compact file.
#[derive(Clone, Debug)]
pub struct MatrixSummary {
    /// Item 1's digest of the matrix (as `Csr::digest`).
    pub digest: [u8; 32],
    /// The compact file's SHA-256.
    pub sha256: [u8; 32],
    pub max_abs: u128,
    /// One past the largest column (0 without entries).
    pub max_col: usize,
    pub nnz: u64,
}

/// The shape tool's second pass over compact file `i`: the matrix-v2 digest of the canonical
/// entries (32 bytes each, as [`Csr::digest`] hashes them), the file's SHA-256, the matrix checks
/// against the frame, `max_abs` and the largest column; the canonical form is checked entry by entry.
pub fn check_matrix(cm: &Cmat, i: usize, fr: &MatrixFrame, opts: &PassOpts) -> Result<MatrixSummary, String> {
    let label = MATRIX_LABELS[i];
    let hd = &cm.hdr;
    if hd.label != label {
        return Err(format!("{}: label {}, expected {label}", cm.path.display(), hd.label));
    }
    let mut h = FrameHasher::new();
    h.field(b"matrix-v2");
    h.field(label.as_bytes());
    h.field(&hd.rows.to_le_bytes());
    h.field(&hd.width.to_le_bytes());
    h.field(&hd.nnz.to_le_bytes());
    h.begin_field(hd.nnz * 32);
    const BUF: usize = 1 << 16;
    let mut buf: Vec<u8> = Vec::with_capacity(2 * BUF);
    let mut ck = FrameChecker::new(fr, i);
    let (mut max_abs, mut max_col) = (0u128, 0usize);
    let path = cm.path.display().to_string();
    let sha = cm.pass_seq(opts, |ch| {
        cm.for_rows(ch, |r, e| {
            if !e.is_empty() {
                ck.nonempty_row(r)?;
            }
            for j in 0..e.len() {
                let c = e.col(j);
                if j > 0 && e.col(j - 1) >= c {
                    return Err(format!("{path}: row {r}: the columns are not strictly increasing (not canonical)"));
                }
                let v = cm.value(&e, j)?;
                if v == 0 {
                    return Err(format!("{path}: row {r}: a zero entry (not canonical)"));
                }
                if c as u64 >= hd.width {
                    return Err(format!("{path}: row {r}: column {c} outside the cube of {} columns", hd.width));
                }
                ck.col(c as u64)?;
                max_abs = max_abs.max(v.unsigned_abs());
                max_col = max_col.max(c as usize + 1);
                buf.extend_from_slice(&r.to_le_bytes());
                buf.extend_from_slice(&(c as u64).to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            if buf.len() >= BUF {
                h.piece(&buf);
                buf.clear();
            }
            Ok(())
        })
    })?;
    h.piece(&buf);
    Ok(MatrixSummary { digest: h.finish(), sha256: sha, max_abs, max_col, nnz: hd.nnz })
}

// ----------------------------------------------------------------------------------- the record

/// One matrix in the shape record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecMat {
    pub label: String,
    pub rows: u64,
    pub nnz: u64,
    /// Item 1's digest of the matrix.
    pub digest: [u8; 32],
    /// The compact file, its bytes and its SHA-256.
    pub file: String,
    pub bytes: u64,
    pub sha256: [u8; 32],
    pub idx_width: u32,
    pub dict_len: u64,
    pub n_chunks: u64,
    /// The compiler's file the record was made from (its size; not read per proof).
    pub source_bytes: u64,
}

/// The shape record (`shape.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapeRecord {
    pub k: usize,
    pub width: u64,
    pub m: u64,
    pub m_ex: u64,
    pub max_abs: u128,
    pub max_col: usize,
    pub chunk_rows_log: u32,
    pub frame_sha256: [u8; 32],
    pub frame: Value,
    pub mats: Vec<RecMat>,
    /// SHA-256 of the record's own bytes with this field's 64 hex digits written as zeros.
    pub record_sha256: [u8; 32],
    /// The record file's length.
    pub bytes: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecStructJ {
    approx_rows: u64,
    exact_rows: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecMatJ {
    label: String,
    rows: u64,
    nnz: u64,
    digest: String,
    file: String,
    bytes: u64,
    sha256: String,
    idx_width: u32,
    dict_len: u64,
    n_chunks: u64,
    source_bytes: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordJ {
    format: String,
    version: u32,
    #[allow(dead_code)]
    what: String,
    k: usize,
    width: u64,
    structures: RecStructJ,
    max_abs: String,
    max_col: u64,
    chunk_rows_log: u32,
    frame_sha256: String,
    frame: Value,
    matrices: Vec<RecMatJ>,
    #[allow(dead_code)]
    record_sha256: String,
}

const SELF_KEY: &str = "\"record_sha256\": \"";

/// The record's bytes with its own digest's 64 digits replaced by zeros, and those digits.
fn zero_self(text: &str) -> Result<(String, String), String> {
    let mut it = text.match_indices(SELF_KEY);
    let (i, _) = it.next().ok_or("shape record: no record_sha256")?;
    if it.next().is_some() {
        return Err("shape record: record_sha256 occurs twice".into());
    }
    let a = i + SELF_KEY.len();
    let digits = text.get(a..a + 64).ok_or("shape record: record_sha256 is cut short")?.to_string();
    if text.as_bytes().get(a + 64) != Some(&b'"') {
        return Err("shape record: record_sha256 is not 64 hex digits".into());
    }
    Ok((format!("{}{}{}", &text[..a], "0".repeat(64), &text[a + 64..]), digits))
}

impl ShapeRecord {
    /// The record's JSON text, its own digest filled in.
    pub fn to_text(&self) -> String {
        let mats: Vec<Value> = self
            .mats
            .iter()
            .map(|r| {
                json!({"label": r.label, "rows": r.rows, "nnz": r.nnz, "digest": hex(&r.digest), "file": r.file, "bytes": r.bytes,
                       "sha256": hex(&r.sha256), "idx_width": r.idx_width, "dict_len": r.dict_len, "n_chunks": r.n_chunks,
                       "source_bytes": r.source_bytes})
            })
            .collect();
        let v = json!({
            "format": RECORD_FORMAT, "version": RECORD_VERSION,
            "what": "the shape record of phase B3 (FORMAT.md, Changes, B3): item 1 of H(instance) (the six matrix digests), the compact canonical files that hold the six matrices with their SHA-256 and bytes, and the digest of the frame against which their matrix checks passed; written by ni-v2-shape",
            "k": self.k, "width": self.width,
            "structures": {"approx_rows": self.m, "exact_rows": self.m_ex},
            "max_abs": self.max_abs.to_string(), "max_col": self.max_col,
            "chunk_rows_log": self.chunk_rows_log,
            "frame_sha256": hex(&self.frame_sha256), "frame": self.frame,
            "matrices": mats,
            "record_sha256": "0".repeat(64),
        });
        let text = serde_json::to_string_pretty(&v).unwrap() + "\n";
        let d = sha256(text.as_bytes());
        let (z, _) = zero_self(&text).expect("the key is written once");
        assert_eq!(z, text);
        text.replacen(&format!("{SELF_KEY}{}", "0".repeat(64)), &format!("{SELF_KEY}{}", hex(&d)), 1)
    }

    /// Read and check a record: its own digest first (any changed byte refuses it), then the form.
    pub fn read(path: &Path) -> Result<ShapeRecord, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("shape record {}: {e}", path.display()))?;
        let text = String::from_utf8(bytes).map_err(|_| format!("shape record {}: not UTF-8", path.display()))?;
        let (zeroed, digits) = zero_self(&text).map_err(|e| format!("{e} ({})", path.display()))?;
        let own = unhex32(&digits, "record_sha256")?;
        if sha256(zeroed.as_bytes()) != own {
            return Err(format!("shape record {}: its bytes do not hash to its record_sha256 (a changed record)", path.display()));
        }
        let j: RecordJ = serde_json::from_str(&text).map_err(|e| format!("shape record {}: {e}", path.display()))?;
        if j.format != RECORD_FORMAT || j.version != RECORD_VERSION {
            return Err(format!("shape record {}: format {:?} version {}, expected {RECORD_FORMAT:?} version {RECORD_VERSION}", path.display(), j.format, j.version));
        }
        if j.matrices.len() != 6 {
            return Err("shape record: six matrices".into());
        }
        let mut mats = Vec::with_capacity(6);
        for (i, r) in j.matrices.iter().enumerate() {
            if r.label != MATRIX_LABELS[i] || r.file != format!("{}.cmat", MATRIX_LABELS[i]) {
                return Err(format!("shape record: matrix {i} is {:?} in {:?}, expected {} in {}.cmat", r.label, r.file, MATRIX_LABELS[i], MATRIX_LABELS[i]));
            }
            mats.push(RecMat {
                label: r.label.clone(),
                rows: r.rows,
                nnz: r.nnz,
                digest: unhex32(&r.digest, "a matrix digest")?,
                file: r.file.clone(),
                bytes: r.bytes,
                sha256: unhex32(&r.sha256, "a file's sha256")?,
                idx_width: r.idx_width,
                dict_len: r.dict_len,
                n_chunks: r.n_chunks,
                source_bytes: r.source_bytes,
            });
        }
        Ok(ShapeRecord {
            k: j.k,
            width: j.width,
            m: j.structures.approx_rows,
            m_ex: j.structures.exact_rows,
            max_abs: j.max_abs.parse::<u128>().map_err(|_| "shape record: max_abs is not a decimal u128".to_string())?,
            max_col: usize::try_from(j.max_col).map_err(|_| "shape record: max_col".to_string())?,
            chunk_rows_log: j.chunk_rows_log,
            frame_sha256: unhex32(&j.frame_sha256, "frame_sha256")?,
            frame: j.frame,
            mats,
            record_sha256: own,
            bytes: text.len() as u64,
        })
    }

    pub fn facts(&self) -> MatrixFacts {
        let mut digests = [[0u8; 32]; 6];
        let mut nnz = [0u64; 6];
        for (i, r) in self.mats.iter().enumerate() {
            digests[i] = r.digest;
            nnz[i] = r.nnz;
        }
        MatrixFacts { digests, max_abs: self.max_abs, max_col: self.max_col, nnz }
    }

    /// The per-model inputs of the verifier: the compact files and the record, with their bytes.
    pub fn inputs_json(&self) -> Value {
        json!({"record": {"file": RECORD_FILE, "bytes": self.bytes, "record_sha256": hex(&self.record_sha256)},
               "compact_files": self.mats.iter().map(|r| json!({"file": r.file, "bytes": r.bytes, "sha256": hex(&r.sha256), "nnz": r.nnz, "rows": r.rows, "dict_len": r.dict_len, "idx_width": r.idx_width})).collect::<Vec<_>>(),
               "compact_bytes": self.mats.iter().map(|r| r.bytes).sum::<u64>(),
               "source_bytes": self.mats.iter().map(|r| r.source_bytes).sum::<u64>()})
    }
}

// ------------------------------------------------------------------------------ the verifier's side

/// A shape directory opened for a proof: the record and the six compact files (headers, chunk
/// tables and dictionaries in memory; the bodies are streamed).
pub struct ShapeStream {
    pub dir: PathBuf,
    pub rec: ShapeRecord,
    pub files: Vec<Cmat>,
    pub opts: PassOpts,
}

impl ShapeStream {
    /// `path` is a shape directory or its `shape.json`.
    pub fn open(path: &Path) -> Result<ShapeStream, String> {
        let (dir, recp) = if path.is_dir() { (path.to_path_buf(), path.join(RECORD_FILE)) } else { (path.parent().unwrap_or(Path::new(".")).to_path_buf(), path.to_path_buf()) };
        let rec = ShapeRecord::read(&recp)?;
        let mut files = Vec::with_capacity(6);
        for r in &rec.mats {
            let cm = Cmat::open(&dir.join(&r.file)).map_err(|e| format!("shape: {e}"))?;
            let h = &cm.hdr;
            if h.label != r.label || h.rows != r.rows || h.nnz != r.nnz || h.width != rec.width || h.idx_width != r.idx_width || h.dict_len != r.dict_len || h.n_chunks != r.n_chunks || h.chunk_rows_log != rec.chunk_rows_log || cm.file_len != r.bytes {
                return Err(format!("shape: {}: its header or its length is not the shape record's (another shape, or a changed file)", cm.path.display()));
            }
            files.push(cm);
        }
        Ok(ShapeStream { dir, rec, files, opts: PassOpts::from_env() })
    }

    pub fn facts(&self) -> MatrixFacts {
        self.rec.facts()
    }

    /// The record against a loaded instance (before the transcript): the width, the row counts,
    /// and the frame its matrix checks were made against.
    ///
    /// An instance with templates has no record: the frame does not know the templates' rows.
    pub fn check_instance(&self, inst: &Instance) -> Result<(), String> {
        if !inst.templates.is_empty() || inst.no_remainder {
            return Err(format!("shape record: {}", format::NO_SHAPE_RECORD));
        }
        let r = &self.rec;
        if r.k != inst.layout.k || r.width != 1u64 << inst.layout.k || r.m != inst.m() as u64 || r.m_ex != inst.m_ex() as u64 {
            return Err(format!(
                "shape record: a record of another shape (k = {}, m = {}, m_ex = {}; the instance has k = {}, m = {}, m_ex = {})",
                r.k,
                r.m,
                r.m_ex,
                inst.layout.k,
                inst.m(),
                inst.m_ex()
            ));
        }
        for (i, rm) in r.mats.iter().enumerate() {
            let want = if i < 3 { inst.m() } else { inst.m_ex() } as u64;
            if rm.rows != want {
                return Err(format!("shape record: {} has {} rows, the instance says {want}", rm.label, rm.rows));
            }
        }
        if matrix_frame(inst).digest() != r.frame_sha256 {
            return Err("shape record: its matrix checks were made against another frame (the layout, the product columns, the rounding rows or the margin block differ): a record of another shape".into());
        }
        if inst.mat_digests != self.facts().digests || inst.max_abs != r.max_abs {
            return Err("shape record: the instance's item 1 is not the record's".into());
        }
        Ok(())
    }

    pub fn compact_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.file_len).sum()
    }
}

/// Per proof: load an instance directory in stream mode with the shape record at `shape`
/// (docs/FORMAT.md §12 with step 2 replaced by the record: see [`super::format::load_hollow`]).
/// Returns the instance (hollow), the opened shape, and the seconds of the record's part.
pub fn load_stream(dir: &Path, shape: &Path) -> Result<(format::Loaded, ShapeStream, f64), String> {
    let t = Instant::now();
    let sh = ShapeStream::open(shape)?;
    let rec_s = t.elapsed().as_secs_f64();
    let l = format::load_hollow(dir, Some(&sh.facts()))?;
    sh.check_instance(&l.instance)?;
    Ok((l, sh, rec_s))
}

/// The tables of the streamed evaluation: `eq(α, ·)` and `eq(β, ·)` each as two half tables
/// (`2^{s/2}` and `⌈rows/2^{s/2}⌉` entries; `2^{k/2}` and `⌈col_span/2^{k/2}⌉`), so that no table
/// has one entry per row or per column.
pub struct EvalTables<'a> {
    m: &'a FieldMont,
    alo: Vec<Fe>,
    ahi: Vec<Fe>,
    ha: u32,
    lo: Vec<Fe>,
    hi: Vec<Fe>,
    h: u32,
}

impl<'a> EvalTables<'a> {
    /// For rows below `rows_max` (at most `2^{|α|}`) and columns below `col_span` (at most `2^{|β|}`).
    pub fn new(m: &'a FieldMont, alpha: &[Fe], beta: &[Fe], rows_max: usize, col_span: usize) -> EvalTables<'a> {
        let (ha, h) = (alpha.len() / 2, beta.len() / 2);
        EvalTables {
            m,
            alo: eq_prefix(m, &alpha[..ha], 1usize << ha),
            ahi: eq_prefix(m, &alpha[ha..], rows_max.div_ceil(1usize << ha).max(1)),
            ha: ha as u32,
            lo: eq_prefix(m, &beta[..h], 1usize << h),
            hi: eq_prefix(m, &beta[h..], col_span.div_ceil(1usize << h).max(1)),
            h: h as u32,
        }
    }
}

/// One compact file's `Σ_r eq(α, r)·Σ_c a_{rc}·eq(β, c)` (numerators, without `D_c^{−1}`) in one
/// parallel pass, and the file's SHA-256 from the same pass.
pub fn eval_file(cm: &Cmat, t: &EvalTables, opts: &PassOpts) -> Result<(Fe, [u8; 32]), String> {
    let m = t.m;
    let dict: Vec<Fe> = cm.dict.iter().map(|v| m.from_i128(*v)).collect();
    let (sha, parts) = cm.pass_par(opts, |ch| match cm.hdr.idx_width {
        1 => eval_chunk_w::<5>(cm, ch, t, &dict),
        2 => eval_chunk_w::<6>(cm, ch, t, &dict),
        _ => eval_chunk_w::<20>(cm, ch, t, &dict),
    })?;
    Ok((parts.into_iter().fold(m.zero(), |a, b| m.add(a, b)), sha))
}

#[inline(always)]
fn eval_chunk_w<const W: usize>(cm: &Cmat, ch: &Chunk, c: &EvalTables, dict: &[Fe]) -> Result<Fe, String> {
    let m = c.m;
    let (amask, bmask) = ((1usize << c.ha) - 1, (1usize << c.h) - 1);
    let b = ch.bytes;
    let (mut p, mut seen, mut acc) = (0usize, 0u64, m.zero());
    let bad = |what: &str| format!("stream: {}: chunk {}: {what}", cm.path.display(), ch.index);
    for t in 0..ch.rows {
        let (n, q) = get_len(b, p).map_err(|e| bad(&e))?;
        let end = n.checked_mul(W).and_then(|x| x.checked_add(q)).filter(|e| *e <= b.len()).ok_or_else(|| bad("a row runs past its chunk"))?;
        if n > 0 {
            let mut s = m.zero();
            let mut prev: i64 = -1;
            for o in (q..end).step_by(W) {
                let col = u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
                let hc = c.hi.get(col >> c.h).ok_or_else(|| bad("a column past the record's column span"))?;
                if col as i64 <= prev {
                    return Err(bad("the columns of a row are not strictly increasing"));
                }
                prev = col as i64;
                let coef = match W {
                    5 => *dict.get(b[o + 4] as usize).ok_or_else(|| bad("a coefficient index past the dictionary"))?,
                    6 => *dict.get(u16::from_le_bytes(b[o + 4..o + 6].try_into().unwrap()) as usize).ok_or_else(|| bad("a coefficient index past the dictionary"))?,
                    _ => m.from_i128(i128::from_le_bytes(b[o + 4..o + 20].try_into().unwrap())),
                };
                s = m.add(s, m.mul(coef, m.mul(c.lo[col & bmask], *hc)));
            }
            let r = (ch.row0 + t) as usize;
            let ea = m.mul(c.alo[r & amask], *c.ahi.get(r >> c.ha).ok_or_else(|| bad("a row past the structure"))?);
            acc = m.add(acc, m.mul(ea, s));
        }
        seen += n as u64;
        p = end;
    }
    if p != b.len() || seen != ch.nnz {
        return Err(bad("its rows do not use its bytes and entries exactly"));
    }
    Ok(acc)
}

/// Time and bytes of one streamed evaluation.
#[derive(Clone, Debug, Default)]
pub struct EvalReport {
    pub seconds: f64,
    pub bytes: u64,
    pub per_file_seconds: Vec<f64>,
}

/// **The six explicit `M̃_i(α, β)` in one streamed pass** over the six compact files (in
/// parallel; each file read once in order, its chunks decoded on the rayon pool), each over `D_c`
/// as [`super::fast::eval_matrices`] gives them before the rounding blocks' closed form is added.
/// `eq(α, r) = eq(α_lo, r mod 2^{s/2})·eq(α_hi, r / 2^{s/2})`, and `eq(β, c)` likewise. Each file's
/// SHA-256, computed in the pass, must be the record's: otherwise the proof is refused here, before
/// any of the six values is compared with the proof's.
pub fn eval_matrices(m: &FieldMont, inst: &Instance, sh: &ShapeStream, alpha: &[Fe], beta: &[Fe]) -> Result<([Fe; 6], EvalReport), String> {
    let t = Instant::now();
    let tables = EvalTables::new(m, alpha, beta, inst.m().max(inst.m_ex()), inst.col_span);
    let dc_inv = m.inv(pow2(m, inst.par.grids.f_c));
    let res: Vec<Result<(Fe, f64), String>> = std::thread::scope(|s| {
        let hs: Vec<_> = sh
            .files
            .iter()
            .enumerate()
            .map(|(i, cm)| {
                let tables = &tables;
                let want = sh.rec.mats[i].sha256;
                let opts = sh.opts;
                s.spawn(move || -> Result<(Fe, f64), String> {
                    let t = Instant::now();
                    let (v, sha) = eval_file(cm, tables, &opts)?;
                    if sha != want {
                        return Err(format!(
                            "stream: the compact file {} hashes to {}…, the shape record says {}…: refused at the evaluation of the six matrices, before the verdict",
                            cm.path.display(),
                            &hex(&sha)[..16],
                            &hex(&want)[..16]
                        ));
                    }
                    Ok((v, t.elapsed().as_secs_f64()))
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("stream: a pass panicked".into()))).collect()
    });
    let mut u = [m.zero(); 6];
    let mut per = Vec::with_capacity(6);
    for (i, r) in res.into_iter().enumerate() {
        let (v, secs) = r?;
        u[i] = m.mul(v, dc_inv);
        per.push(secs);
    }
    Ok((u, EvalReport { seconds: t.elapsed().as_secs_f64(), bytes: sh.compact_bytes(), per_file_seconds: per }))
}

// ------------------------------------------------------------------------------------ the tool

/// Options of [`make_shape`].
#[derive(Clone, Debug, Default)]
pub struct ShapeOpts {
    /// Also load the instance with the in-memory loader and compare its item 1, `max_abs` and
    /// column span with the record (and `H(instance)` with a statement).
    pub compare_memory: bool,
    /// A statement: print `H(instance)` and `serialize(params)`'s SHA-256 from the record.
    pub statement: Option<PathBuf>,
    /// Write into a directory that is not empty.
    pub force: bool,
}

/// **`ni-v2-shape`**: make the shape record of an instance directory. Steps: the descriptors
/// (docs/FORMAT.md §12 steps 1, 3–5 without the matrices, [`super::format::load_hollow`]); the frame;
/// the six matrices in parallel, each converted from the compiler's file into its compact file
/// (pass 1, in row order, bounded memory) and read back (pass 2: item 1's digest, the file's
/// SHA-256, the matrix checks against the frame, `max_abs`, the largest column); `N_X`; the record.
/// Nothing is written when a check fails (the files made so far are removed).
pub fn make_shape(inst_dir: &Path, out: &Path, opts: &ShapeOpts) -> Result<Value, String> {
    let t0 = Instant::now();
    let l = format::load_hollow(inst_dir, None).map_err(|e| format!("instance: {e}"))?;
    let inst = &l.instance;
    let fr = matrix_frame(inst);
    let t_desc = t0.elapsed().as_secs_f64();
    if out.exists() && !opts.force && std::fs::read_dir(out).map_err(|e| e.to_string())?.next().is_some() {
        return Err(format!("{} exists and is not empty (--force to write into it)", out.display()));
    }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let k = inst.layout.k;
    let rows = [inst.m(), inst.m(), inst.m(), inst.m_ex(), inst.m_ex(), inst.m_ex()];
    let popts = PassOpts::from_env();
    let t1 = Instant::now();
    let res: Vec<Result<(Converted, MatrixSummary, f64, f64), String>> = (0..6)
        .into_par_iter()
        .with_max_len(1)
        .map(|i| {
            let label = MATRIX_LABELS[i];
            let dst = out.join(format!("{label}.cmat"));
            let t = Instant::now();
            let cv = convert_matrix(&inst_dir.join(format!("{label}.bin")), label, rows[i] as u64, k, &dst)?;
            let s1 = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let cm = Cmat::open(&dst)?;
            let sm = check_matrix(&cm, i, &fr, &popts)?;
            Ok((cv, sm, s1, t.elapsed().as_secs_f64()))
        })
        .collect();
    let t_mats = t1.elapsed().as_secs_f64();
    let cleanup = || {
        for label in MATRIX_LABELS {
            let _ = std::fs::remove_file(out.join(format!("{label}.cmat")));
        }
        let _ = std::fs::remove_file(out.join(RECORD_FILE));
    };
    let mut done = Vec::with_capacity(6);
    for r in res {
        match r {
            Ok(x) => done.push(x),
            Err(e) => {
                cleanup();
                return Err(e);
            }
        }
    }
    let max_abs = done.iter().map(|d| d.1.max_abs).max().unwrap_or(0);
    if max_abs > 1u128 << N_X_BITS {
        cleanup();
        return Err("assert_parameters: a matrix numerator exceeds N_X = 2^96".into());
    }
    let rec = ShapeRecord {
        k,
        width: 1u64 << k,
        m: inst.m() as u64,
        m_ex: inst.m_ex() as u64,
        max_abs,
        max_col: done.iter().map(|d| d.1.max_col).max().unwrap_or(0),
        chunk_rows_log: CHUNK_ROWS_LOG,
        frame_sha256: fr.digest(),
        frame: fr.summary(),
        mats: done
            .iter()
            .enumerate()
            .map(|(i, (cv, sm, _, _))| RecMat {
                label: MATRIX_LABELS[i].to_string(),
                rows: cv.header.rows,
                nnz: sm.nnz,
                digest: sm.digest,
                file: format!("{}.cmat", MATRIX_LABELS[i]),
                bytes: cv.header.file_len() as u64,
                sha256: sm.sha256,
                idx_width: cv.header.idx_width,
                dict_len: cv.header.dict_len,
                n_chunks: cv.header.n_chunks,
                source_bytes: cv.source_bytes,
            })
            .collect(),
        record_sha256: [0; 32],
        bytes: 0,
    };
    let text = rec.to_text();
    std::fs::write(out.join(RECORD_FILE), &text).map_err(|e| format!("{}: {e}", out.display()))?;
    let rec = ShapeRecord::read(&out.join(RECORD_FILE))?;
    let mut all: Vec<i128> = Vec::new();
    for label in MATRIX_LABELS {
        all.extend(Cmat::open(&out.join(format!("{label}.cmat")))?.dict.iter().copied());
    }
    all.sort_unstable();
    all.dedup();
    let distinct = all.len();
    let mut report = json!({
        "shape": out.display().to_string(), "instance": inst_dir.display().to_string(),
        "record_sha256": hex(&rec.record_sha256), "frame_sha256": hex(&rec.frame_sha256), "frame": rec.frame,
        "k": k, "m": rec.m, "m_ex": rec.m_ex, "max_abs_bits": 128 - rec.max_abs.leading_zeros(), "max_col": rec.max_col,
        "inputs": rec.inputs_json(),
        "matrices": done.iter().enumerate().map(|(i, (cv, sm, s1, s2))| json!({
            "label": MATRIX_LABELS[i], "digest": hex(&sm.digest), "nnz": sm.nnz, "source_nnz": cv.source_nnz,
            "source_bytes": cv.source_bytes, "bytes": cv.header.file_len() as u64,
            "bytes_per_nnz": if sm.nnz > 0 { cv.header.file_len() as f64 / sm.nnz as f64 } else { 0.0 },
            "dict_len": cv.header.dict_len, "idx_width": cv.header.idx_width, "in_memory": cv.in_memory, "restarts": cv.restarts,
            "seconds_convert": s1, "seconds_check": s2})).collect::<Vec<_>>(),
        "distinct_numerators_in_dictionaries": distinct,
        "seconds": {"descriptors": t_desc, "matrices (convert and check, six in parallel)": t_mats, "total": t0.elapsed().as_secs_f64()},
    });
    if let Some(sp) = &opts.statement {
        let st = super::instance::Statement::from_bytes(&std::fs::read(sp).map_err(|e| format!("{}: {e}", sp.display()))?)?;
        let (ls, _, _) = load_stream(inst_dir, out)?;
        ls.instance.check_statement(&st)?;
        report["stream"] = json!({"instance_digest": hex(&ls.instance.digest(&st)), "params_frame_sha256": hex(&transcript::hash_frames(&[&ls.instance.params_bytes()]))});
    }
    if opts.compare_memory {
        let t = Instant::now();
        let lm = format::load(inst_dir).map_err(|e| format!("memory loader: {e}"))?;
        let mi = &lm.instance;
        let digests_equal = mi.mat_digests == rec.facts().digests;
        let mut cmp = json!({
            "mat_digests_equal": digests_equal, "max_abs_equal": mi.max_abs == rec.max_abs, "col_span_equal": mi.col_span == rec.max_col.max(l.instance.used_cols()),
            "nnz_equal": mi.matrices().iter().zip(&rec.mats).all(|(a, b)| a.nnz() as u64 == b.nnz),
            "memory_seconds": t.elapsed().as_secs_f64(),
        });
        // The compact files decode to the memory loader's canonical matrices, entry for entry.
        let mut same = true;
        for (i, mat) in mi.matrices().iter().enumerate() {
            let cm = Cmat::open(&out.join(format!("{}.cmat", MATRIX_LABELS[i])))?;
            if cm.to_csr()? != **mat {
                same = false;
            }
        }
        cmp["decoded_equal"] = json!(same);
        if let Some(sp) = &opts.statement {
            let st = super::instance::Statement::from_bytes(&std::fs::read(sp).map_err(|e| e.to_string())?)?;
            mi.check_statement(&st)?;
            cmp["instance_digest"] = json!(hex(&mi.digest(&st)));
            cmp["params_frame_sha256"] = json!(hex(&transcript::hash_frames(&[&mi.params_bytes()])));
        }
        report["memory"] = cmp;
    }
    Ok(report)
}

/// `ni-v2-shape --check <shape>`: open the record and re-hash every compact file (one pass each).
pub fn check_shape(path: &Path) -> Result<Value, String> {
    let t = Instant::now();
    let sh = ShapeStream::open(path)?;
    let mut out = Vec::new();
    for (i, cm) in sh.files.iter().enumerate() {
        let sha = cm.pass_seq(&sh.opts, |ch| cm.for_rows(ch, |_, _| Ok(())))?;
        if sha != sh.rec.mats[i].sha256 {
            return Err(format!("{}: hashes to {}…, the record says {}…", cm.path.display(), &hex(&sha)[..16], &hex(&sh.rec.mats[i].sha256)[..16]));
        }
        out.push(json!({"file": sh.rec.mats[i].file, "sha256": hex(&sha), "bytes": cm.file_len}));
    }
    Ok(json!({"shape": sh.dir.display().to_string(), "record_sha256": hex(&sh.rec.record_sha256), "files": out, "ok": true, "seconds": t.elapsed().as_secs_f64()}))
}

// ----------------------------------------------------------------- the lean prover's passes (additions only)

/// **For the lean prover's column table (pass 4):** one pass over one compact
/// file in batches of `per_batch` whole chunks (`0`: batches of at most `opts.batch_bytes`, at least
/// one chunk), each batch handed whole to `f` on this thread (`f(chunks)`: the batch's chunks in
/// order), while a reader thread reads and hashes the next ones in file order (at most two batches
/// wait in the channel, as in [`Cmat::pass_par`]). `f` may run its own parallel work over the batch
/// (the column table's two-phase bucket sort needs the whole batch at once). Returns the file's
/// SHA-256 (every byte, in file order). The first error stops the pass.
pub fn pass_batches<F>(cm: &Cmat, opts: &PassOpts, per_batch: usize, mut f: F) -> Result<[u8; 32], String>
where
    F: FnMut(&[Chunk]) -> Result<(), String>,
{
    std::thread::scope(|s| {
        let (tx, rx) = mpsc::sync_channel::<(usize, usize, Vec<u8>)>(2);
        let reader = s.spawn(move || cm.read_batches_by(opts, per_batch, |c0, cnt, buf| tx.send((c0, cnt, buf)).map_err(|_| "the pass stopped".to_string())));
        let mut err: Option<String> = None;
        {
            let rx = rx;
            for (c0, cnt, buf) in rx.iter() {
                let base = cm.off[c0];
                let chunks: Vec<Chunk> = (c0..c0 + cnt).map(|i| cm.chunk(i, &buf[(cm.off[i] - base) as usize..(cm.off[i + 1] - base) as usize])).collect();
                if let Err(e) = f(&chunks) {
                    err = Some(e);
                    break;
                }
            }
        }
        let digest = reader.join().map_err(|_| "the reader thread panicked".to_string())?;
        if let Some(e) = err {
            return Err(e);
        }
        digest
    })
}
