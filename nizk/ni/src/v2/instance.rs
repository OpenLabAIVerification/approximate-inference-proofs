//! The v2 instance and statement (docs/PROTOCOL.md §1.1, §3), `assert_parameters()` (§3.11), the format check
//! (§3.8), `H(instance)` (§4.8) and `serialize(params)` (§6.1).
//!
//! **Grids.** `D_x = 2^{F_x}` (activations), `D_θ = 2^{F_θ}` (weights), `D_c = 2^{F_c}` (matrix
//! coefficients); `D_g = max(D_x, D_θ)` and `G = D_c²·D_g²`. Matrix entries are `i128` numerators
//! over `D_c`; public values are `i128` numerators over `D_g`.
//!
//! **Columns.** `n = 2^k`, little-endian. The weight block is the columns `c*_θ·n_θ + x`, the
//! witness block `c*_w·n_w + x`; the product blocks are the images of their one-piece placements
//! (`super::prod`); every other column is public, with a value only inside a public
//! segment (the constant 1, `in`, `out`) and `0` elsewhere.
//!
//! **Rows.** Two structures over the same assignment, each a triple of sparse matrices in
//! canonical form: the approximate rows `(A, B, C)` and the exact rows `(A^ex, B^ex, C^ex)`. The
//! rounding blocks' rows are rows of the approximate structure held as descriptors, with no
//! explicit entry. An instance in the format of docs/FORMAT.md carries both
//! structures (`super::format`). Micro-benchmarks can still be built from a v1 export and a
//! class file: a row's index in its structure is its rank among the rows
//! of its class, in the export's order ([`Instance::from_v1_export`]).

use std::ops::Range;
use std::path::Path;

use bitz::typed::{self, Oracle, Split};
use parse::mat::{Matrix, MatrixData};
use rayon::prelude::*;
use rug::Rational;
use spain::inputs::{Metadata, R1CSMatrices};
use transcript::FrameHasher;

use super::margin::{self, MarginBlock};
use super::oracle::ThetaPin;
use super::place::{DyadicTril, Placement, Support};
use super::prod::{Factor, ProdBlock, PublicRule, RoundBlock, public_entries, token_list};
use super::template::Template;
use super::tmpl;
use crate::public::{Kind, Prompt, PublicLayout};
use crate::statement::integer_bytes;

/// `N_X = 2^96` bounds every matrix numerator (docs/PROTOCOL.md §3.11, as in v1).
pub const N_X_BITS: u32 = 96;
/// `R_pub = 2^24` bounds the magnitude of every public value (docs/PROTOCOL.md §3.8).
pub const R_PUB_BITS: u32 = 24;
/// `F_c ≤ 103` (docs/PROTOCOL.md §3.11).
pub const F_C_MAX: u32 = 103;
/// `r_0 ≤ 58` (docs/PROTOCOL.md §3.11, the round-1 bound's hypothesis).
pub const R0_MAX: i64 = 58;

/// The three grids of docs/PROTOCOL.md §3.1, by their exponents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grids {
    pub f_x: u32,
    pub f_theta: u32,
    pub f_c: u32,
}

impl Grids {
    /// `F_g = log D_g`, `D_g = max(D_x, D_θ)`.
    pub fn f_g(&self) -> u32 {
        self.f_x.max(self.f_theta)
    }
    /// `log(D_c·D_g)`: a row sum `(Mz)_r` is an integer over `D_c·D_g`, and `G` is its square.
    pub fn row_bits(&self) -> u32 {
        self.f_c + self.f_g()
    }
}

/// An oracle block of the column cube: the columns `c_star·2^k + x`, `x < 2^k`, with the
/// variables at `x < n_used`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub c_star: u64,
    pub k: usize,
    pub n_used: u64,
}

impl Block {
    pub fn n(&self) -> u64 {
        1u64 << self.k
    }
    /// The column of position `x`. Only for a block that [`Block::checked_cols`] accepted
    /// (`c_star·2^k` is computed unchecked here).
    pub fn col(&self, x: u64) -> u64 {
        self.c_star * self.n() + x
    }
    pub fn cols(&self) -> Range<u64> {
        self.col(0)..self.col(0) + self.n()
    }
    /// `[c_star·2^k, (c_star + 1)·2^k)` with checked arithmetic, or `None` when `k ≥ 64` or the
    /// range passes `2^64` (in a release build the unchecked product wraps).
    pub fn checked_cols(&self) -> Option<Range<u64>> {
        if self.k >= 64 {
            return None;
        }
        let start = self.c_star.checked_mul(1u64 << self.k)?;
        let end = start.checked_add(1u64 << self.k)?;
        Some(start..end)
    }
    /// One past the last used column, `c_star·2^k + n_used`, in `u128` (never wraps).
    fn used_end(&self) -> u128 {
        if self.k >= 64 {
            return u128::MAX;
        }
        ((self.c_star as u128) << self.k).saturating_add(self.n_used as u128)
    }
}

/// The layouts bound by item 6 of `H(instance)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub k: usize,
    pub theta: Block,
    pub w: Block,
    pub c_one: u64,
}

impl Layout {
    /// The layout the loader gives a v1 export (an instance directory carries the layout the
    /// compiler fixed). The public values keep their v1 positions, the columns `[0, pub_len)`,
    /// with the constant 1 at column 0. The two oracle blocks follow in order of size, the
    /// smaller first (`θ` first when equal), each at the first aligned position at or after the
    /// end of what precedes it. `k` is the least with every block inside `[0, 2^k)`.
    pub fn first_fit(pub_len: u64, theta: (usize, u64), w: (usize, u64)) -> Layout {
        let place = |end: u64, k: usize| end.div_ceil(1u64 << k);
        let theta_first = theta.0 <= w.0;
        let (c_theta, c_w);
        if theta_first {
            c_theta = place(pub_len, theta.0);
            c_w = place((c_theta + 1) << theta.0, w.0);
        } else {
            c_w = place(pub_len, w.0);
            c_theta = place((c_w + 1) << w.0, theta.0);
        }
        let end = ((c_theta + 1) << theta.0).max((c_w + 1) << w.0).max(pub_len).max(2);
        Layout {
            k: typed::ceil_log2(end as u128),
            theta: Block { c_star: c_theta, k: theta.0, n_used: theta.1 },
            w: Block { c_star: c_w, k: w.0, n_used: w.1 },
            c_one: 0,
        }
    }
}

/// The kinds of public columns that hold a value, the range column `c_R` of the
/// margin block included (docs/PROTOCOL.md §3.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PubKind {
    /// The constant 1 (the column `c_one`).
    One,
    /// A value the verifier computes from the user-level input.
    In,
    /// A value the prover claims.
    Out,
    /// The range column `c_R` of a margin block: one column with the constant value
    /// `R_w = 2^{b_w−1}/D_x`, which the verifier computes (never the prover's).
    Range,
}

impl PubKind {
    /// The tag hashed in item 8 of `H(instance)`.
    pub fn tag(self) -> &'static str {
        match self {
            PubKind::One => "one",
            PubKind::In => "in",
            PubKind::Out => "out",
            PubKind::Range => "range",
        }
    }
}

/// `len` consecutive public columns from `col0`, in the order of the statement's public values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PubSegment {
    pub kind: PubKind,
    pub name: String,
    pub col0: u64,
    pub len: usize,
}

/// A sparse matrix in canonical form: rows in order, within a row the columns strictly
/// increasing, no zero entry. Numerators over `D_c`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Csr {
    pub rows: usize,
    /// `row_ptr[r]..row_ptr[r+1]` are row `r`'s entries.
    pub row_ptr: Vec<u64>,
    pub cols: Vec<u32>,
    pub vals: Vec<i128>,
}

impl Csr {
    /// From entries `(row, col, numerator)` in any order: sorted, duplicates summed, zeros dropped.
    pub fn from_entries(rows: usize, mut e: Vec<(u32, u32, i128)>) -> Result<Csr, String> {
        if rows as u64 > 1u64 << 32 {
            return Err(format!("a structure with {rows} rows: more than 2^32"));
        }
        e.par_sort_unstable_by_key(|x| (x.0, x.1));
        let mut row_ptr = vec![0u64; rows + 1];
        let mut cols: Vec<u32> = Vec::with_capacity(e.len());
        let mut vals: Vec<i128> = Vec::with_capacity(e.len());
        let mut last: Option<(u32, u32)> = None;
        let mut owner: Vec<u32> = Vec::with_capacity(e.len());
        for (r, c, v) in e {
            if r as usize >= rows {
                return Err(format!("matrix entry in row {r} of a structure with {rows} rows"));
            }
            if last == Some((r, c)) {
                let x = vals.last_mut().unwrap();
                *x = x.checked_add(v).ok_or("matrix entry overflow")?;
            } else {
                cols.push(c);
                vals.push(v);
                owner.push(r);
                last = Some((r, c));
            }
        }
        // Drop zeros, then count per row.
        let mut w = 0;
        for i in 0..vals.len() {
            if vals[i] != 0 {
                cols[w] = cols[i];
                vals[w] = vals[i];
                owner[w] = owner[i];
                w += 1;
            }
        }
        cols.truncate(w);
        vals.truncate(w);
        owner.truncate(w);
        for r in &owner {
            row_ptr[*r as usize + 1] += 1;
        }
        for r in 0..rows {
            row_ptr[r + 1] += row_ptr[r];
        }
        Ok(Csr { rows, row_ptr, cols, vals })
    }

    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    pub fn row(&self, r: usize) -> (&[u32], &[i128]) {
        let (a, b) = (self.row_ptr[r] as usize, self.row_ptr[r + 1] as usize);
        (&self.cols[a..b], &self.vals[a..b])
    }

    pub fn max_abs(&self) -> u128 {
        self.vals.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0)
    }

    /// `H("matrix-v2" ‖ label ‖ rows ‖ width ‖ count ‖ entries)`, every field framed, the entries
    /// in canonical order, each `row u64 ‖ col u64 ‖ numerator i128`, little-endian (v1's canonical
    /// sparse form with the row count, docs/PROTOCOL.md §4.8). `width = n = 2^k`.
    pub fn digest(&self, label: &str, width: u64) -> [u8; 32] {
        let mut h = FrameHasher::new();
        h.field(b"matrix-v2");
        h.field(label.as_bytes());
        h.field(&(self.rows as u64).to_le_bytes());
        h.field(&width.to_le_bytes());
        h.field(&(self.nnz() as u64).to_le_bytes());
        h.begin_field(self.nnz() as u64 * 32);
        const CHUNK: usize = 1 << 16;
        let mut buf = Vec::with_capacity(CHUNK + 32);
        for r in 0..self.rows {
            let (cols, vals) = self.row(r);
            for (c, v) in cols.iter().zip(vals) {
                buf.extend_from_slice(&(r as u64).to_le_bytes());
                buf.extend_from_slice(&(*c as u64).to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            if buf.len() >= CHUNK {
                h.piece(&buf);
                buf.clear();
            }
        }
        h.piece(&buf);
        h.finish()
    }

    /// [`Csr::digest`] of the matrix of `rows` rows without an entry, without its `rows + 1` row
    /// pointers: item 1 of an instance whose rows are all templates, descriptors or zero
    /// (`Instance::no_remainder`).
    pub fn digest_empty(label: &str, rows: usize, width: u64) -> [u8; 32] {
        let mut h = FrameHasher::new();
        h.field(b"matrix-v2");
        h.field(label.as_bytes());
        h.field(&(rows as u64).to_le_bytes());
        h.field(&width.to_le_bytes());
        h.field(&0u64.to_le_bytes());
        h.begin_field(0);
        h.finish()
    }

    /// A *hollow* matrix, the row count of a matrix
    /// that is not held in memory (stream mode: the verifier reads it from the compact files of
    /// `super::stream`, and its digest and its checks come from the shape record). A matrix built
    /// by [`Csr::from_entries`] always has `rows + 1` row pointers, so an empty `row_ptr` marks a
    /// hollow one and nothing else.
    pub fn hollow(rows: usize) -> Csr {
        Csr { rows, row_ptr: Vec::new(), cols: Vec::new(), vals: Vec::new() }
    }

    /// Whether this is a [`Csr::hollow`] matrix (no row pointer: no entry is held).
    pub fn is_hollow(&self) -> bool {
        self.row_ptr.is_empty()
    }
}

/// What `H(instance)` and the loader take from the six matrices when they are not held
/// (stream mode): the six digests of item 1 (each as [`Csr::digest`] computes it), the largest
/// `|numerator|` (the `N_X` check), one past the largest column any matrix names (the column span
/// of the verifier's tables), and the entry counts. The shape record of `super::stream` holds them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixFacts {
    pub digests: [[u8; 32]; 6],
    pub max_abs: u128,
    /// One past the largest column of the six matrices (0 when they have no entry).
    pub max_col: usize,
    pub nnz: [u64; 6],
}

impl MatrixFacts {
    /// Facts that stand for nothing: the shape tool loads an instance's descriptors with these
    /// before it has read the matrices (its digests are never hashed into a transcript).
    pub fn placeholder() -> MatrixFacts {
        MatrixFacts { digests: [[0u8; 32]; 6], max_abs: 0, max_col: 0, nnz: [0; 6] }
    }

    /// The facts of six matrices without an entry, `m` rows in the approximate structure and `m_ex`
    /// in the exact one, over `2^k` columns.
    pub fn empty(m: usize, m_ex: usize, k: usize) -> MatrixFacts {
        let digests = std::array::from_fn(|i| Csr::digest_empty(MATRIX_LABELS[i], if i < 3 { m } else { m_ex }, 1 << k));
        MatrixFacts { digests, max_abs: 0, max_col: 0, nnz: [0; 6] }
    }
}

/// One R1CS structure: three matrices with the same number of rows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Structure {
    pub a: Csr,
    pub b: Csr,
    pub c: Csr,
}

impl Structure {
    pub fn rows(&self) -> usize {
        self.a.rows
    }
    pub fn empty() -> Structure {
        let z = || Csr { rows: 0, row_ptr: vec![0], cols: vec![], vals: vec![] };
        Structure { a: z(), b: z(), c: z() }
    }
}

/// The labels of the six matrices, in the order `M_0, …, M_5` of docs/PROTOCOL.md §4.4.
pub const MATRIX_LABELS: [&str; 6] = ["A", "B", "C", "Aex", "Bex", "Cex"];

/// The parameters of a run that the instance binds besides its structure.
#[derive(Clone, Debug, PartialEq)]
pub struct RunParams {
    pub grids: Grids,
    /// `b_w`, the exact width of the witness oracle.
    pub b_w: u32,
    pub eps: Rational,
    /// `θ_split` of the witness oracle's shape (the weight oracle's is pinned with `cm`).
    pub split: Split,
}

/// The verifier's own build of the instance: everything but the public values.
#[derive(Clone)]
pub struct Instance {
    pub par: RunParams,
    pub layout: Layout,
    pub pubsegs: Vec<PubSegment>,
    /// The approximate rows `(A, B, C)`, `m` rows.
    pub approx: Structure,
    /// The exact rows `(A^ex, B^ex, C^ex)`, `m_ex` rows.
    pub exact: Structure,
    /// `s = max(⌈log m⌉, ⌈log m_ex⌉)`, at least 1: both structures are padded to `2^s` rows.
    pub s: usize,
    /// The pinned weight commitment and its parameters.
    pub theta: ThetaPin,
    /// The witness oracle's parameters.
    pub w: typed::Params,
    /// The digests of the six matrices, in order.
    pub mat_digests: [[u8; 32]; 6],
    /// The largest `|a|` among all matrix numerators.
    pub max_abs: u128,
    /// The export's row of each approximate row and of each exact row (diagnostics only; empty
    /// for an instance that was not built from an export).
    pub approx_src: Vec<u32>,
    pub exact_src: Vec<u32>,
    /// The v1 export's public layout, from which the verifier derives `in` (None for an instance
    /// that was not built from an export).
    pub v1_public: Option<PublicLayout>,
    /// One past the last column that holds a value or that a matrix entry names: the length of
    /// the prover's and the verifier's column tables.
    pub col_span: usize,
    /// The product blocks `p = 0, 1, …` (docs/PROTOCOL.md §3.5) and their rounding blocks, one per product
    /// block in the same order (a choice of docs/FORMAT.md §6). Empty for an instance without product blocks.
    pub prod: Vec<ProdBlock>,
    pub round: Vec<RoundBlock>,
    /// The prompt's token ids, the verifier's own input (item 8), and the number of reply ids a
    /// statement must claim (docs/PROTOCOL.md §3.8). Empty and 0 for an instance with no token.
    pub prompt_ids: Vec<u64>,
    pub reply_len: usize,
    /// The values of each public segment that the instance fixes itself (`in`), in the order of
    /// `pubsegs`; empty for an instance built from a v1 export (its `in` is derived from the
    /// prompt, [`Instance::statement`]).
    pub in_values: Vec<Option<Vec<i128>>>,
    /// The margin block (docs/PROTOCOL.md §3.7): `n_dec·V` exact rows held as
    /// a descriptor, the margin values and the range column. `None` for an instance without one,
    /// whose digest has no item 4b.
    pub margin: Option<MarginBlock>,
    /// The templates (docs/PROTOCOL.md §3.12), as the loader parsed them: the digest (item 1b), the checks and the
    /// evaluation all read this list. Empty for an instance without them, whose digest has no
    /// item 1b.
    pub templates: Vec<Template>,
    /// The templates' names and parameters, for messages and the loader's `param` check; never
    /// hashed. Empty, or one per template.
    pub template_names: Vec<tmpl::Names>,
    /// The six explicit matrices have no entry (`remainder: "none"`): they are hollow, item 1 has
    /// the digests of empty matrices, and there is nothing to evaluate or to check in them. Set by
    /// the loader for `"none"` and by nothing else. Never inferred from hollow matrices: a
    /// streamed instance is hollow and has entries, and the prover drops its matrices.
    pub no_remainder: bool,
}

/// The part of the statement that is not the verifier's build of the structure: the public
/// values and the token ids (docs/PROTOCOL.md §4.8, item 8).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Statement {
    /// Numerators over `D_g`, segment after segment in the order of `Instance::pubsegs`.
    pub public: Vec<i128>,
    /// The prompt's ids, then the claimed reply's ids (docs/PROTOCOL.md §3.8). Empty without tokens.
    pub prompt_ids: Vec<u64>,
    pub reply_ids: Vec<u64>,
}

const ST_MAGIC: &[u8; 4] = b"SBS2";

impl Statement {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = ST_MAGIC.to_vec();
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(self.public.len() as u32).to_le_bytes());
        for x in &self.public {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for ids in [&self.prompt_ids, &self.reply_ids] {
            out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
            for x in ids.iter() {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Statement, String> {
        let mut r = transcript::encode::Reader::new(bytes);
        if r.bytes(4)? != ST_MAGIC || r.u32()? != 2 {
            return Err("statement file: not a v2 statement".into());
        }
        let n = r.count(16)?;
        let mut public = Vec::with_capacity(n);
        for _ in 0..n {
            public.push(i128::from_le_bytes(r.bytes(16)?.try_into().unwrap()));
        }
        let mut ids = [Vec::new(), Vec::new()];
        for v in ids.iter_mut() {
            let n = r.count(8)?;
            for _ in 0..n {
                v.push(r.u64()?);
            }
        }
        r.finished()?;
        let [prompt_ids, reply_ids] = ids;
        Ok(Statement { public, prompt_ids, reply_ids })
    }
}

/// `|a| ≤ 2^24·D_g`: the tightened format check of docs/PROTOCOL.md §3.8 on one public numerator.
pub fn within_r_pub(a: i128, f_g: u32) -> bool {
    a.unsigned_abs() <= 1u128 << (R_PUB_BITS + f_g)
}

/// Field-framed bytes of one item of `H(instance)`: every field preceded by its length as a
/// `u64` little-endian; integers are `u64` little-endian (docs/PROTOCOL.md §4.8).
#[derive(Default)]
pub struct Enc(pub Vec<u8>);

impl Enc {
    pub fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.0.extend_from_slice(&(b.len() as u64).to_le_bytes());
        self.0.extend_from_slice(b);
        self
    }
    pub fn u64(&mut self, x: u64) -> &mut Self {
        self.bytes(&x.to_le_bytes())
    }
    pub fn tag(&mut self, s: &str) -> &mut Self {
        self.bytes(s.as_bytes())
    }
}

/// A placement in item 3 or 4 (docs/PROTOCOL.md §4.8): the number of pieces, then per piece `i0, i1, j0,
/// j1, inner (0 = row, 1 = col), a, base`, each a framed `u64`.
pub fn enc_placement(e: &mut Enc, pl: &Placement) {
    assert!(pl.rule.is_none(), "a packed placement is encoded by its rule's parameters (enc_rule), never by its generated pieces");
    e.u64(pl.pieces.len() as u64);
    for p in &pl.pieces {
        e.u64(p.i0).u64(p.i1).u64(p.j0).u64(p.j1).u64(p.inner.code()).u64(p.a as u64).u64(p.base);
    }
}

/// The parameters of a `dyadic-tril` placement (docs/PROTOCOL.md §4.8): `R`, `C` (`u64`), `d` (`i64`),
/// `inner` (as a piece encodes it: 0 = row, 1 = col), `τ` (`u64`), `B` (`u64`), each framed.
pub fn enc_rule(e: &mut Enc, r: &DyadicTril) {
    e.u64(r.r).u64(r.c);
    e.bytes(&r.d.to_le_bytes());
    e.u64(r.inner.code()).u64(r.tau).u64(r.base);
}

/// A placement of a supported rounding block (docs/PROTOCOL.md §4.8): a kind and its fields. The kind `pieces`,
/// then the unsupported placement (the number of pieces, then the pieces); or the kind `dyadic-tril`,
/// then the rule's six parameters.
pub fn enc_placement_kind(e: &mut Enc, pl: &Placement) {
    match &pl.rule {
        None => {
            e.tag("pieces");
            enc_placement(e, pl);
        }
        Some(r) => {
            e.tag(DyadicTril::NAME);
            enc_rule(e, r);
        }
    }
}

/// A factor in item 3: `theta` / `w` and the placement; with a support (docs/PROTOCOL.md §4.8) `theta-supp` /
/// `w-supp`, the placement, the rule's name and its parameters (`tril`: `d` as an `i64`);
/// `public`, the rule's name, `first`, `count`, `stride` (docs/PROTOCOL.md §4.8). A packed
/// factor is `theta-packed` / `w-packed`, the rule's name `dyadic-tril`, and its six parameters
/// (no piece and no support field: the support is the rule's set).
pub fn enc_factor(e: &mut Enc, f: &Factor) {
    e.tag(f.tag());
    match f {
        Factor::Committed { place: Placement { rule: Some(r), .. }, .. } => {
            e.tag(DyadicTril::NAME);
            enc_rule(e, r);
        }
        Factor::Committed { place, support, .. } => {
            enc_placement(e, place);
            match support {
                None => {}
                Some(Support::Tril(d)) => {
                    e.tag("tril");
                    e.bytes(&d.to_le_bytes());
                }
            }
        }
        Factor::Public { rule, first, count, stride } => {
            e.tag(rule.name()).u64(*first).u64(*count).u64(*stride);
        }
    }
}

/// Read a class file: comment lines `#…`, then one line `first_row length class` per maximal
/// run, `class` being `e` (exact) or `a` (approximate). The runs must cover `[0, m)` in order
/// with no gap. Returns one byte per row, 1 for exact.
pub fn read_class_file(path: &Path, m: usize) -> Result<Vec<u8>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("class file {}: {e}", path.display()))?;
    parse_classes(&text, m)
}

pub fn parse_classes(text: &str, m: usize) -> Result<Vec<u8>, String> {
    let mut cls = vec![0u8; m];
    let mut next = 0usize;
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let bad = || format!("class file, line {}: expected `first length class`", ln + 1);
        let mut it = line.split_whitespace();
        let first: usize = it.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
        let len: usize = it.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
        let c = match it.next() {
            Some("e") => 1u8,
            Some("a") => 0u8,
            _ => return Err(bad()),
        };
        if it.next().is_some() || first != next || len == 0 || first + len > m {
            return Err(format!("class file, line {}: the runs do not cover [0, {m}) in order without a gap", ln + 1));
        }
        cls[first..first + len].fill(c);
        next = first + len;
    }
    if next != m {
        return Err(format!("class file: the runs cover [0, {next}), the export has {m} rows"));
    }
    Ok(cls)
}

fn coo_entries(m: &Matrix<i128>) -> Result<&[(usize, usize, i128)], String> {
    match m.data() {
        MatrixData::COO(v) => Ok(v.as_slice()),
        MatrixData::Dense(_) => Err("expected a sparse (COO) matrix".into()),
    }
}

impl Instance {
    /// Assemble an instance from its parts and compute the digests of its matrices. The checks
    /// are [`Instance::assert_parameters`]'s, which prover and verifier both run.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        par: RunParams,
        layout: Layout,
        pubsegs: Vec<PubSegment>,
        approx: Structure,
        exact: Structure,
        theta: ThetaPin,
    ) -> Result<Instance, String> {
        let w = typed::Params::new(Oracle::W, par.b_w, layout.w.n_used, layout.w.k, par.grids.f_x, par.split)?;
        let (m, m_ex) = (approx.rows(), exact.rows());
        let s = typed::ceil_log2(m.max(1) as u128).max(typed::ceil_log2(m_ex.max(1) as u128)).max(1);
        let width = 1u64 << layout.k;
        let mats = [&approx.a, &approx.b, &approx.c, &exact.a, &exact.b, &exact.c];
        let dig: Vec<[u8; 32]> = mats.par_iter().zip(MATRIX_LABELS.par_iter()).map(|(m, l)| m.digest(l, width)).collect();
        let max_abs = mats.iter().map(|m| m.max_abs()).max().unwrap_or(0);
        let max_col = mats.iter().filter_map(|m| m.cols.par_iter().max().copied()).max().map_or(0, |c| c as usize + 1);
        let mut inst = Instance {
            par,
            layout,
            pubsegs,
            approx,
            exact,
            s,
            theta,
            w,
            mat_digests: dig.try_into().unwrap(),
            max_abs,
            approx_src: vec![],
            exact_src: vec![],
            v1_public: None,
            col_span: 0,
            prod: vec![],
            round: vec![],
            prompt_ids: vec![],
            reply_len: 0,
            in_values: vec![],
            margin: None,
            templates: vec![],
            template_names: vec![],
            no_remainder: false,
        };
        inst.col_span = max_col.max(inst.used_cols());
        Ok(inst)
    }

    /// Stream mode: [`Instance::from_parts`] without the matrices. The two structures
    /// are hollow ([`Csr::hollow`], `rows = (m, m_ex)`), and the digests, `max_abs` and the column
    /// span come from `facts` (the shape record). Everything else is computed as `from_parts`
    /// computes it. After [`Instance::with_products`] the caller sets `col_span` to
    /// `facts.max_col.max(used_cols())` again (`with_products` recomputes it from the matrices).
    pub fn from_parts_facts(par: RunParams, layout: Layout, pubsegs: Vec<PubSegment>, rows: (usize, usize), theta: ThetaPin, facts: &MatrixFacts) -> Result<Instance, String> {
        let w = typed::Params::new(Oracle::W, par.b_w, layout.w.n_used, layout.w.k, par.grids.f_x, par.split)?;
        let (m, m_ex) = rows;
        let s = typed::ceil_log2(m.max(1) as u128).max(typed::ceil_log2(m_ex.max(1) as u128)).max(1);
        let hollow = |r: usize| Structure { a: Csr::hollow(r), b: Csr::hollow(r), c: Csr::hollow(r) };
        let mut inst = Instance {
            par,
            layout,
            pubsegs,
            approx: hollow(m),
            exact: hollow(m_ex),
            s,
            theta,
            w,
            mat_digests: facts.digests,
            max_abs: facts.max_abs,
            approx_src: vec![],
            exact_src: vec![],
            v1_public: None,
            col_span: 0,
            prod: vec![],
            round: vec![],
            prompt_ids: vec![],
            reply_len: 0,
            in_values: vec![],
            margin: None,
            templates: vec![],
            template_names: vec![],
            no_remainder: false,
        };
        inst.col_span = facts.max_col.max(inst.used_cols());
        Ok(inst)
    }

    /// Whether the instance holds no matrices (stream mode, or no remainder; [`Csr::hollow`]).
    pub fn is_hollow(&self) -> bool {
        self.matrices().iter().any(|m| m.is_hollow())
    }

    /// The same instance with hollow matrices (the descriptors cloned, the matrices not):
    /// what the stream mode's loader builds from the same files, for the tests of the split of
    /// [`Instance::assert_parameters`].
    pub fn hollow_copy(&self) -> Instance {
        let hollow = |st: &Structure| Structure { a: Csr::hollow(st.a.rows), b: Csr::hollow(st.b.rows), c: Csr::hollow(st.c.rows) };
        Instance {
            par: self.par.clone(),
            layout: self.layout,
            pubsegs: self.pubsegs.clone(),
            approx: hollow(&self.approx),
            exact: hollow(&self.exact),
            s: self.s,
            theta: self.theta.clone(),
            w: self.w.clone(),
            mat_digests: self.mat_digests,
            max_abs: self.max_abs,
            approx_src: vec![],
            exact_src: vec![],
            v1_public: self.v1_public.clone(),
            col_span: self.col_span,
            prod: self.prod.clone(),
            round: self.round.clone(),
            prompt_ids: self.prompt_ids.clone(),
            reply_len: self.reply_len,
            in_values: self.in_values.clone(),
            margin: self.margin.clone(),
            templates: self.templates.clone(),
            template_names: self.template_names.clone(),
            no_remainder: self.no_remainder,
        }
    }

    /// Add the product blocks and their rounding blocks (docs/PROTOCOL.md §3.5, §3.6). The checks are
    /// [`Instance::assert_parameters`]'s.
    pub fn with_products(mut self, prod: Vec<ProdBlock>, round: Vec<RoundBlock>) -> Instance {
        self.prod = prod;
        self.round = round;
        let max_col = self.matrices().iter().filter_map(|m| m.cols.par_iter().max().copied()).max().map_or(0, |c| c as usize + 1);
        self.col_span = max_col.max(self.used_cols());
        self
    }

    /// The same instance with every support removed: what a prover that reads the full
    /// rectangle computes with (the tests' cheating provers). Its digest differs.
    pub fn without_supports(&self) -> Instance {
        let mut v = self.clone();
        for b in v.prod.iter_mut() {
            b.left = b.left.without_support();
            b.right = b.right.without_support();
        }
        v
    }

    /// The instance of a v1 export under v2 (no product block, the dummy weight oracle
    /// of docs/PROTOCOL.md §3.9). `mats` are the export's matrices as numerators over `D_c`; `class[r] = 1`
    /// marks row `r` exact. The layout is [`Layout::first_fit`]; the v1 index `j` of `z` becomes
    /// the public column `j` for `j < pub_len` and the witness position `j − pub_len` otherwise.
    pub fn from_v1_export(
        mats: &R1CSMatrices<i128>,
        meta: &Metadata,
        public: PublicLayout,
        class: &[u8],
        par: RunParams,
        theta: ThetaPin,
    ) -> Result<Instance, String> {
        if meta.num_random_values != 0 || meta.num_secondary_witness_values != 0 || meta.num_secondary_constraint_variables != 0 {
            return Err("out of scope: the export has verifier randomness or a secondary witness".into());
        }
        let (pub_len, wit_len) = (meta.num_public_values, meta.num_witness_values);
        let (m, n) = (mats.a.height(), mats.a.width());
        if pub_len + wit_len != n || pub_len == 0 || wit_len == 0 {
            return Err(format!("layout: {pub_len} public + {wit_len} witness values, n = {n}"));
        }
        if class.len() != m {
            return Err(format!("the class file has {} rows, the export {m}", class.len()));
        }
        if public.pub_len != pub_len {
            return Err("public_layout.json does not match the export's public length".into());
        }
        let k_w = typed::ceil_log2(wit_len as u128).max(1);
        let layout = Layout::first_fit(pub_len as u64, (theta.params.k, theta.params.n_used), (k_w, wit_len as u64));
        if layout.k > 32 {
            return Err(format!("hypothesis: n = 2^{} > 2^32", layout.k));
        }
        let mut pubsegs = Vec::with_capacity(public.segments.len());
        for s in &public.segments {
            let kind = match s.kind {
                Kind::One => PubKind::One,
                Kind::Input => PubKind::In,
                Kind::Output => PubKind::Out,
                Kind::Lookup(_) => {
                    return Err("out of scope for a v1 export: the export has a public lookup (a product block in an instance directory, docs/FORMAT.md)".into());
                }
            };
            pubsegs.push(PubSegment { kind, name: s.name.clone(), col0: s.offset as u64, len: s.len });
        }
        // Row r of the export → (class, rank among its class).
        let mut rank = vec![0u32; m];
        let (mut approx_src, mut exact_src) = (Vec::new(), Vec::new());
        for (r, c) in class.iter().enumerate() {
            let dst = if *c == 1 { &mut exact_src } else { &mut approx_src };
            rank[r] = dst.len() as u32;
            dst.push(r as u32);
        }
        let col_of = |j: usize| -> u32 {
            if j < pub_len { j as u32 } else { layout.w.col((j - pub_len) as u64) as u32 }
        };
        let split = |mat: &Matrix<i128>| -> Result<(Csr, Csr), String> {
            let (mut ea, mut ee) = (Vec::new(), Vec::new());
            for (r, c, v) in coo_entries(mat)? {
                if *r >= m || *c >= n {
                    return Err("matrix entry outside the export's shape".into());
                }
                let e = (rank[*r], col_of(*c), *v);
                if class[*r] == 1 { ee.push(e) } else { ea.push(e) }
            }
            Ok((Csr::from_entries(approx_src.len(), ea)?, Csr::from_entries(exact_src.len(), ee)?))
        };
        let ((a, aex), ((b, bex), (c, cex))) = {
            let (ra, (rb, rc)) = rayon::join(|| split(&mats.a), || rayon::join(|| split(&mats.b), || split(&mats.c)));
            (ra?, (rb?, rc?))
        };
        let mut inst = Instance::from_parts(par, layout, pubsegs, Structure { a, b, c }, Structure { a: aex, b: bex, c: cex }, theta)?;
        inst.approx_src = approx_src;
        inst.exact_src = exact_src;
        inst.v1_public = Some(public);
        Ok(inst)
    }

    pub fn m(&self) -> usize {
        self.approx.rows()
    }
    pub fn m_ex(&self) -> usize {
        self.exact.rows()
    }
    /// `κ = max_p ⌈log₂ K_p⌉` (docs/PROTOCOL.md §3.5.1), the number of rounds of the product sum-check; 0 without
    /// product blocks.
    pub fn kappa(&self) -> usize {
        self.prod.iter().map(|b| typed::ceil_log2(b.k as u128)).max().unwrap_or(0)
    }
    /// The six matrices `M_0, …, M_5 = A, B, C, A^ex, B^ex, C^ex`.
    pub fn matrices(&self) -> [&Csr; 6] {
        [&self.approx.a, &self.approx.b, &self.approx.c, &self.exact.a, &self.exact.b, &self.exact.c]
    }
    /// The number of public values of the statement.
    pub fn pub_len(&self) -> usize {
        self.pubsegs.iter().map(|s| s.len).sum()
    }
    /// One past the last column that can hold a nonzero value (the product columns included).
    /// Computed from the descriptors' bounds in `u128` and saturated, so that it never wraps and
    /// never allocates, whatever the descriptors hold: `from_parts` and `with_products` call it
    /// before `assert_parameters()` has checked them. For an instance that
    /// passed `assert_parameters()` it is at most `2^k`.
    pub fn used_cols(&self) -> usize {
        let l = &self.layout;
        let pubs = self.pubsegs.iter().map(|s| (s.col0 as u128).saturating_add(s.len as u128)).max().unwrap_or(0);
        let prods = self.prod.iter().map(|b| b.block.end_u128().unwrap_or(u128::MAX)).max().unwrap_or(0);
        let end = pubs.max(l.theta.used_end()).max(l.w.used_end()).max(prods);
        usize::try_from(end).unwrap_or(usize::MAX)
    }

    /// The image of every product block in the column cube, as sorted runs `[start, start + len)`.
    pub fn product_runs(&self) -> Vec<(u64, u64)> {
        let mut runs: Vec<(u64, u64)> = self.prod.iter().flat_map(|b| b.block.runs()).collect();
        runs.sort_unstable();
        runs
    }

    /// The number of committed factors (the values of `prod/factors`).
    pub fn committed_factors(&self) -> usize {
        self.prod.iter().map(|b| b.left.is_committed() as usize + b.right.is_committed() as usize).sum()
    }
    /// `r_0 = log R_0`, `R_0 = max(1, 2^24, R_w, R_θ)` with `R_⋆ = 2^{b_⋆−1−F_⋆}` (docs/PROTOCOL.md §3.11).
    pub fn r0(&self) -> i64 {
        (R_PUB_BITS as i64).max(self.w.log_r()).max(self.theta.params.log_r())
    }

    /// `assert_parameters()` (docs/PROTOCOL.md §3.11): the hypotheses of the theorems that depend on the
    /// instance, checked by prover and verifier before the transcript starts. The per-opening
    /// hypotheses were checked when the two `typed::Params` were built; their budgets are
    /// asserted by [`super::budget::check`].
    ///
    /// It is split in two, with the same checks in the same order: the *descriptor checks*
    /// ([`Instance::assert_descriptors`], per proof in stream mode) and the *matrix checks* (`N_X`
    /// over the numerators; no explicit entry in a rounding row; every column inside the cube, on
    /// no unused oracle position and on no product column; the margin block's two), which read the
    /// six matrices. In memory mode both run here, as before. A hollow instance (stream mode) is
    /// refused here: its matrix checks were made once, when its shape record was made
    /// (`super::stream`), against the descriptors the record's frame digest binds. A hollow
    /// instance whose matrices have no entry (`no_remainder`) passes here: the matrix checks
    /// read entries, and there are none.
    ///
    /// The templates are checked last ([`tmpl::check`], docs/PROTOCOL.md §3.11), in both parts.
    pub fn assert_parameters(&self) -> Result<(), String> {
        if self.is_hollow() && !self.no_remainder {
            return Err("assert_parameters: the instance holds no matrices (stream mode): its matrix checks are the shape record's; use assert_descriptors and the record's frame".into());
        }
        self.check_parameters()
    }

    /// The descriptor checks of [`Instance::assert_parameters`], in its order, without
    /// the matrix checks (every check that reads a matrix entry is vacuous on a hollow matrix; the
    /// `N_X` check reads `max_abs`, which a hollow instance takes from its shape record). On an
    /// instance that holds its matrices it runs on a hollow copy.
    pub fn assert_descriptors(&self) -> Result<(), String> {
        if self.is_hollow() { self.check_parameters() } else { self.hollow_copy().check_parameters() }
    }

    /// The body of [`Instance::assert_parameters`] (the matrix checks skip a hollow
    /// matrix).
    fn check_parameters(&self) -> Result<(), String> {
        let (l, g) = (&self.layout, &self.par.grids);
        // Sizes.
        if self.m() as u64 > 1 << 32 || self.m_ex() as u64 > 1 << 32 || l.k > 32 {
            return Err("assert_parameters: m, m_ex, n ≤ 2^32".into());
        }
        if self.s < 1 || self.m() > 1 << self.s || self.m_ex() > 1 << self.s {
            return Err("assert_parameters: s ≥ 1 and both structures fit 2^s rows".into());
        }
        if self.kappa() > 32 {
            return Err("assert_parameters: κ ≤ 32".into());
        }
        for st in [&self.approx, &self.exact] {
            if st.b.rows != st.a.rows || st.c.rows != st.a.rows {
                return Err("assert_parameters: the three matrices of a structure differ in rows".into());
            }
        }
        // Coefficients.
        if self.max_abs > 1u128 << N_X_BITS {
            return Err("assert_parameters: a matrix numerator exceeds N_X = 2^96".into());
        }
        if g.f_c > F_C_MAX {
            return Err(format!("assert_parameters: F_c = {} > {F_C_MAX}", g.f_c));
        }
        if self.par.eps <= 0 {
            return Err("assert_parameters: ε must be positive".into());
        }
        // Widths, and the grids of the two oracles.
        let (pw, pt) = (&self.w, &self.theta.params);
        if pw.oracle != Oracle::W || pt.oracle != Oracle::Theta {
            return Err("assert_parameters: the oracles' parameters are exchanged".into());
        }
        if pw.b > 128 || pt.b > 128 {
            return Err("assert_parameters: b_w, b_θ ≤ 128".into());
        }
        if pw.f_bits != g.f_x || pt.f_bits != g.f_theta || pw.b != self.par.b_w {
            return Err("assert_parameters: an oracle's grid or width differs from the instance's".into());
        }
        if (pw.k, pw.n_used) != (l.w.k, l.w.n_used) || (pt.k, pt.n_used) != (l.theta.k, l.theta.n_used) {
            return Err("assert_parameters: an oracle's size differs from its block of the layout".into());
        }
        // Implementation limit: the numerators over D_g of every value of z fit an i128.
        let f_g = g.f_g();
        if pw.b + (f_g - g.f_x) > 127 || pt.b + (f_g - g.f_theta) > 127 || R_PUB_BITS + f_g > 126 {
            return Err("assert_parameters: a value of z over D_g does not fit 127 bits (implementation limit)".into());
        }
        // Round-1 bound (docs/PROTOCOL.md §3.11): r_0 ≤ 58 and (A6^ty) per block.
        if self.r0() > R0_MAX {
            return Err(format!("assert_parameters: r_0 = {} > {R0_MAX}", self.r0()));
        }
        if self.theta.dummy {
            pt.check_dummy()?; // docs/PROTOCOL.md §3.9: b_θ ≤ F_θ + 25
        }
        for (p, b) in self.prod.iter().enumerate() {
            // K_p·R_X·R_W ≤ 2^58, with log R = b − 1 − F for a committed factor (by its oracle, also
            // with a support, docs/PROTOCOL.md §3.11) and 0 for a one-hot factor (max |X| = 1).
            let log_r = |f: &Factor| match f.oracle() {
                Some(Oracle::Theta) => pt.log_r(),
                Some(Oracle::W) => pw.log_r(),
                None => 0,
            };
            let e = R0_MAX - log_r(&b.left) - log_r(&b.right);
            if e < 0 || (e < 63 && b.k > 1u64 << e) {
                return Err(format!("assert_parameters: (A6^ty) fails for block {p}: K·R_X·R_W > 2^58"));
            }
        }
        // Structure: the two oracle blocks are aligned subcubes inside the cube, disjoint. The
        // range c_star·2^k + [0, 2^k) is computed with checked arithmetic first.
        let n = 1u64 << l.k;
        for b in [&l.theta, &l.w] {
            if b.k > l.k || b.checked_cols().is_none_or(|r| r.end > n) || b.n_used == 0 || b.n_used > b.n() {
                return Err("assert_parameters: an oracle block is not an aligned subcube of the column cube".into());
            }
        }
        let overlap = |a: &Range<u64>, b: &Range<u64>| a.start < b.end && b.start < a.end;
        if overlap(&l.theta.cols(), &l.w.cols()) {
            return Err("assert_parameters: the weight block and the witness block overlap".into());
        }
        // Product blocks (docs/PROTOCOL.md §3.5, §3.11): one piece each, covering [M] × [N] in the cube; the
        // product columns disjoint from both oracle blocks and from each other.
        if self.kappa() > 32 {
            return Err(format!("assert_parameters: κ = {} > 32", self.kappa())); // docs/PROTOCOL.md §3.11: explicit
        }
        for (p, b) in self.prod.iter().enumerate() {
            if b.m == 0 || b.k == 0 || b.n == 0 {
                return Err(format!("assert_parameters: block {p} has a zero dimension"));
            }
            Placement::one(b.block).check(b.m, b.n, l.k, n).map_err(|e| format!("assert_parameters: block {p}'s placement: {e}"))?;
        }
        let prod_runs = self.product_runs();
        for w2 in prod_runs.windows(2) {
            if w2[0].0 + w2[0].1 > w2[1].0 {
                return Err(format!("assert_parameters: two product blocks share the column {}", w2[1].0));
            }
        }
        let in_prod = |r: &Range<u64>| -> bool {
            // The first run that ends after r.start, if it starts before r.end.
            let i = prod_runs.partition_point(|(s, len)| s + len <= r.start);
            i < prod_runs.len() && prod_runs[i].0 < r.end
        };
        for b in [&l.theta, &l.w] {
            if in_prod(&b.cols()) {
                return Err("assert_parameters: a product block overlaps an oracle block".into());
            }
        }
        // Factors: every committed placement injective, of the piece form, inside [0, n_⋆^used)
        // on the whole rectangle; supports on committed factors only, of an implemented rule, in
        // range, not the whole rectangle (docs/PROTOCOL.md §3.11); public rules of the right count.
        let block_of = |o: Oracle| match o {
            Oracle::Theta => &l.theta,
            Oracle::W => &l.w,
        };
        let ids_len = (self.prompt_ids.len() as u64).checked_add(self.reply_len as u64).ok_or("assert_parameters: the token list is too long")?;
        let mut read: Vec<(u64, u64)> = Vec::new();
        for (p, b) in self.prod.iter().enumerate() {
            for (side, f, rows, cols) in [("left", &b.left, b.m, b.k), ("right", &b.right, b.k, b.n)] {
                match f {
                    Factor::Committed { oracle, place, support, .. } => {
                        let blk = block_of(*oracle);
                        if place.is_packed() {
                            // A packed factor (docs/PROTOCOL.md §3.5.4, §3.11). Its support is the rule's
                            // set, so it carries no support field; the rule's dimensions are the
                            // factor's, and its image [B, B + |S|) lies below n_⋆^used.
                            if support.is_some() {
                                return Err(format!("assert_parameters: block {p}, {side} factor: a packed factor carries no separate support (docs/PROTOCOL.md §3.5.4: its support is the rule's set)"));
                            }
                            place.check_packed(rows, cols, blk.k, blk.n_used).map_err(|e| format!("assert_parameters: block {p}, {side} factor: {e}"))?;
                        } else {
                            place.check(rows, cols, blk.k, blk.n_used).map_err(|e| format!("assert_parameters: block {p}, {side} factor: {e}"))?;
                            if let Some(s) = support {
                                s.check(rows, cols).map_err(|e| format!("assert_parameters: block {p}, {side} factor: {e}"))?;
                            }
                        }
                    }
                    Factor::Public { rule, first, count, .. } => {
                        let want = match rule {
                            PublicRule::OnehotRows => rows,
                            PublicRule::OnehotCols => cols,
                        };
                        if *count != want || first.checked_add(*count).is_none_or(|e| e > ids_len) {
                            return Err(format!("assert_parameters: block {p}, {side} factor: rule {} reads [{first}, {first} + {count}) of {ids_len} token ids for a factor of {want}", rule.name()));
                        }
                        read.push((*first, first + count));
                    }
                }
            }
        }
        // Every token id is read by a public rule (docs/PROTOCOL.md §3.11):
        // the ranges [first, first + count) together cover [0, len(prompt) +
        // reply_len). An id that no rule reads would be part of the statement and proved by
        // nothing.
        read.sort_unstable();
        let mut covered = 0u64;
        for (a, e) in &read {
            if *a > covered {
                break;
            }
            covered = covered.max(*e);
        }
        if covered < ids_len {
            return Err(format!(
                "assert_parameters: token id {covered} of the list [0, {ids_len}) is read by no public rule: the rules' ranges [first, first + count) must cover the token list [0, len(prompt) + reply_len) (docs/PROTOCOL.md §3.11)"
            ));
        }
        // Rounding blocks: one per product block, in order (docs/FORMAT.md §6); the rows one piece in
        // [0, m), disjoint between blocks, with no explicit entry (S1, S2; docs/PROTOCOL.md §3.6.1); the bias a
        // 1 × N placement in Θ, Ŷ an M × N placement in W; N_X covers g and the 1s (D_c).
        // Supported rounding blocks (docs/PROTOCOL.md §3.6.2, §3.11): a supported rounding block covers its support only; its rows and
        // its Ŷ are each packed (the rule dyadic-tril with the block's (M, N, d)) or whole.
        if self.round.len() != self.prod.len() || self.round.iter().enumerate().any(|(p, r)| r.p != p) {
            return Err("assert_parameters: there must be exactly one rounding block per product block, in the order of p".into());
        }
        let mut row_runs: Vec<(u64, u64)> = Vec::new();
        for rb in &self.round {
            let b = &self.prod[rb.p];
            let p = rb.p;
            let m_rows = self.m() as u64;
            match rb.support {
                None => {
                    // Today's block. `Placement::check` refuses a packed placement here: a packed
                    // placement needs the block's support (docs/PROTOCOL.md §3.6.2).
                    if rb.rows.is_packed() || rb.out.is_packed() {
                        return Err(format!("assert_parameters: rounding block {p}: a packed placement (dyadic-tril) on a rounding block without a support (docs/PROTOCOL.md §3.6.2: a packed placement needs the block's support)"));
                    }
                    if rb.rows.pieces.len() != 1 {
                        return Err(format!("assert_parameters: rounding block {p}'s rows: a one-piece placement of [M] × [N] (docs/PROTOCOL.md §3.6.1)"));
                    }
                    row_runs.extend(rb.rows.check(b.m, b.n, self.s, m_rows).map_err(|e| format!("assert_parameters: rounding block {p}'s rows: {e}"))?);
                    rb.out.check(b.m, b.n, l.w.k, l.w.n_used).map_err(|e| format!("assert_parameters: rounding block {p}'s output: {e}"))?;
                }
                Some(s) => {
                    // The support: docs/PROTOCOL.md §3.11's range, and not the whole rectangle (one encoding per
                    // statement: the whole rectangle keeps the unsupported encoding, docs/PROTOCOL.md §4.8).
                    s.check(b.m, b.n).map_err(|e| format!("assert_parameters: rounding block {p}: {e}"))?;
                    let Support::Tril(d) = s;
                    for (what, pl, bits, end) in [("rows", &rb.rows, self.s, m_rows), ("output", &rb.out, l.w.k, l.w.n_used)] {
                        let runs = match &pl.rule {
                            // Packed: the rule with (R, C, d) = (M_p, N_p, d) and τ = 0.
                            Some(r) => {
                                if r.d != d {
                                    return Err(format!("assert_parameters: rounding block {p}'s {what}: the packed placement has d = {}, the block's support is tril({d}) (docs/PROTOCOL.md §3.11)", r.d));
                                }
                                pl.check_packed(b.m, b.n, bits, end).map_err(|e| format!("assert_parameters: rounding block {p}'s {what}: {e}"))?
                            }
                            // Whole: the unsupported block's checks on the whole rectangle. The row indices off the
                            // support are zero rows; the Ŷ positions off it are read by no row.
                            None => {
                                if what == "rows" && pl.pieces.len() != 1 {
                                    return Err(format!("assert_parameters: rounding block {p}'s rows: a one-piece placement of [M] × [N], or the rule dyadic-tril"));
                                }
                                pl.check(b.m, b.n, bits, end).map_err(|e| format!("assert_parameters: rounding block {p}'s {what}: {e}"))?
                            }
                        };
                        if what == "rows" {
                            row_runs.extend(runs);
                        }
                    }
                    if let (Some(a), Some(c)) = (&rb.rows.rule, &rb.out.rule) {
                        if (a.r, a.c, a.d, a.inner) != (c.r, c.c, c.d, c.inner) {
                            return Err(format!("assert_parameters: rounding block {p}: its packed rows and its packed output use different (R, C, d, inner) (docs/PROTOCOL.md §3.6.2: they differ only in the base)"));
                        }
                    }
                }
            }
            if let Some(bp) = &rb.bias {
                bp.check(1, b.n, l.theta.k, l.theta.n_used).map_err(|e| format!("assert_parameters: rounding block {p}'s bias: {e}"))?;
            }
            if rb.g.unsigned_abs() > 1u128 << N_X_BITS {
                return Err(format!("assert_parameters: rounding block {p}: |g| exceeds N_X = 2^96"));
            }
        }
        if !self.round.is_empty() && g.f_c > N_X_BITS {
            return Err("assert_parameters: a rounding row's coefficient 1 = D_c/D_c exceeds N_X = 2^96".into());
        }
        row_runs.sort_unstable();
        for w2 in row_runs.windows(2) {
            if w2[0].0 + w2[0].1 > w2[1].0 {
                return Err(format!("assert_parameters: two rounding blocks share the row {}", w2[1].0));
            }
        }
        for (mat, label) in [(&self.approx.a, "A"), (&self.approx.b, "B"), (&self.approx.c, "C")] {
            for (s0, len) in &row_runs {
                if !mat.is_hollow() && mat.row_ptr[*s0 as usize] != mat.row_ptr[(s0 + len) as usize] {
                    return Err(format!("assert_parameters: {label} has an explicit entry in a rounding row (rows from {s0}): (S1)/(S2), docs/PROTOCOL.md §3.6.1"));
                }
            }
        }
        // Public segments (docs/PROTOCOL.md §3.8): nonempty, in strictly increasing order of first
        // column, not overlapping, and inside the public columns (in the cube, outside Θ, W and
        // every product block). c_one holds the constant.
        let mut ones = 0;
        let mut ranges = 0;
        let mut end = 0u64;
        for (i, s) in self.pubsegs.iter().enumerate() {
            // col0 + len in checked arithmetic (in a release build the sum wraps,
            // and a segment past 2^64 would pass every test below and bind nothing).
            let Some(r_end) = s.col0.checked_add(s.len as u64) else {
                return Err(format!("assert_parameters: the public segment {} reaches past 2^64 (col0 + len overflows)", s.name));
            };
            let r = s.col0..r_end;
            if s.len == 0 || (i > 0 && s.col0 < end) || r.end > n || overlap(&r, &l.theta.cols()) || overlap(&r, &l.w.cols()) || in_prod(&r) {
                return Err(format!(
                    "assert_parameters: the public segment {} is empty, out of order, overlapping, or reaches past the public columns",
                    s.name
                ));
            }
            if s.kind == PubKind::One {
                ones += 1;
                if s.len != 1 || s.col0 != l.c_one {
                    return Err("assert_parameters: the constant's segment is not the column c_one".into());
                }
            }
            if s.kind == PubKind::Range {
                ranges += 1;
                if s.len != 1 {
                    return Err("assert_parameters: the range column's segment has length 1".into());
                }
            }
            end = r.end;
        }
        if ones != 1 {
            return Err("assert_parameters: exactly one public column holds the constant 1".into());
        }
        // The range column c_R exists exactly when the instance has a margin block (docs/PROTOCOL.md §3.7 item 4).
        if ranges != self.margin.is_some() as usize {
            return Err("assert_parameters: a public segment of kind `range` (the column c_R) goes with a margin block, one for one".into());
        }
        if !self.in_values.is_empty()
            && (self.in_values.len() != self.pubsegs.len()
                || self.pubsegs.iter().zip(&self.in_values).any(|(s, v)| (s.kind == PubKind::In) != v.is_some() || v.as_ref().is_some_and(|v| v.len() != s.len)))
        {
            return Err("assert_parameters: the instance's own values do not match its `in` segments".into());
        }
        // An `in` segment's values are the verifier's own: the instance carries them, or derives
        // them from a v1 export's public layout and the prompt (`Instance::statement`). An
        // instance with neither would take `in` from the statement.
        if self.in_values.is_empty() && self.v1_public.is_none() && self.pubsegs.iter().any(|s| s.kind == PubKind::In) {
            return Err("assert_parameters: an `in` segment with no values of the instance's own (and no v1 public layout to derive them): `in` would be the prover's".into());
        }
        // Every matrix column is inside the cube, on no oracle position at or past n_⋆^used
        // (docs/PROTOCOL.md §5.1.1), and on no product column (S1: a product column is read only by its
        // rounding block's descriptor).
        let (th, w) = (l.theta, l.w);
        let col_ok = |c: &u32| {
            let c = *c as u64;
            c < n
                && !(th.cols().contains(&c) && c - th.col(0) >= th.n_used)
                && !(w.cols().contains(&c) && c - w.col(0) >= w.n_used)
                && (prod_runs.is_empty() || !in_prod(&(c..c + 1)))
        };
        for (m, label) in self.matrices().iter().zip(MATRIX_LABELS) {
            if !m.cols.par_iter().all(col_ok) {
                return Err(format!("assert_parameters: {label} has an entry outside the cube, on an unused oracle position, or on a product column (S1)"));
            }
        }
        // The margin block (docs/PROTOCOL.md §3.11's checks), after everything it refers to is checked.
        if let Some(mb) = &self.margin {
            mb.check(self)?;
        }
        self.check_templates(&row_runs)
    }

    /// The templates' part of `assert_parameters()` (docs/PROTOCOL.md §3.11), after every other check.
    /// `rounding` are the rows of the rounding blocks, sorted.
    fn check_templates(&self, rounding: &[(u64, u64)]) -> Result<(), String> {
        if self.no_remainder {
            // What the flag says of the matrices, before anything skips them because of it.
            if self.templates.is_empty() {
                return Err("assert_parameters: no remainder (six matrices without an entry), and no templates".into());
            }
            let empty = MatrixFacts::empty(self.m(), self.m_ex(), self.layout.k);
            if self.matrices().iter().any(|m| !m.is_hollow()) || self.max_abs != 0 || self.mat_digests != empty.digests {
                return Err("assert_parameters: no remainder, but the six matrices are held, or item 1 is not that of six empty matrices".into());
            }
        }
        if self.templates.is_empty() {
            return Ok(());
        }
        if self.is_hollow() && !self.no_remainder {
            return Err("assert_parameters: an instance with templates and a remainder holds no matrices: an instance with templates has no shape record, and its remainder's rows cannot be checked".into());
        }
        let margin = |f: &dyn Fn(&MarginBlock) -> Vec<(u64, u64)>| self.margin.as_ref().map(f).unwrap_or_default();
        let (margin_rows, margin_values) = (margin(&|mb| mb.rows.runs()), margin(&|mb| mb.vals.runs()));
        tmpl::check(&self.templates, &self.template_names, &self.template_bounds(rounding, &margin_rows, &margin_values))
    }

    /// What [`tmpl::check`] compares the templates with.
    pub fn template_bounds<'a>(&'a self, rounding: &'a [(u64, u64)], margin_rows: &'a [(u64, u64)], margin_values: &'a [(u64, u64)]) -> tmpl::Bounds<'a> {
        tmpl::Bounds {
            layout: &self.layout,
            s: self.s,
            m: self.m() as u64,
            m_ex: self.m_ex() as u64,
            rounding,
            margin_rows,
            margin_values,
            remainder: (!self.no_remainder).then(|| self.matrices()),
        }
    }

    /// The checks on the statement that run before the transcript (docs/PROTOCOL.md §3.8, §6.9): the
    /// number of public values, the constant 1, and the tightened format check `|a| ≤ 2^24·D_g`
    /// on every public value (the verifier's own `in` included).
    pub fn check_statement(&self, st: &Statement) -> Result<(), String> {
        if st.public.len() != self.pub_len() {
            return Err(format!("statement: {} public values, the instance has {}", st.public.len(), self.pub_len()));
        }
        let f_g = self.par.grids.f_g();
        let mut off = 0;
        for (si, s) in self.pubsegs.iter().enumerate() {
            let vals = &st.public[off..off + s.len];
            if let Some(j) = vals.iter().position(|a| !within_r_pub(*a, f_g)) {
                return Err(format!(
                    "format check: public value {} ({} {}, position {j}) has magnitude above 2^24; rejected before the transcript",
                    off + j,
                    s.kind.tag(),
                    s.name
                ));
            }
            if s.kind == PubKind::One && vals[0] != 1i128 << f_g {
                return Err("statement: the column c_one does not hold the constant 1".into());
            }
            // The range column is the verifier's own value, R_w = 2^{b_w−1}/D_x (docs/PROTOCOL.md §3.7 item 4).
            if s.kind == PubKind::Range && vals[0] != margin::r_w_numerator(self) {
                return Err("statement: the range column c_R does not hold R_w = 2^(b_w−1)/D_x; rejected before the transcript".into());
            }
            if let Some(Some(own)) = self.in_values.get(si) {
                if own.as_slice() != vals {
                    return Err(format!("statement: the prover's `in` ({}) differs from the instance's; rejected before the transcript", s.name));
                }
            }
            off += s.len;
        }
        // The token ids (item 8, docs/PROTOCOL.md §3.8): the prompt is the verifier's own, the reply has the
        // instance's length, and every id a public factor reads lands inside it (docs/FORMAT.md §5).
        if st.prompt_ids != self.prompt_ids {
            return Err("statement: the prompt's token ids differ from the instance's; rejected before the transcript".into());
        }
        if st.reply_ids.len() != self.reply_len {
            return Err(format!("statement: {} reply token ids, the instance has {}; rejected before the transcript", st.reply_ids.len(), self.reply_len));
        }
        let ids = token_list(&st.prompt_ids, &st.reply_ids);
        for (p, b) in self.prod.iter().enumerate() {
            for (f, rows, cols) in [(&b.left, b.m, b.k), (&b.right, b.k, b.n)] {
                if let Factor::Public { rule, first, count, stride } = f {
                    public_entries(*rule, *first, *count, *stride, rows, cols, &ids).map_err(|e| format!("statement, block {p}: {e}; rejected before the transcript"))?;
                }
            }
        }
        Ok(())
    }

    /// The statement the verifier checks, for an instance built from a v1 export: its own `in`,
    /// `round_half_even(D_g·x)` of the user-level input (docs/PROTOCOL.md §3.8), and the prover's `out`, taken
    /// from `claimed`. The `in` part of `claimed` must agree with the verifier's; a mismatch and
    /// a value that fails the format check are both refused here, before the transcript.
    pub fn statement(&self, prompt: &Prompt, claimed: &Statement) -> Result<Statement, String> {
        let pl = self.v1_public.as_ref().ok_or("this instance has no v1 public layout")?;
        if claimed.public.len() != pl.pub_len {
            return Err("statement: public block has the wrong length".into());
        }
        if !claimed.prompt_ids.is_empty() || !claimed.reply_ids.is_empty() {
            return Err("statement: token ids on an instance that has none".into());
        }
        let f_g = self.par.grids.f_g();
        let derived = pl.derive_in(&[], prompt, f_g)?;
        let mut public = Vec::with_capacity(pl.pub_len);
        for (j, d) in derived.iter().enumerate() {
            match d {
                Some(x) if *x != claimed.public[j] => {
                    return Err(format!("statement: the prover's `in` differs from the verifier's at public value {j}; rejected before the transcript"));
                }
                Some(x) => public.push(*x),
                None => public.push(claimed.public[j]),
            }
        }
        let st = Statement { public, prompt_ids: vec![], reply_ids: vec![] };
        self.check_statement(&st)?;
        Ok(st)
    }

    /// `serialize(params)` (docs/PROTOCOL.md §6.1): Π_IOR's fields, each framed by its `u32`
    /// length, then the two BitZ blocks, weights first.
    pub fn params_bytes(&self) -> Vec<u8> {
        let n_x = format!("n_x=2^{N_X_BITS}");
        let rpub = format!("rpub=2^{R_PUB_BITS}");
        let mut out = crate::pcs::framed(&["params-v2", "hash=sha256", "rounds=coefficients", &n_x, "batching=independent", &rpub]);
        out.extend_from_slice(&self.theta.params.bytes());
        out.extend_from_slice(&self.w.bytes());
        out
    }

    /// The items of `H(instance)` in the order of docs/PROTOCOL.md §4.8, each with a name for the reader. An item
    /// is a sequence of framed fields ([`Enc`]); every variable-length list starts with its count
    /// (docs/PROTOCOL.md §4.8). An instance with a margin block has the item 4b after item 4, one
    /// with templates the item 1b after item 1; an instance without them has the nine items.
    pub fn digest_items(&self, st: &Statement) -> Vec<(&'static str, Vec<u8>)> {
        let (l, g) = (&self.layout, &self.par.grids);
        let mut items: Vec<(&'static str, Vec<u8>)> = Vec::new();
        // 1. The six matrices in canonical sparse form, each with its row count.
        let mut e = Enc::default();
        for d in &self.mat_digests {
            e.bytes(d);
        }
        items.push(("1 matrices", e.0));
        // 1b. The templates (docs/PROTOCOL.md §4.8), only when the instance has them. Item 1 then has the
        //     digests of the remainder's lists.
        if !self.templates.is_empty() {
            items.push(("1b templates", tmpl::enc(&self.templates)));
        }
        // 2. The v1 block descriptors: v2's compiler has none (docs/FORMAT.md §2).
        let mut e = Enc::default();
        e.u64(0);
        items.push(("2 public-matrix blocks", e.0));
        // 3. The product block descriptors, sorted by p (docs/PROTOCOL.md §4.8): the count, then per
        //    block M, K, N, the left factor, the right factor, the block's placement.
        let mut e = Enc::default();
        e.u64(self.prod.len() as u64);
        for b in &self.prod {
            e.u64(b.m).u64(b.k).u64(b.n);
            enc_factor(&mut e, &b.left);
            enc_factor(&mut e, &b.right);
            enc_placement(&mut e, &Placement::one(b.block));
        }
        items.push(("3 product blocks", e.0));
        // 4. The rounding block descriptors (docs/PROTOCOL.md §4.8): the count, then per block p, the row
        //    placement, g's numerator as an i128, a flag and the bias placement, the Ŷ placement.
        //    A supported rounding block is the tag `rounding-supp`, p, the support
        //    (`tril`, d as an i64), the row placement, g, the bias as an unsupported block's, the Ŷ placement, each of
        //    the two placements as a kind (`pieces` or `dyadic-tril`) and its fields. A block
        //    without a support keeps the unsupported bytes (it starts with p, 8 bytes; the tag has 13).
        let mut e = Enc::default();
        e.u64(self.round.len() as u64);
        for rb in &self.round {
            if let Some(Support::Tril(d)) = rb.support {
                e.tag("rounding-supp");
                e.u64(rb.p as u64);
                e.tag("tril");
                e.bytes(&d.to_le_bytes());
                enc_placement_kind(&mut e, &rb.rows);
                e.bytes(&rb.g.to_le_bytes());
                match &rb.bias {
                    None => {
                        e.u64(0);
                    }
                    Some(bp) => {
                        e.u64(1);
                        enc_placement(&mut e, bp);
                    }
                }
                enc_placement_kind(&mut e, &rb.out);
                continue;
            }
            e.u64(rb.p as u64);
            enc_placement(&mut e, &rb.rows);
            e.bytes(&rb.g.to_le_bytes());
            match &rb.bias {
                None => {
                    e.u64(0);
                }
                Some(bp) => {
                    e.u64(1);
                    enc_placement(&mut e, bp);
                }
            }
            enc_placement(&mut e, &rb.out);
        }
        items.push(("4 rounding blocks", e.0));
        // 4b. The margin block descriptor (docs/PROTOCOL.md §4.8), only when the instance has one: the tag
        //     `margin-range-v1`, n_dec, V, the selected-logit block's index, a_T as an i128, the row
        //     piece, the logits' piece, the placement of u, the margin values' piece, c_R and R_w's
        //     numerator over D_g. The reply is hashed in item 8 and nowhere else.
        if let Some(mb) = &self.margin {
            let mut e = Enc::default();
            mb.enc(&mut e, self);
            items.push(("4b margin block", e.0));
        }
        // 5. κ.
        let mut e = Enc::default();
        e.u64(self.kappa() as u64);
        items.push(("5 kappa", e.0));
        // 6. The layouts: k, c*_θ, k_θ, n_θ^used, c*_w, k_w, n_w^used, c_one.
        let mut e = Enc::default();
        for v in [l.k as u64, l.theta.c_star, l.theta.k as u64, l.theta.n_used, l.w.c_star, l.w.k as u64, l.w.n_used, l.c_one] {
            e.u64(v);
        }
        items.push(("6 layouts", e.0));
        // 7. D_x, D_θ, D_c (each by its exponent), b_w, b_θ, ε (numerator, denominator).
        let mut e = Enc::default();
        for v in [g.f_x, g.f_theta, g.f_c, self.w.b, self.theta.params.b] {
            e.u64(v as u64);
        }
        e.bytes(&integer_bytes(self.par.eps.numer()));
        e.bytes(&integer_bytes(self.par.eps.denom()));
        items.push(("7 grids, widths, epsilon", e.0));
        // 8. in, out (the public segments with their values), then the token ids: the prompt's,
        //    then the claimed reply's (docs/PROTOCOL.md §3.8).
        let mut e = Enc::default();
        e.u64(self.pubsegs.len() as u64);
        let mut off = 0;
        for s in &self.pubsegs {
            e.tag(s.kind.tag());
            e.u64(s.col0);
            e.u64(s.len as u64);
            let vals: Vec<u8> = st.public[off..off + s.len].iter().flat_map(|x| x.to_le_bytes()).collect();
            e.bytes(&vals);
            off += s.len;
        }
        for ids in [&st.prompt_ids, &st.reply_ids] {
            e.u64(ids.len() as u64);
            let b: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
            e.bytes(&b);
        }
        items.push(("8 public values, token ids", e.0));
        // 9. cm.
        let mut e = Enc::default();
        e.bytes(&self.theta.cm);
        items.push(("9 cm", e.0));
        items
    }

    /// `H(instance)`: the tag `instance-v2`, then every item as one framed field.
    pub fn digest(&self, st: &Statement) -> [u8; 32] {
        assert_eq!(st.public.len(), self.pub_len(), "check_statement runs before the digest");
        let mut h = FrameHasher::new();
        h.field(b"instance-v2");
        for (_, bytes) in self.digest_items(st) {
            h.field(&bytes);
        }
        h.finish()
    }

    /// `0 ≤ J ≤ ε²` exactly, with `J = S/G²` and `G² = 2^{4(F_c + F_g)}` (docs/PROTOCOL.md §4.1).
    pub fn eps_ok(&self, s: &rug::Integer) -> bool {
        if *s < 0 {
            return false;
        }
        let eps = &self.par.eps;
        let g2 = rug::Integer::from(1) << (4 * self.par.grids.row_bits());
        let lhs = rug::Integer::from(s * eps.denom()) * eps.denom();
        let rhs = rug::Integer::from(eps.numer() * eps.numer()) * g2;
        lhs <= rhs
    }
}
