//! The third matrix source of the lean prover: the rows of the six matrices made from the
//! instance's templates (docs/PROTOCOL.md §3.12.3), pass by pass. No matrix file is read
//! and no matrix is held: memory is the description, one table of positions per pair, the cuts of the
//! column table's tasks, and one row per thread.
//!
//! **What it must give** is what `tmpl::expand` gives, row for row; the messages are then the same.
//! The two share no code: `expand` loops over the index sets of the local entries and sorts, this
//! module starts from a row's number.
//!
//! **How.** A row belongs to at most one row kind (T6), and an address without carry whose strides
//! nest (T3, T4) is a mixed-radix number: dividing by its factors, the largest first, gives the
//! coordinates back. Two consecutive rows of a kind differ by one in the coordinate of factor 1
//! (`t` of a token-minor address, the inner index of a packed one). So the rows of a kind are cut
//! into **runs**: the coordinates are decoded once per run, and inside a run every column moves by a
//! constant step. A local entry whose column reads a coordinate that the row does not (a sum over the
//! features, a sum over the kept keys) gives several entries in the row, from tables of offsets.
//!
//! This is the prover's reading of the description, not a check of it: [`TmplMats::new`] takes an
//! instance that `assert_parameters()` accepted (T1 to T7). A wrong row makes a proof that the
//! verifier rejects; it cannot make it accept.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use ff::{FieldElem as Fe, FieldMont};
use rayon::prelude::*;
use serde_json::{Value, json};

use super::instance::{Csr, Instance, Layout};
use super::matsrc::{CSR_BATCH_ENTRIES, CSR_BLOCK_ROWS, CsrMats, MatSource, RowRef, Rows1, Rows3};
use super::place::{DyadicTril, Inner, Piece};
use super::template::{Address, Class, ColKind, Coord, Form, Pair, Template, eval_templates};

/// A task of the column table ends after this many entries, or rows.
const TASK_ENTRIES: u64 = 1 << 16;
const TASK_ROWS: u64 = 1 << 18;
/// Tasks per batch, at most.
const BATCH_TASKS: usize = 256;

const EMPTY: RowRef<'static> = RowRef::Csr(&[], &[]);

// ------------------------------------------------------------------------------------ a pair

/// Consecutive positions `o, o + 1, …, o + len − 1` of `δ`: the inner index goes up from `(i, j)`.
#[derive(Clone, Copy)]
struct PairRun {
    o: u64,
    len: u64,
    i: u64,
    j: u64,
}

/// The support of a pair and its placement `δ`, as runs in the order of the positions.
struct Support {
    pair: Pair,
    size: u64,
    pieces: Vec<Piece>,
    runs: Vec<PairRun>,
}

impl Support {
    fn new(p: Pair) -> Result<Support, String> {
        let mut runs = vec![];
        let pieces = (DyadicTril { r: p.r, c: p.c, d: p.d, inner: p.inner, tau: 0, base: 0 }).pieces()?;
        for q in &pieces {
            match p.inner {
                Inner::Row => runs.extend((q.j0..q.j1).map(|j| PairRun { o: q.pos(q.i0, j), len: q.i1 - q.i0, i: q.i0, j })),
                Inner::Col => runs.extend((q.i0..q.i1).map(|i| PairRun { o: q.pos(i, q.j0), len: q.j1 - q.j0, i, j: q.j0 })),
            }
        }
        runs.sort_unstable_by_key(|r| r.o);
        let mut size = 0;
        for r in &runs {
            if r.o != size {
                return Err(format!("dyadic-tril: the positions of {p:?} have a gap at {size}"));
            }
            size += r.len;
        }
        Ok(Support { pair: p, size, pieces, runs })
    }

    /// `δ(i, j)`, for a row whose digits are `i` and `j` (no template of GPT-2 has one with a packed
    /// column, so the pieces are searched one by one).
    fn delta(&self, i: u64, j: u64) -> u64 {
        self.pieces.iter().find(|q| q.contains(i, j)).map_or(0, |q| q.pos(i, j))
    }

    /// Every `(i, j, δ(i, j))`.
    fn each(&self, mut f: impl FnMut(u64, u64, u64)) {
        for r in &self.runs {
            for t in 0..r.len {
                match self.pair.inner {
                    Inner::Row => f(r.i + t, r.j, r.o + t),
                    Inner::Col => f(r.i, r.j + t, r.o + t),
                }
            }
        }
    }

    /// The columns `[0, js(i))` that the row `i` keeps, and the first row `is(j)` that keeps `j`.
    fn js(&self, i: u64) -> u64 {
        (i as i128 + self.pair.d as i128 + 1).clamp(0, self.pair.c as i128) as u64
    }
    fn is(&self, j: u64) -> u64 {
        (j as i128 - self.pair.d as i128).clamp(0, self.pair.r as i128) as u64
    }
}

/// For each value of the index of the pair that a row knows, the offsets of the entries over the
/// other one: `off[start[k]..start[k + 1]]`.
struct Lists {
    start: Vec<usize>,
    off: Vec<u32>,
}

impl Lists {
    /// `known_i`: the row knows `i`, the list of `i` runs over `j < js(i)`; else the list of `j` runs
    /// over `is(j) ≤ i < R`. An offset is `f·(the other index)`, plus `δ(i, j)` for a packed column.
    fn new(s: &Support, known_i: bool, f: u64, packed: bool) -> Lists {
        let n = if known_i { s.pair.r } else { s.pair.c };
        let mut start = vec![0usize];
        for k in 0..n {
            start.push(start[k as usize] + if known_i { s.js(k) } else { s.pair.r - s.is(k) } as usize);
        }
        let mut off = vec![0u32; *start.last().unwrap()];
        s.each(|i, j, delta| {
            let (k, at, free) = if known_i { (i, j, j) } else { (j, i - s.is(j), i) };
            off[start[k as usize] + at as usize] = f.wrapping_mul(free).wrapping_add(if packed { delta } else { 0 }) as u32;
        });
        Lists { start, off }
    }

    fn of(&self, k: u64) -> &[u32] {
        &self.off[self.start[k as usize]..self.start[k as usize + 1]]
    }
}

// --------------------------------------------------------------------------------- an address

/// An address as a linear form over the coordinates (the axes, then `i`, then `j`; a coordinate it
/// does not read has factor 0), plus `δ(i, j)` for a packed one.
#[derive(Clone, PartialEq)]
struct Linear {
    base: u64,
    f: Vec<u64>,
    packed: bool,
}

impl Linear {
    fn new(ad: &Address, axes: usize) -> Linear {
        let slot = |c: &Coord| match c {
            Coord::Axis(a) => *a,
            Coord::I => axes,
            Coord::J => axes + 1,
        };
        let mut l = Linear { base: ad.base, f: vec![0; axes + 2], packed: false };
        for (c, by) in &ad.strided {
            l.f[slot(c)] = *by;
        }
        match &ad.form {
            Form::Digits(d) => d.iter().for_each(|(c, p)| l.f[slot(c)] = 1 << p),
            Form::Packed => l.packed = true,
        }
        l
    }

    fn reads(&self, slot: usize) -> bool {
        self.f[slot] != 0 || self.packed && slot + 2 >= self.f.len()
    }
}

/// Where a walk is: the coordinates (axes, `i`, `j`) and `δ(i, j)` at a run's first row.
struct At {
    tau: Vec<u64>,
    delta: u64,
    /// The last run of the support that was found (the next one is usually its successor).
    hint: usize,
}

/// An address that can be inverted.
struct Inverse {
    /// The smallest value and one past the largest, over the box of the coordinates (T6's range).
    lo: u64,
    hi: u64,
    /// The coordinates of extent at least 2 but the packed `i` and `j`: slot, factor, extent, by
    /// decreasing factor.
    radix: Vec<(usize, u64, u64)>,
    sup: Option<Arc<Support>>,
    packed: bool,
    /// The coordinate that goes up by one from a value to the next.
    inner: Option<usize>,
    /// It reads `i` and `j` as digits: only the values with `j ≤ i + d` are taken.
    kept: bool,
    axes: usize,
}

impl Inverse {
    fn new(l: &Linear, extents: &[u64], sup: Option<&Arc<Support>>) -> Inverse {
        let axes = l.f.len() - 2;
        let mut radix: Vec<(usize, u64, u64)> = (0..l.f.len()).filter(|s| l.f[*s] != 0 && extents[*s] > 1).map(|s| (s, l.f[s], extents[s])).collect();
        radix.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
        let size = if l.packed { sup.expect("T1: a packed address has a pair").size } else { 1 };
        let hi = l.base + size + radix.iter().map(|r| r.1 * (r.2 - 1)).sum::<u64>();
        let inner = if l.packed {
            Some(if sup.unwrap().pair.inner == Inner::Row { axes } else { axes + 1 })
        } else {
            radix.last().filter(|r| r.1 == 1).map(|r| r.0)
        };
        Inverse { lo: l.base, hi, radix, sup: sup.cloned(), packed: l.packed, inner, kept: !l.packed && l.reads(axes) && l.reads(axes + 1), axes }
    }

    fn at(&self) -> At {
        At { tau: vec![0; self.axes + 2], delta: 0, hint: 0 }
    }

    /// The coordinates of the value `r ∈ [lo, hi)` and for how many values from `r` on only the
    /// inner coordinate changes; or, for a value that the address does not take, the number of
    /// values to skip.
    fn run(&self, r: u64, at: &mut At) -> Result<u64, u64> {
        let mut x = r - self.lo;
        // The distance to the end of the nearest cell that holds the value: the next value that the
        // address takes, if this one is not, starts a cell.
        let mut end = self.hi - r;
        for (slot, f, n) in &self.radix {
            let t = x / f;
            if t >= *n {
                return Err(end);
            }
            at.tau[*slot] = t;
            x -= t * f;
            end = end.min(f - x);
        }
        if !self.packed {
            if x != 0 {
                return Err(end);
            }
            let mut len = 1;
            if let Some(s) = self.inner {
                len = self.radix.last().unwrap().2 - at.tau[s];
            }
            if self.kept {
                let (i, j) = (at.tau[self.axes], at.tau[self.axes + 1]);
                let js = self.sup.as_ref().unwrap().js(i);
                if j >= js {
                    return Err(1);
                }
                if self.inner == Some(self.axes + 1) {
                    len = len.min(js - j);
                }
            }
            return Ok(len);
        }
        let s = self.sup.as_ref().unwrap();
        if x >= s.size {
            return Err(end);
        }
        let holds = |k: usize| s.runs.get(k).is_some_and(|q| q.o <= x && x < q.o + q.len);
        if !holds(at.hint) {
            at.hint = if holds(at.hint + 1) { at.hint + 1 } else { s.runs.partition_point(|q| q.o <= x) - 1 };
        }
        let q = &s.runs[at.hint];
        let t = x - q.o;
        (at.tau[self.axes], at.tau[self.axes + 1]) = (q.i, q.j);
        at.tau[self.inner.unwrap()] += t;
        at.delta = x;
        Ok(q.len - t)
    }
}

// --------------------------------------------------------------------------------- a row kind

/// Where a local entry's column is, for the known coordinates of a row.
struct Emit {
    /// The first column of the space plus the address's base, less the row's base when `same`.
    base: u64,
    /// The column's address is the row's, moved: `column = base + r`.
    same: bool,
    /// Otherwise `base + Σ f·τ[slot]`, plus `δ(i, j)` if `delta`.
    f: Vec<(usize, u64)>,
    delta: bool,
    /// How far it moves from a row of a run to the next.
    step: u32,
    /// The numerator's index in the matrix's dictionary.
    ix: u32,
}

impl Emit {
    #[inline(always)]
    fn at(&self, r: u64, at: &At) -> u32 {
        let mut c = self.base;
        if self.same {
            return c.wrapping_add(r) as u32;
        }
        for (s, f) in &self.f {
            c = c.wrapping_add(f.wrapping_mul(at.tau[*s]));
        }
        c.wrapping_add(if self.delta { at.delta } else { 0 }) as u32
    }
}

/// A local entry that gives several entries in a row: one at `emit + a + b` for every `a` of `free`
/// and, if the column reads the index of the pair that the row does not, every `b` of the list of the
/// known index (the coordinate `lists.1`).
struct Many {
    emit: Emit,
    free: Arc<Vec<u32>>,
    lists: Option<(Arc<Lists>, usize)>,
}

/// What a row kind has in one matrix.
#[derive(Default)]
struct Prog {
    plain: Vec<Emit>,
    step: Vec<u32>,
    ix: Vec<u32>,
    many: Vec<Many>,
}

impl Prog {
    /// The entries of the `k`-th row of a run.
    fn len(&self, inner: Option<usize>, at: &At, k: u64) -> u64 {
        self.plain.len() as u64 + self.many.iter().map(|m| m.free.len() as u64 * m.lists.as_ref().map_or(1, |(l, s)| l.of(at.tau[*s] + if inner == Some(*s) { k } else { 0 }).len() as u64)).sum::<u64>()
    }
}

struct Kind {
    inv: Inverse,
    /// Every row is a run of its own (a packed column read from a row whose digits are `i` and `j`).
    single: bool,
    mats: [Prog; 3],
}

/// A thread's buffers for one matrix.
#[derive(Default)]
struct Buf {
    /// The columns of the current row's plain entries, then those of its other entries.
    cur: Vec<u32>,
    many: Vec<u32>,
    cols: Vec<u32>,
    ix: Vec<u32>,
}

// ------------------------------------------------------------------------------------ the source

/// Consecutive rows of one matrix with their number of entries.
#[derive(Clone, Copy)]
struct Task {
    r0: u64,
    rows: u64,
    nnz: u64,
}

/// One pass, for the report.
struct PassLog {
    what: String,
    rows: u64,
    entries: u64,
    seconds: f64,
}

enum Span<'a> {
    /// Rows `[a, b)` of no template: the remainder's, or empty.
    Rest(u64, u64),
    /// Rows `[r, r + len)` of a kind, in one run.
    Run(&'a Kind, u64, u64, &'a At),
}

/// The six matrices of an instance with templates (`--matrices auto`): the templates' rows made on the
/// fly, the remainder's from its CSRs.
pub struct TmplMats<'a> {
    inst: &'a Instance,
    rest: Option<CsrMats<'a>>,
    rows: [u64; 2],
    /// The row kinds of a structure, by their ranges.
    kinds: [Vec<Kind>; 2],
    dict: [Vec<i128>; 6],
    nnz: [u64; 6],
    /// The addresses of the column kinds as the entries read them, for [`MatSource::columns`].
    images: Vec<Image>,
    one: bool,
    tasks: [OnceLock<Vec<Task>>; 6],
    log: Mutex<Vec<PassLog>>,
}

/// The columns that a column kind's entries name: the values of an address, less those whose `i`
/// (`j`) has no partner in the support when only the row reads the other index.
struct Image {
    first: u64,
    inv: Inverse,
    clip: Option<(usize, u64, u64)>,
}

/// The offsets of every value of the coordinates `free` (slot, factor, extent), and of the
/// support's pairs if `pairs` gives the factors of `i`, `j` and whether `δ` is added.
fn offsets(free: &[(u64, u64)], pairs: Option<(&Support, u64, u64, bool)>) -> Vec<u32> {
    let mut out = vec![];
    match pairs {
        None => out.push(0u32),
        Some((s, fi, fj, packed)) => s.each(|i, j, d| out.push(fi.wrapping_mul(i).wrapping_add(fj.wrapping_mul(j)).wrapping_add(if packed { d } else { 0 }) as u32)),
    }
    for (f, n) in free {
        let inner = std::mem::take(&mut out);
        out.reserve(inner.len() * *n as usize);
        for t in 0..*n {
            let by = f.wrapping_mul(t) as u32;
            out.extend(inner.iter().map(|x| x.wrapping_add(by)));
        }
    }
    out
}

/// The tables shared by the entries of all templates.
#[derive(Default)]
struct Shared {
    sups: Vec<(Pair, Arc<Support>)>,
    lists: Vec<((Pair, bool, u64, bool), Arc<Lists>)>,
}

impl Shared {
    fn support(&mut self, p: Pair) -> Result<Arc<Support>, String> {
        if let Some((_, s)) = self.sups.iter().find(|x| x.0 == p) {
            return Ok(s.clone());
        }
        let s = Arc::new(Support::new(p)?);
        self.sups.push((p, s.clone()));
        Ok(s)
    }

    fn list(&mut self, s: &Support, known_i: bool, f: u64, packed: bool) -> Arc<Lists> {
        let key = (s.pair, known_i, f, packed);
        if let Some((_, l)) = self.lists.iter().find(|x| x.0 == key) {
            return l.clone();
        }
        let l = Arc::new(Lists::new(s, known_i, f, packed));
        self.lists.push((key, l.clone()));
        l
    }
}

/// The first column of a column kind's space, and its address.
fn column<'t>(l: &Layout, c: &'t ColKind) -> (u64, Option<&'t Address>) {
    match c {
        ColKind::W(ad) => (l.w.col(0), Some(ad)),
        ColKind::Theta(ad) => (l.theta.col(0), Some(ad)),
        ColKind::One => (l.c_one, None),
    }
}

/// The extents of a template's coordinates: its axes, `i`, `j` (1 without a pair).
fn extents(t: &Template) -> Vec<u64> {
    let (r, c) = t.pair.map_or((1, 1), |p| (p.r, p.c));
    t.axes.iter().copied().chain([r, c]).collect()
}

impl<'a> TmplMats<'a> {
    /// The source of an instance that `assert_parameters()` accepted.
    pub fn new(inst: &'a Instance) -> Result<TmplMats<'a>, String> {
        let l = &inst.layout;
        let rest = (!inst.no_remainder).then(|| CsrMats::of(inst));
        let mut nnz = rest.as_ref().map_or([0; 6], |r| r.nnz());
        let mut dict: [Vec<i128>; 6] = Default::default();
        let which = |t: &Template, e: &super::template::LocalEntry| e.mat as usize + if t.rows[e.row].class == Class::Exact { 3 } else { 0 };
        for t in &inst.templates {
            for e in &t.entries {
                dict[which(t, e)].push(e.g);
            }
        }
        for d in &mut dict {
            d.sort_unstable();
            d.dedup();
        }
        let mut shared = Shared::default();
        let mut kinds: [Vec<Kind>; 2] = Default::default();
        let mut images: BTreeMap<(usize, usize, bool), Image> = BTreeMap::new();
        let mut one = false;
        for (nu, t) in inst.templates.iter().enumerate() {
            let (n, ext) = (t.axes.len(), extents(t));
            let sup = t.pair.map(|p| shared.support(p)).transpose()?;
            let rows: Vec<Linear> = t.rows.iter().map(|k| Linear::new(&k.addr, n)).collect();
            let mut own: Vec<Kind> = rows.iter().map(|r| Kind { inv: Inverse::new(r, &ext, sup.as_ref()), single: false, mats: Default::default() }).collect();
            for e in &t.entries {
                let (row, kind) = (&rows[e.row], &mut own[e.row]);
                let (first, ad) = column(l, &t.cols[e.col]);
                let ix = dict[which(t, e)].binary_search(&e.g).unwrap() as u32;
                let col = ad.map(|ad| Linear::new(ad, n));
                one |= col.is_none();
                let col = col.unwrap_or(Linear { base: 0, f: vec![0; n + 2], packed: false });
                let known = |s: usize| row.reads(s);
                let reads = |s: usize| row.reads(s) || col.reads(s);

                // The entries: over the axes that either address reads, and over the pair.
                let axes: u64 = (0..n).filter(|s| reads(*s)).map(|s| ext[s]).product();
                let pairs = match (reads(n), reads(n + 1)) {
                    (true, true) => sup.as_ref().unwrap().size,
                    (true, false) => ext[n],
                    (false, true) => ext[n + 1],
                    (false, false) => 1,
                };
                nnz[which(t, e)] += axes * pairs;

                // The part of the column that the row's coordinates give.
                let same = row.packed == col.packed && (0..n + 2).all(|s| row.f[s] == col.f[s] || ext[s] == 1);
                let base = first.wrapping_add(col.base);
                let delta = col.packed && known(n) && known(n + 1);
                let emit = if same {
                    Emit { base: base.wrapping_sub(row.base), same, f: vec![], delta: false, step: 1, ix }
                } else {
                    let f: Vec<(usize, u64)> = (0..n + 2).filter(|s| known(*s) && col.f[*s] != 0 && ext[*s] > 1).map(|s| (s, col.f[s])).collect();
                    // δ goes up by one along a packed row's run; from a row in digits it does not.
                    kind.single |= delta && !row.packed;
                    let step = kind.inv.inner.map_or(0, |s| col.f[s]).wrapping_add(delta as u64) as u32;
                    Emit { base, same, f, delta, step, ix }
                };

                // The part over the coordinates that only the column reads.
                let free: Vec<(u64, u64)> = (0..n).filter(|s| col.f[*s] != 0 && !known(*s) && ext[*s] > 1).map(|s| (col.f[s], ext[s])).collect();
                let (ki, kj, ci, cj) = (known(n), known(n + 1), col.reads(n), col.reads(n + 1));
                let mut lists = None;
                let mut whole = None;
                let mut free = free;
                match (ki, kj) {
                    (true, false) if cj => lists = Some((shared.list(sup.as_ref().unwrap(), true, col.f[n + 1], col.packed), n)),
                    (false, true) if ci => lists = Some((shared.list(sup.as_ref().unwrap(), false, col.f[n], col.packed), n + 1)),
                    (false, false) if ci && cj => whole = Some((sup.as_deref().unwrap(), col.f[n], col.f[n + 1], col.packed)),
                    (false, false) if ci => free.push((col.f[n], ext[n])),
                    (false, false) if cj => free.push((col.f[n + 1], ext[n + 1])),
                    _ => {}
                }
                let prog = &mut kind.mats[e.mat as usize];
                if free.is_empty() && whole.is_none() && lists.is_none() {
                    prog.step.push(emit.step);
                    prog.ix.push(ix);
                    prog.plain.push(emit);
                } else {
                    prog.many.push(Many { emit, free: Arc::new(offsets(&free, whole)), lists });
                }

                // The columns it names: `i` alone in the column and `j` in the row leaves the `i`
                // that keep some `j`, and the other way round.
                if ad.is_some() {
                    let clip = match (ci, cj) {
                        (true, false) if kj => Some((n, sup.as_ref().unwrap().is(0), ext[n])),
                        (false, true) if ki => Some((n + 1, 0, sup.as_ref().unwrap().js(ext[n] - 1))),
                        _ => None,
                    };
                    images.entry((nu, e.col, clip.is_some())).or_insert_with(|| Image { first, inv: Inverse::new(&col, &ext, sup.as_ref()), clip });
                }
            }
            for (k, r) in own.into_iter().zip(&t.rows) {
                kinds[(r.class == Class::Exact) as usize].push(k);
            }
        }
        let rows = [inst.m() as u64, inst.m_ex() as u64];
        for (ks, m) in kinds.iter_mut().zip(rows) {
            ks.sort_unstable_by_key(|k| k.inv.lo);
            if ks.windows(2).any(|w| w[0].inv.hi > w[1].inv.lo) || ks.last().is_some_and(|k| k.inv.hi > m) {
                return Err("templates: two row kinds share rows, or one passes its structure (assert_parameters refuses it)".into());
            }
        }
        Ok(TmplMats { inst, rest, rows, kinds, dict, nnz, images: images.into_values().collect(), one, tasks: Default::default(), log: Mutex::new(vec![]) })
    }

    /// The rows `[r0, r1)` of a structure as spans, in order.
    fn walk(&self, exact: bool, r0: u64, r1: u64, mut f: impl FnMut(Span<'_>) -> Result<(), String>) -> Result<(), String> {
        let kinds = &self.kinds[exact as usize];
        let mut r = r0;
        for kind in &kinds[kinds.partition_point(|k| k.inv.hi <= r0)..] {
            if r < kind.inv.lo.min(r1) {
                f(Span::Rest(r, kind.inv.lo.min(r1)))?;
                r = kind.inv.lo;
            }
            if r >= r1 {
                return Ok(());
            }
            let end = kind.inv.hi.min(r1);
            let mut at = kind.inv.at();
            while r < end {
                r += match kind.inv.run(r, &mut at) {
                    Ok(mut len) => {
                        len = len.min(end - r);
                        if kind.single {
                            let n = kind.inv.axes;
                            (len, at.delta) = (1, kind.inv.sup.as_ref().unwrap().delta(at.tau[n], at.tau[n + 1]));
                        }
                        f(Span::Run(kind, r, len, &at))?;
                        len
                    }
                    // T6: no row of a kind's range has an entry of the remainder.
                    Err(gap) => {
                        let gap = gap.min(end - r);
                        f(Span::Rest(r, r + gap))?;
                        gap
                    }
                };
            }
        }
        if r < r1 { f(Span::Rest(r, r1)) } else { Ok(()) }
    }

    fn csr(&self, i: usize) -> Option<&'a Csr> {
        (!self.inst.no_remainder).then(|| self.inst.matrices()[i])
    }

    /// The rows `[r0, r1)` in order: `f(row, its entries in each of the matrices)`, the matrices given
    /// by their numbers inside the structure (0, 1, 2 for `A`, `B`, `C`).
    pub(super) fn each<const N: usize, F>(&self, exact: bool, mats: [usize; N], r0: usize, rows: usize, mut f: F) -> Result<(), String>
    where
        F: FnMut(usize, [RowRef<'_>; N]) -> Result<(), String>,
    {
        let rest: [Option<&Csr>; N] = mats.map(|k| self.csr(k + if exact { 3 } else { 0 }));
        let mut buf: [Buf; N] = std::array::from_fn(|_| Buf::default());
        self.walk(exact, r0 as u64, (r0 + rows) as u64, |span| match span {
            Span::Rest(a, b) => {
                for r in a as usize..b as usize {
                    f(
                        r,
                        rest.map(|m| match m {
                            Some(m) => {
                                let (c, v) = m.row(r);
                                RowRef::Csr(c, v)
                            }
                            None => EMPTY,
                        }),
                    )?;
                }
                Ok(())
            }
            Span::Run(kind, r, len, at) => {
                let progs: [&Prog; N] = mats.map(|k| &kind.mats[k]);
                for (p, b) in progs.iter().zip(&mut buf) {
                    b.cur.clear();
                    b.cur.extend(p.plain.iter().map(|e| e.at(r, at)));
                    b.many.clear();
                    b.many.extend(p.many.iter().map(|m| m.emit.at(r, at)));
                }
                for k in 0..len {
                    for (p, b) in progs.iter().zip(&mut buf) {
                        if !p.many.is_empty() {
                            b.long_row(p, kind.inv.inner, at, k);
                        }
                    }
                    f((r + k) as usize, std::array::from_fn(|n| {
                        let (p, b) = (progs[n], &buf[n]);
                        if p.many.is_empty() { RowRef::Ix(&b.cur, &p.ix) } else { RowRef::Ix(&b.cols, &b.ix) }
                    }))?;
                    for (p, b) in progs.iter().zip(&mut buf) {
                        for (c, s) in b.cur.iter_mut().zip(&p.step) {
                            *c = c.wrapping_add(*s);
                        }
                    }
                }
                Ok(())
            }
        })
    }

    /// Matrix `i`'s rows cut into tasks, once.
    fn tasks(&self, i: usize) -> &[Task] {
        self.tasks[i].get_or_init(|| {
            let (exact, k) = (i >= 3, i % 3);
            let rest = self.csr(i);
            let mut out = vec![];
            let mut t = Task { r0: 0, rows: 0, nnz: 0 };
            let mut add = |rows: u64, nnz: u64| {
                t.rows += rows;
                t.nnz += nnz;
                if t.nnz >= TASK_ENTRIES || t.rows >= TASK_ROWS {
                    out.push(t);
                    t = Task { r0: t.r0 + t.rows, rows: 0, nnz: 0 };
                }
            };
            self.walk(exact, 0, self.rows[exact as usize], |span| {
                match span {
                    Span::Rest(mut a, b) => {
                        while a < b {
                            let e = b.min(a + CSR_BLOCK_ROWS as u64);
                            add(e - a, rest.map_or(0, |m| m.row_ptr[e as usize] - m.row_ptr[a as usize]));
                            a = e;
                        }
                    }
                    Span::Run(kind, _, len, at) => {
                        let p = &kind.mats[k];
                        if p.many.iter().all(|m| m.lists.is_none()) {
                            add(len, len * p.len(kind.inv.inner, at, 0));
                        } else {
                            (0..len).for_each(|r| add(1, p.len(kind.inv.inner, at, r)));
                        }
                    }
                }
                Ok(())
            })
            .expect("counting gives no error");
            if t.rows > 0 {
                out.push(t);
            }
            out
        })
    }

    fn note(&self, what: &str, rows: u64, entries: u64, t: Instant) {
        self.log.lock().unwrap().push(PassLog { what: what.into(), rows, entries, seconds: t.elapsed().as_secs_f64() });
    }
}

impl Buf {
    /// The `k`-th row of a run in a matrix where the kind has a sum.
    fn long_row(&mut self, p: &Prog, inner: Option<usize>, at: &At, k: u64) {
        self.cols.clear();
        self.ix.clear();
        self.cols.extend_from_slice(&self.cur);
        self.ix.extend_from_slice(&p.ix);
        for (m, c0) in p.many.iter().zip(&self.many) {
            let c = c0.wrapping_add(m.emit.step.wrapping_mul(k as u32));
            match &m.lists {
                None => self.cols.extend(m.free.iter().map(|x| c.wrapping_add(*x))),
                Some((l, s)) => {
                    let list = l.of(at.tau[*s] + if inner == Some(*s) { k } else { 0 });
                    for a in m.free.iter() {
                        let c = c.wrapping_add(*a);
                        self.cols.extend(list.iter().map(|x| c.wrapping_add(*x)));
                    }
                }
            }
            self.ix.resize(self.cols.len(), m.emit.ix);
        }
    }
}

impl MatSource for TmplMats<'_> {
    fn mode(&self) -> &'static str {
        "templates"
    }

    fn rows(&self, exact: bool) -> usize {
        self.rows[exact as usize] as usize
    }

    fn nnz(&self) -> [u64; 6] {
        self.nnz
    }

    fn dict(&self, i: usize) -> &[i128] {
        &self.dict[i]
    }

    fn blocks<R, F>(&self, exact: bool, align: usize, what: &str, f: F) -> Result<Vec<R>, String>
    where
        R: Send,
        F: Fn(&Rows3<'_>) -> Result<R, String> + Sync,
    {
        let t = Instant::now();
        let rows = self.rows(exact);
        let l = CSR_BLOCK_ROWS.max(align.next_power_of_two());
        let out = (0..rows.div_ceil(l)).into_par_iter().map(|b| f(&Rows3::from_templates(self, exact, b * l, l.min(rows - b * l)))).collect();
        let b = if exact { 3 } else { 0 };
        self.note(what, rows as u64, self.nnz[b..b + 3].iter().sum(), t);
        out
    }

    fn batches<F>(&self, i: usize, what: &str, mut f: F) -> Result<(), String>
    where
        F: FnMut(&[Rows1<'_>]) -> Result<(), String>,
    {
        let t = Instant::now();
        let mut tasks = self.tasks(i);
        while !tasks.is_empty() {
            let mut n = 0;
            let mut entries = 0;
            while n < tasks.len().min(BATCH_TASKS) && entries < CSR_BATCH_ENTRIES {
                entries += tasks[n].nnz;
                n += 1;
            }
            let (batch, later) = tasks.split_at(n);
            f(&batch.iter().map(|t| Rows1::from_templates(self, i, t.r0 as usize, t.rows as usize, t.nnz)).collect::<Vec<_>>())?;
            tasks = later;
        }
        self.note(what, self.rows[(i >= 3) as usize], self.nnz[i], t);
        Ok(())
    }

    fn columns(&self, c: usize, set: &(dyn Fn(u64) + Sync)) -> Result<(), String> {
        if let Some(r) = &self.rest {
            r.columns(c, set)?;
        }
        if self.one {
            set(self.inst.layout.c_one);
        }
        self.images.par_iter().for_each(|im| {
            // Runs that touch are joined, then one column per segment is marked.
            let (mut lo, mut hi) = (0u64, 0u64);
            let mark = |lo: u64, hi: u64| {
                if lo < hi {
                    for s in (im.first + lo) >> c..=(im.first + hi - 1) >> c {
                        set((s << c).max(im.first + lo));
                    }
                }
            };
            let mut at = im.inv.at();
            let mut x = im.inv.lo;
            while x < im.inv.hi {
                let len = match im.inv.run(x, &mut at) {
                    Err(gap) => {
                        x += gap;
                        continue;
                    }
                    Ok(len) => len,
                };
                let (mut a, mut b) = (x, x + len);
                x += len;
                if let Some((slot, from, to)) = im.clip {
                    let t = at.tau[slot];
                    let run = if im.inv.inner == Some(slot) { len } else { 1 };
                    if t + run <= from || t >= to {
                        continue;
                    }
                    if im.inv.inner == Some(slot) {
                        (a, b) = (a + from.saturating_sub(t), b - (t + run).saturating_sub(to));
                    }
                }
                if a == hi {
                    hi = b;
                } else {
                    mark(lo, hi);
                    (lo, hi) = (a, b);
                }
            }
            mark(lo, hi);
        });
        Ok(())
    }

    fn eval6(&self, m: &FieldMont, inst: &Instance, alpha: &[Fe], beta: &[Fe]) -> Result<[Fe; 6], String> {
        let t = Instant::now();
        let mut u = eval_templates(m, &inst.layout, inst.par.grids.f_c, &inst.templates, alpha, beta)?;
        if let Some(r) = &self.rest {
            for (x, y) in u.iter_mut().zip(r.eval6(m, inst, alpha, beta)?) {
                *x = m.add(*x, y);
            }
        }
        self.note("final claims (the six M̃_i(α, β), the templates' closed form: no row is made)", 0, 0, t);
        Ok(u)
    }

    fn report(&self) -> Value {
        let tables: usize = {
            // Shared tables are counted once per address.
            let mut seen = BTreeMap::new();
            for k in self.kinds.iter().flatten() {
                if let Some(s) = &k.inv.sup {
                    seen.insert(Arc::as_ptr(s) as usize, s.runs.len() * std::mem::size_of::<PairRun>());
                }
                for m in k.mats.iter().flat_map(|p| &p.many) {
                    seen.insert(Arc::as_ptr(&m.free) as usize, m.free.len() * 4);
                    if let Some((l, _)) = &m.lists {
                        seen.insert(Arc::as_ptr(l) as usize, l.off.len() * 4 + l.start.len() * 8);
                    }
                }
            }
            seen.values().sum()
        };
        let tasks: usize = self.tasks.iter().filter_map(|t| t.get()).map(|t| t.len()).sum();
        json!({
            "mode": "templates",
            "what": "rows made from the templates in every pass; no matrix file, no matrix held",
            "templates": self.inst.templates.len(),
            "nnz": self.nnz,
            "remainder_nnz": self.rest.as_ref().map_or([0; 6], |r| r.nnz()),
            "table_bytes": tables,
            "tasks": tasks,
            "task_bytes": tasks * std::mem::size_of::<Task>(),
            "passes": self.log.lock().unwrap().iter().map(|p| json!({"what": p.what, "rows": p.rows, "entries": p.entries, "seconds": (p.seconds * 1e4).round() / 1e4})).collect::<Vec<_>>(),
        })
    }
}
