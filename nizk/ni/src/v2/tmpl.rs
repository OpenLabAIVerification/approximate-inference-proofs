//! The templates of an instance around their evaluation ([`super::template`]): the digest item
//! ([`enc`], docs/PROTOCOL.md §4.8), the checks before the transcript ([`check`], docs/PROTOCOL.md §3.11), and the expansion into
//! explicit matrices ([`expand`], docs/PROTOCOL.md §3.12.3).
//!
//! **One list.** The loader parses `instance.json` once into `Instance::templates`
//! (`super::format`). The digest, the checks and the verifier's evaluation all read that
//! `Vec<Template>`; nothing else holds a copy, and the pieces of a pair come only from the rule
//! `dyadic-tril` and the pair's four parameters.
//!
//! **What an accepted description guarantees.** For every local entry `(M, r, c, g)` the positions
//! `(row_r(t), col_c(t))`, `t ∈ I_rc`, are inside the matrix, off the rounding rows, the margin rows,
//! the rows of the remainder and the margin values, and no position is written twice, by this or by
//! any other local entry of any template. So the sum that [`super::template::eval_templates`]
//! computes is the evaluation of the matrices that [`expand`] writes out.
//!
//! **Arithmetic.** Bases and strides are any `u64` of the file. Every sum and product of the checks
//! is in `u128` and checked: a description whose addresses pass `2^64` is refused, never wrapped.
//!
//! **The verifier never calls [`expand`].** It is the prover's way to its matrices, and the tests'.

use std::collections::BTreeSet;

use super::instance::{Csr, Enc, Instance, Layout, N_X_BITS};
use super::place::{DyadicTril, Piece};
use super::template::{Address, Class, ColKind, Coord, Form, LocalEntry, Mat, Pair, RowKind, Template};

/// The first field of digest item 1b (docs/PROTOCOL.md §4.8).
pub const TEMPLATES_TAG: &str = "templates-v1";

/// Implementation limit: the evaluation bound of a description, in multiplications ([`bound`]).
/// GPT-2 at 1,024 positions has 2,401,720,020. Not part of the statement or of the digest.
pub const EVAL_MAX: u128 = 1 << 36;

/// Implementation limit: the number of values of the strided coordinates of one address. It
/// bounds the loop of [`check`] over them. GPT-2 has at most 1,024.
pub const STRIDED_MAX: u128 = 1 << 20;

/// Implementation limit of [`expand`]: the entries of the six expanded matrices together.
pub const EXPAND_MAX: u128 = 1 << 31;

/// The names of a template and of its kinds, and the parameters its `theta` kinds name: for
/// messages and for the loader's comparison with the weight pin's layout. Never hashed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Names {
    pub template: Option<String>,
    pub rows: Vec<Option<String>>,
    pub cols: Vec<Option<String>>,
    /// Per column kind, the model parameter it reads (`theta` kinds only).
    pub params: Vec<Option<String>>,
}

/// `template ν (name)`.
pub fn title(nu: usize, name: Option<&str>) -> String {
    match name {
        Some(n) => format!("template {nu} ({n})"),
        None => format!("template {nu}"),
    }
}

// ------------------------------------------------------------------------ the digest item, docs/PROTOCOL.md §4.8

/// The number of a coordinate in the file and in the digest: the index of an axis, then `i`, then `j`.
pub fn coord_number(c: Coord, n_axes: usize) -> u64 {
    match c {
        Coord::Axis(a) => a as u64,
        Coord::I => n_axes as u64,
        Coord::J => n_axes as u64 + 1,
    }
}

/// Digest item 1b (docs/PROTOCOL.md §4.8): every field framed by its length as a `u64`; integers are `u64`, the
/// pair's `d` an `i64`, a numerator an `i128`, all little-endian. Every list starts with its count.
pub fn enc(ts: &[Template]) -> Vec<u8> {
    let mut e = Enc::default();
    e.tag(TEMPLATES_TAG);
    e.u64(ts.len() as u64);
    for t in ts {
        e.u64(t.axes.len() as u64);
        for n in &t.axes {
            e.u64(*n);
        }
        match &t.pair {
            None => {
                e.u64(0);
            }
            Some(p) => {
                e.u64(1).u64(p.r).u64(p.c);
                e.bytes(&p.d.to_le_bytes());
                e.u64(p.inner.code());
            }
        }
        e.u64(t.rows.len() as u64);
        for r in &t.rows {
            e.u64(match r.class {
                Class::Approx => 0,
                Class::Exact => 1,
            });
            enc_address(&mut e, &r.addr, t.axes.len());
        }
        e.u64(t.cols.len() as u64);
        for c in &t.cols {
            match c {
                ColKind::W(ad) => {
                    e.tag("w");
                    enc_address(&mut e, ad, t.axes.len());
                }
                ColKind::Theta(ad) => {
                    e.tag("theta");
                    enc_address(&mut e, ad, t.axes.len());
                }
                ColKind::One => {
                    e.tag("one");
                }
            }
        }
        e.u64(t.entries.len() as u64);
        for LocalEntry { mat, row, col, g } in &t.entries {
            e.u64(match mat {
                Mat::A => 0,
                Mat::B => 1,
                Mat::C => 2,
            });
            e.u64(*row as u64).u64(*col as u64);
            e.bytes(&g.to_le_bytes());
        }
    }
    e.0
}

fn enc_address(e: &mut Enc, ad: &Address, n_axes: usize) {
    e.u64(match ad.form {
        Form::Digits(_) => 0,
        Form::Packed => 1,
    });
    e.u64(ad.base).u64(ad.strided.len() as u64);
    for (c, stride) in &ad.strided {
        e.u64(coord_number(*c, n_axes)).u64(*stride);
    }
    if let Form::Digits(digits) = &ad.form {
        e.u64(digits.len() as u64);
        for (c, p) in digits {
            e.u64(coord_number(*c, n_axes)).u64(*p as u64);
        }
    }
}

// ------------------------------------------------------------------- the checks T1 to T7, docs/PROTOCOL.md §3.11

/// What the descriptions are checked against: the instance's sizes, and the rows and positions
/// that its other parts hold. The runs `(start, length)` are sorted and disjoint.
pub struct Bounds<'a> {
    pub layout: &'a Layout,
    pub s: usize,
    pub m: u64,
    pub m_ex: u64,
    /// The rows of the rounding blocks (approximate structure).
    pub rounding: &'a [(u64, u64)],
    /// The margin rows (exact structure) and the margin values (positions of `W`).
    pub margin_rows: &'a [(u64, u64)],
    pub margin_values: &'a [(u64, u64)],
    /// The explicit matrices, unless there are none (`remainder: "none"`).
    pub remainder: Option<[&'a Csr; 6]>,
}

/// The support of a template's pair: what [`check`] needs of the rule's pieces.
struct Sup {
    /// `|S|`.
    size: u128,
    amax: u32,
    pieces: u128,
}

/// One kind's address, for the loops over all of a template's addresses.
struct Site<'a> {
    kind: Kind,
    ad: &'a Address,
    /// The index bits of the address: `s`, `k_w` or `k_θ`.
    width: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Row(usize),
    Col(usize),
}

/// A template with its position, its names and its support, for the checks.
struct View<'a> {
    nu: usize,
    t: &'a Template,
    names: Option<&'a Names>,
    sup: Option<Sup>,
}

impl View<'_> {
    fn title(&self) -> String {
        title(self.nu, self.names.and_then(|n| n.template.as_deref()))
    }

    fn kind(&self, k: Kind) -> String {
        let (what, i, names) = match k {
            Kind::Row(r) => ("row", r, self.names.map(|n| &n.rows)),
            Kind::Col(c) => ("column", c, self.names.map(|n| &n.cols)),
        };
        match names.and_then(|n| n.get(i)?.as_deref()) {
            Some(n) => format!("{what} kind {i} ({n})"),
            None => format!("{what} kind {i}"),
        }
    }

    /// `assert_parameters: template ν (name), row kind r (name): text`.
    fn refuse<T>(&self, k: Kind, text: String) -> Result<T, String> {
        Err(format!("assert_parameters: {}, {}: {text}", self.title(), self.kind(k)))
    }

    /// The extent of a coordinate that [`check_form`] accepted.
    fn extent(&self, c: Coord) -> u128 {
        let pair = || self.t.pair.as_ref().expect("check_form: a coordinate of the pair needs a pair");
        (match c {
            Coord::Axis(a) => self.t.axes[a],
            Coord::I => pair().r,
            Coord::J => pair().c,
        }) as u128
    }

    fn sites(&self, b: &Bounds) -> Vec<Site<'_>> {
        let rows = self.t.rows.iter().enumerate().map(|(r, k)| Site { kind: Kind::Row(r), ad: &k.addr, width: b.s as u32 });
        let cols = self.t.cols.iter().enumerate().filter_map(|(c, k)| match k {
            ColKind::W(ad) => Some(Site { kind: Kind::Col(c), ad, width: b.layout.w.k as u32 }),
            ColKind::Theta(ad) => Some(Site { kind: Kind::Col(c), ad, width: b.layout.theta.k as u32 }),
            ColKind::One => None,
        });
        rows.chain(cols).collect()
    }

    fn support(&self) -> &Sup {
        self.sup.as_ref().expect("check_form: a packed address needs a pair")
    }

    /// The smallest and the largest value of an address over the box of its coordinates: for an
    /// address in digits mode that reads both `i` and `j`, the whole box `[R] × [C]`, which also
    /// reserves the positions of the pairs outside the support. `None` past `2^128`.
    fn range(&self, ad: &Address) -> Option<(u128, u128)> {
        let top = |c: Coord| self.extent(c) - 1;
        let mut hi = (ad.base as u128).checked_add(match &ad.form {
            Form::Packed => self.support().size - 1,
            Form::Digits(d) => digits_top(d, top)?,
        })?;
        for (c, stride) in &ad.strided {
            hi = hi.checked_add((*stride as u128).checked_mul(top(*c))?)?;
        }
        Some((ad.base as u128, hi))
    }
}

/// `Σ_l 2^{p_l}·top(a_l)`, the largest value of the digits. The shifts are below the width.
fn digits_top(digits: &[(Coord, u32)], top: impl Fn(Coord) -> u128) -> Option<u128> {
    digits.iter().try_fold(0u128, |s, (c, p)| s.checked_add(top(*c).checked_mul(1u128.checked_shl(*p)?)?))
}

fn coord_text(c: Coord, n_axes: usize) -> String {
    match c {
        Coord::Axis(_) => format!("{}", coord_number(c, n_axes)),
        Coord::I => format!("{} (i)", coord_number(c, n_axes)),
        Coord::J => format!("{} (j)", coord_number(c, n_axes)),
    }
}

/// The checks of docs/PROTOCOL.md §3.11 on the description, before the transcript, in the order T1 to T7 of
/// docs/FORMAT.md §14.3: each group runs over all templates before the next one starts. T1
/// makes the coordinates and the pairs meaningful, T2 bounds the loops that follow, T3 the
/// addresses, T4 their injectivity, T5 their ranges, T6 the rows, T7 the columns. The time is about
/// the description's size, times at most [`STRIDED_MAX`].
///
/// It runs in `assert_parameters()` after every other check, so the instance's sizes, its blocks and
/// its margin block are already checked.
pub fn check(ts: &[Template], names: &[Names], b: &Bounds) -> Result<(), String> {
    let mut views = Vec::with_capacity(ts.len());
    for (nu, t) in ts.iter().enumerate() {
        let mut v = View { nu, t, names: names.get(nu), sup: None };
        check_form(&mut v, b)?;
        views.push(v);
    }
    check_limits(&views, b)?;
    for v in &views {
        for site in v.sites(b) {
            check_address(v, &site)?;
        }
    }
    for v in &views {
        for site in v.sites(b) {
            check_injective(v, &site)?;
        }
    }
    let ranges = views.iter().map(|v| check_ranges(v, b)).collect::<Result<Vec<_>, _>>()?;
    check_rows(&views, &ranges, b)?;
    check_columns(&views, &ranges, b)
}

/// T1: the shape of a template (docs/PROTOCOL.md §3.12). It also generates the pair's support.
fn check_form(v: &mut View, b: &Bounds) -> Result<(), String> {
    let t = v.t;
    let n_axes = t.axes.len();
    if let Some(a) = t.axes.iter().position(|n| *n == 0) {
        return Err(format!("assert_parameters: {}: axis {a} has extent 0", v.title()));
    }
    if let Some(Pair { r, c, d, inner }) = t.pair {
        // −R < d ≤ C − 2, d = 0 (the only d implemented) and at most 2^32 entries: the rule's own checks.
        let rule = DyadicTril { r, c, d, inner, tau: 0, base: 0 };
        let pieces = rule.check(r, c, 32, 1 << 32).map_err(|e| format!("assert_parameters: {}: pair: {e}", v.title()))?;
        v.sup = Some(Sup {
            size: rule.count().expect("the rule's check bounded the support"),
            amax: pieces.iter().map(|q| q.a).max().expect("a support is not empty"),
            pieces: pieces.len() as u128,
        });
    }
    for Site { kind, ad, width } in v.sites(b) {
        let coords = ad.strided.iter().map(|x| x.0).chain(match &ad.form {
            Form::Digits(d) => d.iter().map(|x| x.0).collect(),
            Form::Packed => vec![],
        });
        let mut seen = BTreeSet::new();
        for c in coords {
            let exists = match c {
                Coord::Axis(a) => a < n_axes,
                Coord::I | Coord::J => t.pair.is_some(),
            };
            if !exists {
                let pair = if t.pair.is_some() { "yes" } else { "no" };
                return v.refuse(kind, format!("coordinate {} does not exist ({n_axes} axes, pair: {pair})", coord_text(c, n_axes)));
            }
            if !seen.insert(c) {
                return v.refuse(kind, format!("coordinate {} occurs twice in one address", coord_text(c, n_axes)));
            }
        }
        if ad.strided.iter().any(|(c, _)| !matches!(c, Coord::Axis(_))) {
            return v.refuse(kind, "i and j are never strided".into());
        }
        if ad.strided.windows(2).any(|w| w[0].0 >= w[1].0) {
            return v.refuse(kind, "the strided coordinates are not in increasing order".into());
        }
        if ad.strided.iter().any(|(_, stride)| *stride == 0) {
            return v.refuse(kind, "a stride of 0".into());
        }
        match &ad.form {
            Form::Digits(d) => {
                if d.windows(2).any(|w| w[0].1 >= w[1].1) || d.last().is_some_and(|x| x.1 >= width) {
                    return v.refuse(kind, format!("the digit shifts are not strictly increasing below the width {width}"));
                }
            }
            Form::Packed => {
                if t.pair.is_none() {
                    return v.refuse(kind, "a packed address needs a pair".into());
                }
            }
        }
    }
    if t.cols.iter().filter(|c| **c == ColKind::One).count() > 1 {
        return Err(format!("assert_parameters: {}: two column kinds of space one", v.title()));
    }
    if t.entries.is_empty() {
        return Err(format!("assert_parameters: {}: no local entry", v.title()));
    }
    let key = |e: &LocalEntry| (e.mat, e.row, e.col);
    for (i, e) in t.entries.iter().enumerate() {
        let refuse = |text: String| Err(format!("assert_parameters: {}, entry {i}: {text}", v.title()));
        if e.row >= t.rows.len() {
            return refuse(format!("row kind {} does not exist", e.row));
        }
        if e.col >= t.cols.len() {
            return refuse(format!("column kind {} does not exist", e.col));
        }
        if i > 0 && key(&t.entries[i - 1]) == key(e) {
            return refuse("a duplicate local entry".into());
        }
        if i > 0 && key(&t.entries[i - 1]) > key(e) {
            return refuse("the local entries are not sorted by (matrix, row kind, column kind)".into());
        }
        if e.g == 0 {
            return refuse("a zero numerator".into());
        }
        if e.g.unsigned_abs() > 1u128 << N_X_BITS {
            return refuse(format!("a numerator exceeds N_X = 2^{N_X_BITS}"));
        }
    }
    Ok(())
}

/// The number of values of a set of coordinates, saturated.
fn values(v: &View, coords: impl Iterator<Item = Coord>) -> u128 {
    coords.fold(1u128, |n, c| n.saturating_mul(v.extent(c)))
}

/// T2: the two implementation limits, before the loops that they bound.
fn check_limits(views: &[View], b: &Bounds) -> Result<(), String> {
    for v in views {
        for site in v.sites(b) {
            if values(v, site.ad.strided.iter().map(|x| x.0)) > STRIDED_MAX {
                return v.refuse(site.kind, "the strided coordinates have more than 2^20 values (implementation limit)".into());
            }
        }
    }
    let total = views.iter().fold(0u128, |s, v| s.saturating_add(cost(v, b)));
    if total > EVAL_MAX {
        return Err(format!("assert_parameters: templates: the evaluation bound is {total} > 2^36 multiplications (implementation limit)"));
    }
    Ok(())
}

/// The multiplications of one template's evaluation at most (docs/FORMAT.md §14.4), saturated:
/// over the distinct pairs of a row kind and a column kind that have a local entry, plus two per
/// entry.
fn cost(v: &View, b: &Bounds) -> u128 {
    let (s, k) = (b.s as u128, b.layout.k as u128);
    let w = s.max(k);
    let pairs: BTreeSet<(usize, usize)> = v.t.entries.iter().map(|e| (e.row, e.col)).collect();
    let mut total = 2 * v.t.entries.len() as u128;
    for (r, c) in pairs {
        let row = &v.t.rows[r].addr;
        let col = match &v.t.cols[c] {
            ColKind::W(ad) | ColKind::Theta(ad) => Some(ad),
            ColKind::One => None,
        };
        let both = || std::iter::once(row).chain(col);
        let en: BTreeSet<Coord> = both().flat_map(|ad| ad.strided.iter().map(|x| x.0)).collect();
        let n = values(v, en.iter().copied());
        let packed = |ad: &Address| ad.form == Form::Packed;
        let each = match col {
            Some(c) if packed(row) && packed(c) => 20 * w,
            None if packed(row) => 4 * s,
            _ => {
                let mut free: BTreeSet<Coord> = BTreeSet::new();
                for ad in both() {
                    match &ad.form {
                        Form::Digits(d) => free.extend(d.iter().map(|x| x.0)),
                        Form::Packed => free.extend([Coord::I, Coord::J]),
                    }
                }
                let cells = if free.contains(&Coord::I) && free.contains(&Coord::J) { v.support().pieces } else { 1 };
                let free = free.iter().filter(|c| !en.contains(c)).count() as u128;
                cells.saturating_mul(free * (20 * w + 1) + s + k)
            }
        };
        total = total.saturating_add(n.saturating_mul(each));
    }
    total
}

/// The evaluation bound of a description that [`check`] accepted, for reports.
pub fn bound(ts: &[Template], b: &Bounds) -> u128 {
    let views = ts.iter().enumerate().map(|(nu, t)| {
        let sup = t.pair.map(|Pair { r, c, d, inner }| {
            let pieces = DyadicTril { r, c, d, inner, tau: 0, base: 0 }.pieces().map_or(0, |p| p.len());
            Sup { size: 0, amax: 0, pieces: pieces as u128 }
        });
        View { nu, t, names: None, sup }
    });
    views.fold(0u128, |s, v| s.saturating_add(cost(&v, b)))
}

/// T3: no carry, at every value of the strided coordinates.
fn check_address(v: &View, site: &Site) -> Result<(), String> {
    let (ad, width) = (site.ad, site.width);
    let end = 1u128 << width;
    let past = || v.refuse(site.kind, format!("the address reaches past 2^{width}"));
    let mut tau = vec![0u128; ad.strided.len()];
    loop {
        // b = B + Σ λ_e·t_e
        let at = ad.strided.iter().zip(&tau).try_fold(ad.base as u128, |b, ((_, stride), t)| b.checked_add((*stride as u128).checked_mul(*t)?));
        let Some(b) = at else { return past() };
        match &ad.form {
            Form::Packed => {
                let sup = v.support();
                if b % (1u128 << sup.amax) != 0 {
                    return v.refuse(site.kind, format!("the packed base {b} is not a multiple of 2^a_max = 2^{}", sup.amax));
                }
                if b.checked_add(sup.size).is_none_or(|e| e > end) {
                    return past();
                }
            }
            Form::Digits(digits) => {
                if b >= end {
                    return past();
                }
                for (l, (c, p)) in digits.iter().enumerate() {
                    let bits = digits.get(l + 1).map_or(width, |x| x.1) - p;
                    let (value, n) = ((b >> p) & ((1u128 << bits) - 1), v.extent(*c));
                    if value + n > 1u128 << bits {
                        let c = coord_text(*c, v.t.axes.len());
                        return v.refuse(site.kind, format!("digit {l} (coordinate {c}, shift {p}) carries at base {b}: field value {value} + extent {n} > 2^{bits}"));
                    }
                }
            }
        }
        // The next value of the strided coordinates.
        let Some(k) = (0..tau.len()).find(|k| tau[*k] + 1 < v.extent(ad.strided[*k].0)) else { return Ok(()) };
        tau[..k].fill(0);
        tau[k] += 1;
    }
}

/// T4: an address takes no value twice. The digits (or `δ`) alone are injective since nothing
/// carries; each strided coordinate, by increasing stride, steps over everything before it.
fn check_injective(v: &View, site: &Site) -> Result<(), String> {
    let ad = site.ad;
    let past = || format!("assert_parameters: {}, {}: the address reaches past 2^{}", v.title(), v.kind(site.kind), site.width);
    let mut span = match &ad.form {
        Form::Packed => v.support().size,
        Form::Digits(d) => 1 + digits_top(d, |c| v.extent(c) - 1).ok_or_else(past)?,
    };
    let mut strided: Vec<(u64, Coord)> = ad.strided.iter().filter(|(c, _)| v.extent(*c) >= 2).map(|(c, l)| (*l, *c)).collect();
    strided.sort_unstable();
    for (stride, c) in strided {
        if (stride as u128) < span {
            let c = coord_text(c, v.t.axes.len());
            return v.refuse(site.kind, format!("not injective: the stride {stride} of coordinate {c} is below the span {span} of what precedes it"));
        }
        span = (stride as u128).checked_mul(v.extent(c) - 1).and_then(|x| span.checked_add(x)).ok_or_else(past)?;
    }
    Ok(())
}

/// The bounding intervals `[lo, hi]` of a template's row kinds and column kinds (`None` for `one`).
struct Ranges {
    rows: Vec<(u64, u64)>,
    cols: Vec<Option<(u64, u64)>>,
}

/// T5: every address below the end of its structure or of its oracle's used part.
fn check_ranges(v: &View, b: &Bounds) -> Result<Ranges, String> {
    let mut out = Ranges { rows: vec![], cols: vec![None; v.t.cols.len()] };
    for site in v.sites(b) {
        let Some((lo, hi)) = v.range(site.ad) else {
            return v.refuse(site.kind, format!("the address reaches past 2^{}", site.width));
        };
        match site.kind {
            Kind::Row(r) => {
                let m = match v.t.rows[r].class {
                    Class::Approx => b.m,
                    Class::Exact => b.m_ex,
                };
                if hi >= m as u128 {
                    return v.refuse(site.kind, format!("reaches row {hi} of a structure with {m} rows"));
                }
                out.rows.push((lo as u64, hi as u64));
            }
            Kind::Col(c) => {
                let (what, n) = match v.t.cols[c] {
                    ColKind::Theta(_) => ("n_θ^used", b.layout.theta.n_used),
                    _ => ("n_w^used", b.layout.w.n_used),
                };
                if hi >= n as u128 {
                    return v.refuse(site.kind, format!("reaches position {hi} at or past {what} = {n}"));
                }
                out.cols[c] = Some((lo as u64, hi as u64));
            }
        }
    }
    Ok(out)
}

/// The smallest position of `[lo, hi]` in one of the sorted, disjoint runs.
fn first_common(runs: &[(u64, u64)], (lo, hi): (u64, u64)) -> Option<u64> {
    let i = runs.partition_point(|(a, n)| a + n <= lo);
    runs.get(i).map(|(a, _)| (*a).max(lo)).filter(|x| *x <= hi)
}

/// The first of `[lo, hi]`, all rows of `m`, that has an entry.
fn first_nonempty(m: &Csr, (lo, hi): (u64, u64)) -> Option<u64> {
    let first = m.row_ptr[lo as usize];
    // The last row that starts at the offset `first` is the first one with an entry, if any is.
    (m.row_ptr[hi as usize + 1] != first).then(|| m.row_ptr.partition_point(|p| *p <= first) as u64 - 1)
}

/// The two intervals that share a position, if two of them do: sorted by their first position,
/// then some two neighbours do. Returns their tags and that position.
fn overlap<T: Copy + Ord>(mut v: Vec<((u64, u64), T)>) -> Option<(T, T, u64)> {
    v.sort_unstable();
    v.windows(2).find(|w| w[1].0.0 <= w[0].0.1).map(|w| (w[0].1, w[1].1, w[1].0.0))
}

/// T6: the rows. In each structure the ranges of all row kinds of all templates are disjoint, and
/// none holds a rounding row, a margin row or a row with an entry of the remainder.
fn check_rows(views: &[View], ranges: &[Ranges], b: &Bounds) -> Result<(), String> {
    for class in [Class::Approx, Class::Exact] {
        let mut all = Vec::new();
        for (v, q) in views.iter().zip(ranges) {
            all.extend(v.t.rows.iter().zip(&q.rows).enumerate().filter(|(_, (k, _))| k.class == class).map(|(r, (_, range))| (*range, (v.nu, r))));
        }
        if let Some(((n1, r1), (n2, r2), x)) = overlap(all) {
            return Err(format!(
                "assert_parameters: {}, {} and {}, {} share rows (both reach {x})",
                views[n1].title(),
                views[n1].kind(Kind::Row(r1)),
                views[n2].title(),
                views[n2].kind(Kind::Row(r2))
            ));
        }
    }
    for (v, q) in views.iter().zip(ranges) {
        for (r, (RowKind { class, .. }, range)) in v.t.rows.iter().zip(&q.rows).enumerate() {
            let (runs, what, mats) = match class {
                Class::Approx => (b.rounding, "rounding", 0..3),
                Class::Exact => (b.margin_rows, "margin", 3..6),
            };
            if let Some(x) = first_common(runs, *range) {
                return v.refuse(Kind::Row(r), format!("its range holds a {what} row ({x})"));
            }
            if let Some(x) = b.remainder.and_then(|rem| rem[mats].iter().filter_map(|m| first_nonempty(m, *range)).min()) {
                return v.refuse(Kind::Row(r), format!("its range holds row {x} of the remainder, which has an entry"));
            }
        }
    }
    Ok(())
}

/// T7: the columns. In one template the ranges of the kinds of one space are disjoint, and none of
/// space `w` holds a margin value.
fn check_columns(views: &[View], ranges: &[Ranges], b: &Bounds) -> Result<(), String> {
    for (v, q) in views.iter().zip(ranges) {
        let of = |theta: bool| -> Vec<((u64, u64), usize)> {
            let in_space = |c: &ColKind| matches!(c, ColKind::Theta(_)) == theta;
            v.t.cols.iter().zip(&q.cols).enumerate().filter(|(_, (k, _))| in_space(k)).filter_map(|(c, (_, range))| Some(((*range)?, c))).collect()
        };
        for theta in [false, true] {
            if let Some((c1, c2, x)) = overlap(of(theta)) {
                let (c1, c2) = (c1.min(c2), c1.max(c2));
                return Err(format!("assert_parameters: {}: {} and {} share positions (both reach {x})", v.title(), v.kind(Kind::Col(c1)), v.kind(Kind::Col(c2))));
            }
        }
        for (range, c) in of(false) {
            if let Some(x) = first_common(b.margin_values, range) {
                return v.refuse(Kind::Col(c), format!("its range meets the margin values ({x})"));
            }
        }
    }
    Ok(())
}

/// The bounding intervals of the `theta` kinds that name a parameter, for the loader's
/// comparison with the weight pin's layout (T8): the message's prefix, the parameter's name, `lo`, `hi`.
/// Only for a description that [`check`] accepted.
pub fn param_ranges(ts: &[Template], names: &[Names]) -> Vec<(String, String, u64, u64)> {
    let mut out = Vec::new();
    for (nu, (t, n)) in ts.iter().zip(names).enumerate() {
        let sup = t.pair.map(|Pair { r, c, d, inner }| Sup { size: DyadicTril { r, c, d, inner, tau: 0, base: 0 }.count().unwrap_or(1), amax: 0, pieces: 0 });
        let v = View { nu, t, names: Some(n), sup };
        for (c, (k, p)) in t.cols.iter().zip(&n.params).enumerate() {
            if let (ColKind::Theta(ad), Some(p)) = (k, p) {
                let (lo, hi) = v.range(ad).expect("check: the address is below n_θ^used");
                out.push((format!("assert_parameters: {}, {}", v.title(), v.kind(Kind::Col(c))), p.clone(), lo as u64, hi as u64));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------- the expansion, docs/PROTOCOL.md §3.12.3

/// The six explicit matrices of an instance with templates: its remainder, and `g` at
/// `(row_r(t), col_c(t))` for every local entry `(M, r, c, g)` and every `t` of `I_rc`.
///
/// **For the prover and the tests. The verifier never calls it.** The instance's digest stays the
/// template instance's: the matrices are the prover's reading of it.
pub fn expand(inst: &Instance) -> Result<[Csr; 6], String> {
    inst.assert_parameters()?;
    let ts = &inst.templates;
    // How many entries, before any is written.
    let mut total: u128 = if inst.no_remainder { 0 } else { inst.matrices().iter().map(|m| m.nnz() as u128).sum() };
    let sets = ts.iter().map(IndexSets::new).collect::<Result<Vec<_>, _>>()?;
    for (t, set) in ts.iter().zip(&sets) {
        for e in &t.entries {
            total = total.saturating_add(set.count(t, e));
        }
    }
    if total > EXPAND_MAX {
        return Err(format!("the templates expand to {total} matrix entries: more than 2^31 (implementation limit of the expansion in memory)"));
    }
    let l = &inst.layout;
    let mut out: [Csr; 6] = Default::default();
    for (i, slot) in out.iter_mut().enumerate() {
        let mut e: Vec<(u32, u32, i128)> = Vec::new();
        let rem = inst.matrices()[i];
        if !inst.no_remainder {
            for r in 0..rem.rows {
                let (cols, vals) = rem.row(r);
                e.extend(cols.iter().zip(vals).map(|(c, v)| (r as u32, *c, *v)));
            }
        }
        for (t, set) in ts.iter().zip(&sets) {
            for le in &t.entries {
                let row = &t.rows[le.row];
                if le.mat as usize + if row.class == Class::Exact { 3 } else { 0 } == i {
                    set.write(t, le, l, &mut e);
                }
            }
        }
        let n = e.len();
        *slot = Csr::from_entries(rem.rows, e)?;
        // from_entries adds up entries on one position. docs/PROTOCOL.md §3.11 excludes them.
        if slot.nnz() != n {
            return Err(format!("the expansion of the templates has {} entries on a position of another one", n - slot.nnz()));
        }
    }
    Ok(out)
}

/// The values of a template's coordinates, for its expansion.
struct IndexSets {
    /// The support's rectangles.
    pieces: Vec<Piece>,
}

/// An address as a linear form: the base, a factor per axis, the factors of `i` and `j`, and
/// whether `δ(i, j)` is added.
struct Linear {
    base: u64,
    axes: Vec<u64>,
    i: u64,
    j: u64,
    packed: bool,
}

impl Linear {
    fn new(t: &Template, ad: &Address) -> Linear {
        let mut f = Linear { base: ad.base, axes: vec![0; t.axes.len()], i: 0, j: 0, packed: false };
        let digits: &[(Coord, u32)] = match &ad.form {
            Form::Digits(d) => d,
            Form::Packed => {
                f.packed = true;
                &[]
            }
        };
        for (c, by) in ad.strided.iter().copied().chain(digits.iter().map(|(c, p)| (*c, 1u64 << p))) {
            match c {
                Coord::Axis(a) => f.axes[a] = by,
                Coord::I => f.i = by,
                Coord::J => f.j = by,
            }
        }
        f
    }
}

impl IndexSets {
    fn new(t: &Template) -> Result<IndexSets, String> {
        let pieces = match t.pair {
            Some(Pair { r, c, d, inner }) => DyadicTril { r, c, d, inner, tau: 0, base: 0 }.pieces()?,
            None => vec![],
        };
        Ok(IndexSets { pieces })
    }

    /// The addresses of a local entry, the axes that they read, and whether they read `i` and `j`.
    fn reads(t: &Template, e: &LocalEntry) -> (Linear, Option<Linear>, Vec<usize>, bool, bool) {
        let row = Linear::new(t, &t.rows[e.row].addr);
        let col = match &t.cols[e.col] {
            ColKind::W(ad) | ColKind::Theta(ad) => Some(Linear::new(t, ad)),
            ColKind::One => None,
        };
        let any = |f: &dyn Fn(&Linear) -> bool| f(&row) || col.as_ref().is_some_and(f);
        let axes = (0..t.axes.len()).filter(|a| any(&|x| x.axes[*a] != 0)).collect();
        let (i, j) = (any(&|x| x.i != 0 || x.packed), any(&|x| x.j != 0 || x.packed));
        (row, col, axes, i, j)
    }

    /// `|I_rc|`, saturated.
    fn count(&self, t: &Template, e: &LocalEntry) -> u128 {
        let (_, _, axes, i, j) = Self::reads(t, e);
        let ij = match (&t.pair, i, j) {
            (Some(p), true, false) => p.r as u128,
            (Some(p), false, true) => p.c as u128,
            (Some(_), true, true) => self.pieces.iter().map(|q| (q.i1 - q.i0) as u128 * (q.j1 - q.j0) as u128).sum(),
            _ => 1,
        };
        axes.iter().fold(ij, |n, a| n.saturating_mul(t.axes[*a] as u128))
    }

    /// Append `(row_r(t), col_c(t), g)` for every `t` of `I_rc`.
    fn write(&self, t: &Template, e: &LocalEntry, l: &Layout, out: &mut Vec<(u32, u32, i128)>) {
        let (row, col, axes, i, j) = Self::reads(t, e);
        let first = match &t.cols[e.col] {
            ColKind::W(_) => l.w.col(0),
            ColKind::Theta(_) => l.theta.col(0),
            ColKind::One => l.c_one,
        };
        // The pairs (i, j) with δ: j ≤ i + d when both are read, all values when one is.
        let mut ij: Vec<(u64, u64, u64)> = Vec::new();
        match (&t.pair, i, j) {
            (Some(p), true, false) => ij.extend((0..p.r).map(|i| (i, 0, 0))),
            (Some(p), false, true) => ij.extend((0..p.c).map(|j| (0, j, 0))),
            (Some(_), true, true) => {
                for q in &self.pieces {
                    for i in q.i0..q.i1 {
                        ij.extend((q.j0..q.j1).map(|j| (i, j, q.pos(i, j))));
                    }
                }
            }
            _ => ij.push((0, 0, 0)),
        }
        let mut tau = vec![0u64; axes.len()];
        loop {
            let at = |f: &Linear| axes.iter().zip(&tau).fold(f.base, |b, (a, t)| b + f.axes[*a] * t);
            let (r0, c0) = (at(&row), col.as_ref().map(at));
            for (i, j, delta) in &ij {
                let add = |f: &Linear| f.i * i + f.j * j + if f.packed { *delta } else { 0 };
                let c = first + col.as_ref().map_or(0, |f| c0.unwrap() + add(f));
                out.push(((r0 + add(&row)) as u32, c as u32, e.g));
            }
            let Some(k) = (0..axes.len()).find(|k| tau[*k] + 1 < t.axes[axes[*k]]) else { return };
            tau[..k].fill(0);
            tau[k] += 1;
        }
    }
}
