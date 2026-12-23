//! Independent tests of the templates' checks (`super::tmpl::check`) and of their evaluation
//! (`super::template::eval_templates`), by brute force.
//!
//! Written from docs/PROTOCOL.md §3.11, §3.12, §4.7.5, §4.8 and the Python of §3.4.2 alone. **Keep it so:** 1, 2, 4 and 5 share no code with
//! `tests_template`, `tests_tmpl` or the checked modules: their own `δ`, index sets and expansion. That is
//! their value.
//!
//! 1. `accepted_descriptions_are_what_tm_says`: random descriptions, most of them with one or two
//!    faults (a moved base, a smaller stride, a moved shift, a larger extent, a copied address, a row
//!    kind on a rounding, margin or remainder row, a column kind on the margin values, numbers near
//!    `2^64`, bad local entries). Whatever `tmpl::check` accepts must have, by brute force: every
//!    address inside its width and its structure or oracle, no position written twice, no row on a
//!    rounding row, a margin row or a row of the remainder with an entry, no `w` column on a margin
//!    value, every address injective on its own index set, well-formed local entries, and
//!    `eval_templates` equal to the sum over the expansion.
//! 2. `the_evaluation_is_the_expansion_or_an_error`: the same descriptions without the checks: an
//!    `Ok` of the evaluation is the sum over the expansion.
//! 3. `forgeries_through_the_prover`: on the hand-built instance of `tests_tmpl`, a prover whose matrices
//!    differ from the description (an entry dropped at the end of a range, an entry added in a gap
//!    that an address reserves, a `Θ` column read in `W`, an exact row proved as approximate) is
//!    rejected.
//! 4. `gpt2_the_whole_description_by_direct_sum` (`#[ignore]`): on a generated instance, the closed form
//!    against the sum over every entry (8.0·10⁹ at 512 + 512: 40 s on 16 threads, 0.5 GiB).
//! 5. `gpt2_sampled_rows_of_the_description` (`#[ignore]`): the same row by row, on sampled rows.
//!
//! `TMPL_FUZZ_ROUNDS` sets the descriptions of 1 and of 2; the default takes about 10 s. 4 and 5 read
//! `TMPL_INSTANCE`, the directory of an `instance.json`, and 5 reads `TMPL_SAMPLES`:
//! `TMPL_INSTANCE=<dir> cargo test --release -p ni --lib -- tests_tmpl_fuzz::gpt2 --ignored --nocapture`.

use std::collections::{BTreeSet, HashMap, HashSet};

use ff::{FieldElem as Fe, FieldMont};
use transcript::Transcript;

use super::instance::{Block, Csr, Layout};
use super::place::Inner;
use super::template::*;
use super::tmpl::{self, Bounds};
use crate::blocks::eq_at;
use crate::field::pow2;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { (self.next() >> 11) % n }
    }
    fn within(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }
    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.below(den) < num
    }
    fn fe(&mut self, m: &FieldMont) -> Fe {
        m.to_mont((((self.next() as u128) << 64) | self.next() as u128) % m.modulus())
    }
    fn fes(&mut self, m: &FieldMont, n: usize) -> Vec<Fe> {
        (0..n).map(|_| self.fe(m)).collect()
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for k in (1..v.len()).rev() {
            v.swap(k, self.below(k as u64 + 1) as usize);
        }
    }
}

fn mont() -> FieldMont {
    FieldMont::new(Transcript::new(b"q", &[77; 32]).challenge_prime_p("q"))
}

fn clog2(n: u64) -> u32 {
    if n <= 1 { 0 } else { 64 - (n - 1).leading_zeros() }
}

// ------------------------------------------------------------------ docs/PROTOCOL.md §3.4.2, from its Python

type Shape = (u64, u64, u64, u64, u32);

fn r_tri(l: u64, oi: u64, oj: u64, col: bool, out: &mut Vec<Shape>) {
    if l == 0 {
        return;
    }
    if l == 1 {
        out.push((oi, oi + 1, oj, oj + 1, 0));
        return;
    }
    let h = 63 - (l - 1).leading_zeros(); // (L - 1).bit_length() - 1
    let p = 1u64 << h;
    let q = l - p;
    if col {
        r_tri(p, oi, oj, col, out);
        out.push((oi + p, oi + l, oj, oj + p, h));
        r_tri(q, oi + p, oj + p, col, out);
    } else {
        r_tri(q, oi, oj, col, out);
        out.push((oi + q, oi + l, oj, oj + q, h));
        r_tri(p, oi + q, oj + q, col, out);
    }
}

fn r_split(i0: u64, i1: u64, j0: u64, j1: u64, col: bool, out: &mut Vec<Shape>) {
    if i1 <= i0 || j1 <= j0 {
        return;
    }
    let n = if col { j1 - j0 } else { i1 - i0 };
    let mut s = if col { j0 } else { i0 };
    for e in (0..64 - n.leading_zeros()).rev() {
        if (n >> e) & 1 == 1 {
            if col {
                out.push((i0, i1, s, s + (1 << e), e));
            } else {
                out.push((s, s + (1 << e), j0, j1, e));
            }
            s += 1 << e;
        }
    }
}

/// `δ` on `tril(d)` of `[R] × [C]` at base 0, and `a_max`; `None` unless `−R < d ≤ C − 2`. Checked
/// here to be a bijection of the support onto `[0, |S|)`.
fn r_delta(r: u64, c: u64, d: i64, col: bool) -> Option<(HashMap<(u64, u64), u64>, u32)> {
    let (ri, ci) = (r as i64, c as i64);
    if r < 1 || c < 1 || d <= -ri || d > ci - 2 {
        return None;
    }
    let ia = ri.min(0i64.max(-d));
    let ib = ri.min(ia.max(ci - d));
    let c0 = ia + d;
    let mut sh = Vec::new();
    r_split(ia as u64, ib as u64, 0, c0 as u64, col, &mut sh);
    r_tri((ib - ia) as u64, ia as u64, c0 as u64, col, &mut sh);
    r_split(ib as u64, r, 0, c, col, &mut sh);
    let amax = sh.iter().map(|s| s.4).max()?;
    sh.sort_by_key(|s| std::cmp::Reverse(s.4));
    let (mut o, mut map) = (0u64, HashMap::new());
    for (i0, i1, j0, j1, a) in sh {
        assert_eq!(o % (1 << a), 0);
        let base = o >> a;
        for i in i0..i1 {
            for j in j0..j1 {
                let pos = if col { ((base + (i - i0)) << a) + (j - j0) } else { ((base + (j - j0)) << a) + (i - i0) };
                assert!(map.insert((i, j), pos).is_none());
            }
        }
        o += (i1 - i0) * (j1 - j0);
    }
    let want: HashSet<(u64, u64)> = (0..r).flat_map(|i| (0..c).filter(move |j| (*j as i64) <= i as i64 + d).map(move |j| (i, j))).collect();
    assert_eq!(map.keys().copied().collect::<HashSet<_>>(), want, "δ is not on the support");
    let mut pos: Vec<u64> = map.values().copied().collect();
    pos.sort_unstable();
    assert!(pos.iter().enumerate().all(|(n, p)| *p == n as u64), "δ is not onto [0, |S|)");
    Some((map, amax))
}

// ------------------------------------------------------------------ docs/PROTOCOL.md §3.12.2, docs/PROTOCOL.md §3.12.3 by brute force

const MAX_AXES: usize = 6;

fn ci(c: Coord) -> usize {
    match c {
        Coord::Axis(a) => a,
        Coord::I => MAX_AXES,
        Coord::J => MAX_AXES + 1,
    }
}

/// A template's meaning. `None` from `new` if its shape is not docs/PROTOCOL.md §3.12's.
struct Sem {
    axes: Vec<u64>,
    pair: Option<Pair>,
    delta: Option<HashMap<(u64, u64), u64>>,
    /// `δ(i, j)` at `i·C + j`, for the direct sums over a whole description.
    dense: Vec<u64>,
    amax: u32,
}

impl Sem {
    fn new(t: &Template) -> Option<Sem> {
        if t.axes.len() > MAX_AXES || t.axes.contains(&0) {
            return None;
        }
        let (delta, amax) = match t.pair {
            Some(p) => {
                let (d, a) = r_delta(p.r, p.c, p.d, p.inner == Inner::Col)?;
                (Some(d), a)
            }
            None => (None, 0),
        };
        let mut dense = Vec::new();
        if let (Some(p), Some(d)) = (t.pair, &delta) {
            dense = vec![u64::MAX; (p.r * p.c) as usize];
            for ((i, j), x) in d {
                dense[(i * p.c + j) as usize] = *x;
            }
        }
        Some(Sem { axes: t.axes.clone(), pair: t.pair, delta, dense, amax })
    }

    fn extent(&self, c: Coord) -> u64 {
        match c {
            Coord::Axis(a) => self.axes[a],
            Coord::I => self.pair.unwrap().r,
            Coord::J => self.pair.unwrap().c,
        }
    }

    fn coords(ad: &Address) -> Vec<Coord> {
        let mut v: Vec<Coord> = ad.strided.iter().map(|x| x.0).collect();
        match &ad.form {
            Form::Digits(d) => v.extend(d.iter().map(|x| x.0)),
            Form::Packed => v.extend([Coord::I, Coord::J]),
        }
        v
    }

    /// docs/PROTOCOL.md §3.12.2's shape of an address of `width` bits.
    fn shape_ok(&self, ad: &Address, width: u32) -> bool {
        let cs = Self::coords(ad);
        let exist = cs.iter().all(|c| match c {
            Coord::Axis(a) => *a < self.axes.len(),
            _ => self.pair.is_some(),
        });
        let once = cs.iter().collect::<HashSet<_>>().len() == cs.len();
        let strided = ad.strided.iter().all(|(c, l)| matches!(c, Coord::Axis(_)) && *l >= 1) && ad.strided.windows(2).all(|w| w[0].0 < w[1].0);
        let form = match &ad.form {
            Form::Digits(d) => d.windows(2).all(|w| w[0].1 < w[1].1) && d.iter().all(|x| x.1 < width),
            Form::Packed => self.pair.is_some(),
        };
        exist && once && strided && form
    }

    fn value(&self, ad: &Address, at: &[u64; 8]) -> u128 {
        let mut x = ad.base as u128;
        for (c, l) in &ad.strided {
            x += *l as u128 * at[ci(*c)] as u128;
        }
        match &ad.form {
            Form::Digits(d) => {
                for (c, p) in d {
                    x += (at[ci(*c)] as u128) << p;
                }
            }
            Form::Packed => {
                let d = self.dense[(at[MAX_AXES] * self.pair.unwrap().c + at[MAX_AXES + 1]) as usize];
                assert!(d != u64::MAX, "δ outside the support");
                x += d as u128
            }
        }
        x
    }

    /// docs/PROTOCOL.md §3.12.3: every index over the coordinates of the two addresses together, with `j ≤ i + d`
    /// when both `i` and `j` occur.
    fn index_set(&self, row: &Address, col: Option<&Address>) -> Vec<[u64; 8]> {
        let mut cs: BTreeSet<Coord> = Self::coords(row).into_iter().collect();
        if let Some(c) = col {
            cs.extend(Self::coords(c));
        }
        let mut out = vec![[0u64; 8]];
        for c in &cs {
            let n = self.extent(*c);
            out = out
                .into_iter()
                .flat_map(|at| {
                    (0..n).map(move |v| {
                        let mut x = at;
                        x[ci(*c)] = v;
                        x
                    })
                })
                .collect();
        }
        if cs.contains(&Coord::I) && cs.contains(&Coord::J) {
            let d = self.pair.unwrap().d;
            out.retain(|at| (at[MAX_AXES + 1] as i64) <= at[MAX_AXES] as i64 + d);
        }
        out
    }
}

/// One expanded entry: the matrix (0..6), the row, the space (0 `w`, 1 `theta`, 2 `one`), the
/// address inside the oracle's block, the numerator.
struct Entry {
    mat: usize,
    row: u128,
    space: usize,
    addr: u128,
    g: i128,
}

/// The expansion of docs/PROTOCOL.md §3.12.3, or `None` if a template or an address has not docs/PROTOCOL.md §3.12's shape.
fn expansion(ts: &[Template], s: u32, kw: u32, kt: u32, strict: bool) -> Option<Vec<Entry>> {
    let mut out = Vec::new();
    for t in ts {
        let sem = Sem::new(t)?;
        // Every kind's shape (`strict`), or only that of the kinds a local entry names.
        let used_r: HashSet<usize> = t.entries.iter().map(|e| e.row).collect();
        let used_c: HashSet<usize> = t.entries.iter().map(|e| e.col).collect();
        for (k, r) in t.rows.iter().enumerate() {
            if (strict || used_r.contains(&k)) && !sem.shape_ok(&r.addr, s) {
                return None;
            }
        }
        for (k, c) in t.cols.iter().enumerate() {
            let ok = match c {
                ColKind::W(ad) => sem.shape_ok(ad, kw),
                ColKind::Theta(ad) => sem.shape_ok(ad, kt),
                ColKind::One => true,
            };
            if (strict || used_c.contains(&k)) && !ok {
                return None;
            }
        }
        for e in &t.entries {
            let row = t.rows.get(e.row)?;
            let (col, space) = match t.cols.get(e.col)? {
                ColKind::W(ad) => (Some(ad), 0),
                ColKind::Theta(ad) => (Some(ad), 1),
                ColKind::One => (None, 2),
            };
            let mat = e.mat as usize + if row.class == Class::Exact { 3 } else { 0 };
            for at in sem.index_set(&row.addr, col) {
                out.push(Entry { mat, row: sem.value(&row.addr, &at), space, addr: col.map_or(0, |ad| sem.value(ad, &at)), g: e.g });
            }
        }
    }
    Some(out)
}

/// `Σ g·eq(α, row)·eq(β, column)/D_c` per matrix; `None` if an entry is outside its width.
fn direct_sum(m: &FieldMont, l: &Layout, f_c: u32, es: &[Entry], alpha: &[Fe], beta: &[Fe]) -> Option<[Fe; 6]> {
    let mut acc = [m.zero(); 6];
    for e in es {
        let width = [l.w.k, l.theta.k, 0][e.space];
        if e.row >> alpha.len() != 0 || e.addr >> width != 0 {
            return None;
        }
        let col = match e.space {
            0 => (l.w.c_star << l.w.k) + e.addr as u64,
            1 => (l.theta.c_star << l.theta.k) + e.addr as u64,
            _ => l.c_one,
        };
        let x = m.mul(m.from_i128(e.g), m.mul(eq_at(m, alpha, e.row as u64), eq_at(m, beta, col)));
        acc[e.mat] = m.add(acc[e.mat], x);
    }
    let dc_inv = m.inv(pow2(m, f_c));
    Some(acc.map(|x| m.mul(x, dc_inv)))
}

// ------------------------------------------------------------------ random descriptions

/// An address of `t` whose values start at or after `*cursor`; the cursor moves past its span.
fn address(rng: &mut Rng, t: &Template, sem: &Sem, cursor: &mut u64) -> Address {
    let mut coords: Vec<Coord> = (0..t.axes.len()).map(Coord::Axis).collect();
    if t.pair.is_some() && rng.chance(1, 3) {
        let size = sem.delta.as_ref().unwrap().len() as u64;
        let al = 1u64 << sem.amax;
        let (mut span, mut st) = (size, Vec::new());
        rng.shuffle(&mut coords);
        for c in coords {
            if rng.chance(1, 2) {
                let stride = if rng.chance(3, 4) { span.div_ceil(al) * al + rng.below(2) * al } else { span + rng.below(3) };
                span += stride * (sem.extent(c) - 1);
                st.push((c, stride));
            }
        }
        st.sort();
        let base = cursor.div_ceil(al) * al;
        *cursor = base + span;
        return Address { base, strided: st, form: Form::Packed };
    }
    if t.pair.is_some() {
        coords.extend([Coord::I, Coord::J]);
    }
    rng.shuffle(&mut coords);
    let mut shift = rng.below(3) as u32;
    let low = rng.below(1 << shift);
    let (mut dg, mut stc, mut off) = (Vec::new(), Vec::new(), 0u64);
    for c in coords {
        let n = sem.extent(c);
        match rng.below(5) {
            0 => {}
            1 if matches!(c, Coord::Axis(_)) => stc.push(c),
            _ => {
                let w = (clog2(n) + rng.below(2) as u32).max(1);
                off += rng.below((1u64 << w) - n + 1) << shift;
                dg.push((c, shift));
                shift += w;
            }
        }
    }
    let block = 1u64 << shift;
    let (mut span, mut st) = (block, Vec::new());
    for c in stc {
        let stride = if rng.chance(3, 4) { span.div_ceil(block) * block * rng.within(1, 2) } else { span + rng.below(3) };
        span += stride * (sem.extent(c) - 1);
        st.push((c, stride));
    }
    st.sort();
    let base = cursor.div_ceil(block) * block;
    *cursor = base + span;
    Address { base: base + off + low, strided: st, form: Form::Digits(dg) }
}

struct World {
    l: Layout,
    s: usize,
    m: u64,
    m_ex: u64,
    rounding: Vec<(u64, u64)>,
    margin_rows: Vec<(u64, u64)>,
    margin_values: Vec<(u64, u64)>,
    rem: Option<[Csr; 6]>,
    ts: Vec<Template>,
    faults: Vec<&'static str>,
}

fn addresses(t: &mut Template) -> Vec<&mut Address> {
    let cols = t.cols.iter_mut().filter_map(|c| match c {
        ColKind::W(a) | ColKind::Theta(a) => Some(a),
        ColKind::One => None,
    });
    t.rows.iter_mut().map(|r| &mut r.addr).chain(cols).collect()
}

fn world(rng: &mut Rng) -> World {
    let (s, kw, kt) = (rng.within(8, 13) as usize, rng.within(9, 13) as usize, rng.within(6, 9) as usize);
    let (mut ra, mut re) = (0u64, 0u64);
    let (mut rounding, mut margin_rows) = (Vec::new(), Vec::new());
    let mut rem_rows: [Vec<u64>; 2] = Default::default();
    let (mut wmax, mut tmax) = (1u64, 1u64);
    let mut ts = Vec::new();
    for _ in 0..rng.within(1, 3) {
        let axes: Vec<u64> = (0..rng.below(4)).map(|_| rng.within(1, 3)).collect();
        let pair = rng.chance(2, 3).then(|| {
            let (r, c) = if rng.chance(1, 2) {
                let t = rng.within(2, 5);
                (t, t)
            } else {
                (rng.within(1, 5), rng.within(2, 5))
            };
            Pair { r, c, d: 0, inner: if rng.chance(1, 2) { Inner::Col } else { Inner::Row } }
        });
        let mut t = Template { axes, pair, rows: vec![], cols: vec![], entries: vec![] };
        let sem = Sem::new(&t).unwrap();
        for _ in 0..rng.within(1, 4) {
            let exact = rng.chance(1, 3);
            let cur = if exact { &mut re } else { &mut ra };
            if rng.chance(1, 4) {
                let len = rng.within(1, 5);
                (if exact { &mut margin_rows } else { &mut rounding }).push((*cur, len));
                *cur += len;
            }
            if rng.chance(1, 5) {
                rem_rows[exact as usize].push(*cur);
                *cur += 1;
            }
            if rng.chance(1, 4) {
                *cur += rng.below(4);
            }
            let addr = address(rng, &t, &sem, cur);
            t.rows.push(RowKind { class: if exact { Class::Exact } else { Class::Approx }, addr });
        }
        let (mut cw, mut ct) = (rng.below(8), rng.below(4));
        let mut one = false;
        for _ in 0..rng.within(1, 5) {
            let k = match rng.below(6) {
                0 if !one => {
                    one = true;
                    ColKind::One
                }
                1 | 2 => ColKind::Theta(address(rng, &t, &sem, &mut ct)),
                _ => ColKind::W(address(rng, &t, &sem, &mut cw)),
            };
            t.cols.push(k);
        }
        wmax = wmax.max(cw);
        tmax = tmax.max(ct);
        let mut es = BTreeSet::new();
        for _ in 0..rng.within(1, 8) {
            es.insert((rng.below(3) as usize, rng.below(t.rows.len() as u64) as usize, rng.below(t.cols.len() as u64) as usize));
        }
        t.entries = es
            .into_iter()
            .map(|(mat, row, col)| {
                let g = ((rng.next() as i128) << 32 | 1) >> rng.below(90);
                LocalEntry { mat: [Mat::A, Mat::B, Mat::C][mat], row, col, g: if rng.chance(1, 2) { -g } else { g } }
            })
            .collect();
        ts.push(t);
    }
    // The margin values after every template's positions, then the sizes.
    let mut margin_values = Vec::new();
    if rng.chance(1, 2) {
        let (gap, len) = (rng.below(3), rng.within(1, 6));
        margin_values.push((wmax + gap, len));
        wmax += gap + len;
    }
    let m = (ra + rng.below(3)).clamp(1, 1 << s);
    let m_ex = (re + rng.below(3)).clamp(1, 1 << s);
    let l = Layout {
        k: kw + 2,
        w: Block { c_star: 1, k: kw, n_used: (wmax + rng.below(3)).min(1 << kw) },
        theta: Block { c_star: 1 << (kw + 1 - kt), k: kt, n_used: (tmax + rng.below(3)).min(1 << kt) },
        c_one: 3,
    };
    let mut w = World { l, s, m, m_ex, rounding, margin_rows, margin_values, rem: None, ts, faults: vec![] };
    // The faults.
    let n_faults = if rng.chance(2, 5) { 0 } else { rng.within(1, 2) };
    for _ in 0..n_faults {
        let nu = rng.below(w.ts.len() as u64) as usize;
        let n_rows = w.ts[nu].rows.len();
        let what = [0, 1, 2, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 9, 10, 10, 11, 12, 13, 13][rng.below(20) as usize];
        let t = &mut w.ts[nu];
        let small = rng.within(1, 8);
        let pick = rng.next();
        let fault = match what {
            0 => {
                let mut ads = addresses(t);
                let k = pick as usize % ads.len();
                let a = &mut ads[k];
                a.base = a.base.wrapping_add(small);
                "base up"
            }
            1 => {
                let mut ads = addresses(t);
                let k = pick as usize % ads.len();
                let a = &mut ads[k];
                a.base = a.base.saturating_sub(small);
                "base down"
            }
            2 => {
                let mut ads = addresses(t);
                let k = pick as usize % ads.len();
                let a = &mut ads[k];
                match a.strided.len() {
                    0 => "nothing",
                    n => {
                        let x = &mut a.strided[small as usize % n].1;
                        *x = if pick >> 40 & 1 == 0 { x.saturating_sub(small) } else { small };
                        "stride"
                    }
                }
            }
            3 => {
                let mut ads = addresses(t);
                let k = pick as usize % ads.len();
                let a = &mut ads[k];
                match &mut a.form {
                    Form::Digits(d) if !d.is_empty() => {
                        let k = small as usize % d.len();
                        let x = &mut d[k].1;
                        *x = if pick >> 40 & 1 == 0 { x.saturating_sub(1) } else { *x + 1 };
                        "shift"
                    }
                    _ => "nothing",
                }
            }
            4 if !t.axes.is_empty() => {
                let a = pick as usize % t.axes.len();
                t.axes[a] += 1 + small % 3;
                "extent"
            }
            5 if t.pair.is_some() => {
                let p = t.pair.as_mut().unwrap();
                if pick & 1 == 0 { p.r += 1 } else { p.c += 1 }
                "pair size"
            }
            6 => {
                // Another kind's address.
                let copy = {
                    let ads = addresses(t);
                    ads[(pick >> 20) as usize % ads.len()].clone()
                };
                let mut ads = addresses(t);
                let k = pick as usize % ads.len();
                *ads[k] = copy;
                "copied address"
            }
            7 => {
                // A row kind onto a reserved row.
                let r = pick as usize % n_rows;
                let exact = t.rows[r].class == Class::Exact;
                let runs: Vec<u64> = if pick >> 30 & 1 == 0 {
                    (if exact { &w.margin_rows } else { &w.rounding }).iter().map(|x| x.0 + (pick >> 40) % x.1).collect()
                } else {
                    rem_rows[exact as usize].clone()
                };
                match runs.len() {
                    0 => "nothing",
                    n => {
                        t.rows[r].addr.base = runs[small as usize % n];
                        "row on a reserved row"
                    }
                }
            }
            8 => {
                let n = t.cols.len();
                match (&mut t.cols[pick as usize % n], w.margin_values.first()) {
                    (ColKind::W(a), Some((v0, len))) => {
                        a.base = v0 + (pick >> 40) % len;
                        "column on a margin value"
                    }
                    _ => "nothing",
                }
            }
            9 => {
                let mut ads = addresses(t);
                let k = pick as usize % ads.len();
                let a = &mut ads[k];
                let huge = [u64::MAX - small, 1 << 63, (1 << 63) + small, 1 << 32, u64::MAX / 3][(pick >> 40) as usize % 5];
                if a.strided.is_empty() || pick >> 50 & 1 == 0 {
                    a.base = huge;
                } else {
                    let n = a.strided.len();
                    a.strided[small as usize % n].1 = huge;
                }
                "a number near 2^64"
            }
            10 => {
                let n = t.entries.len();
                let e = pick as usize % n;
                match (pick >> 40) % 5 {
                    0 => t.entries[e].g = 0,
                    1 => t.entries[e].g = (1i128 << 96) + small as i128,
                    2 => t.entries[e].g = -(1i128 << 96) - small as i128,
                    3 => {
                        let x = t.entries[e];
                        t.entries.insert(e, x);
                    }
                    _ => t.entries.reverse(),
                }
                "local entries"
            }
            11 if t.pair.is_some() => {
                t.pair.as_mut().unwrap().d = if pick & 1 == 0 { 1 } else { -1 };
                "d"
            }
            12 => {
                // A coordinate that does not exist, or one twice.
                let n_axes = t.axes.len();
                let has_pair = t.pair.is_some();
                let mut ads = addresses(t);
                let k = pick as usize % ads.len();
                let a = &mut ads[k];
                let c = [Coord::Axis(n_axes), Coord::I, Coord::J, Coord::Axis(0)][(pick >> 40) as usize % 4];
                let _ = has_pair;
                match (&mut a.form, pick >> 50 & 1) {
                    (Form::Digits(d), 0) => {
                        let p = d.last().map_or(0, |x| x.1 + 1);
                        d.push((c, p));
                    }
                    _ => {
                        a.strided.push((c, 1 << 20));
                        a.strided.sort();
                    }
                }
                "coordinate"
            }
            13 => {
                let mut ads = addresses(t);
                let k = pick as usize % ads.len();
                let a = &mut ads[k];
                match a.strided.len() {
                    0 => "nothing",
                    n => {
                        a.strided[small as usize % n].1 -= 1;
                        "stride one down"
                    }
                }
            }
            _ => "nothing",
        };
        if fault != "nothing" {
            w.faults.push(fault);
        }
    }
    // The remainder: entries in its own rows; sometimes one more anywhere.
    if rng.chance(1, 2) {
        let mut any = |rows: &[u64], n: u64| -> Vec<(u32, u32, i128)> {
            let mut e: Vec<(u32, u32, i128)> = rows.iter().filter(|r| **r < n && rng.chance(2, 3)).map(|r| (*r as u32, 3, 5)).collect();
            if rng.chance(1, 8) {
                e.push((rng.below(n) as u32, 3, 7));
            }
            e
        };
        let mats: Vec<Csr> = (0..6).map(|i| if i < 3 { Csr::from_entries(m as usize, any(&rem_rows[0], m)).unwrap() } else { Csr::from_entries(m_ex as usize, any(&rem_rows[1], m_ex)).unwrap() }).collect();
        w.rem = Some(mats.try_into().unwrap());
        if w.faults.is_empty() {
            w.faults.push("maybe a remainder entry");
        }
    }
    w.rounding.sort_unstable();
    w.margin_rows.sort_unstable();
    w
}

fn in_runs(runs: &[(u64, u64)], x: u128) -> bool {
    runs.iter().any(|(a, n)| x >= *a as u128 && x < (*a + *n) as u128)
}

fn check_world(w: &World) -> Result<(), String> {
    let b = Bounds {
        layout: &w.l,
        s: w.s,
        m: w.m,
        m_ex: w.m_ex,
        rounding: &w.rounding,
        margin_rows: &w.margin_rows,
        margin_values: &w.margin_values,
        remainder: w.rem.as_ref().map(|r| r.each_ref()),
    };
    tmpl::check(&w.ts, &[], &b)
}

/// What docs/PROTOCOL.md §3.11 promises of an accepted description, by brute force. `Err` is a finding.
fn promises(w: &World, es: &[Entry]) -> Result<(), String> {
    for t in &w.ts {
        if t.entries.is_empty() {
            return Err("a template without a local entry".into());
        }
        for (i, e) in t.entries.iter().enumerate() {
            if e.g == 0 || e.g.unsigned_abs() > 1u128 << 96 {
                return Err(format!("the numerator {}", e.g));
            }
            if i > 0 && (t.entries[i - 1].mat, t.entries[i - 1].row, t.entries[i - 1].col) >= (e.mat, e.row, e.col) {
                return Err("local entries not strictly sorted".into());
            }
        }
        if t.cols.iter().filter(|c| **c == ColKind::One).count() > 1 {
            return Err("two kinds of space one".into());
        }
    }
    // docs/PROTOCOL.md §3.11 "Injective": an address takes no value twice on its own index set.
    for (nu, t) in w.ts.iter().enumerate() {
        let sem = Sem::new(t).ok_or("not docs/PROTOCOL.md §3.12's shape")?;
        let cols = t.cols.iter().filter_map(|c| match c {
            ColKind::W(a) | ColKind::Theta(a) => Some(a),
            ColKind::One => None,
        });
        for (k, ad) in t.rows.iter().map(|r| &r.addr).chain(cols).enumerate() {
            let mut values = HashSet::new();
            if !sem.index_set(ad, None).iter().all(|at| values.insert(sem.value(ad, at))) {
                return Err(format!("template {nu}, address {k} (rows, then columns) takes a value twice"));
            }
        }
    }
    let mut seen = HashSet::new();
    for e in es {
        let exact = e.mat >= 3;
        if e.row >= (if exact { w.m_ex } else { w.m }) as u128 {
            return Err(format!("row {} past the structure", e.row));
        }
        let used = [w.l.w.n_used, w.l.theta.n_used, 1][e.space] as u128;
        if e.addr >= used {
            return Err(format!("position {} past n_used = {used} (space {})", e.addr, e.space));
        }
        if in_runs(if exact { &w.margin_rows } else { &w.rounding }, e.row) {
            return Err(format!("row {} is a rounding or margin row", e.row));
        }
        if e.space == 0 && in_runs(&w.margin_values, e.addr) {
            return Err(format!("position {} is a margin value", e.addr));
        }
        if let Some(rem) = &w.rem {
            let mats = if exact { &rem[3..] } else { &rem[..3] };
            if mats.iter().any(|x| !x.row(e.row as usize).0.is_empty()) {
                return Err(format!("row {} has an entry of the remainder", e.row));
            }
        }
        if !seen.insert((e.mat, e.row, e.space, e.addr)) {
            return Err(format!("two entries on the position ({}, {}, {}) of matrix {}", e.row, e.space, e.addr, e.mat));
        }
    }
    Ok(())
}

#[test]
fn accepted_descriptions_are_what_tm_says() {
    let m = mont();
    let mut rng = Rng(0x243f6a8885a308d3);
    let rounds: usize = std::env::var("TMPL_FUZZ_ROUNDS").ok().and_then(|x| x.parse().ok()).unwrap_or(20_000);
    let (mut accepted, mut clean_accepted, mut clean_refused, mut faulty_accepted) = (0usize, 0usize, 0usize, 0usize);
    let mut refusals: HashMap<String, usize> = HashMap::new();
    let mut accepted_with: HashMap<&'static str, usize> = HashMap::new();
    let mut findings: Vec<String> = Vec::new();
    let mut total_entries = 0usize;
    for round in 0..rounds {
        let w = world(&mut rng);
        let clean = w.faults.is_empty();
        match check_world(&w) {
            Err(e) => {
                clean_refused += clean as usize;
                // The refusal's kind: its text after the kind's name, without the numbers.
                let tail = e.rsplit(": ").next().unwrap_or(&e);
                let key: String = tail.chars().filter(|c| !c.is_ascii_digit()).take(60).collect();
                *refusals.entry(key).or_default() += 1;
            }
            Ok(()) => {
                accepted += 1;
                clean_accepted += clean as usize;
                faulty_accepted += !clean as usize;
                for f in &w.faults {
                    *accepted_with.entry(f).or_default() += 1;
                }
                let verdict = (|| -> Result<(), String> {
                    let es = expansion(&w.ts, w.s as u32, w.l.w.k as u32, w.l.theta.k as u32, true).ok_or("not docs/PROTOCOL.md §3.12's shape")?;
                    total_entries += es.len();
                    promises(&w, &es)?;
                    let (alpha, beta) = (rng.fes(&m, w.s), rng.fes(&m, w.l.k));
                    let f_c = [0, 10, 97][round % 3];
                    let want = direct_sum(&m, &w.l, f_c, &es, &alpha, &beta).ok_or("an entry outside its width")?;
                    for heads in [true, false] {
                        let got = eval_counted(&m, &w.l, f_c, &w.ts, &alpha, &beta, heads).map_err(|e| format!("the evaluation fails (heads {heads}): {e}"))?.0;
                        if got != want {
                            return Err(format!("the evaluation (heads {heads}) is not the sum over the expansion"));
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = verdict {
                    findings.push(format!("round {round}, faults {:?}: {e}\n  s = {}, m = {}, m_ex = {}, layout {:?}\n  rounding {:?}, margin rows {:?}, margin values {:?}, remainder {}\n  {:?}", w.faults, w.s, w.m, w.m_ex, w.l, w.rounding, w.margin_rows, w.margin_values, w.rem.is_some(), w.ts));
                }
            }
        }
    }
    let mut r: Vec<(usize, String)> = refusals.into_iter().map(|(k, v)| (v, k)).collect();
    r.sort_unstable_by(|a, b| b.cmp(a));
    eprintln!("fuzz: {rounds} descriptions; accepted {accepted} ({clean_accepted} without a fault, {faulty_accepted} with one that left them well-formed), {total_entries} expanded entries checked; {clean_refused} without a fault refused (too large for the cubes, or a tight stride that carries)");
    eprintln!("fuzz: accepted with fault: {accepted_with:?}");
    for (n, k) in r.iter().take(40) {
        eprintln!("fuzz: refused {n:6}  {k}");
    }
    for f in findings.iter().take(10) {
        eprintln!("FINDING: {f}");
    }
    assert!(findings.is_empty(), "{} accepted descriptions break a promise of docs/PROTOCOL.md §3.11 or docs/PROTOCOL.md §4.7.5", findings.len());
    assert!(accepted > rounds / 10 && faulty_accepted > rounds / 100, "too few accepted descriptions to mean anything");
}

#[test]
fn the_evaluation_is_the_expansion_or_an_error() {
    let m = mont();
    let mut rng = Rng(0x13198a2e03707344);
    let rounds: usize = std::env::var("TMPL_FUZZ_ROUNDS").ok().and_then(|x| x.parse().ok()).unwrap_or(20_000);
    let (mut ok, mut err, mut skipped) = (0usize, 0usize, 0usize);
    let mut findings: Vec<String> = Vec::new();
    for round in 0..rounds {
        let w = world(&mut rng);
        let (alpha, beta) = (rng.fes(&m, w.s), rng.fes(&m, w.l.k));
        let got = eval_templates(&m, &w.l, 10, &w.ts, &alpha, &beta);
        let es = expansion(&w.ts, w.s as u32, w.l.w.k as u32, w.l.theta.k as u32, false);
        match (got, es) {
            (Err(_), _) => err += 1,
            // A value for a description whose used kinds are not of docs/PROTOCOL.md §3.12's shape.
            (Ok(_), None) => {
                skipped += 1;
                findings.push(format!("round {round}, faults {:?}: a value for a description without docs/PROTOCOL.md §3.12's shape: {:?}", w.faults, w.ts));
            }
            (Ok(v), Some(es)) => match direct_sum(&m, &w.l, 10, &es, &alpha, &beta) {
                Some(want) if want == v => ok += 1,
                Some(_) => findings.push(format!("round {round}, faults {:?}: Ok, and not the sum over the expansion: {:?}", w.faults, w.ts)),
                None => findings.push(format!("round {round}, faults {:?}: Ok with an entry outside its width: {:?}", w.faults, w.ts)),
            },
        }
    }
    eprintln!("fuzz 2: {rounds} descriptions unchecked: {ok} values equal to the expansion's, {err} errors, {skipped} skipped");
    for f in findings.iter().take(10) {
        eprintln!("FINDING: {f}");
    }
    assert!(findings.is_empty(), "{} values that are not the expansion's", findings.len());
    assert!(ok > rounds / 10 && err > rounds / 100);
}

// ------------------------------------------------------------------ forgeries through the prover

use super::lean::{self, FIn, InstIn};
use super::prover::Knobs;
use super::tests_tmpl::{theta, toy};
use super::verifier::verify;
use crate::Timings;

/// The six matrices as entry lists.
fn lists(mats: &[Csr; 6]) -> [Vec<(u32, u32, i128)>; 6] {
    mats.each_ref().map(|mat| {
        let mut e = Vec::new();
        for r in 0..mat.rows {
            let (c, v) = mat.row(r);
            e.extend(c.iter().zip(v).map(|(c, v)| (r as u32, *c, *v)));
        }
        e
    })
}

#[test]
fn forgeries_through_the_prover() {
    for files in [false, true] {
        let t = toy(files);
        let honest = tmpl::expand(&t.inst).unwrap();
        let prove = |mats: &[Csr; 6], f: &[i128]| {
            let knobs = Knobs { no_exact_abort: true, ..Knobs::default() };
            lean::prove_expanded(InstIn::Shared(&t.inst), mats, &t.st, FIn::Shared(f), &theta(&t), &knobs, &mut Timings::default(), 1)
        };
        verify(&t.inst, &t.st, &prove(&honest, &t.f).unwrap().proof).unwrap();
        let rows = [t.inst.m(), t.inst.m(), t.inst.m(), t.inst.m_ex(), t.inst.m_ex(), t.inst.m_ex()];
        let rebuild = |e: [Vec<(u32, u32, i128)>; 6]| -> [Csr; 6] {
            let mut k = 0;
            e.map(|x| {
                k += 1;
                Csr::from_entries(rows[k - 1], x).unwrap()
            })
        };
        let w0 = t.inst.layout.w.col(0) as u32;
        let th0 = t.inst.layout.theta.col(0) as u32;
        let one = t.inst.layout.c_one as u32;
        let d_c: i128 = 1 << t.inst.par.grids.f_c;
        let mut n = 0;
        // Every attempt keeps the witness a solution of the prover's matrices, so that the only thing
        // wrong is that they are not the description's.
        let mut attempt = |what: &str, change: &dyn Fn(&mut [Vec<(u32, u32, i128)>; 6], &mut Vec<i128>)| {
            let (mut e, mut f) = (lists(&honest), t.f.clone());
            change(&mut e, &mut f);
            let mats = rebuild(e);
            assert!(mats != honest, "{what}: nothing changed");
            let o = prove(&mats, &f).unwrap_or_else(|e| panic!("{what}: the prover stops: {e}"));
            assert_eq!(o.exact_nonzero.0, 0, "{what}: the witness breaks an exact row of the prover's matrices");
            let r = verify(&t.inst, &t.st, &o.proof);
            assert!(r.is_err(), "ACCEPTED (files = {files}): {what}");
            let r = r.unwrap_err();
            eprintln!("forgery (files = {files}) `{what}`: rejected: {r}");
            assert!(r.starts_with("final claims"), "{what}: rejected elsewhere than at the matrices' values: {r}");
            n += 1;
        };
        // Template 0, row kind 0 (approximate, packed, two heads at stride 10 from row 100).
        attempt("the last packed row of the last head is a zero row", &|e, _| e[..3].iter_mut().for_each(|x| x.retain(|y| y.0 != 119)));
        attempt("the first packed row of the first head is a zero row", &|e, _| e[..3].iter_mut().for_each(|x| x.retain(|y| y.0 != 100)));
        // Template 0, row kind 1 (the row sums, rows 140 + 4h + i).
        attempt("the last query's row sum is a zero row", &|e, _| e[..3].iter_mut().for_each(|x| x.retain(|y| y.0 != 147)));
        // Template 2 (exact, digits i and j over tril(0) of 3 × 3, rows 48 + i + 4j): a row that the
        // box reserves off the support, (i, j) = (0, 1), row 52, with a row that holds: x·1 = x.
        attempt("an exact row in a gap that the box reserves", &|e, _| {
            e[3].push((52, w0 + 520, d_c));
            e[4].push((52, one, d_c));
            e[5].push((52, w0 + 520, d_c));
        });
        // Template 3, row 280: v·(γ_2 + 2·γ_0) ≈ v′ with γ in Θ at 26 and 24. Read them in W instead, at
        // two unused positions that hold the same numbers (W has 4 more fractional bits).
        attempt("Θ columns read in W", &|e, f| {
            for x in e[1].iter_mut().filter(|x| x.0 == 280) {
                assert!(x.1 == th0 + 26 || x.1 == th0 + 24);
                x.1 = if x.1 == th0 + 26 { w0 + 190 } else { w0 + 191 };
            }
            (f[190], f[191]) = (t.t[26] << 4, t.t[24] << 4);
        });
        // Template 0, row kind 2 (exact, rows 16 + i + 4h): proved as approximate rows 90.. instead.
        attempt("exact rows proved in the approximate structure", &|e, _| {
            for k in 0..3 {
                let (moved, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut e[3 + k]).into_iter().partition(|x| (16..24).contains(&x.0));
                e[3 + k] = kept;
                e[k].extend(moved.into_iter().map(|x| (x.0 - 16 + 90, x.1, x.2)));
            }
        });
        // The same exact row with A and C doubled.
        attempt("an exact row scaled by 2", &|e, _| {
            for k in [3, 5] {
                e[k].iter_mut().filter(|x| x.0 == 17).for_each(|x| x.2 *= 2);
            }
        });
        // An explicit entry that the description does not have, on a zero row (0·0 = 0 holds).
        attempt("one more explicit entry on a zero row", &|e, _| e[0].push((90, w0 + 3, 1)));
        eprintln!("forgeries (files = {files}): {n} attempts, none accepted");
    }
}

// ------------------------------------------------------------------ GPT-2's description, row by row

/// The addresses that a local entry writes in the row `at` (the row kind's coordinates are set in
/// `at`): one per value of the coordinates that only the column reads, with `j ≤ i + d` when both `i`
/// and `j` occur.
fn row_columns(sem: &Sem, row: &Address, col: &Address, at: &[u64; 8]) -> Vec<u128> {
    let rc: BTreeSet<Coord> = Sem::coords(row).into_iter().collect();
    let cc: BTreeSet<Coord> = Sem::coords(col).into_iter().collect();
    let only: Vec<Coord> = cc.difference(&rc).copied().collect();
    let both = (rc.contains(&Coord::I) || cc.contains(&Coord::I)) && (rc.contains(&Coord::J) || cc.contains(&Coord::J));
    let d = sem.pair.map_or(0, |p| p.d);
    let mut all = vec![*at];
    for c in &only {
        let n = sem.extent(*c);
        all = all
            .into_iter()
            .flat_map(|x| {
                (0..n).map(move |v| {
                    let mut y = x;
                    y[ci(*c)] = v;
                    y
                })
            })
            .collect();
    }
    all.iter().filter(|x| !both || (x[MAX_AXES + 1] as i64) <= x[MAX_AXES] as i64 + d).map(|x| sem.value(col, x)).collect()
}

/// On a generated GPT-2 instance (`TMPL_INSTANCE`, a directory with `instance.json`; 512 + 512 is
/// meant): the verifier's closed form at `α` = one row and a random `β` against that row's entries,
/// written out from docs/PROTOCOL.md §3.12.2 and §3.12.3 here, for `TMPL_SAMPLES` random rows of every row kind and its
/// first and last row; the whole description gives the same on a few of them; and at the point
/// `(1/2, …, 1/2)` the six values are `Σ g·|I_rc|` over the local entries.
#[test]
#[ignore]
fn gpt2_sampled_rows_of_the_description() {
    let dir = std::env::var("TMPL_INSTANCE").expect("TMPL_INSTANCE");
    let samples: usize = std::env::var("TMPL_SAMPLES").ok().and_then(|x| x.parse().ok()).unwrap_or(20);
    let loaded = super::format::load(std::path::Path::new(&dir)).unwrap();
    let inst = &loaded.instance;
    let (m, l, f_c, s) = (mont(), inst.layout, inst.par.grids.f_c, inst.s);
    let mut rng = Rng(0xa4093822299f31d0);
    let beta = rng.fes(&m, l.k);
    let dc_inv = m.inv(pow2(&m, f_c));
    let (mut rows, mut terms, mut whole) = (0usize, 0usize, 0usize);
    let mut mass = [m.zero(); 6];
    for (nu, t) in inst.templates.iter().enumerate() {
        let sem = Sem::new(t).expect("the shape of a loaded template");
        // |I_rc| per local entry, for the point (1/2, …, 1/2).
        for e in &t.entries {
            let mut cs: BTreeSet<Coord> = Sem::coords(&t.rows[e.row].addr).into_iter().collect();
            if let ColKind::W(ad) | ColKind::Theta(ad) = &t.cols[e.col] {
                cs.extend(Sem::coords(ad));
            }
            let both = cs.contains(&Coord::I) && cs.contains(&Coord::J);
            let mut n: u128 = if both { sem.delta.as_ref().unwrap().len() as u128 } else { 1 };
            for c in &cs {
                if !(both && matches!(c, Coord::I | Coord::J)) {
                    n *= sem.extent(*c) as u128;
                }
            }
            let k = e.mat as usize + if t.rows[e.row].class == Class::Exact { 3 } else { 0 };
            mass[k] = m.add(mass[k], m.mul(m.from_i128(e.g), m.from_i128(n as i128)));
        }
        for (ri, rk) in t.rows.iter().enumerate() {
            let rc: Vec<Coord> = Sem::coords(&rk.addr);
            for sample in 0..samples + 2 {
                let mut at = [0u64; 8];
                for c in &rc {
                    let n = sem.extent(*c);
                    at[ci(*c)] = match sample {
                        0 => 0,
                        1 => n - 1,
                        _ => rng.below(n),
                    };
                }
                if rc.contains(&Coord::I) && rc.contains(&Coord::J) && at[MAX_AXES + 1] > at[MAX_AXES] {
                    at[MAX_AXES + 1] = rng.below(at[MAX_AXES] + 1);
                }
                let r = sem.value(&rk.addr, &at) as u64;
                let alpha: Vec<Fe> = (0..s).map(|b| if (r >> b) & 1 == 1 { m.one() } else { m.zero() }).collect();
                let mut want = [m.zero(); 3];
                for e in t.entries.iter().filter(|e| e.row == ri) {
                    let sum = match &t.cols[e.col] {
                        ColKind::One => eq_at(&m, &beta, l.c_one),
                        ColKind::W(ad) | ColKind::Theta(ad) => {
                            let blk = if matches!(t.cols[e.col], ColKind::W(_)) { &l.w } else { &l.theta };
                            let cols = row_columns(&sem, &rk.addr, ad, &at);
                            terms += cols.len();
                            cols.iter().fold(m.zero(), |acc, a| {
                                assert!(*a < blk.n_used as u128);
                                m.add(acc, eq_at(&m, &beta, (blk.c_star << blk.k) + *a as u64))
                            })
                        }
                    };
                    let k = e.mat as usize;
                    want[k] = m.add(want[k], m.mul(m.mul(m.from_i128(e.g), sum), dc_inv));
                }
                let off = if rk.class == Class::Exact { 3 } else { 0 };
                let got = eval_templates(&m, &l, f_c, std::slice::from_ref(t), &alpha, &beta).unwrap();
                assert!(got[off..off + 3] == want, "template {nu}, row kind {ri}, row {r} (index {at:?}): the closed form is not the row's entries");
                rows += 1;
                // The whole description on this row: no other template writes into it.
                if (nu * 31 + ri * 7 + sample) % 97 == 0 {
                    let all = eval_templates(&m, &l, f_c, &inst.templates, &alpha, &beta).unwrap();
                    assert!(all[off..off + 3] == want, "template {nu}, row kind {ri}, row {r}: another template writes into this row");
                    whole += 1;
                }
            }
        }
    }
    // Rows that no template has: the last row of each structure's cube, and the margin rows' first.
    for r in [(1u64 << s) - 1, inst.m() as u64 - 1] {
        let alpha: Vec<Fe> = (0..s).map(|b| if (r >> b) & 1 == 1 { m.one() } else { m.zero() }).collect();
        let all = eval_templates(&m, &l, f_c, &inst.templates, &alpha, &beta).unwrap();
        eprintln!("rows: row {r}: the templates' part is zero in the approximate structure: {}, in the exact one: {}", all[..3] == [m.zero(); 3], all[3..] == [m.zero(); 3]);
    }
    let half = m.inv(pow2(&m, 1));
    let point = |n: usize| vec![half; n];
    let got = eval_templates(&m, &l, f_c, &inst.templates, &point(s), &point(l.k)).unwrap();
    let scale = (0..s + l.k).fold(dc_inv, |x, _| m.mul(x, half));
    assert!(got == mass.map(|x| m.mul(x, scale)), "at (1/2, …, 1/2) the six values are not Σ g·|I_rc|/2^(s+k)");
    eprintln!("rows: {dir}: s = {s}, k = {}, {} templates; {rows} rows of {} row kinds equal to their entries ({terms} terms), {whole} of them with the whole description; the point (1/2, …) gives Σ g·|I_rc|", l.k, inst.templates.len(), inst.templates.iter().map(|t| t.rows.len()).sum::<usize>());
}

// ------------------------------------------------------------------ GPT-2's description, all of it

/// `eq(p, x)` for every `x` below `2^|p|`, by doubling (a table of its own).
fn eq_table(m: &FieldMont, p: &[Fe]) -> Vec<Fe> {
    let mut t = vec![m.one()];
    for (b, pb) in p.iter().enumerate() {
        let not = m.sub(m.one(), *pb);
        let mut next = vec![m.zero(); 2 << b];
        for (x, v) in t.iter().enumerate() {
            next[x] = m.mul(*v, not);
            next[x | 1 << b] = m.mul(*v, *pb);
        }
        t = next;
    }
    t
}

/// `eq(p, ·)` as two tables, on the low and on the high half of the bits.
struct Eq2 {
    lo: Vec<Fe>,
    hi: Vec<Fe>,
    h: usize,
    bits: usize,
}

impl Eq2 {
    fn new(m: &FieldMont, p: &[Fe]) -> Eq2 {
        let h = p.len() / 2;
        Eq2 { lo: eq_table(m, &p[..h]), hi: eq_table(m, &p[h..]), h, bits: p.len() }
    }
    fn at(&self, m: &FieldMont, x: u128) -> Fe {
        assert!(x >> self.bits == 0, "an index outside the cube");
        m.mul(self.lo[(x & ((1 << self.h) - 1)) as usize], self.hi[(x >> self.h) as usize])
    }
}

/// On a generated GPT-2 instance (`TMPL_INSTANCE`; 512 + 512 is meant): the six values of the verifier's
/// closed form at a random `(α, β)` against the sum over **every** entry of the expansion, written out
/// from docs/PROTOCOL.md §3.12.2 and §3.12.3 here (8.0·10⁹ entries at 512 + 512, none stored).
#[test]
#[ignore]
fn gpt2_the_whole_description_by_direct_sum() {
    use rayon::prelude::*;
    let dir = std::env::var("TMPL_INSTANCE").expect("TMPL_INSTANCE");
    let loaded = super::format::load(std::path::Path::new(&dir)).unwrap();
    let inst = &loaded.instance;
    let (m, l, f_c, s) = (mont(), inst.layout, inst.par.grids.f_c, inst.s);
    let mut rng = Rng(0x082efa98ec4e6c89);
    let (alpha, beta) = (rng.fes(&m, s), rng.fes(&m, l.k));
    let (ea, eb) = (Eq2::new(&m, &alpha), Eq2::new(&m, &beta));
    let sems: Vec<Sem> = inst.templates.iter().map(|t| Sem::new(t).expect("the shape of a loaded template")).collect();
    let jobs: Vec<(usize, usize)> = inst.templates.iter().enumerate().flat_map(|(nu, t)| (0..t.entries.len()).map(move |e| (nu, e))).collect();
    let t0 = std::time::Instant::now();
    let parts: Vec<(usize, Fe, u64)> = jobs
        .par_iter()
        .map(|&(nu, ei)| {
            let (t, sem, e) = (&inst.templates[nu], &sems[nu], &inst.templates[nu].entries[ei]);
            let row = &t.rows[e.row];
            let (col, first, used) = match &t.cols[e.col] {
                ColKind::W(ad) => (Some(ad), (l.w.c_star as u128) << l.w.k, l.w.n_used),
                ColKind::Theta(ad) => (Some(ad), (l.theta.c_star as u128) << l.theta.k, l.theta.n_used),
                ColKind::One => (None, l.c_one as u128, 1),
            };
            let rows = if row.class == Class::Exact { inst.m_ex() } else { inst.m() } as u128;
            let mut cs: BTreeSet<Coord> = Sem::coords(&row.addr).into_iter().collect();
            if let Some(c) = col {
                cs.extend(Sem::coords(c));
            }
            let cs: Vec<Coord> = cs.into_iter().collect();
            let both = cs.contains(&Coord::I) && cs.contains(&Coord::J);
            let d = sem.pair.map_or(0, |p| p.d);
            let (mut at, mut acc, mut n) = ([0u64; 8], m.zero(), 0u64);
            loop {
                if !both || (at[MAX_AXES + 1] as i64) <= at[MAX_AXES] as i64 + d {
                    let (r, a) = (sem.value(&row.addr, &at), col.map_or(0, |c| sem.value(c, &at)));
                    assert!(r < rows && a < used as u128, "template {nu}, entry {ei}: outside the structure or the oracle");
                    acc = m.add(acc, m.mul(ea.at(&m, r), eb.at(&m, first + a)));
                    n += 1;
                }
                let Some(k) = cs.iter().position(|c| at[ci(*c)] + 1 < sem.extent(*c)) else { break };
                for c in &cs[..k] {
                    at[ci(*c)] = 0;
                }
                at[ci(cs[k])] += 1;
            }
            let mat = e.mat as usize + if row.class == Class::Exact { 3 } else { 0 };
            (mat, m.mul(m.from_i128(e.g), acc), n)
        })
        .collect();
    let dc_inv = m.inv(pow2(&m, f_c));
    let (mut want, mut entries) = ([m.zero(); 6], [0u64; 6]);
    for (mat, x, n) in parts {
        want[mat] = m.add(want[mat], m.mul(x, dc_inv));
        entries[mat] += n;
    }
    let direct_s = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let got = eval_templates(&m, &l, f_c, &inst.templates, &alpha, &beta).unwrap();
    let closed_s = t1.elapsed().as_secs_f64();
    let general = eval_counted(&m, &l, f_c, &inst.templates, &alpha, &beta, false).unwrap().0;
    eprintln!("whole: {dir}: s = {s}, k = {}; entries per matrix {entries:?}, {} in all, summed directly in {direct_s:.1} s; the closed form in {closed_s:.3} s", l.k, entries.iter().sum::<u64>());
    assert!(want.iter().all(|x| *x != m.zero()), "a matrix without a value");
    assert!(got == want, "the closed form is not the sum over the expansion");
    assert!(general == want, "the closed form without the shortcut for heads is not the sum over the expansion");
    eprintln!("whole: the six values of the closed form (with and without the shortcut for heads) equal the direct sums");
}
