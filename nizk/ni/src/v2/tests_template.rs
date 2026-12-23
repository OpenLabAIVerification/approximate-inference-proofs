//! Tests of the templates' closed forms (`super::template`), against direct sums over
//! the index set.
//!
//! 1. The bit order is the rest of the verifier's: `eq_int` and `prefix` against `blocks::eq_at`,
//!    `sumcheck::eq_prefix` and `claims::prefix_eq_sum`.
//! 2. `prefix`, `interval`, `shift_diag` and `diag` against brute force: every width up to 8 and
//!    every argument in range (`0`, `1`, `2^w`, `R + N = 2^w` and unequal widths included), then
//!    random ones at widths up to 62.
//! 3. Every kind of pair of docs/PROTOCOL.md §4.7.5, for both `inner`, `T` a power of two and not, `n_dec` 1, 3 and
//!    a power of two, heads at stride `|S|` and above, with and without the shortcut for heads.
//!    The shortcut also refuses exactly what the general path refuses.
//! 4. Random addresses, valid and not: the evaluator accepts exactly those without a carry
//!    (docs/PROTOCOL.md §3.11's rule, written out here from its text), and its value is then the direct sum.
//! 5. Whole random templates: the six values against the verifier's own evaluation of the matrices
//!    that docs/PROTOCOL.md §3.12.3's expansion gives.
//! 6. GPT-2's 98 templates (docs/PROTOCOL.md §3.10): the six values against the expansion at small sizes;
//!    at the real sizes the counts of docs/PROTOCOL.md §3.10, and the multiplications against its count for §4.7.5.
//! 7. A violated precondition panics or is an error.
//!
//! The direct side computes positions from docs/PROTOCOL.md §3.12.2's formulas. Only `δ(i, j)` comes from the
//! shared rule (`place::DyadicTril`, which `tests_b1` tests against brute force).

use std::collections::{BTreeMap, HashMap};
use std::panic::{AssertUnwindSafe, catch_unwind};

use bitz::typed::{self, SPLIT_06};
use ff::{FieldElem as Fe, FieldMont};
use rayon::prelude::*;
use rug::{Integer, Rational};
use transcript::Transcript;

use super::claims::prefix_eq_sum;
use super::instance::*;
use super::oracle::ThetaPin;
use super::place::{DyadicTril, Inner};
use super::sumcheck::eq_prefix;
use super::template::*;
use super::verifier::eval_matrices;
use crate::blocks::eq_at;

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
    /// A number in `lo..=hi`.
    fn within(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }
    fn coin(&mut self) -> bool {
        self.next() >> 17 & 1 == 1
    }
    fn fe(&mut self, m: &FieldMont) -> Fe {
        m.to_mont(((self.next() as u128) << 64 | self.next() as u128) % m.modulus())
    }
    fn fes(&mut self, m: &FieldMont, n: usize) -> Vec<Fe> {
        (0..n).map(|_| self.fe(m)).collect()
    }
}

fn mont() -> FieldMont {
    FieldMont::new(Transcript::new(b"q", &[12; 32]).challenge_prime_p("q"))
}

fn ceil_log2(x: u64) -> u32 {
    typed::ceil_log2(x as u128) as u32
}

const INNERS: [Inner; 2] = [Inner::Row, Inner::Col];

// ------------------------------------------------------------------------------- the direct side

/// `δ(i, j)` on the support of a pair (docs/PROTOCOL.md §3.12.2).
type Delta = HashMap<(u64, u64), u64>;

fn rule(p: &Pair) -> DyadicTril {
    DyadicTril { r: p.r, c: p.c, d: p.d, inner: p.inner, tau: 0, base: 0 }
}

fn delta(p: &Pair) -> Delta {
    let mut out = HashMap::new();
    for q in rule(p).pieces().unwrap() {
        for i in q.i0..q.i1 {
            for j in q.j0..q.j1 {
                assert!(out.insert((i, j), q.pos(i, j)).is_none());
            }
        }
    }
    let kept = (0..p.r).flat_map(|i| (0..p.c).map(move |j| (i, j))).filter(|(i, j)| *j as i128 <= *i as i128 + p.d as i128).count();
    assert_eq!(out.len(), kept);
    out
}

/// A template with the coordinates numbered as in docs/PROTOCOL.md §4.8: the axes, `i`, `j`.
struct Direct<'a> {
    t: &'a Template,
    delta: Delta,
}

impl<'a> Direct<'a> {
    fn new(t: &'a Template) -> Direct<'a> {
        Direct { t, delta: t.pair.as_ref().map(delta).unwrap_or_default() }
    }

    fn number(&self, c: Coord) -> usize {
        match c {
            Coord::Axis(k) => k,
            Coord::I => self.t.axes.len(),
            Coord::J => self.t.axes.len() + 1,
        }
    }

    fn extent(&self, n: usize) -> u64 {
        let ax = self.t.axes.len();
        if n < ax {
            self.t.axes[n]
        } else if n == ax {
            self.t.pair.unwrap().r
        } else {
            self.t.pair.unwrap().c
        }
    }

    fn coords(&self, ad: &Address) -> Vec<usize> {
        let mut v: Vec<usize> = ad.strided.iter().map(|s| self.number(s.0)).collect();
        match &ad.form {
            Form::Digits(d) => v.extend(d.iter().map(|x| self.number(x.0))),
            Form::Packed => v.extend([self.number(Coord::I), self.number(Coord::J)]),
        }
        v
    }

    /// docs/PROTOCOL.md §3.12.2: the value of an address at an index.
    fn value(&self, ad: &Address, at: &[u64]) -> u64 {
        let mut x = ad.base;
        for (c, stride) in &ad.strided {
            x += stride * at[self.number(*c)];
        }
        match &ad.form {
            Form::Digits(d) => x + d.iter().map(|(c, p)| at[self.number(*c)] << p).sum::<u64>(),
            Form::Packed => x + self.delta[&(at[self.number(Coord::I)], at[self.number(Coord::J)])],
        }
    }

    /// docs/PROTOCOL.md §3.12.3: every index over the coordinates of the two addresses together, with `j ≤ i + d`
    /// when both `i` and `j` occur. (Coordinates that neither reads are held at 0.)
    fn index_set(&self, row: &Address, col: Option<&Address>) -> Vec<Vec<u64>> {
        let ax = self.t.axes.len();
        let mut cs = self.coords(row);
        cs.extend(col.iter().flat_map(|c| self.coords(c)));
        cs.sort_unstable();
        cs.dedup();
        let mut all = vec![vec![0u64; ax + 2]];
        for c in &cs {
            let n = self.extent(*c);
            all = all
                .iter()
                .flat_map(|at| {
                    (0..n).map(move |x| {
                        let mut a = at.clone();
                        a[*c] = x;
                        a
                    })
                })
                .collect();
        }
        if cs.contains(&ax) && cs.contains(&(ax + 1)) {
            let d = self.t.pair.unwrap().d;
            all.retain(|at| at[ax + 1] as i64 <= at[ax] as i64 + d);
        }
        all
    }

    /// `S_rc` term by term, `ex` and `ey` being the tables of `eq` at the two points.
    fn sum(&self, m: &FieldMont, row: &Address, ex: &[Fe], col: Option<(&Address, &[Fe])>) -> Fe {
        self.index_set(row, col.map(|c| c.0)).iter().fold(m.zero(), |acc, at| {
            let x = ex[self.value(row, at) as usize];
            m.add(acc, col.map_or(x, |(c, ey)| m.mul(x, ey[self.value(c, at) as usize])))
        })
    }

    /// docs/PROTOCOL.md §3.11 "No carry", from its text: at every value of the strided coordinates, no digit
    /// carries; a packed base is a multiple of `2^{a_max}` and its range ends in the cube.
    fn no_carry(&self, ad: &Address, width: usize) -> bool {
        let mut bases = vec![ad.base as u128];
        for (c, stride) in &ad.strided {
            let n = self.extent(self.number(*c));
            bases = bases.iter().flat_map(|b| (0..n).map(move |t| b + *stride as u128 * t as u128)).collect();
        }
        bases.iter().all(|b| match &ad.form {
            Form::Digits(d) if d.is_empty() => *b < 1u128 << width,
            Form::Digits(d) => d.iter().enumerate().all(|(l, (c, p))| {
                let n = self.extent(self.number(*c)) as u128;
                match d.get(l + 1) {
                    Some((_, next)) => (b / (1u128 << p)) % (1u128 << (next - p)) + n <= 1u128 << (next - p),
                    None => b / (1u128 << p) + n <= 1u128 << (width - *p as usize),
                }
            }),
            Form::Packed => {
                let amax = rule(&self.t.pair.unwrap()).amax().unwrap();
                b % (1u128 << amax) == 0 && b + self.delta.len() as u128 <= 1u128 << width
            }
        })
    }

    /// The largest value of an address (its lowest is its base).
    fn last(&self, ad: &Address) -> u64 {
        let strided: u64 = ad.strided.iter().map(|(c, s)| s * (self.extent(self.number(*c)) - 1)).sum();
        ad.base
            + strided
            + match &ad.form {
                Form::Digits(d) => d.iter().map(|(c, p)| (self.extent(self.number(*c)) - 1) << p).sum::<u64>(),
                Form::Packed => self.delta.len() as u64 - 1,
            }
    }
}

pub(super) fn digits(base: u64, d: &[(Coord, u32)]) -> Address {
    Address { base, strided: vec![], form: Form::Digits(d.to_vec()) }
}

pub(super) fn strided(base: u64, s: &[(Coord, u64)], d: &[(Coord, u32)]) -> Address {
    Address { base, strided: s.to_vec(), form: Form::Digits(d.to_vec()) }
}

pub(super) fn packed(base: u64, s: &[(Coord, u64)]) -> Address {
    Address { base, strided: s.to_vec(), form: Form::Packed }
}

/// `S_rc` by the evaluator, with the number of multiplications.
fn closed(m: &FieldMont, t: &Template, row: &Address, x: &[Fe], col: Option<(&Address, &[Fe])>, heads: bool) -> Result<(Fe, u64), String> {
    let a = Arith::new(m);
    let s = Frame::new(t)?.pair_sum(&a, row, x, col, heads)?;
    Ok((s, a.count()))
}

// ---------------------------------------------------------------------------------- tests 1 and 2

#[test]
fn the_bit_order_is_the_verifiers() {
    let m = mont();
    let a = Arith::new(&m);
    let mut rng = Rng(0x9e3779b97f4a7c15);
    for w in 0..=8usize {
        let u = rng.fes(&m, w);
        let table = eq_prefix(&m, &u, 1 << w);
        for x in 0..1u64 << w {
            let e = eq_int(&a, &u, x);
            assert_eq!(e, table[x as usize], "sumcheck::eq_prefix, width {w}, index {x}");
            assert_eq!(e, eq_at(&m, &u, x), "blocks::eq_at, width {w}, index {x}");
        }
        for n in 0..=1u64 << w {
            assert_eq!(prefix(&a, &u, n), prefix_eq_sum(&m, &u, n), "claims::prefix_eq_sum, width {w}, bound {n}");
        }
    }
    // u[b] belongs to bit b: at u = the bits of 6 = 110₂ the only index with eq = 1 is 6.
    let u = [m.zero(), m.one(), m.one()];
    assert_eq!((0..8).map(|x| eq_int(&a, &u, x) == m.one()).collect::<Vec<_>>(), (0..8).map(|x| x == 6).collect::<Vec<_>>());
}

#[test]
fn prefix_and_interval_against_brute_force() {
    let m = mont();
    let a = Arith::new(&m);
    let mut rng = Rng(0x452821e638d01377);
    let mut cases = 0;
    for w in 0..=8usize {
        let u = rng.fes(&m, w);
        let e = eq_prefix(&m, &u, 1 << w);
        let full = 1u64 << w;
        let mut run = m.zero();
        for n in 0..=full {
            assert_eq!(prefix(&a, &u, n), run, "prefix: width {w}, n = {n}");
            if n < full {
                run = m.add(run, e[n as usize]);
            }
        }
        for lo in 0..=full {
            let mut run = m.zero();
            for n in 0..=full - lo {
                assert_eq!(interval(&a, &u, lo, n), run, "interval: width {w}, [{lo}, {lo} + {n})");
                if lo + n < full {
                    run = m.add(run, e[(lo + n) as usize]);
                }
                cases += 1;
            }
        }
    }
    // Wider points: short intervals term by term, long ones by cutting them.
    for _ in 0..400 {
        let w = rng.within(9, 62) as usize;
        let u = rng.fes(&m, w);
        let full = 1u64 << w;
        let n = rng.below(200).min(full);
        let lo = if rng.coin() { full - n } else { rng.below(full - n + 1) };
        let direct = (0..n).fold(m.zero(), |s, e| m.add(s, eq_at(&m, &u, lo + e)));
        assert_eq!(interval(&a, &u, lo, n), direct, "interval: width {w}, [{lo}, {lo} + {n})");
        let lo = rng.below(full);
        let n = rng.below(full - lo + 1);
        let cut = rng.below(n + 1);
        assert_eq!(interval(&a, &u, lo, n), m.add(interval(&a, &u, lo, cut), interval(&a, &u, lo + cut, n - cut)), "interval: width {w}, cut");
        assert_eq!(interval(&a, &u, 0, full), m.one());
        cases += 2;
    }
    eprintln!("prefix and interval: {cases} intervals");
}

#[test]
fn shift_diag_against_brute_force() {
    let m = mont();
    // Every (R, C, N) in range at every pair of widths up to 8.
    let widths: Vec<(usize, usize)> = (0..=8).flat_map(|w1| (0..=8).map(move |w2| (w1, w2))).collect();
    let cases: u64 = widths
        .par_iter()
        .map(|&(w1, w2)| {
            let a = Arith::new(&m);
            let mut rng = Rng(0xbe5466cf34e90c6c ^ (w1 * 64 + w2) as u64);
            let (u, v) = (rng.fes(&m, w1), rng.fes(&m, w2));
            let (eu, ev) = (eq_prefix(&m, &u, 1 << w1), eq_prefix(&m, &v, 1 << w2));
            let mut cases = 0;
            for r in 0..=1u64 << w1 {
                for c in 0..=1u64 << w2 {
                    let mut run = m.zero();
                    let most = ((1u64 << w1) - r).min((1u64 << w2) - c);
                    for n in 0..=most {
                        let s = shift_diag(&a, &u, &v, r, c, n);
                        assert_eq!(s, run, "shift_diag: widths {w1}, {w2}, R = {r}, C = {c}, N = {n}");
                        if n <= 2 {
                            assert_eq!(diag(&a, &u, &v, r, c, n), run, "diag: widths {w1}, {w2}, R = {r}, C = {c}, N = {n}");
                        }
                        if n < most {
                            run = m.add(run, m.mul(eu[(r + n) as usize], ev[(c + n) as usize]));
                        }
                        cases += 1;
                    }
                }
            }
            cases
        })
        .sum();
    // Wider points.
    let a = Arith::new(&m);
    let mut rng = Rng(0xc0ac29b7c97c50dd);
    let (mut most, mut wide) = (0f64, 0);
    for _ in 0..1500 {
        let (w1, w2) = (rng.within(1, 62) as usize, rng.within(1, 62) as usize);
        let (u, v) = (rng.fes(&m, w1), rng.fes(&m, w2));
        let (f1, f2) = (1u64 << w1, 1u64 << w2);
        let n = rng.within(1, 150).min(f1).min(f2);
        let (r, c) = (if rng.coin() { f1 - n } else { rng.below(f1 - n + 1) }, if rng.coin() { f2 - n } else { rng.below(f2 - n + 1) });
        let direct = (0..n).fold(m.zero(), |s, e| m.add(s, m.mul(eq_at(&m, &u, r + e), eq_at(&m, &v, c + e))));
        assert_eq!(shift_diag(&a, &u, &v, r, c, n), direct, "widths {w1}, {w2}, R = {r}, C = {c}, N = {n}");
        assert_eq!(diag(&a, &u, &v, r, c, n), direct);
        // Long ranges: cut in two.
        let (r, c) = (rng.below(f1), rng.below(f2));
        let n = rng.below((f1 - r).min(f2 - c) + 1);
        let cut = rng.below(n + 1);
        let c0 = a.count();
        let whole = shift_diag(&a, &u, &v, r, c, n);
        most = most.max((a.count() - c0) as f64 / w1.max(w2) as f64);
        assert_eq!(whole, m.add(shift_diag(&a, &u, &v, r, c, cut), shift_diag(&a, &u, &v, r + cut, c + cut, n - cut)), "widths {w1}, {w2}, cut");
        wide += 2;
    }
    // Lemma 4.2's bound.
    assert!(most <= 20.0, "{most} multiplications per bit");
    eprintln!("shift_diag: {cases} cases at widths 0..=8, {wide} at widths up to 62; at most {most:.2} multiplications per bit");
}

// ----------------------------------------------------------------------------------------- test 3

/// One pair with its kind's name.
struct Case {
    kind: &'static str,
    t: Template,
    row: Address,
    col: Option<Address>,
}

/// The kinds of pair of docs/PROTOCOL.md §4.7.5 at one shape. `T` tokens, `nd` decisions,
/// heads `h ∈ [H]`, features `d ∈ [D]`.
fn cases(rng: &mut Rng, t: u64, nd: u64, inner: Inner) -> Vec<Case> {
    use Coord::{Axis, I, J};
    let mu = ceil_log2(t);
    let (d, h) = (rng.within(1, 6), rng.within(1, 4));
    let token = |axes: Vec<u64>| Template { axes, pair: None, rows: vec![], cols: vec![], entries: vec![] };
    let mut out: Vec<Case> = Vec::new();
    let mut add = |kind: &'static str, t: &Template, row: Address, col: Option<Address>| out.push(Case { kind, t: t.clone(), row, col });
    // A base for a tensor at stride 2^e.
    let mut at = |e: u32| rng.below(6) << e;

    // Token tensors: d = axis 0, t = axis 1.
    let f = token(vec![d, t]);
    let (dd, tt) = (Axis(0), Axis(1));
    let dt = [(tt, 0), (dd, mu)];
    add("digits, digits", &f, digits(at(mu), &dt), Some(digits(at(mu), &dt)));
    add("digits, a per-token value", &f, digits(at(mu), &dt), Some(digits(at(mu), &[(tt, 0)])));
    add("digits, a per-feature weight", &f, digits(at(mu), &dt), Some(digits(at(0), &[(dd, 0)])));
    add("a row sum over the features", &f, digits(at(mu), &[(tt, 0)]), Some(digits(at(mu), &dt)));
    add("digits, constant", &f, digits(at(mu), &dt), None);
    add("one coordinate each", &f, digits(at(mu), &[(tt, 0)]), Some(digits(at(0), &[(dd, 0)])));
    add("no coordinate", &f, digits(at(0), &[]), Some(digits(at(0), &[])));
    // wpe: row-major at a stride that is no power of two in general.
    for stride in [d, d + 1, 7] {
        let wpe = |b| strided(b, &[(tt, stride)], &[(dd, 0)]);
        add("strided", &f, digits(at(mu), &dt), Some(wpe(at(0))));
        add("strided on both sides", &f, wpe(at(0)), Some(strided(at(0), &[(tt, stride + 2)], &[(dd, 0)])));
        add("strided, constant", &f, wpe(at(0)), None);
        add("strided, not read by the row", &f, digits(at(0), &[(dd, 0)]), Some(wpe(at(0))));
    }
    // The decision rows t = t0 + r: a base shift on one side, the decisions' own stride on the other.
    if nd <= t {
        let g = token(vec![d, nd]);
        let r = Axis(1);
        for t0 in [0, t - nd, (t - nd) / 2] {
            let own = ceil_log2(nd);
            let normalized = digits(at(mu) + t0, &[(r, 0), (dd, mu)]);
            // At n_dec = 1 the own stride is 2^0: the coordinate of extent 1 is left out.
            let y = if nd == 1 { digits(at(0), &[(dd, 0)]) } else { digits(at(own), &[(r, 0), (dd, own)]) };
            add("base shift in the column", &g, y.clone(), Some(normalized.clone()));
            add("base shift in the row", &g, normalized.clone(), Some(y));
            add("base shift, the same stride", &g, normalized.clone(), Some(digits(at(mu) + t0, &[(r, 0), (dd, mu)])));
            // The same rows dense, r strided by D: what an n_dec that is no power of two would use.
            let dense = strided(at(0), &[(r, d)], &[(dd, 0)]);
            add("strided in the row, a digit of the column", &g, dense.clone(), Some(normalized.clone()));
            add("strided in the row, a per-feature weight", &g, dense, Some(digits(at(0), &[(dd, 0)])));
            add("base shift, a per-feature weight", &g, normalized, Some(digits(at(0), &[(dd, 0)])));
        }
    }

    // Attention: h = axis 0, a pair. T × T with d = 0 (GPT-2), and other shapes.
    for square in [true, false] {
        let p = if square {
            Pair { r: t, c: t, d: 0, inner }
        } else {
            let (r, c) = (1 + at(0), 2 + at(0) + at(0));
            Pair { r, c, d: 1 - r as i64 + (at(0) * 7 + at(0)) as i64 % (r + c - 2) as i64, inner }
        };
        let g = Template { axes: vec![h], pair: Some(p), rows: vec![], cols: vec![], entries: vec![] };
        let hh = Axis(0);
        let (s, amax) = (rule(&p).count().unwrap() as u64, rule(&p).amax().unwrap());
        let (mi, mj) = (ceil_log2(p.r), ceil_log2(p.c));
        let tight = s.div_ceil(1 << amax) << amax; // |S| itself when it is a multiple of 2^a_max
        let (b1, b2) = (at(amax), at(amax));
        let one = |b, stride| packed(b, &[(hh, stride)]);
        // Heads back to back, and with a gap; the same stride on both sides or not.
        for (kinds, x, y) in [
            (["packed, packed: stride |S|", "packed, constant: stride |S|"], tight, tight),
            (["packed, packed: stride above |S|", "packed, constant: stride above |S|"], tight + (1 << amax), tight + (1 << amax)),
            (["packed, packed: two strides", "packed, constant: stride above |S|"], tight + (2 << amax), tight),
        ] {
            add(kinds[0], &g, one(b1, x), Some(one(b2, y)));
            add(kinds[1], &g, one(b1, x), None);
        }
        add("packed, packed: one head", &g, packed(b1, &[]), Some(packed(b2, &[])));
        add("packed, packed: heads in the row only", &g, one(b1, tight), Some(packed(b2, &[])));
        add("packed, packed: heads in the column only", &g, packed(b1, &[]), Some(one(b2, tight)));
        for stride in [tight, tight + (3 << amax)] {
            let pk = one(b1, stride);
            let q = digits(at(mi), &[(I, 0), (hh, mi.max(1))]);
            let k = digits(at(mj), &[(J, 0), (hh, mj)]);
            add("packed, read at i", &g, pk.clone(), Some(q.clone()));
            add("read at i, packed", &g, q, Some(pk.clone()));
            add("packed, read at j", &g, pk.clone(), Some(k.clone()));
            add("read at j, packed", &g, k, Some(pk.clone()));
            add("packed, read at the head", &g, pk.clone(), Some(digits(at(0), &[(hh, 0)])));
            add("read at the head, packed", &g, digits(at(0), &[(hh, 0)]), Some(pk.clone()));
            add("packed, read nowhere", &g, pk.clone(), Some(digits(at(0), &[])));
            add("read nowhere, packed", &g, digits(at(0), &[]), Some(pk.clone()));
            // A digits address that reads i and j: a rectangle's strides, on the support only.
            if mi > 0 {
                let ij = digits(at(mi + mj), &[(J, 0), (I, mj), (hh, mj + mi)]);
                add("packed, read at i and j", &g, pk.clone(), Some(ij.clone()));
                add("read at i and j, packed", &g, ij.clone(), Some(pk));
                add("read at i and j, constant", &g, ij.clone(), None);
                add("read at i and j on both sides", &g, ij.clone(), Some(digits(at(mi + mj), &[(I, 0), (J, mi), (hh, mj + mi)])));
            }
        }
        let q = |b: u64| digits(b << 1, &[(I, 0), (hh, mi.max(1))]);
        let k = |b: u64| digits(b, &[(J, 0), (hh, mj)]);
        add("read at i, read at j", &g, q(at(mi)), Some(k(at(mj))));
        add("read at j, read at i", &g, k(at(mj)), Some(q(at(mi))));
        add("read at i on both sides", &g, q(at(mi)), Some(q(at(mi))));
        add("read at i, constant", &g, q(at(mi)), None);
        add("read at j, constant", &g, k(at(mj)), None);
        add("read at i, the heads strided", &g, strided(at(0), &[(hh, p.r + 1)], &[(I, 0)]), Some(q(at(mi))));
    }
    out
}

#[test]
fn every_kind_of_pair_is_its_direct_sum() {
    let m = mont();
    let mut rng = Rng(0x3f84d5b5b5470917);
    let mut seen = BTreeMap::<&str, usize>::new();
    let (mut n, mut shortcuts) = (0, 0);
    for round in 0..6 {
        for t in [2u64, 3, 4, 5, 6, 7, 8, 12, 16] {
            for nd in [1u64, 2, 3, 4, 8] {
                for inner in INNERS {
                    for c in cases(&mut rng, t, nd, inner) {
                        let d = Direct::new(&c.t);
                        // The least width that holds the address (its shifts lie below the width), or
                        // one more.
                        let mut point = |ad: &Address| {
                            let top = match &ad.form {
                                Form::Digits(d) => d.last().map_or(0, |x| x.1 + 1),
                                Form::Packed => 0,
                            };
                            rng.fes(&m, (ceil_log2(d.last(ad) + 1).max(top) + round % 2) as usize)
                        };
                        let x = point(&c.row);
                        let y = c.col.as_ref().map(&mut point);
                        let col = c.col.as_ref().zip(y.as_deref());
                        let (on, off) = (closed(&m, &c.t, &c.row, &x, col, true), closed(&m, &c.t, &c.row, &x, col, false));
                        let what = || format!("{}: T = {t}, n_dec = {nd}, {:?}, {:?}, {:?}, widths {}, {:?}", c.kind, c.t, c.row, c.col, x.len(), y.as_ref().map(|y| y.len()));
                        let (ex, ey) = (eq_prefix(&m, &x, 1 << x.len()), y.as_ref().map(|y| eq_prefix(&m, y, 1 << y.len())));
                        let want = d.sum(&m, &c.row, &ex, c.col.as_ref().zip(ey.as_deref()));
                        let (on, off) = (on.unwrap_or_else(|e| panic!("{e}: {}", what())), off.unwrap_or_else(|e| panic!("{e}: {}", what())));
                        assert_eq!(off.0, want, "the general path: {}", what());
                        assert_eq!(on.0, want, "with the shortcut for heads: {}", what());
                        shortcuts += (on.1 < off.1) as usize;
                        *seen.entry(c.kind).or_default() += 1;
                        n += 1;
                    }
                }
            }
        }
    }
    for (k, x) in &seen {
        assert!(*x >= 100, "the kind {k} came {x} times only");
        eprintln!("  {x:6}  {k}");
    }
    assert_eq!(seen.len(), 43, "every kind came");
    assert!(shortcuts > 500, "the shortcut for heads was used {shortcuts} times");
    eprintln!("kinds of pair: {n} pairs of {} kinds, {shortcuts} through the shortcut for heads", seen.len());
}

// ----------------------------------------------------------------------------------------- test 4

/// A random address over a template's coordinates, of the shape docs/PROTOCOL.md §3.12.2 allows. `tame` keeps most of
/// them free of carries.
fn random_address(rng: &mut Rng, t: &Template, width: usize, tame: bool) -> Address {
    let d = Direct { t, delta: Delta::new() };
    let mut free: Vec<Coord> = (0..t.axes.len()).map(Coord::Axis).collect();
    if t.pair.is_some() && rng.below(3) == 0 {
        // Packed: any axes strided.
        let r = rule(&t.pair.unwrap());
        let (s, amax) = (r.count().unwrap() as u64, if tame || rng.coin() { r.amax().unwrap() } else { 0 });
        let mut span = s;
        let mut st = vec![];
        for c in free {
            if rng.coin() {
                let stride = (span.div_ceil(1 << amax) + rng.below(3)) << amax;
                span += stride * (d.extent(d.number(c)) - 1);
                st.push((c, stride));
            }
        }
        let room = (1u64 << width).saturating_sub(span) >> amax;
        return packed(rng.below(room + if tame { 1 } else { 3 }) << amax, &st);
    }
    if t.pair.is_some() {
        free.extend([Coord::I, Coord::J]);
    }
    // A random order; each coordinate is a digit, strided (axes only), or absent.
    for k in (1..free.len()).rev() {
        free.swap(k, rng.below(k as u64 + 1) as usize);
    }
    let (mut st, mut dg) = (vec![], vec![]);
    let mut shift = rng.below(3) as u32;
    let mut base = rng.below(1 << shift);
    for c in free {
        let n = d.extent(d.number(c));
        match rng.below(5) {
            0 => {}
            1 if matches!(c, Coord::Axis(_)) => st.push((c, 0)),
            _ => {
                let w = ceil_log2(n) + rng.below(3) as u32;
                if shift as usize >= width {
                    continue;
                }
                let room = (1u64 << w) - n;
                let over = if tame || rng.below(4) > 0 { 1 } else { 2 };
                base += rng.below(room + over) << shift;
                dg.push((c, shift));
                shift += w.max(1);
            }
        }
    }
    let top = dg.last().map_or(0, |x: &(Coord, u32)| x.1);
    for (_, stride) in &mut st {
        // Multiples of the top digit's stride never reach a digit below it.
        *stride = if tame || rng.coin() { rng.within(1, 3) << top } else { rng.within(1, 40) };
    }
    Address { base, strided: st, form: Form::Digits(dg) }
}

fn random_frame(rng: &mut Rng) -> Template {
    let axes = (0..rng.below(4)).map(|_| rng.within(1, 5)).collect();
    let pair = (rng.below(3) > 0).then(|| {
        let inner = INNERS[rng.below(2) as usize];
        if rng.coin() {
            let t = rng.within(2, 8);
            Pair { r: t, c: t, d: 0, inner }
        } else {
            let (r, c) = (rng.within(1, 7), rng.within(2, 7));
            Pair { r, c, d: -(r as i64) + 1 + rng.below(r + c - 2) as i64, inner }
        }
    });
    Template { axes, pair, rows: vec![], cols: vec![], entries: vec![] }
}

#[test]
fn the_evaluator_accepts_exactly_the_addresses_without_a_carry() {
    let m = mont();
    let mut rng = Rng(0x9216d5d98979fb1b);
    let (mut ok, mut bad) = (0, 0);
    for case in 0..30_000 {
        let t = random_frame(&mut rng);
        let d = Direct::new(&t);
        let (w1, w2) = (rng.within(4, 10) as usize, rng.within(4, 10) as usize);
        let row = random_address(&mut rng, &t, w1, false);
        let col = (rng.below(6) > 0).then(|| random_address(&mut rng, &t, w2, false));
        let (x, y) = (rng.fes(&m, w1), rng.fes(&m, w2));
        let pair = col.as_ref().map(|c| (c, &y[..]));
        let got = [true, false].map(|heads| closed(&m, &t, &row, &x, pair, heads));
        if d.no_carry(&row, w1) && col.as_ref().is_none_or(|c| d.no_carry(c, w2)) {
            let (ex, ey) = (eq_prefix(&m, &x, 1 << w1), eq_prefix(&m, &y, 1 << w2));
            let want = d.sum(&m, &row, &ex, col.as_ref().map(|c| (c, &ey[..])));
            for g in got {
                assert_eq!(g.map(|g| g.0), Ok(want), "case {case}: {t:?}, {row:?}, {col:?}, widths {w1}, {w2}");
            }
            ok += 1;
        } else {
            assert!(got.iter().all(|g| g.is_err()), "case {case}: a carry was not refused: {t:?}, {row:?}, {col:?}, widths {w1}, {w2}: {got:?}");
            bad += 1;
        }
    }
    assert!(ok > 5000 && bad > 5000, "{ok} valid, {bad} not");
    eprintln!("random addresses: {ok} pairs without a carry equal to their direct sums, {bad} with one refused");
}

/// The shortcut for heads gives the general path's value, and refuses exactly what it refuses: every
/// pair with `R, C ≤ 6`, one to three heads at stride `|S|`, bases from 0 to 4, the column packed too
/// or constant, and widths that just hold the row and that are one bit short.
#[test]
fn the_shortcut_for_heads_changes_nothing() {
    let m = mont();
    let mut rng = Rng(0x2ffd72dbd01adfb7);
    // `stride`: only the stride |S| breaks docs/PROTOCOL.md §3.11's rule, not the first bases or the widths.
    let (mut ok, mut bad, mut stride) = (0, 0, 0);
    for (inner, r, c) in INNERS.into_iter().flat_map(|q| (1..=6u64).flat_map(move |r| (2..=6u64).map(move |c| (q, r, c)))) {
        for d in 1 - r as i64..=c as i64 - 2 {
            let pair = Pair { r, c, d, inner };
            let (size, amax) = (rule(&pair).count().unwrap() as u64, rule(&pair).amax().unwrap());
            for n in 1..=3u64 {
                let t = Template { axes: vec![n], pair: Some(pair), rows: vec![], cols: vec![], entries: vec![] };
                let dir = Direct::new(&t);
                let heads = |b: u64| packed(b, &[(Coord::Axis(0), size)]);
                for (b, cb, short) in (0..=4u64).flat_map(|b| [None, Some(0u64), Some(3), Some(4)].into_iter().flat_map(move |cb| [0u32, 1].map(|s| (b, cb, s)))) {
                    let (row, col) = (heads(b), cb.map(heads));
                    let w1 = ceil_log2(dir.last(&row) + 1).saturating_sub(short) as usize;
                    let w2 = col.as_ref().map_or(0, |c| ceil_log2(dir.last(c) + 1)) as usize;
                    let (x, y) = (rng.fes(&m, w1), rng.fes(&m, w2));
                    let got = [true, false].map(|on| closed(&m, &t, &row, &x, col.as_ref().map(|c| (c, &y[..])), on));
                    let what = || format!("{pair:?}, {n} heads, {row:?}, {col:?}, widths {w1}, {w2}: {got:?}");
                    if dir.no_carry(&row, w1) && col.as_ref().is_none_or(|c| dir.no_carry(c, w2)) {
                        let (ex, ey) = (eq_prefix(&m, &x, 1 << w1), eq_prefix(&m, &y, 1 << w2));
                        let want = dir.sum(&m, &row, &ex, col.as_ref().map(|c| (c, &ey[..])));
                        assert!(got.iter().all(|g| g.as_ref().is_ok_and(|g| g.0 == want)), "{}", what());
                        ok += 1;
                    } else {
                        assert!(got.iter().all(|g| g.is_err()), "not refused by both: {}", what());
                        bad += 1;
                        let aligned = |b: u64| b % (1 << amax) == 0;
                        stride += (n > 1 && !aligned(size) && aligned(b) && cb.is_none_or(aligned) && dir.last(&row) < 1 << w1) as usize;
                    }
                }
            }
        }
    }
    assert!(ok > 1000 && stride > 100, "{ok} valid, {stride} refused for the stride alone");
    eprintln!("the shortcut for heads: {ok} pairs with the general path's value, {bad} refused by both, {stride} of them for the stride alone");
}

// ----------------------------------------------------------------------------------------- test 5

/// The explicit entries of a list of templates (docs/PROTOCOL.md §3.12.3), per matrix: `(row, column, numerator)`,
/// the matrices in the order `A, B, C` of the approximate structure, then of the exact one.
pub(super) fn expand(l: &Layout, ts: &[Template]) -> [Vec<(u32, u32, i128)>; 6] {
    let mut out: [Vec<(u32, u32, i128)>; 6] = Default::default();
    for t in ts {
        let d = Direct::new(t);
        for e in &t.entries {
            let row = &t.rows[e.row];
            let (col, block) = match &t.cols[e.col] {
                ColKind::W(ad) => (Some(ad), Some(&l.w)),
                ColKind::Theta(ad) => (Some(ad), Some(&l.theta)),
                ColKind::One => (None, None),
            };
            let first = match e.mat {
                Mat::A => 0,
                Mat::B => 1,
                Mat::C => 2,
            };
            let k = first + if row.class == Class::Exact { 3 } else { 0 };
            for at in d.index_set(&row.addr, col) {
                let c = col.map_or(l.c_one, |ad| block.unwrap().c_star * block.unwrap().n() + d.value(ad, &at));
                out[k].push((d.value(&row.addr, &at) as u32, c as u32, e.g));
            }
        }
    }
    out
}

/// An instance whose matrices are the given entries.
fn explicit(l: Layout, m: usize, m_ex: usize, f_c: u32, e: [Vec<(u32, u32, i128)>; 6]) -> Instance {
    let [a, b, c, ax, bx, cx] = e;
    let mat = |rows, e| Csr::from_entries(rows, e).unwrap();
    let par = RunParams { grids: Grids { f_x: 20, f_theta: 20, f_c }, b_w: 30, eps: Rational::from((Integer::from(1), Integer::from(1) << 8)), split: SPLIT_06 };
    let pubsegs = vec![PubSegment { kind: PubKind::One, name: "1".into(), col0: l.c_one, len: 1 }];
    let approx = Structure { a: mat(m, a), b: mat(m, b), c: mat(m, c) };
    let exact = Structure { a: mat(m_ex, ax), b: mat(m_ex, bx), c: mat(m_ex, cx) };
    Instance::from_parts(par, l, pubsegs, approx, exact, ThetaPin::dummy(20, SPLIT_06).unwrap()).unwrap()
}

#[test]
fn whole_random_templates_are_their_expansions() {
    let m = mont();
    let mut rng = Rng(0xd1310ba698dfb5ac);
    // Θ at columns [2048, 4096), W at [8192, 12288); two row cubes of 2^12 and 2^11 rows, s = 12.
    let l = Layout { k: 14, theta: Block { c_star: 1, k: 11, n_used: 2048 }, w: Block { c_star: 2, k: 12, n_used: 4096 }, c_one: 5 };
    let (rows, rows_ex, s) = (1usize << 12, 1usize << 11, 12usize);
    let (mut entries, mut local, mut nonzero) = (0, 0, [0usize; 6]);
    let rounds = 250;
    for round in 0..rounds {
        let mut ts = Vec::new();
        for _ in 0..rng.within(1, 3) {
            let mut t = random_frame(&mut rng);
            let d = Direct::new(&t);
            // An address without a carry in the first `used` positions of a cube of `width` bits.
            let mut address = |width: usize, used: u64| loop {
                let ad = random_address(&mut rng, &t, width, true);
                if d.no_carry(&ad, width) && d.last(&ad) < used {
                    return ad;
                }
            };
            let mut rk = Vec::new();
            for k in 0..4 {
                let (class, used) = if k % 2 == 0 { (Class::Approx, rows as u64) } else { (Class::Exact, rows_ex as u64) };
                rk.push(RowKind { class, addr: address(s, used) });
            }
            let ck = vec![ColKind::W(address(12, 4096)), ColKind::Theta(address(11, 2048)), ColKind::One, ColKind::W(address(12, 4096)), ColKind::W(address(12, 4096))];
            let mut es = BTreeMap::new();
            for _ in 0..rng.within(3, 12) {
                let mat = [Mat::A, Mat::B, Mat::C][rng.below(3) as usize];
                let g = ((rng.next() as i128) << 32 | 1) >> rng.below(90);
                let g = if rng.coin() { -g - 1 } else { g + 1 };
                es.insert((mat, rng.below(4) as usize, rng.below(5) as usize), g);
            }
            (t.rows, t.cols) = (rk, ck);
            t.entries = es.into_iter().map(|((mat, row, col), g)| LocalEntry { mat, row, col, g }).collect();
            local += t.entries.len();
            ts.push(t);
        }
        let e = expand(&l, &ts);
        entries += e.iter().map(|x| x.len()).sum::<usize>();
        let f_c = [0, 10, 97][round % 3];
        let inst = explicit(l, rows, rows_ex, f_c, e);
        assert_eq!(inst.s, s);
        let (alpha, beta) = (rng.fes(&m, s), rng.fes(&m, l.k));
        let want = eval_matrices(&m, &inst, &alpha, &beta);
        assert_eq!(eval_templates(&m, &l, f_c, &ts, &alpha, &beta).unwrap(), want, "round {round}: {ts:?}");
        assert_eq!(eval_counted(&m, &l, f_c, &ts, &alpha, &beta, false).unwrap().0, want, "round {round}, without the shortcut");
        for (n, w) in nonzero.iter_mut().zip(&want) {
            *n += (*w != m.zero()) as usize;
        }
    }
    assert!(nonzero.iter().all(|n| *n > rounds / 2), "each of the six values is nonzero often enough: {nonzero:?}");
    assert_eq!(eval_templates(&m, &l, 10, &[], &rng.fes(&m, s), &rng.fes(&m, l.k)).unwrap(), [m.zero(); 6], "no template");
    eprintln!("whole templates: {rounds} instances, {local} local entries, {entries} explicit entries; the six values equal verifier::eval_matrices of the expansion");
}

// ----------------------------------------------------------------------------------------- test 6

/// GPT-2's sizes. The tests also use small ones.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    t: u64,
    n_dec: u64,
    layers: u64,
    heads: u64,
    d: u64,
    ff: u64,
    vocab: u64,
    inner: Inner,
}

impl Sizes {
    fn gpt2(t: u64, n_dec: u64) -> Sizes {
        Sizes { t, n_dec, layers: 12, heads: 12, d: 768, ff: 3072, vocab: 50257, inner: Inner::Row }
    }
}

/// The templates of docs/PROTOCOL.md §3.10 in a layout of its forms, every range where the previous one ends, in
/// the order of a forward pass. Only a model of the shape for these tests: the numerators are
/// arbitrary, and the compiler's own order of the ranges may differ.
struct Gpt2 {
    ts: Vec<Template>,
    /// The used rows of the two structures, with the rounding and margin rows (which are not
    /// templates), and the used positions of the two blocks.
    m: u64,
    m_ex: u64,
    n_w: u64,
    n_theta: u64,
}

/// Ranges one after the other, each at a multiple of `2^e`.
struct Ranges(u64);

impl Ranges {
    fn take(&mut self, len: u64, e: u32) -> u64 {
        let b = self.0.div_ceil(1 << e) << e;
        self.0 = b + len;
        b
    }
}

/// A gadget's local entries as (matrix, row kind, column kinds).
type Lines = Vec<(Mat, usize, Vec<usize>)>;

/// The local entries of `lines`, sorted, with arbitrary odd numerators.
fn local_entries(seed: &mut Rng, lines: Lines) -> Vec<LocalEntry> {
    let mut e: Vec<LocalEntry> = Vec::new();
    for (mat, row, cols) in lines {
        for col in cols {
            e.push(LocalEntry { mat, row, col, g: (seed.next() as i64 | 1) as i128 });
        }
    }
    e.sort_by_key(|x| (x.mat, x.row, x.col));
    assert!(e.windows(2).all(|w| (w[0].mat, w[0].row, w[0].col) != (w[1].mat, w[1].row, w[1].col)));
    e
}

/// The exponential's rows, from row kind `r0` on, for the argument `tr`: its variables are t2, y1 .. y4,
/// and the two squares.
fn exponential(r0: usize, tr: usize, v: [usize; 7], one: usize) -> Lines {
    use Mat::{A, B, C};
    let [t2, y1, y2, y3, y4, s1, s2] = v;
    let mut l: Lines = vec![(A, r0, vec![tr]), (B, r0, vec![tr]), (C, r0, vec![t2])];
    for (k, y) in [y1, y2, y3].into_iter().enumerate() {
        l.extend([(A, r0 + 1 + k, vec![y]), (B, r0 + 1 + k, vec![t2, tr, one]), (C, r0 + 1 + k, vec![tr, one])]);
    }
    l.extend([(A, r0 + 4, vec![y4]), (B, r0 + 4, vec![tr, one]), (C, r0 + 4, vec![one])]);
    let e = vec![y1, y2, y3, y4, one];
    l.extend([(A, r0 + 5, e.clone()), (B, r0 + 5, e), (C, r0 + 5, vec![s1])]);
    l.extend([(A, r0 + 6, vec![s1]), (B, r0 + 6, vec![s1]), (C, r0 + 6, vec![s2])]);
    l
}

fn approx(addr: Address) -> RowKind {
    RowKind { class: Class::Approx, addr }
}

fn exact(addr: Address) -> RowKind {
    RowKind { class: Class::Exact, addr }
}

/// The ranges so far, and the templates.
struct Build {
    z: Sizes,
    mu: u32,
    w: Ranges,
    th: Ranges,
    ap: Ranges,
    ex: Ranges,
    seed: Rng,
    ts: Vec<Template>,
    wpe: u64,
    residual: Vec<u64>,
}

impl Build {
    /// A token tensor's address at (d, t) = (axis 0, axis 1), and a per-token value's.
    fn dt(&self, b: u64) -> Address {
        digits(b, &[(Coord::Axis(1), 0), (Coord::Axis(0), self.mu)])
    }
    fn tok(&self, b: u64) -> Address {
        digits(b, &[(Coord::Axis(1), 0)])
    }
    /// The next range of `n` features in `W`, in the approximate rows, in the exact rows.
    fn w_dt(&mut self, n: u64) -> u64 {
        self.w.take(n << self.mu, self.mu)
    }
    fn ap_dt(&mut self, n: u64) -> u64 {
        self.ap.take(n << self.mu, self.mu)
    }
    fn ex_dt(&mut self, n: u64) -> u64 {
        self.ex.take(n << self.mu, self.mu)
    }
    fn push(&mut self, axes: Vec<u64>, pair: Option<Pair>, rows: Vec<RowKind>, cols: Vec<ColKind>, lines: Lines) {
        let entries = local_entries(&mut self.seed, lines);
        self.ts.push(Template { axes, pair, rows, cols, entries });
    }

    /// LayerNorm: the body, then the output on the token rows `t0 .. t0 + n`.
    fn layer_norm(&mut self, t0: u64, n: u64) {
        use Coord::Axis;
        use Mat::{A, B, C};
        let (d, t) = (self.z.d, self.z.t);
        let nl = self.residual.len() + 1;
        let [x_out, cs, norm] = std::array::from_fn(|_| self.w_dt(d));
        let per_token: [u64; 4] = std::array::from_fn(|_| self.w_dt(1));
        // x_output, reduce_mean, centered_squared, reduce_mean_var_sqrt, inv_std, normalized, positive_root.
        let rows = [true, false, true, false, false, true, false]
            .map(|wide| {
                let b = self.ap_dt(if wide { d } else { 1 });
                approx(if wide { self.dt(b) } else { self.tok(b) })
            })
            .to_vec();
        let mut cols: Vec<ColKind> = self.residual.iter().map(|b| ColKind::W(self.dt(*b))).collect();
        cols.push(ColKind::Theta(strided(self.wpe, &[(Axis(1), d)], &[(Axis(0), 0)])));
        cols.extend([x_out, cs, norm].map(|b| ColKind::W(self.dt(b))));
        cols.extend(per_token.map(|b| ColKind::W(self.tok(b))));
        cols.push(ColKind::One);
        let [cx, cc, cn, cm, cr, ci, cp, one] = std::array::from_fn(|k| nl + k);
        let lines = vec![
            (A, 0, (0..nl).collect()),
            (B, 0, vec![one]),
            (C, 0, vec![cx]),
            (A, 1, vec![cm]),
            (B, 1, vec![one]),
            (C, 1, vec![cx]),
            (A, 2, vec![cx, cm]),
            (B, 2, vec![cx, cm]),
            (C, 2, vec![cc]),
            (A, 3, vec![cr]),
            (B, 3, vec![cr]),
            (C, 3, vec![cc, one]),
            (A, 4, vec![cr]),
            (B, 4, vec![ci]),
            (C, 4, vec![one]),
            (A, 5, vec![cx, cm]),
            (B, 5, vec![ci]),
            (C, 5, vec![cn]),
            (A, 6, vec![cp]),
            (B, 6, vec![cp]),
            (C, 6, vec![cr]),
        ];
        self.push(vec![d, t], None, rows, cols, lines);
        // γ_d·n(d, t0 + r) = y(d, r) − β_d, on rows and outputs at the output's own stride.
        let own = ceil_log2(n);
        let at_r = |b: u64| if n == 1 { digits(b, &[(Axis(0), 0)]) } else { digits(b, &[(Axis(1), 0), (Axis(0), own)]) };
        let (gamma, beta) = (self.th.take(d, 0), self.th.take(d, 0));
        let (row, y) = (self.ap.take(d << own, own), self.w.take(d << own, own));
        let cols = vec![
            ColKind::Theta(digits(gamma, &[(Axis(0), 0)])),
            ColKind::Theta(digits(beta, &[(Axis(0), 0)])),
            ColKind::W(digits(norm + t0, &[(Axis(1), 0), (Axis(0), self.mu)])),
            ColKind::W(at_r(y)),
        ];
        self.push(vec![d, n], None, vec![approx(at_r(row))], cols, vec![(A, 0, vec![0]), (B, 0, vec![2]), (C, 0, vec![1, 3])]);
    }

    fn softmax(&mut self) {
        use Mat::{A, B, C};
        let (t, h, mu) = (self.z.t, self.z.heads, self.mu);
        let pair = Pair { r: t, c: t, d: 0, inner: self.z.inner };
        let (kept, amax) = (rule(&pair).count().unwrap() as u64, rule(&pair).amax().unwrap());
        let head = kept.div_ceil(1 << amax) << amax;
        let pk = |b: u64| packed(b, &[(Coord::Axis(0), head)]);
        let q = |b: u64| digits(b, &[(Coord::I, 0), (Coord::Axis(0), mu)]);
        // The scores are a rounding block's output. Columns: 0 score, 1 t, 2..=8 the exponential, 9 root,
        // 10 indicator, 11 P, 12 maximum, 13 normalizer, 14 one.
        self.ap.take(h * head, amax);
        let mut cols: Vec<ColKind> = (0..12).map(|_| ColKind::W(pk(self.w.take(h * head, amax)))).collect();
        cols.extend((0..2).map(|_| ColKind::W(q(self.w_dt(h)))));
        cols.push(ColKind::One);
        // Rows: 0 link, 1..=7 the exponential, 8 max check0, 9 scale check, 10 scale factor sum; exact 11 max
        // check1, 12 max check2, 13 sum check.
        let mut rows: Vec<RowKind> = (0..10).map(|_| approx(pk(self.ap.take(h * head, amax)))).collect();
        rows.push(approx(q(self.ap_dt(h))));
        rows.extend((0..2).map(|_| exact(pk(self.ex.take(h * head, amax)))));
        rows.push(exact(q(self.ex_dt(h))));
        let mut l = exponential(1, 1, [2, 3, 4, 5, 6, 7, 8], 14);
        l.extend([(A, 0, vec![1]), (B, 0, vec![14]), (C, 0, vec![0, 12])]);
        l.extend([(A, 8, vec![9]), (B, 8, vec![9]), (C, 8, vec![0, 12])]);
        l.extend([(A, 9, vec![13]), (B, 9, vec![11]), (C, 9, vec![8])]);
        l.extend([(A, 10, vec![13]), (B, 10, vec![14]), (C, 10, vec![8])]);
        l.extend([(A, 11, vec![0, 12]), (B, 11, vec![10])]);
        l.extend([(A, 12, vec![10]), (B, 12, vec![10, 14])]);
        l.extend([(A, 13, vec![10]), (B, 13, vec![14]), (C, 13, vec![14])]);
        self.push(vec![h], Some(pair), rows, cols, l);
    }

    /// GELU = Div, Erf, Mul on the hidden layer.
    fn gelu(&mut self) {
        use Mat::{A, B, C};
        let (ff, t) = (self.z.ff, self.z.t);
        let hidden = |s: &mut Build| {
            let b = s.w_dt(ff);
            ColKind::W(s.dt(b))
        };
        let row = |s: &mut Build| {
            let b = s.ap_dt(ff);
            approx(s.dt(b))
        };
        self.ap_dt(ff); // the product's rounding rows
        let (x, zz) = (hidden(self), hidden(self));
        let r = row(self);
        self.push(vec![ff, t], None, vec![r], vec![x.clone(), zz.clone(), ColKind::One], vec![(A, 0, vec![1]), (B, 0, vec![2]), (C, 0, vec![0])]);
        // Erf: columns 0 z, 1 z2, 2 z3, 3 b, 4 tau, 5 s, 6 tau_c, 7 r, 8..=14 the exponential, 15 pi, 16 sigma,
        // 17 one. Rows 0..=4 z2, z3, tau, s, r; 5..=11 the exponential; 12 sigma; exact 13 b, 14 tau_c, 15 pi.
        let mut cols = vec![zz];
        cols.extend((0..16).map(|_| hidden(self)));
        let sigma = cols[16].clone();
        cols.push(ColKind::One);
        let mut rows: Vec<RowKind> = (0..13).map(|_| row(self)).collect();
        for _ in 0..3 {
            let b = self.ex_dt(ff);
            rows.push(exact(self.dt(b)));
        }
        let mut l = exponential(5, 6, [8, 9, 10, 11, 12, 13, 14], 17);
        l.extend([(A, 0, vec![0]), (B, 0, vec![0]), (C, 0, vec![1])]);
        l.extend([(A, 1, vec![1]), (B, 1, vec![0]), (C, 1, vec![2])]);
        l.extend([(A, 2, vec![3, 17]), (B, 2, vec![0, 2]), (C, 2, vec![4])]);
        l.extend([(A, 3, vec![5]), (B, 3, vec![5]), (C, 3, vec![4])]);
        l.extend([(A, 4, vec![7]), (B, 4, vec![7]), (C, 4, vec![4, 6, 17])]);
        l.extend([(A, 12, vec![16]), (B, 12, vec![14, 17]), (C, 12, vec![3, 14, 15])]);
        l.extend([(A, 13, vec![3]), (B, 13, vec![3, 17])]);
        l.extend([(A, 14, vec![6, 17]), (B, 14, vec![4, 6])]);
        l.extend([(A, 15, vec![3]), (B, 15, vec![14]), (C, 15, vec![15])]);
        self.push(vec![ff, t], None, rows, cols, l);
        let (g, r) = (hidden(self), row(self));
        self.push(vec![ff, t], None, vec![r], vec![x, sigma, g], vec![(A, 0, vec![0]), (B, 0, vec![1]), (C, 0, vec![2])]);
    }

    /// A product block with a rounded output on the residual stream.
    fn projection(&mut self) {
        self.ap_dt(self.z.d);
        let b = self.w_dt(self.z.d);
        self.residual.push(b);
    }
}

fn gpt2(z: &Sizes) -> Gpt2 {
    let (d, ff, v) = (z.d, z.ff, z.vocab);
    assert!(z.t >= 2 && 1 <= z.n_dec && z.n_dec <= z.t);
    let r = || Ranges(0);
    let mut b = Build { z: *z, mu: ceil_log2(z.t), w: r(), th: r(), ap: r(), ex: r(), seed: Rng(0x243f6a8885a308d3), ts: vec![], wpe: 0, residual: vec![] };
    // Θ in the order of the model's parameters.
    b.th.take(v * d, 0);
    b.wpe = b.th.take(z.t.max(1024) * d, 0);
    b.projection(); // the embedding
    for _ in 0..z.layers {
        b.layer_norm(0, z.t);
        b.th.take(3 * d * d + 3 * d, 0);
        for _ in 0..3 {
            b.w_dt(d); // Q, K, V
            b.ap_dt(d);
        }
        b.softmax();
        b.w_dt(d); // A·V
        b.ap_dt(d);
        b.th.take(d * d + d, 0);
        b.projection();
        b.layer_norm(0, z.t);
        b.th.take(ff * d + ff, 0);
        b.gelu();
        b.th.take(ff * d + d, 0);
        b.projection();
    }
    b.layer_norm(z.t - z.n_dec, z.n_dec);
    // The logits (decision-major slots), the selected logits and the margin values.
    let (slot, own) = (ceil_log2(v), ceil_log2(z.n_dec));
    b.w.take(((z.n_dec - 1) << slot) + v, slot);
    b.w.take(z.n_dec, 0);
    b.w.take(v << own, own);
    b.ap.take(z.n_dec * v + z.n_dec, 0);
    b.ex.take(z.n_dec * v, 0);
    Gpt2 { ts: b.ts, m: b.ap.0, m_ex: b.ex.0, n_w: b.w.0, n_theta: b.th.0 }
}

impl Gpt2 {
    /// The cubes: `Θ` and `W` at the first aligned positions after `publics` columns; and `s`.
    fn layout(&self, publics: u64) -> (Layout, usize) {
        let l = Layout::first_fit(publics, (ceil_log2(self.n_theta) as usize, self.n_theta), (ceil_log2(self.n_w) as usize, self.n_w));
        (l, ceil_log2(self.m.max(self.m_ex)) as usize)
    }

    /// The nonzeros of the expansion, `Σ |I_rc|`, in `A + B + C` and in the exact matrices.
    fn nonzeros(&self) -> (u64, u64) {
        let mut out = (0, 0);
        for t in &self.ts {
            for e in &t.entries {
                let n = index_count(t, e.row, e.col);
                match t.rows[e.row].class {
                    Class::Approx => out.0 += n,
                    Class::Exact => out.1 += n,
                }
            }
        }
        out
    }
}

fn address(c: &ColKind) -> Option<&Address> {
    match c {
        ColKind::W(a) | ColKind::Theta(a) => Some(a),
        ColKind::One => None,
    }
}

/// `|I_rc|` from the extents.
fn index_count(t: &Template, r: usize, c: usize) -> u64 {
    let d = Direct { t, delta: Delta::new() };
    let mut cs = d.coords(&t.rows[r].addr);
    cs.extend(address(&t.cols[c]).iter().flat_map(|a| d.coords(a)));
    cs.sort_unstable();
    cs.dedup();
    let ax = t.axes.len();
    let both = cs.contains(&ax) && cs.contains(&(ax + 1));
    let free: u64 = cs.iter().filter(|c| **c < ax || !both).map(|c| d.extent(*c)).product();
    if both { free * rule(&t.pair.unwrap()).count().unwrap() as u64 } else { free }
}

/// The group of a pair in the table of multiplications that `gpt2_at_1024_positions_costs_the_expected_count` prints.
fn group(t: &Template, r: usize, c: usize) -> &'static str {
    let (row, col) = (&t.rows[r].addr, address(&t.cols[c]));
    let pk = |a: &Address| a.form == Form::Packed;
    if t.pair.is_none() {
        return if col.is_some_and(|c| !c.strided.is_empty()) { "2 LayerNorm reading wpe" } else { "1 token gadgets, digits only" };
    }
    match (pk(row), col.map(pk)) {
        (true, Some(true)) => "3 attention, entry and entry",
        (true, None) => "4 attention, entry and constant",
        (false, Some(false) | None) => "6 attention, query only",
        _ => "5 attention, entry and query (pieces)",
    }
}

#[test]
fn small_gpt2_shapes_are_their_expansions() {
    let m = mont();
    let mut rng = Rng(0x13198a2e03707344);
    let mut total = 0;
    for (t, n_dec) in [(2, 1), (2, 2), (3, 2), (4, 1), (4, 3), (5, 5), (6, 3), (8, 3), (8, 4), (8, 8)] {
        for inner in INNERS {
            let z = Sizes { t, n_dec, layers: 2, heads: 3, d: 5, ff: 7, vocab: 11, inner };
            let g = gpt2(&z);
            let (l, s) = g.layout(9);
            let mut e = expand(&l, &g.ts);
            // docs/PROTOCOL.md §3.11: no two local entries on one position, every row and column in its range.
            for (k, e) in e.iter_mut().enumerate() {
                total += e.len();
                e.sort_unstable();
                assert!(e.windows(2).all(|w| (w[0].0, w[0].1) != (w[1].0, w[1].1)), "{z:?}: two entries on one position");
                assert!(e.iter().all(|x| (x.0 as u64) < if k < 3 { g.m } else { g.m_ex }));
            }
            let count = |e: &[Vec<(u32, u32, i128)>]| e.iter().map(|x| x.len() as u64).sum::<u64>();
            assert_eq!((count(&e[..3]), count(&e[3..])), g.nonzeros());
            let inst = explicit(l, g.m as usize, g.m_ex as usize, 10, e);
            assert_eq!(inst.s, s);
            let (alpha, beta) = (rng.fes(&m, s), rng.fes(&m, l.k));
            let want = eval_matrices(&m, &inst, &alpha, &beta);
            assert!(want.iter().all(|x| *x != m.zero()));
            for heads in [true, false] {
                assert_eq!(eval_counted(&m, &l, 10, &g.ts, &alpha, &beta, heads).unwrap().0, want, "{z:?}, shortcut {heads}");
            }
        }
    }
    eprintln!("GPT-2's templates at 20 small shapes: {total} explicit entries, the six values equal verifier::eval_matrices");
}

/// The size of the description, and the count and the time of one evaluation, at 512 + 512.
#[test]
fn gpt2_at_1024_positions_costs_the_expected_count() {
    // docs/PROTOCOL.md §3.10: the expansion's nonzeros, with n_dec = T/2.
    for t in [2u64, 32, 64, 128, 1024] {
        assert_eq!(gpt2(&Sizes::gpt2(t, t / 2)).nonzeros(), (3672 * t * t + 3_178_379 * t, 504 * t * t + 369_432 * t), "T = {t}");
    }
    let g = gpt2(&Sizes::gpt2(1024, 512));
    let n = |f: fn(&Template) -> usize| g.ts.iter().map(f).sum::<usize>();
    assert_eq!((g.ts.len(), n(|t| t.rows.len()), n(|t| t.cols.len()), n(|t| t.entries.len())), (98, 584, 1118, 2754));
    // docs/PROTOCOL.md §3.10: the rows, with the rounding and margin rows.
    assert_eq!((g.m, g.m_ex), (1_596_904_448, 290_267_648));
    let (l, s) = g.layout(1 << 20);
    assert_eq!((s, l.k, l.w.k, l.theta.k), (31, 32, 31, 27));

    let m = mont();
    let mut rng = Rng(0xa4093822299f31d0);
    let (alpha, beta) = (rng.fes(&m, s), rng.fes(&m, l.k));
    // Pair by pair, without the shortcut for heads: the reference evaluator enumerates them.
    let mut by_group = BTreeMap::<&str, (usize, u64, u64)>::new();
    for t in &g.ts {
        let mut pairs: Vec<(usize, usize)> = t.entries.iter().map(|e| (e.row, e.col)).collect();
        pairs.sort_unstable();
        pairs.dedup();
        for (r, c) in pairs {
            let k = if matches!(t.cols[c], ColKind::Theta(_)) { l.theta.k } else { l.w.k };
            let (_, muls) = closed(&m, t, &t.rows[r].addr, &alpha, address(&t.cols[c]).map(|a| (a, &beta[..k])), false).unwrap();
            let e = by_group.entry(group(t, r, c)).or_default();
            let local = t.entries.iter().filter(|e| (e.row, e.col) == (r, c)).count() as u64;
            *e = (e.0 + 1, e.1 + local * index_count(t, r, c), e.2 + muls);
        }
    }
    eprintln!("GPT-2 at T = 1024: n_w^used = {}, n_θ^used = {}", g.n_w, g.n_theta);
    eprintln!("  {:42} {:>6} {:>15} {:>13}", "group", "pairs", "nonzeros", "mult.");
    for (k, (pairs, nz, muls)) in &by_group {
        eprintln!("  {k:42} {pairs:6} {nz:15} {muls:13}");
    }
    assert_eq!(by_group.values().map(|x| x.0).collect::<Vec<_>>(), [1645, 25, 348, 84, 72, 36]);
    let muls: u64 = by_group.values().map(|x| x.2).sum();
    let (off, c_off) = eval_counted(&m, &l, 43, &g.ts, &alpha, &beta, false).unwrap();
    let (on, c_on) = eval_counted(&m, &l, 43, &g.ts, &alpha, &beta, true).unwrap();
    assert_eq!(on, off);
    eprintln!("  all pairs {muls}; with the local entries and selectors {c_off}; with the shortcut for heads {c_on}; expected 149854258");
    // `shift_diag` keeps the printed code's form, which also multiplies by the constants χ(0, ·) past the
    // end of the shorter point. Without those products the count is 148.7 million.
    assert!((149_854_258..180_000_000).contains(&muls), "{muls}");
    // 2,754 local entries, 3 selectors, 18 products to join them.
    assert_eq!(c_off, muls + 2754 + 3 + 18);
    assert!(c_on < c_off);
    for threads in [1, rayon::current_num_threads()] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let t0 = std::time::Instant::now();
        let v = pool.install(|| eval_templates(&m, &l, 43, &g.ts, &alpha, &beta)).unwrap();
        assert_eq!(v, on);
        eprintln!("  one evaluation, {threads} threads: {:.3} s", t0.elapsed().as_secs_f64());
    }
}

// ----------------------------------------------------------------------------------------- test 7

#[test]
fn a_violated_precondition_is_never_a_value() {
    use Coord::{Axis, I, J};
    let m = mont();
    let mut rng = Rng(0x082efa98ec4e6c89);
    let (u, v) = (rng.fes(&m, 5), rng.fes(&m, 3));
    let long = rng.fes(&m, 63);
    let mut np = 0;
    let mut panics = |what: &str, f: &dyn Fn(&Arith) -> Fe| {
        assert!(catch_unwind(AssertUnwindSafe(|| f(&Arith::new(&m)))).is_err(), "{what} gave a value");
        np += 1;
    };
    panics("eq_int past 2^w", &|a| eq_int(a, &u, 32));
    panics("eq_int at u64::MAX", &|a| eq_int(a, &u, u64::MAX));
    panics("eq_int of width 0 at 1", &|a| eq_int(a, &[], 1));
    panics("eq_int of width 63", &|a| eq_int(a, &long, 0));
    panics("prefix past 2^w", &|a| prefix(a, &u, 33));
    panics("prefix of width 63", &|a| prefix(a, &long, 0));
    panics("interval past 2^w", &|a| interval(a, &u, 30, 3));
    panics("interval that wraps", &|a| interval(a, &u, u64::MAX, 2));
    panics("interval of one past 2^w", &|a| interval(a, &u, 32, 1));
    panics("empty interval from past 2^w", &|a| interval(a, &u, 33, 0));
    panics("shift_diag, the first index past 2^w", &|a| shift_diag(a, &u, &v, 30, 0, 3));
    panics("shift_diag, the second index past 2^w", &|a| shift_diag(a, &u, &v, 0, 6, 3));
    panics("shift_diag that wraps", &|a| shift_diag(a, &u, &v, u64::MAX, 0, 1));
    panics("shift_diag that wraps, second", &|a| shift_diag(a, &u, &v, 0, u64::MAX, 1));
    panics("shift_diag, too long", &|a| shift_diag(a, &u, &v, 0, 0, u64::MAX));
    panics("shift_diag, empty, past 2^w", &|a| shift_diag(a, &u, &v, 33, 0, 0));
    panics("diag of one past 2^w", &|a| diag(a, &u, &v, 32, 0, 1));
    panics("diag of one past 2^w, second", &|a| diag(a, &u, &v, 0, 8, 1));

    // Descriptions: each error next to its honest twin.
    let pair = Pair { r: 4, c: 4, d: 0, inner: Inner::Row }; // |S| = 10, a_max = 1
    let l = Layout { k: 14, theta: Block { c_star: 1, k: 11, n_used: 2048 }, w: Block { c_star: 2, k: 12, n_used: 4096 }, c_one: 0 };
    let (alpha, beta) = (rng.fes(&m, 12), rng.fes(&m, 14));
    let heads = |b: u64, stride: u64| packed(b, &[(Axis(0), stride)]);
    let base = Template {
        axes: vec![3, 4],
        pair: Some(pair),
        rows: vec![approx(digits(8, &[(Axis(1), 0), (Axis(0), 2)])), exact(heads(20, 10))],
        cols: vec![ColKind::W(digits(16, &[(Axis(1), 0), (Axis(0), 2)])), ColKind::W(heads(40, 10)), ColKind::Theta(digits(0, &[(I, 0)])), ColKind::One],
        entries: vec![
            LocalEntry { mat: Mat::A, row: 0, col: 0, g: 1 },
            LocalEntry { mat: Mat::A, row: 1, col: 1, g: 1 },
            LocalEntry { mat: Mat::B, row: 1, col: 2, g: 1 },
            LocalEntry { mat: Mat::C, row: 1, col: 3, g: -1 },
        ],
    };
    let eval = |t: &Template| eval_templates(&m, &l, 10, std::slice::from_ref(t), &alpha, &beta);
    assert!(eval(&base).is_ok());
    let mut n = 0;
    let mut refused = |what: &str, f: &dyn Fn(&mut Template)| {
        let mut t = base.clone();
        f(&mut t);
        let e = eval(&t).expect_err(what);
        assert!(e.contains(what), "{e} (expected: {what})");
        assert!(eval_counted(&m, &l, 10, &[base.clone(), t], &alpha, &beta, false).unwrap_err().starts_with("template 1"));
        n += 1;
    };
    let row = |t: &mut Template, a: Address| t.rows[0].addr = a;
    // docs/PROTOCOL.md §3.12.1, §3.12.2.
    refused("the axis 1 has extent 0", &|t| t.axes[1] = 0);
    refused("is not −R < d ≤ C − 2", &|t| t.pair = Some(Pair { d: 3, ..pair }));
    refused("is not −R < d ≤ C − 2", &|t| t.pair = Some(Pair { d: -4, ..pair }));
    refused("is not −R < d ≤ C − 2", &|t| t.pair = Some(Pair { d: i64::MIN, ..pair }));
    refused("is not −R < d ≤ C − 2", &|t| t.pair = Some(Pair { r: 0, ..pair }));
    refused("is not −R < d ≤ C − 2", &|t| t.pair = Some(Pair { r: 1, c: 1, ..pair }));
    refused("more than 2^32 entries", &|t| t.pair = Some(Pair { r: u64::MAX, c: u64::MAX, ..pair }));
    refused("more than 2^32 entries", &|t| t.pair = Some(Pair { r: 1 << 20, c: 1 << 20, ..pair }));
    refused("in a template without a pair", &|t| t.pair = None);
    refused("the coordinate I in a template without a pair", &|t| {
        t.pair = None;
        t.entries.truncate(1);
        t.rows[0].addr = digits(8, &[(I, 0)]);
    });
    refused("a packed address in a template without a pair", &|t| {
        t.pair = None;
        t.entries.truncate(2);
    });
    refused("which do not exist", &|t| t.entries[0].row = 2);
    refused("which do not exist", &|t| t.entries[0].col = 4);
    refused("the axis 2 does not exist", &|t| row(t, digits(8, &[(Axis(2), 0)])));
    refused("the coordinate Axis(1) occurs twice", &|t| row(t, digits(8, &[(Axis(1), 0), (Axis(1), 2)])));
    refused("the coordinate Axis(1) occurs twice", &|t| row(t, strided(0, &[(Axis(1), 16)], &[(Axis(1), 0)])));
    refused("the coordinate Axis(0) occurs twice", &|t| row(t, strided(0, &[(Axis(0), 16), (Axis(0), 32)], &[])));
    refused("the coordinate I is strided", &|t| row(t, strided(0, &[(I, 4)], &[(Axis(1), 0)])));
    refused("the coordinate J is strided", &|t| t.rows[1].addr = packed(20, &[(J, 10)]));
    refused("has stride 0", &|t| row(t, strided(0, &[(Axis(0), 0)], &[(Axis(1), 0)])));
    refused("is not above the one before it and below 12", &|t| row(t, digits(8, &[(Axis(1), 2), (Axis(0), 0)])));
    refused("is not above the one before it and below 12", &|t| row(t, digits(8, &[(Axis(1), 0), (Axis(0), 0)])));
    refused("is not above the one before it and below 12", &|t| row(t, digits(8, &[(Axis(1), 0), (Axis(0), 12)])));
    refused("is not above the one before it and below 12", &|t| row(t, digits(8, &[(Axis(1), 0), (Axis(0), u32::MAX)])));
    // docs/PROTOCOL.md §3.11 "No carry", digits mode.
    refused("carries", &|t| row(t, digits(9, &[(Axis(1), 0), (Axis(0), 2)])));
    refused("carries", &|t| row(t, digits(4096 - 8, &[(Axis(1), 0), (Axis(0), 2)])));
    refused("carries", &|t| row(t, digits(8, &[(Axis(1), 0), (Axis(0), 1)])));
    refused("carries", &|t| row(t, strided(8, &[(Axis(1), 1)], &[(I, 0), (Axis(0), 2)])));
    refused("carries", &|t| row(t, strided(4096 - 16, &[(Axis(1), 4)], &[(Axis(0), 2)])));
    refused("is not below 2^12", &|t| row(t, digits(4096, &[])));
    refused("is not below 2^12", &|t| row(t, digits(u64::MAX, &[(Axis(1), 0), (Axis(0), 2)])));
    refused("is not below 2^12", &|t| row(t, strided(8, &[(Axis(0), 1 << 62)], &[(Axis(1), 0)])));
    refused("an address passes 2^64", &|t| row(t, strided(8, &[(Axis(0), u64::MAX)], &[(Axis(1), 0)])));
    // Packed mode, with and without the shortcut for heads.
    refused("is not a multiple of 2^a_max = 2^1", &|t| t.rows[1].addr.base = 21);
    refused("is not a multiple of 2^a_max = 2^1", &|t| t.rows[1].addr = heads(20, 11));
    refused("is not a multiple of 2^a_max = 2^1", &|t| t.cols[1] = ColKind::W(heads(41, 10)));
    refused("reaches past 2^12", &|t| t.rows[1].addr.base = 4096 - 28);
    refused("reaches past 2^12", &|t| t.cols[1] = ColKind::W(heads(4096 - 28, 10)));
    refused("reaches past 2^12", &|t| t.rows[1].addr.base = u64::MAX - 1);
    // T = 6: |S| = 21 is odd and a_max = 2. Heads at stride |S| have unaligned bases.
    let six = |t: &mut Template, stride: u64| {
        t.pair = Some(Pair { r: 6, c: 6, d: 0, inner: Inner::Row });
        t.rows[1].addr = heads(20, stride);
        t.cols[1] = ColKind::W(heads(40, stride));
    };
    refused("is not a multiple of 2^a_max", &|t| six(t, 21));
    // Each of the two pairs that the shortcut takes, alone: above, another pair's error would hide theirs.
    for k in [1, 3] {
        for on in [true, false] {
            let mut t = base.clone();
            six(&mut t, 21);
            t.entries = vec![t.entries[k]];
            assert!(eval_counted(&m, &l, 10, &[t], &alpha, &beta, on).unwrap_err().contains("is not a multiple of 2^a_max"));
        }
    }
    let mut twin = base.clone();
    six(&mut twin, 24);
    assert!(eval(&twin).is_ok());
    // Points that are not the cubes'.
    let short = |a: usize, b: usize| eval_templates(&m, &l, 10, std::slice::from_ref(&base), &alpha[..a], &beta[..b]);
    assert!(short(12, 14).is_ok());
    assert!(short(5, 14).unwrap_err().contains("2^5"), "a row cube too small for the rows");
    assert!(short(12, 13).unwrap_err().contains("the point β has 13 entries"));
    let longer = [&beta[..], &alpha[..1]].concat();
    assert!(eval_templates(&m, &l, 10, std::slice::from_ref(&base), &alpha, &longer).unwrap_err().contains("the point β has 15 entries"));
    eprintln!("preconditions: {np} panics, {n} refused descriptions with their honest twin");
}
