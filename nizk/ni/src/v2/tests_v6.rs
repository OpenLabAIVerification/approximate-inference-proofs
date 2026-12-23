//! Tests of the margin block (docs/PROTOCOL.md §3.7, §4.7.4).
//!
//! - The verifier's closed form (docs/PROTOCOL.md §4.7.4) against the sum over
//!   every row and entry, on random shapes: `n_dec` and `V` that are not powers of two, each of
//!   the three pieces with either inner index, `u` in several pieces.
//! - The prover's side against the verifier's: the rows over `F_q`, and the entries of the second
//!   sum-check's column table (reference loop and `fast::sc2_table`), whose multilinear extension
//!   at `β` is the closed form.
//! - Seven margin tests on the hand-built instance with a margin block added (two decisions,
//!   three tokens): honest, wrong token (with a control: without the margin block the statement does not bind the reply),
//!   boundary, selection, exactness, binding, parameters.
//! - An instance without a margin block has the nine digest items.

use bitz::typed::{self, Oracle};
use ff::{FieldElem as Fe, FieldMont};
use transcript::Transcript;

use super::fast;
use super::instance::*;
use super::margin::{self, MarginBlock};
use super::oracle::ThetaOracle;
use super::place::*;
use super::prod::*;
use super::prover::{CoreOutput, Knobs, prove_core};
use super::sumcheck::eq_prefix;
use super::tamper;
use super::tests_v3::{Opts, toy3};
use super::verifier::{eval_matrices, gamma_comb, verify};
use crate::Timings;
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
    fn fe(&mut self, m: &FieldMont) -> Fe {
        m.to_mont(((self.next() as u128) << 64 | self.next() as u128) % m.modulus())
    }
    fn fes(&mut self, m: &FieldMont, n: usize) -> Vec<Fe> {
        (0..n).map(|_| self.fe(m)).collect()
    }
}

fn mont() -> FieldMont {
    FieldMont::new(Transcript::new(b"q", &[9; 32]).challenge_prime_p("q"))
}

fn ceil_log2(x: u64) -> u32 {
    typed::ceil_log2(x as u128) as u32
}

/// The hand-built instance with a margin block: two decisions, three tokens.
pub(super) struct ToyM {
    pub(super) inst: Instance,
    pub(super) st: Statement,
    pub(super) f: Vec<i128>,
    pub(super) t: Vec<i128>,
}

impl ToyM {
    fn mb(&self) -> &MarginBlock {
        self.inst.margin.as_ref().unwrap()
    }
    fn half(&self) -> i128 {
        1i128 << (self.inst.par.b_w - 1)
    }
    fn z(&self, p: u64, k: u64) -> i128 {
        self.f[self.mb().logits.pos(p, k) as usize]
    }
    /// Recompute every margin value from `u`, the logits and the reply, as the executor does:
    /// `v = u − z − T·[k ≠ y] − R_w`; a value below the width is committed as `−R_w` (the prover
    /// of margin test 2). Returns the number of values that were below the width.
    fn refill_v(&mut self) -> u64 {
        let mb = self.mb().clone();
        let (t_x, half) = (mb.t_units(&self.inst), self.half());
        let mut clamped = 0;
        for p in 0..mb.n_dec {
            let u = self.f[mb.pos_u(p) as usize];
            for k in 0..mb.v {
                let mut v = u - self.z(p, k) - if k != self.st.reply_ids[p as usize] { t_x } else { 0 } - half;
                if v < -half {
                    v = -half;
                    clamped += 1;
                }
                self.f[mb.vals.pos(p, k) as usize] = v;
            }
        }
        clamped
    }
    /// Claim token `tok` at decision `p`: the reply, `u_p = z_{p,tok}` and the margin values.
    fn claim(&mut self, p: u64, tok: u64) -> u64 {
        self.st.reply_ids[p as usize] = tok;
        let (pu, z) = (self.mb().pos_u(p) as usize, self.z(p, tok));
        self.f[pu] = z;
        self.refill_v()
    }
}

fn opts(a6: bool) -> Opts {
    let mut o = Opts::default();
    o.a6_rows = a6;
    o
}

/// The hand-built instance with the margin block of docs/PROTOCOL.md §3.7: the logits are the selected-logit
/// block's left factor read as `2 × 3`, `u` its rounding output; the margin values are six new
/// positions of `W` (token-minor, after every other value), the margin rows six new rows of the
/// exact structure (token-minor, after the explicit ones), `c_R` the public column 4. `T` is half
/// the smallest committed margin, on the grid `1/D_c`.
pub(super) fn toy_margin(a6: bool) -> ToyM {
    let base = toy3(opts(a6));
    let bi = &base.inst;
    let sel = 3usize;
    let Factor::Committed { place: lf, .. } = &bi.prod[sel].left else { panic!() };
    let logits = Piece { i0: 0, i1: 2, j0: 0, j1: 3, inner: Inner::Col, a: lf.pieces[0].a, base: lf.pieces[0].base };
    let u = bi.round[sel].out.clone();
    let n_old = bi.layout.w.n_used;
    let vals = Piece::whole(2, 3, Inner::Row, 1, n_old.div_ceil(2));
    let mut layout = bi.layout;
    layout.w.n_used = vals.end_u128().unwrap() as u64;
    let rows = Piece::whole(2, 3, Inner::Row, 1, (bi.m_ex() as u64).div_ceil(2));
    let m_ex = rows.end_u128().unwrap() as usize;
    let grow = |c: &Csr| {
        let mut c = c.clone();
        c.row_ptr.resize(m_ex + 1, *c.row_ptr.last().unwrap());
        c.rows = m_ex;
        c
    };
    let exact = Structure { a: grow(&bi.exact.a), b: grow(&bi.exact.b), c: grow(&bi.exact.c) };
    let mut pubsegs = bi.pubsegs.clone();
    let c_r = 4u64;
    pubsegs.push(PubSegment { kind: PubKind::Range, name: "R_w".into(), col0: c_r, len: 1 });
    let mut inst = Instance::from_parts(bi.par.clone(), layout, pubsegs, bi.approx.clone(), exact, bi.theta.clone()).unwrap().with_products(bi.prod.clone(), bi.round.clone());
    inst.prompt_ids = bi.prompt_ids.clone();
    inst.reply_len = bi.reply_len;
    inst.in_values = bi.in_values.clone();
    inst.in_values.push(None);
    // T: half the smallest committed margin of the honest reply, rounded down to the grid 1/D_c.
    let g = inst.par.grids;
    assert!(g.f_x >= g.f_c);
    let mut f = base.f.clone();
    f.resize(layout.w.n_used as usize, 0);
    let mut min_margin = i128::MAX;
    for p in 0..2u64 {
        let y = base.st.reply_ids[p as usize];
        for k in 0..3u64 {
            if k != y {
                min_margin = min_margin.min(f[logits.pos(p, y) as usize] - f[logits.pos(p, k) as usize]);
            }
        }
    }
    let a_t = (min_margin >> (g.f_x - g.f_c)) / 2;
    assert!(a_t >= 1, "the hand-built logits have a margin below 2/D_c");
    inst.margin = Some(MarginBlock { n_dec: 2, v: 3, p: sel, a_t, rows, logits, u, vals, c_r });
    let mut st = base.st.clone();
    st.public.push(margin::r_w_numerator(&inst));
    let mut t = ToyM { inst, st, f, t: base.t.clone() };
    assert_eq!(t.refill_v(), 0, "the honest reply clears T");
    t
}

fn mbm(i: &mut Instance) -> &mut MarginBlock {
    i.margin.as_mut().unwrap()
}

fn run(t: &ToyM, knobs: &Knobs) -> Result<CoreOutput, String> {
    let theta = ThetaOracle::memory(&t.inst.theta.params, t.t.clone()).unwrap();
    prove_core(&t.inst, &t.st, &t.f, &theta, knobs, &mut Timings::default())
}

fn no_abort() -> Knobs {
    Knobs { no_exact_abort: true, ..Knobs::default() }
}

/// The verifier must reject, and by the zero-check (the first sum-check's final check), not by
/// the ε check or a refusal before the transcript.
fn rejected_by_the_zero_check(t: &ToyM, what: &str) {
    let o = run(t, &no_abort()).unwrap_or_else(|e| panic!("{what}: the test prover could not prove: {e}"));
    assert!(o.exact_nonzero.0 > 0, "{what}: no exact row is nonzero");
    assert!(t.inst.eps_ok(&o.true_s), "{what}: ‖E‖₂ is above ε, the ε check would reject first");
    let e = verify(&t.inst, &t.st, &o.proof).expect_err(what);
    assert!(e.contains("sum-check 1"), "{what}: rejected, but not by the zero-check: {e}");
}

/// A random one-piece placement of an `rows × cols` matrix: either inner index, `a` exact or one
/// more, a random base. Returns the piece and one past its last position.
fn random_piece(rng: &mut Rng, rows: u64, cols: u64) -> (Piece, u64) {
    let inner = if rng.below(2) == 0 { Inner::Row } else { Inner::Col };
    let inn = if inner == Inner::Row { rows } else { cols };
    let a = ceil_log2(inn) + rng.below(2) as u32;
    let p = Piece::whole(rows, cols, inner, a, rng.below(6));
    // The end of the piece's aligned span (its cube must hold the whole low index, a bits).
    (p, (p.base + p.inner_outer().1) << a)
}

/// The closed form (docs/PROTOCOL.md §4.7.4) against the sum over every row and entry. The three pieces
/// have different `a` and either inner index; `u` is placed in one or several pieces; `n_dec` and
/// `V` are mostly not powers of two; `c_one`, `c_R`, the witness block and the challenge points are
/// random.
#[test]
fn the_closed_form_of_the_margin_block_is_the_sum_over_every_row() {
    let m = mont();
    let mut rng = Rng(0x243f6a8885a308d3);
    let base = toy_margin(false);
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    let cases = 600;
    for case in 0..cases {
        let (n_dec, v) = (1 + rng.below(6), 2 + rng.below(8));
        let (rows, row_end) = random_piece(&mut rng, n_dec, v);
        let (logits, l_end) = random_piece(&mut rng, n_dec, v);
        let (vals, v_end) = random_piece(&mut rng, n_dec, v);
        // u: 1 × n_dec, in one piece or one piece per decision, after the other two.
        let ub = l_end.max(v_end) + rng.below(4);
        let u = if rng.below(2) == 0 {
            Placement::one(Piece::whole(1, n_dec, Inner::Row, 0, ub))
        } else {
            Placement::new((0..n_dec).map(|p| Piece { i0: 0, i1: 1, j0: p, j1: p + 1, inner: Inner::Col, a: 1, base: ub.div_ceil(2) + n_dec - 1 - p }).collect())
        };
        let w_end = u.pieces.iter().map(|q| (q.base + q.inner_outer().1) << q.a).max().unwrap().max(l_end).max(v_end);
        let k_w = ceil_log2(w_end.max(2)) as usize + rng.below(2) as usize;
        let k = k_w + 1 + rng.below(3) as usize;
        let c_star = 1 + rng.below((1u64 << (k - k_w)) - 1);
        let s = ceil_log2(row_end.max(2)) as usize + rng.below(2) as usize;
        let mut inst = base.inst.clone();
        inst.layout = Layout { k, theta: inst.layout.theta, w: Block { c_star, k: k_w, n_used: w_end }, c_one: rng.below(1 << k_w) };
        let c_r = (inst.layout.c_one + 1 + rng.below((1 << k_w) - 1)) % (1 << k_w);
        let a_t = 1 + rng.below(1 << 40) as i128;
        let mb = MarginBlock { n_dec, v, p: 0, a_t, rows, logits, u, vals, c_r };
        let y: Vec<u64> = (0..n_dec).map(|_| rng.below(v)).collect();
        let (alpha, beta) = (rng.fes(&m, s), rng.fes(&m, k));
        assert_eq!(mb.eval(&m, &inst, &y, &alpha, &beta), mb.eval_naive(&m, &inst, &y, &alpha, &beta), "case {case}: {mb:?}");
        for (name, q) in [("rows", &mb.rows), ("logits", &mb.logits), ("values", &mb.vals)] {
            *seen.entry(format!("{name}: inner = {}", q.inner.name())).or_default() += 1;
        }
        *seen.entry(if mb.u.pieces.len() > 1 { "u in several pieces" } else { "u in one piece" }.into()).or_default() += 1;
        if !n_dec.is_power_of_two() && !v.is_power_of_two() {
            *seen.entry("n_dec and V not powers of two".into()).or_default() += 1;
        }
        if mb.rows.a != mb.logits.a || mb.logits.a != mb.vals.a {
            *seen.entry("pieces with different a".into()).or_default() += 1;
        }
        // The row index is recovered from a row.
        for p in 0..n_dec {
            for kk in 0..v {
                assert_eq!(mb.row_of(mb.rows.pos(p, kk)), Some((p, kk)));
            }
        }
    }
    for (k, n) in &seen {
        assert!(*n >= 50, "case not covered enough: {k} ({seen:?})");
    }
    assert_eq!(seen.len(), 10, "{seen:?}");
    eprintln!("M-§4 / Lemma 9.1: closed form = brute force on {cases} random shapes; coverage {seen:?}");
}

/// The prover's side agrees with the verifier's. On the hand-built instance (both forms): every
/// margin row of the honest witness has `g_A·g_B − g_C = 0` over `F_q`; the block's entries of the
/// column table have the closed form as their multilinear extension at `β`; and `fast::sc2_table`
/// holds the dense reference table (the six matrices, the rounding blocks, the margin block).
#[test]
fn the_margin_rows_of_the_prover_are_the_verifiers() {
    let m = mont();
    let mut rng = Rng(0x13198a2e03707344);
    for a6 in [false, true] {
        let t = toy_margin(a6);
        let (inst, mb) = (&t.inst, t.mb());
        let ids = token_list(&t.st.prompt_ids, &t.st.reply_ids);
        let y = mb.reply(inst, &ids).unwrap();
        assert_eq!(y, t.st.reply_ids);
        let rf = mb.rows_field(&m, inst, &y, &t.f);
        assert_eq!(rf.len(), 6);
        assert!(rf.iter().all(|(_, ga, gc)| ga == gc), "an honest margin row with g_A·1 ≠ g_C");
        assert_eq!(mb.nonzero_rows(inst, &y, &t.f, 16).0, 0);
        assert!(mb.zero_flags(inst, &y, &t.f).iter().all(|(_, z)| *z));
        for c in [1usize, 2, 3, 5] {
            let (alpha, beta) = (rng.fes(&m, inst.s), rng.fes(&m, inst.layout.k));
            let gamma = rng.fe(&m);
            let ea = eq_prefix(&m, &alpha, inst.m().max(inst.m_ex()));
            // The block's entries alone: their extension at β is γ³·Ã + γ⁴·B̃ + γ⁵·C̃ of the closed form.
            let mut only = vec![m.zero(); inst.col_span];
            mb.add_to(&m, inst, &y, &ea, gamma, |col, v| only[col as usize] = m.add(only[col as usize], v));
            let ext = only.iter().enumerate().fold(m.zero(), |s, (col, v)| m.add(s, m.mul(*v, eq_at(&m, &beta, col as u64))));
            let r = mb.eval(&m, inst, &y, &alpha, &beta);
            let z = m.zero();
            assert_eq!(ext, gamma_comb(&m, gamma, &[z, z, z, r[0], r[1], r[2]]), "the table's margin entries at β");
            // The whole table: the dense reference loop against the live segments.
            let dc_inv = m.inv(crate::field::pow2(&m, inst.par.grids.f_c));
            let mut dense = vec![m.zero(); inst.col_span];
            let mut coef = dc_inv;
            for mat in inst.matrices() {
                for r in 0..mat.rows {
                    let (cols, vals) = mat.row(r);
                    for (col, a) in cols.iter().zip(vals) {
                        dense[*col as usize] = m.add(dense[*col as usize], m.mul(m.mul(ea[r], coef), m.from_i128(*a)));
                    }
                }
                coef = m.mul(coef, gamma);
            }
            add_rounding_to_table(&m, inst, &ea, gamma, &mut dense);
            mb.add_to(&m, inst, &y, &ea, gamma, |col, v| dense[col as usize] = m.add(dense[col as usize], v));
            let st = fast::sc2_table(&m, inst, Some(&y), &ea, gamma, c);
            let w = 1usize << c;
            let mut live = vec![false; st.nseg];
            for (i, &s) in st.live.iter().enumerate() {
                live[s] = true;
                for x in 0..w {
                    assert_eq!(st.tl[i * w + x], dense.get(s * w + x).copied().unwrap_or(m.zero()), "segment {s}, entry {x}, c = {c}");
                }
            }
            for (s, l) in live.iter().enumerate() {
                assert!(*l || dense.iter().skip(s * w).take(w).all(|v| *v == m.zero()), "a dead segment {s} with a nonzero entry");
            }
            // And the table's extension at β is Σ γ^i·M̃_i(α, β) with the closed form included.
            let mut u = eval_matrices(&m, inst, &alpha, &beta);
            assert_eq!(u, fast::eval_matrices(&m, inst, &alpha, &beta));
            for i in 0..3 {
                u[3 + i] = m.add(u[3 + i], r[i]);
            }
            let ext = dense.iter().enumerate().fold(m.zero(), |s, (col, v)| m.add(s, m.mul(*v, eq_at(&m, &beta, col as u64))));
            assert_eq!(ext, gamma_comb(&m, gamma, &u));
        }
    }
}

/// Margin test 1. An honest reply is accepted, every margin row has residual exactly 0, and the
/// proof is the same with the hot paths and with the reference paths. The digest has item 4b; an
/// instance without a margin block has the nine items.
#[test]
fn m8_1_an_honest_reply_is_accepted_and_every_margin_row_is_zero() {
    for a6 in [false, true] {
        let t = toy_margin(a6);
        t.inst.assert_parameters().unwrap();
        t.inst.check_statement(&t.st).unwrap();
        let o = run(&t, &Knobs::default()).unwrap();
        assert_eq!(o.exact_nonzero.0, 0);
        assert!(t.inst.eps_ok(&o.true_s));
        verify(&t.inst, &t.st, &o.proof).unwrap();
        fast::set_reference(true);
        let r = run(&t, &Knobs::default()).unwrap();
        verify(&t.inst, &t.st, &r.proof).unwrap();
        fast::set_reference(false);
        assert_eq!(r.proof.to_bytes(), o.proof.to_bytes(), "the hot paths change no byte");
        // The margin rows add nothing to ‖E‖₂ (docs/PROTOCOL.md §3.7): S is the margin-free instance's.
        let base = toy3(opts(a6));
        let theta = ThetaOracle::memory(&base.inst.theta.params, base.t.clone()).unwrap();
        let ob = prove_core(&base.inst, &base.st, &base.f, &theta, &Knobs::default(), &mut Timings::default()).unwrap();
        assert_eq!(o.true_s, ob.true_s);
        // The digests: 4b after 4, and only with a margin block.
        let names: Vec<&str> = t.inst.digest_items(&t.st).iter().map(|(n, _)| *n).collect();
        assert_eq!(names, ["1 matrices", "2 public-matrix blocks", "3 product blocks", "4 rounding blocks", "4b margin block", "5 kappa", "6 layouts", "7 grids, widths, epsilon", "8 public values, token ids", "9 cm"]);
        let nb: Vec<&str> = base.inst.digest_items(&base.st).iter().map(|(n, _)| *n).collect();
        assert_eq!(nb.len(), 9);
        assert!(!nb.contains(&"4b margin block"));
        assert_ne!(t.inst.digest(&t.st), base.inst.digest(&base.st));
        // A proof with the block does not verify for the instance without it, nor the reverse.
        assert!(verify(&base.inst, &base.st, &o.proof).is_err());
        let mut drop = t.inst.clone();
        drop.margin = None;
        assert!(verify(&drop, &t.st, &o.proof).is_err(), "the block dropped, its range column kept");
    }
}

/// Margin test 2. A claimed token other than the argmax, at each decision and for each other token
/// (the runner-up and the least likely): the honest prover refuses (a margin value would be below
/// its width; committed as `−R_w`, the exactness check names the margin row); the prover that
/// commits `v = −R_w` anyway is rejected by the zero-check. **The control:** without the margin
/// block the statement does not bind the reply, so the same claim on the same instance without
/// the block passes; the block is what rejects it.
#[test]
fn m8_2_a_wrong_token_is_rejected_and_the_margin_free_control_accepts_it() {
    let honest = toy_margin(false);
    let mut cases = 0;
    for p in 0..2u64 {
        let y = honest.st.reply_ids[p as usize];
        let mut others: Vec<u64> = (0..3).filter(|k| *k != y).collect();
        others.sort_by_key(|k| std::cmp::Reverse(honest.z(p, *k))); // the runner-up, then the least likely
        for (rank, tok) in others.into_iter().enumerate() {
            let what = format!("decision {p}: the {} (token {tok}) claimed in place of the argmax {y}", if rank == 0 { "runner-up" } else { "least likely token" });
            let mut t = toy_margin(false);
            let clamped = t.claim(p, tok);
            assert!(clamped >= 1, "{what}: no margin value below the width");
            // The honest prover refuses: the exactness check names a margin row of this decision.
            let e = run(&t, &Knobs::default()).err().unwrap_or_else(|| panic!("{what}: the honest prover proved it"));
            assert!(e.contains("exactness") && e.contains(&format!("the margin row of decision {p}")), "{what}: {e}");
            // v = −R_w committed anyway: rejected by the zero-check.
            rejected_by_the_zero_check(&t, &what);
            // The margin-free control: without the block the statement does not bind the reply, so the same reply and the same u pass.
            let mut c = toy3(opts(false));
            c.st.reply_ids[p as usize] = tok;
            let pu = honest.mb().pos_u(p) as usize;
            c.f[pu] = honest.z(p, tok);
            let theta = ThetaOracle::memory(&c.inst.theta.params, c.t.clone()).unwrap();
            let oc = prove_core(&c.inst, &c.st, &c.f, &theta, &Knobs::default(), &mut Timings::default()).unwrap_or_else(|e| panic!("{what}: the control's honest prover aborts: {e}"));
            verify(&c.inst, &c.st, &oc.proof).unwrap_or_else(|e| panic!("{what}: the margin-free control is rejected: {e}"));
            cases += 1;
        }
    }
    assert_eq!(cases, 4);
}

/// Margin test 3. A committed margin exactly `T` is accepted (`v = −R_w`, `f⁺ = 0`); one grid unit
/// below `T` is refused by the honest prover and, committed anyway, rejected.
#[test]
fn m8_3_a_margin_of_exactly_t_is_accepted_and_one_unit_less_is_not() {
    for p in 0..2u64 {
        let mut t = toy_margin(false);
        let mb = t.mb().clone();
        let (t_x, half) = (mb.t_units(&t.inst), t.half());
        let y = t.st.reply_ids[p as usize];
        let k = (0..3).find(|k| *k != y).unwrap();
        // The competitor's logit at z_y − T: the committed margin is exactly T.
        let zy = t.z(p, y);
        t.f[mb.logits.pos(p, k) as usize] = zy - t_x;
        assert_eq!(t.refill_v(), 0);
        assert_eq!(t.f[mb.vals.pos(p, k) as usize], -half, "v = −R_w at the boundary");
        let o = run(&t, &Knobs::default()).unwrap();
        verify(&t.inst, &t.st, &o.proof).unwrap();
        // One unit closer: the margin is T − 1/D_x.
        t.f[mb.logits.pos(p, k) as usize] = zy - t_x + 1;
        assert_eq!(t.refill_v(), 1);
        let e = run(&t, &Knobs::default()).err().expect("the honest prover must abort");
        assert!(e.contains(&format!("the margin row of decision {p}, token {k}")), "{e}");
        rejected_by_the_zero_check(&t, "a committed margin of T − 1/D_x");
    }
}

/// Margin test 4. `u_p = z_{p,y_p} − 1/D_x`: the selected-logit rounding row has a residual of one
/// unit (inside ε), and the row `(p, y_p)` would need `v` below the width. Rejected.
#[test]
fn m8_4_a_selected_logit_one_unit_low_is_rejected() {
    for p in 0..2u64 {
        let mut t = toy_margin(false);
        let pu = t.mb().pos_u(p) as usize;
        let y = t.st.reply_ids[p as usize];
        t.f[pu] -= 1;
        assert_eq!(t.refill_v(), 1, "only the row (p, y_p) is below the width");
        let e = run(&t, &Knobs::default()).err().expect("the honest prover must abort");
        assert!(e.contains(&format!("the margin row of decision {p}, token {y}")), "{e}");
        rejected_by_the_zero_check(&t, "u_p = z_{p,y_p} − 1/D_x");
    }
}

/// Margin test 5. One margin value changed by one grid unit, up or down: rejected.
#[test]
fn m8_5_a_margin_value_one_unit_off_is_rejected() {
    let mut n = 0;
    for p in 0..2u64 {
        for k in 0..3u64 {
            for d in [1i128, -1] {
                let mut t = toy_margin(false);
                let x = t.mb().vals.pos(p, k) as usize;
                if t.f[x] + d < -t.half() {
                    continue; // v_{p,y_p} = −R_w cannot go lower
                }
                t.f[x] += d;
                let e = run(&t, &Knobs::default()).err().expect("the honest prover must abort");
                assert!(e.contains(&format!("the margin row of decision {p}, token {k}")), "{e}");
                rejected_by_the_zero_check(&t, "v ± 1/D_x");
                n += 1;
            }
        }
    }
    assert_eq!(n, 10);
}

/// Margin test 6. The reply changed after `H(instance)` is fixed is rejected; so is every change of
/// `T`, `c_R`, `R_w` (through `b_w`) or a placement of the descriptor, and every tamper of the
/// proof (the full tamper sweep on an instance with a margin block).
#[test]
fn m8_6_the_reply_and_the_descriptor_are_bound() {
    let mut t = toy_margin(false);
    let o = run(&t, &Knobs::default()).unwrap();
    for p in 0..2usize {
        for tok in 0..3u64 {
            if tok != t.st.reply_ids[p] {
                let mut s = t.st.clone();
                s.reply_ids[p] = tok;
                assert!(verify(&t.inst, &s, &o.proof).is_err(), "the reply changed at decision {p}");
            }
        }
    }
    // R_w is the verifier's: a statement with another value in c_R is refused before the transcript.
    let mut s = t.st.clone();
    *s.public.last_mut().unwrap() += 1;
    let e = verify(&t.inst, &s, &o.proof).unwrap_err();
    assert!(e.contains("c_R") && e.contains("before the transcript"), "{e}");
    let bytes = o.proof.to_bytes();
    let out = tamper::sweep(&mut t.inst, &t.st, &o.proof, &bytes, &tamper::Options { stride: 1, opening_flips: 60 });
    assert_eq!(out["all_rejected"], serde_json::json!(true), "{}", out["accepted_tampers"]);
    assert_eq!(out["margin_tampers"], serde_json::json!(13));
    eprintln!("M-§8 test 6: {} named tampers ({} of the margin descriptor), {} byte flips; reasons {}", out["named_tampers"], out["margin_tampers"], out["byte_flips"], out["margin_reasons"]);
    verify(&t.inst, &t.st, &o.proof).unwrap();
}

/// Margin test 7 and the other checks of docs/PROTOCOL.md §3.11: `assert_parameters()` refuses each of these.
#[test]
fn m8_7_assert_parameters_refuses_a_bad_margin_block() {
    let t = toy_margin(false);
    let refuse = |f: &dyn Fn(&mut Instance), what: &str, needle: &str| {
        let mut i = t.inst.clone();
        f(&mut i);
        let e = i.assert_parameters().expect_err(what);
        assert!(e.contains(needle), "{what}: refused for another reason: {e}");
    };
    // Margin test 7's three.
    refuse(&|i| mbm(i).logits.base += 1, "a descriptor whose logits differ from the selected-logit block's left factor", "left factor");
    refuse(&|i| mbm(i).logits.a += 1, "the logits with another a", "left factor");
    refuse(&|i| mbm(i).a_t = (1i128 << 96) + 1, "a_T > N_X", "a_T");
    {
        // b_w > F_x + 25: the same instance at b_w = F_x + 26 (every other hypothesis still holds).
        let mut par = t.inst.par.clone();
        par.b_w = par.grids.f_x + 26;
        let mut i = Instance::from_parts(par, t.inst.layout, t.inst.pubsegs.clone(), t.inst.approx.clone(), t.inst.exact.clone(), t.inst.theta.clone()).unwrap().with_products(t.inst.prod.clone(), t.inst.round.clone());
        i.prompt_ids = t.inst.prompt_ids.clone();
        i.reply_len = t.inst.reply_len;
        i.in_values = t.inst.in_values.clone();
        let mut ok = i.clone();
        ok.pubsegs.pop();
        ok.in_values.pop();
        ok.assert_parameters().expect("without the margin block, b_w = F_x + 26 is admissible");
        i.margin = t.inst.margin.clone();
        let e = i.assert_parameters().unwrap_err();
        assert!(e.contains("b_w") && e.contains("F_x + 25"), "{e}");
    }
    // The rest of docs/PROTOCOL.md §3.11.
    refuse(&|i| mbm(i).a_t = 0, "a_T = 0", "a_T");
    refuse(&|i| mbm(i).a_t = -1, "a_T < 0", "a_T");
    refuse(&|i| mbm(i).u.pieces[0].base += 1, "u is not the block's rounding output", "rounding output");
    refuse(&|i| mbm(i).p = 0, "another block as the selected logit", "selected-logit block");
    refuse(&|i| mbm(i).n_dec = 3, "another n_dec", "selected-logit block");
    refuse(
        &|i| {
            let l = mbm(i).logits;
            mbm(i).vals = l;
        },
        "the margin values on the logits",
        "no factor reads v",
    );
    refuse(
        &|i| {
            let b = mbm(i).u.pieces[0].base.div_ceil(2);
            mbm(i).vals.base = b;
        },
        "the margin values on u",
        "margin values meet",
    );
    refuse(&|i| mbm(i).vals.base += 1 << 20, "the margin values past n_w^used", "margin values' piece");
    refuse(&|i| mbm(i).rows.base += 1, "the margin rows past m_ex", "row piece");
    refuse(&|i| mbm(i).rows.base = 0, "the margin rows on explicit exact rows", "zero rows of the explicit lists");
    refuse(&|i| mbm(i).c_r += 1, "c_R off its segment", "range");
    refuse(&|i| { i.pubsegs.pop(); i.in_values.pop(); }, "no range segment", "range");
    refuse(&|i| i.margin = None, "a range segment without a margin block", "range");
    // A row that reads a margin value, or c_R: an explicit entry there is refused.
    for (col, needle) in [(t.inst.layout.w.col(t.mb().vals.pos(1, 2)) as u32, "no other row reads them"), (t.mb().c_r as u32, "no other row reads them")] {
        refuse(
            &|i| {
                // Row 38 is the first explicit approximate row (the rows before it are rounding rows).
                let mut e: Vec<(u32, u32, i128)> = vec![(38, col, 1)];
                for r in 0..i.approx.a.rows {
                    let (c, v) = i.approx.a.row(r);
                    e.extend(c.iter().zip(v).map(|(c, v)| (r as u32, *c, *v)));
                }
                i.approx.a = Csr::from_entries(i.approx.a.rows, e).unwrap();
            },
            "an explicit entry on a margin value or on c_R",
            needle,
        );
    }
    // T not a multiple of 1/D_x: only with F_c > F_x. The hand-built instance has F_c < F_x, where
    // every a_T/D_c is one; the check is exercised on the grids alone.
    let mut i = t.inst.clone();
    i.par.grids.f_c = i.par.grids.f_x + 3;
    i.margin.as_mut().unwrap().a_t = 5;
    let e = i.margin.as_ref().unwrap().check(&i).unwrap_err();
    assert!(e.contains("multiple of 1/D_x"), "{e}");
    assert_eq!(Oracle::W, t.inst.w.oracle);
}

/// The margin check
/// pins docs/PROTOCOL.md §3.7 item 2 on the selected-logit block. Its rounding block has `g = 1` and no bias, and its
/// public one-hot reads *the reply*: the rule's `first` is `len(prompt)` and `n_dec` is the reply's
/// length.
#[test]
fn v61_the_selected_logit_block_has_g_one_no_bias_and_reads_the_reply() {
    let t = toy_margin(false);
    let sel = t.mb().p;
    t.inst.assert_parameters().expect("the hand-built instance with its margin block loads");
    assert_eq!(t.inst.round[sel].g, 1i128 << t.inst.par.grids.f_c);
    // F1: through assert_parameters(), every other check of the instance still passing.
    let refuse = |f: &dyn Fn(&mut Instance), what: &str, needle: &str| {
        let mut i = t.inst.clone();
        f(&mut i);
        let e = i.assert_parameters().expect_err(what);
        assert!(e.contains(needle), "{what}: refused for another reason: {e}");
    };
    refuse(&|i| i.round[sel].g /= 2, "g = 1/2 (F1)", "g = ");
    refuse(&|i| i.round[sel].g *= 2, "g = 2", "g = ");
    refuse(&|i| i.round[sel].g = -i.round[sel].g, "g = −1", "g = ");
    refuse(&|i| i.round[sel].bias = Some(Placement::one(Piece::whole(1, 2, Inner::Row, 0, 20))), "a bias in Θ (F1)", "a bias");
    // F2: the margin check itself. The toy's lookup reads the prompt only, so through
    // assert_parameters() the covering check of docs/PROTOCOL.md §3.11 would refuse these first; in GPT-2
    // the lookup reads every fed id and the covering check passes (the GPT-2 instances of
    // v6_variants.py bad go through the full loader).
    let check = |f: &dyn Fn(&mut Instance), what: &str, needle: &str| {
        let mut i = t.inst.clone();
        f(&mut i);
        let e = i.margin.as_ref().unwrap().check(&i).expect_err(what);
        assert!(e.contains(needle), "{what}: refused for another reason: {e}");
    };
    let set_first = |i: &mut Instance, first: u64| {
        let Factor::Public { first: f, .. } = &mut i.prod[sel].right else { panic!() };
        *f = first;
    };
    let n_prompt = t.inst.prompt_ids.len() as u64;
    assert_eq!(n_prompt, 2);
    check(&|i| set_first(i, 0), "first = 0 (F2): the rule reads the prompt", "first = 0");
    check(&|i| set_first(i, n_prompt + 1), "first = len(prompt) + 1", "len(prompt)");
    check(&|i| i.reply_len = 3, "n_dec = 2 with a reply of 3 ids", "reply's length");
    check(&|i| i.reply_len = 1, "n_dec = 2 with a reply of 1 id", "reply's length");
    // And the unchanged block passes the same direct call.
    t.mb().check(&t.inst).expect("the honest descriptor");
}

/// `assert_parameters()` refuses an instance whose `T` is
/// not above its own `ε`, by an exact comparison. On the hand-built instance (`F_c = 10`,
/// `F_x = 20`, `ε = 2^−8`, so `ε = 4/D_c`): `T = ε` and every `T` below it are refused, `T = ε + 1/D_c`
/// loads. With `F_c > F_x` (the grids of GPT-2's exports) the smallest `T`, one unit `1/D_x`, is
/// refused, and `ε + 1/D_x` loads.
#[test]
fn v62_t_at_or_below_eps_is_refused_at_load() {
    let t = toy_margin(false);
    let (f_c, eps) = (t.inst.par.grids.f_c, t.inst.par.eps.clone());
    assert_eq!(eps, rug::Rational::from((1, 256)));
    assert!(margin::t_above_eps(t.mb().a_t, f_c, &eps), "the toy's own T = {}/D_c is above ε", t.mb().a_t);
    t.inst.assert_parameters().expect("the hand-built instance with its margin block loads");
    let a_eps = 1i128 << (f_c - 8); // ε·D_c = 4
    let with_t = |a_t: i128| {
        let mut i = t.inst.clone();
        i.margin.as_mut().unwrap().a_t = a_t;
        i
    };
    for (a_t, what) in [(a_eps, "T = ε"), (a_eps - 1, "T = ε − 1/D_c"), (1, "T = 1/D_c, the smallest T")] {
        let i = with_t(a_t);
        assert!(!margin::t_above_eps(a_t, f_c, &eps));
        let e = i.assert_parameters().expect_err(what);
        assert!(e.contains("docs/PROTOCOL.md §3.11: T > ε") && e.contains("not above the instance's ε"), "{what}: refused for another reason: {e}");
        let e = i.margin.as_ref().unwrap().check(&i).expect_err(what);
        assert!(e.contains("docs/PROTOCOL.md §3.11: T > ε"), "{what}: {e}");
    }
    // One unit above ε passes the margin check (and the check T > ε alone decides: the other checks see the
    // same descriptor).
    let i = with_t(a_eps + 1);
    assert!(margin::t_above_eps(a_eps + 1, f_c, &eps));
    i.margin.as_ref().unwrap().check(&i).expect("T = ε + 1/D_c is above ε");
    i.assert_parameters().expect("T = ε + 1/D_c loads");
    // F_c > F_x, the exports' case (F_c = 75 over F_x = 47 or 63): T on the grid 1/D_x. The grids
    // are changed on a clone and the margin check is called directly, as for the grid check of
    // m8_7 (the rest of the instance is built for F_c < F_x).
    let mut i = t.inst.clone();
    i.par.grids.f_c = i.par.grids.f_x + 3; // D_c = 8·D_x, ε = 2^−8 = 2^15/D_c
    let f_c2 = i.par.grids.f_c;
    let unit = 1i128 << (f_c2 - i.par.grids.f_x); // 1/D_x
    let a_eps2 = 1i128 << (f_c2 - 8);
    for (a_t, what, ok) in [(unit, "T = 1/D_x (one unit)", false), (a_eps2, "T = ε", false), (a_eps2 - unit, "T = ε − 1/D_x", false), (a_eps2 + unit, "T = ε + 1/D_x", true)] {
        i.margin.as_mut().unwrap().a_t = a_t;
        let r = i.margin.as_ref().unwrap().check(&i);
        assert_eq!(margin::t_above_eps(a_t, f_c2, &i.par.eps), ok, "{what}");
        if ok {
            if let Err(e) = r {
                assert!(!e.contains("docs/PROTOCOL.md §3.11: T > ε"), "{what}: refused by the check T > ε: {e}");
            }
        } else {
            let e = r.expect_err(what);
            assert!(e.contains("docs/PROTOCOL.md §3.11: T > ε"), "{what}: refused for another reason: {e}");
        }
    }
}

/// For the lean prover's tests (`tests_b4a.rs`): the hand-built instance with the margin block, in both forms, as
/// `(instance, statement, witness, weights)`.
pub(super) fn b4a_margin_toys() -> Vec<(Instance, Statement, Vec<i128>, Vec<i128>)> {
    [false, true].into_iter().map(|a6| toy_margin(a6)).map(|t| (t.inst, t.st, t.f, t.t)).collect()
}
