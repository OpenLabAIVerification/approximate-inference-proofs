//! The margin block (docs/PROTOCOL.md §1.2, §3.7, §3.11, §4.7.4).
//!
//! **What it adds to the statement** (docs/PROTOCOL.md §1.2, §3.7). For every decision position `p` and every token
//! `k ≠ y_p`: `z_{p,y_p} − z_{p,k} ≥ T − ε`, with `z` the committed rounded logits, `y` the claimed
//! reply and `T` a public threshold. With `T > ε` every claimed token is the unique argmax of the
//! committed logits.
//!
//! **The rows** (docs/PROTOCOL.md §3.7). `n_dec·V` rows of the *exact* structure, held as a descriptor (they are
//! zero rows of the explicit lists). Row `(p, k)` reads, exactly over `Q`,
//!
//! ```text
//! u_p − z_{p,k} − T·[k ≠ y_p] − R_w  =  v_{p,k}
//! ```
//!
//! with `A^ex`: `+1` on `u_p`, `−1` on `z_{p,k}`, `−1` on the range column `c_R`, `−T` on `c_one`
//! unless `k = y_p`; `B^ex`: `+1` on `c_one`; `C^ex`: `+1` on `v_{p,k}`. The typed encoding stores
//! `v` in `b_w` bits with the offset `2^{b_w−1}`, so every committed `v` is at least
//! `−R_w = −2^{b_w−1}/D_x`, and the row gives `u_p − z_{p,k} − T·[k ≠ y_p] ≥ 0`. No square, no
//! range row, no honest error.
//!
//! **What depends on the reply:** the `n_dec` absent entries on `c_one` in the rows `(p, y_p)`.
//! The verifier derives them from the hashed reply (item 8); nothing is patched and no patched
//! matrix is hashed.
//!
//! **The verifier never expands the block:** [`MarginBlock::eval`] is the closed form of docs/PROTOCOL.md §4.7.4,
//! `O(n_dec + V)` values of `eq`. The prover's side is
//! [`MarginBlock::nonzero_rows`] (the exactness check on the integers), [`MarginBlock::rows_field`]
//! (the rows' values over `F_q` for the first sum-check) and [`MarginBlock::add_to`] (the entries
//! of the second sum-check's column table).

use bitz::typed::Oracle;
use ff::{FieldElem as Fe, FieldMont};
use rayon::prelude::*;
use rug::{Integer, Rational};

use super::claims::sigma;
use super::instance::{Enc, Instance, N_X_BITS, PubKind, R_PUB_BITS, enc_placement};
use super::place::{Piece, Placement, eval_claim};
use super::prod::{Factor, PublicRule};
use crate::blocks::eq_at;
use crate::field::pow2;

/// The first field of digest item 4b (docs/PROTOCOL.md §4.8).
pub const MARGIN_TAG: &str = "margin-range-v1";

/// Implementation limit: a margin row's integer residual is a sum of five terms below
/// `2^{b_w−1}` in magnitude, computed in `i128`.
pub const MARGIN_B_W_MAX: u32 = 124;

/// The margin block descriptor (docs/PROTOCOL.md §3.7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarginBlock {
    /// The number of decision positions.
    pub n_dec: u64,
    /// The vocabulary size `V`.
    pub v: u64,
    /// The index of the selected-logit block (docs/PROTOCOL.md §3.7, §3.10): `M = 1`, `K = n_dec·V`, `N = n_dec`,
    /// its left factor the logits, its right factor the public one-hot of the reply.
    pub p: usize,
    /// `a_T = T·D_c`.
    pub a_t: i128,
    /// The margin rows: one piece of `[n_dec] × [V]` in the row cube of the exact structure.
    pub rows: Piece,
    /// The logits `z_{p,k}`: one piece of `[n_dec] × [V]` in `W` (the selected-logit block's left
    /// factor, read as `n_dec × V`).
    pub logits: Piece,
    /// The placement of `u` (`1 × n_dec`) in `W`: the selected-logit block's rounding output.
    pub u: Placement,
    /// The margin values `v_{p,k}`: one piece of `[n_dec] × [V]` in `W`.
    pub vals: Piece,
    /// The range column `c_R`, a public column of `z` with the constant value `R_w`.
    pub c_r: u64,
}

/// `R_w = 2^{b_w−1}/D_x` as a numerator over `D_g`: `2^{b_w−1+F_g−F_x}`.
pub fn r_w_numerator(inst: &Instance) -> i128 {
    let g = &inst.par.grids;
    1i128 << (inst.par.b_w - 1 + (g.f_g() - g.f_x))
}

fn sum(m: &FieldMont, v: &[Fe]) -> Fe {
    v.iter().fold(m.zero(), |s, x| m.add(s, *x))
}

fn dot(m: &FieldMont, a: &[Fe], b: &[Fe]) -> Fe {
    a.iter().zip(b).fold(m.zero(), |s, (x, y)| m.add(s, m.mul(*x, *y)))
}

/// Whether `T = a_T/D_c` is strictly above `ε` (docs/PROTOCOL.md §3.11), exactly
/// (`a_T·den(ε) > num(ε)·2^{F_c}`).
pub fn t_above_eps(a_t: i128, f_c: u32, eps: &Rational) -> bool {
    Integer::from(a_t) * eps.denom() > Integer::from(eps.numer() << f_c)
}

/// Whether `[s, s + len)` meets one of the sorted, disjoint runs.
fn meets(runs: &[(u64, u64)], s: u64, len: u64) -> bool {
    let i = runs.partition_point(|(a, n)| a + n <= s);
    i < runs.len() && runs[i].0 < s + len
}

impl MarginBlock {
    /// `N_g = n_dec·V`, the number of margin rows and of margin values.
    pub fn n_g(&self) -> u64 {
        self.n_dec * self.v
    }

    /// `T` in units of `1/D_x` (an integer: `assert_parameters()` checks that `T` is a multiple of
    /// `1/D_x`).
    pub fn t_units(&self, inst: &Instance) -> i128 {
        let g = &inst.par.grids;
        if g.f_c >= g.f_x { self.a_t >> (g.f_c - g.f_x) } else { self.a_t << (g.f_x - g.f_c) }
    }

    /// The witness position of `u_p`.
    pub fn pos_u(&self, p: u64) -> u64 {
        self.u.piece_of(0, p).expect("the placement of u covers the decisions").pos(0, p)
    }

    /// The decision and the token of row `r` of the exact structure, if `r` is a margin row.
    pub fn row_of(&self, r: u64) -> Option<(u64, u64)> {
        let q = &self.rows;
        let (lo, hi) = (r & ((1u64 << q.a) - 1), (r >> q.a).checked_sub(q.base)?);
        let (p, k) = match q.inner {
            super::place::Inner::Row => (lo, hi),
            super::place::Inner::Col => (hi, lo),
        };
        (p < self.n_dec && k < self.v).then_some((p, k))
    }

    /// The claimed reply `y_p`, `p < n_dec`: the ids that the selected-logit block's public rule
    /// reads from the token list (the prompt's ids, then the reply's; docs/PROTOCOL.md §3.8). The reply is
    /// hashed once, in item 8.
    pub fn reply(&self, inst: &Instance, ids: &[u64]) -> Result<Vec<u64>, String> {
        let Some(Factor::Public { rule: PublicRule::OnehotCols, first, .. }) = inst.prod.get(self.p).map(|b| &b.right) else {
            return Err("margin block: block p has no public one-hot right factor".into());
        };
        let (a, b) = (*first as usize, *first as usize + self.n_dec as usize);
        let y = ids.get(a..b).ok_or("margin block: the token list does not hold the reply")?;
        if y.iter().any(|t| *t >= self.v) {
            return Err("margin block: a reply id is not below V".into());
        }
        Ok(y.to_vec())
    }

    /// The checks of docs/PROTOCOL.md §3.11 on the margin block, part of `assert_parameters()` (which has already checked every
    /// product block, rounding block and public segment).
    pub fn check(&self, inst: &Instance) -> Result<(), String> {
        let e = |s: String| format!("assert_parameters: margin block: {s}");
        let (l, g) = (&inst.layout, &inst.par.grids);
        // R_w ≤ 2^24, that is b_w ≤ F_x + 25: the column c_R then passes the format check of
        // docs/PROTOCOL.md §3.8 (with equality at b_w = F_x + 25).
        if inst.par.b_w > g.f_x + 1 + R_PUB_BITS {
            return Err(e(format!("b_w = {} > F_x + 25 = {}: R_w = 2^(b_w−1)/D_x exceeds 2^24, so the range column c_R fails the format check (docs/PROTOCOL.md §3.11; a wider b_w needs a changed gadget)", inst.par.b_w, g.f_x + 1 + R_PUB_BITS)));
        }
        if inst.par.b_w > MARGIN_B_W_MAX {
            return Err(e(format!("b_w = {} > {MARGIN_B_W_MAX} (implementation limit of the margin rows' integer residuals)", inst.par.b_w)));
        }
        // 0 < a_T ≤ N_X, and T a multiple of 1/D_x.
        if self.a_t <= 0 || self.a_t as u128 > 1u128 << N_X_BITS {
            return Err(e(format!("a_T = T·D_c = {} is not in (0, N_X = 2^96] (docs/PROTOCOL.md §3.11)", self.a_t)));
        }
        if g.f_c > g.f_x && self.a_t & ((1i128 << (g.f_c - g.f_x)) - 1) != 0 {
            return Err(e("T is not a multiple of 1/D_x (docs/PROTOCOL.md §3.11)".into()));
        }
        if g.f_c < g.f_x && self.a_t.leading_zeros() <= g.f_x - g.f_c {
            return Err(e("T·D_x does not fit an i128".into()));
        }
        // T > ε for the instance's own ε (docs/PROTOCOL.md §3.11). With T ≤ ε the
        // bound z_y − z_k ≥ T − ε of docs/PROTOCOL.md §1.2 is empty. Exact:
        // T = a_T/D_c against ε = num/den, compared as a_T·den > num·D_c. The verdicts' `T_gt_eps`
        // is the same comparison.
        if !t_above_eps(self.a_t, g.f_c, &inst.par.eps) {
            return Err(e(format!(
                "T = a_T/D_c = {}/2^{} is not above the instance's ε = {} (T/ε = {:.6e}): with T ≤ ε the margin block's statement is empty (docs/PROTOCOL.md §3.11: T > ε)",
                self.a_t,
                g.f_c,
                inst.par.eps,
                self.a_t as f64 / 2f64.powi(g.f_c as i32) / inst.par.eps.to_f64()
            )));
        }
        let (n_dec, v) = (self.n_dec, self.v);
        let ng = n_dec.checked_mul(v).filter(|_| n_dec >= 1 && v >= 2).ok_or_else(|| e(format!("n_dec = {n_dec}, V = {v}: need n_dec ≥ 1, V ≥ 2 and n_dec·V below 2^64")))?;
        // The selected-logit block (docs/PROTOCOL.md §3.7): M = 1, K = n_dec·V, N = n_dec; the left factor
        // committed in W; the right factor the public one-hot of the reply with stride V.
        let b = inst.prod.get(self.p).ok_or_else(|| e(format!("p = {} is not a product block", self.p)))?;
        if (b.m, b.k, b.n) != (1, ng, n_dec) {
            return Err(e(format!("block {} is {} × {} × {}, not the selected-logit block 1 × n_dec·V × n_dec = 1 × {ng} × {n_dec}", self.p, b.m, b.k, b.n)));
        }
        let first = match &b.right {
            Factor::Public { rule: PublicRule::OnehotCols, first, count, stride } if *count == n_dec && *stride == v => *first,
            _ => return Err(e(format!("block {}'s right factor is not the public one-hot of the reply (onehot-cols, count n_dec, stride V)", self.p))),
        };
        // The public factor is the one-hot of *the
        // reply*. The rule reads the token list from len(prompt), and there is one decision per
        // reply id. Without this the rows would prove that some other ids of the list are the
        // argmax, and the reply would be proved by nothing.
        let n_prompt = inst.prompt_ids.len() as u64;
        if first != n_prompt {
            return Err(e(format!("block {}'s one-hot rule reads the token list from first = {first}, not from len(prompt) = {n_prompt}: the margin rows must read the reply (docs/PROTOCOL.md §3.11)", self.p)));
        }
        if n_dec != inst.reply_len as u64 {
            return Err(e(format!("n_dec = {n_dec} differs from the reply's length {}: one decision per reply id (docs/PROTOCOL.md §3.11)", inst.reply_len)));
        }
        let Factor::Committed { oracle: Oracle::W, place: lf, support: None, .. } = &b.left else {
            return Err(e(format!("block {}'s left factor is not committed in W without a support", self.p)));
        };
        // The selected-logit block keeps its full support (a pieced or packed block is not implemented, docs/PROTOCOL.md §7): its left factor is not
        // packed, and its rounding block is not a supported one.
        if lf.is_packed() || inst.round.get(self.p).is_some_and(|rb| rb.support.is_some()) {
            return Err(e(format!("block {}'s left factor is packed or its rounding block has a support: the selected-logit block keeps its full support (docs/PROTOCOL.md §7)", self.p)));
        }
        // The three n_dec × V placements: one piece each (by their type), injective, inside their
        // ranges: the rows in [0, m_ex) of the exact row cube, the logits and v below n_w^used.
        let row_runs = Placement::one(self.rows).check(n_dec, v, inst.s, inst.m_ex() as u64).map_err(|x| e(format!("the row piece: {x}")))?;
        Placement::one(self.logits).check(n_dec, v, l.w.k, l.w.n_used).map_err(|x| e(format!("the logits' piece: {x}")))?;
        let v_runs = Placement::one(self.vals).check(n_dec, v, l.w.k, l.w.n_used).map_err(|x| e(format!("the margin values' piece: {x}")))?;
        // The logits' placement equals the selected-logit block's left factor, read as n_dec × V:
        // for each decision the factor's piece covers the decision's V columns and agrees with the
        // logits' piece at its two ends. Both maps are affine in k on that run (stride 1 or 2^a), so
        // they agree on all of it.
        for p in 0..n_dec {
            let (c0, c1) = (p * v, p * v + v - 1);
            let ok = lf.piece_of(0, c0).is_some_and(|q| q.j1 > c1 && q.pos(0, c0) == self.logits.pos(p, 0) && q.pos(0, c1) == self.logits.pos(p, v - 1));
            if !ok {
                return Err(e(format!("the logits' placement differs from the selected-logit block's left factor read as n_dec × V (decision {p}) (docs/PROTOCOL.md §3.11)")));
            }
        }
        // The placement of u equals that block's rounding output.
        let Some(rb) = inst.round.get(self.p).filter(|rb| rb.out == self.u) else {
            return Err(e("the placement of u is not the selected-logit block's rounding output (docs/PROTOCOL.md §3.11)".into()));
        };
        // That rounding block has (docs/PROTOCOL.md §3.7 item 2, §3.11):
        // g = 1 and no bias, so that its row says u_p ≈ z_{p,y_p}. With another g it says
        // u_p ≈ g·z_{p,y_p}, with a bias u_p ≈ z_{p,y_p} + θ[x], and the margin rows compare the
        // wrong number with z_{p,k}.
        if rb.g != 1i128 << g.f_c {
            return Err(e(format!("the selected-logit block's rounding block has g = {}/D_c, not 1 (docs/PROTOCOL.md §3.7 item 2)", rb.g)));
        }
        if rb.bias.is_some() || rb.bias_param.is_some() {
            return Err(e("the selected-logit block's rounding block has a bias (docs/PROTOCOL.md §3.7 item 2: no bias)".into()));
        }
        // docs/PROTOCOL.md §3.7 item 3: no other row and no factor reads v. Its positions are disjoint from every
        // factor's placement in W (the logits among them) and from every rounding output (u among
        // them), and no explicit entry of the six matrices is on them.
        for (p, b) in inst.prod.iter().enumerate() {
            for (side, f) in [("left", &b.left), ("right", &b.right)] {
                if let Factor::Committed { oracle: Oracle::W, place, .. } = f {
                    if place.pieces.iter().flat_map(|q| q.runs()).any(|(s, n)| meets(&v_runs, s, n)) {
                        return Err(e(format!("the margin values meet block {p}'s {side} factor (docs/PROTOCOL.md §3.7: no factor reads v)")));
                    }
                }
            }
        }
        for rb in &inst.round {
            if rb.out.pieces.iter().flat_map(|q| q.runs()).any(|(s, n)| meets(&v_runs, s, n)) {
                return Err(e(format!("the margin values meet rounding block {}'s output (docs/PROTOCOL.md §3.7: no other row reads v)", rb.p)));
            }
        }
        let w0 = l.w.col(0);
        let (wn, c_r) = (l.w.n(), self.c_r);
        for (mat, label) in inst.matrices().iter().zip(super::instance::MATRIX_LABELS) {
            let bad = mat.cols.par_iter().with_min_len(1 << 14).any(|c| {
                let c = *c as u64;
                c == c_r || (c >= w0 && c - w0 < wn && meets(&v_runs, c - w0, 1))
            });
            if bad {
                return Err(e(format!("{label} has an explicit entry on a margin value or on the range column c_R (docs/PROTOCOL.md §3.7: no other row reads them)")));
            }
        }
        // docs/PROTOCOL.md §3.7 item 6: the margin rows are zero rows of the explicit lists.
        for (mat, label) in [(&inst.exact.a, "Aex"), (&inst.exact.b, "Bex"), (&inst.exact.c, "Cex")] {
            for (s0, len) in &row_runs {
                if !mat.is_hollow() && mat.row_ptr[*s0 as usize] != mat.row_ptr[(s0 + len) as usize] {
                    return Err(e(format!("{label} has an explicit entry in a margin row (rows from {s0}): the margin rows are zero rows of the explicit lists (docs/PROTOCOL.md §3.7)")));
                }
            }
        }
        // docs/PROTOCOL.md §3.7 item 4: c_R is a public column of its own kind, next to c_one.
        let seg = inst.pubsegs.iter().filter(|s| s.kind == PubKind::Range).collect::<Vec<_>>();
        if seg.len() != 1 || seg[0].len != 1 || seg[0].col0 != self.c_r || self.c_r == l.c_one {
            return Err(e("the range column c_R is not the one public segment of kind `range` (length 1, not c_one)".into()));
        }
        Ok(())
    }

    /// Digest item 4b (docs/PROTOCOL.md §4.8): the fields in that order, each framed as in the other items. A piece
    /// is written as a placement of one piece (the count 1, then its seven fields), as the block
    /// and row placements of items 3 and 4 are.
    pub fn enc(&self, e: &mut Enc, inst: &Instance) {
        e.tag(MARGIN_TAG);
        e.u64(self.n_dec).u64(self.v);
        e.u64(self.p as u64);
        e.bytes(&self.a_t.to_le_bytes());
        enc_placement(e, &Placement::one(self.rows));
        enc_placement(e, &Placement::one(self.logits));
        enc_placement(e, &self.u);
        enc_placement(e, &Placement::one(self.vals));
        e.u64(self.c_r);
        e.bytes(&r_w_numerator(inst).to_le_bytes());
    }

    /// The block's part of `(Ã^ex, B̃^ex, C̃^ex)(α, β)` in closed form (docs/PROTOCOL.md §4.7.4). With
    /// `ρ_p = E1_p(α)`, `σ_k = E2_k(α)` of the row piece:
    ///
    /// ```text
    /// Ξ_1 = (Σ_p ρ_p)·(Σ_k σ_k)
    /// Ξ_u = σ_w(β)·(Σ_p ρ_p·eq(β_w, pos_u(p)))·(Σ_k σ_k)
    /// Ξ_z = σ_w(β)·(Σ_p ρ_p·E1^z_p(β_w))·(Σ_k σ_k·E2^z_k(β_w))
    /// Ξ_v = σ_w(β)·(Σ_p ρ_p·E1^v_p(β_w))·(Σ_k σ_k·E2^v_k(β_w))
    /// Π_y = Σ_p ρ_p·σ_{y_p}
    ///
    /// Ã^ex += Ξ_u − Ξ_z − eq(β, c_R)·Ξ_1 − T·eq(β, c_one)·(Ξ_1 − Π_y)
    /// B̃^ex += eq(β, c_one)·Ξ_1
    /// C̃^ex += Ξ_v
    /// ```
    ///
    /// `T` is mapped into `F_q` as `a_T·D_c^{−1}`. No term is `n_dec·V`.
    pub fn eval(&self, m: &FieldMont, inst: &Instance, y: &[u64], alpha: &[Fe], beta: &[Fe]) -> [Fe; 3] {
        let l = &inst.layout;
        let bw = &beta[..l.w.k];
        let s_w = sigma(m, &l.w, beta);
        let (rho, sig) = self.rows.weights(m, alpha);
        let (s_rho, s_sig) = (sum(m, &rho), sum(m, &sig));
        let xi_1 = m.mul(s_rho, s_sig);
        let xi_u = m.mul(s_w, m.mul(eval_claim(m, &self.u, None, self.n_dec, &[m.one()], &rho, bw), s_sig));
        let (e1z, e2z) = self.logits.weights(m, bw);
        let xi_z = m.mul(s_w, m.mul(dot(m, &rho, &e1z), dot(m, &sig, &e2z)));
        let (e1v, e2v) = self.vals.weights(m, bw);
        let xi_v = m.mul(s_w, m.mul(dot(m, &rho, &e1v), dot(m, &sig, &e2v)));
        let pi_y = rho.iter().zip(y).fold(m.zero(), |s, (r, t)| m.add(s, m.mul(*r, sig[*t as usize])));
        let t = m.mul(m.from_i128(self.a_t), m.inv(pow2(m, inst.par.grids.f_c)));
        let (e_one, e_r) = (eq_at(m, beta, l.c_one), eq_at(m, beta, self.c_r));
        let a = m.sub(m.sub(m.sub(xi_u, xi_z), m.mul(e_r, xi_1)), m.mul(t, m.mul(e_one, m.sub(xi_1, pi_y))));
        [a, m.mul(e_one, xi_1), xi_v]
    }

    /// The same three values as the sum over every row and every entry (tests: Lemma 9.1's check
    /// against brute force).
    pub fn eval_naive(&self, m: &FieldMont, inst: &Instance, y: &[u64], alpha: &[Fe], beta: &[Fe]) -> [Fe; 3] {
        let l = &inst.layout;
        let t = m.mul(m.from_i128(self.a_t), m.inv(pow2(m, inst.par.grids.f_c)));
        let mut out = [m.zero(); 3];
        for p in 0..self.n_dec {
            for k in 0..self.v {
                let w = eq_at(m, alpha, self.rows.pos(p, k));
                let mut a = m.sub(eq_at(m, beta, l.w.col(self.pos_u(p))), eq_at(m, beta, l.w.col(self.logits.pos(p, k))));
                a = m.sub(a, eq_at(m, beta, self.c_r));
                if k != y[p as usize] {
                    a = m.sub(a, m.mul(t, eq_at(m, beta, l.c_one)));
                }
                out[0] = m.add(out[0], m.mul(w, a));
                out[1] = m.add(out[1], m.mul(w, eq_at(m, beta, l.c_one)));
                out[2] = m.add(out[2], m.mul(w, eq_at(m, beta, l.w.col(self.vals.pos(p, k)))));
            }
        }
        out
    }

    /// The integer residual of row `(p, k)` in units of `1/D_x`:
    /// `f[u_p] − f[z_{p,k}] − T·D_x·[k ≠ y_p] − 2^{b_w−1} − f[v_{p,k}]`. The row holds iff it is `0`.
    #[inline(always)]
    fn residual(&self, f: &[i128], fu: i128, t_x: i128, half: i128, y: u64, p: u64, k: u64) -> i128 {
        fu - f[self.logits.pos(p, k) as usize] - if k != y { t_x } else { 0 } - half - f[self.vals.pos(p, k) as usize]
    }

    /// The margin rows whose integer residual is not zero: their number and the first `cap` of
    /// them, as rows of the exact structure in increasing order (the honest prover's exactness
    /// check, docs/PROTOCOL.md §6.9 item 11). `f` are the witness integers on `D_x`.
    pub fn nonzero_rows(&self, inst: &Instance, y: &[u64], f: &[i128], cap: usize) -> (u64, Vec<usize>) {
        let (t_x, half) = (self.t_units(inst), 1i128 << (inst.par.b_w - 1));
        let mut bad: Vec<usize> = (0..self.n_dec)
            .into_par_iter()
            .flat_map_iter(|p| {
                let fu = f[self.pos_u(p) as usize];
                let yp = y[p as usize];
                (0..self.v).filter(move |k| self.residual(f, fu, t_x, half, yp, p, *k) != 0).map(move |k| self.rows.pos(p, k) as usize)
            })
            .collect();
        bad.sort_unstable();
        (bad.len() as u64, bad.into_iter().take(cap).collect())
    }

    /// Every margin row with whether its integer residual is zero (the S-only mode's bitmap).
    pub fn zero_flags(&self, inst: &Instance, y: &[u64], f: &[i128]) -> Vec<(u64, bool)> {
        let (t_x, half) = (self.t_units(inst), 1i128 << (inst.par.b_w - 1));
        (0..self.n_dec)
            .into_par_iter()
            .flat_map_iter(|p| {
                let fu = f[self.pos_u(p) as usize];
                let yp = y[p as usize];
                (0..self.v).map(move |k| (self.rows.pos(p, k), self.residual(f, fu, t_x, half, yp, p, k) == 0))
            })
            .collect()
    }

    /// The committed margins of the claimed reply, per decision: `min_{k ≠ y_p} (z_{p,y_p} − z_{p,k})`
    /// in units of `1/D_x`, with the token that attains it (the lowest on ties). For the reports.
    pub fn committed_margins(&self, y: &[u64], f: &[i128]) -> Vec<(i128, u64)> {
        (0..self.n_dec)
            .into_par_iter()
            .map(|p| {
                let yp = y[p as usize];
                let zy = f[self.logits.pos(p, yp) as usize];
                (0..self.v).filter(|k| *k != yp).map(|k| (zy - f[self.logits.pos(p, k) as usize], k)).min().expect("V ≥ 2")
            })
            .collect()
    }

    /// The rows over `F_q` for the first sum-check: `(row, g_A, g_C)` with
    /// `g_A = u_p − z_{p,k} − T·[k ≠ y_p] − R_w`, `g_B = 1`, `g_C = v_{p,k}`.
    pub fn rows_field(&self, m: &FieldMont, inst: &Instance, y: &[u64], f: &[i128]) -> Vec<(u64, Fe, Fe)> {
        let (t_x, half) = (self.t_units(inst), 1i128 << (inst.par.b_w - 1));
        let dx_inv = m.inv(pow2(m, inst.par.grids.f_x));
        (0..self.n_dec)
            .into_par_iter()
            .flat_map_iter(|p| {
                let fu = f[self.pos_u(p) as usize];
                let yp = y[p as usize];
                (0..self.v).map(move |k| {
                    let ga = fu - f[self.logits.pos(p, k) as usize] - if k != yp { t_x } else { 0 } - half;
                    (self.rows.pos(p, k), m.mul(m.from_i128(ga), dx_inv), m.mul(m.from_i128(f[self.vals.pos(p, k) as usize]), dx_inv))
                })
            })
            .collect()
    }

    /// Every column of `z` the block's rows have an entry on (the live segments of the second
    /// sum-check's table).
    pub fn columns<S: Fn(u64) + Sync>(&self, inst: &Instance, set: S) {
        let l = &inst.layout;
        set(l.c_one);
        set(self.c_r);
        (0..self.n_dec).into_par_iter().for_each(|p| {
            set(l.w.col(self.pos_u(p)));
            for k in 0..self.v {
                set(l.w.col(self.logits.pos(p, k)));
                set(l.w.col(self.vals.pos(p, k)));
            }
        });
    }

    /// The block's entries of the second sum-check's column table
    /// `T(c) = Σ_i γ^i·M̃_i(α, c)`, given to `put(column, value)` one after the other. With
    /// `w = eq(α, row(p, k)) = ea[row]`: `A^ex` (`γ³`) gives `+w` at `u_p`, `−w` at `z_{p,k}`, `−w`
    /// at `c_R` and `−T·w` at `c_one` unless `k = y_p`; `B^ex` (`γ⁴`) gives `w` at `c_one`; `C^ex`
    /// (`γ⁵`) gives `w` at `v_{p,k}`.
    pub fn add_to<P: FnMut(u64, Fe)>(&self, m: &FieldMont, inst: &Instance, y: &[u64], ea: &[Fe], gamma: Fe, mut put: P) {
        let l = &inst.layout;
        let g3 = m.mul(m.sqr(gamma), gamma);
        let (g4, g5) = (m.mul(g3, gamma), m.mul(m.sqr(gamma), g3));
        let neg_g3 = m.neg(g3);
        let t = m.mul(m.from_i128(self.a_t), m.inv(pow2(m, inst.par.grids.f_c)));
        // Per decision: the entries on z and v, the sum of w, and w at the claimed token.
        let parts: Vec<(Vec<(u64, Fe)>, Fe, Fe)> = (0..self.n_dec)
            .into_par_iter()
            .map(|p| {
                let yp = y[p as usize];
                let mut out = Vec::with_capacity(2 * self.v as usize);
                let (mut s, mut wy) = (m.zero(), m.zero());
                for k in 0..self.v {
                    let w = ea[self.rows.pos(p, k) as usize];
                    out.push((l.w.col(self.logits.pos(p, k)), m.mul(neg_g3, w)));
                    out.push((l.w.col(self.vals.pos(p, k)), m.mul(g5, w)));
                    s = m.add(s, w);
                    if k == yp {
                        wy = w;
                    }
                }
                (out, s, wy)
            })
            .collect();
        let (mut all, mut all_y) = (m.zero(), m.zero());
        for (p, (out, s, wy)) in parts.into_iter().enumerate() {
            for (c, v) in out {
                put(c, v);
            }
            put(l.w.col(self.pos_u(p as u64)), m.mul(g3, s));
            all = m.add(all, s);
            all_y = m.add(all_y, wy);
        }
        put(self.c_r, m.mul(neg_g3, all));
        // c_one: γ⁴·Σw − γ³·T·(Σw − Σ_p w_{p,y_p}).
        put(l.c_one, m.sub(m.mul(g4, all), m.mul(g3, m.mul(t, m.sub(all, all_y)))));
    }
}
