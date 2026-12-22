//! Product blocks, rounding blocks and Π_prod (docs/PROTOCOL.md §3.5, §3.6, §4.5, §4.6), with public
//! supports (§3.5.3), packed factors (§3.5.4) and supported rounding blocks (§3.6.2).
//!
//! - **The descriptors:** [`ProdBlock`] (dimensions, two [`Factor`]s, the block's one-piece
//!   placement in the column cube) and [`RoundBlock`] (the rows `(g_p·Y_ij + bias_j)·1 ≈ Ŷ_ij`).
//! - **The prover's first stage:** [`exact_products`] (the products `Y = X·W` over the integers,
//!   with the supported factors), [`rounding_residuals`] (their share of `S`), and the rounding
//!   rows' values over `F_q` ([`rounding_field`], [`add_rounding_to_table`]).
//! - **The verifier's evaluation** of the rounding blocks' part of `Ã`, `B̃`, `C̃` at `(α, β)`
//!   ([`rounding_eval`], docs/PROTOCOL.md §4.7.2: one sum over `i` and one over `j` per block).
//! - **Π_prod:** [`prove_prod`] and [`verify_prod`]: block weights from `β`, the product sum-check
//!   over `κ` variables, the factor values `prod/factors`, and the factor claims that join the two
//!   claim lists. Factor claims are linear claims on the factor's positions, never evaluations of
//!   an oracle at a point (docs/PROTOCOL.md §6.9).

use bitz::typed::Oracle;
use ff::{FieldElem as Fe, FieldMont};
use i256::I256;
use rayon::prelude::*;
use rug::Integer;
use transcript::Transcript;

use super::claims::{Claim, ClaimVec, sigma};
use super::exact::S256;
use super::instance::Instance;
use super::place::{DyadicTril, Inner, Piece, Placement, Support, dense_ints, eval_claim, left_reduce, right_reduce};
use super::sumcheck::{self, ProdPoly};
use crate::blocks::{eq_at, eq_range, i256_to_field};
use crate::exact::i256_to_integer;
use crate::field::{canon, from_canon, pow2};
use crate::proof::msg_fes;

/// The rule of a public factor (docs/PROTOCOL.md §3.5.2). The token list is the
/// prompt's ids, then the claimed reply's (docs/PROTOCOL.md §3.8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicRule {
    /// Row `r` has one `1`, at column `stride·r + id[first + r]` (`count = R`): the lookup.
    OnehotRows,
    /// Column `c` has one `1`, at row `stride·c + id[first + c]` (`count = C`): the selected logit.
    OnehotCols,
}

impl PublicRule {
    pub fn name(self) -> &'static str {
        match self {
            PublicRule::OnehotRows => "onehot-rows",
            PublicRule::OnehotCols => "onehot-cols",
        }
    }
}

/// One factor of a product block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Factor {
    /// Committed in `Θ` or `W` by a placement, with an optional public support (docs/PROTOCOL.md §3.5.3). A
    /// **packed** factor (docs/PROTOCOL.md §3.5.4) has a placement by the rule `dyadic-tril` (`place.rule`). Its
    /// support is then the rule's set, it carries no `support`, and its pieces cover that set
    /// only: there is no masked position.
    Committed { oracle: Oracle, place: Placement, support: Option<Support>, param: Option<String> },
    /// Built by the verifier from the token ids.
    Public { rule: PublicRule, first: u64, count: u64, stride: u64 },
}

impl Factor {
    pub fn oracle(&self) -> Option<Oracle> {
        match self {
            Factor::Committed { oracle, .. } => Some(*oracle),
            Factor::Public { .. } => None,
        }
    }
    pub fn is_committed(&self) -> bool {
        self.oracle().is_some()
    }
    /// Whether the factor is placed by the rule `dyadic-tril` (docs/PROTOCOL.md §3.5.4).
    pub fn is_packed(&self) -> bool {
        matches!(self, Factor::Committed { place, .. } if place.is_packed())
    }
    /// The digest tag (docs/PROTOCOL.md §4.8, for a supported or a packed factor too).
    pub fn tag(&self) -> &'static str {
        match self {
            Factor::Committed { oracle: Oracle::Theta, place, .. } if place.is_packed() => "theta-packed",
            Factor::Committed { oracle: Oracle::W, place, .. } if place.is_packed() => "w-packed",
            Factor::Committed { oracle: Oracle::Theta, support: None, .. } => "theta",
            Factor::Committed { oracle: Oracle::W, support: None, .. } => "w",
            Factor::Committed { oracle: Oracle::Theta, support: Some(_), .. } => "theta-supp",
            Factor::Committed { oracle: Oracle::W, support: Some(_), .. } => "w-supp",
            Factor::Public { .. } => "public",
        }
    }
    /// The same factor with its support removed (test provers and the control verifier only). A
    /// packed factor has no masked position and stays as it is.
    pub fn without_support(&self) -> Factor {
        match self {
            Factor::Committed { oracle, place, param, .. } => Factor::Committed { oracle: *oracle, place: place.clone(), support: None, param: param.clone() },
            f => f.clone(),
        }
    }
}

/// A product block `Y^(p) = X^(p)·W^(p)` (docs/PROTOCOL.md §3.2–§3.6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProdBlock {
    pub m: u64,
    pub k: u64,
    pub n: u64,
    /// `M × K`.
    pub left: Factor,
    /// `K × N`.
    pub right: Factor,
    /// One piece placing `[M] × [N]` in the column cube.
    pub block: Piece,
}

/// The rounding rows of block `p`: `(g_p·Y_ij + bias_j)·1 ≈ Ŷ_ij` (docs/PROTOCOL.md §3.2–§3.6), `g_p = g/D_c`.
///
/// A **supported** rounding block (docs/PROTOCOL.md §3.6.2) has a row for `(i, j)` in its `support`
/// only; off the support there is no row and no `Ŷ` value is read. Its rows and its `Ŷ` are each
/// placed either by the rule `dyadic-tril` (packed: the rule's pieces cover the support, and an
/// entry off it has no row index or no position) or whole, as unsupported blocks are (the row indices of entries
/// off the support are then zero rows, and their `Ŷ` positions are read by no row).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundBlock {
    pub p: usize,
    /// The rows in the row cube of the approximate structure: one piece placing `[M] × [N]`; or,
    /// for a supported block with packed rows, the pieces of the rule (`rows.rule`).
    pub rows: Placement,
    pub g: i128,
    /// A placement of the `1 × N` bias in `Θ`.
    pub bias: Option<Placement>,
    pub bias_param: Option<String>,
    /// A placement of the `M × N` rounded output in `W`; or, for a supported block with a packed
    /// `Ŷ`, the pieces of the rule (`out.rule`).
    pub out: Placement,
    /// The support of a supported rounding block (docs/PROTOCOL.md §3.6.2; docs/PROTOCOL.md §3.5.3's `tril(d)`); `None` for a block
    /// of the unsupported form, which covers `[M] × [N]`.
    pub support: Option<Support>,
}

/// A rectangle `[i0, i1) × [j0, j1)` of entries of a rounding block that have a row, with the
/// piece of the rows' placement and the piece of `Ŷ`'s that place it (each contains the rectangle;
/// a packed piece equals it), and their indices in `rows.pieces` and `out.pieces`.
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    pub i0: u64,
    pub i1: u64,
    pub j0: u64,
    pub j1: u64,
    pub rows: Piece,
    pub out: Piece,
    pub rows_idx: usize,
    pub out_idx: usize,
}

impl RoundBlock {
    /// The cells of the block: disjoint rectangles that cover exactly the entries with a row (the
    /// support; `[M] × [N]` without one), on each of which the rows' placement and `Ŷ`'s are one
    /// piece each, so that both `eq` factors are separable there (docs/PROTOCOL.md §4.6, §4.7.3).
    /// - No support: the pieces of `Ŷ`'s placement (the rows are one piece).
    /// - Packed rows: the rule's pieces; a whole `Ŷ` placement is cut along its own pieces.
    /// - Whole rows, packed `Ŷ`: the rule's pieces of `Ŷ`.
    /// - Both whole: the rectangles of the rule's cut of `tril(d)` (`inner = row`; any cut of
    ///   the support into rectangles gives the same sums), cut along `Ŷ`'s pieces.
    ///
    /// When both are packed they have the same `(R, C, d, inner)` (`assert_parameters()`), so
    /// their pieces are the same rectangles in the same order.
    pub fn cells(&self, b: &ProdBlock) -> Vec<Cell> {
        let rp0 = self.rows.pieces[0];
        let mut out = Vec::new();
        // The part of a rectangle in each piece of a whole Ŷ placement.
        let cut = |out: &mut Vec<Cell>, i0: u64, i1: u64, j0: u64, j1: u64, rows: Piece, rows_idx: usize| {
            for (u, q) in self.out.pieces.iter().enumerate() {
                let (a0, a1, b0, b1) = (i0.max(q.i0), i1.min(q.i1), j0.max(q.j0), j1.min(q.j1));
                if a0 < a1 && b0 < b1 {
                    out.push(Cell { i0: a0, i1: a1, j0: b0, j1: b1, rows, out: *q, rows_idx, out_idx: u });
                }
            }
        };
        match self.support {
            None => cut(&mut out, 0, b.m, 0, b.n, rp0, 0),
            Some(Support::Tril(d)) => match (self.rows.is_packed(), self.out.is_packed()) {
                (true, true) => {
                    assert_eq!(self.rows.pieces.len(), self.out.pieces.len(), "packed rows and a packed Ŷ of one block are the same cut");
                    for (t, (r, q)) in self.rows.pieces.iter().zip(&self.out.pieces).enumerate() {
                        assert_eq!((r.i0, r.i1, r.j0, r.j1), (q.i0, q.i1, q.j0, q.j1), "packed rows and a packed Ŷ of one block are the same cut");
                        out.push(Cell { i0: r.i0, i1: r.i1, j0: r.j0, j1: r.j1, rows: *r, out: *q, rows_idx: t, out_idx: t });
                    }
                }
                (true, false) => {
                    for (t, r) in self.rows.pieces.iter().enumerate() {
                        cut(&mut out, r.i0, r.i1, r.j0, r.j1, *r, t);
                    }
                }
                (false, true) => {
                    for (u, q) in self.out.pieces.iter().enumerate() {
                        out.push(Cell { i0: q.i0, i1: q.i1, j0: q.j0, j1: q.j1, rows: rp0, out: *q, rows_idx: 0, out_idx: u });
                    }
                }
                (false, false) => {
                    for s in (DyadicTril { r: b.m, c: b.n, d, inner: Inner::Row, tau: 0, base: 0 }).shapes() {
                        cut(&mut out, s.i0, s.i1, s.j0, s.j1, rp0, 0);
                    }
                }
            },
        }
        out
    }

    /// The number of rows of the block: the size of its support, `M·N` without one.
    pub fn row_count(&self, b: &ProdBlock) -> u64 {
        match self.support {
            None => b.m * b.n,
            Some(s) => s.count(b.m, b.n) as u64,
        }
    }

    /// Every entry of a supported block that has a row: `(i, j, row, Ŷ's position)`, cell by cell.
    pub fn supported_entries(&self, b: &ProdBlock) -> impl Iterator<Item = (u64, u64, u64, u64)> + use<> {
        self.cells(b).into_iter().flat_map(|c| (c.i0..c.i1).flat_map(move |i| (c.j0..c.j1).map(move |j| (i, j, c.rows.pos(i, j), c.out.pos(i, j)))))
    }
}

/// The token list of a statement: the prompt's ids, then the reply's (docs/PROTOCOL.md §3.8).
pub fn token_list(prompt: &[u64], reply: &[u64]) -> Vec<u64> {
    prompt.iter().chain(reply).copied().collect()
}

/// The entries `(r, c)` equal to `1` of a public one-hot factor of `rows × cols`, with the range
/// checks the verifier makes before the transcript: `count` matches the factor, `first + count`
/// stays inside the token list, an id is below `stride` when `stride > 0`, and every entry lands
/// inside the factor.
pub fn public_entries(rule: PublicRule, first: u64, count: u64, stride: u64, rows: u64, cols: u64, ids: &[u64]) -> Result<Vec<(u64, u64)>, String> {
    let want = match rule {
        PublicRule::OnehotRows => rows,
        PublicRule::OnehotCols => cols,
    };
    if count != want {
        return Err(format!("public factor {}: count {count}, the factor has {want}", rule.name()));
    }
    if first.checked_add(count).is_none_or(|e| e > ids.len() as u64) {
        return Err(format!("public factor {}: the ids [{first}, {first} + {count}) are not all in the token list of {} ids", rule.name(), ids.len()));
    }
    let mut out = Vec::with_capacity(count as usize);
    for t in 0..count {
        let id = ids[(first + t) as usize];
        if stride > 0 && id >= stride {
            return Err(format!("public factor {}: token id {id} is not below the stride {stride}", rule.name()));
        }
        let idx = stride.checked_mul(t).and_then(|x| x.checked_add(id)).ok_or("public factor: index overflow")?;
        match rule {
            PublicRule::OnehotRows if idx < cols => out.push((t, idx)),
            PublicRule::OnehotCols if idx < rows => out.push((idx, t)),
            _ => return Err(format!("public factor {}: the entry of token id {id} lands outside the {rows} × {cols} factor", rule.name())),
        }
    }
    Ok(out)
}

/// The grid exponent of a factor's entries: `F_x` in `W`, `F_θ` in `Θ`, `0` for a one-hot factor
/// (its entries are the integers 0 and 1).
fn grid_bits(inst: &Instance, f: &Factor) -> u32 {
    match f.oracle() {
        Some(Oracle::W) => inst.par.grids.f_x,
        Some(Oracle::Theta) => inst.par.grids.f_theta,
        None => 0,
    }
}

/// The exact products of every block: `Y^(p)` row-major `M × N`, as numerators over
/// `2^{shift[p]}`, `shift = F_left + F_right`.
pub struct Products {
    pub y: Vec<Vec<I256>>,
    pub shift: Vec<u32>,
}

impl Products {
    /// SHA-256 over every product value (for the test of identical product values).
    pub fn digest(&self) -> [u8; 32] {
        let mut h = transcript::FrameHasher::new();
        for (y, s) in self.y.iter().zip(&self.shift) {
            h.field(&s.to_le_bytes());
            let bytes: Vec<u8> = y.iter().flat_map(|v| {
                let l = v.to_le_limbs();
                l.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()
            }).collect();
            h.field(&bytes);
        }
        h.finish()
    }
}

/// Sum of `a_k·b_k` over the integers, 256 bits.
fn dot(a: impl Iterator<Item = i128>, b: impl Iterator<Item = i128>) -> Result<I256, String> {
    let mut acc = S256::default();
    for (x, y) in a.zip(b) {
        if x == i128::MIN || y == i128::MIN {
            return Err("product: a factor of −2^127".into());
        }
        acc = acc.checked_add(S256::prod(x, y)).ok_or("product: a sum overflows 256 bits")?;
    }
    Ok(acc.to_i256())
}

/// The products `Y^(p) = X^(p)·W^(p)` over the integers, with every supported factor `0` outside
/// its support (docs/PROTOCOL.md §4.5, §4.6) and the masked positions never read (docs/PROTOCOL.md §4.9). `f` are the witness integers on
/// `D_x` (positions `< n_w^used`), `t(x)` the weight integers on `D_θ`, `ids` the token list.
pub fn exact_products<T: Fn(u64) -> i128 + Sync>(inst: &Instance, ids: &[u64], f: &[i128], t: &T) -> Result<Products, String> {
    let get = |o: Oracle, pos: u64| -> i128 {
        match o {
            Oracle::W => f.get(pos as usize).copied().unwrap_or(0),
            Oracle::Theta => t(pos),
        }
    };
    let mut ys = Vec::with_capacity(inst.prod.len());
    let mut shift = Vec::with_capacity(inst.prod.len());
    for b in &inst.prod {
        let (mm, kk, nn) = (b.m, b.k, b.n);
        shift.push(grid_bits(inst, &b.left) + grid_bits(inst, &b.right));
        let zero = I256::from_i128(0);
        let y: Vec<I256> = match (&b.left, &b.right) {
            (Factor::Committed { oracle: ol, place: pl, support: sl, .. }, Factor::Committed { oracle: or, place: pr, support: sr, .. }) => {
                let x = dense_ints(pl, *sl, mm, kk, |p| get(*ol, p));
                let w = dense_ints(pr, *sr, kk, nn, |p| get(*or, p));
                // W column-major for the dot products.
                let wt: Vec<i128> = (0..(nn * kk) as usize).into_par_iter().map(|i| w[(i % kk as usize) * nn as usize + i / kk as usize]).collect();
                (0..(mm * nn) as usize)
                    .into_par_iter()
                    .map(|ij| {
                        let (i, j) = (ij / nn as usize, ij % nn as usize);
                        dot(x[i * kk as usize..(i + 1) * kk as usize].iter().copied(), wt[j * kk as usize..(j + 1) * kk as usize].iter().copied())
                    })
                    .collect::<Result<_, _>>()?
            }
            (Factor::Public { rule, first, count, stride }, Factor::Committed { oracle: or, place: pr, support: sr, .. }) => {
                let ent = public_entries(*rule, *first, *count, *stride, mm, kk, ids)?;
                let mut y = vec![zero; (mm * nn) as usize];
                for (r, c) in ent {
                    for j in 0..nn {
                        // A packed factor (docs/PROTOCOL.md §3.5.4) has no position off its support: the entry is 0.
                        let v = match pr.piece_of(c, j) {
                            Some(p) if !sr.is_some_and(|s| !s.contains(c, j, nn)) => get(*or, p.pos(c, j)),
                            _ => 0,
                        };
                        let cell = &mut y[(r * nn + j) as usize];
                        *cell = cell.checked_add(I256::from_i128(v)).ok_or("product overflow")?;
                    }
                }
                y
            }
            (Factor::Committed { oracle: ol, place: pl, support: sl, .. }, Factor::Public { rule, first, count, stride }) => {
                let ent = public_entries(*rule, *first, *count, *stride, kk, nn, ids)?;
                let mut y = vec![zero; (mm * nn) as usize];
                for (r, c) in ent {
                    for i in 0..mm {
                        let v = match pl.piece_of(i, r) {
                            Some(p) if !sl.is_some_and(|s| !s.contains(i, r, kk)) => get(*ol, p.pos(i, r)),
                            _ => 0,
                        };
                        let cell = &mut y[(i * nn + c) as usize];
                        *cell = cell.checked_add(I256::from_i128(v)).ok_or("product overflow")?;
                    }
                }
                y
            }
            (Factor::Public { rule: rl, first: fl, count: cl, stride: sl }, Factor::Public { rule: rr, first: fr, count: cr, stride: sr }) => {
                let el = public_entries(*rl, *fl, *cl, *sl, mm, kk, ids)?;
                let er = public_entries(*rr, *fr, *cr, *sr, kk, nn, ids)?;
                let mut y = vec![zero; (mm * nn) as usize];
                for (i, k) in &el {
                    for (k2, j) in &er {
                        if k == k2 {
                            let cell = &mut y[(i * nn + j) as usize];
                            *cell = cell.checked_add(I256::from_i128(1)).ok_or("product overflow")?;
                        }
                    }
                }
                y
            }
        };
        ys.push(y);
    }
    Ok(Products { y: ys, shift })
}

/// The share of the rounding rows in `S` and in `max_r |e_r|` (docs/PROTOCOL.md §4.1): row `(i, j)` of block `p`
/// has `E = g_p·Y_ij + bias_j − Ŷ_ij` and `e = G·E` with `G = D_c²·D_g²`, an integer:
/// `e = g·Y·2^{F_c + 2F_g − shift} + t·2^{2F_c + 2F_g − F_θ} − f·2^{2F_c + 2F_g − F_x}`.
///
/// A supported rounding block (docs/PROTOCOL.md §3.6.2) has rows on its support only, so `S` sums over the
/// kept entries; the product entries off the support (computed, P-full) are read by no row.
pub fn rounding_residuals<T: Fn(u64) -> i128 + Sync>(inst: &Instance, prods: &Products, f: &[i128], t: &T) -> (Integer, Integer) {
    let g = &inst.par.grids;
    let (fc, fg) = (g.f_c, g.f_g());
    let parts: Vec<(Integer, Integer)> = inst
        .round
        .par_iter()
        .flat_map_iter(|rb| -> Box<dyn Iterator<Item = (Integer, Integer)> + '_> {
            let b = &inst.prod[rb.p];
            let (sh_y, sh_t, sh_f) = (fc + 2 * fg - prods.shift[rb.p], 2 * fc + 2 * fg - g.f_theta, 2 * fc + 2 * fg - g.f_x);
            let y = &prods.y[rb.p];
            if rb.support.is_some() {
                // The kept entries, cell by cell; each entry's Ŷ position comes from its cell's piece.
                return Box::new(rb.cells(b).into_iter().map(move |c| {
                    let (mut s, mut mx) = (Integer::new(), Integer::new());
                    for i in c.i0..c.i1 {
                        for j in c.j0..c.j1 {
                            let mut e = Integer::from(rb.g) * i256_to_integer(y[(i * b.n + j) as usize]) << sh_y;
                            if let Some(bp) = &rb.bias {
                                let pos = bp.piece_of(0, j).unwrap().pos(0, j);
                                e += Integer::from(t(pos)) << sh_t;
                            }
                            e -= Integer::from(f[c.out.pos(i, j) as usize]) << sh_f;
                            if e != 0 {
                                let a = e.clone().abs();
                                if a > mx {
                                    mx = a;
                                }
                                s += e.square();
                            }
                        }
                    }
                    (s, mx)
                }));
            }
            Box::new((0..b.m).map(move |i| {
                let (mut s, mut mx) = (Integer::new(), Integer::new());
                for j in 0..b.n {
                    let mut e = Integer::from(rb.g) * i256_to_integer(y[(i * b.n + j) as usize]) << sh_y;
                    if let Some(bp) = &rb.bias {
                        let pos = bp.piece_of(0, j).unwrap().pos(0, j);
                        e += Integer::from(t(pos)) << sh_t;
                    }
                    let pos = rb.out.piece_of(i, j).unwrap().pos(i, j);
                    e -= Integer::from(f[pos as usize]) << sh_f;
                    if e != 0 {
                        let a = e.clone().abs();
                        if a > mx {
                            mx = a;
                        }
                        s += e.square();
                    }
                }
                (s, mx)
            }))
        })
        .collect();
    let (mut s, mut mx) = (Integer::new(), Integer::new());
    for (ps, pm) in parts {
        s += ps;
        if pm > mx {
            mx = pm;
        }
    }
    (s, mx)
}

/// The values over `F_q` of the product columns: `(column, Y_ij)` for every entry of every block.
pub fn product_columns(m: &FieldMont, inst: &Instance, prods: &Products) -> Vec<(u64, Fe)> {
    let two128 = pow2(m, 128);
    inst.prod
        .par_iter()
        .enumerate()
        .flat_map_iter(|(p, b)| {
            let inv = m.inv(pow2(m, prods.shift[p]));
            let y = &prods.y[p];
            (0..b.m).flat_map(move |i| (0..b.n).map(move |j| (b.block.pos(i, j), m.mul(i256_to_field(m, y[(i * b.n + j) as usize], two128), inv))))
        })
        .collect()
}

/// The rounding rows over `F_q`: `(row, g_A(row), g_C(row))` with `g_A = g_p·Y_ij + bias_j`,
/// `g_B = 1`, `g_C = Ŷ_ij`. `ycol` are the product values by column ([`product_columns`]).
pub fn rounding_field<T: Fn(u64) -> i128 + Sync>(m: &FieldMont, inst: &Instance, prods: &Products, f: &[i128], t: &T) -> Vec<(u64, Fe, Fe)> {
    let g = &inst.par.grids;
    let two128 = pow2(m, 128);
    let dc_inv = m.inv(pow2(m, g.f_c));
    let (dt_inv, dx_inv) = (m.inv(pow2(m, g.f_theta)), m.inv(pow2(m, g.f_x)));
    inst.round
        .par_iter()
        .flat_map_iter(|rb| -> Box<dyn Iterator<Item = (u64, Fe, Fe)> + '_> {
            let b = &inst.prod[rb.p];
            let y = &prods.y[rb.p];
            let gf = m.mul(m.from_i128(rb.g), dc_inv);
            let yinv = m.inv(pow2(m, prods.shift[rb.p]));
            // The values of row (i, j): its index, g_A = g_p·Y_ij + bias_j, g_C = Ŷ_ij.
            let entry = move |i: u64, j: u64, row: u64, opos: u64| {
                let yf = m.mul(i256_to_field(m, y[(i * b.n + j) as usize], two128), yinv);
                let mut ga = m.mul(gf, yf);
                if let Some(bp) = &rb.bias {
                    let pos = bp.piece_of(0, j).unwrap().pos(0, j);
                    ga = m.add(ga, m.mul(m.from_i128(t(pos)), dt_inv));
                }
                (row, ga, m.mul(m.from_i128(f[opos as usize]), dx_inv))
            };
            if rb.support.is_some() {
                // A supported block: the rows of the support only.
                return Box::new(rb.supported_entries(b).map(move |(i, j, row, opos)| entry(i, j, row, opos)));
            }
            let rp = rb.rows.pieces[0];
            Box::new((0..b.m).flat_map(move |i| (0..b.n).map(move |j| entry(i, j, rp.pos(i, j), rb.out.piece_of(i, j).unwrap().pos(i, j)))))
        })
        .collect()
}

/// The rounding entries of `T(c) = Σ_i γ^i·M̃_i(α, c)` (the second sum-check's column table): with
/// `w = eq(α, r)` for row `r` of entry `(i, j)`, `A` gives `w·g_p` at the product column and `w`
/// at the bias, `B` gives `γ·w` at `c_one`, `C` gives `γ²·w` at `Ŷ_ij`. `ea[r] = eq(α, r)`.
pub fn add_rounding_to_table(m: &FieldMont, inst: &Instance, ea: &[Fe], gamma: Fe, table: &mut [Fe]) {
    let l = &inst.layout;
    let dc_inv = m.inv(pow2(m, inst.par.grids.f_c));
    let g2 = m.sqr(gamma);
    let mut one = m.zero();
    for rb in &inst.round {
        let b = &inst.prod[rb.p];
        let gf = m.mul(m.from_i128(rb.g), dc_inv);
        let mut put = |i: u64, j: u64, row: u64, opos: u64| {
            let w = ea[row as usize];
            let pc = b.block.pos(i, j) as usize;
            table[pc] = m.add(table[pc], m.mul(w, gf));
            if let Some(bp) = &rb.bias {
                let c = l.theta.col(bp.piece_of(0, j).unwrap().pos(0, j)) as usize;
                table[c] = m.add(table[c], w);
            }
            one = m.add(one, w);
            let c = l.w.col(opos) as usize;
            table[c] = m.add(table[c], m.mul(g2, w));
        };
        if rb.support.is_some() {
            // A supported block: the rows of the support only; a product column off it gets no entry.
            for (i, j, row, opos) in rb.supported_entries(b) {
                put(i, j, row, opos);
            }
            continue;
        }
        let rp = rb.rows.pieces[0];
        for i in 0..b.m {
            for j in 0..b.n {
                put(i, j, rp.pos(i, j), rb.out.piece_of(i, j).unwrap().pos(i, j));
            }
        }
    }
    let c1 = l.c_one as usize;
    table[c1] = m.add(table[c1], m.mul(gamma, one));
}

/// The rounding blocks' part of `(Ã, B̃, C̃)(α, β)` (docs/PROTOCOL.md §4.7.2). With
/// `eq(α, r(i, j)) = ρ_i·ρ'_j` (the row piece) and `eq(β, π(i, j)) = a_i·b_j` (the block piece):
/// - `A`: `g_p·(Σ_i ρ_i·a_i)·(Σ_j ρ'_j·b_j)`, plus the bias `σ_θ(β)·(Σ_i ρ_i)·ṽ_bias(β_θ)` with
///   `v_bias[pos(0, j)] = ρ'_j`;
/// - `B`: `eq(β, c_one)·(Σ_i ρ_i)·(Σ_j ρ'_j)`;
/// - `C`: `σ_w(β)·ṽ_out(β_w)` with `v_out[pos(i, j)] = ρ_i·ρ'_j`.
///
/// One sum over `i` and one over `j` per piece; no term is `M_p·N_p`.
pub fn rounding_eval(m: &FieldMont, inst: &Instance, alpha: &[Fe], beta: &[Fe]) -> [Fe; 3] {
    let l = &inst.layout;
    let dc_inv = m.inv(pow2(m, inst.par.grids.f_c));
    let (s_th, s_w, e_one) = (sigma(m, &l.theta, beta), sigma(m, &l.w, beta), eq_at(m, beta, l.c_one));
    let (bt, bw) = (&beta[..l.theta.k], &beta[..l.w.k]);
    let sum = |v: &[Fe]| v.iter().fold(m.zero(), |s, x| m.add(s, *x));
    let dotf = |a: &[Fe], b: &[Fe]| a.iter().zip(b).fold(m.zero(), |s, (x, y)| m.add(s, m.mul(*x, *y)));
    let mut out = [m.zero(); 3];
    for rb in &inst.round {
        let b = &inst.prod[rb.p];
        if rb.support.is_some() {
            // A supported rounding block (docs/PROTOCOL.md §4.7.3), over its cells.
            let r = supported_eval(m, inst, rb, alpha, beta);
            for (o, x) in out.iter_mut().zip(r) {
                *o = m.add(*o, x);
            }
            continue;
        }
        let (ri, rj) = rb.rows.pieces[0].weights(m, alpha);
        let (ba, bb) = b.block.weights(m, beta);
        let gf = m.mul(m.from_i128(rb.g), dc_inv);
        let (si, sj) = (sum(&ri), sum(&rj));
        let mut a = m.mul(gf, m.mul(dotf(&ri, &ba), dotf(&rj, &bb)));
        if let Some(bp) = &rb.bias {
            let v = eval_claim(m, bp, None, b.n, &[m.one()], &rj, bt);
            a = m.add(a, m.mul(s_th, m.mul(si, v)));
        }
        out[0] = m.add(out[0], a);
        out[1] = m.add(out[1], m.mul(e_one, m.mul(si, sj)));
        out[2] = m.add(out[2], m.mul(s_w, eval_claim(m, &rb.out, None, b.n, &ri, &rj, bw)));
    }
    out
}

/// The part of one **supported** rounding block (docs/PROTOCOL.md §3.6.2) of `(Ã, B̃, C̃)(α, β)`: docs/PROTOCOL.md §4.6, §4.7.3's direct
/// evaluation over the block's cells ([`RoundBlock::cells`]; for packed placements these are the
/// pieces the verifier generates from the rule's parameters). On a cell `I × J`, with
/// `eq(α, row(i, j)) = α^ψ(i)·γ^ψ(j)` (the rows' piece), `eq(β_w, pos(i, j)) = α^φ(i)·γ^φ(j)`
/// (`Ŷ`'s piece), `eq(β, π(i, j)) = a_i·b_j` (the product block's one piece) and
/// `e_j = eq(β_θ, bias(j))`:
///
/// ```text
/// Ã, product columns:  ρ(g_p)·Σ_cells (Σ_i α^ψ(i)·a_i)·(Σ_j γ^ψ(j)·b_j)
/// Ã, bias columns:     σ_θ(β)·Σ_cells (Σ_i α^ψ(i))·(Σ_j γ^ψ(j)·e_j)
/// B̃:                   eq(β, c_one)·Σ_cells (Σ_i α^ψ(i))·(Σ_j γ^ψ(j))
/// C̃:                   σ_w(β)·Σ_cells (Σ_i α^ψ(i)·α^φ(i))·(Σ_j γ^ψ(j)·γ^φ(j))
/// ```
///
/// All sums run over `i ∈ I`, `j ∈ J`. A whole placement's factors are computed once per piece
/// and restricted to each cell; no term is `M_p·N_p`. The rows that the descriptor declares, the
/// digest binds and this function evaluates are the same set: the cells come from the descriptor
/// alone (docs/PROTOCOL.md §4.7.3).
pub fn supported_eval(m: &FieldMont, inst: &Instance, rb: &RoundBlock, alpha: &[Fe], beta: &[Fe]) -> [Fe; 3] {
    let l = &inst.layout;
    let b = &inst.prod[rb.p];
    let (bt, bw) = (&beta[..l.theta.k], &beta[..l.w.k]);
    let zero = m.zero();
    let sum = |v: &[Fe]| v.iter().fold(zero, |s, x| m.add(s, *x));
    let dotf = |a: &[Fe], b: &[Fe]| a.iter().zip(b).fold(zero, |s, (x, y)| m.add(s, m.mul(*x, *y)));
    let (ba, bb) = b.block.weights(m, beta);
    // e_j = eq(β_θ, bias(j)), from the bias placement's pieces (1 × N in Θ).
    let eb: Option<Vec<Fe>> = rb.bias.as_ref().map(|bp| {
        let mut e = vec![zero; b.n as usize];
        for q in &bp.pieces {
            let (a, g) = q.weights(m, bt);
            for (j, gj) in (q.j0..q.j1).zip(&g) {
                e[j as usize] = m.mul(a[0], *gj);
            }
        }
        e
    });
    // A whole placement's weights once per piece; a packed piece's when its cell comes.
    let whole = |pl: &Placement, u: &[Fe]| -> Vec<(Vec<Fe>, Vec<Fe>)> { if pl.is_packed() { vec![] } else { pl.pieces.iter().map(|p| p.weights(m, u)).collect() } };
    let (rows_w, out_w) = (whole(&rb.rows, alpha), whole(&rb.out, bw));
    // The weights of piece `p` restricted to the cell.
    let part = |p: &Piece, cache: Option<&(Vec<Fe>, Vec<Fe>)>, c: &Cell, u: &[Fe]| -> (Vec<Fe>, Vec<Fe>) {
        let (i, j, h, w) = ((c.i0 - p.i0) as usize, (c.j0 - p.j0) as usize, (c.i1 - c.i0) as usize, (c.j1 - c.j0) as usize);
        match cache {
            Some((a, g)) => (a[i..i + h].to_vec(), g[j..j + w].to_vec()),
            None => {
                let (a, g) = p.weights(m, u);
                (a[i..i + h].to_vec(), g[j..j + w].to_vec())
            }
        }
    };
    let add4 = |x: [Fe; 4], y: [Fe; 4]| [m.add(x[0], y[0]), m.add(x[1], y[1]), m.add(x[2], y[2]), m.add(x[3], y[3])];
    let cells = rb.cells(b);
    let s = cells
        .par_iter()
        .with_min_len(16)
        .map(|c| {
            let (ar, gr) = part(&c.rows, rows_w.get(c.rows_idx), c, alpha);
            let (ao, go) = part(&c.out, out_w.get(c.out_idx), c, bw);
            let (bi, bj) = (&ba[c.i0 as usize..c.i1 as usize], &bb[c.j0 as usize..c.j1 as usize]);
            let (si, sj) = (sum(&ar), sum(&gr));
            [
                m.mul(dotf(&ar, bi), dotf(&gr, bj)),
                eb.as_ref().map_or(zero, |e| m.mul(si, dotf(&gr, &e[c.j0 as usize..c.j1 as usize]))),
                m.mul(si, sj),
                m.mul(dotf(&ar, &ao), dotf(&gr, &go)),
            ]
        })
        .reduce(|| [zero; 4], add4);
    let gf = m.mul(m.from_i128(rb.g), m.inv(pow2(m, inst.par.grids.f_c)));
    [
        m.add(m.mul(gf, s[0]), m.mul(sigma(m, &l.theta, beta), s[1])),
        m.mul(eq_at(m, beta, l.c_one), s[2]),
        m.mul(sigma(m, &l.w, beta), s[3]),
    ]
}

/// The block weights of docs/PROTOCOL.md §4.5, §4.6: `a^(p)` (`M_p` entries) and `b^(p)` (`N_p`) from `β`, by the
/// block's one piece (`inner = col` exchanges the roles of `i` and `j`).
pub fn block_weights(m: &FieldMont, b: &ProdBlock, beta: &[Fe]) -> (Vec<Fe>, Vec<Fe>) {
    b.block.weights(m, beta)
}

/// The output of Π_prod for the claim lists: the factor claims on `θ` and on `w`, in the order of
/// docs/PROTOCOL.md §4.5, §4.6 (`p` increasing, left before right).
pub struct FactorClaims {
    pub theta: Vec<Claim>,
    pub w: Vec<Claim>,
}

fn push_claim(fc: &mut FactorClaims, oracle: Oracle, c: Claim) {
    match oracle {
        Oracle::Theta => fc.theta.push(c),
        Oracle::W => fc.w.push(c),
    }
}

/// The factor claim of a committed factor (docs/PROTOCOL.md §4.5, §4.6): `(v, value)` with
/// `v[pos(r, c)] = x_r·y_c` on the support.
fn factor_claim(f: &Factor, cols: u64, x: Vec<Fe>, y: Vec<Fe>, value: Fe) -> Option<(Oracle, Claim)> {
    match f {
        Factor::Committed { oracle, place, support, .. } => {
            Some((*oracle, Claim { vec: ClaimVec::Factor { place: place.clone(), support: *support, cols, x, y }, value }))
        }
        Factor::Public { .. } => None,
    }
}

/// The prover of Π_prod (docs/PROTOCOL.md §4.5, §4.6), right after `ior/final`: the product sum-check on
/// `Σ_p A_p·B_p` with claim `c_0`, then `prod/factors`. `z_theta`, `z_w` are the block values over
/// `F_q` (prefixes), `ids` the token list. Returns the round polynomials, the canonical factor
/// values in message order, and the factor claims.
#[allow(clippy::too_many_arguments)]
pub fn prove_prod(
    m: &FieldMont,
    q: u128,
    tr: &mut Transcript,
    inst: &Instance,
    ids: &[u64],
    beta: &[Fe],
    c0: Fe,
    z_theta: &[Fe],
    z_w: &[Fe],
    honest: bool,
    tm: &mut crate::Timings,
) -> Result<(Vec<Vec<u128>>, Vec<u128>, FactorClaims), String> {
    let t0 = std::time::Instant::now();
    let kappa = inst.kappa();
    let vals = |o: Oracle| -> &[Fe] {
        match o {
            Oracle::Theta => z_theta,
            Oracle::W => z_w,
        }
    };
    let weights: Vec<(Vec<Fe>, Vec<Fe>)> = inst.prod.iter().map(|b| block_weights(m, b, beta)).collect();
    let mut pairs = Vec::with_capacity(inst.prod.len());
    for (b, (a, bw)) in inst.prod.iter().zip(&weights) {
        let av = match &b.left {
            Factor::Committed { oracle, place, support, .. } => left_reduce(m, place, *support, b.k, vals(*oracle), a),
            Factor::Public { rule, first, count, stride } => {
                let mut v = vec![m.zero(); b.k as usize];
                for (r, c) in public_entries(*rule, *first, *count, *stride, b.m, b.k, ids)? {
                    v[c as usize] = m.add(v[c as usize], a[r as usize]);
                }
                v
            }
        };
        let bv = match &b.right {
            // In storage order for the transposed weights (`fast::right_reduce`); the
            // reference is `right_reduce` (`--reference-paths`).
            Factor::Committed { oracle, place, support, .. } if super::fast::reference() => right_reduce(m, place, *support, b.k, b.n, vals(*oracle), bw),
            Factor::Committed { oracle, place, support, .. } => super::fast::right_reduce(m, place, *support, b.k, b.n, vals(*oracle), bw),
            Factor::Public { rule, first, count, stride } => {
                let mut v = vec![m.zero(); b.k as usize];
                for (r, c) in public_entries(*rule, *first, *count, *stride, b.k, b.n, ids)? {
                    v[r as usize] = m.add(v[r as usize], bw[c as usize]);
                }
                v
            }
        };
        pairs.push((av, bv));
    }
    let mut poly = ProdPoly::new(pairs, kappa);
    let (polys, rho, c_kappa) = sumcheck::prove(&mut poly, m, q, tr, "prod/sc", c0);
    let fin = poly.finals(m);
    drop(poly);
    if honest {
        let sum = fin.iter().fold(m.zero(), |s, (x, y)| m.add(s, m.mul(*x, *y)));
        if sum != c_kappa {
            return Err("prover self-check: c_κ ≠ Σ_p â_p·b̂_p (the product columns are not the products of the factors)".into());
        }
    }
    tm.push("Π_prod sum-check", t0);
    let t0 = std::time::Instant::now();
    let mut factors = Vec::new();
    let mut fc = FactorClaims { theta: vec![], w: vec![] };
    for (p, b) in inst.prod.iter().enumerate() {
        let e = eq_range(m, &rho, 0, b.k as usize);
        let (a, bw) = &weights[p];
        let (ahat, bhat) = fin[p];
        if let Some((o, c)) = factor_claim(&b.left, b.k, a.clone(), e.clone(), ahat) {
            factors.push(canon(m, ahat));
            push_claim(&mut fc, o, c);
        }
        if let Some((o, c)) = factor_claim(&b.right, b.n, e, bw.clone(), bhat) {
            factors.push(canon(m, bhat));
            push_claim(&mut fc, o, c);
        }
    }
    tr.absorb("prod/factors", &msg_fes(&factors));
    tm.push("factor values", t0);
    Ok((polys, factors, fc))
}

/// The verifier of Π_prod: the product sum-check, the factor values (computed for public
/// factors, one term per entry), the check `c_κ = Σ_p â_p·b̂_p`, then `prod/factors`. Returns the
/// factor claims for the two lists.
#[allow(clippy::too_many_arguments)]
pub fn verify_prod(
    m: &FieldMont,
    q: u128,
    tr: &mut Transcript,
    inst: &Instance,
    ids: &[u64],
    beta: &[Fe],
    c0: Fe,
    prod_sc: &[Vec<u128>],
    factors: &[u128],
) -> Result<FactorClaims, String> {
    let (rho, c_kappa) = sumcheck::verify(m, q, tr, "prod/sc", prod_sc, inst.kappa(), ProdPoly::DEGREE, c0)?;
    let want: usize = inst.prod.iter().map(|b| b.left.is_committed() as usize + b.right.is_committed() as usize).sum();
    if factors.len() != want {
        if inst.prod.is_empty() {
            return Err("prod/factors: factor values in a proof of an instance with no product block".into());
        }
        return Err(format!("prod/factors: {} values, the instance has {want} committed factors", factors.len()));
    }
    let mut it = factors.iter();
    let mut next = || -> Result<Fe, String> { from_canon(m, *it.next().unwrap()).map_err(|e| format!("prod/factors: {e}")) };
    let mut sum = m.zero();
    let mut fc = FactorClaims { theta: vec![], w: vec![] };
    for b in &inst.prod {
        let (a, bw) = block_weights(m, b, beta);
        let e = eq_range(m, &rho, 0, b.k as usize);
        let ahat = match &b.left {
            Factor::Committed { .. } => next()?,
            Factor::Public { rule, first, count, stride } => public_entries(*rule, *first, *count, *stride, b.m, b.k, ids)?
                .iter()
                .fold(m.zero(), |s, (r, c)| m.add(s, m.mul(a[*r as usize], e[*c as usize]))),
        };
        let bhat = match &b.right {
            Factor::Committed { .. } => next()?,
            Factor::Public { rule, first, count, stride } => public_entries(*rule, *first, *count, *stride, b.k, b.n, ids)?
                .iter()
                .fold(m.zero(), |s, (r, c)| m.add(s, m.mul(e[*r as usize], bw[*c as usize]))),
        };
        sum = m.add(sum, m.mul(ahat, bhat));
        if let Some((o, c)) = factor_claim(&b.left, b.k, a, e.clone(), ahat) {
            push_claim(&mut fc, o, c);
        }
        if let Some((o, c)) = factor_claim(&b.right, b.n, e, bw, bhat) {
            push_claim(&mut fc, o, c);
        }
    }
    if c_kappa != sum {
        if inst.prod.is_empty() {
            return Err("final claims: c_0 ≠ 0 (u_z ≠ ℓ_pub(β) + σ_θ·(y_θ − ω_θ) + σ_w·(y_w − ω_w))".into());
        }
        return Err("Π_prod: the product sum-check's final check c_κ ≠ Σ_p â_p·b̂_p".into());
    }
    tr.absorb("prod/factors", &msg_fes(factors));
    Ok(fc)
}
