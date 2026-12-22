//! Ligerito, normalized (docs/PROTOCOL.md §5.9; [Lig] Construction 2.1): an
//! argument for the claim `⟨w_0, t′⟩ = σ_0` on a vector `t′ ∈ K^{2^{n′}}` committed as the
//! level-0 oracle `F = U_0`.
//!
//! **Levels** `i = 0 … r` with `c_0 + k_0 = n′` and `k_{i−1} = c_i + k_i`. Level `i` holds
//! `M_i = Mat_{c_i}(f_{i−1})` (`M_0 = Mat_{c_0}(t′)`), a `2^{k_i} × 2^{c_i}` matrix, and its
//! column encoding `U_i` (`N_i = 4·2^{k_i}` rows, rate 1/4), committed with one Merkle leaf per row.
//! Its sum-check binds the `c_i` lowest variables of `⟨w_i, vec(M_i)⟩`, which folds `M_i` into
//! `f_i = Fold(M_i, α_i)` and `w_i` into `w′_i`.
//!
//! **Transcript labels** (names the protocol leaves open; the order is docs/PROTOCOL.md §6.6's):
//! - `lig/<i>/sc/<j>`, `lig/<i>/sc/<j>/r` (with `lig/<i>/sc/<j>/nonce` when ground): level-`i`
//!   sum-check;
//! - `lig/<i>/root` (for `i ≥ 1`), then `lig/<i−1>/queries`, `lig/<i−1>/v`, `lig/<i>/beta`;
//! - `lig/fin`, then `lig/<r>/queries`;
//! - `lig/<i>/opening` for `i = 0 … r`: the opened rows and Merkle path of level `i`, absorbed
//!   last (no challenge follows; docs/PROTOCOL.md §6.2 absorbs every message).
//!
//! [`verify`] keeps every `w_i` as a full vector (`O(2^{n′})` at level 0), as the protocol allows.
//! [`verify_eq`] (the default verifier of v2's typed
//! openings, `iopp_verify`) takes the claim as `r′` and computes `w′_0` as a product, a
//! table of `2^{k_0}`; levels `1 … r` keep their full vectors. v1's `pcs::verify` keeps [`verify`].

use gf128::Gf128 as K;
use merkle::{Digest, MerkleTree};
use ntt::{Twiddles, encode, encode_rows};
use rayon::prelude::*;
use transcript::Transcript;

use crate::sumcheck::{self, Rounds};
use crate::util::{bind_lows, dot, fold_rows};

/// Rate `1/4`.
pub const LOG_INV_RATE: usize = 2;
/// `t_i = 148` queries per level: `(5/8)^148 < 2^{−100}` (unique decoding, `δ = 3/8`).
pub const QUERIES: usize = 148;
/// Sum-check rounds of a level with `N_i > 2^28` are ground (docs/PROTOCOL.md §6.4, §6.8).
pub const GRIND_FREE_LOG_N: usize = 28;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Params {
    /// `(c_i, k_i)` for `i = 0 … r`.
    pub levels: Vec<(usize, usize)>,
    /// `t_i` for `i = 0 … r`.
    pub queries: Vec<usize>,
}

impl Params {
    /// Checks the shape: `c_0 + k_0 = n′`, `k_{i−1} = c_i + k_i`, every `c_i ≥ 1`.
    pub fn new(n_prime: usize, levels: Vec<(usize, usize)>) -> Result<Self, String> {
        if levels.is_empty() {
            return Err("ligerito: no levels".into());
        }
        if levels[0].0 + levels[0].1 != n_prime {
            return Err(format!("ligerito: c_0 + k_0 = {} ≠ n′ = {n_prime}", levels[0].0 + levels[0].1));
        }
        for i in 1..levels.len() {
            if levels[i].0 + levels[i].1 != levels[i - 1].1 {
                return Err(format!("ligerito: c_{i} + k_{i} ≠ k_{}", i - 1));
            }
        }
        if levels.iter().any(|(c, k)| *c == 0 || k + LOG_INV_RATE > 64) {
            return Err("ligerito: every c_i ≥ 1 and N_i ≤ 2^64".into());
        }
        let queries = vec![QUERIES; levels.len()];
        Ok(Params { levels, queries })
    }

    /// The constraints under which any shape is sound (docs/PROTOCOL.md §5.9), checked
    /// before the shape is used, since the fields are public:
    /// - `c_i ≥ 1`, `c_0 + k_0 = n′` (given) and `k_{i−1} = c_i + k_i`;
    /// - `t_i·log₂(2/(1+ρ)) ≥ 100` with `ρ = 1/4` (docs/PROTOCOL.md §5.9), i.e. `t_i ≥ 148`;
    /// - grinding follows docs/PROTOCOL.md §6.8 when `N_i > 2^28` (`grind_bits` derives it from the shape).
    pub fn check(&self, n_prime: usize) -> Result<(), String> {
        Params::new(n_prime, self.levels.clone())?;
        let rho = 1.0 / (1u64 << LOG_INV_RATE) as f64;
        if self.queries.len() != self.levels.len()
            || self.queries.iter().any(|t| *t as f64 * (2.0 / (1.0 + rho)).log2() < 100.0)
        {
            return Err("ligerito: every level needs t_i·log₂(2/(1+ρ)) ≥ 100 (docs/PROTOCOL.md §5.9)".into());
        }
        Ok(())
    }

    /// The default shape: fold `c_i = 7` variables per level while more than 17 remain, then one
    /// last level that folds down to at most 10 (with `c_r ≥ 3` when possible). `n′ ≤ 13` gives a
    /// single level (Ligero).
    pub fn default_shape(n_prime: usize) -> Self {
        let mut levels = Vec::new();
        let mut k = n_prime;
        while k > 17 {
            levels.push((7, k - 7));
            k -= 7;
        }
        let c = k.saturating_sub(10).max(3.min(k)).max(1).min(k);
        levels.push((c, k - c));
        Params::new(n_prime, levels).expect("default shape is valid")
    }

    /// The shape with the smallest expected proof (`expected_proof_bytes`), over `c_i ∈ [1, 7]`
    /// and keeping every `N_i ≤ 2^28` when that is possible (so no level grinds). The spec leaves
    /// the shape free (docs/PROTOCOL.md §5.9); its suggestion `c_i ∈ [3, 7]`, `k_r ≤ 10` is `default_shape`.
    pub fn compact_shape(n_prime: usize) -> Self {
        // best[k] = (cost, levels) to prove a claim on a vector of dimension 2^k from one level on,
        // counting that level's sum-check and opening and everything after it.
        let mut best: Vec<(f64, Vec<(usize, usize)>)> = Vec::with_capacity(n_prime + 1);
        for k in 0..=n_prime {
            let mut cand: (f64, Vec<(usize, usize)>) = (f64::INFINITY, vec![]);
            for c in 1..=k.min(7) {
                let kk = k - c;
                let log_n = kk + LOG_INV_RATE;
                let grind = log_n > GRIND_FREE_LOG_N;
                if grind && n_prime + LOG_INV_RATE <= GRIND_FREE_LOG_N + 7 {
                    continue;
                }
                let level = level_bytes(c, log_n, QUERIES, grind);
                // Either stop here (send f_fin), or commit the folded vector at a next level.
                let stop = level + 16.0 * (1u64 << kk) as f64;
                if stop < cand.0 {
                    cand = (stop, vec![(c, kk)]);
                }
                if kk >= 1 && best[kk].0.is_finite() {
                    let go = level + 32.0 + 16.0 * QUERIES as f64 + best[kk].0;
                    if go < cand.0 {
                        let mut lv = vec![(c, kk)];
                        lv.extend_from_slice(&best[kk].1);
                        cand = (go, lv);
                    }
                }
            }
            best.push(cand);
        }
        Params::new(n_prime, best[n_prime].1.clone()).expect("compact shape is valid")
    }

    /// The expected proof size in bytes for random queries (exact expectation of the number of
    /// distinct opened rows and of Merkle siblings).
    pub fn expected_proof_bytes(&self) -> f64 {
        let r = self.r();
        let mut total = 16.0 * (1u64 << self.k(r)) as f64;
        for i in 0..=r {
            total += level_bytes(self.c(i), self.log_n(i), self.queries[i], self.grind_bits(i) > 0);
            if i >= 1 {
                total += 32.0 + 16.0 * self.queries[i - 1] as f64;
            }
        }
        total
    }

    pub fn n_prime(&self) -> usize {
        self.levels[0].0 + self.levels[0].1
    }

    /// `r`, the last level.
    pub fn r(&self) -> usize {
        self.levels.len() - 1
    }

    pub fn c(&self, i: usize) -> usize {
        self.levels[i].0
    }

    pub fn k(&self, i: usize) -> usize {
        self.levels[i].1
    }

    /// `log N_i`.
    pub fn log_n(&self, i: usize) -> usize {
        self.k(i) + LOG_INV_RATE
    }

    /// Grinding bits for each sum-check round of level `i`: `max(0, ⌈log N_i⌉ − 28)` (docs/PROTOCOL.md §6.8).
    pub fn grind_bits(&self, i: usize) -> u32 {
        self.log_n(i).saturating_sub(GRIND_FREE_LOG_N) as u32
    }

    /// The twiddles cover every level's domain.
    pub fn twiddles(&self) -> Twiddles {
        Twiddles::new((0..self.levels.len()).map(|i| self.log_n(i)).max().unwrap())
    }
}

/// Expected bytes of one level: its sum-check (`c` rounds of 3 coefficients, plus nonces when
/// ground) and its opening (distinct rows of `2^c` elements, and the Merkle siblings). With `t`
/// uniform queries among `2^{log_n}` leaves, the expected number of distinct nodes at height `h`
/// is `D_h = M_h·(1 − (1 − 1/M_h)^t)` with `M_h = 2^{log_n − h}`, and the siblings at height `h`
/// are `2·D_{h+1} − D_h`.
fn level_bytes(c: usize, log_n: usize, t: usize, grind: bool) -> f64 {
    let d = |h: usize| {
        let m = 2f64.powi((log_n - h) as i32);
        m * (1.0 - (1.0 - 1.0 / m).powi(t as i32))
    };
    let siblings: f64 = (0..log_n).map(|h| 2.0 * d(h + 1) - d(h)).sum();
    let sumcheck = c as f64 * (48.0 + if grind { 8.0 } else { 0.0 });
    sumcheck + d(0) * 16.0 * (1u64 << c) as f64 + 32.0 * siblings
}

/// The prover's level-0 state: `U_0` (row-major, `N_0 × 2^{c_0}`) and its tree.
pub struct CommitState {
    pub u0: Vec<K>,
    tree: MerkleTree,
}

impl CommitState {
    /// The Merkle tree of `U_0` (to store it; docs/PROTOCOL.md §5.2).
    pub fn tree(&self) -> &MerkleTree {
        &self.tree
    }
}

/// What the prover reads of the committed level-0 oracle `U_0`: the rows at the queried positions
/// (for `v_0` and level 0's opening) and their Merkle path. [`CommitState`] holds `U_0` in memory;
/// v2's weight oracle (`typed::store`) reads both from files kept across runs (docs/PROTOCOL.md §5.2). Only
/// `t_i ≤ 148` rows per opening are read, so a row is returned as a copy.
pub trait Level0: Sync {
    /// Row `s` of `U_0`, `width = 2^{c_0}` elements.
    fn row(&self, s: u64, width: usize) -> Vec<K>;
    /// The sibling digests for opening `positions` (as [`MerkleTree::open`]).
    fn path(&self, positions: &[u64]) -> Vec<Digest>;
    /// Called once with level 0's query positions before any of their rows is read: a store on
    /// disk reads them in parallel here instead of one page fault at a time. No effect on bytes.
    fn prefetch(&self, _positions: &[u64], _width: usize) {}
}

impl Level0 for CommitState {
    fn row(&self, s: u64, width: usize) -> Vec<K> {
        self.u0[s as usize * width..(s as usize + 1) * width].to_vec()
    }
    fn path(&self, positions: &[u64]) -> Vec<Digest> {
        self.tree.open(positions)
    }
}

/// `U_0`: the columns of `M_0 = Mat_{c_0}(t′)` encoded. `t′` read row-major with width `2^{c_0}`
/// is `M_0`, since `M_0[y, x] = t′[x + 2^{c_0}·y]` (docs/PROTOCOL.md §0.2).
pub fn encode_level0(p: &Params, tw: &Twiddles, t_prime: &[K]) -> Vec<K> {
    assert_eq!(t_prime.len(), 1 << p.n_prime());
    encode_rows(tw, t_prime, p.k(0), 1 << p.c(0), LOG_INV_RATE)
}

/// Commit to `t′`: the Merkle root of `F = U_0`, one leaf per row (docs/PROTOCOL.md §5.1.4).
pub fn commit(p: &Params, tw: &Twiddles, t_prime: &[K]) -> (Digest, CommitState) {
    let sp = crate::timing::span("commit/2_encode");
    let u0 = encode_level0(p, tw, t_prime);
    drop(sp);
    commit_matrix(p, u0)
}

/// Commit to a given level-0 matrix (an honest one is `encode_level0`; tests pass corrupted ones).
pub fn commit_matrix(p: &Params, u0: Vec<K>) -> (Digest, CommitState) {
    assert_eq!(u0.len(), 1 << (p.log_n(0) + p.c(0)));
    let sp = crate::timing::span("commit/3_merkle_leaves");
    let leaves = merkle::leaf_hashes(&u0, 1 << p.c(0));
    drop(sp);
    let sp = crate::timing::span("commit/4_merkle_nodes");
    let tree = MerkleTree::from_leaves(leaves);
    drop(sp);
    (tree.root(), CommitState { u0, tree })
}

/// The opened rows of one level, for the distinct sorted query positions, and their Merkle path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opening {
    pub rows: Vec<Vec<K>>,
    pub path: Vec<Digest>,
}

impl Opening {
    fn bytes(&self) -> Vec<u8> {
        let mut b: Vec<u8> = self.rows.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        for d in &self.path {
            b.extend_from_slice(d);
        }
        b
    }

    pub fn size_bytes(&self) -> usize {
        16 * self.rows.iter().map(Vec::len).sum::<usize>() + 32 * self.path.len()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    /// The sum-check of each level `0 … r`.
    pub sumchecks: Vec<Rounds>,
    /// The roots of `U_1 … U_r`.
    pub roots: Vec<Digest>,
    /// `v_{i−1}` for `i = 1 … r`: `t_{i−1}` expected symbols each.
    pub v: Vec<Vec<K>>,
    pub f_fin: Vec<K>,
    /// The openings of `U_0 … U_r`.
    pub openings: Vec<Opening>,
}

impl Proof {
    pub fn size_bytes(&self) -> usize {
        self.sumchecks.iter().map(Rounds::size_bytes).sum::<usize>()
            + 32 * self.roots.len()
            + 16 * self.v.iter().map(Vec::len).sum::<usize>()
            + 16 * self.f_fin.len()
            + self.openings.iter().map(Opening::size_bytes).sum::<usize>()
    }
}

fn k_bytes(v: &[K]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `w + Σ_u β^u·g_{i, s_u}`, with powers `β^1 … β^t`, one per position even when positions repeat.
///
/// A generator row is a tensor product (`ntt::Twiddles::generator_row`), so with
/// `j = j_lo + 2^h·j_hi` (`h = ⌊k/2⌋`), `g_s[j] = G_lo(s)[j_lo]·G_hi(s)[j_hi]`, the factors of the
/// bits below `h` and from `h` on. Each entry's sum over the `t` positions is then a dot product of
/// length `t`, `Σ_u (β^u·G_lo(s_u)[j_lo])·G_hi(s_u)[j_hi]`, accumulated unreduced and in
/// parallel over the entries: `t·2^k` products and nothing of size `2^k` allocated, against
/// `2t·2^k` serial products and `t` fresh tables of `2^k` in
/// [`batch_generator_rows_reference`] (7.8 s of the opening at
/// `ℓ = 2^33`). The values are the same.
fn batch_generator_rows(tw: &Twiddles, k: usize, mut w: Vec<K>, positions: &[u64], beta: K) -> Vec<K> {
    let t = positions.len();
    assert_eq!(w.len(), 1 << k, "batch_generator_rows: w");
    if t == 0 {
        return w;
    }
    let h = k / 2;
    let mut pw = Vec::with_capacity(t);
    let mut x = beta;
    for _ in 0..t {
        pw.push(x);
        x *= beta;
    }
    // f[j·t + u] = scale_u · Π_{i ∈ bits(j)} Ŵ_{lo+i}(t_{s_u}) for j < 2^{hi−lo}: u innermost, so
    // that each entry's dot product reads two contiguous runs.
    let factor = |lo: usize, hi: usize, scaled: bool| -> Vec<K> {
        let n = 1usize << (hi - lo);
        let mut f = vec![K::ZERO; n * t];
        let mut g = Vec::with_capacity(n);
        for (u, &s) in positions.iter().enumerate() {
            g.clear();
            g.push(if scaled { pw[u] } else { K::ONE });
            for i in lo..hi {
                let wi = tw.what_at(i, s);
                for j in 0..g.len() {
                    let v = g[j] * wi;
                    g.push(v);
                }
            }
            for (j, v) in g.iter().enumerate() {
                f[j * t + u] = *v;
            }
        }
        f
    };
    let (a, b) = (factor(0, h, true), factor(h, k, false));
    w.par_chunks_mut(1 << h).enumerate().for_each(|(jh, row)| {
        let bj = &b[jh * t..(jh + 1) * t];
        for (jl, x) in row.iter_mut().enumerate() {
            *x += dot(&a[jl * t..(jl + 1) * t], bj);
        }
    });
    w
}

/// The per-position loop that [`batch_generator_rows`] replaces: the reference for
/// its test.
#[cfg(test)]
fn batch_generator_rows_reference(tw: &Twiddles, k: usize, mut w: Vec<K>, positions: &[u64], beta: K) -> Vec<K> {
    let mut pw = beta;
    for &s in positions {
        let g = tw.generator_row(k, s);
        for (a, b) in w.iter_mut().zip(g) {
            *a += pw * b;
        }
        pw *= beta;
    }
    w
}

fn batch_symbols(sigma: K, v: &[K], beta: K) -> K {
    let mut pw = beta;
    let mut acc = sigma;
    for x in v {
        acc += pw * *x;
        pw *= beta;
    }
    acc
}

fn open(u: &[K], width: usize, tree: &MerkleTree, positions: &[u64]) -> Opening {
    let rows = merkle::distinct_sorted(positions)
        .into_iter()
        .map(|s| u[s as usize * width..(s as usize + 1) * width].to_vec())
        .collect();
    Opening { rows, path: tree.open(positions) }
}

/// The opening of level 0 from a [`Level0`] store: the same rows and path as [`open`] on `U_0`.
fn open_level0(state: &dyn Level0, width: usize, positions: &[u64]) -> Opening {
    state.prefetch(positions, width);
    let rows = merkle::distinct_sorted(positions).into_iter().map(|s| state.row(s, width)).collect();
    Opening { rows, path: state.path(positions) }
}

/// The prover. `state` is the commitment to `t′`; `w0` the claim's weights. The claimed value is
/// `⟨w0, t′⟩` and is not an input: it only enters through the transcript the caller has built.
pub fn prove(p: &Params, tw: &Twiddles, state: &CommitState, t_prime: &[K], w0: &[K], tr: &mut Transcript) -> Proof {
    prove_inner(p, tw, state, t_prime, w0, tr, &mut |_, _| {})
}

/// The prover with level 0 read from any [`Level0`] store (v2's weight oracle kept on disk). The
/// same messages as [`prove`] on the same `U_0`.
pub fn prove_level0(p: &Params, tw: &Twiddles, state: &dyn Level0, t_prime: &[K], w0: &[K], tr: &mut Transcript) -> Proof {
    prove_inner(p, tw, state, t_prime, w0, tr, &mut |_, _| {})
}

/// The prover, with a hook that may change `f_fin` (given `w′_r`) before it is sent: tests use it
/// to play a cheating prover that keeps every later message consistent.
pub(crate) fn prove_inner(
    p: &Params,
    tw: &Twiddles,
    state: &dyn Level0,
    t_prime: &[K],
    w0: &[K],
    tr: &mut Transcript,
    tamper_fin: &mut dyn FnMut(&mut Vec<K>, &[K]),
) -> Proof {
    let r = p.r();
    assert_eq!(w0.len(), 1 << p.n_prime());
    let mut sumchecks = Vec::with_capacity(r + 1);
    let (mut roots, mut vs) = (Vec::with_capacity(r), Vec::with_capacity(r));

    // Level 0 (c_0 ≥ 1): the first round reads w0 and t′ in place.
    let sp = crate::timing::span("lig/0_sc");
    let (rounds, alpha, tables) = sumcheck::prove_rounds_borrowed(&[w0, t_prime], p.c(0), p.grind_bits(0), tr, "lig/0/sc");
    drop(sp);
    sumchecks.push(rounds);
    let mut alphas = vec![alpha];
    let [mut w_prev, mut f_prev]: [Vec<K>; 2] = tables.try_into().unwrap();
    // U_i and its tree for i ≥ 1 (U_0 is in `state`).
    let mut levels: Vec<(Vec<K>, MerkleTree)> = Vec::with_capacity(r);
    let mut queries: Vec<Vec<u64>> = Vec::with_capacity(r + 1);

    for i in 1..=r {
        // Commit to M_i = Mat_{c_i}(f_{i−1}).
        let sp = crate::timing::span("lig/1_encode_merkle");
        let u = encode_rows(tw, &f_prev, p.k(i), 1 << p.c(i), LOG_INV_RATE);
        let tree = MerkleTree::from_rows(&u, 1 << p.c(i));
        drop(sp);
        let sp = crate::timing::span("lig/2_rest_of_levels");
        tr.absorb(&format!("lig/{i}/root"), &tree.root());
        roots.push(tree.root());
        let s = tr.challenge_positions(&format!("lig/{}/queries", i - 1), p.log_n(i - 1) as u32, p.queries[i - 1]);
        // v_{i−1,u} = Enc_{i−1}(f_{i−1})[s_u]: the opened row of U_{i−1} folded at α_{i−1}.
        let width = 1 << p.c(i - 1);
        let v: Vec<K> = if i == 1 {
            state.prefetch(&s, width);
            s.iter().map(|&x| fold_rows(&state.row(x, width), &alphas[0])[0]).collect()
        } else {
            let u_prev: &[K] = &levels[i - 2].0;
            s.iter()
                .map(|&x| fold_rows(&u_prev[x as usize * width..(x as usize + 1) * width], &alphas[i - 1])[0])
                .collect()
        };
        tr.absorb(&format!("lig/{}/v", i - 1), &k_bytes(&v));
        vs.push(v);
        let beta = K(tr.challenge_k(&format!("lig/{i}/beta")));
        let w = batch_generator_rows(tw, p.k(i - 1), w_prev, &s, beta);
        queries.push(s);
        levels.push((u, tree));
        // Sum-check of level i over the c_i lowest variables of ⟨w_i, f_{i−1}⟩.
        let mut tables = vec![w, f_prev];
        let (rounds, alpha) = sumcheck::prove_rounds(&mut tables, p.c(i), p.grind_bits(i), tr, &format!("lig/{i}/sc"));
        sumchecks.push(rounds);
        alphas.push(alpha);
        [w_prev, f_prev] = tables.try_into().unwrap();
        drop(sp);
    }

    let mut f_fin = f_prev;
    tamper_fin(&mut f_fin, &w_prev);
    tr.absorb("lig/fin", &k_bytes(&f_fin));
    queries.push(tr.challenge_positions(&format!("lig/{r}/queries"), p.log_n(r) as u32, p.queries[r]));

    let mut openings = Vec::with_capacity(r + 1);
    for (i, s) in queries.iter().enumerate() {
        let op = if i == 0 {
            open_level0(state, 1 << p.c(0), s)
        } else {
            open(&levels[i - 1].0, 1 << p.c(i), &levels[i - 1].1, s)
        };
        tr.absorb(&format!("lig/{i}/opening"), &op.bytes());
        openings.push(op);
    }
    Proof { sumchecks, roots, v: vs, f_fin, openings }
}

/// The verifier for `⟨w0, t′⟩ = sigma0` on the oracle with Merkle root `root0`.
pub fn verify(
    p: &Params,
    tw: &Twiddles,
    root0: &Digest,
    w0: &[K],
    sigma0: K,
    proof: &Proof,
    tr: &mut Transcript,
) -> Result<(), String> {
    if !w0.len().is_power_of_two() {
        return Err("ligerito: w_0 has the wrong length".into());
    }
    // The shape is checked before use (docs/PROTOCOL.md §5.9), against the claim's n′.
    p.check(w0.len().trailing_zeros() as usize)?;
    let r = p.r();
    if proof.sumchecks.len() != r + 1
        || proof.roots.len() != r
        || proof.v.len() != r
        || proof.openings.len() != r + 1
        || proof.f_fin.len() != 1 << p.k(r)
        || (0..r).any(|i| proof.v[i].len() != p.queries[i])
    {
        return Err("ligerito: proof shape does not match the parameters".into());
    }

    // (C1) level 0.
    let (alpha, mut sigma_p) =
        sumcheck::verify_rounds(p.c(0), 2, sigma0, &proof.sumchecks[0], p.grind_bits(0), tr, "lig/0/sc")
            .map_err(|e| format!("(C1) {e}"))?;
    let mut w_p = bind_lows(w0, &alpha);
    let mut alphas = vec![alpha];
    let mut queries: Vec<Vec<u64>> = Vec::with_capacity(r + 1);

    for i in 1..=r {
        tr.absorb(&format!("lig/{i}/root"), &proof.roots[i - 1]);
        let s = tr.challenge_positions(&format!("lig/{}/queries", i - 1), p.log_n(i - 1) as u32, p.queries[i - 1]);
        let v = &proof.v[i - 1];
        tr.absorb(&format!("lig/{}/v", i - 1), &k_bytes(v));
        let beta = K(tr.challenge_k(&format!("lig/{i}/beta")));
        let w = batch_generator_rows(tw, p.k(i - 1), w_p, &s, beta);
        let sigma = batch_symbols(sigma_p, v, beta);
        queries.push(s);
        let (alpha, reduced) = sumcheck::verify_rounds(
            p.c(i),
            2,
            sigma,
            &proof.sumchecks[i],
            p.grind_bits(i),
            tr,
            &format!("lig/{i}/sc"),
        )
        .map_err(|e| format!("(C1) {e}"))?;
        sigma_p = reduced;
        w_p = bind_lows(&w, &alpha);
        alphas.push(alpha);
    }

    tr.absorb("lig/fin", &k_bytes(&proof.f_fin));
    queries.push(tr.challenge_positions(&format!("lig/{r}/queries"), p.log_n(r) as u32, p.queries[r]));
    for (i, op) in proof.openings.iter().enumerate() {
        tr.absorb(&format!("lig/{i}/opening"), &op.bytes());
    }

    // (C4)
    if sigma_p != dot(&w_p, &proof.f_fin) {
        return Err("ligerito (C4): σ′_r ≠ ⟨w′_r, f_fin⟩".into());
    }

    // Openings, then (C2) for i < r and (C3) for i = r.
    let enc_fin = encode(tw, &proof.f_fin, LOG_INV_RATE);
    for i in 0..=r {
        let op = &proof.openings[i];
        let width = 1 << p.c(i);
        if op.rows.iter().any(|row| row.len() != width) {
            return Err(format!("ligerito: level {i}: an opened row has the wrong length"));
        }
        let root = if i == 0 { root0 } else { &proof.roots[i - 1] };
        let rows: Vec<&[K]> = op.rows.iter().map(Vec::as_slice).collect();
        merkle::verify(root, p.log_n(i), &queries[i], &rows, &op.path).map_err(|e| format!("ligerito: level {i}: {e}"))?;
        let distinct = merkle::distinct_sorted(&queries[i]);
        let flat: Vec<K> = op.rows.iter().flatten().copied().collect();
        let folded = fold_rows(&flat, &alphas[i]);
        for (u, s) in queries[i].iter().enumerate() {
            let at = folded[distinct.binary_search(s).unwrap()];
            if i < r {
                if at != proof.v[i][u] {
                    return Err(format!("ligerito (C2): level {i}, query {u}: folded row ≠ v"));
                }
            } else if at != enc_fin[*s as usize] {
                return Err(format!("ligerito (C3): query {u}: folded row ≠ Enc_r(f_fin)"));
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// The verifier of
// the claim `⟨eq(r′, ·), t′⟩ = σ_0` without the vector `w_0 = eq(r′, ·)` of 2^{n′} elements.
// [`verify`] above is unchanged and is the reference; `bitz::iopp_verify` chooses between the two.

/// `bind_lows(eq_table(r′), α)`, the weights `w′_0` of level 0 bound at `α = α_0` (`c_0 = α.len()`
/// variables), without the table of `2^{n′}`: binding variable `i` of `eq(r′, ·)` at `α_i` gives
/// `eq(r′_i, 0) + α_i·(eq(r′_i, 0) + eq(r′_i, 1)) = 1 + r′_i + α_i = eq(r′_i, α_i)` times the rest,
/// so `w′_0 = eq(r′_{<c_0}, α)·eq(r′_{≥c_0}, ·)`, a table of `2^{k_0}`. Field arithmetic is exact,
/// so every entry is the one `bind_lows` computes.
pub fn fold_eq(r_prime: &[K], alpha: &[K]) -> Vec<K> {
    assert!(alpha.len() <= r_prime.len(), "fold_eq: c_0 ≤ n′");
    let c = alpha.len();
    crate::util::eq_table_scaled(&r_prime[c..], crate::util::eq_point(&r_prime[..c], alpha))
}

/// What [`verify_eq_traced`] computed, for `bitz::iopp_verify`'s comparison with [`verify`]: `α_0`
/// and `w′_0`, then per level `i ≥ 1` its positions, `β_i` and `α_i`, then `w′_r` (the weights of
/// (C4)), each once reached.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EqTrace {
    /// Keep copies of `w′_0` and `w′_r` (the comparison sets it; [`verify_eq`] does not).
    pub keep: bool,
    pub alpha0: Vec<K>,
    pub w0_folded: Option<Vec<K>>,
    pub levels: Vec<(Vec<u64>, K, Vec<K>)>,
    /// Whether every level's sum-check passed, so that (C4) was reached.
    pub reached_c4: bool,
    pub w_r: Option<Vec<K>>,
}

/// `bind_lows(t, r)` without first copying `t`: the same values (the first `bind_low` reads `t`
/// instead of a copy of it), one table of `t`'s size fewer.
fn bind_lows_from(t: &[K], r: &[K]) -> Vec<K> {
    match r.split_first() {
        None => t.to_vec(),
        Some((x, rest)) => {
            let mut cur = crate::util::bind_low(t, *x);
            for y in rest {
                cur = crate::util::bind_low(&cur, *y);
            }
            cur
        }
    }
}

/// [`verify`] for `w0 = eq(r′, ·)`, given by `r′`: the same transcript, the same checks
/// (C1)–(C4), Merkle paths, (C2) and (C3) on the same values and the same messages. Level 0's
/// weights are bound as [`fold_eq`] (a table of `2^{k_0}`, never the `2^{n′}` of `w0`); levels
/// `1 … r` are [`verify`]'s.
pub fn verify_eq(p: &Params, tw: &Twiddles, root0: &Digest, r_prime: &[K], sigma0: K, proof: &Proof, tr: &mut Transcript) -> Result<(), String> {
    verify_eq_traced(p, tw, root0, r_prime, sigma0, proof, tr, &mut EqTrace::default())
}

/// [`verify_eq`], recording what it computed in `trace` as it goes (also on rejection).
#[allow(clippy::too_many_arguments)]
pub fn verify_eq_traced(
    p: &Params,
    tw: &Twiddles,
    root0: &Digest,
    r_prime: &[K],
    sigma0: K,
    proof: &Proof,
    tr: &mut Transcript,
    trace: &mut EqTrace,
) -> Result<(), String> {
    // [`verify`]'s first check, that w0's length is a power of two, holds by construction here:
    // w0 = eq(r′, ·) has 2^{n′} entries, n′ = r_prime.len(). The shape is checked before use
    // (docs/PROTOCOL.md §5.9), against the claim's n′, as there.
    p.check(r_prime.len())?;
    let r = p.r();
    if proof.sumchecks.len() != r + 1
        || proof.roots.len() != r
        || proof.v.len() != r
        || proof.openings.len() != r + 1
        || proof.f_fin.len() != 1 << p.k(r)
        || (0..r).any(|i| proof.v[i].len() != p.queries[i])
    {
        return Err("ligerito: proof shape does not match the parameters".into());
    }

    // (C1) level 0.
    let (alpha, mut sigma_p) =
        sumcheck::verify_rounds(p.c(0), 2, sigma0, &proof.sumchecks[0], p.grind_bits(0), tr, "lig/0/sc")
            .map_err(|e| format!("(C1) {e}"))?;
    let mut w_p = fold_eq(r_prime, &alpha);
    trace.alpha0 = alpha.clone();
    if trace.keep {
        trace.w0_folded = Some(w_p.clone());
    }
    let mut alphas = vec![alpha];
    let mut queries: Vec<Vec<u64>> = Vec::with_capacity(r + 1);

    for i in 1..=r {
        tr.absorb(&format!("lig/{i}/root"), &proof.roots[i - 1]);
        let s = tr.challenge_positions(&format!("lig/{}/queries", i - 1), p.log_n(i - 1) as u32, p.queries[i - 1]);
        let v = &proof.v[i - 1];
        tr.absorb(&format!("lig/{}/v", i - 1), &k_bytes(v));
        let beta = K(tr.challenge_k(&format!("lig/{i}/beta")));
        let w = batch_generator_rows(tw, p.k(i - 1), w_p, &s, beta);
        let sigma = batch_symbols(sigma_p, v, beta);
        queries.push(s);
        let (alpha, reduced) = sumcheck::verify_rounds(
            p.c(i),
            2,
            sigma,
            &proof.sumchecks[i],
            p.grind_bits(i),
            tr,
            &format!("lig/{i}/sc"),
        )
        .map_err(|e| format!("(C1) {e}"))?;
        sigma_p = reduced;
        w_p = bind_lows_from(&w, &alpha);
        drop(w);
        trace.levels.push((queries[i - 1].clone(), beta, alpha.clone()));
        alphas.push(alpha);
    }
    trace.reached_c4 = true;
    if trace.keep {
        trace.w_r = Some(w_p.clone());
    }

    tr.absorb("lig/fin", &k_bytes(&proof.f_fin));
    queries.push(tr.challenge_positions(&format!("lig/{r}/queries"), p.log_n(r) as u32, p.queries[r]));
    for (i, op) in proof.openings.iter().enumerate() {
        tr.absorb(&format!("lig/{i}/opening"), &op.bytes());
    }

    // (C4)
    if sigma_p != dot(&w_p, &proof.f_fin) {
        return Err("ligerito (C4): σ′_r ≠ ⟨w′_r, f_fin⟩".into());
    }

    // Openings, then (C2) for i < r and (C3) for i = r.
    let enc_fin = encode(tw, &proof.f_fin, LOG_INV_RATE);
    for i in 0..=r {
        let op = &proof.openings[i];
        let width = 1 << p.c(i);
        if op.rows.iter().any(|row| row.len() != width) {
            return Err(format!("ligerito: level {i}: an opened row has the wrong length"));
        }
        let root = if i == 0 { root0 } else { &proof.roots[i - 1] };
        let rows: Vec<&[K]> = op.rows.iter().map(Vec::as_slice).collect();
        merkle::verify(root, p.log_n(i), &queries[i], &rows, &op.path).map_err(|e| format!("ligerito: level {i}: {e}"))?;
        let distinct = merkle::distinct_sorted(&queries[i]);
        let flat: Vec<K> = op.rows.iter().flatten().copied().collect();
        let folded = fold_rows(&flat, &alphas[i]);
        for (u, s) in queries[i].iter().enumerate() {
            let at = folded[distinct.binary_search(s).unwrap()];
            if i < r {
                if at != proof.v[i][u] {
                    return Err(format!("ligerito (C2): level {i}, query {u}: folded row ≠ v"));
                }
            } else if at != enc_fin[*s as usize] {
                return Err(format!("ligerito (C3): query {u}: folded row ≠ Enc_r(f_fin)"));
            }
        }
    }
    Ok(())
}

/// [`verify`]'s weights from its own functions, for the comparison of `bitz::iopp_verify`: with
/// `w0 = eq_table(&r′)` (`2^{n′}` elements), `w′_0 = bind_lows(w0, α_0)`, then for each level
/// `i ≥ 1` `w_i = batch_generator_rows(w′_{i−1})` and `w′_i = bind_lows(w_i, α_i)`, at the challenges
/// the lean path drew (`trace`). Returns `(w′_0, w′_r)`, with `None` for `w′_r` when the lean path
/// stopped before (C4).
pub fn reference_weights(p: &Params, tw: &Twiddles, r_prime: &[K], trace: &EqTrace) -> (Vec<K>, Option<Vec<K>>) {
    let w0 = crate::util::eq_table(r_prime);
    let mut w = bind_lows(&w0, &trace.alpha0);
    drop(w0);
    let first = w.clone();
    for (i, (s, beta, alpha)) in trace.levels.iter().enumerate() {
        let wi = batch_generator_rows(tw, p.k(i), w, s, *beta);
        w = bind_lows(&wi, alpha);
    }
    (first, trace.reached_c4.then_some(w))
}

#[cfg(test)]
mod tests;
