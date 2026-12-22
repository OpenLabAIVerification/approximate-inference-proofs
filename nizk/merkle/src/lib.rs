//! Merkle trees with one leaf per matrix row, and multi-openings (docs/PROTOCOL.md §5.1.4, §6.5).
//!
//! Hashes use the framed encoding of §6.1 with their tags: leaf `H("leaf" ‖ row bytes)`, node
//! `H("node" ‖ left ‖ right)`, SHA-256. A row's bytes are its `K` elements, 16 bytes each,
//! little-endian. The number of rows is a power of two (`N_i` always is).
//!
//! A multi-opening for a set of positions (any order, repeats allowed, as queries are drawn with
//! replacement) carries the sibling digests the verifier cannot compute, deduplicated, in the
//! order a level-by-level traversal of the sorted distinct positions asks for them.
//!
//! Must not depend on any `spain` crate.

use gf128::Gf128 as K;
use rayon::prelude::*;
use transcript::{FrameHasher, hash_frames};

pub type Digest = [u8; 32];

pub fn leaf_hash(row: &[K]) -> Digest {
    let mut h = FrameHasher::new();
    h.field(b"leaf");
    h.begin_field(row.len() as u64 * 16);
    for x in row {
        h.piece(&x.to_le_bytes());
    }
    h.finish()
}

pub fn node_hash(left: &Digest, right: &Digest) -> Digest {
    hash_frames(&[b"node", left, right])
}

pub struct MerkleTree {
    layers: Vec<Vec<Digest>>, // layers[0] = leaves, last = [root]
}

impl MerkleTree {
    /// One leaf per row of a row-major matrix with `width` columns.
    pub fn from_rows(matrix: &[K], width: usize) -> Self {
        Self::from_leaves(leaf_hashes(matrix, width))
    }

    /// The tree over given leaf digests (a power of two of them): the inner nodes of
    /// [`MerkleTree::from_rows`], separate so that callers can time the two parts.
    pub fn from_leaves(leaves: Vec<Digest>) -> Self {
        assert!(leaves.len().is_power_of_two(), "the number of rows must be a power of two");
        let mut layers = vec![leaves];
        while layers.last().unwrap().len() > 1 {
            let prev = layers.last().unwrap();
            let next: Vec<Digest> = prev.par_chunks(2).map(|p| node_hash(&p[0], &p[1])).collect();
            layers.push(next);
        }
        MerkleTree { layers }
    }

    pub fn root(&self) -> Digest {
        self.layers.last().unwrap()[0]
    }

    pub fn log_n(&self) -> usize {
        self.layers.len() - 1
    }

    /// Every layer, leaves first and the root last (to store the tree; docs/PROTOCOL.md §5.2 keeps the
    /// weight oracle's tree across runs).
    pub fn layers(&self) -> &[Vec<Digest>] {
        &self.layers
    }

    /// The sibling digests for opening `positions`.
    pub fn open(&self, positions: &[u64]) -> Vec<Digest> {
        let known: Vec<(u64, Digest)> =
            distinct_sorted(positions).into_iter().map(|p| (p, self.layers[0][p as usize])).collect();
        let mut proof = Vec::new();
        traverse(known, self.log_n(), |level, idx| {
            let d = self.layers[level][idx as usize];
            proof.push(d);
            Ok(d)
        })
        .expect("prover traversal cannot fail");
        proof
    }
}

/// The leaf digest of every row of a row-major matrix with `width` columns (a power of two of
/// rows).
pub fn leaf_hashes(matrix: &[K], width: usize) -> Vec<Digest> {
    assert!(width > 0 && matrix.len() % width == 0);
    assert!((matrix.len() / width).is_power_of_two(), "the number of rows must be a power of two");
    matrix.par_chunks(width).map(leaf_hash).collect()
}

/// Where layer `h` starts when the layers of a tree with `2^log_n` leaves are stored one after the
/// other, leaves first (`2^{log_n+1} − 1` digests in all, the root last).
pub fn flat_offset(log_n: usize, h: usize) -> usize {
    assert!(h <= log_n);
    (1usize << (log_n + 1)) - (1usize << (log_n + 1 - h))
}

/// The same sibling digests as [`MerkleTree::open`], for a tree given by its stored nodes:
/// `node(level, index)` returns the digest at that level (0 = leaves) and index. Used for a tree
/// kept on disk (docs/PROTOCOL.md §5.2).
pub fn open_with(log_n: usize, positions: &[u64], node: impl Fn(usize, u64) -> Digest) -> Vec<Digest> {
    let known: Vec<(u64, Digest)> = distinct_sorted(positions).into_iter().map(|p| (p, node(0, p))).collect();
    let mut proof = Vec::new();
    traverse(known, log_n, |level, idx| {
        let d = node(level, idx);
        proof.push(d);
        Ok(d)
    })
    .expect("prover traversal cannot fail");
    proof
}

pub fn distinct_sorted(positions: &[u64]) -> Vec<u64> {
    let mut v = positions.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}

/// Climb from the known leaves to the root, asking `sibling(level, index)` for every digest that
/// cannot be computed from the known ones.
fn traverse(
    mut known: Vec<(u64, Digest)>,
    log_n: usize,
    mut sibling: impl FnMut(usize, u64) -> Result<Digest, String>,
) -> Result<Digest, String> {
    if known.is_empty() {
        return Err("merkle: nothing to open".into());
    }
    for level in 0..log_n {
        let mut next = Vec::with_capacity(known.len());
        let mut i = 0;
        while i < known.len() {
            let (idx, h) = known[i];
            if idx & 1 == 0 && i + 1 < known.len() && known[i + 1].0 == idx + 1 {
                next.push((idx >> 1, node_hash(&h, &known[i + 1].1)));
                i += 2;
            } else {
                let s = sibling(level, idx ^ 1)?;
                let parent = if idx & 1 == 0 { node_hash(&h, &s) } else { node_hash(&s, &h) };
                next.push((idx >> 1, parent));
                i += 1;
            }
        }
        known = next;
    }
    Ok(known[0].1)
}

/// Check a multi-opening: `rows` are the opened rows for the distinct sorted positions of
/// `positions`, in that order.
pub fn verify(root: &Digest, log_n: usize, positions: &[u64], rows: &[&[K]], proof: &[Digest]) -> Result<(), String> {
    let distinct = distinct_sorted(positions);
    if distinct.len() != rows.len() {
        return Err(format!("merkle: {} rows for {} distinct positions", rows.len(), distinct.len()));
    }
    if distinct.last().is_some_and(|p| *p >> log_n != 0) {
        return Err("merkle: position out of range".into());
    }
    let known: Vec<(u64, Digest)> = distinct.iter().zip(rows).map(|(p, r)| (*p, leaf_hash(r))).collect();
    let mut it = proof.iter();
    let got = traverse(known, log_n, |_, _| it.next().copied().ok_or_else(|| "merkle: proof too short".to_string()))?;
    if it.next().is_some() {
        return Err("merkle: proof too long".into());
    }
    if &got != root {
        return Err("merkle: root mismatch".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    fn setup(rng: &mut Rng, log_n: usize, w: usize) -> (Vec<K>, MerkleTree) {
        let m: Vec<K> = (0..(w << log_n)).map(|_| K(rng.u64() as u128 | ((rng.u64() as u128) << 64))).collect();
        let t = MerkleTree::from_rows(&m, w);
        (m, t)
    }

    fn rows_for<'a>(m: &'a [K], w: usize, positions: &[u64]) -> Vec<&'a [K]> {
        distinct_sorted(positions).iter().map(|p| &m[*p as usize * w..(*p as usize + 1) * w]).collect()
    }

    #[test]
    fn openings_verify_and_tampering_is_caught() {
        let mut rng = Rng(1);
        for (log_n, w, t) in [(0, 3, 1), (1, 1, 2), (6, 4, 10), (10, 8, 148), (12, 2, 300)] {
            let (m, tree) = setup(&mut rng, log_n, w);
            let positions: Vec<u64> = (0..t).map(|_| rng.u64() % (1 << log_n)).collect(); // with repeats
            let proof = tree.open(&positions);
            let rows = rows_for(&m, w, &positions);
            verify(&tree.root(), log_n, &positions, &rows, &proof).unwrap();
            // A changed row element.
            let mut bad_row = rows[0].to_vec();
            bad_row[0] = bad_row[0] + K::ONE;
            let mut rows2 = rows.clone();
            rows2[0] = &bad_row;
            assert!(verify(&tree.root(), log_n, &positions, &rows2, &proof).is_err());
            // A changed proof digest, a short and a long proof.
            if !proof.is_empty() {
                let mut p2 = proof.clone();
                p2[proof.len() / 2][5] ^= 1;
                assert!(verify(&tree.root(), log_n, &positions, &rows, &p2).is_err());
                assert!(verify(&tree.root(), log_n, &positions, &rows, &proof[1..]).is_err());
            }
            let mut p3 = proof.clone();
            p3.push([0; 32]);
            assert!(verify(&tree.root(), log_n, &positions, &rows, &p3).is_err());
            // Rows claimed for a different position.
            if log_n > 0 {
                let moved: Vec<u64> = positions.iter().map(|p| p ^ 1).collect();
                if distinct_sorted(&moved) != distinct_sorted(&positions) {
                    assert!(verify(&tree.root(), log_n, &moved, &rows, &proof).is_err());
                }
            }
        }
    }

    #[test]
    fn opening_from_stored_layers_equals_the_tree() {
        let mut rng = Rng(3);
        for (log_n, w) in [(0usize, 2usize), (1, 1), (5, 4), (11, 2)] {
            let (_, tree) = setup(&mut rng, log_n, w);
            let flat: Vec<Digest> = tree.layers().iter().flatten().copied().collect();
            assert_eq!(flat.len(), (1 << (log_n + 1)) - 1);
            assert_eq!(flat[flat.len() - 1], tree.root());
            for t in [1usize, 7, 148] {
                let positions: Vec<u64> = (0..t).map(|_| rng.u64() % (1 << log_n)).collect();
                let got = open_with(log_n, &positions, |h, i| flat[flat_offset(log_n, h) + i as usize]);
                assert_eq!(got, tree.open(&positions));
            }
        }
    }

    #[test]
    fn deduplication_shrinks_the_proof() {
        let mut rng = Rng(2);
        let (_, tree) = setup(&mut rng, 10, 1);
        let all: Vec<u64> = (0..1024).collect();
        assert!(tree.open(&all).is_empty(), "opening every leaf needs no sibling");
        assert_eq!(tree.open(&[5]).len(), 10);
        assert_eq!(tree.open(&[4, 5]).len(), 9);
    }

    #[test]
    fn hashes_follow_the_spec_encoding() {
        // Leaf: H(len("leaf") ‖ "leaf" ‖ len(row) ‖ row), node: H(len ‖ "node" ‖ 32 ‖ l ‖ 32 ‖ r).
        let row = [K(1), K(2)];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u128.to_le_bytes());
        bytes.extend_from_slice(&2u128.to_le_bytes());
        assert_eq!(leaf_hash(&row), hash_frames(&[b"leaf", &bytes]));
        let (l, r) = ([1u8; 32], [2u8; 32]);
        assert_ne!(node_hash(&l, &r), node_hash(&r, &l));
    }
}
