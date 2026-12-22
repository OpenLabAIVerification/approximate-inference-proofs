//! Tests of the typed encoding against its definition (docs/PROTOCOL.md §5.1, §5.3), the opening's rejections,
//! the two aborts, the shapes and budgets of a table of sizes, the dummy oracle (docs/PROTOCOL.md §3.9), the parameter
//! bytes (docs/PROTOCOL.md §6.1) and the stored oracle.

use super::*;
use crate::testrng::Rng;
use crate::util::bit;
use ligerito::Level0;

fn q_of(seed: u8) -> u128 {
    Transcript::new(b"q", &[seed; 32]).challenge_prime_p("q")
}

fn rand_rho(rng: &mut Rng, k: usize, q: u128) -> Vec<u128> {
    (0..k).map(|_| rng.k().0 % q).collect()
}

/// Random values of width `b` at `x < n_used`, zero elsewhere, as the block of `2^k`.
fn rand_f(rng: &mut Rng, p: &Params) -> Vec<i128> {
    let mut f = vec![0i128; 1 << p.k];
    for v in f.iter_mut().take(p.n_used as usize) {
        let r = rng.k().0 as i128;
        *v = if p.b == 128 { r } else { r >> (128 - p.b) }; // arithmetic shift: uniform in [−2^{b−1}, 2^{b−1})
    }
    f
}

fn f_plus(p: &Params, f: &[i128]) -> Vec<u128> {
    let half = 1i128 << (p.b - 1);
    (0..p.used_len()).map(|x| (f.get(x).copied().unwrap_or(0) + half) as u128).collect()
}

/// Small shapes: `b` not a power of two, `n_used` not a multiple of `ℓ₁`, one used slot, empty
/// slots, `b = 128`, both splits. `(n_used, b, k, split)`.
const SMALL: [(u64, u32, usize, Split); 7] = [
    (1000, 37, 10, SPLIT_06),  // ℓ₁ = 512, c = 2 (1000 not a multiple of 512)
    (200, 100, 8, SPLIT_06),   // one used slot (c = 1), b = 100
    (1000, 37, 12, SPLIT_05),  // empty slots: 2^12 / ℓ₁ slots, c of them used
    (777, 72, 10, SPLIT_06),   // b_w = 72
    (300, 5, 9, SPLIT_05),     // narrow, many slots
    (500, 128, 9, SPLIT_06),   // b = 128, one slot
    (4096, 8, 12, SPLIT_05),   // the dummy's shape
];

fn small(i: usize, oracle: Oracle) -> Params {
    let (n, b, k, s) = SMALL[i];
    Params::new(oracle, b, n, k, 47, s).unwrap()
}

#[test]
fn shapes_match_the_v0_audit_and_every_budget_holds() {
    // A table of shapes: (n_used, b, k, split) → (r₁, c, r₂, L, grind1).
    let rows: [(u64, u32, usize, Split, usize, u64, usize, usize, u32); 16] = [
        (124_439_808, 38, 27, SPLIT_06, 19, 238, 14, 33, 1), // θ, F_θ = 32
        (124_439_808, 38, 27, SPLIT_05, 16, 1899, 17, 33, 0),
        (124_439_808, 34, 27, SPLIT_06, 19, 238, 13, 32, 1), // θ, F_θ = 28
        (124_439_808, 34, 27, SPLIT_05, 15, 3798, 17, 32, 0),
        (124_439_808, 32, 27, SPLIT_06, 19, 238, 13, 32, 1), // θ, F_θ = 24
        (124_439_808, 32, 27, SPLIT_05, 15, 3798, 17, 32, 0),
        (28_473_298, 72, 25, SPLIT_06, 18, 109, 13, 31, 0), // w, seq-32, v2 layout, F_x = 47
        (28_473_298, 72, 25, SPLIT_05, 15, 869, 16, 31, 0),
        (28_473_298, 88, 25, SPLIT_06, 19, 55, 13, 32, 1), // w, seq-32, v2 layout, F_x = 63
        (28_473_298, 88, 25, SPLIT_05, 15, 869, 17, 32, 0),
        (49_632_128, 72, 26, SPLIT_06, 19, 95, 13, 32, 1), // w, seq-32, an earlier layout, F_x = 47
        (49_632_128, 72, 26, SPLIT_05, 15, 1515, 17, 32, 0),
        (1_723_738, 72, 21, SPLIT_06, 16, 27, 11, 27, 0), // w, seq-2, v2 layout, F_x = 47
        (1_723_738, 72, 21, SPLIT_05, 13, 211, 14, 27, 0),
        (DUMMY_N, DUMMY_B, DUMMY_K, SPLIT_06, 8, 16, 7, 15, 0), // the dummy weight oracle
        (DUMMY_N, DUMMY_B, DUMMY_K, SPLIT_05, 7, 32, 8, 15, 0),
    ];
    for (n, b, k, s, r1, c, r2, l, g) in rows {
        let p = Params::new(Oracle::Theta, b, n, k, 32, s).unwrap();
        assert_eq!((p.r1, p.c, p.r2, p.l, p.grind1), (r1, c, r2, l, g), "n_used = {n}, b = {b}, split {}", s.text());
        assert_eq!(p.a, 128 - r1 as u32);
        assert!(p.c as usize * b as usize <= p.l2(), "c·b ≤ ℓ₂");
        p.assert_budget().unwrap_or_else(|e| panic!("n_used = {n}, b = {b}: {e}"));
        // κ₀ needs its grinding whenever r₁ = 19 (the row is above 2^−100 before it).
        let r = &p.error_budget()[0];
        assert!(r.round.starts_with("θ opening: BitZ Round 1"));
        assert_eq!(r.log2_error > -100.0, p.r1 >= 19, "{r:?}");
    }
    for s in [SPLIT_06, SPLIT_05] {
        let d = Params::dummy_theta(47, s).unwrap();
        assert_eq!((d.n_used, d.b, d.k, d.l), (4096, 8, 12, 15));
        d.assert_budget().unwrap();
        assert!(Params::dummy_theta(63, s).is_ok());
    }
}

#[test]
fn assert_parameters_refuses_what_v2_excludes() {
    assert!(Params::new(Oracle::W, 0, 100, 10, 47, SPLIT_06).is_err(), "b = 0");
    assert!(Params::new(Oracle::W, 129, 100, 10, 47, SPLIT_06).is_err(), "b > 128");
    assert!(Params::new(Oracle::W, 8, 0, 10, 47, SPLIT_06).is_err(), "n_used = 0");
    assert!(Params::new(Oracle::W, 8, 1025, 10, 47, SPLIT_06).is_err(), "n_used > n");
    assert!(Params::new(Oracle::W, 1, 2, 1, 47, SPLIT_06).is_err(), "r₁ ≥ 1 (L₀ = 1)");
    // ℓ₁ ≤ n: 2^9·128 bits with k = 9 gives r₁ = 9 ≤ 9; one more bit of width does not fit k = 8.
    assert!(Params::new(Oracle::W, 128, 256, 8, 47, SPLIT_06).is_ok());
    assert!(Params::new(Oracle::W, 128, 512, 9, 47, Split { num: 9, den: 10 }).is_err(), "ℓ₁ > n");
    // The dummy: width 128 at D_θ = D_x breaks r_0 = 24.
    let wide = Params::new(Oracle::Theta, 128, 4096, 12, 47, SPLIT_06).unwrap();
    assert!(wide.check_dummy().is_err());
    let at_limit = Params::new(Oracle::Theta, 47 + 25, 4096, 12, 47, SPLIT_06).unwrap();
    assert!(at_limit.check_dummy().is_ok(), "b_θ = F_θ + 25 is allowed");
    let over = Params::new(Oracle::Theta, 47 + 26, 4096, 12, 47, SPLIT_06).unwrap();
    assert!(over.check_dummy().is_err(), "b_θ = F_θ + 26 is refused");
    assert!(Params::new(Oracle::W, 8, 4096, 12, 47, SPLIT_06).unwrap().check_dummy().is_err(), "a dummy is a θ oracle");
    assert!(Split::parse("6/10").is_ok() && Split::parse("0.5").unwrap() == SPLIT_05);
    assert!(Split::parse("10/10").is_err() && Split::parse("0/3").is_err());
}

#[test]
fn packing_matches_the_definition() {
    let mut rng = Rng(101);
    for i in 0..SMALL.len() {
        let p = small(i, Oracle::W);
        let f = rand_f(&mut rng, &p);
        let fp = f_plus(&p, &f);
        let packed = pack_signed(&p, &f).unwrap();
        assert_eq!(packed.len(), 1 << p.n_prime);
        let (l2, b) = (p.l2(), p.b as usize);
        for row in 0..p.l1() {
            for col in 0..l2 {
                let want = if col < p.c as usize * b {
                    let (j, t) = (col / b, col % b);
                    (fp[row + p.l1() * j] >> t) & 1 == 1
                } else {
                    false
                };
                assert_eq!(bit(&packed, row * l2 + col), want, "shape {i}: H[{row}][{col}]");
            }
        }
        // The stored form packs the same.
        assert_eq!(pack_plus(&p, &fp).unwrap(), packed);
        if p.b <= 64 {
            let tp = offset_u64(&p, &f).unwrap();
            assert_eq!(tp.iter().map(|x| *x as u128).collect::<Vec<_>>(), fp);
            assert_eq!(pack_plus(&p, &tp).unwrap(), packed);
        }
        // A short f is padded with 0 (f⁺ = 2^{b−1}): same bits.
        assert_eq!(pack_signed(&p, &f[..p.n_used as usize]).unwrap(), packed);
    }
}

#[test]
fn the_honest_prover_aborts_on_width_and_on_empty_slots() {
    let mut rng = Rng(102);
    let p = small(2, Oracle::W); // b = 37, empty slots
    assert!(p.used_len() < 1 << p.k, "the shape has empty slots");
    let f = rand_f(&mut rng, &p);
    assert!(check_values(&p, &f).is_ok());
    let lim = 1i128 << (p.b - 1);
    for bad in [lim, -lim - 1, i128::MAX] {
        let mut g = f.clone();
        g[5] = bad;
        let e = pack_signed(&p, &g).unwrap_err();
        assert!(e.contains("precision error") && e.contains("position 5"), "{e}");
    }
    for ok in [lim - 1, -lim] {
        let mut g = f.clone();
        g[5] = ok;
        assert!(pack_signed(&p, &g).is_ok(), "the ends of the width are allowed");
    }
    // A nonzero value in an empty slot.
    let mut g = f.clone();
    g[p.used_len()] = 1;
    let e = pack_signed(&p, &g).unwrap_err();
    assert!(e.contains("empty slot") && e.contains(&format!("position {}", p.used_len())), "{e}");
    let mut g = f.clone();
    *g.last_mut().unwrap() = -3;
    assert!(pack_signed(&p, &g).unwrap_err().contains("empty slot"));
    // An unused position of a used slot (x ∈ [n_used, c·ℓ₁)) encodes like any other (docs/PROTOCOL.md §5.1.2).
    assert!((p.n_used as usize) < p.used_len());
    let mut g = f.clone();
    g[p.n_used as usize] = 7;
    assert!(pack_signed(&p, &g).is_ok());
    // Too many values for the block.
    assert!(check_values(&p, &vec![0i64; (1 << p.k) + 1]).is_err());
    assert!(offset_u64(&small(1, Oracle::W), &[0i64]).is_err(), "offset_u64 needs b ≤ 64");
}

#[test]
fn the_claim_is_the_tensor_sum_and_mu_prime_reduces_to_it() {
    let mut rng = Rng(103);
    for i in 0..SMALL.len() {
        let p = small(i, Oracle::W);
        let f = rand_f(&mut rng, &p);
        let fp = f_plus(&p, &f);
        let packed = pack_signed(&p, &f).unwrap();
        for seed in 0..3u8 {
            let q = q_of(seed + 10 * i as u8);
            let fq = Fq::new(q);
            let rho = rand_rho(&mut rng, p.k, q);
            let direct = claim_direct(&p, &fq, &rho, &fp);
            assert_eq!(claim(&p, &fq, &rho, |x| fp[x]), direct, "shape {i}: factored claim");
            let (u1, u2) = tensor_split(&p, &fq, &rho);
            assert_eq!((u1.len(), u2.len()), (p.l1(), p.l2()));
            assert!(u2[p.c as usize * p.b as usize..].iter().all(|x| *x == 0), "u2 stops at column c·b");
            // μ = Σ u1[row]·u2[col]·H[row][col] (mod q).
            let mut t = 0u128;
            for (row, a) in u1.iter().enumerate() {
                for (col, b) in u2.iter().enumerate() {
                    if bit(&packed, row * p.l2() + col) {
                        t = fq.add(t, fq.mul(*a, *b));
                    }
                }
            }
            assert_eq!(t, direct, "shape {i}: μ = Σ u1·u2·H");
            let mp = pcs::round1_sum(&p.core(), &packed, &u1, &u2);
            assert_eq!(Integer::from(&mp % q), direct, "μ′ ≡ μ (mod q)");
        }
    }
    // D^{−1}·D = 1.
    let fq = Fq::new(q_of(99));
    assert_eq!(fq.mul(d_inv(&fq, 47), fq.mul(1u128 << 46, 2)), 1);
}

/// Commit, prove and verify; returns what the rejection tests reuse.
struct Run {
    p: Params,
    tw: Twiddles,
    root: Digest,
    c: Committed,
    q: u128,
    rho: Vec<u128>,
    mu: u128,
    proof: Proof,
}

fn start(root: &Digest) -> Transcript {
    let mut t = Transcript::new_with_domain(transcript::DOMAIN_V2, b"typed-test", &[3u8; 32]);
    t.absorb("ior/commitment", root);
    t
}

fn run(p: Params, seed: u64) -> Run {
    let mut rng = Rng(seed);
    let tw = p.lig.twiddles();
    let f = rand_f(&mut rng, &p);
    let fp = f_plus(&p, &f);
    let (root, c) = commit(&p, &tw, pack_signed(&p, &f).unwrap());
    let q = q_of(seed as u8);
    let rho = rand_rho(&mut rng, p.k, q);
    let mu = claim(&p, &Fq::new(q), &rho, |x| fp[x]);
    let proof = prove(&p, &tw, &c.t_prime, &c.state, q, &rho, &mut start(&root));
    Run { p, tw, root, c, q, rho, mu, proof }
}

fn check(r: &Run, mu: u128, rho: &[u128], proof: &Proof) -> Result<(), String> {
    verify(&r.p, &r.tw, &r.root, r.q, mu, rho, proof, &mut start(&r.root))
}

#[test]
fn honest_openings_are_accepted_and_deterministic() {
    for i in 0..SMALL.len() {
        for oracle in [Oracle::Theta, Oracle::W] {
            let r = run(small(i, oracle), 200 + i as u64);
            check(&r, r.mu, &r.rho, &r.proof).unwrap_or_else(|e| panic!("shape {i} ({}): {e}", oracle.name()));
            let again = prove(&r.p, &r.tw, &r.c.t_prime, &r.c.state, r.q, &r.rho, &mut start(&r.root));
            assert_eq!(again, r.proof);
            // The prefix is restored: a transcript with its own prefix keeps it.
            let mut t = start(&r.root);
            t.set_label_prefix("ior/");
            let _ = prove(&r.p, &r.tw, &r.c.t_prime, &r.c.state, r.q, &r.rho, &mut t);
            assert_eq!(t.label_prefix(), "ior/");
            let mut t = start(&r.root);
            t.set_label_prefix("x/");
            let _ = verify(&r.p, &r.tw, &r.root, r.q, r.mu + 1, &r.rho, &r.proof, &mut t);
            assert_eq!(t.label_prefix(), "x/", "restored on rejection too");
        }
    }
}

#[test]
fn a_flipped_bit_a_wrong_claim_and_the_other_prefix_are_rejected() {
    for i in [0usize, 2, 3] {
        let r = run(small(i, Oracle::Theta), 300 + i as u64);
        check(&r, r.mu, &r.rho, &r.proof).unwrap();
        // Wrong μ.
        assert!(check(&r, (r.mu + 1) % r.q, &r.rho, &r.proof).is_err(), "shape {i}: μ + 1");
        // A wrong coordinate of ρ, in the row part and in the slot part.
        for j in [0, r.p.r1 - 1, r.p.r1, r.p.k - 1] {
            let mut rho = r.rho.clone();
            rho[j] = (rho[j] + 1) % r.q;
            assert!(check(&r, r.mu, &rho, &r.proof).is_err(), "shape {i}: ρ[{j}] + 1");
        }
        // A flipped committed bit: the prover runs Rounds 1–2, GKR and the ring switch on bits that
        // differ from the committed ones in one place, claiming their μ (or the honest one), and
        // Ligerito opens the real commitment.
        for (pos, which) in [(5usize, "low bit of x = 0's value"), (r.p.l2() * (r.p.l1() - 1) + 3, "last row")] {
            let mut bits = r.c.t_prime.clone();
            bits[pos >> 7].0 ^= 1u128 << (pos & 127);
            let fq = Fq::new(r.q);
            let (u1, u2) = tensor_split(&r.p, &fq, &r.rho);
            let mu_flipped = Integer::from(&pcs::round1_sum(&r.p.core(), &bits, &u1, &u2) % r.q).to_u128().unwrap();
            assert_ne!(mu_flipped, r.mu);
            let bad = prove_inner(&r.p, &r.tw, &r.c.t_prime, &r.c.state, r.q, &r.rho, &mut start(&r.root), Cheat::OtherBits(bits));
            assert!(check(&r, mu_flipped, &r.rho, &bad).is_err(), "shape {i}: flipped bit ({which}), its own μ");
            assert!(check(&r, r.mu, &r.rho, &bad).is_err(), "shape {i}: flipped bit ({which}), the honest μ");
        }
        // A proof made under the other prefix.
        let other = prove_inner(&r.p, &r.tw, &r.c.t_prime, &r.c.state, r.q, &r.rho, &mut start(&r.root), Cheat::Prefix("w/"));
        assert_ne!(other, r.proof);
        let e = check(&r, r.mu, &r.rho, &other).unwrap_err();
        assert!(!e.is_empty());
        // And a θ proof checked as a w opening of the same shape.
        let as_w = Params { oracle: Oracle::W, ..r.p.clone() };
        assert!(verify(&as_w, &r.tw, &r.root, r.q, r.mu, &r.rho, &r.proof, &mut start(&r.root)).is_err());
        // Input checks.
        assert!(check(&r, r.mu, &r.rho[1..], &r.proof).is_err(), "ρ too short");
        assert!(check(&r, r.q, &r.rho, &r.proof).is_err(), "μ not canonical");
    }
}

/// The weight oracle on disk: written, mapped, and the opening from the map is byte-identical to
/// the opening from memory. Also the dummy's `cm` at both splits, pinned.
#[test]
fn the_stored_oracle_opens_like_the_one_in_memory() {
    let dir = std::env::temp_dir().join(format!("typed-store-test-{}", std::process::id()));
    for i in [0usize, 4] {
        let r = run(small(i, Oracle::Theta), 400 + i as u64);
        let mut rng = Rng(400 + i as u64);
        let f = rand_f(&mut rng, &r.p);
        let tp: Vec<u64> = offset_u64(&r.p, &f).unwrap();
        assert_eq!(pack_plus(&r.p, &tp).unwrap(), r.c.t_prime);
        store::write(&dir, &r.p, &r.root, &tp, &r.c, serde_json::json!({"note": "test"})).unwrap();
        let st = store::open(&dir).unwrap();
        assert_eq!((st.cm, &st.params), (r.root, &r.p));
        assert_eq!(st.t_plus(), &tp[..]);
        assert_eq!(st.packed(), r.c.t_prime);
        let w = 1 << r.p.lig.c(0);
        for s in [0u64, 1, (r.c.state.u0.len() / w) as u64 - 1] {
            assert_eq!(st.row(s, w), r.c.state.row(s, w));
        }
        let n0 = 1u64 << r.p.lig.log_n(0);
        let pos = [3 % n0, 3 % n0, 0, 17 % n0, 9 % n0, n0 - 1];
        assert_eq!(st.path(&pos), r.c.state.path(&pos));
        let mapped = prove(&r.p, &r.tw, &st.packed(), &st, r.q, &r.rho, &mut start(&r.root));
        assert_eq!(mapped, r.proof, "shape {i}: the same proof from the map");
        // A corrupted file is refused at open.
        let mut tree = std::fs::read(dir.join(store::TREE)).unwrap();
        let n = tree.len();
        tree[n - 1] ^= 1;
        std::fs::write(dir.join(store::TREE), &tree).unwrap();
        assert!(store::open(&dir).err().unwrap().contains("root is not cm"));
        std::fs::write(dir.join(store::TREE), &tree[..n - 32]).unwrap();
        assert!(store::open(&dir).err().unwrap().contains("bytes, expected"));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The witness oracle committed to a scratch directory coset by coset has the root, the
/// level-0 rows, the tree and the packed vector of the commitment in memory, and its opening
/// (`prove_lean`: level 0 from the files, the ring switch without its full-size tables) is
/// byte-identical. The files go when the handle is dropped, unless it is told to keep them.
#[test]
fn the_scratch_oracle_commits_and_opens_like_the_one_in_memory() {
    let base = std::env::temp_dir().join(format!("typed-scratch-test-{}", std::process::id()));
    for i in 0..SMALL.len() {
        for (sync, keep) in [(true, false), (false, true)] {
            let r = run(small(i, Oracle::W), 500 + i as u64);
            let cfg = scratch::Config { dir: base.clone(), keep, sync };
            let (root, sc) = scratch::commit(&r.p, &r.tw, r.c.t_prime.clone(), &cfg).unwrap();
            assert_eq!(root, r.root, "shape {i}: the same root");
            assert_eq!(sc.root(), r.root);
            let dir = sc.dir().to_path_buf();
            // The three files are the in-memory commitment's bytes.
            let ks = |v: &[K]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            assert_eq!(std::fs::read(dir.join(store::LEVEL0)).unwrap(), ks(&r.c.state.u0), "shape {i}: level 0");
            assert_eq!(std::fs::read(dir.join(store::PACKED)).unwrap(), ks(&r.c.t_prime), "shape {i}: t′");
            let tree: Vec<u8> = r.c.state.tree().layers().iter().flatten().flatten().copied().collect();
            assert_eq!(std::fs::read(dir.join(store::TREE)).unwrap(), tree, "shape {i}: the tree");
            assert_eq!(sc.packed().unwrap(), r.c.t_prime);
            let w = 1 << r.p.lig.c(0);
            let n0 = 1u64 << r.p.lig.log_n(0);
            for s in [0u64, 1, n0 / 2, n0 - 1] {
                assert_eq!(sc.row(s, w), r.c.state.row(s, w));
            }
            for pos in [vec![0u64], vec![n0 - 1], vec![3 % n0, 3 % n0, 0, 17 % n0, 9 % n0, n0 - 1], (0..n0).collect::<Vec<u64>>()] {
                assert_eq!(sc.path(&pos), r.c.state.path(&pos));
            }
            // The opening from disk, and the lean opening from memory.
            let from_disk = prove_lean(&r.p, &r.tw, &sc.packed().unwrap(), &sc, r.q, &r.rho, &mut start(&r.root));
            assert_eq!(from_disk, r.proof, "shape {i}: the same proof from the scratch files");
            assert_eq!(from_disk.to_bytes(), r.proof.to_bytes());
            let lean = prove_lean(&r.p, &r.tw, &r.c.t_prime, &r.c.state, r.q, &r.rho, &mut start(&r.root));
            assert_eq!(lean, r.proof, "shape {i}: the same proof from the lean ring switch");
            let st = sc.stats();
            let sizes = 16 * r.c.t_prime.len() + 16 * r.c.state.u0.len() + tree.len();
            assert_eq!(st["bytes_written"].as_u64(), Some(sizes as u64));
            assert!(st["bytes_read"].as_u64().unwrap() >= 2 * 16 * r.c.t_prime.len() as u64);
            drop(sc);
            assert_eq!(dir.exists(), keep, "shape {i}: the scratch files are deleted unless kept");
            if keep {
                std::fs::remove_dir_all(&dir).unwrap();
            }
        }
    }
    // Two commitments at once get directories of their own.
    let r = run(small(3, Oracle::W), 77);
    let cfg = scratch::Config { dir: base.clone(), keep: false, sync: false };
    let (_, a) = scratch::commit(&r.p, &r.tw, r.c.t_prime.clone(), &cfg).unwrap();
    let (_, b) = scratch::commit(&r.p, &r.tw, r.c.t_prime.clone(), &cfg).unwrap();
    assert_ne!(a.dir(), b.dir());
    drop((a, b));
    // A scratch directory that cannot be made is an error, not a panic.
    let file = base.join("not-a-directory");
    std::fs::write(&file, b"x").unwrap();
    let bad = scratch::Config { dir: file.clone(), keep: false, sync: false };
    assert!(scratch::commit(&r.p, &r.tw, r.c.t_prime.clone(), &bad).err().unwrap().contains("witness scratch"));
    std::fs::remove_file(&file).unwrap();
    let _ = std::fs::remove_dir(&base);
}

/// The dummy weight oracle (docs/PROTOCOL.md §3.9): 4096 zeros at `b_θ = 8`. Its bits do not depend on `D_θ`, so its
/// `cm` depends only on the split. Pinned here; the micro-benchmarks pin it with their instance.
#[test]
fn the_dummy_weight_oracle_has_its_pinned_cm() {
    for (s, want) in [(SPLIT_06, DUMMY_CM_06), (SPLIT_05, DUMMY_CM_05)] {
        let mut cms = Vec::new();
        for f_x in [47, 63] {
            let p = Params::dummy_theta(f_x, s).unwrap();
            let tw = p.lig.twiddles();
            let packed = pack_signed(&p, &vec![0i64; DUMMY_N as usize]).unwrap();
            assert!(packed.iter().enumerate().all(|(w, x)| {
                // t⁺ = 2^7 everywhere: bit 7 of every 8-bit value, i.e. 0x80 in every byte of a used column.
                let words = p.l2() / 128;
                let used = (p.c as usize * 8).div_ceil(128);
                if w % words < used { x.0 == u128::from_le_bytes([0x80; 16]) } else { x.0 == 0 }
            }));
            cms.push(store::hex(&commit(&p, &tw, packed).0));
        }
        assert_eq!(cms[0], cms[1], "the dummy's cm does not depend on D_θ");
        assert_eq!(cms[0], want, "split {}", s.text());
    }
}

/// The dummy's `cm` at `θ_split = 0.6` and `0.5` (computed by this code, 2026-12-15). They are
/// equal: every value is `t⁺ = 0x80` and every column of `H` is used at both splits (16 slots of 8
/// bits in 128 columns at 0.6, 32 in 256 at 0.5), so the packed vector is the same 256 words of
/// `0x80…80`, and so are `n′ = 8` and the Ligerito shape. The parameter bytes differ (`r₁`, `r₂`,
/// `c`, `θ_split`), so the two transcripts do.
const DUMMY_CM_06: &str = "c4c8c35b0667a5a9068ccd5041ca3fdf4d121bbe2fa8ce7b44925bac56b9f85d";
const DUMMY_CM_05: &str = "c4c8c35b0667a5a9068ccd5041ca3fdf4d121bbe2fa8ce7b44925bac56b9f85d";

/// Known answer for the `bitz-v2` parameter bytes of the weight oracle at `F_θ = 32`, `b_θ = 38`,
/// `θ_split = 0.6`: the fields and the SHA-256 of their `u32`-framed concatenation, computed
/// independently in Python from the field list.
#[test]
fn bitz_v2_parameter_bytes_match_the_pinned_encoding() {
    let p = Params::new(Oracle::Theta, 38, 124_439_808, 27, 32, SPLIT_06).unwrap();
    let want = [
        "bitz-v2", "oracle=theta", "field=gf2^128-ghash", "zeta=x", "b=38", "n_used=124439808", "theta_split=6/10",
        "r1=19", "r2=14", "c=238", "grind1=1", "rate=1/4",
    ];
    let fields = p.fields();
    assert_eq!(&fields[..want.len()], &want);
    eprintln!("ligerito levels at n′ = {}: {:?}; fields {:?}", p.n_prime, p.lig.levels, fields);
    use sha2_for_test::sha256_hex;
    assert_eq!(sha256_hex(&p.bytes()), KAT_SHA, "{fields:?}");
    // The two oracles' blocks differ; the split is in the bytes.
    let w = Params { oracle: Oracle::W, ..p.clone() };
    assert_ne!(w.bytes(), p.bytes());
    assert_ne!(Params::new(Oracle::Theta, 38, 124_439_808, 27, 32, SPLIT_05).unwrap().bytes(), p.bytes());
}

const KAT_SHA: &str = "d4b5e85c0f2f9e8dbc0c0d3f4fa809d923c85c25611b268cb5d87ec8f1f57577";

mod sha2_for_test {
    /// Plain SHA-256 of `b` (no framing: `piece` without `begin_field` feeds the bytes as they are).
    pub fn sha256_hex(b: &[u8]) -> String {
        let mut h = transcript::FrameHasher::new();
        h.piece(b);
        h.finish().iter().map(|x| format!("{x:02x}")).collect()
    }
}
