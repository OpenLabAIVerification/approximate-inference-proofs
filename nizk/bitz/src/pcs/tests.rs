//! Π_BitZ end to end, given `(q, μ, β_w)`. Completeness; rejection
//! when `μ` is changed, `μ′` breaks either bound, a `μ_col` is out of range, or the committed `f⁺`
//! differs from the one used for `μ` in a single bit.

use super::*;
use crate::testrng::Rng;

struct Inst {
    p: Params,
    tw: Twiddles,
    f_plus: Vec<u128>,
    root: Digest,
    committed: Committed,
    q: u128,
    beta_w: Vec<u128>,
    mu: u128,
}

/// `μ = f̃⁺(β_w) mod q`, directly.
fn claimed_mu(fq: &Fq, f_plus: &[u128], beta_w: &[u128]) -> u128 {
    let e = fq.eq_table(beta_w);
    f_plus.iter().zip(&e).fold(0, |acc, (f, w)| fq.add(acc, fq.mul(f % fq.q, *w)))
}

fn instance(rng: &mut Rng, p: Params) -> Inst {
    let tw = p.lig.twiddles();
    let mask = if p.b == 128 { u128::MAX } else { (1u128 << p.b) - 1 };
    let f_plus: Vec<u128> = (0..1usize << p.k_w).map(|_| rng.k().0 & mask).collect();
    let (root, committed) = commit(&p, &tw, &f_plus).unwrap();
    let q = Transcript::new(b"q", &rng.u64().to_le_bytes().repeat(4).try_into().unwrap()).challenge_prime_p("q");
    let beta_w: Vec<u128> = (0..p.k_w).map(|_| rng.k().0 % q).collect();
    let mu = claimed_mu(&Fq::new(q), &f_plus, &beta_w);
    Inst { p, tw, f_plus, root, committed, q, beta_w, mu }
}

fn start(root: &Digest) -> Transcript {
    let mut tr = Transcript::new(b"bitz-test", &[0; 32]);
    tr.absorb("ior/commitment", root);
    tr
}

fn run(inst: &Inst, cheat: Cheat) -> Proof {
    prove_inner(&inst.p, &inst.tw, &inst.committed, inst.q, &inst.beta_w, &mut start(&inst.root), cheat)
}

fn check(inst: &Inst, mu: u128, proof: &Proof) -> Result<(), String> {
    verify(&inst.p, &inst.tw, &inst.root, inst.q, mu, &inst.beta_w, proof, &mut start(&inst.root))
}

fn shapes() -> Vec<Params> {
    vec![
        Params::new(10, 128).unwrap(),
        Params::new(12, 128).unwrap(),
        Params::new(11, 100).unwrap(),
        Params::new(10, 81).unwrap(),
        Params::new(10, 64).unwrap(),
        Params::new(10, 128).unwrap().with_ligerito(vec![(4, 6), (3, 3)]).unwrap(),
    ]
}

#[test]
fn pibitz_is_complete() {
    let mut rng = Rng(71);
    for p in shapes() {
        let desc = format!("k_w = {}, b = {}, b̄ = {}, L = {}, (r₁, r₂) = ({}, {}), Ligerito {:?}", p.k_w, p.b, p.b_bar, p.l, p.r1, p.r2, p.lig.levels);
        let inst = instance(&mut rng, p);
        let mut tp = start(&inst.root);
        let proof = prove(&inst.p, &inst.tw, &inst.committed, inst.q, &inst.beta_w, &mut tp);
        let mut tv = start(&inst.root);
        assert_eq!(verify(&inst.p, &inst.tw, &inst.root, inst.q, inst.mu, &inst.beta_w, &proof, &mut tv), Ok(()), "{desc}");
        assert_eq!(tp, tv, "{desc}: transcripts agree");
        // Round 1's integer is the claim before reduction.
        assert_eq!(Integer::from(&proof.mu_prime % inst.q), inst.mu);
        assert!(proof.nonce.is_none(), "r₁ ≤ 18 at these sizes: no grinding");
    }
}

#[test]
fn packing_is_the_bits_of_f_plus() {
    let mut rng = Rng(72);
    for p in [Params::new(10, 128).unwrap(), Params::new(10, 64).unwrap(), Params::new(10, 81).unwrap()] {
        let mask = if p.b == 128 { u128::MAX } else { (1u128 << p.b) - 1 };
        let f: Vec<u128> = (0..1usize << p.k_w).map(|_| rng.k().0 & mask).collect();
        let t = pack(&p, &f).unwrap();
        assert_eq!(t.len(), 1 << p.n_prime);
        for _ in 0..500 {
            let x = (rng.u64() as usize) % f.len();
            let tb = (rng.u64() % p.b_bar as u64) as u32;
            let pos = x * p.b_bar as usize + tb as usize;
            let want = tb < p.b && (f[x] >> tb) & 1 == 1;
            assert_eq!(crate::util::bit(&t, pos), want);
        }
        if p.b < 128 {
            let mut bad = f.clone();
            bad[3] |= 1u128 << p.b;
            assert!(pack(&p, &bad).is_err(), "f⁺ ≥ 2^b is refused");
        }
    }
}

#[test]
fn the_tensor_split_reproduces_the_claim() {
    // μ = Σ u1[row]·u2[col]·H[row][col] (mod q), BitZ Lem 4.12.
    let mut rng = Rng(73);
    for p in shapes().into_iter().take(5) {
        let inst = instance(&mut rng, p);
        let fq = Fq::new(inst.q);
        let (u1, u2) = tensor_split(&inst.p, &fq, &inst.beta_w);
        let mut s = 0u128;
        for (row, a) in u1.iter().enumerate() {
            for (col, b) in u2.iter().enumerate() {
                if crate::util::bit(&inst.committed.t_prime, row * inst.p.l2() + col) {
                    s = fq.add(s, fq.mul(*a, *b));
                }
            }
        }
        assert_eq!(s, inst.mu);
        let _ = &inst.f_plus;
    }
}

#[test]
fn a_changed_mu_is_rejected() {
    let mut rng = Rng(74);
    let inst = instance(&mut rng, Params::new(10, 128).unwrap());
    let proof = run(&inst, Cheat::None);
    for d in [1u128, 2, inst.q - 1] {
        let e = check(&inst, (inst.mu + d) % inst.q, &proof).unwrap_err();
        assert!(e.contains("Round 1: μ′ ≢ μ"), "{e}");
    }
}

#[test]
fn a_mu_prime_breaking_either_bound_is_rejected() {
    let mut rng = Rng(75);
    let inst = instance(&mut rng, Params::new(10, 128).unwrap());
    let proof = run(&inst, Cheat::None);
    let fq = Fq::new(inst.q);
    let (u1, u2) = tensor_split(&inst.p, &fq, &inst.beta_w);
    let n_r = *u1.iter().chain(&u2).max().unwrap();
    let bound = Integer::from(Integer::from(n_r) * n_r) << (inst.p.l as u32);
    // The congruence: μ′ + 1.
    let mut bad = proof.clone();
    bad.mu_prime += 1;
    assert!(check(&inst, inst.mu, &bad).unwrap_err().contains("μ′ ≢ μ"));
    // The upper bound, with the congruence kept: the smallest μ′ + k·q above ℓ·N_R².
    let mut bad = proof.clone();
    let k = Integer::from(&bound - &proof.mu_prime) / inst.q + 1;
    bad.mu_prime += k * inst.q;
    assert!(bad.mu_prime > bound);
    assert!(check(&inst, inst.mu, &bad).unwrap_err().contains("∉ [0, ℓ·N_R²]"));
    // The lower bound: a negative μ′ ≡ μ.
    let mut bad = proof.clone();
    let k = Integer::from(&proof.mu_prime / inst.q) + 1;
    bad.mu_prime -= k * inst.q;
    assert!(bad.mu_prime < 0);
    assert!(check(&inst, inst.mu, &bad).unwrap_err().contains("∉ [0, ℓ·N_R²]"));
    // Within both bounds but not the true sum: μ′ + q passes Round 1, and a prover that goes on
    // consistently is caught by Round 2's check modulo q′ (κ₀'s event did not happen).
    let cheat = run(&inst, Cheat::MuPrimePlus(Integer::from(inst.q)));
    assert!(cheat.mu_prime <= bound);
    let e = check(&inst, inst.mu, &cheat).unwrap_err();
    assert!(e.contains("Round 2: Σ_col"), "{e}");
}

#[test]
fn a_column_sum_out_of_range_is_rejected() {
    let mut rng = Rng(76);
    let inst = instance(&mut rng, Params::new(10, 128).unwrap());
    for col in [0usize, 5, inst.p.l2() - 1] {
        // Above (q′−1)·ℓ₁ while keeping the sum modulo q′: the range check.
        let cheat = run(&inst, Cheat::MuColAboveRange { col });
        let e = check(&inst, inst.mu, &cheat).unwrap_err();
        assert!(e.contains(&format!("μ_col[{col}] > (q′−1)·ℓ₁")), "{e}");
        // In range but off by q′: the Round-2 sum still holds, so GKR catches it.
        let cheat = run(&inst, Cheat::MuColPlusQPrime { col });
        let e = check(&inst, inst.mu, &cheat).unwrap_err();
        assert!(e.starts_with("gkr"), "{e}");
    }
}

#[test]
fn a_committed_f_plus_differing_in_one_bit_is_rejected() {
    let mut rng = Rng(77);
    for p in [Params::new(10, 128).unwrap(), Params::new(10, 128).unwrap().with_ligerito(vec![(4, 6), (3, 3)]).unwrap()] {
        let inst = instance(&mut rng, p);
        for _ in 0..3 {
            // Commit to f⁺ with one bit flipped; μ is the claim about the original f⁺.
            let mut flipped = inst.committed.t_prime.clone();
            let pos = (rng.u64() as usize) % (flipped.len() * 128);
            flipped[pos >> 7].0 ^= 1u128 << (pos & 127);
            let (root, committed) = commit_packed(&inst.p, &inst.tw, flipped);
            let other = Inst { root, committed, f_plus: vec![], ..clone_inst(&inst) };
            // (a) The prover works on the committed bits: Round 1 no longer matches μ.
            let proof = run(&other, Cheat::None);
            let e = check(&other, inst.mu, &proof).unwrap_err();
            assert!(e.contains("μ′ ≢ μ"), "{e}");
            // (b) It runs Rounds 1–2, GKR and the ring switch on the original bits, so every
            // claim up to Ligerito's is consistent with μ; Ligerito, on the commitment, rejects.
            let proof = run(&other, Cheat::OtherBits(inst.committed.t_prime.clone()));
            let e = check(&other, inst.mu, &proof).unwrap_err();
            assert!(e.contains("(C1)") || e.contains("ligerito"), "{e}");
        }
    }
}

fn clone_inst(i: &Inst) -> Inst {
    let (root, committed) = commit_packed(&i.p, &i.tw, i.committed.t_prime.clone());
    Inst { p: i.p.clone(), tw: i.p.lig.twiddles(), f_plus: i.f_plus.clone(), root, committed, q: i.q, beta_w: i.beta_w.clone(), mu: i.mu }
}

#[test]
fn proof_bytes_round_trip_and_are_strict() {
    let mut rng = Rng(79);
    for p in [Params::new(10, 128).unwrap(), Params::new(10, 128).unwrap().with_ligerito(vec![(4, 6), (3, 3)]).unwrap()] {
        let inst = instance(&mut rng, p);
        let proof = run(&inst, Cheat::None);
        let b = proof.to_bytes();
        let back = Proof::from_bytes(&b).unwrap();
        assert_eq!(back, proof);
        assert_eq!(check(&inst, inst.mu, &back), Ok(()));
        // Truncation, a trailing byte, a bad header.
        assert!(Proof::from_bytes(&b[..b.len() - 1]).is_err());
        let mut extra = b.clone();
        extra.push(0);
        assert!(Proof::from_bytes(&extra).is_err());
        let mut hdr = b.clone();
        hdr[0] ^= 1;
        assert!(Proof::from_bytes(&hdr).is_err());
        // A huge count is refused before allocating (the μ_col count follows μ′ and the nonce flag).
        let at = 8 + 4 + 1 + proof.mu_prime.significant_bits().div_ceil(8) as usize + 1;
        let mut huge = b.clone();
        huge[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Proof::from_bytes(&huge).unwrap_err().contains("exceeds the remaining input"));
        // Every single-bit flip either fails to decode or decodes to a different proof that the
        // verifier rejects (a sample of positions).
        for i in (0..b.len()).step_by(b.len() / 97 + 1) {
            let mut f = b.clone();
            f[i] ^= 1 << (i % 8);
            if let Ok(q) = Proof::from_bytes(&f) {
                assert_ne!(q, proof);
                assert!(check(&inst, inst.mu, &q).is_err(), "byte {i} flipped and accepted");
            }
        }
    }
}

#[test]
fn input_checks_and_tampering_are_rejected() {
    let mut rng = Rng(78);
    let inst = instance(&mut rng, Params::new(10, 128).unwrap());
    let proof = run(&inst, Cheat::None);
    let p = &inst.p;
    let v = |q: u128, mu: u128, beta: &[u128], pr: &Proof| verify(p, &inst.tw, &inst.root, q, mu, beta, pr, &mut start(&inst.root));
    assert!(v(inst.q + 2, inst.mu, &inst.beta_w, &proof).unwrap_err().contains("q ∉ P"));
    assert!(v((1u128 << 126) + 1, inst.mu, &inst.beta_w, &proof).unwrap_err().contains("q ∉ P"));
    assert!(v(inst.q, inst.q, &inst.beta_w, &proof).is_err(), "μ = q is not canonical");
    assert!(v(inst.q, inst.mu, &inst.beta_w[1..], &proof).is_err());
    let mut b = inst.beta_w.clone();
    b[0] = inst.q;
    assert!(v(inst.q, inst.mu, &b, &proof).is_err());
    let mut bad = proof.clone();
    bad.nonce = Some(0);
    assert!(v(inst.q, inst.mu, &inst.beta_w, &bad).unwrap_err().contains("nonce"));
    let mut bad = proof.clone();
    bad.mu_col.pop();
    assert!(v(inst.q, inst.mu, &inst.beta_w, &bad).is_err());
    // Any change downstream of Round 2.
    let mut bad = proof.clone();
    bad.gkr.layers[0].a0 += K::ONE;
    assert!(v(inst.q, inst.mu, &inst.beta_w, &bad).is_err());
    let mut bad = proof.clone();
    bad.rs.s_prime += K::ONE;
    assert!(v(inst.q, inst.mu, &inst.beta_w, &bad).is_err());
    let mut bad = proof.clone();
    bad.lig.f_fin[0] += K::ONE;
    assert!(v(inst.q, inst.mu, &inst.beta_w, &bad).is_err());
    // A different β_w (the same μ) and a different commitment.
    let mut b = inst.beta_w.clone();
    b[3] = (b[3] + 1) % inst.q;
    assert!(v(inst.q, inst.mu, &b, &proof).is_err());
    let mut other_root = inst.root;
    other_root[0] ^= 1;
    assert!(verify(p, &inst.tw, &other_root, inst.q, inst.mu, &inst.beta_w, &proof, &mut start(&other_root)).is_err());
}
