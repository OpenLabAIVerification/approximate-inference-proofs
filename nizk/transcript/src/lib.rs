//! The BCS (Fiat–Shamir) transcript.
//!
//! Spec: docs/PROTOCOL.md §6: the initial state `st₀` binding the
//! statement (§6.1, §6.2), absorbing messages, challenge streams, and exact rejection sampling for
//! `F_q`, `P`, `P′`, `K` and query positions with a deterministic primality test (§6.3), and
//! grinding (§6.4).
//!
//! **Encoding of hash inputs** (docs/PROTOCOL.md §6.1, §6.2): every
//! field is prefixed by its length as a `u64` little-endian, and every input carries a tag
//! (`"init"`, `"absorb"`, `"chal"`, `"after"`; `"pow"`, `"leaf"`, `"node"`) right
//! after `st`, or first when there is no state. So distinct inputs never share an encoding.
//!
//! Must not depend on any `spain` crate.

pub mod encode;
pub mod prime;

use std::borrow::Cow;

use sha2::{Digest, Sha256};

/// Domain separator of `st₀` (docs/PROTOCOL.md §6.1, §6.2).
pub const DOMAIN: &[u8] = b"spain-bitz-nizk-v1";

/// Domain separator of protocol v2's `st₀` (docs/PROTOCOL.md §6.1).
pub const DOMAIN_V2: &[u8] = b"spain-bitz-nizk-v2";

/// The number of SHA-256 evaluations on whole messages made in this process (every
/// [`hash_frames`] call and every [`FrameHasher::finish`]: the transcript's absorbs, challenge
/// blocks, "after" hashes and grinding checks, every Merkle leaf and node, the instance's digests
/// and the files' re-hashes). The protocol's `N_V` (docs/PROTOCOL.md §2.1) is this count over one verification.
/// A count only: no hashed byte changes.
static SHA256_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`SHA256_CALLS`] so far.
pub fn sha256_calls() -> u64 {
    SHA256_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// SHA-256 of the length-framed concatenation of `fields`.
pub fn hash_frames(fields: &[&[u8]]) -> [u8; 32] {
    SHA256_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut h = Sha256::new();
    for f in fields {
        h.update((f.len() as u64).to_le_bytes());
        h.update(f);
    }
    h.finalize().into()
}

/// Incremental version of [`hash_frames`], for inputs too large to hold in memory at once.
/// A field may be fed in pieces after `begin_field(total_len)`.
pub struct FrameHasher {
    h: Sha256,
}

impl Default for FrameHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameHasher {
    pub fn new() -> Self {
        FrameHasher { h: Sha256::new() }
    }
    pub fn field(&mut self, f: &[u8]) {
        self.h.update((f.len() as u64).to_le_bytes());
        self.h.update(f);
    }
    pub fn begin_field(&mut self, total_len: u64) {
        self.h.update(total_len.to_le_bytes());
    }
    pub fn piece(&mut self, bytes: &[u8]) {
        self.h.update(bytes);
    }
    pub fn finish(self) -> [u8; 32] {
        SHA256_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.h.finalize().into()
    }
}

/// The transcript state `st`, and the label prefix (docs/PROTOCOL.md §6.1, §6.2: `th/` and `w/` for the two BitZ
/// openings). The prefix is empty unless [`Transcript::set_label_prefix`] sets it, so v1's
/// transcripts are byte for byte what they were.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transcript {
    st: [u8; 32],
    prefix: String,
}

/// The challenge stream `R(ctr) = H(st ‖ "chal" ‖ label ‖ ctr)`, `ctr = 0, 1, …`, consumed as bytes.
struct Stream<'a> {
    st: [u8; 32],
    label: &'a str,
    ctr: u64,
    buf: [u8; 32],
    pos: usize,
}

impl<'a> Stream<'a> {
    fn new(st: [u8; 32], label: &'a str) -> Self {
        Stream { st, label, ctr: 0, buf: [0; 32], pos: 32 }
    }

    fn byte(&mut self) -> u8 {
        if self.pos == 32 {
            self.buf =
                hash_frames(&[&self.st, b"chal", self.label.as_bytes(), &self.ctr.to_le_bytes()]);
            self.ctr += 1;
            self.pos = 0;
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        b
    }

    fn take16(&mut self) -> u128 {
        let mut b = [0u8; 16];
        for x in b.iter_mut() {
            *x = self.byte();
        }
        u128::from_le_bytes(b)
    }
}

impl Transcript {
    /// `st₀ = H("init" ‖ "spain-bitz-nizk-v1" ‖ serialize(params) ‖ H(instance))`, framed.
    pub fn new(params: &[u8], instance_digest: &[u8; 32]) -> Self {
        Self::new_with_domain(DOMAIN, params, instance_digest)
    }

    /// `st₀ = H("init" ‖ domain ‖ serialize(params) ‖ H(instance))`, framed, with an empty label
    /// prefix. v1 is `domain = DOMAIN`; v2 is [`DOMAIN_V2`].
    pub fn new_with_domain(domain: &[u8], params: &[u8], instance_digest: &[u8; 32]) -> Self {
        Transcript { st: hash_frames(&[b"init", domain, params, instance_digest]), prefix: String::new() }
    }

    /// Prepend `prefix` to the label of every later message and challenge: [`absorb`], every
    /// `challenge_*` function (the challenge stream and its "after" hash), and grinding (the
    /// `"pow"` hash and the absorbed nonce, `<prefix><label>/nonce`). `""` turns it off. docs/PROTOCOL.md §6.4 sets
    /// `th/` for the weight opening and `w/` for the witness opening.
    ///
    /// [`absorb`]: Transcript::absorb
    pub fn set_label_prefix(&mut self, prefix: &str) {
        self.prefix = prefix.to_string();
    }

    /// The current label prefix (`""` by default).
    pub fn label_prefix(&self) -> &str {
        &self.prefix
    }

    /// `label` with the prefix, borrowed when the prefix is empty.
    fn full<'a>(&self, label: &'a str) -> Cow<'a, str> {
        if self.prefix.is_empty() { Cow::Borrowed(label) } else { Cow::Owned(format!("{}{label}", self.prefix)) }
    }

    pub fn state(&self) -> [u8; 32] {
        self.st
    }

    /// `st ← H(st ‖ "absorb" ‖ label ‖ bytes(message))`, the label with its prefix.
    pub fn absorb(&mut self, label: &str, message: &[u8]) {
        let label = self.full(label);
        self.st = hash_frames(&[&self.st, b"absorb", label.as_bytes(), message]);
    }

    /// `st ← H(st ‖ "after" ‖ label ‖ bytes(challenge))`, run after deriving each challenge. Takes
    /// the label with its prefix already applied.
    fn after(&mut self, full_label: &str, challenge: &[u8]) {
        self.st = hash_frames(&[&self.st, b"after", full_label.as_bytes(), challenge]);
    }

    /// An `F_q` element: 16 bytes as a `u128`, accepted if `< q`, else the next 16 bytes.
    pub fn challenge_fq(&mut self, label: &str, q: u128) -> u128 {
        assert!(q > 1);
        let label = &*self.full(label);
        let mut s = Stream::new(self.st, label);
        let c = loop {
            let c = s.take16();
            if c < q {
                break c;
            }
        };
        self.after(label, &c.to_le_bytes());
        c
    }

    /// `q ∈ P`, the primes in `[2^127, 2^128)`: 16 bytes → `c`, set bit 127, accept if prime.
    pub fn challenge_prime_p(&mut self, label: &str) -> u128 {
        let label = &*self.full(label);
        let mut s = Stream::new(self.st, label);
        let c = loop {
            let c = s.take16() | (1u128 << 127);
            if prime::is_prime(c) {
                break c;
            }
        };
        self.after(label, &c.to_le_bytes());
        c
    }

    /// `q′ ∈ P′`, the primes in `[2^{a−1}, 2^a)`, `2 ≤ a ≤ 128`: 16 bytes → `c`, keep the low `a`
    /// bits, set bit `a−1`, accept if prime. Uniform on the candidates, so exact.
    pub fn challenge_prime_bits(&mut self, label: &str, a: u32) -> u128 {
        assert!((2..=128).contains(&a));
        let mask = if a == 128 { u128::MAX } else { (1u128 << a) - 1 };
        let label = &*self.full(label);
        let mut s = Stream::new(self.st, label);
        let c = loop {
            let c = (s.take16() & mask) | (1u128 << (a - 1));
            if prime::is_prime(c) {
                break c;
            }
        };
        self.after(label, &c.to_le_bytes());
        c
    }

    /// A `K = GF(2^128)` element: 16 bytes.
    pub fn challenge_k(&mut self, label: &str) -> u128 {
        let label = &*self.full(label);
        let mut s = Stream::new(self.st, label);
        let c = s.take16();
        self.after(label, &c.to_le_bytes());
        c
    }

    /// `t` query positions in `[0, 2^log_n)`, independent, with replacement (§6.3). Each takes 8
    /// bytes of the stream as a little-endian `u64`, masked to `log_n` bits: exactly uniform.
    /// The positions are absorbed afterwards ("after"), as `u64` little-endian.
    pub fn challenge_positions(&mut self, label: &str, log_n: u32, t: usize) -> Vec<u64> {
        assert!(log_n <= 64);
        let mask = if log_n == 64 { u64::MAX } else { (1u64 << log_n) - 1 };
        let label = &*self.full(label);
        let mut s = Stream::new(self.st, label);
        let pos: Vec<u64> = (0..t)
            .map(|_| {
                let mut b = [0u8; 8];
                for x in b.iter_mut() {
                    *x = s.byte();
                }
                u64::from_le_bytes(b) & mask
            })
            .collect();
        let bytes: Vec<u8> = pos.iter().flat_map(|p| p.to_le_bytes()).collect();
        self.after(label, &bytes);
        pos
    }

    /// `H(st ‖ "pow" ‖ label ‖ nonce)` meets `bits` of grinding when its low `bits` bits, read as a
    /// little-endian integer from the digest's first 16 bytes, are zero (§6.4). Takes the label with
    /// its prefix already applied (docs/PROTOCOL.md §6.2: `th/bitz/mu_prime` in the weight opening).
    fn pow_ok(&self, full_label: &str, bits: u32, nonce: u64) -> bool {
        let h = hash_frames(&[&self.st, b"pow", full_label.as_bytes(), &nonce.to_le_bytes()]);
        let v = u128::from_le_bytes(h[..16].try_into().unwrap());
        bits == 0 || v.trailing_zeros() >= bits
    }

    /// Grinding, prover side (§6.4): after the round's message is absorbed, find the smallest nonce
    /// that meets `bits`, then absorb it (label `<label>/nonce`). The challenge is drawn next.
    pub fn grind(&mut self, label: &str, bits: u32) -> u64 {
        assert!((1..=64).contains(&bits), "grinding bits must be in 1..=64");
        let full = self.full(label);
        let nonce = (0u64..).find(|n| self.pow_ok(&full, bits, *n)).unwrap();
        self.absorb(&format!("{label}/nonce"), &nonce.to_le_bytes());
        nonce
    }

    /// Grinding, verifier side: check the prover's nonce, then absorb it as the prover did.
    pub fn verify_grind(&mut self, label: &str, bits: u32, nonce: u64) -> Result<(), String> {
        assert!((1..=64).contains(&bits), "grinding bits must be in 1..=64");
        if !self.pow_ok(&self.full(label), bits, nonce) {
            return Err(format!("grinding: nonce {nonce} does not meet {bits} bits for {label}"));
        }
        self.absorb(&format!("{label}/nonce"), &nonce.to_le_bytes());
        Ok(())
    }
}

#[cfg(test)]
mod tests;
