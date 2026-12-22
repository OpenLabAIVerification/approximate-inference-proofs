//! The statement of the non-interactive argument under protocol v1 and its digest `H(instance)` (the
//! framing of docs/PROTOCOL.md §6.1; v2's statement is in `v2`).
//!
//! The instance is `X = (A, B, C, in, out)` with every entry `a/D`, plus `D`, `b` and `ε`. The
//! artifact stores `A, B, C` as `i128` numerators over `D` and `z`'s public block likewise.

use std::ops::Range;

use parse::mat::{Matrix, MatrixData};
use rayon::prelude::*;
use rug::{Integer, Rational};
use spain::inputs::{Metadata, R1CSMatrices};
use transcript::{FrameHasher, encode::int_bytes};

/// `D = 2^75`: the artifact's default and the value of every earlier measurement.
pub const D_BITS_DEFAULT: u32 = 75;
/// `b = b̄ = 128` for every instance: the hypothesis is
/// `b ≤ 128` (GPT-2 needs `b = 100`).
/// The honest prover's range check then only rejects what `i128` cannot hold anyway.
pub const B_DEFAULT: u32 = 128;
pub const B_MAX: u32 = 128;
/// `ε = 9·10^{−13}`, the artifact's `MAX_EPSILON`.
pub const EPS_DEFAULT: f64 = 9e-13;

/// `N_X = 2^96`: the parameter bound on every numerator of the instance, the matrices and both
/// `in` and `out` (the format check on public values, docs/PROTOCOL.md §3.8). It is the largest the
/// hypotheses allow, and it is bound in `st₀` through `params`.
pub const N_X_BITS: u32 = 96;

/// `|a| ≤ N_X`.
pub fn within_n_x(a: i128) -> bool {
    a.unsigned_abs() <= 1u128 << N_X_BITS
}

/// `serialize(params)` of `st₀` (docs/PROTOCOL.md §6.1): Π_IOR's parameters (the protocol version, the hash, the
/// round encoding, `N_X`), then the commitment's fields (`ClaimPcs::params_fields`).
pub fn params_bytes(pcs_fields: &[u8]) -> Vec<u8> {
    // `n_x` is the one N_X that the format check (`within_n_x`), the hypothesis check and the
    // error budget (`budget::log_p_u_prime`) use: all read `N_X_BITS` (docs/PROTOCOL.md §6.1).
    let n_x = format!("n_x=2^{N_X_BITS}");
    let mut h = crate::pcs::framed(&["params-v1", "hash=sha256", "rounds=coefficients", &n_x]);
    h.extend_from_slice(pcs_fields);
    h
}

/// The layout of `z`, as the artifact builds it: block 0 is public,
/// block 1 is the committed witness, each padded to `2^{k_w}` entries, so the witness index is the
/// low `k_w` bits of the `z` index and the top bit selects the block (`c* = 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub m: usize,
    pub n: usize,
    pub pub_len: usize,
    pub wit_len: usize,
    /// `k_w`; the committed vector has `n_w = 2^{k_w}` entries.
    pub k_w: usize,
    /// Rounds of the first sum-check, `⌈log m⌉`.
    pub s: usize,
    /// Rounds of the second sum-check, `k_w + 1`.
    pub k: usize,
}

impl Layout {
    pub fn new(meta: &Metadata, m: usize, n: usize) -> Result<Self, String> {
        if meta.num_random_values != 0
            || meta.num_secondary_witness_values != 0
            || meta.num_secondary_constraint_variables != 0
        {
            return Err("out of scope (protocol v1): the instance has verifier randomness or \
                        a secondary witness"
                .into());
        }
        let (pub_len, wit_len) = (meta.num_public_values, meta.num_witness_values);
        if pub_len + wit_len != n {
            return Err(format!("layout: {pub_len} + {wit_len} ≠ n = {n}"));
        }
        if m < 4 || wit_len == 0 || pub_len == 0 {
            return Err("layout: degenerate instance".into());
        }
        let k_w = pub_len.max(wit_len).next_power_of_two().trailing_zeros() as usize;
        Ok(Layout {
            m,
            n,
            pub_len,
            wit_len,
            k_w,
            s: m.next_power_of_two().trailing_zeros() as usize,
            k: k_w + 1,
        })
    }

    pub fn n_w(&self) -> usize {
        1 << self.k_w
    }

    /// The artifact's `metadata.get_ranges()` for this layout.
    pub fn ranges(&self) -> Vec<Range<usize>> {
        vec![0..self.pub_len, self.pub_len..self.pub_len + self.wit_len]
    }
}

/// The digest of an instance's matrices (explicit lists and structured blocks), computed once, the
/// largest `|a|` among all their numerators, and whether there are blocks.
pub struct InstanceDigest {
    pub mats_digest: [u8; 32],
    pub max_abs: u128,
    pub has_blocks: bool,
}

impl InstanceDigest {
    pub fn of(mats: &R1CSMatrices<i128>, blocks: &[crate::blocks::Block]) -> Self {
        // Three independent hashes, so side by side.
        let ((da, ma), ((db, mb), (dc, mc))) = rayon::join(
            || matrix_digest("A", &mats.a),
            || rayon::join(|| matrix_digest("B", &mats.b), || matrix_digest("C", &mats.c)),
        );
        let mut h = FrameHasher::new();
        h.field(b"matrices-v2");
        h.field(&da);
        h.field(&db);
        h.field(&dc);
        // The count, then the descriptors sorted by r₀, each with H(W).
        h.field(&crate::blocks::descriptors_bytes(blocks));
        InstanceDigest {
            mats_digest: h.finish(),
            max_abs: ma.max(mb).max(mc).max(crate::blocks::max_abs_weight(blocks)),
            has_blocks: !blocks.is_empty(),
        }
    }
}

/// Digest of one matrix in canonical sparse form: entries sorted by `(row, col)`, duplicates
/// summed, zeros dropped; each entry as `row u64 ‖ col u64 ‖ numerator i128`, little-endian.
fn matrix_digest(label: &str, m: &Matrix<i128>) -> ([u8; 32], u128) {
    // Entries already in canonical form (strictly increasing (row, col), so no duplicates,
    // and no zeros) are hashed where they are, without the copy, sort and merge below.
    if let MatrixData::COO(v) = m.data() {
        let s = v.as_slice();
        let canonical = s.par_windows(2).all(|w| (w[0].0, w[0].1) < (w[1].0, w[1].1)) && s.par_iter().all(|e| e.2 != 0);
        if model::timing::enabled() {
            model::timing::add(format!("path/digest {label} canonical={canonical}"), 0.0);
        }
        if canonical {
            let max_abs = s.par_iter().map(|e| e.2.unsigned_abs()).max().unwrap_or(0);
            let it = s.iter().map(|(r, c, x)| (*r as u64, *c as u64, *x));
            return (hash_canonical(label, m.height(), m.width(), s.len(), it), max_abs);
        }
    }
    matrix_digest_sorting(label, m)
}

/// The digest of [`matrix_digest`] for entries in any order (the original code, and the
/// reference for the fast path).
fn matrix_digest_sorting(label: &str, m: &Matrix<i128>) -> ([u8; 32], u128) {
    let mut entries: Vec<(u64, u64, i128)> = match m.data() {
        MatrixData::COO(v) => v.iter().map(|(r, c, x)| (*r as u64, *c as u64, *x)).collect(),
        MatrixData::Dense(v) => {
            let w = m.width();
            v.iter().enumerate().map(|(i, x)| ((i / w) as u64, (i % w) as u64, *x)).collect()
        }
    };
    entries.sort_unstable_by_key(|e| (e.0, e.1));
    let mut canon: Vec<(u64, u64, i128)> = Vec::with_capacity(entries.len());
    for (r, c, x) in entries {
        match canon.last_mut() {
            Some(last) if last.0 == r && last.1 == c => {
                last.2 = last.2.checked_add(x).expect("matrix entry overflow");
            }
            _ => canon.push((r, c, x)),
        }
    }
    canon.retain(|e| e.2 != 0);
    let max_abs = canon.iter().map(|e| e.2.unsigned_abs()).max().unwrap_or(0);
    (hash_canonical(label, m.height(), m.width(), canon.len(), canon.iter().copied()), max_abs)
}

/// `H("matrix" ‖ label ‖ height ‖ width ‖ count ‖ entries)`, each entry `row u64 ‖ col u64 ‖
/// numerator i128` little-endian, fed to the hash in buffered pieces (a hash of a stream does not
/// see the piece sizes).
fn hash_canonical(
    label: &str,
    height: usize,
    width: usize,
    len: usize,
    entries: impl Iterator<Item = (u64, u64, i128)>,
) -> [u8; 32] {
    let mut h = FrameHasher::new();
    h.field(b"matrix");
    h.field(label.as_bytes());
    h.field(&(height as u64).to_le_bytes());
    h.field(&(width as u64).to_le_bytes());
    h.field(&(len as u64).to_le_bytes());
    h.begin_field(len as u64 * 32);
    const CHUNK: usize = 1 << 16;
    let mut buf = Vec::with_capacity(CHUNK);
    for (r, c, x) in entries {
        buf.extend_from_slice(&r.to_le_bytes());
        buf.extend_from_slice(&c.to_le_bytes());
        buf.extend_from_slice(&x.to_le_bytes());
        if buf.len() >= CHUNK {
            h.piece(&buf);
            buf.clear();
        }
    }
    h.piece(&buf);
    h.finish()
}

pub fn integer_bytes(x: &Integer) -> Vec<u8> {
    int_bytes(*x < 0, &x.to_digits::<u8>(rug::integer::Order::Lsf))
}

/// The statement apart from the matrices: `D`, `b`, `ε`, the layout and `z`'s public block.
#[derive(Clone, Debug, PartialEq)]
pub struct Statement {
    pub d_bits: u32,
    pub b: u32,
    pub eps: Rational,
    pub layout: Layout,
    /// Numerators over `D` of `z`'s public block (`in`, `out` and the constant 1), `pub_len` long.
    pub public: Vec<i128>,
}

impl Statement {
    /// `H(instance)`: binds `A, B, C`, the layout, the public block, `D`, `b` and `ε`.
    pub fn digest(&self, inst: &InstanceDigest) -> [u8; 32] {
        let l = &self.layout;
        let mut h = FrameHasher::new();
        h.field(b"instance-v1");
        for v in [l.m, l.n, l.pub_len, l.wit_len] {
            h.field(&(v as u64).to_le_bytes());
        }
        h.field(&self.d_bits.to_le_bytes());
        h.field(&self.b.to_le_bytes());
        h.field(&integer_bytes(self.eps.numer()));
        h.field(&integer_bytes(self.eps.denom()));
        h.field(&inst.mats_digest);
        h.begin_field(self.public.len() as u64 * 16);
        for x in &self.public {
            h.piece(&x.to_le_bytes());
        }
        h.finish()
    }

    /// The hypotheses that Π_IOR needs, checked by the verifier.
    pub fn check_hypotheses(&self, inst: &InstanceDigest) -> Result<(), String> {
        let l = &self.layout;
        if l.m as u64 > 1 << 32 || l.n as u64 > 1 << 32 {
            return Err("hypothesis: m, n ≤ 2^32".into());
        }
        if self.d_bits > 96 {
            return Err("hypothesis: D ≤ 2^96".into());
        }
        if self.b == 0 || self.b > B_MAX {
            return Err(format!("hypothesis: 1 ≤ b ≤ {B_MAX}"));
        }
        if inst.max_abs > 1u128 << N_X_BITS {
            return Err("hypothesis: a matrix numerator exceeds N_X = 2^96".into());
        }
        if let Some(j) = self.public.iter().position(|x| !within_n_x(*x)) {
            return Err(format!("statement: public entry {j} has |a| > N_X = 2^96"));
        }
        if self.eps <= 0 {
            return Err("ε must be positive".into());
        }
        if self.public.len() != l.pub_len {
            return Err("statement: public block has the wrong length".into());
        }
        // Blocks put B = 1 on z's first public entry (c_one = 0), which must be the constant 1.
        if inst.has_blocks && self.public.first() != Some(&(1i128 << self.d_bits)) {
            return Err("statement: z's first public entry is not the constant 1".into());
        }
        Ok(())
    }

    /// `0 ≤ J ≤ ε²` exactly, with `J = S / D^8`.
    pub fn eps_ok(&self, s: &Integer) -> bool {
        if *s < 0 {
            return false;
        }
        let d8 = Integer::from(1) << (8 * self.d_bits);
        let lhs = Integer::from(s * self.eps.denom()) * self.eps.denom();
        let rhs = Integer::from(self.eps.numer() * self.eps.numer()) * d8;
        lhs <= rhs
    }

    /// The public block as a file: `"SBST"`, version, length, then `i128` little-endian numerators.
    pub fn public_to_bytes(&self) -> Vec<u8> {
        let mut out = b"SBST".to_vec();
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(self.public.len() as u64).to_le_bytes());
        for x in &self.public {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    pub fn public_from_bytes(bytes: &[u8]) -> Result<Vec<i128>, String> {
        let mut r = transcript::encode::Reader::new(bytes);
        if r.bytes(4)? != b"SBST" || r.u32()? != 1 {
            return Err("statement file: bad header".into());
        }
        let n = r.u64()? as usize;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(i128::from_le_bytes(r.bytes(16)?.try_into().unwrap()));
        }
        r.finished()?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The in-place digest of canonical entries against the sorting digest, and the sorting
    /// digest still used (with the same result) for entries out of order or with duplicates.
    #[test]
    fn canonical_fast_digest_matches_the_sorting_one() {
        use stream::bigvec::BigVec;
        let mut s = 0x853c49e6748fea9bu64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut canon: Vec<(usize, usize, i128)> = Vec::new();
        for r in 0..3000usize {
            let mut c = 0usize;
            for _ in 0..(rnd() % 40) {
                c += 1 + (rnd() % 50) as usize;
                canon.push((r, c, (rnd() as i64 as i128) | 1));
            }
        }
        let mk = |e: Vec<(usize, usize, i128)>| Matrix::new(MatrixData::COO(BigVec::from_vec(e)), 5000, 3000, None, "t".into());
        let m = mk(canon.clone());
        let want = matrix_digest_sorting("A", &m);
        assert_eq!(matrix_digest("A", &m), want);
        // Shuffled, split into duplicates, and with a zero: the same canonical matrix.
        let mut messy = canon.clone();
        messy.reverse();
        let (r, c, x) = messy[7];
        messy[7] = (r, c, x - 5);
        messy.push((r, c, 5));
        messy.push((0, 4999, 0));
        assert_eq!(matrix_digest("A", &mk(messy)), want);
        assert_ne!(matrix_digest("B", &m), want);
    }

    fn st(eps: f64) -> Statement {
        Statement {
            d_bits: 4,
            b: 8,
            eps: Rational::from_f64(eps).unwrap(),
            layout: Layout { m: 4, n: 2, pub_len: 1, wit_len: 1, k_w: 0, s: 2, k: 1 },
            public: vec![1],
        }
    }

    #[test]
    fn params_bytes_are_the_pinned_reference() {
        // Π_IOR's fields, u32-framed, then the commitment's (docs/PROTOCOL.md §6.1).
        let mut want = Vec::new();
        for f in ["params-v1", "hash=sha256", "rounds=coefficients", "n_x=2^96", "clear-pcs-v1"] {
            want.extend_from_slice(&(f.len() as u32).to_le_bytes());
            want.extend_from_slice(f.as_bytes());
        }
        assert_eq!(params_bytes(&crate::pcs::framed(&["clear-pcs-v1"])), want);
        assert!(within_n_x(1i128 << N_X_BITS) && !within_n_x((1i128 << N_X_BITS) + 1));
    }

    #[test]
    fn eps_check_is_exact() {
        // D = 16, so J = S / 2^32. ε = 0.5 gives ε² = 1/4, i.e. S ≤ 2^30.
        let s = st(0.5);
        assert!(s.eps_ok(&Integer::from(1u64 << 30)));
        assert!(!s.eps_ok(&(Integer::from(1u64 << 30) + 1)));
        assert!(s.eps_ok(&Integer::from(0)));
        assert!(!s.eps_ok(&Integer::from(-1)));
    }

    #[test]
    fn public_file_round_trips() {
        let mut s = st(0.5);
        s.public = vec![-5, 0, i128::MAX, i128::MIN];
        let back = Statement::public_from_bytes(&s.public_to_bytes()).unwrap();
        assert_eq!(back, s.public);
        let mut bad = s.public_to_bytes();
        bad.push(0);
        assert!(Statement::public_from_bytes(&bad).is_err());
    }
}
