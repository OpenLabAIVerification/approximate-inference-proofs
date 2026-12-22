//! The two typed oracles of v2 (docs/PROTOCOL.md §5.1–§5.3, §5.10, §5.11), on top of `bitz::typed`.
//!
//! - **`θ`, the weights.** The verifier holds a [`ThetaPin`]: the parameters of the weight
//!   opening and the pinned `cm`. It never takes `cm` from the prover (docs/PROTOCOL.md §3.8, §5.2). The pin is the
//!   dummy of docs/PROTOCOL.md §3.9 (4096 zeros, `b_θ = 8`, `D_θ = D_x`, its `cm` pinned here), or a pin
//!   record (docs/FORMAT.md §8): a store's `cm.json` (`theta-commit`) or the `theta_cm.json` that `ni-v2-theta`
//!   writes next to a micro-benchmark. The prover's side is [`ThetaOracle`]: the dummy, an oracle
//!   built in memory from the instance's weights ([`ThetaOracle::memory`]), or the
//!   store mapped from disk ([`ThetaOracle::stored`]).
//! - **`w`, the per-run witness:** [`WitnessOracle`], committed by every proof: in memory (the
//!   default and the reference), or, with `BITZ_W_STORE=disk`, with its level 0, tree and packed
//!   vector in a scratch directory (`bitz::typed::scratch`), so that nothing of the
//!   commitment is resident between the commitment and the opening. The messages are the same.

use std::path::Path;

use bitz::fq::Fq;
use bitz::typed::{self, Oracle, Params, Split, scratch, store};
use serde_json::Value;
use transcript::Transcript;

/// The dummy weight oracle's `cm` (docs/PROTOCOL.md §3.9). It is
/// the same at both splits: every value is `t⁺ = 2^7` and every column of the bit matrix is used
/// at both, so the packed vector is the same. Its bits do not depend on `D_θ`.
pub const DUMMY_CM: [u8; 32] = [
    0xc4, 0xc8, 0xc3, 0x5b, 0x06, 0x67, 0xa5, 0xa9, 0x06, 0x8c, 0xcd, 0x50, 0x41, 0xca, 0x3f, 0xdf, 0x4d, 0x12, 0x1b, 0xbe, 0x2f, 0xa8,
    0xce, 0x7b, 0x44, 0x92, 0x5b, 0xac, 0x56, 0xb9, 0xf8, 0x5d,
];

/// What the verifier knows of the weight oracle: its parameters and the pinned commitment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThetaPin {
    pub params: Params,
    pub cm: [u8; 32],
    /// Whether this is the dummy of docs/PROTOCOL.md §3.9 (`assert_parameters()` then calls `check_dummy`).
    pub dummy: bool,
}

/// 64 hex digits to 32 bytes. Every character must be a hex digit (
/// `u8::from_str_radix` accepts a sign, so `+f` would pass as a pair and one `cm` would have several texts).
pub fn unhex32(s: &str) -> Result<[u8; 32], String> {
    if s.len() != 64 || !s.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("cm {s:?}: expected 64 hex digits"));
    }
    let mut d = [0u8; 32];
    for (i, x) in d.iter_mut().enumerate() {
        *x = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|e| format!("cm: {e}"))?;
    }
    Ok(d)
}

/// JSON parsed like `serde_json::from_str::<Value>`, except that an object with a duplicate key
/// is refused instead of keeping the last value (the pin record is parsed strictly).
pub fn parse_json_strict(text: &str) -> Result<Value, String> {
    use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
    struct NoDup(Value);
    struct V;
    impl<'de> Visitor<'de> for V {
        type Value = Value;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a JSON value")
        }
        fn visit_bool<E: de::Error>(self, v: bool) -> Result<Value, E> {
            Ok(Value::Bool(v))
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> Result<Value, E> {
            Ok(Value::from(v))
        }
        fn visit_u64<E: de::Error>(self, v: u64) -> Result<Value, E> {
            Ok(Value::from(v))
        }
        fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
            Ok(serde_json::Number::from_f64(v).map_or(Value::Null, Value::Number))
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Value, E> {
            Ok(Value::String(v.to_string()))
        }
        fn visit_string<E: de::Error>(self, v: String) -> Result<Value, E> {
            Ok(Value::String(v))
        }
        fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
            Ok(Value::Null)
        }
        fn visit_none<E: de::Error>(self) -> Result<Value, E> {
            Ok(Value::Null)
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
            let mut v = Vec::new();
            while let Some(NoDup(x)) = seq.next_element()? {
                v.push(x);
            }
            Ok(Value::Array(v))
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
            let mut m = serde_json::Map::new();
            while let Some(k) = map.next_key::<String>()? {
                if m.contains_key(&k) {
                    return Err(de::Error::custom(format!("duplicate key {k:?}")));
                }
                let NoDup(v) = map.next_value()?;
                m.insert(k, v);
            }
            Ok(Value::Object(m))
        }
    }
    impl<'de> Deserialize<'de> for NoDup {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            d.deserialize_any(V).map(NoDup)
        }
    }
    serde_json::from_str::<NoDup>(text).map(|x| x.0).map_err(|e| e.to_string())
}

impl ThetaPin {
    /// The dummy weight oracle for an instance with no model parameter, on the grid `D_θ = D_x`.
    pub fn dummy(f_x: u32, split: Split) -> Result<ThetaPin, String> {
        Ok(ThetaPin { params: Params::dummy_theta(f_x, split)?, cm: DUMMY_CM, dummy: true })
    }

    /// A pin record (docs/FORMAT.md §8): `cm` and the shape from `params`. The shape is re-derived
    /// from `(b, n_used, k, f_bits, theta_split)` and must equal the recorded one field for field,
    /// as the store's `store::open` requires. Returns the pin and the whole record (its `layout` table is
    /// read for the `param` checks).
    pub fn from_record(path: &Path) -> Result<(ThetaPin, Value), String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("weight pin {}: {e}", path.display()))?;
        // Strict where the record is used: no duplicate key anywhere, `params` an
        // object (compared as a whole with the re-derived shape below), `cm` a string of 64 hex
        // digits. Other top-level keys are allowed (a store's record has more).
        let rec: Value = parse_json_strict(&text).map_err(|e| format!("weight pin {}: {e}", path.display()))?;
        if !rec.is_object() || !rec["params"].is_object() {
            return Err("weight pin: the record and its params must be JSON objects".into());
        }
        let pj = &rec["params"];
        let num = |k: &str| pj[k].as_u64().ok_or_else(|| format!("weight pin: params.{k} missing or not an unsigned integer"));
        if pj["oracle"].as_str() != Some("theta") {
            return Err("weight pin: params.oracle is not theta".into());
        }
        let split = Split::parse(pj["theta_split"].as_str().ok_or("weight pin: params.theta_split missing")?)?;
        let small = |k: &str| -> Result<u32, String> { u32::try_from(num(k)?).map_err(|_| format!("weight pin: params.{k} out of range")) };
        let p = Params::new(Oracle::Theta, small("b")?, num("n_used")?, small("k")? as usize, small("f_bits")?, split)?;
        if store::params_json(&p) != *pj {
            return Err("weight pin: the recorded shape is not the one its parameters derive".into());
        }
        let cm = unhex32(rec["cm"].as_str().ok_or("weight pin: cm missing")?)?;
        Ok((ThetaPin { params: p, cm, dummy: false }, rec))
    }
}

enum ThetaKind {
    /// The dummy, committed in memory (it is tiny).
    Dummy { committed: typed::Committed },
    /// Weights given as integers, committed in memory per run (the micro-benchmarks).
    Memory { t: Vec<i128>, committed: typed::Committed },
    /// A store, mapped: `t⁺` for the prover's values, the stored level 0 and tree for the
    /// opening. Nothing of it is computed per run before the transcript.
    Stored { store: store::Store },
}

/// The prover's side of the weight oracle.
pub struct ThetaOracle {
    params: Params,
    root: [u8; 32],
    kind: ThetaKind,
    /// A test prover's weight entry that differs from the committed one: `(x, t)`. Its values,
    /// claims and products use `t` at `x`; the commitment and the opening are the committed
    /// oracle's.
    over: Option<(usize, i128)>,
}

impl ThetaOracle {
    pub fn dummy(f_x: u32, split: Split) -> Result<ThetaOracle, String> {
        let params = Params::dummy_theta(f_x, split)?;
        let t = vec![0i64; typed::DUMMY_N as usize];
        let packed = typed::pack_signed(&params, &t)?;
        let (root, committed) = typed::commit(&params, &params.lig.twiddles(), packed);
        Ok(ThetaOracle { params, root, kind: ThetaKind::Dummy { committed }, over: None })
    }

    /// An oracle built in memory from the weight integers `t` on `D_θ` (`x < n_θ^used`; the honest
    /// prover's two encoding aborts apply).
    pub fn memory(params: &Params, t: Vec<i128>) -> Result<ThetaOracle, String> {
        if t.len() as u64 != params.n_used {
            return Err(format!("{} weights, n_θ^used = {}", t.len(), params.n_used));
        }
        let packed = typed::pack_signed(params, &t)?;
        let (root, committed) = typed::commit(params, &params.lig.twiddles(), packed);
        Ok(ThetaOracle { params: params.clone(), root, kind: ThetaKind::Memory { t, committed }, over: None })
    }

    /// A stored weight oracle (`bitz::typed::store`; its root is checked against its `cm`).
    pub fn stored(dir: &Path) -> Result<ThetaOracle, String> {
        let st = store::open(dir)?;
        Ok(ThetaOracle { params: st.params.clone(), root: st.cm, kind: ThetaKind::Stored { store: st }, over: None })
    }

    /// A test prover that computes with `t` at position `x` instead of the committed value.
    pub fn with_override(mut self, x: usize, t: i128) -> ThetaOracle {
        self.over = Some((x, t));
        self
    }

    pub fn params(&self) -> &Params {
        &self.params
    }

    /// The root of the oracle this prover holds. An honest prover's equals the pinned `cm`.
    pub fn cm(&self) -> [u8; 32] {
        self.root
    }

    /// The weight integer `t[x]` on `D_θ`, for `x < c·ℓ₁` (`0` past `n_θ^used`, docs/PROTOCOL.md §5.2).
    pub fn t(&self, x: usize) -> i128 {
        if let Some((ox, ot)) = self.over {
            if ox == x {
                return ot;
            }
        }
        match &self.kind {
            ThetaKind::Dummy { .. } => 0,
            ThetaKind::Memory { t, .. } => t.get(x).copied().unwrap_or(0),
            ThetaKind::Stored { store } => store.t_plus()[x] as i128 - (1i128 << (self.params.b - 1)),
        }
    }

    /// A bound on the bit length of `|t[x]|` for every `x` (`fast::exact_products`): `b_θ`
    /// for a committed oracle (`t ∈ [−2^{b_θ−1}, 2^{b_θ−1})`, which the encoding enforces), `0` for
    /// the dummy, and at least the bit length of a test prover's overriding value.
    pub fn max_abs_bits(&self) -> u32 {
        let b = match &self.kind {
            ThetaKind::Dummy { .. } => 0,
            _ => self.params.b,
        };
        match self.over {
            Some((_, t)) => b.max(128 - t.unsigned_abs().leading_zeros()),
            None => b,
        }
    }

    /// `t⁺[x] = t[x] + 2^{b_θ−1}`, for `x < c·ℓ₁`.
    pub fn t_plus(&self, x: usize) -> u128 {
        (self.t(x) + (1i128 << (self.params.b - 1))) as u128
    }

    /// `D_θ^{−1}·Σ_{x<c·ℓ₁} (t⁺[x] mod q)·eq(ρ, x)`: `y_θ` at `ρ = β_θ`, `y′_θ` at `ρ = ϱ^θ` (docs/PROTOCOL.md §4.6).
    pub fn claim(&self, q: u128, rho: &[u128]) -> u128 {
        typed::claim(&self.params, &Fq::new(q), rho, |x| self.t_plus(x))
    }

    /// The weight opening for the claim `(q, μ_θ, ρ)`, under the prefix `th/`: always the
    /// committed oracle's.
    pub fn open(&self, q: u128, rho: &[u128], tr: &mut Transcript) -> Vec<u8> {
        let p = &self.params;
        let tw = p.lig.twiddles();
        match &self.kind {
            ThetaKind::Dummy { committed } | ThetaKind::Memory { committed, .. } => typed::prove(p, &tw, &committed.t_prime, &committed.state, q, rho, tr).to_bytes(),
            ThetaKind::Stored { store } => typed::prove(p, &tw, &store.packed(), store, q, rho, tr).to_bytes(),
        }
    }
}

/// Where the committed witness oracle is between the commitment and the opening.
enum WitnessStore {
    /// `t′`, `U_0` and its tree in memory (`6·ℓ/8` bytes): the default and the reference.
    Memory(typed::Committed),
    /// The three in a scratch directory, deleted when the oracle is dropped.
    Disk(scratch::Scratch),
}

/// The prover's side of the witness oracle: the integers `f` on `D_x` and their commitment.
pub struct WitnessOracle {
    pub params: Params,
    pub root: [u8; 32],
    store: WitnessStore,
    half: i128,
}

impl WitnessOracle {
    /// Encode and commit `f` (the positions `x < n_w^used`; every later position of a used slot
    /// holds `f = 0`, docs/PROTOCOL.md §5.1.1). The honest prover's two aborts (docs/PROTOCOL.md §6.9) that concern
    /// the encoding fire here: a value outside `[−2^{b_w−1}, 2^{b_w−1})`, and a nonzero value in
    /// an empty slot.
    ///
    /// Where the commitment is kept follows the switch `BITZ_W_STORE` (`scratch::Config::from_env`):
    /// in memory by default.
    pub fn commit(params: &Params, f: &[i128]) -> Result<WitnessOracle, String> {
        Self::commit_with(params, f, scratch::Config::from_env()?.as_ref())
    }

    /// [`WitnessOracle::commit`] with the store given: `None` for memory, a configuration for the
    /// scratch directory. The root, the claims and the opening's bytes do not depend on it.
    pub fn commit_with(params: &Params, f: &[i128], disk: Option<&scratch::Config>) -> Result<WitnessOracle, String> {
        if f.len() as u64 != params.n_used {
            return Err(format!("{} witness values, n_w^used = {}", f.len(), params.n_used));
        }
        let packed = typed::pack_signed(params, f)?;
        let (root, store) = match disk {
            None => {
                let (root, committed) = typed::commit(params, &params.lig.twiddles(), packed);
                (root, WitnessStore::Memory(committed))
            }
            // `BITZ_W_STORE=disk`: the same root (every digest is the in-memory commitment's).
            Some(cfg) => {
                let (root, sc) = scratch::commit(params, &params.lig.twiddles(), packed, cfg)?;
                eprintln!("w oracle: level 0, tree and t′ on disk (BITZ_W_STORE=disk): {}", sc.stats());
                (root, WitnessStore::Disk(sc))
            }
        };
        Ok(WitnessOracle { params: params.clone(), root, store, half: 1i128 << (params.b - 1) })
    }

    /// `D_x^{−1}·Σ_{x<c·ℓ₁} (f⁺[x] mod q)·eq(ρ, x)`: `y_w` at `ρ = β_w`, `y′_w` at `ρ = ϱ^w` (docs/PROTOCOL.md §4.6).
    pub fn claim(&self, q: u128, rho: &[u128], f: &[i128]) -> u128 {
        let half = self.half;
        typed::claim(&self.params, &Fq::new(q), rho, |x| (f.get(x).copied().unwrap_or(0) + half) as u128)
    }

    /// With the disk store: where the scratch files are, what the commitment wrote and the opening
    /// has read so far, and the commitment's seconds by part (`scratch::Scratch::stats`). `None`
    /// for the commitment in memory.
    pub fn scratch_stats(&self) -> Option<Value> {
        match &self.store {
            WitnessStore::Memory(_) => None,
            WitnessStore::Disk(sc) => Some(sc.stats()),
        }
    }

    /// The witness opening for the claim `(q, μ_w, ρ)`, under the prefix `w/`.
    ///
    /// From disk, `t′` is read back for the length of the opening, level 0's queried rows and
    /// their path come from the files, and the ring switch never holds its two tables at full
    /// size (`typed::prove_lean`): the same bytes. A scratch file that cannot be read is a panic (the
    /// prover's own disk failed; there is no message to send).
    pub fn open(&self, q: u128, rho: &[u128], tr: &mut Transcript) -> Vec<u8> {
        let p = &self.params;
        match &self.store {
            WitnessStore::Memory(c) => typed::prove(p, &p.lig.twiddles(), &c.t_prime, &c.state, q, rho, tr).to_bytes(),
            WitnessStore::Disk(sc) => {
                let t_prime = sc.packed().unwrap_or_else(|e| panic!("{e}"));
                let bytes = typed::prove_lean(p, &p.lig.twiddles(), &t_prime, sc, q, rho, tr).to_bytes();
                eprintln!("w oracle: opened from disk with GKR bound {}: {}", bitz::gkr::last_max_log(), sc.stats());
                bytes
            }
        }
    }
}

/// The verifier's side of one opening: the claim `(q, μ, ρ)` against `root`, with the proof in
/// v1's codec.
pub fn verify_opening(p: &Params, root: &[u8; 32], q: u128, mu: u128, rho: &[u128], opening: &[u8], tr: &mut Transcript) -> Result<(), String> {
    let proof = bitz::pcs::Proof::from_bytes(opening)?;
    if proof.to_bytes() != opening {
        return Err(format!("BitZ ({}) opening: re-encoding differs from the input bytes", p.oracle.name()));
    }
    typed::verify(p, &p.lig.twiddles(), root, q, mu, rho, &proof, tr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcript::DOMAIN_V2;

    /// The witness oracle kept on disk has the root, the claims and the opening bytes of
    /// the one in memory, and its scratch files go when it is dropped.
    #[test]
    fn the_witness_oracle_on_disk_opens_like_the_one_in_memory() {
        let base = std::env::temp_dir().join(format!("ni-w-scratch-test-{}", std::process::id()));
        // (n_used, b, k, split): one used slot; several slots with a partial one; empty slots.
        for (i, (n, b, k, split)) in [(700u64, 72u32, 10usize, typed::SPLIT_06), (5000, 88, 13, typed::SPLIT_06), (3000, 72, 13, typed::SPLIT_05)].into_iter().enumerate() {
            let p = Params::new(Oracle::W, b, n, k, 47, split).unwrap();
            let mut s = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1);
            let mut next = || {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            };
            let f: Vec<i128> = (0..n).map(|_| ((((next() as u128) << 64) | next() as u128) as i128) >> (128 - b)).collect();
            let q = Transcript::new(b"q", &[i as u8 + 1; 32]).challenge_prime_p("q");
            let rho: Vec<u128> = (0..p.k).map(|_| (((next() as u128) << 64) | next() as u128) % q).collect();
            let mem = WitnessOracle::commit_with(&p, &f, None).unwrap();
            let cfg = scratch::Config { dir: base.clone(), keep: false, sync: i % 2 == 0 };
            let disk = WitnessOracle::commit_with(&p, &f, Some(&cfg)).unwrap();
            assert_eq!(disk.root, mem.root, "shape {i}: the same root");
            assert_eq!(disk.claim(q, &rho, &f), mem.claim(q, &rho, &f));
            assert!(mem.scratch_stats().is_none());
            let dir = std::path::PathBuf::from(disk.scratch_stats().unwrap()["dir"].as_str().unwrap());
            assert!(dir.is_dir());
            let start = || {
                let mut tr = Transcript::new_with_domain(DOMAIN_V2, b"oracle-test", &[7u8; 32]);
                tr.absorb("ior/commitment", &mem.root);
                tr
            };
            let (mut t1, mut t2) = (start(), start());
            let (a, b_) = (mem.open(q, &rho, &mut t1), disk.open(q, &rho, &mut t2));
            assert_eq!(a, b_, "shape {i}: the same opening bytes");
            assert_eq!(t1, t2, "shape {i}: the same transcript after the opening");
            verify_opening(&p, &mem.root, q, mem.claim(q, &rho, &f), &rho, &b_, &mut start()).unwrap();
            drop(disk);
            assert!(!dir.exists(), "shape {i}: the scratch directory is removed");
        }
        let _ = std::fs::remove_dir(&base);
    }
}
