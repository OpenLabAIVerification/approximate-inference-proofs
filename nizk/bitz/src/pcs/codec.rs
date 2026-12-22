//! The byte encoding of a Π_BitZ proof, in transcript order (docs/PROTOCOL.md §6.7, part 2).
//!
//! Elements of `K` are 16 bytes little-endian (every `u128` is one, so there is nothing to
//! canonicalize). Integers (`μ′`, each `μ_col`) use §0.3's encoding. Vectors carry a `u32` count;
//! counts are checked against the remaining input before any allocation. Decoding is strict: a
//! decoded proof re-encodes to exactly its input, or decoding fails.

use rug::Integer;
use rug::integer::Order;
use transcript::encode::{Reader, int_bytes};

use super::Proof;
use crate::gkr;
use crate::ligerito::{self, Opening};
use crate::ringswitch;
use crate::sumcheck::Rounds;
use gf128::Gf128 as K;

const MAGIC: &[u8; 4] = b"SBBZ";
const VERSION: u32 = 1;

fn put_u32(out: &mut Vec<u8>, n: usize) {
    out.extend_from_slice(&(n as u32).to_le_bytes());
}

fn put_k(out: &mut Vec<u8>, x: K) {
    out.extend_from_slice(&x.to_le_bytes());
}

fn put_ks(out: &mut Vec<u8>, xs: &[K]) {
    put_u32(out, xs.len());
    for x in xs {
        put_k(out, *x);
    }
}

fn put_polys(out: &mut Vec<u8>, ps: &[Vec<K>]) {
    put_u32(out, ps.len());
    for p in ps {
        put_ks(out, p);
    }
}

fn put_int(out: &mut Vec<u8>, x: &Integer) {
    out.extend_from_slice(&int_bytes(*x < 0, &x.to_digits::<u8>(Order::Lsf)));
}

fn get_k(r: &mut Reader) -> Result<K, String> {
    Ok(K(r.fe()?))
}

fn get_ks(r: &mut Reader) -> Result<Vec<K>, String> {
    let n = r.count(16)?;
    (0..n).map(|_| get_k(r)).collect()
}

fn get_polys(r: &mut Reader) -> Result<Vec<Vec<K>>, String> {
    let n = r.count(4)?;
    (0..n).map(|_| get_ks(r)).collect()
}

fn get_int(r: &mut Reader) -> Result<Integer, String> {
    let (neg, mag) = r.int()?;
    let x = Integer::from_digits(mag, Order::Lsf);
    Ok(if neg { -x } else { x })
}

impl Proof {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&VERSION.to_le_bytes());
        // Rounds 1–2.
        put_int(&mut out, &self.mu_prime);
        match self.nonce {
            None => out.push(0),
            Some(n) => {
                out.push(1);
                out.extend_from_slice(&n.to_le_bytes());
            }
        }
        put_u32(&mut out, self.mu_col.len());
        for m in &self.mu_col {
            put_int(&mut out, &Integer::from(*m));
        }
        // GKR.
        put_u32(&mut out, self.gkr.layers.len());
        for l in &self.gkr.layers {
            put_polys(&mut out, &l.rounds);
            put_k(&mut out, l.a0);
            put_k(&mut out, l.a1);
        }
        // Preliminary sum-check and ring switch.
        put_polys(&mut out, &self.rs.pre);
        put_k(&mut out, self.rs.s);
        put_ks(&mut out, &self.rs.shat);
        put_polys(&mut out, &self.rs.sc);
        put_k(&mut out, self.rs.s_prime);
        // Ligerito.
        let lig = &self.lig;
        put_u32(&mut out, lig.sumchecks.len());
        for sc in &lig.sumchecks {
            put_polys(&mut out, &sc.polys);
            put_u32(&mut out, sc.nonces.len());
            for n in &sc.nonces {
                out.extend_from_slice(&n.to_le_bytes());
            }
        }
        put_u32(&mut out, lig.roots.len());
        for d in &lig.roots {
            out.extend_from_slice(d);
        }
        put_polys(&mut out, &lig.v);
        put_ks(&mut out, &lig.f_fin);
        put_u32(&mut out, lig.openings.len());
        for op in &lig.openings {
            put_polys(&mut out, &op.rows);
            put_u32(&mut out, op.path.len());
            for d in &op.path {
                out.extend_from_slice(d);
            }
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Proof, String> {
        let mut r = Reader::new(bytes);
        if r.bytes(4)? != MAGIC || r.u32()? != VERSION {
            return Err("bitz proof: bad header".into());
        }
        let mu_prime = get_int(&mut r)?;
        let nonce = match r.bytes(1)?[0] {
            0 => None,
            1 => Some(r.u64()?),
            _ => return Err("bitz proof: bad nonce flag".into()),
        };
        let n = r.count(5)?;
        let mut mu_col = Vec::with_capacity(n);
        for _ in 0..n {
            let (neg, mag) = r.int()?;
            if neg || mag.len() > 16 {
                return Err("bitz proof: a column sum is negative or above 2^128".into());
            }
            let mut b = [0u8; 16];
            b[..mag.len()].copy_from_slice(mag);
            mu_col.push(u128::from_le_bytes(b));
        }
        let n = r.count(4 + 32)?;
        let mut layers = Vec::with_capacity(n);
        for _ in 0..n {
            let rounds = get_polys(&mut r)?;
            layers.push(gkr::Layer { rounds, a0: get_k(&mut r)?, a1: get_k(&mut r)? });
        }
        let pre = get_polys(&mut r)?;
        let s = get_k(&mut r)?;
        let shat = get_ks(&mut r)?;
        let sc = get_polys(&mut r)?;
        let s_prime = get_k(&mut r)?;
        let n = r.count(8)?;
        let mut sumchecks = Vec::with_capacity(n);
        for _ in 0..n {
            let polys = get_polys(&mut r)?;
            let m = r.count(8)?;
            let nonces = (0..m).map(|_| r.u64()).collect::<Result<_, _>>()?;
            sumchecks.push(Rounds { polys, nonces });
        }
        let n = r.count(32)?;
        let roots = (0..n).map(|_| Ok(r.bytes(32)?.try_into().unwrap())).collect::<Result<_, String>>()?;
        let v = get_polys(&mut r)?;
        let f_fin = get_ks(&mut r)?;
        let n = r.count(8)?;
        let mut openings = Vec::with_capacity(n);
        for _ in 0..n {
            let rows = get_polys(&mut r)?;
            let m = r.count(32)?;
            let path = (0..m).map(|_| Ok(r.bytes(32)?.try_into().unwrap())).collect::<Result<_, String>>()?;
            openings.push(Opening { rows, path });
        }
        r.finished()?;
        let proof = Proof {
            mu_prime,
            nonce,
            mu_col,
            gkr: gkr::Proof { layers },
            rs: ringswitch::Proof { pre, s, shat, sc, s_prime },
            lig: ligerito::Proof { sumchecks, roots, v, f_fin, openings },
        };
        if proof.to_bytes() != bytes {
            return Err("bitz proof: not the canonical encoding".into());
        }
        Ok(proof)
    }
}
