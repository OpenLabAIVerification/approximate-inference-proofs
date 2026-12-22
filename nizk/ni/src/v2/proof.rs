//! The v2 proof object: the messages in the order of docs/PROTOCOL.md §6.6 and §6.7. `μ_⋆` and `ϱ^⋆` are
//! not sent. The byte encoding is this implementation's (as v1's was); its magic `SBP2` differs
//! from v1's `SBPF`, so neither decoder reads the other's proofs.

use rug::Integer;
use rug::integer::Order;
use transcript::encode::Reader;

use super::claims::StageProof;
use crate::proof::{msg_fes, msg_int};

#[derive(Clone, Debug, PartialEq)]
pub struct Proof {
    /// `cm`, the weight commitment the prover claims to have used (`ior/cm_theta`). The verifier
    /// compares it with its pinned `cm`.
    pub cm: Vec<u8>,
    /// The Merkle root of `F_w` (`ior/commitment`).
    pub root_w: Vec<u8>,
    /// `S = G²·‖E‖₂²` over the approximate rows (`ior/S`).
    pub s: Integer,
    /// First sum-check: `s` round polynomials of degree 4.
    pub sc1: Vec<Vec<u128>>,
    /// `v_i = g_{M_i}(α)` for `A, B, C, A^ex, B^ex, C^ex` (`ior/v`).
    pub v: [u128; 6],
    /// Second sum-check: `k` round polynomials of degree 2.
    pub sc2: Vec<Vec<u128>>,
    /// `ior/final`: the six `u_i = M̃_i(α, β)`, then `u_z`, `y_θ`, `y_w`.
    pub fin: [u128; 9],
    /// The product sum-check, `prod/factors`, the two reductions with `y′_θ` and `y′_w`.
    pub stage: StageProof,
    /// The weight opening (`th/…`), then the witness opening (`w/…`), each a Π_BitZ proof.
    pub open_theta: Vec<u8>,
    pub open_w: Vec<u8>,
}

pub const MAGIC: &[u8; 4] = b"SBP2";
const VERSION: u32 = 2;

fn write_sc(out: &mut Vec<u8>, sc: &[Vec<u128>]) {
    out.extend_from_slice(&(sc.len() as u32).to_le_bytes());
    for poly in sc {
        out.extend_from_slice(&(poly.len() as u32).to_le_bytes());
        out.extend_from_slice(&msg_fes(poly));
    }
}

fn read_sc(r: &mut Reader) -> Result<Vec<Vec<u128>>, String> {
    let rounds = r.count(4)?;
    if rounds > 64 {
        return Err("proof: too many sum-check rounds".into());
    }
    let mut sc = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let n = r.count(16)?;
        if n > 8 {
            return Err("proof: round polynomial too long".into());
        }
        sc.push((0..n).map(|_| r.fe()).collect::<Result<Vec<_>, _>>()?);
    }
    Ok(sc)
}

fn write_bytes(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&(b.len() as u64).to_le_bytes());
    out.extend_from_slice(b);
}

fn read_bytes(r: &mut Reader) -> Result<Vec<u8>, String> {
    let n = r.u64()? as usize;
    if n > r.remaining() {
        return Err("proof: a length exceeds the remaining input".into());
    }
    Ok(r.bytes(n)?.to_vec())
}

impl Proof {
    /// The serialized proof and the byte ranges of the two openings inside it.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(self.cm.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.cm);
        out.extend_from_slice(&(self.root_w.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.root_w);
        out.extend_from_slice(&msg_int(&self.s));
        write_sc(&mut out, &self.sc1);
        out.extend_from_slice(&msg_fes(&self.v));
        write_sc(&mut out, &self.sc2);
        out.extend_from_slice(&msg_fes(&self.fin));
        let st = &self.stage;
        write_sc(&mut out, &st.prod_sc);
        out.extend_from_slice(&(st.factors.len() as u32).to_le_bytes());
        out.extend_from_slice(&msg_fes(&st.factors));
        write_sc(&mut out, &st.red_theta);
        out.extend_from_slice(&msg_fes(&[st.y_theta_prime]));
        write_sc(&mut out, &st.red_w);
        out.extend_from_slice(&msg_fes(&[st.y_w_prime]));
        write_bytes(&mut out, &self.open_theta);
        write_bytes(&mut out, &self.open_w);
        out
    }

    /// The length of the serialized proof before the two openings (they are its tail).
    pub fn head_len(&self) -> usize {
        self.to_bytes().len() - self.open_theta.len() - self.open_w.len() - 16
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Proof, String> {
        let mut r = Reader::new(bytes);
        if r.bytes(4)? != MAGIC || r.u32()? != VERSION {
            return Err("proof: bad header (not a v2 proof)".into());
        }
        let n = r.count(1)?;
        let cm = r.bytes(n)?.to_vec();
        let n = r.count(1)?;
        let root_w = r.bytes(n)?.to_vec();
        let (neg, mag) = r.int()?;
        let mut s = Integer::from_digits(mag, Order::Lsf);
        if neg {
            s = -s;
        }
        let sc1 = read_sc(&mut r)?;
        let mut v = [0u128; 6];
        for x in v.iter_mut() {
            *x = r.fe()?;
        }
        let sc2 = read_sc(&mut r)?;
        let mut fin = [0u128; 9];
        for x in fin.iter_mut() {
            *x = r.fe()?;
        }
        let prod_sc = read_sc(&mut r)?;
        let n = r.count(16)?;
        let factors = (0..n).map(|_| r.fe()).collect::<Result<Vec<_>, _>>()?;
        let red_theta = read_sc(&mut r)?;
        let y_theta_prime = r.fe()?;
        let red_w = read_sc(&mut r)?;
        let y_w_prime = r.fe()?;
        let open_theta = read_bytes(&mut r)?;
        let open_w = read_bytes(&mut r)?;
        r.finished()?;
        Ok(Proof {
            cm,
            root_w,
            s,
            sc1,
            v,
            sc2,
            fin,
            stage: StageProof { prod_sc, factors, red_theta, y_theta_prime, red_w, y_w_prime },
            open_theta,
            open_w,
        })
    }
}
