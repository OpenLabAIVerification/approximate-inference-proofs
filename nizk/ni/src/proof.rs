//! The proof object, in transcript order (docs/PROTOCOL.md §6.7, part 1), and its byte encoding.
//!
//! The same message encodings are absorbed into the transcript by prover and verifier.

use rug::Integer;
use rug::integer::Order;
use transcript::encode::{Reader, fe_bytes};

use crate::statement::integer_bytes;

#[derive(Clone, Debug, PartialEq)]
pub struct Proof {
    /// The commitment to `f⁺` (BitZ: the Merkle root of `F`; `ClearPcs`: a hash).
    pub commitment: Vec<u8>,
    /// `S = ‖E‖₂²·D^8`, an integer.
    pub s: Integer,
    /// First sum-check: `s` round polynomials of degree 4, as 5 coefficients each.
    pub sc1: Vec<Vec<u128>>,
    /// `v_a, v_b, v_c`.
    pub v: [u128; 3],
    /// Second sum-check: `k` round polynomials of degree 2, as 3 coefficients each.
    pub sc2: Vec<Vec<u128>>,
    /// `u_a, u_b, u_c, u_z, y`.
    pub fin: [u128; 5],
    /// The commitment opening for the claim `(q, μ, β_w)`.
    pub opening: Vec<u8>,
}

pub fn msg_int(x: &Integer) -> Vec<u8> {
    integer_bytes(x)
}

pub fn msg_fes(xs: &[u128]) -> Vec<u8> {
    xs.iter().flat_map(|x| fe_bytes(*x)).collect()
}

const MAGIC: &[u8; 4] = b"SBPF";
const VERSION: u32 = 1;

impl Proof {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(self.commitment.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.commitment);
        out.extend_from_slice(&msg_int(&self.s));
        let write_sc = |out: &mut Vec<u8>, sc: &[Vec<u128>]| {
            out.extend_from_slice(&(sc.len() as u32).to_le_bytes());
            for poly in sc {
                out.extend_from_slice(&(poly.len() as u32).to_le_bytes());
                out.extend_from_slice(&msg_fes(poly));
            }
        };
        write_sc(&mut out, &self.sc1);
        out.extend_from_slice(&msg_fes(&self.v));
        write_sc(&mut out, &self.sc2);
        out.extend_from_slice(&msg_fes(&self.fin));
        out.extend_from_slice(&(self.opening.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.opening);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Proof, String> {
        let mut r = Reader::new(bytes);
        if r.bytes(4)? != MAGIC || r.u32()? != VERSION {
            return Err("proof: bad header".into());
        }
        let clen = r.u32()? as usize;
        let commitment = r.bytes(clen)?.to_vec();
        let (neg, mag) = r.int()?;
        let mut s = Integer::from_digits(mag, Order::Lsf);
        if neg {
            s = -s;
        }
        let read_sc = |r: &mut Reader| -> Result<Vec<Vec<u128>>, String> {
            let rounds = r.u32()? as usize;
            if rounds > 64 {
                return Err("proof: too many sum-check rounds".into());
            }
            let mut sc = Vec::with_capacity(rounds);
            for _ in 0..rounds {
                let deg1 = r.u32()? as usize;
                if deg1 > 8 {
                    return Err("proof: round polynomial too long".into());
                }
                sc.push((0..deg1).map(|_| r.fe()).collect::<Result<Vec<_>, _>>()?);
            }
            Ok(sc)
        };
        let sc1 = read_sc(&mut r)?;
        let v = [r.fe()?, r.fe()?, r.fe()?];
        let sc2 = read_sc(&mut r)?;
        let fin = [r.fe()?, r.fe()?, r.fe()?, r.fe()?, r.fe()?];
        let olen = r.u64()? as usize;
        let opening = r.bytes(olen)?.to_vec();
        r.finished()?;
        Ok(Proof { commitment, s, sc1, v, sc2, fin, opening })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proof_bytes_round_trip() {
        let p = Proof {
            commitment: vec![1; 32],
            s: Integer::from(-12345678901234567i64) << 400u32,
            sc1: vec![vec![1, 2, 3, 4, 5], vec![u128::MAX, 0, 7, 8, 9]],
            v: [10, 11, 12],
            sc2: vec![vec![13, 14, 15]],
            fin: [16, 17, 18, 19, 20],
            opening: vec![9; 40],
        };
        let b = p.to_bytes();
        let q = Proof::from_bytes(&b).unwrap();
        assert_eq!(p, q);
        assert_eq!(q.to_bytes(), b);
        let mut extra = b.clone();
        extra.push(0);
        assert!(Proof::from_bytes(&extra).is_err());
        assert!(Proof::from_bytes(&b[..b.len() - 1]).is_err());
    }
}
