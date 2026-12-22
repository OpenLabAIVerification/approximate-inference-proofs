//! Byte encodings of messages (docs/PROTOCOL.md §0.3).
//!
//! - Field elements (`F_q` as their lift, and `K`): 16 bytes, little-endian.
//! - Integers: 4-byte little-endian length of the magnitude, one sign byte (0 for `≥ 0`, 1 for
//!   `< 0`), then the magnitude in little-endian bytes. Canonical: no most-significant zero byte,
//!   and zero is length 0 with sign 0. Decoding rejects anything non-canonical.

pub fn fe_bytes(x: u128) -> [u8; 16] {
    x.to_le_bytes()
}

/// Encode an integer from its sign and little-endian magnitude (leading zeros are stripped).
pub fn int_bytes(negative: bool, magnitude_le: &[u8]) -> Vec<u8> {
    let mut len = magnitude_le.len();
    while len > 0 && magnitude_le[len - 1] == 0 {
        len -= 1;
    }
    let mut out = Vec::with_capacity(5 + len);
    out.extend_from_slice(&(len as u32).to_le_bytes());
    out.push(if len > 0 && negative { 1 } else { 0 });
    out.extend_from_slice(&magnitude_le[..len]);
    out
}

/// A cursor over a byte slice that rejects short reads and non-canonical encodings.
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.buf.len() - self.pos < n {
            return Err(format!("truncated: wanted {n} bytes at offset {}", self.pos));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    pub fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }

    pub fn fe(&mut self) -> Result<u128, String> {
        Ok(u128::from_le_bytes(self.bytes(16)?.try_into().unwrap()))
    }

    /// An integer as `(negative, magnitude_le)`; rejects non-canonical encodings.
    pub fn int(&mut self) -> Result<(bool, &'a [u8]), String> {
        let len = self.u32()? as usize;
        let sign = self.bytes(1)?[0];
        let mag = self.bytes(len)?;
        if sign > 1 {
            return Err("integer: bad sign byte".into());
        }
        if len > 0 && mag[len - 1] == 0 {
            return Err("integer: non-canonical leading zero".into());
        }
        if len == 0 && sign != 0 {
            return Err("integer: negative zero".into());
        }
        Ok((sign == 1, mag))
    }

    pub fn finished(&self) -> Result<(), String> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(format!("{} trailing bytes", self.buf.len() - self.pos))
        }
    }

    /// The encoded bytes between two cursor positions, for absorbing exactly what was read.
    pub fn slice_since(&self, start: usize) -> &'a [u8] {
        &self.buf[start..self.pos]
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// Bytes not read yet: a bound for counts read from the input before allocating.
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// A `u32` count of items of at least `min_item_bytes` each, refused if the rest of the input
    /// cannot hold them (so a forged count cannot force a large allocation).
    pub fn count(&mut self, min_item_bytes: usize) -> Result<usize, String> {
        let n = self.u32()? as usize;
        if n.saturating_mul(min_item_bytes.max(1)) > self.remaining() {
            return Err(format!("count {n} exceeds the remaining input"));
        }
        Ok(n)
    }
}
