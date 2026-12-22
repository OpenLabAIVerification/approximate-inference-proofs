//! `z`'s public block, built by the verifier itself (`docs/PROTOCOL.md` §3.8, "Who builds the
//! instance").
//!
//! The theorems are about the instance `X` the verifier uses. So the verifier computes every entry
//! of `in` itself:
//! - the constant 1;
//! - the graph inputs, `round(D·x)` of the user-level input (`prompt.json` or the user's own file);
//! - the outputs of lookups into a constant table indexed by an input (GPT-2's `wte[ids]`),
//!   `round(D·table[id])`.
//!
//! Rounding is round-half-to-even of the exact rational `D·x` ([`scale_round`]).
//!
//! `public_layout.json` (written by the compiler, `circuit/public_layout.py`, so part of the
//! verifier's own build) says what each public entry is. An instance with any public entry the
//! verifier cannot derive (the output of an op the compiler leaves unconstrained) is refused.

use std::ops::Range;
use std::path::Path;

use parse::mat::{Matrix, MatrixData};
use serde::Deserialize;

/// `round(D·x)` for `D = 2^d_bits`, half to even, exactly: `x = m·2^e` with `m` the 53-bit
/// significand, so `D·x = m·2^{e+d}`.
pub fn scale_round(x: f64, d_bits: u32) -> Result<i128, String> {
    if !x.is_finite() {
        return Err(format!("{x} is not finite"));
    }
    if x == 0.0 {
        return Ok(0);
    }
    let bits = x.to_bits();
    let neg = bits >> 63 == 1;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (m, e) = if exp == 0 { (frac, -1074) } else { (frac | (1u64 << 52), exp - 1075) };
    let sh = e + d_bits as i32;
    let mag: u128 = if sh >= 0 {
        if 53 + sh > 127 {
            return Err(format!("D·{x} does not fit in an i128"));
        }
        (m as u128) << sh
    } else {
        let r = (-sh) as u32;
        if r >= 54 {
            0 // m < 2^53 ≤ 2^{r−1}: below one half
        } else {
            let m = m as u128;
            let (q, rem, half) = (m >> r, m & ((1u128 << r) - 1), 1u128 << (r - 1));
            if rem > half || (rem == half && q & 1 == 1) { q + 1 } else { q }
        }
    };
    Ok(if neg { -(mag as i128) } else { mag as i128 })
}

#[derive(Clone, Debug)]
pub struct Lookup {
    pub node: String,
    pub ids_offset: usize,
    pub count: usize,
    pub out_offset: usize,
    pub rows: usize,
    pub cols: usize,
    /// `round(D·table)`, row-major.
    pub table: Vec<i128>,
}

impl Lookup {
    /// The rows selected by `count` id numerators (each must be `D·id` with `0 ≤ id < rows`).
    fn rows_of(&self, ids: &[i128], d_bits: u32) -> Result<Vec<usize>, String> {
        let d = 1i128 << d_bits;
        ids.iter()
            .enumerate()
            .map(|(t, &num)| {
                if num % d != 0 || num < 0 || (num / d) as usize >= self.rows {
                    Err(format!("{}: index {t} is not a valid row id", self.node))
                } else {
                    Ok((num / d) as usize)
                }
            })
            .collect()
    }

    /// The lookup's public values for those rows.
    fn values(&self, ids: &[i128], d_bits: u32) -> Result<Vec<i128>, String> {
        let rows = self.rows_of(ids, d_bits)?;
        Ok(rows.iter().flat_map(|&r| self.table[r * self.cols..(r + 1) * self.cols].iter().copied()).collect())
    }
}

#[derive(Deserialize)]
struct LookupJson {
    node: String,
    ids_offset: u64,
    count: u64,
    out_offset: u64,
    rows: u64,
    cols: u64,
    table_file: String,
}

#[derive(Deserialize)]
struct LookupsFile {
    version: u32,
    lookups: Vec<LookupJson>,
}

/// Read `<data_dir>/<model>/public_lookups.json`; no file means no lookups.
pub fn load_lookups(data_dir: &Path, model: &str, d_bits: u32) -> Result<Vec<Lookup>, String> {
    let dir = data_dir.join(model);
    let path = dir.join("public_lookups.json");
    if !path.exists() {
        return Ok(vec![]);
    }
    let file: LookupsFile = serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| e.to_string())?)
        .map_err(|e| format!("public_lookups.json: {e}"))?;
    if file.version != 1 {
        return Err("public_lookups.json: unsupported version".into());
    }
    let mut out = Vec::new();
    for lj in file.lookups {
        let (_, t) = Matrix::<f64>::from_file(&dir.join(&lj.table_file)).map_err(|e| format!("{}: {e}", lj.table_file))?;
        if (t.height(), t.width()) != (lj.rows as usize, lj.cols as usize) {
            return Err(format!("{}: table shape mismatch", lj.node));
        }
        let table = match t.data() {
            MatrixData::Dense(v) => v.iter().map(|x| scale_round(*x, d_bits)).collect::<Result<Vec<_>, _>>()?,
            MatrixData::COO(_) => return Err("lookup table must be dense".into()),
        };
        out.push(Lookup {
            node: lj.node,
            ids_offset: lj.ids_offset as usize,
            count: lj.count as usize,
            out_offset: lj.out_offset as usize,
            rows: lj.rows as usize,
            cols: lj.cols as usize,
            table,
        });
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    One,
    Input,
    /// Index into the instance's lookups.
    Lookup(usize),
    Output,
}

#[derive(Clone, Debug)]
pub struct Segment {
    pub kind: Kind,
    pub name: String,
    pub offset: usize,
    pub len: usize,
}

impl Segment {
    pub fn range(&self) -> Range<usize> {
        self.offset..self.offset + self.len
    }
}

/// What each entry of `z`'s public block is: segments that tile it in order.
#[derive(Clone, Debug)]
pub struct PublicLayout {
    pub pub_len: usize,
    pub segments: Vec<Segment>,
}

#[derive(Deserialize)]
struct SegmentJson {
    kind: String,
    name: String,
    offset: u64,
    len: u64,
}

#[derive(Deserialize)]
struct LayoutFile {
    version: u32,
    pub_len: u64,
    segments: Vec<SegmentJson>,
}

/// Read and check `<data_dir>/<model>/public_layout.json`: the segments tile `[0, pub_len)`, the
/// first is the constant 1, every lookup of `lookups` appears exactly once at its own offset with
/// its ids inside one input segment, and no segment is underivable.
pub fn load_public_layout(data_dir: &Path, model: &str, pub_len: usize, lookups: &[Lookup]) -> Result<PublicLayout, String> {
    let path = data_dir.join(model).join("public_layout.json");
    let text = std::fs::read_to_string(&path).map_err(|_| {
        "public_layout.json is missing: the verifier cannot build `in` itself (docs/PROTOCOL.md §3.8); \
         run circuit/public_layout.py on the export"
            .to_string()
    })?;
    let file: LayoutFile = serde_json::from_str(&text).map_err(|e| format!("public_layout.json: {e}"))?;
    if file.version != 1 || file.pub_len as usize != pub_len {
        return Err("public_layout.json: bad version or public length".into());
    }
    let mut segments = Vec::with_capacity(file.segments.len());
    let mut used = vec![false; lookups.len()];
    let mut off = 0usize;
    for (k, s) in file.segments.into_iter().enumerate() {
        let (offset, len) = (s.offset as usize, s.len as usize);
        if offset != off || len == 0 {
            return Err(format!("public_layout.json: segment {k} does not continue the tiling"));
        }
        let kind = match s.kind.as_str() {
            "one" if k == 0 && len == 1 => Kind::One,
            "input" => Kind::Input,
            "output" => Kind::Output,
            "lookup" => {
                let i = lookups
                    .iter()
                    .position(|lk| lk.node == s.name && lk.out_offset == offset && lk.count * lk.cols == len)
                    .ok_or_else(|| format!("public_layout.json: lookup {} has no matching table", s.name))?;
                if std::mem::replace(&mut used[i], true) {
                    return Err(format!("public_layout.json: lookup {} appears twice", s.name));
                }
                Kind::Lookup(i)
            }
            "unhandled" => {
                return Err(format!(
                    "public entries [{offset}, {}) are the output of {}, which the circuit does not \
                     constrain and the verifier cannot derive: instance out of scope (docs/PROTOCOL.md §3.8)",
                    offset + len,
                    s.name
                ));
            }
            _ => return Err(format!("public_layout.json: segment {k} has kind {:?} here", s.kind)),
        };
        off += len;
        segments.push(Segment { kind, name: s.name, offset, len });
    }
    if off != pub_len || segments.first().map(|s| &s.kind) != Some(&Kind::One) {
        return Err("public_layout.json: the segments do not tile the public block from the constant 1".into());
    }
    if let Some(i) = used.iter().position(|u| !u) {
        return Err(format!("public_layout.json: lookup {} is not in the layout", lookups[i].node));
    }
    for lk in lookups {
        let ids = lk.ids_offset..lk.ids_offset + lk.count;
        if !segments.iter().any(|s| s.kind == Kind::Input && s.offset <= ids.start && ids.end <= s.offset + s.len) {
            return Err(format!("{}: its ids are not inside one input", lk.node));
        }
    }
    Ok(PublicLayout { pub_len, segments })
}

/// The user-level input: the graph inputs in order, as `f64` values.
#[derive(Clone, Debug)]
pub struct Prompt {
    pub inputs: Vec<(String, Vec<f64>)>,
}

#[derive(Deserialize)]
struct PromptInput {
    name: String,
    values: Vec<f64>,
}

#[derive(Deserialize)]
struct PromptFile {
    version: u32,
    inputs: Vec<PromptInput>,
}

/// Read a prompt file: `{"version": 1, "inputs": [{"name", "shape", "values"}]}`.
pub fn load_prompt(path: &Path) -> Result<Prompt, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("prompt {}: {e}", path.display()))?;
    let file: PromptFile = serde_json::from_str(&text).map_err(|e| format!("prompt: {e}"))?;
    if file.version != 1 {
        return Err("prompt: unsupported version".into());
    }
    Ok(Prompt { inputs: file.inputs.into_iter().map(|i| (i.name, i.values)).collect() })
}

impl PublicLayout {
    pub fn outputs(&self) -> impl Iterator<Item = &Segment> {
        self.segments.iter().filter(|s| s.kind == Kind::Output)
    }

    /// Every entry of `in` from the user-level input; `None` at the outputs.
    pub fn derive_in(&self, lookups: &[Lookup], prompt: &Prompt, d_bits: u32) -> Result<Vec<Option<i128>>, String> {
        let mut v: Vec<Option<i128>> = vec![None; self.pub_len];
        let inputs: Vec<&Segment> = self.segments.iter().filter(|s| s.kind == Kind::Input).collect();
        if inputs.len() != prompt.inputs.len() {
            return Err(format!("prompt: {} inputs, the model has {}", prompt.inputs.len(), inputs.len()));
        }
        for (seg, (name, vals)) in inputs.iter().zip(&prompt.inputs) {
            if *name != seg.name || vals.len() != seg.len {
                return Err(format!("prompt: input {name} ({} values) does not match {} ({})", vals.len(), seg.name, seg.len));
            }
            for (k, x) in vals.iter().enumerate() {
                v[seg.offset + k] = Some(scale_round(*x, d_bits).map_err(|e| format!("prompt: {name}[{k}]: {e}"))?);
            }
        }
        v[0] = Some(1i128 << d_bits);
        for seg in &self.segments {
            if let Kind::Lookup(i) = seg.kind {
                let lk = &lookups[i];
                let ids: Vec<i128> = v[lk.ids_offset..lk.ids_offset + lk.count].iter().map(|x| x.unwrap()).collect();
                for (k, x) in lk.values(&ids, d_bits).map_err(|e| format!("prompt: {e}"))?.into_iter().enumerate() {
                    v[seg.offset + k] = Some(x);
                }
            }
        }
        debug_assert!(self.segments.iter().all(|s| s.kind == Kind::Output || v[s.range()].iter().all(Option::is_some)));
        Ok(v)
    }

    /// The statement's public block: the verifier's own `in` with the prover's `out`.
    ///
    /// `claimed` is the prover's whole public block. Only its outputs are used. Its `in` part must
    /// equal the verifier's, which rejects a mismatch here, before the transcript starts, with
    /// the entry that differs. The check is redundant (the transcript hashes the verifier's block),
    /// but it names the cause.
    pub fn statement_public(&self, lookups: &[Lookup], prompt: &Prompt, claimed: &[i128], d_bits: u32) -> Result<Vec<i128>, String> {
        if claimed.len() != self.pub_len {
            return Err("statement: public block has the wrong length".into());
        }
        // Format check (docs/PROTOCOL.md §3.8): every `out` numerator within N_X, and the same
        // asserted on the verifier's own `in`. κ_q's bound assumes it.
        for seg in self.outputs() {
            if let Some(k) = claimed[seg.range()].iter().position(|x| !crate::statement::within_n_x(*x)) {
                return Err(format!(
                    "statement: out entry {} ({}, position {k}) has |a| > N_X = 2^96; rejected before the transcript",
                    seg.offset + k,
                    seg.name
                ));
            }
        }
        let derived = self.derive_in(lookups, prompt, d_bits)?;
        if let Some(j) = derived.iter().position(|x| x.is_some_and(|a| !crate::statement::within_n_x(a))) {
            return Err(format!("instance: in entry {j} has |a| > N_X = 2^96"));
        }
        let mut public = Vec::with_capacity(self.pub_len);
        for seg in &self.segments {
            for j in seg.range() {
                match derived[j] {
                    Some(x) if x != claimed[j] => {
                        return Err(format!(
                            "statement: the prover's `in` differs from the verifier's at entry {j} \
                             ({:?} {}, position {}); rejected before the transcript",
                            seg.kind, seg.name, j - seg.offset
                        ));
                    }
                    Some(x) => public.push(x),
                    None => public.push(claimed[j]),
                }
            }
        }
        Ok(public)
    }

    /// On a complete public block, every check that needs no user-level input: the constant 1 and
    /// each lookup against the block's own ids. `verify` runs it as a second line of defence.
    pub fn check_block(&self, lookups: &[Lookup], public: &[i128], d_bits: u32) -> Result<(), String> {
        if public.len() != self.pub_len {
            return Err("statement: public block has the wrong length".into());
        }
        if public[0] != 1i128 << d_bits {
            return Err("statement: z's first public entry is not the constant 1".into());
        }
        for seg in &self.segments {
            if let Kind::Lookup(i) = seg.kind {
                let lk = &lookups[i];
                let want = lk.values(&public[lk.ids_offset..lk.ids_offset + lk.count], d_bits)
                    .map_err(|e| format!("statement: {e}"))?;
                if let Some(k) = (0..seg.len).find(|&k| want[k] != public[seg.offset + k]) {
                    return Err(format!(
                        "statement: public lookup {} at position {} is not table[id]",
                        lk.node,
                        k / lk.cols
                    ));
                }
            }
        }
        Ok(())
    }

    /// The user-level answer read from `out` by a public rule: the argmax of the single output
    /// (GPT-2's next token under greedy decoding; ties to the lowest index). `None` if the model
    /// has several outputs.
    pub fn out_argmax(&self, public: &[i128]) -> Option<usize> {
        let mut outs = self.outputs();
        let seg = outs.next()?;
        if outs.next().is_some() {
            return None;
        }
        let o = &public[seg.range()];
        (0..o.len()).reduce(|best, k| if o[k] > o[best] { k } else { best })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_round_is_exact_and_half_to_even() {
        let d = 75;
        assert_eq!(scale_round(1.0, d).unwrap(), 1i128 << 75);
        assert_eq!(scale_round(-3.0, d).unwrap(), -3i128 << 75);
        assert_eq!(scale_round(0.0, d).unwrap(), 0);
        assert_eq!(scale_round(-0.0, d).unwrap(), 0);
        // D·x = 1/2, 3/2, 5/2, −3/2: ties to even.
        assert_eq!(scale_round(2f64.powi(-76), d).unwrap(), 0);
        assert_eq!(scale_round(3.0 * 2f64.powi(-76), d).unwrap(), 2);
        assert_eq!(scale_round(5.0 * 2f64.powi(-76), d).unwrap(), 2);
        assert_eq!(scale_round(-3.0 * 2f64.powi(-76), d).unwrap(), -2);
        // Just above and below one half.
        assert_eq!(scale_round(2f64.powi(-76) * (1.0 + f64::EPSILON), d).unwrap(), 1);
        assert_eq!(scale_round(2f64.powi(-76) * (1.0 - f64::EPSILON / 2.0), d).unwrap(), 0);
        // Subnormals and tiny values round to 0; 2^{-75} is exactly 1.
        assert_eq!(scale_round(f64::from_bits(1), d).unwrap(), 0);
        assert_eq!(scale_round(2f64.powi(-75), d).unwrap(), 1);
        // A float32 value is exact at D = 2^75 when |x| ≥ 2^{−52}.
        let x = 0.1f32 as f64;
        let want = (x * 2f64.powi(75)) as i128;
        assert_eq!(scale_round(x, d).unwrap(), want);
        // Overflow and non-finite values are errors.
        assert!(scale_round(2f64.powi(52), d).is_err());
        assert!(scale_round(f64::NAN, d).is_err());
    }

    fn toy() -> (PublicLayout, Vec<Lookup>, Prompt) {
        // z_pub = [1, id0, id1, emb(id0) (2), emb(id1) (2), out (3)], table 3×2.
        let d = 4;
        let table: Vec<i128> = (0..6).map(|x| (x as i128 + 1) << d).collect();
        let lk = Lookup { node: "g".into(), ids_offset: 1, count: 2, out_offset: 3, rows: 3, cols: 2, table };
        let seg = |kind, name: &str, offset, len| Segment { kind, name: name.into(), offset, len };
        let pl = PublicLayout {
            pub_len: 10,
            segments: vec![
                seg(Kind::One, "1", 0, 1),
                seg(Kind::Input, "ids", 1, 2),
                seg(Kind::Lookup(0), "g", 3, 4),
                seg(Kind::Output, "y", 7, 3),
            ],
        };
        (pl, vec![lk], Prompt { inputs: vec![("ids".into(), vec![2.0, 0.0])] })
    }

    #[test]
    fn in_is_derived_and_out_is_taken_from_the_prover() {
        let (pl, lks, prompt) = toy();
        let d = 4;
        let honest: Vec<i128> = vec![16, 32, 0, 80, 96, 16, 32, 7, -9, 7];
        assert_eq!(pl.statement_public(&lks, &prompt, &honest, d).unwrap(), honest);
        assert!(pl.check_block(&lks, &honest, d).is_ok());
        assert_eq!(pl.out_argmax(&honest), Some(0));
        let mut swap = honest.clone();
        swap[3] = 48;
        swap[4] = 64;
        let e = pl.statement_public(&lks, &prompt, &swap, d).unwrap_err();
        assert!(e.contains("before the transcript") && e.contains("entry 3"), "{e}");
        assert!(pl.check_block(&lks, &swap, d).is_err());
        let mut other = honest.clone();
        other[1] = 16;
        other[3] = 48;
        other[4] = 64;
        assert!(pl.check_block(&lks, &other, d).is_ok());
        assert!(pl.statement_public(&lks, &prompt, &other, d).is_err());
        let mut out = honest.clone();
        out[9] = 1000;
        assert_eq!(pl.statement_public(&lks, &prompt, &out, d).unwrap()[9], 1000);
        assert_eq!(pl.out_argmax(&out), Some(2));
        // Format check: an out numerator of N_X + 1 is rejected before the transcript;
        // N_X itself, and −N_X, are allowed.
        let n_x = 1i128 << crate::statement::N_X_BITS;
        for (a, ok) in [(n_x, true), (-n_x, true), (n_x + 1, false), (-(n_x + 1), false)] {
            let mut big = honest.clone();
            big[8] = a;
            let r = pl.statement_public(&lks, &prompt, &big, d);
            assert_eq!(r.is_ok(), ok, "out = {a}: {r:?}");
            if !ok {
                assert!(r.unwrap_err().contains("N_X"));
            }
        }
        // Invalid ids in the user's input.
        let bad = Prompt { inputs: vec![("ids".into(), vec![3.0, 0.0])] };
        assert!(pl.derive_in(&lks, &bad, d).is_err());
        let frac = Prompt { inputs: vec![("ids".into(), vec![0.5, 0.0])] };
        assert!(pl.derive_in(&lks, &frac, d).is_err());
    }
}
