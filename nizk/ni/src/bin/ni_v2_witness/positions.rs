//! Where the executor puts its values in `W`: value `e` of the executor's list (the primary outputs
//! in `exec.json`'s order, then the derived values) goes to position `slice(e, 1)[0]`, or nowhere when
//! that is `−1`.
//!
//! - `exec.json` version 1: `witness_map.bin`, one `i64` per value, checked whole in one streamed pass
//!   and then read by slices.
//! - `exec.json` version 2 (an instance written by `script.generate`): no file. Every primary output
//!   and every derived value has its length and the rule that places it:
//!
//! | rule | position of the value with index `e` in its tensor |
//! |---|---|
//! | `seq` | `base + e` |
//! | `tm` | `e = r·cols + c`: `base + c·2^a + r` |
//! | `dm` | `e = r·cols + c`: `base + r·2^a + c` |
//! | `window` | `e = (h·rows + i)·cols + j`: `base + (h·cols + j)·2^a + i` |
//! | `ptril` | `e = (h·n + i)·n + j`: `base + stride·h + δ(i, j)`; `−1` for `j > i` |
//!
//! `δ` is the position that `dyadic-tril(n, n, 0, inner, 0, 0)` gives, from [`DyadicTril::pieces`]
//! and nowhere else.

use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::rc::Rc;

use ni::v2::place::{DyadicTril, Inner};
use serde_json::Value;

use super::die;

pub enum Positions {
    File(MapFile),
    Rules(Rules),
}

impl Positions {
    /// The positions `exec.json` (`ej`) asks for, checked.
    pub fn open(ej: &Value, exec: &Path, n_exec: usize, n_w_used: usize) -> Positions {
        match ej["version"].as_u64() {
            Some(1) => Positions::File(MapFile::open(&exec.join("witness_map.bin"), n_exec, n_w_used)),
            Some(2) => Positions::Rules(Rules::parse(ej, n_exec, n_w_used).unwrap_or_else(|e| die(format!("exec.json: {e}")))),
            _ => die(format!("exec.json: version {} (this executor reads 1 and 2)", ej["version"])),
        }
    }

    /// The positions of the values `start … start + len − 1`.
    pub fn slice(&self, start: usize, len: usize) -> Vec<i64> {
        match self {
            Positions::File(m) => m.slice(start, len),
            Positions::Rules(r) => r.slice(start, len),
        }
    }

    /// Refuse output `k` of the model if it has another length than `exec.json` says: every value after
    /// it would go to a wrong position. Version 1 has no lengths; there only the total is checked.
    pub fn check_len(&self, k: usize, name: &str, len: usize) -> Result<(), String> {
        match self {
            Positions::Rules(r) if r.0[k].len != len => Err(format!("the model's output {name} has {len} values, exec.json says {}", r.0[k].len)),
            _ => Ok(()),
        }
    }
}

/// `witness_map.bin` read by slices (docs/FORMAT.md: `SV2X`, version 1, `n_exec`, `n_w^used`, then
/// `n_exec` little-endian `i64`).
pub struct MapFile {
    file: std::fs::File,
    n_exec: usize,
}

impl MapFile {
    /// Open and check the header and the length as the default path does, then check every entry
    /// (below `n_w^used`) in one streamed pass.
    fn open(p: &Path, n_exec: usize, n_w_used: usize) -> MapFile {
        let file = std::fs::File::open(p).unwrap_or_else(|e| die(format!("witness_map.bin: {e}")));
        let flen = file.metadata().unwrap_or_else(|e| die(format!("witness_map.bin: {e}"))).len() as usize;
        let mut h = [0u8; 24];
        if flen < 24 || file.read_exact_at(&mut h, 0).is_err() || &h[0..4] != b"SV2X" || u32::from_le_bytes(h[4..8].try_into().unwrap()) != 1 {
            die("witness_map.bin: not a v2 witness map".into());
        }
        let (n1, n2) = (u64::from_le_bytes(h[8..16].try_into().unwrap()) as usize, u64::from_le_bytes(h[16..24].try_into().unwrap()) as usize);
        if (n1, n2) != (n_exec, n_w_used) || flen != 24 + 8 * n_exec {
            die("witness_map.bin does not match exec.json".into());
        }
        let m = MapFile { file, n_exec };
        const CHUNK: usize = 1 << 20;
        let mut at = 0usize;
        while at < n_exec {
            let len = CHUNK.min(n_exec - at);
            if m.slice(at, len).iter().any(|&x| x >= n_w_used as i64) {
                die("witness_map.bin: a position at or past n_w^used".into());
            }
            at += len;
        }
        m
    }

    /// Entries `start … start + len − 1`.
    fn slice(&self, start: usize, len: usize) -> Vec<i64> {
        if start.checked_add(len).is_none_or(|end| end > self.n_exec) {
            die(format!("witness_map.bin: entries {start} … {start} + {len} are past its {} entries", self.n_exec));
        }
        let mut b = vec![0u8; 8 * len];
        self.file.read_exact_at(&mut b, 24 + 8 * start as u64).unwrap_or_else(|e| die(format!("witness_map.bin: {e}")));
        b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
    }
}

#[derive(Clone, Debug)]
enum Rule {
    Seq,
    Tm { cols: usize, a: u32 },
    Dm { cols: usize, a: u32 },
    Window { rows: usize, cols: usize, a: u32 },
    /// `delta[i·n + j]`, `u32::MAX` off the support; one table for all tensors of the same `n`, `inner`.
    Ptril { n: usize, stride: usize, delta: Rc<Vec<u32>> },
}

#[derive(Clone, Debug)]
struct Placed {
    /// The first value's index in the executor's list, and how many values there are.
    start: usize,
    len: usize,
    base: usize,
    rule: Rule,
}

impl Placed {
    fn at(&self, e: usize) -> i64 {
        let off = match &self.rule {
            Rule::Seq => e,
            Rule::Tm { cols, a } => ((e % cols) << a) + e / cols,
            Rule::Dm { cols, a } => ((e / cols) << a) + e % cols,
            Rule::Window { rows, cols, a } => {
                let (h, r) = (e / (rows * cols), e % (rows * cols));
                ((h * cols + r % cols) << a) + r / cols
            }
            Rule::Ptril { n, stride, delta } => match delta[e % (n * n)] {
                u32::MAX => return -1,
                d => e / (n * n) * stride + d as usize,
            },
        };
        (self.base + off) as i64
    }
}

/// The rules of an `exec.json` of version 2, in the executor's order.
#[derive(Debug)]
pub struct Rules(Vec<Placed>);

impl Rules {
    /// Parse and check: the lengths add up to `n_exec` and are the rules' own sizes, no rule puts two
    /// values on one position, every range ends by `n_w^used`, and no two ranges meet.
    fn parse(ej: &Value, n_exec: usize, n_w_used: usize) -> Result<Rules, String> {
        let list = |k: &str| ej[k].as_array().ok_or(format!("no list {k}"));
        let mut out: Vec<Placed> = vec![];
        let mut ranges = vec![];
        let mut tables = HashMap::new();
        let mut start = 0usize;
        let outputs = list("outputs")?.iter().map(|o| (o, "name", "len"));
        for (o, name, len) in outputs.chain(list("derived")?.iter().map(|d| (d, "kind", "count"))) {
            let name = o[name].as_str().ok_or("a value without a name")?;
            let what = |e: String| format!("{name}: {e}");
            if len == "len" && o["kind"] != "primary" {
                return Err(what(format!("kind {} in version 2 (every output is committed)", o["kind"])));
            }
            let len = field(o, len).map_err(what)?;
            if o.get("exec_start").is_some_and(|s| s.as_u64() != Some(start as u64)) {
                return Err(what(format!("exec_start {}, the values before it are {start}", o["exec_start"])));
            }
            let (rule, base, span) = rule(&o["place"], len, &mut tables).map_err(what)?;
            if span > n_w_used || base > n_w_used - span {
                return Err(what(format!("its rule reaches position {} past n_w^used = {n_w_used}", base as u128 + span as u128 - 1)));
            }
            ranges.push((base, base + span, name));
            out.push(Placed { start, len, base, rule });
            start += len;
        }
        if start != n_exec {
            return Err(format!("the lengths add up to {start} values, n_exec is {n_exec}"));
        }
        ranges.sort();
        match ranges.windows(2).find(|w| w[1].0 < w[0].1) {
            Some(w) => Err(format!("the rules of {} and {} overlap at position {}", w[0].2, w[1].2, w[1].0)),
            None => Ok(Rules(out)),
        }
    }

    fn slice(&self, start: usize, len: usize) -> Vec<i64> {
        let n = self.0.last().map_or(0, |r| r.start + r.len);
        let end = start.checked_add(len).filter(|&end| end <= n).unwrap_or_else(|| die(format!("exec.json: the values {start} … {start} + {len} are past its {n} values")));
        let first = self.0.partition_point(|r| r.start + r.len <= start);
        let mut out = Vec::with_capacity(len);
        for r in self.0[first..].iter().take_while(|r| r.start < end) {
            out.extend((start.max(r.start) - r.start..end.min(r.start + r.len) - r.start).map(|e| r.at(e)));
        }
        out
    }
}

/// A count, a size or a position: from 0 to `2^32`, the largest cube.
fn field(o: &Value, k: &str) -> Result<usize, String> {
    match o.get(k).map(|x| x.as_u64()) {
        None => Err(format!("{k} missing")),
        Some(Some(x)) if x <= 1 << 32 => Ok(x as usize),
        Some(_) => Err(format!("{k} = {} is not an integer from 0 to 2^32", o[k])),
    }
}

/// One rule for a tensor of `len` values: the rule, its base and the length of its range.
fn rule(p: &Value, len: usize, tables: &mut HashMap<(usize, u64), Rc<Vec<u32>>>) -> Result<(Rule, usize, usize), String> {
    let f = |k: &str| field(p, k);
    let size = |dims: &[usize]| match dims.iter().try_fold(1usize, |x, &d| x.checked_mul(d)) {
        Some(n) if n == len && n > 0 => Ok(()),
        _ => Err(format!("{len} values, its rule places {}", dims.iter().map(usize::to_string).collect::<Vec<_>>().join("·"))),
    };
    // `inner` values at each of `outer` multiples of 2^a: distinct positions iff they fit.
    let strided = |outer: usize, inner: usize, a: usize| match a {
        0..=31 if inner <= 1 << a => Ok((((outer - 1) << a) + inner, a as u32)),
        _ => Err(format!("a stride of 2^{a} for {inner} values")),
    };
    let (rule, span) = match p["rule"].as_str() {
        None => return Err("place: no rule".into()),
        Some("seq") => {
            size(&[len])?;
            (Rule::Seq, len)
        }
        Some(r @ ("tm" | "dm")) => {
            let (rows, cols) = (f("rows")?, f("cols")?);
            size(&[rows, cols])?;
            if r == "tm" {
                let (span, a) = strided(cols, rows, f("a")?)?;
                (Rule::Tm { cols, a }, span)
            } else {
                let (span, a) = strided(rows, cols, f("a")?)?;
                (Rule::Dm { cols, a }, span)
            }
        }
        Some("window") => {
            let (heads, rows, cols) = (f("heads")?, f("rows")?, f("cols")?);
            size(&[heads, rows, cols])?;
            let (span, a) = strided(heads * cols, rows, f("a")?)?;
            (Rule::Window { rows, cols, a }, span)
        }
        Some("ptril") => {
            let (heads, n, stride) = (f("heads")?, f("n")?, f("stride")?);
            size(&[heads, n, n])?;
            let inner = match p["inner"].as_str() {
                Some("row") => Inner::Row,
                Some("col") => Inner::Col,
                _ => return Err(format!("inner {} is neither \"row\" nor \"col\"", p["inner"])),
            };
            let kept = n * (n + 1) / 2;
            if heads > 1 && stride < kept {
                return Err(format!("a stride of {stride} for heads of {kept} positions"));
            }
            let delta = match tables.get(&(n, inner.code())) {
                Some(t) => Rc::clone(t),
                None => {
                    let t = Rc::new(delta(n, inner)?);
                    tables.insert((n, inner.code()), Rc::clone(&t));
                    t
                }
            };
            (Rule::Ptril { n, stride, delta }, (heads - 1) * stride + kept)
        }
        Some(r) => return Err(format!("unknown rule {r:?}")),
    };
    Ok((rule, f("base")?, span))
}

/// `δ(i, j)` at `i·n + j`, `u32::MAX` for `j > i`.
fn delta(n: usize, inner: Inner) -> Result<Vec<u32>, String> {
    let mut t = vec![u32::MAX; n * n];
    for q in (DyadicTril { r: n as u64, c: n as u64, d: 0, inner, tau: 0, base: 0 }).pieces()? {
        for i in q.i0..q.i1 {
            for j in q.j0..q.j1 {
                let (x, y) = if inner == Inner::Row { (j - q.j0, i - q.i0) } else { (i - q.i0, j - q.j0) };
                t[i as usize * n + j as usize] = (((q.base + x) << q.a) + y) as u32;
            }
        }
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const MASKED: i64 = -1;
    /// `δ(i, j)` of `dyadic-tril(4, 4, 0, row, 0, 0)`, worked out by hand: the 2 × 2 square first, then
    /// the two small triangles.
    const DELTA4: [[i64; 4]; 4] = [[4, MASKED, MASKED, MASKED], [5, 6, MASKED, MASKED], [0, 2, 7, MASKED], [1, 3, 8, 9]];

    /// Every rule once, with a gap (position 6) and stride gaps, and the positions by plain loops.
    fn small() -> (Value, Vec<i64>) {
        let ej = json!({"version": 2,
            "outputs": [
                {"name": "scalars", "kind": "primary", "len": 6, "place": {"rule": "seq", "base": 0}},
                {"name": "tokens", "kind": "primary", "len": 15, "place": {"rule": "tm", "base": 8, "rows": 3, "cols": 5, "a": 2}},
                {"name": "scores", "kind": "primary", "len": 32, "place": {"rule": "ptril", "base": 28, "heads": 2, "n": 4, "stride": 12, "inner": "row"}},
                {"name": "window", "kind": "primary", "len": 24, "place": {"rule": "window", "base": 52, "heads": 2, "rows": 4, "cols": 3, "a": 2}},
                {"name": "logits", "kind": "primary", "len": 14, "place": {"rule": "dm", "base": 80, "rows": 2, "cols": 7, "a": 3}}],
            "derived": [
                {"kind": "selected-logit", "exec_start": 91, "count": 2, "place": {"rule": "seq", "base": 95}},
                {"kind": "margin", "exec_start": 93, "count": 14, "place": {"rule": "tm", "base": 98, "rows": 2, "cols": 7, "a": 1}}]});
        let mut m: Vec<i64> = (0..6).collect();
        (0..3).for_each(|r| (0..5).for_each(|c| m.push(8 + 4 * c + r)));
        (0..2).for_each(|h| (0..4).for_each(|i| (0..4).for_each(|j| m.push(if j > i { MASKED } else { 28 + 12 * h + DELTA4[i as usize][j as usize] }))));
        (0..2).for_each(|h| (0..4).for_each(|i| (0..3).for_each(|j| m.push(52 + 4 * (3 * h + j) + i))));
        (0..2).for_each(|r| (0..7).for_each(|c| m.push(80 + 8 * r + c)));
        m.extend([95, 96]);
        (0..2).for_each(|r| (0..7).for_each(|c| m.push(98 + 2 * c + r)));
        (ej, m)
    }

    const N_W: usize = 112;

    #[test]
    fn rules_and_file_give_the_same_slices() {
        let (ej, m) = small();
        let dir = std::env::temp_dir().join(format!("ni-v2-positions-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut b = b"SV2X\x01\0\0\0".to_vec();
        [m.len() as i64, N_W as i64].iter().chain(&m).for_each(|x| b.extend(x.to_le_bytes()));
        std::fs::write(dir.join("witness_map.bin"), b).unwrap();
        let file = Positions::open(&json!({"version": 1}), &dir, m.len(), N_W);
        let rules = Positions::open(&ej, &dir, m.len(), N_W);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(matches!((&file, &rules), (Positions::File(_), Positions::Rules(_))));
        for start in 0..=m.len() {
            for len in 0..=m.len() - start {
                assert_eq!(rules.slice(start, len), m[start..start + len], "{start} + {len}");
                assert_eq!(rules.slice(start, len), file.slice(start, len));
            }
        }
    }

    /// `V2_EXEC_RULES=DIR[:DIR…]`: `exec/` directories of `script.generate --map-file`. All their values,
    /// by the rules and from the file, output by output and in slices that cross outputs.
    #[test]
    fn rules_and_file_agree_on_exports() {
        let Ok(dirs) = std::env::var("V2_EXEC_RULES") else { return };
        for d in dirs.split(':').map(Path::new) {
            let ej = super::super::read_json(&d.join("exec.json"));
            let [n, n_w] = ["n_exec", "n_w_used"].map(|k| ej[k].as_u64().unwrap() as usize);
            let Positions::Rules(rules) = Positions::open(&ej, d, n, n_w) else { panic!("{}: not version 2", d.display()) };
            if !d.join("witness_map.bin").exists() {
                println!("{}: {} values of {} tensors, the rules load; no file to compare with", d.display(), n, rules.0.len());
                continue;
            }
            let file = MapFile::open(&d.join("witness_map.bin"), n, n_w);
            for r in &rules.0 {
                assert_eq!(rules.slice(r.start, r.len), file.slice(r.start, r.len), "{}: value {}", d.display(), r.start);
            }
            const STEP: usize = 1_000_003;
            for start in (0..n).step_by(STEP) {
                let len = STEP.min(n - start);
                assert_eq!(rules.slice(start, len), file.slice(start, len), "{}: {start} + {len}", d.display());
            }
            println!("{}: {} values of {} tensors, the rules and the file agree", d.display(), n, rules.0.len());
        }
    }

    #[test]
    fn refusals() {
        let (honest, m) = small();
        let parse = |ej: &Value| Rules::parse(ej, m.len(), N_W).map(|_| ());
        assert_eq!(parse(&honest), Ok(()));
        assert!(Rules::parse(&honest, m.len(), N_W - 1).unwrap_err().contains("margin: its rule reaches position 111 past n_w^used = 111"));
        assert!(Rules::parse(&honest, m.len() + 1, N_W).unwrap_err().contains("add up to 107 values, n_exec is 108"));
        let bad = |path: &str, value: Value, text: &str| {
            let mut ej = honest.clone();
            let (parent, key) = path.rsplit_once('/').unwrap();
            let o = ej.pointer_mut(parent).unwrap().as_object_mut().unwrap();
            if value.is_null() { o.remove(key) } else { o.insert(key.into(), value) };
            let e = parse(&ej).unwrap_err();
            assert!(e.contains(text), "{path}: {e}");
        };
        // A length: missing, of the wrong type, not the rule's own.
        bad("/outputs/1/len", Value::Null, "tokens: len missing");
        bad("/outputs/1/len", json!("15"), "tokens: len = \"15\" is not an integer");
        bad("/outputs/1/len", json!(16), "tokens: 16 values, its rule places 3·5");
        bad("/outputs/0/len", json!(0), "scalars: 0 values");
        bad("/outputs/2/len", json!(31), "scores: 31 values, its rule places 2·4·4");
        bad("/derived/1/count", Value::Null, "margin: count missing");
        // `seq` has no size of its own: the values after it no longer start where they should.
        bad("/outputs/0/len", json!(7), "selected-logit: exec_start 91, the values before it are 92");
        // Ranges that meet, a range past the end.
        bad("/outputs/1/place/base", json!(5), "the rules of scalars and tokens overlap at position 5");
        bad("/outputs/3/place/base", json!(49), "the rules of scores and window overlap at position 49");
        bad("/derived/1/place/base", json!(99), "margin: its rule reaches position 112 past n_w^used = 112");
        bad("/outputs/0/place/base", json!(u64::MAX), "is not an integer from 0 to 2^32");
        bad("/outputs/4/place/a", json!(31), "logits: its rule reaches position");
        // Two values of one tensor on one position.
        bad("/outputs/1/place/a", json!(1), "tokens: a stride of 2^1 for 3 values");
        bad("/outputs/4/place/a", json!(2), "logits: a stride of 2^2 for 7 values");
        bad("/outputs/3/place/a", json!(64), "window: a stride of 2^64");
        bad("/outputs/2/place/stride", json!(9), "scores: a stride of 9 for heads of 10 positions");
        // The form.
        bad("/outputs/1/place", Value::Null, "tokens: place: no rule");
        bad("/outputs/1/place/rule", json!("tn"), "tokens: unknown rule \"tn\"");
        bad("/outputs/1/place/base", Value::Null, "tokens: base missing");
        bad("/outputs/2/place/inner", json!("rows"), "scores: inner \"rows\" is neither");
        bad("/outputs/4/kind", json!("public"), "logits: kind \"public\" in version 2");
    }

    /// The check at run time, per output; a version 1 file has no lengths.
    #[test]
    fn output_lengths() {
        let (ej, m) = small();
        let p = Positions::Rules(Rules::parse(&ej, m.len(), N_W).unwrap());
        assert_eq!(p.check_len(1, "tokens", 15), Ok(()));
        assert_eq!(p.check_len(1, "tokens", 14), Err("the model's output tokens has 14 values, exec.json says 15".into()));
    }
}
