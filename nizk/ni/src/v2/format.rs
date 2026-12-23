//! The v2 instance files of docs/FORMAT.md: the loader the verifier and the
//! prover share, the prover's files (`witness.bin`, `theta.bin`, `statement.bin`), and the
//! commitment of a micro-benchmark's weights (`ni-v2-theta`).
//!
//! The loader makes the checks of docs/FORMAT.md §12 in its order: parse (unknown keys refused),
//! the six matrix files, the weight pin, then `assert_parameters()` and the error budget; the
//! statement's checks run when a statement is given ([`Instance::check_statement`]).

use std::path::{Path, PathBuf};

use bitz::typed::{self, Oracle, Split, store};
use rug::{Integer, Rational};
use serde::Deserialize;
use serde_json::{Value, json};

use super::budget;
use super::instance::{Block, Csr, Grids, Instance, Layout, MATRIX_LABELS, MatrixFacts, PubKind, PubSegment, RunParams, Statement, Structure};
use super::margin::MarginBlock;
use super::oracle::{ThetaOracle, ThetaPin};
use super::place::{DyadicTril, Inner, Piece, Placement, Support};
use super::prod::{Factor, ProdBlock, PublicRule, RoundBlock};
use super::template::{Address, Class, ColKind, Coord, Form, LocalEntry, Mat, Pair, RowKind, Template};
use super::tmpl::{self, Names};

pub const FORMAT_TAG: &str = "spain-v2-instance";
pub const FORMAT_VERSION: u32 = 1;
pub const INSTANCE_FILE: &str = "instance.json";

/// Whether `dir` holds an instance in this format.
pub fn is_format_dir(dir: &Path) -> bool {
    dir.join(INSTANCE_FILE).is_file()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GridsJ {
    #[serde(rename = "F_x")]
    f_x: u32,
    #[serde(rename = "F_theta")]
    f_theta: u32,
    #[serde(rename = "F_c")]
    f_c: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EpsJ {
    num: String,
    den: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockJ {
    c_star: u64,
    k: usize,
    n_used: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayoutJ {
    k: usize,
    theta: BlockJ,
    w: BlockJ,
    c_one: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ThetaJ {
    dummy: Option<bool>,
    pin: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StructJ {
    approx_rows: u64,
    exact_rows: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SegJ {
    kind: String,
    name: String,
    col0: u64,
    len: u64,
    values: Option<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TokJ {
    prompt: Vec<u64>,
    reply_len: u64,
}

type PieceJ = (u64, u64, u64, u64, String, u32, u64);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SupportJ {
    rule: String,
    d: Option<i64>,
    /// `row-intervals` and `col-intervals` (docs/PROTOCOL.md §4.8's parameters): read so that their refusal names
    /// the rule, which this implementation does not offer yet.
    #[allow(dead_code)]
    intervals: Option<Vec<(u64, u64)>>,
}

/// A placement by the rule `dyadic-tril` (docs/PROTOCOL.md §3.4.2): the rule's name and its six
/// parameters. The pieces are never in the file: the loader generates them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RuleJ {
    rule: String,
    #[serde(rename = "R")]
    r: u64,
    #[serde(rename = "C")]
    c: u64,
    d: i64,
    inner: String,
    tau: u64,
    #[serde(rename = "B")]
    b: u64,
}

/// `{"packed": RULE}`: the rows of a supported rounding block placed by the rule.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackedJ {
    packed: RuleJ,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FactorJ {
    kind: String,
    pieces: Option<Vec<PieceJ>>,
    /// A packed factor (docs/PROTOCOL.md §3.5.4), in place of `pieces` and `support`.
    packed: Option<RuleJ>,
    support: Option<SupportJ>,
    param: Option<String>,
    rule: Option<String>,
    first: Option<u64>,
    count: Option<u64>,
    stride: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProdJ {
    #[serde(rename = "M")]
    m: u64,
    #[serde(rename = "K")]
    k: u64,
    #[serde(rename = "N")]
    n: u64,
    left: FactorJ,
    right: FactorJ,
    block: PieceJ,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlaceJ {
    pieces: Option<Vec<PieceJ>>,
    /// The `Ŷ` of a supported rounding block (docs/PROTOCOL.md §3.6.2) placed by the rule, in place of
    /// `pieces`. Refused everywhere else (a bias, the margin block's `u`).
    packed: Option<RuleJ>,
    param: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RoundJ {
    p: u64,
    /// The support of a supported rounding block (docs/PROTOCOL.md §3.6.2), `{"rule": "tril", "d": 0}`.
    support: Option<SupportJ>,
    /// One piece (an array of seven), or `{"packed": RULE}` for a supported block's packed rows.
    rows: Value,
    g: String,
    bias: Option<PlaceJ>,
    out: PlaceJ,
}

/// The margin block descriptor (docs/FORMAT.md, "Changes", 2026-12-16; docs/PROTOCOL.md §3.7).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MarginJ {
    n_dec: u64,
    #[serde(rename = "V")]
    v: u64,
    /// The index of the selected-logit block.
    p: u64,
    /// `a_T = T·D_c`, a decimal string.
    #[serde(rename = "T")]
    t: String,
    rows: PieceJ,
    logits: PieceJ,
    u: PlaceJ,
    /// The margin values' piece.
    #[serde(rename = "values")]
    v_piece: PieceJ,
    #[serde(rename = "c_R")]
    c_r: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileJ {
    format: String,
    version: u32,
    grids: GridsJ,
    b_w: u32,
    b_theta: u32,
    eps: EpsJ,
    theta_split: String,
    layout: LayoutJ,
    theta: ThetaJ,
    structures: StructJ,
    public: Vec<SegJ>,
    tokens: TokJ,
    products: Vec<ProdJ>,
    rounding: Vec<RoundJ>,
    kappa: u64,
    /// Optional: the margin block. An instance without the key has none.
    margin: Option<MarginJ>,
    /// Optional: the templates (docs/PROTOCOL.md §3.12). An instance without the key has none, and is v2's.
    templates: Option<TemplatesJ>,
}

/// The templates: whether the six matrix files hold a remainder, and the list. A coordinate is
/// written as the digest writes it: the index of an axis, then `i`, then `j`. Names are for
/// messages only.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TemplatesJ {
    remainder: String,
    list: Vec<TemplateJ>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TemplateJ {
    name: Option<String>,
    axes: Vec<u64>,
    /// `null` for none; the key is required.
    #[serde(deserialize_with = "required")]
    pair: Option<PairJ>,
    rows: Vec<RowKindJ>,
    cols: Vec<ColKindJ>,
    /// `[matrix, row kind, column kind, numerator over D_c as a decimal string]`.
    entries: Vec<(String, usize, usize, String)>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PairJ {
    #[serde(rename = "R")]
    r: u64,
    #[serde(rename = "C")]
    c: u64,
    d: i64,
    inner: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RowKindJ {
    name: Option<String>,
    structure: String,
    at: AddressJ,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ColKindJ {
    name: Option<String>,
    space: String,
    at: Option<AddressJ>,
    param: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AddressJ {
    mode: String,
    #[serde(rename = "B")]
    b: u64,
    strided: Vec<(u64, u64)>,
    digits: Option<Vec<(u64, u32)>>,
}

/// An optional value whose key must be present.
fn required<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    Option::deserialize(d)
}

fn piece(p: &PieceJ) -> Result<Piece, String> {
    let inner = match p.4.as_str() {
        "row" => Inner::Row,
        "col" => Inner::Col,
        x => return Err(format!("piece {p:?}: inner must be \"row\" or \"col\", not {x:?}")),
    };
    Ok(Piece { i0: p.0, i1: p.1, j0: p.2, j1: p.3, inner, a: p.5, base: p.6 })
}

fn placement(ps: &[PieceJ]) -> Result<Placement, String> {
    Ok(Placement::new(ps.iter().map(piece).collect::<Result<_, _>>()?))
}

/// A packed placement from its rule (docs/PROTOCOL.md §3.4.2, §4.6, §4.7.3): the rule's name must be
/// `dyadic-tril`, and the pieces are generated here from the six parameters.
fn packed(r: &RuleJ, what: &str) -> Result<Placement, String> {
    if r.rule != DyadicTril::NAME {
        return Err(format!("{what}: unknown placement rule {:?} (only {:?}, docs/PROTOCOL.md §3.4.2); refused before the transcript", r.rule, DyadicTril::NAME));
    }
    let inner = match r.inner.as_str() {
        "row" => Inner::Row,
        "col" => Inner::Col,
        x => return Err(format!("{what}: inner must be \"row\" or \"col\", not {x:?}")),
    };
    Placement::packed(DyadicTril { r: r.r, c: r.c, d: r.d, inner, tau: r.tau, base: r.b }).map_err(|e| format!("{what}: {e}; refused before the transcript"))
}

/// A placement given by `pieces`, or by `packed` where docs/PROTOCOL.md §3.4.2, §3.5.4, §3.6.2 allows a packed placement.
fn place_of(pj: &PlaceJ, what: &str, may_pack: bool) -> Result<Placement, String> {
    match (&pj.pieces, &pj.packed) {
        (Some(ps), None) => placement(ps),
        (None, Some(r)) if may_pack => packed(r, what),
        (None, Some(_)) => Err(format!("{what}: a packed placement is not allowed here (docs/PROTOCOL.md §3.4.2: a committed factor, or the rows and the output of a supported rounding block)")),
        (Some(_), Some(_)) => Err(format!("{what}: a placement is given by pieces or by a rule, not both")),
        (None, None) => Err(format!("{what}: pieces missing")),
    }
}

/// The support of a factor or of a rounding block: only `tril(d)` is implemented (docs/PROTOCOL.md §3.5.3).
fn support_of(s: &SupportJ, what: &str) -> Result<Support, String> {
    match (s.rule.as_str(), s.d) {
        // tril's only parameter is d (`intervals` with tril is refused, not dropped).
        ("tril", Some(_)) if s.intervals.is_some() => Err(format!("{what}: support tril takes d only, not intervals")),
        ("tril", Some(d)) => Ok(Support::Tril(d)),
        ("tril", None) => Err(format!("{what}: support tril needs d")),
        (r @ ("triu" | "row-intervals" | "col-intervals"), _) => Err(format!("{what}: support rule {r} is not implemented (only tril; docs/PROTOCOL.md §3.5.3); refused before the transcript")),
        (r, _) => Err(format!("{what}: unknown support rule {r:?}; refused before the transcript")),
    }
}

fn i128_of(s: &str, what: &str) -> Result<i128, String> {
    s.parse::<i128>().map_err(|_| format!("{what}: {s:?} is not a decimal integer that fits an i128"))
}

/// The templates of the file: the only parser of a description. The list it returns is the one
/// that the digest hashes, `assert_parameters()` checks and the verifier evaluates. Refuses what
/// cannot be written as a [`Template`]; every other rule of docs/PROTOCOL.md §3.12 and §3.11 is [`tmpl::check`]'s.
/// Also returns the names, and whether there is no remainder.
fn templates(j: &TemplatesJ) -> Result<(Vec<Template>, Vec<Names>, bool), String> {
    const END: &str = "refused before the transcript";
    if j.list.is_empty() {
        return Err(format!("templates: an empty list (an instance without templates has no key \"templates\"); {END}"));
    }
    let no_remainder = match j.remainder.as_str() {
        "none" => true,
        "files" => false,
        x => return Err(format!("templates: unknown remainder {x:?}; {END}")),
    };
    let (mut list, mut names) = (Vec::with_capacity(j.list.len()), Vec::with_capacity(j.list.len()));
    for (nu, t) in j.list.iter().enumerate() {
        let title = tmpl::title(nu, t.name.as_deref());
        let n_axes = t.axes.len();
        let pair = match &t.pair {
            None => None,
            Some(p) => {
                let inner = match p.inner.as_str() {
                    "row" => Inner::Row,
                    "col" => Inner::Col,
                    x => return Err(format!("{title}, pair: inner must be \"row\" or \"col\", not {x:?}; {END}")),
                };
                Some(Pair { r: p.r, c: p.c, d: p.d, inner })
            }
        };
        let mut rows = Vec::with_capacity(t.rows.len());
        for (r, k) in t.rows.iter().enumerate() {
            let e = |what: String| format!("{title}, row kind {r}: {what}; {END}");
            let class = match k.structure.as_str() {
                "approx" => Class::Approx,
                "exact" => Class::Exact,
                x => return Err(e(format!("unknown structure {x:?}"))),
            };
            rows.push(RowKind { class, addr: address(&k.at, n_axes).map_err(e)? });
        }
        let mut cols = Vec::with_capacity(t.cols.len());
        for (c, k) in t.cols.iter().enumerate() {
            let e = |what: String| format!("{title}, column kind {c}: {what}; {END}");
            let at = || address(k.at.as_ref().ok_or_else(|| "at missing".to_string())?, n_axes);
            cols.push(match k.space.as_str() {
                "w" => ColKind::W(at().map_err(e)?),
                "theta" => ColKind::Theta(at().map_err(e)?),
                "one" if k.at.is_some() => return Err(e("a column kind of space one has no address".into())),
                "one" => ColKind::One,
                x => return Err(e(format!("unknown space {x:?}"))),
            });
            if k.param.is_some() && k.space != "theta" {
                return Err(e("param names a model parameter in Θ".into()));
            }
        }
        let mut entries = Vec::with_capacity(t.entries.len());
        for (i, (mat, row, col, g)) in t.entries.iter().enumerate() {
            let mat = match mat.as_str() {
                "A" => Mat::A,
                "B" => Mat::B,
                "C" => Mat::C,
                x => return Err(format!("{title}, entry {i}: unknown matrix {x:?} (A, B or C); {END}")),
            };
            entries.push(LocalEntry { mat, row: *row, col: *col, g: i128_of(g, &format!("{title}, entry {i}")).map_err(|e| format!("{e}; {END}"))? });
        }
        list.push(Template { axes: t.axes.clone(), pair, rows, cols, entries });
        names.push(Names {
            template: t.name.clone(),
            rows: t.rows.iter().map(|k| k.name.clone()).collect(),
            cols: t.cols.iter().map(|k| k.name.clone()).collect(),
            params: t.cols.iter().map(|k| k.param.clone()).collect(),
        });
    }
    Ok((list, names, no_remainder))
}

/// [`templates`] on the object that the key `templates` holds (the tests of descriptions that
/// come without an instance).
#[cfg(test)]
pub(super) fn templates_of(v: Value) -> Result<(Vec<Template>, Vec<Names>, bool), String> {
    templates(&serde_json::from_value(v).map_err(|e| e.to_string())?)
}

/// An address of a template with `n_axes` axes (docs/PROTOCOL.md §3.12.2).
fn address(j: &AddressJ, n_axes: usize) -> Result<Address, String> {
    // The inverse of `tmpl::coord_number`. A number past `j`'s is an axis that does not exist.
    let coord = |x: u64| match x.checked_sub(n_axes as u64) {
        Some(0) => Coord::I,
        Some(1) => Coord::J,
        _ => Coord::Axis(x as usize),
    };
    let form = match (j.mode.as_str(), &j.digits) {
        ("digits", Some(d)) => Form::Digits(d.iter().map(|(x, p)| (coord(*x), *p)).collect()),
        ("digits", None) => return Err("digits missing".into()),
        ("packed", None) => Form::Packed,
        ("packed", Some(_)) => return Err("a packed address has no digits".into()),
        (x, _) => return Err(format!("unknown address mode {x:?}")),
    };
    Ok(Address { base: j.b, strided: j.strided.iter().map(|(x, stride)| (coord(*x), *stride)).collect(), form })
}

/// Whether the instance directory's file has templates, for the choice of a run's mode before the
/// instance is loaded (`super::cli`). Nothing else is read: the loader parses the file itself. A
/// file that does not parse has none here, and the loader reports it.
pub fn has_templates(dir: &Path) -> bool {
    #[derive(Deserialize)]
    struct Peek {
        templates: Option<serde::de::IgnoredAny>,
    }
    let text = std::fs::read_to_string(dir.join(INSTANCE_FILE)).unwrap_or_default();
    serde_json::from_str::<Peek>(&text).is_ok_and(|p| p.templates.is_some())
}

fn factor(f: &FactorJ, what: &str) -> Result<Factor, String> {
    match f.kind.as_str() {
        "theta" | "w" => {
            if f.rule.is_some() || f.first.is_some() || f.count.is_some() || f.stride.is_some() {
                return Err(format!("{what}: a committed factor has no rule, first, count or stride"));
            }
            let oracle = if f.kind == "theta" { Oracle::Theta } else { Oracle::W };
            // `param` names a model parameter, which lives in Θ: on a `w` factor it would be read
            // and checked against nothing.
            if oracle == Oracle::W && f.param.is_some() {
                return Err(format!("{what}: `param` names a model parameter in Θ; a `w` factor has none"));
            }
            // A factor is placed by pieces, or packed by the rule dyadic-tril (docs/PROTOCOL.md §3.5.4).
            let place = match (&f.pieces, &f.packed) {
                (Some(ps), None) => placement(ps)?,
                (None, Some(r)) => packed(r, what)?,
                (Some(_), Some(_)) => return Err(format!("{what}: a factor is placed by pieces or by a rule, not both")),
                (None, None) => return Err(format!("{what}: pieces missing")),
            };
            let support = f.support.as_ref().map(|s| support_of(s, what)).transpose()?;
            Ok(Factor::Committed { oracle, place, support, param: f.param.clone() })
        }
        "public" => {
            if f.support.is_some() {
                return Err(format!("{what}: a support on a public factor (docs/PROTOCOL.md §3.5.3: committed factors only); refused before the transcript"));
            }
            if f.packed.is_some() {
                return Err(format!("{what}: a packed placement on a public factor (docs/PROTOCOL.md §3.11: committed factors only); refused before the transcript"));
            }
            if f.pieces.is_some() || f.param.is_some() {
                return Err(format!("{what}: a public factor has no pieces and no param"));
            }
            let rule = match f.rule.as_deref() {
                Some("onehot-rows") => PublicRule::OnehotRows,
                Some("onehot-cols") => PublicRule::OnehotCols,
                r => return Err(format!("{what}: unknown public rule {r:?}")),
            };
            let get = |x: Option<u64>, k: &str| x.ok_or_else(|| format!("{what}: {k} missing"));
            Ok(Factor::Public { rule, first: get(f.first, "first")?, count: get(f.count, "count")?, stride: get(f.stride, "stride")? })
        }
        k => Err(format!("{what}: unknown factor kind {k:?}")),
    }
}

/// Read one matrix file (docs/FORMAT.md §3) into canonical form.
pub fn read_matrix(path: &Path, label: &str, rows: u64, k: usize) -> Result<Csr, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = |what: &str| format!("{}: {what}", path.display());
    if bytes.len() < 32 || &bytes[0..4] != b"SV2M" || u32::from_le_bytes(bytes[4..8].try_into().unwrap()) != 1 {
        return Err(bad("not a v2 matrix file (magic SV2M, version 1)"));
    }
    let lab: Vec<u8> = bytes[8..16].iter().copied().take_while(|b| *b != 0).collect();
    if lab != label.as_bytes() {
        return Err(bad(&format!("label {:?}, expected {label}", String::from_utf8_lossy(&lab))));
    }
    let r = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let nnz64 = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
    if r != rows {
        return Err(bad(&format!("{r} rows, the instance says {rows}")));
    }
    // The file's own nnz is bounded by its length before anything is computed or reserved from
    // it (32 + nnz·24 can wrap, and nnz entries must not be reserved unchecked).
    if nnz64 > ((bytes.len() - 32) / 24) as u64 {
        return Err(bad(&format!("the header says nnz = {nnz64}, more entries than the file's {} bytes hold", bytes.len())));
    }
    let nnz = nnz64 as usize;
    if bytes.len() != 32 + nnz * 24 {
        return Err(bad("length does not match nnz"));
    }
    let (rw, rest) = bytes[32..].split_at(4 * nnz);
    let (cl, rest) = rest.split_at(4 * nnz);
    let (lo, hi) = rest.split_at(8 * nnz);
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
    let mut e = Vec::with_capacity(nnz);
    for i in 0..nnz {
        let l = u64::from_le_bytes(lo[8 * i..8 * i + 8].try_into().unwrap());
        let h = i64::from_le_bytes(hi[8 * i..8 * i + 8].try_into().unwrap());
        let c = u32_at(cl, i);
        if k < 32 && (c as u64) >> k != 0 {
            return Err(bad(&format!("entry {i}: column {c} outside the cube of 2^{k} columns")));
        }
        e.push((u32_at(rw, i), c, ((h as i128) << 64) | l as i128));
    }
    Csr::from_entries(rows as usize, e).map_err(|x| bad(&x))
}

/// Read a file of `i128` values (`witness.bin`: magic `SV2W`; `theta.bin`: `SV2T`;
/// docs/FORMAT.md §10): returns `(F, b, values)`.
pub fn read_ints(path: &Path, magic: &[u8; 4]) -> Result<(u32, u32, Vec<i128>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = |what: &str| format!("{}: {what}", path.display());
    if bytes.len() < 24 || &bytes[0..4] != magic || u32::from_le_bytes(bytes[4..8].try_into().unwrap()) != 1 {
        return Err(bad(&format!("not a {} file, version 1", String::from_utf8_lossy(magic))));
    }
    let f = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let b = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let n64 = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    if n64 > ((bytes.len() - 24) / 16) as u64 {
        return Err(bad(&format!("the header says n = {n64}, more values than the file's {} bytes hold", bytes.len())));
    }
    let n = n64 as usize;
    if bytes.len() != 24 + 16 * n {
        return Err(bad("length does not match n"));
    }
    let (lo, hi) = bytes[24..].split_at(8 * n);
    Ok((f, b, (0..n).map(|i| ((i64::from_le_bytes(hi[8 * i..8 * i + 8].try_into().unwrap()) as i128) << 64) | u64::from_le_bytes(lo[8 * i..8 * i + 8].try_into().unwrap()) as i128).collect()))
}

/// Write a file of `i128` values in the format of [`read_ints`] (tests and tools).
pub fn write_ints(path: &Path, magic: &[u8; 4], f: u32, b: u32, v: &[i128]) -> Result<(), String> {
    let mut out = magic.to_vec();
    for x in [1u32, f, b] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
    for x in v {
        out.extend_from_slice(&(*x as u64).to_le_bytes());
    }
    for x in v {
        out.extend_from_slice(&((*x >> 64) as i64).to_le_bytes());
    }
    std::fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
}

/// The refusal of a shape record for an instance with templates: the record's frame does not
/// know the templates' rows, and an instance without a remainder has no matrix to stream.
pub const NO_SHAPE_RECORD: &str = "an instance with templates has no shape record";

/// What the loader returns besides the instance: where its weight pin lives.
pub struct Loaded {
    pub instance: Instance,
    /// The pin record (None for the dummy) and its path.
    pub record: Option<(PathBuf, Value)>,
}

/// One entry of the pin record's layout table: a matrix's placement as stored, or a vector's run.
enum PinEntry {
    Matrix(Placement),
    Vector { offset: u64, len: u64 },
}

/// The pin record's layout table (docs/FORMAT.md §8), parsed strictly: `matrices[]`
/// with `name` and `pieces`, `vectors[]` with `name`, `offset`, `len`, each field present and of
/// its type, no name twice. Other keys of an entry are allowed (a store's record has `N`, `base`, …).
/// `None` when the record has no layout table.
fn pin_layout(rec: &Value) -> Result<Option<std::collections::HashMap<String, PinEntry>>, String> {
    let lay = &rec["layout"];
    if lay.is_null() {
        return Ok(None);
    }
    let bad = |what: &str| format!("weight pin layout: {what}");
    let mut out = std::collections::HashMap::new();
    let arr = |k: &str| -> Result<&Vec<Value>, String> { lay[k].as_array().ok_or_else(|| bad(&format!("`{k}` must be an array"))) };
    for m in arr("matrices")? {
        let name = m["name"].as_str().ok_or_else(|| bad("a matrix without a string `name`"))?;
        let ps: Vec<PieceJ> = serde_json::from_value(m["pieces"].clone()).map_err(|e| bad(&format!("pieces of {name}: {e}")))?;
        if out.insert(name.to_string(), PinEntry::Matrix(placement(&ps)?)).is_some() {
            return Err(bad(&format!("the name {name} occurs twice")));
        }
    }
    for v in arr("vectors")? {
        let name = v["name"].as_str().ok_or_else(|| bad("a vector without a string `name`"))?;
        let get = |k: &str| v[k].as_u64().ok_or_else(|| bad(&format!("{name}: `{k}` missing or not an unsigned integer")));
        if out.insert(name.to_string(), PinEntry::Vector { offset: get("offset")?, len: get("len")? }).is_some() {
            return Err(bad(&format!("the name {name} occurs twice")));
        }
    }
    Ok(Some(out))
}

/// The `param` check (docs/FORMAT.md §5, §6): a placement must be the one the pin record's layout
/// table gives that parameter, as stored or transposed (a matrix), or its run (a vector).
fn check_param(lay: &std::collections::HashMap<String, PinEntry>, name: &str, pl: &Placement, what: &str) -> Result<(), String> {
    match lay.get(name) {
        Some(PinEntry::Matrix(rec_pl)) => {
            if *pl == *rec_pl || *pl == rec_pl.transposed() {
                return Ok(());
            }
            Err(format!("{what}: the placement of {name} is not the one the weight pin's layout records"))
        }
        Some(PinEntry::Vector { offset, len }) => {
            if *pl == Placement::one(Piece::whole(1, *len, Inner::Row, 0, *offset)) {
                return Ok(());
            }
            Err(format!("{what}: the placement of {name} is not its run [{offset}, {offset} + {len}) in the weight pin's layout"))
        }
        None => Err(format!("{what}: the parameter {name} is not in the weight pin's layout")),
    }
}

/// The `param` check of a template's `theta` kind: its range `[lo, hi]` starts at the run of that
/// parameter, a vector, in the weight pin's layout, and stays inside it.
fn check_template_param(lay: &std::collections::HashMap<String, PinEntry>, name: &str, lo: u64, hi: u64, what: &str) -> Result<(), String> {
    match lay.get(name) {
        Some(PinEntry::Vector { offset, len }) if lo == *offset && hi - lo < *len => Ok(()),
        Some(PinEntry::Vector { offset, len }) => Err(format!("{what}: not inside the run [{offset}, {offset} + {len}) of {name} in the weight pin's layout, or not starting at {offset}")),
        Some(PinEntry::Matrix(_)) => Err(format!("{what}: the parameter {name} is a matrix in the weight pin's layout; a column kind names a vector")),
        None => Err(format!("{what}: the parameter {name} is not in the weight pin's layout")),
    }
}

/// Load an instance directory (docs/FORMAT.md §12, steps 1–5).
pub fn load(dir: &Path) -> Result<Loaded, String> {
    load_from(dir, None)
}

/// Stream mode: load an instance directory **without its matrix files**.
/// Every step of [`load`] runs in the same order, except that the six matrices are hollow
/// ([`Csr::hollow`], with the row counts of `structures`), their digests, `max_abs` and column span
/// are `facts` (the shape record's; [`MatrixFacts::placeholder`] when `None`, for the shape tool
/// before it has read the matrices), and `assert_parameters()` is its descriptor part
/// ([`Instance::assert_descriptors`]). The matrix files are not opened. The caller checks the
/// record against the instance (`super::stream::ShapeStream::check_instance`): the row counts, the
/// width and the frame the record's matrix checks were made against.
pub fn load_hollow(dir: &Path, facts: Option<&MatrixFacts>) -> Result<Loaded, String> {
    load_from(dir, Some(facts.cloned().unwrap_or_else(MatrixFacts::placeholder)))
}

fn load_from(dir: &Path, hollow: Option<MatrixFacts>) -> Result<Loaded, String> {
    let path = dir.join(INSTANCE_FILE);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let j: FileJ = serde_json::from_str(&text).map_err(|e| format!("{INSTANCE_FILE}: {e}"))?;
    if j.format != FORMAT_TAG || j.version != FORMAT_VERSION {
        return Err(format!("{INSTANCE_FILE}: format {:?} version {}, expected {FORMAT_TAG:?} version {FORMAT_VERSION}", j.format, j.version));
    }
    let (tmpls, tmpl_names, no_remainder) = j.templates.as_ref().map(templates).transpose()?.unwrap_or_default();
    if hollow.is_some() && !tmpls.is_empty() {
        return Err(NO_SHAPE_RECORD.into());
    }
    let grids = Grids { f_x: j.grids.f_x, f_theta: j.grids.f_theta, f_c: j.grids.f_c };
    let (num, den) = (i128_of(&j.eps.num, "eps.num")?, i128_of(&j.eps.den, "eps.den")?);
    if num <= 0 || den <= 0 {
        return Err("eps: numerator and denominator must be positive".into());
    }
    let split = Split::parse(&j.theta_split)?;
    let par = RunParams { grids, b_w: j.b_w, eps: Rational::from((Integer::from(num), Integer::from(den))), split };
    let blk = |b: &BlockJ| Block { c_star: b.c_star, k: b.k, n_used: b.n_used };
    let layout = Layout { k: j.layout.k, theta: blk(&j.layout.theta), w: blk(&j.layout.w), c_one: j.layout.c_one };
    if layout.k > 32 {
        return Err(format!("layout: n = 2^{} > 2^32", layout.k));
    }
    // The weight pin (docs/FORMAT.md §8).
    let (theta, record) = match (&j.theta.dummy, &j.theta.pin) {
        (Some(true), None) => {
            let pin = ThetaPin::dummy(grids.f_x, split)?;
            if j.b_theta != typed::DUMMY_B || grids.f_theta != grids.f_x || (layout.theta.k, layout.theta.n_used) != (typed::DUMMY_K, typed::DUMMY_N) {
                return Err("theta: the dummy oracle has b_θ = 8, F_θ = F_x, k_θ = 12, n_θ^used = 4096 (docs/PROTOCOL.md §3.9)".into());
            }
            (pin, None)
        }
        (None, Some(p)) => {
            let pp = if Path::new(p).is_absolute() { PathBuf::from(p) } else { dir.join(p) };
            let (pin, rec) = ThetaPin::from_record(&pp)?;
            let tp = &pin.params;
            if (tp.b, tp.f_bits, tp.k, tp.n_used) != (j.b_theta, grids.f_theta, layout.theta.k, layout.theta.n_used) {
                return Err(format!(
                    "theta: the pin record has b = {}, F = {}, k = {}, n_used = {}; the instance says b_theta = {}, F_theta = {}, k = {}, n_used = {}",
                    tp.b, tp.f_bits, tp.k, tp.n_used, j.b_theta, grids.f_theta, layout.theta.k, layout.theta.n_used
                ));
            }
            (pin, Some((pp, rec)))
        }
        _ => return Err("theta: exactly one of {\"dummy\": true} or {\"pin\": PATH}".into()),
    };
    // The six matrix files; none is opened when the templates leave no remainder.
    let hollow = match no_remainder {
        true => Some(MatrixFacts::empty(j.structures.approx_rows as usize, j.structures.exact_rows as usize, layout.k)),
        false => hollow,
    };
    let rows = [j.structures.approx_rows, j.structures.approx_rows, j.structures.approx_rows, j.structures.exact_rows, j.structures.exact_rows, j.structures.exact_rows];
    let mut mats = Vec::with_capacity(6);
    for (label, r) in MATRIX_LABELS.iter().zip(rows) {
        if hollow.is_some() {
            // Stream mode, or no remainder: the structure's row count only (bounded as Csr::from_entries bounds it).
            if r > 1u64 << 32 {
                return Err(format!("{label}: a structure with {r} rows: more than 2^32"));
            }
            mats.push(Csr::hollow(r as usize));
            continue;
        }
        mats.push(read_matrix(&dir.join(format!("{label}.bin")), label, r, layout.k)?);
    }
    let mut it = mats.into_iter();
    let mut next = || it.next().unwrap();
    let approx = Structure { a: next(), b: next(), c: next() };
    let exact = Structure { a: next(), b: next(), c: next() };
    // Public segments.
    let mut pubsegs = Vec::with_capacity(j.public.len());
    let mut in_values = Vec::with_capacity(j.public.len());
    for s in &j.public {
        let kind = match s.kind.as_str() {
            "one" => PubKind::One,
            "in" => PubKind::In,
            "out" => PubKind::Out,
            "range" => PubKind::Range,
            k => return Err(format!("public: unknown segment kind {k:?}")),
        };
        let vals = match (kind, &s.values) {
            (PubKind::In, Some(v)) => {
                if v.len() as u64 != s.len {
                    return Err(format!("public segment {}: {} values for a length of {}", s.name, v.len(), s.len));
                }
                Some(v.iter().map(|x| i128_of(x, "public value")).collect::<Result<Vec<_>, _>>()?)
            }
            (PubKind::In, None) => return Err(format!("public segment {}: an `in` segment carries its values", s.name)),
            (_, Some(_)) => return Err(format!("public segment {}: only `in` segments carry values", s.name)),
            (_, None) => None,
        };
        pubsegs.push(PubSegment { kind, name: s.name.clone(), col0: s.col0, len: s.len as usize });
        in_values.push(vals);
    }
    // Product and rounding blocks.
    let mut prod = Vec::with_capacity(j.products.len());
    for (p, b) in j.products.iter().enumerate() {
        prod.push(ProdBlock {
            m: b.m,
            k: b.k,
            n: b.n,
            left: factor(&b.left, &format!("block {p}, left factor"))?,
            right: factor(&b.right, &format!("block {p}, right factor"))?,
            block: piece(&b.block)?,
        });
    }
    let mut round = Vec::with_capacity(j.rounding.len());
    for (i, r) in j.rounding.iter().enumerate() {
        // Ŷ lives in W and names no model parameter (an `out.param` is refused).
        if r.out.param.is_some() {
            return Err(format!("rounding block {i}: out has no `param` (Ŷ is in W; only Θ placements name a model parameter)"));
        }
        // The rows are one piece, or `{"packed": RULE}` (docs/PROTOCOL.md §3.6.2); Ŷ is `pieces` or `packed`.
        let rows = match &r.rows {
            Value::Array(_) => Placement::one(piece(&serde_json::from_value::<PieceJ>(r.rows.clone()).map_err(|e| format!("rounding block {i}: rows: {e}"))?)?),
            Value::Object(_) => packed(&serde_json::from_value::<PackedJ>(r.rows.clone()).map_err(|e| format!("rounding block {i}: rows: {e}"))?.packed, &format!("rounding block {i}: rows"))?,
            _ => return Err(format!("rounding block {i}: rows must be one piece or {{\"packed\": RULE}}")),
        };
        round.push(RoundBlock {
            p: r.p as usize,
            rows,
            g: i128_of(&r.g, &format!("rounding block {i}: g"))?,
            bias: r.bias.as_ref().map(|b| place_of(b, &format!("rounding block {i}: bias"), false)).transpose()?,
            bias_param: r.bias.as_ref().and_then(|b| b.param.clone()),
            out: place_of(&r.out, &format!("rounding block {i}: out"), true)?,
            support: r.support.as_ref().map(|s| support_of(s, &format!("rounding block {i}"))).transpose()?,
        });
    }
    let mut inst = match &hollow {
        None => Instance::from_parts(par, layout, pubsegs, approx, exact, theta)?.with_products(prod, round),
        Some(f) => {
            let mut i = Instance::from_parts_facts(par, layout, pubsegs, (approx.rows(), exact.rows()), theta, f)?.with_products(prod, round);
            i.col_span = f.max_col.max(i.used_cols());
            i
        }
    };
    inst.prompt_ids = j.tokens.prompt.clone();
    inst.reply_len = j.tokens.reply_len as usize;
    inst.in_values = in_values;
    if let Some(mj) = &j.margin {
        // u lives in W and names no model parameter.
        if mj.u.param.is_some() {
            return Err("margin: u has no `param` (it is in W)".into());
        }
        inst.margin = Some(MarginBlock {
            n_dec: mj.n_dec,
            v: mj.v,
            p: usize::try_from(mj.p).map_err(|_| "margin: p does not fit".to_string())?,
            a_t: i128_of(&mj.t, "margin: T (a_T = T·D_c)")?,
            rows: piece(&mj.rows)?,
            logits: piece(&mj.logits)?,
            u: place_of(&mj.u, "margin: u", false)?,
            vals: piece(&mj.v_piece)?,
            c_r: mj.c_r,
        });
    }
    inst.templates = tmpls;
    inst.template_names = tmpl_names;
    inst.no_remainder = no_remainder;
    if j.kappa != inst.kappa() as u64 {
        return Err(format!("kappa: the file says {}, the blocks give κ = {}", j.kappa, inst.kappa()));
    }
    if hollow.is_some() && !no_remainder { inst.assert_descriptors()? } else { inst.assert_parameters()? }
    // The `param` names against the pin record's layout (not bound; docs/FORMAT.md §5, §6).
    if let Some(lay) = record.as_ref().map(|(_, rec)| pin_layout(rec)).transpose()?.flatten() {
        for (p, b) in inst.prod.iter().enumerate() {
            for (side, f) in [("left", &b.left), ("right", &b.right)] {
                if let Factor::Committed { oracle: Oracle::Theta, place, param: Some(name), .. } = f {
                    check_param(&lay, name, place, &format!("block {p}, {side} factor"))?;
                }
            }
        }
        for rb in &inst.round {
            if let (Some(bp), Some(name)) = (&rb.bias, &rb.bias_param) {
                check_param(&lay, name, bp, &format!("rounding block {}, bias", rb.p))?;
            }
        }
        for (what, name, lo, hi) in tmpl::param_ranges(&inst.templates, &inst.template_names) {
            check_template_param(&lay, &name, lo, hi, &what)?;
        }
    }
    budget::check(&inst)?;
    Ok(Loaded { instance: inst, record })
}

/// The prover's weight oracle for a loaded instance: the dummy; the weights of `theta.bin` next
/// to the instance, committed in memory; or the store in the directory of the pin record.
pub fn theta_oracle(dir: &Path, l: &Loaded) -> Result<ThetaOracle, String> {
    let inst = &l.instance;
    match &l.record {
        None => ThetaOracle::dummy(inst.par.grids.f_x, inst.par.split),
        Some((pin_path, _)) => {
            let tb = dir.join("theta.bin");
            if tb.is_file() {
                let (f, b, t) = read_ints(&tb, b"SV2T")?;
                if (f, b) != (inst.par.grids.f_theta, inst.theta.params.b) {
                    return Err(format!("theta.bin: F = {f}, b = {b}; the instance has F_θ = {}, b_θ = {}", inst.par.grids.f_theta, inst.theta.params.b));
                }
                ThetaOracle::memory(&inst.theta.params, t)
            } else {
                ThetaOracle::stored(pin_path.parent().unwrap_or(Path::new(".")))
            }
        }
    }
}

/// `ni-v2-theta <dir>`: commit a micro-benchmark's weights (`theta.bin`) with the parameters of
/// its `instance.json` (`b_theta`, `F_theta`, `layout.theta`, the instance's `theta_split`), and
/// write the pin record `theta_cm.json` (docs/FORMAT.md §8). `theta_layout.json`, if present, is
/// copied into the record (its `layout`, `layout_rule` and any other key).
pub fn commit_theta(dir: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(dir.join(INSTANCE_FILE)).map_err(|e| format!("{INSTANCE_FILE}: {e}"))?;
    let j: FileJ = serde_json::from_str(&text).map_err(|e| format!("{INSTANCE_FILE}: {e}"))?;
    let split = Split::parse(&j.theta_split)?;
    let p = typed::Params::new(Oracle::Theta, j.b_theta, j.layout.theta.n_used, j.layout.theta.k, j.grids.f_theta, split)?;
    let (f, b, t) = read_ints(&dir.join("theta.bin"), b"SV2T")?;
    if (f, b) != (j.grids.f_theta, j.b_theta) {
        return Err("theta.bin: grid or width differs from instance.json".into());
    }
    let start = std::time::Instant::now();
    let o = ThetaOracle::memory(&p, t)?;
    let secs = start.elapsed().as_secs_f64();
    let mut rec = json!({
        "what": "the pin record of a micro-benchmark's weight oracle (FORMAT.md §8), written by ni-v2-theta",
        "cm": store::hex(&o.cm()),
        "params": store::params_json(&p),
        "b_theta": j.b_theta, "F_theta": j.grids.f_theta, "D_theta": format!("2^{}", j.grids.f_theta), "theta_split": split.text(),
        "source": {"file": "theta.bin"},
        "commit_seconds": secs,
    });
    let lay = dir.join("theta_layout.json");
    if lay.is_file() {
        let extra: Value = serde_json::from_str(&std::fs::read_to_string(&lay).map_err(|e| e.to_string())?).map_err(|e| format!("theta_layout.json: {e}"))?;
        if let (Some(r), Value::Object(x)) = (rec.as_object_mut(), extra) {
            for (k, v) in x {
                if k == "cm" || k == "params" {
                    return Err("theta_layout.json may not set cm or params".into());
                }
                r.insert(k, v);
            }
        }
    }
    std::fs::write(dir.join("theta_cm.json"), serde_json::to_string_pretty(&rec).unwrap() + "\n").map_err(|e| e.to_string())?;
    Ok(rec)
}

/// The prover's inputs next to a loaded instance: the claimed statement and the witness.
pub fn prover_inputs(dir: &Path, l: &Loaded, witness: Option<&Path>, statement: Option<&Path>) -> Result<(Statement, Vec<i128>), String> {
    let inst = &l.instance;
    let sp = statement.map(Path::to_path_buf).unwrap_or_else(|| dir.join("statement.bin"));
    let st = Statement::from_bytes(&std::fs::read(&sp).map_err(|e| format!("{}: {e}", sp.display()))?)?;
    let wp = witness.map(Path::to_path_buf).unwrap_or_else(|| dir.join("witness.bin"));
    let (f, b, w) = read_ints(&wp, b"SV2W")?;
    if (f, b) != (inst.par.grids.f_x, inst.par.b_w) {
        return Err(format!("{}: F = {f}, b = {b}; the instance has F_x = {}, b_w = {}", wp.display(), inst.par.grids.f_x, inst.par.b_w));
    }
    Ok((st, w))
}
