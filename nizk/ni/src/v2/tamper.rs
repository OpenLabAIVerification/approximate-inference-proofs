//! The v2 tamper sweep: every single
//! modification of a valid proof, of the statement, or of a bound parameter must be rejected.
//!
//! 1. Named tampers: `cm` (the verifier's round-1 check), the root of `F_w`, `S`, every
//!    coefficient of every round polynomial (both sum-checks, the product sum-check and both
//!    reductions), each of the six `v` and the six `u`, `u_z`, `y_θ`, `y_w`, every factor value
//!    `â_p`, `b̂_p`, `y′_θ`, `y′_w`, structural changes, bits of both openings, the public values,
//!    the token ids, `ε` and `b_w`.
//! 2. The format check: a public value of magnitude `2^24 + 2^{−F_g}` is refused before the
//!    transcript; `2^24` itself passes the check (the proof, made for another statement, is then
//!    rejected by the first sum-check).
//! 3. A byte sweep: one bit flipped in every `stride`-th byte of the serialized proof outside the
//!    openings.

use std::collections::BTreeMap;

use bitz::typed::{self, Oracle};
use rug::Integer;
use serde_json::{Value, json};

use super::instance::{Instance, PubKind, R_PUB_BITS, Statement};
use super::proof::Proof;
use super::verifier::verify;

/// The first clause of a rejection reason, for grouping.
fn kind(reason: &str) -> String {
    let r = reason.split(':').next().unwrap_or(reason);
    if reason.contains(", round ") {
        let tail = reason.rsplit(": ").next().unwrap_or("");
        format!("{}: {}", r.split(',').next().unwrap_or(r), tail)
    } else {
        r.to_string()
    }
}

pub struct Options {
    pub stride: usize,
    pub opening_flips: usize,
}

/// Run the sweep. `inst` is changed in place for the parameter tampers and restored.
pub fn sweep(inst: &mut Instance, st: &Statement, proof: &Proof, bytes: &[u8], opt: &Options) -> Value {
    if let Err(e) = verify(inst, st, proof) {
        return json!({"original": "rejected", "reason": e, "all_rejected": false});
    }
    let mut accepted: Vec<String> = Vec::new();
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut named = 0usize;
    let mut first_reason: BTreeMap<String, String> = BTreeMap::new();

    // Proof tampers.
    let mut cases: Vec<(String, Proof)> = Vec::new();
    let mut add = |name: String, p: Proof| cases.push((name, p));
    {
        let mut p = proof.clone();
        p.cm[0] ^= 1;
        add("cm[0] ^= 1 (another cm)".into(), p);
        let mut p = proof.clone();
        p.cm.pop();
        add("cm: 31 bytes".into(), p);
        let mut p = proof.clone();
        p.root_w[0] ^= 1;
        add("root of F_w [0] ^= 1".into(), p);
        let mut p = proof.clone();
        let n = p.root_w.len();
        p.root_w[n - 1] ^= 0x80;
        add("root of F_w [last] ^= 0x80".into(), p);
        for (name, s) in [
            ("S + 1", Integer::from(&proof.s + 1)),
            ("S − 1", Integer::from(&proof.s - 1)),
            ("2S", Integer::from(&proof.s * 2)),
            ("S = 0", Integer::new()),
            ("S = −1", Integer::from(-1)),
        ] {
            let mut p = proof.clone();
            p.s = s;
            add(name.into(), p);
        }
        for j in 0..proof.sc1.len() {
            for c in 0..proof.sc1[j].len() {
                let mut p = proof.clone();
                p.sc1[j][c] ^= 1;
                add(format!("sc1[{j}][{c}] ^= 1"), p);
            }
        }
        for (i, name) in ["v_A", "v_B", "v_C", "v_Aex", "v_Bex", "v_Cex"].iter().enumerate() {
            let mut p = proof.clone();
            p.v[i] ^= 1;
            add(format!("{name} ^= 1"), p);
        }
        for j in 0..proof.sc2.len() {
            for c in 0..proof.sc2[j].len() {
                let mut p = proof.clone();
                p.sc2[j][c] ^= 1;
                add(format!("sc2[{j}][{c}] ^= 1"), p);
            }
        }
        for (i, name) in ["u_A", "u_B", "u_C", "u_Aex", "u_Bex", "u_Cex", "u_z", "y_θ", "y_w"].iter().enumerate() {
            let mut p = proof.clone();
            p.fin[i] ^= 1;
            add(format!("{name} ^= 1"), p);
        }
        for j in 0..proof.stage.red_theta.len() {
            for c in 0..proof.stage.red_theta[j].len() {
                let mut p = proof.clone();
                p.stage.red_theta[j][c] ^= 1;
                add(format!("red/theta[{j}][{c}] ^= 1"), p);
            }
        }
        let mut p = proof.clone();
        p.stage.y_theta_prime ^= 1;
        add("y′_θ ^= 1".into(), p);
        for j in 0..proof.stage.red_w.len() {
            for c in 0..proof.stage.red_w[j].len() {
                let mut p = proof.clone();
                p.stage.red_w[j][c] ^= 1;
                add(format!("red/w[{j}][{c}] ^= 1"), p);
            }
        }
        let mut p = proof.clone();
        p.stage.y_w_prime ^= 1;
        add("y′_w ^= 1".into(), p);
        // Structure.
        let mut p = proof.clone();
        p.sc1.pop();
        add("sc1: last round dropped".into(), p);
        let mut p = proof.clone();
        p.sc1.push(proof.sc1.last().unwrap().clone());
        add("sc1: extra round".into(), p);
        let mut p = proof.clone();
        p.sc2.pop();
        add("sc2: last round dropped".into(), p);
        let mut p = proof.clone();
        p.sc1[0].push(0);
        add("sc1[0]: extra zero coefficient".into(), p);
        let mut p = proof.clone();
        p.sc2[0].pop();
        add("sc2[0]: coefficient dropped".into(), p);
        // Π_prod: every coefficient of the product sum-check, every factor value
        // â_p, b̂_p, and the structure of both.
        for j in 0..proof.stage.prod_sc.len() {
            for c in 0..proof.stage.prod_sc[j].len() {
                let mut p = proof.clone();
                p.stage.prod_sc[j][c] ^= 1;
                add(format!("prod/sc[{j}][{c}] ^= 1"), p);
            }
        }
        for i in 0..proof.stage.factors.len() {
            let mut p = proof.clone();
            p.stage.factors[i] ^= 1;
            add(format!("prod/factors[{i}] ^= 1 (a factor value â_p or b̂_p)"), p);
        }
        let mut p = proof.clone();
        p.stage.prod_sc.push(vec![0, 0, 0]);
        add("prod/sc: an extra round".into(), p);
        if !proof.stage.prod_sc.is_empty() {
            let mut p = proof.clone();
            p.stage.prod_sc.pop();
            add("prod/sc: last round dropped".into(), p);
        }
        let mut p = proof.clone();
        p.stage.factors.push(0);
        add("prod/factors: an extra value".into(), p);
        if !proof.stage.factors.is_empty() {
            let mut p = proof.clone();
            p.stage.factors.pop();
            add("prod/factors: last value dropped".into(), p);
        }
        if proof.stage.factors.len() >= 2 {
            let mut p = proof.clone();
            p.stage.factors.swap(0, 1);
            add("prod/factors: the first two values exchanged".into(), p);
        }
        let mut p = proof.clone();
        p.stage.red_theta.pop();
        add("red/theta: last round dropped".into(), p);
        let mut p = proof.clone();
        p.stage.red_w.push(proof.stage.red_w.last().unwrap().clone());
        add("red/w: extra round".into(), p);
        let mut p = proof.clone();
        std::mem::swap(&mut p.stage.red_theta, &mut p.stage.red_w);
        add("the two reductions exchanged".into(), p);
        // The openings: one bit at about `opening_flips` positions spread over each, which covers
        // every part (Rounds 1–2, GKR, ring switch, Ligerito's messages and openings).
        for (which, len) in [("θ", proof.open_theta.len()), ("w", proof.open_w.len())] {
            for i in (0..len).step_by((len / opt.opening_flips.max(1)).max(1)) {
                let mut p = proof.clone();
                let o = if which == "θ" { &mut p.open_theta } else { &mut p.open_w };
                o[i] ^= 1 << (i % 8);
                add(format!("opening {which} byte {i} ^= {}", 1 << (i % 8)), p);
            }
            let mut p = proof.clone();
            let o = if which == "θ" { &mut p.open_theta } else { &mut p.open_w };
            o.truncate(len - 16);
            add(format!("opening {which} truncated"), p);
        }
        let mut p = proof.clone();
        std::mem::swap(&mut p.open_theta, &mut p.open_w);
        add("the two openings exchanged".into(), p);
    }
    for (name, p) in &cases {
        if p == proof {
            // A change that leaves the proof as it is (2S when S = 0) is not a tamper.
            continue;
        }
        named += 1;
        match verify(inst, st, p) {
            Ok(_) => accepted.push(name.clone()),
            Err(e) => {
                *reasons.entry(kind(&e)).or_default() += 1;
                first_reason.entry(name.clone()).or_insert(e);
            }
        }
    }
    drop(cases);

    // Statement tampers: the first value of every public segment, and the last output.
    let mut off = 0;
    let mut entries: Vec<(String, usize)> = Vec::new();
    let mut last_out = None;
    for s in &inst.pubsegs {
        entries.push((format!("public value {off} ({} {}) + 1", s.kind.tag(), s.name), off));
        if s.kind == PubKind::Out {
            last_out = Some(off + s.len - 1);
        }
        off += s.len;
    }
    if let Some(j) = last_out {
        entries.push((format!("public value {j} (last out) + 1"), j));
    }
    for (name, j) in entries {
        let mut s = st.clone();
        s.public[j] += 1;
        named += 1;
        match verify(inst, &s, proof) {
            Ok(_) => accepted.push(name),
            Err(e) => *reasons.entry(kind(&e)).or_default() += 1,
        }
    }
    let mut s = st.clone();
    s.reply_ids.push(0);
    named += 1;
    match verify(inst, &s, proof) {
        Ok(_) => accepted.push("a reply token id added".into()),
        Err(e) => *reasons.entry(kind(&e)).or_default() += 1,
    }
    // Every token id, changed (they define the public one-hot factors).
    for (which, n) in [("prompt", st.prompt_ids.len()), ("reply", st.reply_ids.len())] {
        for i in 0..n {
            let mut s = st.clone();
            let ids = if which == "prompt" { &mut s.prompt_ids } else { &mut s.reply_ids };
            ids[i] = if ids[i] == 0 { 1 } else { ids[i] - 1 };
            named += 1;
            match verify(inst, &s, proof) {
                Ok(_) => accepted.push(format!("{which} token id {i} changed")),
                Err(e) => *reasons.entry(kind(&e)).or_default() += 1,
            }
        }
    }

    // The format check (docs/PROTOCOL.md §3.5.2, §3.8): above 2^24 refused before the transcript, 2^24 itself not.
    let f_g = inst.par.grids.f_g();
    let bound = 1i128 << (R_PUB_BITS + f_g);
    let mut format = json!({});
    if let Some(j) = last_out {
        for (key, val, want_format) in [("above (2^24·D_g + 1)", bound + 1, true), ("below (−2^24·D_g − 1)", -bound - 1, true), ("at the bound (2^24·D_g)", bound, false), ("at the bound (−2^24·D_g)", -bound, false)] {
            let mut s = st.clone();
            s.public[j] = val;
            named += 1;
            let pre = inst.check_statement(&s);
            let r = verify(inst, &s, proof);
            let ok = match (&pre, &r) {
                (Err(e), Err(_)) if want_format => e.contains("format check") && e.contains("before the transcript"),
                (Ok(()), Err(e)) if !want_format => !e.contains("format check"),
                _ => false,
            };
            format[key] = json!({"format_check": match &pre { Ok(()) => "passed".to_string(), Err(e) => e.clone() },
                                  "verdict": match &r { Ok(_) => "accept".to_string(), Err(e) => format!("reject: {e}") }, "as_expected": ok});
            if !ok {
                accepted.push(format!("format check, out {key}"));
            } else if let Err(e) = &r {
                *reasons.entry(kind(e)).or_default() += 1;
            }
        }
    }

    // Bound parameters: ε and b_w.
    let eps = inst.par.eps.clone();
    inst.par.eps *= 2;
    named += 1;
    match verify(inst, st, proof) {
        Ok(_) => accepted.push("instance: 2ε".into()),
        Err(e) => *reasons.entry(kind(&e)).or_default() += 1,
    }
    inst.par.eps = eps;
    let (w, b_w) = (inst.w.clone(), inst.par.b_w);
    if let Ok(p) = typed::Params::new(Oracle::W, b_w + 1, w.n_used, w.k, w.f_bits, w.split) {
        inst.w = p;
        inst.par.b_w = b_w + 1;
        named += 1;
        match verify(inst, st, proof) {
            Ok(_) => accepted.push("instance: b_w + 1".into()),
            Err(e) => *reasons.entry(kind(&e)).or_default() += 1,
        }
        inst.w = w;
        inst.par.b_w = b_w;
    }

    // The margin block's descriptor is bound (docs/PROTOCOL.md §3.11, §4.8). Each change of T, of c_R or
    // of a placement of the descriptor is rejected: by `assert_parameters()` when the changed
    // descriptor is no longer admissible, by the transcript (item 4b) otherwise. R_w follows b_w
    // (above); the reply is item 8 (the token ids above).
    let mut margin_tampers = 0usize;
    if let Some(orig) = inst.margin.clone() {
        let unit = if inst.par.grids.f_c > inst.par.grids.f_x { 1i128 << (inst.par.grids.f_c - inst.par.grids.f_x) } else { 1 };
        let seg = inst.pubsegs.iter().position(|s| s.kind == PubKind::Range);
        let mut cases: Vec<(String, super::margin::MarginBlock, Option<u64>)> = Vec::new();
        let mut c = orig.clone();
        c.a_t += unit;
        cases.push(("margin: T + 1/D_x".into(), c, None));
        let mut c = orig.clone();
        c.a_t -= unit;
        cases.push(("margin: T − 1/D_x".into(), c, None));
        let mut c = orig.clone();
        c.a_t *= 2;
        cases.push(("margin: 2T".into(), c, None));
        let mut c = orig.clone();
        c.rows.base += 1;
        cases.push(("margin: the row piece moved".into(), c, None));
        let mut c = orig.clone();
        c.logits.base += 1;
        cases.push(("margin: the logits' piece moved".into(), c, None));
        let mut c = orig.clone();
        c.vals.base += 1;
        cases.push(("margin: the margin values' piece moved".into(), c, None));
        let mut c = orig.clone();
        if let Some(q) = c.vals.base.checked_sub(1) {
            c.vals.base = q;
            cases.push(("margin: the margin values' piece moved down".into(), c, None));
        }
        let mut c = orig.clone();
        c.u.pieces[0].base += 1;
        cases.push(("margin: the placement of u moved".into(), c, None));
        let mut c = orig.clone();
        c.p = c.p.saturating_sub(1);
        cases.push(("margin: another block as the selected logit".into(), c, None));
        let mut c = orig.clone();
        c.n_dec += 1;
        cases.push(("margin: n_dec + 1".into(), c, None));
        // c_R moved to the next column, with its public segment.
        let mut c = orig.clone();
        c.c_r += 1;
        cases.push(("margin: c_R moved (with its segment)".into(), c.clone(), Some(c.c_r)));
        cases.push(("margin: c_R moved (the segment left)".into(), c, None));
        for (name, mb, seg_col) in cases {
            inst.margin = Some(mb);
            if let (Some(i), Some(col)) = (seg, seg_col) {
                inst.pubsegs[i].col0 = col;
            }
            named += 1;
            margin_tampers += 1;
            match verify(inst, st, proof) {
                Ok(_) => accepted.push(name),
                Err(e) => {
                    *reasons.entry(kind(&e)).or_default() += 1;
                    first_reason.entry(name).or_insert(e);
                }
            }
            if let Some(i) = seg {
                inst.pubsegs[i].col0 = orig.c_r;
            }
        }
        // The descriptor dropped: the proof of an instance with a margin block must not verify for
        // the same instance without it (its statement is weaker).
        inst.margin = None;
        named += 1;
        margin_tampers += 1;
        match verify(inst, st, proof) {
            Ok(_) => accepted.push("margin: the block dropped".into()),
            Err(e) => {
                *reasons.entry(kind(&e)).or_default() += 1;
                first_reason.entry("margin: the block dropped".into()).or_insert(e);
            }
        }
        inst.margin = Some(orig);
    }

    // Byte sweep over the serialized proof outside the openings.
    let head = proof.head_len();
    let (mut swept, mut decode_rejects) = (0usize, 0usize);
    for i in (0..head).step_by(opt.stride.max(1)) {
        let mut b = bytes.to_vec();
        b[i] ^= 1;
        swept += 1;
        match Proof::from_bytes(&b) {
            Err(_) => decode_rejects += 1,
            Ok(p) if p.to_bytes() != b => decode_rejects += 1,
            Ok(p) => match verify(inst, st, &p) {
                Ok(_) => accepted.push(format!("byte {i} ^= 1")),
                Err(e) => *reasons.entry(kind(&e)).or_default() += 1,
            },
        }
    }
    *reasons.entry("decode".into()).or_default() += decode_rejects;

    let pick = |k: &str| first_reason.get(k).cloned();
    json!({
        "original": "accepted",
        "named_tampers": named,
        "byte_flips": swept,
        "byte_flip_stride": opt.stride,
        "accepted_tampers": accepted,
        "all_rejected": accepted.is_empty(),
        "rejection_reasons": reasons,
        "format_check": format,
        "reasons_of": {
            "another cm": pick("cm[0] ^= 1 (another cm)"),
            "y_θ": pick("y_θ ^= 1"), "y_w": pick("y_w ^= 1"), "u_z": pick("u_z ^= 1"),
            "y′_θ": pick("y′_θ ^= 1"), "y′_w": pick("y′_w ^= 1"),
            "v_Aex": pick("v_Aex ^= 1"), "u_Aex": pick("u_Aex ^= 1"), "S + 1": pick("S + 1"),
            "prod/sc[0][0]": pick("prod/sc[0][0] ^= 1"),
            "factor 0": pick("prod/factors[0] ^= 1 (a factor value â_p or b̂_p)"),
            "factor 1": pick("prod/factors[1] ^= 1 (a factor value â_p or b̂_p)"),
        },
        "prod_sc_rounds": proof.stage.prod_sc.len(),
        "factor_values": proof.stage.factors.len(),
        "margin_tampers": margin_tampers,
        "margin_reasons": {
            "T + 1/D_x": pick("margin: T + 1/D_x"), "2T": pick("margin: 2T"),
            "row piece": pick("margin: the row piece moved"), "logits": pick("margin: the logits' piece moved"),
            "values": pick("margin: the margin values' piece moved"), "u": pick("margin: the placement of u moved"),
            "c_R": pick("margin: c_R moved (with its segment)"), "dropped": pick("margin: the block dropped"),
        },
    })
}
