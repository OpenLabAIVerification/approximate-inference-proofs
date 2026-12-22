//! Tamper sweep: every single modification of a valid proof, or of the statement,
//! must be rejected.
//!
//! 1. Named tampers: every field element of every message, `S`, the commitment, structural
//!    changes (rounds or coefficients added or dropped), entries of the opening, and the
//!    statement itself (claimed outputs, `b`, `ε`).
//! 2. A byte sweep: one bit flipped in each byte of the serialized proof outside the opening
//!    (every `--stride`-th byte), then decoded and verified.
//!
//! Prints one JSON summary line; exit code 0 iff the original is accepted and every tamper is
//! rejected.

use std::collections::BTreeMap;
use std::path::PathBuf;

use clap::Parser;
use ni::select::Pcs;
use ni::proof::Proof;
use ni::public::{Kind, load_prompt};
use ni::statement::{B_DEFAULT, D_BITS_DEFAULT, EPS_DEFAULT, Statement};
use ni::verifier::load_instance;
use rug::{Integer, Rational};
use serde_json::json;

#[derive(Parser)]
struct Cli {
    #[arg(long)]
    model: String,
    #[arg(long)]
    data_dir: PathBuf,
    #[arg(long = "in")]
    input: PathBuf,
    /// The user-level input; default: the export's prompt.json.
    #[arg(long)]
    prompt: Option<PathBuf>,
    #[arg(long, default_value_t = D_BITS_DEFAULT)]
    d_bits: u32,
    #[arg(long, default_value_t = B_DEFAULT)]
    b: u32,
    #[arg(long, default_value_t = EPS_DEFAULT)]
    eps: f64,
    /// Flip a bit in every `stride`-th byte of the proof outside the opening.
    #[arg(long, default_value_t = 1)]
    stride: usize,
    /// The commitment scheme.
    #[arg(long, value_enum, default_value_t = Pcs::Clear)]
    pcs: Pcs,
    /// With BitZ: about this many single-bit flips spread over the opening.
    #[arg(long, default_value_t = 200)]
    opening_flips: usize,
    /// The protocol: v1 (the default) or v2 (docs/PROTOCOL.md). Under v2, --pcs is not read,
    /// and v1's --d-bits, --b and --eps are refused.
    #[arg(long, value_enum, default_value_t = ni::v2::cli::Protocol::V1)]
    protocol: ni::v2::cli::Protocol,
    #[command(flatten)]
    v2: ni::v2::cli::V2Args,
}

/// The first clause of a rejection reason, for grouping.
fn kind(reason: &str) -> String {
    let r = reason.split(':').next().unwrap_or(reason);
    if r.starts_with("sum-check") && reason.contains("round") {
        let tail = reason.rsplit(": ").next().unwrap_or("");
        format!("{}: {}", r.split(',').next().unwrap_or(r), tail)
    } else {
        r.to_string()
    }
}

fn main() {
    let cli = Cli::parse();
    if cli.protocol == ni::v2::cli::Protocol::V2 {
        // v1's parameters are not read under v2: refuse them rather than ignore them.
        if cli.d_bits != D_BITS_DEFAULT || cli.b != B_DEFAULT || cli.eps != EPS_DEFAULT {
            eprintln!("ni-tamper --protocol v2 does not read --d-bits, --b or --eps (use --f-x, --b-w, --eps-bits, --f-c)");
            std::process::exit(2);
        }
        ni::v2::cli::tamper_main(&cli.model, &cli.data_dir, &cli.input, cli.prompt.as_deref(), &cli.v2, cli.stride, cli.opening_flips);
    }
    let inst = load_instance(&cli.model, &cli.data_dir, cli.d_bits).expect("load instance");
    let prompt_path = cli.prompt.clone().unwrap_or_else(|| cli.data_dir.join(&cli.model).join("prompt.json"));
    let prompt = load_prompt(&prompt_path).unwrap();
    let claimed = Statement::public_from_bytes(&std::fs::read(cli.input.join("statement.bin")).unwrap()).unwrap();
    let layout = inst.layout.clone();
    let stmt = inst.statement(cli.d_bits, cli.b, Rational::from_f64(cli.eps).unwrap(), &prompt, &claimed).unwrap();
    let bytes = std::fs::read(cli.input.join("proof.bin")).unwrap();
    let proof = Proof::from_bytes(&bytes).unwrap();
    let check = |s: &Statement, p: &Proof| cli.pcs.verify(s, &inst, p);

    let original = check(&stmt, &proof);
    if let Err(e) = &original {
        println!("{}", json!({"model": cli.model, "original": "rejected", "reason": e}));
        std::process::exit(2);
    }

    // Named tampers.
    let mut cases: Vec<(String, Statement, Proof)> = Vec::new();
    let mut add = |name: String, s: &Statement, p: Proof| cases.push((name, s.clone(), p));
    {
        let mut p = proof.clone();
        p.commitment[0] ^= 1;
        add("commitment[0] ^= 1".into(), &stmt, p);
        let mut p = proof.clone();
        let n = p.commitment.len();
        p.commitment[n - 1] ^= 0x80;
        add("commitment[last] ^= 0x80".into(), &stmt, p);
        for (name, s) in [
            ("S + 1", Integer::from(&proof.s + 1)),
            ("S − 1", Integer::from(&proof.s - 1)),
            ("2S", Integer::from(&proof.s * 2)),
            ("S = 0", Integer::new()),
            ("S = −1", Integer::from(-1)),
        ] {
            let mut p = proof.clone();
            p.s = s;
            add(name.into(), &stmt, p);
        }
        for j in 0..proof.sc1.len() {
            for c in 0..proof.sc1[j].len() {
                let mut p = proof.clone();
                p.sc1[j][c] ^= 1;
                add(format!("sc1[{j}][{c}] ^= 1"), &stmt, p);
            }
        }
        for i in 0..3 {
            let mut p = proof.clone();
            p.v[i] ^= 1;
            add(format!("v[{i}] ^= 1"), &stmt, p);
        }
        for j in 0..proof.sc2.len() {
            for c in 0..proof.sc2[j].len() {
                let mut p = proof.clone();
                p.sc2[j][c] ^= 1;
                add(format!("sc2[{j}][{c}] ^= 1"), &stmt, p);
            }
        }
        for (i, name) in ["u_a", "u_b", "u_c", "u_z", "y"].iter().enumerate() {
            let mut p = proof.clone();
            p.fin[i] ^= 1;
            add(format!("{name} ^= 1"), &stmt, p);
        }
        let mut p = proof.clone();
        p.sc1.pop();
        add("sc1: last round dropped".into(), &stmt, p);
        let mut p = proof.clone();
        p.sc1.push(proof.sc1.last().unwrap().clone());
        add("sc1: extra round".into(), &stmt, p);
        let mut p = proof.clone();
        p.sc2.pop();
        add("sc2: last round dropped".into(), &stmt, p);
        let mut p = proof.clone();
        p.sc1[0].push(0);
        add("sc1[0]: extra zero coefficient".into(), &stmt, p);
        let mut p = proof.clone();
        p.sc2[0].pop();
        add("sc2[0]: coefficient dropped".into(), &stmt, p);
        match cli.pcs {
            // ClearPcs: the opening is f⁺, 16 bytes per entry.
            Pcs::Clear => {
                let n_w = layout.n_w();
                for (name, i) in [("0", 0), ("first padding", layout.wit_len), ("n_w/2", n_w / 2), ("last", n_w - 1)] {
                    if i < n_w {
                        let mut p = proof.clone();
                        p.opening[16 * i] ^= 1;
                        add(format!("opening f⁺[{name}] ^= 1"), &stmt, p);
                    }
                }
            }
            // BitZ: the opening is the Π_BitZ proof. One bit flipped at about `opening_flips`
            // positions spread over it, which covers every part (Rounds 1–2, GKR, ring switch,
            // Ligerito's messages and openings).
            Pcs::Bitz => {
                let len = proof.opening.len();
                for i in (0..len).step_by((len / cli.opening_flips.max(1)).max(1)) {
                    let mut p = proof.clone();
                    p.opening[i] ^= 1 << (i % 8);
                    add(format!("opening byte {i} ^= {}", 1 << (i % 8)), &stmt, p);
                }
            }
        }
        let mut p = proof.clone();
        p.opening.truncate(p.opening.len() - 16);
        add("opening truncated".into(), &stmt, p);
        // The first entry of every public segment (the constant 1, each input, each lookup
        // output such as GPT-2's embedding, each output), and the last output.
        let last = stmt.public.len() - 1;
        let mut entries: Vec<(String, usize)> = inst
            .public
            .segments
            .iter()
            .map(|s| (format!("public[{}] ({:?} {})", s.offset, s.kind, s.name), s.offset))
            .collect();
        if inst.public.segments.last().is_some_and(|s| s.kind == Kind::Output && s.len > 1) {
            entries.push((format!("public[{last}] (last output)"), last));
        }
        for (name, i) in entries {
            let mut s = stmt.clone();
            s.public[i] += 1;
            add(format!("statement: {name} + 1"), &s, proof.clone());
        }
        let mut s = stmt.clone();
        s.b -= 1;
        add("statement: b − 1".into(), &s, proof.clone());
        let mut s = stmt.clone();
        s.eps *= 2;
        add("statement: 2ε".into(), &s, proof.clone());
        // An out numerator of N_X + 1, given to verify directly (its hypothesis check)…
        let mut s = stmt.clone();
        s.public[last] = (1i128 << ni::statement::N_X_BITS) + 1;
        add("statement: out = N_X + 1".into(), &s, proof.clone());
    }
    // …and in the prover's statement file, where the load-time format check refuses it.
    let mut big = claimed.clone();
    *big.last_mut().unwrap() = (1i128 << ni::statement::N_X_BITS) + 1;
    let load_check = inst.statement(cli.d_bits, cli.b, Rational::from_f64(cli.eps).unwrap(), &prompt, &big);
    if load_check.is_ok() {
        println!("{}", json!({"model": cli.model, "original": "accepted", "accepted_tampers": ["statement file: out = N_X + 1 passed the load-time check"]}));
        std::process::exit(2);
    }

    let mut accepted = Vec::new();
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let named = cases.len();
    for (name, s, p) in &cases {
        match check(s, p) {
            Ok(_) => accepted.push(name.clone()),
            Err(e) => *reasons.entry(kind(&e)).or_default() += 1,
        }
    }

    // Byte sweep over the serialized proof outside the opening (the opening is the tail).
    let head = bytes.len() - proof.opening.len();
    let mut swept = 0;
    let mut decode_rejects = 0;
    for i in (0..head).step_by(cli.stride.max(1)) {
        let mut b = bytes.clone();
        b[i] ^= 1;
        swept += 1;
        match Proof::from_bytes(&b) {
            Err(_) => decode_rejects += 1,
            Ok(p) => match check(&stmt, &p) {
                Ok(_) => accepted.push(format!("byte {i} ^= 1")),
                Err(e) => *reasons.entry(kind(&e)).or_default() += 1,
            },
        }
    }
    *reasons.entry("decode".into()).or_default() += decode_rejects;

    let ok = accepted.is_empty();
    println!(
        "{}",
        json!({
            "model": cli.model,
            "pcs": cli.pcs.name(),
            "original": "accepted",
            "named_tampers": named,
            "byte_flips": swept,
            "byte_flip_stride": cli.stride,
            "accepted_tampers": accepted,
            "all_rejected": ok,
            "rejection_reasons": reasons,
        })
    );
    if !ok {
        std::process::exit(2);
    }
}
