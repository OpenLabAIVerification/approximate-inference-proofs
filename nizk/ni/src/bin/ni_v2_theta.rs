//! `ni-v2-theta <instance dir>…`: commit a micro-benchmark's weights (`theta.bin`) with the
//! parameters of its `instance.json` and write the pin record `theta_cm.json` next to it
//! (docs/FORMAT.md §8). The verifier reads `cm` from that record and never from
//! the prover. Prints one JSON line per directory.

fn main() {
    let dirs: Vec<String> = std::env::args().skip(1).collect();
    if dirs.is_empty() {
        eprintln!("usage: ni-v2-theta <instance dir>…");
        std::process::exit(2);
    }
    let mut fail = false;
    for d in dirs {
        match ni::v2::format::commit_theta(std::path::Path::new(&d)) {
            Ok(rec) => println!("{}", serde_json::json!({"dir": d, "cm": rec["cm"], "params": rec["params"], "commit_seconds": rec["commit_seconds"]})),
            Err(e) => {
                println!("{}", serde_json::json!({"dir": d, "error": e}));
                fail = true;
            }
        }
    }
    std::process::exit(if fail { 1 } else { 0 });
}
