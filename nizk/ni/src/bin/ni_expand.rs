//! Expand an export's structured blocks into explicit COO entries.
//!
//! Writes `<out_root>/<model>/` with `A0/B0/C0.bin` holding the original entries plus every
//! block entry (`W[k,j]` in A, `1.0` in B and C), in the artifact's own file format (f64 values,
//! `u32` indices), and copies `Z.bin`, `meta.json` and the ONNX models; `blocks.json` and the
//! `W` files are left out. The result is the same instance as an explicit-only export, so the
//! interactive DARK pipeline can run it (the like-for-like baseline), and
//! the non-interactive prover can check that both forms give the same `S`.
//!
//! Usage: `ni-expand <data_dir> <model> <out_root>`.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use ni::blocks::load_blocks;
use ni::statement::{D_BITS_DEFAULT, Layout};
use spain::inputs::import_metadata;

const HEADER: usize = 88;

/// Copy a COO matrix file and append entries; returns the new entry count.
fn expand_file(src: &Path, dst: &Path, extra: impl Iterator<Item = (usize, usize, f64)>) -> std::io::Result<u64> {
    let mut r = BufReader::new(File::open(src)?);
    let mut header = [0u8; HEADER];
    r.read_exact(&mut header)?;
    assert_eq!(header[0], 1, "{}: not a COO file", src.display());
    assert_eq!(header[1], 0, "{}: expected u32 indices", src.display());
    assert_eq!(header[2], 1, "{}: expected f64 values", src.display());
    let mut n = u64::from_le_bytes(header[64..72].try_into().unwrap());
    let mut w = BufWriter::new(File::create(dst)?);
    w.write_all(&header)?;
    std::io::copy(&mut r, &mut w)?;
    for (row, col, v) in extra {
        let (row, col) = (u32::try_from(row).unwrap(), u32::try_from(col).unwrap());
        w.write_all(&row.to_le_bytes())?;
        w.write_all(&col.to_le_bytes())?;
        w.write_all(&v.to_le_bytes())?;
        n += 1;
    }
    let mut f = w.into_inner().map_err(|e| e.into_error())?;
    f.seek(SeekFrom::Start(64))?;
    f.write_all(&n.to_le_bytes())?;
    Ok(n)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: ni-expand <data_dir> <model> <out_root>");
        std::process::exit(2);
    }
    let (data_dir, model, out_root) = (Path::new(&args[1]), &args[2], Path::new(&args[3]));
    let src = data_dir.join(model);
    let dst = out_root.join(model);
    fs::create_dir_all(&dst).unwrap();

    let meta = import_metadata(data_dir, model);
    let (_, a_hdr) = parse::mat::Matrix::<f64>::from_file(&src.join("A0.bin")).unwrap();
    let layout = Layout::new(&meta, a_hdr.height(), a_hdr.width()).unwrap();
    drop(a_hdr);
    // Numerators are only used to read the shapes and windows; values come from the f64 W files.
    let blocks = load_blocks(data_dir, model, &layout, D_BITS_DEFAULT).unwrap();
    let w_f64: Vec<Vec<f64>> = blocks
        .iter()
        .enumerate()
        .map(|(bi, b)| {
            let (_, w) = parse::mat::Matrix::<f64>::from_file(&src.join(format!("W_{bi}.bin"))).unwrap();
            assert_eq!((w.height(), w.width()), (b.k, b.n));
            w.as_dense_vector().iter().copied().collect()
        })
        .collect();

    let a_extra = blocks.iter().zip(&w_f64).flat_map(|(b, w)| {
        (0..b.n).flat_map(move |j| {
            (0..b.m).flat_map(move |i| {
                (0..b.k).filter_map(move |k| {
                    let v = w[k * b.n + j];
                    (v != 0.0).then(|| (b.row(i, j), b.a_col_of(i, k), v))
                })
            })
        })
    });
    let na = expand_file(&src.join("A0.bin"), &dst.join("A0.bin"), a_extra).unwrap();
    let b_extra = blocks.iter().flat_map(|b| (0..b.n).flat_map(move |j| (0..b.m).map(move |i| (b.row(i, j), 0, 1.0))));
    let nb = expand_file(&src.join("B0.bin"), &dst.join("B0.bin"), b_extra).unwrap();
    let c_extra = blocks.iter().flat_map(|b| (0..b.n).flat_map(move |j| (0..b.m).map(move |i| (b.row(i, j), b.c_col_of(i, j), 1.0))));
    let nc = expand_file(&src.join("C0.bin"), &dst.join("C0.bin"), c_extra).unwrap();

    for f in ["Z.bin", "primary_model.onnx", "secondary_model.onnx", "original_model.onnx"] {
        fs::copy(src.join(f), dst.join(f)).unwrap();
    }
    // What the verifier needs to build `in`: the public layout, the prompt, the lookups and
    // their tables, when the source has them.
    let mut extra = vec!["public_layout.json".to_string(), "prompt.json".to_string(), "public_lookups.json".to_string()];
    for e in fs::read_dir(&src).unwrap() {
        let name = e.unwrap().file_name().to_string_lossy().to_string();
        if name.starts_with("E_") && name.ends_with(".bin") {
            extra.push(name);
        }
    }
    for f in extra {
        if src.join(&f).exists() {
            fs::copy(src.join(&f), dst.join(&f)).unwrap();
        }
    }
    let mut meta_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(src.join("meta.json")).unwrap()).unwrap();
    meta_json["num_nonzero_entries"] = serde_json::json!(na + nb + nc);
    fs::write(dst.join("meta.json"), serde_json::to_string_pretty(&meta_json).unwrap()).unwrap();
    println!(
        "{}",
        serde_json::json!({"model": model, "blocks": blocks.len(), "entries": [na, nb, nc], "out": dst.display().to_string()})
    );
}
