//! The witness oracle `w` committed with bounded memory: its level-0 oracle `U_0`, the Merkle tree and the
//! packed vector `t′` are written to a scratch directory while the commitment is computed, and
//! nothing of the commitment stays in memory between the commitment and the opening.
//!
//! **The commitment, coset by coset.** `U_0` is the encoding of the `2^{c_0}` columns of
//! `M_0 = Mat_{c_0}(t′)` at rate 1/4: four cosets of `2^{k_0}` rows, and a coset's rows depend on
//! `t′` alone (`ntt::encode_rows_coset_into`). So one coset is encoded into a buffer the size of
//! `t′`, its `2^{k_0}` leaves are hashed with `merkle::leaf_hashes` (a leaf is a row across all
//! columns, and a coset holds whole rows: the framing is the in-memory commitment's by
//! construction), the subtree above them is built, and rows and digests go to the files before the
//! next coset reuses the buffer. The four subtree roots give the two top layers and the root.
//! The peak is `t′` plus one coset (`2·ℓ/8` bytes) plus one subtree, against `6·ℓ/8` for the
//! commitment in memory (`t′`, `U_0`, the tree). Every digest is the one `ligerito::commit`
//! computes, so the root is the same.
//!
//! **Files** (the formats of [`super::store`], little-endian):
//! - `level0.k`: `U_0` row-major, `N_0 × 2^{c_0}` elements of 16 bytes;
//! - `tree.dig`: every node, leaves first, the root last, 32 bytes each (`merkle::flat_offset`);
//! - `packed.k`: `t′`, `2^{n′}` elements.
//!
//! **The opening** reads `t′` back into memory ([`Scratch::packed`]) and, through
//! [`ligerito::Level0`], only the `t_0 = 148` queried rows of `U_0` and their Merkle path, with
//! positioned reads (nothing is mapped).
//!
//! **Page cache.** Unless [`Config::sync`] is off, each file is flushed (`fdatasync`) and its
//! pages are dropped from the page cache (`posix_fadvise(DONTNEED)`) as soon as it is written or
//! read, so that the oracle really leaves memory; the time of the writes is then inside the
//! commitment's.
//!
//! **Switch** ([`Config::from_env`]; prover-side settings, no effect on any message):
//! `BITZ_W_STORE=disk|memory` (library default `memory`: the commitment in memory, the reference;
//! `ni-prove` (protocol v2) defaults to `disk` under its `--out` directory and has
//! the options `--w-store`, `--w-scratch`: [`Config::resolve`], [`set_process`]),
//! `BITZ_W_SCRATCH=<dir>` (library default the system's temporary directory; a subdirectory per
//! commitment is made there), `BITZ_W_KEEP=1` (debug: keep the files), `BITZ_W_NOSYNC=1` (leave
//! the flushing to the kernel). The files are deleted when the [`Scratch`] is dropped.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use gf128::Gf128 as K;
use merkle::{Digest, MerkleTree};
use ntt::Twiddles;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::Params;
use super::store::{LEVEL0, PACKED, TREE};
use crate::ligerito::{self, LOG_INV_RATE};
use crate::timing;
use crate::util::{split_spare, vec_huge};

#[cfg(not(target_endian = "little"))]
compile_error!("the scratch files are little-endian");

/// Where and how the witness oracle is kept on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    /// The directory under which each commitment makes its own subdirectory.
    pub dir: PathBuf,
    /// Keep the files when the [`Scratch`] is dropped (debug).
    pub keep: bool,
    /// Flush each file and drop its pages from the page cache once written or read.
    pub sync: bool,
}

/// The store for the whole process, as a binary resolved it ([`Config::resolve`]: its
/// options, then the environment, then its own default). `ni-prove --protocol v2` sets it once,
/// before anything is committed; the benches and the crate tests never do.
static PROCESS: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();

/// Set the process's store (once): `None` for the commitment in memory.
pub fn set_process(c: Option<Config>) -> Result<(), String> {
    PROCESS.set(c).map_err(|_| "the witness store is set once per process".to_string())
}

impl Config {
    /// The switch: the process's store if a binary set one ([`set_process`]; `ni-prove --protocol
    /// v2` does, default disk); else the environment with the library's default **memory**: `None`
    /// for the commitment in memory (`BITZ_W_STORE` unset, empty or `memory`), the configuration
    /// for `BITZ_W_STORE=disk`. Any other value is an error.
    pub fn from_env() -> Result<Option<Config>, String> {
        if let Some(c) = PROCESS.get() {
            return Ok(c.clone());
        }
        let store = std::env::var("BITZ_W_STORE").ok();
        Self::resolve(None, None, store.as_deref(), None).map(|r| r.0)
    }

    /// The store from an option (`Some(true)`: disk; `--w-store`), the option's directory
    /// (`--w-scratch`), the environment (`BITZ_W_STORE`, unset or empty: not given; `BITZ_W_SCRATCH`;
    /// `BITZ_W_KEEP=1`, `BITZ_W_NOSYNC=1`) and the caller's default: `Some(dir)` for the disk store
    /// under `dir`, `None` for memory. The directory is the option's, else `BITZ_W_SCRATCH`, else the
    /// default's, else the system's temporary directory. A directory with the memory store is
    /// refused when it comes from the option. Returns the store and where the choice came from.
    pub fn resolve(opt_disk: Option<bool>, opt_dir: Option<&Path>, env_store: Option<&str>, default_disk: Option<&Path>) -> Result<(Option<Config>, &'static str), String> {
        let (disk, whence) = match opt_disk {
            Some(d) => (d, "--w-store"),
            None => match env_store {
                None | Some("") => (default_disk.is_some(), "default"),
                Some("memory") => (false, "BITZ_W_STORE"),
                Some("disk") => (true, "BITZ_W_STORE"),
                Some(v) => return Err(format!("BITZ_W_STORE={v}: expected disk or memory")),
            },
        };
        if !disk {
            if opt_dir.is_some() {
                return Err("--w-scratch is for the disk store (--w-store disk)".into());
            }
            return Ok((None, whence));
        }
        let dir = match (opt_dir, std::env::var_os("BITZ_W_SCRATCH")) {
            (Some(d), _) => d.to_path_buf(),
            (None, Some(d)) if !d.is_empty() => PathBuf::from(d),
            _ => default_disk.map(Path::to_path_buf).unwrap_or_else(std::env::temp_dir),
        };
        Ok((
            Some(Config {
                dir,
                keep: std::env::var("BITZ_W_KEEP").is_ok_and(|v| v == "1"),
                sync: !std::env::var("BITZ_W_NOSYNC").is_ok_and(|v| v == "1"),
            }),
            whence,
        ))
    }
}

/// Elements per piece of a parallel write or read (4 MiB).
const PIECE: usize = 1 << 18;

fn io_err(path: &Path, what: &str, e: std::io::Error) -> String {
    format!("witness scratch {}: {what}: {e}", path.display())
}

#[cfg(unix)]
fn write_at(f: &File, buf: &[u8], off: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(f, buf, off)
}

#[cfg(unix)]
fn read_at(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, buf, off)
}

#[cfg(not(unix))]
static SEEK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(not(unix))]
fn write_at(f: &File, buf: &[u8], off: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let _g = SEEK_LOCK.lock().unwrap();
    let mut f = f;
    f.seek(SeekFrom::Start(off))?;
    f.write_all(buf)
}

#[cfg(not(unix))]
fn read_at(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let _g = SEEK_LOCK.lock().unwrap();
    let mut f = f;
    f.seek(SeekFrom::Start(off))?;
    f.read_exact(buf)
}

/// Ask the kernel to drop the file's pages in `[off, off + len)` from the page cache (`len = 0`:
/// to the end). Only clean pages go, so flush first. Advice: no effect on contents.
#[cfg(target_os = "linux")]
fn drop_cache(f: &File, off: u64, len: u64) {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    const POSIX_FADV_DONTNEED: i32 = 4;
    // SAFETY: a plain system call on an open descriptor; it changes no memory of this process.
    unsafe { posix_fadvise(f.as_raw_fd(), off as i64, len as i64, POSIX_FADV_DONTNEED) };
}

#[cfg(not(target_os = "linux"))]
fn drop_cache(_f: &File, _off: u64, _len: u64) {}

/// Write `v` at element offset `at` of `f`, in parallel pieces.
fn write_ks(f: &File, path: &Path, at: u64, v: &[K]) -> Result<(), String> {
    v.par_chunks(PIECE).enumerate().try_for_each_init(
        || Vec::with_capacity(16 * PIECE),
        |buf: &mut Vec<u8>, (i, chunk)| {
            buf.clear();
            for x in chunk {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            write_at(f, buf, 16 * (at + (i * PIECE) as u64)).map_err(|e| io_err(path, "write", e))
        },
    )
}

/// Write digests at digest offset `at` of `f`.
fn write_digests(f: &File, path: &Path, at: u64, d: &[Digest]) -> Result<(), String> {
    d.par_chunks(PIECE).enumerate().try_for_each(|(i, chunk)| {
        write_at(f, chunk.as_flattened(), 32 * (at + (i * PIECE) as u64)).map_err(|e| io_err(path, "write", e))
    })
}

/// A witness oracle committed to disk: the handle the opening reads from. Dropping it deletes the
/// files (unless [`Config::keep`]).
pub struct Scratch {
    dir: PathBuf,
    keep: bool,
    sync: bool,
    root: Digest,
    packed: File,
    level0: File,
    tree: File,
    n_prime: usize,
    log_n0: usize,
    width: usize,
    written: u64,
    read: AtomicU64,
    commit_s: Vec<(&'static str, f64)>,
}

static SERIAL: AtomicU64 = AtomicU64::new(0);

/// Commit to the packed vector `t′` (from `pack_signed` or `pack_plus`) with level 0 on disk: the
/// root of `F = U_0`, the same as [`super::commit`]'s, and the handle. `t′` is written and freed.
pub fn commit(p: &Params, tw: &Twiddles, t_prime: Vec<K>, cfg: &Config) -> Result<(Digest, Scratch), String> {
    assert_eq!(t_prime.len(), 1 << p.n_prime, "t′ has 2^{{n′}} elements");
    let (c0, k0) = (p.lig.c(0), p.lig.k(0));
    let (width, log_n0, cosets) = (1usize << c0, k0 + LOG_INV_RATE, 1usize << LOG_INV_RATE);
    let coset_rows = 1u64 << k0;
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    let dir = cfg.dir.join(format!("bitz-w-{}-{}-{nanos:09}", std::process::id(), SERIAL.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).map_err(|e| io_err(&dir, "create", e))?;
    let open = |name: &str, len: u64| -> Result<File, String> {
        let path = dir.join(name);
        let f = File::options().read(true).write(true).create_new(true).open(&path).map_err(|e| io_err(&path, "create", e))?;
        f.set_len(len).map_err(|e| io_err(&path, "set_len", e))?;
        Ok(f)
    };
    let sizes = [16u64 << p.n_prime, 16u64 << (log_n0 + c0), 32 * ((2u64 << log_n0) - 1)];
    let files = (|| Ok::<_, String>([open(PACKED, sizes[0])?, open(LEVEL0, sizes[1])?, open(TREE, sizes[2])?]))();
    let [packed, level0, tree] = match files {
        Ok(f) => f,
        Err(e) => {
            // The directory is this call's own (its name has the process id and a serial number).
            let _ = std::fs::remove_dir_all(&dir);
            return Err(e);
        }
    };
    // From here on the handle owns the directory: an error below still removes the files.
    let mut sc = Scratch {
        packed,
        level0,
        tree,
        dir,
        keep: cfg.keep,
        sync: cfg.sync,
        root: [0u8; 32],
        n_prime: p.n_prime,
        log_n0,
        width,
        written: sizes.iter().sum(),
        read: AtomicU64::new(0),
        commit_s: Vec::new(),
    };
    let (l0_path, tree_path, packed_path) = (sc.dir.join(LEVEL0), sc.dir.join(TREE), sc.dir.join(PACKED));
    let mut secs = [0f64; 5]; // encode, hash (beside the write of the rows), write tree, write t′, flush
    let mut roots: Vec<Digest> = Vec::with_capacity(cosets);
    let mut buf: Vec<K> = vec_huge(width << k0);
    let res: Result<(), String> = std::thread::scope(|scope| {
        let mut flushes = Vec::new();
        for c in 0..cosets {
            let t = Instant::now();
            let sp = timing::span("commit/2_encode");
            ntt::encode_rows_coset_into(tw, &t_prime, k0, width, LOG_INV_RATE, c, &mut buf);
            drop(sp);
            secs[0] += t.elapsed().as_secs_f64();
            // The coset's leaves and subtree, while its rows are written.
            let t = Instant::now();
            let (sub, wrote) = rayon::join(
                || {
                    let sp = timing::span("commit/3_merkle_leaves");
                    let leaves = merkle::leaf_hashes(&buf, width);
                    drop(sp);
                    let _sp = timing::span("commit/4_merkle_nodes");
                    MerkleTree::from_leaves(leaves)
                },
                || {
                    let _sp = timing::span("commit/5_write_level0");
                    write_ks(&sc.level0, &l0_path, c as u64 * coset_rows * width as u64, &buf)
                },
            );
            wrote?;
            secs[1] += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let sp = timing::span("commit/6_write_tree");
            for (h, layer) in sub.layers().iter().enumerate() {
                write_digests(&sc.tree, &tree_path, (merkle::flat_offset(log_n0, h) + c * layer.len()) as u64, layer)?;
            }
            drop(sp);
            secs[2] += t.elapsed().as_secs_f64();
            roots.push(sub.root());
            // Flush this coset's rows beside the next coset's encoding, and let their pages go.
            if sc.sync {
                let (f, path) = (&sc.level0, &l0_path);
                let (off, len) = (16 * c as u64 * coset_rows * width as u64, 16 * coset_rows * width as u64);
                flushes.push(scope.spawn(move || {
                    let r = f.sync_data().map_err(|e| io_err(path, "fdatasync", e));
                    drop_cache(f, off, len);
                    r
                }));
            }
        }
        // The top layers, from the coset roots (layer k_0 of the whole tree) up.
        let mut layer = roots.clone();
        let mut h = k0;
        while layer.len() > 1 {
            layer = layer.chunks(2).map(|p| merkle::node_hash(&p[0], &p[1])).collect();
            h += 1;
            write_digests(&sc.tree, &tree_path, merkle::flat_offset(log_n0, h) as u64, &layer)?;
        }
        sc.root = layer[0];
        let t = Instant::now();
        let sp = timing::span("commit/7_write_packed");
        write_ks(&sc.packed, &packed_path, 0, &t_prime)?;
        drop(sp);
        secs[3] += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let sp = timing::span("commit/8_flush");
        for fl in flushes {
            fl.join().expect("flush thread")?;
        }
        if sc.sync {
            for (f, path) in [(&sc.level0, &l0_path), (&sc.tree, &tree_path), (&sc.packed, &packed_path)] {
                f.sync_data().map_err(|e| io_err(path, "fdatasync", e))?;
                drop_cache(f, 0, 0);
            }
        }
        drop(sp);
        secs[4] += t.elapsed().as_secs_f64();
        Ok(())
    });
    res?;
    sc.commit_s = ["encode", "leaves_nodes_beside_write_level0", "write_tree", "write_packed", "flush"].into_iter().zip(secs).collect();
    Ok((sc.root, sc))
}

impl Scratch {
    /// The root of `F = U_0`.
    pub fn root(&self) -> Digest {
        self.root
    }

    /// The scratch directory of this commitment.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The packed vector `t′`, read back into memory (huge pages where available) with parallel
    /// positioned reads; the file's pages are then dropped from the page cache.
    pub fn packed(&self) -> Result<Vec<K>, String> {
        let _sp = timing::span("scratch/read_packed");
        let n = 1usize << self.n_prime;
        let path = self.dir.join(PACKED);
        let mut v: Vec<K> = vec_huge(n);
        let (_, spare) = split_spare(&mut v, n);
        spare.par_chunks_mut(PIECE).enumerate().try_for_each_init(
            || vec![0u8; 16 * PIECE],
            |buf: &mut Vec<u8>, (i, out)| {
                let bytes = &mut buf[..16 * out.len()];
                read_at(&self.packed, bytes, 16 * (i * PIECE) as u64).map_err(|e| io_err(&path, "read", e))?;
                for (o, c) in out.iter_mut().zip(bytes.chunks_exact(16)) {
                    o.write(K::from_le_bytes(c.try_into().unwrap()));
                }
                Ok::<(), String>(())
            },
        )?;
        // SAFETY: the pieces cover the `n` spare slots and each was written in full (or the read
        // failed and this line is not reached).
        unsafe { v.set_len(n) };
        self.read.fetch_add(16 * n as u64, Ordering::Relaxed);
        if self.sync {
            drop_cache(&self.packed, 0, 0);
        }
        Ok(v)
    }

    /// Node `idx` of level `h` of the stored tree (0 = leaves).
    fn digest(&self, h: usize, idx: u64) -> Digest {
        let mut d = [0u8; 32];
        read_at(&self.tree, &mut d, 32 * (merkle::flat_offset(self.log_n0, h) as u64 + idx))
            .unwrap_or_else(|e| panic!("{}", io_err(&self.dir.join(TREE), "read", e)));
        self.read.fetch_add(32, Ordering::Relaxed);
        d
    }

    /// What the commitment wrote and the opening read, and the commitment's seconds by part.
    pub fn stats(&self) -> Value {
        let r3 = |x: f64| (x * 1e3).round() / 1e3;
        json!({
            "dir": self.dir.display().to_string(),
            "bytes_written": self.written,
            "bytes_read": self.read.load(Ordering::Relaxed),
            "files": { PACKED: 16u64 << self.n_prime, LEVEL0: (16u64 * self.width as u64) << self.log_n0, TREE: 32 * ((2u64 << self.log_n0) - 1) },
            "flushed": self.sync,
            "commit_s": self.commit_s.iter().map(|(k, s)| (k.to_string(), json!(r3(*s)))).collect::<serde_json::Map<String, Value>>(),
        })
    }
}

impl ligerito::Level0 for Scratch {
    fn row(&self, s: u64, width: usize) -> Vec<K> {
        assert_eq!(width, self.width, "level 0 has rows of 2^{{c_0}} elements");
        let mut buf = vec![0u8; 16 * width];
        read_at(&self.level0, &mut buf, 16 * s * width as u64).unwrap_or_else(|e| panic!("{}", io_err(&self.dir.join(LEVEL0), "read", e)));
        self.read.fetch_add(buf.len() as u64, Ordering::Relaxed);
        buf.chunks_exact(16).map(|c| K::from_le_bytes(c.try_into().unwrap())).collect()
    }

    /// The path, after reading every node it needs in parallel: which nodes a multi-opening asks
    /// for depends only on the positions, so a first pass with dummy digests lists them.
    fn path(&self, positions: &[u64]) -> Vec<Digest> {
        let _sp = timing::span("scratch/path");
        let wanted = std::sync::Mutex::new(Vec::new());
        merkle::open_with(self.log_n0, positions, |h, i| {
            wanted.lock().unwrap().push((h, i));
            [0u8; 32]
        });
        let mut wanted = wanted.into_inner().unwrap();
        wanted.sort_unstable();
        wanted.dedup();
        let got: Vec<Digest> = wanted.par_iter().map(|&(h, i)| self.digest(h, i)).collect();
        merkle::open_with(self.log_n0, positions, |h, i| got[wanted.binary_search(&(h, i)).expect("listed in the first pass")])
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if self.keep {
            return;
        }
        for name in [PACKED, LEVEL0, TREE] {
            let _ = std::fs::remove_file(self.dir.join(name));
        }
        let _ = std::fs::remove_dir(&self.dir);
    }
}
