# Building and running

Everything here runs on **x86-64 Linux**. The same inputs give the same proof bytes on any x86-64
CPU, with any of the builds below, at any thread count (section 7 lists what was checked).

## 1. Platforms

The default build runs on every x86-64 CPU of level x86-64-v3 with PCLMULQDQ: every Intel Xeon
since Haswell (2014) and every AMD EPYC. It needs no AVX-512; AVX-512 is optional (a second
build, section 3).

A build may run on a machine other than the one that built it, so the default build does not
depend on the build machine's CPU and does not use AVX-512. `.cargo/config.toml` fixes the code
generation at `x86-64-v3` plus `pclmulqdq` (not `native`). Its binaries contain no AVX-512
instruction (no `zmm` register, no EVEX encoding; checked with `objdump`).

- **Threads.** Every parallel loop runs on rayon's global pool. Its size is `RAYON_NUM_THREADS` if
  set, otherwise Rust's `std::thread::available_parallelism()`, which is the smaller of the CPU
  affinity mask (cpuset) and the cgroup's CPU quota (`cpu.max`, cgroup v1 or v2). In a container
  that is its cpuset or its quota, whichever is smaller, never the host's CPU count. No code reads
  the CPU count any other way. The proof bytes do not depend on the thread
  count.
- **Memory.** No code reads the host's total or available memory. Buffers follow the instance's
  size. The opening's GKR stage can be bounded with `BITZ_MEM_TARGET_GIB` (or `BITZ_GKR_MAX_LOG`),
  which changes memory and time, not the proof bytes. The limit to respect is the container's
  cgroup limit.
- **Scratch disk.** The prover's disk store (`BITZ_W_STORE=disk`) writes under `BITZ_W_SCRATCH`,
  by default the system's temporary directory (`$TMPDIR`, else `/tmp`). Point it at the large disk.
- **Huge pages.** Large buffers ask the kernel for transparent huge pages (`madvise`), and
  `ni-prove` runs itself with `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` (glibc 2.35 or newer; older
  glibc ignores it) unless `GLIBC_TUNABLES` is already set. `BITZ_HUGE=0` turns both off. They
  change only how memory is backed.

## 2. What to install

All of it is user-level apart from the system packages.

**System packages** (Ubuntu and Debian names):

```sh
sudo apt-get install -y build-essential m4 protobuf-compiler curl ca-certificates
```

- `build-essential` (gcc, make) and `m4` build the GMP 6.3 and MPFR 4.2 that the Rust crate
  `gmp-mpfr-sys` bundles; no system GMP or MPFR is used. GMP is configured with `--enable-fat`, so
  it picks its CPU-specific routines at run time and runs on any x86-64 CPU.
- `protobuf-compiler` gives `protoc`, which the build script of the crate `onnx-extractor` runs.
- **GCC 15 or newer** (Ubuntu 25.10 and later, Debian 14) defaults to C23, which the bundled GMP's
  `configure` rejects ("could not find a working compiler"). Set `CC="gcc -std=gnu17"` when
  building; with an older GCC it changes nothing.

**Rust**, through rustup (<https://rustup.rs>):

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
. "$HOME/.cargo/env"
```

`rust-toolchain.toml` pins `nightly-2026-06-28` (rustc 1.98.0-nightly 13f1859f2 2026-06-27, cargo
a335d47ff 2026-06-26), and rustup installs it on the first `cargo` command in the repository. It is
a nightly because the `model` crate uses `f128` and `dark` uses `generic_const_exprs`.

**Python 3.11** with the packages of `requirements.txt` (exact versions and hashes), for the
compiler (`circuit/`) and the model conversion. The conversion refuses another Python minor
version and other versions of numpy, onnx or protobuf. onnxruntime's wheel needs glibc 2.28 or
newer. Without a system Python 3.11, uv installs one in the user's home:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.11
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --require-hashes -r requirements.txt
```

With a system Python 3.11: `python3.11 -m venv .venv && .venv/bin/pip install --require-hashes -r
requirements.txt`. Below, `.venv/bin/python` is that Python.

## 3. Build

```sh
export CC="gcc -std=gnu17"        # needed with GCC 15 or newer only
cargo build --release --locked -p ni -p bitz
```

The binaries are in `target/release/` (or `$CARGO_TARGET_DIR/release/`): `ni-v2-witness`,
`ni-v2-shape`, `ni-prove`, `ni-verify` (crate `ni`) and `theta-commit` (crate `bitz`). A first
build takes about 2 minutes on 16 cores (GMP and MPFR included) and downloads about 170 MB of
crates.

Checks: `make check` runs the lints and the crate tests, as CI does (`Makefile` says which upstream
tests it skips and why). Tests that need a GPT-2 export skip without their environment variables. One
upstream test is ignored, `ff`'s `outer_eq::tests::test_eval_eq_at_range` (it fails on an assertion
on its own buffer length, not on a CPU or build effect).

### Optional: the AVX-512 build, chosen at run time

On CPUs with AVX-512 and VPCLMULQDQ (Intel Xeon since Ice Lake, AMD EPYC since Zen 4) a second
build turns on the four-wide `GF(2^128)` kernels (`gf128::K4`) and AVX-512 code generation. It
gives the same proof bytes and is faster by the amount in section 7. Build it next to the default
one; `tools/cpu-level.sh` tells which of the two a CPU can run:

```sh
CARGO_TARGET_DIR=target/avx512 \
RUSTFLAGS="-C target-cpu=x86-64-v4 -C target-feature=+pclmulqdq,+vpclmulqdq" \
  cargo build --release --locked -p ni -p bitz
if tools/cpu-level.sh --check avx512; then BIN=target/avx512/release; else BIN=target/release; fi
```

`RUSTFLAGS` replaces the flags of `.cargo/config.toml`. `RUSTFLAGS="-C target-cpu=native"` builds
for the build machine's own CPU. **Binaries of either build stop with "illegal instruction" on a
CPU without these instructions** (for example an AMD EPYC before Zen 4), so ship them only
together with the default build and the check above.

## 4. The model files

The GPT-2 release `openai-community/gpt2` at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`,
seven files, 551 MB:

```sh
mkdir -p gpt2 && for f in config.json generation_config.json merges.txt model.safetensors \
    tokenizer.json tokenizer_config.json vocab.json; do
  curl -fL -o "gpt2/$f" "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/$f"
done
```

The conversion checks the seven sha256 digests before it reads anything.

## 5. Smoke test: 1 + 1 end to end

```sh
PYTHON=.venv/bin/python tools/smoke.sh gpt2 /path/to/a/new/directory
```

`make smoke` does sections 2 (the Python packages, with uv), 3, 4 and this one, and writes under
`target/`.

`BIN=...` selects other binaries (default `target/release`), `CONVERTER=...` another conversion
script. The script converts the release into the ONNX graph, commits the weights
(`theta-commit`), compiles the 1 + 1 instance (prompt `[796]`, reply `[198]`; F_x = 47, the packed
attention form, margin threshold `T = 2^-23`), writes the compact matrix files and their shape
record (`ni-v2-shape`), runs the executor (`ni-v2-witness`), proves with the lean prover reading
the compact files and verifies. It takes about 100 s on 16 cores, writes 9 GB (7.4 GB of it the
weight store) and peaks at about 9 GB of memory (the compiler). It prints `SMOKE PASSED` when:

| | expected |
|---|---|
| ONNX graph `gpt2-v6-1x1.onnx` md5 | `14c82ca50662fc2d276c923eb39c3da9` |
| weight commitment `cm` | `9f51bf43ac37445e3a86b9a5209f3a95274463ed0b46232eaa0ff3573497bd6e` |
| shape record `record_sha256` | `f4cefcbcee36887379bdafa1f48524d13a2ba47159ab8a872ec637cbd50462dc` |
| `proof.bin` md5 (910,173 B) | `b9e442d40fc073fdca615abdb3cd5546` |
| `statement.bin` md5 | `ae222dbf8f43e6d2f5be4bf76c4f43a3` |
| verdict | `accept` |

The steps, as the script runs them (`R` the release, `W` the work directory, both absolute):

```sh
python tools/convert_gpt2.py make 1 --out $W/onnx/gpt2-v6-1x1.onnx --release $R
target/release/theta-commit --safetensors $R/model.safetensors --f-theta 32 --b-theta 38 --split 6/10 --out $W/theta
python -c 'import numpy as np, sys; np.save(sys.argv[1], np.array([[796, 198]], dtype=np.int64))' $W/export/input.npy
cd circuit && python -m script.serialize gpt2-v6-1x1 --protocol-v2 --out $W/export --onnx $W/onnx/gpt2-v6-1x1.onnx \
    --theta-store $W/theta --input-npy $W/export/input.npy --forms tril --f-x 47 --margin-t 47:2^-23 --packed-tril; cd ..
target/release/ni-v2-shape --instance $W/export/F47 --out $W/shape
target/release/ni-v2-witness --exec $W/export/exec --out $W/export/F47 --reply 198
target/release/ni-prove --data-dir $W/export --model F47 --out $W/proof --matrices stream --shape $W/shape
target/release/ni-verify --data-dir $W/export --model F47 --in $W/proof --matrices stream --shape $W/shape
```

**Without matrix files:** `script.generate` replaces the compiler and `ni-v2-shape` in these steps. docs/OPTIONS.md,
"The generator", has the commands. It makes another statement, so its proof has another md5.

## 6. Run-time settings that do not change the proof

`RAYON_NUM_THREADS`, `BITZ_LEAN_J`, `BITZ_W_STORE`/`BITZ_W_SCRATCH`, `BITZ_MEM_TARGET_GIB`,
`BITZ_GKR_MAX_LOG`, `BITZ_HUGE`, `GLIBC_TUNABLES`, the build (default, AVX-512, native, or plain
x86-64) and the machine. The lean prover with `--matrices stream` (the defaults, given a shape
record) is the default configuration; the proof bytes are the same without it.

## 7. What was checked

On one x86-64 test machine (16 CPUs, with AVX-512 and VPCLMULQDQ; GCC 15):

- **Five builds:**
  - the default (`x86-64-v3` + `pclmulqdq`);
  - the AVX-512 build (`x86-64-v4` + `pclmulqdq,vpclmulqdq`);
  - `native`;
  - `x86-64-v2` + `pclmulqdq`;
  - plain `x86-64` (every fallback, PCLMULQDQ detected at run time).
- Each build proved three GPT-2 instances: 16 + 16 and 32 + 32 at F_x = 47, and 32 + 32 at
  `T = 2ε`, with `BITZ_LEAN=1 --matrices stream`.
- **Every build gave the same proof bytes** for each instance, equal to the recorded ones. Every
  build's verifier accepted every build's proofs (75 verifications).
- The shape records were the same in every build. The crate tests gave the same results in every
  build.
- **Thread count:** 16 + 16 proved at 3, 7 and 16 threads, and under a 5-CPU cgroup quota with the
  count left to rayon. The same bytes each time.
- **The rayon pool** was 5 threads under a 500 % quota, 4 under `taskset -c 0-3`, and 15 under a
  2,600 % quota with a 15-CPU cpuset.
- **The default binaries contain no AVX-512 instruction** (`objdump`: no `zmm`, no EVEX-only
  register, no 256-bit VPCLMULQDQ).
- **A clean checkout:**
  - a fresh Cargo registry and target directory;
  - GMP and MPFR built from source;
  - a fresh venv from `requirements.txt`;
  - only the steps above.

  It built, passed the crate tests, and gave the smoke test's digests from another work directory.
- **Prover time**, 32 + 32 F_x = 47, 16 threads, two runs each:

  | build | default (v3) | AVX-512 (v4) | native | v2 | plain |
  |---|---|---|---|---|---|
  | seconds | 55.7–56.6 | 47.0–48.7 | 51.3–52.4 | 62.8 | 98.2–99.1 |

  The AVX-512 build takes about 15 % less time than the default here. The verifier takes a few
  seconds in every build.
- **Ignored test:** `ff`'s `outer_eq::tests::test_eval_eq_at_range`, an upstream test that fails in
  every build on an assertion on its own buffer length, not a CPU or build effect, is ignored.
