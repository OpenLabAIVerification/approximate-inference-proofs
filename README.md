# GPT-2 greedy decoding, proved

This repository proves that a reply is GPT-2's greedy reply to a prompt, under committed weights.
The proof is non-interactive. The system is adapted from Spain (DeStefano et al., OSDI'26,
https://github.com/nomaxg/spain): Spain's ONNX-to-R1CS front end, with corrections, and a new
back end. The back end is a proof system over the BitZ polynomial commitment (Merkle trees and a
Ligerito opening, no trusted setup), compiled with Fiat–Shamir. `docs/PROTOCOL.md` specifies it;
`NOTICE.md` says what was changed. Research code: not audited.

## What is proved

**Model.** `openai-community/gpt2` at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`: the
seven release files, whose sha256 digests the conversion pins.
- A pinned tool (`tools/convert_gpt2.py`, versions in `tools/convert_gpt2.lock`) builds the ONNX
  graph from the release alone.
- Every parameter is rounded once to the grid `2^−32` (round half to even) and committed. The
  commitment `cm` is the verifier's only knowledge of the weights. The verifier never reads a
  model file.

**Statement** (`docs/PROTOCOL.md` §1.2). For the prompt's token ids and the claimed reply's token
ids, an accepted proof states, except with the knowledge error below:
- **A committed forward pass.** There is a forward pass of GPT-2 over the prompt followed by the
  claimed reply that uses the committed weights (the published weights rounded to `2^−32`). Every
  approximate step of the pass (the non-linear gadgets: GELU, softmax's exponential and division,
  LayerNorm's root) is accurate within `ε = 2^−24`, as the 2-norm over all approximate steps
  together, and every exact step holds exactly. Parameter set **F47**: values on the grid
  `2^−47`.
- **The margin bound.** At every decision `p` and for every token `k` other than the claimed token
  `y_p`, the committed rounded logits satisfy `z_{p,y_p} − z_{p,k} ≥ T − ε = 2^−24`, with the
  margin threshold `T = 2ε = 2^−23`.
- **Hence**, since `T > ε`: each claimed reply token is the unique argmax of the logits of the
  committed forward pass, and the claimed reply is the greedy continuation of the prompt for that
  pass.

**What it does not say** (`docs/PROTOCOL.md` §1.3). The proof does not by itself show that the
reply equals floating-point GPT-2's greedy reply. At a position where float GPT-2's two highest
logits differ by less than about `2.2·10⁻⁴` (a first-order estimate from 512 measured decisions,
not a bound), a cheating prover could claim the second token. Fidelity to float GPT-2 is outside
the proof's statement.
- **Refusal.** The honest prover refuses a request (exit code 3, no proof) if any decision's
  committed margin is below `T`.

**Security** (`docs/PROTOCOL.md` §2.1). For one proof, against any prover that makes at most `Q`
queries to SHA-256 modelled as a random oracle, the probability that the verifier accepts a proof
whose statement is false is at most `(Q_st + t*)·κ* + (3N² + N)/2^257`, with `N = h_θ + Q + N_V`.
Here `κ* ≤ 2^−100` is the largest round error after grinding, `Q_st ≤ Q` counts the prover's queries
that can move a transcript, `t*` is the number of rounds with a non-trivial challenge, `h_θ` comes
from the weight commitment's Merkle tree and `N_V` is the number of hash calls of one verification.
The bound is proved in the random-oracle model with one recorded
deviation: challenge primes are accepted by the Baillie–PSW test, which is not proved correct for
128-bit numbers. There is no trusted setup and no algebraic hardness assumption. The proof is not
zero-knowledge. The proofs of the soundness statements are not yet published; they are available
from the protocol's authors.

## Build

Linux x86-64. `docs/BUILD.md` has the details and what was checked.
- **Rust:** `rust-toolchain.toml` pins `nightly-2026-06-28` (rustc 1.98.0-nightly 13f1859f2
  2026-06-27); rustup installs it on the first `cargo` command. Nightly because of `f128` and
  `generic_const_exprs`.
- **C toolchain:** `build-essential` and `m4` (the bundled GMP and MPFR are built from source).
  With GCC 15 or newer set `CC="gcc -std=gnu17"`.
- **Python 3.11** with `requirements.txt` (hash-pinned): `pip install --require-hashes -r
  requirements.txt`. The conversion refuses other versions of numpy, onnx and protobuf.

```sh
cargo build --release --locked -p ni -p bitz
# binaries: target/release/{ni-v2-witness, ni-prove, ni-verify, ni-v2-shape, theta-commit}
```

`.cargo/config.toml` fixes the code generation at `x86-64-v3` plus `pclmulqdq`, with no AVX-512,
so one build runs on every x86-64 CPU of that level, with or without AVX-512 (an AVX-512 build is
optional, `docs/BUILD.md` section 3). The proof bytes do not depend on the build, the CPU or the
thread count.

**Smoke test** (1 + 1 tokens, about 100 s on 16 cores, about 9 GB of disk):
`PYTHON=.venv/bin/python tools/smoke.sh <release dir> <new work dir>`. It prints `SMOKE PASSED`
when the proof's md5, the weight commitment `cm` and the verdict are the expected ones.

`ni-prove` and `ni-verify` run protocol v2 by default; `docs/OPTIONS.md` lists every option and
environment variable, none of which changes a proof byte. `docs/FORMAT.md` gives the file formats.

## Two ways to make an instance

An instance describes the circuit for one prompt length and one reply length, and holds the prompt's
token ids. The verifier must make or check its own (`docs/PROTOCOL.md` §3.8).

| | constraint matrices | command |
|---|---|---|
| **generator** | 98 templates inside `instance.json` (0.7 MB at 1,024 positions); no matrix file | `python -m script.generate`, in `circuit/` |
| **compiler** | listed entry by entry in files (45.7 GB at 1,024 positions, projected) | `python -m script.serialize`, then `ni-v2-shape` |

- Both describe the same computation. They are two different statements, so a proof for one is
  rejected for the other.
- The verifier evaluates the templates in closed form and never writes out the matrices
  (`docs/PROTOCOL.md` §3.12, §4.7.5).
- The generator needs a total of 2 to 1,024 tokens, a power of two. Its default threshold is
  `T = 2^−12`; pass `--margin-t 47:2^-23` for the `T` of the statement above.
- `docs/OPTIONS.md` has the generator's options and a complete example. The smoke test uses the
  compiler.

## Resources

CPU only; no GPU is used. Memory in GiB (2^30 B, the largest resident set of the process), files
in GB (10^9 B).

All measurements are at F47, on one x86-64 test machine with 16 CPUs, natively (not in a container).
`n + n` means `n` prompt tokens and `n` reply tokens.

### Measured with the generator, up to 64 + 64

One run each, `T = 2^−12`. No matrix file is written or read.

| step | 32 + 32 | 64 + 64 |
|---|---|---|
| generator (`script.generate`) | 32 s | 30 s, 7.8 GiB |
| executor (`ni-v2-witness`) | 28.9 s | 65 s, 3.9 GiB |
| prover (`ni-prove`) | 59.8 s, 8.9 GiB | **112 s, 15.6 GiB** |
| verifier (`ni-verify`) | 0.92 s, 0.16 GiB | **1.6 s, 0.30 GiB** |
| proof size | 1,250,835 B | 1,299,627 B |

The weight commitment (`theta-commit`) is made once per model: about 8 s, under 8 GiB.

### Measured with the compiler, at 32 + 32

| step | peak memory | time |
|---|---|---|
| compile (one-time per shape) | 9.4 GiB | about 21 min |
| executor | 3.8 GiB | about 30 s |
| prover | 9.3–10.2 GiB | about 56–59 s |
| verifier | 0.27–0.34 GiB | about 2 s |
| proof size | — | 1,251,095 B, plus a 564 B statement |

With the compiler, only the prover was measured at 64 + 64: 15.5 GiB, 126 s.

### Projected for 512 + 512 (1,024 positions)

**With the generator,** the instance for this size has been made: 27 s and 9.0 GB of memory
(measured). It replaces the 10–12 h compile and the 45.7 GB of matrix files below. The prover's work
on the matrices is projected at about 190 s, against about 305 s from the compact files, and it reads
no matrix file. No such instance has been executed, proved or verified.

**With the compiler** (models fitted to the smaller sizes, not runs):

| step | peak memory | time | notes |
|---|---|---|---|
| compile (one-time per shape) | 46–68 GiB | about 10–12 h | writes a 168 GB stage directory, deleted after the compile |
| executor | 33–35 GiB | — | |
| prover | 94–102 GiB | about 825–1,105 s | at 3 GB/s disk; reads about 230 GB of matrix files per proof; a disk store of about 103 GB per proof |
| verifier | about 2.7 GiB | about 39–44 s | reads the 45.7 GB of compact matrix files once per proof |
| proof size | — | about 1.5–1.8 MB | |

## Not yet measured

- **Nothing above 64 + 64 has run end to end** (with the compiler: 32 + 32, and the prover alone at
  64 + 64). Every figure above for 1,024 positions is a projection, except the generator's time and
  memory.
- The proof size and the disk use at 1,024 positions.
- Memory as a cgroup counts it (which includes page cache). Only the process's resident set was
  measured; the prover and verifier read large files, so the two can differ widely.
- The parameter set F63 (`ε = 2^−40`). Its proofs were accepted at sizes up to
  32 + 32, but its time and memory were not measured.

## Licence

MIT; see `LICENSE` (the Spain authors' copyright, and the copyright of the modifications),
`NOTICE.md` and `THIRD_PARTY_LICENSES.md`.
