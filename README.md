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

## Resources

CPU only; no GPU is used. Memory in GiB (2^30 B, the largest resident set of the process), files
in GB (10^9 B).

**Measured at 32 + 32** (32 prompt and 32 reply tokens, F47) on one x86-64 test machine with 16
CPUs, natively (not in a container):

| step | peak memory | time |
|---|---|---|
| compile (one-time per shape) | 9.4 GiB | about 21 min |
| weight commitment (`theta-commit`, one-time per model) | under 8 GiB | about 8 s |
| executor (`ni-v2-witness`) | 3.8 GiB | about 30 s |
| prover (`ni-prove`) | 9.3–10.2 GiB | about 56–59 s |
| verifier (`ni-verify`) | 0.27–0.34 GiB | about 2 s |
| proof size | — | 1,251,095 B, plus a 564 B statement |

The prover alone was also run at 64 + 64: 15.5 GiB, 126 s.

**Projected for a 512-token prompt and a 512-token reply** (1,024 positions, F47; models fitted to
the smaller sizes, not runs):

| step | peak memory | time | notes |
|---|---|---|---|
| compile (one-time per shape) | 46–68 GiB | about 10–12 h | writes a 168 GB stage directory, deleted after the compile |
| executor | 33–35 GiB | — | |
| prover | 94–102 GiB | about 825–1,105 s | at 3 GB/s disk; reads about 230 GB of matrix files per proof; a disk store of about 103 GB per proof |
| verifier | about 2.7 GiB | about 39–44 s | reads the 45.7 GB of compact matrix files once per proof |
| proof size | — | about 1.5–1.8 MB | |

## Not yet measured

- **Nothing above 32 + 32 has run end to end** (the prover alone also ran at 64 + 64). Every
  figure above for 1,024 positions is a projection.
- The proof size and the disk use at 1,024 positions.
- Memory as a cgroup counts it (which includes page cache). Only the process's resident set was
  measured; the prover and verifier read large files, so the two can differ widely.
- The parameter set F63 (`ε = 2^−40`). It is implemented, but only F47 was run.

## Licence

MIT; see `LICENSE` (the Spain authors' copyright, and the copyright of the modifications),
`NOTICE.md` and `THIRD_PARTY_LICENSES.md`.
