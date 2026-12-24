# Approximate inference proofs

**Check GPT-2's reply without running GPT-2.**

[![CI](https://img.shields.io/github/actions/workflow/status/OpenLabAIVerification/approximate-inference-proofs/ci.yml?branch=main&label=CI)](https://github.com/OpenLabAIVerification/approximate-inference-proofs/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/github/actions/workflow/status/OpenLabAIVerification/approximate-inference-proofs/pages.yml?branch=main&label=docs)](https://openlabaiverification.github.io/approximate-inference-proofs/)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-informational)](LICENSE)

[**Documentation**](https://openlabaiverification.github.io/approximate-inference-proofs/) ·
[How it works](https://openlabaiverification.github.io/approximate-inference-proofs/protocol/) ·
[Quickstart](#quickstart) ·
[Results](#results) ·
[Specification](docs/PROTOCOL.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/protocol-dark.svg">
  <img src="docs/assets/protocol-light.svg" alt="The prover runs GPT-2 and sends commitments, sum-checks and openings. The verifier answers with random numbers, then accepts or refuses." width="880">
</picture>

The prover runs GPT-2 on a prompt and writes one file: a proof that the reply is the model's greedy
reply. The verifier checks it with a 32-byte commitment to the weights. It does not run the model or
read the weights. The random numbers are SHA-256 hashes, so the two never need to talk.

> [!IMPORTANT]
> Research code, not audited. The proof is not zero-knowledge, and it does not show that the reply
> equals floating-point GPT-2's: see [What is proved](#what-is-proved). The proofs of soundness are
> not published yet.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cost-dark.svg">
  <img src="docs/assets/cost-light.svg" alt="Proving takes 112 s and 15.6 GiB of memory. Verifying takes 1.6 s and 0.30 GiB." width="880">
</picture>

| Prompt + reply | Prover | Verifier | Proof |
|---|---|---|---|
| 32 + 32 tokens | 59.8 s, 8.9 GiB | 0.92 s, 0.16 GiB | 1,250,835 B |
| 64 + 64 tokens | 112 s, 15.6 GiB | 1.6 s, 0.30 GiB | 1,299,627 B |

Measured, one run each, on one x86-64 machine with 16 CPUs and no GPU, at `T = 2^−12`. Running the
model for the prover takes another 65 s at 64 + 64. **Nothing larger has run end to end.** The
[results page](https://openlabaiverification.github.io/approximate-inference-proofs/results/) has
every step, and the projections for 512 + 512 tokens.

## Quickstart

On x86-64 Linux, with [rustup](https://rustup.rs) and [uv](https://docs.astral.sh/uv/):

```sh
sudo apt-get install -y build-essential m4 protobuf-compiler curl
git clone https://github.com/OpenLabAIVerification/approximate-inference-proofs.git
cd approximate-inference-proofs
export CC="gcc -std=gnu17"  # needed with GCC 15 or newer, no effect with an older one
make smoke
```

This downloads GPT-2 (551 MB), proves a one-token reply and verifies the proof. It needs about 9 GB
of memory and 9 GB of disk. The proof has the same bytes on every x86-64 machine, so the script
compares its digest with the recorded one:

```text
verify    accept (exit 0)
proof.bin md5 b9e442d40fc073fdca615abdb3cd5546 (expected b9e442d40fc073fdca615abdb3cd5546), ...
SMOKE PASSED
```

Next: [prove your own prompt](https://openlabaiverification.github.io/approximate-inference-proofs/quickstart/#3-prove-your-own-prompt).

## What is proved

An accepted proof states, for the prompt and the claimed reply:

- **A forward pass exists** with the committed weights: those of `openai-community/gpt2`, rounded to
  multiples of `2^−32`.
- **It is accurate.** Exact steps hold exactly. Approximate steps (GELU, softmax, LayerNorm and
  the rounding of each matrix product) have an error of at most `ε = 2^−24`, as the 2-norm over all
  of them together.
- **The reply is greedy.** At every position, the logit of the reply token beats every other by at
  least `T − ε`. With the specification's `T = 2^−23`, that is `2^−24`.

**What it does not say.** Where floating-point GPT-2's two highest logits differ by less than about
`2.2·10⁻⁴` (a first-order estimate from 512 measured decisions, not a bound), a cheating prover could
claim the second token. The honest prover refuses to prove a margin below `T` (exit code 3).

**Security.** A prover that makes `2^64` SHA-256 queries passes a false statement with probability of
at most about `2^−36`, with SHA-256 modelled as a random oracle. There is no trusted setup and no
algebraic assumption. One deviation is recorded: random primes are tested with Baillie-PSW, which is
not proved correct at 128 bits. [§2](docs/PROTOCOL.md#2-soundness) of the specification has the exact
bound.

## How it works

1. **Write the pass as equations:** 128.5 million rows at 64 + 64 tokens. GPT-2's matrix products
   are 13.6 billion multiplications, but cost only one row per output.
2. **Reduce them to one random point,** with sum-checks.
3. **Open the commitments there,** with Merkle trees and Reed-Solomon codes (BitZ and Ligerito).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/rows-dark.svg">
  <img src="docs/assets/rows-light.svg" alt="Share of the rows by kind of step: GELU 66.1%, matrix products 12.7%, softmax 11.1%, LayerNorm 7.6%, margin 2.5%." width="880">
</picture>

Share of the circuit's rows by kind of step, counted at 64 + 64 tokens. The documentation explains
[the protocol step by step](https://openlabaiverification.github.io/approximate-inference-proofs/protocol/),
with a [sum-check you can try to cheat](https://openlabaiverification.github.io/approximate-inference-proofs/sum-check/).

## Repository layout

| Path | What |
|---|---|
| `nizk/` | The proof system: field, codes, Merkle trees, transcript, BitZ (`bitz`), and the executor, prover and verifier (`ni`) |
| `circuit/` | The front end, in Python: from GPT-2 to constraints. `v2/` is the compiler, `v3/` the generator, the rest is Spain's |
| `model/`, `parse/`, `stream/`, `ff/` | Spain's ONNX executor, matrix files and field arithmetic, with changes |
| `spain/`, `dark/`, `iop/`, `protocol/`, `eval-utils/` | Spain's interactive proof system. `nizk/ni` reuses its witness and sum-check code, not its commitment (`dark/`) |
| `tools/` | The pinned GPT-2 conversion and the smoke test |
| `docs/` | [PROTOCOL.md](docs/PROTOCOL.md) (the specification), [protocol_rom.pdf](docs/protocol_rom.pdf) (a 9-page note), [FORMAT.md](docs/FORMAT.md), [BUILD.md](docs/BUILD.md), [OPTIONS.md](docs/OPTIONS.md) |
| `website/` | The documentation site, which also renders `docs/` |

## Contributing

`make check` runs the lint and the tests. See [CONTRIBUTING.md](CONTRIBUTING.md) and, for coding
agents, [AGENTS.md](AGENTS.md). If the verifier accepts something it should refuse, please report it
in private: [SECURITY.md](SECURITY.md).

## Citation and licence

[CITATION.cff](CITATION.cff) has the reference. The system is adapted from
[Spain](https://github.com/nomaxg/spain) (DeStefano et al., OSDI'26): please cite it too.
[NOTICE.md](NOTICE.md) says what was changed.

MIT: see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
