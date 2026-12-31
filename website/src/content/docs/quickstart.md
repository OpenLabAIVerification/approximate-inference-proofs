---
title: Quickstart
description: Build the tools, prove a one-token reply from GPT-2 and verify the proof.
---

You need x86-64 Linux, about 9 GB of free memory and 9 GB of disk. There is no GPU code.

## 1. Install the prerequisites

[rustup](https://rustup.rs), [uv](https://docs.astral.sh/uv/), and the packages that build GMP, MPFR and the ONNX reader:

```sh
sudo apt-get install -y build-essential m4 protobuf-compiler curl
```

The repository pins its Rust nightly. rustup installs it on the first `cargo` command.

## 2. Prove and verify

```sh
git clone https://github.com/OpenLabAIVerification/approximate-inference-proofs.git
cd approximate-inference-proofs
export CC="gcc -std=gnu17"  # needed with GCC 15 or newer, no effect with an older one
make smoke
```

`make smoke` downloads GPT-2 (551 MB), builds the tools, commits to the weights, proves a one-token reply to a one-token prompt, and verifies the proof. It ends with:

```text
verify    accept (exit 0)
proof.bin md5 b9e442d40fc073fdca615abdb3cd5546 (expected b9e442d40fc073fdca615abdb3cd5546), ...
SMOKE PASSED
```

After the download and the build, the run takes about 100 s on 16 cores.

## 3. Prove your own prompt

This reuses what `make smoke` made: the weight commitment, the model graph and the Python environment.

```sh
W=$PWD/target/smoke
PY=$PWD/target/venv/bin/python

(cd circuit && $PY -m script.generate --out $W/gen --theta-store $W/theta \
    --prompt 796 --reply-len 1 --onnx $W/onnx/gpt2-v6-1x1.onnx)

target/release/ni-v2-witness --exec $W/gen/exec --out $W/gen/F47 --reply 198
target/release/ni-prove  --data-dir $W/gen --model F47 --out $W/gen-proof
target/release/ni-verify --data-dir $W/gen --model F47 --in  $W/gen-proof
```

| Step | Who runs it | What it does |
|---|---|---|
| `script.generate` | both | Writes the instance: the constraints for this prompt and this reply length |
| `ni-v2-witness` | prover | Runs GPT-2 and records every value of the pass |
| `ni-prove` | prover | Writes the proof |
| `ni-verify` | verifier | Accepts or refuses |

- Prompts and replies are token ids. The prompt and the reply together must be a power of two, from 2 to 1,024 tokens.
- The verifier must make its own instance, and never take one from the prover.
- The commands above repeat the smoke test's prompt and reply. For your own, change `--prompt`, `--reply-len` and `--reply`, and give `--out` a new directory.
- `--reply` must be the greedy reply. `script.reply`, with the same `--theta-store`, `--prompt` and `--reply-len`, prints it. `ni-v2-witness` runs GPT-2 on the prompt and the reply, and refuses with exit code 3 if a token of the reply is not the highest one by at least the threshold T: a wrong reply, or two tokens nearly tied. No proof is written.
- The generator's default threshold is T = 2<sup>−12</sup>. `--margin-t 47:2^-23` gives the one in [What is proved](/approximate-inference-proofs/what-is-proved/).

[Options](/approximate-inference-proofs/reference/options/) lists every flag, and [Build and platforms](/approximate-inference-proofs/reference/build/) what was checked on which machine.
