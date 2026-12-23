# AGENTS.md

Instructions for coding agents and new contributors. Read this file, then `docs/PROTOCOL.md`.

## What this project is

A non-interactive proof that a reply is GPT-2's greedy reply to a prompt under committed weights,
adapted from Spain (`NOTICE.md`). It does not prove that the reply equals floating-point GPT-2's, it
is not zero-knowledge, and it is research code that has not been audited.

## Sources of truth

`docs/PROTOCOL.md` specifies the protocol and `docs/FORMAT.md` the files. If the code disagrees with
them, one of the two is wrong: settle which, and change it in the same pull request.

## Hard rules

1. **Never weaken a check, a parameter or a test to make something pass.** `docs/PROTOCOL.md` §6.9
   lists the requirements whose violation breaks the soundness proofs.
2. **Proof bytes are pinned.** Options, builds, CPUs and thread counts must not change them. A change
   that does is a protocol change: update the specification and the digests of `docs/BUILD.md` §5.
3. **Claims follow the mechanism.** Say what an accepted proof states, with its error bound, and no
   more (`docs/PROTOCOL.md` §1.3 has the disclaimer).
4. **Every number carries its unit, its conditions and whether it was measured or projected.**
5. **No weights, exports or proofs in git**, and no secrets, personal paths or host names.
6. **The crates under `nizk/` other than `ni` do not depend on Spain's crates.**
7. **Do not update `requirements.txt` alone.** `tools/convert_gpt2.py` refuses other versions, because
   the ONNX bytes depend on them.

## Commands

Install the packages of `docs/BUILD.md` section 2 first (`protoc` and `m4` are the ones often missing).

```sh
make check                                              # the lint and the tests of CI, in the same order
make docs                                               # tests and builds the site; needs Node 24 and pnpm
cargo test --release --locked -p ni v2::tests_tmpl      # one group of tests
make smoke                                              # end-to-end proof on GPT-2; not in CI
```

Always test with `--release`. `make smoke` downloads 551 MB, writes about 9 GB under `target/` and
needs `target/smoke` not to exist.

## Working practice

- A change of behaviour ships with a test. A new check in the verifier ships with a test that it
  refuses a bad proof or a bad instance.
- Run `make smoke` after any change to the compiler, the executor, the prover or the verifier.
- The site copies `docs/*.md` at every build: edit `docs/`, never `website/src/content/docs/reference/`.
- Commit subjects are short and say what changed; the body says why.

## Writing style

Plain, short sentences, British spelling. No em or en dashes in new text: use commas, colons or
parentheses.

## Layout

The table in `README.md`, "Repository layout".
