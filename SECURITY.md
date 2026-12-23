# Security

This is research code. It has not been audited: do not rely on it in production.

## Reporting a vulnerability

Report privately through
[GitHub's private vulnerability reporting](https://github.com/OpenLabAIVerification/approximate-inference-proofs/security/advisories/new),
not in a public issue or pull request.

## What counts

- `ni-verify` accepts a proof whose statement is false, or a proof that was altered or made for
  another instance, prompt, reply or weight commitment.
- The code departs from `docs/PROTOCOL.md` in a way that weakens the soundness bound, or the
  specification itself is unsound.
- An instance, a proof or a model file makes the verifier run code, or use memory or time out of
  proportion to its size.
- CI or a tool reports a check as passed when it did not run.

## Scope

The `main` branch. Out of scope: what `docs/PROTOCOL.md` §1.3 and §2.3 already disclaim (fidelity to
floating-point GPT-2, zero knowledge, the Baillie-PSW deviation); the test provers behind `--cheat`;
protocol v1 (`--protocol v1`); and the interactive pipeline inherited from Spain, whose flaws go to
<https://github.com/nomaxg/spain>.
