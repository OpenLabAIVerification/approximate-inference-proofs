# Contributing

Contributions that make the proof system more correct, more reproducible or easier to check are the
most useful.

## Set up

Install the packages of `docs/BUILD.md` section 2, then:

```sh
git clone https://github.com/OpenLabAIVerification/approximate-inference-proofs.git
cd approximate-inference-proofs
make check
```

## Before you open a pull request

- `make check` passes. It runs the same checks as CI.
- `make docs` passes, if you changed `docs/` or `website/`. It needs Node 24 and pnpm.
- `make smoke` passes, if you changed the compiler, the executor, the prover or the verifier.
- New behaviour has a test; a bug fix has a test that failed before it.
- A change to the protocol or to a file format changes `docs/PROTOCOL.md` or `docs/FORMAT.md` too.
- Every number you add has its unit and conditions, and says whether it was measured or projected.
- Large changes start as an issue, so that we can agree on the approach first.

[AGENTS.md](AGENTS.md) has the rules that every change follows. Contributions are under the MIT
licence, like the repository.

## Reporting a vulnerability

Not in a public issue: see [SECURITY.md](SECURITY.md).
