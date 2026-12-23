# Notice

This repository is derived from Spain (https://github.com/nomaxg/spain), commit
`405c195e12e8e99781a9b59bc1d6af829114b761`, by Zachary DeStefano, Noah Golub, Zile Huang, Julius
Zhang, Sam Frank and Michael Walfish, released under the MIT licence (see `LICENSE`). The paper is
DeStefano et al., *Spain: Succinct proofs for numerical computations*, OSDI '26.

Modifications by Antonio Peso Vilella, 2026, under the same MIT licence:
- fixes to the ONNX-to-R1CS front end (`circuit/`): softmax, LayerNorm, causal masking, GELU,
  the exponential, constant-index Gather;
- a non-interactive proof system over the BitZ polynomial commitment (`nizk/`), with a second
  version of the protocol (zero-check, committed weights, product blocks, a margin block),
  specified in `docs/PROTOCOL.md`;
- its compiler (`circuit/v2/`), a generator that writes GPT-2's constraints as templates
  (`circuit/v3/`), executor, prover, verifier and streaming tools;
- performance changes in `ff`, `parse`, `model`, `spain` and `stream`;
- the pinned GPT-2 conversion and the smoke test (`tools/`) and the documentation (`docs/`);
- the removal of the paper's LP, physics and gadget examples and its reproduction harness;
- the removal of the interactive prover and verifier (`protocol`, most of `spain`), of their
  commitment (`dark`) and of the cost models (`eval-utils`).
