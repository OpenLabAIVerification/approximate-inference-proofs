"""The generator: GPT-2's instance written from its sizes, with the explicit rows as templates. Its
command is `script.generate`.

- `probe`, `gadgets`: today's gadget code (`nodes/`, `v2/compiler.py`) on one symbolic element;
- `layout`: the ranges of W, of both row structures and of the product columns, and the addresses;
- `blocks`, `gpt2`: the model, walked once;
- `write`: the text of `instance.json` and `exec.json`;
- `graph`: the executor's model, the only part that reads an ONNX file or a weight value.

`v2/` stays the reference at small sizes.
"""
