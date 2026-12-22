"""Protocol v2 compiler: `script/serialize.py --protocol-v2`.

- `compiler`: the ONNX graph's v2 form (weights as Θ variables by name, product blocks for every
  matrix product, rounding blocks, the class of each row when it is appended, the W layout);
- `export`: the instance files of docs/FORMAT.md and the executor's inputs
  (`exec/`: the primary model, the witness map);
- `store`: the weight store (placements and the weights t on D_θ).

Nothing here runs under v1: `script/serialize.py` without `--protocol-v2` is unchanged.
"""
