from eval import *
from ir import *
from r1cs import *

import argparse
import graph
import os
import time

import numpy as np


def serialize_model(name, batched=False, input_npy=None, export_root=None, direct_weight_matmul=False):
    start = time.time()
    model_path = f"onnx/{name}.onnx"
    model = load_onnx_model(model_path)
    input_data = None
    if input_npy is not None:
        # The stored witness (Z.bin) is computed from this input instead of random values;
        # the prover proves it when run with --use-same-input true.
        value = np.load(input_npy)
        input_data = {model.graph.input[0].name: value}
    r1cs = graph.get_r1cs(model, name, batched, direct_weight_matmul)
    if export_root is not None:
        # Export somewhere other than ./export, so a variant build does not overwrite an existing
        # export of the same model.
        r1cs.serializer.export_root = export_root
        r1cs.serializer.output_dir = os.path.join(export_root, name)
    r1cs.export_constraints_continuously = True
    r1cs.constrain()
    r1cs.serializer.export(r1cs, input_data)
    print(f"elapsed: {time.time() - start}")


def main():
    import sys

    if "--protocol-v2" in sys.argv[1:]:
        # Protocol v2: its own compiler and files (circuit/v2/); the v1
        # path below is unchanged and runs whenever the flag is absent.
        import v2.main

        return v2.main.main(sys.argv[1:])
    parser = argparse.ArgumentParser(description="Serialize ONNX model to R1CS.")
    parser.add_argument(
        "model", help="Name of the ONNX model file (without the .onnx extension)"
    )
    parser.add_argument(
        "--input-npy",
        help="Optional .npy file with the model input (e.g. GPT-2 token ids) for the stored witness",
    )
    parser.add_argument(
        "--freivalds-variable-matmul",
        action="store_true",
        help="Check matmuls whose operands are both witness values (GPT-2's attention QK^T and AV) "
        "with Freivalds, as the weight matmuls already are, instead of one constraint per product "
        "(the default)",
    )
    parser.add_argument(
        "--direct-weight-matmul",
        action="store_true",
        help="Encode matmuls with a constant weight matrix directly, as structured blocks in the "
        "token-minor layout (no Freivalds randomness)",
    )
    parser.add_argument(
        "--exact-softmax-sum",
        action="store_true",
        help="Round each softmax term e^t to the 2^-75 witness grid before the normalization sum, "
        "so that the sum row is exactly satisfied (changes the witness only, not A, B, C)",
    )
    parser.add_argument(
        "--export-root",
        help="Directory to export to instead of ./export (the export goes to <root>/<model>)",
    )
    args = parser.parse_args()
    if args.exact_softmax_sum:
        import nodes.softmax

        nodes.softmax.EXACT_SUM = True

    serialize_model(
        args.model,
        batched=not args.freivalds_variable_matmul,
        input_npy=args.input_npy,
        export_root=args.export_root,
        direct_weight_matmul=args.direct_weight_matmul,
    )


if __name__ == "__main__":
    main()
