from ir import LinearCombo, VarIdx, VarType
from onnx import helper, TensorProto, numpy_helper
import numpy as np

from itertools import product

def wire_matmul(r1cs, node, graph):
    inputs = node.input
    name = node.name
    A_meta = r1cs.nodes.get(inputs[0])
    B_meta = r1cs.nodes.get(inputs[1])
    output_id = node.output[0]
    unsq_A_name = f"{name}.A_exp"
    unsq_B_name = f"{name}.B_exp"
    C_hadamard_name = f"{name}.C_hadamard"
    axes_A = helper.make_tensor(f"{name}.axes_A", TensorProto.INT64, [1], [len(A_meta.shape)])
    axes_B = helper.make_tensor(f"{name}.axes_B", TensorProto.INT64, [1], [len(B_meta.shape) - 2])
    axes_reduce = helper.make_tensor("{name}.axes_reduce", TensorProto.INT64, [1], [len(A_meta.shape) - 1 ])
    unsq_A_node = helper.make_node("Unsqueeze", [A_meta.node.output[0], axes_A.name], [unsq_A_name], name=unsq_A_name)
    unsq_B_node = helper.make_node("Unsqueeze", [B_meta.node.output[0], axes_B.name], [unsq_B_name], name=unsq_B_name)
    mul_node = helper.make_node("Mul", [unsq_A_name, unsq_B_name], [C_hadamard_name], name=C_hadamard_name)
    output_node = helper.make_node(
        "ReduceSum",
        inputs=[C_hadamard_name, axes_reduce.name],
        outputs=[output_id],
        name=output_id,
        keepdims=0,
        noop_with_empty_axes=0,
    )
    graph.node.remove(node)
    graph.node.append(output_node)
    graph.initializer.extend([axes_A, axes_B, axes_reduce])
    graph.node.extend([unsq_A_node, unsq_B_node, mul_node])
    return [mul_node]

# Yields all indices for a tensor of the given shape
def iterate_multi_index(shape):
    if len(shape) == 0:
        yield ()
    else:
        yield from product(*(range(s) for s in shape))


def constrain_matmul(r1cs, rnode):
    inputs = rnode.node.input
    A_meta = r1cs.nodes.get(inputs[0])
    B_meta = r1cs.nodes.get(inputs[1])
    B = r1cs.get_output(B_meta)
    A = r1cs.get_output(A_meta)

    if r1cs.direct_weight_matmul and not B_meta.is_var:
        return constrain_weight_block(r1cs, rnode, A_meta, B_meta, A)

    if len(A.shape) < 2 or len(B.shape) < 2:
        raise ValueError("Both A and B must have at least 2 dimensions (matrix dims).")

    A_M, A_K = A.shape[-2], A.shape[-1]
    B_K, B_N = B.shape[-2], B.shape[-1]

    if A_K != B_K:
        raise ValueError(
            "Inner dimensions do not match: A's columns (%d) != B's rows (%d)"
            % (A_K, B_K)
        )

    A_batch = A.shape[:-2]
    B_batch = B.shape[:-2]
    if A_batch != B_batch:
        missing_dims = len(A_batch) - len(B_batch)
        B = B.reshape(A_batch[:missing_dims] + B.shape)

    batch_shape = A_batch
    M, K, N = A_M, A_K, B_N

    if not A_meta.in_wit:
        A_prev = A
        A = r1cs.allocate_tensor(A.shape)
        for idx in np.ndindex(A_prev.shape):
            rnode.append_labeled_constraint(
                A_prev[idx],
                LinearCombo.one(),
                A[idx],
                f"{rnode.node.name}_A_{'_'.join(map(str, idx))}",
            )

    if not B_meta.in_wit and B_meta.is_var:
        B_prev = B
        B = r1cs.allocate_tensor(B_meta.shape)
        for idx in np.ndindex(B_prev.shape):
            rnode.append_labeled_constraint(
                B_prev[idx],
                LinearCombo.one(),
                B[idx],
                f"{rnode.node.name}_B_{'_'.join(map(str, idx))}",
            )

    if B_meta.is_var and not r1cs.full_variable_matmul:
        C = r1cs.allocate_tensor(rnode.shape, rnode.var_type, virtual=True)
        B_r = r1cs.allocate_secondary_constraint_tensor(B.shape[:-1])

        def is_known_zero(x):
            # An entry that is the constant 0 (e.g. a causally masked attention weight)
            # contributes nothing to the product: it is left out, as in the full_variable_matmul
            # branch below. get_single_var() would reject it.
            return isinstance(x, LinearCombo) and x.is_zero()

        for batch_idx in iterate_multi_index(batch_shape):
            # Add all constraints of the form B_r - B * r = 0
            for i in range(K):
                B_i_dot_r = LinearCombo(
                    [
                        (j, B[batch_idx + (i, j)].get_single_var())
                        for j in range(N)
                        if not is_known_zero(B[batch_idx + (i, j)])
                    ]
                )
                rnode.append_secondary_constraint(
                    LinearCombo.from_const(B_r[batch_idx + (i,)]),
                    LinearCombo.one(),
                    B_i_dot_r,
                    f"{rnode.node.name}_B_r_{'_'.join(map(str, batch_idx))}_{i}",
                )
            # Add all constraints of the form A * B_r - C * r = 0
            for i in range(M):
                C_i_dot_r = LinearCombo(
                    [(j, C[batch_idx + (i, j)].get_single_var()) for j in range(N)]
                )
                A_i_dot_B_r = LinearCombo(
                    [
                        (
                            B_r[batch_idx + (j,)],
                            A[batch_idx + (i, j)].get_single_var(),
                        )
                        for j in range(K)
                        if not is_known_zero(A[batch_idx + (i, j)])
                    ]
                )
                rnode.append_secondary_constraint(
                    A_i_dot_B_r,
                    LinearCombo.one(),
                    C_i_dot_r,
                    f"{rnode.node.name}_A_i_dot_B_r_{'_'.join(map(str, batch_idx))}_{i}",
                )
    elif B_meta.is_var and r1cs.full_variable_matmul:
        C_hadamard = r1cs.allocate_tensor(A.shape + (B_N,), virtual=True)
        C = r1cs.allocate_tensor(rnode.shape, rnode.var_type, virtual=True)
        constraints = 0

        def known_zero(i, k, j):
            # A product with a factor that is the constant 0 (e.g. a causally masked attention
            # weight) is 0: it needs no constraint and is left out of the sum.
            a, b = A[batch_idx + (i, k)], B[batch_idx + (k, j)]
            return (isinstance(a, LinearCombo) and a.is_zero()) or (isinstance(b, LinearCombo) and b.is_zero())

        for batch_idx in iterate_multi_index(batch_shape):
            for i in range(A_M):
                for k in range(A_K):
                    a_ik = A[batch_idx + (i, k)]
                    for j in range(B_N):
                        if known_zero(i, k, j):
                            continue
                        b_kj = B[batch_idx + (k, j)]
                        ch = C_hadamard[batch_idx + (i, k, j)]
                        rnode.append_labeled_constraint(
                            a_ik,
                            b_kj,
                            ch,
                            f"{rnode.node.name}_had_{'_'.join(map(str, batch_idx))}_{i}_{k}_{j}",
                        )
                        constraints += 1
                        if constraints % 1000 == 0:
                            r1cs.process_constrained_node(rnode)

            for i in range(A_M):
                for j in range(B_N):
                    sum_over_k = LinearCombo.zero()
                    for k in range (A_K):
                        if not known_zero(i, k, j):
                            sum_over_k +=  C_hadamard[batch_idx + (i, k, j)]
                    rnode.append_labeled_constraint(
                        sum_over_k,
                        LinearCombo.one(),
                        C[batch_idx + (i, j)],
                        f"{rnode.node.name}_sum_eq_C_{'_'.join(map(str, batch_idx))}_{i}_{j}",
                    )
                    constraints += 1
                    if constraints % 1000 == 0:
                        r1cs.process_constrained_node(rnode)

    else:
        C = r1cs.allocate_tensor(rnode.shape, rnode.var_type, virtual=True)
        r_t_A = r1cs.allocate_tensor(A.shape[:-2] + A.shape[-1:], VarType.SECONDARY)
        constraints = 0
        for batch_idx in iterate_multi_index(batch_shape):
            # Add all constraints of the form r_t_A - r^t * A  = 0
            for j in range(A_K):
                r_t_A_i = LinearCombo(
                    [(i, A[batch_idx + (i, j)].get_single_var()) for i in range(M)]
                )
                rnode.append_secondary_constraint(
                    r_t_A[batch_idx + (j,)],
                    LinearCombo.one(),
                    r_t_A_i,
                    f"{rnode.node.name}_r_t_A_{'_'.join(map(str, batch_idx))}_{j}",
                )
                constraints += 1 
                if constraints % 1000 == 0:
                    r1cs.process_constrained_node(rnode)
            # Add all constraints of the form r_t_A * B - r_t_C = 0
            for j in range(N):
                r_t_C = LinearCombo(
                    [(i, C[batch_idx + (i, j)].get_single_var()) for i in range(M)]
                )
                r_t_A_dot_B = LinearCombo(
                    [
                        (
                            B[batch_idx + (k, j)],
                            r_t_A[batch_idx + (k,)].get_single_var(),
                        )
                        for k in range(K)
                    ]
                )
                rnode.append_secondary_constraint(
                    r_t_A_dot_B,
                    LinearCombo.one(),
                    r_t_C,
                    f"{rnode.node.name}_r_t_A_dot_B_{'_'.join(map(str, batch_idx))}_{j}",
                )
                constraints += 1 
                if constraints % 1000 == 0:
                    r1cs.process_constrained_node(rnode)
    if len(rnode.successors) > 0:
        rnode.output = C.materialize()


def insert_zero_output(r1cs, before, size, name):
    """Insert a witness output of `size` zeros just before the output `before`, so that variables
    reserved for alignment get values and every later variable keeps its index."""
    from eval import INFERENCE_TYPE

    graph = r1cs.primary_model.graph
    value = numpy_helper.from_array(np.zeros((size,), dtype=np.float64), name=f"{name}.value")
    graph.node.append(helper.make_node("Constant", [], [name], name=name, value=value))
    outs = list(graph.output)
    pos = next(i for i, o in enumerate(outs) if o.name == before)
    outs.insert(pos, helper.make_tensor_value_info(name, INFERENCE_TYPE, None, doc_string="primary"))
    del graph.output[:]
    graph.output.extend(outs)


def constrain_weight_block(r1cs, rnode, A_meta, B_meta, A):
    """C = A·W for a constant W, as a structured block (token-minor):
    rows R(t,j) = r0 + j·M + t carry (Σ_k W[k,j]·A[t,k])·1 = C[t,j], with A's copy at
    c_A + k·M + t and C at c_C + j·M + t. The rows are reserved, not written: the block is
    exported as a descriptor plus W (blocks.json)."""
    name = rnode.node.name
    W = numpy_helper.to_array(B_meta.node).astype(np.float64)
    if W.ndim != 2:
        raise NotImplementedError(f"{name}: weight of rank {W.ndim}")
    K, N = W.shape
    if A.shape[-1] != K:
        raise ValueError(f"{name}: A has {A.shape[-1]} columns, W has {K} rows")
    batch = tuple(A.shape[:-1])
    tokens = list(np.ndindex(batch))  # token t, row-major over the batch dimensions
    M = len(tokens)
    Mp = 1 << (M - 1).bit_length()
    if Mp != M:
        raise NotImplementedError(f"{name}: token count {M} is not a power of two")
    if not r1cs.export_constraints_continuously:
        raise ValueError("direct weight matmuls need export_constraints_continuously")
    public_out = rnode.var_type == VarType.PUBLIC
    if public_out and M > 1:
        raise NotImplementedError(f"{name}: public block output with M > 1")

    # Align the witness counter to M' (filler variables, valued 0 in the witness).
    gap = (-r1cs.num_witness_variables) % Mp
    if gap:
        r1cs.reserve_vars(gap, VarType.PRIMARY)
        insert_zero_output(r1cs, rnode.ta_output, gap, f"{name}.align")

    # A's token-minor copy, valued by the A_tm Transpose output; one copy row per entry.
    base_a = r1cs.reserve_vars(K * Mp, VarType.PRIMARY)
    for t, idx in enumerate(tokens):
        for k in range(K):
            v = LinearCombo.from_var(VarIdx(base_a + k * Mp + t, VarType.PRIMARY))
            rnode.append_labeled_constraint(A[idx + (k,)], LinearCombo.one(), v, f"{name}_Acopy_{t}_{k}")

    # C, token-minor (right after A's copy, so aligned too).
    c_type = VarType.PUBLIC if public_out else VarType.PRIMARY
    base_c = r1cs.reserve_vars(N * Mp, c_type)
    C = np.empty(batch + (N,), dtype=object)
    for t, idx in enumerate(tokens):
        for j in range(N):
            C[idx + (j,)] = LinearCombo.from_var(VarIdx(base_c + j * Mp + t, c_type))

    # Rows: write the copy rows, then align and reserve the block's window.
    r1cs.process_constrained_node(rnode)
    ser = r1cs.serializer
    gap_rows = (-ser.num_primary_constraints) % Mp
    r0 = ser.num_primary_constraints + gap_rows
    ser.num_primary_constraints += gap_rows + N * Mp
    r1cs.num_constraints += gap_rows + N * Mp

    r1cs.blocks.append(
        {
            "name": name,
            "row0": r0,
            "a": {"region": "witness", "offset": base_a},
            "c": {"region": "public" if public_out else "witness", "offset": base_c},
            "m": M,
            "k": K,
            "n": N,
            "w": W,
        }
    )
    if len(rnode.successors) > 0 or public_out:
        rnode.output = C
