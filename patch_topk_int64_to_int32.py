"""
Convert all INT64 -> INT32 in ONNX model for TensorRT on Jetson Xavier NX.
Additionally, ensure TopK's K input is a proper graph initializer (not a Constant node
or dynamic input), which is required by TensorRT's TopK plugin.

Only requires: onnx, numpy.
"""

import onnx
import numpy as np
from onnx import helper, numpy_helper, TensorProto


def get_constant_value(graph, name):
    """Get the value of a tensor by name, from initializers or Constant nodes."""
    for init in graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)

    for node in graph.node:
        if node.op_type == "Constant" and node.output[0] == name:
            for attr in node.attribute:
                if attr.name == "value":
                    return numpy_helper.to_array(attr.t)
    return None


def fix_topk_initializers(graph):
    """
    Ensure every TopK node's K input is a graph-level initializer with INT64 dtype.
    TensorRT only supports K as initializer, not as Constant node or dynamic input.
    """
    initializer_names = {init.name for init in graph.initializer}
    nodes_to_remove = []
    count = 0

    for node in graph.node:
        if node.op_type != "TopK":
            continue

        k_input_name = node.input[1]
        print(f"\n[TopK] Found node: {node.name or '(unnamed)'}")
        print(f"  K input: {k_input_name}")

        # Check if K is already an initializer
        if k_input_name in initializer_names:
            print(f"  -> Already an initializer, OK")
            continue

        # Try to get the constant value from Constant node or other source
        k_value = get_constant_value(graph, k_input_name)

        if k_value is None:
            print(f"  [WARN] Cannot resolve K value for '{k_input_name}', skipping")
            continue

        k_int = int(k_value.flatten()[0])
        print(f"  K value = {k_int}")

        # Create a new initializer with INT64 (ONNX TopK spec requires INT64 for K)
        new_name = k_input_name + "_initializer"
        new_tensor = numpy_helper.from_array(
            np.array([k_int], dtype=np.int64),
            name=new_name
        )
        graph.initializer.append(new_tensor)
        initializer_names.add(new_name)

        # Point TopK to the new initializer
        node.input[1] = new_name
        print(f"  -> Replaced with initializer '{new_name}' (int64, value={k_int})")

        # Mark the old Constant node for removal
        for n in graph.node:
            if n.op_type == "Constant" and n.output[0] == k_input_name:
                # Only remove if no other node uses this output
                used_elsewhere = False
                for other in graph.node:
                    if other == n or other == node:
                        continue
                    if k_input_name in other.input:
                        used_elsewhere = True
                        break
                if not used_elsewhere:
                    nodes_to_remove.append(n)
                break

        count += 1

    for n in nodes_to_remove:
        graph.node.remove(n)

    return count


def patch_int64_to_int32(input_path, output_path):
    print("Loading model...")
    model = onnx.load(input_path)
    graph = model.graph

    # Step 0: Fix TopK K inputs to be proper initializers FIRST
    print("\n" + "=" * 50)
    print("STEP 0: Fix TopK K inputs -> initializer")
    print("=" * 50)
    topk_count = fix_topk_initializers(graph)
    print(f"\nFixed {topk_count} TopK node(s)")

    # Step 1-4: Convert remaining INT64 -> INT32
    print("\n" + "=" * 50)
    print("STEP 1-4: Convert INT64 -> INT32")
    print("=" * 50)

    count = 0

    # 1. Initializers (skip TopK K inputs - they must stay INT64 per ONNX spec)
    topk_k_names = set()
    for node in graph.node:
        if node.op_type == "TopK":
            topk_k_names.add(node.input[1])

    for init in list(graph.initializer):
        if init.data_type == TensorProto.INT64:
            if init.name in topk_k_names:
                print(f"  [SKIP] TopK K initializer: {init.name} (must be INT64)")
                continue
            arr = numpy_helper.to_array(init).astype(np.int32)
            new_init = numpy_helper.from_array(arr, name=init.name)
            idx = list(graph.initializer).index(init)
            graph.initializer.remove(init)
            graph.initializer.insert(idx, new_init)
            count += 1

    # 2. Constant nodes
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.INT64:
                    arr = numpy_helper.to_array(attr.t).astype(np.int32)
                    new_t = numpy_helper.from_array(arr)
                    attr.t.CopyFrom(new_t)
                    count += 1

    # 3. Cast nodes targeting INT64
    for node in graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.INT64:
                    attr.i = TensorProto.INT32
                    count += 1

    # 4. Graph inputs/outputs/value_info
    for tensor in list(graph.input) + list(graph.output) + list(graph.value_info):
        if tensor.type.tensor_type.elem_type == TensorProto.INT64:
            tensor.type.tensor_type.elem_type = TensorProto.INT32
            count += 1

    print(f"\nFixed {count} INT64 -> INT32 occurrences")

    # Validate
    print("\n" + "=" * 50)
    print("Validation")
    print("=" * 50)
    try:
        onnx.checker.check_model(model)
        print("[OK] Model validation passed")
    except Exception as e:
        print(f"[WARN] {e}")

    onnx.save(model, output_path)
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    import sys

    input_file = sys.argv[1] if len(sys.argv) > 1 else "sglatrack_op10.onnx"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "sglatrack_trt_ready.onnx"

    print(f"Input:  {input_file}")
    print(f"Output: {output_file}")
    print("=" * 50)

    patch_int64_to_int32(input_file, output_file)
