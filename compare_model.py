

import onnx

model = onnx.load("model_fixed.onnx")

initializer_map = {
    init.name: init
    for init in model.graph.initializer
}

for node in model.graph.node:

    if node.op_type == "TopK":

        print("\nFOUND TOPK")

        if len(node.input) > 1:

            k_name = node.input[1]

            print("K input:", k_name)

            if k_name in initializer_map:

                tensor = initializer_map[k_name]

                dtype = tensor.data_type

                print("Tensor dtype:", dtype)

                if dtype == onnx.TensorProto.INT64:
                    print("ERROR: K IS STILL INT64")
                elif dtype == onnx.TensorProto.INT32:
                    print("SUCCESS: K IS INT32")