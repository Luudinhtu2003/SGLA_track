import onnx
import numpy as np
from onnx import helper
from onnx import numpy_helper
from onnx import TensorProto

model = onnx.load("model_fixed.onnx")

graph = model.graph

# Map node output -> node
output_to_node = {}

for node in graph.node:
    for out in node.output:
        output_to_node[out] = node

new_initializers = []

for node in graph.node:

    if node.op_type == "TopK":

        print("\nFOUND TOPK")

        k_input = node.input[1]

        print("Old K input:", k_input)

        # create new INT32 constant
        const_name = k_input + "_int32"

        tensor = numpy_helper.from_array(
            np.array([5], dtype=np.int32),
            name=const_name
        )

        new_initializers.append(tensor)

        # replace TopK K input
        node.input[1] = const_name

        print("Replaced with:", const_name)

# add new initializer
graph.initializer.extend(new_initializers)

onnx.save(model, "model_topk_fixed.onnx")

print("\nDONE")