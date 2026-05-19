"""
Validate ONNX model compatibility with TensorRT 8.2.1 (Jetpack 4.6.2, Xavier NX).
Checks: opset, unsupported ops, TopK initializer, INT64, dynamic shapes, etc.

Usage: python check_trt_compat.py model_trt_v1.onnx
"""

import onnx
import numpy as np
from onnx import numpy_helper, TensorProto
import sys

# TensorRT 8.2.1 supported ops (common subset)
# Reference: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-821/tensorrt-support-matrix/index.html
TRT_821_UNSUPPORTED_OPS = {
    "NonZero", "Loop", "If", "Scan", "SequenceConstruct",
    "SequenceAt", "SequenceEmpty", "SequenceInsert", "SequenceErase",
    "SequenceLength", "ConcatFromSequence", "SplitToSequence",
    "Optional", "OptionalHasElement", "OptionalGetElement",
    "StringNormalizer", "TfIdfVectorizer", "Unique",
    "Compress", "GatherND",  # GatherND limited support
    "ScatterND",  # limited in 8.2.1
    "RoiAlign",  # limited
    "Det", "EyeLike", "Multinomial", "NegativeLogLikelihoodLoss",
    "SoftmaxCrossEntropyLoss",
}

# Ops with known limitations in TRT 8.2.1
TRT_821_LIMITED_OPS = {
    "TopK": "K must be initializer (constant). axis must be last dim for best perf.",
    "Resize": "coordinate_transform_mode='half_pixel' or 'asymmetric' only. 'pytorch_half_pixel' may fail.",
    "GridSample": "Only supported from TRT 8.5+. NOT supported in 8.2.1.",
    "LayerNormalization": "Only supported from opset 17+ with TRT 8.6+. Use decomposed form.",
    "GroupNormalization": "Not natively supported. Must be decomposed.",
    "ScatterElements": "Limited support, reduction='none' only.",
    "Einsum": "Limited equation support.",
    "Trilu": "Supported from TRT 8.5+ only.",
}

MAX_OPSET_TRT_821 = 13  # TRT 8.2.1 officially supports up to opset 13


class TRTCompatChecker:
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = onnx.load(model_path)
        self.graph = self.model.graph
        self.errors = []
        self.warnings = []
        self.info = []

        # Build lookup maps
        self.initializer_names = {init.name for init in self.graph.initializer}
        self.initializer_map = {init.name: init for init in self.graph.initializer}

    def check_all(self):
        print(f"\n{'='*60}")
        print(f"TensorRT 8.2.1 Compatibility Check")
        print(f"Model: {self.model_path}")
        print(f"{'='*60}\n")

        self.check_opset()
        self.check_unsupported_ops()
        self.check_limited_ops()
        self.check_topk()
        self.check_int64()
        self.check_dynamic_shapes()
        self.check_large_tensors()
        self.check_model_validity()

        self.print_report()

    def check_opset(self):
        print("[1/8] Checking opset version...")
        opset = None
        for imp in self.model.opset_import:
            if imp.domain == "" or imp.domain == "ai.onnx":
                opset = imp.version
                break

        if opset is None:
            self.errors.append("Cannot determine opset version")
            return

        self.info.append(f"Opset version: {opset}")

        if opset > MAX_OPSET_TRT_821:
            self.warnings.append(
                f"Opset {opset} > max officially supported ({MAX_OPSET_TRT_821}) by TRT 8.2.1. "
                f"May still work if no opset-{opset}-specific ops are used."
            )
        else:
            self.info.append(f"Opset {opset} is within TRT 8.2.1 support range")

    def check_unsupported_ops(self):
        print("[2/8] Checking for unsupported ops...")
        op_types = set()
        for node in self.graph.node:
            op_types.add(node.op_type)

        unsupported_found = op_types & TRT_821_UNSUPPORTED_OPS
        if unsupported_found:
            for op in unsupported_found:
                self.errors.append(f"Unsupported op: {op}")
        else:
            self.info.append(f"All {len(op_types)} op types are potentially supported")

    def check_limited_ops(self):
        print("[3/8] Checking ops with known limitations...")
        for node in self.graph.node:
            if node.op_type in TRT_821_LIMITED_OPS:
                msg = TRT_821_LIMITED_OPS[node.op_type]
                if node.op_type == "GridSample":
                    self.errors.append(f"GridSample NOT supported in TRT 8.2.1")
                elif node.op_type == "LayerNormalization":
                    self.errors.append(f"LayerNormalization not natively supported in TRT 8.2.1")
                elif node.op_type == "Trilu":
                    self.errors.append(f"Trilu not supported in TRT 8.2.1")
                else:
                    self.warnings.append(f"{node.op_type}: {msg}")

    def check_topk(self):
        print("[4/8] Checking TopK nodes...")
        topk_count = 0
        for node in self.graph.node:
            if node.op_type != "TopK":
                continue
            topk_count += 1
            node_name = node.name or f"(unnamed, outputs: {node.output[0]})"

            if len(node.input) < 2:
                self.errors.append(f"TopK '{node_name}': missing K input")
                continue

            k_input = node.input[1]

            # Check if K is an initializer
            if k_input not in self.initializer_names:
                # Check if it's from a Constant node
                is_constant_node = False
                for n in self.graph.node:
                    if n.op_type == "Constant" and n.output[0] == k_input:
                        is_constant_node = True
                        break

                if is_constant_node:
                    self.errors.append(
                        f"TopK '{node_name}': K input '{k_input}' is a Constant node, "
                        f"NOT an initializer. TRT 8.2.1 requires K to be an initializer. "
                        f"Run patch_topk_int64_to_int32.py to fix."
                    )
                else:
                    self.errors.append(
                        f"TopK '{node_name}': K input '{k_input}' is dynamic (not initializer). "
                        f"TRT 8.2.1 does NOT support dynamic K."
                    )
            else:
                # K is initializer - check dtype
                init = self.initializer_map[k_input]
                k_arr = numpy_helper.to_array(init)
                k_val = int(k_arr.flatten()[0])
                dtype_name = TensorProto.DataType.Name(init.data_type)
                self.info.append(
                    f"TopK '{node_name}': K={k_val}, dtype={dtype_name}, is initializer -> OK"
                )

                # TRT 8.2.1 accepts INT64 for TopK K (per ONNX spec)
                if init.data_type not in (TensorProto.INT64, TensorProto.INT32):
                    self.errors.append(
                        f"TopK '{node_name}': K dtype is {dtype_name}, expected INT64 or INT32"
                    )

        if topk_count == 0:
            self.info.append("No TopK nodes found in model")
        else:
            self.info.append(f"Found {topk_count} TopK node(s)")

    def check_int64(self):
        print("[5/8] Checking INT64 usage...")
        int64_initializers = []
        int64_constants = []
        int64_ios = []

        # Skip TopK K inputs (they're allowed to be INT64)
        topk_k_names = set()
        for node in self.graph.node:
            if node.op_type == "TopK" and len(node.input) > 1:
                topk_k_names.add(node.input[1])

        for init in self.graph.initializer:
            if init.data_type == TensorProto.INT64 and init.name not in topk_k_names:
                int64_initializers.append(init.name)

        for node in self.graph.node:
            if node.op_type == "Constant":
                for attr in node.attribute:
                    if attr.name == "value" and attr.t.data_type == TensorProto.INT64:
                        int64_constants.append(node.output[0])

        for tensor in list(self.graph.input) + list(self.graph.output):
            if tensor.type.tensor_type.elem_type == TensorProto.INT64:
                int64_ios.append(tensor.name)

        total = len(int64_initializers) + len(int64_constants) + len(int64_ios)
        if total > 0:
            self.warnings.append(
                f"Found {total} INT64 tensors (TRT 8.2.1 has limited INT64 support): "
                f"{len(int64_initializers)} initializers, {len(int64_constants)} constants, "
                f"{len(int64_ios)} I/O tensors"
            )
            if int64_ios:
                self.warnings.append(f"  INT64 I/O: {int64_ios}")
        else:
            self.info.append("No problematic INT64 usage found")

    def check_dynamic_shapes(self):
        print("[6/8] Checking dynamic shapes...")
        dynamic_inputs = []
        for inp in self.graph.input:
            if inp.name in self.initializer_names:
                continue
            shape = inp.type.tensor_type.shape
            if shape is None:
                dynamic_inputs.append((inp.name, "no shape info"))
                continue
            dims = []
            has_dynamic = False
            for d in shape.dim.dim_value if hasattr(shape.dim, 'dim_value') else shape.dim:
                if hasattr(d, 'dim_param') and d.dim_param:
                    dims.append(d.dim_param)
                    has_dynamic = True
                elif hasattr(d, 'dim_value') and d.dim_value > 0:
                    dims.append(str(d.dim_value))
                else:
                    dims.append("?")
                    has_dynamic = True
            if has_dynamic:
                dynamic_inputs.append((inp.name, "x".join(dims)))

        if dynamic_inputs:
            self.warnings.append(
                f"Dynamic shapes detected. Use --minShapes/--optShapes/--maxShapes with trtexec:"
            )
            for name, shape in dynamic_inputs:
                self.warnings.append(f"  {name}: [{shape}]")
        else:
            self.info.append("All inputs have static shapes -> no --minShapes needed")

    def check_large_tensors(self):
        print("[7/8] Checking model size...")
        total_params = 0
        for init in self.graph.initializer:
            arr = numpy_helper.to_array(init)
            total_params += arr.size

        size_mb = total_params * 4 / (1024 * 1024)  # assume float32
        self.info.append(f"Estimated model size: ~{size_mb:.1f} MB ({total_params:,} params)")

        # Xavier NX has 8GB shared memory
        if size_mb > 500:
            self.warnings.append(
                f"Model is large ({size_mb:.0f} MB). Xavier NX has 8GB shared RAM. "
                f"Consider FP16 mode: trtexec --fp16"
            )

    def check_model_validity(self):
        print("[8/8] Running ONNX validation...")
        try:
            onnx.checker.check_model(self.model)
            self.info.append("ONNX model validation passed")
        except Exception as e:
            self.errors.append(f"ONNX validation failed: {e}")

    def print_report(self):
        print(f"\n{'='*60}")
        print("REPORT")
        print(f"{'='*60}")

        if self.info:
            print(f"\n[INFO] ({len(self.info)})")
            for msg in self.info:
                print(f"  + {msg}")

        if self.warnings:
            print(f"\n[WARNINGS] ({len(self.warnings)})")
            for msg in self.warnings:
                print(f"  ! {msg}")

        if self.errors:
            print(f"\n[ERRORS] ({len(self.errors)})")
            for msg in self.errors:
                print(f"  X {msg}")

        print(f"\n{'='*60}")
        if not self.errors:
            print("RESULT: PASS - Model should be convertible with trtexec")
            print(f"\nSuggested trtexec command:")
            print(f"  /usr/src/tensorrt/bin/trtexec \\")
            print(f"    --onnx={self.model_path} \\")
            print(f"    --saveEngine=model.engine \\")
            print(f"    --fp16 \\")
            print(f"    --workspace=1024")
        else:
            print(f"RESULT: FAIL - {len(self.errors)} error(s) must be fixed before conversion")
            print(f"\nFix with: python patch_topk_int64_to_int32.py {self.model_path} model_trt_v3.onnx")
        print(f"{'='*60}\n")

        return len(self.errors) == 0


if __name__ == "__main__":
    model_path = sys.argv[1] if len(sys.argv) > 1 else "model_trt_v2.onnx"
    checker = TRTCompatChecker(model_path)
    success = checker.check_all()
    sys.exit(0 if success else 1)
