"""Compile the original GPTQ U4 codes and FP32 scales to compressed CPU projections."""


def layer_factory(profile):
    import numpy as np
    import openvino as ov
    import torch
    from openvino import opset13 as op

    if not ov.__version__.startswith("2025.4.1-"):
        raise ValueError("Unexpected OpenVINO runtime version")
    core = ov.Core()
    if "CPU" not in core.available_devices:
        raise ValueError("Missing OpenVINO CPU device")
    settings = {"INFERENCE_NUM_THREADS": 8, "NUM_STREAMS": 1, "INFERENCE_PRECISION_HINT": "f32",
                "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0, "PERF_COUNT": profile}

    class Projection:
        def __init__(self, codes, scales, n_in, n_out):
            q = codes.numpy().astype(np.uint8)
            compressed = np.ascontiguousarray((q[:, ::2] | (q[:, 1::2] << 4)).ravel())
            shape = [n_out, n_in//128, 128]
            # The sub-byte Tensor wraps a NumPy buffer. A graph constant must
            # own its data because this buffer is released before the first inference.
            packed = ov.op.Constant(ov.Tensor(compressed, shape, ov.Type.u4), shared_memory=False)
            zero = ov.op.Constant(ov.Tensor(np.array([8], dtype=np.uint8), [1], ov.Type.u4), shared_memory=False)
            scales = np.ascontiguousarray(scales.numpy().T.reshape(n_out, n_in//128, 1))
            affine = op.multiply(op.subtract(op.convert(packed, "f32"), op.convert(zero, "f32")),
                                 ov.op.Constant(scales, shared_memory=False))
            weight = op.reshape(affine, [n_out, n_in], False)
            activation = op.parameter([-1, n_in], np.float32)
            linear = op.matmul(activation, weight, False, True)
            self.model = core.compile_model(ov.Model([linear], [activation]), "CPU", settings)
            if self.model.get_property("DYNAMIC_QUANTIZATION_GROUP_SIZE") != 0:
                raise ValueError("OpenVINO enabled dynamic activation quantization despite the frozen FP32 configuration")
            fully_connected = [node for node in self.model.get_runtime_model().get_ordered_ops()
                               if "layerType" in node.get_rt_info()
                               and node.get_rt_info()["layerType"].value == "FullyConnected"]
            if (len(fully_connected) != 1 or fully_connected[0].get_rt_info()["runtimePrecision"].value != "u4"):
                raise ValueError("OpenVINO did not preserve U4 in the compiled CPU fully-connected node")
            self.request = self.model.create_infer_request()
            self.kernels = set()
            self.calls = 0

        def __call__(self, flat):
            result = self.request.infer({0: flat.numpy()}, share_inputs=True, share_outputs=True)[0]
            if profile:
                executed = [event.exec_type for event in self.request.profiling_info
                            if event.status.name == "EXECUTED" and event.node_type == "FullyConnectedCompressed"]
                if len(executed) != 1 or "avx" not in executed[0].lower():
                    raise ValueError(f"OpenVINO did not execute a vectorized compressed CPU projection: {executed}")
                self.kernels.update(executed)
                self.calls += 1
            return torch.from_numpy(result.copy())

    return Projection
