# SPDX-License-Identifier: Apache-2.0
"""Optional PyTorch inference integration through explicit CUDA pointers.

Requires a CUDA-enabled PyTorch installation in addition to Shifter Quant.
This example performs no host transfer in forward and defines no autograd rule.
"""

import numpy as np
import torch
import shifter_quant as sq
from shifter_quant.cuda import DeviceBuffer, Linear


class QuantizedLinear(torch.nn.Module):
    def __init__(self, weights, *, device=0, activation="a8"):
        super().__init__()
        self.plan = Linear(weights, device=device, activation=activation)
        self.device = device
        self.scratch = None

    @torch.no_grad()
    def forward(self, x):
        types = {
            torch.float32: "float32",
            torch.float16: "float16",
            torch.bfloat16: "bfloat16",
        }
        if not x.is_cuda or x.device.index != self.device or x.dtype not in types:
            raise ValueError("expected a supported tensor on the plan device")
        if x.ndim < 1 or x.shape[-1] != self.plan.shape[1]:
            raise ValueError("input width mismatch")
        x = x.contiguous()
        tokens = x.numel() // self.plan.shape[1]
        required = self.plan.workspace_bytes(tokens)
        if self.scratch is None or self.scratch.nbytes < required:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm the required shape before graph capture")
            self.scratch = DeviceBuffer(required, device=self.device)
        output = torch.empty(
            (*x.shape[:-1], self.plan.shape[0]), device=x.device, dtype=torch.float32
        )
        self.plan.run_device(
            x.data_ptr(),
            output.data_ptr(),
            tokens,
            self.scratch,
            dtype=types[x.dtype],
            stream=torch.cuda.current_stream(x.device).cuda_stream,
        )
        return output

    def close(self):
        torch.cuda.synchronize(self.device)
        self.plan.close()
        if self.scratch is not None:
            self.scratch.close()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch required")
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(32)
    weights = sq.quantize(
        rng.normal(size=(256, 512)).astype(np.float32),
        sq.Format.sq(4, 8, 1, 1),
        rotation=False,
        iterations=1,
    )
    projection = QuantizedLinear(weights)
    try:
        x = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16)
        # Independent A8 arithmetic using ordinary tensors.
        ci = torch.tensor(
            (weights.scale_in[0].astype(np.uint32) << 16).view(np.float32),
            device=x.device,
        )
        co = torch.tensor(
            (weights.scale_out.astype(np.uint32) << 16).view(np.float32),
            device=x.device,
        )
        operands = torch.tensor(
            weights.decode_operands().astype(np.float32), device=x.device
        )
        z = x.float() * ci
        scale = (z.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(1e-30)
        a = (z / scale).round().clamp(-127, 127)
        expected = (a @ operands.T) * scale * co
        observed = projection(x)
        torch.testing.assert_close(observed, expected, rtol=5e-5, atol=0.002)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            projection(x)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph, stream=stream):
            captured = projection(x)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, expected, rtol=5e-5, atol=0.002)
        del graph
        print("PASS: device-resident PyTorch projection and CUDA graph replay")
    finally:
        projection.close()


if __name__ == "__main__":
    main()
