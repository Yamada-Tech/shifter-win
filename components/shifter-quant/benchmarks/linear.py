# SPDX-License-Identifier: Apache-2.0
"""Reproducible device-resident linear-operation benchmark (not model throughput)."""

import argparse
import ctypes as C
import json
import time
import numpy as np
import shifter_quant as sq
from shifter_quant import _binding as B
from shifter_quant.cuda import Linear, DeviceBuffer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--columns", type=int, default=5120)
    p.add_argument("--tokens", type=int, nargs="+", default=[512])
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument(
        "--codec", default="shi4-g8-v1", help="Named preset or SQx_Gy_AmSn / SHIx_Gy"
    )
    p.add_argument("--passes", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--activation", choices=["a4", "a8", "a16"], default="a4")
    p.add_argument(
        "--implementation",
        choices=["auto", "int8", "e0m3", "blas", "compact"],
        default="auto",
    )
    p.add_argument("--protection-cap", type=int, default=0)
    a = p.parse_args()
    if min(a.rows, a.columns, a.repeats, *a.tokens) <= 0:
        p.error("dimensions and repeats must be positive")
    info = B.CODECS[a.codec][1]
    rng = np.random.default_rng(123)
    q = rng.integers(
        -(1 << (info.base_bits - 1)),
        1 << (info.base_bits - 1),
        (a.rows, a.columns),
        dtype=np.int8,
    )
    low = -(1 << (info.group_bits - 1)) if info.group_signed else 0
    high = (1 << (info.group_bits - int(info.group_signed))) - 1
    r = rng.integers(
        low,
        high + 1,
        (a.rows, a.columns // info.group_size if info.group_bits else 0),
        dtype=np.int8,
    )
    w = sq.QuantizedTensor.from_codes(
        q, r, a.codec, signs=rng.integers(0, 2, a.columns, dtype=np.int8) * 2 - 1
    )
    x = rng.normal(size=(max(a.tokens), a.columns)).astype(np.float32)
    create = B.signature("cudaEventCreate", [C.POINTER(C.c_void_p)])
    record = B.signature("cudaEventRecord", [C.c_void_p, C.c_void_p])
    sync = B.signature("cudaEventSynchronize", [C.c_void_p])
    elapsed = B.signature(
        "cudaEventElapsedTime", [C.POINTER(C.c_float), C.c_void_p, C.c_void_p]
    )
    destroy = B.signature("cudaEventDestroy", [C.c_void_p])
    started = time.perf_counter()
    plan = Linear(
        w,
        activation=a.activation,
        implementation=a.implementation,
        protection_cap=a.protection_cap,
        passes=a.passes,
    )
    preparation_ms = (time.perf_counter() - started) * 1000
    results = []
    with (
        plan,
        DeviceBuffer(x.nbytes) as src,
        DeviceBuffer(max(a.tokens) * a.rows * 4) as dst,
        DeviceBuffer(max(plan.workspace_bytes(t) for t in a.tokens)) as scratch,
    ):
        src.upload(x)
        for tokens in a.tokens:
            for _ in range(3):
                plan.run_device(src.address, dst.address, tokens, scratch)
            first, second = C.c_void_p(), C.c_void_p()
            B.check(create(C.byref(first)))
            B.check(create(C.byref(second)))
            try:
                B.check(record(first, None))
                for _ in range(a.repeats):
                    plan.run_device(src.address, dst.address, tokens, scratch)
                B.check(record(second, None))
                B.check(sync(second))
                ms = C.c_float()
                B.check(elapsed(C.byref(ms), first, second))
                latency = ms.value / a.repeats
            finally:
                destroy(first)
                destroy(second)
            results.append(
                {
                    "scope": "single linear operation; device-resident inputs",
                    "shape": {"tokens": tokens, "rows": a.rows, "columns": a.columns},
                    "codec": a.codec,
                    "policy": plan.info,
                    "execution": plan.execution(tokens),
                    "milliseconds": latency,
                    "tokens_per_second": tokens / (latency / 1000),
                    "workspace_bytes": plan.workspace_bytes(tokens),
                    "allocated_workspace_bytes": scratch.nbytes,
                    "preparation_milliseconds": preparation_ms,
                    "protection_cap": a.protection_cap,
                    "passes": a.passes,
                    "includes": [
                        "activation rotation and quantization",
                        "matrix products",
                        "corrections and epilogue",
                    ],
                    "excludes": [
                        "plan construction and static SHI weight preparation",
                        "host/device transfers",
                        "full-model execution",
                    ],
                }
            )
    print(json.dumps(results[0] if len(results) == 1 else results, indent=2))


if __name__ == "__main__":
    main()
