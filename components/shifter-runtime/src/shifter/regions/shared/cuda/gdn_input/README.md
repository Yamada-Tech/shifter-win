# GDN input region

We use this region to compose input projection, read and update convolution
history, and prepare gated delta-rule operands. Its shared implementation supports
architecture programs with the same state and layout contracts. The Qwen3.5
program binds it as a stateful region.

Projection/convolution fusion and device specializations remain in this directory.
Reusable GEMM, quantized projection, normalization and delta-rule recurrence
primitives are provided by the kernel layer. Request scheduling, token selection
and accepted-prefix policy belong to the engine.
