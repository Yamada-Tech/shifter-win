# Native interface declarations

We put the shared C++ tensor, numerical-operation, and resource interfaces for
compiled components under `include/shifter_native/`. It contains no
second model runtime or request engine. Implementations live with their recipe,
region, kernel, processing or weight-adapter owner.

`dependencies/shifter_quant/` contains the versioned C API declarations used to
bind the independent numerical library. Codec arithmetic and its implementation
remain owned by shifter-quant.

`host/` owns native file access and shared-library loading. This code builds
independently of GPU toolkits. Use buffered positioned reads as the common
contract. A host that supports direct I/O can supply aligned windows for the
same weight ranges. Keep operating-system calls here or in the Python
`shifter.host` layer.

A binary declaration describes the host ABI separately from its execution
backend. Backend code probes its own devices and matches compiled targets.
A bundled recipe declaration can provide an installation diagnostic that
does not import its execution implementation. The shared CLI displays that
diagnostic, and recipe resolution validates backend-specific options before
preparation. Keep OS conditions out of numerical recipes and device target
matching.

The CLI, HTTP server and scheduler use the same recipe and execution contracts
for every backend. If a backend needs to consume its own score representation,
its loaded execution can provide a per-request sampler through
`create_sampler(policy)`. Ordinary samplers provide `sample` and
`can_reuse_argmax`; speculative samplers also implement the applicable
speculation methods on `GenerationSampler`.

Share generation policy, request state, and numerical test cases across
backends. Keep score storage, stream or queue handoff, workspace, and kernel
launches with the prepared backend. The full-vocabulary CUDA sampling and MTP
verification share a device reduction and draw under
`kernels/cuda/sampling`.

Run the native host check without a CUDA toolkit:

```sh
cmake -S . -B build/host -DSHIFTER_BUILD_HOST_TESTS=ON
cmake --build build/host --config Release
ctest --test-dir build/host -C Release --output-on-failure
```
