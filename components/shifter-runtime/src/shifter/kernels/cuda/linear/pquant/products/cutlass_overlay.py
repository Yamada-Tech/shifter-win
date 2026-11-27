"""Add an iterator hook to the qualified CUTLASS 4.2.1 mainloop.

The source install stays untouched. The generated header is private to the
signed-product target and retains CUTLASS's license notice.
"""
from pathlib import Path
import re
import sys


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("unsupported CUTLASS mainloop source")
    return source.replace(old, new)


def generate(include_root, output):
    version = (include_root / "cutlass/version.h").read_text()
    for name, value in (("MAJOR", 4), ("MINOR", 2), ("PATCH", 1)):
        if not re.search(rf"^#define CUTLASS_{name} {value}\s*$", version, re.M):
            raise ValueError("signed-product CUTLASS binding requires version 4.2.1")
    header = include_root / "cutlass/gemm/threadblock/mma_multistage.h"
    source = header.read_text()
    start = source.index("          auto gmem_ptr = iterator_B.get();")
    end = source.index("\n\n          ++iterator_B;", start)
    original = source[start:end]
    source = replace_once(source, original, """          if constexpr (requires { iterator_B.load_compact(dst_ptr + v); }) {
            iterator_B.load_compact(dst_ptr + v);
          } else {
""" + "\n".join("  " + line if line else "" for line in original.splitlines()) + "\n          }")
    source = replace_once(source, """          cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(
              dst_ptr + v, iterator_B.get(), iterator_B.valid());""",
        """          if constexpr (requires { iterator_B.load_compact(dst_ptr + v); }) {
            iterator_B.load_compact(dst_ptr + v);
          } else {
            cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(
                dst_ptr + v, iterator_B.get(), iterator_B.valid());
          }""")
    source = replace_once(source, """    cutlass::arch::cp_async_wait<Base::kStages - 2>();
    __syncthreads();
  }""", """    cutlass::arch::cp_async_wait<Base::kStages - 2>();
    // Each compact iterator unpacks only its own asynchronous destination.
    // The unpack hook publishes all operands before any warp consumes them.
    if constexpr (!requires (IteratorB& it, typename IteratorB::AccessType* dst) {
        it.unpack_async(dst, 0);
    }) __syncthreads();
  }

  CUTLASS_DEVICE
  void unpack_b_stage(IteratorB &iterator_B, int stage) {
    using Access = typename IteratorB::AccessType;
    if constexpr (requires (Access* slot) { iterator_B.unpack_async(slot, 0); }) {
      auto tile = smem_iterator_B_;
      tile.add_tile_offset({stage - smem_write_stage_idx_, 0});
      tile.set_iteration_index(0);
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < Detail::AsyncCopyIterationsPerStageB; ++i) {
        iterator_B.unpack_async(reinterpret_cast<Access*>(tile.get()), i);
        ++tile;
      }
      __syncthreads();
    }
  }""")
    source = replace_once(source, "        gmem_wait();\n\n        // Move",
                           "        gmem_wait();\n        unpack_b_stage(iterator_B, (smem_read_stage_idx_ + 1) % Base::kStages);\n\n        // Move")
    source = replace_once(source, "    gmem_wait();\n\n    // Initialize",
                          "    gmem_wait();\n    unpack_b_stage(iterator_B, smem_read_stage_idx_);\n\n    // Initialize")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(source)


if __name__ == "__main__":
    generate(*(Path(arg) for arg in sys.argv[1:]))
