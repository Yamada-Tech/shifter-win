#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
for component in shifter-quant shifter-runtime; do
    python -m pytest "$root/components/$component/tests" "$@"
done
