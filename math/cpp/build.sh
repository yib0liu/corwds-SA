#!/usr/bin/env bash
# Build trajopt_grad_hess in-place.
# Uses math/.sandbox/env if present; otherwise current python (e.g. conda activate crw).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
MATH_ROOT="$(cd "$ROOT/.." && pwd)"
SANDBOX_ENV="$MATH_ROOT/.sandbox/env"

if [[ -x "$SANDBOX_ENV/bin/python" ]]; then
  export PATH="$SANDBOX_ENV/bin:$PATH"
  PYTHON="$SANDBOX_ENV/bin/python"
else
  PYTHON="${PYTHON:-python}"
fi

"$PYTHON" -m pip install -q pybind11 setuptools
cd "$ROOT"
"$PYTHON" setup.py build_ext --inplace
echo "Built: $ROOT/trajopt_grad_hess*.so (or .dylib)"
