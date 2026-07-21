#!/usr/bin/env bash
# Build trajopt_grad_hess (pybind) + bench_txt (pure C++ core timer).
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
echo "Built: $ROOT/trajopt_grad_hess*.so"

c++ -std=c++17 -O3 -ffast-math \
  -I"$ROOT" \
  "$ROOT/bench_txt.cpp" "$ROOT/bspline.cpp" "$ROOT/grid_sdf.cpp" "$ROOT/grad_hess_core.cpp" \
  -o "$ROOT/bench_txt"
echo "Built: $ROOT/bench_txt"
echo "Compare: cd .. && python bench_bind_vs_native.py --cgcd logs/test_11_log/cg_cd_opt.json --reps 40"
