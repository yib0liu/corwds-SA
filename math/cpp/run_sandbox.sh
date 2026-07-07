#!/usr/bin/env bash
# Full pipeline: sandbox env + build + (optional) verify vs Python analytical.
set -euo pipefail
CPP="$(cd "$(dirname "$0")" && pwd)"
MATH="$(cd "$CPP/.." && pwd)"

VERIFY="${VERIFY:-0}"
if [[ "${1:-}" == "--verify" ]]; then
  VERIFY=1
  bash "$CPP/sandbox_setup.sh" "$CPP/environment-verify.yml"
else
  bash "$CPP/sandbox_setup.sh" "$CPP/environment.yml"
fi

bash "$CPP/build.sh"

if [[ "$VERIFY" == "1" ]]; then
  export PATH="$MATH/.sandbox/env/bin:$PATH"
  cd "$MATH"
  python verify_grad_hess_cpp.py
fi
