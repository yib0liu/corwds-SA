#!/usr/bin/env bash
# Source this to use the repo-local sandbox env (not system conda).
SANDBOX="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.sandbox"
export MAMBA_ROOT_PREFIX="$SANDBOX/mamba-root"
export XDG_CACHE_HOME="$SANDBOX/cache"
export CONDA_PKGS_DIRS="$SANDBOX/pkgs"
export MAMBA_PKGS_DIRS="$SANDBOX/pkgs"
export PATH="$SANDBOX/env/bin:$PATH"
export CONDA_PREFIX="$SANDBOX/env"
unset CONDA_DEFAULT_ENV 2>/dev/null || true
