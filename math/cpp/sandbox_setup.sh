#!/usr/bin/env bash
# Fully isolated micromamba + conda prefix under math/.sandbox/
# Does NOT use or modify system/conda envs (crw, base, etc.).
set -euo pipefail

MATH_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SANDBOX="$MATH_ROOT/.sandbox"
TOOLS="$SANDBOX/tools"
MAMBA_ROOT="$SANDBOX/mamba-root"
ENV_PREFIX="$SANDBOX/env"
MICROMAMBA="$TOOLS/bin/micromamba"

mkdir -p "$TOOLS/bin" "$SANDBOX/cache" "$SANDBOX/pkgs" "$SANDBOX/home/.conda"

export MAMBA_ROOT_PREFIX="$MAMBA_ROOT"
export XDG_CACHE_HOME="$SANDBOX/cache"
export CONDA_PKGS_DIRS="$SANDBOX/pkgs"
export MAMBA_PKGS_DIRS="$SANDBOX/pkgs"
# Keep micromamba/conda metadata out of real $HOME
export HOME="$SANDBOX/home"

_platform() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  case "$os-$arch" in
    Darwin-arm64) echo osx-arm64 ;;
    Darwin-x86_64) echo osx-64 ;;
    Linux-x86_64) echo linux-64 ;;
    Linux-aarch64) echo linux-aarch64 ;;
    *) echo "unsupported: $os $arch" >&2; exit 1 ;;
  esac
}

if [[ ! -x "$MICROMAMBA" ]]; then
  echo "Downloading micromamba into $SANDBOX (one-time)..."
  plat="$(_platform)"
  tmp="$(mktemp -d)"
  curl -fsSL "https://micro.mamba.pm/api/micromamba/${plat}/latest" \
    | tar -xj -C "$tmp" bin/micromamba
  mv "$tmp/bin/micromamba" "$MICROMAMBA"
  rm -rf "$tmp"
  chmod +x "$MICROMAMBA"
fi

ENV_FILE="${1:-$MATH_ROOT/cpp/environment.yml}"

if [[ ! -d "$ENV_PREFIX" ]]; then
  echo "Creating conda env at $ENV_PREFIX"
  "$MICROMAMBA" create -y -p "$ENV_PREFIX" -f "$ENV_FILE"
else
  echo "Env exists: $ENV_PREFIX (skip create; delete dir to recreate)"
fi

echo ""
echo "Sandbox env ready:"
echo "  $ENV_PREFIX"
echo ""
echo "Activate:"
echo "  source $MATH_ROOT/cpp/sandbox_activate.sh"
