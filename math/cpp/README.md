# C++ analytical grad/Hess

Flat C++ port of hot loops in `grad_hess.py`. **Does not modify** existing Python files.

## Isolated sandbox build (recommended)

Everything lives under `math/.sandbox/` — micromamba binary, mamba root, and conda prefix env.  
**No writes to `~/miniconda3`, `~/.conda`, or system Python.**

```bash
cd math/cpp

# 1) create sandbox env (one-time, ~1 min)
bash sandbox_setup.sh

# 2) build extension
bash build.sh

# optional: verify vs Python (needs torch — heavier env)
bash run_sandbox.sh --verify
# or: bash sandbox_setup.sh environment-verify.yml && bash build.sh
```

Activate sandbox env in a shell:

```bash
source math/cpp/sandbox_activate.sh
```

Remove sandbox completely: `rm -rf math/.sandbox`

## Layout

```
math/.sandbox/          # gitignored — micromamba + conda prefix
math/cpp/
  environment.yml
  sandbox_setup.sh
  sandbox_activate.sh
  build.sh
  run_sandbox.sh
  grad_hess_core.{h,cpp}
  ...
math/grad_hess_cpp.py   # thin torch wrapper
```

## Use from your project env (e.g. crw)

After build, `trajopt_grad_hess*.so` sits in `math/cpp/`. From Python:

```python
from grad_hess_cpp import analytic_grad_hess_full, available
```

Same kwargs as `grad_hess.analytic_grad_hess_full`.
