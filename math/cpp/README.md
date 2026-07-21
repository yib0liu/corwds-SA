# C++ analytical grad/Hess

Flat C++ port of hot loops in `grad_hess.py`.

## Build

```bash
cd math/cpp
bash build.sh   # trajopt_grad_hess*.so + bench_txt
```

## Pure C++ core bench (no pybind)

Dump state from Python (real SDF + cg/cd), then time `trajopt::{energy,grad,hess}_full` only:

```bash
cd math
python bench_bind_vs_native.py --cgcd logs/test_11_log/cg_cd_opt.json --reps 40
# or: ./cpp/bench_txt .sandbox/bench_state.txt --reps 40
```

## Python binding

```python
from grad_hess_cpp import energy_full, ana_grad_full, ana_hess_full
```

`backend: cpp` uses these. Bicubic *eval* is already in C++ (`sdf_mode=1`); Python only builds FITPACK coeffs once in `load_sdf`.
