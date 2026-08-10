# C++ analytical grad/Hess

Flat C++ port of hot loops in `grad_hess.py`.

## Build

```bash
cd math/cpp
bash build.sh   # trajopt_grad_hess*.so
```

## Python binding

```python
from grad_hess_cpp import energy_full, ana_grad_full, ana_hess_full
```

`backend: cpp` uses these. Bicubic *eval* is already in C++ (`sdf_mode=1`); Python only builds FITPACK coeffs once in `load_sdf`.
