# Three-energy Newton comparison

Native new cubic excess penalty versus native old softplus-square speed penalty. Length and target conventions match. Both C++ kernels, identical global PolySolve Newton/Pardiso, no per-agent solve. No interactions. Fixed starts, d0=0, d_last=1; all other spatial/time controls free.

Curved sinusoidal paths, nonlinear time controls; target distances 4.3..4.7 m in 2 s. Initial overspeed is required. Since target distance exceeds 4 m, exact target arrival and a strict 2 m/s cap are incompatible; soft penalties trade them off.

Single thread; complete solve includes E/g/H, global assembly, line search and sparse solve. Compilation, audits, diagnostics and animation excluded. Three repeats unless overridden; median reported.

Settings: `{'n_g': 7, 'n_d': 7, 'k_g': 5, 'k_d': 4, 't1': 2.0, 'length_samples': 65, 'speed_samples': 65, 'v_max': 2.0, 'beta': 100.0, 'length_weight': 1.0, 'target_weight': 10.0, 'speed_weight': 1.0}`. Same global full-stage PolySolve configuration, gradient L2 tolerance 1e-6; fixed start and time-map endpoints.

New speed density: `(max(v*v - 4, 0))**3/3`. Old configured box density: `(softplus(100*(v-2))/100)**2`. Their values and derivatives are intentionally different. No legacy energy implementation was modified.

| Agents | Backend | Median seconds | Seconds (all repeats) | Newton steps | Status | Max dense speed |
|---:|---|---:|---|---|---|---:|
| 1 | new_cpp | 0.1104 | 0.1194 / 0.1065 / 0.1104 | 32, 32, 32 | converged, converged, converged | 2.155135 |
| 1 | old_cpp | 0.0731 | 0.0731 / 0.0728 / 0.0739 | 13, 13, 13 | converged, converged, converged | 2.221593 |
| 100 | new_cpp | 14.2322 | 14.4364 / 14.0766 / 14.2322 | 247, 247, 247 | converged, converged, converged | 2.196307 |
| 100 | old_cpp | 12.2455 | 12.2095 / 12.2455 / 12.2870 | 96, 96, 96 | converged, converged, converged | 2.312484 |

## Initial activation and final diagnostics

| Agents | Backend | Initial max speed | Final max speed | Final gradient L2 | Rejected out-of-range trial evaluations | Final max target error (m) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | new_cpp | 3.965576 | 2.155135 | 5.69e-09 | 11 | 0.190996 |
| 1 | old_cpp | 3.965576 | 2.221593 | 2.87e-10 | 1 | 0.058073 |
| 100 | new_cpp | 4.557479 | 2.196307 | 2.38e-07 | 2000 | 0.308991 |
| 100 | old_cpp | 4.557479 | 2.312484 | 1.41e-09 | 973 | 0.076762 |

Every initial agent exceeds the limit. All final dense g values stay in [0,1], and the minimum dense g derivative is positive. All three repeats give the same iteration counts and final diagnostics. Out-of-range trial evaluations were rejected, not clipped.

Independent SciPy recomputation of final three-term objective values (absolute errors): `{"1_new_cpp": 8.881784197001252e-16, "1_old_cpp": 5.551115123125783e-17, "100_new_cpp": 2.7000623958883807e-13, "100_old_cpp": 1.4210854715202004e-14}`.

The five speed-energy unit tests passed, including permanent SymPy and independent SciPy-polynomial/autograd checks.

## Verification

SymPy verifies the density derivatives, general control chain rule and C2 threshold limits in test_speed_energy.py. Autograd is used only as an independent SciPy-polynomial test oracle. Both native speed models are checked against their own mathematical definitions; cross-model differences are recorded in results.json.

```json
{
  "new_cpp": {
    "value": {
      "max_abs": 2.3447910280083306e-13,
      "relative_norm": 3.777313614818042e-15
    },
    "gradient": {
      "max_abs": 2.9558577807620168e-12,
      "relative_norm": 1.337354892337791e-15
    },
    "hessian": {
      "max_abs": 2.9103830456733704e-10,
      "relative_norm": 1.4463263441554696e-15
    }
  },
  "old_cpp": {
    "value": {
      "max_abs": 4.929390229335695e-14,
      "relative_norm": 4.645958247926206e-14
    },
    "gradient": {
      "max_abs": 2.6362023675119417e-11,
      "relative_norm": 2.02870727860879e-12
    },
    "hessian": {
      "max_abs": 1.3960701039650303e-08,
      "relative_norm": 6.322231016045865e-11
    }
  },
  "native_model_difference": {
    "value": 61.01461868481869,
    "gradient": 3013.493551968836,
    "hessian": 169981.12294368097
  },
  "initial_speed_energies": {
    "new_cpp": 62.075624825271255,
    "old_cpp": 1.0610061404525606
  },
  "length_cross_backend_max_abs": {
    "value": 5.551115123125783e-17,
    "gradient": 1.8366384801904445e-16,
    "hessian": 4.85722573273506e-17
  },
  "target_cross_backend_max_abs": {
    "value": 0.0,
    "gradient": 0.0,
    "hessian": 0.0
  }
}
```

The solver rejects sampled out-of-domain g values with errors and reduces trial steps; no controls are clipped. Dense diagnostics use 2001 time samples and report speed, range, progress direction and endpoint error. These are sampled diagnostics, not a certified continuous-time bound.
Convergence means the global gradient L2 norm meets tolerance; stalled/max_iterations are not called convergence. These are different objectives, so total time is not a like-for-like kernel speedup.

## Motion animations

Dots move with physical time using p(t)=gamma(g(t)). Grey curves show the paths; red dots exceed 2 m/s, blue dots do not. Crosses mark targets. This animates before/after trajectories, not optimizer iterations.

### 1 agents

![Motion](motion_1.gif)

[MP4](motion_1.mp4)

![Speed](speed_1.png)

### 100 agents

![Motion](motion_100.gif)

[MP4](motion_100.mp4)

![Speed](speed_100.png)

Reproduce:

```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python mathnew/tests/compare_speed_newton_cpp.py
```
