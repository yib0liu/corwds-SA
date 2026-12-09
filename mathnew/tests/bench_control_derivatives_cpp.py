"""Compare derivatives of the SAME sampled velocity energy in three backends.

E = sum_q w_q [softplus(beta * (max(||p_t||, eps) - vmax)) / beta]^2.
The legacy kernels are compiled unchanged from math/cpp into /tmp. This adapter
only exposes their existing energy_velocity / grad_velocity / hess_velocity.
No optimizer, initialization, compilation, or line search is timed. A derivative
call includes the forward/basis work it needs; no control-dependent graph/cache
is reused. Analytic calls currently materialize derivatives of p and p_t,
then contract the p_t block, so their timing includes those extra outputs.

Run with the py39 environment; --json saves all timings and correctness errors.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig
import tempfile

import pybind11
import torch
from torch.utils.benchmark import Timer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mathnew.src import reparam_curve


# Only an ABI adapter: every C++ derivative is evaluated by the original kernel.
CPP_ADAPTER = r"""
#include <algorithm>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "grad_hess_core.h"
namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style>;

PYBIND11_MODULE(_mathnew_legacy_velocity_bench, m) {
  m.def("energy", [](Array theta, Array times, double duration, double vmax,
                      double beta, double eps, int ng, int nd, int kg, int kd) {
    const double* x = theta.data();
    std::vector<double> cg(x, x + 2*ng), cd(x + 2*ng, x + 2*ng+nd);
    std::vector<double> t(times.data(), times.data() + times.size());
    return trajopt::energy_velocity(cg, cd, kg, ng, kd, nd, duration, t,
                                   trajopt::ReparamSpline, vmax, beta, eps);
  });
  m.def("derivative", [](Array theta, Array times, double duration, double vmax,
                          double beta, double eps, int order, int ng, int nd, int kg, int kd) {
    const double* x = theta.data();
    std::vector<double> cg(x, x + 2*ng), cd(x + 2*ng, x + 2*ng+nd);
    std::vector<double> t(times.data(), times.data() + times.size());
    auto result = order == 1
        ? trajopt::grad_velocity(cg, cd, kg, ng, kd, nd, duration, t,
                                trajopt::ReparamSpline, vmax, beta, eps)
        : trajopt::hess_velocity(cg, cd, kg, ng, kd, nd, duration, t,
                                trajopt::ReparamSpline, vmax, beta, eps);
    py::array_t<double> out(result.size());
    std::copy(result.begin(), result.end(), out.mutable_data());
    if (order == 2) out.resize({2*ng+nd, 2*ng+nd});
    return out;
  });
}
"""


def energy(theta, t, t1, vmax, beta, eps, config):
    velocity = reparam_curve.evaluate(t, theta[:2*config["n_g"]].reshape(config["n_g"],2), theta[2*config["n_g"]:],t1,**config)[1]
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    # Reproduce the legacy energy exactly; benchmark fixtures stay above eps.
    speed = torch.where(speed > eps, speed, speed.new_tensor(eps))
    penalty = torch.logaddexp(torch.zeros_like(speed), beta * (speed - vmax)) / beta
    return torch.trapezoid(penalty.square(), t)


def analytic_derivative(theta, t, t1, vmax, beta, eps, order, config):
    """Contract the explicit curve derivatives using the scalar chain rule."""
    cg, cd = theta[:2*config["n_g"]].reshape(config["n_g"],2), theta[2*config["n_g"]:]
    velocity = reparam_curve.evaluate(t,cg,cd,t1,**config)[1]
    jv = reparam_curve.jacobian(t,cg,cd,t1,**config)[1]
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    assert torch.all(speed > eps), f"Benchmark requires speed > {eps}, got {speed.min()}"
    direction = velocity / speed[:, None]
    z = beta * (speed - vmax)
    sp = torch.logaddexp(torch.zeros_like(z), z)
    sig = torch.sigmoid(z)
    e_s = 2 * sp * sig / beta
    speed_j = torch.einsum("qa,qai->qi", direction, jv)
    if order == 1:
        return torch.trapezoid(e_s[:, None] * speed_j, t, dim=0)

    hv = reparam_curve.hessian(t,cg,cd,t1,**config)[1]
    e_ss = 2 * sig.square() + 2 * sp * sig * (1 - sig)
    outer_j = speed_j[:, :, None] * speed_j[:, None, :]
    speed_h = (
        torch.einsum("qai,qaj->qij", jv, jv) - outer_j
    ) / speed[:, None, None] + torch.einsum("qa,qaij->qij", direction, hv)
    return torch.trapezoid(
        e_ss[:, None, None] * outer_j + e_s[:, None, None] * speed_h,
        t, dim=0,
    )


def fixture(samples, config, seed=0):
    x=torch.linspace(0.,5.,config["n_g"])
    cg=torch.stack((x,torch.sin(2*x)),dim=-1)
    if seed:
        cg += 0.07 * torch.randn(cg.shape, generator=torch.Generator().manual_seed(seed))
    cd = torch.linspace(.03,.96,config["n_d"])**1.1
    theta = torch.cat((cg.reshape(-1), cd))
    # Avoid domain boundaries and spatial knots for classical second derivatives.
    t = torch.linspace(.017, .983, samples) * 2.5
    return theta, t


def max_error(actual, reference):
    actual = torch.as_tensor(actual)
    error = (actual - reference).abs()
    return {
        "max_abs": float(error.max()),
        "max_scaled": float((error / (1 + reference.abs())).max()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", nargs="+", type=int, default=[16, 64, 256, 1024])
    parser.add_argument("--min-run-time", type=float, default=.4)
    parser.add_argument("--json", type=Path)
    for name,default in (("n-g",7),("n-d",7),("k-g",5),("k-d",4)):
        parser.add_argument("--"+name,type=int,default=default)
    args = parser.parse_args()
    config=dict(n_g=args.n_g,n_d=args.n_d,k_g=args.k_g,k_d=args.k_d)
    cpp_config=(args.n_g,args.n_d,args.k_g,args.k_d)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    legacy_dir = ROOT / "math" / "cpp"
    fingerprint = hashlib.sha256(CPP_ADAPTER.encode())
    for source in sorted((*legacy_dir.glob("*.cpp"), *legacy_dir.glob("*.h"))):
        fingerprint.update(source.read_bytes())
    fingerprint.update((sys.version + pybind11.__version__).encode())
    build_dir = Path(tempfile.gettempdir()) / ("mathnew_velocity_bench_" + fingerprint.hexdigest()[:16])
    build_dir.mkdir(exist_ok=True)
    adapter = build_dir / "bindings.cpp"
    adapter.write_text(CPP_ADAPTER)
    library = build_dir / ("_mathnew_legacy_velocity_bench" + sysconfig.get_config_var("EXT_SUFFIX"))
    print(f"Compiling unchanged legacy kernels to {build_dir} (outside timing)...", flush=True)
    command = [
        os.environ.get("CXX", "c++"), "-O3", "-ffast-math", "-shared", "-std=c++17", "-fPIC",
        "-I" + pybind11.get_include(), "-I" + sysconfig.get_path("include"),
        "-I" + str(legacy_dir), str(adapter), str(legacy_dir / "bspline.cpp"),
        str(legacy_dir / "grid_sdf.cpp"), str(legacy_dir / "grad_hess_core.cpp"),
        "-o", str(library),
    ]
    subprocess.run(command, check=True)
    spec = importlib.util.spec_from_file_location("_mathnew_legacy_velocity_bench", library)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)

    cpu_model = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    report = {
        "date": "2026-12-08", "cpu": cpu_model, "platform": platform.platform(),
        "torch": torch.__version__, "dtype": "float64", "threads": 1, "configuration": config,
        "cpp_flags": "-O3 -ffast-math -std=c++17", "source_sha256": fingerprint.hexdigest(),
        "new_source_sha256": {
            name: hashlib.sha256((ROOT / "mathnew" / "src" / name).read_bytes()).hexdigest()
            for name in ("bspline.py", "reparam_curve.py")
        },
        "objective": "trapz((softplus(beta*(max(norm(p_t),eps)-vmax))/beta)^2, t)",
        "t1": 2.5, "vmax": 1.3, "beta": 4.0, "eps": 1e-12,
        "timing_scope": "derivative call including required forward evaluation; no cached graph, build, optimizer or initialization",
        "analytic_scope": "evaluate + all-output curve Jacobians; Hessian also computes all-output curve Hessians; contract velocity block",
        "autograd_hessian": "torch.autograd.functional.hessian(vectorize=True)",
        "correctness": [], "timings": [],
    }
    print(
        f"{cpu_model}; PyTorch {torch.__version__}; CPU float64; 1 thread.\n"
        "Identical scalar velocity energy; gradient (D), Hessian (D,D), D=2*n_g+n_d.\n"
        "Median milliseconds per derivative call; analytic also computes unused position derivative blocks.\n"
        "| Samples | Derivative | Analytic | Autograd | Legacy C++ | AD/C++ | Max IQR/median |\n"
        "|---:|---|---:|---:|---:|---:|---:|", flush=True,
    )
    for samples in args.samples:
        theta, t = fixture(samples,config)
        objective = lambda x: energy(x,t,2.5,1.3,4.0,1e-12,config)
        theta_numpy, t_numpy = theta.numpy(), t.numpy()
        for seed in (0, 1, 2):
            check_theta, _ = fixture(samples,config,seed)
            expected_energy = objective(check_theta)
            cpp_energy = legacy.energy(check_theta.numpy(),t_numpy,2.5,1.3,4.0,1e-12,*cpp_config)
            torch.testing.assert_close(torch.tensor(cpp_energy), expected_energy, atol=2e-10, rtol=2e-10)
            for order in (1, 2):
                ad = (
                    torch.autograd.functional.jacobian(objective, check_theta)
                    if order == 1 else torch.autograd.functional.hessian(objective, check_theta, vectorize=True)
                )
                cpp = legacy.derivative(check_theta.numpy(), t_numpy, 2.5, 1.3, 4.0, 1e-12,order,*cpp_config)
                with torch.no_grad():
                    analytic = analytic_derivative(check_theta,t,2.5,1.3,4.0,1e-12,order,config)
                torch.testing.assert_close(analytic, ad, atol=2e-8, rtol=2e-9)
                torch.testing.assert_close(torch.from_numpy(cpp), ad, atol=2e-8, rtol=2e-9)
                report["correctness"].append({
                    "samples": samples, "seed": seed, "order": order,
                    "energy_abs_error": float(abs(cpp_energy - expected_energy)),
                    "analytic_vs_autograd": max_error(analytic, ad),
                    "cpp_vs_autograd": max_error(cpp, ad),
                })

        for order in (1, 2):
            def analytic_call():
                with torch.no_grad():
                    return analytic_derivative(theta,t,2.5,1.3,4.0,1e-12,order,config)

            if order == 1:
                autograd_call = lambda: torch.autograd.functional.jacobian(objective, theta)
            else:
                autograd_call = lambda: torch.autograd.functional.hessian(objective, theta, vectorize=True)
            cpp_call = lambda: legacy.derivative(theta_numpy, t_numpy, 2.5, 1.3, 4.0, 1e-12,order,*cpp_config)
            measurements = {}
            for name, call in (("analytic", analytic_call), ("autograd", autograd_call), ("legacy_cpp", cpp_call)):
                timing = Timer("call()", globals={"call": call}, num_threads=1).blocked_autorange(min_run_time=args.min_run_time)
                measurements[name] = {"median_ms": timing.median * 1000, "iqr_ms": timing.iqr * 1000}
            report["timings"].append({"samples": samples, "order": order, **measurements})
            a, d, c = (measurements[key]["median_ms"] for key in ("analytic", "autograd", "legacy_cpp"))
            relative_iqr = max(item["iqr_ms"] / item["median_ms"] for item in measurements.values())
            print(f"| {samples} | {'gradient' if order == 1 else 'Hessian'} | {a:.4f} | {d:.4f} | {c:.4f} | {d/c:.1f} | {relative_iqr:.1%} |", flush=True)

    for order in (1, 2):
        items = [item for item in report["correctness"] if item["order"] == order]
        print(
            f"Order {order} maximum absolute error over {len(items)} comparisons: "
            f"analytic/autograd={max(item['analytic_vs_autograd']['max_abs'] for item in items):.3e}, "
            f"C++/autograd={max(item['cpp_vs_autograd']['max_abs'] for item in items):.3e}", flush=True,
        )
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved {args.json}", flush=True)
