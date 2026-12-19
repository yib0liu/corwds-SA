"""Compare N, N_s, N_ss, N_sss together in four CPU float64 backends.

New Python and production C++ each use four public calls, returning four (Q, 7)
arrays. Legacy Python uses Bspline.basis_ders(s, 3), returning (4, Q, 7).
Legacy C++ uses a benchmark-only batch binding around unchanged math/cpp/bspline.cpp,
returning (4, Q, 7). The binding copies each sample's rows into that layout.

Timings include public-call validation, Python/C++ boundary overhead, all kernel
allocations, and fresh output allocations/copies. They exclude compilation, object
construction, knot construction, input conversion, output stacking/conversion,
and SciPy correctness checks. Legacy C++ builds knots inside each call. These are caller-visible timings, not isolated
kernel timings: the new C++ API crosses the boundary four times, the legacy once.
Run in the py39 environment after building mathnew/cpp/setup.py build_ext --inplace.
"""

import argparse
from datetime import datetime, timezone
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

import numpy as np
import pybind11
import scipy
from scipy.interpolate import BSpline
import torch
from torch.utils.benchmark import Timer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mathnew import _cpp
from mathnew.src import bspline as new_python

legacy_spec = importlib.util.spec_from_file_location("legacy_bspline", ROOT / "math" / "bspline.py")
legacy_module = importlib.util.module_from_spec(legacy_spec)
legacy_spec.loader.exec_module(legacy_module)


def check_backends(samples, reference, legacy_python, legacy_cpp, n, k):
    tensor = torch.from_numpy(samples)
    actual = {
        "new_python": np.stack([
            value.numpy() for value in (
                new_python.basis(tensor, n=n, k=k), new_python.basis_s(tensor, n=n, k=k),
                new_python.basis_ss(tensor, n=n, k=k), new_python.basis_sss(tensor, n=n, k=k),
            )
        ]),
        "new_cpp": np.stack((
            _cpp.bspline.basis(samples, n=n, k=k), _cpp.bspline.basis_s(samples, n=n, k=k),
            _cpp.bspline.basis_ss(samples, n=n, k=k), _cpp.bspline.basis_sss(samples, n=n, k=k),
        )),
        "legacy_python": legacy_python.basis_ders(tensor, max_deriv=3).numpy(),
        "legacy_cpp": legacy_cpp.basis_ders(samples,n,k),
    }
    expected = np.stack([reference(samples, nu=order) for order in range(4)])
    errors = {}
    for name, values in actual.items():
        np.testing.assert_allclose(values, expected, atol=1e-10, rtol=1e-11, err_msg=name)
        difference = np.abs(values - expected)
        errors[name] = {
            "max_abs": float(difference.max()),
            "max_abs_by_derivative": difference.max(axis=(1, 2)).tolist(),
            "max_scaled": float((difference / (1 + np.abs(expected))).max()),
        }
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", nargs="+", type=int, default=[1, 32, 256])
    parser.add_argument("--min-run-time", type=float, default=.4)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--n", type=int, default=7)
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()
    n,k = args.n,args.k
    assert all(count > 0 for count in args.samples), f"Expected positive sample counts, got {args.samples}"
    assert args.min_run_time > 0, f"Expected min-run-time > 0, got {args.min_run_time}"
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    legacy_dir = ROOT / "math" / "cpp"
    adapter = Path(__file__).with_name("bspline_cpp_bench.cpp")
    source_paths = [
        adapter, legacy_dir / "bspline.cpp", legacy_dir / "bspline.h",
        ROOT / "math" / "bspline.py", ROOT / "mathnew" / "src" / "bspline.py",
        ROOT / "mathnew" / "cpp" / "bspline.cpp",
        ROOT / "mathnew" / "cpp" / "bspline.h",
        ROOT / "mathnew" / "cpp" / "bindings.cpp",
    ]
    source_hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths
    }
    fingerprint = hashlib.sha256(
        (json.dumps(source_hashes, sort_keys=True) + sys.version + pybind11.__version__).encode()
    ).hexdigest()
    build_dir = Path(tempfile.gettempdir()) / ("mathnew_basis_bench_" + fingerprint[:16])
    build_dir.mkdir(exist_ok=True)
    library = build_dir / ("_bspline_cpp_bench" + sysconfig.get_config_var("EXT_SUFFIX"))
    command = [
        os.environ.get("CXX", "c++"), "-O3", "-shared", "-std=c++17", "-fPIC",
        "-I" + pybind11.get_include(), "-I" + sysconfig.get_path("include"),
        "-I" + str(legacy_dir), str(adapter), str(legacy_dir / "bspline.cpp"),
        "-o", str(library),
    ]
    print(f"Compiling unchanged legacy basis kernel to {library} (outside timing)...", flush=True)
    subprocess.run(command, check=True)
    spec = importlib.util.spec_from_file_location("_bspline_cpp_bench", library)
    legacy_cpp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy_cpp)

    legacy_python = legacy_module.Bspline(k=k, n=n)
    reference = BSpline(new_python.knots(n=n, k=k), np.eye(n), k-1, extrapolate=False)
    cpu_model = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    report = {
        "date": datetime.now(timezone.utc).isoformat(),
        "cpu": cpu_model, "platform": platform.platform(), "python": sys.version,
        "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
        "dtype": "float64", "device": "cpu", "threads": 1, "grad_enabled": False,
        "n": n, "k": k, "samples": args.samples, "min_run_time_seconds": args.min_run_time,
        "compiler_command": command, "source_sha256": source_hashes,
        "production_cpp_library": str(Path(_cpp.__file__).resolve()),
        "production_cpp_sha256": hashlib.sha256(Path(_cpp.__file__).read_bytes()).hexdigest(),
        "operation": "N, N_s, N_ss, N_sss together for configured B-spline basis functions",
        "sample_rule": "[0.43] for Q=1; linspace(0,1,Q) otherwise; all inputs contiguous",
        "timing_scope": {
            "included": "native public calls, validation/clamping, boundary overhead, kernel allocations, output allocations/copies",
            "excluded": "compilation, object setup, input conversions, output stacking/conversions, SciPy checks",
            "new_python": "four public functions; tuple of four (Q,n) tensors; input validation in each call",
            "new_cpp": "production mathnew._cpp.bspline; four boundary crossings; tuple of four (Q,n) arrays",
            "legacy_python": "one public Bspline.basis_ders(s,3); one (4,Q,n) tensor; native clamping",
            "legacy_cpp": "benchmark-only single batch binding; unchanged math/cpp/bspline.cpp; one (4,Q,n) array with per-sample row copies; native clamping",
        },
        "reference": "SciPy BSpline with identity controls; right side at interior knots, left at 1",
        "tolerance": {"atol": 1e-10, "rtol": 1e-11},
        "correctness": [], "timings": [],
    }
    knots = np.unique(new_python.knots(n,k))
    neighbors = np.concatenate((np.nextafter(knots, -np.inf), np.nextafter(knots, np.inf)))
    checks = [
        ("endpoints", np.array([0., 1.])),
        ("interior_knots", knots[1:-1].copy()),
        ("nextafter_knots_and_endpoints", neighbors[(neighbors >= 0) & (neighbors <= 1)]),
        ("uniform_grid", np.linspace(0., 1., 257)),
    ]
    with torch.no_grad():
        for label, samples in checks:
            report["correctness"].append({
                "case": label, "samples": samples.size,
                "errors": check_backends(samples, reference, legacy_python, legacy_cpp,n,k),
            })
        print(
            f"{cpu_model}; PyTorch {torch.__version__}; CPU float64; 1 thread; no_grad.\n"
            "SciPy checks passed: endpoints, interior knots, nextafter neighbors, uniform grid.\n"
            "Caller-visible median milliseconds +/- IQR; all four derivatives together.\n"
            "New: four public calls / four output arrays; legacy: one call / (4,Q,n) output.\n"
            "Compilation, setup, conversions and output stacking excluded; fresh allocations included.\n"
            "| Samples | New Python | New C++ | Legacy Python | Legacy C++ |\n"
            "|---:|---:|---:|---:|---:|", flush=True,
        )
        for count in args.samples:
            samples = np.array([.43]) if count == 1 else np.linspace(0., 1., count)
            tensor = torch.from_numpy(samples)
            report["correctness"].append({
                "case": "timing_inputs", "samples": count,
                "errors": check_backends(samples, reference, legacy_python, legacy_cpp,n,k),
            })
            if args.check_only:
                continue
            measurements = {}
            for name, statement, scope in (
                ("new_python", "(basis(s,n,k), basis_s(s,n,k), basis_ss(s,n,k), basis_sss(s,n,k))", {
                    "basis": new_python.basis, "basis_s": new_python.basis_s,
                    "basis_ss": new_python.basis_ss, "basis_sss": new_python.basis_sss, "s": tensor,
                }),
                ("new_cpp", "(basis(s,n,k), basis_s(s,n,k), basis_ss(s,n,k), basis_sss(s,n,k))", {
                    "basis": _cpp.bspline.basis, "basis_s": _cpp.bspline.basis_s,
                    "basis_ss": _cpp.bspline.basis_ss, "basis_sss": _cpp.bspline.basis_sss, "s": samples,
                }),
                ("legacy_python", "curve.basis_ders(s, max_deriv=3)", {"curve": legacy_python, "s": tensor}),
                ("legacy_cpp", "module.basis_ders(s,n,k)", {"module": legacy_cpp, "s": samples}),
            ):
                timer = Timer(statement, globals=dict(scope,n=n,k=k), num_threads=1)
                timing = timer.blocked_autorange(min_run_time=args.min_run_time)
                # A large legacy batch may exceed the requested run time alone.
                if len(timing.raw_times) < 5:
                    timing = timer.blocked_autorange(
                        min_run_time=max(args.min_run_time, 5 * timing.median),
                    )
                measurements[name] = {
                    "median_ms": timing.median * 1000, "iqr_ms": timing.iqr * 1000,
                    "iqr_over_median": timing.iqr / timing.median,
                    "measurements": len(timing.raw_times), "calls_per_measurement": timing.number_per_run,
                }
            report["timings"].append({"samples": count, **measurements})
            cells = " | ".join(
                f"{value['median_ms']:.6f} +/- {value['iqr_ms']:.6f}"
                for value in measurements.values()
            )
            print(f"| {count} | {cells} |", flush=True)

    maxima = {
        name: max(case["errors"][name]["max_abs"] for case in report["correctness"])
        for name in ("new_python", "new_cpp", "legacy_python", "legacy_cpp")
    }
    print("Max absolute errors vs SciPy: " + ", ".join(f"{name}={error:.3e}" for name, error in maxima.items()), flush=True)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved {args.json}", flush=True)
