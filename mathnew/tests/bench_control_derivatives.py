"""Compare reparameterized curve values and control derivatives, without energy.

All backends return (p, p_t), or their full Jacobians/Hessians with
respect to the same configured controls. The legacy baseline calls math/bspline.py's
public basis_ders API and combines its values by the time chain rule. Its
complete curve Jacobian/Hessian comes from AD: the legacy trajectory module
does not expose those complete derivatives. With --comparison cpp, the C++
baseline uses unchanged math/cpp/bspline.cpp plus a benchmark-only analytic
chain-rule assembly. It is not an existing complete legacy curve interface.
--comparison all adds the production mathnew._cpp backend and both legacy
backends. New autograd remains an independent derivative reference.

Timing includes t -> s = g(t) and the forward/basis work each call needs.
Python reuses fixed knots; the legacy C++ adapter constructs its knot vector
in each timed call. New C++ has fixed polynomial coefficients.
Native output allocations are timed; conversion to a common comparison layout
is outside timing. Setup, correctness checks, and compilation are outside timing.
No graph or control-dependent basis cache is reused. AD is benchmark-only.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

import pybind11
import torch
from scipy.interpolate import BSpline
from torch.utils.benchmark import Timer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mathnew.src import reparam_curve

sys.path.insert(0, str(ROOT / "math"))
from trajectory import Bspline
sys.path.pop(0)


def legacy_values(theta, t, t1, temporal, spatial):
    """Shared public basis calls avoid repeated evaluation in separate methods."""
    s, s_t = temporal.basis_ders(t / t1, 1) @ theta[2*spatial.n:]
    s_t = s_t / t1
    gamma, gamma_s = spatial.basis_ders(s, 1) @ theta[:2*spatial.n].reshape(spatial.n, 2)
    return torch.stack((
        gamma,
        gamma_s * s_t[:, None],
    ), dim=1)


def check_values(theta, t, t1, temporal, spatial):
    """Check the benchmark composition against independent and legacy APIs."""
    old = legacy_values(theta, t, t1, temporal, spatial)
    new = torch.stack(reparam_curve.evaluate(
        t, theta[:2*spatial.n].reshape(spatial.n, 2), theta[2*spatial.n:], t1, n_g=spatial.n,n_d=temporal.n,k_g=spatial.k,k_d=temporal.k,
    ), dim=1)
    geometry = BSpline(spatial.knots.numpy(), theta[:2*spatial.n].reshape(spatial.n, 2).numpy(), spatial.k-1)
    progress = BSpline(temporal.knots.numpy(), theta[2*spatial.n:].numpy(), temporal.k-1)
    s = progress(t.numpy() / t1)
    s_t = progress.derivative()(t.numpy() / t1) / t1
    scipy = torch.stack(tuple(torch.from_numpy(value) for value in (
        geometry(s),
        geometry.derivative()(s) * s_t[:, None],
    )), dim=1)
    for actual in (old, new):
        torch.testing.assert_close(actual, scipy, atol=2e-10, rtol=2e-10)
    return {
        "legacy_vs_scipy_max_abs": (old - scipy).abs().max().item(),
        "new_vs_scipy_max_abs": (new - scipy).abs().max().item(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", nargs="+", type=int, default=[1, 32, 256])
    parser.add_argument("--min-run-time", type=float, default=.6)
    parser.add_argument("--comparison", choices=("python", "cpp", "all"), default="python")
    parser.add_argument("--json", type=Path)
    for name, default in (("n-g",7),("n-d",7),("k-g",5),("k-d",4)):
        parser.add_argument("--"+name,type=int,default=default)
    args = parser.parse_args()
    ng,nd,kg,kd = args.n_g,args.n_d,args.k_g,args.k_d
    config = dict(n_g=ng,n_d=nd,k_g=kg,k_d=kd)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    x = torch.linspace(0.,5.,ng)
    cg = torch.stack((x,torch.sin(2*x)),dim=-1)
    cd = torch.linspace(.03,.96,nd)**1.1
    theta = torch.cat((cg.flatten(), cd))
    temporal, spatial = Bspline(k=kd,n=nd), Bspline(k=kg,n=ng)
    assert Path(sys.modules[Bspline.__module__].__file__).resolve() == ROOT / "math/bspline.py"
    cpu = next(line.split(":", 1)[1].strip()
               for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    report = {
        "date": datetime.now(timezone.utc).isoformat(), "cpu": cpu, "torch": torch.__version__,
        "dtype": "float64", "threads": 1, "controls": 2*ng+nd, "configuration": config,
        "outputs": "(p, dp/dt), followed by control axes for derivatives",
        "control_order": "P0x,P0y,...,P_last_x,P_last_y,d0,...,d_last",
        "timing_scope": "complete call from t, controls, t1; includes time map and basis; excludes energy, setup and reused graph/cache",
        "output_layout": "native outputs timed; new formulas return tuple(p,pt), legacy/AD return stacked samples,2,2,...; comparison stacking/conversion excluded",
        "legacy_scope": "unchanged Python public basis_ders + benchmark chain rule; full control derivatives use AD, not a pre-existing legacy analytic Hessian",
        "ad_method": "forward mode Jacobian; forward-over-forward Hessian for legacy Python derivatives and the separate new_autograd reference; new_formula/new_cpp/legacy_cpp use analytic derivatives",
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                ROOT / "mathnew/src/bspline.py", ROOT / "mathnew/src/reparam_curve.py",
                ROOT / "math/bspline.py", ROOT / "math/trajectory.py", Path(__file__).resolve(),
            )
        },
        "correctness": [],
        "results": [],
    }
    if args.comparison in ("cpp", "all"):
        adapter = Path(__file__).with_name("reparam_curve_cpp_bench.cpp")
        legacy_dir = ROOT / "math/cpp"
        sources = (adapter, legacy_dir / "bspline.cpp", legacy_dir / "bspline.h")
        for path in sources:
            report["source_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        build_dir = Path(tempfile.mkdtemp(prefix="mathnew_curve_cpp_"))
        library = build_dir / ("_reparam_curve_cpp_bench" + sysconfig.get_config_var("EXT_SUFFIX"))
        print(f"Compiling legacy basis + benchmark chain rules in {build_dir} (outside timing)", flush=True)
        subprocess.run([
            os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-shared", "-fPIC",
            "-I" + pybind11.get_include(), "-I" + sysconfig.get_path("include"),
            "-I" + str(legacy_dir), str(adapter), str(legacy_dir / "bspline.cpp"),
            "-o", str(library),
        ], check=True)
        spec = importlib.util.spec_from_file_location("_reparam_curve_cpp_bench", library)
        cpp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cpp)
        theta_numpy = theta.numpy()
        report["cpp_scope"] = "unchanged legacy C++ basis_ders + benchmark-only analytic assembly of full curve outputs/J/H; no energy; not an existing complete legacy curve API"
        report["cpp_flags"] = "-O3 -std=c++17 (no fast-math)"
        report["cpp_input_conversion"] = "contiguous float64 NumPy views prepared outside timing; native output allocation included; NumPy-to-Torch view and comparison stacking excluded"
        report["cpp_compiler"] = os.environ.get("CXX", "c++")
    if args.comparison == "all":
        from mathnew import _cpp as new_cpp_module
        new_cpp = new_cpp_module.reparam_curve
        cg_numpy, cd_numpy = cg.numpy(), cd.numpy()
        for path in (ROOT / "mathnew/cpp").glob("*"):
            if path.suffix in (".cpp", ".h", ".py"):
                report["source_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        report["new_cpp_library"] = new_cpp_module.__file__
        report["new_cpp_binary_sha256"] = hashlib.sha256(Path(new_cpp_module.__file__).read_bytes()).hexdigest()
    # Endpoint/knot/stopping checks are value checks: higher control derivatives
    # at spatial knots can be one-sided, so derivative timing uses interior data.
    for name, controls in (
        ("nonlinear", cd),
        ("linear_parameter", torch.stack([temporal.knots[j+1:j+kd].mean() for j in range(nd)])),
        ("terminal_stop", torch.cat((torch.linspace(0.,.7,nd-kd),torch.ones(kd)))),
        ("stationary", torch.full((nd,), .5)),
    ):
        times = torch.linspace(0, 2.5, 17)
        check = check_values(torch.cat((cg.flatten(), controls)), times, 2.5, temporal, spatial)
        if args.comparison in ("cpp", "all"):
            actual = torch.from_numpy(cpp.curve(torch.cat((cg.flatten(), controls)).numpy(), times.numpy(), 2.5, 0,ng,nd,kg,kd))
            expected = torch.stack(reparam_curve.evaluate(times,cg,controls,2.5,**config), dim=1)
            torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)
            check["cpp_vs_new_max_abs"] = (actual - expected).abs().max().item()
        if args.comparison == "all":
            actual = torch.stack(tuple(torch.from_numpy(value) for value in new_cpp.evaluate(
                times.numpy(), cg_numpy, controls.numpy(),2.5,**config,
            )), dim=1)
            torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)
            check["new_cpp_vs_new_python_max_abs"] = (actual - expected).abs().max().item()
        report["correctness"].append({"fixture": name, **check})
    print(
        f"{cpu}; PyTorch {torch.__version__}; CPU float64; 1 thread.\n"
        "Same full outputs: position, velocity; no energy.\n"
        f"Comparison: {args.comparison}; legacy Python J/H use AD, C++ uses benchmark chain rules.\n"
        "| Samples | Derivative | Method | Median ms | IQR ms | Max abs error |\n"
        "|---:|---|---|---:|---:|---:|", flush=True,
    )
    for samples in args.samples:
        t = 2.5 * (torch.arange(samples) + .37) / samples
        t_numpy = t.numpy()

        def values(x):
            return torch.stack(reparam_curve.evaluate(
                t, x[:2*ng].reshape(ng,2),x[2*ng:],2.5,**config,
            ), dim=1)

        def old_values(x):
            return legacy_values(x, t, 2.5, temporal, spatial)

        check = check_values(theta, t, 2.5, temporal, spatial)
        s = reparam_curve.spatial_parameter(t,cd,2.5,n_d=nd,k_d=kd)[0]
        interior = spatial.knots[kg:-kg]
        margin = (s[:,None]-interior).abs().min().item() if interior.numel() else 1.
        assert margin > 1e-8, f"Control Hessian samples too close to a spatial knot: {margin}"
        check["minimum_spatial_knot_distance"] = margin
        report["correctness"].append({"samples": samples, **check})

        for order, analytic_function in enumerate((
            reparam_curve.evaluate, reparam_curve.jacobian, reparam_curve.hessian,
        )):
            def analytic():
                with torch.no_grad():
                    return analytic_function(t,cg,cd,2.5,**config)

            methods = {"new_formula": analytic}
            if order == 0:
                def old_forward():
                    with torch.no_grad():
                        return old_values(theta)
                if args.comparison in ("python", "all"):
                    methods["legacy_python_basis_chain"] = old_forward
                reference = old_forward()
                ad_functions = {}
            elif order == 1:
                ad_functions = {
                    "new_autograd": torch.func.jacfwd(values),
                }
                if args.comparison in ("python", "all"):
                    ad_functions["legacy_autograd"] = torch.func.jacfwd(old_values)
            else:
                ad_functions = {
                    "new_autograd": torch.func.jacfwd(torch.func.jacfwd(values)),
                }
                if args.comparison in ("python", "all"):
                    ad_functions["legacy_autograd"] = torch.func.jacfwd(torch.func.jacfwd(old_values))
            methods.update({name: (lambda function=function: function(theta))
                            for name, function in ad_functions.items()})
            if args.comparison in ("cpp", "all"):
                methods["legacy_cpp_basis_chain"] = lambda: cpp.curve(theta_numpy, t_numpy,2.5,order,ng,nd,kg,kd)
            if args.comparison == "all":
                cpp_function = (new_cpp.evaluate, new_cpp.jacobian, new_cpp.hessian)[order]
                methods["new_cpp_formula"] = lambda: cpp_function(t_numpy, cg_numpy, cd_numpy,2.5,**config)

            if order:
                reference = methods["new_autograd"]()
            formula_reference = torch.stack(analytic(), dim=1)
            for name, call in methods.items():
                actual = call()
                if name == "new_formula":
                    actual = torch.stack(actual, dim=1)
                elif name == "new_cpp_formula":
                    actual = torch.stack(tuple(torch.from_numpy(value) for value in actual), dim=1)
                elif name == "legacy_cpp_basis_chain":
                    actual = torch.from_numpy(actual)
                torch.testing.assert_close(actual, reference, atol=2e-8, rtol=2e-9)
                error = (actual - reference).abs()
                timer = Timer("call()", globals={"call": call}, num_threads=1)
                timing = timer.blocked_autorange(
                    min_run_time=args.min_run_time,
                )
                if len(timing.raw_times) < 3:
                    timing = timer.blocked_autorange(min_run_time=max(args.min_run_time, 4 * timing.median))
                row = {
                    "samples": samples, "order": order, "method": name,
                    "shape": list(actual.shape), "median_ms": timing.median * 1000,
                    "iqr_ms": timing.iqr * 1000, "max_abs_error": error.max().item(),
                    "max_scaled_error": (error / (1 + reference.abs())).max().item(),
                    "max_abs_vs_formula": (actual - formula_reference).abs().max().item(),
                }
                report["results"].append(row)
                print(
                    f"| {samples} | {('Evaluate', 'Jacobian', 'Hessian')[order]} | {name} "
                    f"| {row['median_ms']:.4f} | {row['iqr_ms']:.4f} | {row['max_abs_error']:.3e} |",
                    flush=True,
                )
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved {args.json}", flush=True)
