"""CPU forward timings for (p, p_t) with precomputed (s, s_t).

Compare the new evaluator with two unchanged legacy public API paths:
two SpatialCurve methods, and one shared basis_ders(s, 1) call.
Sampling, object construction, temporal spline evaluation, and backward are excluded.
This measures composition with supplied parameters; default evaluate also computes s(t).
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.benchmark import Timer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mathnew.src import reparam_curve

sys.path.insert(0, str(ROOT / "math"))
from trajectory import SpatialCurve
sys.path.pop(0)


def legacy_separate(curve, s_values):
    s, s_t = s_values
    p = curve.gamma(s)
    gamma_s = curve.gamma_s(s)
    p_t = gamma_s * s_t.unsqueeze(-1)
    return p, p_t


def legacy_shared(curve, s_values):
    s, s_t = s_values
    p, gamma_s = curve.basis_ders(s, max_deriv=1) @ curve.cg
    p_t = gamma_s * s_t.unsqueeze(-1)
    return p, p_t


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name,default in (("n-g",7),("n-d",7),("k-g",5),("k-d",4)):
        parser.add_argument("--"+name,type=int,default=default)
    parser.add_argument("--samples",nargs="+",type=int,default=[1,32,256,1024])
    args=parser.parse_args()
    config=dict(n_g=args.n_g,n_d=args.n_d,k_g=args.k_g,k_d=args.k_d)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    x=torch.linspace(0.,5.,args.n_g)
    cg=torch.stack((x,torch.sin(2*x)),dim=-1)
    cd=torch.linspace(0.,1.,args.n_d)
    t1 = 2.5
    curve = SpatialCurve(cg,k=args.k_g,n=args.n_g)
    print(
        f"PyTorch {torch.__version__}; CPU; float64; 1 thread; no_grad.\n"
        "Median milliseconds per call; each call returns position, velocity.\n"
        "| Samples | New | Old separate | Old shared | Old shared / new | Max IQR/median |\n"
        "|---|---:|---:|---:|---:|---:|",
        flush=True,
    )

    with torch.no_grad():
        for label, shape in [("scalar",())]+[(f"batch {n}",(n,)) for n in args.samples]:
            t = (
                torch.full(shape, 0.43*t1)
                if label in ("scalar", "batch 1")
                else torch.linspace(0, t1, shape[0])
            )
            s_values = (
                0.1 + 0.8*(t/t1).square(),
                1.6*t/t1**2,
            )
            expected = legacy_shared(curve, s_values)
            for actual in (
                reparam_curve.evaluate(t, cg, cd, t1, s_values=s_values,**config),
                legacy_separate(curve, s_values),
            ):
                for value, reference in zip(actual, expected):
                    torch.testing.assert_close(value, reference, rtol=1e-11, atol=1e-10)

            measurements = []
            for statement in (
                "reparam_curve.evaluate(t, cg, cd, t1, s_values=s_values,**config)",
                "legacy_separate(curve, s_values)",
                "legacy_shared(curve, s_values)",
            ):
                timer = Timer(stmt=statement, globals=globals(), num_threads=1)
                measurement = timer.blocked_autorange(min_run_time=0.4)
                if len(measurement.raw_times) < 3 or measurement.iqr > 0.15*measurement.median:
                    measurement = timer.blocked_autorange(
                        min_run_time=max(1.5, 4*measurement.median),
                    )
                measurements.append(measurement)

            new, separate, shared = measurements
            print(
                f"| {label} | {new.median*1e3:.4f} | {separate.median*1e3:.4f} "
                f"| {shared.median*1e3:.4f} | {shared.median/new.median:.2f}x "
                f"| {max(m.iqr/m.median for m in measurements):.1%} |",
                flush=True,
            )
