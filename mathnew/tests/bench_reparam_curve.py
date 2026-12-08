"""CPU forward timings for (p, p_t, p_tt) with precomputed (s, s_t, s_tt).

Compare the new evaluator with two unchanged legacy public API paths:
three SpatialCurve methods, and one shared basis_ders(s, 2) call.
Sampling, object construction, temporal spline evaluation, and backward are excluded.
This measures composition with supplied parameters; default evaluate also computes s(t).
"""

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
    s, s_t, s_tt = s_values
    p = curve.gamma(s)
    gamma_s = curve.gamma_s(s)
    p_t = gamma_s * s_t.unsqueeze(-1)
    p_tt = (
        curve.gamma_ss(s) * s_t.unsqueeze(-1).square()
        + gamma_s * s_tt.unsqueeze(-1)
    )
    return p, p_t, p_tt


def legacy_shared(curve, s_values):
    s, s_t, s_tt = s_values
    p, gamma_s, gamma_ss = curve.basis_ders(s, max_deriv=2) @ curve.cg
    p_t = gamma_s * s_t.unsqueeze(-1)
    p_tt = gamma_ss * s_t.unsqueeze(-1).square() + gamma_s * s_tt.unsqueeze(-1)
    return p, p_t, p_tt


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    cg = torch.tensor([
        [0.0, 0.0], [0.7, 1.3], [1.4, -0.4], [2.2, 1.8],
        [3.1, 0.5], [4.0, -0.8], [5.0, 0.9],
    ])
    cd = torch.linspace(0, 1, 7)
    t1 = 2.5
    curve = SpatialCurve(cg, k=4, n=7)
    print(
        f"PyTorch {torch.__version__}; CPU; float64; 1 thread; no_grad.\n"
        "Median milliseconds per call; each call returns position, velocity, acceleration.\n"
        "| Samples | New | Old separate | Old shared | Old shared / new | Max IQR/median |\n"
        "|---|---:|---:|---:|---:|---:|",
        flush=True,
    )

    with torch.no_grad():
        for label, shape in (
            ("scalar", ()), ("batch 1", (1,)), ("batch 32", (32,)),
            ("batch 256", (256,)), ("batch 1024", (1024,)),
        ):
            t = (
                torch.full(shape, 0.43*t1)
                if label in ("scalar", "batch 1")
                else torch.linspace(0, t1, shape[0])
            )
            s_values = (
                0.1 + 0.8*(t/t1).square(),
                1.6*t/t1**2,
                torch.full_like(t, 1.6/t1**2),
            )
            expected = legacy_shared(curve, s_values)
            for actual in (
                reparam_curve.evaluate(t, cg, cd, t1, s_values=s_values),
                legacy_separate(curve, s_values),
            ):
                for value, reference in zip(actual, expected):
                    torch.testing.assert_close(value, reference, rtol=1e-11, atol=1e-10)

            measurements = []
            for statement in (
                "reparam_curve.evaluate(t, cg, cd, t1, s_values=s_values)",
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
