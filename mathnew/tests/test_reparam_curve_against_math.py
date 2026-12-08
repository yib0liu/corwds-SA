"""Compare the direct time-to-parameter map with math/trajectory.py.

Both implementations use s(t) = sum_j N_j(t / t1) d_j.
Check the default mapping and the optional supplied-parameter path.
Position and velocity use legacy public methods; acceleration is obtained
by differentiating the legacy velocity with respect to physical time.
"""

import sys
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mathnew.src import reparam_curve

# The legacy module imports its sibling bspline using an absolute import.
sys.path.insert(0, str(ROOT / "math"))
import trajectory as original
sys.path.pop(0)


class TestReparamCurveAgainstMath(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        # Legacy constructors create knots using the default dtype.
        torch.set_default_dtype(torch.float64)
        self.cg = torch.tensor([
            [0.0, 0.0], [0.7, 1.3], [1.4, -0.4], [2.2, 1.8],
            [3.1, 0.5], [4.0, -0.8], [5.0, 0.9],
        ])
        self.assertEqual(
            Path(original.__file__).resolve(), ROOT / "math" / "trajectory.py",
        )
        self.assertEqual(
            Path(sys.modules[original.Bspline.__module__].__file__).resolve(),
            ROOT / "math" / "bspline.py",
        )

    def compare(self, cd, duration, times, *, supplied_parameters=False):
        reference = original.make_trajectory(self.cg, cd, duration, k=4)
        t = times.clone().requires_grad_(True)
        s = reference.x(t)
        s_t = reference.temporal.x_dot(t)
        s_tt = torch.autograd.grad(s_t.sum(), t, retain_graph=True)[0]

        if supplied_parameters:
            actual = reparam_curve.evaluate(
                t, self.cg, cd, duration, s_values=(s, s_t, s_tt),
            )
        else:
            actual_parameters = reparam_curve.spatial_parameter(t, cd, duration)
            for name, value, target in zip(
                ("s", "s_t", "s_tt"), actual_parameters, (s, s_t, s_tt),
            ):
                with self.subTest(output=name, duration=duration, shape=t.shape):
                    torch.testing.assert_close(value, target, rtol=1e-11, atol=1e-10)
            actual = reparam_curve.evaluate(t, self.cg, cd, duration)
        expected_p = reference.p(t)
        expected_p_t = reference.p_dot(t)
        expected_p_tt = torch.stack([
            torch.autograd.grad(
                expected_p_t[..., axis].sum(), t, retain_graph=True,
            )[0]
            for axis in range(2)
        ], dim=-1)

        expected = (expected_p, expected_p_t, expected_p_tt)
        errors = []
        for name, value, target in zip(("p", "p_t", "p_tt"), actual, expected):
            with self.subTest(output=name, duration=duration, shape=t.shape):
                torch.testing.assert_close(value, target, rtol=1e-11, atol=1e-10)
            errors.append((value - target).abs().max().item())
        print(
            f"\n{self._testMethodName}: {t.numel()} samples, T={duration:g}, "
            f"max errors p={errors[0]:.3e}, "
            f"p_t={errors[1]:.3e}, p_tt={errors[2]:.3e}"
        )
        return actual

    def test_linear_parameter_at_knots_and_neighbours(self):
        duration = 2.5
        cd = torch.tensor([0, 1/12, 1/4, 1/2, 3/4, 11/12, 1])
        knots = torch.tensor([0.25, 0.5, 0.75])
        samples = torch.unique(torch.cat([
            torch.linspace(0, 1, 513), knots - 1e-8, knots + 1e-8,
        ]))
        self.compare(cd, duration, duration * samples)

    def test_nonlinear_parameter_with_endpoint_stops(self):
        cd = torch.tensor([0.0, 0.0, 0.1, 0.35, 0.7, 1.0, 1.0])
        for duration in (2.5, 7.0):
            p, p_t, _ = self.compare(
                cd, duration, duration * torch.linspace(0, 1, 513),
            )
            torch.testing.assert_close(p[[0, -1]], self.cg[[0, -1]])
            torch.testing.assert_close(
                p_t[[0, -1]], torch.zeros(2, 2), rtol=0, atol=1e-11,
            )

    def test_stationary_interval_at_spatial_knot(self):
        duration = 3.0
        cd = torch.tensor([0.0, 0.5, 0.5, 0.5, 0.5, 0.8, 1.0])
        times = duration * torch.linspace(0, 1, 513)
        p, p_t, p_tt = self.compare(cd, duration, times)
        stationary = (times >= duration/4) & (times <= duration/2)
        torch.testing.assert_close(
            p[stationary], p[stationary][0].expand_as(p[stationary]),
            rtol=0, atol=1e-11,
        )
        for derivative in (p_t, p_tt):
            torch.testing.assert_close(
                derivative[stationary], torch.zeros_like(derivative[stationary]),
                rtol=0, atol=1e-11,
            )

    def test_stationary_target_interval(self):
        duration = 2.5
        cd = torch.tensor([0.0, 0.0, 0.25, 1.0, 1.0, 1.0, 1.0])
        times = duration * torch.linspace(0, 1, 513)
        p, p_t, p_tt = self.compare(cd, duration, times)
        stationary = times >= 3*duration/4
        torch.testing.assert_close(
            p[stationary], self.cg[-1].expand_as(p[stationary]),
            rtol=0, atol=1e-11,
        )
        for derivative in (p_t, p_tt):
            torch.testing.assert_close(
                derivative[stationary], torch.zeros_like(derivative[stationary]),
                rtol=0, atol=1e-11,
            )

    def test_scalar_and_noncontiguous_samples(self):
        duration = 7.0
        cd = torch.tensor([0.0, 0.0, 0.1, 0.35, 0.7, 1.0, 1.0])
        for times in (
            torch.tensor(0.42 * duration),
            duration * torch.linspace(0, 1, 12).reshape(3, 4).T,
        ):
            actual = self.compare(cd, duration, times)
            for value in actual:
                self.assertEqual(value.shape, times.shape + (2,))

    def test_constant_parameter_at_endpoints_and_spatial_knot(self):
        duration = 2.5
        times = duration * torch.linspace(0, 1, 65)
        for parameter in (0.0, 0.5, 1.0):
            with self.subTest(parameter=parameter):
                cd = torch.full((7,), parameter)
                p, p_t, p_tt = self.compare(cd, duration, times)
                torch.testing.assert_close(p, p[0].expand_as(p), rtol=0, atol=1e-11)
                for derivative in (p_t, p_tt):
                    torch.testing.assert_close(
                        derivative, torch.zeros_like(derivative), rtol=0, atol=1e-11,
                    )

    def test_supplied_parameters(self):
        duration = 2.5
        cd = torch.tensor([0.0, 0.0, 0.1, 0.35, 0.7, 1.0, 1.0])
        self.compare(
            cd, duration, duration * torch.linspace(0, 1, 65),
            supplied_parameters=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
