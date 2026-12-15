"""IPC range energy: symbolic derivatives, independent basis oracle and Newton integration."""

import unittest
from decimal import Decimal, localcontext

import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline, PPoly
from scipy.integrate import quad_vec
import sympy as sp
import torch

from mathnew._cpp import energy as cpp
from mathnew.src import energy as python
from mathnew.src.newton import optimize_joint
from mathnew.src.time_domain import validate_time_map, time_map_step_size
from mathnew.src.spline_basis.cubic_coefficients import COEFFICIENTS


class TestTimeRangeEnergy(unittest.TestCase):
    def test_invalid_initial_map_rejected_before_objective(self):
        called = []
        def objective(x):
            called.append(True)
            raise AssertionError('Invalid initial map reached energy evaluation')
        def validate(x):
            validate_time_map(x, n_d=7, lower=0., upper=1., strict=True)
        for cd in (np.linspace(0., 1., 7), np.zeros(7), np.ones(7)):
            with self.assertRaises(ValueError):
                optimize_joint(cd, objective, np.arange(7), validate=validate)
        self.assertEqual(called, [])

    def test_random_interior_initialization(self):
        rng = np.random.default_rng(20261209)
        margin = .01
        for n in (5, 7, 15):
            increments = rng.uniform(.7, 1.3, (100, n-1))
            cd = np.column_stack((np.zeros(100), increments.cumsum(axis=1)))
            cd /= cd[:, -1:]
            cd = margin+(1-2*margin)*cd
            # Include zero derivative at both time endpoints.
            cd[:10, 1] = margin
            cd[:10, -2] = 1-margin
            validate_time_map(cd, n_d=n, lower=0., upper=1., strict=True)

    def test_ipc_formula_and_c2_threshold(self):
        d, h = sp.symbols('d h', positive=True)
        b = -(d-h)**2*sp.log(d/h)
        first = -2*(d-h)*sp.log(d/h)-(d-h)**2/d
        second = -2*sp.log(d/h)-4*(d-h)/d+((d-h)/d)**2
        self.assertEqual(sp.simplify(sp.diff(b, d)-first), 0)
        self.assertEqual(sp.simplify(sp.diff(b, d, 2)-second), 0)
        for order in range(3):
            self.assertEqual(sp.limit(sp.diff(b, d, order), d, h, dir='-'), 0)
        self.assertEqual(sp.limit(b, d, 0, dir='+'), sp.oo)

    def test_both_backends_against_independent_autograd(self):
        for n in (5, 7, 15):
            ng, h, t1 = 5, .12, 2.5
            cg = np.zeros((ng, 2))
            cd = np.linspace(.02, .98, n)
            knots = np.r_[np.zeros(4), np.arange(1, n-3)/(n-3), np.ones(4)]
            spline = BSpline(knots, cd, 3)
            splits = list(np.unique(knots))
            # Independent fixed high-order integration, with activation roots
            # computed by SciPy rather than the production adaptive integrator.
            for level in (h, 1-h):
                poly = PPoly.from_spline(spline)
                poly.c[-1] -= level
                splits += [r for r in poly.roots(extrapolate=False) if 0 < r < 1]
            splits = sorted(set(splits))
            nodes, weights = np.polynomial.legendre.leggauss(80)
            times = np.concatenate([(a+b)/2+(b-a)/2*nodes for a, b in zip(splits[:-1], splits[1:])])
            weights = np.concatenate([t1*(b-a)/2*weights for a, b in zip(splits[:-1], splits[1:])])
            T = torch.tensor(BSpline(knots, np.eye(n), 3)(times))
            w = torch.tensor(weights)
            theta = torch.tensor(np.r_[cg.ravel(), cd], requires_grad=True)
            def reference(x):
                g = T @ x[2*ng:]
                gaps = torch.stack((g, 1-g))
                b = torch.where(gaps < h, -(gaps-h)**2*torch.log(gaps/h), torch.zeros_like(gaps))
                return (w*b.sum(0)).sum()
            expected = (reference(theta).detach(),
                        torch.autograd.functional.jacobian(reference, theta),
                        torch.autograd.functional.hessian(reference, theta))
            for backend in (cpp, python):
                controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
                actual = backend.time_range_energy(*controls, t1, 33,
                                                   activation_distance=h, n_g=ng, n_d=n)
                for a, b in zip(actual, expected):
                    np.testing.assert_allclose(a, b, rtol=2e-9, atol=2e-11)
                self.assertGreater(float(actual[0]), 0.)
                self.assertGreaterEqual(np.linalg.eigvalsh(np.asarray(actual[2])[2*ng:, 2*ng:]).min(), -1e-12)

    def test_narrow_between_sample_minimum_against_independent_quadrature(self):
        ng, n, h, t1 = 5, 7, .05, 40.
        cg = np.zeros((ng, 2))
        knots = np.r_[np.zeros(4), np.arange(1, n-3)/(n-3), np.ones(4)]
        center, height, scale = .4935, 1e-9, .4
        greville = np.asarray([knots[j+1:j+4].mean() for j in range(n)])
        square = np.asarray([(knots[j+1]*knots[j+2]+knots[j+1]*knots[j+3]
                              +knots[j+2]*knots[j+3])/3 for j in range(n)])
        cd = height+scale*(square-2*center*greville+center**2)
        spline = BSpline(knots, cd, 3)
        basis = BSpline(knots, np.eye(n), 3)
        minimum = spline(center)
        self.assertLess(minimum, 2e-9)
        self.assertGreater(spline(np.linspace(0, 1, 65)).min(), 1e-5)

        def integrand(t):
            d = spline(t)
            T = basis(t)
            if d >= h:
                return np.zeros(1+n+n*n)
            delta = d-h
            log = np.log(d/h)
            b = -delta*delta*log
            b1 = -2*delta*log-delta*delta/d
            b2 = -2*log-4*delta/d+(delta/d)**2
            return t1*np.r_[b, b1*T, (b2*np.outer(T, T)).ravel()]

        # Independent scipy quadrature uses geometric distances from the known
        # quadratic minimum; this is separate from gap-level production panels.
        widths = np.geomspace(1e-6, 1., 40)
        splits = sorted(set([0., center, 1.]+[center+sign*w for sign in (-1, 1)
                                            for w in widths if 0 < center+sign*w < 1]))
        expected = sum((quad_vec(integrand, a, b, epsabs=1e-8, epsrel=1e-7)[0]
                        for a, b in zip(splits[:-1], splits[1:])), np.zeros(1+n+n*n))
        for backend in (cpp, python):
            controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
            output = []
            for samples in (2, 65):
                e, g, H = backend.time_range_energy(*controls, t1, samples,
                    activation_distance=h, n_g=ng, n_d=n)
                actual = np.r_[float(e), np.asarray(g)[2*ng:], np.asarray(H)[2*ng:, 2*ng:].ravel()]
                np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=3e-9)
                output.append(actual)
            np.testing.assert_allclose(*output, rtol=3e-9, atol=3e-10)

    def test_tiny_interior_gap_roundoff_regression(self):
        # Exact saved Newton trial: endpoint-Horner evaluation previously caused
        # nonconvergent quadrature even though the true upper gap was positive.
        cd = np.array([float.fromhex(v) for v in (
            '0x1.47ae147ae147bp-8', '0x1.5228b14eaad1cp-7', '-0x1.c25fe5e2e14fbp-4',
            '0x1.b3f5fed0bf13ep+0', '-0x1.91bec065e50bep-1', '0x1.d723da1ddb01ep-1',
            '0x1.b264dc56765e7p-3')])
        cg = np.zeros((5, 2))
        h, t1 = np.longdouble(.01), 40.
        nodes, weights = (np.asarray(v, dtype=np.longdouble)
                          for v in np.polynomial.legendre.leggauss(80))
        reference = np.zeros(3, dtype=np.longdouble)
        minimum = Decimal(1)
        # An independent fixed multiscale Gauss oracle evaluates gaps in Decimal,
        # avoiding both the adaptive-panel algorithm and its shifted evaluator.
        with localcontext() as context:
            context.prec = 70
            source = [Decimal.from_float(float(v)) for v in cd]
            for sign in (1, -1):
                controls = source if sign == 1 else [1-v for v in source]
                for span in range(4):
                    for reflected in (False, True):
                        local = controls[span:span+4]
                        if reflected:
                            local = local[::-1]
                        table = COEFFICIENTS[7][3-span if reflected else span]
                        poly = [sum((local[i]-local[0])*Decimal.from_float(float(table[i][j]))
                                    for i in range(4)) for j in range(4)]
                        poly[0] += local[0]
                        a, b, c = 3*poly[3], 2*poly[2], poly[1]
                        roots = []
                        if a == 0:
                            if b != 0:
                                roots = [-c/b]
                        elif b*b-4*a*c >= 0:
                            roots = [(-b+sgn*(b*b-4*a*c).sqrt())/(2*a) for sgn in (-1, 1)]
                        roots = [r for r in roots if 0 < r < Decimal('.5')]
                        for u in [Decimal(0), Decimal('.5')]+roots:
                            minimum = min(minimum, ((poly[3]*u+poly[2])*u+poly[1])*u+poly[0])
                        splits = [np.longdouble(0), np.longdouble(.5)]
                        for root in roots:
                            r = np.longdouble(str(root))
                            splits.append(r)
                            splits.extend(r+sgn*width for sgn in (-1, 1)
                                          for width in np.geomspace(1e-9, .5, 36)
                                          if 0 < r+sgn*width < .5)
                        splits = sorted(set(splits))
                        for left, right in zip(splits[:-1], splits[1:]):
                            u = (left+right)/2+(right-left)/2*nodes
                            d = []
                            for node in u:
                                z = Decimal(str(node))
                                d.append(np.longdouble(str(((poly[3]*z+poly[2])*z+poly[1])*z+poly[0])))
                            d = np.asarray(d)
                            active = d < h
                            f = np.zeros((len(u), 3), dtype=np.longdouble)
                            delta, log = d[active]-h, np.log(d[active]/h)
                            f[active, 0] = -delta**2*log
                            f[active, 1] = sign*(-2*delta*log-delta**2/d[active])
                            f[active, 2] = -2*log-4*delta/d[active]+(delta/d[active])**2
                            reference += weights @ f*(right-left)/2*(t1/4)
        self.assertGreater(minimum, 0)
        self.assertLess(minimum, Decimal('2.1e-13'))
        results = []
        for backend in (cpp, python):
            controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
            for samples in (2, 65):
                e, gradient, hessian = backend.time_range_energy(*controls, t1, samples,
                    activation_distance=float(h), n_g=5, n_d=7)
                aggregate = np.array([float(e), np.asarray(gradient)[10:].sum(),
                                      np.asarray(hessian)[10:, 10:].sum()])
                np.testing.assert_allclose(aggregate, reference, rtol=2e-9, atol=2e-10)
                results.append(tuple(np.asarray(v) for v in (e, gradient, hessian)))
        for result in results[1:]:
            for actual, expected in zip(result, results[0]):
                np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-10)

    def test_directional_control_derivatives_and_upper_lower_symmetry(self):
        cg = np.zeros((5, 2))
        cd = np.array([.03, .02, .2, .5, .75, .98, .96])
        direction = np.array([.2, -.15, .12, .05, -.08, .17, -.1])
        for backend in (cpp, python):
            def evaluate(d, samples=17):
                controls = (cg, d) if backend is cpp else tuple(map(torch.from_numpy, (cg, d)))
                return tuple(np.asarray(a) for a in backend.time_range_energy(
                    *controls, 40., samples, activation_distance=.12, n_g=5, n_d=7))
            value, gradient, hessian = evaluate(cd)
            eps = 1e-5
            plus = evaluate(cd+eps*direction)
            minus = evaluate(cd-eps*direction)
            np.testing.assert_allclose((plus[0]-minus[0])/(2*eps), gradient[10:]@direction,
                                       rtol=2e-7, atol=1e-9)
            np.testing.assert_allclose((plus[1][10:]-minus[1][10:])/(2*eps),
                                       hessian[10:, 10:]@direction, rtol=2e-7, atol=1e-8)
            reflected = evaluate(1-cd)
            np.testing.assert_allclose(reflected[0], value, rtol=2e-10, atol=1e-12)
            np.testing.assert_allclose(reflected[1], -gradient, rtol=2e-10, atol=1e-12)
            np.testing.assert_allclose(reflected[2], hessian, rtol=2e-10, atol=1e-12)
            for samples in (2, 65):
                for actual, expected in zip(evaluate(cd, samples), (value, gradient, hessian)):
                    np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-11)

    def test_tiny_endpoint_gap_against_closed_form_integral(self):
        # Affine time map: the integral and uniform-control directional
        # derivatives have closed forms, even at an endpoint gap near 1e-12.
        cg = np.zeros((5, 2))
        knots = np.r_[np.zeros(4), [.25, .5, .75], np.ones(4)]
        greville = np.array([knots[j+1:j+4].mean() for j in range(7)])
        start, end, h, t1 = .125, 1-2.**-40, .01, 40.
        cd = start+(end-start)*greville
        d = 1-end
        primitive = (-(d**3/3-h*d*d+h*h*d)*np.log(d/h)
                     +d**3/9-h*d*d/2+h*h*d)
        b = -(d-h)**2*np.log(d/h)
        b1 = -2*(d-h)*np.log(d/h)-(d-h)**2/d
        expected = t1/(end-start)*np.array([11*h**3/18-primitive, b, -b1])
        for backend in (cpp, python):
            controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
            for samples in (2, 65):
                e, g, H = backend.time_range_energy(*controls, t1, samples, n_g=5, n_d=7)
                actual = [float(e), np.asarray(g)[10:].sum(), np.asarray(H)[10:, 10:].sum()]
                np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-11)

    def test_saved_100_agent_endpoint_trial(self):
        # Agent 95 in random-map seed 20261218. Absolute-coordinate Gauss nodes
        # caused refinement to fail although the entire time map was feasible.
        cd = np.array([float.fromhex(v) for v in (
            '0x1.47ae147ae147bp-8', '0x1.25de5b83de973p-2', '0x1.32a01fba0f157p-1',
            '0x1.0aee43332c9d5p-1', '0x1.05709dc2083b7p-1', '0x1.674eba2611c8ap-1',
            '0x1.fffffffffd213p-1')])
        cg = np.zeros((5, 2))
        results = []
        for backend in (cpp, python):
            controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
            for samples in (2, 65):
                results.append(backend.time_range_energy(*controls, 40., samples, n_g=5, n_d=7))
        for result in results[1:]:
            for actual, expected in zip(result, results[0]):
                np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-11)

    def test_between_sample_violation_and_quadrature_configuration(self):
        cg = np.zeros((5, 2))
        n, center = 7, .4935
        knots = np.r_[np.zeros(4), np.arange(1, n-3)/(n-3), np.ones(4)]
        greville = np.array([knots[j+1:j+4].mean() for j in range(n)])
        T = BSpline(knots, np.eye(n), 3)(greville)
        cd = np.linalg.solve(T, .4*(greville-center)**2-1e-5)
        self.assertGreater(BSpline(knots, cd, 3)(np.linspace(0, 1, 65)).min(), 0.)
        for backend in (cpp, python):
            controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
            with self.assertRaises(ValueError):
                backend.time_range_energy(*controls, 40., 65, n_g=5, n_d=7)
            controls = (cg, np.full(7, .5))
            if backend is python:
                controls = tuple(map(torch.from_numpy, controls))
            for kwargs in ({'quadrature_rtol': 0.}, {'quadrature_atol': -1.},
                           {'quadrature_rtol': np.nan}):
                with self.assertRaises(ValueError):
                    backend.time_range_energy(*controls, 40., 65, n_g=5, n_d=7, **kwargs)

    def test_constant_map_closed_form(self):
        cg, t1, h = np.zeros((5, 2)), 40., .2
        for value in (.05, .95):
            gap = min(value, 1-value)
            delta, log = gap-h, np.log(gap/h)
            expected = np.array([-delta**2*log,
                (-2*delta*log-delta**2/gap)*(1 if value < .5 else -1),
                -2*log-4*delta/gap+(delta/gap)**2])*t1
            for backend in (cpp, python):
                controls = (cg, np.full(7, value))
                if backend is python:
                    controls = tuple(map(torch.from_numpy, controls))
                e, gradient, hessian = backend.time_range_energy(
                    *controls, t1, 2, activation_distance=h, n_g=5, n_d=7)
                actual = [float(e), np.asarray(gradient)[10:].sum(), np.asarray(hessian)[10:, 10:].sum()]
                np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-12)

    def test_inactive_stops_and_errors(self):
        cg = np.zeros((5, 2))
        for backend in (cpp, python):
            def evaluate(value):
                controls = (cg, np.full(7, value))
                if backend is python:
                    controls = tuple(map(torch.from_numpy, controls))
                return backend.time_range_energy(*controls, 2., 17,
                                                  activation_distance=.125, n_g=5, n_d=7)
            for value in (.125, .25, .5, .75, .875):
                for out in evaluate(value):
                    np.testing.assert_allclose(out, 0., atol=1e-14)
            for value in (-.01, 0., 1., 1.01, np.nan):
                with self.assertRaises(ValueError):
                    evaluate(value)
            self.assertGreater(evaluate(1e-8)[0], evaluate(1e-4)[0])
            for value in (1e-8, 1-1e-8):
                self.assertTrue(np.isfinite(float(evaluate(value)[0])))

    def test_newton_with_barrier_and_continuous_step_hook(self):
        cg = np.zeros((5, 2))
        calls = []
        evaluated = []
        def validate(x):
            validate_time_map(np.full(7, x[0]), n_d=7, lower=0., upper=1., strict=True)
        def step_size(x0, x1):
            calls.append(1)
            return time_map_step_size(np.full(7, x0[0]), np.full(7, x1[0]), n_d=7,
                                      lower=0., upper=1., strict=True)
        def objective(x):
            evaluated.append(x[0])
            e, g, H = cpp.time_range_energy(cg, np.full(7, x[0]), 1., 9,
                                           activation_distance=.2, n_g=5, n_d=7)
            return (.5*(x[0]-1.2)**2+10*e,
                    np.array([x[0]-1.2+10*g[10:].sum()]),
                    sparse.csc_matrix([[1+10*H[10:, 10:].sum()]]))
        result = optimize_joint(np.array([.5]), objective, np.array([0]),
                                validate=validate, step_size=step_size)
        self.assertEqual(result['status'], 'converged')
        self.assertTrue(calls)
        self.assertTrue(all(0. < x < 1. for x in evaluated))
        self.assertLess(result['history'][-1]['gradient_norm'], 1e-6)


if __name__ == '__main__':
    unittest.main()
