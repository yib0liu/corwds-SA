"""Refinement preserves functions and derivatives, not just sampled positions."""
import unittest
import numpy as np
from scipy.interpolate import BSpline

from mathnew.scripts.refine_time_fixture import refinement_matrix
from mathnew.src.bspline import knots


class TestTimeRefinement(unittest.TestCase):
    def test_nested_spline_spaces_and_endpoint_controls(self):
        R = refinement_matrix(7, 15)
        np.testing.assert_array_equal(R[0], np.eye(7)[0])
        np.testing.assert_array_equal(R[-1], np.eye(7)[-1])
        np.testing.assert_allclose(R.sum(axis=1), 1., atol=3e-16)
        self.assertGreaterEqual(R.min(), 0.)
        # On every new interval, enough points determine each polynomial.
        times = np.unique(np.r_[np.linspace(0.,1.,241), knots(7,4), knots(15,4)])
        before = BSpline(knots(7,4), np.eye(7), 3)
        after = BSpline(knots(15,4), R, 3)
        for order in range(3):
            np.testing.assert_allclose(after(times, nu=order), before(times, nu=order),
                                       atol=2e-12, rtol=2e-12)

    def test_reject_non_nested_knots(self):
        with self.assertRaisesRegex(ValueError, 'contain every old knot'):
            refinement_matrix(7, 14)

    def test_cpp_energy_derivatives_under_control_transformation(self):
        from scipy import sparse
        from mathnew._cpp import energy
        from mathnew.tests.energy.test_pair_collision import fixture

        ng = 15
        R = refinement_matrix(7, 15)
        transform = sparse.block_diag((np.eye(2*ng), R)).toarray()
        old = fixture(ng, 7)
        old[:, 2*ng:] = [.005,.7,.94,.2,.1,.6,.995]
        new = old@transform.T
        cg = old[0,:2*ng].reshape(ng,2).copy()
        for function in (
            lambda cd, nd: energy.speed_energy(cg, cd, 2., 65, n_g=ng, n_d=nd),
            lambda cd, nd: energy.reverse_energy(cg, cd, 2., n_g=ng, n_d=nd),
            lambda cd, nd: energy.time_range_energy(cg, cd, 2., 65, n_g=ng, n_d=nd),
        ):
            e,g,H = function(old[0,2*ng:].copy(), 7)
            en,gn,Hn = function(new[0,2*ng:].copy(), 15)
            self.assertGreater(e, 0.)
            for actual, expected in ((en,e),(transform.T@gn,g),(transform.T@Hn@transform,H)):
                np.testing.assert_allclose(actual, expected, rtol=5e-10, atol=2e-8)
        joint = sparse.block_diag([transform]*len(old)).toarray()
        for function in (
            lambda x, nd: energy.pair_collision_energy(x, t1=2., samples=65,
                minimum_distance=.6, activation_distance=.25, n_g=ng,n_d=nd,k_g=5),
            lambda x, nd: energy.attraction_energy(x, [(0,1),(1,2)], np.linspace(.5,1.5,21),
                t1=2., n_g=ng, n_d=nd, k_g=5),
        ):
            e,g,csc = function(old,7)
            en,gn,cscn = function(new,15)
            H = sparse.csc_matrix(csc,shape=(old.size,old.size)).toarray()
            Hn = sparse.csc_matrix(cscn,shape=(new.size,new.size)).toarray()
            self.assertGreater(e, 0.)
            for actual, expected in ((en,e),(joint.T@gn,g),(joint.T@Hn@joint,H)):
                np.testing.assert_allclose(actual,expected,rtol=5e-10,atol=2e-8)


if __name__ == '__main__':
    unittest.main()
