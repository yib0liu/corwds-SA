import unittest

import numpy as np

from mathnew._cpp import reparam_curve
from mathnew.src.time_domain import validate_time_map
from mathnew.scripts.bench_wall_newton import fit_time_controls, fit_walking_time_controls, add_overspeed_samples
from mathnew.scripts.visualize_curves import diagnostics


class TestInitialization(unittest.TestCase):
    def test_walking_fit_preserves_geometry_and_walks_then_rests(self):
        cg=np.column_stack((np.linspace(2.,14.,15),3.+np.sin(np.linspace(0.,4.,15))))
        original=cg.copy()
        cg.setflags(write=False)
        for duration in (20.,40.):
            times=np.linspace(0.,duration,2001)
            cd=fit_walking_time_controls(cg,1.,times,duration)
            validate_time_map(cd,n_d=7,strict=True)
            np.testing.assert_array_equal(cg,original)
            self.assertEqual(cd[0],.005)
            self.assertTrue(np.all(np.diff(cd)>=-1e-15))
            self.assertAlmostEqual(cd[-1],.995,places=12)
            _,velocity=reparam_curve.evaluate(times,cg,cd,duration,n_g=15,n_d=7,k_g=5)
            speeds=np.linalg.norm(velocity,axis=1)
            self.assertGreater(np.median(speeds[times<8.]),.5)
            self.assertLess(speeds[-1],.01)

    def test_walking_fit_can_finish_partway_through_a_long_curve(self):
        from mathnew.scripts.visualize_curves import knots
        u=knots(15,5)
        greville=np.array([np.mean(u[i+1:i+5]) for i in range(15)])
        cg=np.column_stack((80.*greville,np.zeros(15)))
        times=np.linspace(0.,40.,2001)
        cd=fit_walking_time_controls(cg,1.,times,40.)
        p,v=reparam_curve.evaluate(times,cg,cd,40.,n_g=15,n_d=7,k_g=5)
        self.assertAlmostEqual(cd[-1],.505,places=10)
        self.assertAlmostEqual(p[-1,0]-p[0,0],40.,places=9)
        np.testing.assert_allclose(v[:,0],1.,atol=1e-3)

    def test_add_overspeed_preserves_geometry_and_stops(self):
        cg=np.column_stack((np.linspace(2.,14.,15),3.+np.sin(np.linspace(0.,4.,15))))
        controls=np.array([np.r_[cg.ravel(),cd] for cd in (
            np.full(7,.005), [.005,.005,.005,.005,.02,.05,.1],
            [.005,.01,.02,.03,.04,.05,.1], [.005,.01,.02,.03,.04,.05,.1])])
        times=np.linspace(0.,40.,2001)
        result,labels,selected=add_overspeed_samples(controls,['stationary','stop-go','slow','slow'],
                2,times,40.,np.random.default_rng(7))
        self.assertEqual(set(selected),{2,3})
        np.testing.assert_array_equal(result[:,:30],controls[:,:30])
        np.testing.assert_array_equal(result[:,30],controls[:,30])
        np.testing.assert_array_equal(result[:2],controls[:2])
        validate_time_map(result[:,30:],n_d=7,strict=True)
        peaks=[]
        for i in selected:
            p,v=reparam_curve.evaluate(times,result[i,:30].reshape(15,2).copy(),result[i,30:].copy(),40.,n_g=15,n_d=7,k_g=5)
            peaks.append(np.linalg.norm(v,axis=1).max())
        np.testing.assert_allclose(sorted(peaks),[3.,4.],atol=1e-10)
        self.assertTrue(np.all(np.diff(result[:,30:],axis=1)>=0.))

    def test_physical_duration_scales_velocity(self):
        cg = np.column_stack((np.linspace(2., 14., 15),
                              3. + np.sin(np.linspace(0., 4., 15))))
        cd = np.array([.005, .03, .17, .4, .55, .78, .9])
        tau = np.linspace(0., 1., 201)
        p2, v2 = reparam_curve.evaluate(2.*tau, cg, cd, 2., n_g=15, n_d=7, k_g=5)
        p40, v40 = reparam_curve.evaluate(40.*tau, cg, cd, 40., n_g=15, n_d=7, k_g=5)
        np.testing.assert_allclose(p40, p2, atol=1e-12)
        np.testing.assert_allclose(v40, v2/20., atol=1e-12)
        cfg = dict(n_g=15, n_d=7, k_g=5, k_d=4, t1=40., v_max=2.)
        _, plotted_p, plotted_speed = diagnostics(np.r_[cg.ravel(), cd][None], cfg, cg[-1:])
        np.testing.assert_allclose(plotted_p[0, ::10], p40, atol=1e-12)
        np.testing.assert_allclose(plotted_speed[0, ::10], np.linalg.norm(v40, axis=1), atol=1e-12)
        times = 40.*np.linspace(0., 1., 2001)
        fitted = fit_time_controls(cg, .5, False, np.random.default_rng(8), times, 40.)
        _, velocity = reparam_curve.evaluate(times, cg, fitted, 40., n_g=15, n_d=7, k_g=5)
        self.assertAlmostEqual(np.linalg.norm(velocity, axis=1).max(), .5, places=9)

    def test_speed_changes_temporal_controls_only(self):
        cg = np.column_stack((np.linspace(2., 14., 15),
                              3. + np.sin(np.linspace(0., 4., 15))))
        original = cg.copy()
        cg.setflags(write=False)
        times = np.linspace(0., 2., 2001)
        cfg = dict(n_g=15, n_d=7, k_g=5, k_d=4, t1=2., v_max=2.)
        for requested, stop_go in ((0., False), (1e-5, False), (.5, False),
                                   (2., False), (12., False), (6., True)):
            with self.subTest(speed=requested, stop_go=stop_go):
                cd = fit_time_controls(cg, requested, stop_go, np.random.default_rng(8), times, 2.)
                validate_time_map(cd, n_d=7, strict=True)
                p, v = reparam_curve.evaluate(times, cg, cd, 2., n_g=15, n_d=7, k_g=5)
                self.assertAlmostEqual(np.linalg.norm(v, axis=1).max(), requested, places=9)
                self.assertEqual(cd[0], .005)
                np.testing.assert_array_equal(cg, original)
                _, plotted_p, plotted_speed = diagnostics(np.r_[cg.ravel(), cd][None], cfg, cg[-1:])
                np.testing.assert_allclose(plotted_p[0], p, atol=1e-12)
                np.testing.assert_allclose(plotted_speed[0], np.linalg.norm(v, axis=1), atol=1e-11)
                if stop_go:
                    np.testing.assert_allclose(p[times <= .5], np.broadcast_to(p[0], p[times <= .5].shape), atol=1e-12)
                    self.assertLess(np.linalg.norm(v[times <= .5], axis=1).max(), 1e-12)


if __name__ == '__main__':
    unittest.main()
