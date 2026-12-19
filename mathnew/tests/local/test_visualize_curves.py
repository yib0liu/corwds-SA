"""Display invalid time samples as gaps without modifying the saved curve."""
import unittest
import numpy as np
from scipy.interpolate import BSpline
from mathnew.scripts.visualize_curves import diagnostics, knots, GroupCircles, plt


class TestDisplayDomain(unittest.TestCase):
    def test_invalid_agent_does_not_hide_valid_agents_or_extrapolate(self):
        cfg=dict(t1=40.,n_g=5,n_d=5,k_g=5,k_d=4,v_max=2.)
        cg=np.column_stack((np.linspace(0.,10.,5),np.zeros(5)))
        controls=np.array([np.r_[cg.ravel(),[.1,.2,.4,.7,.9]],
                           np.r_[(cg+[0.,1.]).ravel(),[.1,-1.,-1.,.7,.9]]])
        original=controls.copy(); targets=np.array([[10.,0.],[10.,1.]])
        with self.assertRaisesRegex(ValueError,'outside'):
            diagnostics(controls,cfg,targets)
        summary,p,v=diagnostics(controls,cfg,targets,allow_invalid=True)
        _,valid_p,valid_v=diagnostics(controls[:1],cfg,targets[:1])
        np.testing.assert_array_equal(p[0],valid_p[0])
        np.testing.assert_array_equal(v[0],valid_v[0])
        T=BSpline(knots(5,4),np.eye(5),3)(np.linspace(0.,1.,2001))
        s=T@controls[1,10:];invalid=(s<0)|(s>1)
        self.assertGreater(invalid.sum(),0)
        np.testing.assert_array_equal(np.isnan(p[1]).all(axis=1),invalid)
        np.testing.assert_array_equal(np.isnan(v[1]),invalid)
        self.assertEqual(len(summary['invalid_time_samples']),int(invalid.sum()))
        self.assertEqual({x['agent'] for x in summary['invalid_time_samples']},{1})
        np.testing.assert_array_equal(controls,original)


class TestGroupCircles(unittest.TestCase):
    def test_independent_windows_and_enclosure(self):
        groups = [dict(agents=[0, 2], time_window=[2., 4.]),
                  dict(agents=[1, 3], time_window=[3., 6.])]
        positions = np.array([[0., 0.], [4., 5.], [2., 0.], [8., 5.]])
        original = positions.copy()
        fig, ax = plt.subplots()
        try:
            overlay = GroupCircles(ax, groups, ['red', 'blue'], 40.)
            for time, active in [(1.99, [False, False]), (2., [True, False]),
                                 (3., [True, True]), (4., [True, True]),
                                 (4.01, [False, True]), (6., [False, True]),
                                 (6.01, [False, False])]:
                overlay.update(positions, time)
                self.assertEqual([a.get_visible() for a in overlay.circles], active)
                self.assertEqual([a.get_visible() for a in overlay.labels], active)
            overlay.update(positions, 3.)
            for group, circle, label in zip(groups, overlay.circles, overlay.labels):
                distances = np.linalg.norm(positions[group['agents']]-circle.center, axis=1)
                self.assertTrue(np.all(distances < circle.radius))
                self.assertIn(str(group['agents']), label.get_text())
            shifted = positions + [5., 8.]
            overlay.update(shifted, 3.)
            np.testing.assert_allclose(overlay.circles[0].center, [6., 8.])
            np.testing.assert_array_equal(positions, original)
        finally:
            plt.close(fig)


if __name__=='__main__':unittest.main()
