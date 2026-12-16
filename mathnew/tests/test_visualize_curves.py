"""Display invalid time samples as gaps without modifying the saved curve."""
import unittest
import numpy as np
from scipy.interpolate import BSpline
from mathnew.tests.visualize_curves import diagnostics, knots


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


if __name__=='__main__':unittest.main()
