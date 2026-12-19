import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mathnew.scripts.repair_pair_fixture import nearby_pairs, repair


class TestFixtureRepair(unittest.TestCase):
    def test_neighbor_search_pairs_only_identical_times(self):
        points=np.array([[[0.,0.],[10.,0.],[20.,0.]],
                         [[10.,0.],[0.,0.],[20.3,0.]]])
        np.testing.assert_array_equal(nearby_pairs(points,.6),[[2,5]])

    def test_initialization_fit_gradient_by_directional_differences(self):
        class Verified(Exception):
            pass
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            cg=np.array([np.column_stack((np.linspace(1.,12.,15),np.full(15,.6+.62*i)))
                         for i in range(4)])
            x=np.column_stack((cg.reshape(4,-1),np.full((4,7),.005)))
            np.savez(root/'mixed.npz',initial=x,targets=cg[:,-1]+[.2,.1],regimes=['walking']*4,
                     centers=np.array([[3.,0.],[20.,20.]]),circle_radius=.5,beta=30.)
            args=SimpleNamespace(input=root,output=root/'output',t1=40.,samples=31,
                  minimum_distance=.6,resample_geometry=False,rounds=1,iterations=1,seed=23)
            def check(function, initial, **kwargs):
                value,gradient=function(initial)
                self.assertTrue(np.isfinite(value))
                rng=np.random.default_rng(8)
                for _ in range(4):
                    direction=rng.normal(size=initial.shape)
                    direction/=np.linalg.norm(direction)
                    h=1e-6
                    difference=(function(initial+h*direction)[0]-function(initial-h*direction)[0])/(2*h)
                    np.testing.assert_allclose(difference,gradient@direction,rtol=1e-5,atol=2e-5)
                raise Verified
            with patch('mathnew.scripts.repair_pair_fixture.minimize',check):
                with self.assertRaises(Verified):
                    repair(args)


if __name__=='__main__':
    unittest.main()
