"""Explicit control counts and independent spatial/temporal configurations."""
import unittest

import numpy as np
from scipy.interpolate import BSpline
import torch

from mathnew._cpp import reparam_curve as cpp
from mathnew.src import reparam_curve as python
from mathnew.src.bspline import knots


class TestVariableReparamCurve(unittest.TestCase):
    def test_values_and_control_derivatives(self):
        configurations = [(n,20-n,4,4) for n in range(5,16)]
        configurations += [(n,20-n,5,5) for n in range(5,16)]
        configurations += [(7,n,4,5) for n in range(5,16)]
        configurations += [(n,7,5,4) for n in range(5,16)]
        for ng, nd, kg, kd in configurations:
            with self.subTest(ng=ng, nd=nd, kg=kg, kd=kd):
                config = dict(n_g=ng,n_d=nd,k_g=kg,k_d=kd)
                x = np.linspace(0.,3.,ng)
                cg = np.column_stack((x,np.sin(2*x)))
                cd = np.linspace(.02,.98,nd)**1.1
                t1 = 2.3
                times = np.array([0.,.071,.413,.921,1.])*t1
                spatial = BSpline(knots(ng,kg),cg,kg-1)
                temporal = BSpline(knots(nd,kd),cd,kd-1)
                s = temporal(times/t1)
                st = temporal(times/t1,nu=1)/t1
                expected = (spatial(s),spatial(s,nu=1)*st[:,None])
                tcg,tcd,tt = map(torch.from_numpy,(cg,cd,times))
                for actual in (cpp.evaluate(times,cg,cd,t1,**config),
                               python.evaluate(tt,tcg,tcd,t1,**config)):
                    for a,b in zip(actual,expected):
                        np.testing.assert_allclose(a,b,rtol=2e-11,atol=2e-11)
                theta = torch.tensor(np.r_[cg.ravel(),cd],requires_grad=True)
                time = torch.tensor(.413*t1,dtype=torch.float64)
                def value(z):
                    return torch.stack(python.evaluate(time,z[:2*ng].reshape(ng,2),z[2*ng:],t1,**config))
                J = torch.autograd.functional.jacobian(value,theta).numpy()
                H = np.stack([torch.autograd.functional.hessian(lambda z: value(z)[r,a],theta).numpy()
                              for r in range(2) for a in range(2)]).reshape(2,2,len(theta),len(theta))
                for backend in (cpp,python):
                    inputs = (np.asarray(float(time)),cg,cd) if backend is cpp else (time,tcg,tcd)
                    actual_J = np.stack(backend.jacobian(*inputs,t1,**config))
                    actual_H = np.stack(backend.hessian(*inputs,t1,**config))
                    np.testing.assert_allclose(actual_J,J,rtol=2e-10,atol=1e-9)
                    np.testing.assert_allclose(actual_H,H,rtol=2e-10,atol=2e-8)
                    np.testing.assert_allclose(actual_H,actual_H.swapaxes(-1,-2),atol=1e-10)

    def test_default_orders_for_all_independent_counts(self):
        for ng in range(5,16):
            for nd in range(5,16):
                config = dict(n_g=ng,n_d=nd)
                x = np.linspace(0.,3.,ng)
                cg = np.column_stack((x,np.sin(x)))
                cd = np.linspace(0.,1.,nd)
                t = np.array([0.,.17,.73,1.])
                spatial = BSpline(knots(ng,5),cg,4)
                temporal = BSpline(knots(nd,4),cd,3)
                s = temporal(t)
                expected = (spatial(s),spatial(s,nu=1)*temporal(t,nu=1)[:,None])
                for backend in (cpp,python):
                    inputs = (t,cg,cd) if backend is cpp else tuple(map(torch.from_numpy,(t,cg,cd)))
                    for actual,ref in zip(backend.evaluate(*inputs,1.,**config),expected):
                        np.testing.assert_allclose(actual,ref,atol=2e-11,rtol=2e-11)
                    for name,tail in (('jacobian',(2,2*ng+nd)),('hessian',(2,2*ng+nd,2*ng+nd))):
                        actual = getattr(backend,name)(*inputs,1.,**config)
                        explicit = getattr(backend,name)(*inputs,1.,k_g=5,k_d=4,**config)
                        for a,b in zip(actual,explicit):
                            self.assertEqual(a.shape,t.shape+tail)
                            np.testing.assert_array_equal(a,b)

    def test_default_velocity_control_hessian_is_continuous_at_spatial_knots(self):
        for ng,nd in ((6,5),(10,8),(15,15)):
            x = np.linspace(0.,3.,ng)
            cg = np.column_stack((x,np.sin(2*x)))
            for knot in np.arange(1,ng-4)/(ng-4):
                cd = np.linspace(knot, .99, nd)
                for backend in (cpp,python):
                    def hessian(shift):
                        inputs = (np.asarray(0.),cg,cd+shift)
                        if backend is python:
                            inputs = tuple(map(torch.from_numpy,inputs))
                        return np.stack(backend.hessian(*inputs,1.,n_g=ng,n_d=nd))
                    center = hessian(0.)
                    for side in (-1,1):
                        # Extrapolated one-sided limits agree with the knot value.
                        limit = 2*hessian(side*5e-8)-hessian(side*1e-7)
                        np.testing.assert_allclose(limit,center,atol=2e-7,rtol=2e-7)

    def test_stops_endpoints_shapes_and_explicit_count_contract(self):
        for n in range(5,16):
            cg = np.column_stack((np.linspace(0.,3.,n),np.linspace(0.,1.,n)))
            for backend in (cpp,python):
                for constant in (0.,.5,1.):
                    cd = np.full(n,constant)
                    t = np.array([[0.,.3],[.9,1.]])
                    inputs = (t,cg,cd) if backend is cpp else tuple(map(torch.from_numpy,(t,cg,cd)))
                    config=dict(n_g=n,n_d=n,k_g=5,k_d=4)
                    p,v = backend.evaluate(*inputs,1.,**config)
                    np.testing.assert_array_equal(v,0.)
                    s,st = backend.spatial_parameter(inputs[0],inputs[2],1.,n_d=n,k_d=4)
                    np.testing.assert_array_equal(s,constant)
                    np.testing.assert_array_equal(st,0.)
                    if constant in (0.,1.):
                        np.testing.assert_array_equal(p,np.broadcast_to(cg[0 if constant==0 else -1],(2,2,2)))
                empty = np.empty((0,2))
                inputs = (empty,cg,np.ones(n)) if backend is cpp else tuple(map(torch.from_numpy,(empty,cg,np.ones(n))))
                for function,tail in ((backend.evaluate,(2,)),(backend.jacobian,(2,3*n)),
                                      (backend.hessian,(2,3*n,3*n))):
                    for result in function(*inputs,1.,**config):
                        self.assertEqual(result.shape,(0,2)+tail)
                with self.assertRaises((ValueError,AssertionError)):
                    backend.evaluate(*inputs,1.,**dict(config,n_g=n+1))
                with self.assertRaises((ValueError,AssertionError)):
                    backend.evaluate(*inputs,1.,**dict(config,n_d=n+1))


if __name__ == '__main__':
    unittest.main()
