"""Generic SDF wall: explicit Python/C++, independent autograd, domain and joins."""
import unittest
import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy import sparse
from mathnew.src import energy as python_energy
from mathnew._cpp import energy as cpp_energy


def numpy_disk(points):
    z=points-np.array([.1,-.2])
    r=np.linalg.norm(z,axis=1);u=z/r[:,None]
    return r-.7,u,(np.eye(2)-u[:,:,None]*u[:,None,:])/r[:,None,None]


def torch_disk(points):
    z=points-points.new_tensor([.1,-.2])
    r=torch.linalg.vector_norm(z,dim=1);u=z/r[:,None]
    return r-.7,u,(torch.eye(2,dtype=points.dtype)-u[:,:,None]*u[:,None,:])/r[:,None,None]


class TestSDFWallEnergy(unittest.TestCase):
    def test_explicit_python_cpp_against_autograd(self):
        rng=np.random.default_rng(610)
        sdf=numpy_disk
        for n,k,Q in ((5,4,17),(7,5,33),(15,5,65)):
            cg=rng.uniform([.96,-.25],[1.15,-.1],(n,2));cd=np.linspace(.01,.99,7)
            controls=torch.tensor(np.r_[cg.ravel(),cd],requires_grad=True)
            N=torch.tensor(BSpline(np.r_[np.zeros(k),np.arange(1,n-k+1)/(n-k+1),np.ones(k)],np.eye(n),k-1)(np.linspace(0,1,Q)))
            weights=torch.full((Q,),1/(Q-1),dtype=torch.float64);weights[[0,-1]]*=.5
            def reference(z):
                points=N@z[:2*n].reshape(n,2)
                gap=torch.linalg.vector_norm(points-points.new_tensor([.1,-.2]),dim=1)-.7-.12
                return (weights*torch.where(gap<.25,-(gap-.25)**2*torch.log(gap/.25),0.)).sum()
            expected=(reference(controls).detach().numpy(),
                      torch.autograd.functional.jacobian(reference,controls).numpy(),
                      torch.autograd.functional.hessian(reference,controls).numpy())
            cfg=dict(radius=.12,samples=Q,activation_distance=.25,n_g=n,n_d=7,k_g=k)
            py=python_energy.wall_energy(torch.tensor(cg),torch.tensor(cd),torch_disk,**cfg)
            cpp=cpp_energy.wall_energy(cg,cd,sdf,**cfg)
            for results in (py,cpp):
                for actual,want in zip(results,expected):
                    np.testing.assert_allclose(np.asarray(actual),want,rtol=2e-10,atol=2e-11)
                np.testing.assert_array_equal(results[1][2*n:],0.)
                np.testing.assert_array_equal(results[2][2*n:,:],0.)
                np.testing.assert_array_equal(results[2][:,2*n:],0.)

    def test_activation_join_and_invalid_domain(self):
        def field(points):
            return points[:,0],np.tile([1.,0.],(len(points),1)),np.zeros((len(points),2,2))
        def torch_field(points):
            return points[:,0],points.new_tensor([1.,0.]).expand(len(points),2),points.new_zeros((len(points),2,2))
        cd=np.linspace(.01,.99,7)
        for backend,sdf in ((cpp_energy,field),(python_energy,torch_field)):
            for epsilon in (1e-3,1e-5,1e-7,0.,-1e-7):
                cg=np.tile([.12+.25-epsilon,0.],(7,1))
                args=(cg,cd) if backend is cpp_energy else (torch.tensor(cg),torch.tensor(cd))
                e,g,H=backend.wall_energy(*args,sdf,radius=.12,activation_distance=.25,n_g=7)
                if epsilon<=0:
                    np.testing.assert_allclose(e,0.,atol=1e-30)
                    np.testing.assert_allclose(g,0.,atol=1e-28)
                    np.testing.assert_allclose(H,0.,atol=1e-12)
                else:
                    self.assertLess(np.linalg.norm(H),30*epsilon)
            for x in (.12,.1,float('nan')):
                cg=np.tile([x,0.],(7,1))
                args=(cg,cd) if backend is cpp_energy else (torch.tensor(cg),torch.tensor(cd))
                with self.assertRaises(ValueError):backend.wall_energy(*args,sdf,radius=.12,n_g=7)
        with self.assertRaises(TypeError):
            python_energy.wall_energy(torch.ones((7,2),dtype=torch.float64),torch.tensor(cd),radius=.12,n_g=7)

    def test_joint_assembly_and_derivative_orders(self):
        sdf=numpy_disk
        cg=np.tile([1.,-.2],(7,1));cd=np.linspace(.01,.99,7)
        controls=np.tile(np.r_[cg.ravel(),cd],(2,1));targets=np.ones((2,2));weights=np.ones(4)
        term=cpp_energy.wall_energy(cg,cd,sdf,radius=.12,n_g=7)
        for order in (0,1,2):
            cfg=dict(t1=2.,n_g=7,derivative_order=order)
            base=cpp_energy.joint_energy(controls,targets,weights,**cfg)
            out=cpp_energy.joint_energy(controls,targets,weights,sdf=sdf,radius=.12,wall_weight=3.,**cfg)
            self.assertAlmostEqual(out[0]-base[0],6*term[0],places=12)
            if order>=1:np.testing.assert_allclose(out[1]-base[1],np.tile(3*term[1],2),atol=1e-11)
            if order==2:
                H=sparse.csc_matrix(out[2],shape=(42,42))-sparse.csc_matrix(base[2],shape=(42,42))
                np.testing.assert_allclose(H.toarray(),sparse.block_diag([3*term[2]]*2).toarray(),atol=1e-11)


if __name__=='__main__':unittest.main()
