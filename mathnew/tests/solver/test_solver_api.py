import unittest
import numpy as np
from mathnew.solver import solve, Trajectory


class SolverApiTests(unittest.TestCase):
    def run_plan(self, velocity=None, t1=2., start=(0.,0.), target=(3.,1.)):
        cg = np.linspace(start,target,7)[None]
        cd = np.array([[.005,.05,.15,.3,.5,.7,.9]])
        return solve(cg,cd,np.array([target]),t1=t1,starts=np.array([start]),
                     velocities=None if velocity is None else np.array([velocity]),
                     pair_weight=0.,wall_weight=0.,solver_params={'max_iterations':5})

    def test_handoff_after_optimization_with_changed_duration_and_goal(self):
        old = self.run_plan()['trajectories'][0]
        p,v = old.evaluate([.7])
        new = self.run_plan(v[0],t1=3.5,start=p[0],target=(-2.,2.))
        initial = new['initial'][0]
        for tr in (Trajectory(initial[:14].reshape(7,2),initial[14:],3.5),new['trajectories'][0]):
            pp,vv = tr.evaluate([0.])
            np.testing.assert_allclose(pp,p,atol=1e-12)
            np.testing.assert_allclose(vv,v,atol=1e-12)

    def test_stationary_handoff(self):
        tr = self.run_plan((0.,0.))['trajectories'][0]
        np.testing.assert_allclose(tr.evaluate([0.])[1],0.,atol=1e-12)

    def test_first_position_is_exact_at_interior_d0(self):
        tr = self.run_plan()['trajectories'][0]
        np.testing.assert_allclose(tr.evaluate([0.])[0],[[0.,0.]],atol=1e-12)

    def test_joint_interactions_preserve_both_agents_seams(self):
        cg = np.stack([np.linspace([0.,y],[3.,y],7) for y in (0.,2.)])
        cd = np.tile([.005,.05,.15,.3,.5,.7,.9],(2,1))
        starts = np.array([[0.,0.],[0.,2.]])
        velocities = np.array([[.3,.1],[.1,-.1]])
        output = solve(cg,cd,np.array([[3.,0.],[3.,2.]]),t1=2.,starts=starts,
                       velocities=velocities,wall_weight=0.,
                       centers=np.array([[0.,0.]]), # disabled wall has no checks
                       groups=[dict(agents=[0,1],time_window=[.2,1.8])],
                       solver_params={'max_iterations':4})
        for i,tr in enumerate(output['trajectories']):
            p,v = tr.evaluate([0.])
            np.testing.assert_allclose(p[0],starts[i],atol=1e-12)
            np.testing.assert_allclose(v[0],velocities[i],atol=1e-12)

    def test_incompatible_zero_time_derivative_raises(self):
        with self.assertRaisesRegex(ValueError,'Nonzero handoff'):
            solve(np.linspace([0.,0.],[3.,1.],7)[None],np.full((1,7),.005),
                  np.array([[3.,1.]]),t1=2.,velocities=np.array([[1.,0.]]))

    def test_invalid_duration(self):
        with self.assertRaises(ValueError): self.run_plan(t1=0.)


if __name__ == '__main__': unittest.main()
