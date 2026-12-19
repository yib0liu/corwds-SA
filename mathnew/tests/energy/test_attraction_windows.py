"""Independent JSON windows use the explicit C++ derivatives and original motion."""
import unittest
import numpy as np
import torch
from scipy import sparse
from mathnew.src import attraction, reparam_curve
from mathnew.tests.energy.test_pair_collision import fixture
from mathnew.scripts.build_attraction_groups import choose_groups


class TestAttractionWindows(unittest.TestCase):
    def test_cpp_window_sum_matches_autograd(self):
        groups=[dict(agents=[0,2],time_window=[.1,.7]),
                dict(agents=[1,2],time_window=[1.3,2.])]
        terms=attraction.window_terms(groups,t1=2.3,agents=3,sample_dt=.3)
        for nd in (7,15):
            ng=5;x=fixture(ng,nd);z=torch.tensor(x.ravel(),dtype=torch.float64,requires_grad=True)
            def reference(flat):
                value=flat.sum()*0.
                for term in terms:
                    times=torch.tensor(term['times'],dtype=torch.float64)
                    w=torch.zeros_like(times);w[:-1]+=torch.diff(times)/2;w[1:]+=torch.diff(times)/2
                    points=[reparam_curve.evaluate(times,row[:2*ng].reshape(ng,2),row[2*ng:],2.3,
                        n_g=ng,n_d=nd,k_g=5)[0] for row in flat.reshape(3,-1)]
                    for a,b in term['pairs']:
                        excess=torch.linalg.vector_norm(points[a]-points[b],dim=-1)-2.
                        value+=(w*torch.where(excess>0,excess**3/3,0.)).sum()
                return value
            expected=(reference(z).item(),torch.autograd.functional.jacobian(reference,z).numpy(),
                      torch.autograd.functional.hessian(reference,z).numpy())
            cfg=dict(terms=terms,t1=2.3,n_g=ng,n_d=nd,k_g=5)
            e,g,h=attraction.evaluate(x,**cfg)
            for actual,want in zip((e,g,sparse.csc_matrix(h,shape=(x.size,x.size)).toarray()),expected):
                np.testing.assert_allclose(actual,want,rtol=2e-9,atol=2e-9)
            for order in (0,1):
                v,j,csc=attraction.evaluate(x,derivative_order=order,**cfg)
                self.assertEqual(v,e)
                if order:np.testing.assert_allclose(j,g)
                else:self.assertEqual(j.size,0)
                self.assertEqual(len(csc[0]),0)
        nodes=attraction.time_nodes(dict(terms=terms))
        self.assertTrue(np.all((nodes<=.7)|(nodes>=1.3)))
        for term in terms:self.assertTrue(set(term['times']).issubset(set(nodes)))

    def test_invalid_json_windows_raise(self):
        for group in [dict(agents=[0,0],time_window=[0.,1.]),dict(agents=[0,3],time_window=[0.,1.]),
                      dict(agents=[0,1],time_window=[-1.,1.]),dict(agents=[0,1],time_window=[0.,41.]),
                      dict(agents=[0,1],time_window=[2.,1.])]:
            with self.assertRaises(ValueError):attraction.window_terms([group],t1=40.,agents=3)

    def test_selection_uses_separate_close_encounters(self):
        t=np.linspace(0.,10.,101);p=np.zeros((4,len(t),2))
        p[1,:,1]=1.+.1*(t-2.)**2;p[2:,:,0]=20.;p[3,:,1]=1.+.1*(t-8.)**2
        original=p.copy()
        groups,_=choose_groups(p,t,[2,2],2.,123)
        by_ids={tuple(g['agents']):g['time_window'] for g in groups}
        np.testing.assert_allclose(by_ids[(0,1)],[1.,3.],atol=1e-12)
        np.testing.assert_allclose(by_ids[(2,3)],[7.,9.],atol=1e-12)
        np.testing.assert_array_equal(p,original)


if __name__=='__main__':unittest.main()
