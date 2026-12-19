"""Symbolic checks for Section 15, independent of production evaluation."""
import unittest
import sympy as sp


class TestPairEnergySymbolic(unittest.TestCase):
    def test_barrier_and_c2_join(self):
        d,h=sp.symbols('d h',positive=True)
        value=-(d-h)**2*sp.log(d/h)
        first=-2*(d-h)*sp.log(d/h)-(d-h)**2/d
        second=-2*sp.log(d/h)-4*(d-h)/d+(d-h)**2/d**2
        self.assertEqual(sp.simplify(sp.diff(value,d)-first),0)
        self.assertEqual(sp.simplify(sp.diff(value,d,2)-second),0)
        for order in range(3):
            self.assertEqual(sp.limit(sp.diff(value,d,order),d,h,dir='-'),0)
        self.assertEqual(sp.limit(value,d,0,dir='+'),sp.oo)

    def test_distance_and_full_control_chain_rule(self):
        u,v=sp.symbols('u v',real=True)
        r=sp.symbols('r',positive=True)
        delta=[sp.Function(name)(u,v) for name in ('x','y')]
        rho=sp.sqrt(sum(z*z for z in delta))
        d=sp.symbols('d',real=True)
        barrier=sp.Function('b')(d)
        e=barrier.subs(d,rho-r)
        b1=sp.diff(barrier,d).subs(d,rho-r)
        b2=sp.diff(barrier,d,2).subs(d,rho-r)
        inner_u=sum(z*sp.diff(z,u) for z in delta)
        inner_v=sum(z*sp.diff(z,v) for z in delta)
        expected_g=b1/rho*inner_u
        expected_h=(b2/rho**2-b1/rho**3)*inner_u*inner_v+b1/rho*sum(
            sp.diff(z,u)*sp.diff(z,v)+z*sp.diff(z,u,v) for z in delta)
        self.assertEqual(sp.simplify(sp.diff(e,u)-expected_g),0)
        self.assertEqual(sp.simplify(sp.diff(e,u,v)-expected_h),0)

    def test_expanded_spatial_and_temporal_control_derivatives(self):
        # Generic smooth basis functions, rather than a particular knot table.
        P=sp.symbols('P0:3'); d=sp.symbols('d0:2'); T=sp.symbols('T0:2')
        s=sp.symbols('s'); g=sum(t*c for t,c in zip(T,d))
        N=[sp.Function(f'N{i}')(s) for i in range(3)]
        value=sum(p*n.subs(s,g) for p,n in zip(P,N))
        for i in range(3):
            self.assertEqual(sp.simplify(sp.diff(value,P[i])-N[i].subs(s,g)),0)
            for j in range(2):
                expected=sp.diff(N[i],s).subs(s,g)*T[j]
                self.assertEqual(sp.simplify(sp.diff(value,P[i],d[j])-expected),0)
        for j in range(2):
            expected=T[j]*sum(p*sp.diff(n,s).subs(s,g) for p,n in zip(P,N))
            self.assertEqual(sp.simplify(sp.diff(value,d[j])-expected),0)
            for h in range(2):
                expected=T[j]*T[h]*sum(p*sp.diff(n,s,2).subs(s,g) for p,n in zip(P,N))
                self.assertEqual(sp.simplify(sp.diff(value,d[j],d[h])-expected),0)


if __name__=='__main__':
    unittest.main()
