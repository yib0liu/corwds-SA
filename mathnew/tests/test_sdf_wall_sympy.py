"""Symbolic verification of circle-softmin and the sampled wall barrier."""
import unittest
import sympy as sp


class TestSDFWallSympy(unittest.TestCase):
    def test_circle_and_softmin_spatial_derivatives(self):
        x,y=sp.symbols('x y',real=True)
        rho=sp.sqrt(x*x+y*y)
        self.assertEqual(sp.simplify(sp.diff(rho,x,2)-y*y/rho**3),0)
        self.assertEqual(sp.simplify(sp.diff(rho,y,2)-x*x/rho**3),0)
        self.assertEqual(sp.simplify(sp.diff(rho,x,y)+x*y/rho**3),0)
        f=sp.symbols('f0:3',real=True)
        beta=sp.Symbol('beta',positive=True)
        total=sum(sp.exp(-beta*d) for d in f)
        F=-sp.log(total)/beta
        alpha=[sp.exp(-beta*d)/total for d in f]
        for i in range(3):
            self.assertEqual(sp.simplify(sp.diff(F,f[i])-alpha[i]),0)
            for j in range(3):
                expected=-beta*((alpha[i] if i==j else 0)-alpha[i]*alpha[j])
                self.assertEqual(sp.simplify(sp.diff(F,f[i],f[j])-expected),0)

    def test_barrier_derivatives_and_c2_join(self):
        d,h=sp.symbols('d h',positive=True)
        b=-(d-h)**2*sp.log(d/h)
        first=-2*(d-h)*sp.log(d/h)-(d-h)**2/d
        second=-2*sp.log(d/h)-4*(d-h)/d+(d-h)**2/d**2
        self.assertEqual(sp.simplify(sp.diff(b,d)-first),0)
        self.assertEqual(sp.simplify(sp.diff(b,d,2)-second),0)
        for order in range(3):
            self.assertEqual(sp.limit(sp.diff(b,d,order),d,h,dir='-'),0)
        self.assertEqual(sp.limit(b,d,0,dir='+'),sp.oo)

    def test_generic_sdf_control_gradient_hessian(self):
        x,y=sp.symbols('x y',real=True)
        controls=sp.symbols('P0x P0y P1x P1y',real=True)
        N=sp.symbols('N0 N1',real=True)
        R,h,w=sp.symbols('R h w',positive=True)
        # The arbitrary second-order jet represents every C2 field locally.
        F0,Fx,Fy,Fxx,Fxy,Fyy=sp.symbols('F0 Fx Fy Fxx Fxy Fyy',real=True)
        F=F0+Fx*x+Fy*y+(Fxx*x*x+2*Fxy*x*y+Fyy*y*y)/2
        gap=F-R
        e=-w*(gap-h)**2*sp.log(gap/h)
        point={x:N[0]*controls[0]+N[1]*controls[2],
               y:N[0]*controls[1]+N[1]*controls[3]}
        composed=e.subs(point,simultaneous=True)
        b1=-2*(gap-h)*sp.log(gap/h)-(gap-h)**2/gap
        b2=-2*sp.log(gap/h)-4*(gap-h)/gap+(gap-h)**2/gap**2
        coordinates=(x,y)
        origin=dict.fromkeys(controls,0)
        for i,P in enumerate(controls):
            a=coordinates[i%2]
            expected=w*N[i//2]*b1*sp.diff(F,a)
            self.assertEqual(sp.simplify((sp.diff(composed,P)-expected.subs(point,simultaneous=True)).subs(origin)),0)
            for j,Q in enumerate(controls):
                b=coordinates[j%2]
                expected=w*N[i//2]*N[j//2]*(b2*sp.diff(F,a)*sp.diff(F,b)+b1*sp.diff(F,a,b))
                self.assertEqual(sp.simplify((sp.diff(composed,P,Q)-expected.subs(point,simultaneous=True)).subs(origin)),0)
        d0=sp.Symbol('d0')
        self.assertEqual(sp.diff(composed,d0),0)
        self.assertEqual(sp.diff(composed,controls[0],d0),0)



if __name__=='__main__':unittest.main()
