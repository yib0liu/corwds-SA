"""Independent checks of every explicit cubic coefficient and both backends."""
from pathlib import Path
import re
import unittest
import numpy as np
from scipy.interpolate import BSpline
import sympy as sp
import torch
from mathnew.src import bspline
from mathnew._cpp import bspline as cpp
from mathnew.src.spline_basis.cubic_coefficients import COEFFICIENTS


class TestCubicBasis(unittest.TestCase):
    def test_documented_coefficients_and_continuity(self):
        doc = (Path(__file__).resolve().parents[1]/'docs/CUBIC_BSPLINE_COEFFICIENTS_EN.md').read_text()
        u = sp.Symbol('u')
        sections = doc.split('### n = ')[1:]
        self.assertEqual(len(sections),11)
        for section in sections:
            n = int(section.splitlines()[0])
            m = n-3
            rows = re.findall(r'^\| (\d+) \| (\d+) \| (.*?) \|$',section,re.M)
            self.assertEqual(len(rows),m*4)
            pieces = [[sp.S.Zero]*n for _ in range(m)]
            reference = BSpline(bspline.knots(n,4),np.eye(n),3)
            for r,i,values in rows:
                r,i = int(r),int(i)
                c = tuple(sp.Rational(v) for v in values.split(' | '))
                self.assertEqual(len(c),4)
                np.testing.assert_array_equal(np.array(c,dtype=float),COEFFICIENTS[n][r][i-r])
                pieces[r][i] = sum(v*u**j for j,v in enumerate(c))
                # Four distinct interior samples determine a cubic uniquely.
                for value in (.13,.37,.61,.89):
                    self.assertAlmostEqual(float(pieces[r][i].subs(u,value)),
                                           reference((r+value)/m)[i],places=13)
            for r in range(m):
                self.assertEqual(sp.expand(sum(pieces[r])),1)
                if r:
                    for i in range(n):
                        for d in range(3):
                            self.assertEqual(sp.diff(pieces[r-1][i],u,d).subs(u,1),
                                             sp.diff(pieces[r][i],u,d).subs(u,0))

    def test_python_cpp_scipy_at_knots_and_neighbors(self):
        for n in range(5,16):
            knots = bspline.knots(n,4)
            breaks = np.arange(1,n-3)/(n-3)
            s = np.r_[0.,1.,np.linspace(0,1,101),breaks,
                      np.nextafter(breaks,0),np.nextafter(breaks,1)]
            reference = BSpline(knots,np.eye(n),3)
            for d in range(4):
                expected = reference(s,nu=d)
                for actual in (bspline.basis(torch.from_numpy(s),n,4,d),
                               cpp.basis(s,n=n,k=4,derivative=d)):
                    np.testing.assert_allclose(actual,expected,atol=2e-9,rtol=3e-12)
            for shape in ((),(0,2),(2,3)):
                a = np.full(shape,.37)
                self.assertEqual(cpp.basis(a,n=n,k=4).shape,shape+(n,))
                self.assertEqual(bspline.basis(torch.from_numpy(a),n,4).shape,shape+(n,))


if __name__ == '__main__':
    unittest.main()
