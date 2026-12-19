"""Independent symbolic checks of the attraction definition and derivatives."""
import unittest
import sympy as sp


class TestAttractionSymbolic(unittest.TestCase):
    def test_c2_join_and_scalar_derivatives(self):
        rho, R = sp.symbols('rho R', positive=True)
        value = (rho-R)**3/3
        self.assertEqual(sp.diff(value, rho), (rho-R)**2)
        self.assertEqual(sp.simplify(sp.diff(value, rho, 2)-2*(rho-R)), 0)
        for order in range(3):
            self.assertEqual(sp.limit(sp.diff(value, rho, order), rho, R, dir='+'), 0)

    def test_expanded_control_chain(self):
        u, v = sp.symbols('u v', real=True)
        R = sp.symbols('R', positive=True)
        delta = [sp.Function(name)(u, v) for name in ('x', 'y')]
        rho = sp.sqrt(sum(z*z for z in delta))
        value = (rho-R)**3/3
        radial_u = sum(z*sp.diff(z, u) for z in delta)
        radial_v = sum(z*sp.diff(z, v) for z in delta)
        gradient = (rho-R)**2/rho*radial_u
        hessian = (2*(rho-R)/rho**2-(rho-R)**2/rho**3)*radial_u*radial_v
        hessian += (rho-R)**2/rho*sum(sp.diff(z,u)*sp.diff(z,v)+z*sp.diff(z,u,v) for z in delta)
        self.assertEqual(sp.simplify(sp.diff(value,u)-gradient), 0)
        self.assertEqual(sp.simplify(sp.diff(value,u,v)-hessian), 0)


if __name__ == '__main__':
    unittest.main()
