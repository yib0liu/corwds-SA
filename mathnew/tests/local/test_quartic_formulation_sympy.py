"""Verify the displayed quartic formulas with exact symbolic arithmetic.

Read the two Markdown documents, including basis pieces, expanded curves,
and all control derivative blocks. References use SymPy B-splines and
independent differentiation of a general quartic polynomial composition.
"""

from pathlib import Path
import re
import unittest

import sympy as sp

from mathnew.tests.local import test_time_reparameterization_sympy as cubic


SPATIAL = (Path(__file__).resolve().parents[2] / 'docs' /
           'SPATIAL_BSPLINE_FORMULATION_EN.md').read_text()
TIME = cubic.DOCUMENT
s, t1, P = cubic.s, cubic.t1, cubic.P
BREAKS = tuple(sp.Rational(i, 3) for i in range(4))
KNOTS = (sp.S.Zero,)*5 + BREAKS[1:3] + (sp.S.One,)*5
BASES = [sp.bspline_basis(4, KNOTS, i, s) for i in range(7)]
REFERENCE = [
    [next(expr for expr, condition in basis.args
          if condition.subs(s, (left + right)/2)) for basis in BASES]
    for left, right in zip(BREAKS, BREAKS[1:])
]


def interval(text):
    bounds = re.split(r'(<=|<)', text.strip().rstrip('.').replace(r'\le', '<='))
    assert len(bounds) == 5, f'Unexpected interval: {text}'
    return (cubic.math_expr(bounds[0]), bounds[1], cubic.math_expr(bounds[2]),
            bounds[3], cubic.math_expr(bounds[4]))


def normalized_control_document(document):
    # The existing symbolic reader separates spatial/temporal families by argument.
    document = re.sub(r"\{N_([ijkr])\^[gd]\}('+)", r'N_\1\2', document)
    return re.sub(r'N_([ijkr])\^[gd]', r'N_\1', document)


class TestQuarticFormulationSympy(unittest.TestCase):
    def assert_identity(self, actual, expected):
        self.assertEqual(sp.expand(actual - expected), 0)

    def test_knot_vectors_and_displayed_basis(self):
        for document, number in ((SPATIAL, '4.2'), (TIME, '5.3')):
            knot_text = re.search(r'U_g=\[(.*?)\]', cubic.section(number, document))[1]
            self.assertEqual(tuple(cubic.math_expr(x) for x in knot_text.split(',')), KNOTS)
        bodies = re.findall(
            r'N\^g_\{(\d),5\}\(s\)=\s*\\begin\{cases\}(.*?)\\end\{cases\}',
            cubic.section('4.2', SPATIAL), re.S,
        )
        self.assertEqual(len(bodies), 7)
        documented = [[sp.S.Zero]*7 for _ in range(3)]
        for index, body in bodies:
            for row in body.strip().split('\\\\'):
                expression, condition = row.split(',&')
                value = cubic.math_expr(expression)
                if r'\text{otherwise}' in condition:
                    self.assertEqual(value, 0)
                    continue
                bounds = interval(condition)
                span = BREAKS.index(bounds[0])
                self.assertEqual(bounds, (BREAKS[span], '<=', s,
                                         '<=' if span == 2 else '<', BREAKS[span+1]))
                documented[span][int(index)] = value
        for span in range(3):
            for i in range(7):
                self.assert_identity(documented[span][i], REFERENCE[span][i])
            self.assert_identity(sum(documented[span]), 1)
        self.assertEqual([p.subs(s, 0) for p in documented[0]], [1,0,0,0,0,0,0])
        self.assertEqual([p.subs(s, 1) for p in documented[2]], [0,0,0,0,0,0,1])
        for span in (1, 2):
            for i in range(7):
                for order in range(4):
                    self.assert_identity(
                        sp.diff(documented[span-1][i], s, order).subs(s, BREAKS[span]),
                        sp.diff(documented[span][i], s, order).subs(s, BREAKS[span]),
                    )

    def test_expanded_spatial_and_reparameterized_curves(self):
        spatial_blocks = re.findall(r'\$\$(.*?)\$\$', cubic.section('6.2', SPATIAL), re.S)
        derivative_blocks = [block for block in spatial_blocks if r'\begin{cases}' in block]
        self.assertEqual(len(derivative_blocks), 2)
        spatial_cases = [cubic.pieces('5.2', SPATIAL, 3)] + [
            cubic.pieces('check', '### check derivative\n$$'+block+'$$', 3)
            for block in derivative_blocks
        ]
        for order in range(3):
            for span in range(3):
                gamma = sum(REFERENCE[span][i]*P[i] for i in range(7))
                self.assert_identity(spatial_cases[order][span][0], sp.diff(gamma, s, order))
                bounds = (BREAKS[span], '<=', s,
                          '<=' if span == 2 else '<', BREAKS[span+1])
                self.assertEqual(spatial_cases[order][span][1], bounds)
        for order in range(2):
            time_cases = cubic.pieces(f'5.{3+order}', TIME, 3)
            for span in range(3):
                gamma = sum(REFERENCE[span][i]*P[i] for i in range(7))
                expected = gamma if order == 0 else sp.diff(gamma, s)*cubic.st
                self.assert_identity(time_cases[span][0], expected)
                bounds = (BREAKS[span], '<=', s,
                          '<=' if span == 2 else '<', BREAKS[span+1])
                self.assertEqual(time_cases[span][1], bounds)

    def test_displayed_basis_derivatives_through_order_four(self):
        rows = [line.split('|')[1:-1] for line in cubic.section('6.2', SPATIAL).splitlines()
                if line.startswith('| $[')]
        self.assertEqual(len(rows), 15)
        for row_number, row in enumerate(rows):
            span = row_number//5
            i = int(row[1])
            self.assertEqual(i, span+row_number%5)
            self.assertEqual(len(row), 6)
            for order, cell in zip((1,2,3,4), row[2:]):
                self.assert_identity(cubic.math_expr(cell.strip().strip('$')),
                                     sp.diff(REFERENCE[span][i], s, order))
        self.assertNotEqual(sp.diff(REFERENCE[0][0],s,4), sp.diff(REFERENCE[1][0],s,4))

    def test_all_control_derivative_blocks(self):
        # h is a time increment; x,y perturb two temporal control coordinates.
        h,x,y = sp.symbols('h x y')
        C = sp.symbols('C0:5')
        J,K = sp.symbols('J0:2'),sp.symbols('K0:2')
        increment = cubic.gt*h
        increment += x*(J[0]+J[1]*h/t1)
        increment += y*(K[0]+K[1]*h/t1)
        polynomial = sp.Poly(sp.expand(sum(C[r]*increment**r/sp.factorial(r)
                                          for r in range(5))),h,x,y)
        Ns,Nt,Pc,Dc = (cubic.spatial_basis,cubic.temporal_basis,
                       cubic.spatial_controls,cubic.temporal_controls)
        i,j,k = (cubic.indices[name] for name in 'ijk')
        substitutions = {
            cubic.gt: sum(Nt[r,1]*Dc[r] for r in range(7))/t1,
            **{J[r]: Nt[j,r] for r in range(2)},
            **{K[r]: Nt[k,r] for r in range(2)},
        }
        def expected(time_order,j_order,k_order,spatial=False):
            value = polynomial.coeff_monomial(h**time_order*x**j_order*y**k_order)
            value *= sp.factorial(time_order)*sp.factorial(j_order)*sp.factorial(k_order)
            value = value.subs(substitutions, simultaneous=True)
            return value.subs({C[r]: Ns[i,r] if spatial else
                               sum(Pc[n]*Ns[n,r] for n in range(7))
                               for r in range(5)}, simultaneous=True)

        doc = normalized_control_document(TIME)
        evaluation, = cubic.control_formulas('6.7',doc)
        jacobian_g,jacobian_d = cubic.control_formulas('6.8',doc)
        hessian_gd,hessian_dd = cubic.control_formulas('6.9',doc)
        for order in range(2):
            self.assert_identity(evaluation[order],expected(order,0,0))
            self.assert_identity(jacobian_g[order],cubic.delta*expected(order,0,0,True))
            self.assert_identity(jacobian_d[order],expected(order,1,0))
            self.assert_identity(hessian_gd[order],cubic.delta*expected(order,1,0,True))
            self.assert_identity(hessian_dd[order],expected(order,1,1))
            self.assert_identity(hessian_dd[order].subs(k,j),expected(order,2,0))
            for first,second in ((0,0),(0,3),(6,6)):
                self.assertEqual(sp.diff(evaluation[order],Pc[first],Pc[second]),0)


if __name__ == '__main__':
    unittest.main()
