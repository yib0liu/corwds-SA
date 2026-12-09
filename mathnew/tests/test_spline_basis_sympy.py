"""Check every documented polynomial using exact SymPy arithmetic."""

from pathlib import Path
import re
import unittest

import sympy as sp


DOCUMENT = Path(__file__).resolve().parents[1] / 'docs' / 'BSPLINE_COEFFICIENTS_EN.md'
S, U = sp.symbols('s u')


def documented_coefficients():
    tables = {}
    for section in DOCUMENT.read_text().split('### n = ')[1:]:
        n = int(section.splitlines()[0])
        rows = re.findall(r'^\| (\d+) \| (\d+) \| (.*?) \|$', section, re.M)
        tables[n] = {(int(r), int(i)): tuple(sp.Rational(c) for c in values.split(' | '))
                     for r, i, values in rows}
    return tables


class TestSplineBasisSympy(unittest.TestCase):
    def test_all_documented_polynomials_and_derivatives(self):
        tables = documented_coefficients()
        self.assertEqual(set(tables), set(range(5, 16)))
        for n, rows in tables.items():
            m = n - 4
            knots = (sp.S.Zero,)*5 + tuple(sp.Rational(j, m) for j in range(1, m)) + (sp.S.One,)*5
            references = [sp.bspline_basis(4, knots, i, S) for i in range(n)]
            self.assertEqual(set(rows), {(r, i) for r in range(m) for i in range(r, r+5)})
            pieces = []
            for r in range(m):
                local = [sp.S.Zero] * n
                midpoint = sp.Rational(2*r+1, 2*m)
                for i in range(r, r+5):
                    coefficients = rows[r, i]
                    self.assertEqual(len(coefficients), 5)
                    local[i] = sum(c*U**j for j, c in enumerate(coefficients))
                for i in range(n):
                    reference = next(expr for expr, condition in references[i].args
                                     if condition.subs(S, midpoint))
                    for derivative in range(5):
                        actual = m**derivative * sp.diff(local[i], U, derivative)
                        expected = sp.diff(reference, S, derivative).subs(S, (r+U)/m)
                        self.assertEqual(sp.expand(actual-expected), 0,
                                         (n, r, i, derivative))
                self.assertEqual(sp.expand(sum(local)), 1)
                pieces.append(local)
            self.assertEqual([p.subs(U, 0) for p in pieces[0]], [1]+[0]*(n-1))
            self.assertEqual([p.subs(U, 1) for p in pieces[-1]], [0]*(n-1)+[1])
            for r in range(1, m):
                for i in range(n):
                    for derivative in range(4):
                        left = sp.diff(pieces[r-1][i], U, derivative).subs(U, 1)
                        right = sp.diff(pieces[r][i], U, derivative).subs(U, 0)
                        self.assertEqual(left, right, (n, r, i, derivative))


if __name__ == '__main__':
    unittest.main()
