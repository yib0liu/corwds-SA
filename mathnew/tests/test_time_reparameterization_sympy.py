"""Exact symbolic checks of TIME_REPARAMETERIZATION_EN.md, Sections 3–7.

Read the displayed formulas from Markdown; derive references independently
with SymPy's cubic B-splines and differentiation. All comparisons use exact
rational arithmetic. P_i denotes either coordinate of a spatial control point.

Run from crowds-SA:
    python -m unittest discover -s mathnew/tests -p test_time_reparameterization_sympy.py -v
"""

from pathlib import Path
import re
import unittest

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application, parse_expr, standard_transformations,
)


DOCUMENT = (Path(__file__).resolve().parents[1] / "docs" /
            "TIME_REPARAMETERIZATION_EN.md").read_text(encoding="utf-8")
t, s = sp.symbols("t s", real=True)
t1 = sp.Symbol("t1", positive=True)
st, stt, gt, gtt, a, b, c = sp.symbols("st stt gt gtt a b c", real=True)
Ni, Nis, Niss, Nj, Njs, Njss, Nk, delta = sp.symbols(
    "Ni Nis Niss Nj Njs Njss Nk delta", real=True,
)
d = sp.symbols("d0:7", real=True)
P = sp.symbols("P0:7", real=True)
SYMBOLS = {str(x): x for x in (
    t, s, t1, st, stt, gt, gtt, a, b, c,
    Ni, Nis, Niss, Nj, Njs, Njss, Nk, delta, *d, *P,
)}


def math_expr(latex):
    """Read this document's scalar arithmetic, not general-purpose LaTeX.

    a, b, c are one coordinate of gamma', gamma'', gamma'''; delta is one
    entry of the identity matrix. Unsupported notation fails instead of being skipped.
    """
    substitutions = {
        r"\gamma'''": "c", r"\gamma''": "b", r"\gamma'": "a",
        r"{N^g_{i,4}}''(s)": "Niss",
        r"{N^g_{i,4}}'(s)": "Nis",
        r"N^g_{i,4}(s)": "Ni",
        r"{N^d_{j,4}}''(t/t_1)": "Njss",
        r"{N^d_{j,4}}'(t/t_1)": "Njs",
        r"N^d_{j,4}(t/t_1)": "Nj",
        r"N^d_{k,4}(t/t_1)": "Nk",
        "I_2": "delta", r"\mathbf0": "0",
        r"\ddot s(t)": "stt", r"\dot s(t)": "st", "s(t)": "s",
        r"\ddot s": "stt", r"\dot s": "st",
        r"\ddot g(t)": "gtt", r"\dot g(t)": "gt",
        r"\ddot g": "gtt", r"\dot g": "gt", "t_1": "t1",
        **{rf"\mathbf P_{i}": f"P{i}" for i in range(7)},
        **{f"d_{i}": f"d{i}" for i in range(7)},
    }
    for source, target in substitutions.items():
        latex = latex.replace(source, f" {target} ")
    latex = latex.replace(r"\,", " ")
    latex = re.sub(r"\\(?:bigl|bigr|left|right|quad)\b", "", latex)
    latex = latex.replace(r"\\", " ").replace("&", " ").strip().rstrip(".,")
    # TeX permits both braced arguments (\frac{12}{t_1}) and single tokens
    # (\tfrac32). Process innermost fractions first.
    fraction = r"\\(?:tfrac|frac)\s*(\{[^{}]*\}|[a-zA-Z0-9])\s*(\{[^{}]*\}|[a-zA-Z0-9])"
    while re.search(fraction, latex):
        latex = re.sub(
            fraction,
            lambda m: f"(({m[1].strip('{}')})/({m[2].strip('{}')}))",
            latex,
        )
    latex = latex.translate(str.maketrans({"{": "(", "}": ")", "[": "(", "]": ")"}))
    latex = " ".join(latex.replace("^", "**").split())
    assert re.fullmatch(r"[\w\s()+*/.\-]+", latex), f"Unsupported math: {latex}"
    assert set(re.findall(r"[A-Za-z_]\w*", latex)) <= SYMBOLS.keys(), latex
    result = parse_expr(
        latex, local_dict=SYMBOLS,
        transformations=standard_transformations + (implicit_multiplication_application,),
    )
    assert not result.has(sp.Float), f"Expected exact arithmetic: {result}"
    return result


def section(number, document=DOCUMENT):
    match = re.search(
        rf"^### {re.escape(number)} [^\n]*\n(.*?)(?=^#|\Z)",
        document, re.MULTILINE | re.DOTALL,
    )
    assert match, f"Missing section {number}"
    return match[1]


def pieces(number, document=DOCUMENT):
    """Read all four expressions, outer factors, and interval conditions."""
    blocks = [block for block in re.findall(r"\$\$(.*?)\$\$", section(number, document), re.S)
              if r"\begin{cases}" in block]
    assert len(blocks) == 1, f"Section {number}: expected one cases block, got {len(blocks)}"
    prefix, body = blocks[0].split(r"\begin{cases}")
    factor = prefix.rsplit("=", 1)[1].strip()
    factor = math_expr(factor) if factor else sp.S.One
    body = body.split(r"\end{cases}")[0]
    rows = re.split(r"\\\\\[12pt\]", body)
    assert len(rows) == 4, f"Section {number}: expected four pieces, got {len(rows)}"
    result = []
    for row in rows:
        match = re.fullmatch(
            r"\s*\\begin\{aligned\}(.*?)\\end\{aligned\}\s*&(.*?)\s*", row, re.S
        )
        assert match, f"Unparsed piece in section {number}: {row}"
        bounds = re.split(r"(<=|<)", match[2].replace(r"\le", "<="))
        assert len(bounds) == 5, f"Unparsed interval: {match[2]}"
        result.append((factor * math_expr(match[1]), (
            math_expr(bounds[0]), bounds[1], math_expr(bounds[2]),
            bounds[3], math_expr(bounds[4]),
        )))
    return result


def boxed_derivatives(number):
    block, = re.findall(
        r"\\boxed\{\s*\\begin\{aligned\}(.*?)\\end\{aligned\}\s*\}",
        section(number), re.S,
    )
    # A continuation row starts with '&', whereas a new equation has a left side.
    equations = re.split(r"\\\\\s*(?=\\(?:dot|ddot))", block)
    assert len(equations) == 2, f"Section {number}: expected two derivatives"
    return tuple(math_expr(equation.split("&=", 1)[1]) for equation in equations)


def control_jacobians(number):
    blocks = re.findall(
        r"\\boxed\{\s*\\begin\{aligned\}(.*?)\\end\{aligned\}\s*\}",
        section(number), re.S,
    )
    block, = [block for block in blocks if r"\frac{\partial\mathbf p}" in block]
    rows = re.split(r"\\\\\s*(?=\\frac\{\\partial)", block)
    assert len(rows) == 3, f"Section {number}: expected three Jacobians"
    return tuple(math_expr(row.split("&=", 1)[1]) for row in rows)


knots = tuple(math_expr(x) for x in re.search(r"U_d=\[(.*?)\]", section("2.2"))[1].split(","))
breaks = tuple(sorted(set(knots)))
# SymPy takes degree = order - 1, so k=4 is degree 3.
bases = [sp.bspline_basis(3, knots, i, s) for i in range(7)]
reference = []
for left, right in zip(breaks, breaks[1:]):
    reference.append([
        next(expr for expr, condition in basis.args if condition.subs(s, (left + right) / 2))
        for basis in bases
    ])


class TestTimeReparameterizationSympy(unittest.TestCase):
    def assert_identity(self, actual, expected):
        self.assertEqual(sp.factor(actual - expected), 0)

    def test_document_intervals_and_time_scaling(self):
        self.assertEqual(breaks, tuple(sp.Rational(i, 4) for i in range(5)))
        for number in ("3.1", "3.2", "3.3", "5.1", "5.2", "5.3"):
            variable, scale = (t, t1) if number.startswith("3") else (s, sp.S.One)
            for i, (_, interval) in enumerate(pieces(number)):
                with self.subTest(section=number, piece=i):
                    self.assertEqual(interval, (
                        breaks[i] * scale, "<=", variable,
                        "<=" if i == 3 else "<", breaks[i + 1] * scale,
                    ))

    def test_progress_and_derivatives_from_bspline_definition(self):
        for order, number in enumerate(("3.1", "3.2", "3.3")):
            for i, (actual, _) in enumerate(pieces(number)):
                g = sum(N * control for N, control in zip(reference[i], d)).subs(s, t / t1)
                with self.subTest(derivative=order, piece=i):
                    self.assert_identity(actual, sp.diff(g, t, order))

    def test_position_and_derivatives_from_composition(self):
        S = sp.Function("s")(t)
        for order, number in enumerate(("5.1", "5.2", "5.3")):
            for i, (actual, _) in enumerate(pieces(number)):
                gamma = sum(N * control for N, control in zip(reference[i], P))
                expected = sp.diff(gamma.subs(s, S), t, order).subs({
                    sp.diff(S, t, 2): stt, sp.diff(S, t): st, S: s,
                })
                with self.subTest(derivative=order, piece=i):
                    self.assert_identity(actual, expected)

    def test_C2_at_all_internal_knots(self):
        # The parameter map must supply continuous s, s_t, s_tt; this checks
        # that the spatial pieces themselves agree through second order.
        for number in ("3.1", "3.2", "3.3", "5.1", "5.2", "5.3"):
            expressions = [expr for expr, _ in pieces(number)]
            variable, scale = (t, t1) if number.startswith("3") else (s, sp.S.One)
            for i, knot in enumerate(breaks[1:-1]):
                with self.subTest(section=number, knot=knot):
                    self.assert_identity(
                        expressions[i].subs(variable, knot * scale),
                        expressions[i + 1].subs(variable, knot * scale),
                    )

    def test_arc_parameter_derivatives_from_implicit_identity(self):
        S, G = sp.Function("s")(t), sp.Function("g")(t)
        A = sp.Function("A")(s)
        residual = A.subs(s, S) - L * G
        replacements = {
            sp.diff(A, s).subs(s, S): q,
            sp.diff(A, s, 2).subs(s, S): qs,
            sp.diff(S, t): st, sp.diff(S, t, 2): stt,
            sp.diff(G, t): gt, sp.diff(G, t, 2): gtt,
        }
        first = sp.diff(residual, t).subs(replacements, simultaneous=True)
        second = sp.diff(residual, t, 2).subs(replacements, simultaneous=True)
        expected_st = sp.solve(first, st)[0]
        expected_stt = sp.solve(second.subs(st, expected_st), stt)[0]
        actual_st, actual_stt = boxed_derivatives("4.2")
        self.assert_identity(actual_st, expected_st)
        self.assert_identity(actual_stt, expected_stt)

    def test_arc_parameter_physical_speed_and_stop(self):
        actual_st, actual_stt = boxed_derivatives("4.2")
        velocity, acceleration = boxed_derivatives("4.3")
        ax, ay = sp.symbols("ax ay", real=True)
        speed_squared = sum(
            velocity.subs({a: coordinate, st: actual_st}) ** 2
            for coordinate in (ax, ay)
        ).subs(q, sp.sqrt(ax ** 2 + ay ** 2))
        self.assert_identity(speed_squared, L ** 2 * gt ** 2)
        self.assert_identity(actual_st.subs(gt, 0), 0)
        self.assert_identity(actual_stt.subs({gt: 0, gtt: 0}), 0)
        for derivative in (velocity, acceleration):
            self.assert_identity(
                derivative.subs({st: actual_st, stt: actual_stt}).subs({gt: 0, gtt: 0}), 0,
            )

    def test_physical_derivatives_from_chain_rule(self):
        S = sp.Function("s")(t)
        X, Y = sp.Function("x")(s), sp.Function("y")(s)
        gamma = sp.Matrix([X, Y])
        gamma_s, gamma_ss = gamma.diff(s), gamma.diff(s, 2)
        documented_p = boxed_derivatives("4.3")
        for order in (1, 2):
            derivative = gamma.subs(s, S).diff(t, order)
            for coordinate in range(2):
                actual = documented_p[order - 1].subs({
                    a: gamma_s[coordinate], b: gamma_ss[coordinate],
                })
                expected = derivative[coordinate].subs({
                    sp.diff(S, t, 2): stt, sp.diff(S, t): st, S: s,
                }).doit()
                with self.subTest(quantity="p", derivative=order, coordinate=coordinate):
                    self.assert_identity(actual, expected)

    def test_temporal_control_derivatives_from_chain_rule(self):
        control = sp.Symbol("control")
        S = sp.Function("s")(t, control)
        gamma = sp.Function("gamma")(s)
        position = gamma.subs(s, S)
        replacements = {
            sp.diff(S, t): st, sp.diff(S, t, 2): stt,
            sp.diff(S, control): r,
            sp.diff(S, t, control): rt,
            sp.diff(S, t, 2, control): rtt,
            sp.diff(gamma, s).subs(s, S): a,
            sp.diff(gamma, s, 2).subs(s, S): b,
            sp.diff(gamma, s, 3).subs(s, S): c,
        }
        for order, expression in enumerate(control_jacobians("6.4")):
            expected = sp.diff(position, t, order, control).subs(replacements, simultaneous=True)
            with self.subTest(derivative=order):
                self.assert_identity(expression, expected)

    def test_spatial_control_derivatives_from_chain_rule(self):
        control = sp.Symbol("control")
        S = sp.Function("s")(t, control)
        N, remainder = sp.Function("N")(s), sp.Function("remainder")(s)
        # One output coordinate and one control coordinate: delta is the
        # corresponding identity-matrix entry (0 or 1).
        gamma = delta * control * N + remainder
        position = gamma.subs(s, S)
        replacements = {
            sp.diff(S, t): st, sp.diff(S, t, 2): stt,
            sp.diff(S, control): Si,
            sp.diff(S, t, control): Ui,
            sp.diff(S, t, 2, control): Vi,
            S: s,
        }
        spatial = {
            a: sp.diff(gamma, s), b: sp.diff(gamma, s, 2), c: sp.diff(gamma, s, 3),
            Ni: N, Nis: sp.diff(N, s), Niss: sp.diff(N, s, 2),
        }
        for order, expression in enumerate(control_jacobians("6.3")):
            expected = sp.diff(position, t, order, control).subs(replacements, simultaneous=True).doit()
            with self.subTest(derivative=order):
                self.assert_identity(expression.subs(spatial), expected)

    def test_documented_endpoint_formulas(self):
        endpoint_block, = re.findall(
            r"\$\$\s*\\begin\{aligned\}(.*?)\\end\{aligned\}\s*\$\$", section("7.2"), re.S
        )
        endpoint_rows = re.split(r",&|,\\\\", endpoint_block)
        self.assertEqual(len(endpoint_rows), 4)
        for row, (number, piece, time) in zip(endpoint_rows, (
            ("3.1", 0, 0), ("3.1", 3, t1), ("3.2", 0, 0), ("3.2", 3, t1),
        )):
            with self.subTest(endpoint=row.split("&=")[0].strip()):
                actual = math_expr(row.split("&=", 1)[1])
                self.assert_identity(actual, pieces(number)[piece][0].subs(t, time))
        final_acceleration = re.search(r"\\ddot g\(t_1\)=(.*?)\$\$", section("7.2"), re.S)[1]
        self.assert_identity(math_expr(final_acceleration), pieces("3.3")[-1][0].subs(t, t1))

    def test_stopping_and_stationary_interval(self):
        self.assert_identity(pieces("5.1")[-1][0].subs(s, 1), P[-1])
        self.assert_identity(pieces("5.2")[-1][0].subs({s: 1, st: 0}), 0)
        # A stationary continuation requires zero parameter acceleration too.
        acceleration = pieces("5.3")[-1][0].subs({s: 1, st: 0})
        self.assert_identity(acceleration, 12 * (P[-1] - P[-2]) * stt)
        self.assert_identity(acceleration.subs(stt, 0), 0)
        for derivative in boxed_derivatives("4.3"):
            self.assert_identity(derivative.subs({st: 0, stt: 0}), 0)

    def test_detects_changed_coefficients_and_missing_chain_factors(self):
        # Deliberately corrupt copies in memory; the Markdown file is untouched.
        mutations = (
            ("3.1", r"-64\frac{t^3}", r"-63\frac{t^3}"),
            ("3.2", r"\dot g(t;c_d)=\frac1{t_1}", r"\dot g(t;c_d)="),
            ("3.3", r"\ddot g(t;c_d)=\frac1{t_1^2}", r"\ddot g(t;c_d)=\frac1{t_1}"),
            ("5.3", r"(-384s(t)+96)\dot s(t)^2", r"(-384s(t)+96)\dot s(t)"),
        )
        for number, before, after in mutations:
            with self.subTest(section=number):
                original_section = section(number)
                modified = DOCUMENT.replace(original_section, original_section.replace(before, after, 1))
                self.assertNotEqual(modified, DOCUMENT)
                self.assertNotEqual(
                    sp.factor(pieces(number, modified)[0][0] - pieces(number)[0][0]), 0,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
