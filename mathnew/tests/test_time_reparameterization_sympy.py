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
t, s, tau, u = sp.symbols("t s tau u", real=True)
t1 = sp.Symbol("t1", positive=True)
st, stt, gt, gtt, a, b, c = sp.symbols("st stt gt gtt a b c", real=True)
Ni, Nis, Niss, Nj, Njs, Njss, Nk, delta = sp.symbols(
    "Ni Nis Niss Nj Njs Njss Nk delta", real=True,
)
d = sp.symbols("d0:7", real=True)
P = sp.symbols("P0:7", real=True)
SYMBOLS = {str(x): x for x in (
    t, s, tau, u, t1, st, stt, gt, gtt, a, b, c,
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
        r"\tau": "tau",
        **{rf"\mathbf P_{i}": f"P{i}" for i in range(7)},
        **{f"d_{i}": f"d{i}" for i in range(7)},
    }
    for source, target in substitutions.items():
        latex = latex.replace(source, f" {target} ")
    latex = latex.replace(r"\,", " ").replace(r"\right.", "").replace(r"\left.", "")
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


def control_formulas(number, document=DOCUMENT):
    """Read each aligned family, preserving all finite sums and their factors."""
    blocks = re.findall(
        r"\\boxed\{\s*\\begin\{aligned\}(.*?)\\end\{aligned\}\s*\}",
        section(number, document), re.S,
    )
    result = []
    for block in blocks:
        rows = re.split(r"\\\\\s*(?=\\(?:frac|mathbf|dot|ddot))", block)
        assert len(rows) == 3, f"Section {number}: expected three quantities"
        result.append(tuple(finite_sum_expr(row.split("&=", 1)[1]) for row in rows))
    return result


indices = {letter: sp.Symbol(letter, integer=True) for letter in "ijkr"}
spatial_basis = sp.IndexedBase("Ns")
temporal_basis = sp.IndexedBase("Nt")
spatial_controls = sp.IndexedBase("Pc")
temporal_controls = sp.IndexedBase("Dc")


def finite_sum_expr(latex):
    """Expand the document's finite sums; basis derivatives remain symbolic.

    A sum scopes over its following product, including bracketed terms. This
    deliberately restricted reader rejects unsupported notation. It does not
    substitute prewritten Jacobian or Hessian expressions for document text.
    """
    local = dict(SYMBOLS, **indices, Sum=sp.Sum)

    def basis_token(match):
        index, primes, argument = match.groups()
        token = f"basis{index}{len(primes)}{argument}"
        family = spatial_basis if argument == "s" else temporal_basis
        local[token] = family[indices[index], len(primes)]
        return f" {token} "

    latex = latex.replace(r"\tau", "tau")
    latex = re.sub(r"N_([ijkr])('*)\((s|tau)\)", basis_token, latex)
    for letter, index in indices.items():
        for source, token, family in (
            (rf"\mathbf P_{letter}", f"controlP{letter}", spatial_controls),
            (f"d_{letter}", f"controld{letter}", temporal_controls),
        ):
            latex = latex.replace(source, f" {token} ")
            local[token] = family[index]
    latex = re.sub(r"\\sum_\{([ijkr])=0\}\^\{6\}", r" SUM\1 ", latex)
    latex = latex.replace("I_2", "delta").replace("t_1", "t1")
    latex = latex.replace(r"\right.", "").replace(r"\left.", "")
    latex = re.sub(r"\\(?:bigl|bigr|left|right|quad)\b", "", latex)
    latex = latex.replace(r"\\", " ").replace("&", " ").strip().rstrip(".,")
    fraction = r"\\(?:tfrac|frac)\s*(\{[^{}]*\}|[a-zA-Z0-9])\s*(\{[^{}]*\}|[a-zA-Z0-9])"
    while re.search(fraction, latex):
        latex = re.sub(fraction, lambda m: f"(({m[1].strip('{}')})/({m[2].strip('{}')}))", latex)
    latex = latex.translate(str.maketrans({"{": "(", "}": ")", "[": "(", "]": ")"}))
    latex = latex.replace("^", "**")
    assert re.fullmatch(r"[\w\s()+*/.\-]+", latex), f"Unsupported finite sum: {latex}"
    tokens = re.findall(r"\w+|\*\*|[^\s]", latex)
    # Rewrite innermost/rightmost sums first so products of sums work as well.
    while any(token.startswith("SUM") for token in tokens):
        start = max(i for i, token in enumerate(tokens) if token.startswith("SUM"))
        depth, end = 0, start + 1
        while end < len(tokens):
            token = tokens[end]
            if depth == 0 and token in ("+", "-", ")", ","):
                break
            depth += (token == "(") - (token == ")")
            end += 1
        index = tokens[start][-1]
        tokens[start:end] = ["Sum", "(", "(", *tokens[start + 1:end], ")", ",",
                             "(", index, ",", "0", ",", "6", ")", ")"]
    expression = " ".join(tokens)
    assert set(re.findall(r"[A-Za-z_]\w*", expression)) <= local.keys(), expression
    result = parse_expr(
        expression, local_dict=local,
        transformations=standard_transformations + (implicit_multiplication_application,),
    ).doit()
    assert not result.has(sp.Float, sp.Sum), result
    return result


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
        # Check temporal and spatial pieces through second order. With s=g,
        # these matching derivatives give a C2 composition.
        for number in ("3.1", "3.2", "3.3", "5.1", "5.2", "5.3"):
            expressions = [expr for expr, _ in pieces(number)]
            variable, scale = (t, t1) if number.startswith("3") else (s, sp.S.One)
            for i, knot in enumerate(breaks[1:-1]):
                with self.subTest(section=number, knot=knot):
                    self.assert_identity(
                        expressions[i].subs(variable, knot * scale),
                        expressions[i + 1].subs(variable, knot * scale),
                    )

    def test_direct_parameter_derivatives(self):
        actual_st, actual_stt = boxed_derivatives("4.2")
        self.assert_identity(actual_st, gt)
        self.assert_identity(actual_stt, gtt)

    def test_physical_speed_and_stop(self):
        velocity, acceleration = boxed_derivatives("4.3")
        ax, ay = sp.symbols("ax ay", real=True)
        speed_squared = sum(velocity.subs(a, coordinate) ** 2 for coordinate in (ax, ay))
        self.assert_identity(speed_squared, (ax ** 2 + ay ** 2) * gt ** 2)
        self.assert_identity(velocity.subs(gt, 0), 0)
        self.assert_identity(acceleration.subs({gt: 0, gtt: 0}), 0)

    def test_physical_derivatives_from_chain_rule(self):
        G = sp.Function("g")(t)
        X, Y = sp.Function("x")(s), sp.Function("y")(s)
        gamma = sp.Matrix([X, Y])
        gamma_s, gamma_ss = gamma.diff(s), gamma.diff(s, 2)
        documented_p = boxed_derivatives("4.3")
        for order in (1, 2):
            derivative = gamma.subs(s, G).diff(t, order)
            for coordinate in range(2):
                actual = documented_p[order - 1].subs({
                    a: gamma_s[coordinate], b: gamma_ss[coordinate],
                })
                expected = derivative[coordinate].subs({
                    sp.diff(G, t, 2): gtt, sp.diff(G, t): gt, G: s,
                }).doit()
                with self.subTest(quantity="p", derivative=order, coordinate=coordinate):
                    self.assert_identity(actual, expected)

    def test_control_evaluation_and_all_first_second_derivatives(self):
        # Expand a general cubic spatial polynomial around s. h is a physical
        # time increment; x and y independently perturb scalar controls j, k.
        h, x, y = sp.symbols("h x y")
        coefficients = sp.symbols("C0:4")
        temporal_jets = sp.symbols("J0:3 K0:3")
        J, K = temporal_jets[:3], temporal_jets[3:]
        increment = gt*h + gtt*h**2/2
        increment += x*(J[0] + J[1]*h/t1 + J[2]*h**2/(2*t1**2))
        increment += y*(K[0] + K[1]*h/t1 + K[2]*h**2/(2*t1**2))
        polynomial = sp.Poly(sp.expand(sum(
            coefficient*increment**order/sp.factorial(order)
            for order, coefficient in enumerate(coefficients)
        )), h, x, y)
        i, j, k = (indices[name] for name in "ijk")
        substitutions = {
            gt: sum(temporal_basis[r, 1]*temporal_controls[r] for r in range(7))/t1,
            gtt: sum(temporal_basis[r, 2]*temporal_controls[r] for r in range(7))/t1**2,
            **{J[q]: temporal_basis[j, q] for q in range(3)},
            **{K[q]: temporal_basis[k, q] for q in range(3)},
        }
        curve = {
            coefficients[q]: sum(spatial_controls[r]*spatial_basis[r, q] for r in range(7))
            for q in range(4)
        }
        single_basis = {coefficients[q]: spatial_basis[i, q] for q in range(4)}

        def expected(time_order, j_order, k_order, spatial=False):
            result = polynomial.coeff_monomial(h**time_order*x**j_order*y**k_order)
            result *= sp.factorial(time_order)*sp.factorial(j_order)*sp.factorial(k_order)
            result = result.subs(substitutions, simultaneous=True)
            return result.subs(single_basis if spatial else curve, simultaneous=True)

        evaluation, = control_formulas("6.1")
        nested_box = re.search(r"\\boxed\{\s*s=(.*?),\\qquad(.*?)\n\}", section("6.1"), re.S)
        mapping = finite_sum_expr(nested_box[1])
        self.assert_identity(mapping, sum(
            temporal_basis[r, 0]*temporal_controls[r] for r in range(7)
        ))
        nested_position = nested_box[2].split("=", 1)[1]
        argument = re.search(r"N_i\\!\\left\((.*?)\\right\)", nested_position, re.S)
        self.assert_identity(finite_sum_expr(argument[1]), mapping)
        self.assert_identity(
            finite_sum_expr(nested_position.replace(argument[0], "N_i(s)")), evaluation[0],
        )
        jacobian_g, = control_formulas("6.2")
        jacobian_d, = control_formulas("6.3")
        hessian_gd, hessian_dd = control_formulas("6.4")
        for order in range(3):
            with self.subTest(time_derivative=order):
                self.assert_identity(evaluation[order], expected(order, 0, 0))
                self.assert_identity(jacobian_g[order], delta*expected(order, 0, 0, spatial=True))
                self.assert_identity(jacobian_d[order], expected(order, 1, 0))
                self.assert_identity(hessian_gd[order], delta*expected(order, 1, 0, spatial=True))
                self.assert_identity(hessian_dd[order], expected(order, 1, 1))
                # The same formula includes diagonal temporal Hessian entries.
                self.assert_identity(
                    hessian_dd[order].subs(k, j), expected(order, 2, 0),
                )
        zero_block, = re.findall(
            r"\\boxed\{\s*\\frac\{\\partial\^2\\mathbf f\}.*?=(.*?)\n\}",
            section("6.4"), re.S,
        )
        actual_gg = math_expr(zero_block)
        # Evaluation and its time derivatives are linear in every P coordinate.
        for quantity in evaluation:
            for first, second in ((0, 0), (0, 3), (6, 6)):
                self.assert_identity(
                    actual_gg, sp.diff(quantity, spatial_controls[first], spatial_controls[second]),
                )

    def test_explicit_basis_table_from_bspline_definition(self):
        rows = [line.split("|")[1:-1] for line in section("6.5").splitlines()
                if line.startswith("| $")]
        self.assertEqual(len(rows), 16)
        seen = set()
        for cells in rows:
            interval, index, *formulas = (cell.strip().strip("$") for cell in cells)
            lower, upper = interval[1:-1].split(",")
            left, right = math_expr(lower), math_expr(upper)
            span, control = breaks.index(left), int(index)
            self.assertEqual(right, breaks[span + 1])
            self.assertEqual(interval[-1], "]" if span == 3 else ")")
            self.assertEqual(len(formulas), 4)
            self.assertNotIn((span, control), seen)
            seen.add((span, control))
            for order, formula in enumerate(formulas):
                with self.subTest(span=span, control=control, derivative=order):
                    self.assert_identity(
                        math_expr(formula).subs(u, s), sp.diff(reference[span][control], s, order),
                    )
        self.assertEqual(seen, {
            (span, control) for span, basis in enumerate(reference)
            for control, value in enumerate(basis) if value != 0
        })

    def test_fully_polynomial_control_example(self):
        blocks = re.findall(r"\$\$(.*?)\$\$", section("6.6"), re.S)
        self.assertEqual(len(blocks), 2)
        g = math_expr(blocks[0].split("=", 1)[1])
        expected_g = sum(N*control for N, control in zip(reference[0], d)).subs(s, tau)
        self.assert_identity(g, expected_g)
        body = blocks[1].split(r"\begin{aligned}")[1].split(r"\end{aligned}")[0]
        rows = re.split(r"\\\\\[4pt\]", body)
        self.assertEqual(len(rows), 4)
        actual = [math_expr(row.split("&=", 1)[1]) for row in rows]
        gamma = sum(N*control for N, control in zip(reference[0], P))
        position = gamma.subs(s, g)
        expected = (
            position, delta*sp.diff(position, P[0]),
            sp.diff(position, d[0]), sp.diff(position, d[0], 2),
        )
        for order, (expression, value) in enumerate(zip(actual, expected)):
            with self.subTest(formula=order):
                self.assert_identity(expression.subs(s, g), value)

    def test_control_formulas_detect_missing_terms_and_time_scaling(self):
        mutations = (
            ("6.1", 0, 2, r"\frac1{t_1^2}", r"\frac1{t_1}"),
            ("6.3", 0, 2, r"+2N_i''(s)", r"+N_i''(s)"),
            ("6.4", 1, 2, r"+2N_i'''(s)", r"+N_i'''(s)"),
            ("6.4", 1, 2, r"+2N_j'(\tau)N_k'(\tau)", r"+N_j'(\tau)N_k'(\tau)"),
        )
        for number, group, order, before, after in mutations:
            original = section(number)
            mutated = DOCUMENT.replace(original, original.replace(before, after, 1))
            self.assertNotEqual(mutated, DOCUMENT)
            with self.subTest(section=number, factor=before):
                difference = (control_formulas(number, mutated)[group][order]
                              - control_formulas(number)[group][order])
                # One exact nonzero value proves that the altered expression
                # is different, without factoring a large nonzero polynomial.
                value = difference.xreplace({atom: 1 for atom in difference.atoms(sp.Indexed)})
                self.assertNotEqual(value.subs({t1: 2, delta: 1}), 0)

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
        stopped_controls = {d[4]: 1, d[5]: 1, d[6]: 1}
        self.assert_identity(pieces("3.1")[-1][0].subs(stopped_controls).subs(t, t1), 1)
        for number in ("3.2", "3.3"):
            self.assert_identity(pieces(number)[-1][0].subs(stopped_controls).subs(t, t1), 0)
        hold_controls = {d[j]: 1 for j in range(3, 7)}
        for number, value in (("3.1", 1), ("3.2", 0), ("3.3", 0)):
            self.assert_identity(pieces(number)[-1][0].subs(hold_controls), value)
        self.assert_identity(pieces("5.1")[-1][0].subs(s, 1), P[-1])
        self.assert_identity(pieces("5.2")[-1][0].subs({s: 1, st: 0}), 0)
        # A stationary continuation requires zero parameter acceleration too.
        acceleration = pieces("5.3")[-1][0].subs({s: 1, st: 0})
        self.assert_identity(acceleration, 12 * (P[-1] - P[-2]) * stt)
        self.assert_identity(acceleration.subs(stt, 0), 0)
        for derivative in boxed_derivatives("4.3"):
            self.assert_identity(derivative.subs({gt: 0, gtt: 0}), 0)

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
