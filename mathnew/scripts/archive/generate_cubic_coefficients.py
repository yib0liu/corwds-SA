"""Generate exact cubic tables for n=5..15 and their mathematical documentation."""
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
tables = {}
for n in range(5, 16):
    m = n-3
    knots = [F(0)]*4 + [F(j,m) for j in range(1,m)] + [F(1)]*4
    spans = []
    for r in range(m):
        polys = [[F(int(i == r+3))] for i in range(n+3)]
        for order in range(2,5):
            result = []
            for i in range(n+4-order):
                row = [F(0)]*order
                for index, denom, a, b in (
                    (i, knots[i+order-1]-knots[i], F(r,m)-knots[i], F(1,m)),
                    (i+1, knots[i+order]-knots[i+1], knots[i+order]-F(r,m), -F(1,m))):
                    if denom:
                        for power,c in enumerate(polys[index]):
                            row[power] += c*a/denom
                            row[power+1] += c*b/denom
                result.append(row)
            polys = result
        spans.append(polys[r:r+4])
    tables[n] = spans
code = ['"""Cubic coefficients: C[n][span][local basis][power of u], u=(n-3)*s-span."""', '', 'COEFFICIENTS = {']
doc = [r"""# Cubic B-spline coefficients for 5–15 control points

For $k=4$, $n\in\{5,\ldots,15\}$, let $m=n-3$. The knot vector is
$$
U=[0,0,0,0,1/m,\ldots,(m-1)/m,1,1,1,1].
$$
On span $r=0,\ldots,m-1$, use $u=ms-r$, with $s=1$ included in the final span.
The active indices are $i=r,\ldots,r+3$. All other bases vanish.
$$
\begin{aligned}
N_{i,4}(s)&=c_0+c_1u+c_2u^2+c_3u^3,\\
N'_{i,4}(s)&=m(c_1+2c_2u+3c_3u^2),\\
N''_{i,4}(s)&=m^2(2c_2+6c_3u),\\
N'''_{i,4}(s)&=6m^3c_3.
\end{aligned}
$$
Rows below give $(r,i,c_0,c_1,c_2,c_3)$ exactly. Interior knots use the right span;
endpoint derivatives are one-sided. The basis is $C^2$ at interior knots.
Coefficients follow the Cox–de Boor recurrence expanded in $u$ using rational arithmetic.
"""]
for n, spans in tables.items():
    code.append(f'    {n}: (')
    doc += [f'\n### n = {n}\n', '| r | i | c0 | c1 | c2 | c3 |', '|---|---|---|---|---|---|']
    for r, rows in enumerate(spans):
        code.append('        (')
        for j,row in enumerate(rows):
            values = [str(c) for c in row]
            code.append('            ('+', '.join(values)+'),')
            doc.append('| '+ ' | '.join([str(r),str(r+j)]+values)+' |')
        code.append('        ),')
    code.append('    ),')
code.append('}')
(ROOT/'src/spline_basis/cubic_coefficients.py').write_text('\n'.join(code)+'\n')
(ROOT/'docs/CUBIC_BSPLINE_COEFFICIENTS_EN.md').write_text('\n'.join(doc)+'\n')
