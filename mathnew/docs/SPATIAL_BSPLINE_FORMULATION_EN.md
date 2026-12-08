# Spatial B-Spline Formulation

$$
\boxed{
\gamma(s;c_g)=\sum_{i=0}^{n_g-1}N^g_{i,k_g}(s)\mathbf P_i,
\qquad s\in[0,1].
}
$$

## 1. Notation and control points

| Symbol | Meaning |
|---|---|
| $s\in[0,1]$ | Scalar curve parameter |
| $n_g$ | Number of spatial control points |
| $k_g$ | Spline order; the polynomial degree is $k_g-1$ |
| $\mathbf P_i\in\mathbb R^2$ | The $i$-th spatial control point |
| $c_g\in\mathbb R^{n_g\times2}$ | Matrix containing all spatial control points |
| $U_g$ | Knot vector |
| $N^g_{i,k_g}(s)\in\mathbb R$ | Scalar weight associated with control point $\mathbf P_i$ |
| $\gamma(s;c_g)\in\mathbb R^2$ | Position on the spatial curve |

$$
c_g=
\begin{pmatrix}
\mathbf P_0^\top\\
\mathbf P_1^\top\\
\vdots\\
\mathbf P_{n_g-1}^\top
\end{pmatrix}.
$$

For fixed $U_g$ and $k_g$, $\gamma(s;c_g)$ is linear in the control points.

## 2. Knot vector

For $n_g\ge k_g$, define the clamped uniform knot vector

$$
U_g=(u_0,u_1,\ldots,u_{n_g+k_g-1}),
$$

$$
\boxed{
u_i=
\begin{cases}
0,&0\le i<k_g,\\[3pt]
\displaystyle\frac{i-k_g+1}{n_g-k_g+1},
&k_g\le i<n_g,\\[7pt]
1,&n_g\le i<n_g+k_g.
\end{cases}
}
$$

Number of spans: $n_g-k_g+1$.

The distinct knots divide the parameter interval into polynomial spans. Each endpoint is repeated $k_g$ times, giving $\gamma(0)=\mathbf P_0$ and $\gamma(1)=\mathbf P_{n_g-1}$. When $n_g=k_g$, there are no interior knots and only one span.

## 3. Basis functions

### 3.1 Order-one basis

For $0\le s<1$, define

$$
\boxed{
N^g_{i,1}(s)=
\begin{cases}
1,&u_i\le s<u_{i+1},\\
0,&\text{otherwise}.
\end{cases}
}
$$

Here $i=0,\ldots,n_g+k_g-2$.

Each order-one basis is the indicator of one knot interval. Repeated adjacent knots produce an empty interval and a zero basis function.

### 3.2 Higher-order basis

For $r=2,\ldots,k_g$, the Cox-de Boor recurrence is

$$
\boxed{
N^g_{i,r}(s)=
\frac{s-u_i}{u_{i+r-1}-u_i}N^g_{i,r-1}(s)
+
\frac{u_{i+r}-s}{u_{i+r}-u_{i+1}}N^g_{i+1,r-1}(s).
}
$$

Here $i=0,\ldots,n_g+k_g-r-1$. A term with a zero denominator is defined as zero.

By induction on $r$, $N^g_{i,r}$ is a polynomial of degree at most $r-1$ on each nonzero-length knot span.

At $s=1$, define the basis values by their left-hand limits:

$$
N^g_{i,k_g}(1)=
\begin{cases}
1,&i=n_g-1,\\
0,&i\ne n_g-1.
\end{cases}
$$

## 4. Explicit basis functions

For the clamped knot vector below, expanding the Cox-de Boor recurrence on the four spans separated by $\tfrac14$, $\tfrac12$, and $\tfrac34$ gives the following piecewise polynomials on $[0,1]$.

At each simple interior knot, the cubic pieces match in value and their first two derivatives ($C^2$).

**Cubic case: $k_g=4$.**

$$
k_g=4,\qquad n_g=7,
$$

$$
U_g=[0,0,0,0,\tfrac14,\tfrac12,\tfrac34,1,1,1,1].
$$

$$
\boxed{
N^g_{0,4}(s)=
\begin{cases}
-64s^3+48s^2-12s+1,&0\le s<\tfrac14,\\
0,&\text{otherwise}.
\end{cases}
}
$$

$$
\boxed{
N^g_{1,4}(s)=
\begin{cases}
112s^3-72s^2+12s,&0\le s<\tfrac14,\\
-16s^3+24s^2-12s+2,&\tfrac14\le s<\tfrac12,\\
0,&\text{otherwise}.
\end{cases}
}
$$

$$
\boxed{
N^g_{2,4}(s)=
\begin{cases}
-\tfrac{176}{3}s^3+24s^2,&0\le s<\tfrac14,\\
\tfrac{112}{3}s^3-48s^2+18s-\tfrac32,&\tfrac14\le s<\tfrac12,\\
-\tfrac{32}{3}s^3+24s^2-18s+\tfrac92,&\tfrac12\le s<\tfrac34,\\
0,&\text{otherwise}.
\end{cases}
}
$$

$$
\boxed{
N^g_{3,4}(s)=
\begin{cases}
\tfrac{32}{3}s^3,&0\le s<\tfrac14,\\
-32s^3+32s^2-8s+\tfrac23,&\tfrac14\le s<\tfrac12,\\
32s^3-64s^2+40s-\tfrac{22}{3},&\tfrac12\le s<\tfrac34,\\
-\tfrac{32}{3}s^3+32s^2-32s+\tfrac{32}{3},&\tfrac34\le s\le1.
\end{cases}
}
$$

$$
\boxed{
N^g_{4,4}(s)=
\begin{cases}
\tfrac{32}{3}s^3-8s^2+2s-\tfrac16,&\tfrac14\le s<\tfrac12,\\
-\tfrac{112}{3}s^3+64s^2-34s+\tfrac{35}{6},&\tfrac12\le s<\tfrac34,\\
\tfrac{176}{3}s^3-152s^2+128s-\tfrac{104}{3},&\tfrac34\le s\le1,\\
0,&\text{otherwise}.
\end{cases}
}
$$

$$
\boxed{
N^g_{5,4}(s)=
\begin{cases}
16s^3-24s^2+12s-2,&\tfrac12\le s<\tfrac34,\\
-112s^3+264s^2-204s+52,&\tfrac34\le s\le1,\\
0,&\text{otherwise}.
\end{cases}
}
$$

$$
\boxed{
N^g_{6,4}(s)=
\begin{cases}
64s^3-144s^2+108s-27,&\tfrac34\le s\le1,\\
0,&\text{otherwise}.
\end{cases}
}
$$

## 5. Spatial position

Substituting the basis polynomials from Section 4 into $\gamma(s;c_g)=\sum_{i=0}^{n_g-1}N^g_{i,k_g}(s)\mathbf P_i$ gives the following spatial curve.

**Cubic case: $k_g=4$, $n_g=7$.**

$$
\boxed{
\gamma(s;c_g)=
\begin{cases}
\begin{aligned}
&(-64s^3+48s^2-12s+1)\mathbf P_0\\
&+(112s^3-72s^2+12s)\mathbf P_1\\
&+(-\tfrac{176}{3}s^3+24s^2)\mathbf P_2
+\tfrac{32}{3}s^3\mathbf P_3
\end{aligned}
&0\le s<\tfrac14,\\[12pt]
\begin{aligned}
&(-16s^3+24s^2-12s+2)\mathbf P_1\\
&+(\tfrac{112}{3}s^3-48s^2+18s-\tfrac32)\mathbf P_2\\
&+(-32s^3+32s^2-8s+\tfrac23)\mathbf P_3\\
&+(\tfrac{32}{3}s^3-8s^2+2s-\tfrac16)\mathbf P_4
\end{aligned}
&\tfrac14\le s<\tfrac12,\\[12pt]
\begin{aligned}
&(-\tfrac{32}{3}s^3+24s^2-18s+\tfrac92)\mathbf P_2\\
&+(32s^3-64s^2+40s-\tfrac{22}{3})\mathbf P_3\\
&+(-\tfrac{112}{3}s^3+64s^2-34s+\tfrac{35}{6})\mathbf P_4\\
&+(16s^3-24s^2+12s-2)\mathbf P_5
\end{aligned}
&\tfrac12\le s<\tfrac34,\\[12pt]
\begin{aligned}
&(-\tfrac{32}{3}s^3+32s^2-32s+\tfrac{32}{3})\mathbf P_3\\
&+(\tfrac{176}{3}s^3-152s^2+128s-\tfrac{104}{3})\mathbf P_4\\
&+(-112s^3+264s^2-204s+52)\mathbf P_5\\
&+(64s^3-144s^2+108s-27)\mathbf P_6
\end{aligned}
&\tfrac34\le s\le1.
\end{cases}
}
$$

## 6. First and second derivatives

Primes denote derivatives with respect to $s$, with $c_g$ fixed. Differentiating the polynomial pieces in Section 5 gives:

**First derivative.**

$$
\boxed{
\gamma'(s;c_g)=
\begin{cases}
\begin{aligned}
&(-192s^2+96s-12)\mathbf P_0\\
&+(336s^2-144s+12)\mathbf P_1\\
&+(-176s^2+48s)\mathbf P_2+32s^2\mathbf P_3
\end{aligned}
&0\le s<\tfrac14,\\[12pt]
\begin{aligned}
&(-48s^2+48s-12)\mathbf P_1\\
&+(112s^2-96s+18)\mathbf P_2\\
&+(-96s^2+64s-8)\mathbf P_3\\
&+(32s^2-16s+2)\mathbf P_4
\end{aligned}
&\tfrac14\le s<\tfrac12,\\[12pt]
\begin{aligned}
&(-32s^2+48s-18)\mathbf P_2\\
&+(96s^2-128s+40)\mathbf P_3\\
&+(-112s^2+128s-34)\mathbf P_4\\
&+(48s^2-48s+12)\mathbf P_5
\end{aligned}
&\tfrac12\le s<\tfrac34,\\[12pt]
\begin{aligned}
&(-32s^2+64s-32)\mathbf P_3\\
&+(176s^2-304s+128)\mathbf P_4\\
&+(-336s^2+528s-204)\mathbf P_5\\
&+(192s^2-288s+108)\mathbf P_6
\end{aligned}
&\tfrac34\le s\le1.
\end{cases}
}
$$

**Second derivative.**

$$
\boxed{
\gamma''(s;c_g)=
\begin{cases}
\begin{aligned}
&(-384s+96)\mathbf P_0+(672s-144)\mathbf P_1\\
&+(-352s+48)\mathbf P_2+64s\mathbf P_3
\end{aligned}
&0\le s<\tfrac14,\\[12pt]
\begin{aligned}
&(-96s+48)\mathbf P_1+(224s-96)\mathbf P_2\\
&+(-192s+64)\mathbf P_3+(64s-16)\mathbf P_4
\end{aligned}
&\tfrac14\le s<\tfrac12,\\[12pt]
\begin{aligned}
&(-64s+48)\mathbf P_2+(192s-128)\mathbf P_3\\
&+(-224s+128)\mathbf P_4+(96s-48)\mathbf P_5
\end{aligned}
&\tfrac12\le s<\tfrac34,\\[12pt]
\begin{aligned}
&(-64s+64)\mathbf P_3+(352s-304)\mathbf P_4\\
&+(-672s+528)\mathbf P_5+(384s-288)\mathbf P_6
\end{aligned}
&\tfrac34\le s\le1.
\end{cases}
}
$$

At each interior knot $u_j\in\{\tfrac14,\tfrac12,\tfrac34\}$,

$$
\gamma'(u_j^-;c_g)=\gamma'(u_j^+;c_g),
\qquad
\gamma''(u_j^-;c_g)=\gamma''(u_j^+;c_g).
$$

At $s=0$ and $s=1$, derivatives are defined by limits from within $[0,1]$.

Time reparameterization: [Time Reparameterization by a Scalar B-Spline](TIME_REPARAMETERIZATION_EN.md).
