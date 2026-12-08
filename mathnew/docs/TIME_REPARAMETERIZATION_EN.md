# Time Reparameterization by Arc Length

Spatial curve and basis functions: [Spatial B-Spline Formulation](SPATIAL_BSPLINE_FORMULATION_EN.md).

## 1. Spatial curve and arc-length map

Let
$$
\gamma(s;c_g)=\sum_{i=0}^{6}N^g_{i,4}(s)\mathbf P_i,
\qquad s\in[0,1],
\qquad \gamma\in C^2.
$$

Define the cumulative arc length and total length by
$$
\boxed{
A(s;c_g)=\int_0^s\|\gamma'(\sigma;c_g)\|\,d\sigma,
\qquad
L(c_g)=A(1;c_g).
}
$$

Under the spatial regularity condition in Section 7.1, $A$ is strictly increasing and $A^{-1}(\ell;c_g)$ maps $\ell\in[0,L]$ to $s\in[0,1]$.

For physical time $t\in[0,t_1]$, let $g(t;c_d)\in[0,1]$ denote the normalized arc-length coordinate. Then
$$
A(s(t;c_g,c_d);c_g)=L(c_g)g(t;c_d),
$$
and
$$
\boxed{
s(t;c_g,c_d)=A^{-1}\!\left(L(c_g)g(t;c_d);c_g\right),
\qquad
\mathbf p(t;c_g,c_d)=\gamma(s(t;c_g,c_d);c_g).
}
$$

Primes on $\gamma$ denote derivatives with respect to $s$; dots denote derivatives with respect to physical time $t$. The formulas below use the exact inverse map; its numerical evaluation remains to be chosen.

## 2. Time normalization and progress spline

### 2.1 Normalized time

| Symbol | Meaning | Units |
|---|---|---|
| $t_1>0$ | Prescribed trajectory duration, fixed during each optimization | Seconds |
| $t\in[0,t_1]$ | Physical time; the argument of $g(t)$ | Seconds |
| $\tau\in[0,1]$ | Normalized time supplied to the basis functions | Dimensionless |

The time scale $t_1$ maps physical time to the unit interval:
$$
\boxed{
\tau=\frac{t}{t_1},\qquad t=t_1\tau,
\qquad t=0\Longrightarrow\tau=0,
\qquad t=t_1\Longrightarrow\tau=1.
}
$$

For example, $t_1=5\,\mathrm{s}$ assigns five seconds to the full normalized interval $[0,1]$.

### 2.2 Progress spline in physical time

Use the cubic basis from Section 4 of the spatial formulation:
$$
k_d=4,\qquad n_d=7,
$$
$$
U_d=[0,0,0,0,\tfrac14,\tfrac12,\tfrac34,1,1,1,1],
\qquad N^d_{j,4}(\tau)=N^g_{j,4}(\tau).
$$

For scalar control values $c_d=(d_0,\ldots,d_6)^\top$, the normalized arc-length progress spline is
$$
\boxed{
g(t;c_d)=\sum_{j=0}^{6}N^d_{j,4}\!\left(\frac{t}{t_1}\right)d_j.
}
$$

Constraints on $c_d$ are collected in Section 7.1.

## 3. Explicit progress and time derivatives

With $t_1$ and $c_d$ fixed, $d\tau/dt=1/t_1$. Primes on $N^d$ denote derivatives with respect to $\tau$, and dots denote derivatives with respect to $t$. Applying the chain rule gives
$$
\boxed{
\begin{aligned}
\dot g(t;c_d)
&=\frac1{t_1}\sum_{j=0}^{6}{N^d_{j,4}}'\!\left(\frac{t}{t_1}\right)d_j,\\
\ddot g(t;c_d)
&=\frac1{t_1^2}\sum_{j=0}^{6}{N^d_{j,4}}''\!\left(\frac{t}{t_1}\right)d_j.
\end{aligned}
}
$$

### 3.1 Progress

$$
\boxed{
g(t;c_d)=
\begin{cases}
\begin{aligned}
&(-64\frac{t^3}{t_1^3}+48\frac{t^2}{t_1^2}-12\frac{t}{t_1}+1) d_0\\
&+(112\frac{t^3}{t_1^3}-72\frac{t^2}{t_1^2}+12\frac{t}{t_1}) d_1\\
&+(-\tfrac{176}{3}\frac{t^3}{t_1^3}+24\frac{t^2}{t_1^2}) d_2
+\tfrac{32}{3}\frac{t^3}{t_1^3} d_3
\end{aligned}
&0\le t<\tfrac{t_1}{4},\\[12pt]
\begin{aligned}
&(-16\frac{t^3}{t_1^3}+24\frac{t^2}{t_1^2}-12\frac{t}{t_1}+2) d_1\\
&+(\tfrac{112}{3}\frac{t^3}{t_1^3}-48\frac{t^2}{t_1^2}+18\frac{t}{t_1}-\tfrac32) d_2\\
&+(-32\frac{t^3}{t_1^3}+32\frac{t^2}{t_1^2}-8\frac{t}{t_1}+\tfrac23) d_3\\
&+(\tfrac{32}{3}\frac{t^3}{t_1^3}-8\frac{t^2}{t_1^2}+2\frac{t}{t_1}-\tfrac16) d_4
\end{aligned}
&\tfrac{t_1}{4}\le t<\tfrac{t_1}{2},\\[12pt]
\begin{aligned}
&(-\tfrac{32}{3}\frac{t^3}{t_1^3}+24\frac{t^2}{t_1^2}-18\frac{t}{t_1}+\tfrac92) d_2\\
&+(32\frac{t^3}{t_1^3}-64\frac{t^2}{t_1^2}+40\frac{t}{t_1}-\tfrac{22}{3}) d_3\\
&+(-\tfrac{112}{3}\frac{t^3}{t_1^3}+64\frac{t^2}{t_1^2}-34\frac{t}{t_1}+\tfrac{35}{6}) d_4\\
&+(16\frac{t^3}{t_1^3}-24\frac{t^2}{t_1^2}+12\frac{t}{t_1}-2) d_5
\end{aligned}
&\tfrac{t_1}{2}\le t<\tfrac{3t_1}{4},\\[12pt]
\begin{aligned}
&(-\tfrac{32}{3}\frac{t^3}{t_1^3}+32\frac{t^2}{t_1^2}-32\frac{t}{t_1}+\tfrac{32}{3}) d_3\\
&+(\tfrac{176}{3}\frac{t^3}{t_1^3}-152\frac{t^2}{t_1^2}+128\frac{t}{t_1}-\tfrac{104}{3}) d_4\\
&+(-112\frac{t^3}{t_1^3}+264\frac{t^2}{t_1^2}-204\frac{t}{t_1}+52) d_5\\
&+(64\frac{t^3}{t_1^3}-144\frac{t^2}{t_1^2}+108\frac{t}{t_1}-27) d_6
\end{aligned}
&\tfrac{3t_1}{4}\le t\le t_1.
\end{cases}
}
$$

### 3.2 First time derivative

$$
\boxed{
\dot g(t;c_d)=\frac1{t_1}
\begin{cases}
\begin{aligned}
&(-192\frac{t^2}{t_1^2}+96\frac{t}{t_1}-12) d_0\\
&+(336\frac{t^2}{t_1^2}-144\frac{t}{t_1}+12) d_1\\
&+(-176\frac{t^2}{t_1^2}+48\frac{t}{t_1}) d_2+32\frac{t^2}{t_1^2} d_3
\end{aligned}
&0\le t<\tfrac{t_1}{4},\\[12pt]
\begin{aligned}
&(-48\frac{t^2}{t_1^2}+48\frac{t}{t_1}-12) d_1\\
&+(112\frac{t^2}{t_1^2}-96\frac{t}{t_1}+18) d_2\\
&+(-96\frac{t^2}{t_1^2}+64\frac{t}{t_1}-8) d_3\\
&+(32\frac{t^2}{t_1^2}-16\frac{t}{t_1}+2) d_4
\end{aligned}
&\tfrac{t_1}{4}\le t<\tfrac{t_1}{2},\\[12pt]
\begin{aligned}
&(-32\frac{t^2}{t_1^2}+48\frac{t}{t_1}-18) d_2\\
&+(96\frac{t^2}{t_1^2}-128\frac{t}{t_1}+40) d_3\\
&+(-112\frac{t^2}{t_1^2}+128\frac{t}{t_1}-34) d_4\\
&+(48\frac{t^2}{t_1^2}-48\frac{t}{t_1}+12) d_5
\end{aligned}
&\tfrac{t_1}{2}\le t<\tfrac{3t_1}{4},\\[12pt]
\begin{aligned}
&(-32\frac{t^2}{t_1^2}+64\frac{t}{t_1}-32) d_3\\
&+(176\frac{t^2}{t_1^2}-304\frac{t}{t_1}+128) d_4\\
&+(-336\frac{t^2}{t_1^2}+528\frac{t}{t_1}-204) d_5\\
&+(192\frac{t^2}{t_1^2}-288\frac{t}{t_1}+108) d_6
\end{aligned}
&\tfrac{3t_1}{4}\le t\le t_1.
\end{cases}
}
$$

### 3.3 Second time derivative

$$
\boxed{
\ddot g(t;c_d)=\frac1{t_1^2}
\begin{cases}
\begin{aligned}
&(-384\frac{t}{t_1}+96) d_0+(672\frac{t}{t_1}-144) d_1\\
&+(-352\frac{t}{t_1}+48) d_2+64\frac{t}{t_1} d_3
\end{aligned}
&0\le t<\tfrac{t_1}{4},\\[12pt]
\begin{aligned}
&(-96\frac{t}{t_1}+48) d_1+(224\frac{t}{t_1}-96) d_2\\
&+(-192\frac{t}{t_1}+64) d_3+(64\frac{t}{t_1}-16) d_4
\end{aligned}
&\tfrac{t_1}{4}\le t<\tfrac{t_1}{2},\\[12pt]
\begin{aligned}
&(-64\frac{t}{t_1}+48) d_2+(192\frac{t}{t_1}-128) d_3\\
&+(-224\frac{t}{t_1}+128) d_4+(96\frac{t}{t_1}-48) d_5
\end{aligned}
&\tfrac{t_1}{2}\le t<\tfrac{3t_1}{4},\\[12pt]
\begin{aligned}
&(-64\frac{t}{t_1}+64) d_3+(352\frac{t}{t_1}-304) d_4\\
&+(-672\frac{t}{t_1}+528) d_5+(384\frac{t}{t_1}-288) d_6
\end{aligned}
&\tfrac{3t_1}{4}\le t\le t_1.
\end{cases}
}
$$

## 4. Reparameterized trajectory and time derivatives

### 4.1 Position

Hold $c_g,c_d$ fixed when taking time derivatives. Write $s(t)=s(t;c_g,c_d)$, so that
$$
\boxed{
\mathbf p(t)=\gamma(s(t);c_g).
}
$$

### 4.2 Derivatives of the spatial parameter

Write $L=L(c_g)$ and define
$$
q(s;c_g)=\|\gamma'(s;c_g)\|,
\qquad
q_s(s;c_g)=\frac{\gamma'(s;c_g)\cdot\gamma''(s;c_g)}{q(s;c_g)}.
$$
All unmarked spatial arguments below are $(s(t);c_g)$. Differentiating $A(s(t);c_g)=Lg(t)$ gives
$$
q\dot s=L\dot g,
\qquad
q\ddot s+q_s\dot s^2=L\ddot g.
$$
Hence
$$
\boxed{
\begin{aligned}
\dot s(t)&=\frac{L\dot g(t)}{q},\\
\ddot s(t)&=\frac{L\ddot g(t)}{q}-\frac{L^2q_s\dot g(t)^2}{q^3}.
\end{aligned}
}
$$

### 4.3 Velocity and acceleration

Evaluate $\gamma'$ and $\gamma''$ at $(s(t);c_g)$. The chain rule gives
$$
\boxed{
\begin{aligned}
\dot{\mathbf p}(t)&=\gamma'\dot s(t),\\
\ddot{\mathbf p}(t)&=\gamma''\dot s(t)^2+\gamma'\ddot s(t).
\end{aligned}
}
$$

The physical speed is
$$
\boxed{
v(t)=\|\dot{\mathbf p}(t)\|=q\,|\dot s(t)|=L|\dot g(t)|.
}
$$

With nondecreasing progress as in Section 7.1, $v(t)=L\dot g(t)$ and the distance travelled from $t=0$ is $Lg(t)$. For time in seconds and spatial coordinates in metres, $v$ has units of metres per second.

Since $A'=q>0$ and $A''=q_s$ is continuous, the exact inverse satisfies
$$
(A^{-1})'(\ell;c_g)=\frac1{q(s;c_g)},
\qquad
(A^{-1})''(\ell;c_g)=-\frac{q_s(s;c_g)}{q(s;c_g)^3},
\qquad s=A^{-1}(\ell;c_g).
$$
Thus $A^{-1}\in C^2$; with $g,\gamma\in C^2$, both $s(t)$ and $\mathbf p(t)$ are $C^2$. Endpoint derivatives are one-sided.

## 5. Expanded reparameterized trajectory

### 5.1 Position

With $s(t)=A^{-1}(L(c_g)g(t;c_d);c_g)$, the spatial pieces are selected by the value of $s(t)$.

Expanding $\mathbf p(t;c_g,c_d)=\gamma(s(t);c_g)$ gives
$$
\boxed{
\mathbf p(t;c_g,c_d)=
\begin{cases}
\begin{aligned}
&(-64s(t)^3+48s(t)^2-12s(t)+1)\mathbf P_0\\
&+(112s(t)^3-72s(t)^2+12s(t))\mathbf P_1\\
&+(-\tfrac{176}{3}s(t)^3+24s(t)^2)\mathbf P_2
+\tfrac{32}{3}s(t)^3\mathbf P_3
\end{aligned}
&0\le s(t)<\tfrac14,\\[12pt]
\begin{aligned}
&(-16s(t)^3+24s(t)^2-12s(t)+2)\mathbf P_1\\
&+(\tfrac{112}{3}s(t)^3-48s(t)^2+18s(t)-\tfrac32)\mathbf P_2\\
&+(-32s(t)^3+32s(t)^2-8s(t)+\tfrac23)\mathbf P_3\\
&+(\tfrac{32}{3}s(t)^3-8s(t)^2+2s(t)-\tfrac16)\mathbf P_4
\end{aligned}
&\tfrac14\le s(t)<\tfrac12,\\[12pt]
\begin{aligned}
&(-\tfrac{32}{3}s(t)^3+24s(t)^2-18s(t)+\tfrac92)\mathbf P_2\\
&+(32s(t)^3-64s(t)^2+40s(t)-\tfrac{22}{3})\mathbf P_3\\
&+(-\tfrac{112}{3}s(t)^3+64s(t)^2-34s(t)+\tfrac{35}{6})\mathbf P_4\\
&+(16s(t)^3-24s(t)^2+12s(t)-2)\mathbf P_5
\end{aligned}
&\tfrac12\le s(t)<\tfrac34,\\[12pt]
\begin{aligned}
&(-\tfrac{32}{3}s(t)^3+32s(t)^2-32s(t)+\tfrac{32}{3})\mathbf P_3\\
&+(\tfrac{176}{3}s(t)^3-152s(t)^2+128s(t)-\tfrac{104}{3})\mathbf P_4\\
&+(-112s(t)^3+264s(t)^2-204s(t)+52)\mathbf P_5\\
&+(64s(t)^3-144s(t)^2+108s(t)-27)\mathbf P_6
\end{aligned}
&\tfrac34\le s(t)\le1.
\end{cases}
}
$$

### 5.2 First time derivative

Differentiating each spatial piece gives
$$
\boxed{
\dot{\mathbf p}(t;c_g,c_d)=\dot s(t)
\begin{cases}
\begin{aligned}
&(-192s(t)^2+96s(t)-12)\mathbf P_0\\
&+(336s(t)^2-144s(t)+12)\mathbf P_1\\
&+(-176s(t)^2+48s(t))\mathbf P_2+32s(t)^2\mathbf P_3
\end{aligned}
&0\le s(t)<\tfrac14,\\[12pt]
\begin{aligned}
&(-48s(t)^2+48s(t)-12)\mathbf P_1\\
&+(112s(t)^2-96s(t)+18)\mathbf P_2\\
&+(-96s(t)^2+64s(t)-8)\mathbf P_3\\
&+(32s(t)^2-16s(t)+2)\mathbf P_4
\end{aligned}
&\tfrac14\le s(t)<\tfrac12,\\[12pt]
\begin{aligned}
&(-32s(t)^2+48s(t)-18)\mathbf P_2\\
&+(96s(t)^2-128s(t)+40)\mathbf P_3\\
&+(-112s(t)^2+128s(t)-34)\mathbf P_4\\
&+(48s(t)^2-48s(t)+12)\mathbf P_5
\end{aligned}
&\tfrac12\le s(t)<\tfrac34,\\[12pt]
\begin{aligned}
&(-32s(t)^2+64s(t)-32)\mathbf P_3\\
&+(176s(t)^2-304s(t)+128)\mathbf P_4\\
&+(-336s(t)^2+528s(t)-204)\mathbf P_5\\
&+(192s(t)^2-288s(t)+108)\mathbf P_6
\end{aligned}
&\tfrac34\le s(t)\le1.
\end{cases}
}
$$

### 5.3 Second time derivative

For each coefficient $N(s(t))$, the chain rule gives
$$
\frac{d^2}{dt^2}N(s(t))
=N''(s(t))\dot s(t)^2+N'(s(t))\ddot s(t).
$$
Thus
$$
\boxed{
\ddot{\mathbf p}(t;c_g,c_d)=
\begin{cases}
\begin{aligned}
&\bigl[(-384s(t)+96)\dot s(t)^2
       +(-192s(t)^2+96s(t)-12)\ddot s(t)\bigr]\mathbf P_0\\
&+\bigl[(672s(t)-144)\dot s(t)^2
       +(336s(t)^2-144s(t)+12)\ddot s(t)\bigr]\mathbf P_1\\
&+\bigl[(-352s(t)+48)\dot s(t)^2
       +(-176s(t)^2+48s(t))\ddot s(t)\bigr]\mathbf P_2\\
&+\bigl[64s(t)\dot s(t)^2+32s(t)^2\ddot s(t)\bigr]\mathbf P_3
\end{aligned}
&0\le s(t)<\tfrac14,\\[12pt]
\begin{aligned}
&\bigl[(-96s(t)+48)\dot s(t)^2
       +(-48s(t)^2+48s(t)-12)\ddot s(t)\bigr]\mathbf P_1\\
&+\bigl[(224s(t)-96)\dot s(t)^2
       +(112s(t)^2-96s(t)+18)\ddot s(t)\bigr]\mathbf P_2\\
&+\bigl[(-192s(t)+64)\dot s(t)^2
       +(-96s(t)^2+64s(t)-8)\ddot s(t)\bigr]\mathbf P_3\\
&+\bigl[(64s(t)-16)\dot s(t)^2
       +(32s(t)^2-16s(t)+2)\ddot s(t)\bigr]\mathbf P_4
\end{aligned}
&\tfrac14\le s(t)<\tfrac12,\\[12pt]
\begin{aligned}
&\bigl[(-64s(t)+48)\dot s(t)^2
       +(-32s(t)^2+48s(t)-18)\ddot s(t)\bigr]\mathbf P_2\\
&+\bigl[(192s(t)-128)\dot s(t)^2
       +(96s(t)^2-128s(t)+40)\ddot s(t)\bigr]\mathbf P_3\\
&+\bigl[(-224s(t)+128)\dot s(t)^2
       +(-112s(t)^2+128s(t)-34)\ddot s(t)\bigr]\mathbf P_4\\
&+\bigl[(96s(t)-48)\dot s(t)^2
       +(48s(t)^2-48s(t)+12)\ddot s(t)\bigr]\mathbf P_5
\end{aligned}
&\tfrac12\le s(t)<\tfrac34,\\[12pt]
\begin{aligned}
&\bigl[(-64s(t)+64)\dot s(t)^2
       +(-32s(t)^2+64s(t)-32)\ddot s(t)\bigr]\mathbf P_3\\
&+\bigl[(352s(t)-304)\dot s(t)^2
       +(176s(t)^2-304s(t)+128)\ddot s(t)\bigr]\mathbf P_4\\
&+\bigl[(-672s(t)+528)\dot s(t)^2
       +(-336s(t)^2+528s(t)-204)\ddot s(t)\bigr]\mathbf P_5\\
&+\bigl[(384s(t)-288)\dot s(t)^2
       +(192s(t)^2-288s(t)+108)\ddot s(t)\bigr]\mathbf P_6
\end{aligned}
&\tfrac34\le s(t)\le1.
\end{cases}
}
$$

The pieces agree through second order at $s(t)\in\{\tfrac14,\tfrac12,\tfrac34\}$.

## 6. Derivatives with respect to control variables

Stack the spatial coordinates as $c_g=(\mathbf P_0^\top,\ldots,\mathbf P_6^\top)^\top\in\mathbb R^{14}$ and let $c_d\in\mathbb R^7$. Control derivatives hold $t$, $t_1$, and both knot vectors fixed. All displayed control and mixed derivatives are assumed to exist at the evaluation point.

### 6.1 Sensitivities of the parameter map

For $i,j=0,\ldots,6$, define
$$
\boxed{
\begin{aligned}
\mathbf S_i&=\nabla_{\mathbf P_i}s,&
\mathbf U_i&=\nabla_{\mathbf P_i}\dot s,&
\mathbf V_i&=\nabla_{\mathbf P_i}\ddot s,\\
r_j&=\frac{\partial s}{\partial d_j},&
\dot r_j&=\frac{\partial\dot s}{\partial d_j},&
\ddot r_j&=\frac{\partial\ddot s}{\partial d_j}.
\end{aligned}
}
$$

These are derivatives of the arc-length composition in Section 1, retained in chain-rule form below. The vectors $\mathbf S_i,\mathbf U_i,\mathbf V_i$ are two-dimensional columns; $r_j,\dot r_j,\ddot r_j$ are scalars. Dot notation uses equality of the corresponding mixed partial derivatives.

### 6.2 Direct derivatives of the spline functions

At fixed $s$, the spatial spline satisfies
$$
\boxed{
\frac{\partial\gamma}{\partial\mathbf P_i}=N^g_{i,4}(s)I_2,\qquad
\frac{\partial\gamma'}{\partial\mathbf P_i}={N^g_{i,4}}'(s)I_2,\qquad
\frac{\partial\gamma''}{\partial\mathbf P_i}={N^g_{i,4}}''(s)I_2.
}
$$

For the scalar spline,
$$
\boxed{
\frac{\partial g}{\partial d_j}=N^d_{j,4}(t/t_1),\qquad
\frac{\partial\dot g}{\partial d_j}=\frac{{N^d_{j,4}}'(t/t_1)}{t_1},\qquad
\frac{\partial\ddot g}{\partial d_j}=\frac{{N^d_{j,4}}''(t/t_1)}{t_1^2}.
}
$$

At fixed $s$, $\gamma$ is independent of $c_d$; $g$ is independent of $c_g$. The composed parameter $s(t;c_g,c_d)$ depends on both control vectors.

### 6.3 Chain-rule derivatives with respect to c_g

All spatial quantities below are evaluated at $(s(t;c_g,c_d);c_g)$. The $2\times2$ Jacobian blocks are
$$
\boxed{
\begin{aligned}
\frac{\partial\mathbf p}{\partial\mathbf P_i}(t;c_g,c_d)
&=N^g_{i,4}(s)I_2+\gamma'\mathbf S_i^\top,\\
\frac{\partial\dot{\mathbf p}}{\partial\mathbf P_i}(t;c_g,c_d)
&={N^g_{i,4}}'(s)\dot s\,I_2
+\gamma''\dot s\,\mathbf S_i^\top
+\gamma'\mathbf U_i^\top,\\
\frac{\partial\ddot{\mathbf p}}{\partial\mathbf P_i}(t;c_g,c_d)
&=\left[{N^g_{i,4}}''(s)\dot s^2
+{N^g_{i,4}}'(s)\ddot s\right]I_2\\
&\quad+(\gamma'''\dot s^2+\gamma''\ddot s)\mathbf S_i^\top
+2\gamma''\dot s\,\mathbf U_i^\top
+\gamma'\mathbf V_i^\top.
\end{aligned}
}
$$
For each $\mathbf f\in\{\mathbf p,\dot{\mathbf p},\ddot{\mathbf p}\}$,
$$
\frac{\partial\mathbf f}{\partial c_g}
=\begin{bmatrix}
\dfrac{\partial\mathbf f}{\partial\mathbf P_0}&\cdots&
\dfrac{\partial\mathbf f}{\partial\mathbf P_6}
\end{bmatrix}\in\mathbb R^{2\times14}.
$$

### 6.4 Chain-rule derivatives with respect to c_d

For $j=0,\ldots,6$,
$$
\boxed{
\begin{aligned}
\frac{\partial\mathbf p}{\partial d_j}
&=\gamma'r_j,\\
\frac{\partial\dot{\mathbf p}}{\partial d_j}
&=\gamma''\dot s\,r_j+\gamma'\dot r_j,\\
\frac{\partial\ddot{\mathbf p}}{\partial d_j}
&=(\gamma'''\dot s^2+\gamma''\ddot s)r_j
+2\gamma''\dot s\,\dot r_j+\gamma'\ddot r_j.
\end{aligned}
}
$$
These are two-dimensional columns evaluated at $(t;c_g,c_d)$. For each $\mathbf f\in\{\mathbf p,\dot{\mathbf p},\ddot{\mathbf p}\}$,
$$
\frac{\partial\mathbf f}{\partial c_d}
=\begin{bmatrix}
\dfrac{\partial\mathbf f}{\partial d_0}&\cdots&
\dfrac{\partial\mathbf f}{\partial d_6}
\end{bmatrix}\in\mathbb R^{2\times7}.
$$

The acceleration Jacobians in Sections 6.3–6.4 involve $\gamma'''$ and apply inside each open spatial knot span. At a knot, they exist when the corresponding one-sided expressions agree.

### 6.5 Second control derivatives of position

Define the second sensitivities of the parameter map:
$$
M_{ik,ab}=\frac{\partial^2s}{\partial P_{i,a}\partial P_{k,b}},\qquad
\mathbf W_{ij}=\nabla_{\mathbf P_i}\!\left(\frac{\partial s}{\partial d_j}\right),\qquad
h_{jk}=\frac{\partial^2s}{\partial d_j\partial d_k}.
$$

For coordinates $a,b\in\{1,2\}$, with coordinate unit vectors $\mathbf e_a,\mathbf e_b$, the spatial–spatial position derivative is
$$
\boxed{
\frac{\partial^2\mathbf p}{\partial P_{i,a}\partial P_{k,b}}
={N^g_{i,4}}'(s)\mathbf e_a S_{k,b}
+{N^g_{k,4}}'(s)\mathbf e_b S_{i,a}
+\gamma''S_{i,a}S_{k,b}
+\gamma'M_{ik,ab}.
}
$$
Here $S_{i,a}$ denotes the $a$-th entry of $\mathbf S_i$.

The spatial–temporal block, with spatial coordinates indexing columns, is
$$
\boxed{
\frac{\partial}{\partial\mathbf P_i}
\left(\frac{\partial\mathbf p}{\partial d_j}\right)
=r_j\left[{N^g_{i,4}}'(s)I_2+\gamma''\mathbf S_i^\top\right]
+\gamma'\mathbf W_{ij}^\top.
}
$$
The temporal–temporal derivative is
$$
\boxed{
\frac{\partial^2\mathbf p}{\partial d_j\partial d_k}
=\gamma''r_jr_k+\gamma'h_{jk}.
}
$$

For an objective assembled at fixed time samples,
$$
E(c_g,c_d)=\sum_m\Phi_m(\mathbf z_m),
\qquad
\mathbf z_m=
\begin{pmatrix}\mathbf p(t_m)\\\dot{\mathbf p}(t_m)\\\ddot{\mathbf p}(t_m)\end{pmatrix},
$$
write $J_{g,m}=\partial\mathbf z_m/\partial c_g$ and $J_{d,m}=\partial\mathbf z_m/\partial c_d$, obtained by stacking the Jacobians above. Then
$$
\nabla_{c_g}E=\sum_m J_{g,m}^\top\nabla\Phi_m,
\qquad
\nabla_{c_d}E=\sum_m J_{d,m}^\top\nabla\Phi_m.
$$
For $u,v\in\{g,d\}$, each Hessian block is
$$
\frac{\partial^2E}{\partial c_u\partial c_v}
=\sum_m\left[
J_{u,m}^\top\nabla^2\Phi_m J_{v,m}
+\sum_{r=1}^{6}\frac{\partial\Phi_m}{\partial z_{m,r}}
\frac{\partial^2z_{m,r}}{\partial c_u\partial c_v}
\right].
$$
Within smooth spans, second control derivatives of velocity and acceleration are the first and second time derivatives of the position blocks above, assuming the required mixed derivatives exist and commute. These require additional regularity beyond $\mathbf p\in C^2$ in time.

## 7. Constraints

### 7.1 Regularity, range, and monotonicity

Use a positive time horizon, a regular spatial curve, and nondecreasing progress controls:
$$
\boxed{
\begin{aligned}
t_1&>0,\\
q(s;c_g)&=\|\gamma'(s;c_g)\|>0,\qquad s\in[0,1],\\
0=d_0&\le d_1\le\cdots\le d_6\le1.
\end{aligned}
}
$$

These conditions imply, for $t\in[0,t_1]$,
$$
\boxed{
\begin{aligned}
g(0)&=0,&0\le g(t)&\le1,&\dot g(t)&\ge0,\\
s(0)&=0,&0\le s(t)&\le1,&\dot s(t)&\ge0.
\end{aligned}
}
$$

Spatial regularity gives $L>0$ and a $C^2$ inverse map. Equal progress control values are allowed; $\dot g(t)=0$ gives $\dot s(t)=0$ and zero physical speed.

### 7.2 Progress endpoint conditions

Clamping gives
$$
\begin{aligned}
g(0)&=d_0,&
g(t_1)&=d_6,\\
\dot g(0)&=\frac{12}{t_1}(d_1-d_0),&
\dot g(t_1)&=\frac{12}{t_1}(d_6-d_5).
\end{aligned}
$$

The final progress acceleration is
$$
\ddot g(t_1)=\frac{48d_4-144d_5+96d_6}{t_1^2}.
$$
Thus $d_5=d_6=1$ gives $g(t_1)=1$ and $\dot g(t_1)=0$, hence $s(t_1)=1$ and $\dot s(t_1)=0$. Setting $d_4=1$ as well gives $\ddot g(t_1)=\ddot s(t_1)=0$.

### 7.3 Stopping and holding at the target

Set $\mathbf P_6=\mathbf p_{\mathrm{target}}$. Sufficient conditions for arrival with zero velocity are
$$
\boxed{
s(t_1)=1,\qquad\dot s(t_1)=0
\quad\Longrightarrow\quad
\mathbf p(t_1)=\mathbf p_{\mathrm{target}},\qquad
\dot{\mathbf p}(t_1)=\mathbf0.
}
$$

To join a stationary continuation with $C^2$ continuity, impose
$$
\boxed{
s(t_1)=1,\qquad\dot s(t_1)=\ddot s(t_1)=0
\quad\Longrightarrow\quad
\dot{\mathbf p}(t_1)=\ddot{\mathbf p}(t_1)=\mathbf0.
}
$$
Then extend the trajectory by $\mathbf p(t)=\mathbf p_{\mathrm{target}}$ for $t\ge t_1$.

The corresponding sufficient control conditions are $d_5=d_6=1$ for arrival with zero velocity, and $d_4=d_5=d_6=1$ for a $C^2$ stationary continuation.

For $0\le t_{\mathrm{stop}}<t_1$, a stationary interval within the optimization horizon is obtained by
$$
\boxed{
s(t)=1\quad\text{for }t\in[t_{\mathrm{stop}},t_1]
\quad\Longrightarrow\quad
\mathbf p(t)=\mathbf p_{\mathrm{target}},\qquad
\dot{\mathbf p}(t)=\ddot{\mathbf p}(t)=\mathbf0.
}
$$

For this knot vector, $d_3=d_4=d_5=d_6=1$ gives $g(t)=s(t)=1$ on $[3t_1/4,t_1]$.
