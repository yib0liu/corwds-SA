# Time Reparameterization by a Scalar B-Spline

Spatial curve and basis functions: [Spatial B-Spline Formulation](SPATIAL_BSPLINE_FORMULATION_EN.md).

## 1. Spatial curve and time-to-parameter map

Let
$$
\gamma(s;c_g)=\sum_{i=0}^{n_g-1}N^g_{i,k_g}(s)\mathbf P_i,\qquad k_g\in\{4,5\},
\qquad s\in[0,1],
\qquad \gamma\in C^2.
$$

The trajectory configuration is $k_g=5$, $k_d=4$, with independently user-specified $n_g,n_d\in\{5,\ldots,15\}$. Both basis orders support every count from 5 to 15 with clamped uniform knots. The API defaults are $n_g=n_d=7$, $k_g=5$, $k_d=4$; explicit order overrides remain available for comparisons.

Sections 2.2–7 give expanded seven-control examples with $k_d=4$. Section 8 gives the formulas for independent counts and orders. Complete explicit coefficient tables: [cubic, k=4](CUBIC_BSPLINE_COEFFICIENTS_EN.md) and [quartic, k=5](BSPLINE_COEFFICIENTS_EN.md).

The scalar spline $g$ maps physical time directly to the spatial spline parameter:
$$
\boxed{
g(\cdot;c_d):[0,t_1]\longrightarrow[0,1],
\qquad s(t;c_d)=g(t;c_d).
}
$$
The reparameterized curve is
$$
\boxed{
\mathbf p(t;c_g,c_d)=\gamma(g(t;c_d);c_g).
}
$$

Primes on $\gamma$ denote derivatives with respect to $s$; dots denote derivatives with respect to physical time $t$. The controls $c_g$ determine the spatial curve, and $c_d$ determine the time-to-parameter map.

## 2. Time normalization and scalar spline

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

For example, $t_1=40\,\mathrm{s}$ gives $t\in[0,40]$ and $\tau=t/40\in[0,1]$. The physical duration is specified for each run.

### 2.2 Time-to-parameter spline: seven-control cubic example

Use the cubic basis from Section 4.1 of the spatial formulation:
$$
k_d=4,\qquad n_d=7,
$$
$$
U_d=[0,0,0,0,\tfrac14,\tfrac12,\tfrac34,1,1,1,1],
\qquad N^d_{j,4}(\tau)=N^g_{j,4}(\tau).
$$

For scalar control values $c_d=(d_0,\ldots,d_6)^\top$, the time-to-parameter spline is
$$
\boxed{
g(t;c_d)=\sum_{j=0}^{6}N^d_{j,4}\!\left(\frac{t}{t_1}\right)d_j.
}
$$

Constraints on $c_d$ are collected in Section 7.1.

## 3. Explicit parameter map and time derivatives

With $t_1$ and $c_d$ fixed, $d\tau/dt=1/t_1$. Primes on $N^d$ denote derivatives with respect to $\tau$, and dots denote derivatives with respect to $t$. Applying the chain rule gives
$$
\boxed{
\begin{aligned}
\dot g(t;c_d)
&=\frac1{t_1}\sum_{j=0}^{6}{N^d_{j,4}}'\!\left(\frac{t}{t_1}\right)d_j.
\end{aligned}
}
$$

### 3.1 Spatial parameter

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

## 4. Reparameterized trajectory and time derivatives

### 4.1 Position

Hold $c_g,c_d$ fixed when taking time derivatives. Then
$$
\boxed{
\mathbf p(t)=\gamma(g(t);c_g).
}
$$

### 4.2 Derivatives of the spatial parameter

Since $s(t)=g(t;c_d)$,
$$
\boxed{
\begin{aligned}
\dot s(t)&=\dot g(t).
\end{aligned}
}
$$
The explicit expressions for $g,\dot g$ are given in Section 3.

### 4.3 Velocity

Evaluate $\gamma'$ at $(g(t;c_d);c_g)$. The chain rule gives
$$
\boxed{
\begin{aligned}
\dot{\mathbf p}(t)&=\gamma'\dot g(t).
\end{aligned}
}
$$

The physical speed is
$$
\boxed{
v(t)=\|\dot{\mathbf p}(t)\|=\|\gamma'(g(t);c_g)\|\,|\dot g(t)|.
}
$$

For time in seconds and spatial coordinates in metres, $v$ has units of metres per second. Since both $\gamma$ and $g$ are $C^2$, their composition $\mathbf p$ is $C^2$ on the time interval. Endpoint derivatives are one-sided.

## 5. Expanded reparameterized trajectory

Sections 5.1–5.2 use $k_g=4$; Sections 5.3–5.4 use $k_g=5$. Both use $k_d=4$.

### 5.1 Position

Throughout this section, $s(t)=g(t;c_d)$ and $\dot s(t)=\dot g(t;c_d)$. The spatial pieces are selected by the value of $s(t)$.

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

### 5.3 Quartic spatial position: $k_g=5$, $k_d=4$

Use $n_g=n_d=7$ and
$$
U_g=[0,0,0,0,0,\tfrac13,\tfrac23,1,1,1,1,1],\qquad
U_d=[0,0,0,0,\tfrac14,\tfrac12,\tfrac34,1,1,1,1].
$$
The explicit $s(t)=g(t;c_d)$ and $\dot s(t)=\dot g(t;c_d)$ remain those in Section 3. Spatial pieces are selected by $s(t)$ at $1/3$ and $2/3$; temporal pieces are selected by $t/t_1$ at $1/4$, $1/2$, and $3/4$.

$$
\boxed{
\mathbf p(t;c_g,c_d)=
\begin{cases}
\begin{aligned}
&(81s(t)^4-108s(t)^3+54s(t)^2-12s(t)+1)\mathbf P_0\\
&+(-\tfrac{1215}{8}s(t)^4+189s(t)^3-81s(t)^2+12s(t))\mathbf P_1\\
&+(\tfrac{765}{8}s(t)^4-99s(t)^3+27s(t)^2)\mathbf P_2\\
&+(-\tfrac{117}{4}s(t)^4+18s(t)^3)\mathbf P_3\\
&+(\tfrac{9}{2}s(t)^4)\mathbf P_4
\end{aligned}
&0\le s(t)<\tfrac13\\[12pt]
\begin{aligned}
&(\tfrac{81}{8}s(t)^4-27s(t)^3+27s(t)^2-12s(t)+2)\mathbf P_1\\
&+(-\tfrac{207}{8}s(t)^4+63s(t)^3-54s(t)^2+18s(t)-\tfrac{3}{2})\mathbf P_2\\
&+(\tfrac{63}{2}s(t)^4-63s(t)^3+\tfrac{81}{2}s(t)^2-9s(t)+\tfrac{3}{4})\mathbf P_3\\
&+(-\tfrac{207}{8}s(t)^4+\tfrac{81}{2}s(t)^3-\tfrac{81}{4}s(t)^2+\tfrac{9}{2}s(t)-\tfrac{3}{8})\mathbf P_4\\
&+(\tfrac{81}{8}s(t)^4-\tfrac{27}{2}s(t)^3+\tfrac{27}{4}s(t)^2-\tfrac{3}{2}s(t)+\tfrac{1}{8})\mathbf P_5
\end{aligned}
&\tfrac13\le s(t)<\tfrac23\\[12pt]
\begin{aligned}
&(\tfrac{9}{2}s(t)^4-18s(t)^3+27s(t)^2-18s(t)+\tfrac{9}{2})\mathbf P_2\\
&+(-\tfrac{117}{4}s(t)^4+99s(t)^3-\tfrac{243}{2}s(t)^2+63s(t)-\tfrac{45}{4})\mathbf P_3\\
&+(\tfrac{765}{8}s(t)^4-\tfrac{567}{2}s(t)^3+\tfrac{1215}{4}s(t)^2-\tfrac{279}{2}s(t)+\tfrac{189}{8})\mathbf P_4\\
&+(-\tfrac{1215}{8}s(t)^4+\tfrac{837}{2}s(t)^3-\tfrac{1701}{4}s(t)^2+\tfrac{381}{2}s(t)-\tfrac{255}{8})\mathbf P_5\\
&+(81s(t)^4-216s(t)^3+216s(t)^2-96s(t)+16)\mathbf P_6
\end{aligned}
&\tfrac23\le s(t)\le1.
\end{cases}
}
$$

### 5.4 Quartic spatial case: first time derivative

$$
\boxed{
\dot{\mathbf p}(t;c_g,c_d)=\dot s(t)
\begin{cases}
\begin{aligned}
&(324s(t)^3-324s(t)^2+108s(t)-12)\mathbf P_0\\
&+(-\tfrac{1215}{2}s(t)^3+567s(t)^2-162s(t)+12)\mathbf P_1\\
&+(\tfrac{765}{2}s(t)^3-297s(t)^2+54s(t))\mathbf P_2\\
&+(-117s(t)^3+54s(t)^2)\mathbf P_3\\
&+(18s(t)^3)\mathbf P_4
\end{aligned}
&0\le s(t)<\tfrac13\\[12pt]
\begin{aligned}
&(\tfrac{81}{2}s(t)^3-81s(t)^2+54s(t)-12)\mathbf P_1\\
&+(-\tfrac{207}{2}s(t)^3+189s(t)^2-108s(t)+18)\mathbf P_2\\
&+(126s(t)^3-189s(t)^2+81s(t)-9)\mathbf P_3\\
&+(-\tfrac{207}{2}s(t)^3+\tfrac{243}{2}s(t)^2-\tfrac{81}{2}s(t)+\tfrac{9}{2})\mathbf P_4\\
&+(\tfrac{81}{2}s(t)^3-\tfrac{81}{2}s(t)^2+\tfrac{27}{2}s(t)-\tfrac{3}{2})\mathbf P_5
\end{aligned}
&\tfrac13\le s(t)<\tfrac23\\[12pt]
\begin{aligned}
&(18s(t)^3-54s(t)^2+54s(t)-18)\mathbf P_2\\
&+(-117s(t)^3+297s(t)^2-243s(t)+63)\mathbf P_3\\
&+(\tfrac{765}{2}s(t)^3-\tfrac{1701}{2}s(t)^2+\tfrac{1215}{2}s(t)-\tfrac{279}{2})\mathbf P_4\\
&+(-\tfrac{1215}{2}s(t)^3+\tfrac{2511}{2}s(t)^2-\tfrac{1701}{2}s(t)+\tfrac{381}{2})\mathbf P_5\\
&+(324s(t)^3-648s(t)^2+432s(t)-96)\mathbf P_6
\end{aligned}
&\tfrac23\le s(t)\le1.
\end{cases}
}
$$

## 6. Evaluation and derivatives in control variables

Write $c_g=(\mathbf P_0^\top,\ldots,\mathbf P_6^\top)^\top\in\mathbb R^{14}$ and $c_d=(d_0,\ldots,d_6)^\top\in\mathbb R^7$. Control derivatives hold $t$, $t_1$, and the knot vectors fixed.

Sections 6.1–6.6 use $k_g=k_d=4$. Both splines then use the same basis:
$$
N_i(u):=N^g_{i,4}(u)=N^d_{i,4}(u),\qquad \tau=\frac{t}{t_1}.
$$
Primes on $N_i$ denote derivatives with respect to its argument. Their polynomial values are listed in Section 6.5.

### 6.1 Evaluation from the controls

Substituting the scalar spline into the spatial spline gives
$$
\boxed{
s=\sum_{j=0}^{6}N_j(\tau)d_j,\qquad
\mathbf p(t;c_g,c_d)
=\sum_{i=0}^{6}N_i\!\left(\sum_{j=0}^{6}N_j(\tau)d_j\right)\mathbf P_i.
}
$$
Using $s$ for the displayed sum, both evaluated quantities are
$$
\boxed{
\begin{aligned}
\mathbf p
&=\sum_{i=0}^{6}N_i(s)\mathbf P_i,\\
\dot{\mathbf p}
&=\frac1{t_1}\sum_{i=0}^{6}\mathbf P_i
\left[N_i'(s)\left(\sum_{r=0}^{6}N_r'(\tau)d_r\right)\right].
\end{aligned}
}
$$

### 6.2 First derivatives with respect to c_g

Since $s$ depends only on $c_d$, the $2\times2$ blocks are
$$
\boxed{
\begin{aligned}
\frac{\partial\mathbf p}{\partial\mathbf P_i}
&=N_i(s)I_2,\\
\frac{\partial\dot{\mathbf p}}{\partial\mathbf P_i}
&=\frac1{t_1}N_i'(s)
\left(\sum_{r=0}^{6}N_r'(\tau)d_r\right)I_2.
\end{aligned}
}
$$
For each $\mathbf f\in\{\mathbf p,\dot{\mathbf p}\}$,
$$
\frac{\partial\mathbf f}{\partial c_g}
=\begin{bmatrix}
\dfrac{\partial\mathbf f}{\partial\mathbf P_0}&\cdots&
\dfrac{\partial\mathbf f}{\partial\mathbf P_6}
\end{bmatrix}\in\mathbb R^{2\times14}.
$$

### 6.3 First derivatives with respect to c_d

The scalar map gives
$$
\frac{\partial s}{\partial d_j}=N_j(\tau),\qquad
\frac{\partial\dot s}{\partial d_j}=\frac{N_j'(\tau)}{t_1}.
$$
For $j=0,\ldots,6$, the two-dimensional columns are
$$
\boxed{
\begin{aligned}
\frac{\partial\mathbf p}{\partial d_j}
&=\sum_{i=0}^{6}\mathbf P_i\left[N_i'(s)N_j(\tau)\right],\\
\frac{\partial\dot{\mathbf p}}{\partial d_j}
&=\frac1{t_1}\sum_{i=0}^{6}\mathbf P_i\left[
N_i''(s)N_j(\tau)\left(\sum_{r=0}^{6}N_r'(\tau)d_r\right)
+N_i'(s)N_j'(\tau)
\right].
\end{aligned}
}
$$
For each $\mathbf f\in\{\mathbf p,\dot{\mathbf p}\}$,
$$
\frac{\partial\mathbf f}{\partial c_d}
=\begin{bmatrix}
\dfrac{\partial\mathbf f}{\partial d_0}&\cdots&
\dfrac{\partial\mathbf f}{\partial d_6}
\end{bmatrix}\in\mathbb R^{2\times7}.
$$

### 6.4 Second derivatives with respect to the controls

**Spatial–spatial blocks.** Each evaluated quantity is linear in $c_g$. For $a,b\in\{1,2\}$ and $\mathbf f\in\{\mathbf p,\dot{\mathbf p}\}$,
$$
\boxed{
\frac{\partial^2\mathbf f}{\partial P_{i,a}\partial P_{h,b}}=\mathbf0.
}
$$

**Spatial–temporal blocks.** With spatial coordinates indexing columns,
$$
\boxed{
\begin{aligned}
\frac{\partial}{\partial\mathbf P_i}
\left(\frac{\partial\mathbf p}{\partial d_j}\right)
&=N_i'(s)N_j(\tau)I_2,\\
\frac{\partial}{\partial\mathbf P_i}
\left(\frac{\partial\dot{\mathbf p}}{\partial d_j}\right)
&=\frac1{t_1}\left[
N_i''(s)N_j(\tau)\left(\sum_{r=0}^{6}N_r'(\tau)d_r\right)
+N_i'(s)N_j'(\tau)
\right]I_2.
\end{aligned}
}
$$

**Temporal–temporal blocks.**
$$
\boxed{
\begin{aligned}
\frac{\partial^2\mathbf p}{\partial d_j\partial d_k}
&=\sum_{i=0}^{6}\mathbf P_i\left[N_i''(s)N_j(\tau)N_k(\tau)\right],\\
\frac{\partial^2\dot{\mathbf p}}{\partial d_j\partial d_k}
&=\frac1{t_1}\sum_{i=0}^{6}\mathbf P_i\left[
N_i'''(s)N_j(\tau)N_k(\tau)\left(\sum_{r=0}^{6}N_r'(\tau)d_r\right)\right.\\
&\quad\left.+N_i''(s)\bigl(N_j'(\tau)N_k(\tau)+N_j(\tau)N_k'(\tau)\bigr)
\right].
\end{aligned}
}
$$

Position has continuous second control derivatives. The velocity control Hessian involves third spatial derivatives; at spatial knots, its existence requires the corresponding one-sided derivatives to match. The formulas above involving $N_i'''$ are classical derivatives inside open spatial spans. At domain endpoints, derivatives are understood from the admissible side.

### 6.5 Polynomial values used in the formulas

For either argument $u=s$ or $u=\tau$, select the interval containing $u$. Unlisted indices have zero basis values and derivatives on that interval.

| Interval | $i$ | $N_i(u)$ | $N_i'(u)$ | $N_i''(u)$ | $N_i'''(u)$ |
|---|---:|---|---|---|---:|
| $[0,\tfrac14)$ | 0 | $-64u^3+48u^2-12u+1$ | $-192u^2+96u-12$ | $-384u+96$ | $-384$ |
| $[0,\tfrac14)$ | 1 | $112u^3-72u^2+12u$ | $336u^2-144u+12$ | $672u-144$ | $672$ |
| $[0,\tfrac14)$ | 2 | $-\tfrac{176}{3}u^3+24u^2$ | $-176u^2+48u$ | $-352u+48$ | $-352$ |
| $[0,\tfrac14)$ | 3 | $\tfrac{32}{3}u^3$ | $32u^2$ | $64u$ | $64$ |
| $[\tfrac14,\tfrac12)$ | 1 | $-16u^3+24u^2-12u+2$ | $-48u^2+48u-12$ | $-96u+48$ | $-96$ |
| $[\tfrac14,\tfrac12)$ | 2 | $\tfrac{112}{3}u^3-48u^2+18u-\tfrac32$ | $112u^2-96u+18$ | $224u-96$ | $224$ |
| $[\tfrac14,\tfrac12)$ | 3 | $-32u^3+32u^2-8u+\tfrac23$ | $-96u^2+64u-8$ | $-192u+64$ | $-192$ |
| $[\tfrac14,\tfrac12)$ | 4 | $\tfrac{32}{3}u^3-8u^2+2u-\tfrac16$ | $32u^2-16u+2$ | $64u-16$ | $64$ |
| $[\tfrac12,\tfrac34)$ | 2 | $-\tfrac{32}{3}u^3+24u^2-18u+\tfrac92$ | $-32u^2+48u-18$ | $-64u+48$ | $-64$ |
| $[\tfrac12,\tfrac34)$ | 3 | $32u^3-64u^2+40u-\tfrac{22}{3}$ | $96u^2-128u+40$ | $192u-128$ | $192$ |
| $[\tfrac12,\tfrac34)$ | 4 | $-\tfrac{112}{3}u^3+64u^2-34u+\tfrac{35}{6}$ | $-112u^2+128u-34$ | $-224u+128$ | $-224$ |
| $[\tfrac12,\tfrac34)$ | 5 | $16u^3-24u^2+12u-2$ | $48u^2-48u+12$ | $96u-48$ | $96$ |
| $[\tfrac34,1]$ | 3 | $-\tfrac{32}{3}u^3+32u^2-32u+\tfrac{32}{3}$ | $-32u^2+64u-32$ | $-64u+64$ | $-64$ |
| $[\tfrac34,1]$ | 4 | $\tfrac{176}{3}u^3-152u^2+128u-\tfrac{104}{3}$ | $176u^2-304u+128$ | $352u-304$ | $352$ |
| $[\tfrac34,1]$ | 5 | $-112u^3+264u^2-204u+52$ | $-336u^2+528u-204$ | $-672u+528$ | $-672$ |
| $[\tfrac34,1]$ | 6 | $64u^3-144u^2+108u-27$ | $192u^2-288u+108$ | $384u-288$ | $384$ |

At an interior knot, the third-derivative column gives the right-hand value; at $u=1$, it gives the left-hand value. The spatial interval is selected by $s=\sum_jN_j(\tau)d_j$ and the temporal interval by $\tau=t/t_1$.

### 6.6 A fully polynomial control derivative

For $0\le\tau<\tfrac14$ and $0\le s<\tfrac14$,
$$
s=(-64\tau^3+48\tau^2-12\tau+1)d_0
+(112\tau^3-72\tau^2+12\tau)d_1
+(-\tfrac{176}{3}\tau^3+24\tau^2)d_2
+\tfrac{32}{3}\tau^3d_3.
$$
The position and representative spatial and temporal control derivatives become
$$
\begin{aligned}
\mathbf p
&=(-64s^3+48s^2-12s+1)\mathbf P_0
+(112s^3-72s^2+12s)\mathbf P_1\\
&\quad+(-\tfrac{176}{3}s^3+24s^2)\mathbf P_2
+\tfrac{32}{3}s^3\mathbf P_3,\\[4pt]
\frac{\partial\mathbf p}{\partial\mathbf P_0}
&=(-64s^3+48s^2-12s+1)I_2,\\[4pt]
\frac{\partial\mathbf p}{\partial d_0}
&=(-64\tau^3+48\tau^2-12\tau+1)\left[
(-192s^2+96s-12)\mathbf P_0\right.\\
&\quad\left.+(336s^2-144s+12)\mathbf P_1
+(-176s^2+48s)\mathbf P_2+32s^2\mathbf P_3\right],\\[4pt]
\frac{\partial^2\mathbf p}{\partial d_0^2}
&=(-64\tau^3+48\tau^2-12\tau+1)^2\left[
(-384s+96)\mathbf P_0\right.\\
&\quad\left.+(672s-144)\mathbf P_1
+(-352s+48)\mathbf P_2+64s\mathbf P_3\right].
\end{aligned}
$$

### 6.7 Quartic spatial and cubic temporal bases

For $k_g=5$, $k_d=4$, and $n_g=n_d=7$, distinguish the two bases:
$$
N_i^g(s):=N^g_{i,5}(s),\qquad
N_j^d(\tau):=N^d_{j,4}(\tau),\qquad \tau=\frac{t}{t_1}.
$$
Primes differentiate the argument of the corresponding basis. The expanded spatial basis, its first two derivative coefficients, and its third and fourth derivatives are in Sections 4.2, 6.2 of the spatial formulation. Temporal basis polynomials and derivatives are the cubic entries of Section 6.5 evaluated at $\tau$.

With $s=\sum_{j=0}^{6}N_j^d(\tau)d_j$, the evaluated quantities are
$$
\boxed{
\begin{aligned}
\mathbf p
&=\sum_{i=0}^{6}N_i^g(s)\mathbf P_i,\\
\dot{\mathbf p}
&=\frac1{t_1}\sum_{i=0}^{6}\mathbf P_i
\left[{N_i^g}'(s)\left(\sum_{r=0}^{6}{N_r^d}'(\tau)d_r\right)\right].
\end{aligned}
}
$$

### 6.8 Quartic spatial case: control Jacobians

**Spatial controls.**

Since $s$ depends only on $c_d$, the $2\times2$ blocks are
$$
\boxed{
\begin{aligned}
\frac{\partial\mathbf p}{\partial\mathbf P_i}
&=N_i^g(s)I_2,\\
\frac{\partial\dot{\mathbf p}}{\partial\mathbf P_i}
&=\frac1{t_1}{N_i^g}'(s)
\left(\sum_{r=0}^{6}{N_r^d}'(\tau)d_r\right)I_2.
\end{aligned}
}
$$
For each $\mathbf f\in\{\mathbf p,\dot{\mathbf p}\}$,
$$
\frac{\partial\mathbf f}{\partial c_g}
=\begin{bmatrix}
\dfrac{\partial\mathbf f}{\partial\mathbf P_0}&\cdots&
\dfrac{\partial\mathbf f}{\partial\mathbf P_6}
\end{bmatrix}\in\mathbb R^{2\times14}.
$$


**Temporal controls.**

The scalar map gives
$$
\frac{\partial s}{\partial d_j}=N_j^d(\tau),\qquad
\frac{\partial\dot s}{\partial d_j}=\frac{{N_j^d}'(\tau)}{t_1}.
$$
For $j=0,\ldots,6$, the two-dimensional columns are
$$
\boxed{
\begin{aligned}
\frac{\partial\mathbf p}{\partial d_j}
&=\sum_{i=0}^{6}\mathbf P_i\left[{N_i^g}'(s)N_j^d(\tau)\right],\\
\frac{\partial\dot{\mathbf p}}{\partial d_j}
&=\frac1{t_1}\sum_{i=0}^{6}\mathbf P_i\left[
{N_i^g}''(s)N_j^d(\tau)\left(\sum_{r=0}^{6}{N_r^d}'(\tau)d_r\right)
+{N_i^g}'(s){N_j^d}'(\tau)
\right].
\end{aligned}
}
$$
For each $\mathbf f\in\{\mathbf p,\dot{\mathbf p}\}$,
$$
\frac{\partial\mathbf f}{\partial c_d}
=\begin{bmatrix}
\dfrac{\partial\mathbf f}{\partial d_0}&\cdots&
\dfrac{\partial\mathbf f}{\partial d_6}
\end{bmatrix}\in\mathbb R^{2\times7}.
$$

### 6.9 Quartic spatial case: control Hessians

**Spatial–spatial blocks.** Each evaluated quantity is linear in $c_g$. For $a,b\in\{1,2\}$ and $\mathbf f\in\{\mathbf p,\dot{\mathbf p}\}$,
$$
\boxed{
\frac{\partial^2\mathbf f}{\partial P_{i,a}\partial P_{h,b}}=\mathbf0.
}
$$

**Spatial–temporal blocks.** With spatial coordinates indexing columns,
$$
\boxed{
\begin{aligned}
\frac{\partial}{\partial\mathbf P_i}
\left(\frac{\partial\mathbf p}{\partial d_j}\right)
&={N_i^g}'(s)N_j^d(\tau)I_2,\\
\frac{\partial}{\partial\mathbf P_i}
\left(\frac{\partial\dot{\mathbf p}}{\partial d_j}\right)
&=\frac1{t_1}\left[
{N_i^g}''(s)N_j^d(\tau)\left(\sum_{r=0}^{6}{N_r^d}'(\tau)d_r\right)
+{N_i^g}'(s){N_j^d}'(\tau)
\right]I_2.
\end{aligned}
}
$$

**Temporal–temporal blocks.**
$$
\boxed{
\begin{aligned}
\frac{\partial^2\mathbf p}{\partial d_j\partial d_k}
&=\sum_{i=0}^{6}\mathbf P_i\left[{N_i^g}''(s)N_j^d(\tau)N_k^d(\tau)\right],\\
\frac{\partial^2\dot{\mathbf p}}{\partial d_j\partial d_k}
&=\frac1{t_1}\sum_{i=0}^{6}\mathbf P_i\left[
{N_i^g}'''(s)N_j^d(\tau)N_k^d(\tau)\left(\sum_{r=0}^{6}{N_r^d}'(\tau)d_r\right)\right.\\
&\quad\left.+{N_i^g}''(s)\bigl({N_j^d}'(\tau)N_k^d(\tau)+N_j^d(\tau){N_k^d}'(\tau)\bigr)
\right].
\end{aligned}
}
$$

### 6.10 Regularity for $k_g=5$, $k_d=4$

At fixed $t,t_1$ and knot vectors, the guarantees across spatial knots are

| Quantity | Regularity in $(c_g,c_d)$ | Control derivatives |
|---|---|---|
| $\mathbf p$ | $C^3$ | Jacobian and Hessian are continuous |
| $\dot{\mathbf p}$ | $C^2$ | Jacobian and Hessian are continuous |

The velocity Hessian uses spatial derivatives through order three, which are continuous across the spatial knots.

At fixed time, $g$ and its time derivatives are linear in $c_d$. Thus $k_d=4$ suffices for the stated control regularity. As a function of time, the composition remains guaranteed $C^2$ because the temporal spline is cubic. Domain endpoint derivatives are understood from the admissible side.

### 6.11 Objective derivatives

The energy, gradient, and Hessian assembled from these trajectory derivatives are derived in [Energy Formulation and Control Derivatives](ENERGY_FORMULATION_EN.md).

## 7. Optional monotonicity and endpoint conditions

In the current optimization, only the initial temporal control $d_0$ is fixed.
The final temporal control $d_{n_d-1}$ is free, so $g(t_1)=d_{n_d-1}$ is optimized.
Traversing the entire spatial curve within $[0,t_1]$ is not required.
The target is prescribed for each solve. When initialization follows a path planned
to that target, $\mathbf P_{n_g-1}^{(0)}=\mathbf p_{\mathrm{target}}$; the target stays
fixed as the spatial controls are optimized.

The conditions below describe a nondecreasing map on the closed range $[0,1]$.
Current energy optimization uses the strict sampled range barrier in
[Energy Section 12](ENERGY_FORMULATION_EN.md#12-time-map-range-barrier-and-feasible-steps);
it does not impose monotonicity or the endpoint equalities $g=0,1$.

### 7.1 Time horizon, range, and monotonicity

Use a positive time horizon and nondecreasing scalar control values:
$$
\boxed{
\begin{aligned}
t_1&>0,\\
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

Equal scalar control values are allowed; $\dot g(t)=0$ gives zero physical speed. The $C^2$ composition remains valid when the spatial tangent vanishes.

### 7.2 Parameter endpoint conditions

The clamped knot vector gives
$$
\begin{aligned}
g(0)&=d_0,&
g(t_1)&=d_6,\\
\dot g(0)&=\frac{12}{t_1}(d_1-d_0),&
\dot g(t_1)&=\frac{12}{t_1}(d_6-d_5).
\end{aligned}
$$

Thus $d_5=d_6=1$ gives $g(t_1)=1$ and $\dot g(t_1)=0$, hence $s(t_1)=1$ and $\dot s(t_1)=0$.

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

The sufficient control conditions are $d_5=d_6=1$ for arrival with zero velocity. Setting $d_4=d_5=d_6=1$ also gives a $C^2$ join to the stationary continuation $\mathbf p(t)=\mathbf p_{\mathrm{target}}$ for $t\ge t_1$.

For $0\le t_{\mathrm{stop}}<t_1$, a stationary interval within the optimization horizon is obtained by
$$
\boxed{
s(t)=1\quad\text{for }t\in[t_{\mathrm{stop}},t_1]
\quad\Longrightarrow\quad
\mathbf p(t)=\mathbf p_{\mathrm{target}},\qquad
\dot{\mathbf p}(t)=\mathbf0.
}
$$

For this knot vector, $d_3=d_4=d_5=d_6=1$ gives $g(t)=s(t)=1$ on $[3t_1/4,t_1]$.


## 8. Independently specified control counts and orders

Specify $n_g,n_d,k_g,k_d$. Let $D=2n_g+n_d$ and
$$
\theta=(\mathbf P_0^\top,\ldots,\mathbf P_{n_g-1}^\top,d_0,\ldots,d_{n_d-1})^\top.
$$
For each pair $(n,k)$, the knot vector has $k$ zeros, interior nodes
$j/(n-k+1)$ for $j=1,\ldots,n-k$, and $k$ ones. Define
$$
T_j(t)=N^d_{j,k_d}(t/t_1),\qquad
\dot T_j(t)=\frac1{t_1}{N^d_{j,k_d}}'(t/t_1),
$$
$$
s(t)=\sum_{j=0}^{n_d-1}T_j(t)d_j,\qquad
\dot s(t)=\sum_{j=0}^{n_d-1}\dot T_j(t)d_j.
$$
With $N_i=N^g_{i,k_g}(s(t))$ and primes denoting spatial-parameter derivatives,
$$
\mathbf p=\sum_{i=0}^{n_g-1}N_i\mathbf P_i,\qquad
\dot{\mathbf p}=\dot s\sum_{i=0}^{n_g-1}N_i'\mathbf P_i.
$$
For $i=0,\ldots,n_g-1$ and $j=0,\ldots,n_d-1$, the control Jacobian blocks are
$$
\frac{\partial\mathbf p}{\partial\mathbf P_i}=N_i I_2,\qquad
\frac{\partial\dot{\mathbf p}}{\partial\mathbf P_i}=N_i'\dot s I_2,
$$
$$
\frac{\partial\mathbf p}{\partial d_j}=\gamma_s T_j,\qquad
\frac{\partial\dot{\mathbf p}}{\partial d_j}=\gamma_{ss}\dot s T_j+\gamma_s\dot T_j.
$$
Pure spatial-control Hessian blocks vanish. The mixed blocks are
$$
\frac{\partial^2\mathbf p}{\partial\mathbf P_i\partial d_j}=N_i'T_j I_2,\qquad
\frac{\partial^2\dot{\mathbf p}}{\partial\mathbf P_i\partial d_j}=(N_i''\dot sT_j+N_i'\dot T_j)I_2.
$$
For $j,h=0,\ldots,n_d-1$,
$$
\frac{\partial^2\mathbf p}{\partial d_j\partial d_h}=\gamma_{ss}T_jT_h,
$$
$$
\frac{\partial^2\dot{\mathbf p}}{\partial d_j\partial d_h}
=\gamma_{sss}\dot sT_jT_h+\gamma_{ss}(\dot T_jT_h+T_j\dot T_h).
$$
Each output has a $2\times D$ Jacobian and two $D\times D$ component Hessians.
Here $\gamma_s=\sum_iN_i'\mathbf P_i$,
$\gamma_{ss}=\sum_iN_i''\mathbf P_i$, and
$\gamma_{sss}=\sum_iN_i'''\mathbf P_i$.

The optional closed-range monotonicity conditions of Section 7 generalize to
$$
t_1>0,\qquad 0=d_0\le d_1\le\cdots\le d_{n_d-1}\le1.
$$
For clamped uniform temporal knots,
$$
g(0)=d_0,\quad g(t_1)=d_{n_d-1},\quad
\dot g(0)=\frac{(k_d-1)(n_d-k_d+1)}{t_1}(d_1-d_0),
$$
$$
\dot g(t_1)=\frac{(k_d-1)(n_d-k_d+1)}{t_1}(d_{n_d-1}-d_{n_d-2}).
$$
Thus $\mathbf P_{n_g-1}=\mathbf p_{\mathrm{target}}$ and
$d_{n_d-2}=d_{n_d-1}=1$ impose arrival with zero velocity.
A constant temporal span occurs when its $k_d$ active scalar controls are equal.
