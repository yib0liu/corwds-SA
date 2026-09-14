# corwds-SA 轨迹优化：目标函数（Energy）全流程数学推导

> ⚠️ **本译文尚未同步 2026-09-12 的实现修正。以英文版 `ENERGY_DERIVATION_EN.md` 为准。**
>
> 英文版已按 A 阶段修正重写，新增/改动的章节是：
> - **§0.0** 本文档对应的实现版本（HEAD、环境、扩展哈希、effective config、真实节点数）
> - **§0.1** 旧文案纠错表（`C1⇒C2 加速度`、`C2⇒Newton 收敛`、`softplus 可行侧为 0`、
>   `sdf>0.4 等价 0.4m 净空`、`1e9 会把状态推回来`、`采样检查等价 CCD`、
>   `固定 c_d[0] 即 s(0)=0`、`cd_mono_mode`、`optimizer5._pin_mask`、墙节点 200/300 不一致）
> - **§2.0** 速度项的 `max(‖ṗ‖, ε)` 截平：截平球内 g/H 恒为 0，`‖ṗ‖=ε` 处为折点
> - **§2.5** attraction：pseudo-Huber 有界项（平均形式），`d≤σ` 时值与梯度恒为 0，远处梯度饱和到 `σ`
> - **§2.7** mono：无模式开关，硬阈值导致 `C¹` 而非 `C²`
> - **§3 / §4** 逆弧长与 `c_d[0]=0` 精确化；阶段闸门 `ensure_feasible` 与 `stage_status`；
>   移除步长 `1e-10` 兜底；`coll_n_t` 141；墙节点统一 300
> - **§5** 保证与限制（采样软约束、非凸、仅局部收敛、非连续 CCD、不保证到达）
> - **§7** 八项追溯表（公式 / 值 / 梯度 / Hessian / 定义域 / 节点 / 测试）
> - **§8** 支撑本文档的测试清单
>
> 关键实测（10 agent，带 attraction，`k=4`）：修正前 round 3 打满 1000 次迭代、
> `‖∇E‖=8.64e-02` 不收敛；修正后 78 次迭代收敛到 `4.96e-07`，wall 303s → 80s。
> **注意**：`coll_n_t` 由 120 改为 141 改变了离散目标，前后数值不可直接比较。
> 详见 `changelog/0009-energy-math-a-stage.md`。

> 所有公式严格对应 `math/` 下的实现代码，非凭空设定。
> 主要来源：
> - 数值能量 / 梯度 / Hessian：`grad_hess.py`（与 `loss.py` 的符号公式一一对应）
> - 重参数化（曲线定义）：`trajectory.py`、`bspline.py`
> - 初始化与可行性：`traj_init.py`
> - 配置常量：`config.yml`
> - 求解流程（3 轮 Newton）：`optimizer5.py`
>
> 代码默认 `reparam: spline`、`cd_box_mode: clog`、`cd_mono_mode: xdot`、`backend: cpp`。

---

## 0. 总目标与自由度

对 $N$ 个 agent，每个 agent $a$ 的轨迹由两组控制点参数化：

- 空间控制点 $c_g^{(a)} \in \mathbb{R}^{n_a\times 2}$，展平为 $2n_a$ 维向量（每个控制点 $(x_i,y_i)$ 为相邻两个标量）；
- 时间重参数控制点 $c_d^{(a)} \in \mathbb{R}^{n_{da}}$（标量序列）。

全局自由度向量按 agent 顺序拼接：

$$
x = \big[\;c_g^{(1)},\,c_d^{(1)},\,c_g^{(2)},\,c_d^{(2)},\,\dots,\,c_g^{(N)},\,c_d^{(N)}\;\big]\in\mathbb{R}^{D}.
$$

**总能量**为各项加权和（权重数组 `weights = [w_0,\dots,w_7]`）：

$$
E(x)=\sum_{i=0}^{7} w_i\,E_i(x)
$$

| idx | 项 | 代码函数 | 作用域 |
|---|---|---|---|
| 0 | velocity（速度软盒） | `energy_velocity` | 每 agent，对 $t$ |
| 1 | length（弦长/弧长） | `energy_length` | 每 agent，对 $s$ |
| 2 | target（终点吸引） | `energy_target` | 每 agent，仅终点 $s=1$ |
| 3 | wall（避障 barrier） | `energy_wall` | 每 agent，对 $s$ |
| 4 | collision（互撞 barrier，官方 IPC 障碍） | `energy_collision` | 所有 agent 对（clique） |
| 5 | attraction（吸引项，pseudo-Huber 平均形式） | `energy_attraction` | 仅 `attraction_constraints` 内的组 |
| 6 | c_d box（区间 barrier） | `energy_cd_penalty`（box 部分） | 每 agent，对 $c_d^{(a)}[j\ge1]$ |
| 7 | monotonicity（时间单调） | `energy_cd_penalty`(softplus)/`energy_xdot_mono` | 每 agent，对 $t$ |

默认 `weights = [1,1,1,1,1,1,1,1]`（`config.yml`）。

**被钉死（固定）的自由度**（`optimizer5._pin_mask`）：每个 agent 的 $c_g^{(a)}$ 起点（前 2 个标量）与 $c_d^{(a)}[0]$ 固定。即起点位置与“起始时刻 $x(0)=0$”不可动，终点 $c_g^{(a)}[-1]$ 可动（由 target 项拉向 $p^*$，但 agent 的 `end` 仅作为 target，不强制钉死）。

---

## 1. 重参数化（Reparameterization）

### 1.1 空间曲线 $\gamma(s)$

`SpatialCurve`（`trajectory.py`）：开放钳制 B-样条，阶 $k$（默认 $k=3$，即 2 次 / 几何 $C^{k-2}=C^1$，但代码用 $k=3$ 的 `basis_ders`，实际多项式次数 $p=k-1=2$）。

### 1.0 B-样条结构：节点向量与基函数（控制点数 ↔ span 数）

节点向量由 `bspline.make_open_uniform_knots(n, k)` 构造（长度 $n+k$，$n=$ 控制点数，$k=$ 阶）。代码：

```python
U = zeros(n+k); U[n:] = 1.0
inner = n - k
if inner > 0:
    U[k : k+inner] = linspace(0,1, inner+2)[1:-1]
```

即：前 $k$ 个节点恒为 0（钳制/端点重数 $k$），后 $k$ 个恒为 1，中间 `inner = n-k` 个内部节点是 $(0,1)$ 上的均匀分点。闭式写为

$$U=\big[\,\underbrace{0,\dots,0}_{k},\;\underbrace{\tfrac{1}{n-k+1},\tfrac{2}{n-k+1},\dots,\tfrac{n-k}{n-k+1}}_{n-k},\;\underbrace{1,\dots,1}_{k}\,\big]\in\mathbb{R}^{n+k}.$$
（前 $k$ 个节点恒为 0，中间 $n-k$ 个为 $(0,1)$ 上均匀分点，后 $k$ 个恒为 1）

**span 数（多项式段数）= 控制点数 − k + 1**，即 `utils.n_spans2n_cp` / `n_cp2n_spans` 的关系：

$$n_{\rm span}=n-k+1\quad\Longleftrightarrow\quad n=n_{\rm span}+k-1.$$

这正解释了 §3.0(c)(d) 中的 $n_a=n_{\rm span}+k-1$、$n_{da}=n_{\rm span}^{\rm(cd)}+k-1$。例如 $k=3$、$n_{\rm span}=10$ ⇒ $n=12$ 个控制点、11 段二次 B-样条。

**基函数** $N_{i,k}(u)$（$i=0,\dots,n-1$）由 Cox–de Boor 递推定义（`_basis_funs_ders_local_torch`，Algorithm A2.1/A2.3），仅依赖节点向量 $U$ 与阶 $k$，**与控制点无关**。关键性质：

- 节点区间 $[U_\ell,U_{\ell+1})$ 上只有局部支撑的 $k$ 个基函数非零（`_find_span` 定位 span）；
- 在内部节点处 $C^{k-2}$ 连续（$=C^{p-1}$，$p=k-1$ 为多项式次数）；默认 $k=3$ ⇒ 二次样条，内部 $C^1$ 连续，满足轨迹 $C^2$（加速度）要求；
- 对参数 $u$ 的 1/2/3 阶导数 $N'_{i,k},N''_{i,k},N'''_{i,k}$ 由同一递推给出（`bspline_basis_ders_batch` 输出 `max_deriv+1` 行），对应 §1.1 的 $\gamma_s,\gamma_{ss},\gamma_{sss}$。

因基函数不依赖 $c_g$，空间曲线 $\gamma(s)=\sum_i N_{i,k}(s)P_i$ 对 $P_i=c_g$ 线性（§1.1 的 Jacobian）。时间重参数 $x(t)=\sum_j N_{j,k}(t/T)u_j$ 同理只换节点向量（同 $n_{da},k$）、把控制点换成 $c_d$。

$$
\gamma(s)=\sum_{i=0}^{n_a-1} N_{i,k}(s)\,P_i,\qquad P_i=(c_g^{(a)})_{i,\cdot}\in\mathbb{R}^2,
$$

其中 $N_{i,k}$ 是（钳制均匀）B-样条基函数（`bspline.py: bspline_basis_ders_batch`，Algorithm A2.1/A2.3），定义域为 $s\in[0,1]$。基函数只依赖于节点向量与 $k$，**与 $c_g$ 无关**，因此 $\gamma$ 对 $c_g$ 是线性的：

$$
\frac{\partial \gamma(s)}{\partial c_g}
= \big[N_{0,k}(s)\,I_2,\; N_{1,k}(s)\,I_2,\;\dots\big]\in\mathbb{R}^{2\times (2n_a)},
$$

即 $\partial\gamma_d/\partial P_{i,\delta}=N_{i,k}(s)\,\delta_{d,\delta}$（`SpatialCurve.dgamma_dcg_batch`）。

各阶导数：

$$
\gamma_s(s)=\frac{\partial\gamma}{\partial s}=\sum_i N'_{i,k}(s)\,P_i,\qquad
\gamma_{ss}(s)=\sum_i N''_{i,k}(s)\,P_i,\qquad
\gamma_{sss}(s)=\sum_i N'''_{i,k}(s)\,P_i.
$$

### 1.2 时间重参数 $x(t)$（曲线参数如何随真实时间推进）

`TemporalReparam`：另一条开放钳制 B-样条，把真实时间 $t\in[0,T]$ 映射到曲线参数 $s=x(t)\in[0,1]$：

$$
x(t)=\sum_{j=0}^{n_{da}-1} N_{j,k}\!\!\left(\frac{t}{T}\right)\,u_j,\qquad u_j=(c_d^{(a)})_j,
$$

$$
\dot x(t)=\frac{1}{T}\sum_{j=0}^{n_{da}-1} N'_{j,k}\!\!\left(\frac{t}{T}\right)\,u_j.
$$

注意 $x(t)$ 对 $c_d$ 是线性的，故 $\partial x/\partial c_d = \big[N_{0,k}(t/T),\dots,N_{n_{da}-1,k}(t/T)\big]\in\mathbb{R}^{n_{da}}$（`TemporalReparam.dx_dcd`），且 $\partial^2 x/\partial c_d^2=0$。

### 1.3 世界坐标轨迹 $p(t)$ 及其导数（关键复合映射）

$$
p(t)=\gamma\big(x(t)\big)\in\mathbb{R}^2,
$$

$$
\dot p(t)=\gamma_s\big(x(t)\big)\,\dot x(t)\in\mathbb{R}^2
\qquad\big(\dot p=\tfrac{\partial\gamma}{\partial s}\tfrac{\partial s}{\partial t}\big).
（链式法则）
$$

对控制点的 Jacobian（实现见 `Trajectory.dp_dcg` / `dp_dcd`）：

$$
\frac{\partial p(t)}{\partial c_g}=\frac{\partial\gamma}{\partial c_g}\Big|_{s=x(t)},\qquad
\frac{\partial p(t)}{\partial c_d}=\gamma_s\big(x(t)\big)\otimes\frac{\partial x(t)}{\partial c_d}
= \gamma_s\big(x(t)\big)\;\big[N_{0}(t/T),\dots,N_{n_{da}-1}(t/T)\big].
$$

记速度标量（速度能量用到）$v(t)=\|\dot p(t)\|$。

---

## 2. 各能量项公式

记号：梯形求积权重 `quad_weights`（$w_i$，端点半权）；长度/墙用各自内部采样点数（`len_n_samples=300`、`wall_n_samples=300`）。

### 2.0 速度 soft-box（idx 0）

$$
E_{\rm vel}=\sum_{i} w_i\Big[\big(\tfrac{\operatorname{softplus}(\beta_{\rm vel}(v_{\min}-v_i))}{\beta_{\rm vel}}\big)^2
+\big(\tfrac{\operatorname{softplus}(\beta_{\rm vel}(v_i-v_{\max}))}{\beta_{\rm vel}}\big)^2\Big],
\qquad v_i=\|\dot p(t_i)\|.
$$

- $\operatorname{softplus}(z)=\log(1+e^z)$，故 $h(z)=(\operatorname{softplus}(\beta z)/\beta)^2$ 在可行域（$v\in[v_{\min},v_{\max}]$）为 0，越界按软平方增长。
- 参数：`v_min=-0.1, v_max=2.1, vel_beta=100.0`（`config.yml`）。
- 求积网格 $t$：默认 `viz_n_t=40` 个均匀节点（`Problem.t`）。
- 导数对速度：$\partial h_{\rm vel}/\partial v$ 与 $\partial^2 h_{\rm vel}/\partial v^2$ 见 `grad_hess._vel_box_d1_d2`；再经 $\partial v/\partial c_g,\partial v/\partial c_d$（`grad_hess._velocity_node_speed`）用两因子链式法则得到 grad/Hess（实现 `grad_velocity`/`hess_velocity`）。

### 2.1 长度（idx 1）

$$
E_{\rm len}=\sum_{m} \big\|\gamma(s_{m+1})-\gamma(s_m)\big\|^2,
\qquad\text{($s_m$ are 300 uniform nodes)}.
$$

即用弦长平方和对弧长 $\int_0^1\|\gamma_s(s)\|^2ds$ 的黎曼近似（二次 B-样条下等于二次函数，解析 grad/Hess 见 `grad_length`/`hess_length`）：

$$
\frac{\partial E_{\rm len}}{\partial c_g}=2\!\sum_m J_{m}^\top(\gamma_{m+1}-\gamma_m),\quad
\frac{\partial^2 E_{\rm len}}{\partial c_g^2}=2\!\sum_m J_m^\top J_m,\quad
J_m=\frac{\partial(\gamma_{m+1}-\gamma_m)}{\partial c_g}.
$$

仅依赖 $c_g$（$c_d$ 块为零）。

### 2.2 终点 target（idx 2）

$$
E_{\rm tgt}=\big\|\gamma(1)-p^*\big\|^2,
$$

其中 $p^*$ 为该 agent 的 `end`。梯度/`Hess`（二次型）：

$$
\frac{\partial E_{\rm tgt}}{\partial c_g}=2\,J^\top(\gamma(1)-p^*),\quad
\frac{\partial^2 E_{\rm tgt}}{\partial c_g^2}=2\,J^\top J,\quad
J=\frac{\partial\gamma(1)}{\partial c_g}.
$$

仅依赖 $c_g$。

### 2.3 避障 wall（idx 3，clog 障碍）

记 SDF 距离场 $d(\cdot)$（`grid_sdf.AnalyticSDF.distance`/`.grad`/`.hess`），间隙 $\xi(s)=d(\gamma(s))-d_{\rm wall}$：

$$
E_{\rm wall}=\frac{1}{M}\sum_{m=1}^{M}\operatorname{clog}\!\big(\xi(s_m),\,x_0\big),
\qquad d_{\rm wall}=0.4,\;x_0={\rm wall\_}x_0=0.06.
$$

**clog 障碍函数**（`grad_hess.clog`，与 `loss.py` 一致）：

$$
\operatorname{clog}(x;x_0)=
\begin{cases}
-\dfrac{(x-x_0)^2}{x}\,\log\dfrac{x}{x_0}, & 0<x\le x_0,\\[6pt]
1\times10^{9}, & x\le 0,\\[6pt]
0, & x>x_0.
\end{cases}
$$

一/二阶导（`_clog_bowl_derivs`）：

$$
\frac{\partial\operatorname{clog}}{\partial x}
=\frac{(x-x_0)\big((x-x_0)(\log\tfrac{x}{x_0}-1)-2x\log\tfrac{x}{x_0}\big)}{x^2},\qquad
\frac{\partial^2\operatorname{clog}}{\partial x^2}
=\frac{-x^2-2x x_0+3x_0^2-2x_0^2\log\tfrac{x}{x_0}}{x^3}.
$$

梯度/黑塞经 $\partial\xi/\partial c_g=\big((\partial d/\partial\gamma)\,J\big)$ 复合（`grad_wall`/`hess_wall`）。采样点 `_wall_nodes` 在每个 B-样条 span 内单独加密（`wall_n_samples=300`）。仅依赖 $c_g$。

### 2.4 互撞 collision（idx 4，官方 IPC 障碍，全连接 clique）

对所有 agent 对 $(k,l)$（$k<l$，即 `coll_groups=[[0..N-1]]$ 全 clique）：

$$
E_{\rm coll}=\sum_{k<l}\sum_i w_i\,h_{\rm coll}\!\big(d^2_{kl}(t_i),\,\tau\big),
\qquad d^2_{kl}(t)=\|p_k(t)-p_l(t)\|^2,\quad \tau={\rm coll\_tau}=0.3.
$$

碰撞障碍 —— **官方 IPC 障碍** $b$（Li et al. 2020, *Incremental Potential Contact*），作用在符号距离 $u=d-2\tau$ 上（接触在 $u=0$，其中 $d=\sqrt{q}$ 是中心距，双方各带半径 $\tau$，故接触发生在中心距 $2\tau$）：

$$
h_{\rm coll}(q,\tau)=b(u),\qquad u=\sqrt{q}-2\tau,\qquad
b(u)=
\begin{cases}
-\big(\tfrac{u}{x_0}-1\big)^2\ln\!\big(\tfrac{u}{x_0}\big), & 0<u<x_0,\\[4pt]
0, & u\ge x_0,
\end{cases}
\qquad x_0={\rm coll\_}x_0=0.06.
$$

$b$ 在 $u=x_0$ 处 $C^2$（$b=b'=b''=0$），在 $u\to0^+$ 时发散到 $+\infty$ —— **没有** $10^9$ 死区（与 wall/box 的 clog 不同）。$u\le0$（穿透）在代码中被截断到一个极小正数以保证 $\ln$ 有定义；CCD 保证每个接受节点上 $u>0$。

**归一化形式 vs 严格形式。** 论文原式写作 $b_{\rm off}(u)=-(u-x_0)^2\ln(u/x_0)$；代码采用*归一化*变量 $t=u/x_0$，即 $b(u)=-(\tfrac{u}{x_0}-1)^2\ln\tfrac{u}{x_0}=b_{\rm off}(u)/x_0^{2}$。由于此处 $x_0$ 是固定的配置常数，$1/x_0^{2}$ 只是常数因子：它不改变极小点、KKT 条件与任何一步 Newton 迭代，仅缩放该项量级（等价地并入 `weights[4]`）。一旦 $x_0$ 变为自适应（IPC 自己的 adaptive $\hat d$ / stiffness），$1/x_0^{2}$ 随 $x_0$ 变化，两种形式**不再等价** —— **若将来引入自适应 $x_0$，必须改用严格形式 $b_{\rm off}$**。

对 $q=d^2$ 的导数（`_ipc_coll_chain`）：令 $d=\sqrt{q},\;u=d-2\tau$，

$$
\frac{\partial h_{\rm coll}}{\partial q}=\frac{b'(u)}{2d},\qquad
\frac{\partial^2 h_{\rm coll}}{\partial q^2}=\frac{b''(u)}{4d^2}-\frac{b'(u)}{4d^3},
$$

其中 $b'(u),b''(u)$ 是 $b$ 对 $u$ 的导数（见代码 `ipc_barrier_derivs`）。

距离平方对位置的导数（解析、与代码 `d2kl_dp*` 一致）：

$$
\frac{\partial d^2_{kl}}{\partial p_k}=2(p_k-p_l),\quad
\frac{\partial^2 d^2_{kl}}{\partial p_k^2}=2I,\quad
\frac{\partial^2 d^2_{kl}}{\partial p_l\partial p_k}=-2I.
$$

单体梯度块（agent $k$ 视角，agent $l$ 视为冻结伙伴）：

$$
\frac{\partial E_{\rm coll}}{\partial c_g^{(k)}}=\sum_i w_i\,\frac{\partial h_{\rm coll}}{\partial q}\,
\frac{\partial d^2_{kl}}{\partial p_k}\cdot\frac{\partial p_k(t_i)}{\partial c_g^{(k)}},\qquad
\frac{\partial E_{\rm coll}}{\partial c_d^{(k)}}=\sum_i w_i\,\frac{\partial h_{\rm coll}}{\partial q}\,
\frac{\partial d^2_{kl}}{\partial p_k}\cdot\frac{\partial p_k(t_i)}{\partial c_d^{(k)}}.
$$

单体黑塞块（`hess_collision_pair`，与 `loss.py` 的 `mutual_hess_blocks` 一致）：

$$
\frac{\partial^2 E_{\rm coll}}{\partial c_g^{(k)2}}
=\sum_i w_i\!\left[
h_2\,\big(J_{g,k}^\top d^2_{kl}\big)\big(d^2_{kl\top}J_{g,k}\big)
+h_1\,J_{g,k}^\top(2I)J_{g,k}
\right],
$$

$$
\frac{\partial^2 E_{\rm coll}}{\partial c_d^{(k)2}}
=\sum_i w_i\!\left[
h_2\,(J_{d,k}^\top d^2_{kl})(d^2_{kl\top}J_{d,k})
+h_1\,J_{d,k}^\top(2I)J_{d,k}
+h_1\,(\dot\gamma_{ss}\!\cdot d^2_{kl})\,\dot x_d\dot x_d^\top
\right],
$$

其中 $h_1=\partial h_{\rm coll}/\partial q,\;h_2=\partial^2 h_{\rm coll}/\partial q^2$，$J_{g,k}=\partial p_k/\partial c_g^{(k)}$，$J_{d,k}=\partial p_k/\partial c_d^{(k)}$，$\dot x_d=\partial x/\partial c_d$（见 §1.3）。交叉黑塞块（agent $k,l$ 之间，`hess_collision_cross_pair`）同样由 $h_1,h_2$ 与 $\partial^2 d^2_{kl}/\partial p_l\partial p_k=-2I$ 复合而成：

$$
\frac{\partial^2 E_{\rm coll}}{\partial c_g^{(l)}\partial c_g^{(k)}}
=\sum_i w_i\!\left[
h_2\,(J_{g,l}^\top d^2_{kl})(d^2_{kl\top}J_{g,k})
+h_1\,J_{g,l}^\top(-2I)J_{g,k}
\right],
$$

其余块（cd×cg、cd×cd 交叉）形式完全类比（`loss.py: mutual_hess_blocks`）。

求积网格 `t_coll`：碰撞专用时间节点，`coll_nodes` 在 $[0,{\rm coll\_horizon}]$ 上均匀取 `coll_n_t` 点（`coll_horizon=10`；当前 `coll_n_t` 被 `traj_init.coll_n_t` 临时钉为 120，见代码注释 TEMP A/B）。

### 2.5 吸引 attraction（idx 5，pseudo-Huber 有界项，平均形式）

**注意**：attraction 与“共享终点”是两个独立概念。attraction 是 JSON 里 `attraction_constraints` 字段显式给出的分组；共享终点是若干 agent 的 `end` 坐标相同（target 项处理），与 attraction 无关。

每条约束 `([ids], [t0,t1])`（`parse_attraction_item`），在组内两两求和、并对时间窗 $[t_0,t_1]$ 求积（`attr_n_t` 节点，默认 `viz_n_t=40`）。**该项是“平均”而非裸求和**：每组的贡献除以 $\sum_i w_i$（窗口长度）与组数 $G$，因此它是 $h_{\rm attr}$ 的时间—组平均，不随窗口长度或组数漂移：

$$
E_{\rm attr}=\frac{1}{G}\sum_{([{\rm ids}],t_0,t_1)}\ \sum_{k<l\in{\rm ids}}\ \sum_i\
\frac{w_i}{\sum_j w_j}\,h_{\rm attr}\!\big(d^2_{kl}(t_i),\,\sigma\big),
$$

$$
h_{\rm attr}(q,\sigma)=\sigma^2\Big(\sqrt{1+e^2/\sigma^2}-1\Big),\qquad
e=\max(\sqrt{q}-\sigma,\,0),\qquad \sigma={\rm attr\_sigma}=1.2.
$$

这是对“超出目标间距的部分” $e$ 的 **pseudo-Huber** 惩罚：$d\le\sigma$ 时值**与梯度恒为 0**（“进入 $\sigma$ 内即满足”）；$d\gg\sigma$ 时仅线性增长（$\sim\sigma e$），而非二次。其对 $d$ 的梯度**饱和到 $\sigma$**：

$$
\frac{\partial h}{\partial d}=\frac{e}{\sqrt{1+e^2/\sigma^2}}\ \xrightarrow{d\to\infty}\ \sigma,
$$

而旧的 $\mathrm{softplus}(\beta_{\rm pair}(q-\sigma^2))/\beta_{\rm pair}$ 形如 $2d$（无界）。因此拉力不会消失（不像指数饱和形式梯度衰减到 0），但保持有界，远处的 agent 不再被猛拽进碰撞障碍。`pair_beta` 在此形式下**不再使用**（它的宽度就是 $\sigma$），保留在签名里只为不改变配置与调用点。

对 $q=d^2$ 的导数（`grad_hess.dh_attr_dd2`/`d2h_attr_dd2`），记 $d=\sqrt q$、$s=1+e^2/\sigma^2$：

$$
\frac{\partial h_{\rm attr}}{\partial q}=\frac{e/\sqrt{s}}{2d},\qquad
\frac{\partial^2 h_{\rm attr}}{\partial q^2}=\frac{1}{4q\,s^{3/2}}-\frac{e}{4d^3\sqrt{s}},
$$

$d\le\sigma$ 或 $d=0$ 时两者均为 0。

梯度/黑塞结构与碰撞**完全相同**，只是把 $h_{\rm coll}$（官方 IPC 障碍，含 $\tau=2r_a$）换成 $h_{\rm attr}$（pseudo-Huber，含 $\sigma$）；交叉块仅当 $k,l$ 同属某条约束时非零（`loss.py: \mathcal N_{\rm attr}(k)`）。即：它在 $d_{kl}>\sigma$ 时惩罚（把同组 agent 拉到一起，直到目标分离 $\sigma$），在 $d_{kl}\le\sigma$ 时为 0。

**为何改动**（实测，10 agent，`weights[5]` 保持 1，见 `changelog/0013`）：旧的无界形式 $E(x_0)=5.55\times10^2$ 且从不收敛（打满 1000 迭代，$\|\nabla E\|=8.5\times10^{-1}$，298 s）；仅改成平均后降到 $7.9\times10^{1}$ 仍打满（363 s）；平均 + pseudo-Huber **收敛**：$\|\nabla E\|=4.0\times10^{-7}$，**13 s**。`weights[5]=5` 时仍收敛（13.7 s），且两组都进入 $\sigma$（1.068 m / 1.191 m）。

### 2.6 $c_d$ 区间 box（idx 6，clog 障碍）

仅对自由的时间控制点 $c_d^{(a)}[j]$（$j\ge 1$；$c_d[0]$ 固定不参与）：

- `cd_box_mode: clog`（默认）时：
  $$
  E_{\rm box}=w_6\sum_{j\ge1}\Big[\operatorname{clog}(c_d[j],\,x_0^{\rm box})+\operatorname{clog}(1-c_d[j],\,x_0^{\rm box})\Big],
  \qquad x_0^{\rm box}={\rm cd\_box\_}x_0=10^{-4}.
  $$
  行仿射于 $c_d$，故线搜索可闭式求最大步长（`optimizer5._cd_box_alpha_cap`）。
- `softplus` 模式时：`E_box = w_6 Σ[softplus(-c_d[j])² + softplus(c_d[j]-1)²]`。

黑塞为对角（仅 $j\ge1$ 处，`hess_cd_penalty`）。

### 2.7 时间单调性 mono（idx 7）

`cd_mono_mode: xdot`（默认）：直接在速度重参数上约束 $\dot x(t)\ge0$，避免反向运动：

$$
E_{\rm mono}=w_7\sum_i w_i\,\operatorname{relu}(-u_i)^2,\qquad u_i=T\,\dot x(t_i)=N_1(t_i/T)\,c_d,
$$

激活集 `u_i < -cd_mono_xdot_eps`（`cd_mono_xdot_eps=1e-9`）。因 $u$ 对 $c_d$ **线性**（$J=\partial u/\partial c_d=N_1$ 为常数），在激活集上为精确二次，黑塞恒定 PSD：

$$
\frac{\partial E_{\rm mono}}{\partial c_d}=-2\sum_i w_i\,\operatorname{relu}(-u_i)\,J_i,\qquad
\frac{\partial^2 E_{\rm mono}}{\partial c_d^2}=2\,J^\top\operatorname{diag}(w_i\cdot\mathbb 1_{\rm active})\,J.
$$

（legacy `softplus`/`c2hinge` 模式改为对 $z=c_d[j]-c_d[j+1]$ 的惩罚，见 `energy_cd_penalty`。）

---

## 3. 初始化流程（从 start/end 到 $c_g,c_d$）

`traj_init.py`（`init_feasible_from_start_end` 是入口）。下面 §3.0 先严格写出控制点**数量**由哪些参数决定（你指出的缺失部分），再按步骤给出构造。

### 3.0 控制点数量如何确定（从 waypoints 开始）

整条链路：`start`/`end` → A\* 折线 `waypoints` → 折线弦长 → 按间距取整得到控制点数。这里涉及**两个独立的采样密度超参**：

- `wp_seg`（默认 5.0 m）：控制 A\* **路径点**的疏密；
- `cp_spacing_cg_m`（默认 4.0 m）/ `cp_spacing_cd_m`（默认 4.0 m）：分别控制**空间/时间控制点**的疏密。

三者都只决定“离散化分辨率”，下游（梯度/Hessian 构造）**不对它们做微分穿透**（`init_from_waypoints` 注释）。

**(a) A\* 路径点（`plan_waypoints`，参数 `wp_seg`）。** 对每 agent 在静态占据栅格 `map_plan` 上跑 A\*，得折线

$$W^{(a)}=[w_0,w_1,\dots,w_{n_{\rm wp}-1}]\in\mathbb{R}^{n_{\rm wp}\times2},\qquad w_0={\rm start},\;w_{n_{\rm wp}-1}={\rm end}.$$

`wp_seg` 是 A\* 允许的最长折线段，即相邻路径点欧氏步长被限制在 $\lesssim{\rm wp\_seg}$（栅格分辨率下的近似等距采样）。因而路径点个数由路径几何与 `wp_seg` 共同决定：

$$n_{\rm wp}^{(a)}\approx 1+\Big\lceil L_{\rm path}^{(a)}/{\rm wp\_seg}\Big\rceil,$$

其中 $L_{\rm path}^{(a)}$ 为 A\* 折线总长（下面定控制点数用其精确弦长）。`wp_seg` 越小 ⇒ 路径点越密 ⇒ A\* 拐角保真度越高，但后续 $c_g$ 间距必须更细才能把这些拐角吸附住（见 (c) 注）。

**(b) 折线弦长。** 各段长 $l_m=\|w_{m+1}-w_m\|_2$（$m=0,\dots,n_{\rm wp}-2$），则

$$L_{\rm poly}^{(a)}=\sum_{m=0}^{n_{\rm wp}-2} l_m,$$

即 §0 中 $c_g^{(a)}\in\mathbb{R}^{n_a\times2}$ 的 $n_a$ 与 $c_d^{(a)}\in\mathbb{R}^{n_{da}}$ 的 $n_{da}$ 都由此数定尺寸（`init_from_waypoints: L_poly = (wp[1:]-wp[:-1]).norm(...).sum()`）。

**(c) 空间控制点数 $n_a$（`init_spatial_cg` + `utils.n_spans2n_cp`）。** 开放钳制 B-样条满足 $n_{\rm cp}=n_{\rm span}+k-1$（$k=3$，见 `bspline.py` 头部）：

$$n_{\rm span}^{(a)}=\max\!\big(1,\ {\rm round}(L_{\rm poly}^{(a)}/{\rm cp\_spacing\_cg\_m})\big),\qquad n_a=n_{\rm span}^{(a)}+k-1.$$

`cp_spacing_cg_m=4.0`（m）。**关键约束**（`config.yml` 注释 + `init_spatial_cg` 文档）：`cp_spacing_cg_m` 必须**小于** `wp_seg`。因为 `init_spatial_cg` 把每个内部路径点吸附到“最近的控制点”（`argmin over s_cp`），若控制点比路径点还稀，多个路径点会塌到同一控制点，早到的小拐角被后到的静默覆盖，曲线不再贴 A\* 折角。默认 4.0 < 5.0 满足该约束。

**(d) 时间控制点数 $n_{da}$（`init_temporal_cd` + `utils.n_spans2n_cp`）。** 空间、时间分辨率**独立**确定，时间用各自间距：

$$n_{\rm span}^{\rm(cd)}=\max\!\big(1,\ {\rm round}(L_{\rm poly}^{(a)}/{\rm cp\_spacing\_cd\_m})\big),\qquad n_{da}=n_{\rm span}^{\rm(cd)}+k-1,$$

`cp_spacing_cd_m=4.0`（m）。把时间间距单独拧（少 $c_d$ ⇒ 时间自由度更少）即可让速度剖面更粗，而路径仍用 `cp_spacing_cg_m` 保持足够细去贴 A\* 拐角——这正是“时空解耦”的意义。

> **小结**：$n_a$、$n_{da}$ 都由同一把尺子（折线弦长）按各自 `cp_spacing` 取整、再 `+k-1` 得到；$n_{\rm wp}$ 则由 `wp_seg` 下的 A\* 决定。三者均为离散化超参，优化变量是 $c_g\in\mathbb{R}^{n_a\times2}$、$c_d\in\mathbb{R}^{n_{da}}$，其**维数**由上述公式定，但优化本身只在给定维数上对控制点值做 Newton。

1. **A\* 路径点** `plan_waypoints`：见 §3.0(a)，对每 agent 在静态占据栅格（`map_plan`）上求 A\* 折线，`wp_seg=5.0` 为折线段长（控制路径点疏密）。
2. **空间控制点 $c_g$** `init_spatial_cg`（数量见 §3.0(c)）：
   - 沿折线按累积弦长均匀重采样得 $c_g$（$n_a$ 个点，`resample_polyline`）；钉 $c_g[0]={\rm start},\;c_g[-1]={\rm end}$；把内部路径点吸附到最近控制点（保证曲线贴 A\* 拐角）。
3. **时间控制点 $c_d$** `init_temporal_cd`（数量见 §3.0(d)）：
   - 由空间曲线弧长表 $S(s)=\int_0^s\|\gamma_s\|\,ds$（800 点采样）反解 $s=S^{-1}(d)$，令恒定物理速度 $v_{\rm ref}=1.0$ 下“走过距离” $d=v_{\rm ref}t$，得目标曲线参数 $x_{\rm target}(t)=S^{-1}(v_{\rm ref}t)$，并在终点接一段平台（plateau $P=1-10^{-3}$，agent 停在目标）。
   - 在配置点（端点 + Greville 节点 $U[i+1:i+k]$ 均值）上用配置矩阵 $N$（B-样条基）解方程 $N\,c_d=x_{\rm target}$，再 clamp 到 $[10^{-6},\,1-10^{-3}]$，保证 $c_d\in(0,1)$ 且仍在 box 障碍内。
4. **可行性检查** `feasibility`：初值必须严格落在各内点项的可行域内——
   - 碰撞（官方 IPC 障碍：**无** $10^9$ 死区，$u\to0^+$ 平滑发散，但仍要求不穿透）：$d_{kl}>2\tau$（任意 $k,l$ 在 `t_coll` 上）；
   - 墙（clog 障碍：接触及以下恒为 $10^9$ 且梯度/Hessian 全零，一旦落入便无法恢复）：$d(\gamma(s))>d_{\rm wall}$（200 个 $s$ 采样）；
   - box（仅 clog 模式）：$0<c_d[j]<1\;(j\ge1)$。
   - 任一不满足则 `repair`（只动 $c_d$ 缩放或 $c_g$ 鼓包，**绝不移动 start/end**）直至可行。
5. **输出** $(c_g^{(a)},c_d^{(a)})_{a=1..N}$ 作为 solver 初值 $x_0$；可行性证书依赖一组 CONFIG key（`cert_config`），CONFIG 漂移会在加载时告警（`print_cert_drift`）。

---

## 4. 求解流程（3 轮 Newton，`optimizer5.optimize`）

- **Round 1 solo**：逐 agent 放开，其余冻成静态障碍（`w_coll` 保留，否则会穿模）；attraction 由 `solo_attraction` 决定是否参与。每 agent 一次 PardisoLDLT-Newton，容差 `tol_solo=1e-6`，上限 `max_iter_solo=100`。
- **Round 2 block**：按碰撞耦合图分块（默认 `freeze_block_mode: coupling`，块内 DOF 上限 `freeze_max_block_dof=255`），每块各自 Newton（`max_iter_block=1000`），块间以颜色并行可关（当前 `block_parallel_enable:false`）。吸收块内残差。
- **Round 3 full**：全 agent 同时放开，一次全局 Newton（`max_iter_full=1000`，`tol_full=1e-6`），把 Round 2 块切留下的耦合残差压到机器精度。由于障碍导致的梯度平台随 agent 数升高（实测：10 agent 5e-08、20 agent 2e-04、50 agent 3.5e-03，见 `changelog/0016`、`0018`），**绝对**阈值在大规模下不可达；因此在打满迭代时，状态改用**与尺度无关**的判据兜底：当 $\|\nabla E\|/\max(1,|E|)\le$ `tol_full_rel`（默认 `1e-3`，设 0 则关闭）时报 `converged`，否则 `max_iterations`。这**只改变标签**——求解器容差、迭代次数与解都不变；直接放宽 `tol_full` 会让大场景提前中止，也会让 10 agent 早停四个数量级。

线搜索用 RobustArmijo + CCD 步长限制（`max_step_size`）：wall 仍用采样二分搜索以保证不踩进 clog 的 $10^9$ 死区；collision 由同一次二分保证远离穿透（$d>2\tau$）—— 其 IPC 障碍没有死区，只有平滑发散；$c_d$ box 用闭式最大步长（仿射）做种子。Newton 可选 PSD 正则（`newton_reg_weight_min` 等）。

---

## 5. 关键澄清（避免之前讨论中的误称）

- **“共享终点” ≠ `attraction_constraints`**：共享终点是多个 agent `end` 相同，由 target 项（idx 2）各自拉向同一 $p^*$；`attraction_constraints` 是独立分组软吸引项（idx 5）。两者可共存可独立。
- **attraction 不是“我注进 JSON 的”**：每个 init JSON 自带 `attraction_constraints` 字段（由 `agent_init.py`/`gen_bench` 据邻近分组生成），是数据的固有字段，不是外部强加。
- 速度/长度/终点/墙/碰撞项均可无 attraction 独立存在；无 attraction 的小规模问题求解快，带 attraction 的小规模问题因冲突强而显著变慢（规模越大碰撞项主导、attraction 占比越小，已实测）。

---

## 6. 与符号文档的对应

`loss.py` 用 sympy 把以上公式渲染成 LaTeX（`python loss.py`），其 Notation / Velocity / Length / Target / Wall / Collision / Attraction 各节即本文 §1–§2 的符号版。本文额外补全了：**代码实际取值的配置常数、求积网格、初始化与钉死自由度、3 轮求解结构**——这些是 `loss.py` 未写出的部分。
