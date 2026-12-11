# 能量验证记录

更新：2026-12-10。记录具体测试配置，不把某个 case 成功推广为所有初始化都能收敛。

**当前约定：时间控制点只固定 `d0`，`d_last` 自由优化；不要求在 `t1` 走完曲线。本轮 target 设置为初始化空间曲线的末控制点，优化中保持该目标不变。**

这对应目标变化后先重新规划路径、再构造端点对齐目标的样条。当前实验只使用已有曲线设置目标，不实现或运行 A*。历史随机 target 实验仍按原配置保留。

先前实验额外固定了 `d_last`，这是实验配置错误。以下历史结果仍按实际配置保留，不能作为上述正确配置的收敛验证。

## 能量计数

当前“五项”为：长度平方、target、速度、时间下界 barrier `b(g)`、时间上界 barrier `b(1-g)`。后两项合在 `time_range_energy` 中，因此接口权重是四个：`[1, 10, 1, 1]`。

墙壁能量另计。本次不启用墙壁能量或墙壁 CCD；时间值域检查和 maxstep 保留。没有 agent-agent 碰撞项。

## 判定标准

- `converged`：全部自由变量的梯度 L2 范数 ≤ `1e-6`。
- `relative_gradient_tolerance`：相对梯度收敛，达到阈值 `1e-10`；这是优化器认可的收敛条件，与绝对梯度收敛分别记录。
- `line_search_failed` / `max_iterations`：未收敛。
- 导数数值验证通过与优化收敛是两项不同的结论。

## 已有优化记录

以下为保留文件中的历史结果，本次没有重跑。

| 能量组合 | agents | 秒 | Newton 步数 | 最终梯度 L2 | 结果及配置 |
|---|---:|---:|---:|---:|---|
| 长度平方 + target | 100 | 0.084（中位） | 1 | ≤ 1e-6 | 收敛；时间控制点固定，257 个空间采样点 |
| 长度平方 + target | 1000 | 0.470（中位） | 1 | ≤ 1e-6 | 收敛；同上 |
| 五项 | 10 | 0.619 | 59 | 9.40e-7 | 收敛；历史 ε=1e-4 配置 |
| 五项 | 50 | 7.147 | 216 | 3.00e-5 | 相对梯度收敛；历史 ε=1e-4 配置 |
| 五项 | 100 | 24.349 | 323 | 2.75e-5 | 相对梯度收敛；历史 ε=1e-4 配置 |
| 五项 | 100 | 27.962 | 311 | 2.53e-5 | 相对梯度收敛；无 ε，严格范围 (0,1) |

来源：[两项能量](../results/joint_newton_polysolve_cpp_squared_new/REPORT.md)、[历史 ε 配置](../results/time_range_cpp_optimized/results.json)、[无 ε 配置](../results/time_range_zero_margin_100/results.json)。

历史约 28 秒的 100-agent 结果是相对梯度收敛，并未达到 `1e-6` 的绝对梯度标准。历史 targets 为初始空间曲线端点，与本次随机偏移 target 不同。

## 配置错误的前次实验：30×30 场地，100 agents，五项能量

初始化固定保存为 [initialization.npz](../results/random_30x30_five_energy_100/initialization.npz)，seed=`20261210`。场地沿用 [circle_sdf_30x30](../results/circle_sdf_30x30/README.md)，圆直径 1 m。

- 随机位置、朝向、曲线与 target；25 个 target 的直线路径被障碍挡住，其余 75 个可直达。
- 10 类初速度各 10 agents：静止、近零、低速、低于限速、临界值下/等于/上、一般超速、严重超速、停走。
- 空间控制点 15，阶数 5；时间控制点 7，阶数 4；`t1=2 s`，`v_max=2 m/s`。
- 空间和时间能量各 65 个采样点；速度诊断 2001 个时间点。
- 固定每个 agent 的空间 `P0`、时间 `d0=0.005` 和 `d_last=0.995`；其余 3300 个变量联合优化。
- PolySolve Newton / Pardiso，单线程，最多 1500 步；绝对梯度 `1e-6`、相对梯度 `1e-10`、Newton decrement `1e-8`。未改优化器默认阻尼。

### 初始化合法性

连续时间极值检查：`0.005 ≤ g(t) ≤ 0.995`。每条曲线的 65 个空间采样点中，最小墙壁间隙为 **0.0186346 m**（已扣 agent 半径 0.12 m）；全部 target 合法，最小墙壁间隙 **0.320578 m**。这是采样点检查，不是整个空间曲线的无碰撞证明。

全部 target 与初始末控制点不同；初始速度能量在 44 个 agent 上激活。密集采样速度范围约为 0–13.5275 m/s。停走组在 `[1,1.5] s` 停止。

独立 SciPy 核对：速度最大绝对差 `2.31e-12`，墙壁采样间隙一致。见 [初始化审计](../results/random_30x30_five_energy_100/initialization_audit.json)。

![初始化](../results/random_30x30_five_energy_100/initialization.png)

### 前次优化结果（误固定 d_last）

**未收敛：`max_iterations`。** 231.831 秒，1500 步；最终自由变量梯度 L2 为 `109331.200047`，远高于 `1e-6`。能量由 `260494.443603` 降至 `68502.992897`。末期接受步长约 `9.46e-14`，已基本停滞。

| 加权能量 | 初始 | 最终 |
|---|---:|---:|
| 长度平方 | 2.65849 | 9.28877 |
| target | 81149.80488 | 60669.58724 |
| 速度 | 179341.98018 | 7824.11660 |
| 时间下界 + 上界 | 0.00005470 | 0.00028819 |

观察到的边界瓶颈：agent 下标 50 在 `t≈1.32685426 s` 的 `1-g(t)` 只剩 `1.65e-18`；相邻能量采样时间为 `1.3125 s` 和 `1.34375 s`，两处上界间隙分别为 `1.18e-4`、`1.60e-4`。采样 barrier 没有直接计算该区间内部的极小间隙，而连续时间合法性检查仍会拒绝越界试探。因此当前五项能量加连续值域检查，尚未解决这份随机初始化下的边界停滞。

最终连续时间检查仍通过；共 60,971 次时间值域拒绝，墙壁拒绝为 0。日志中 `max_time=1.0` 是转换成 float 后的舍入，直接对 `1-g` 求最小值的结果仍为正。PolySolve 先回溯非法试探再调用 maxstep，因此 maxstep 返回 1 不表示之前没有非法试探。

未修改能量、容差或优化器来改变这次结论。墙壁未参与优化，最终出现墙内采样点，最小间隙 `-0.43086 m`。按本次要求保留完整测试结果，包括失败状态和原始初始化。

证据：[求解结果及历史](../results/random_30x30_five_energy_100/results.json)、[末态审计与各项能量](../results/random_30x30_five_energy_100/final_audit.json)、[运行报告](../results/random_30x30_five_energy_100/REPORT.md)。

![初始与最终状态](../results/random_30x30_five_energy_100/paths.png)

## 修正实验：仅固定 d0，释放 d_last

使用前次保存的同一份 `initialization.npz`，初始控制点和独立随机 targets 完全不变。仅移除 `d_last` 的固定条件；自由变量从 3300 增至 3400。保留空间 `P0` 固定，五项能量、权重、采样数、时间值域检查、maxstep 与求解器容差不变，不加墙壁能量。

修正已落实到 `bench_wall_newton.py` 和 `compare_speed_newton_cpp.py`；后者的 target 初始化也已改为独立采样。重跑完成：**max_iterations，未收敛**。耗时 **492.525 秒**，1500 步；最终梯度 L2 为 `6103698.72`，相对梯度为 `0.852188599`。

审计确认：初始控制点和 targets 与前次逐元素相同，`P0` 和 `d0` 保持不变；100 个 agent 的末时间控制点实际发生变化，最终范围为 `[0.5895854541580017, 0.9992852297719891]`。连续时间合法性检查通过。仍出现 152698 次时间值域拒绝；释放末端修正了模型配置，但这份 case 的停滞仍未解决。

证据：[修正后的运行结果](../results/random_30x30_five_energy_free_end_100/results.json)、[配置审计](../results/random_30x30_five_energy_free_end_100/configuration_audit.json)、[运行报告](../results/random_30x30_five_energy_free_end_100/REPORT.md)。

## 数值测试

`test_energy_cpp`、`test_speed_energy`、`test_time_range_energy`、`test_joint_energy_cpp`：**30 项测试全部通过**。包含长度平方/target 的独立参考导数、速度与时间 barrier 的 SymPy/Autograd 验证、C++ 全局组装与逐项结果核对。

| 项目 | 数值测试 | 优化结论 |
|---|---|---|
| 长度平方、target | 通过 | 历史两项联合测试收敛 |
| 速度、时间上下界 barrier | 通过 | 历史小规模 case 收敛；本次 100-agent 五项联合未收敛 |
| 墙壁 | 本次未重跑墙壁导数测试 | 本次不启用，不据此判断墙壁优化收敛 |

### 复现

在 `crowds-SA` 中运行，使用带有已编译 C++ 扩展和 PolySolve 的 py39 环境：

```bash
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/crowds-mpl python mathnew/tests/bench_wall_newton.py --t1 2 --agents 100 --without-wall --fixture mathnew/results/random_30x30_five_energy_100/initialization.npz --target-mode fixture --output mathnew/results/random_30x30_five_energy_free_end_100
```

重新生成初始化时去掉 `--fixture ...`，加 `--initialize-only`。


## 历史测试：2 秒短路径，target 为初始化曲线终点，速度关闭/开启

复用 `random_30x30_five_energy_100/initialization.npz` 的前 10、50、100 个 agent。每个规模的两次测试使用完全相同的初始控制点，且 target 固定为初始 `P_last`。

先关闭速度能量：权重 `[1,10,0,1]`，保留长度平方、target、两个时间 barrier。再打开速度能量：权重 `[1,10,1,1]`。墙壁能量和墙壁 CCD 均关闭；固定 `P0` 和 `d0`，末时间控制点自由。其他参数和停止标准不变。目标值在优化过程中不随末控制点移动。

C++ 联合求值器已跳过零权重项，关闭速度时不调用速度能量的值、梯度或 Hessian 核。相关 15 项测试通过，包括单项求和对照以及禁用速度核验证。

六组均满足对应收敛标准：

| Agents | Speed weight | Seconds | Steps | Gradient L2 | Relative gradient | Status |
|---:|---:|---:|---:|---:|---:|---|
| 10 | 0 | 0.090 | 5 | 9.320e-07 | 2.660e-06 | converged |
| 50 | 0 | 0.123 | 6 | 5.257e-07 | 4.876e-07 | converged |
| 100 | 0 | 0.182 | 6 | 7.433e-07 | 5.987e-07 | converged |
| 10 | 1 | 0.222 | 27 | 6.057e-05 | 1.983e-11 | relative_gradient_tolerance |
| 50 | 1 | 10.536 | 234 | 5.444e-04 | 8.377e-11 | relative_gradient_tolerance |
| 100 | 1 | 53.750 | 538 | 3.284e-04 | 4.586e-11 | relative_gradient_tolerance |

关闭速度：三组绝对梯度收敛，时间值域拒绝均为 0。打开速度：三组相对梯度收敛，时间值域拒绝分别为 12、3281、11540；全部末态连续时间值域检查通过。没有触发迭代上限或线搜索失败。本轮只报告此设置下速度开关的配对结果，不进行 target 归因。

[完整报告](../results/endpoint_target_speed_ablation/REPORT.md) · [六组原始结果汇总](../results/endpoint_target_speed_ablation/summary.json) · [配对审计](../results/endpoint_target_speed_ablation/pair_audit.json)

## 当前测试：40 秒独立几何初始化，速度关闭/开启

复用 [40 秒超速初始化](../results/independent_geometry_100_t40_overspeed/initialization.npz) 的前 10、50、100 个 agent；初始超速数量分别为 2、9、20。每个规模的速度关闭/开启两组使用相同初始控制点和 targets。物理时间 `t1=40 s`，空间曲线长度约 9.10–17.87 m，几何与时间控制点分开设置。target 为初始化空间曲线末控制点；只固定 `P0` 和 `d0`，`d_last` 自由，不要求在 40 秒内到达 target。

四项为平方弦长、target、时间下界与上界 barrier，权重 `[1,10,0,1]`；五项增加速度能量，权重 `[1,10,1,1]`。两组均关闭墙壁能量和墙壁 CCD，保留连续时间值域检查及 maxstep。空间控制点 15、阶数 5；时间控制点 7、阶数 4；各能量采样数 65，速度上限 2 m/s。

六组均使用相同 PolySolve Newton / Pardiso 设置：绝对梯度阈值 `1e-6`，相对梯度阈值 `1e-10`，Newton decrement `1e-8`，`reg_weight_min=0.01`，最多 1500 步；未修改容差或优化器。以下数值来自各组 `results.json`；时间只计联合求解，不含初始化和绘图。

| Agents | Speed weight | Seconds | Steps | 最终自由梯度 L2 | Relative gradient | Status / termination |
|---:|---:|---:|---:|---:|---:|---|
| 10 | 0 | 0.49235451401909813 | 41 | 6.384846651148177e-7 | 1.6027731015346594e-7 | converged / gradient_tolerance |
| 50 | 0 | 3.158170404029079 | 116 | 2.9518842415005875e-7 | 3.256897299947829e-8 | converged / gradient_tolerance |
| 100 | 0 | 10.11490393296117 | 224 | 9.775639022799796e-7 | 7.603504620762495e-8 | converged / gradient_tolerance |
| 10 | 1 | 8.209796666982584 | 364 | 7.639868459028219e-7 | 9.062729505022916e-11 | converged / gradient_tolerance |
| 50 | 1 | 95.32281710096868 | 1500 | 18935.479325958786 | 0.7593806979018872 | max_iterations / max_iterations |
| 100 | 1 | 171.92892515403219 | 1500 | 10102.1552668106 | 0.14184783979810497 | max_iterations / max_iterations |

**四项在 10、50、100 agents 均达到绝对梯度收敛；五项仅 10 agents 收敛，50、100 agents 达到迭代上限，未收敛。**

各组 `boundary_audit` 显示最终连续时间范围均严格满足 `0<g(t)<1`：

| Agents | Speed weight | 最终 min g | 最终 max g | 时间值域拒绝次数 |
|---:|---:|---:|---:|---:|
| 10 | 0 | 0.005 | 0.9932544503703269 | 321 |
| 50 | 0 | 0.005 | 0.9926543911095875 | 1127 |
| 100 | 0 | 0.005 | 0.9933746106075247 | 2315 |
| 10 | 1 | 0.005 | 0.9914817693365864 | 8843 |
| 50 | 1 | 8.98047839171288e-10 | 0.9625917958410073 | 47355 |
| 100 | 1 | 1.0043360518873936e-9 | 0.9606307627447823 | 47292 |

未收敛的两组末态接近下界，且有大量时间越界试探被拒绝；这是记录到的现象，不据此断言唯一原因。六组 `time_limited_steps` 均为 0，不能将拒绝次数解释为 maxstep 限步次数。墙壁关闭，最终时间合法性不代表墙壁无碰撞。

[完整报告及六组结果](../results/t40_overspeed_ablation/REPORT.md)。各组均保存初始化图、初末路径图和 40 秒运动动画。

