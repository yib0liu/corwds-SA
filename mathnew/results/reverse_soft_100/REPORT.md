# 倒退软惩罚：100-agent 联合 Newton

已达到相对梯度收敛条件；软惩罚仍允许微量倒退。

| 指标 | 结果 |
|---|---:|
| 优化时间（单线程、单次，仅联合求解） | 146.932 s |
| Newton 步数 | 456 |
| 终止原因 | `relative_gradient_tolerance` |
| 最终自由梯度 L2 | 4.32391509e-06 |
| 相对梯度 | 6.07135802e-11 |
| 全区间最小 / 最大 g | 0.005 / 0.9900726693 |

绝对梯度阈值为 1e-6，相对阈值为 1e-10，Newton decrement 阈值为 1e-8。
本次达到相对阈值，尚未达到绝对阈值。迭代上限为 4000，未触及上限。
PolySolve Newton / Eigen::PardisoLDLT；正则化最低权重 0.01。

## 配置与新增项

- 同一份 100-agent、30×30 场地初始化；物理时间 40 s。逐元素核对初始控制点、targets、圆心与五项基准一致。
- 15 个空间控制点，k_g=5；7 个时间控制点，k_d=4。
- 仅固定 P0 和 d0，3400 个自由变量；d_last 自由。不要求走完曲线。
- 目标为初始空间曲线的末控制点；目标在优化中固定。
- 六项能量：平方弦长、target、超速、时间下界、时间上界、倒退。
- 原四个接口权重为 [1,10,1,1]，最后一项同时用于两个时间 barrier。
- 新增 `reverse_weight=1000`；惩罚负的 g_dot，用 -g_dot³/3，非负时为零。g_dot 单位为 1/s。
- 长度、超速仍使用 65 点；时间范围 barrier 保持自适应积分。
- 倒退项在每个三次时间样条段内，求 g_dot 的零点并划分负区间，用 Gauss-4 同时计算能量、梯度和 Hessian。三者最高六次，精确到浮点误差。
- 时间值域全区间检查及 maxstep 保留；不加倒退 CCD、不截断控制点。
- 墙壁和 agent 间碰撞未开启，图中障碍仅是背景，最终路径可能穿过障碍。

初始包括 20 个超速 agent（最高 4 m/s），其余含静止、停走和低速。初态全时间范围合法，墙壁初始化检查按 65 个空间采样点通过。
1898 次非法时间值域试探被拒绝；`time_limited_steps=0`，不能据此声称 maxstep 实际缩短过步长。

## 倒退和速度审计

| 指标 | 原五项基准 | 增加倒退软惩罚 |
|---|---:|---:|
| 单个 agent 累计倒退距离最大值 | 19.6911 m | 0.000895286 m（0.895 mm） |
| 所有 agent 累计倒退距离之和 | 1321.7779 m | 0.00859937 m |
| 最小 g_dot | -0.244375 /s | -8.58516e-5 /s |
| 存在 g_dot < -1e-10 的 agent 数 | 100 | 100 |
| 密集采样最大倒退物理速度 | 2.00686 m/s | 0.000844712 m/s |
| 密集采样最大速度 | 2.008194 m/s | 2.000175 m/s |
| 峰值超过 2.001 m/s 的 agent 数 | 18 | 0 |
| Newton 步数 | 952 | 456 |
| 单次求解时间 | 285.293 s | 146.932 s |

倒退区间和参数速度极值由独立 SciPy 分段多项式求根；物理倒退距离对空间曲线弧长积分。
速度峰值采用 40001 点/agent，时间间隔 0.001 s，是采样诊断。
100 个 agent 仍有微量倒退，也仍有微量超速；有限权重软惩罚不提供严格不等式保证。
两次实验的目标函数不同，时间差仅描述这份初始化的结果。

## 理论与实现核对

[公式与 C2 分析](../../docs/ENERGY_FORMULATION_EN.md#14-backward-progress-soft-penalty) ·
[Python](../../src/energy.py) · [C++](../../cpp/energy.cpp) · [测试](../../tests/test_reverse_energy.py)

先完成 SymPy 的密度、控制点一二阶导数以及移动零点积分验证，再实现显式 Python/C++。
生产代码不用 autograd。独立 SciPy/autograd、有限差分、停止处 C2、时间缩放、
采样点之间窄倒退和联合 CSC 装配均通过。158 项完整测试通过。
三组控制点配置的 C++ 能量、梯度、Hessian 最大绝对误差为
3.47e-18、8.67e-18、2.43e-17。
六项能量在初态或末态均激活，独立积分之和与联合能量、自由梯度一致。

[配置与迭代记录](results.json) · [逐项审计](checks/energy_activation_audit.json) ·
[与五项基准比较](comparison.json) · [验证摘要](verification.json)

## 图和动画

[初始化速度](plots/initial_speeds.png)

![前后路径](plots/paths_100.png)

[40 秒 GIF](animations/motion_100.gif) · [40 秒 MP4](animations/motion_100.mp4)

复用 `tests/visualize_curves.py`；MP4 为 400 帧、10 fps，GIF 同为 40 s。
虚线表示完整空间曲线，蓝线表示这 40 s 内经过的路径，移动圆点显示物理时间位置。

## 复现

在 crowds-SA 下使用项目 py39 环境，设置 OMP_NUM_THREADS=1、MKL_NUM_THREADS=1、OPENBLAS_NUM_THREADS=1：

```bash
python mathnew/tests/bench_wall_newton.py --t1 40 --agents 100 --without-wall \
  --fixture mathnew/results/independent_geometry_100_t40_overspeed/initialization.npz \
  --target-mode endpoint --speed-weight 1 --reverse-weight 1000 \
  --max-iterations 4000 --output /tmp/reverse-soft-100
python -m mathnew.tests.audit_energy_activation /tmp/reverse-soft-100
python -m unittest discover -s mathnew/tests -p 'test_*.py'
```
