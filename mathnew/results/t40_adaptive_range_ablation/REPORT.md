# 自适应时间 barrier：100 agents，五项能量

2026-12-14 按要求只保留 `speed_1_100`。10/50-agent 和关闭速度的运行输出已删除；本次清理没有重跑或修改保留组的数据。

两个时间 barrier 改为连续时间积分，用样条节点、极值、激活位置、gap 倍增划分和 Gauss 8/16 自适应积分计算能量、一阶与二阶导数。初始划分 65 点，相对积分容差 1e-9、绝对积分容差 1e-11。窄极小值处采用高精度系数与局部平移多项式避免相消。

## 设置

- 物理时长 40 秒，100 agents，场地 30×30 m；完整初始空间曲线长约 9.10–17.87 m。
- 同一份已保存初始化；20 个 agent 初始超速，峰值 3 或 4 m/s，同时保留静止和停走样例。
- 空间控制点 15、阶数 5；时间控制点 7、阶数 4。
- 仅固定 P0 和 d0；d_last 自由。Target 固定为初始空间曲线末控制点，不要求 p(40) 抵达。
- 五项：平方弦长、target、速度、时间下界 barrier、时间上界 barrier。接口权重 [1,10,1,1]。
- 长度与速度保持 65 点；时间 barrier 自适应积分。
- 全局 CSC，PolySolve Newton / Pardiso，单线程、单次；时间只计联合求解。
- 绝对梯度阈值 1e-6、相对梯度阈值 1e-10、Newton decrement 阈值 1e-8，最多 1500 步。
- 时间值域保留全区间检查与 maxstep。墙壁能量和墙壁 CCD 关闭，没有 agent 间碰撞能量。

## 结果与原固定采样版本对比

| 时间 barrier | 秒 | Newton 步数 | 结果 |
|---|---:|---:|---|
| 原固定 65 点 | 171.929 | 1500 | max_iterations，未收敛 |
| 自适应积分 | 285.293 | 952 | relative_gradient_tolerance，相对梯度收敛 |

最终自由梯度 L2 为 4.38310e-6，相对梯度为 6.15446e-11；尚未达到绝对梯度阈值。初值、其他能量公式、权重、固定变量和优化器设置保持不变。更准确的积分增加了求值成本；改善的是这份初始化的边界停滞。

末态全区间最小 g=0.005，最大 g=0.9900997334，最小 1-g=0.0099002666。时间越界试探拒绝 6367 次；time_limited_steps=0，日志不能证明 maxstep 实际缩短了步长。最终合法不表示试探从未越界。

速度是软惩罚，2001 点诊断峰值约 2.00819 m/s；没有单调性约束，数值收敛不代表禁止倒退。墙壁只作为背景，不能用本次结果验证避墙。

原停滞状态的 agent 97，固定 65 点与自适应积分所得 barrier 能量为 0.001685、0.001773，梯度范数为 1.591、259.036，Hessian Frobenius 范数为 1.263e4、9.112e10。能量值相近不代表导数积分准确。

[运行汇总](summary.json) · [新旧对比](comparison.json) · [输入及动画审计](audit.json) · [原停滞状态积分对比](boundary_integration_audit.json)

## 图与动画

[运行报告](speed_1_100/REPORT.md) · [初始化](speed_1_100/plots/initialization.png) · [前后路径](speed_1_100/plots/paths_100.png) · [MP4](speed_1_100/animations/motion_100.mp4) · [GIF](speed_1_100/animations/motion_100.gif)

动画按 40 秒物理时间播放，10 fps、400 帧。静态图展示整个时间区间，不标记中途位置。

## 验证与复现

该修复完成时 33 项相关测试通过：11 项时间 barrier 测试，以及 22 项联合求值、Newton 和全区间值域检查。包含 SymPy、独立 autograd、有限差分、常值闭式结果、1e-9 窄极小值及 2.02e-13 间隙回归。

[逐项激活与梯度审计](speed_1_100/checks/energy_activation_audit.json) 验证五项能量在初态或末态均实际激活；另保留相同控制点、目标和地形的 [20/60 秒验证](../range_barrier_duration_100/REPORT.md)。

在 crowds-SA 目录、项目 py39 环境中运行，设置 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`：

```bash
python mathnew/tests/bench_wall_newton.py --t1 40 --agents 100 --without-wall \
  --fixture mathnew/results/independent_geometry_100_t40_overspeed/initialization.npz \
  --target-mode endpoint --speed-weight 1 \
  --output /tmp/t40-adaptive-range-rerun
```
