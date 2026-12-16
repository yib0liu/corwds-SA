# 五项能量：100-agent 物理时长验证

基准 40 秒达到相对梯度收敛后，改变物理时长为 20 秒和 60 秒。三组的初始控制点、targets、地形、固定变量、权重及优化器设置逐项相同；只改变 t1。没有重新缩放空间曲线或重新拟合时间控制点。墙壁能量及墙壁 CCD 均关闭。

控制点仍为 15 个空间点（阶数 5）、7 个时间点（阶数 4）。只固定 P0、d0；d_last 自由。四个接口权重 [1,10,1,1] 对应长度平方、target、速度、两个时间 barrier。时间 barrier 采用自适应积分，其余保持原 65 点配置。

单线程、每组单次，耗时只计联合求解。绝对梯度阈值 1e-6、相对梯度阈值 1e-10、最多 1500 步，未修改停止标准。

| 物理时长 | 秒 | 步数 | 绝对梯度 L2 | 相对梯度 | 终止原因 |
|---:|---:|---:|---:|---:|---|
| 20 s | 226.746 | 692 | 0.000346098 | 9.67866e-11 | relative_gradient_tolerance |
| 40 s | 285.293 | 952 | 4.3831e-06 | 6.15446e-11 | relative_gradient_tolerance |
| 60 s | 297.874 | 903 | 8.99642e-07 | 2.82471e-10 | gradient_tolerance |

相对收敛与绝对收敛分别记录。缩短物理时长会放大初始速度和初始梯度，因此相同相对阈值对应的绝对残差可能更大。

## 每项能量的激活与优化

表中为带权能量之和。Target 初始为零，因为 targets 等于初始空间曲线末控制点；优化后空间末点移动时 target 项激活。上界 barrier 初始为零的组，也在优化后的状态激活。这里验证每一项在初态或末态确实激活，不要求每个 agent 的所有项都同时非零，也不把各项分别下降作为联合目标收敛条件。

| t1 | 项目 | 初始能量 | 最终能量 | 初始激活 agents | 最终激活 agents |
|---:|---|---:|---:|---:|---:|
| 20 | squared_length | 322.423872 | 207.794155 | 100 | 100 |
| 20 | target | 0 | 0.649356791 | 0 | 100 |
| 20 | speed | 153948.231 | 5.8053662e-08 | 20 | 100 |
| 20 | lower | 0.0104607317 | 1.14696532e-05 | 100 | 100 |
| 20 | upper | 0 | 2.02421319e-07 | 0 | 25 |
| 40 | squared_length | 322.423872 | 207.794155 | 100 | 100 |
| 40 | target | 0 | 0.649356769 | 0 | 100 |
| 40 | speed | 2055.98839 | 1.98482608e-10 | 20 | 100 |
| 40 | lower | 0.0209214633 | 1.13349438e-05 | 100 | 100 |
| 40 | upper | 0 | 1.62465746e-11 | 0 | 87 |
| 60 | squared_length | 322.423872 | 207.794155 | 100 | 100 |
| 60 | target | 0 | 0.649356769 | 0 | 100 |
| 60 | speed | 47.1262708 | 8.52810005e-11 | 17 | 100 |
| 60 | lower | 0.031382195 | 1.13245777e-05 | 100 | 100 |
| 60 | upper | 0 | 1.01958652e-11 | 0 | 59 |

初末能量分别调用各 C++ 核核对总和；上下界积分另由独立 SciPy B-spline 和自适应积分核对其值及梯度。末态自由变量梯度与优化器报告一致。所有末态通过全时间区间范围检查；没有截断。速度为软惩罚，以下密集采样峰值不是严格连续限速证明。

| t1 | 初始峰值 m/s | 最终峰值 m/s | 最小 g | 最小 1-g |
|---:|---:|---:|---:|---:|
| 20 | 8 | 2.0076 | 0.005 | 0.00779065 |
| 40 | 4 | 2.00819 | 0.005 | 0.00990027 |
| 60 | 2.66667 | 2.00005 | 0.005 | 0.00969021 |

## 图与动画

| 时长 | 路径图 | 动画 | 激活审计 |
|---:|---|---|---|
| 20 s | [PNG](t20/plots/paths_100.png) | [MP4](t20/animations/motion_100.mp4) · [GIF](t20/animations/motion_100.gif) | [JSON](t20/checks/energy_activation_audit.json) |
| 40 s | [PNG](../t40_adaptive_range_ablation/speed_1_100/plots/paths_100.png) | [MP4](../t40_adaptive_range_ablation/speed_1_100/animations/motion_100.mp4) · [GIF](../t40_adaptive_range_ablation/speed_1_100/animations/motion_100.gif) | [JSON](../t40_adaptive_range_ablation/speed_1_100/checks/energy_activation_audit.json) |
| 60 s | [PNG](t60/plots/paths_100.png) | [MP4](t60/animations/motion_100.mp4) · [GIF](t60/animations/motion_100.gif) | [JSON](t60/checks/energy_activation_audit.json) |

动画按各自物理时长播放，10 fps。无墙壁能量的这三组允许优化轨迹穿过背景障碍，不能用来验证避墙。

## 复现

```bash
python mathnew/tests/bench_wall_newton.py --t1 20 --agents 100 --without-wall \
  --fixture mathnew/results/independent_geometry_100_t40_overspeed/initialization.npz \
  --target-mode endpoint --speed-weight 1 \
  --output mathnew/results/range_barrier_duration_100/t20
python -m mathnew.tests.audit_energy_activation mathnew/results/range_barrier_duration_100/t20
```

把 t1 和输出目录对应改为 60 即为另一组。单线程环境、编译和 Python 环境要求与 [40 秒基准](../t40_adaptive_range_ablation/REPORT.md) 相同。所有数字来自 [summary.json](summary.json)。
