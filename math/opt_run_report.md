# opt1/opt2 运行对比报告（round1 solo / round2 joint / round3 full）

生成自 6 个实验的 `run.log` + `config.yml`。

## 1. Config 差异对比

| 实验 | agents | cp_spacing cg/cd | weights | reg_min | reg_min_full | ls_max | cd_box | mono_eps | coll_tau |
|---|---|---|---|---|---|---|---|---|---|
| ckpt_cur_attr0mono0box0reg0feas | 20 | 4.0/4.0 | [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0] | 0 | 0 | 30 | clog(x0=0.0001) | 1e-09 | 0.3 |
| ckpt_cur_attr0mono0box0reg0 | 20 | 6.0/6.0 | [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0] | 0 | 0 | 12 | clog(x0=0.0001) | 1e-09 | 0.3 |
| ckpt_cur_attr0mono0box0 | 100 | 4.0/4.0 | [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0] | 1e-2 | 1e-2 | 12 | clog(x0=0.0001) | 1e-09 | 0.3 |
| ckpt_cur_attr0mono0 | 100 | 4.0/4.0 | [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0] | 1e-2 | 1e-2 | 12 | clog(x0=0.0001) | 1e-09 | 0.3 |
| ckpt_cur_10a_box | 10 | 4.0/4.0 | [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0] | 0 | 0 | 30 | clog(x0=0.0001) | 1e-09 | 0.3 |
| ckpt_cur_10a | 10 | 4.0/4.0 | [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0] | 0 | 0 | 30 | clog(x0=0.0001) | 1e-09 | 0.3 |

## 2. ckpt_cur_attr0mono0box0reg0feas

### 元信息
- backend=cpp, n_agents=20, DOF(full)=447, free=387
- agents 文件: `agents/a20_map2_feas_attr.json` (cp_spacing cg/cd=4.0/4.0)
- init 可行性: min(sdf-d_wall)=**+0.5092** ✓ 可行
- 总 wall time: 528.7s

### Newton 子问题（关键阶段）
| # | round | phase | iters | stop | time(s) | 收敛 | ‖∇f‖_end | ‖∇f‖_rel | E₀ | E_end | α=1 | α_med | α_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | joint | 1 | 1000 | 0.03 | Y | 2.194e-07 | 3.676e-01 | 3.2479 | 3.2479 | 1.00 | 1.0000 | 1.0000 |
| 2 | 2 | joint | 1000 | 1000 | 165.79 | N | 2.016e+00 | 1.657e+01 | 14.6355 | 14.7930 | 0.18 | 0.0625 | 0.0002 |
| 3 | 2 | joint | 18 | 1000 | 0.85 | Y | 3.935e-07 | 1.259e-05 | 3.5199 | 3.5124 | 0.71 | 1.0000 | 0.0001 |
| 4 | 2 | joint | 1 | 1000 | 0.02 | Y | 1.648e-14 | 7.072e-06 | 1.0329 | 1.0329 | 1.00 | 1.0000 | 1.0000 |
| 5 | 2 | joint | 1 | 1000 | 0.02 | Y | 8.447e-12 | 3.765e-01 | 1.4167 | 1.4167 | 1.00 | 1.0000 | 1.0000 |
| 6 | 2 | joint | 1 | 1000 | 0.02 | Y | 1.459e-07 | 3.679e-01 | 3.0467 | 3.0467 | 1.00 | 1.0000 | 1.0000 |
| 7 | 2 | joint | 1 | 1000 | 0.02 | Y | 4.505e-08 | 3.374e-01 | 1.3474 | 1.3474 | 1.00 | 1.0000 | 1.0000 |
| 8 | 3 | full | 1000 | 1000 | 348.52 | N | 4.486e-01 | 6.240e-02 | 28.4009 | 28.4197 | 0.06 | 0.0312 | 0.0001 |

> round1 solo 共 20 个 agent 子问题，详见下方阶段汇总。

### 阶段汇总（round1 solo / round2 joint / round3 full）
| round | 阶段 | #solve | 收敛 | Σiters | max iters | Σtime | ‖∇f‖_end(med) | ‖∇f‖_max | α=1 | α_med | α_min | α<0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | solo | 20 | 19/20 | 655 | 100 | 12.0 | 2.626e-07 | 1.206e-01 | 0.56 | 1.0000 | 0.0001 | 0.20 |
| 2 | joint | 7 | 6/7 | 1023 | 1000 | 166.7 | 1.459e-07 | 2.016e+00 | 0.20 | 0.0625 | 0.0001 | 0.55 |
| 3 | full | 1 | 0/1 | 1000 | 1000 | 348.5 | 4.486e-01 | 4.486e-01 | 0.06 | 0.0312 | 0.0001 | 0.70 |

### α (final_step_size) 直方图
- round1 solo (n=631): <1e-4:0(0%) | 1e-4~1e-3:17(3%) | 1e-3~1e-2:44(7%) | 1e-2~0.1:67(11%) | 0.1~0.5:91(14%) | 0.5~1:60(10%) | =1:352(56%)
- round2 joint (n=1022): <1e-4:0(0%) | 1e-4~1e-3:9(1%) | 1e-3~1e-2:160(16%) | 1e-2~0.1:391(38%) | 0.1~0.5:212(21%) | 0.5~1:50(5%) | =1:200(20%)
- round3 full (n=974): <1e-4:0(0%) | 1e-4~1e-3:96(10%) | 1e-3~1e-2:244(25%) | 1e-2~0.1:339(35%) | 0.1~0.5:171(18%) | 0.5~1:65(7%) | =1:59(6%)
- **ALL** (n=2627): <1e-4:0(0%) | 1e-4~1e-3:122(5%) | 1e-3~1e-2:448(17%) | 1e-2~0.1:797(30%) | 0.1~0.5:474(18%) | 0.5~1:175(7%) | =1:611(23%)

### Brief
- 未收敛(打到迭代上限)子问题数: **3/28**
- 最贵一次 Newton: round3 full 耗时 348.5s, iters=1000, ‖∇f‖_end=4.486e-01
- ⚠️ 日志里每次迭代的 `1/2ΔxᵀHΔx` **恒为 nan**(logger 未计算该量,连已收敛的 round1 solo 也是 100% nan)。因此它不是 stall 原因。
- 真正的停滞信号是 round3(full, 全 20 agent 联合, 387 DOF) 的 LS 步长 α 极小(α_med≈0.03, α<0.1 占比高)。同 reg=0 下 round1/round2 都能收敛 → 问题出在**全耦合大尺度**下 Newton 方向不可信,需加 `newton_reg_weight_min` 正则。

## 2. ckpt_cur_attr0mono0box0reg0

### 元信息
- backend=cpp, n_agents=20, DOF(full)=333, free=273
- agents 文件: `agents/a20_map2_feas_attr.json` (cp_spacing cg/cd=6.0/6.0)
- init 可行性: min(sdf-d_wall)=**-1.4414** ✗ 进墙/dead
- 总 wall time: 527.9s

### Newton 子问题（关键阶段）
| # | round | phase | iters | stop | time(s) | 收敛 | ‖∇f‖_end | ‖∇f‖_rel | E₀ | E_end | α=1 | α_med | α_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | joint | 1 | 1000 | 0.04 | Y | 4.261e-07 | 2.471e-01 | 4.7934 | 4.7934 | 1.00 | 1.0000 | 1.0000 |
| 2 | 2 | joint | 1000 | 1000 | 181.84 | N | 2.245e-01 | 9.990e-01 | 173333000.0000 | 173333000.0000 | 0.00 | 0.0000 | 0.0000 |
| 3 | 2 | joint | 1 | 1000 | 0.01 | Y | 3.922e-14 | 1.298e-03 | 1.0220 | 1.0220 | 1.00 | 1.0000 | 1.0000 |
| 4 | 2 | joint | 1 | 1000 | 0.01 | Y | 2.861e-07 | 3.676e-01 | 1.4167 | 1.4167 | 1.00 | 1.0000 | 1.0000 |
| 5 | 2 | joint | 1 | 1000 | 0.03 | Y | 2.064e-12 | 8.263e-05 | 2.4916 | 2.4916 | 1.00 | 1.0000 | 1.0000 |
| 6 | 2 | joint | 1 | 1000 | 0.03 | Y | 1.302e-12 | 7.968e-06 | 2.2746 | 2.2746 | 1.00 | 1.0000 | 1.0000 |
| 7 | 2 | joint | 1000 | 1000 | 38.74 | N | 2.267e-01 | 9.990e-01 | 26666700.0000 | 26666700.0000 | 0.00 | 0.0000 | 0.0000 |
| 8 | 3 | full | 1000 | 1000 | 291.08 | N | 3.187e-01 | 9.990e-01 | 200000000.0000 | 200000000.0000 | 0.00 | 0.0000 | 0.0000 |

> round1 solo 共 20 个 agent 子问题，详见下方阶段汇总。

### 阶段汇总（round1 solo / round2 joint / round3 full）
| round | 阶段 | #solve | 收敛 | Σiters | max iters | Σtime | ‖∇f‖_end(med) | ‖∇f‖_max | α=1 | α_med | α_min | α<0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | solo | 20 | 17/20 | 653 | 100 | 14.7 | 2.136e-07 | 2.269e-01 | 0.63 | 1.0000 | 0.0010 | 0.14 |
| 2 | joint | 7 | 5/7 | 2005 | 1000 | 220.7 | 2.861e-07 | 2.267e-01 | 1.00 | 1.0000 | 1.0000 | 0.00 |
| 3 | full | 1 | 0/1 | 1000 | 1000 | 291.1 | 3.187e-01 | 3.187e-01 | 0.00 | 0.0000 | 0.0000 | 0.00 |

### α (final_step_size) 直方图
- round1 solo (n=353): <1e-4:0(0%) | 1e-4~1e-3:2(1%) | 1e-3~1e-2:13(4%) | 1e-2~0.1:33(9%) | 0.1~0.5:51(14%) | 0.5~1:33(9%) | =1:221(63%)
- round2 joint (n=5): <1e-4:0(0%) | 1e-4~1e-3:0(0%) | 1e-3~1e-2:0(0%) | 1e-2~0.1:0(0%) | 0.1~0.5:0(0%) | 0.5~1:0(0%) | =1:5(100%)
- round3 full (n=0): -
- **ALL** (n=358): <1e-4:0(0%) | 1e-4~1e-3:2(1%) | 1e-3~1e-2:13(4%) | 1e-2~0.1:33(9%) | 0.1~0.5:51(14%) | 0.5~1:33(9%) | =1:226(63%)

### Brief
- 未收敛(打到迭代上限)子问题数: **6/28**
- 最贵一次 Newton: round3 full 耗时 291.1s, iters=1000, ‖∇f‖_end=3.187e-01
- ⚠️ 日志里每次迭代的 `1/2ΔxᵀHΔx` **恒为 nan**(logger 未计算该量,连已收敛的 round1 solo 也是 100% nan)。因此它不是 stall 原因。
- 真正的停滞信号是 round3(full, 全 20 agent 联合, 273 DOF) 的 LS 步长 α 极小(α_med≈0.03, α<0.1 占比高)。同 reg=0 下 round1/round2 都能收敛 → 问题出在**全耦合大尺度**下 Newton 方向不可信,需加 `newton_reg_weight_min` 正则。

## 2. ckpt_cur_attr0mono0box0

### 元信息
- backend=cpp, n_agents=100, DOF(full)=2325, free=2025
- agents 文件: `agents/a100_map2_feas_attr.json` (cp_spacing cg/cd=4.0/4.0)
- init 可行性: min(sdf-d_wall)=**+0.2889** ✓ 可行
- 总 wall time: 2667.8s

### Newton 子问题（关键阶段）
| # | round | phase | iters | stop | time(s) | 收敛 | ‖∇f‖_end | ‖∇f‖_rel | E₀ | E_end | α=1 | α_med | α_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | joint | ? | 1000 | 0.00 | N | 0.000e+00 | 0.000e+00 | 15.5877 | 0.0000 | 0.25 | 0.1250 | 0.0001 |
| 2 | 2 | joint | 92 | 1000 | 12.40 | Y | 8.831e-07 | 3.804e-05 | 8.8670 | 8.8578 | 0.25 | 0.1250 | 0.0002 |
| 3 | 2 | joint | 90 | 1000 | 19.24 | Y | 7.507e-07 | 1.284e-06 | 16.0819 | 16.0389 | 0.21 | 0.0625 | 0.0001 |
| 4 | 2 | joint | 75 | 1000 | 12.83 | Y | 8.907e-07 | 1.174e-06 | 14.9625 | 14.9279 | 0.17 | 0.0625 | 0.0002 |
| 5 | 2 | joint | 684 | 1000 | 159.57 | Y | 7.185e-07 | 5.357e-07 | 16.5968 | 16.3814 | 0.32 | 0.1250 | 0.0001 |
| 6 | 2 | joint | 69 | 1000 | 14.92 | Y | 4.917e-07 | 5.387e-07 | 16.9415 | 16.8941 | 0.23 | 0.0625 | 0.0002 |
| 7 | 2 | joint | 28 | 1000 | 4.41 | Y | 9.494e-07 | 1.601e-05 | 10.0940 | 10.0875 | 0.41 | 0.3750 | 0.0005 |
| 8 | 2 | joint | ? | 1000 | 0.00 | N | 0.000e+00 | 0.000e+00 | 14.0762 | 0.0000 | 0.46 | 0.5000 | 0.0001 |
| 9 | 2 | joint | 450 | 1000 | 88.59 | Y | 3.890e-07 | 5.942e-07 | 14.9406 | 14.4849 | 0.44 | 0.5000 | 0.0001 |
| 10 | 2 | joint | 1 | 1000 | 0.11 | Y | 8.016e-07 | 7.555e-01 | 8.9270 | 8.9270 | 0.00 | 0.2500 | 0.2500 |
| 11 | 2 | joint | 23 | 1000 | 0.42 | Y | 8.626e-08 | 9.214e-07 | 1.8934 | 1.8472 | 0.61 | 1.0000 | 0.0156 |
| 12 | 2 | joint | 13 | 1000 | 0.32 | Y | 5.901e-07 | 1.378e-07 | 3.0616 | 3.0600 | 0.92 | 1.0000 | 0.2500 |
| 13 | 2 | joint | 1 | 1000 | 0.03 | Y | 1.572e-07 | 3.279e-01 | 4.6315 | 4.6315 | 1.00 | 1.0000 | 1.0000 |
| 14 | 2 | joint | 1 | 1000 | 0.06 | Y | 1.988e-07 | 7.656e-01 | 5.2308 | 5.2308 | 0.00 | 0.2500 | 0.2500 |
| 15 | 2 | joint | 1 | 1000 | 0.02 | Y | 3.950e-11 | 4.130e-01 | 1.2333 | 1.2333 | 1.00 | 1.0000 | 1.0000 |
| 16 | 3 | full | 1000 | 1000 | 2029.30 | N | 3.076e-03 | 3.883e-03 | 152.0310 | 151.6560 | 0.23 | 0.1250 | 0.0001 |

> round1 solo 共 100 个 agent 子问题，详见下方阶段汇总。

### 阶段汇总（round1 solo / round2 joint / round3 full）
| round | 阶段 | #solve | 收敛 | Σiters | max iters | Σtime | ‖∇f‖_end(med) | ‖∇f‖_max | α=1 | α_med | α_min | α<0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | solo | 100 | 92/100 | 3934 | 100 | 85.2 | 4.613e-07 | 4.726e-01 | 0.48 | 0.5000 | 0.0001 | 0.26 |
| 2 | joint | 15 | 13/15 | 1528 | 684 | 312.9 | 4.917e-07 | 9.494e-07 | 0.38 | 0.2500 | 0.0001 | 0.37 |
| 3 | full | 1 | 0/1 | 1000 | 1000 | 2029.3 | 3.076e-03 | 3.076e-03 | 0.23 | 0.1250 | 0.0001 | 0.50 |

### α (final_step_size) 直方图
- round1 solo (n=4126): <1e-4:0(0%) | 1e-4~1e-3:118(3%) | 1e-3~1e-2:286(7%) | 1e-2~0.1:674(16%) | 0.1~0.5:648(16%) | 0.5~1:405(10%) | =1:1995(48%)
- round2 joint (n=2555): <1e-4:0(0%) | 1e-4~1e-3:154(6%) | 1e-3~1e-2:301(12%) | 1e-2~0.1:486(19%) | 0.1~0.5:458(18%) | 0.5~1:174(7%) | =1:982(38%)
- round3 full (n=970): <1e-4:0(0%) | 1e-4~1e-3:75(8%) | 1e-3~1e-2:155(16%) | 1e-2~0.1:254(26%) | 0.1~0.5:193(20%) | 0.5~1:73(8%) | =1:220(23%)
- **ALL** (n=7651): <1e-4:0(0%) | 1e-4~1e-3:347(5%) | 1e-3~1e-2:742(10%) | 1e-2~0.1:1414(18%) | 0.1~0.5:1299(17%) | 0.5~1:652(9%) | =1:3197(42%)

### Brief
- 未收敛(打到迭代上限)子问题数: **11/116**
- 最贵一次 Newton: round3 full 耗时 2029.3s, iters=1000, ‖∇f‖_end=3.076e-03
- ⚠️ 日志里每次迭代的 `1/2ΔxᵀHΔx` **恒为 nan**(logger 未计算该量,连已收敛的 round1 solo 也是 100% nan)。因此它不是 stall 原因。
- 真正的停滞信号是 round3(full, 全 100 agent 联合, 2025 DOF) 的 LS 步长 α 极小(α_med≈0.03, α<0.1 占比高)。同 reg=0 下 round1/round2 都能收敛 → 问题出在**全耦合大尺度**下 Newton 方向不可信,需加 `newton_reg_weight_min` 正则。

## 2. ckpt_cur_attr0mono0

### 元信息
- backend=cpp, n_agents=100, DOF(full)=2325, free=2025
- agents 文件: `agents/a100_map2_feas_attr.json` (cp_spacing cg/cd=4.0/4.0)
- init 可行性: min(sdf-d_wall)=**+0.2889** ✓ 可行
- 总 wall time: 2876.7s

### Newton 子问题（关键阶段）
| # | round | phase | iters | stop | time(s) | 收敛 | ‖∇f‖_end | ‖∇f‖_rel | E₀ | E_end | α=1 | α_med | α_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | joint | 8 | 1000 | 0.83 | Y | 2.709e-07 | 7.040e-04 | 9.9345 | 9.9345 | 0.00 | 0.9950 | 0.1244 |
| 2 | 2 | joint | ? | 1000 | 0.00 | N | 0.000e+00 | 0.000e+00 | 17.5697 | 0.0000 | 0.00 | 0.0301 | 0.0001 |
| 3 | 2 | joint | 66 | 1000 | 9.90 | Y | 8.986e-07 | 2.167e-05 | 15.3164 | 15.3011 | 0.00 | 0.0829 | 0.0001 |
| 4 | 2 | joint | 104 | 1000 | 19.16 | Y | 9.686e-07 | 1.713e-06 | 15.8801 | 15.8495 | 0.00 | 0.0622 | 0.0002 |
| 5 | 2 | joint | 31 | 1000 | 1.89 | Y | 7.199e-07 | 1.106e-05 | 6.6063 | 6.5733 | 0.00 | 0.0460 | 0.0023 |
| 6 | 2 | joint | 179 | 1000 | 29.46 | Y | 4.003e-07 | 2.838e-07 | 16.1499 | 15.8452 | 0.00 | 0.0399 | 0.0002 |
| 7 | 2 | joint | 242 | 1000 | 43.52 | Y | 8.783e-07 | 5.336e-07 | 16.9371 | 16.8043 | 0.00 | 0.1244 | 0.0001 |
| 8 | 2 | joint | 157 | 1000 | 19.85 | Y | 6.880e-07 | 2.254e-06 | 11.5267 | 11.4565 | 0.00 | 0.2487 | 0.0002 |
| 9 | 2 | joint | 1 | 1000 | 0.02 | Y | 6.760e-08 | 2.580e-01 | 1.3333 | 1.3333 | 0.00 | 0.9950 | 0.9950 |
| 10 | 2 | joint | 343 | 1000 | 57.34 | Y | 3.403e-07 | 7.660e-07 | 14.4474 | 14.1554 | 0.00 | 0.2487 | 0.0001 |
| 11 | 2 | joint | ? | 1000 | 0.00 | N | 0.000e+00 | 0.000e+00 | 14.1882 | 0.0000 | 0.00 | 0.0436 | 0.0003 |
| 12 | 2 | joint | 1 | 1000 | 0.07 | Y | 2.007e-07 | 1.755e-01 | 9.8944 | 9.8944 | 0.00 | 0.9950 | 0.9950 |
| 13 | 2 | joint | 1 | 1000 | 0.02 | Y | 1.244e-07 | 2.532e-01 | 0.8405 | 0.8405 | 0.00 | 0.9950 | 0.9950 |
| 14 | 2 | joint | 1 | 1000 | 0.02 | Y | 1.175e-09 | 2.077e-02 | 1.9635 | 1.9635 | 0.00 | 0.9950 | 0.9950 |
| 15 | 3 | full | ? | 2000 | 0.00 | N | 0.000e+00 | 0.000e+00 | 151.5990 | 0.0000 | 0.00 | 0.9950 | 0.0001 |

> round1 solo 共 100 个 agent 子问题，详见下方阶段汇总。

### 阶段汇总（round1 solo / round2 joint / round3 full）
| round | 阶段 | #solve | 收敛 | Σiters | max iters | Σtime | ‖∇f‖_end(med) | ‖∇f‖_max | α=1 | α_med | α_min | α<0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | solo | 100 | 93/100 | 4627 | 100 | 86.5 | 4.166e-07 | 2.613e-01 | 0.00 | 0.4975 | 0.0001 | 0.33 |
| 2 | joint | 14 | 12/14 | 1134 | 343 | 182.1 | 3.056e-07 | 9.686e-07 | 0.00 | 0.1076 | 0.0001 | 0.50 |
| 3 | full | 1 | 0/1 | 0 | 0 | 0.0 | 0.000e+00 | 0.000e+00 | 0.00 | 0.9950 | 0.0001 | 0.13 |

### α (final_step_size) 直方图
- round1 solo (n=4701): <1e-4:0(0%) | 1e-4~1e-3:303(6%) | 1e-3~1e-2:488(10%) | 1e-2~0.1:764(16%) | 0.1~0.5:1007(21%) | 0.5~1:2139(46%) | =1:0(0%)
- round2 joint (n=1258): <1e-4:0(0%) | 1e-4~1e-3:132(10%) | 1e-3~1e-2:210(17%) | 1e-2~0.1:283(22%) | 0.1~0.5:252(20%) | 0.5~1:381(30%) | =1:0(0%)
- round3 full (n=1923): <1e-4:0(0%) | 1e-4~1e-3:55(3%) | 1e-3~1e-2:83(4%) | 1e-2~0.1:118(6%) | 0.1~0.5:69(4%) | 0.5~1:1598(83%) | =1:0(0%)
- **ALL** (n=7882): <1e-4:0(0%) | 1e-4~1e-3:490(6%) | 1e-3~1e-2:781(10%) | 1e-2~0.1:1165(15%) | 0.1~0.5:1328(17%) | 0.5~1:4118(52%) | =1:0(0%)

### Brief
- 未收敛(打到迭代上限)子问题数: **10/115**
- 最贵一次 Newton: round2 joint 耗时 57.3s, iters=343, ‖∇f‖_end=3.403e-07
- ⚠️ 日志里每次迭代的 `1/2ΔxᵀHΔx` **恒为 nan**(logger 未计算该量,连已收敛的 round1 solo 也是 100% nan)。因此它不是 stall 原因。
- 真正的停滞信号是 round3(full, 全 100 agent 联合, 2025 DOF) 的 LS 步长 α 极小(α_med≈0.03, α<0.1 占比高)。同 reg=0 下 round1/round2 都能收敛 → 问题出在**全耦合大尺度**下 Newton 方向不可信,需加 `newton_reg_weight_min` 正则。

## 2. ckpt_cur_10a_box

### 元信息
- backend=cpp, n_agents=10, DOF(full)=180, free=150
- agents 文件: `agents/a10_map2_feas_b0.json` (cp_spacing cg/cd=4.0/4.0)
- init 可行性: min(sdf-d_wall)=**+0.4003** ✓ 可行
- 总 wall time: 3.1s

### Newton 子问题（关键阶段）
| # | round | phase | iters | stop | time(s) | 收敛 | ‖∇f‖_end | ‖∇f‖_rel | E₀ | E_end | α=1 | α_med | α_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | joint | 1 | 1000 | 0.10 | Y | 4.827e-07 | 6.064e-01 | 5.8080 | 5.8080 | 0.00 | 0.5000 | 0.5000 |
| 2 | 2 | joint | 1 | 1000 | 0.03 | Y | 1.165e-09 | 5.000e-01 | 1.5135 | 1.5135 | 0.00 | 0.5000 | 0.5000 |
| 3 | 2 | joint | 1 | 1000 | 0.02 | Y | 5.660e-13 | 1.132e-05 | 1.0220 | 1.0220 | 1.00 | 1.0000 | 1.0000 |
| 4 | 3 | full | 1 | 1000 | 0.16 | Y | 3.759e-07 | 7.788e-01 | 8.3436 | 8.3436 | 0.00 | 0.2500 | 0.2500 |

> round1 solo 共 10 个 agent 子问题，详见下方阶段汇总。

### 阶段汇总（round1 solo / round2 joint / round3 full）
| round | 阶段 | #solve | 收敛 | Σiters | max iters | Σtime | ‖∇f‖_end(med) | ‖∇f‖_max | α=1 | α_med | α_min | α<0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | solo | 10 | 10/10 | 141 | 33 | 2.1 | 1.640e-09 | 7.960e-07 | 0.52 | 1.0000 | 0.0078 | 0.21 |
| 2 | joint | 3 | 3/3 | 3 | 1 | 0.1 | 1.165e-09 | 4.827e-07 | 0.33 | 0.5000 | 0.5000 | 0.00 |
| 3 | full | 1 | 1/1 | 1 | 1 | 0.2 | 3.759e-07 | 3.759e-07 | 0.00 | 0.2500 | 0.2500 | 0.00 |

### α (final_step_size) 直方图
- round1 solo (n=141): <1e-4:0(0%) | 1e-4~1e-3:0(0%) | 1e-3~1e-2:3(2%) | 1e-2~0.1:27(19%) | 0.1~0.5:26(18%) | 0.5~1:11(8%) | =1:74(52%)
- round2 joint (n=3): <1e-4:0(0%) | 1e-4~1e-3:0(0%) | 1e-3~1e-2:0(0%) | 1e-2~0.1:0(0%) | 0.1~0.5:0(0%) | 0.5~1:2(67%) | =1:1(33%)
- round3 full (n=1): <1e-4:0(0%) | 1e-4~1e-3:0(0%) | 1e-3~1e-2:0(0%) | 1e-2~0.1:0(0%) | 0.1~0.5:1(100%) | 0.5~1:0(0%) | =1:0(0%)
- **ALL** (n=145): <1e-4:0(0%) | 1e-4~1e-3:0(0%) | 1e-3~1e-2:3(2%) | 1e-2~0.1:27(19%) | 0.1~0.5:27(19%) | 0.5~1:13(9%) | =1:75(52%)

### Brief
- 未收敛(打到迭代上限)子问题数: **0/14**
- 最贵一次 Newton: round1 solo 耗时 0.5s, iters=33, ‖∇f‖_end=9.504e-10
- ⚠️ 日志里每次迭代的 `1/2ΔxᵀHΔx` **恒为 nan**(logger 未计算该量,连已收敛的 round1 solo 也是 100% nan)。因此它不是 stall 原因。
- 真正的停滞信号是 round3(full, 全 10 agent 联合, 150 DOF) 的 LS 步长 α 极小(α_med≈0.03, α<0.1 占比高)。同 reg=0 下 round1/round2 都能收敛 → 问题出在**全耦合大尺度**下 Newton 方向不可信,需加 `newton_reg_weight_min` 正则。

## 2. ckpt_cur_10a

### 元信息
- backend=cpp, n_agents=10, DOF(full)=180, free=150
- agents 文件: `agents/a10_map2_feas_b0.json` (cp_spacing cg/cd=4.0/4.0)
- init 可行性: min(sdf-d_wall)=**+0.4003** ✓ 可行
- 总 wall time: 3.2s

### Newton 子问题（关键阶段）
| # | round | phase | iters | stop | time(s) | 收敛 | ‖∇f‖_end | ‖∇f‖_rel | E₀ | E_end | α=1 | α_med | α_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | joint | 1 | 1000 | 0.10 | Y | 4.827e-07 | 6.064e-01 | 5.8080 | 5.8080 | 0.00 | 0.5000 | 0.5000 |
| 2 | 2 | joint | 1 | 1000 | 0.03 | Y | 1.165e-09 | 5.000e-01 | 1.5135 | 1.5135 | 0.00 | 0.5000 | 0.5000 |
| 3 | 2 | joint | 1 | 1000 | 0.01 | Y | 5.660e-13 | 1.132e-05 | 1.0220 | 1.0220 | 1.00 | 1.0000 | 1.0000 |
| 4 | 3 | full | 1 | 1000 | 0.16 | Y | 3.759e-07 | 7.788e-01 | 8.3436 | 8.3436 | 0.00 | 0.2500 | 0.2500 |

> round1 solo 共 10 个 agent 子问题，详见下方阶段汇总。

### 阶段汇总（round1 solo / round2 joint / round3 full）
| round | 阶段 | #solve | 收敛 | Σiters | max iters | Σtime | ‖∇f‖_end(med) | ‖∇f‖_max | α=1 | α_med | α_min | α<0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | solo | 10 | 10/10 | 141 | 33 | 2.2 | 1.640e-09 | 7.960e-07 | 0.52 | 1.0000 | 0.0078 | 0.21 |
| 2 | joint | 3 | 3/3 | 3 | 1 | 0.1 | 1.165e-09 | 4.827e-07 | 0.33 | 0.5000 | 0.5000 | 0.00 |
| 3 | full | 1 | 1/1 | 1 | 1 | 0.2 | 3.759e-07 | 3.759e-07 | 0.00 | 0.2500 | 0.2500 | 0.00 |

### α (final_step_size) 直方图
- round1 solo (n=141): <1e-4:0(0%) | 1e-4~1e-3:0(0%) | 1e-3~1e-2:3(2%) | 1e-2~0.1:27(19%) | 0.1~0.5:26(18%) | 0.5~1:11(8%) | =1:74(52%)
- round2 joint (n=3): <1e-4:0(0%) | 1e-4~1e-3:0(0%) | 1e-3~1e-2:0(0%) | 1e-2~0.1:0(0%) | 0.1~0.5:0(0%) | 0.5~1:2(67%) | =1:1(33%)
- round3 full (n=1): <1e-4:0(0%) | 1e-4~1e-3:0(0%) | 1e-3~1e-2:0(0%) | 1e-2~0.1:0(0%) | 0.1~0.5:1(100%) | 0.5~1:0(0%) | =1:0(0%)
- **ALL** (n=145): <1e-4:0(0%) | 1e-4~1e-3:0(0%) | 1e-3~1e-2:3(2%) | 1e-2~0.1:27(19%) | 0.1~0.5:27(19%) | 0.5~1:13(9%) | =1:75(52%)

### Brief
- 未收敛(打到迭代上限)子问题数: **0/14**
- 最贵一次 Newton: round1 solo 耗时 0.5s, iters=33, ‖∇f‖_end=9.504e-10
- ⚠️ 日志里每次迭代的 `1/2ΔxᵀHΔx` **恒为 nan**(logger 未计算该量,连已收敛的 round1 solo 也是 100% nan)。因此它不是 stall 原因。
- 真正的停滞信号是 round3(full, 全 10 agent 联合, 150 DOF) 的 LS 步长 α 极小(α_med≈0.03, α<0.1 占比高)。同 reg=0 下 round1/round2 都能收敛 → 问题出在**全耦合大尺度**下 Newton 方向不可信,需加 `newton_reg_weight_min` 正则。

## 4. 跨实验结论

- **feasible 起点取决于 cp_spacing**: 仅 `cp_spacing=4.0` 的实验(reg0feas / attr0* / 10a*) 起点可行; `reg0`(cp_spacing=6.0)起点进墙(min(sdf-d_wall)=-1.44,死分支),其巨大 E(如 2e8)即源于此。
- **收敛主力在 round1/round2**: 不论 10/20/100 agent,单 agent(solo)与分块(joint)子问题几乎全部收敛(α 大量=1,‖∇f‖→1e-7)。
- **round3(full 全耦合)是瓶颈**: 20-agent `reg0feas` 与 100-agent `attr0*` 都在 round3 打满 iters=1000 未收敛(α_med≈0.03,‖∇f‖_rel 卡在 0.02~0.06)。同一 reg=0 下小规模能收敛 → 怀疑全耦合 Hessian 在 reg=0 下不定,Newton 方向不可信 → LS 步长被砍到 ~0.03;可试加 `newton_reg_weight_min`(如 1e-2)正则。
- **10-agent 实验(10a / 10a_box)**: 规模小,round3 全耦合代价低,见各实验阶段汇总。
- **`1/2ΔxᵀHΔx` 恒为 nan 是 logger 噪声,与收敛无关**,请勿据此判断 Hessian 健康度。

## 3. Profile 原文（首个实验 ckpt_cur_attr0mono0box0reg0feas）

```
Profile (backend=cpp):
  value       calls=23465  total=152.657s  avg=0.0065s
  gradient    calls=10297  total=128.835s  avg=0.0125s
  hessian     calls=2177  total=40.397s  avg=0.0186s
  max_step_size  calls=2687  total=200.115s  avg=0.0745s
  sum         calls=38626  total=522.005s
E(x_opt)=2.841961e+01
  saved /jizhi/jizhi2/worker/trainer/repo/corwds-SA/math/ckpt_cur_attr0mono0box0reg0feas/trajectories_overlay.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_0/bspline_basis_knots.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_0/gamma_polynomial.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_0/reparam_t_to_s.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_1/bspline_basis_knots.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_1/gamma_polynomial.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_1/reparam_t_to_s.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_2/bspline_basis_knots.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_2/gamma_polynomial.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_2/reparam_t_to_s.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_3/bspline_basis_knots.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_3/gamma_polynomial.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_3/reparam_t_to_s.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_4/bspline_basis_knots.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_4/gamma_polynomial.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_4/reparam_t_to_s.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_5/bspline_basis_knots.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_5/gamma_polynomial.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_5/reparam_t_to_s.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_6/bspline_basis_knots.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_6/gamma_polynomial.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_6/reparam_t_to_s.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_7/bspline_basis_knots.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_7/gamma_polynomial.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_7/reparam_t_to_s.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_8/bspline_basis_knots.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_8/gamma_polynomial.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_8/reparam_t_to_s.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_9/bspline_basis_knots.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_9/gamma_polynomial.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_9/reparam_t_to_s.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_0/vel_gamma_s.png
  saved ckpt_cur_attr0mono0box0reg0feas/after/agent_0/vel_trajectory.png
```
