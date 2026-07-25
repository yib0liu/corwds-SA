# Prompt: 生成 opt1 / opt2 运行报告

把下面整段复制发给 AI（按需改路径）。报告会写到 log 目录下的 `opt2_run_report.md`（或你指定的文件名）。

---

请根据下面的 run.log 生成一份多阶段优化分析报告，并**写入该 log 同目录**下的 `opt2_run_report.md`（若是纯联合优化则写 `opt1_run_report.md`）。

## 输入

- 主 log（必填）: `<PATH>/run.log`
- 同目录 `config.yml`（若有则读 coll_tau / coll_bp_margin / opt2_outer / weights）
- 同目录 `opt2_summary.json`（若有可交叉核对 E / iters）
- 可选对照联合优化: `<PATH_OPT1>/run.log`（有则做 opt1 vs opt2 对比表）

## 报告必须包含

1. **元信息**：wall time、E(x0)、E(x_opt)、backend、n_agents、free DOF、schedule 一行、`coll_bp_margin` → thresh=`coll_tau+margin`

2. **Broadphase 表**（从 log 里所有 `[coll_bp …]` 解析）  
   每行：tag / thresh / edges / groups / multi / ms / `multi-groups` 列表  
   重点标出：init → after_solo 是否从小块并成近全图大块

3. **Newton 子问题顺序表**（按时间顺序，每个 `Starting SparseNewton` / `[outer…/solo|group…]` 一块）  
   列：#、phase 名、free DOF、iters、time、是否收敛（最终 ‖∇f‖ < grad_norm_tol，默认 1e-6）、最终 ‖∇f‖、α=1 比例、α median、α mean、α min、E_end  
   其中 **α = line search 的 `final_step_size`**（每个 Newton iter 一次）

4. **阶段汇总**：o1_solo / o1_group / o2_solo / o2_group / … / ALL  
   iters、time、α=1、α med、α mean、α min、α<0.1 比例

5. **若有 OPT1**：对比表（iters / wall / α 统计 / E_opt）+ wall 比与 iter 比

6. **α 直方图**：OPT2 all / solos only / groups only（+ OPT1 若有）分箱：`<1e-4, 1e-4~1e-3, 1e-3~1e-2, 1e-2~0.1, 0.1~0.5, 0.5~1, =1`

7. **Profile 原文**（log 末尾 `Profile (backend=…)` 块）

8. **Brief reading**（几条子弹）：  
   - after_solo 分块是否健康  
   - 最贵的一次 Newton 是谁  
   - 未收敛子问题个数  
   - 相对联合优化该怎么读（α 被 solo 拉高 ≠ 墙钟更快）

## 解析线索（log 里怎么找）

- Broadphase: `[coll_bp TAG] mode=… thresh=… edges=… groups=… (multi=…) …` 下一行 `multi-groups (≤…): [[…], …]`
- 子问题头: `[outerK/solo/agentI] free=… E=…` 或 `[outerK/groupJ[…]] …`
- 子问题尾: `Finished: … took Xs (iters=N … ‖∇f‖=…)` 以及 `[outer… ] done iters=N E=…`
- 步长: `final_step_size=…`（RobustArmijo line search 结束行）
- 墙钟: `Optimize wall time: …`
- 能量: `E(x0)=…` / `E(x_opt)=…`

## 风格

- Markdown 表格为主，简洁，中文 brief 即可
- 不要重述无关 timing 噪声；数字用科学计数或 3–4 位有效数字
- 若 log 缺某段（例如没跑 opt1），表格里注明缺失，不要编造

---
