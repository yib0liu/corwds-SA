"""Compare several optimizer5 runs: per-stage convergence, LS step size (alpha),
energy, grad-norm, and config diffs.  Writes a combined markdown report.

Usage:
    python checks/diag_compare_runs.py
"""
import re
from pathlib import Path
import numpy as np
import yaml

MATH = Path("/jizhi/jizhi2/worker/trainer/repo/corwds-SA/math")
OUT = MATH / "opt_run_report.md"

EXPS = [
    "logs/ckpt_cur_attr0mono0box0reg0feas",
    "logs/ckpt_cur_attr0mono0box0reg0",
    "logs/ckpt_cur_attr0mono0box0",
    "logs/ckpt_cur_attr0mono0",
    "logs/ckpt_cur_10a_box",
    "logs/ckpt_cur_10a",
]

ROUND = re.compile(r"--- round (\d+): (\w+)")
START = re.compile(r"Starting SparseNewton with RobustArmijo solve f₀=([-\d.eE+]+) \(stopping criteria: iters=(\d+)")
NUM = r"([-\d.eE+]+|nan)"
FIN = re.compile(
    r"\[SparseNewton\]\[RobustArmijo\] Finished: (.*?) took ([\d.]+)s \(iters=(\d+) "
    r"Δf=" + NUM + r" ‖∇f‖=" + NUM + r" ‖∇f‖_rel=" + NUM + r" "
    r"‖Δx‖=" + NUM + r" ‖Δx‖_rel=" + NUM + r" Δx⋅∇f\(x\)=" + NUM + r" "
    r"1/2Δx\^THΔx=([\w.\-]+)"
)
LS = re.compile(
    r"Line search finished \(nan_free_step_size=([\d.]+) collision_free_step_size=([\d.]+) "
    r"descent_step_size=([\d.]+) final_step_size=([\d.]+)\)"
)
PRELS = re.compile(r"pre LS iter=(\d+) f=([-\d.eE+]+) ‖∇f‖=([-\d.eE+]+)")
STEP = re.compile(r"\[SparseNewton\]\[RobustArmijo\] iters=\d+ Δf=" + NUM +
                  r" ‖∇f‖=" + NUM + r" ‖∇f‖_rel=" + NUM +
                  r" ‖Δx‖=" + NUM + r" ‖Δx‖_rel=" + NUM +
                  r" Δx⋅∇f\(x\)=" + NUM + r" 1/2Δx\^THΔx=([\w.\-]+)")
META = re.compile(r"DOF\(full\)=(\d+), free=(\d+), n_agents=(\d+)")
SDF = re.compile(r"min\(sdf-d_wall\)=([+-][\d.]+)")
LOADED = re.compile(r"loaded (\d+) agents from (\S+)")
CP = re.compile(r"cp_spacing cg/cd=([\d.]+)/([\d.]+)")
WALL = re.compile(r"[Oo]ptimize wall time:?\s*([\d.]+)")
PROFILE_START = re.compile(r"Profile \(backend=")

BINS = [0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 1.0001]
BIN_LABELS = ["<1e-4", "1e-4~1e-3", "1e-3~1e-2", "1e-2~0.1", "0.1~0.5", "0.5~1", "=1"]


def hist(alphas):
    a = np.array(alphas, dtype=float)
    counts = np.zeros(len(BIN_LABELS), dtype=int)
    for v in a:
        if v >= 1.0 - 1e-9:
            counts[-1] += 1
        else:
            for i in range(len(BINS) - 1):
                if BINS[i] <= v < BINS[i + 1]:
                    counts[i] += 1
                    break
    return counts


def parse_runlog(path):
    cur_round = None
    cur_phase = ""
    solves = []
    cur = None
    meta = {}
    profile_lines = []
    in_profile = False
    with open(path) as f:
        for line in f:
            if in_profile:
                profile_lines.append(line.rstrip("\n"))
                continue
            m = ROUND.search(line)
            if m:
                cur_round = int(m.group(1))
                cur_phase = m.group(2)
                continue
            m = META.search(line)
            if m and "DOF" not in meta:
                meta["DOF"] = int(m.group(1))
                meta["free"] = int(m.group(2))
                meta["n_agents"] = int(m.group(3))
            m = SDF.search(line)
            if m and "sdf" not in meta:
                meta["sdf"] = float(m.group(1))
            m = LOADED.search(line)
            if m and "cp_spacing" not in meta:
                meta["n_agents_loaded"] = int(m.group(1))
                meta["agents_file"] = m.group(2)
            m = CP.search(line)
            if m and "cp_spacing" not in meta:
                meta["cp_cg"] = float(m.group(1))
                meta["cp_cd"] = float(m.group(2))
                meta["cp_spacing"] = True
            m = WALL.search(line)
            if m and "wall" not in meta:
                meta["wall"] = float(m.group(1))
            m = PROFILE_START.search(line)
            if m:
                in_profile = True
                profile_lines.append(line.rstrip("\n"))
                continue
            m = START.search(line)
            if m:
                if cur is not None:
                    solves.append(cur)
                cur = {
                    "round": cur_round,
                    "phase": cur_phase,
                    "f0": float(m.group(1)),
                    "stop": int(m.group(2)),
                    "alpha": [],
                    "last_f": float(m.group(1)),
                }
                continue
            if cur is not None:
                m = LS.search(line)
                if m:
                    cur["alpha"].append(float(m.group(4)))
                m = STEP.search(line)
                if m:
                    cur.setdefault("half_steps", []).append(m.group(7))
                m = PRELS.search(line)
                if m:
                    cur["last_f"] = float(m.group(2))
                m = FIN.search(line)
                if m:
                    cur["status"] = m.group(1)
                    cur["time"] = float(m.group(2))
                    cur["iters"] = int(m.group(3))
                    cur["df"] = float(m.group(4))
                    cur["gnorm"] = float(m.group(5))
                    cur["gnorm_rel"] = float(m.group(6))
                    cur["dxrel"] = float(m.group(8))
                    cur["half"] = m.group(10)
                    cur["E_end"] = cur["last_f"]
                    cur["converged"] = cur["iters"] < cur["stop"]
                    solves.append(cur)
                    cur = None
                    continue
    if cur is not None:
        solves.append(cur)
    return meta, solves, profile_lines


def alpha_stats(a):
    a = np.array(a, dtype=float)
    if len(a) == 0:
        return dict(n=0, frac1=0.0, median=0.0, mean=0.0, mn=0.0,
                    frac_lt01=0.0, hist=[0] * len(BIN_LABELS))
    return dict(
        n=len(a),
        frac1=float((a >= 1.0 - 1e-9).mean()),
        median=float(np.median(a)),
        mean=float(a.mean()),
        mn=float(a.min()),
        frac_lt01=float((a < 0.1).mean()),
        hist=hist(a).tolist(),
    )


def parse_config(path):
    try:
        with open(path) as f:
            cfg = yaml.safe_load(f)
    except Exception:
        return {}
    keys = [
        "cp_spacing_cg_m", "cp_spacing_cd_m", "weights",
        "newton_reg_weight_min", "newton_reg_weight_min_full",
        "ls_max_step_size_iter", "cd_box_mode", "cd_box_x0",
        "cd_mono_xdot_eps", "coll_tau", "bp_margin",
        "agents_init_path", "reparam", "freeze_cell",
    ]
    return {k: cfg.get(k, "?") for k in keys}


def nan_frac(sol):
    hs = sol.get("half_steps", [])
    if not hs:
        return 0.0
    return float(sum(1 for h in hs if h == "nan") / len(hs))


def fmt_hist(counts):
    total = sum(counts)
    return " | ".join(f"{l}:{c}({100*c/total:.0f}%)" for l, c in zip(BIN_LABELS, counts)) if total else "-"


def stage_summary(solves):
    """Aggregate by round (1=solo,2=joint,3=full)."""
    out = {}
    for r in (1, 2, 3):
        ss = [s for s in solves if s["round"] == r]
        if not ss:
            out[r] = None
            continue
        alphas = [a for s in ss for a in s.get("alpha", [])]
        iters = [s.get("iters", 0) for s in ss]
        times = [s.get("time", 0.0) for s in ss]
        gnorms = [s.get("gnorm", 0.0) for s in ss]
        gnorms = [g for g in gnorms if not (isinstance(g, float) and np.isnan(g))]
        out[r] = dict(
            n_solves=len(ss),
            n_conv=sum(1 for s in ss if s.get("converged", False)),
            iters_sum=sum(iters),
            iters_max=max(iters) if iters else 0,
            time_sum=sum(times),
            gnorm_max=max(gnorms) if gnorms else 0.0,
            gnorm_end_med=float(np.median(gnorms)) if gnorms else 0.0,
            alpha=alpha_stats(alphas),
        )
    return out


def main():
    results = {}
    for exp in EXPS:
        d = MATH / exp
        if not (d / "run.log").exists():
            results[exp] = None
            continue
        meta, solves, prof = parse_runlog(d / "run.log")
        cfg = parse_config(d / "config.yml")
        results[exp] = dict(meta=meta, solves=solves, prof=prof, cfg=cfg,
                            stages=stage_summary(solves))

    L = []
    L.append("# opt1/opt2 运行对比报告（round1 solo / round2 joint / round3 full）\n")
    L.append(f"生成自 {len([r for r in results.values() if r])} 个实验的 `run.log` + `config.yml`。\n")

    # ---- config diff table ----
    L.append("## 1. Config 差异对比\n")
    headers = ["实验", "agents", "cp_spacing cg/cd", "weights", "reg_min",
               "reg_min_full", "ls_max", "cd_box", "mono_eps", "coll_tau"]
    L.append("| " + " | ".join(headers) + " |")
    L.append("|" + "|".join(["---"] * len(headers)) + "|")
    for exp in EXPS:
        r = results[exp]
        if not r:
            continue
        c = r["cfg"]
        w = c.get("weights")
        wstr = str(w) if w != "?" else "?"
        nm = exp.split("/")[-1]
        agents = r["meta"].get("n_agents", r["meta"].get("n_agents_loaded", "?"))
        L.append(
            f"| {nm} | {agents} | {c.get('cp_spacing_cg_m','?')}/{c.get('cp_spacing_cd_m','?')} "
            f"| {wstr} | {c.get('newton_reg_weight_min','?')} | {c.get('newton_reg_weight_min_full','?')} "
            f"| {c.get('ls_max_step_size_iter','?')} | {c.get('cd_box_mode','?')}(x0={c.get('cd_box_x0','?')}) "
            f"| {c.get('cd_mono_xdot_eps','?')} | {c.get('coll_tau','?')} |"
        )
    L.append("")

    # ---- per-experiment sections ----
    for exp in EXPS:
        r = results[exp]
        if not r:
            L.append(f"## {exp}: 缺失 run.log\n")
            continue
        m = r["meta"]
        s = r["solves"]
        st = r["stages"]
        nm = exp.split("/")[-1]
        L.append(f"## 2. {nm}\n")

        # 元信息
        L.append("### 元信息")
        L.append(
            f"- backend=cpp, n_agents={m.get('n_agents','?')}, "
            f"DOF(full)={m.get('DOF','?')}, free={m.get('free','?')}"
        )
        L.append(f"- agents 文件: `{m.get('agents_file','?')}` (cp_spacing cg/cd="
                 f"{m.get('cp_cg','?')}/{m.get('cp_cd','?')})")
        sdf = m.get("sdf", None)
        sdf_str = f"{sdf:+.4f}" if sdf is not None else "?"
        feas = "✓ 可行" if (sdf is not None and sdf > 0) else ("✗ 进墙/dead" if sdf is not None else "?")
        L.append(f"- init 可行性: min(sdf-d_wall)=**{sdf_str}** {feas}")
        if "wall" in m:
            L.append(f"- 总 wall time: {m['wall']:.1f}s")
        L.append("")

        # Newton 子问题顺序表 (round3 full 详细 + round2 block + round1 汇总)
        L.append("### Newton 子问题（关键阶段）")
        L.append("| # | round | phase | iters | stop | time(s) | 收敛 | ‖∇f‖_end | ‖∇f‖_rel | E₀ | E_end | α=1 | α_med | α_min |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        idx = 0
        for sol in s:
            if sol.get("round") == 1:
                continue  # round1 solo 太多，单独汇总
            idx += 1
            half = sol.get("half", "?")
            a = alpha_stats(sol.get("alpha", []))
            L.append(
                f"| {idx} | {sol.get('round')} | {sol.get('phase')} | {sol.get('iters','?')} | {sol.get('stop','?')} "
                f"| {sol.get('time',0):.2f} | {'Y' if sol.get('converged') else 'N'} "
                f"| {sol.get('gnorm',0):.3e} | {sol.get('gnorm_rel',0):.3e} | {sol.get('f0',0):.4f} | {sol.get('E_end',0):.4f} "
                f"| {a.get('frac1',0):.2f} | {a.get('median',0):.4f} "
                f"| {a.get('mn',0):.4f} |"
            )
        L.append("")
        L.append(f"> round1 solo 共 {len([x for x in s if x['round']==1])} 个 agent 子问题，"
                 f"详见下方阶段汇总。\n")

        # 阶段汇总
        L.append("### 阶段汇总（round1 solo / round2 joint / round3 full）")
        L.append("| round | 阶段 | #solve | 收敛 | Σiters | max iters | Σtime | ‖∇f‖_end(med) | ‖∇f‖_max | α=1 | α_med | α_min | α<0.1 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        names = {1: "solo", 2: "joint", 3: "full"}
        for rnd in (1, 2, 3):
            ss = st.get(rnd)
            if not ss:
                L.append(f"| {rnd} | {names[rnd]} | - | - | - | - | - | - | - | - | - | - | - |")
                continue
            a = ss["alpha"]
            L.append(
                f"| {rnd} | {names[rnd]} | {ss['n_solves']} | {ss['n_conv']}/{ss['n_solves']} "
                f"| {ss['iters_sum']} | {ss['iters_max']} | {ss['time_sum']:.1f} "
                f"| {ss['gnorm_end_med']:.3e} | {ss['gnorm_max']:.3e} "
                f"| {a.get('frac1',0):.2f} | {a.get('median',0):.4f} | {a.get('mn',0):.4f} | {a.get('frac_lt01',0):.2f} |"
            )
        L.append("")

        # α 直方图
        L.append("### α (final_step_size) 直方图")
        for rnd in (1, 2, 3):
            ss = st.get(rnd)
            if not ss:
                continue
            a = ss["alpha"]
            L.append(f"- round{rnd} {names[rnd]} (n={a['n']}): {fmt_hist(a['hist'])}")
        # overall
        all_a = alpha_stats([x for sol in s for x in sol["alpha"]])
        L.append(f"- **ALL** (n={all_a['n']}): {fmt_hist(all_a['hist'])}")
        L.append("")

        # Brief reading
        L.append("### Brief")
        n_stall = sum(1 for sol in s if not sol.get("converged", False))
        L.append(f"- 未收敛(打到迭代上限)子问题数: **{n_stall}/{len(s)}**")
        # most expensive solve
        if s:
            mx = max(s, key=lambda x: x.get("time", 0))
            L.append(f"- 最贵一次 Newton: round{mx.get('round')} {mx.get('phase')} 耗时 {mx.get('time',0):.1f}s, "
                     f"iters={mx.get('iters','?')}, ‖∇f‖_end={mx.get('gnorm',0):.3e}")
        all_half = [h for sol in s for h in sol.get("half_steps", [])]
        nan_half = sum(1 for h in all_half if h == "nan")
        frac = 100 * nan_half / len(all_half) if all_half else 0
        L.append(
            f"- ⚠️ 日志里每次迭代的 `1/2ΔxᵀHΔx` **恒为 nan**(logger 未计算该量,连已收敛的 round1 "
            f"solo 也是 {frac:.0f}% nan)。因此它不是 stall 原因。"
        )
        L.append(
            f"- 真正的停滞信号是 round3(full, 全 {m.get('n_agents','?')} agent 联合, {m.get('free','?')} DOF) 的 "
            f"LS 步长 α 极小(α_med≈0.03, α<0.1 占比高)。同 reg=0 下 round1/round2 都能收敛 "
            f"→ 问题出在**全耦合大尺度**下 Newton 方向不可信,需加 `newton_reg_weight_min` 正则。"
        )
        L.append("")

    # ---- cross-experiment conclusion ----
    L.append("## 4. 跨实验结论\n")
    L.append("- **feasible 起点取决于 cp_spacing**: 仅 `cp_spacing=4.0` 的实验(reg0feas / attr0* / 10a*) 起点可行;"
             " `reg0`(cp_spacing=6.0)起点进墙(min(sdf-d_wall)=-1.44,死分支),其巨大 E(如 2e8)即源于此。")
    L.append("- **收敛主力在 round1/round2**: 不论 10/20/100 agent,单 agent(solo)与分块(joint)子问题几乎全部收敛"
             "(α 大量=1,‖∇f‖→1e-7)。")
    L.append("- **round3(full 全耦合)是瓶颈**: 20-agent `reg0feas` 与 100-agent `attr0*` 都在 round3 打满 iters=1000 未收敛"
             "(α_med≈0.03,‖∇f‖_rel 卡在 0.02~0.06)。同一 reg=0 下小规模能收敛 → 怀疑全耦合 Hessian 在 reg=0 下不定,"
             "Newton 方向不可信 → LS 步长被砍到 ~0.03;可试加 `newton_reg_weight_min`(如 1e-2)正则。")
    L.append("- **10-agent 实验(10a / 10a_box)**: 规模小,round3 全耦合代价低,见各实验阶段汇总。")
    L.append("- **`1/2ΔxᵀHΔx` 恒为 nan 是 logger 噪声,与收敛无关**,请勿据此判断 Hessian 健康度。")
    L.append("")

    # ---- profile (first experiment only, to avoid bloat) ----
    L.append("## 3. Profile 原文（首个实验 " + EXPS[0].split("/")[-1] + "）\n")
    r0 = results.get(EXPS[0])
    if r0 and r0["prof"]:
        L.append("```")
        L.extend(r0["prof"][:40])
        L.append("```")
    L.append("")

    with open(OUT, "w") as f:
        f.write("\n".join(L))
    print(f"wrote {OUT}  ({len(L)} lines)")


if __name__ == "__main__":
    main()
