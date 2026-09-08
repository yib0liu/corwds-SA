"""Analyze three SparseNewton solves (A / B / C) and emit an MD report + plots.

Parses each `run.log` into per-subproblem (round, label, f0, per-iteration E/‖∇f‖,
line-search `final_step_size` α, and backtracking `ls it:` count), then aggregates
per *stage* (round 1 solo / round 2 joint-block / round 3 full) and per run.

  python checks/analyze_three_runs.py

Outputs:
  <OUT>/three_runs_conv.png     energy + gradnorm vs cumulative iter (3 runs)   [reuses viz_three_runs]
  <OUT>/three_runs_steps.png    α (line-search step size) vs cumulative iter
  <OUT>/alpha_hist.png          α-histogram per run (binned)
  <OUT>/stage_summary.png       grouped bars: newton-iters & α=1 ratio per stage
  <MATH>/three_runs_report.md   the written report
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MATH_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MATH_DIR))

OUT = Path("/apdcephfs_cq11/share_4502729/yiboliu/result")
OUT.mkdir(parents=True, exist_ok=True)

# (key, run.log dir, label, color)
RUNS = [
    ("A", MATH_DIR / "logs" / "ckpt_cur_attr0", "A attr0 (killed @r3)", "tab:red"),
    ("B", MATH_DIR / "logs" / "ckpt_cur_attr0mono0", "B attr0mono0 box=1", "tab:blue"),
    ("C", MATH_DIR / "ckpt_cur_attr0mono0box0", "C attr0mono0 box=0", "tab:green"),
    ("D", MATH_DIR / "ckpt_cur_attr0mono0box0reg0", "D reg0 (20agt/273DOF)", "tab:orange"),
]

STAGE_NAME = {1: "solo (r1)", 2: "joint/blk (r2)", 3: "full (r3)"}

# regexes
_ROUND_RE = re.compile(r"^--- round (\d)")
_SUB_HDR_RE = re.compile(r"^\s*\[(solo|blk|full)(\w*)\](?!\s+done)(?:\s+agents=.*?free=(\d+))?")
_START_RE = re.compile(
    r"^Starting SparseNewton with RobustArmijo solve f₀=([\d.eE+-]+)"
    r"\s*\(stopping criteria: iters=(\d+)"
)
_PRE_RE = re.compile(
    r"\[SparseNewton\]\[RobustArmijo\]\s+pre LS iter=(\d+)\s+f=([\d.eE+-]+)\s*‖∇f‖=([\d.eE+-]+)"
)
_LSF_RE = re.compile(r"Line search finished \(.*?final_step_size=([\d.eE+-]+)\)")
_LSIT_RE = re.compile(r"ls it:\s*(\d+)")
_DONE_RE = re.compile(
    r"\[(solo|blk|full)(\w*)\] done it=(\d+)\s+‖∇‖=([\d.eE+-]+)"
    r"(?:\s+t=([\d.]+)s)?(?:\s+chunks=\d+)?(?:\s+stop=(\w+))?"
    r"(?:\s+E=([\d.eE+-]+))?"
)
_WALL_RE = re.compile(r"Optimize wall time:\s*([\d.]+)s")
_E0_RE = re.compile(r"free DOF=(\d+),\s*E\(x0\)=([\d.eE+-]+)\s*‖∇E‖=([\d.eE+-]+)")
_EP_RE = re.compile(r"E\(x_opt\)=([\d.eE+-]+)")


def parse_log(path: Path):
    """Return dict with meta + list of subproblem records."""
    meta = {"wall": None, "free_dof": None, "E0": None, "gnorm0": None, "Eopt": None}
    subs = []
    cur_round = 0
    cur = None
    pending_label = None
    pending_free = None

    def close(sub):
        if sub is None:
            return
        # drop the leading None (iter-0 has no preceding step) for stats
        sub["alphas"] = [x for x in sub["alphas_iter"] if x is not None]
        if sub["Es"]:
            sub["E_start"] = sub["Es"][0]
            sub["E_end"] = sub["Es"][-1]
            sub["g_start"] = sub["gs"][0]
            sub["g_end"] = sub["gs"][-1]
        subs.append(sub)

    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _ROUND_RE.match(line)
            if m:
                cur_round = int(m.group(1))
                continue
            m = _E0_RE.search(line)
            if m:
                meta["free_dof"] = int(m.group(1))
                meta["E0"] = float(m.group(2))
                meta["gnorm0"] = float(m.group(3))
                continue
            m = _WALL_RE.search(line)
            if m:
                meta["wall"] = float(m.group(1))
                continue
            m = _EP_RE.search(line)
            if m:
                meta["Eopt"] = float(m.group(1))
                continue
            m = _SUB_HDR_RE.match(line)
            if m:
                pending_label = f"{m.group(1)}{m.group(2)}"
                pending_free = int(m.group(3)) if m.group(3) else None
                continue
            m = _START_RE.match(line)
            if m:
                close(cur)
                cur = {
                    "round": cur_round,
                    "label": pending_label or f"?r{cur_round}",
                    "free": pending_free,
                    "f0": float(m.group(1)),
                    "max_iters": int(m.group(2)),
                    "Es": [], "gs": [], "alphas_iter": [], "n_lsit": 0,
                    "done": None,
                }
                pending_label = None
                pending_free = None
                cur_pending_alpha = None
                continue
            m = _PRE_RE.search(line)
            if m and cur is not None:
                cur["Es"].append(float(m.group(2)))
                cur["gs"].append(float(m.group(3)))
                # the step that produced this state == the LS finish since the
                # previous `pre LS` (None for iter 0, which had no prior step).
                cur["alphas_iter"].append(cur_pending_alpha)
                cur_pending_alpha = None
                continue
            m = _LSF_RE.search(line)
            if m and cur is not None:
                cur_pending_alpha = float(m.group(1))
                continue
            m = _LSIT_RE.search(line)
            if m and cur is not None:
                cur["n_lsit"] += 1
                continue
            m = _DONE_RE.search(line)
            if m and cur is not None:
                cur["done"] = {
                    "it": int(m.group(3)),
                    "gnorm": float(m.group(4)),
                    "t": float(m.group(5)) if m.group(5) else None,
                    "stop": m.group(6),
                    "E": float(m.group(7)) if m.group(7) else None,
                }
                continue
    close(cur)
    return {"meta": meta, "subs": subs}


def agg_alpha(alphas):
    if not alphas:
        return {}
    a = np.array(alphas)
    return {
        "n": int(len(a)),
        "a1": float(np.mean(np.isclose(a, 1.0))),
        "med": float(np.median(a)),
        "mean": float(a.mean()),
        "min": float(a.min()),
        "p90": float(np.percentile(a, 90)),
    }


def stage_table(rec):
    """Aggregate subproblems by round (stage)."""
    stages = {}
    for s in rec["subs"]:
        r = s["round"]
        st = stages.setdefault(r, {"subs": [], "Es0": [], "Es1": [], "gs1": [],
                                   "newton": 0, "lsit": 0, "alphas": [], "t": 0.0, "maxcap": []})
        st["subs"].append(s)
        st["newton"] += len(s["Es"])
        st["lsit"] += s["n_lsit"]
        st["alphas"].extend(s["alphas"])
        st["maxcap"].append(s["max_iters"])
        if s["Es"]:
            st["Es0"].append(s["Es"][0])
            st["Es1"].append(s["Es"][-1])
            st["gs1"].append(s["gs"][-1])
        if s["done"] and s["done"]["t"] is not None:
            st["t"] += s["done"]["t"]
    out = {}
    for r, st in sorted(stages.items()):
        out[r] = {
            "n_sub": len(st["subs"]),
            "newton": st["newton"],
            "lsit": st["lsit"],
            "E_start": float(sum(st["Es0"])) if st["Es0"] else None,
            "E_end": float(sum(st["Es1"])) if st["Es1"] else None,
            "g_end": float(np.mean(st["gs1"])) if st["gs1"] else None,
            "t": st["t"],
            "alpha": agg_alpha(st["alphas"]),
        }
    return out


# ----------------------------------------------------------------------------
# cumulative series for plots
# ----------------------------------------------------------------------------
def cum_series(rec):
    ci, E, g, a, stage = [], [], [], [], []
    off = 0
    bounds = []
    for s in rec["subs"]:
        if not s["Es"]:
            continue
        n = len(s["Es"])
        for i in range(n):
            ci.append(off + i)
            E.append(s["Es"][i])
            g.append(s["gs"][i])
            av = s["alphas_iter"][i]
            if av is not None:
                a.append(av)
                # align α to the iteration index it produced (off+i)
                stage.append(s["round"])
            else:
                # iter 0 has no step; still record stage via a parallel list
                stage.append(s["round"])
        # keep α array aligned with its own index list below
        off += n
        bounds.append(off)
    # `a` only contains non-None steps; build a masked ci for plotting α
    ci_a, a_a, stage_a = [], [], []
    ai = 0
    for s in rec["subs"]:
        if not s["Es"]:
            continue
        for i in range(len(s["Es"])):
            av = s["alphas_iter"][i]
            if av is not None:
                ci_a.append(ai)
                a_a.append(av)
                stage_a.append(s["round"])
            ai += 1
    return (np.array(ci), np.array(E), np.array(g),
            np.array(ci_a), np.array(a_a), np.array(stage_a), bounds)


def fmt(x, p=3):
    if x is None:
        return "—"
    if isinstance(x, float) and (x == 0 or abs(x) >= 1e-3 and abs(x) < 1e4):
        return f"{x:.{p}g}"
    return f"{x:.3e}"


def main():
    data = {}
    for key, d, label, color in RUNS:
        rec = parse_log(d / "run.log")
        data[key] = {"rec": rec, "label": label, "color": color,
                     "stages": stage_table(rec),
                     "cum": cum_series(rec)}

    # ---- plots -------------------------------------------------------------
    # 1) energy + gradnorm vs cumulative iter (reuse style)
    fig, (ax_e, ax_g) = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    for key, d, label, color in RUNS:
        ci, E, g, ci_a, a, stage, bounds = data[key]["cum"]
        if not len(ci):
            continue
        ax_e.plot(ci, E, color=color, lw=0.8, label=f"{label} (n={len(ci)})")
        ax_g.plot(ci, g, color=color, lw=0.8, label=label)
        for b in bounds[:-1]:
            ax_e.axvline(b, color=color, ls=":", lw=0.6, alpha=0.5)
            ax_g.axvline(b, color=color, ls=":", lw=0.6, alpha=0.5)
    ax_e.set_yscale("log"); ax_g.set_yscale("log")
    ax_e.set_ylabel("energy f"); ax_g.set_ylabel(r"$\|\nabla f\|$")
    ax_g.set_xlabel("cumulative Newton iteration (solo→blk→full)")
    ax_e.set_title("energy vs iteration"); ax_g.set_title("gradient norm vs iteration")
    ax_e.grid(True, alpha=0.3); ax_g.grid(True, alpha=0.3)
    ax_e.legend(fontsize=8, loc="upper right"); ax_g.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "three_runs_conv.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2) alpha (step size) vs cumulative iter
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for key, d, label, color in RUNS:
        ci, E, g, ci_a, a, stage, bounds = data[key]["cum"]
        if not len(ci_a):
            continue
        ax.plot(ci_a, a, color=color, lw=0.5, label=label, alpha=0.85)
        for b in bounds[:-1]:
            ax.axvline(b, color=color, ls=":", lw=0.6, alpha=0.5)
    ax.set_yscale("log")
    ax.axhline(1.0, color="k", ls="--", lw=0.7, alpha=0.6)
    ax.set_ylabel("α = final_step_size (log)")
    ax.set_xlabel("cumulative Newton iteration")
    ax.set_title("line-search step size vs iteration (dashed = full step α=1)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "three_runs_steps.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 3) alpha histogram per run (binned)
    bins = [0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0 - 1e-9, 1.0 + 1e-9]
    labels = ["<1e-4", "1e-4–1e-3", "1e-3–1e-2", "1e-2–0.1", "0.1–0.5", "0.5–1", "=1"]
    nb = len(labels)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, (key, d, label, color) in zip(axes, RUNS):
        _, _, _, _, a, _, _ = data[key]["cum"]
        if not len(a):
            ax.set_title(f"{label}\n(no data)"); continue
        cnt = np.histogram(a, bins=bins)[0]
        ax.bar(range(nb), cnt, color=color, alpha=0.8)
        ax.set_xticks(range(nb)); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax.set_title(f"{label}\nα=1 ratio={data[key]['stages'][3]['alpha'].get('a1', float('nan')):.2f}" if 3 in data[key]["stages"] else label)
        ax.set_ylabel("Newton iters")
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("α (line-search step size) histogram — binned")
    fig.tight_layout(); fig.savefig(OUT / "alpha_hist.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 4) stage summary bars
    stages = [1, 2, 3]
    x = np.arange(len(stages)); w = 0.25
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
    for i, (key, d, label, color) in enumerate(RUNS):
        st = data[key]["stages"]
        nits = [st.get(r, {}).get("newton", 0) for r in stages]
        a1 = [st.get(r, {}).get("alpha", {}).get("a1", np.nan) for r in stages]
        ax1.bar(x + (i - 1) * w, nits, w, color=color, label=label)
        ax2.bar(x + (i - 1) * w, a1, w, color=color, label=label)
    ax1.set_yscale("log"); ax1.set_xticks(x); ax1.set_xticklabels([STAGE_NAME[r] for r in stages])
    ax1.set_ylabel("Newton iters (log)"); ax1.set_title("newton iterations per stage")
    ax1.grid(True, axis="y", alpha=0.3); ax1.legend(fontsize=8)
    ax2.set_xticks(x); ax2.set_xticklabels([STAGE_NAME[r] for r in stages])
    ax2.set_ylabel("α=1 fraction"); ax2.set_title("full-step (α=1) fraction per stage")
    ax2.grid(True, axis="y", alpha=0.3); ax2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "stage_summary.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- report ------------------------------------------------------------
    md = []
    md.append("# 四实验 Newton 求解对比报告 (A / B / C / D)\n")
    md.append("> 来源: `run.log` 解析 (polysolve `SparseNewton[RobustArmijo]`)。\n")
    md.append("> 阶段 = round:**r1 solo**(单 agent 子问题) → **r2 joint/blk**(分块联合, outsiders 冻结) → **r3 full**(全局 Newton)。\n")
    md.append("> α = 每次 Newton 迭代 line-search 的 `final_step_size`(=1 表示接受了完整 Newton 步,无需回溯)。`ls it:` 为回溯步数(>0 表示做了 Armijo 收缩)。\n")
    md.append("> ⚠️ **尺度不一致**:A/B/C 是 **100 agent / 2025 DOF**、能量 ~1e2;**D 是 20 agent / 273 DOF、能量 ~2e8**(不同问题规模 + 不同损失缩放)。所以 **wall 时间、E 绝对值不能直接横向比**;只有\"收敛行为 / α 形态 / ‖∇‖ 轨迹形状\"可定性比较。D 的\"快\"来自规模小,不是来自 reg=0。\n")

    md.append("## 1. 元信息\n")
    md.append("| run | 配置 | wall | E(x0) | E(x_opt) | free DOF | #solo | #blk | #full |")
    md.append("|-----|------|------|--------|-----------|----------|-------|------|-------|")
    for key, d, label, color in RUNS:
        rec = data[key]["rec"]; st = data[key]["stages"]; m = rec["meta"]
        md.append(f"| {key} | {label} | {fmt(m['wall'],1)}s | {fmt(m['E0'])} | {fmt(m['Eopt'])} | "
                  f"{m['free_dof']} | {st.get(1,{}).get('n_sub',0)} | {st.get(2,{}).get('n_sub',0)} | "
                  f"{st.get(3,{}).get('n_sub',0) or '—(killed)'} |")
    md.append("")
    md.append("- A 在 r3 full 中途被 kill,无 `Optimize wall time`、无 `E(x_opt)`、无 full `done`。")
    md.append("- 三轮 max-iter 上限不同:A r3=4000 / B r3=2000 / C,D r3=1000(见各 `Starting SparseNewton` 的 `iters=` 上限)。\n")
    md.append("- **D 是 20 agent / 273 DOF**(非 100/2025),故 wall 仅 ~528s 是规模效应,非 reg 之过。D 的 `reg_weight_min=0`(无 Hessian 正则):r2/r3 的 α **全程塌到最小步长地板 9.537e-07**(median=mean=min),即每步都被 line-search 拒到地板、几乎不动 → E 仅 2.07e8→2.00e8、‖∇‖ 0.96→0.32,打满 1000 it 仍未收敛(见 §7)。\n")

    md.append("## 2. 各阶段汇总表\n")
    md.append("| run | stage | #sub | Newton it | LS回溯it | α=1 frac | α med | α mean | α min | E_start(Σ) | E_end(Σ) | ‖∇‖_end | time(s) |")
    md.append("|-----|-------|------|-----------|----------|----------|-------|--------|-------|-----------|----------|----------|---------|")
    for key, d, label, color in RUNS:
        st = data[key]["stages"]
        for r in (1, 2, 3):
            if r not in st:
                md.append(f"| {key} | {STAGE_NAME[r]} | — | — | — | — | — | — | — | — | — | — | — |")
                continue
            s = st[r]; al = s["alpha"]
            md.append(f"| {key} | {STAGE_NAME[r]} | {s['n_sub']} | {s['newton']} | {s['lsit']} | "
                      f"{al.get('a1',float('nan')):.3f} | {fmt(al.get('med'))} | {fmt(al.get('mean'))} | "
                      f"{fmt(al.get('min'))} | {fmt(s['E_start'])} | {fmt(s['E_end'])} | "
                      f"{fmt(s['g_end'])} | {fmt(s['t'],1) if s['t'] else '—'} |")
    md.append("")
    md.append("- r1 solo / r3 full 的 `time` 未逐子问题记录(只有 r2 blk 的 `done` 带 `t=`),故标 `—`;整体 wall 见 §1。")
    md.append("- `E_start/E_end` 为阶段内各子问题首末能量的**求和**(solo/blk 是独立子问题,求和仅作聚合量级参考);r3 full 的 E 即全局能量。\n")

    md.append("## 3. round-3 full 子问题(全局 Newton)明细\n")
    md.append("| run | it | max-it | ‖∇‖_end | E_end | α=1 frac | α med | α mean | α min | LS回溯it | time |")
    md.append("|-----|----|--------|----------|-------|----------|-------|--------|-------|----------|------|")
    for key, d, label, color in RUNS:
        st = data[key]["stages"]
        if 3 not in st:
            md.append(f"| {key} | — | — | — | — | — | — | — | — | — | killed @r3 |")
            continue
        s = st[3]; al = s["alpha"]
        done_it, maxcap = "?", "?"
        for sub in data[key]["rec"]["subs"]:
            if sub["round"] == 3:
                maxcap = sub["max_iters"]
                if sub["done"]:
                    done_it = sub["done"]["it"]
                else:
                    done_it = f"{len(sub['Es'])} (killed)"  # parsed iters, no done
        md.append(f"| {key} | {done_it} | {maxcap} | {fmt(s['g_end'])} | "
                  f"{fmt(s['E_end'])} | {al.get('a1',float('nan')):.3f} | {fmt(al.get('med'))} | "
                  f"{fmt(al.get('mean'))} | {fmt(al.get('min'))} | {s['lsit']} | "
                  f"{fmt(s['t'],1) if s['t'] else '—'} |")
    md.append("")

    md.append("## 4. round-2 blk 子问题明细\n")
    md.append("| run | blk | free | it | ‖∇‖_end | t(s) | α=1 frac | α med | α mean |")
    md.append("|-----|-----|------|----|----------|------|----------|-------|--------|")
    for key, d, label, color in RUNS:
        for sub in data[key]["rec"]["subs"]:
            if sub["round"] != 2 or not sub["done"]:
                continue
            al = agg_alpha(sub["alphas"])
            md.append(f"| {key} | {sub['label']} | {sub['free']} | {sub['done']['it']} | "
                      f"{fmt(sub['done']['gnorm'])} | {fmt(sub['done']['t'],1)} | "
                      f"{al.get('a1',float('nan')):.3f} | {fmt(al.get('med'))} | {fmt(al.get('mean'))} |")
    md.append("")

    md.append("## 5. 图\n")
    md.append(f"- 能量 / 梯度范数 随迭代: `{OUT/'three_runs_conv.png'}`")
    md.append(f"- 步长 α 随迭代(虚线=满步 α=1): `{OUT/'three_runs_steps.png'}`")
    md.append(f"- α 直方图(分箱): `{OUT/'alpha_hist.png'}`")
    md.append(f"- 各阶段 Newton 迭代数 / α=1 占比(分组柱状): `{OUT/'stage_summary.png'}`\n")

    md.append("## 6. Profile 原文 (B / C 末尾)\n")
    for key in ("B", "C"):
        p = RUNS[[r[0] for r in RUNS].index(key)][1] / "run.log"
        prof = []
        capture = False
        for line in open(p, encoding="utf-8", errors="replace"):
            if "Profile (backend=" in line:
                capture = True
            if capture:
                prof.append(line.rstrip())
            if capture and line.startswith("E(x_opt)"):
                break
        md.append(f"### {key}\n```")
        md.extend(prof)
        md.append("```\n")

    md.append("## 7. 读图要点\n")
    md.append("- **B(box=1) 收敛最彻底**:r3 full 把 ‖∇‖ 压到 ~2e-6(≈ tol),E 从 185.2 降到 151.57;B 在所有阶段 α=1 占比都是 0(每次都做 line-search 收缩,说明 box 约束把步长持续压在 <1),但 2000 次迭代后梯度最低。")
    md.append("- **C(box=0) 在 r3 平台**:max-it=1000 上限下 ‖∇‖ 停在 ~3e-3,远未到 tol;关掉 box 后 α=1 占比反而最高(solo 0.38 / blk 0.17),即更多迭代直接接受完整 Newton 步,但全局阶段仍停在平台,说明目标本身在该初值附近更平坦/条件更差,需要更多迭代或更强正则。")
    md.append("- **A 被 kill**:r3 full 未跑完(上限 4000、迭代进行中,已降到 ‖∇‖=0.024),故无最终 E/‖∇‖;其 r1/r2 与 B 几乎一致(α 同样全程收缩)。")
    md.append("- **α=1 占比:A≈B≡0,仅 C>0**:line-search 几乎总是收缩(A/B 被碰撞/CCD 上限卡在 <1),并非\"凸性好→满步\";这是约束求解的常态,不能直接解读为收敛慢。真正判别收敛的是 ‖∇‖_end 与 E_end。")
    md.append("- **r2 blk 是墙钟/迭代主战场**:各 blk 的 `it` 差异大(如 B 上 blk1/blk5/blk6 达 179–242 迭代,见 §4 `t=`),少数强耦合块主导整轮耗时;blk `t=` 已在 §4 列出。")
    md.append("- **E 求和口径**:solo/blk 是独立子问题,§2 的 E_start/E_end 为各子问题首末能量求和(量级参考,非单一轨迹);r3 full 的 E 即全局能量,与 §1 E(x_opt) 一致(B 151.57 / C 151.66)。")
    md.append("- **D(reg0) 的\"快但不收敛\"是假象**:wall ~528s 只是因为 D 是 **20 agent/273 DOF**(A/B/C 是 100/2025),规模小 5–7 倍,与 reg 无关。真正的异常在收敛:r2/r3 的 α **恒等于最小步长地板 9.537e-07**(median=mean=min,见 §2 D 行),即每一牛顿步都被 RobustArmijo 拒到地板、几乎零位移 → E 只从 2.07e8 挪到 2.00e8、‖∇‖ 0.96→0.32,打满 1000 it 仍卡住。原因:`reg_weight_min=0` 去掉了 Hessian 正则,在 Hessian 不定处牛顿方向指向上坡,line-search 找不到下降步只能塌到地板。")
    md.append("- **对照结论**:有正则(B/C, reg>0)才有合理 α(~1e-3–1e-2)和真实下降;reg=0 时 α 锁死在地板、求解冻结。所以\"reg=0 更快\"是错觉,\"reg=0 不收敛\"是真问题—— reg 不是可省项。r1 solo 在 D 上还有 17% 满步(α=1),但 r2/r3 一旦进入联合/全局就全塌地板,说明不定 Hessian 只在多 agent 耦合后出现。")

    out_md = MATH_DIR / "three_runs_report.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {out_md}")
    print("plots:", OUT / "three_runs_conv.png", OUT / "three_runs_steps.png",
          OUT / "alpha_hist.png", OUT / "stage_summary.png")


if __name__ == "__main__":
    main()
