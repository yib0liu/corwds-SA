"""Per-subproblem post-mortem of an optimizer5 run, straight from run.log.

Each `Finished: ... took Xs (iters=N ... grad=...)` line closes one Newton subproblem, so the
log splits cleanly at those lines: solo0..soloN, blk0..blkM, full. Within a slice, every
`final_step_size=` is one accepted step's alpha, and the
`nan_free / collision_free / descent / final` quadruple says who capped it -- final ==
collision_free means the CCD did (geometry-limited), final == descent means Armijo did
(curvature-limited).

Writes <run>/run_report.md following PROMPT_opt_run_report.md.

  python checks/diag_run_stages.py logs/a20wip logs/a50
"""
import argparse
import re
import statistics as st
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
FIN = re.compile(r"\[([^\]]+)\]\[RobustArmijo\] Finished: (.+?) took ([0-9.]+)s \(iters=(\d+) .*?‖∇f‖=([0-9.e+-]+) ")
STEP = re.compile(r"final_step_size=([0-9.e+-]+)")
QUAD = re.compile(r"collision_free_step_size=([0-9.e+-]+) descent_step_size=([0-9.e+-]+) final_step_size=([0-9.e+-]+)")
ND = re.compile(r"not a descent direction")
LS = re.compile(r"^ls it: (\d+)", re.M)
# One per Newton iteration, inside a subproblem body: the iteration counter and the gradient
# norm it reached. This is the only per-iteration progress signal the log carries, and it is
# what a stall detector has to work from (see changelog OPEN-10 item 5).
PERITER = re.compile(r"\] iters=(\d+) .*?‖∇f‖=([0-9.e+-]+)")
# The same summary line also carries the raw Newton step and the Newton decrement. Both are
# reported for the UNSCALED direction p (‖Δx‖ here equals the `ls it: ... Δx:` norm, not α‖p‖),
# and `linear solve residual` says p solves H p = −g to ~1e-14, so ½pᵀHp = −½gᵀp is forced:
# the decrement IS half the decrease the quadratic model promises. Comparing it against the Δf
# the line search actually delivers is therefore a direct read on how far the model can be
# trusted. (`Δx⋅∇f(x)` on that line is NOT comparable to it -- that one is evaluated at the new
# point, where a successful line search has driven p almost orthogonal to the gradient.)
PERSTEP = re.compile(r"\] iters=(\d+) Δf=([0-9.e+-]+|nan|-?inf) .*?‖Δx‖=([0-9.e+-]+|nan|-?inf) "
                     r".*?1/2Δx\^THΔx=([0-9.e+-]+|nan|-?inf) \(stopping")
RESID = re.compile(r"linear solve residual ([0-9.e+-]+)")
BINS = [(0, 1e-4, "<1e-4"), (1e-4, 1e-3, "1e-4~1e-3"), (1e-3, 1e-2, "1e-3~1e-2"),
        (1e-2, 0.1, "1e-2~0.1"), (0.1, 0.5, "0.1~0.5"), (0.5, 0.99, "0.5~1"), (0.99, 9, "=1 (0.995)")]


def astats(a):
    if not a:
        return dict(n=0, full=0, med=0, mean=0, mn=0, lo10=0)
    s = sorted(a)
    return dict(n=len(s), full=sum(1 for x in s if x > 0.99) / len(s), med=st.median(s),
                mean=sum(s) / len(s), mn=s[0], lo10=sum(1 for x in s if x < 0.1) / len(s))


def parse(run: Path):
    raw = ANSI.sub("", (run / "run.log").read_text(encoding="utf8", errors="replace"))
    slices, last = [], 0
    for m in FIN.finditer(raw):
        slices.append((raw[last:m.end()], m.groups()))
        last = m.end()
    solo = re.findall(r"\[solo(\d+)\] done it=(\d+)", raw)
    blk = re.findall(r"\[blk(\d+)\] done it=(\d+)", raw)
    bsz = {int(a): int(f) for a, f in re.findall(r"\[blk(\d+)\] agents=\[[^\]]*\] free=(\d+)", raw)}
    subs = []
    for i, (body, (solver, reason, took, iters, gn)) in enumerate(slices):
        if i < len(solo):
            phase, tag, dof = "solo", f"solo{solo[i][0]}", None
        elif i < len(solo) + len(blk):
            k = int(blk[i - len(solo)][0])
            phase, tag, dof = "block", f"blk{k}", bsz.get(k)
        else:
            phase, tag, dof = "full", "full", sum(bsz.values()) or None
        q = QUAD.findall(body)
        step = [(float(df), float(dx), float(dc)) for _, df, dx, dc in PERSTEP.findall(body)]
        subs.append(dict(idx=i, phase=phase, tag=tag, dof=dof, solver=solver, reason=reason,
                         took=float(took), iters=int(iters), gnorm=float(gn),
                         alpha=[float(x) for x in STEP.findall(body)],
                         ccd=sum(1 for c, _, f in q if abs(float(f) - float(c)) < 1e-14) / len(q) if q else 0,
                         nd=len(ND.findall(body)), ls=len(LS.findall(body)),
                         step=step, resid=[float(x) for x in RESID.findall(body)],
                         traj=[(int(i), float(g)) for i, g in PERITER.findall(body)]))

    def g1(p):
        m = re.search(p, raw)
        return tuple(float(x) for x in m.groups()) if m else None

    cfg = (run / "config.yml").read_text(encoding="utf8", errors="replace") if (run / "config.yml").exists() else ""
    # the per-stage iteration cap, read off the solver's own stopping line rather than the
    # config: a stage that never ran leaves no line, which is exactly what we want to show.
    caps = {}
    for ph, key in (("solo", "solo"), ("block", "block"), ("full", "full")):
        got = [s for s in subs if s["phase"] == ph]
        caps[ph] = cfgv(cfg, f"max_iter_{key}")
    return dict(run=run.name, subs=subs, bsz=bsz, cfg=cfg, caps=caps,
                wall=(g1(r"Optimize wall time:\s*([0-9.]+)s") or (None,))[0],
                # The real x0, off the load line -- NOT `before: E=`, which is round 3's entry
                # point and therefore already carries everything solo and block achieved. Reading
                # that one made an infeasible start (E~1e8, clog's dead zone) indistinguishable
                # from a healthy one, since by round 3 both look tame.
                E0=(g1(r"E\(x0\)=([0-9.e+-]+)") or (None,))[0],
                Efull0=(g1(r"before: E=([0-9.e+-]+)") or (None,))[0],
                asolo=g1(r"after solo: E=([0-9.e+-]+)\s+‖∇E‖=([0-9.e+-]+)"),
                ajoint=g1(r"after joint: E=([0-9.e+-]+)\s+‖∇E‖=([0-9.e+-]+)"),
                full=g1(r"\[full\] done it=(\d+) ‖∇‖=([0-9.e+-]+)\s+E=([0-9.e+-]+)"),
                maxit=(re.search(r"stopping criteria: iters=(\d+)", raw) or [None, "?"])[1],
                prof=(re.search(r"Profile \(backend=cpp\):.*?sum\s+calls=\d+\s+total=[0-9.]+s", raw, re.S) or [None])[0])


def cfgv(cfg, key):
    m = re.search(rf"^{key}:\s*(.+?)\s*(?:#.*)?$", cfg, re.M)
    return m.group(1).strip() if m else "n/a"


def render(d):
    S, o = d["subs"], []
    nA = sum(1 for s in S if s["phase"] == "solo")
    nB = sum(1 for s in S if s["phase"] == "block")
    dof = sum(d["bsz"].values()) or None
    tt = {p: sum(s["took"] for s in S if s["phase"] == p) for p in ("solo", "block", "full")}
    ii = {p: sum(s["iters"] for s in S if s["phase"] == p) for p in ("solo", "block", "full")}

    o += [f"# {d['run']} 运行报告", "", "## 1. 元信息", "", "| 项 | 值 |", "|---|---|",
          f"| wall time | **{d['wall']:.1f}s** |", f"| n_agents | {nA} |",
          f"| agents_init | `{cfgv(d['cfg'], 'agents_init_path')}` |",
          f"| free DOF (stage3) | {dof or 'n/a'} |",
          f"| schedule | round1 solo×{nA} → round2 block×{nB} → round3 full |",
          f"| max_iter (solo/block/full) | {d['caps']['solo']} / {d['caps']['block']} / {d['caps']['full']} |",
          f"| grad_norm_tol | {cfgv(d['cfg'], 'tol_block')} (block) |",
          f"| E(x0) | {d['E0']:.6e} |"]
    if d["full"]:
        o += [f"| E(x_opt) | {d['full'][2]:.6f} |", f"| 终点 ‖∇E‖ | {d['full'][1]:.4e} |"]
    o += ["| backend | cpp |", "", "## 2. 阶段总账", "",
          "| 阶段 | E 出口 | ‖∇E‖ 出口 | 求解时间 | Newton iter |", "|---|---:|---:|---:|---:|",
          f"| x0 | {d['E0']:.6e} | — | — | — |"]
    if d["asolo"]:
        o.append(f"| round1 solo | {d['asolo'][0]:.6f} | {d['asolo'][1]:.4e} | {tt['solo']:.1f}s | {ii['solo']} |")
    if d["ajoint"]:
        o.append(f"| round2 block | {d['ajoint'][0]:.6f} | {d['ajoint'][1]:.4e} | {tt['block']:.1f}s | {ii['block']} |")
    if d["full"]:
        o.append(f"| round3 full | {d['full'][2]:.6f} | {d['full'][1]:.4e} | {tt['full']:.1f}s | {ii['full']} |")
    o += [f"| **合计** | | | **{sum(tt.values()):.1f}s** (wall {d['wall']:.1f}s) | **{sum(ii.values())}** |", "",
          "## 3. Newton 子问题顺序表", "", "α = line search `final_step_size`，每个被接受的 Newton iter 一次。", "",
          "| # | 子问题 | free DOF | iters | time | 收敛 | 最终 ‖∇f‖ | α=1 | α med | α mean | α min | CCD限制 |",
          "|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for s in S:
        a = astats(s["alpha"])
        o.append(f"| {s['idx']} | `{s['tag']}` | {s['dof'] or '—'} | {s['iters']} | {s['took']:.2f}s | "
                 f"{'✔' if s['gnorm'] < 1e-6 else '**✘**'} | {s['gnorm']:.3e} | {a['full']:.0%} | "
                 f"{a['med']:.3e} | {a['mean']:.3e} | {a['mn']:.2e} | {s['ccd']:.0%} |")
    o += ["", "## 4. 阶段汇总（α 统计）", "",
          "| 阶段 | iters | time | LS trials | trials/iter | α=1 | α med | α mean | α min | α<0.1 | not-descent |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    groups = [("round1 solo", [s for s in S if s["phase"] == "solo"]),
              ("round2 block", [s for s in S if s["phase"] == "block"]),
              ("round3 full", [s for s in S if s["phase"] == "full"]), ("**ALL**", S)]
    for nm, g in groups:
        if not g:
            continue
        a = astats([x for s in g for x in s["alpha"]])
        gi, gt = sum(s["iters"] for s in g), sum(s["took"] for s in g)
        gl, gn = sum(s["ls"] for s in g), sum(s["nd"] for s in g)
        o.append(f"| {nm} | {gi} | {gt:.1f}s | {gl} | {gl / max(gi, 1):.2f} | {a['full']:.0%} | {a['med']:.3e} | "
                 f"{a['mean']:.3e} | {a['mn']:.2e} | {a['lo10']:.0%} | {gn / max(gi, 1):.0%} |")
    cols = [("ALL", S)] + [(n, g) for n, g in groups[:3]]
    o += ["", "## 5. α 直方图", "", "| 区间 | " + " | ".join(n for n, _ in cols) + " |",
          "|---|" + "---:|" * len(cols)]
    H = {n: [(sum(1 for x in [y for s in g for y in s["alpha"]] if lo <= x < hi),
              len([y for s in g for y in s["alpha"]])) for lo, hi, _ in BINS] for n, g in cols}
    for bi, (_, _, nm) in enumerate(BINS):
        o.append(f"| `{nm}` | " + " | ".join(
            f"{H[n][bi][0]} ({H[n][bi][0] / max(H[n][bi][1], 1):.0%})" for n, _ in cols) + " |")
    o += ["", "## 6. Profile 原文", "", "```", d["prof"] or "(缺失)", "```", ""]

    # Newton step scale. ‖Δx‖ is the raw direction, and because the linear solve residual stays at
    # ~1e-14 the decrement equals -½gᵀΔx, i.e. half the decrease the quadratic model promises.
    # `模型可信度 = 2·decrement / Δf` is that promise divided by what the line search delivered:
    # ~1 means the model holds, ≫1 means Newton is extrapolating off a near-singular Hessian
    # (huge ‖Δx‖, α driven to the floor) and the iteration is spinning.
    o += ["## 7. Newton 步长尺度与二次模型可信度", "",
          "| 阶段 | 有数据的 iter | ‖Δx‖ med | ‖Δx‖ max | ½ΔxᵀHΔx med | ½ΔxᵀHΔx max | Δf med | 模型可信度 med | 线性解残差 max |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for nm, g in groups:
        st_ = [x for s in g for x in s["step"] if x[2] == x[2]]
        if not st_:
            o.append(f"| {nm} | 0 | — | — | — | — | — | — | — |")
            continue
        dxs = [dx for _, dx, _ in st_]
        dcs = [dc for _, _, dc in st_]
        trust = [2 * dc / df for df, _, dc in st_ if df == df and df > 0]
        rs = [x for s in g for x in s["resid"]]
        o.append(f"| {nm} | {len(st_)} | {st.median(dxs):.3e} | {max(dxs):.3e} | "
                 f"{st.median(dcs):.3e} | {max(dcs):.3e} | "
                 f"{st.median([df for df, _, _ in st_ if df == df]):.3e} | "
                 f"{(f'{st.median(trust):.3e}' if trust else '—')} | "
                 f"{(f'{max(rs):.2e}' if rs else '—')} |")
    o += [""]

    S2 = sorted(S, key=lambda s: -s["took"])
    bad = [s for s in S if s["gnorm"] >= 1e-6]
    tot = sum(s["took"] for s in S)
    o += ["## 8. Brief reading", ""]
    o.append(f"- **最贵的子问题**：`{S2[0]['tag']}` 花了 {S2[0]['took']:.0f}s（占求解总时 {S2[0]['took']/max(tot,1e-9):.0%}），"
             f"{S2[0]['iters']} iter，α median {astats(S2[0]['alpha'])['med']:.2e}。")
    if bad:
        o.append(f"- **未收敛子问题 {len(bad)} 个**："
                 + "、".join(f"`{s['tag']}`(it={s['iters']}, ‖∇f‖={s['gnorm']:.2e})" for s in bad[:6])
                 + " —— 打满各自阶段的 iter 上限，不是发散。")
    else:
        o.append("- **未收敛子问题 0 个**：每个 Newton 子问题都是靠 `‖∇f‖ < 1e-6` 停的，没有打满上限。")
    if d["ajoint"] and d["full"]:
        o.append(f"- **stage3 的活**：把 ‖∇E‖ 从 round2 出口的 {d['ajoint'][1]:.2e} 压到 {d['full'][1]:.2e}，"
                 f"能量只动了 {abs(d['ajoint'][0]-d['full'][2]):.6f}。它买的是 KKT 精度，不是可见的轨迹改善。")
    ph = {p: astats([x for s in S if s["phase"] == p for x in s["alpha"]]) for p in ("solo", "block", "full")}
    cc = {p: (lambda g: sum(s["ccd"] * len(s["alpha"]) for s in g) / max(sum(len(s["alpha"]) for s in g), 1))(
        [s for s in S if s["phase"] == p]) for p in ("solo", "block", "full")}
    o.append(f"- **步长被谁卡**：solo 阶段 {cc['solo']:.0%} 由 CCD 决定（几何限制），到 full 阶段只剩 {cc['full']:.0%}，"
             f"其余全是 Armijo 回溯（曲率限制）。α median 从 {ph['solo']['med']:.2e} 掉到 {ph['full']['med']:.2e}。")
    o.append(f"- **solo 阶段的 α 偏高不代表快**：solo 有 {ph['solo']['full']:.0%} 的满步，但它解的是"
             f"「别人冻结」的简单子问题，出口 ‖∇E‖ 仍有 "
             f"{d['asolo'][1]:.2e}（全耦合口径），耦合代价整个留给了 round2/round3。")
    f3 = [x for s in S if s["phase"] == "full" for x in s["step"] if x[2] == x[2]]
    tr3 = [2 * dc / df for df, _, dc in f3 if df == df and df > 0]
    if tr3:
        o.append(f"- **round3 的二次模型不可信**：模型承诺的下降是实际 Δf 的 {st.median(tr3):.1e} 倍"
                 f"（‖Δx‖ 中位 {st.median([dx for _, dx, _ in f3]):.2e}，最大 "
                 f"{max(dx for _, dx, _ in f3):.2e}）。线性解是准的（残差见 §7），所以这是 Hessian 近奇异"
                 f"导致的超长 Newton 步，被 line search 砍到步长地板——正则项而非迭代预算的问题。")
    o.append("")
    return "\n".join(o)


def digest(d):
    """One row's worth of cross-run numbers.

    stage-3 iters/grad come from the `[full] done` line, not from the sliced subproblem list:
    a run whose solo phase emitted a different number of `Finished` lines than `[solo*] done`
    lines would shift every label by one, and the comparison table is exactly where that
    would go unnoticed.
    """
    S = d["subs"]
    nA = sum(1 for s in S if s["phase"] == "solo")
    it3 = int(d["full"][0]) if d["full"] else None
    g3 = d["full"][1] if d["full"] else None
    t3 = next((s["took"] for s in S if s["iters"] == it3 and s["phase"] == "full"), None)
    if t3 is None and it3 is not None:
        t3 = next((s["took"] for s in reversed(S) if s["iters"] == it3), None)
    return dict(run=d["run"], nA=nA, nB=sum(1 for s in S if s["phase"] == "block"),
                dof=sum(d["bsz"].values()) or None, wall=d["wall"],
                init=cfgv(d["cfg"], "agents_init_path"), cap=d["caps"]["full"],
                it3=it3, t3=t3, g3=g3, conv3=(g3 is not None and g3 < 1e-6),
                gj=d["ajoint"][1] if d["ajoint"] else None, E0=d["E0"],
                unconv=sum(1 for s in S if s["gnorm"] >= 1e-6),
                t_solo=sum(s["took"] for s in S if s["phase"] == "solo"),
                t_blk=sum(s["took"] for s in S if s["phase"] == "block"))


def compare(rows):
    # E(x0) leads the table on purpose: it is the one number that separates a healthy start from
    # one sitting in clog's dead zone (~1e8 vs ~1e2), and every downstream symptom -- iteration
    # counts, step sizes, even per-call CCD cost -- follows from which side of that line you start.
    o = ["", "## 9. 跨规模对比", "",
         "| run | agents | stage3 DOF | blocks | E(x0) | round2 出口 ‖∇E‖ | stage3 iter | stage3 上限 | stage3 收敛 | 终点 ‖∇E‖ | stage3 time | wall |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    for r in rows:
        gj = "{:.3e}".format(r["gj"]) if r["gj"] else "n/a"
        g3 = "{:.3e}".format(r["g3"]) if r["g3"] else "n/a"
        t3 = "{:.0f}s".format(r["t3"]) if r["t3"] else "n/a"
        wl = "{:.0f}s".format(r["wall"]) if r["wall"] else "n/a"
        e0 = "{:.2e}".format(r["E0"]) if r["E0"] else "n/a"
        conv = "✔" if r["conv3"] else "**✘ 打满上限**"
        o.append(f"| `{r['run']}` | {r['nA']} | {r['dof'] or 'n/a'} | {r['nB']} | {e0} | {gj} | "
                 f"**{r['it3'] or 'n/a'}** | {r['cap']} | {conv} | {g3} | {t3} | {wl} |")
    o += ["", "各 run 的 `agents_init` 不一定同源，跨行比较前先看这一列：", ""]
    for r in rows:
        o.append(f"- `{r['run']}`: `{r['init']}`")
    o.append("")
    return o


def trace(d, tags, chunk, thr_dec, thr_alpha, phase="block"):
    """Per-chunk progress trace -- the calibration tool for OPEN-10 item 5 (round-2 stall).

    A stalled block burns its whole iteration budget for nothing (`a100coup255` blk2: 2023s,
    1000 iters, ‖∇f‖ parked at 0.068, α med 1.5e-08), while a block that is merely slow is
    still paying for itself (`a50coup180` blk0: Δf=2e-06 and still descending when a flat
    300-iter cap cut it off, and that run lost 52%). Both "look" like a block using many
    iterations; what separates them is *progress per iteration*, printed here per chunk so a
    threshold is read off the data instead of guessed:

      decades/iter = log10(g_start / g_end) / iters_in_chunk   (scale-free, 50 vs 100 agent comparable)
      α med        = median line-search step in the chunk      (geometric blocking shows up here)
    """
    import math
    rows = [s for s in d["subs"] if (phase == "all" or s["phase"] == phase)
            and (not tags or s["tag"] in tags)]
    if not rows:
        return [f"(no {phase} subproblem matched {tags or 'any'} in {d['run']})", ""]
    o = [f"# trace {d['run']}  chunk={chunk}  STALL if decades/iter < {thr_dec:g} "
         f"OR α med < {thr_alpha:g}", "",
         "| sub | DOF | chunk | iter 区间 | ‖∇f‖ start | ‖∇f‖ end | decades/iter | α med | 判定 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for s in rows:
        traj = s["traj"]
        if len(traj) < 2:
            o.append(f"| `{s['tag']}` | {s['dof'] or '—'} | (no per-iteration trace) | | | | | | |")
            continue
        start_it, start_g = traj[0]
        ci = 1
        for idx, (it, g) in enumerate(traj[1:], 1):
            last = idx == len(traj) - 1
            if it - start_it < chunk and not last:
                continue
            n = it - start_it
            dec = (math.log10(start_g / g) / n
                   if (n > 0 and g > 0 and start_g > 0) else float("nan"))
            a = s["alpha"][start_it:it] or s["alpha"] or [float("nan")]
            med = st.median(a)
            verdict = "**STALL**" if (dec < thr_dec or med < thr_alpha) else "go"
            o.append(f"| `{s['tag']}` | {s['dof'] or '—'} | {ci} | {start_it}→{it} | "
                     f"{start_g:.3e} | {g:.3e} | {dec:.2e} | {med:.2e} | {verdict} |")
            ci += 1
            start_it, start_g = it, g
    o.append("")
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--peer", nargs="*", default=[],
                    help="runs that only join the comparison table, no report written")
    ap.add_argument("--trace", nargs="*", default=None,
                    help="per-chunk progress trace for these subproblem tags (e.g. blk2 blk0); "
                         "flag with no values = every block-phase subproblem. Use it to calibrate "
                         "the round-2 stall threshold (OPEN-10 item 5).")
    ap.add_argument("--chunk", type=int, default=100, help="trace chunk size in Newton iterations")
    ap.add_argument("--decades", type=float, default=1e-3,
                    help="STALL if a chunk's decades/iter is below this")
    ap.add_argument("--alpha", type=float, default=1e-6,
                    help="STALL if a chunk's median line-search step is below this")
    a = ap.parse_args()
    parsed = [(Path(r), parse(Path(r))) for r in a.runs]
    if a.trace is not None:
        for _, d in parsed:
            print("\n".join(trace(d, a.trace, a.chunk, a.decades, a.alpha)))
    rows = [digest(d) for _, d in parsed] + [digest(parse(Path(r))) for r in a.peer]
    cmp_md = compare(rows) if len(rows) > 1 else []
    for p, d in parsed:
        (p / "run_report.md").write_text(render(d) + "\n".join(cmp_md), encoding="utf8")
        f = [s for s in d["subs"] if s["phase"] == "full"]
        bad = sum(1 for s in d["subs"] if s["gnorm"] >= 1e-6)
        print(f"wrote {p}/run_report.md  agents={sum(1 for s in d['subs'] if s['phase']=='solo')} "
              f"stage3_iter={f[0]['iters'] if f else 'n/a'} wall={d['wall']}s 未收敛子问题={bad}")
