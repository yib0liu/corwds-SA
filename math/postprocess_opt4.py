"""Post-process an optimizer4 log dir → report + energy plot + traj anim + collisions.

Outputs in --log_dir:
  energy_grad_by_stage.png
  sp_run_report.md          (also <dirname>_run_report.md)
  collisions.json           (geometric pairs on [0, coll_horizon])
  traj_anim.gif

  python postprocess_opt4.py --log_dir logs/sp_small
  python postprocess_opt4.py --log_dir logs/sp --skip_anim
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from analyze_a100_opt234 import TOL, _aggregate_stages, _coarse, plot_energy_grad


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def parse_opt4_log(log_path: Path, summary: dict | None = None) -> dict:
    text = _strip_ansi(log_path.read_text(errors="replace"))
    summary = summary or {}

    wall_m = re.search(r"Optimize wall time:\s*([0-9.]+)s", text)
    e0_m = re.search(r"E\(x0\)=([0-9.eE+-]+)", text)
    eopt_m = re.search(r"E\(x_opt\)=([0-9.eE+-]+)", text)
    meta_line = re.search(r"backend=(\w+), .* free=(\d+), n_agents=(\d+)", text)

    took_iters: dict[int, tuple[float, int]] = {}
    for m in re.finditer(
        r"\[solo(\d+)\] \.\.\.\n[\s\S]*?Finished:[^\n]*took ([0-9.]+)s \(iters=(\d+)",
        text,
    ):
        took_iters[int(m.group(1))] = (float(m.group(2)), int(m.group(3)))

    blocks = []
    for m in re.finditer(r"\[solo(\d+)\] done it=(\d+) ‖∇‖=([0-9.eE+-]+)", text):
        ai = int(m.group(1))
        t, it_fin = took_iters.get(ai, (float("nan"), int(m.group(2))))
        g = float(m.group(3))
        it = int(m.group(2))
        blocks.append(
            dict(
                label=f"solo{ai}", free=0, E0=float("nan"), time=t,
                it_fin=it_fin, g_fin=g, it=it, E=float("nan"), g=g, phase="solo",
            )
        )

    j_idx = text.find("--- joint ---")
    joint_chunk = text[j_idx:] if j_idx >= 0 else ""
    jm = re.search(
        r"Finished:[^\n]*took ([0-9.]+)s \(iters=(\d+)\s+[^‖]*‖∇f‖=([0-9.eE+-]+)",
        joint_chunk,
    )
    final_traj = [
        (int(a), float(b), float(c))
        for a, b, c in re.findall(
            r"pre LS iter=(\d+) f=([0-9.eE+-]+) ‖∇f‖=([0-9.eE+-]+)", joint_chunk
        )
    ]
    eopt = float(eopt_m.group(1)) if eopt_m else float(summary.get("E_after", "nan"))
    if jm:
        blocks.append(
            dict(
                label="joint_final",
                free=int(meta_line.group(2)) if meta_line else 0,
                E0=float(summary.get("E_after_solo", float("nan"))),
                time=float(jm.group(1)),
                it_fin=int(jm.group(2)),
                g_fin=float(jm.group(3)),
                it=int(jm.group(2)),
                E=eopt,
                g=float(jm.group(3)),
                phase="joint_final",
            )
        )

    joint_checks = [
        (float(g), float(e))
        for g, e in re.findall(r"after solo: ‖∇E‖=([0-9.eE+-]+) E=([0-9.eE+-]+)", text)
    ]
    bps = [
        (m.group(1).strip(), int(m.group(2)), int(m.group(3)))
        for m in re.finditer(r"\[bp (\w[^\]]*)\] edges=(\d+) groups=(\d+)", text)
    ]
    g_sizes = [int(n) for n in re.findall(r"coll_group\[\d+\] n=(\d+)", text)]
    prof = re.search(
        r"Profile \(backend=\w+\):([\s\S]*?)(?:\[bp final\]|E\(x_opt\)|$)", text
    )

    solo_sec = text[:j_idx] if j_idx >= 0 else text
    alphas_solo = [float(x) for x in re.findall(r"final_step_size=([0-9.eE+-]+)", solo_sec)]
    alphas_joint = [float(x) for x in re.findall(r"final_step_size=([0-9.eE+-]+)", joint_chunk)]

    return dict(
        wall=float(wall_m.group(1)) if wall_m else float(summary.get("wall_s", "nan")),
        E0=float(e0_m.group(1)) if e0_m else float(summary.get("E_before", "nan")),
        Eopt=eopt,
        blocks=blocks,
        stages=_aggregate_stages(blocks),
        joint_checks=joint_checks,
        final_traj=final_traj,
        bps=bps,
        g_sizes=g_sizes,
        prof_txt=prof.group(0).strip() if prof else "(missing)",
        alphas_solo=alphas_solo,
        alphas_joint=alphas_joint,
        backend=meta_line.group(1) if meta_line else "?",
        n_free=int(meta_line.group(2)) if meta_line else 0,
        n_agents=int(meta_line.group(3)) if meta_line else 0,
        text=text,
    )


def _alpha_stats(a: list[float]) -> dict:
    if not a:
        return dict(n=0, a1=0, med=float("nan"), mean=float("nan"), amin=float("nan"), lt01=0)
    arr = np.asarray(a, dtype=float)
    return dict(
        n=len(arr),
        a1=100.0 * np.mean(arr >= 1.0 - 1e-12),
        med=float(np.median(arr)),
        mean=float(np.mean(arr)),
        amin=float(np.min(arr)),
        lt01=100.0 * np.mean(arr < 0.1),
    )


def _alpha_hist(a: list[float]) -> list[tuple[str, int]]:
    bins = [0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0 - 1e-15, 1.0 + 1e-9]
    labels = ["<1e-4", "1e-4~1e-3", "1e-3~1e-2", "1e-2~0.1", "0.1~0.5", "0.5~1", "=1"]
    arr = np.asarray(a, dtype=float) if a else np.array([])
    out = []
    for i, lab in enumerate(labels):
        lo, hi = bins[i], bins[i + 1]
        if lab == "=1":
            out.append((lab, int(np.sum(arr >= 1.0 - 1e-12))))
        else:
            out.append((lab, int(np.sum((arr >= lo) & (arr < hi)))))
    return out


def write_report(
    name: str, data: dict, summary: dict, out_md: Path, coll: dict | None = None
) -> None:
    """Write run report markdown. Language: English only."""
    stages = data["stages"]
    c = _coarse(data)
    t_all = sum(s["time"] for s in stages)
    e0, eopt, wall = data["E0"], data["Eopt"], data["wall"]
    groups = summary.get("bp_groups", [])
    max_g = max((len(g) for g in groups), default=0)
    if data["g_sizes"]:
        max_g = max(max_g, max(data["g_sizes"]))
    as_s = _alpha_stats(data["alphas_solo"])
    as_j = _alpha_stats(data["alphas_joint"])
    as_a = _alpha_stats(data["alphas_solo"] + data["alphas_joint"])
    schedule = "solo×1 (small Newton) → joint (BP sparse Hess)"

    if coll is not None:
        bp = coll.get("bp") or {}
        depth = (bp.get("depth_all") or {}).get("d_min")
        depth_s = f", deepest d_min={depth:.4f}" if depth is not None else ""
        if bp:
            coll_one_liner = (
                f"Geometric collisions (t∈[{coll['t0']:g},{coll['t1']:g}], "
                f"d<τ={coll['coll_tau']:g}): "
                f"**{coll['n_pairs_colliding']}** pairs "
                f"(intra {bp.get('n_pairs_intra', 0)} / inter {bp.get('n_pairs_inter', 0)} / "
                f"ungrouped {bp.get('n_pairs_ungrouped', 0)}) "
                f"/ {coll['n_runs_total']} runs{depth_s}."
            )
        else:
            coll_one_liner = (
                f"Geometric collisions (t∈[{coll['t0']:g},{coll['t1']:g}], "
                f"d<τ={coll['coll_tau']:g}): "
                f"**{coll['n_pairs_colliding']}** pairs / {coll['n_runs_total']} runs{depth_s}."
            )
    else:
        coll_one_liner = "Geometric collisions: not computed (missing cg_cd_opt.json)."

    lines = [
        f"# opt4 run report — `{name}`\n",
        "## Summary\n",
        (
            f"**wall {wall:.0f}s ({wall/60:.1f} min); E {e0:.2f}→{eopt:.2f}; "
            f"{schedule}; "
            f"solo {c['solo_it']} it / {c['solo_t']:.1f}s; "
            f"joint {c['final_it']} it / {c['final_t']:.0f}s.**\n"
        ),
        f"{coll_one_liner}\n",
        "Plot: [`energy_grad_by_stage.png`](energy_grad_by_stage.png)\n",
        "Anim: [`traj_anim.gif`](traj_anim.gif)\n",
        "---\n",
        "## 1. Meta\n",
        "| item | value |",
        "|------|-------|",
        f"| wall | **{wall:.1f} s** (≈{wall/60:.2f} min) |",
        f"| E(x0) / E(x_opt) | {e0:.2f} → **{eopt:.2f}** |",
        f"| E after solo / ‖∇E‖ | {summary.get('E_after_solo', float('nan')):.2f} / "
        f"{summary.get('gnorm_after_solo', float('nan')):.3e} |",
        f"| backend / n_agents / free DOF | {data['backend']} / {data['n_agents']} / {data['n_free']} |",
        f"| schedule | {schedule} |",
        f"| joint Hess nnz | {summary.get('hess_nnz', '—')} |",
        f"| after_solo BP | edges={summary.get('bp_n_edges', '?')} groups={len(groups)} max\\|G\\|={max_g} |",
        f"| grad_norm_tol | {TOL:g} |",
        "",
    ]

    if coll is not None:
        top = coll["pairs"][:15]
        bp = coll.get("bp") or {}
        lines += [
            "## 1b. Geometric collisions (coll_horizon window)\n",
            f"Criterion: simultaneous `‖p_i−p_j‖ < coll_tau`; n_t={coll['n_t']} samples. "
            f"Window matches the collision energy term: `t∈[0, coll_horizon]` "
            f"(this run = [{coll['t0']:g},{coll['t1']:g}]).\n",
            "BP classification (vs `solo_once_summary.bp_groups`): "
            "**intra** = same group; **inter** = different groups; "
            "**ungrouped** = at least one agent not in any BP group.\n",
            "Collision depth = min distance `d_min` of that pair over the window "
            "(smaller = deeper).\n",
            "| item | value |",
            "|------|-------|",
            f"| window | [{coll['t0']:g}, {coll['t1']:g}] s |",
            f"| coll_tau | {coll['coll_tau']:g} |",
            f"| agents / pairs total | {coll['n_agents']} / {coll['n_pairs_total']} |",
            f"| **colliding pairs** | **{coll['n_pairs_colliding']}** |",
            f"| collision runs (disjoint intervals) | {coll['n_runs_total']} |",
        ]
        if bp:
            lines += [
                f"| BP agents in/out | {bp['n_agents_in_bp']} / {bp['n_agents_ungrouped']} "
                f"({bp['n_groups']} groups) |",
                f"| **intra / inter / ungrouped** | "
                f"**{bp['n_pairs_intra']} / {bp['n_pairs_inter']} / {bp['n_pairs_ungrouped']}** |",
            ]
            for lab, key in [
                ("depth all", "depth_all"),
                ("depth intra", "depth_intra"),
                ("depth inter", "depth_inter"),
                ("depth ungrouped", "depth_ungrouped"),
            ]:
                st = bp[key]
                if not st["n"]:
                    lines.append(f"| {lab} | — |")
                else:
                    lines.append(
                        f"| {lab} | n={st['n']}  min={st['d_min']:.4f}  "
                        f"med={st['d_median']:.4f}  mean={st['d_mean']:.4f} |"
                    )
        lines += [
            f"| detail | [`collisions.json`](collisions.json) |",
            "",
        ]
        if top:
            lines += [
                "Tightest 15 pairs:",
                "",
                "| i | j | kind | G_i | G_j | d_min | t@d_min | frac | runs |",
                "|--:|--:|------|----:|----:|------:|--------:|-----:|-----:|",
            ]
            for p in top:
                gi = p.get("group_i", -1)
                gj = p.get("group_j", -1)
                lines.append(
                    f"| {p['i']} | {p['j']} | {p.get('kind', '—')} | "
                    f"{gi if gi is not None and gi >= 0 else '—'} | "
                    f"{gj if gj is not None and gj >= 0 else '—'} | "
                    f"{p['d_min']:.4f} | {p['t_at_d_min']:.3f} | "
                    f"{p['frac_time_in_coll']:.3f} | {p['n_runs']} |"
                )
            lines.append("")

    lines += [
        "## 2. Broadphase\n",
        "| tag | edges | groups |",
        "|-----|------:|-------:|",
    ]
    for tag, edges, ng in data["bps"]:
        lines.append(f"| {tag} | {edges} | {ng} |")

    lines += [
        "",
        "## 3. Outer joint ‖∇E‖\n",
        "| after | ‖∇E‖ | E |",
        "|-------|------:|--:|",
    ]
    for g, e in data["joint_checks"]:
        lines.append(f"| solo×1 | {g:.3e} | {e:.2f} |")

    lines += [
        "",
        "## 4. Stage summary\n",
        "| phase | #sub | iters | time (s) | time (min) | converged | hit≥100 |",
        "|-------|-----:|------:|---------:|-----------:|----------:|--------:|",
    ]
    for s in stages:
        lines.append(
            f"| {s['phase']} | {s['n']} | {s['iters']} | {s['time']:.1f} | "
            f"{s['time']/60:.2f} | {s['conv']}/{s['n']} | {s['hit_cap']} |"
        )
    lines.append(
        f"| **ALL** | **{sum(s['n'] for s in stages)}** | "
        f"**{sum(s['iters'] for s in stages)}** | **{t_all:.1f}** | "
        f"**{t_all/60:.2f}** | | |"
    )
    lines += [
        "",
        "### Time share\n",
        "| block | time (s) | time (min) | share |",
        "|-------|---------:|-----------:|------:|",
    ]
    for lab, t in [("solo", c["solo_t"]), ("multi", c["multi_t"]), ("joint_final", c["final_t"])]:
        pct = 100 * t / t_all if t_all else 0
        lines.append(f"| {lab} | {t:.1f} | {t/60:.2f} | {pct:.1f}% |")

    if data["final_traj"]:
        lines += [
            "",
            "## 5. joint_final gradient trajectory (excerpt)\n",
            "| iter | E | ‖∇f‖ |",
            "|-----:|--:|-----:|",
        ]
        picks = {0, 10, 50, 100, 150, 200, data["final_traj"][-1][0]}
        shown = set()
        for it, f, g in data["final_traj"]:
            if it in picks and it not in shown:
                shown.add(it)
                lines.append(f"| {it} | {f:.2f} | {g:.3e} |")

    lines += [
        "",
        "## 6. Line search α (`final_step_size`)\n",
        "| set | n | α=1 | α med | α mean | α min | α<0.1 |",
        "|-----|--:|----:|------:|-------:|------:|------:|",
    ]
    for lab, st in [("solo", as_s), ("joint", as_j), ("ALL", as_a)]:
        lines.append(
            f"| {lab} | {st['n']} | {st['a1']:.1f}% | {st['med']:.3g} | "
            f"{st['mean']:.3g} | {st['amin']:.3g} | {st['lt01']:.1f}% |"
        )
    lines += ["", "### α histogram\n", "| bin | solo | joint | ALL |", "|-----|-----:|------:|----:|"]
    hs = dict(_alpha_hist(data["alphas_solo"]))
    hj = dict(_alpha_hist(data["alphas_joint"]))
    ha = dict(_alpha_hist(data["alphas_solo"] + data["alphas_joint"]))
    for lab, _ in _alpha_hist(data["alphas_solo"] + data["alphas_joint"]):
        lines.append(f"| {lab} | {hs.get(lab, 0)} | {hj.get(lab, 0)} | {ha.get(lab, 0)} |")

    lines += ["", "## 7. Profile\n", "```", data["prof_txt"], "```", ""]
    out_md.write_text("\n".join(lines) + "\n")


def run_anim(log_dir: Path, summary: dict) -> None:
    # Import here so --skip_anim works without viz deps failing early
    from anim_traj import main as anim_main

    cg = log_dir / "cg_cd_opt.json"
    out = log_dir / "traj_anim.gif"
    summary_path = log_dir / "solo_once_summary.json"
    if not cg.exists():
        print(f"skip anim: missing {cg}")
        return
    argv = [
        "anim_traj.py",
        "--cg_cd", str(cg),
        "--out", str(out),
        "--n_frames", "100",
        "--fps", "15",
        "--trail", "70",
    ]
    if summary_path.exists():
        argv += ["--summary", str(summary_path)]
    old = sys.argv
    try:
        sys.argv = argv
        anim_main()
    finally:
        sys.argv = old


def run_collisions(
    log_dir: Path,
    *,
    t0: float | None,
    t1: float | None,
    n_t: int,
    bp_groups: list | None,
) -> dict | None:
    from check_collisions import evaluate_collisions

    cg = log_dir / "cg_cd_opt.json"
    if not cg.exists():
        print(f"skip collisions: missing {cg}")
        return None
    coll = evaluate_collisions(cg, t0=t0, t1=t1, n_t=n_t, bp_groups=bp_groups)
    out = log_dir / "collisions.json"
    out.write_text(json.dumps(coll, indent=2) + "\n")
    print(
        f"collisions t∈[{coll['t0']:g},{coll['t1']:g}] τ={coll['coll_tau']:g}: "
        f"{coll['n_pairs_colliding']} colliding pairs, {coll['n_runs_total']} runs "
        f"(of {coll['n_pairs_total']} pairs)"
    )
    bp = coll.get("bp")
    if bp:
        d = bp["depth_all"]
        msg = (
            f"  BP: intra={bp['n_pairs_intra']} inter={bp['n_pairs_inter']} "
            f"ungrouped={bp['n_pairs_ungrouped']}"
        )
        if d["n"]:
            msg += f"  depth min/med={d['d_min']:.4f}/{d['d_median']:.4f}"
        print(msg)
        for lab, key in [
            ("intra", "depth_intra"),
            ("inter", "depth_inter"),
            ("ungrouped", "depth_ungrouped"),
        ]:
            st = bp[key]
            if st["n"]:
                print(f"    {lab}: n={st['n']} d_min={st['d_min']:.4f} med={st['d_median']:.4f}")
    print(f"wrote {out}")
    return coll


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log_dir", type=Path, required=True)
    ap.add_argument("--skip_anim", action="store_true")
    ap.add_argument("--skip_report", action="store_true")
    ap.add_argument("--skip_coll", action="store_true")
    ap.add_argument(
        "--coll_t0", type=float, default=None,
        help="collision window start; default 0",
    )
    ap.add_argument(
        "--coll_t1", type=float, default=None,
        help="collision window end; default coll_horizon from config",
    )
    ap.add_argument("--coll_n_t", type=int, default=400)
    args = ap.parse_args()

    log_dir = args.log_dir
    log_path = log_dir / "run.log"
    if not log_path.exists():
        raise SystemExit(f"missing {log_path}")

    summary_path = log_dir / "solo_once_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    name = log_dir.name
    data = parse_opt4_log(log_path, summary)

    coll = None
    if not args.skip_coll:
        coll = run_collisions(
            log_dir,
            t0=args.coll_t0,
            t1=args.coll_t1,
            n_t=args.coll_n_t,
            bp_groups=summary.get("bp_groups"),
        )

    if not args.skip_report:
        plot_energy_grad(
            data,
            f"{name} (opt4) — joint E / ‖∇‖ / stage time",
            log_dir / "energy_grad_by_stage.png",
        )
        write_report(name, data, summary, log_dir / "sp_run_report.md", coll=coll)
        write_report(name, data, summary, log_dir / f"{name}_run_report.md", coll=coll)
        print(f"wrote {log_dir / 'energy_grad_by_stage.png'}")
        print(f"wrote {log_dir / 'sp_run_report.md'}")

    if not args.skip_anim:
        run_anim(log_dir, summary)

    c = _coarse(data)
    if coll is not None:
        bp = coll.get("bp") or {}
        if bp:
            coll_s = (
                f" coll={coll['n_pairs_colliding']}"
                f"(in{bp['n_pairs_intra']}/inter{bp['n_pairs_inter']}/out{bp['n_pairs_ungrouped']})"
                f" dmin={bp['depth_all']['d_min']:.3f}"
                f"@{coll['t0']:g}–{coll['t1']:g}s"
                if bp["depth_all"]["n"]
                else (
                    f" coll={coll['n_pairs_colliding']}"
                    f"(in{bp['n_pairs_intra']}/inter{bp['n_pairs_inter']}/out{bp['n_pairs_ungrouped']})"
                    f"@{coll['t0']:g}–{coll['t1']:g}s"
                )
            )
        else:
            coll_s = (
                f" coll={coll['n_pairs_colliding']}pairs/{coll['n_runs_total']}runs"
                f"@{coll['t0']:g}–{coll['t1']:g}s"
            )
    else:
        coll_s = ""
    print(
        f"{name}: wall={data['wall']:.1f}s E={data['E0']:.2f}→{data['Eopt']:.2f} "
        f"solo={c['solo_t']:.1f}s/{c['solo_it']}it joint={c['final_t']:.1f}s/{c['final_it']}it"
        f"{coll_s}"
    )


if __name__ == "__main__":
    main()
