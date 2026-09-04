"""Plot the c_g/c_d guess BEFORE and AFTER traj_init.repair, plus a wall-margin report.

`optimizer5`'s `viz_before_after` only ever sees the *repaired* guess, so a repair that
pushes an agent into the wall barrier's active band is invisible there. This script writes
both states side by side, using the very same `viz.viz_losses` panels, and adds the c_g/c_d
control-point views that show what repair actually changed.

  python checks/viz_repair.py                                  # config's agents_init_path
  python checks/viz_repair.py --agents agents/a100_map2_feas_attr10.json
  python checks/viz_repair.py --n_agents 3 --out_dir logs/repair_viz

Layout:
  <out_dir>/before/{agent_k/..., cd_profiles.png, cg_control_points.png}
  <out_dir>/after/{...}
  <out_dir>/repair_report.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_MATH_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_MATH_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import grid_sdf as gsdf  # noqa: E402
import traj_init  # noqa: E402
import viz  # noqa: E402
from utils import CONFIG, load_agents_init  # noqa: E402


def _resolve(p) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (_MATH_DIR / path).resolve()


def wall_margins(cgs, cds, sdf, n_s: int = 300) -> torch.Tensor:
    """Per-agent min over the curve of (sdf - d_wall). <=0 is dead, (0, wall_x0] is the band."""
    s = torch.linspace(0.0, 1.0, n_s, dtype=torch.float64)
    trajs = traj_init.make_trajs(cgs, cds)
    with torch.no_grad():
        G = torch.stack([tr.spatial.gamma(s) for tr in trajs])
        dist = sdf.distance(G.reshape(-1, 2)).reshape(len(trajs), -1)
    return (dist - float(CONFIG["d_wall"])).min(dim=1).values


def plot_cd_profiles(out_dir: Path, cgs, cds, ids, tag: str) -> None:
    """c_d control points + the x(t) they generate + xdot(t) (the mono constraint)."""
    T = float(CONFIG["traj_duration"])
    t = torch.linspace(0.0, T, 400, dtype=torch.float64)
    trajs = traj_init.make_trajs(cgs, cds)
    n = len(ids)
    fig, ax = plt.subplots(3, n, figsize=(4.4 * n, 10.5), squeeze=False)
    for c, k in enumerate(ids):
        cd = cds[k].detach().cpu().numpy().reshape(-1)
        tr = trajs[k]
        with torch.no_grad():
            x = tr.x(t).cpu().numpy()
            xd = tr.temporal.x_dot(t).cpu().numpy()
        u = np.linspace(0.0, 1.0, cd.size)

        a = ax[0][c]
        a.plot(u, cd, "o-", color="C0", ms=4)
        a.axhline(0.0, color="k", lw=.7)
        a.axhline(1.0, color="k", lw=.7, ls="--")
        a.set_title(f"agent {k}: c_d control points (n={cd.size})")
        a.set_xlabel("normalized index"); a.set_ylabel("c_d")
        a.grid(alpha=.25)
        bad = int((np.diff(cd) < 0).sum())
        a.text(.02, .96, f"non-monotone steps: {bad}\nmin diff {np.diff(cd).min():+.2e}"
               if cd.size > 1 else "", transform=a.transAxes, va="top", fontsize=8,
               color="crimson" if bad else "green")

        a = ax[1][c]
        a.plot(t.numpy(), x, color="C1")
        a.set_title(f"agent {k}: x(t) (arc-length progress)")
        a.set_xlabel("t [s]"); a.set_ylabel("x"); a.grid(alpha=.25)

        a = ax[2][c]
        a.plot(t.numpy(), xd, color="C2")
        a.axhline(0.0, color="crimson", lw=1)
        neg = int((xd < 0).sum())
        a.set_title(f"agent {k}: ẋ(t)   nodes<0: {neg}, min {xd.min():+.2e}")
        a.set_xlabel("t [s]"); a.set_ylabel("ẋ"); a.grid(alpha=.25)
    fig.suptitle(f"[{tag}] temporal reparam c_d — mono constraint is ẋ >= 0", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "cd_profiles.png", dpi=130)
    plt.close(fig)
    print(f"  saved {out_dir / 'cd_profiles.png'}")


def plot_cg_control_points(out_dir: Path, cgs, cds, ids, sdf, tag: str) -> None:
    """c_g control polygon + the spline it defines, over the SDF, with the wall margin."""
    s = torch.linspace(0.0, 1.0, 400, dtype=torch.float64)
    trajs = traj_init.make_trajs(cgs, cds)
    d_wall = float(CONFIG["d_wall"])
    wx0 = float(CONFIG["wall_x0"])
    xy_max = float(CONFIG["traj_plot_xy_max"])
    n = len(ids)
    fig, ax = plt.subplots(1, n, figsize=(4.8 * n, 5.2), squeeze=False)
    gx, gy, D = None, None, None
    if sdf is not None:
        lin = torch.linspace(0.0, xy_max, 220, dtype=torch.float64)
        X, Y = torch.meshgrid(lin, lin, indexing="xy")
        with torch.no_grad():
            D = sdf.distance(torch.stack([X.reshape(-1), Y.reshape(-1)], dim=-1)).reshape(X.shape)
        gx, gy, D = X.numpy(), Y.numpy(), D.numpy()
    for c, k in enumerate(ids):
        a = ax[0][c]
        if D is not None:
            a.contourf(gx, gy, (D <= 0).astype(float), levels=[.5, 1.5], colors=["#404040"], alpha=.85)
            a.contour(gx, gy, D, levels=[d_wall], colors=["crimson"], linewidths=1.0, linestyles="--")
            a.contour(gx, gy, D, levels=[d_wall + wx0], colors=["orange"], linewidths=.8, linestyles=":")
        cg = cgs[k].detach().cpu().numpy()
        with torch.no_grad():
            g = trajs[k].spatial.gamma(s).cpu().numpy()
        a.plot(cg[:, 0], cg[:, 1], "s--", color="C0", ms=4, lw=.9, alpha=.75, label="c_g polygon")
        a.plot(g[:, 0], g[:, 1], "-", color="C3", lw=2.0, label="spline γ(s)")
        a.plot(cg[0, 0], cg[0, 1], "o", color="lime", ms=10, mec="k", zorder=6, label="start (pinned)")
        a.plot(cg[-1, 0], cg[-1, 1], "*", color="yellow", ms=15, mec="k", zorder=6, label="goal (pinned)")
        m = float(wall_margins([cgs[k]], [cds[k]], sdf)[0]) if sdf is not None else float("nan")
        flag = "DEAD" if m <= 0 else ("IN BAND" if m <= wx0 else "ok")
        a.set_title(f"agent {k}: n_cg={cg.shape[0]}\nmin(sdf-d_wall)={m:+.4f}  [{flag}]",
                    color="crimson" if m <= wx0 else "black", fontsize=10)
        a.set_xlim(0, xy_max); a.set_ylim(0, xy_max); a.set_aspect("equal"); a.grid(alpha=.2)
        if c == 0:
            a.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"[{tag}] spatial c_g — dashed red = d_wall contact, dotted orange = barrier band edge",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "cg_control_points.png", dpi=130)
    plt.close(fig)
    print(f"  saved {out_dir / 'cg_control_points.png'}")


def viz_state(out_dir: Path, cgs, cds, p_stars, ids, sdf, tag: str) -> None:
    """The optimizer's own loss panels + our c_g/c_d views, for one state."""
    trajs = traj_init.make_trajs(cgs, cds)
    T = float(CONFIG["traj_duration"])
    t = torch.linspace(0.0, T, int(CONFIG["viz_n_t"]), dtype=torch.float64)
    print(f"[{tag}] -> {out_dir}")
    viz.viz_losses(
        out_dir, trajs,
        losses=("vel", "len", "tgt", "wall", "coll", "attr"),
        structure=trajs,
        t=t,
        s=torch.linspace(0.0, 1.0, int(CONFIG["viz_n_s"]), dtype=torch.float64),
        t_coll=traj_init.coll_nodes(), t_attr=t,
        p_stars=p_stars, sdf=sdf,
        d_wall=float(CONFIG["d_wall"]), wall_x0=float(CONFIG["wall_x0"]),
        coll_tau=float(CONFIG["coll_tau"]), pair_beta=float(CONFIG["pair_beta"]),
        attr_sigma=float(CONFIG["attr_sigma"]), duration=T,
        vel_min=float(CONFIG["v_min"]), vel_max=float(CONFIG["v_max"]),
        vel_beta=float(CONFIG["vel_beta"]),
        agents=tuple(ids),
    )
    plot_cd_profiles(out_dir, cgs, cds, ids, tag)
    plot_cg_control_points(out_dir, cgs, cds, ids, sdf, tag)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", type=str, default=None, help="agents JSON (default: config)")
    ap.add_argument("--out_dir", type=str, default="logs/repair_viz")
    ap.add_argument("--n_agents", type=int, default=5,
                    help="plot at most this many agents (default 5)")
    args = ap.parse_args()

    init_path = args.agents or CONFIG["agents_init_path"]
    payload = load_agents_init(_resolve(init_path))
    agents = payload["agents"]
    wp_seg = float(payload.get("sampling", {}).get("wp_seg", 5.0))
    map_path = payload.get("map_path")
    sdf = gsdf.load_sdf(_resolve(map_path or CONFIG["map_path"]))
    out_dir = _resolve(args.out_dir)
    p_stars = [torch.as_tensor(a["end"], dtype=torch.float64) for a in agents]
    ids = list(range(min(args.n_agents, len(agents))))
    print(f"agents={len(agents)} from {init_path}; plotting {ids}")

    _, cgs0, cds0 = traj_init.init_from_start_end(
        [a["start"] for a in agents], [a["end"] for a in agents],
        wp_seg=wp_seg, map_path=map_path,
    )
    rep0 = traj_init.feasibility(cgs0, cds0, sdf=sdf)
    traj_init.print_feasibility(rep0, "before")
    m0 = wall_margins(cgs0, cds0, sdf)
    viz_state(out_dir / "before", cgs0, cds0, p_stars, ids, sdf, "before repair")

    if rep0["feasible"]:
        print("\nguess is already feasible -- repair would be a no-op; 'after' == 'before'")
        cgs1, cds1, rep1 = [c.clone() for c in cgs0], [c.clone() for c in cds0], rep0
    else:
        cgs1, cds1, rep1 = traj_init.repair(
            [c.clone() for c in cgs0], [c.clone() for c in cds0], sdf=sdf
        )
    m1 = wall_margins(cgs1, cds1, sdf)
    viz_state(out_dir / "after", cgs1, cds1, p_stars, ids, sdf, "after repair")

    wx0 = float(CONFIG["wall_x0"])
    lines = [
        f"agents JSON : {init_path}",
        f"map         : {map_path}",
        f"contact     : 2*coll_tau = {2 * float(CONFIG['coll_tau']):.3f}",
        f"wall band   : (d_wall, d_wall + wall_x0] = ({CONFIG['d_wall']}, "
        f"{float(CONFIG['d_wall']) + wx0}]",
        "",
        f"{'':12s} {'dead pairs':>11s} {'min pair d':>11s} {'min(sdf-d_wall)':>16s} "
        f"{'agents in band':>15s}",
    ]
    for tag, rep, m in (("before", rep0, m0), ("after", rep1, m1)):
        lines.append(f"{tag:12s} {rep['dead_pairs']:>11d} {rep['min_clearance']:>11.4f} "
                     f"{float(m.min()):>16.4f} {int(((m > 0) & (m <= wx0)).sum()):>15d}")
    pushed = [(i, float(m0[i]), float(m1[i])) for i in range(len(agents))
              if float(m1[i]) <= wx0 and float(m1[i]) < float(m0[i]) - 1e-12]
    lines += ["", f"agents repair pushed INTO the wall band ({len(pushed)}):"]
    lines += [f"  agent {i:3d}: {a:+.4f} -> {b:+.4f}" for i, a, b in sorted(pushed, key=lambda r: r[2])[:20]]
    if not pushed:
        lines.append("  (none)")
    txt = "\n".join(lines) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "repair_report.txt").write_text(txt)
    print("\n" + txt)
    print(f"wrote {out_dir / 'repair_report.txt'}")


if __name__ == "__main__":
    main()
