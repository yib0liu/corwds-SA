#!/usr/bin/env python3
"""Compare Python-side cpp backend vs pure-C++ core for energy/grad/hess_full.

- [python] times ghc.energy_full / ana_grad_full / ana_hess_full (torch→numpy + pybind + core)
- [cpp-native] loads the same dumped state and times trajopt::* only (SDF built once outside)

Usage:
  cd math && bash cpp/build.sh
  python bench_bind_vs_native.py --cgcd logs/test_11_log/cg_cd_opt.json --reps 40
  python bench_bind_vs_native.py --cgcd ... --reps 20 --profile   # cProfile of Python path
"""

from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "cpp"))

from utils import CONFIG, load_agents_init, n_spans2n_cp
from waypoint_spline_init import init_spatial_cg_from_waypoints
from trajectory import make_trajectory
import grid_sdf as gsdf
import grad_hess as gh
import grad_hess_cpp as ghc


def _line(a) -> str:
    return " ".join(f"{float(v):.16g}" for v in np.asarray(a, dtype=np.float64).ravel())


def dump_state(path: Path, trajs, p_stars, sdf, weights) -> None:
    a = ghc._sdf_args(sdf)
    tr0 = trajs[0]
    k_sp = int(tr0.spatial.k)
    k_tmp = int(tr0.temporal.k) if tr0.reparam == "spline" else k_sp
    t = np.linspace(0.0, float(tr0.duration), int(CONFIG["viz_n_t"]), dtype=np.float64)
    s_len = np.linspace(0.0, 1.0, int(CONFIG.get("len_n_samples", 300)), dtype=np.float64)
    lines = [
        f"{len(trajs)} {k_sp} {k_tmp} {float(tr0.duration)}",
        " ".join(str(float(w)) for w in weights),
        f"{float(CONFIG['v_min'])} {float(CONFIG['v_max'])} {float(CONFIG['vel_beta'])} "
        f"{float(CONFIG['d_wall'])} {float(CONFIG['wall_x0'])} {float(CONFIG['coll_tau'])} "
        f"{float(CONFIG['pair_beta'])} {float(CONFIG['attr_sigma'])} {1e-12}",
        f"{t.size} {s_len.size} {int(a['wall_n_samples'])}",
        _line(t), _line(s_len),
        f"{int(a['sdf_mode'])} {float(a['world_size'])} {int(a['kx'])} {int(a['ky'])}",
        str(np.asarray(a["xs"]).size), _line(a["xs"]),
        str(np.asarray(a["ys"]).size), _line(a["ys"]),
    ]
    if int(a["sdf_mode"]) == 0:
        v = np.asarray(a["vertex"], dtype=np.float64)
        lines += [f"{v.shape[0]} {v.shape[1]}", _line(v)]
    else:
        lines += [
            str(np.asarray(a["tx"]).size), _line(a["tx"]),
            str(np.asarray(a["ty"]).size), _line(a["ty"]),
            str(np.asarray(a["coeffs"]).size), _line(a["coeffs"]),
        ]
    for tr, ps in zip(trajs, p_stars):
        cg = tr.cg.detach().cpu().numpy().reshape(-1)
        cd = tr.cd.detach().cpu().numpy().reshape(-1)
        p = np.asarray(ps.detach().cpu(), dtype=np.float64).reshape(-1)[:2]
        lines += [str(cg.size), _line(cg), str(cd.size), _line(cd), f"{p[0]:.16g} {p[1]:.16g}"]
    path.write_text("\n".join(lines) + "\n")


def load_trajs(cgcd: Path | None):
    payload = load_agents_init(CONFIG["agents_init_path"])
    k = int(payload.get("k", 3))
    dur = float(CONFIG["traj_duration"])
    reparam = CONFIG["reparam"]
    if cgcd is not None:
        data = json.loads(cgcd.read_text())
        trajs, p_stars = [], []
        for i, (cg, cd) in enumerate(zip(data["cg"], data["cd"])):
            trajs.append(
                make_trajectory(
                    torch.as_tensor(cg, dtype=torch.float64),
                    torch.as_tensor(cd, dtype=torch.float64),
                    dur, k=k, reparam=reparam,
                )
            )
            ag = payload["agents"][min(i, len(payload["agents"]) - 1)]
            p_stars.append(torch.as_tensor(ag.get("p_star", ag["end"]), dtype=torch.float64))
        return trajs, p_stars
    spans = int(payload["spans_per_segment"]) if "spans_per_segment" in payload else int(CONFIG["n_spans_spatial"])
    n_cd = n_spans2n_cp(int(CONFIG["n_spans_temporal"]), k)
    trajs, p_stars = [], []
    for ag in payload["agents"]:
        wp = torch.as_tensor(ag["waypoints"], dtype=torch.float64)
        cg = init_spatial_cg_from_waypoints(wp, spans_per_segment=spans, k=k)
        trajs.append(
            make_trajectory(cg, torch.linspace(0, 1, n_cd, dtype=torch.float64), dur, k=k, reparam=reparam)
        )
        p_stars.append(torch.as_tensor(ag.get("p_star", ag["end"]), dtype=torch.float64))
    return trajs, p_stars


def make_kw(sdf, weights, n_agents: int):
    t = torch.linspace(0, float(CONFIG["traj_duration"]), int(CONFIG["viz_n_t"]), dtype=torch.float64)
    return dict(
        t=t, s=t, sdf=sdf,
        d_wall=float(CONFIG["d_wall"]), wall_x0=float(CONFIG["wall_x0"]),
        v_min=float(CONFIG["v_min"]), v_max=float(CONFIG["v_max"]), vel_beta=float(CONFIG["vel_beta"]),
        t_coll=t, attraction_constraints=[], attr_n_t=int(CONFIG["viz_n_t"]),
        coll_tau=float(CONFIG["coll_tau"]), pair_beta=float(CONFIG["pair_beta"]),
        attr_sigma=float(CONFIG["attr_sigma"]), weights=weights, eps=1e-12,
        coll_groups=gh.all_agents_coll_groups(n_agents),
        cd_box_mode=str(CONFIG.get("cd_box_mode", "clog")),
        cd_box_x0=float(CONFIG.get("cd_box_x0", 1e-4)),
    )


def time_ms(fn, reps: int) -> float:
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / reps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cgcd", type=Path, default=None)
    ap.add_argument("--state", type=Path, default=ROOT / ".sandbox" / "bench_state.txt")
    ap.add_argument("--map", type=Path, default=None)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--mode", choices=("all", "energy", "grad", "hess"), default="all")
    ap.add_argument("--profile", action="store_true", help="cProfile the Python-side calls")
    ns = ap.parse_args()

    if not ghc.available():
        raise SystemExit("build first: cd math/cpp && bash build.sh")

    map_path = ns.map or (ROOT / CONFIG["map_path"])
    trajs, p_stars = load_trajs(ns.cgcd)
    sdf = gsdf.load_sdf(str(map_path))
    weights = [float(w) for w in CONFIG["weights"]]
    kw = make_kw(sdf, weights, len(trajs))

    ns.state.parent.mkdir(parents=True, exist_ok=True)
    dump_state(ns.state, trajs, p_stars, sdf, weights)
    print(f"state → {ns.state}  agents={len(trajs)}  sdf={type(sdf).__name__}", flush=True)

    # Full Python path (same as optimizer backend=cpp): conversion + pybind + core
    print(f"[python ghc.*] reps={ns.reps} mode={ns.mode}", flush=True)

    def run_all():
        out = {}
        if ns.mode in ("all", "energy"):
            out["e"] = ghc.energy_full(trajs, p_stars, **kw)
        if ns.mode in ("all", "grad"):
            out["g"] = ghc.ana_grad_full(trajs, p_stars, **kw)
        if ns.mode in ("all", "hess"):
            out["H"] = ghc.ana_hess_full(trajs, p_stars, **kw)
        return out

    if ns.profile:
        pr = cProfile.Profile()
        pr.enable()
        for _ in range(ns.reps):
            run_all()
        pr.disable()
        stats = pstats.Stats(pr).sort_stats("cumulative")
        print("--- cProfile (cumulative, top 25) ---", flush=True)
        stats.print_stats(25)
        print("---", flush=True)

    if ns.mode in ("all", "energy"):
        e = 0.0
        def run_e():
            nonlocal e
            e = ghc.energy_full(trajs, p_stars, **kw)
        ms = time_ms(run_e, ns.reps)
        print(f"energy  E={e}  {ms:.4f} ms/call", flush=True)
    if ns.mode in ("all", "grad"):
        g = None
        def run_g():
            nonlocal g
            g = ghc.ana_grad_full(trajs, p_stars, **kw)
        ms = time_ms(run_g, ns.reps)
        print(f"grad    ||g||={float(g.norm()):.6g}  {ms:.4f} ms/call", flush=True)
    if ns.mode in ("all", "hess"):
        H = None
        def run_h():
            nonlocal H
            H = ghc.ana_hess_full(trajs, p_stars, **kw)
        ms = time_ms(run_h, ns.reps)
        print(f"hess    n={H.shape[0]}  {ms:.4f} ms/call", flush=True)

    exe = ROOT / "cpp" / "bench_txt"
    if not exe.exists():
        subprocess.check_call(["bash", "build.sh"], cwd=ROOT / "cpp")
    print("---", flush=True)
    subprocess.check_call([str(exe), str(ns.state), "--reps", str(ns.reps), "--mode", ns.mode])
    print(
        "\n[python] = ghc.* wall time (torch→numpy + pybind copy/SDF rebuild + core + torch return). "
        "[cpp-native] = trajopt::* only.",
        flush=True,
    )


if __name__ == "__main__":
    main()
