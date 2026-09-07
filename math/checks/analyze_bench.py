"""Summarise the 12 benchmark runs launched by run_bench.py.

Reads logs/bench_<stem>/run.log and extracts, per run:
  * per-stage wall time + iters (round 1/2/3)
  * final grad norm (stage 3) and whether it converged (<= tol_full) or stalled (hit max_iter_full)
  * total wall time

Prints a markdown table grouped by scale. Re-run any time after the runs finish.

Usage:  python checks/analyze_bench.py
"""
from __future__ import annotations

import re
from pathlib import Path

MATH = Path(__file__).resolve().parent.parent
LOGS = MATH / "logs"
STEMS = [
    "a10_map2_feas_b0", "a10_map2_feas_share1", "a10_map2_feas_share2",
    "a20_map2_feas_attr", "a20_map2_feas_share1", "a20_map2_feas_share2",
    "a50_map2_feas_attr", "a50_map2_feas_share1", "a50_map2_feas_share2",
    "a100_map2_feas_attr", "a100_map2_feas_share1", "a100_map2_feas_share2",
]
TOL_FULL = 1e-6


def parse(stem: str):
    log = LOGS / f"bench_{stem}" / "run.log"
    if not log.exists():
        return None
    txt = log.read_text(errors="ignore")
    out = {"stem": stem, "stages": {}, "total_wall": None, "final_grad": None,
           "converged": None, "n_agents": None, "n_pairs": None}
    m = re.search(r"Optimize wall time: ([0-9.]+)s", txt)
    if m:
        out["total_wall"] = float(m.group(1))
    # per-stage: "round N:" blocks with "iters=... ‖∇f‖=..." and "Optimize wall time"
    for stage in (1, 2, 3):
        blk = re.search(rf"round {stage}:.*?(?=round {stage+1}:|Optimize wall time|$)",
                        txt, re.S)
        if not blk:
            continue
        b = blk.group(0)
        it = re.search(r"iters=([0-9]+)", b)
        gn = re.search(r"‖∇f‖=([0-9.eE+-]+)", b)
        wt = re.search(r"Optimize wall time: ([0-9.]+)s", b)
        out["stages"][stage] = {
            "iters": int(it.group(1)) if it else None,
            "grad": float(gn.group(1)) if gn else None,
            "wall": float(wt.group(1)) if wt else None,
        }
    # final grad norm = stage 3 grad (or last seen)
    if 3 in out["stages"] and out["stages"][3]["grad"] is not None:
        out["final_grad"] = out["stages"][3]["grad"]
        out["converged"] = out["final_grad"] <= TOL_FULL
    # agent / pair counts from a feasibility line if present
    am = re.search(r"(\d+) agents, (\d+) pairs", txt)
    if am:
        out["n_agents"] = int(am.group(1))
        out["n_pairs"] = int(am.group(2))
    return out


def main() -> None:
    rows = [r for r in (parse(s) for s in STEMS) if r]
    missing = [s for s in STEMS if not (LOGS / f"bench_{s}" / "run.log").exists()]
    print(f"# Benchmark summary ({len(rows)} done, {len(missing)} missing)\n")
    hdr = f"{'stem':24} {'agents':>6} {'r1':>6} {'r2':>6} {'r3':>6} {'wall_tot':>9} {'final‖∇f‖':>12} {'status':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        st = r["stages"]
        def it(s):
            return st[s]["iters"] if s in st and st[s]["iters"] is not None else "-"
        wall = f"{r['total_wall']:.0f}s" if r["total_wall"] else "-"
        grad = f"{r['final_grad']:.2e}" if r["final_grad"] is not None else "-"
        status = "conv" if r["converged"] else ("STALL" if r["converged"] is False else "?")
        print(f"{r['stem']:24} {str(r['n_agents']):>6} {it(1):>6} {it(2):>6} {it(3):>6} "
              f"{wall:>9} {grad:>12} {status:>8}")
    if missing:
        print("\nmissing (run not finished / no run.log):")
        for m in missing:
            print("  ", m)


if __name__ == "__main__":
    main()
