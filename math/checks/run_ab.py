"""A/B driver for an energy-model change: run the 10/20/50 x (attr on/off) matrix, then compare.

One VARIANT = one state of the tree (baseline, or after a code/config change). A variant is
identified by a `--tag`; every cell lands in `logs/<tag>_a<N>_<attr|noattr>/` with its own
config.yml snapshot, so a variant is fully reproducible from its logs alone.

  python checks/run_ab.py --tag base --scales a10,a20     # run those 4 cells
  python checks/run_ab.py --tag base --report             # summarise (no solve)
  python checks/run_ab.py --tag novmin --vs base          # summarise + diff vs a variant

Attraction is toggled by `weights[5]` (0 = off), nothing else changes between the two columns.
`--set 'k: v'` appends config overrides to the per-cell snapshot, which is how a variant that is a
pure config change (e.g. a barrier mode) is run without editing config.yml.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys  # noqa: F401
from pathlib import Path

MATH = Path(__file__).resolve().parent.parent
os.chdir(MATH)
RESULT_DIR = Path("/apdcephfs_cq11/share_4502729/yiboliu/result")

# Sets that are FEASIBLE under the live config: the gate refuses to start Newton inside the
# clog wall, so an infeasible set measures nothing. a20/a50 `_attr_gen` are certified at the
# live k=4 (zero cert drift); the a*_map2_feas_* sets were certified at k=3 and land 2 agents
# inside an obstacle here. a10_map2_feas_b0 drifts on k but re-checks feasible.
#
# ad0/ad1/ad2 exist for one reason: `make_attraction_groups` never reuses an agent, so a set of
# 2-agent groups has pairing degree 1 everywhere and any per-degree weighting is a no-op on it.
# The three carry 3- and 4-agent groups (degree 2 and 3) over the SAME 10 agents -- identical
# geometry, identical feasibility certificate, only `attraction_constraints` differs -- so a
# difference between them is attributable to the group structure alone.
SCALES = [("a10", "a10_map2_feas_b0"), ("a20", "a20_attr_gen"), ("a50", "a50_attr_gen"),
          ("ad0", "a10_attrdeg"), ("ad1", "a10_ad_1213"), ("ad2", "a10_ad_2213")]
ATTR = [("attr", "1,1,1,1,1,1,1,1"), ("noattr", "1,1,1,1,1,0,1,1")]
THREADS = 48
PY = "/opt/conda/envs/crw/bin/python"   # the env that carries polysolve

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tag", required=True, help="variant name, e.g. base / novmin / ipcwall")
ap.add_argument("--scales", default=None,
                help="comma-separated subset of a10,a20,a50,ad0,ad1,ad2 (default: all of them)")
ap.add_argument("--vs", default=None, help="baseline tag to diff against in the report")
ap.add_argument("--report", action="store_true", help="only summarise existing logs")
ap.add_argument("--set", action="append", default=[], metavar="'K: V'",
                help="YAML line appended verbatim to every cell snapshot, so it wins over the same "
                     "key earlier in the file (repeatable). Quote it: --set 'tol_full: 1.0e-8'")
args = ap.parse_args()

_want = set(args.scales.split(",")) if args.scales else {sc for sc, _ in SCALES}
CELLS = [(f"{args.tag}_{sc}_{an}", stem, w)
         for sc, stem in SCALES if sc in _want for an, w in ATTR]


def run() -> None:
    base_txt = Path("config.yml").read_text()
    base_txt = re.sub(r"^agents_init_path:.*$", "", base_txt, flags=re.M)
    extra = "\n".join(args.set)
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS),
               OPENBLAS_NUM_THREADS=str(THREADS), NUMEXPR_NUM_THREADS=str(THREADS))
    procs = []
    for name, stem, w in CELLS:
        out = MATH / "logs" / name
        out.mkdir(parents=True, exist_ok=True)
        cfg = out / "cfg_in.yml"
        cfg.write_text(f"{base_txt}\nagents_init_path: agents/{stem}.json\n{extra}\n")
        p = subprocess.Popen(
            [PY, "optimizer5.py", "--out_dir", str(out), "--config", str(cfg),
             "--weights", w, "--no_render"],
            stdout=open(out / "stdout.log", "w"), stderr=subprocess.STDOUT, env=env)
        procs.append((name, p))
        print(f"launched {name} pid={p.pid}", flush=True)
    print(f"--- {len(procs)} cells running ---", flush=True)
    for name, p in procs:
        print(f"done {name} rc={p.wait()}", flush=True)


def read_cell(name: str) -> dict | None:
    """Facts a verdict may rest on, straight from the run's own artefacts."""
    d = MATH / "logs" / name
    sp, log = d / "solo_once_summary.json", d / "run.log"
    if not sp.is_file():
        return None
    s = json.loads(sp.read_text())
    txt = log.read_text(errors="ignore") if log.is_file() else ""
    it3 = re.search(r"\[full\] done it=(\d+)", txt)
    gate = re.findall(r"initial_infeasible", txt)
    return {
        "E_before": s["E_before"], "E_after": s["E_after"],
        "gnorm": s["gnorm_after_full"], "wall_s": s["wall_s"],
        "it3": int(it3.group(1)) if it3 else None,
        "status": (s.get("stage_status") or {}).get("round3", "?"),
        "dead": len(gate),
        "blk_stuck": sum(1 for b in s["joint_log"] if b["gnorm"] > 1e-6),
        "n_blk": len(s["joint_log"]),
    }


def report() -> None:
    rows = {name: read_cell(name) for name, _, _ in CELLS}
    ref = {name: read_cell(name.replace(args.tag, args.vs, 1)) for name, _, _ in CELLS} if args.vs else {}
    hdr = f"{'cell':22} {'E_after':>12} {'‖∇E‖':>10} {'it3':>5} {'status':>14} {'stuck':>7} {'wall_s':>9}"
    if args.vs:
        hdr += f" {'ΔE%':>8} {'Δwall%':>8}"
    print(f"\n# variant `{args.tag}`" + (f"  vs `{args.vs}`" if args.vs else "") + "\n")
    print(hdr)
    print("-" * len(hdr))
    for name, _, _ in CELLS:
        r = rows[name]
        if r is None:
            print(f"{name:22} {'(running / no summary yet)':>12}")
            continue
        line = (f"{name:22} {r['E_after']:>12.4e} {r['gnorm']:>10.2e} {str(r['it3']):>5} "
                f"{r['status']:>14} {r['blk_stuck']}/{r['n_blk']:<5} {r['wall_s']:>9.0f}")
        b = ref.get(name)
        if b:
            line += f" {100 * (r['E_after'] - b['E_after']) / abs(b['E_after']):>+7.2f}% "
            line += f"{100 * (r['wall_s'] - b['wall_s']) / b['wall_s']:>+7.2f}%"
        print(line)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULT_DIR / f"ab_{args.tag}.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"\nwrote {out}")


if not args.report:
    run()
report()
