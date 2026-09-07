"""Launch the 3 benchmark runs NOT covered by run_bench.py, then aggregate ALL 15.

run_bench.py already fired the 12 stems
  a10_map2_feas_{b0,share1,share2}, a20_map2_feas_{attr,share1,share2},
  a50_map2_feas_{attr,share1,share2}, a100_map2_feas_{attr,share1,share2}
We must NOT restart those. This script only launches the 3 missing ones:
  agents_small_short_map2, a100_map2_feas_attr10, a100_map2_feas
and once everything (the 12 in flight + these 3) has finished, globs every
logs/bench_*/solo_once_summary.json and writes a single summary file.

Usage (from math/, inside the crw env):
  nohup python checks/run_bench_extra.py > /tmp/runbench_extra.out 2>&1 &
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

MATH = Path(__file__).resolve().parent.parent
os.chdir(MATH)

BASE = "config.yml"
OLD_PATH_LINE = "agents_init_path: agents/a100_map2_feas_attr.json"

# The 12 stems run_bench.py owns (used only for the final aggregation / completeness check).
BENCH_STEMS = [
    "a10_map2_feas_b0", "a10_map2_feas_share1", "a10_map2_feas_share2",
    "a20_map2_feas_attr", "a20_map2_feas_share1", "a20_map2_feas_share2",
    "a50_map2_feas_attr", "a50_map2_feas_share1", "a50_map2_feas_share2",
    "a100_map2_feas_attr", "a100_map2_feas_share1", "a100_map2_feas_share2",
]
# The 3 stems ONLY this script launches.
EXTRA_STEMS = [
    "agents_small_short_map2",
    "a100_map2_feas_attr10",
    "a100_map2_feas",
]
ALL_STEMS = BENCH_STEMS + EXTRA_STEMS
THREADS = 24
POLL_TIMEOUT_S = 6 * 3600  # generous; 100-agent runs can take a while


def _n_agents(stem: str) -> int:
    p = MATH / "agents" / f"{stem}.json"
    if not p.exists():
        return -1
    try:
        return len(json.loads(p.read_text()).get("agents", []))
    except Exception:
        return -1


def main() -> None:
    env = dict(os.environ)
    env.update({
        "OMP_NUM_THREADS": str(THREADS),
        "OPENBLAS_NUM_THREADS": str(THREADS),
        "MKL_NUM_THREADS": str(THREADS),
        "NUMEXPR_NUM_THREADS": str(THREADS),
    })
    base_txt = Path(BASE).read_text()
    assert OLD_PATH_LINE in base_txt, f"anchor line not found in {BASE}"

    procs = []
    for stem in EXTRA_STEMS:
        cfg = MATH / f"checks/.bench_cfg_{stem}.yml"
        cfg.write_text(base_txt.replace(OLD_PATH_LINE, f"agents_init_path: agents/{stem}.json"))
        out = MATH / "logs" / f"bench_{stem}"
        out.mkdir(parents=True, exist_ok=True)
        p = subprocess.Popen(
            [sys.executable, "optimizer5.py", "--out_dir", str(out), "--config", str(cfg)],
            stdout=open(str(out / "stdout.log"), "w"), stderr=subprocess.STDOUT, env=env,
        )
        procs.append((stem, p))
        print(f"launched {stem} pid={p.pid}", flush=True)

    print(f"--- {len(procs)} extra runs launched; waiting for them ---", flush=True)
    for stem, p in procs:
        rc = p.wait()
        print(f"extra done {stem} rc={rc}", flush=True)

    # Now wait for the in-flight bench sweep (the 12) to also finish, by polling for summaries.
    print("--- waiting for all bench runs to produce solo_once_summary.json ---", flush=True)
    t0 = time.time()
    while time.time() - t0 < POLL_TIMEOUT_S:
        ready = {
            s for s in ALL_STEMS
            if (MATH / "logs" / f"bench_{s}" / "solo_once_summary.json").exists()
        }
        missing = [s for s in ALL_STEMS if s not in ready]
        if not missing:
            break
        time.sleep(30)
    else:
        print("WARNING: poll timeout reached; aggregating whatever is ready", flush=True)

    _aggregate()


def _aggregate() -> None:
    rows = []
    for stem in ALL_STEMS:
        sd = MATH / "logs" / f"bench_{stem}"
        sj = sd / "solo_once_summary.json"
        n = _n_agents(stem)
        row = {"stem": stem, "n_agents": n, "done": sj.exists()}
        if sj.exists():
            try:
                d = json.loads(sj.read_text())
            except Exception as e:
                row["error"] = f"bad json: {e}"
                rows.append(row)
                continue
            for k in ("E_before", "E_after_solo", "E_after_joint", "gnorm_after_joint",
                      "E_after", "gnorm_after_full", "wall_s", "hess_nnz"):
                row[k] = d.get(k)
        rows.append(row)

    # JSON
    summary_json = MATH / "logs" / "bench_SUMMARY.json"
    summary_json.write_text(json.dumps(rows, indent=2) + "\n")

    # Markdown table
    lines = ["# Benchmark summary (current code, config.yml)", "",
             f"generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
             "| stem | n | E_before | E_after_solo | E_after_joint | "
             "gnorm_joint | E_after(full) | gnorm_full | wall_s | hess_nnz | done |"]
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["done"]:
            lines.append(
                f"| {r['stem']} | {r['n_agents']} | {r.get('E_before'):.4e} | "
                f"{r.get('E_after_solo'):.4e} | {r.get('E_after_joint'):.4e} | "
                f"{r.get('gnorm_after_joint'):.4e} | {r.get('E_after'):.4e} | "
                f"{r.get('gnorm_after_full'):.4e} | {r.get('wall_s'):.1f} | "
                f"{r.get('hess_nnz')} | yes |")
        else:
            lines.append(f"| {r['stem']} | {r['n_agents']} | - | - | - | - | - | - | - | - | **NO** |")
    lines.append("")
    summary_md = MATH / "logs" / "bench_SUMMARY.md"
    summary_md.write_text("\n".join(lines) + "\n")
    print(f"wrote {summary_json} and {summary_md} ({sum(r['done'] for r in rows)}/{len(rows)} ready)",
          flush=True)


if __name__ == "__main__":
    main()
