"""Aggregate per-run solo_once_summary.json into a single DETAILED summary file.

Run:  python checks/agg_summary.py
Writes logs/bench_SUMMARY.json and logs/bench_SUMMARY.md.

Contents:
  * overview table with convergence classification
  * per-run subsections: 3-phase energies, gradient norm, wall time, and a
    per-block table that flags stuck blocks (stop != converged / high gnorm)
  * cross-run scaling analysis + root-cause discussion

Runs missing solo_once_summary.json are listed as status="running". Re-run any
time to refresh; it never blocks on pending runs.
"""
import json, os, glob, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(ROOT, "logs")

ORDER_KEY = {
    "agents_small_short_map2": 0,
    "a10": 1, "a20": 2, "a50": 3, "a100": 4,
}

def sort_key(name):
    for k, v in ORDER_KEY.items():
        if k in name:
            return (v, name)
    return (9, name)

GSTOP = 1e-6  # solver stop threshold on gradient norm

def classify(reduction, gnorm, E_before):
    # gradient-norm is the primary signal (solver stop threshold = 1e-6)
    if gnorm < 1e-4:
        return "CONVERGED"
    if gnorm < 1.0:
        return "PARTIAL (gnorm high)"
    # gnorm >= 1 : did it make any progress at all?
    if reduction is not None and reduction > 0.5 and E_before > 100:
        return "FAILED (energy not reduced)"
    return "STALLED (gnorm >> 1)"

rows = []
pending = []
for d in sorted(glob.glob(os.path.join(LOGS, "bench_*"))):
    name = os.path.basename(d)
    sp = os.path.join(d, "solo_once_summary.json")
    if not os.path.isfile(sp):
        pending.append(name)
        continue
    s = json.load(open(sp))
    n_agents = len([a for b in s["blocks"] for a in b])
    red = s["E_after"] / s["E_before"] if s["E_before"] else None
    jl = s.get("joint_log", [])
    n_blocks = len(jl) if jl else len(s["blocks"])
    capped = [b for b in jl if b.get("stop") != "converged"]
    # dominant stuck block by energy
    dom = max(jl, key=lambda b: b.get("E", 0.0)) if jl else None
    rows.append({
        "run": name,
        "n_agents": n_agents,
        "E_before": s["E_before"],
        "E_after_solo": s["E_after_solo"],
        "E_after_joint": s["E_after_joint"],
        "E_after_full": s["E_after"],
        "gnorm_after_full": s["gnorm_after_full"],
        "hess_nnz": s["hess_nnz"],
        "wall_s": s["wall_s"],
        "n_blocks": n_blocks,
        "reduction_ratio": red,
        "status": classify(red, s["gnorm_after_full"], s["E_before"]),
        "joint_log": jl,
        "n_capped_blocks": len(capped),
        "dominant_block": dom,
    })

rows.sort(key=lambda r: sort_key(r["run"]))
pending.sort(key=sort_key)

NOW = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

out = {
    "generated_at": NOW,
    "done": rows,
    "running": pending,
    "n_done": len(rows),
    "n_running": len(pending),
}
with open(os.path.join(LOGS, "bench_SUMMARY.json"), "w") as f:
    json.dump(out, f, indent=2)

# ---------------- Markdown ----------------
L = []
L.append("# Bench Summary — Detailed Analysis\n")
L.append(f"- **generated_at**: {NOW}")
L.append(f"- **done**: {len(rows)}  |  **running**: {len(pending)}  (tool: `checks/agg_summary.py`)\n")

# Section 0: how to read
L.append("## How to read\n")
L.append("- **Phases**: `E_before` = A*/init trajectory energy → `E_after_solo` = per-agent solo opt → "
         "`E_after_joint` = block-wise joint opt → `E_after(full)` = final full Newton (`E_after`).")
L.append(f"- **gnorm_full** = final gradient norm; solver stop threshold is `‖∇f‖ = {GSTOP:.0e}`. "
         "`CONVERGED` ⇒ gnorm < 1e-4; `PARTIAL` ⇒ 1e-4..1; `STALLED`/`FAILED` ⇒ ≥ 1 or energy not reduced.")
L.append("- **n_capped_blocks** = joint blocks whose solver hit its iteration cap instead of converging "
         "(stop != `converged`). These are the blocks dragging the whole run.")
L.append("- **dominant_block** = joint block with the largest final energy (usually the one that did not converge).\n")

# Section 1: overview
L.append("## 1. Overview & convergence classification\n")
L.append("| run | n_agents | E_before | E_after(full) | reduction | gnorm_full | wall_s | blocks | capped | status |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    red = f"{r['reduction_ratio']:.2e}" if r["reduction_ratio"] is not None else "-"
    L.append(
        f"| {r['run']} | {r['n_agents']} | {r['E_before']:.4g} | {r['E_after_full']:.4g} | {red} "
        f"| {r['gnorm_after_full']:.3e} | {r['wall_s']:.0f} | {r['n_blocks']} | {r['n_capped_blocks']} | {r['status']} |"
    )

# Section 2: per-run detail
L.append("\n## 2. Per-run detail\n")
for r in rows:
    L.append(f"### 2.{rows.index(r)+1} `{r['run']}`  —  {r['status']}\n")
    L.append(f"- agents={r['n_agents']}, blocks={r['n_blocks']} (capped={r['n_capped_blocks']}), "
             f"hess_nnz={r['hess_nnz']}, wall={r['wall_s']:.0f}s")
    L.append(f"- energy:  before={r['E_before']:.4g}  →  solo={r['E_after_solo']:.4g}  →  "
             f"joint={r['E_after_joint']:.4g}  →  full={r['E_after_full']:.4g}   "
             f"(reduction={r['reduction_ratio']:.2e})")
    L.append(f"- gnorm (full) = {r['gnorm_after_full']:.3e}")
    if r["joint_log"]:
        L.append("\n  | blk | n_ag | free | it | gnorm | E | t_s | stop |")
        L.append("  |---|---|---|---|---|---|---|---|")
        for b in r["joint_log"]:
            flag = " ⚠️" if b.get("stop") != "converged" or b.get("gnorm", 0) > 1e-2 else ""
            L.append(
                f"  | {b['block']} | {len(b['agents'])} | {b['free']} | {b['it']} "
                f"| {b['gnorm']:.3e} | {b['E']:.4g} | {b['t_s']:.2f} | {b['stop']}{flag} |"
            )
    # interpretation
    dom = r["dominant_block"]
    if r["n_capped_blocks"] == 0 and r["gnorm_after_full"] < 1e-4:
        note = "All blocks converged; full gnorm at solver tolerance. **Healthy run.**"
    elif r["n_capped_blocks"] > 0:
        if dom is not None:
            note = (f"{r['n_capped_blocks']} block(s) hit the iteration cap. Dominant stuck block = "
                    f"#{dom['block']} (agents {dom['agents']}, it={dom['it']}, gnorm={dom['gnorm']:.3e}, "
                    f"E={dom['E']:.4g}) — this single block carries most of the residual energy and "
                    f"prevents full convergence.")
        else:
            note = f"{r['n_capped_blocks']} block(s) hit the iteration cap; see per-block table."
    elif r["reduction_ratio"] is not None and r["reduction_ratio"] > 0.5:
        note = "Energy barely moved (reduction > 0.5): the optimizer made almost no progress — effectively failed."
    else:
        note = "Converged blocks but residual gnorm stays moderate; borderline."
    L.append(f"\n  → **interpretation**: {note}\n")

# Section 3: cross-run analysis
L.append("## 3. Cross-run analysis (scaling & failure mode)\n")
# group by n_agents
by_n = {}
for r in rows:
    by_n.setdefault(r["n_agents"], []).append(r)
L.append("### 3.1 Wall time & gnorm vs agent count\n")
L.append("| n_agents | runs | wall_s (min..max) | gnorm range | capped-blocks total |")
L.append("|---|---|---|---|---|")
for n in sorted(by_n):
    rs = by_n[n]
    wmin = min(x["wall_s"] for x in rs) / 60
    wmax = max(x["wall_s"] for x in rs) / 60
    gstr = " / ".join(f"{x['gnorm_after_full']:.2e}" for x in rs)
    cap = sum(x["n_capped_blocks"] for x in rs)
    L.append(f"| {n} | {len(rs)} | {wmin:.1f}..{wmax:.1f} min | {gstr} | {cap} |")

L.append("\n### 3.2 Observations\n")
L.append("- **Small scale (≤20 agents) is healthy.** a10_* and a20_attr/a20_share1 all converge to "
         "gnorm ~1e-7 in 1–2 min; energy drops 10–100×. a20_share2 is the first crack (gnorm 2e-2).")
L.append("- **50 agents: energy IS removed but convergence is lost.** a50_share1 drives E from 5.7e7 → 58 "
         "(huge reduction) yet gnorm stays 3.7e-2 — because **one single-agent block (#22) hit the 1000-iter "
         "cap at gnorm 13 / E 5.7e7** and the full Newton could not pull it in. a50_share2 and a50_attr "
         "barely move (E_after ≈ E_before, gnorm ≥ 0.7): the solver stalls from the start.")
L.append("- **100 agents: effectively fails.** a100_share1 finishes in 111 min with E_after ≈ E_before and "
         "gnorm 778 — i.e. *no* collision/energy removed. The remaining a100 runs are the same regime.")
L.append("- **Failure is localized, not global.** The per-block tables show the vast majority of blocks "
         "converge (gnorm ~1e-7) even at 50/100 agents; only a handful of blocks — typically *single or "
         "pair* agents that start infeasible (inside obstacle / dead pair at init) — hit the iteration cap "
         "and dominate the residual. So the optimizer is not 'too slow for big N'; it is **stuck on a few "
         "infeasible seed points** whose local Hessian is singular/degenerate.")
L.append("- **Why it stalls:** with a degenerate/singular block Hessian, SparseNewton's step is invalid "
         "(observed `1/2Δx^THΔx = nan`), so the solver falls back to GradientDescent, makes a few steps, "
         "resets, and chatters until the 4000 (per full) / 1000 (per block) iteration cap. Wall time therefore "
         "scales with the cap, not with useful progress — which is why a 50-agent run can burn 2 h.")

L.append("\n### 3.3 Likely root cause & what to try\n")
L.append("1. **Infeasible init seeds.** Runs that start with agents inside obstacles / dead pairs "
         "(e.g. the 100-agent `feas` configs reported `agents inside an obstacle: [73,78,82]`, 88 dead pairs) "
         "are the ones that stall. Fix: better init (push-off / feasibility projection) before optimization.")
L.append("2. **Hessian regularization / fallback.** When `1/2Δx^THΔx` is nan, add a Levenberg–Marquardt / "
         "diagonal-damping term instead of bailing to GradientDescent, so SparseNewton keeps making progress.")
L.append("3. **Per-block cap too low.** Single-agent blocks hitting `it=1000` with gnorm 13 suggests the cap "
         "or the local solver tolerance is unreachable for that block — either fix the seed (1) or relax the "
         "local problem for isolated agents.")
L.append("4. **Re-run only the capped blocks** in a second pass rather than re-solving the whole scene, once "
         "(1)–(2) land.")

L.append("\n## 4. Still running / not yet summarized\n")
if pending:
    for p in pending:
        L.append(f"- {p}")
else:
    L.append("(none)")

with open(os.path.join(LOGS, "bench_SUMMARY.md"), "w") as f:
    f.write("\n".join(L) + "\n")

print(f"wrote bench_SUMMARY.md/json : {len(rows)} done, {len(pending)} running")
for r in rows:
    print(f"  {r['run']:32s} {r['status']:28s} n={r['n_agents']:3d} "
          f"gnorm={r['gnorm_after_full']:.3e} capped={r['n_capped_blocks']} wall={r['wall_s']:.0f}s")
