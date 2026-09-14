"""What actually drives a run: effective config + resolved sampling + the binary that runs it.

This is the single source for the numbers quoted in ENERGY_DERIVATION_EN.md (§9.2 traceability
table, §11 implementation version). It reads CONFIG *after* an optional `--config` override, so
what it prints is what a run with the same override would use -- not what config.yml says.

    python checks/diag_effective_config.py [--config tmp/cfg_x.yml] [--tag NAME]

T01 asserts the resolved quantities match what the code really builds: wall/len sample counts,
the collision grid, the viz grid, and the pinned-DOF count.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as imeta
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import CONFIG  # noqa: E402

import grad_hess_cpp as ghc  # noqa: E402
import optimizer5 as o5  # noqa: E402
import traj_init  # noqa: E402

RESULT_DIR = Path("/apdcephfs_cq11/share_4502729/yiboliu/result")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent.parent)
    return out.stdout.strip()


def environment() -> dict:
    import scipy
    import torch

    ext = Path(ghc._cpp.__file__)
    return {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "polyfem_polysolve": imeta.version("polyfem-polysolve"),
        "cpp_extension": str(ext),
        "cpp_extension_mtime": datetime.fromtimestamp(ext.stat().st_mtime).isoformat(timespec="seconds"),
        "cpp_extension_sha256_16": _sha256(ext),
    }


def provenance() -> dict:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_head": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "git_dirty_files": len([ln for ln in _git("status", "--porcelain").splitlines() if ln]),
        "config_yml_diff_vs_head": _git("diff", "--stat", "math/config.yml").replace("\n", " ") or "(clean)",
    }


def resolved(pb) -> dict:
    n = len(pb.n_cgs)
    cfg_coll = int(CONFIG.get("coll_n_t", 0))
    return {
        "n_agents": n,
        "n_cg_range": [int(min(pb.n_cgs)), int(max(pb.n_cgs))],
        "n_cd_range": [int(min(pb.n_cds)), int(max(pb.n_cds))],
        "dof_full": int(pb._x_full.size),
        "dof_free": int(pb._mask.sum()),
        "dof_pinned": int(pb._x_full.size) - int(pb._mask.sum()),
        "k_sp": int(pb._meta["k_sp"]),
        "k_tmp": int(pb._meta["k_tmp"]),
        "reparam": pb.reparam,
        "backend": pb.backend,
        "cpp_available": bool(ghc.available()),
        "coll_n_t_config": cfg_coll,
        "coll_n_t_effective": int(traj_init.coll_n_t(pb.coll_horizon)),
        "t_coll_nodes": int(pb.t_coll.numel()),
        "t_coll_range": [float(pb.t_coll[0]), float(pb.t_coll[-1])],
        "wall_n_samples_config": int(CONFIG["wall_n_samples"]),
        "wall_n_samples_built": int(ghc._WALL_N),
        "len_n_samples_config": int(CONFIG["len_n_samples"]),
        "len_n_samples_built": int(ghc._S_LEN.size),
        "viz_n_t_config": int(CONFIG["viz_n_t"]),
        "viz_n_t_built": int(pb.t.numel()),
        "viz_n_s_config": int(CONFIG["viz_n_s"]),
        "viz_n_s_built": int(pb.s.numel()),
        "attr_n_t": int(pb._kw["attr_n_t"]),
        "t_attr_nodes": int(pb.t_attr.numel()),
        "t_attr_windows": [[list(map(int, ids)), float(t0), float(t1)]
                           for ids, t0, t1 in pb.attraction_constraints],
    }


def inputs() -> dict:
    init = Path(CONFIG["agents_init_path"])
    if not init.is_absolute():
        init = Path(__file__).resolve().parent.parent / init
    mp = Path(CONFIG["map_path"])
    if not mp.is_absolute():
        mp = Path(__file__).resolve().parent.parent / mp
    return {
        "agents_init_path": str(init),
        "agents_init_sha256_16": _sha256(init),
        "map_path": str(mp),
        "map_sha256_16": _sha256(mp),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default=None, help="override merged over config.yml")
    ap.add_argument("--tag", type=str, default=None, help="output filename tag")
    args = ap.parse_args()

    if args.config is not None:
        CONFIG.update(yaml.safe_load(Path(args.config).read_text()) or {})

    t0 = time.perf_counter()
    cgs, cds, p_stars, attr = o5.load_init_agents()
    pb = o5.Problem(cgs, cds, p_stars, attr, list(CONFIG["weights"]), float(CONFIG["coll_horizon"]))
    r = resolved(pb)

    doc = {
        "provenance": provenance(),
        "environment": environment(),
        "effective_config": dict(sorted(CONFIG.items(), key=lambda kv: kv[0])),
        "resolved": r,
        "inputs": inputs(),
    }

    print(json.dumps(doc, indent=2, default=str))

    # ---- T01: the resolved quantities must be what the code really built ----
    checks = [
        ("wall_n_samples", r["wall_n_samples_config"], r["wall_n_samples_built"]),
        ("len_n_samples", r["len_n_samples_config"], r["len_n_samples_built"]),
        ("coll_n_t", r["coll_n_t_effective"], r["t_coll_nodes"]),
        ("viz_n_t", r["viz_n_t_config"], r["viz_n_t_built"]),
        ("viz_n_s", r["viz_n_s_config"], r["viz_n_s_built"]),
        ("pinned_dof", 3 * r["n_agents"], r["dof_pinned"]),
    ]
    print("\nT01 config vs built:")
    bad = 0
    for name, want, got in checks:
        ok = want == got
        bad += 0 if ok else 1
        print(f"  {name:<16} config={want:<8} built={got:<8} {'OK' if ok else 'MISMATCH'}")
    if r["backend"] == "cpp":
        ok = r["cpp_available"]
        bad += 0 if ok else 1
        print(f"  {'backend':<16} config=cpp      built={'cpp' if ok else 'MISSING'}   "
              f"{'OK' if ok else 'MISMATCH'}")
    if r["coll_n_t_config"] == 0:
        print(f"  NOTE coll_n_t is auto (config=0) -> {r['coll_n_t_effective']} nodes, from "
              f"coll_n_t's resolution heuristic (n >= 1 + 2*H*v_max/coll_tau). It is a "
              f"nominal-speed bound, not a safety theorem or continuous CCD.")

    tag = args.tag or f"{Path(CONFIG['agents_init_path']).stem}"
    out = RESULT_DIR / f"effective_config_{tag}.json"
    out.write_text(json.dumps(doc, indent=2, default=str) + "\n")
    print(f"\nwrote {out}   ({time.perf_counter() - t0:.1f}s)")
    print(f"{'ALL OK' if bad == 0 else f'{bad} MISMATCH'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
