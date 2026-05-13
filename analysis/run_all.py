"""One-shot runner: list your world/run_t2.py log dirs once, then run all
analysis scripts (annd, densityvar, densityvar2) on the same set, scenario-
averaged. Each metric script writes its own figures to ``imgs/`` / ``imgs2/``
under the analysis folder.

Usage:

    # 1) just edit SCENARIOS below and run:
    python run_all.py

    # 2) or pass a JSON file mapping a label -> list[str]
    python run_all.py --json expnames.json --label Ours

    # 3) or pass directories on the command line
    python run_all.py /path/to/log1 /path/to/log2 ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Make sure matplotlib never tries to pop a window when run from the CLI.
os.environ.setdefault("MPLBACKEND", "Agg")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import annd  # noqa: E402
import densityvar  # noqa: E402
import densityvar2  # noqa: E402


LOG_ROOT = "/home/liuyibo/myrepo/crowds-llm/crowds-SA/world/logs"
# SCENARIOS: list[str] = [
#     # ↓↓↓ 列出你所有跑过的 Ours 场景 log 目录 ↓↓↓
#     f"{LOG_ROOT}/run_t2_20260512_154621",
#     f"{LOG_ROOT}/run_t2_20260512_035414",
#     f"{LOG_ROOT}/run_t2_20260512_035459"
# ]

SCENARIOS: list[str] = [
    # ↓↓↓ 列出你所有跑过的 Ours 场景 log 目录 ↓↓↓
    f"{LOG_ROOT}/run_t2_20260512_172227",
    f"{LOG_ROOT}/run_t2_20260512_192439",
    f"{LOG_ROOT}/run_t2_20260512_190413"
]

def _resolve_scenarios(args: argparse.Namespace) -> list[str]:
    if args.dirs:
        return list(args.dirs)
    if args.json:
        with open(args.json) as f:
            blob = json.load(f)
        if args.label:
            if args.label not in blob:
                raise SystemExit(f"label {args.label!r} not in {args.json}")
            return list(blob[args.label])
        # accept either {"Ours": [...]} or just [...]
        if isinstance(blob, list):
            return list(blob)
        # take first key
        first = next(iter(blob))
        return list(blob[first])
    return list(SCENARIOS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs", nargs="*",
                    help="scenario log dirs (overrides SCENARIOS / --json)")
    ap.add_argument("--json", default=None,
                    help="JSON file with scenario list (or {label: list})")
    ap.add_argument("--label", default="Ours",
                    help="key to pick from --json when it's a dict (default: Ours)")
    ap.add_argument("--imgs-dir", default=str(HERE / "imgs"))
    ap.add_argument("--imgs2-dir", default=str(HERE / "imgs2"))
    args = ap.parse_args()

    scenarios = _resolve_scenarios(args)
    if not scenarios:
        raise SystemExit("no scenarios provided")

    print(f"[run_all] {len(scenarios)} scenario(s):")
    for d in scenarios:
        print(f"  - {d}")

    print("\n[run_all] === annd ===")
    annd.run(scenarios, out_dir=args.imgs_dir)

    print("\n[run_all] === densityvar (matplotlib) ===")
    densityvar.run(scenarios, out_dir=args.imgs2_dir)

    print("\n[run_all] === densityvar2 (plotly) ===")
    densityvar2.run(scenarios, out_dir=args.imgs_dir, show=False)

    print("\n[run_all] done. outputs:")
    for d in (args.imgs_dir, args.imgs2_dir):
        if not os.path.isdir(d):
            continue
        print(f"  {d}/")
        for name in sorted(os.listdir(d)):
            print(f"    {name}")


if __name__ == "__main__":
    main()
