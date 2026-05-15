"""One-shot runner: list log dirs per *condition* (e.g. full / no-info / no-dialog),
then run all analysis scripts. Curves (KDE, density variance, Plotly variance) are
overlaid on one figure per metric; g(r) uses stacked subplots with a shared color
scale.

Usage:

    # 1) edit ``SCENARIO_GROUPS`` below and run:
    python run_all.py

    # 2) JSON mapping condition -> list of log dirs (same as in-code dict):
    python run_all.py --json expnames.json

    # 3) single-condition list (backward compatible): pick one key from JSON
    python run_all.py --json expnames.json --label Ours

    # 4) pass directories on the command line (single group ``CLI``)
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
import kinematics  # noqa: E402


LOG_ROOT = "/home/liuyibo/myrepo/crowds-llm/crowds-SA/world/logs"

# 三组：full 模型 / no information / nodialog — 各组内多个 run 会先平均再画到同一张图
SCENARIO_GROUPS: dict[str, list[str]] = {
    "full": [
        f"{LOG_ROOT}/run_t2_20260512_154621",
        f"{LOG_ROOT}/run_t2_20260512_035414",
        f"{LOG_ROOT}/run_t2_20260512_035459",
    ],
    "no information": [
        f"{LOG_ROOT}/run_t2_20260512_172227",
        f"{LOG_ROOT}/run_t2_20260512_192439",
        f"{LOG_ROOT}/run_t2_20260512_190413",
    ],
    "nodialog": [
        f"{LOG_ROOT}/run_t2_20260513_000627",
        f"{LOG_ROOT}/run_t2_20260513_000733",
        f"{LOG_ROOT}/run_t2_20260513_000755",
    ],
}


def _resolve_scenarios(args: argparse.Namespace) -> list[str] | dict[str, list[str]]:
    if args.dirs:
        return list(args.dirs)
    if args.json:
        with open(args.json) as f:
            blob = json.load(f)
        if args.label:
            if not isinstance(blob, dict):
                raise SystemExit("--label requires a JSON object (dict), not a list")
            if args.label not in blob:
                raise SystemExit(f"label {args.label!r} not in {args.json}")
            return list(blob[args.label])
        if isinstance(blob, list):
            return list(blob)
        if isinstance(blob, dict) and blob and all(
            isinstance(v, list) for v in blob.values()
        ):
            return {str(k): list(v) for k, v in blob.items()}
        first = next(iter(blob))
        return list(blob[first])
    return dict(SCENARIO_GROUPS)


def _print_scenarios(scenarios: list[str] | dict[str, list[str]]) -> None:
    if isinstance(scenarios, dict):
        print(f"[run_all] {len(scenarios)} condition(s):")
        for cond, dirs in scenarios.items():
            print(f"  [{cond}] {len(dirs)} scenario(s)")
            for d in dirs:
                print(f"    - {d}")
    else:
        print(f"[run_all] {len(scenarios)} scenario(s) (single group):")
        for d in scenarios:
            print(f"  - {d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "dirs",
        nargs="*",
        help="scenario log dirs (single group; overrides SCENARIO_GROUPS / --json)",
    )
    ap.add_argument(
        "--json",
        default=None,
        help="JSON: list of dirs, or {condition: [dirs...]} for overlaid curves",
    )
    ap.add_argument(
        "--label",
        default=None,
        help="pick one key from --json dict -> single-group list (optional)",
    )
    ap.add_argument("--imgs-dir", default=str(HERE / "imgs"))
    ap.add_argument("--imgs2-dir", default=str(HERE / "imgs2"))
    args = ap.parse_args()

    scenarios = _resolve_scenarios(args)
    if not scenarios:
        raise SystemExit("no scenarios provided")
    if isinstance(scenarios, dict) and not any(scenarios.values()):
        raise SystemExit("SCENARIO_GROUPS / JSON has no log dirs")

    _print_scenarios(scenarios)

    print("\n[run_all] === annd ===")
    annd.run(scenarios, out_dir=args.imgs_dir)

    print("\n[run_all] === kinematics (jerk / curvature / metabolic) ===")
    kinematics.run(scenarios, out_dir=args.imgs_dir)

    print("\n[run_all] === densityvar (matplotlib) ===")
    densityvar.run(scenarios, out_dir=args.imgs2_dir, show=False)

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
