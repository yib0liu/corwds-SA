"""Shared paths for saved experiments; flat legacy runs remain readable."""

import json
import re
from pathlib import Path


def artifact_group(name):
    name = Path(name).name
    suffix = Path(name).suffix
    if suffix == ".png":
        return "plots"
    if suffix in (".gif", ".mp4"):
        return "animations"
    if suffix == ".log":
        return "logs"
    if name in (
        "accepted_iterates.npz", "iterations.jsonl", "command.json",
        "source_command.json", "source_continuation.json", "continuation.json",
    ):
        return "history"
    if any(word in name for word in (
        "audit", "diagnostics", "activation", "effect", "resolution",
        "retention", "relocations", "recovery_record",
    )):
        return "checks"
    return ""


def artifact_path(directory, name):
    directory, name = Path(directory), Path(name)
    if len(name.parts) > 1 or not (directory / "layout.json").exists():
        return directory / name
    return directory / artifact_group(name) / name


def organize_run(directory):
    """Group finished-run products without changing controls or solver results.

    Core input/result files remain in the run root. Returns old/new paths so a
    collection migration can update links. Repeated calls are safe.
    """
    directory = Path(directory)
    if not (directory / "curves.npz").is_file():
        raise ValueError(f"Missing saved curves: {directory}")
    for group in ("plots", "animations", "checks", "history", "logs"):
        (directory / group).mkdir(exist_ok=True)
    moves = {}
    for source in sorted(directory.iterdir()):
        if not source.is_file():
            continue
        group = artifact_group(source.name)
        if not group:
            continue
        destination = directory / group / source.name
        if destination.exists():
            raise FileExistsError(f"Refusing to replace artifact: {destination}")
        moves[source] = destination
    for source, destination in moves.items():
        source.rename(destination)
    (directory / "layout.json").write_text(json.dumps({
        "version": 1,
        "core": ["results.json", "curves.npz", "initialization.json", "initialization.npz"],
        "plots": "Static figures",
        "animations": "Physical-time GIF and MP4",
        "checks": "Energy, derivative and feasibility reports",
        "history": "Accepted controls, iteration traces and continuation-stage data",
        "logs": "Solver and diagnostic logs",
    }, indent=2) + "\n")
    result_path = directory / "results.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if (directory / "history/accepted_iterates.npz").exists():
            result["accepted_iterates_file"] = "history/accepted_iterates.npz"
        result_path.write_text(json.dumps(result, indent=2) + "\n")
    report = directory / "REPORT.md"
    if report.exists():
        def update_link(match):
            target = directory / match.group(1)
            moved = moves.get(target)
            return "](" + (str(moved.relative_to(directory)) if moved else match.group(1)) + ")"
        report.write_text(re.sub(r"\]\(([^)]+)\)", update_link, report.read_text()))
    return moves


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    for parent in args.directories:
        runs = [parent] if (parent / "curves.npz").exists() else sorted(
            p.parent for p in parent.rglob("curves.npz")
            if (p.parent / "initialization.json").exists()
        )
        for run in runs:
            print(run, len(organize_run(run)), "artifacts organized")
