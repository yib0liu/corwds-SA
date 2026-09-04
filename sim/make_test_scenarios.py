"""Build the sim test scenarios: sim/files/t10 and sim/files/t100.

t10  : 30x30 open room, hand-written agents.json (already in the repo).
t100 : 50x50 room with a few interior blocks, 100 agents generated here with
         * a wide spread of path lengths (short hops to full-diagonal hauls),
         * several SHARED goals (4-8 agents per landmark) so the barrier has to
           spread them around the anchor instead of stacking them,
         * starts kept apart (the clog barrier is strict at t=0).

  python sim/make_test_scenarios.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parent
S = 50                      # world is S x S, walls on the border


def build_map() -> np.ndarray:
    occ = np.zeros((S, S), dtype=int)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = 1
    # a few interior blocks so A* actually has to route around something
    for r0, r1, c0, c1 in (
        (12, 18, 12, 18),
        (12, 18, 32, 38),
        (32, 38, 12, 18),
        (32, 38, 32, 38),
        (23, 27, 22, 28),
    ):
        occ[r0:r1, c0:c1] = 1
    return occ


def free_cells(occ: np.ndarray, margin: int = 2) -> list[tuple[float, float]]:
    """(x, y) = (col, row) cells that are free and at least `margin` from any wall."""
    out = []
    for r in range(margin, S - margin):
        for c in range(margin, S - margin):
            if occ[max(0, r - margin):r + margin + 1, max(0, c - margin):c + margin + 1].any():
                continue
            out.append((float(c), float(r)))
    return out


def main() -> None:
    occ = build_map()
    out_dir = SIM / "files" / "t100"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "map.txt").write_text(
        "\n".join(" ".join(str(v) for v in row) for row in occ) + "\n"
    )

    # landmarks, several of them shared on purpose
    anchors = {
        "plaza":   [25.0, 25.0],      # centre-ish, ringed by the interior blocks
        "north":   [25.0, 4.0],
        "south":   [25.0, 45.0],
        "east":    [45.0, 25.0],
        "west":    [4.0, 25.0],
        "nw_cafe": [8.0, 8.0],
        "se_dock": [42.0, 42.0],
    }
    (out_dir / "anchors.json").write_text(json.dumps(anchors, indent=2) + "\n")

    rng = np.random.default_rng(20260903)
    pool = free_cells(occ)
    rng.shuffle(pool)

    # how many agents head for each landmark: heavy sharing on plaza / north / east
    plan = (["plaza"] * 8 + ["north"] * 6 + ["east"] * 6 + ["south"] * 5 + ["west"] * 5
            + ["nw_cafe"] * 4 + ["se_dock"] * 4)
    plan += [None] * (100 - len(plan))       # the rest get a random explicit end
    rng.shuffle(plan)

    min_start_sep = 2.0
    starts: list[tuple[float, float]] = []
    agents = []
    for i, goal in enumerate(plan):
        # pick a start far enough from the ones already taken AND from its own goal
        target = np.asarray(anchors[goal], dtype=np.float64) if goal else None
        chosen = None
        for cand in pool:
            p = np.asarray(cand, dtype=np.float64)
            if any(float(np.linalg.norm(p - np.asarray(s))) < min_start_sep for s in starts):
                continue
            if target is not None and float(np.linalg.norm(p - target)) < 8.0:
                continue        # keep a real path to walk
            chosen = cand
            break
        if chosen is None:
            raise RuntimeError(f"agent {i}: no start left (min_start_sep={min_start_sep})")
        pool.remove(chosen)
        starts.append(chosen)

        ag = {"start": [chosen[0], chosen[1]], "fixed": False,
              "personality": f"T{i}. Test agent {i}."}
        if goal:
            ag["goal"] = goal
        else:
            # explicit end: another free cell, distance spread over a wide range
            want = float(rng.uniform(6.0, 0.8 * S))
            best, best_err = None, 1e18
            for cand in pool[:400]:
                err = abs(float(np.linalg.norm(np.asarray(cand) - np.asarray(chosen))) - want)
                if err < best_err:
                    best, best_err = cand, err
            ag["goal"] = ""
            ag["end"] = [best[0], best[1]]
        agents.append(ag)

    (out_dir / "agents.json").write_text(json.dumps(agents, indent=2) + "\n")
    (out_dir / "env.txt").write_text(
        f"A {S}x{S} hall with border walls and five interior blocks. Landmarks: "
        f"{', '.join(anchors)}. Many agents deliberately share a landmark, so the collision "
        f"barrier has to park them around it rather than on top of each other.\n"
    )

    # report the spread we ended up with
    d = []
    for ag in agents:
        s = np.asarray(ag["start"], dtype=np.float64)
        e = np.asarray(anchors[ag["goal"]] if ag.get("goal") else ag["end"], dtype=np.float64)
        d.append(float(np.linalg.norm(s - e)))
    d = np.asarray(d)
    shared: dict[str, int] = {}
    for ag in agents:
        if ag.get("goal"):
            shared[ag["goal"]] = shared.get(ag["goal"], 0) + 1
    print(f"wrote {out_dir}  ({len(agents)} agents)")
    print(f"  straight-line start->goal: min={d.min():.1f} med={np.median(d):.1f} "
          f"max={d.max():.1f} m")
    print(f"  shared goals: {shared}  (explicit ends: {sum(1 for a in agents if 'end' in a)})")
    P = np.asarray([a["start"] for a in agents])
    D = np.linalg.norm(P[:, None] - P[None, :], axis=-1) + np.eye(len(P)) * 1e9
    print(f"  min start-start distance = {D.min():.2f}")


if __name__ == "__main__":
    main()
