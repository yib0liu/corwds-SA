from __future__ import annotations

import numpy as np


def _proximity_groups(xy: np.ndarray, r: float) -> list[list[int]]:
    """Undirected graph: edge if dist < r; return connected components with ≥2 nodes."""
    N = xy.shape[0]
    d = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    used = np.zeros(N, dtype=bool)
    groups: list[list[int]] = []
    for i in range(N):
        if used[i]:
            continue
        mates = np.where((d[i] < r) & ~used)[0]
        if mates.size == 0:
            continue
        g = [int(i), *map(int, mates)]
        used[g] = True
        groups.append(g)
    return groups

def _uf_disjoint_groups(
    n_agents: int,
    cliques: list[list[int]],
    min_size: int = 1,
) -> list[list[int]]:
    """Union-find; each clique fully links its vertices. Return groups of
    size ≥ ``min_size`` (set ``min_size=1`` to also return singletons)."""
    parent = list(range(n_agents))
    size = [1] * n_agents

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]

    for g in cliques:
        if len(g) < 2:
            continue
        a0 = g[0]
        for b in g[1:]:
            union(a0, b)
    buckets: dict[int, list[int]] = {}
    for i in range(n_agents):
        r = find(i)
        buckets.setdefault(r, []).append(i)
    out = [sorted(v) for v in buckets.values() if len(v) >= min_size]
    out.sort(key=lambda x: x[0])
    return out


def temporal_spatial_clusters(
    pos: np.ndarray,
    r: float,
    t_thres: float,
    window: float,
    fps: float,
    *,
    min_size: int = 1,
    debug: bool = False,
) -> list[list[int]]:
    T_all, n_ag, _ = pos.shape
    w_fr = min(T_all, max(0, int(float(window) * float(fps))))
    min_run = max(1, int(np.ceil(float(t_thres) * float(fps) - 1e-12)))
    if debug:
        print(
            f"[st-clusters] shape=({T_all},{n_ag},2) r={r} t_thres={t_thres}s "
            f"window={window}s fps={fps} -> w_fr={w_fr} min_run_fr={min_run} "
            f"min_size={min_size}"
        )
    if n_ag < min_size:
        if debug:
            print(f"[st-clusters] early_out n_ag={n_ag} < min_size={min_size}")
        return []
    if w_fr < min_run:
        # No frame survives temporal threshold; only singletons may remain.
        if debug:
            print(
                f"[st-clusters] early_out w_fr={w_fr} (need>={min_run}); "
                f"returning UF-only result"
            )
        return _uf_disjoint_groups(n_ag, [], min_size=min_size)

    P = np.asarray(pos[:w_fr], dtype=np.float64)
    per_fr = [_proximity_groups(P[t], r) for t in range(w_fr)]
    frame_comp_sets = [
        {frozenset(g) for g in row if len(g) >= 2}
        for row in per_fr
    ]
    candidates: set[frozenset] = set()
    for fs in frame_comp_sets:
        candidates |= fs

    if debug:
        print(f"[st-clusters] distinct |g|>=2 components across window: {len(candidates)}")
        for tag, ti in (
            ("start", 0),
            ("mid", w_fr // 2),
            ("end", w_fr - 1),
        ):
            comps = sorted([sorted(s) for s in frame_comp_sets[ti]])
            print(f"[st-clusters] frame {ti} ({tag}): comps={comps}")

    cliques: list[list[int]] = []
    run_log: list[tuple[int, int, list[int]]] = []
    for c in candidates:
        ok = [c in frame_comp_sets[t] for t in range(w_fr)]
        i = 0
        while i < w_fr:
            if not ok[i]:
                i += 1
                continue
            j = i + 1
            while j < w_fr and ok[j]:
                j += 1
            if j - i >= min_run:
                sc = sorted(c)
                cliques.append(sc)
                run_log.append((i, j, sc))
            i = j

    if debug:
        print(
            f"[st-clusters] qualifying runs (len>={min_run} fr): {len(run_log)} "
            f"(clique rows before UF may repeat agents) {run_log[:15]}"
            + (f" ...+{len(run_log)-15}" if len(run_log) > 15 else "")
        )

    merged = _uf_disjoint_groups(n_ag, cliques, min_size=min_size)
    if debug:
        print(f"[st-clusters] merged clusters (UF): {merged}")
    return merged
