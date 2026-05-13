"""Minimal single-frame clustering.

Greedy: for each unvisited point, start a new cluster and absorb every
remaining unvisited point whose distance to *every* current cluster
member is < ``r``. This bounds each cluster's diameter by ``r``
(so the cluster radius is < ``r``).

Args:
    xy: ``(n, 2)`` positions.
    r:  max allowed pairwise distance inside one cluster.

Returns:
    ``list[list[int]]`` — agent ids per cluster.
"""
from __future__ import annotations

import numpy as np


def cluster_by_radius(xy: np.ndarray, r: float) -> list[list[int]]:
    xy = np.asarray(xy, dtype=np.float64)
    n = xy.shape[0]
    used = np.zeros(n, dtype=bool)
    groups: list[list[int]] = []
    for i in range(n):
        if used[i]:
            continue
        g = [i]
        used[i] = True
        for j in range(i + 1, n):
            if used[j]:
                continue
            if np.all(np.linalg.norm(xy[g] - xy[j], axis=1) < r):
                g.append(j)
                used[j] = True
        groups.append(g)
    return groups

def temporal_cluster(
    pos_tn: np.ndarray,
    r: float,
    *,
    min_size: int = 2,
) -> list[tuple[list[int], int]]:
    """Per-frame clusters fused over time into a unique-membership list.

    Caller is expected to have already sampled ``pos_tn`` at the desired
    frequency, shape ``(T, n_agents, 2)``.

    Frames are visited in order; at every frame ``cluster_by_radius`` is
    called. Agent ids that already belong to an earlier registered
    cluster are dropped from the new one (an id is "owned" by the first
    cluster it joins). If at least ``min_size`` un-owned ids survive,
    the trimmed cluster is registered together with the current frame
    index ``t``.

    Returns:
        ``[(cluster, first_frame), ...]`` — each ``cluster`` has no
        duplicates anywhere in the list and ``first_frame`` is the
        ``T``-axis index of ``pos_tn`` at which it was first registered.
    """
    pos_tn = np.asarray(pos_tn, dtype=np.float64)
    T = pos_tn.shape[0]
    seen: set[int] = set()
    out: list[tuple[list[int], int]] = []
    for t in range(T):
        for c in cluster_by_radius(pos_tn[t], r):
            new_c = [int(a) for a in c if int(a) not in seen]
            if len(new_c) < min_size:
                continue
            seen.update(new_c)
            out.append((new_c, t))
    return out
