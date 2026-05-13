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
