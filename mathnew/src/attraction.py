"""Fixed group membership and explicit C++ attraction derivatives."""
from itertools import combinations
import numpy as np


def group_pairs(groups):
    """Count each unordered pair once, including when groups overlap."""
    pairs=set()
    for group in groups:
        if len(group)!=len(set(group)):
            raise ValueError('An attraction group repeats an agent')
        pairs.update(tuple(sorted(pair)) for pair in combinations(group,2))
    return sorted(pairs)


def evaluate(controls, pairs, times, *, t1, maximum_distance=2.,
             n_g=15, n_d=7, k_g=5, derivative_order=2):
    from mathnew._cpp import energy
    return energy.attraction_energy(np.ascontiguousarray(controls), pairs,
        np.ascontiguousarray(times,dtype=np.float64), t1=t1,
        maximum_distance=maximum_distance,n_g=n_g,n_d=n_d,k_g=k_g,
        derivative_order=derivative_order)
