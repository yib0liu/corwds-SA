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


def window_terms(groups, *, t1, agents, sample_dt=.025):
    """Fixed quadrature for JSON groups: agents and a physical-time window."""
    if not np.isfinite(sample_dt) or sample_dt<=0.:
        raise ValueError('Attraction sample_dt must be finite and positive')
    terms=[]
    for group in groups:
        ids=group['agents'];start,end=group['time_window']
        if len(ids)<2 or len(ids)!=len(set(ids)) or any(
                not isinstance(i,int) or isinstance(i,bool) or not 0<=i<agents for i in ids):
            raise ValueError('Each attraction group needs distinct valid agent indices')
        if not np.isfinite([start,end]).all() or not 0.<=start<end<=t1:
            raise ValueError('Attraction time_window must lie within [0,t1]')
        count=max(2,int(np.ceil((end-start)/sample_dt))+1)
        terms.append(dict(pairs=group_pairs([ids]),times=np.linspace(start,end,count).tolist()))
    if not terms:raise ValueError('Enabled attraction requires at least one group')
    return terms


def integration_terms(settings):
    """Read group windows or the common-window format in retained experiments."""
    return settings['terms'] if 'terms' in settings else [dict(pairs=settings['pairs'],times=settings['times'])]


def time_nodes(settings):
    return np.unique(np.concatenate([term['times'] for term in integration_terms(settings)]))


def evaluate(controls, pairs=None, times=None, *, terms=None, t1, maximum_distance=2.,
             n_g=15, n_d=7, k_g=5, derivative_order=2):
    from mathnew._cpp import energy
    controls=np.ascontiguousarray(controls)
    cfg=dict(t1=t1,maximum_distance=maximum_distance,n_g=n_g,n_d=n_d,k_g=k_g,
             derivative_order=derivative_order)
    if terms is None:
        return energy.attraction_energy(controls,pairs,np.ascontiguousarray(times,dtype=np.float64),**cfg)
    if not terms:raise ValueError('Attraction terms must not be empty')
    if derivative_order==2:
        from scipy import sparse
        hessian=sparse.csc_matrix((controls.size,controls.size))
    value=0.;gradient=np.zeros(controls.size) if derivative_order else np.empty(0)
    for term in terms:
        e,g,h=energy.attraction_energy(controls,term['pairs'],
            np.ascontiguousarray(term['times'],dtype=np.float64),**cfg)
        value+=e
        if derivative_order:gradient+=g
        if derivative_order==2:hessian+=sparse.csc_matrix(h,shape=hessian.shape)
    if derivative_order==2:h=(hessian.data,hessian.indices,hessian.indptr)
    return value,gradient,h
