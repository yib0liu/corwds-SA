"""Sequential conditional solves before resuming the full joint optimizer."""
from time import perf_counter
import numpy as np
from .trust_newton import solve


def polish(parameters, objective, free, *, rounds=4, trials=40,
           validate=None, step_size=None, record_iterates=False,linear_constraints=None,
           columns=None):
    """Update the agent with the largest free-gradient norm at each round.

    The full coupled objective and global CCD evaluate every candidate. Other
    agents stay fixed only during that conditional solve. This function makes
    no claim of global convergence; the caller must run its global stop test.
    ``columns`` optionally restricts the conditional updates, for example to
    temporal controls. Global gradient diagnostics still include all free controls.
    """
    shape=free.shape
    x=np.asarray(parameters,dtype=float).copy()
    free=np.asarray(free,dtype=bool)
    active=free.copy()
    if columns is not None:
        active[:]=False
        active[:,columns]=free[:,columns]
    if not active.any():
        raise ValueError('The conditional prepass needs an active free control')
    started=perf_counter();records=[]
    snapshots=[x.copy()] if record_iterates else None
    for outer in range(rounds):
        value,gradient,_=objective(x,derivative_order=2)
        per_agent=np.linalg.norm(np.asarray(gradient).reshape(shape)*active,axis=1)
        agent=int(np.argmax(per_agent))
        if np.linalg.norm(per_agent)<=1e-6:
            break
        selected=np.zeros(shape,dtype=bool);selected[agent]=active[agent]
        before=x.copy()
        result=solve(x,objective,np.flatnonzero(selected.ravel()),validate=validate,
            step_size=step_size,derivative_orders=True,record_iterates=record_iterates,
            linear_constraints=linear_constraints,
            block_sizes=[int(selected.sum())],solver_params=dict(max_iterations=trials,
                grad_norm_tol=1e-8,rel_grad_norm_tol=0.))
        x=result['parameters']
        np.testing.assert_array_equal(x[~selected.ravel()],before[~selected.ravel()])
        final_value,final_gradient,_=objective(x,derivative_order=2)
        records.append(dict(agent=agent,iterations=result['iterations'],trials=result['trials'],
            block_status=result['status'],initial_value=float(value),final_value=float(final_value),
            global_gradient_before=float(np.linalg.norm(np.asarray(gradient)[free.ravel()])),
            global_gradient_after=float(np.linalg.norm(np.asarray(final_gradient)[free.ravel()]))))
        if record_iterates:
            snapshots.extend(result['accepted_iterates']['parameters'][1:])
        if np.array_equal(before,x):
            break
    return x,dict(rounds=records,seconds=perf_counter()-started,
                  active_columns=None if columns is None else np.asarray(columns).tolist(),
                  accepted_steps=sum(r['iterations'] for r in records),
                  snapshots=np.asarray(snapshots) if snapshots is not None else None)
