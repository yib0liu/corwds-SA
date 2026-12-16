"""Quadratic directions that account for existing linear feasibility limits."""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize


def constrained_proposal(gradient,hessian,radius,matrix,lower,upper):
    """Solve the scaled quadratic with linear step bounds and a trust ball.

    Bounds constrain the proposed direction only. The caller still applies its
    full CCD and actual-energy acceptance check; parameters are never projected.
    """
    matrix=sparse.csr_matrix(matrix)
    norms=np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    active=norms>0.
    if np.any(np.asarray(lower)[~active]>0.) or np.any(np.asarray(upper)[~active]<0.):
        raise ValueError('Current iterate violates a constant linear constraint')
    A=matrix[active].toarray()/norms[active,None]
    lo=np.asarray(lower)[active]/norms[active]
    hi=np.asarray(upper)[active]/norms[active]
    fixed=np.vstack([A,-A])
    def constraints(z):
        az=A@z
        return np.r_[az-lo,hi-az,radius*radius-z@z]
    def jacobian(z):return np.vstack([fixed,-2*z])
    result=minimize(lambda z:float(gradient@z+.5*z@(hessian@z)),
        np.zeros(len(gradient)),jac=lambda z:gradient+hessian@z,method='SLSQP',
        constraints=[dict(type='ineq',fun=constraints,jac=jacobian)],
        options=dict(ftol=1e-12,maxiter=100))
    if not np.all(np.isfinite(result.x)):
        raise FloatingPointError('Nonfinite constrained quadratic proposal')
    return result.x,not result.success
