"""Block coordinate scaling for a full coupled trust-region model."""
import numpy as np
from scipy import sparse


def agent_block_scale(hessian, units, block_sizes):
    """Scale stiff block eigenvectors while retaining soft tangent directions.

    Blocks define only the trust-region metric. The transformed model retains
    every off-diagonal block of the original global Hessian.
    """
    if any(size<=0 for size in block_sizes) or sum(block_sizes)!=len(units):
        raise ValueError('Block sizes must partition the free coordinates')
    blocks=[];start=0
    for size in block_sizes:
        stop=start+size;u=units[start:stop]
        H=hessian[start:stop,start:stop].toarray()
        H=(u[:,None]*H)*u[None,:]
        eigenvalues,eigenvectors=np.linalg.eigh((H+H.T)/2)
        factors=1/np.sqrt(np.maximum(abs(eigenvalues),1.))
        blocks.append(u[:,None]*((eigenvectors*factors)@eigenvectors.T))
        start=stop
    return sparse.block_diag(blocks,format='csc')
