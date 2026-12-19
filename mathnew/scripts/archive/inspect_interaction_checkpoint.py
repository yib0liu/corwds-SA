"""Inspect an accepted checkpoint with its original targets and objective."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from mathnew._cpp import energy
from mathnew.src import attraction
from mathnew.scripts.audit_iteration_energy import TermEvaluator


def inspect(directory):
    meta=json.loads((directory/'initialization.json').read_text())
    saved=np.load(directory/'initialization.npz');checkpoint=np.load(directory/'checkpoint.npz')
    np.testing.assert_array_equal(checkpoint['initial'],saved['initial'])
    np.testing.assert_array_equal(checkpoint['targets'],saved['targets'])
    x=checkpoint['parameters'].reshape(saved['initial'].shape)
    ev=TermEvaluator(meta['settings'],meta['weights'],saved['targets'],centers=saved['centers'],
        geometry=meta['geometry'],wall_enabled=meta['wall_enabled'],
        pair_weight=meta.get('pair_weight',0.),pair_settings=meta.get('pair_settings'),
        attraction_weight=meta.get('attraction_weight',0.),attraction_settings=meta.get('attraction_settings'))
    values,gradients=ev.evaluate(x)
    total_gradient=gradients.sum(axis=1);free=np.broadcast_to(ev.free,x.shape)
    top=np.argsort(abs(total_gradient[free]))[-10:][::-1]
    indices=np.argwhere(free)[top]
    output=dict(accepted_steps=int(checkpoint['accepted_steps']),value=float(values.sum()),
        free_gradient=float(np.linalg.norm(total_gradient[free])),
        relative_gradient=float(np.linalg.norm(total_gradient[free])/checkpoint['reference_gradient_norm']),
        terms={name:dict(value=float(values[:,i].sum()),gradient=float(np.linalg.norm(gradients[:,i,ev.free])))
               for i,name in enumerate(ev.names)},
        largest_gradient_controls=[dict(agent=int(a),control=int(c),gradient=float(total_gradient[a,c])) for a,c in indices],
        minimum_pair_distance=ev.minimum_pair_distance)
    e,g,h=energy.joint_energy(np.ascontiguousarray(x),ev.targets,ev.weights,sdf=ev.field,**ev.cfg)
    H=sparse.csc_matrix(h,shape=(x.size,x.size))
    if ev.pair_weight:
        v,j,h=energy.pair_collision_energy(np.ascontiguousarray(x),**ev.pair_settings)
        H+=ev.pair_weight*sparse.csc_matrix(h,shape=H.shape)
    if ev.attraction_weight:
        v,j,h=attraction.evaluate(x,**ev.attraction_settings)
        H+=ev.attraction_weight*sparse.csc_matrix(h,shape=H.shape)
    H=H[free.ravel()][:,free.ravel()];diagonal=abs(H.diagonal())
    scale=np.minimum(1.,1/np.sqrt(np.maximum(diagonal,1e-8)))
    scaled=sparse.diags(scale)@H@sparse.diags(scale)
    eigenvalues=np.linalg.eigvalsh(scaled.toarray())
    output['hessian']=dict(nonzeros=H.nnz,dimension=H.shape[0],diagonal_range=[float(diagonal.min()),float(diagonal.max())],
        scaled_eigenvalue_range=[float(eigenvalues.min()),float(eigenvalues.max())],
        scaled_negative_eigenvalues=int(np.count_nonzero(eigenvalues<0)))
    (directory/'checkpoint_diagnostics.json').write_text(json.dumps(output,indent=2)+'\n')
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();print(json.dumps(inspect(a.directory),indent=2))
