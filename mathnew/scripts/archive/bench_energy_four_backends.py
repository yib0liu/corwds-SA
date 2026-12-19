"""Time full (E, gradient[D], Hessian[D,D]) calls, CPU float64, one thread.

Native old length = sum ||edge||^2; new length = sum ||edge||.
Matched old-basis length adapters are separately labeled, not legacy energies.
Old target outputs are divided by 2 to match the new half-squared target energy.
All derivatives are analytic. AD/SciPy are only independent correctness oracles.
Input conversion, object construction, compilation, and checks are outside timing.
Sampling, basis evaluation, and output allocation are inside; no basis cache reused.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np
import pybind11
from scipy.interpolate import BSpline
import torch
from torch.utils.benchmark import Timer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mathnew.src import energy as new_python
from mathnew._cpp import energy as new_cpp
sys.path.insert(0, str(ROOT / 'math'))
import grad_hess as old_python
from trajectory import SpatialCurve
sys.path.pop(0)


def legacy_native(curve, target, term, ng, nd):
    if term == 'length':
        value = old_python.energy_length(curve)
        g = old_python.grad_length(curve)
        H = old_python.hess_length(curve)
    else:
        value = .5*old_python.energy_target(curve, target)
        g = .5*old_python.grad_target(curve, target)
        H = .5*old_python.hess_target(curve, target)
    gradient = g.new_zeros(2*ng+nd)
    hessian = H.new_zeros((2*ng+nd,2*ng+nd))
    gradient[:2*ng], hessian[:2*ng,:2*ng] = g, H
    return value, gradient, hessian


def legacy_basis_length(curve, samples, ng, nd):
    s = torch.linspace(0.,1.,samples,dtype=curve.cg.dtype)
    N = curve.basis_ders(s,0)[0]
    b = N[1:]-N[:-1]
    edges = b @ curve.cg
    lengths = edges.norm(dim=-1)
    u = edges/lengths[:,None]
    v = torch.stack((-u[:,1],u[:,0]),dim=-1)
    C = v[:,:,None]*v[:,None,:]/lengths[:,None,None]
    gradient = curve.cg.new_zeros(2*ng+nd)
    hessian = curve.cg.new_zeros((2*ng+nd,2*ng+nd))
    gradient[:2*ng] = (b.T@u).reshape(2*ng)
    hessian[:2*ng,:2*ng] = torch.einsum('ji,jh,jac->iahc',b,b,C).reshape(2*ng,2*ng)
    return lengths.sum(), gradient, hessian


def oracle(cg, cd, target, samples, objective, ng, k):
    theta = torch.tensor(np.concatenate((cg.ravel(),cd)),requires_grad=True)
    N = torch.tensor(BSpline([0.]*k+[i/(ng-k+1) for i in range(1,ng-k+1)]+[1.]*k,np.eye(ng),k-1)(np.linspace(0,1,samples)))
    def value(x):
        if objective == 'target_half_squared':
            return .5*(x[2*ng-2:2*ng]-torch.tensor(target)).square().sum()
        points = N@x[:2*ng].reshape(ng,2)
        edges = points[1:]-points[:-1]
        return edges.square().sum() if objective == 'length_squared' else edges.norm(dim=-1).sum()
    return (value(theta).detach().numpy(),
            torch.autograd.functional.jacobian(value,theta).numpy(),
            torch.autograd.functional.hessian(value,theta).numpy())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', nargs='+', type=int, default=[17,65,300])
    parser.add_argument('--min-run-time', type=float, default=.4)
    parser.add_argument('--json', type=Path, required=True)
    for name, default in (("n-g",7),("n-d",7),("k",5)):
        parser.add_argument("--"+name,type=int,default=default)
    args = parser.parse_args()
    ng,nd,k = args.n_g,args.n_d,args.k
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    legacy_dir = ROOT/'math/cpp'
    adapter = Path(__file__).with_name('energy_cpp_bench.cpp')
    sources = [adapter, *(legacy_dir/name for name in ('bspline.cpp','grid_sdf.cpp','grad_hess_core.cpp'))]
    fingerprints = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [*sources, *legacy_dir.glob('*.h'), ROOT/'math/grad_hess.py',
                              ROOT/'math/bspline.py', ROOT/'math/trajectory.py',
                              ROOT/'mathnew/src/energy.py', ROOT/'mathnew/src/bspline.py',
                              ROOT/'mathnew/cpp/energy.cpp', ROOT/'mathnew/cpp/bspline.cpp',
                              ROOT/'mathnew/cpp/bindings.cpp', Path(__file__) ]}
    build_dir = Path(tempfile.mkdtemp(prefix='energy_four_backends_'))
    library = build_dir/('_energy_cpp_bench'+sysconfig.get_config_var('EXT_SUFFIX'))
    print(f'Compiling unchanged legacy kernels and labeled benchmark adapters in {build_dir}',flush=True)
    subprocess.run([os.environ.get('CXX','c++'),'-O3','-shared','-std=c++17','-fPIC',
                    '-I'+pybind11.get_include(),'-I'+sysconfig.get_path('include'),
                    '-I'+str(legacy_dir),*(str(p) for p in sources),'-o',str(library)],check=True)
    spec = importlib.util.spec_from_file_location('_energy_cpp_bench',library)
    old_cpp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_cpp)
    x=np.linspace(0.,5.,ng)
    cg=np.column_stack((x,np.sin(2*x)))
    cd = np.linspace(0.,1.,nd)
    target = np.array([6.,2.])
    tcg,tcd,ttarget = map(torch.from_numpy,(cg,cd,target))
    curve = SpatialCurve(tcg,k=k,n=ng)
    rows=[]
    cpu = next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
               if line.startswith('model name'))
    print(f'{cpu}; float64; one thread; analytic E+gradient+Hessian per call',flush=True)
    print('| Term | Samples | Method | ms | IQR ms | Error E / grad / H |',flush=True)
    for term, samples in [('length',s) for s in args.samples]+[('target',2)]:
        old_python.CONFIG['len_n_samples']=samples
        objective = 'length_norm' if term=='length' else 'target_half_squared'
        calls = {
            'new_python': lambda: new_python.length_energy(tcg,tcd,samples,n_g=ng,n_d=nd,k=k) if term=='length' else new_python.target_energy(tcg,tcd,ttarget,n_g=ng,n_d=nd),
            'new_cpp': lambda: new_cpp.length_energy(cg,cd,samples,n_g=ng,n_d=nd,k=k) if term=='length' else new_cpp.target_energy(cg,cd,target,n_g=ng,n_d=nd),
            'old_python_native': lambda: legacy_native(curve,ttarget,term,ng,nd),
            'old_cpp_native': lambda: old_cpp.length_native(cg,samples,ng,nd,k) if term=='length' else old_cpp.target_native_half(cg,target,ng,nd,k),
        }
        if term=='length':
            calls.update(old_python_basis_matched=lambda: legacy_basis_length(curve,samples,ng,nd),
                         old_cpp_basis_matched=lambda: old_cpp.length_matched(cg,samples,ng,nd,k))
        references={obj:oracle(cg,cd,target,samples,obj,ng,k)
                    for obj in ({objective,'length_squared'} if term=='length' else {objective})}
        for name, call in calls.items():
            obj='length_squared' if term=='length' and name in ('old_python_native','old_cpp_native') else objective
            with torch.no_grad():
                actual=call()
                errors=[]
                for a,b in zip(actual,references[obj]):
                    a=np.asarray(a)
                    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9,err_msg=name)
                    errors.append(float(np.max(np.abs(a-b))))
                timer=Timer('call()',globals={'call':call},num_threads=1)
                measurement=timer.blocked_autorange(min_run_time=args.min_run_time)
                if len(measurement.raw_times)<5:
                    measurement=timer.blocked_autorange(min_run_time=max(args.min_run_time,6*measurement.median))
            row=dict(term=term,samples=samples if term=='length' else None,method=name,
                     objective=obj,median_ms=measurement.median*1e3,iqr_ms=measurement.iqr*1e3,
                     max_abs_errors=errors,energy=float(actual[0]),timing_blocks=len(measurement.raw_times))
            rows.append(row)
            print(f'| {term} | {samples if term=="length" else "—"} | {name} | {row["median_ms"]:.6f} | {row["iqr_ms"]:.6f} | {errors} |',flush=True)
    report=dict(cpu=cpu,torch=torch.__version__,dtype='float64',threads=1,n_g=ng,n_d=nd,k=k,
                timing_scope='E + full D-gradient + DxD Hessian, D=2*n_g+n_d; analytic; no reused basis cache',
                legacy_cpp='unchanged kernels, benchmark-only binding, -O3 without fast-math',
                matched_length='legacy basis plus benchmark-only norm derivative assembly; not native old energy',
                target='old E/gradient/Hessian scaled by 0.5 inside timed adapter',
                source_sha256=fingerprints,results=rows)
    args.json.write_text(json.dumps(report,indent=2)+'\n')
    print(f'Saved {args.json}',flush=True)
