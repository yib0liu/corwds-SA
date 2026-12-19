"""Plot C++ energies and explicit control derivatives on signed 1D slices.

Two endpoint samples give one chord Delta=(x,0). P0 and target are at the
origin; all derivatives shown are with respect to the last spatial control.
Original length at x=0 has a defined value but undefined gradient/Hessian.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mathnew._cpp import energy


if __name__ == '__main__':
    output = ROOT/'mathnew/results/energy_slices'
    output.mkdir(parents=True, exist_ok=True)
    epsilon = .1
    x = np.linspace(-1., 1., 1001)
    cd = np.zeros(7)
    target = np.zeros(2)
    rows = np.empty((3, len(x), 3))
    for j, value in enumerate(x):
        cg = np.zeros((7, 2))
        cg[-1, 0] = value
        if value == 0.:
            rows[0, j] = (0., np.nan, np.nan)
        else:
            e, g, h = energy.length_energy(cg, cd, 2)
            rows[0, j] = (e, g[12], h[12, 12])
        for row, result in enumerate((energy.smooth_length_energy(cg, cd, 2, epsilon),
                                      energy.target_energy(cg, cd, target)), start=1):
            e, g, h = result
            rows[row, j] = (e, g[12], h[12, 12])

    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    names = ('Exact length: $|x|$', r'Smooth length: $\sqrt{x^2+\varepsilon^2}-\varepsilon$',
             r'Target: $\frac{1}{2}x^2$')
    formulas = ((r'$|x|$', r'$\mathrm{sign}(x),\ x\ne0$', r'$0,\ x\ne0$'),
                (r'$\sqrt{x^2+\varepsilon^2}-\varepsilon$', r'$x/\sqrt{x^2+\varepsilon^2}$',
                 r'$\varepsilon^2/(x^2+\varepsilon^2)^{3/2}$'),
                (r'$x^2/2$', r'$x$', r'$1$'))
    colors = ('#d55e00', '#0072b2', '#009e73')
    for row in range(3):
        for col in range(3):
            ax = axes[row, col]
            ax.plot(x, rows[row, :, col], color=colors[row], lw=2)
            ax.axvline(0., color='0.7', lw=.8, ls=':')
            ax.set(xlabel='Signed displacement x (not time)', title=formulas[row][col])
            ax.grid(alpha=.2)
            if col == 0:
                ax.set_ylabel(names[row])
            if row == 0 and col > 0:
                holes = (-1., 1.) if col == 1 else (0.,)
                ax.scatter(np.zeros(len(holes)), holes, facecolors='white', edgecolors=colors[row], zorder=5)
                ax.text(.04, .9, 'Undefined at x = 0', transform=ax.transAxes, fontsize=9)
            elif row == 1:
                ax.scatter([0.], [rows[row, len(x)//2, col]], color=colors[row], s=25, zorder=5)
    fig.suptitle('Energy                          First derivative                          Second derivative\n'
                 r'One-chord control slice $\Delta=(x,0)$; smoothing $\varepsilon=0.1$', fontsize=14)
    fig.savefig(output/'energy_derivatives.png', dpi=180)
    plt.close(fig)

    # A radial slice has zero exact second derivative away from the cusp.
    # The transverse Hessian shows the separate 1/length blow-up.
    length = np.geomspace(1e-5, 1., 501)
    transverse = np.empty((len(length), 3))
    for j, value in enumerate(length):
        cg = np.zeros((7, 2))
        cg[-1, 0] = value
        transverse[j] = (energy.length_energy(cg, cd, 2)[2][13, 13],
                         energy.smooth_length_energy(cg, cd, 2, epsilon)[2][13, 13],
                         energy.target_energy(cg, cd, target)[2][13, 13])
    fig, ax = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    for col, label in enumerate((r'Exact length: $H_{yy}=1/\ell$',
                                 r'Smooth length: $H_{yy}=1/\sqrt{\ell^2+\varepsilon^2}$',
                                 r'Target: $H_{yy}=1$')):
        ax.loglog(length, transverse[:, col], color=colors[col], lw=2, label=label)
    ax.set(xlabel=r'Chord length $\ell>0$ (log scale)', ylabel=r'Transverse curvature $H_{yy}$ (log scale)',
           title=r'Hessian at $\Delta=(\ell,0)$: perturb the y coordinate'+'\n'
                 r'Smooth limit at zero: $1/\varepsilon=10$; exact length undefined at zero')
    ax.grid(alpha=.2, which='both')
    ax.legend()
    fig.savefig(output/'transverse_curvature.png', dpi=180)
    plt.close(fig)
    np.savez(output/'slices.npz', x=x, energy_gradient_hessian=rows, epsilon=epsilon,
             length=length, transverse_hessian=transverse)
    (output/'README.md').write_text(
        '# Energy slices\n\n'
        'All plotted derivatives come from the C++ energy APIs. Inputs use two endpoint samples and seven controls. '
        'The last control is (x,0); the first control and target are (0,0). Other controls do not contribute with two samples.\n\n'
        'Columns: energy, derivative with respect to the last control x coordinate, and its second derivative. '
        'At x=0 the exact norm has value zero but no classical gradient or Hessian; holes/gaps mark undefined derivatives. '
        'These are control derivatives, not time derivatives or velocity. epsilon=0.1 illustrates the transition and is not an optimization default.\n\n'
        '![Energy and derivatives](energy_derivatives.png)\n\n'
        'The longitudinal second derivative of |x| is zero for x != 0. '
        'The separate transverse plot shows H_yy=1/length, which explains the large Hessian near collapsed chords. '
        'The smooth Hessian stays finite for fixed positive epsilon.\n\n'
        '![Transverse Hessian](transverse_curvature.png)\n\n'
        'Run from crowds-SA: `python mathnew/scripts/plot_energy_slices.py`.\n')
    print(f'Saved {output}')
