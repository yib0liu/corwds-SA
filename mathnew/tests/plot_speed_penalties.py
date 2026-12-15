"""Plot the two scalar penalties and derivatives; no trajectory optimization."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp


def plot(output):
    output.mkdir(parents=True, exist_ok=True)
    u = sp.symbols('u', real=True)
    inputs = (np.linspace(0., 3., 1001), np.linspace(-.2, .2, 1001))
    expressions = ((u*u-4)**3/3, -u**3/3)
    thresholds = (2., 0.)
    labels = ('Physical speed v (m/s)', r'Signed progress rate $\dot g$ (1/s)')
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    for row, (x, expr, threshold, label) in enumerate(zip(inputs, expressions, thresholds, labels)):
        active = x > threshold if row == 0 else x < threshold
        for order in range(3):
            y = np.where(active, sp.lambdify(u, sp.diff(expr, u, order), 'numpy')(x), 0.)
            ax = axes[row, order]
            ax.plot(x, y, color=('#0072b2', '#d55e00')[row], lw=2)
            ax.axvline(threshold, color='.5', ls='--', lw=1)
            ax.scatter([threshold], [0.], s=25, color='black', zorder=3)
            ax.set(xlabel=label, title=('Density', 'First derivative', 'Second derivative')[order])
            ax.grid(alpha=.2)
    axes[0, 0].set_ylabel('Overspeed penalty (limit = 2 m/s)')
    axes[1, 0].set_ylabel('Backward-progress penalty')
    fig.suptitle('Both penalties join zero with continuous first and second derivatives\n'
                 'Unweighted scalar densities; derivatives are with respect to the horizontal axis')
    fig.savefig(output/'speed_penalties.png', dpi=180)
    plt.close(fig)
    print(output/'speed_penalties.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('mathnew/results/speed_penalties'))
    plot(parser.parse_args().output)
