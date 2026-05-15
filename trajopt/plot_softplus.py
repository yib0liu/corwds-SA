"""
Plot softplus(β x) / β for β=32 (and optionally other β), vs ReLU(x).

Used in trajopt as a C^∞ smooth approximation to max(0, x); as β→∞ it → ReLU.
Run: python plot_softplus.py
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def softplus(z: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(z))


def smooth_relu(x: np.ndarray, beta: float) -> np.ndarray:
    return softplus(beta * x) / beta


def main():
    beta = 32.0
    x = np.linspace(-0.5, 0.5, 2001)
    y_relu = np.maximum(0.0, x)
    y_sp = smooth_relu(x, beta)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    ax = axes[0]
    ax.plot(x, y_relu, "k--", lw=1.5, label=r"$\max(0,x)$ (ReLU)")
    ax.plot(x, y_sp, "C0", lw=2.0, label=rf"$\mathrm{{softplus}}(\beta x)/\beta$, $\beta={beta:g}$")
    ax.set_ylabel("y")
    ax.legend(loc="upper left")
    ax.set_title(r"Smooth hinge: $\mathrm{softplus}(\beta x)/\beta$ vs ReLU")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    err = y_sp - y_relu
    ax.plot(x, err, "C3", lw=1.5, label=r"$\mathrm{softplus}(\beta x)/\beta - \mathrm{ReLU}(x)$")
    ax.set_xlabel("x")
    ax.set_ylabel("error")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = __file__.replace(".py", "_beta32.png")
    fig.savefig(out, dpi=120)
    print(f"saved: {out}")
    plt.show()


if __name__ == "__main__":
    main()
