"""Plot the specified attraction penalty and its two distance derivatives."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(output, radius=2.):
    rho=np.linspace(0.,5.,1001);delta=rho-radius;active=delta>0
    functions=[np.zeros_like(rho) for _ in range(3)]
    functions[0][active]=delta[active]**3/3
    functions[1][active]=delta[active]**2
    functions[2][active]=2*delta[active]
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    for ax,y,title in zip(axes,functions,('Attraction energy','First distance derivative','Second distance derivative')):
        ax.plot(rho,y);ax.axvline(radius,color='.4',ls='--',label=f'R = {radius:g} m')
        ax.set(xlabel='Pair distance (m)',title=title);ax.grid(alpha=.2);ax.legend()
    output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();plot(a.output)
