"""30 x 30 wall preview: overlapping diameter-one circles and their softmin field."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy.special import logsumexp

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from mathnew._cpp import energy


output=Path(__file__).resolve().parents[1]/'results/circle_sdf_30x30'
output.mkdir(parents=True,exist_ok=True)
# One-metre boundary strips; the central rectangle is a coarse wall layout.
grid=np.arange(.5,30.,.5)
gx,gy=np.meshgrid(grid,grid)
perimeter=(gx==.5)|(gx==29.5)|(gy==.5)|(gy==29.5)
central=(gx>=14.)&(gx<=16.)&(gy>=9.)&(gy<=21.)
centers=np.column_stack((gx[perimeter|central],gy[perimeter|central]))
radius,beta=.5,30.
axis=np.linspace(-.75,30.75,631)
xx,yy=np.meshgrid(axis,axis)
points=np.column_stack((xx.ravel(),yy.ravel()))
F=np.empty(len(points))
for start in range(0,len(points),2048):
    delta=points[start:start+2048,None,:]-centers[None,:,:]
    distances=np.linalg.norm(delta,axis=-1)-radius
    F[start:start+2048]=-logsumexp(-beta*distances,axis=1)/beta
# Verify the drawn scalar field against the production C++ SDF away from centers.
rng=np.random.default_rng(20261210)
check=rng.uniform(0.,30.,(1000,2))
distances=np.linalg.norm(check[:,None,:]-centers[None,:,:],axis=-1)-radius
reference=-logsumexp(-beta*distances,axis=1)/beta
actual=energy.circle_sdf(check,centers,circle_radius=radius,beta=beta)[0]
np.testing.assert_allclose(actual,reference,rtol=1e-12,atol=1e-12)
field=F.reshape(xx.shape)
fig,axes=plt.subplots(1,3,figsize=(18,6),constrained_layout=True)
for ax in axes:
    ax.set_aspect('equal');ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
for cx,cy in centers:
    axes[0].add_patch(Circle((cx,cy),radius,facecolor='#b9c6ce',edgecolor='#637783',lw=.3))
axes[0].add_patch(Rectangle((0,0),30,30,fill=False,edgecolor='#d48b32',ls='--',lw=1.))
axes[0].set(xlim=(-.75,30.75),ylim=(-.75,30.75),title='Circle coverage: diameter 1 m, spacing 0.5 m')
norm=TwoSlopeNorm(vmin=field.min(),vcenter=0.,vmax=field.max())
heat=axes[1].pcolormesh(xx,yy,field,cmap='RdBu',norm=norm,shading='auto',rasterized=True)
axes[1].contour(xx,yy,field,levels=[0],colors='black',linewidths=1.0)
levels=axes[1].contour(xx,yy,field,levels=[.5,1.,2.,4.,6.],colors='white',linewidths=.5,alpha=.8)
axes[1].clabel(levels,fmt='%g',fontsize=7)
axes[1].set_title('Softmin field: black contour is F = 0')
fig.colorbar(heat,ax=axes[1],shrink=.8,label='F (m): negative = wall, positive = free')
# Magnify a corner of the central wall to show circle overlap and the chosen contour.
axes[2].contourf(xx,yy,field,levels=[field.min()-1,0],colors=['#d7e2e7'])
for cx,cy in centers:
    if 12.5<=cx<=16.5 and 7.5<=cy<=11.5:
        axes[2].add_patch(Circle((cx,cy),radius,fill=False,edgecolor='#e29035',lw=.85,alpha=.85))
axes[2].contour(xx,yy,field,levels=[0],colors='black',linewidths=1.6)
axes[2].scatter(centers[:,0],centers[:,1],s=5,color='#768994')
axes[2].set(xlim=(12.9,16.2),ylim=(7.9,11.2),title='Wall corner: circles + actual zero contour')
fig.suptitle('30 x 30 m scene | equal-radius circles | softmin beta = 30 / m',fontsize=15)
fig.savefig(output/'sdf.png',dpi=170)
plt.close(fig)
np.savez_compressed(output/'scene.npz',centers=centers,circle_radius=radius,beta=beta,
                    extent=np.array([0.,30.,0.,30.]),grid_axis=axis,sdf=field)
summary=dict(extent=[0.,30.,0.,30.],circle_diameter=1.,circle_radius=radius,center_spacing=.5,
             beta=beta,circles=len(centers),perimeter_circles=int(perimeter.sum()),
             obstacle_circles=int(central.sum()),central_center_bounds=[14.,16.,9.,21.],
             sdf_min=float(field.min()),sdf_max=float(field.max()),
             cpp_max_error=float(np.max(np.abs(actual-reference))))
(output/'scene.json').write_text(json.dumps(summary,indent=2))
(output/'README.md').write_text('# 30 x 30 m circle-softmin scene\n\n'
    'The nominal extent is [0,30] x [0,30] m. Every circle has diameter 1 m; '
    'centers are spaced 0.5 m apart. Perimeter circles fill the boundary strips, '
    'and a central rectangular block provides an internal obstacle. The effective '
    'wall is F <= 0, using beta=30 / m. Its zero contour defines the actual boundary.\n\n'
    '`scene.npz` stores the centers, common radius, beta and plotted field. '
    'This preview contains no agent initialization or optimization run.\n\n'
    '![Circle coverage and SDF](sdf.png)\n')
print(json.dumps(summary,indent=2))
