"""Cover the legacy occupancy layout with overlapping diameter-one circles."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy.ndimage import label
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mathnew._cpp import energy


def circle_field(points, centers, radius=.5, beta=30.):
    """Evaluate the scalar field in batches, including circle centers."""
    result = np.empty(len(points))
    for start in range(0, len(points), 512):
        displacement = points[start:start+512, None, :] - centers[None, :, :]
        distance = np.linalg.norm(displacement, axis=-1) - radius
        result[start:start+512] = -logsumexp(-beta*distance, axis=1)/beta
    return result


def build_scene(map_path, output):
    source = Path(map_path).resolve()
    occupancy = np.loadtxt(source, dtype=int)
    if occupancy.shape != (30, 30) or not np.isin(occupancy, [0, 1]).all():
        raise ValueError('Expected a 30 x 30 binary occupancy map')

    rows, columns = np.nonzero(occupancy)
    offsets = np.array([[.25, .25], [.25, .75], [.75, .25], [.75, .75]])
    centers = (np.column_stack((columns, rows))[:, None, :] + offsets).reshape(-1, 2)
    radius, beta = .5, 30.
    axis = np.linspace(-.75, 30.75, 631)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    field = circle_field(points, centers, radius, beta).reshape(xx.shape)

    # The NumPy drawing reference and production C++ field use the same definition.
    check = np.random.default_rng(20261214).uniform(0., 30., (1000, 2))
    reference = circle_field(check, centers, radius, beta)
    actual = energy.circle_sdf(check, centers, circle_radius=radius, beta=beta)[0]
    np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)

    boundary_cells = (rows == 0) | (rows == 29) | (columns == 0) | (columns == 29)
    interior = occupancy.copy()
    interior[[0, -1], :] = 0
    interior[:, [0, -1]] = 0
    _, obstacle_count = label(interior)
    metadata = dict(
        source_map=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        extent=[0., 30., 0., 30.], cell_size=1., occupancy_shape=list(occupancy.shape),
        occupied_cells=int(len(rows)), perimeter_cells=int(boundary_cells.sum()),
        interior_cells=int(interior.sum()), interior_obstacle_components=int(obstacle_count),
        circle_diameter=1., circle_radius=radius, center_spacing=.5, beta=beta,
        circles=len(centers), perimeter_circles=int(4*boundary_cells.sum()),
        obstacle_circles=int(4*interior.sum()),
        coordinates='x = column, y = row; occupied cell is [column,column+1] x [row,row+1]',
        center_offsets=offsets.tolist(), actual_boundary='circle-softmin zero contour',
        sdf_min=float(field.min()), sdf_max=float(field.max()),
        cpp_reference_points=len(check), cpp_max_error=float(np.max(np.abs(actual-reference))),
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/'scene.npz', centers=centers, circle_radius=radius, beta=beta,
                        extent=np.array(metadata['extent']), grid_axis=axis, sdf=field,
                        occupancy=occupancy, source_map=str(source),
                        source_sha256=metadata['source_sha256'])
    (output/'scene.json').write_text(json.dumps(metadata, indent=2)+'\n')

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    for column, row in zip(columns, rows):
        axes[0].add_patch(Rectangle((column, row), 1., 1., facecolor='#dce5e9',
                                    edgecolor='#607580', lw=.5))
    for center in centers:
        axes[0].add_patch(Circle(center, radius, fill=False, edgecolor='#d18d40', lw=.3))
    axes[0].contour(xx, yy, field, levels=[0.], colors='black', linewidths=1.)
    axes[0].set_title(f'{source.stem}: occupied cells and overlapping 1 m circles')
    heat = axes[1].pcolormesh(xx, yy, field, cmap='RdBu', shading='auto',
                            norm=TwoSlopeNorm(vmin=field.min(), vcenter=0., vmax=field.max()),
                            rasterized=True)
    axes[1].contour(xx, yy, field, levels=[0.], colors='black', linewidths=1.)
    axes[1].set_title('Circle-softmin field: black contour is F = 0')
    fig.colorbar(heat, ax=axes[1], shrink=.85, label='F (m)')
    for ax in axes:
        ax.set(xlim=(-.75, 30.75), ylim=(-.75, 30.75), xlabel='x (m)', ylabel='y (m)')
        ax.set_aspect('equal')
    fig.savefig(output/'sdf.png', dpi=170)
    plt.close(fig)
    print(json.dumps(metadata, indent=2), flush=True)
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, default=ROOT/'math/maps/map2.txt')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build_scene(args.map, args.output)
