"""Generate a seeded 30 m square scene with seven separate interior walls."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from mathnew.scripts.build_map2_circle_scene import build_scene


def build(seed, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    occupancy = np.zeros((30, 30), dtype=int)
    occupancy[[0, -1], :] = 1
    occupancy[:, [0, -1]] = 1
    slots = [(x, y) for y in (6, 15, 24) for x in (6, 15, 24)]
    rectangles = []
    for slot in rng.choice(len(slots), size=7, replace=False):
        cx, cy = np.array(slots[slot]) + rng.integers(-1, 2, size=2)
        width, height = int(rng.integers(4, 8)), int(rng.integers(1, 3))
        if rng.integers(2):
            width, height = height, width
        x, y = int(cx-width//2), int(cy-height//2)
        occupancy[y:y+height, x:x+width] = 1
        rectangles.append(dict(x=x, y=y, width=width, height=height))
    interior = occupancy.copy()
    interior[[0, -1], :] = 0
    interior[:, [0, -1]] = 0
    assert label(interior)[1] == 7, 'Interior walls must remain separate'
    assert label(occupancy == 0)[1] == 1, 'Free grid cells must stay connected'
    source = output/f'random_walls_{seed}.txt'
    np.savetxt(source, occupancy, fmt='%d')
    (output/'map_generation.json').write_text(json.dumps(dict(
        seed=seed, extent=[0, 30, 0, 30], rectangles=rectangles,
        interior_components=7, free_components=1), indent=2)+'\n')
    return build_scene(source, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.seed, args.output)
