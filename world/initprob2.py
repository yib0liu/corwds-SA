import sys
from pathlib import Path

_WORLD = Path(__file__).resolve().parent
_TRAJOPT = _WORLD.parent / "trajopt"
for _p in (_TRAJOPT, _WORLD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch
from utils import plan_path


def _num_distance_controls(opt_time: float, u_seg: float) -> int:
    nf = max(1, int(round(float(opt_time) / float(u_seg))))
    return 4 + 2 * (nf - 1)


def init_param(gridnp, sdf, tcfg, opt_time, starts, ends, attract, mode, p01=None, param_last=None):
    del sdf, attract, param_last  # reserved for API parity with trajopt init helpers

    ndc_i = _num_distance_controls(opt_time, tcfg.u_seg)
    num_distance_controls = [ndc_i for _ in range(len(starts))]

    chunks = []
    strides = [0]
    for ia in range(len(starts)):
        cp = []
        start = starts[ia]
        end = ends[ia]
        if mode == 0:
            waypoints = plan_path(gridnp, start, end, tcfg.wp_seg)
            waypoints = waypoints.astype(np.float64, copy=True)
            waypoints[0] = np.asarray(start, dtype=np.float64)
            waypoints[-1] = np.asarray(end, dtype=np.float64)

            if len(waypoints) == 1:
                cp = [waypoints[0], waypoints[0], waypoints[0], waypoints[0]]
            else:
                p0 = start
                p1 = waypoints[0] + 0.2 * (waypoints[1] - waypoints[0])
                cp.append(p0)
                cp.append(p1)
                for jw in range(1, len(waypoints)):
                    p2 = waypoints[jw] - 0.2 * (waypoints[jw] - waypoints[jw - 1])
                    p3 = waypoints[jw]
                    cp.append(p2)
                    cp.append(p3)

        elif mode == 1:
            waypoints = plan_path(gridnp, start, end, tcfg.wp_seg)
            waypoints = waypoints.astype(np.float64, copy=True)
            waypoints[0] = np.asarray(start, dtype=np.float64)
            waypoints[-1] = np.asarray(end, dtype=np.float64)
            p0 = start
            p1 = p01[ia]
            cp.append(p0)
            cp.append(p1)
            for jw in range(1, len(waypoints)):
                p2 = waypoints[jw] - 0.2 * (waypoints[jw] - waypoints[jw - 1])
                p3 = waypoints[jw]
                cp.append(p2)
                cp.append(p3)

        elif mode == 2:
            raise NotImplementedError("use test2.build_controls_step for warm-start geometry")

        cp_arr = np.asarray(cp, dtype=np.float64)
        t = torch.as_tensor(cp_arr, dtype=torch.float64)
        chunks.append(t)
        strides.append(strides[-1] + int(t.shape[0]))

    controls = torch.cat(chunks, dim=0)
    full_control_strides = tuple(strides)
    return controls, full_control_strides, num_distance_controls
