import numpy as np
import torch
from utils import plan_path


def init_param(gridnp, sdf, tcfg, opt_time, starts, ends, attract,mode,p01=None,param_last=None):
    controls=[]
    full_control_strides = [0]
    for i in range(len(starts)):
        cp=[]
        start=starts[i]
        end = ends[i]
        if mode==0:  # no p second, wp
            waypoints = plan_path(gridnp, start, end, tcfg.wp_seg)
            waypoints = waypoints.astype(np.float64, copy=True)
            waypoints[0] = np.asarray(start, dtype=np.float64)  # exact start
            waypoints[-1] = np.asarray(end, dtype=np.float64)  # exact end

            if len(waypoints)==1:
                cp=[waypoints[0],waypoints[0],waypoints[0],waypoints[0]]
            else:
                p0=start
                p1 = waypoints[0] + 0.2 * (waypoints[1] - waypoints[0])
                cp.append(p0)
                cp.append(p1)
                for i in range(1,len(waypoints)):
                    p2 =  waypoints[i] - 0.2 * (waypoints[i] - waypoints[i-1])
                    p3= waypoints[i]
                    cp.append(p2)
                    cp.append(p3)

        elif mode ==1:  # has p second, wp
            waypoints = plan_path(gridnp, start, end, tcfg.wp_seg)
            waypoints = waypoints.astype(np.float64, copy=True)
            waypoints[0] = np.asarray(start, dtype=np.float64)  # exact start
            waypoints[-1] = np.asarray(end, dtype=np.float64)  # exact end
            p0 = start
            p1 = p01[i]
            cp.append(p0)
            cp.append(p1)
            for i in range(1,len(waypoints)):
                p2 =  waypoints[i] - 0.2 * (waypoints[i] - waypoints[i-1])
                p3 = waypoints[i]
                cp.append(p2)
                cp.append(p3)
            
        elif mode==2:  # has p second, warm start
            assert(False)

        cp = np.asarray(cp, dtype=np.float64)
        controls.append(torch.as_tensor(cp))
        full_control_strides.append(len(controls))

    controls = torch.stack(controls, dim=0)
    full_control_strides = tuple(np.cumsum(np.array(full_control_strides)).tolist())

    num_distance_controls = [6 for _ in range(len(starts))]

    return controls, full_control_strides, num_distance_controls

# def optimize(param_init):
#     return param_opt
