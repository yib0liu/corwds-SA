import sys; sys.path.insert(0, ".")
import json, torch
from utils import CONFIG
import traj_init as ti

d = json.load(open('agents/a100_map2_feas_attr10.json'))
ag = d["agents"]
wps, cgs, cds = ti.init_from_start_end([a["start"] for a in ag], [a["end"] for a in ag],
                                       wp_seg=5.0, map_path=d["map_path"])
o = []
worst = min(float(cd.diff().min()) for cd in cds)
n_bad = sum(1 for cd in cds if float(cd.diff().min()) < 0)
o.append(f"ORIGINAL init (no repair): min diff(cd) = {worst:.3e}, "
         f"{n_bad}/100 agents have a non-monotone cd")
i = min(range(100), key=lambda a: float(cds[a].diff().min()))
o.append(f"worst agent {i}: n_cd={cds[i].numel()}  cd={[round(float(v),4) for v in cds[i]]}")
# x_dot 是否真的变负？（控制点非单调不必然导致 x_dot<0，但这里要确认）
t = torch.linspace(0, float(CONFIG['traj_duration']), 600, dtype=torch.float64)
tr = ti.make_trajs([cgs[i]], [cds[i]])[0]
with torch.no_grad():
    xd = tr.x_dot(t) if hasattr(tr, 'x_dot') else None
o.append(f"has x_dot attr: {xd is not None}")
if xd is not None:
    o.append(f"  min x_dot = {float(xd.min()):.3e}  ({int((xd<0).sum())}/600 nodes negative)")
open('tmp/mono.txt','w').write("\n".join(o) + "\n")
