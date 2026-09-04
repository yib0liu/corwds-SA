import sys; sys.path.insert(0, ".")
import json, torch
from utils import CONFIG
import grid_sdf as gsdf
import traj_init as ti

out = []
class Tee:
    def write(self, s): out.append(s)
    def flush(self): pass
real = sys.stdout

for f in ('agents/a100_map2_feas_attr10.json', 'agents/a100_map2_sep1_clog.json'):
    d = json.load(open(f))
    ag = d["agents"]
    sdf = gsdf.load_sdf(d["map_path"])
    wps, cgs, cds = ti.init_from_start_end([a["start"] for a in ag], [a["end"] for a in ag],
                                           wp_seg=5.0, map_path=d["map_path"])
    S0 = torch.stack([cg[0].clone() for cg in cgs])
    E0 = torch.stack([cg[-1].clone() for cg in cgs])
    sys.stdout = Tee()
    print(f"=== {f}")
    ti.print_feasibility(ti.feasibility(cgs, cds, sdf=sdf), "before")
    cgs2, cds2, rep = ti.repair(cgs, cds, sdf=sdf)
    S1 = torch.stack([cg[0] for cg in cgs2]); E1 = torch.stack([cg[-1] for cg in cgs2])
    print(f"  start drift max = {float((S1-S0).norm(dim=-1).max()):.2e}   "
          f"goal drift max = {float((E1-E0).norm(dim=-1).max()):.2e}")
    # cd 合法性
    worst_mono = min(float(cd.diff().min()) for cd in cds2)
    print(f"  min cd[0] = {min(float(cd[0]) for cd in cds2):.2e}, "
          f"max cd = {max(float(cd.max()) for cd in cds2):.6f}, "
          f"min diff(cd) = {worst_mono:.2e}")
    sys.stdout = real
open('tmp/rep.txt','w').write("".join(out))
