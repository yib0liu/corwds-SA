import sys; sys.path.insert(0, ".")
import io, contextlib, json, torch
from utils import CONFIG
import grid_sdf as gsdf
import traj_init as ti

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    for f in ('agents/a100_map2_feas_attr10.json', 'agents/a100_map2_sep1_clog.json',
              'agents/agents_small_short_map2.json'):
        d = json.load(open(f)); ag = d["agents"]
        sdf = gsdf.load_sdf(d["map_path"])
        wps, cgs, cds = ti.init_from_start_end([a["start"] for a in ag], [a["end"] for a in ag],
                                               wp_seg=5.0, map_path=d["map_path"])
        S0 = torch.stack([cg[0].clone() for cg in cgs])
        E0 = torch.stack([cg[-1].clone() for cg in cgs])
        print(f"=== {f}  ({len(ag)} agents)")
        rep = ti.feasibility(cgs, cds, sdf=sdf)
        ti.print_feasibility(rep, "before")
        if not rep["feasible"]:
            cgs, cds, rep = ti.repair(cgs, cds, sdf=sdf)
        S1 = torch.stack([cg[0] for cg in cgs]); E1 = torch.stack([cg[-1] for cg in cgs])
        print(f"  start drift={float((S1-S0).norm(dim=-1).max()):.1e} "
              f"goal drift={float((E1-E0).norm(dim=-1).max()):.1e}  "
              f"cd[0]max={max(float(c[0]) for c in cds):.1e} "
              f"cdmax={max(float(c.max()) for c in cds):.6f}")
open('tmp/final.txt','w').write(buf.getvalue())
