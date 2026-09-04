import sys; sys.path.insert(0, ".")
import json, torch
from utils import CONFIG
import optimizer5 as o5

d = json.load(open('agents/a100_map2_feas_attr10.json'))
ag = d["agents"]
wps = o5.plan_waypoints([a["start"] for a in ag], [a["end"] for a in ag],
                        wp_seg=5.0, map_path=d["map_path"])
cgs, cds = o5.init_from_waypoints(wps)
trajs = o5.make_trajs(cgs, cds)
t = o5.coll_nodes()
contact = 2.0 * float(CONFIG["coll_tau"])
s = torch.linspace(0.0, 1.0, 300, dtype=torch.float64)
with torch.no_grad():
    P = torch.stack([tr.p(t) for tr in trajs])                 # 时空位置
    G = torch.stack([tr.spatial.gamma(s) for tr in trajs])     # 纯几何路径

rep = o5.feasibility(cgs, cds)
geom = timing = 0
for i, j, dij in rep["dead_ids"]:
    # 两条路径的最小几何距离(忽略时间)：若也 < contact，则错时也救不了 -> 几何重叠
    pd = float(torch.cdist(G[i], G[j]).min())
    if pd <= contact:
        geom += 1
    else:
        timing += 1
print(f"dead pairs = {len(rep['dead_ids'])}")
print(f"  几何路径本身就重叠 (错时也无解): {geom}")
print(f"  仅时间撞上 (路径可错开):        {timing}")
print(f"min pair d(时空) = {rep['min_clearance']:.4f}, contact = {contact:.2f}")
