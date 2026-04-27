```
python gen_agents.py --n 15 --seed 0 --radius 0.4 --inflate 1     --min-dist 8 --min-sep 1.5 --out ./files/agents.json --preview
```

temp cfg
```
from dataclasses import replace
cfg_a = replace(cfg, d_wall=0.5)
prob, p, wps = make_single_agent_problem(..., cfg=cfg_a, ...)
```