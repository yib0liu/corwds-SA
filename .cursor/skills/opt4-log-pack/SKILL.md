---
name: opt4-log-pack
description: >-
  Post-process an optimizer4 run log directory into the standard pack:
  energy_grad_by_stage.png, sp_run_report.md (English), traj_anim.gif, plus geometric
  collision counts on [0, coll_horizon]. Use when the user asks for opt4
  report/plot/anim pack, or to generate these for logs/sp, logs/sp_small, or any
  optimizer4 --out_dir.
---

# opt4 log pack

After an `optimizer4.py` run, generate the analysis pack from the log directory.

## Required inputs in `--log_dir`

- `run.log` (required)
- `solo_once_summary.json` (preferred)
- `cg_cd_opt.json` (required for animation)

## Command

From `math/`:

```bash
python postprocess_opt4.py --log_dir logs/<run_name>
```

Options:

- `--skip_anim` — only report + energy plot + collisions
- `--skip_report` — animation (+ collisions unless `--skip_coll`)
- `--skip_coll` — skip geometric collision count
- `--coll_t0` / `--coll_t1` — override window (default `[0, coll_horizon]`)

## Outputs

| File | Content |
|------|---------|
| `energy_grad_by_stage.png` | E / ‖∇‖ vs wall time + stage time bar |
| `sp_run_report.md` | **English** markdown: meta, BP, collisions, stage timing, α, profile |
| `<dirname>_run_report.md` | Same report, alternate name |
| `collisions.json` | Pairwise geometric hits on `[0, coll_horizon]` |
| `traj_anim.gif` | First `coll_horizon` seconds; BP group colors; red rings while colliding |

### Report language

**All markdown reports must be English.** Do not write Chinese section titles or body text into `*_run_report.md` / `sp_run_report.md`. Terminal prints may stay bilingual/short.

Collision count = number of agent pairs with `‖p_i−p_j‖ < coll_tau` at any sample in the window.
Relative to `bp_groups`: **intra** (same group) / **inter** (different groups) / **ungrouped** (at least one agent outside BP).
**Depth** = that pair's min distance `d_min` over the window (smaller = deeper). Printed to terminal and written into the report.

## Agent checklist

1. Confirm `run.log` exists under the given log dir.
2. Run `postprocess_opt4.py` from `math/` (conda env with matplotlib / torch as usual).
3. Tell the user the output paths. Reports are English.

Do not re-run the optimizer unless asked.
