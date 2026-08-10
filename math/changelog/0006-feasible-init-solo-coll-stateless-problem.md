# 0006 — feasible init, solo keeps collision, stateless Problem

Date: 2026-08-10. Commit `a8a9572`.

- `agent_init` rejects a sampled agent whose initial trajectory comes within `2*coll_tau + pair_margin` of an accepted one (427 rejections/100 agents) → `agents/a100_map2_feas.json`: 0/4950 dead pairs, `min_t d=0.6346`, `E(x0)=5.536524e+02` (was 1.97e+11). Closes OPEN-3. Retiming `cd` was tried first, reached 1 dead pair not 0, deleted.
- Round 1: `w_solo[4]=0` deleted (with it, `E` 5.54e+02 → 7.83e+10), and solo takes **all** agents with `free_agents=[ai]` — a 1-agent Problem has no collision partners, so `E` was unchanged without this. `after solo: E=4.831777e+02`, 0 dead pairs.
- `Problem` is built per solve and never mutated: no `set_agents` / `_mask =` / `weights =` / `coll_groups` / `trajs`; loaders and `verify_terms` are module functions; `_split_flat` → `utils.unpack_batch_np`. Bit-identical on the old input (`E(x0)=197310924989.29657`, `nnz=84913`).
- `check_collisions.py` / `anim_traj.py` tested `d < coll_tau`, half the contact distance → `d < 2*coll_tau`; earlier "0 collisions" claims used the loose criterion. Re-checked on `logs/opt5_feas3`: 0/4950 at 400 samples.
- Deleted dead code (`postprocess_opt4`, `opt_spline`, `peek_coupled`, `bench_bind_vs_native`, `cpp/bench_txt`, the opt4skill — all fail at import or on run) and merged `checks/` 11 → 6.

`logs/opt5_feas3`: 447.2 s, blocks `it=73/16/60/42/37/4/7/1` (cap 1000), `E(x_opt)=4.828283e+02`, final 0/4950 collisions, wall margin +0.0183.
