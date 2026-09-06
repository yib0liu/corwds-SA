# 0008 — CCD tests the barrier's feasible set, not point coincidence

`max_step_size` is the only thing standing between the line search and the `1e9` dead
branch of the `clog` barriers. It was answering the wrong question: it asked whether two
curves *touch* (`dist <= 1e-5`), while the barrier goes dead a whole agent diameter
earlier, at `d = 2*coll_tau = 0.6` for a pair and `sdf = d_wall = 0.4` for the wall. A
third barrier, the box `clog(c_d) + clog(1 - c_d)` on the time control points, was not
tested at all. Consequences, measured on `logs/100feasible_soloattr1.2`:

- `collision_free_step_size = 1` on 87.9% of line searches — CCD almost never bound
- 6643 / 48173 line-search trials (13.8%) evaluated to `1e9` — the search was spending
  most of its time bisecting inside a region where the objective is a flat constant and
  the gradient is forced to zero
- when *every* trial of a halving sequence is dead, `RobustArmijo` accepts an ascent step;
  at iter 664 of that run `f` went 151.958 → 152.085 and `‖∇f‖` 0.303 → 55.37, and the
  next 336 iterations were spent undoing it

## What changed

**(a) contact distance instead of coincidence** — `cpp/grad_hess_core.{h,cpp}`,
`cpp/bindings.cpp`, `grad_hess_cpp.py`, `grad_hess.py`, `optimizer5.py`

`max_step_size_ccd` takes `coll_tau` and `d_wall` and tests the barrier's own argument.
Writing `gap = dist - contact`, a sample is a hit iff

```
gap <= dist_tol  &&  (gap0 > dist_tol || gap < gap0)
```

`dist_tol` (config: `ccd_margin`, 1e-5) is now a small safety offset **above** contact, not
the contact distance. The second clause is the "no worse" waiver, and it is not optional
here: at `dist_tol = 1e-5` the wall side could get away with an unconditional hit because
nothing ever starts that close to a wall, but once the threshold is the real `d_wall` any
agent inside the barrier band would veto every alpha and drive the halving to `2^-20` —
the exact failure the old docstring predicted. So the wall side got the waiver the
collision side already had, plus the `gap0` cache it needs (`wall_gap0`).

The margin deliberately stays far below the barrier width (`coll_x0 = wall_x0 = 0.06`).
Using `2*coll_tau + coll_x0` as the threshold — forbidding the whole active band, not just
the dead branch — would have been wrong: 87 of the final pairs sit inside `(0.6, 0.66)`,
minimum 0.6355, so alpha would have collapsed to zero. The active band is where the
barrier *works*; only the dead branch has to be kept out of reach.

**(b) off-by-one in the sampling** — both backends, four loops

```cpp
-  for (int c = 1; c <= num_checks; ++c) { const double w = c / (double)num_checks;
+  for (int c = 0; c <  num_checks; ++c) { const double w = c / (double)num_checks;
     ... p0 * w + p1 * (1.0 - w) ...
```

`w = 1` is the start point, which is feasible by construction — one of the five samples was
being spent re-confirming it, and the candidate endpoint `p1` (`w = 0`) was **never
evaluated**. The comment in `grad_hess.py` (`# w=1 → start, w→0 → trajs_a`) shows the
direction was understood; only the loop bound was wrong.

**(c) the third barrier: the box on `c_d`** — `optimizer5.Problem._cd_box_alpha_cap`

After (a) and (b) the dead-trial rate went 13.8% → 10.7%, not to zero, because
`energy_cd_penalty`'s `clog(c_d[1:], x0) + clog(1 - c_d[1:], x0)` was outside CCD's model
entirely — the C++ signature had no way to even express it. The residual deaths clustered
at `ls it: 0/1`: the very first trial pushed some `c_d` out of `(0,1)`.

This one does not need sampling. Unlike a pair distance or an SDF value, `c_d` **is** a
component of `x`, so it is affine in alpha and the feasible alpha set is an interval
containing 0. The cap is closed-form:

```
alpha <= min_i  { (c⁰_i)/(-Δ_i) if Δ_i < 0 ;  (1 - c⁰_i)/Δ_i if Δ_i > 0 }   (times ftb)
```

O(total n_cd) ≈ 1500 flops, no trajectory evaluation, no halving. It seeds
`max_step_size_ccd` through the new `alpha0` argument; because the box's feasible set is an
interval containing 0, every alpha the wall/pair halving produces afterwards is still
inside the box.

`ccd_box_ftb: 0.995` is the interior-point fraction-to-boundary factor — it stops just
short of the face instead of landing on it (where `clog` is `1e9`). It is relative on
purpose: `cd_box_x0` is `1e-4`, so an absolute margin like `ccd_margin` would swallow most
of that barrier's active band. Components that already start outside are skipped; capping
on them would return `<= 0` and veto every step, and it is the barrier's own `1e9` that
pushes them back.

Rejected alternative: drop the box barrier and project `c_d` into `[ε, 1-ε]`. polysolve
only exposes a `max_step_size` hook, so projection would have to hide inside
`value`/`gradient` — the gradient would then describe a different point than the one the
step lands on, breaking Armijo and the residual diagnostics, i.e. replacing this class of
bug with another one. Switching `cd_box_mode` to the existing `softplus` was also rejected:
it is a soft penalty, so `c_d` may leave `(0,1)`, and the spline is not defined there.

**(d) conservative prune** — `coll_hit`

Correct thresholds mean more halvings, so the collision loop got a triangle-inequality
filter: for any `w`, `d(w) >= d0 - |ΔP_i| - |ΔP_j|`, so a pair whose lower bound clears
contact cannot be a hit at any sample and is skipped. It cannot change the result; the
`prune` flag exists so the check can assert that.

## Verification

`checks/test_ccd_contact.py` (new), 32 cases (`n_free` ∈ {1,3,15,100} × `w_coll` ∈ {0,1} ×
step scale ∈ {1e-3,1e-2,1e-1,1}), distances evaluated on `pb.t_coll` — the grid CCD and the
barrier actually use, not `traj_init.feasibility`'s own:

| assertion | result |
|---|---|
| A — at the returned alpha, every pair/node has `gap > 0` or is no worse than at x0 | 0 violations |
| B — alpha ≤ alpha with `coll_tau = d_wall = 0` (refinement of the legacy test) | 0 violations |
| C — alpha bit-identical with `prune` on and off | 0 differences |
| D — every `c_d[1:]` strictly inside `(0,1)` at the returned alpha | 0 violations |

`checks/test_ccd_equiv.py`: 0 violations, new path 29.9× faster than the legacy split path
(68.3 s → 2.28 s over the 32 cases). Its assertion changed from equality to `new <= old`:
the legacy path's wall side still tests coincidence (`max_step_size_wall` was left alone)
and its collision side runs with `contact = 0`, so agreement is no longer expected — the
contract is conservativeness, and feasibility is asserted in `test_ccd_contact.py`.

## Measured effect

100 agents, `agents/a100_map2_rs_attr10.json`, same config as the baseline apart from the
two new keys:

| | line-search trials | evaluating to 1e9 |
|---|--:|--:|
| baseline (`logs/100feasible_soloattr1.2`) | 48173 | 6643 (13.8%) |
| (a)+(b) only (`logs/100feasible_ccdfix`) | 28583 | 3054 (10.7%) |
| +(c) (`logs/100feasible_ccdbox`) | 11649 | **0** |

`collision_free_step_size` is no longer pinned at 1: the mode is now `0.995` (the box cap
binding) followed by `0.995 · 2^-k`. Mean halvings across the 32 check cases is 5.62 — CCD
itself does more work per call, which is the intended trade: the baseline spent 376 s in
`max_step_size` and 951 s in the line search it was misinforming.

## Config

```yaml
ccd_margin: 1.0e-5   # safety offset ABOVE contact; must stay far below coll_x0/wall_x0
ccd_box_ftb: 0.995   # fraction-to-boundary for the c_d box; relative, since cd_box_x0=1e-4
```

Both registered in `utils._FLOAT_KEYS`. Defaults in `Problem.__init__` reproduce these, so
older config files still load.

## Commit message

```
CCD: test the barrier's feasible set instead of point coincidence

max_step_size asked whether curves touch (dist <= 1e-5) while the clog
barriers go dead at 2*coll_tau / d_wall, and never modelled the box on c_d
at all. 13.8% of line-search trials evaluated to the 1e9 dead branch, and a
fully-dead halving sequence makes RobustArmijo accept an ascent step.

- max_step_size_ccd takes coll_tau/d_wall and tests gap = dist - contact,
  with the "no worse" waiver extended to the wall side (and its gap0 cache)
- fix the sampling off-by-one: w=1 re-tested the start, the candidate
  endpoint w=0 was never evaluated
- cap alpha for the c_d box in closed form (it is affine in alpha) and seed
  the halving search with it via the new alpha0 argument
- conservative triangle-inequality prune in coll_hit, provably result-neutral

checks/test_ccd_contact.py: 32/32 feasible, conservative, prune-neutral,
box-clean. Dead trials 13.8% -> 0%.
```
