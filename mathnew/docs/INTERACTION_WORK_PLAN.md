# Interaction validation sequence

## Current priority (updated 2026-12-16)

The user's updated goal supersedes the historical 100-agent gate below.

1. Test mutual collision on additional independent 20-agent initializations.
   First batch: seeds 20261231, 20270101 and 20270102, each with a different
   30 m map and matched mixed/walking fixtures (six cases). Use fresh original
   inputs, ordinary joint PolySolve, physical duration 40 s, 1601 shared
   range/pair nodes, original weights and gradient criteria.
2. After these collision cases converge, derive and validate attraction, then
   test the complete objective on the same 20-agent cases. Keep collision active.
3. Extend successful complete-objective tests to additional seeds and 50 agents.

Check activation and preserve every requested case's actual termination,
plots and physical-time animations. A finite successful batch establishes
only that batch's convergence, not universal convergence. Existing 100-agent
processes may finish in the background; they no longer block the 20-agent gate.
Temporary work is under `.experiments/pair20_random/`.

### Current evidence and implementation

- Six additional 20-agent collision cases have converged results (three random
  maps, mixed/walking initialization). Four use ordinary Newton; two use the
  trust-region comparison. The difficult mixed case also eventually converged
  with ordinary Newton in 3762 steps. Its walking comparison reached 4000 steps with gradient 0.011932 and did not converge. The same case passed with trust-region.
  See `results/pair20_random_validation/REPORT.md` for both methods and criteria.
- Attraction Section 16 and its C++ full-control gradient/Hessian are implemented.
  SymPy, autograd and collision regressions pass. Commit `4427339` records the
  definition before experiment-driven weight selection.
- All six full-objective 20-agent cases converged through a collision baseline
  followed by attraction weights 0.0001 → 0.001 → 0.01. Each final full gradient
  is below 1e-6. The original fixtures, targets, fixed P0/d0 and convergence
  thresholds remain unchanged. See `results/attraction20_random_validation/REPORT.md`
  for complete costs, all-stage activation audits, paths and 40-second animations.
- Direct agent-block optimization at the final attraction weight converged in
  four of six cases; both map-20261231 cases reached 4000 proposals. The complete
  comparison, including failures and earlier interruptions, is recorded in
  `results/attraction_validation/attempts.json`.
- The 50-agent extension completed on those three random maps with independent
  routes (route seed = map seed + 197), matched mixed/walking initializations,
  and the same staged procedure. The three map files differ; each mode pair has
  identical spatial controls, targets and fixed controls, with different temporal
  initialization. All six collision baselines have now converged and passed
  their accepted-state audits. All six staged complete-objective results are
  verified in `results/attraction50_random_validation/REPORT.md`.
  Verified collision-only results and animations are retained in
  `results/pair50_random_validation/REPORT.md`. Failed and interrupted comparison
  attempts remain recorded separately. Pipelines ran concurrently after their
  corresponding baseline converged, with one compute thread per solve.
  `results/INTERACTION_TIMINGS.md` separates baseline, attraction-stage and total costs.

### Attraction solver diagnostics

An exact-subproblem comparison on seed 20270102 walking uses the same weight
0.01 and original initialization. At accepted checkpoint 100, the upper time
barrier contributes gradient norm 32,283 versus attraction 146; the largest
Hessian diagonal is 3.37e14. The scalar barrier is being evaluated; the issue is
not an omitted sample in this checkpoint.

An opt-in agent-block trust metric is now compared from the same original input.
Each agent's Hessian block defines a spectral scale that compresses stiff
normal directions while retaining soft tangent directions. The transformed
GLOBAL Hessian keeps all cross-agent blocks. This is not independent-agent
optimization and adds no constraint, control projection, changed energy or
stopping tolerance. It is selected with `--trust-metric agent-block`.
Rank-one barrier/tangent, coupled Hessian, fixed-coordinate and strict-barrier
CCD tests pass. The agent-block metric is used in the six successful attraction
pipelines. Conditional-agent and time-aware direction prepasses did not improve
the same-checkpoint comparison and are not used in the selected pipeline.

### Process interruption and continuation

Both original attraction batch parents returned exit code 143. Their eleven
unfinished cases have no final solver status and are recorded as interrupted in
`results/attraction_validation/attempts.json`; one weight-0.01 walking case had
already converged. Do not label those interruptions as numerical nonconvergence.
All six direct agent-block comparisons have finished: four converged and two
reached the proposal limit. The staged runs subsequently converged on all six
original fixtures, without checkpoint restarts.
`--resume PATH` verifies the original fixture, targets, geometry and objective;
it preserves the original gradient reference and accumulates accepted-step counts.
The exact-subproblem walking comparison converged in 913 accepted steps and
982.23 seconds, versus 560 steps and 535.43 seconds for the agent-block comparison.

Pair CCD now evaluates only agents referenced by its existing swept candidate
pairs during conservative advancement. This changes no candidate pair, sample
or step bound. Six frozen 50-agent proposals returned bit-identical step sizes;
17 pair/conditional-pair regression tests passed. Already-running processes keep
their loaded binary; subsequent processes use the improved implementation.

## Historical record

Requested 2026-12-14. Complete each stage before starting the next.

## 1. Existing wall experiments

- Preserve the two 100-agent fixtures, random maps/seeds 20261217 and 20261218.
- Fix failures, rerun both to the existing convergence criteria, and retain plots,
  animations, accepted-iterate feasibility and energy-activation audits.
- Completed: both direct joint runs converged under the original relative
  gradient threshold 1e-10. Seed 20261217: 371 steps, 797.417 s;
  seed 20261218: 474 steps, 1287.462 s. Both accepted-iterate audits passed,
  with all seven energies activated and 40-second animations saved.
- Fixed time-barrier quadrature by using local offsets for integration nodes,
  resolving cancellation at an endpoint gap near 1.3e-12. Formula/tolerances unchanged.
- Added and unit-tested a conservative directional wall-CCD bound that allows
  departure from tiny gaps. The retained runs used the previous Lipschitz CCD;
  subsequent interaction experiments will use the improved bound.
- Independent warm-start trials did not improve convergence and were not adopted.
- Local results: `results/random_maps_wall_100_seed_validation/`.

## 2. Inter-agent collision

- Baseline numerical fixes committed as `b6baaeb`; collision kernel/formulas/tests
  committed separately as `b3a9726`. Larger changes receive incremental commits;
  completion of the full collision test family remains required before attraction.
- Independent derivation, SymPy and all-control autograd checks passed. An initial
  five-agent integration check reached the absolute-gradient criterion in 164
  steps, exercising pair rejection and CCD. This is not the required 100-agent result.
- Existing 100-agent wall-only fixtures have same-time pair overlaps. Construct
  feasible paired mixed/walking initializations before enabling the log barrier.
- If joint solves stall, distinguish CCD/line-search locking from linear-system
  cost using measurements before selecting block, scaled, or constraint-aware methods.

- Derive a same-time pair-distance log barrier, control gradient and Hessian,
  C2 conditions, sampling and matching step-feasibility checks.
- Verify with SymPy and independent autograd; implement explicit C++ derivatives.
- Design and validate independently of the old collision implementation. Any
  requested old-code comparison is descriptive only; it must not set the new
  formula, normalization, parameters, or correctness criteria.
- Record accepted energy, gradient norm, step norm, feasibility counters and
  evaluation/CCD cost during the solve, without extra objective evaluations.
- The first matched Map2 100-agent pair runs did not converge. Both reached
  4000 iterations: mixed 5416.794 s, relative gradient 0.972294; walking
  6556.307 s, relative gradient 0.367921. They used the original tolerances.
  Time-domain trial rejections were 76956 and 127990; final upper gaps reached
  1.1102230246251565e-16. Maximum global Hessian nonzeros were 185034 and
  245376 (3700 total controls). Raw intermediate runs remain in /tmp.
- Sampling diagnosis: the initial 401-node mixed fixture had minimum pair
  distance 0.622984 m, but 801/1601-node checks found 0.342874 m. This fixture
  is insufficient for refined validation. Rebuild the paired initialization
  on 1601 common time nodes and check a finer diagnostic grid.
- Initialization correction: the walking fit previously fixed the initial
  instantaneous speed and forced the final progress to 0.995. It now fits the
  physical-distance reference without fixing that slope, and permits partial
  progress when 40 seconds at 1 m/s cannot cover the curve. A straight 80 m
  regression verifies 40 m travel and approximately 1 m/s throughout.
- Boundary diagnosis: for gap epsilon + a(T-t), the integral of the current
  compact log barrier tends to 11 h^3/(18 a) at endpoint contact (aT >= h).
  SymPy verified this finite limit. In the mixed run, agent 27 had endpoint
  barrier gradient +0.02638 and pair gradient -1.14167 at a gap of 1.11e-16.
  Adding an explicit endpoint barrier to the existing two range terms is a
  proposed model change. The user deferred it on 2026-12-15; it is not implemented.
- `tests/repair_pair_fixture.py` constructs a refined paired fixture using
  endpoint-preserving spatial fits. Temporal controls are fitted on the reference
  geometry, held during feasibility fitting, and physical speeds audited afterward. Its temporary
  overlap/wall penalties are initialization machinery, not simulation energies.
  Same-time neighbor filtering and its analytic gradient have independent tests.
  The refined 100-agent initialization has passed its independent audit:
  1601-node minimum distances 0.658752/0.658792 m (mixed/walking), and
  6401-node diagnostic minima 0.657938/0.658740 m. The 65-node minimum wall
  gap is 0.079924 m; both continuous time-map ranges are [0.005, 0.995].
  Walking is an approximate fit: six agents still have local speeds above
  2 m/s, with maximum 2.93989 m/s. No refined optimization has passed yet.
  Temporary input: `/tmp/crowds_pair_refined/final_input/`.
- Two direct joint reruns on that input used 1601 pair time nodes, unchanged
  formulas and original tolerances. Both were stopped to investigate their slow
  progress: mixed reached iteration 299 in 928.82 s (gradient 1.379e6), and
  walking iteration 271 in 926.97 s (gradient 886.464). Neither converged.
  A separate direction diagnostic on the old stalled mixed state temporarily
  held four outward-pointing endpoint variables, then restored all free variables.
  It reduced the full gradient from 2.765e7 to 2.367e7 in the 80-step probe but
  did not resolve the issue; the restored-variable stage was manually stopped.
  That diagnostic is not a convergence result or a permanent model constraint.
- Pair CCD now bounds only spline supports reached by each candidate update
  (`9310ea6`). Conservative swept boxes also prune pairs that cannot contact
  anywhere along that update. Neither change modifies the energy or time nodes.
- Temporary solver probes use independently scaled agent blocks or sparse QP
  directions with linearized time/wall/pair gaps. All retain the original full
  objective, full gradient, CCD, Armijo check and convergence tolerances. Trust
  bounds and positive curvature approximations affect directions only.
  The five-agent QP preflight converged in 139 steps (absolute gradient 7.40e-7).
  Two stricter 100-agent QP probes stopped at the inner QP iteration limit;
  inexact QP directions and block directions remain under evaluation. No
  100-agent collision convergence has been established, and attraction has
  not started. Prototypes and intermediate outputs remain under `/tmp`.
- The plain block-direction probes were stopped after their time gaps reached
  roughly 1e-15. A sequential conditional-Newton probe evaluates every pair
  involving the updated agent, then checks the full coupled gradient after each
  sweep. Its value changes, block gradients/Hessians and one-agent CCD matched
  the complete C++ evaluator in independent tests. The five-agent case converged
  in 16 sweeps / 133 block updates, 2.371 s, gradient 5.16e-7; pair energy was
  active. The 100-agent mixed probe subsequently failed time-range quadrature
  near an endpoint gap around 2e-34; the walking probe was stopped after similar
  small-gap behavior. These are failed/incomplete 100-agent results.
- A small-QP variant constrains each proposed block direction using linearized
  existing time/wall/pair gaps, then retains the same nonlinear CCD and Armijo
  checks. It adds no energy term, fixed endpoint or projection of controls.
  Five agents converged in 11 sweeps / 96 block updates, 2.295 s, gradient
  4.27e-7. The OSQP block probes were stopped without convergence: walking's
  last recorded sweep was 69 (813.105 s, gradient 343452), mixed's was 73
  (818.996 s, gradient 130003). Global inexact-QP walking was stopped at its
  last recorded iteration 119 (1512.867 s, gradient 230451); mixed exited with
  signal 11 after iteration 135 (1865.430 s, gradient 1.628e7). The cause of
  that process crash is unverified. None is a successful 100-agent result.
- `f76f60f` adds an exact conditional pair-energy C++ kernel: when one agent
  moves and the other positions are held fixed, its energy changes, gradient
  and Hessian match the full coupled objective's block. Tests cover several
  control counts and both supported spatial orders. Computing physical pair
  sample times as T*(q/(Q-1)) also fixes last-sample roundoff beyond T; no
  clamping is used. The 16 pair/block/SymPy tests passed. A local 20-repeat
  kernel timing was 2.71 ms in C++ versus 10.73 ms for the NumPy conditional
  evaluator; this is not a whole-optimizer speed comparison.
- A stalled single-agent direction exposed an inner-QP accuracy problem at
  tiny gaps. With the other 99 agents held fixed, the original OSQP directions
  remained at gradient thousands. Gap-normalized inequalities plus DAQP and
  cubic-extremum cutting planes reduced the same block gradient from 8161 to
  4.23e-7 in 13 accepted updates, then about 2e-13. Its minimum time gap grew
  from 2.67e-14 to 3.38e-6. The actual energy, free controls and tolerances were
  unchanged. This isolated block result does not prove global convergence.
- Two fresh 100-agent probes now use that DAQP direction method on the same
  refined mixed/walking fixtures. Each block update still uses the full
  conditional objective, nonlinear time/wall/pair CCD and Armijo decrease;
  every sweep checks the complete joint objective and gradient. Every accepted
  block update is recorded, in addition to sweep-end snapshots. Original
  convergence thresholds remain unchanged. No endpoint barrier was added.
  Inner QP failures fall back to a positive-curvature direction and still pass
  CCD/line search; unresolved cutting-plane loops do not bypass feasibility.
  These probes remain experimental in /tmp; 100-agent convergence is unproven.
- The continuous cubic range evaluator can also return the normalized times
  of its extrema. This supplies a violated row to a direction QP when a
  between-node fraction-to-boundary residual is negative. It does not replace
  CCD or add a new energy. Tests check the extrema against SciPy, all supported
  temporal control counts, batched constant maps and a violation between the
  original 65 samples.
- Conditional one-agent CCD now has a C++ interface, sharing motion bounds and
  the conservative advancement formula with joint CCD. Its step fractions match
  joint CCD when only that agent moves, including nonlinear geometry/time
  updates. Crossing, tiny-gap departure and invalid-input tests pass; the pair,
  symbolic and time-domain suites contain 27 passing tests. One 100-agent,
  1601-node cached CCD call measured 3.74 ms versus NumPy's 10.04 ms (25-repeat
  medians). Running probes keep their previously loaded evaluator; this timing
  is not an end-to-end solver speedup.
- `PairBlocks` assembles exact moving-subset restrictions using those kernels.
  Each moving-fixed pair contributes once, as does each moving-moving pair;
  cross-agent Hessian blocks are retained. Tests check energy changes, all
  derivatives, CCD and cache refresh against full C++ evaluation for one, two
  and three moving agents, several control counts and both spatial orders.
  A temporary greedy two-agent grouping probe passed its five-agent preflight
  in 14 sweeps / 90 group updates, 3.530 s, gradient 9.59e-7, with plots and
  animation saved. The 20-sweep diagnostic on a saved 100-agent walking state
  did not converge and was later excluded because its checkpoint wrapper
  changed targets, as recorded below. The production default solver and energy
  formulas remain unchanged.
- At the user's request, eight 20-agent cases were run alongside the two
  original 100-agent probes, without waiting for 100-agent convergence. Four
  use identical rows selected from the refined 100-agent input: a seed-20261220
  speed-stratified subset and a subset with stronger initial pair interactions,
  each with mixed/walking controls. Four use newly constructed paired A* inputs
  on the random maps with seeds 20261217 and 20261218. Selection precedes
  optimization; all outcomes, including incomplete phases, are retained in the
  aggregate below. The same conditional-Newton/DAQP method,
  300-sweep first-pass limit, physical 40 s,
  weights, 1601 pair samples, 65 wall samples and gradient tolerances are used.
  Inputs, accepted-update traces and intermediate output are under
  `/tmp/crowds_pair20_study`.
- The two-agent grouping diagnostic completed its 20-sweep limit without
  convergence. An Anderson-acceleration diagnostic exited with signal 11;
  replaying its saved input with Python fault reporting completed 25 sweeps
  without reproducing that crash. Its cause remains unverified. The reduced-space
  joint-direction diagnostic was stopped after the target-preservation error
  below was identified. None of these diagnostics establishes 100-agent
  convergence, and no endpoint barrier was added.
- Target-preservation correction: the benchmark previously defaulted to
  replacing fixture targets with the loaded curve endpoints. Four temporary
  walking-checkpoint diagnostics (grouping, Anderson, Anderson replay and
  reduced-space directions) therefore changed targets by up to 0.008746 m.
  They are excluded from convergence evidence for the original problem; the
  still-running reduced-space diagnostic was stopped. The benchmark now
  preserves fixture targets by default. Endpoint replacement requires an
  explicit option. Checkpoint wrappers additionally compare the targets captured
  by the actual objective with the source fixture. Two regression cases exercise
  default preservation and explicit endpoint replacement through the actual
  objective. Saved-input audits confirmed unchanged targets for both original
  100-agent runs, all eight 20-agent runs and the two new joint-direction
  diagnostics; the latter already explicitly selected fixture targets.
- The initialization-repair utility also preserves source fixture targets,
  including when it resumes a feasibility-fit checkpoint. Its audit compares
  targets between speed modes without assuming they equal current curve
  endpoints. Four regression cases now exercise the benchmark objective and
  fresh/resumed repair output, using targets deliberately different from the
  loaded endpoints. Existing requested fixtures already used those endpoints
  as targets, so this correction does not change their inputs.

### Completed 20-agent comparison

All eight first phases reached their 300-sweep conditional-Newton/DAQP limit
without meeting the gradient criterion. Joint trust-region continuations then
reached the original criterion in all eight cases: four absolute and four
relative. The full coupled objective and its cross-agent Hessian terms were
retained. No energy formula, weight, fixed control or endpoint barrier was added
for these continuations.

| Case | Initial speed | Gradient after 300 sweeps | Final gradient norm | Final relative gradient | Criterion | Accumulated time (s) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Map2 speed-stratified | Mixed | 5.5180e-3 | 1.4670e-6 | 9.6052e-11 | Relative | 296.29 |
| Map2 speed-stratified | Approximately 1 m/s | 9.4382e-4 | 7.9893e-7 | 8.5803e-9 | Absolute | 412.06 |
| Map2 stronger interactions | Mixed | 4.2494e-2 | 1.8088e-6 | 8.6692e-11 | Relative | 368.12 |
| Map2 stronger interactions | Approximately 1 m/s | 3.5049e-1 | 8.9763e-7 | 9.3535e-10 | Absolute | 442.30 |
| Random map 20261217 | Mixed | 3.3306e-4 | 1.5753e-6 | 6.7237e-11 | Relative | 310.58 |
| Random map 20261217 | Approximately 1 m/s | 1.1567e-3 | 8.6739e-7 | 9.5676e-9 | Absolute | 226.04 |
| Random map 20261218 | Mixed | 2.4672e-2 | 4.8643e-6 | 9.4895e-11 | Relative | 265.29 |
| Random map 20261218 | Approximately 1 m/s | 1.4733e-2 | 2.4021e-7 | 2.8739e-10 | Absolute | 214.24 |

The stopping thresholds remain absolute gradient norm <= 1e-6 **or** relative
gradient norm <= 1e-10. The relative denominator is each original fixture's
initial gradient norm, carried through every restart, not the checkpoint's
gradient norm. Saved chain audits confirm original targets and P0.x/P0.y/d0
were preserved throughout all phases.

Three first trust-region continuations (Map2 stratified mixed, Map2 dense mixed,
and random-20261217 mixed) stopped with `step_too_small`. Two others (Map2
stratified walking and Map2 dense walking) reached their continuation trial
limit. They subsequently passed after continuation with a refreshed quadratic
model or a model-decrease safeguard. These incomplete phases are included in
the table's times; each time is the sum of all sequential phases for that case.
Cases ran concurrently, so these times are not isolated performance benchmarks.
Coordinate sweeps and accepted joint steps are different iteration units and
are recorded separately in each result's `continuation_stages`.

Local output: `results/pair20_scale_study/`, with `mixed` and `walking` runs under
each of `map2_stratified`, `map2_dense`, `random_20261217` and `random_20261218`.
Each contains original-to-final path plots, physical-time animations, results
and chain records. These raw
multi-case outputs remain local and are not included in the code commit.
This establishes convergence under the recorded criterion for these eight
initializations; it does not prove universal convergence or local minimality.
The two required 100-agent collision cases remain pending. Attraction has not
started.

### Shared sampled time-range model (2026-12-16)

Following the user's instruction, the range barrier is now a fixed weighted
sum on the same time nodes as its feasibility/maxstep checks. The immutable
node set includes both endpoints and every enabled speed/pair evaluation node.
Positive trapezoidal weights replace the adaptive integral. Maxstep computes
the first affine boundary contact along the control update at these nodes;
between-node extrema impose no additional optimizer constraint. No clamping,
extra endpoint energy, or change to the spatial target is introduced.

Python and C++ implement the same sampled energy and explicit derivatives.
The regression checks passed 68 tests, including SymPy, independent
SciPy/Torch-autograd derivatives, Python/C++ agreement, endpoint behavior,
sample-grid consistency through the benchmark, analytic feasible steps, and
pair-collision kernels/blocks. A fixture-repair test was updated to provide the
explicit source targets required by the earlier target-preservation fix.
The eight converged 20-agent cases above used the previous integral model;
they are historical evidence, not validation of this new objective.

The two 100-agent cases must restart from their original feasible fixtures
using the ordinary joint PolySolve Newton/Pardiso solver and fresh initial
gradient references. No temporal-direction QP or trust-region continuation is
part of these reruns. Original targets, weights, fixed controls and convergence
thresholds are preserved. Attraction still waits for the collision gate.

Fresh mixed/walking runs were launched with 1601 shared time nodes, physical
duration 40 s and the original 4000-iteration cap. Temporary outputs are
`/tmp/crowds_pair_sampled_range/{mixed,walking}`. Both initial states passed and
both runs have accepted Newton steps; no convergence result is recorded yet.

The additional requested six-case comparison is complete under this sampled
model. Using identical 1601-node range grids, both 100-agent cases without
mutual collision and all four 20-agent collision on/off cases converged. Mixed
initializations met the original relative tolerance; walking initializations
met the absolute tolerance. Ordinary joint PolySolve Newton was used from the
fixed original inputs, without continuation or direction modifications.
The 20-agent cases use the first 20 agents of the 100-agent fixtures, with
positive initial collision energy in both speed regimes. Attraction remains
disabled. See `results/sampled_range_collision_ablation/REPORT.md` for all
six outcomes and animations. This completes that requested comparison, but
does not complete the separate 100-agent mutual-collision gate.

Following the request to try 100 agents with mutual collision, the two direct
PolySolve runs continue unchanged. They remained unconverged after roughly
750/680 accepted steps. Two additional fresh-start comparisons will use the
explicitly selected trust-region solver on the identical sampled objective and
fixtures. This is an optimizer comparison, not a new energy: full sparse
Hessian, diagonal scaling, Krylov subproblem, Newton/Cauchy model comparison,
existing CCD, and actual/predicted decrease acceptance. No direction QP or
temporal filter is enabled. All optimizer changes are opt-in; the standard
PolySolve default remains unchanged. Convergence claims await actual results.

### Remaining collision gate

- Analyze joint sparse assembly, active pairs, solve cost and convergence.
- Validate previous-map 100 agents with mixed-speed and approximately 1 m/s
  initialization; then two additional seeds/maps/initializations and 10/20-agent cases.
- Save the existing reusable plots and physical-time animations for each run.
- Commit validated code and documentation; keep multi-seed output local.

## 3. Group attraction

- Start only after collision validation and its commit.
- Derive a specified-group, specified-time-window attraction term (initially a
  soft pair-distance threshold around 2); state limitations for group distribution.
- Repeat C2, SymPy, autograd, explicit C++, old-code comparison, sparse-system
  analysis and the same experiment families above, with collision still enabled.

Common settings: physical duration 40 s, spatial target at the final geometric
control point, only P0.x/P0.y/d0 fixed. No clamping; only enabled energies have
matching feasibility checks. Report actual termination and unchanged tolerances.

### Sparse pair assembly cost (2026-12-16)

The sampled 100-agent PolySolve and opt-in trust-region runs remain in progress.
An independent assembly optimization sums sample contributions inside per-agent
and interacting-pair Hessian blocks before emitting unique sparse entries. It
changes neither the energy, derivatives, coupling pattern nor CCD.

At the two original 100-agent/1601-sample fixtures, three-call median pair
value/gradient/Hessian times changed from 1.224 to 0.148 seconds (mixed), and
1.451 to 0.165 seconds (walking), while other experiments were running. Values
and gradients matched bit for bit; Hessian relative Frobenius differences were
4.60e-16 and 7.14e-16. Full and conditional pair, symbolic and C++ regression
suites: 36 passed. These are kernel measurements, not convergence results.
Already-running processes retain their original binary and timings.
