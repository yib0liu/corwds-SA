"""Which `solver_params` keys does polysolve actually accept, and do they cut line-search trials?

Round 2 is 89% line search (a100coup255: 2071.6s of 2320.0s), and each accepted step costs
~17 halvings (26.81 LS trials per Newton iteration, vs 1.74 in round 1 and 4.03 in round 3).
polysolve is a compiled .so with no Python API surface, but it embeds its own JSON schema and
`minimize(..., strict_validation=True)` rejects unknown keys -- so acceptance can be probed by
simply trying a key, and the *effect* of a key can be measured by counting the `ls it:` lines
the solver prints (one per trial) on a short block solve.

Usage:
    python checks/diag_polysolve_knobs.py              # which keys are accepted?
    python checks/diag_polysolve_knobs.py --bench      # + trials/iter per line-search variant
"""

import argparse
import contextlib
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import optimizer5 as o5
import polysolve
from utils import CONFIG, unpack_batch_np  # noqa: F401  (unpack_batch_np re-exported for callers)


# Keys worth knowing about, read off the JSON schema embedded in the polysolve .so. The schema's
# own "default" values could not be extracted reliably (they come out shifted by one entry), so
# every value here is a deliberate probe value, not a claimed default.
PROBES = [
    ("(baseline: no extra key)", {}),
    ("(control: unknown key must raise)", {"zzz_not_a_key": 1}),
    ("line_search.step_ratio=0.25", {"line_search": {"step_ratio": 0.25}}),
    ("line_search.step_ratio=0.8", {"line_search": {"step_ratio": 0.8}}),
    ("line_search.Armijo.c=1e-2", {"line_search": {"Armijo": {"c": 1e-2}}}),
    ("line_search.Armijo.c=1e-6", {"line_search": {"Armijo": {"c": 1e-6}}}),
    ("line_search.method=Armijo", {"line_search": {"method": "Armijo"}}),
    ("line_search.default_init_step_size=0.1", {"line_search": {"default_init_step_size": 0.1}}),
    ("line_search.min_step_size=1e-8", {"line_search": {"min_step_size": 1e-8}}),
    ("line_search.max_step_size_iter=8", {"line_search": {"max_step_size_iter": 8}}),
    ("line_search.RobustArmijo.delta_relative_tolerance=1e-4",
     {"line_search": {"RobustArmijo": {"delta_relative_tolerance": 1e-4}}}),
    ("Newton.reg_weight_min=1e-6", {"Newton": {"reg_weight_min": 1e-6}}),
    ("Newton.force_psd_projection=true", {"Newton": {"force_psd_projection": True}}),
    ("delta_relative_tolerance=1e-4", {"delta_relative_tolerance": 1e-4}),
    ("newton_decrement_tol=1e-8", {"newton_decrement_tol": 1e-8}),
    ("first_grad_norm_tol=1e-4", {"first_grad_norm_tol": 1e-4}),
    ("x_delta_tol=1e-8", {"x_delta_tol": 1e-8}),
    ("rel_x_delta_tol=1e-8", {"rel_x_delta_tol": 1e-8}),
]

# Variants for --bench: the ones that plausibly cut halvings.
BENCH = [
    ("baseline", {}),
    ("step_ratio=0.25", {"line_search": {"step_ratio": 0.25}}),
    ("step_ratio=0.8", {"line_search": {"step_ratio": 0.8}}),
    ("Armijo.c=1e-2", {"line_search": {"Armijo": {"c": 1e-2}}}),
    ("init_step_size=0.1", {"line_search": {"default_init_step_size": 0.1}}),
    # The round-2 pathology is 50% "not a descent direction", i.e. an indefinite Hessian:
    # these aim at the direction, not at the halving schedule.
    ("Newton.force_psd_projection=true", {"Newton": {"force_psd_projection": True}}),
    ("Newton.reg_weight_min=1e-6", {"Newton": {"reg_weight_min": 1e-6}}),
    ("Newton.reg_weight_min=1e-4", {"Newton": {"reg_weight_min": 1e-4}}),
    ("max_step_size_iter=8", {"line_search": {"max_step_size_iter": 8}}),
]


# Does polysolve stop on its own when the accepted step collapses? This is the
# "early stop that does not change the path" candidate. `block_stall_*` (OPEN-10 item 5)
# already tried to stop stalled blocks and lost at BOTH scales -- but that implementation
# was chunked re-entry, which tears down and rebuilds the solver (reg_weight adaptation,
# line-search init-step memory, the relative-norm baseline all reset), i.e. it changed the
# Newton path rather than truncating it. A solver-internal tolerance truncates one
# continuous solve: iterations 1..N stay bit-identical to the baseline and only the
# stopping point moves. `min_step_size` is the knob that fires exactly on the stalled
# block's signature (alpha median ~1e-9, vs ~1e-2 healthy and ~1e-4 for the 50-agent
# block that was still descending and must NOT be killed).
STALL = [
    ("baseline (no min_step_size)", {}),
    ("min_step_size=1e-4", {"line_search": {"min_step_size": 1e-4}}),
    ("min_step_size=1e-6", {"line_search": {"min_step_size": 1e-6}}),
    ("min_step_size=1e-8", {"line_search": {"min_step_size": 1e-8}}),
    ("min_step_size=0.5 (force trigger)", {"line_search": {"min_step_size": 0.5}}),
    # newton_decrement_tol is the one *stopping criterion* in the schema that means
    # "expected decrease is too small" -- i.e. a real early stop, evaluated inside a single
    # continuous solve, so unlike chunked re-entry it cannot change the path. The 1e10 row is
    # the sanity check: if the criterion works at all, it must stop immediately; if the
    # solver's newton decrement is NaN (every status line prints `1/2Δx^THΔx=nan`, OPEN-1)
    # then no value will ever fire and that shows up as iters == max for every row.
    ("newton_decrement_tol=1e-8", {"newton_decrement_tol": 1e-8}),
    ("newton_decrement_tol=1e-4", {"newton_decrement_tol": 1e-4}),
    ("newton_decrement_tol=1e-2", {"newton_decrement_tol": 1e-2}),
    ("newton_decrement_tol=1e+2", {"newton_decrement_tol": 1e+2}),
    ("newton_decrement_tol=1e+10 (force)", {"newton_decrement_tol": 1e+10}),
    # x_delta_tol / rel_x_delta_tol also default to 0 (= off) per the polyfem JSON spec, and
    # they are the most literal encoding of "this block has stopped moving": ||dx|| below the
    # tolerance ends the solve. Same property as newton_decrement_tol -- inside one continuous
    # solve, so no path change -- but on the quantity we already measured (alpha ~1e-08).
    ("x_delta_tol=1e-8", {"x_delta_tol": 1e-8}),
    ("x_delta_tol=1e-6", {"x_delta_tol": 1e-6}),
    ("x_delta_tol=1e-4", {"x_delta_tol": 1e-4}),
]

# The other half of the same problem: why is the block ill at all? clog's second derivative is
# (-u^2 - 2u + 3 - 2*ln u) / (u^3 * x0) with u = x/x0, so it blows up like 1/u^3 as a pair
# approaches contact -- ~9e+2 at the top of the band, ~1.2e+5 mid-band, ~3e+10 near contact.
# Round 2 is where the barriers are most active (26.81 LS trials/iter vs 1.74 in round 1 and
# 4.03 in round 3) and `coupling` blocking deliberately groups the closest agents together, so
# it is also where the Hessian is worst: 50% of round-2 Newton directions are not descent
# directions. These knobs attack that from the solver side. `max_step_size_iter` (default 30)
# is the cheap one: it caps the halvings, and 26.81 trials/iter is exactly the cost.
ILL = [
    ("baseline", {}),
    ("max_step_size_iter=8", {"line_search": {"max_step_size_iter": 8}}),
    ("max_step_size_iter=12", {"line_search": {"max_step_size_iter": 12}}),
    ("max_step_size_iter=20", {"line_search": {"max_step_size_iter": 20}}),
    ("force_psd_projection=true", {"Newton": {"force_psd_projection": True}}),
    ("reg_weight_min=1e-4", {"Newton": {"reg_weight_min": 1e-4}}),
    ("reg_weight_min=1e-2", {"Newton": {"reg_weight_min": 1e-2}}),
    ("psd_proj + reg 1e-4", {"Newton": {"force_psd_projection": True,
                                        "reg_weight_min": 1e-4}}),
]


@contextlib.contextmanager
def _capture_fd1():
    """Catch C++ stdout: polysolve's `ls it:` lines go to fd 1, not to sys.stdout."""
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        saved = os.dup(1)
        sys.stdout.flush()
        os.dup2(tmp.fileno(), 1)
        try:
            yield tmp
        finally:
            sys.stdout.flush()
            os.dup2(saved, 1)
            os.close(saved)


def _solve(pb, x_g, extra, max_iterations):
    params = {"solver": "Newton", "max_iterations": max_iterations,
              "allow_out_of_iterations": True, "grad_norm_tol": float(CONFIG["tol_block"])}
    params.update(extra)
    with _capture_fd1() as tmp:
        t0 = time.perf_counter()
        x_new, last = polysolve.minimize(pb, x_g, params, {"solver": "Eigen::PardisoLDLT"},
                                         log_level=polysolve.LogLevel.trace)
        dt = time.perf_counter() - t0
        tmp.seek(0)
        log = tmp.read().decode("utf8", "replace")
    alphas = [float(m) for m in re.findall(r"final_step_size=([0-9.eE+-]+)", log)]
    return x_new, last, dt, log, alphas


def _sweep(pb, x_g, variants, max_iterations, title) -> None:
    """Run `variants` from the same start and report what each one does to the solve.

    The two columns that decide everything: `iters` (did it stop early, and where) and
    whether ‖∇f‖/E match the baseline (a variant that reproduces them bit-for-bit did not
    change the iterate path, which is the whole point -- path-changing knobs can only be
    judged on total wall at two scales, and three earlier ideas died on forgetting that).
    """
    print(f"\n## {title}: max {max_iterations} Newton iters from the same start")
    print(f"  {'variant':34s} {'iters':>6s} {'time':>8s} {'‖∇f‖':>11s} "
          f"{'E':>14s} {'α med':>10s} {'α min':>10s}  note")
    for name, extra in variants:
        try:
            _, last, dt, _, alphas = _solve(pb, x_g, extra, max_iterations)
            it = int(last.get("iterations") or 0)
            am = float(np.median(alphas)) if alphas else float("nan")
            an = min(alphas) if alphas else float("nan")
            note = f"EARLY-STOP at {it}" if it < max_iterations else ""
            print(f"  {name:34s} {it:6d} {dt:7.2f}s "
                  f"{float(last.get('gradNorm') or 0):11.3e} "
                  f"{float(last.get('energy') or 0):14.6e} {am:10.2e} {an:10.2e}  {note}")
        except Exception as exc:  # noqa: BLE001 - the exception text is the answer
            print(f"  {name:34s} {'--':>6s} {'--':>8s} {'--':>11s} {'--':>14s} "
                  f"{'--':>10s} {'--':>10s}  RAISED: {str(exc).splitlines()[0][:70]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", action="store_true",
                    help="also run a short block solve per variant and report trials/iter")
    ap.add_argument("--iters", type=int, default=30, help="max_iterations for the bench solve")
    ap.add_argument("--free", type=int, default=7, help="how many agents are free in the block")
    ap.add_argument("--init", default=None, help="agents JSON (default: CONFIG agents_init_path)")
    ap.add_argument("--block", default=None,
                    help="explicit block, e.g. 9,10,19,36 -- for replaying one bad block")
    ap.add_argument("--stall", action="store_true",
                    help="sweep early-stop / step-floor knobs on this block")
    ap.add_argument("--ill", action="store_true",
                    help="sweep ill-conditioning knobs (max_step_size_iter, psd, reg)")
    args = ap.parse_args()

    if args.init:
        CONFIG["agents_init_path"] = args.init
    cgs0, cds0, p_stars, attrs = o5.load_init_agents()
    w = list(CONFIG["weights"])
    n = len(cgs0)
    if args.block:
        free_a = [int(t) for t in args.block.split(",") if t.strip()]
    else:
        free_a = list(range(min(args.free, n)))
    pb = o5.Problem(cgs0, cds0, p_stars, attrs, w, float(CONFIG["coll_horizon"]),
                    free_agents=free_a)
    x_g = pb.mask(pb._x_full)
    print(f"block: {len(free_a)}/{n} agents free, {x_g.size} DOF, "
          f"init {CONFIG['agents_init_path']}\n")

    print("## acceptance (strict_validation=True => unknown keys raise)")
    accepted = []
    for name, extra in PROBES:
        try:
            _, last, dt, _, _ = _solve(pb, x_g, extra, max_iterations=1)
            ok = True
            err = ""
        except Exception as exc:  # noqa: BLE001 - the exception text is the answer
            ok, err = False, str(exc).splitlines()[0][:90]
            last, dt = {}, 0.0
        if name.startswith("(control"):
            print(f"  {name:52s} {'RAISED (probe works)' if not ok else 'accepted (!! probe is blind)'}")
            continue
        print(f"  {name:52s} {'accepted' if ok else 'rejected'}  "
              f"it={last.get('iterations')} {dt * 1e3:.0f}ms"
              f"{'  ' + err if err else ''}")
        if ok and not name.startswith("(baseline"):
            accepted.append((name, extra))

    if args.stall:
        _sweep(pb, x_g, STALL, args.iters, "early-stop / step-floor probe")
        return 0
    if args.ill:
        _sweep(pb, x_g, ILL, args.iters, "ill-conditioning knobs")
        return 0

    if not args.bench:
        print("\n(no --bench: acceptance only)")
        return 0

    print(f"\n## bench: {args.iters} Newton iterations from the same start, "
          f"trials counted from the solver's own 'ls it:' lines")
    print(f"  {'variant':38s} {'iters':>6s} {'trials':>8s} {'trials/it':>10s} "
          f"{'time':>8s} {'‖∇f‖':>11s} {'E':>14s}")
    for name, extra in BENCH:
        _, last, dt, log, _ = _solve(pb, x_g, extra, args.iters)
        trials = len(re.findall(r"^ls it: \d+", log, re.M))
        it = int(last.get("iterations") or 0)
        print(f"  {name:38s} {it:6d} {trials:8d} "
              f"{(trials / it if it else float('nan')):10.2f} {dt:7.2f}s "
              f"{float(last.get('gradNorm') or 0):11.3e} {float(last.get('energy') or 0):14.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
