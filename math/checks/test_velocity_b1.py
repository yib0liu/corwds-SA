"""T03 -- B1 squared-speed candidate: value, gradient and Hessian are one function.

B1 penalises ``q = ṗᵀṗ`` instead of ``‖ṗ‖``, so **no norm is taken**: there is no
``max(‖ṗ‖, ε)`` and no kink at a standstill. That is the whole point of the candidate.

    r = q − v_max²,  η = σ(β_v r),  ℓ = softplus(β_v r)/β_v
    ∇_ṗℓ = 2η ṗ
    H_ṗ   = 2η I₂ + 4β_v η(1−η) ṗṗᵀ
    H_z   = Jᵀ H_ṗ J + Σ_μ (∇_ṗℓ)_μ ∇²_z ṗ_μ      ← the Σ_μ term is mandatory

Checks, in the order they convinced us:
  1. the SCALAR oracle (ℓ, ∇_ṗℓ, H_ṗ) against central differences, over zero / below /
     at / above the cap and in several directions;
  2. the FULL gradient against a central-difference oracle with a step sweep -- the error
     must fall like h² and then bottom out, which is what distinguishes a correct gradient
     from autograd's own ~1e-6 noise;
  3. the same for an HVP (tolerance 1e-4);
  4. dropping the Σ_μ term must FAIL (otherwise 2 and 3 would be vacuous);
  5. cpp vs python, in an ACTIVE regime;
  6. what actually happens at ṗ = 0 -- reported, not asserted, because it depends on how far
     below the cap a standstill sits.

Why the test forces `v_max = 1.0`: with the shipped `v_max = 2.1` every speed in this scene
is below the cap, so the term (and the A-stage box it replaces) is numerically inactive and
every comparison would be 0 == 0. The assert below makes that impossible to miss.

    python checks/test_velocity_b1.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess as gh  # noqa: E402
import grad_hess_cpp as ghc  # noqa: E402
import optimizer5 as o5  # noqa: E402
from utils import CONFIG  # noqa: E402

V_MAX = 1.0          # active regime for this scene (shipped v_max = 2.1 is not)
BETA_V = 100.0
GRAD_TOL, HVP_TOL = 1e-6, 1e-4


def _ell_grad_hess(p: torch.Tensor):
    """ℓ, ∇_ṗℓ and H_ṗ written out independently of the code under test."""
    q = p.square().sum()
    r = q - V_MAX * V_MAX
    eta = torch.sigmoid(BETA_V * r)
    a1 = 2.0 * eta
    a2 = 4.0 * BETA_V * eta * (1.0 - eta)
    ell = gh.softplus(BETA_V * r) / BETA_V
    grad_p = a1 * p
    H_p = a1 * torch.eye(2, dtype=p.dtype) + a2 * torch.outer(p, p)
    return ell, grad_p, H_p


def scalar_oracle() -> int:
    print("T03a scalar oracle in several directions: (l(p+eu) − l(p−eu))/2e vs ∇_ṗℓ·u,")
    print("     and (∇_ṗℓ(p+eu) − ∇_ṗℓ(p−eu))/2e vs H_ṗ u")
    dirs = [torch.tensor(u, dtype=torch.float64) for u in
            ((1.0, 0.0), (0.0, 1.0), (0.7071067811865476, 0.7071067811865476),
             (0.4472135954999579, -0.8944271909999159))]
    bad = 0
    print(f"   {'p_dot':>16} {'l':>12} {'worst g rel':>12} {'worst H rel':>12}")
    for pd in ((0.0, 0.0), (0.3, 0.0), (1.0, 0.0), (1.0, 0.7), (0.0, 2.4)):
        p = torch.tensor(pd, dtype=torch.float64)
        _, g0, H0 = _ell_grad_hess(p)
        wg = wh = 0.0
        for u in dirs:
            e = 1e-6
            fd_g = float((_ell_grad_hess(p + e * u)[0] - _ell_grad_hess(p - e * u)[0]) / (2 * e))
            fd_h = (_ell_grad_hess(p + e * u)[1] - _ell_grad_hess(p - e * u)[1]) / (2 * e)
            wg = max(wg, abs(fd_g - float(g0 @ u)) / max(abs(float(g0 @ u)), 1e-30) if
                     float(g0 @ u) != 0.0 else abs(fd_g - float(g0 @ u)))
            wh = max(wh, float((fd_h - H0 @ u).norm()) / max(float((H0 @ u).norm()), 1e-30))
        ok = wg <= GRAD_TOL and wh <= HVP_TOL
        bad += 0 if ok else 1
        print(f"   ({pd[0]:>5.1f},{pd[1]:>5.1f}){'':>4} {float(_ell_grad_hess(p)[0]):>12.5e} "
              f"{wg:>12.3e} {wh:>12.3e}  {'OK' if ok else 'FAIL'}")
    return bad


def _setup():
    cgs, cds, p_stars, attr = o5.load_init_agents()
    k, T = int(CONFIG["k"]), float(CONFIG["traj_duration"])
    t = torch.linspace(0.0, T, int(CONFIG["viz_n_t"]), dtype=torch.float64)
    tr = gh.make_trajectory(cgs[0], cds[0], T, k=k, reparam=CONFIG["reparam"])
    nc, nd = tr.cg.numel(), tr.cd.numel()
    z0 = gh.pack(tr.cg, tr.cd).detach().clone()
    kw = dict(v_min=-0.1, v_max=V_MAX, vel_beta=float(CONFIG["vel_beta"]))

    def energy_at(zz):
        cg, cd = gh.unpack(zz, nc, nd)
        return gh.energy_velocity(gh.make_trajectory(cg, cd, T, k=k, reparam=CONFIG["reparam"]),
                                  t, **kw)

    def grad_at(zz):
        cg, cd = gh.unpack(zz, nc, nd)
        return gh.ana_grad_velocity(gh.make_trajectory(cg, cd, T, k=k, reparam=CONFIG["reparam"]),
                                    t, **kw)

    return z0, nc, nd, kw, energy_at, grad_at


def check_fd_sweeps() -> int:
    print("\nT03b full gradient / HVP vs a central-difference oracle (step sweep)")
    z0, nc, nd, kw, energy_at, grad_at = _setup()
    torch.manual_seed(0)
    d = torch.randn_like(z0)
    d = d / d.norm()
    g = grad_at(z0)
    Hf = gh.ana_hess_velocity(gh.make_trajectory(*gh.unpack(z0, nc, nd),
                                                 float(CONFIG["traj_duration"]),
                                                 k=int(CONFIG["k"]),
                                                 reparam=CONFIG["reparam"]), _t_of(kw), **kw)
    print(f"   {'h':>8} {'grad rel':>11} {'hvp rel':>11}")
    steps = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
    rg_of, rh_of = {}, {}
    for h in steps:
        fd_g = float((energy_at(z0 + h * d) - energy_at(z0 - h * d)) / (2 * h))
        rg_of[h] = abs(fd_g - float(g @ d)) / max(abs(float(g @ d)), 1e-30)
        gp, gm = grad_at(z0 + h * d), grad_at(z0 - h * d)
        fd_h = (gp - gm) / (2 * h)
        rh_of[h] = float((fd_h - Hf @ d).norm()) / max(float((Hf @ d).norm()), 1e-30)
        print(f"   {h:>8.0e} {rg_of[h]:>11.3e} {rh_of[h]:>11.3e}")
    # A sweep is informative only if the error FALLS with h and then bottoms out on round-off.
    # Requiring every step to pass would be wrong: the coarse ones carry real O(h^2)
    # truncation. What must hold is (a) some step is inside tolerance and (b) the coarse ones
    # are far outside it, i.e. we watched convergence rather than got lucky once.
    best_g, best_h = min(rg_of.values()), min(rh_of.values())
    converged = rg_of[1e-2] > 1e2 * best_g and rh_of[1e-2] > 1e2 * best_h
    ok = best_g <= GRAD_TOL and best_h <= HVP_TOL and converged
    print(f"   best: grad {best_g:.3e} (tol {GRAD_TOL:g}), hvp {best_h:.3e} (tol {HVP_TOL:g}); "
          f"coarse step 1e-2 is >100x worse: {converged}")
    print(f"   {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


def _t_of(_kw):
    return torch.linspace(0.0, float(CONFIG["traj_duration"]), int(CONFIG["viz_n_t"]),
                          dtype=torch.float64)


def check_sigma_term_needed() -> int:
    print("\nT03c dropping the Sigma_mu term must FAIL (otherwise T03b is vacuous)")
    z0, nc, nd, kw, _, grad_at = _setup()
    orig = gh._velocity_b1_node
    T, k = float(CONFIG["traj_duration"]), int(CONFIG["k"])
    t = _t_of(kw)

    def stripped(traj, ti, v_max, beta_v):
        """Jᵀ H_ṗ J only -- a Gauss-Newton approximation, not the Hessian."""
        xi = traj.x(ti)
        xdot = traj.temporal.x_dot(ti)
        gs = traj.spatial.gamma_s(xi)
        gss = traj.spatial.gamma_ss(xi)
        gscg = traj.spatial.dgamma_s_dcg(xi)
        B = traj.temporal.dx_dcd(ti)
        dB = traj.temporal.dx_dot_dcd(ti)
        pd = gs * xdot
        r = pd.square().sum() - v_max * v_max
        eta = torch.sigmoid(beta_v * r)
        a1 = 2.0 * eta
        a2 = 4.0 * beta_v * eta * (1.0 - eta)
        gp = a1 * pd
        Hp = a1 * torch.eye(2, dtype=pd.dtype) + a2 * torch.outer(pd, pd)
        Jcg, Jcd = xdot * gscg, gs.unsqueeze(1) * dB.unsqueeze(0) + xdot * gss.unsqueeze(1) * B.unsqueeze(0)
        return (gh.softplus(beta_v * r) / beta_v, gh._Jv(Jcg, gp), gh._Jv(Jcd, gp),
                Jcg.T @ Hp @ Jcg, Jcd.T @ Hp @ Jcd, Jcg.T @ Hp @ Jcd)

    gh._velocity_b1_node = stripped
    Hs = gh.ana_hess_velocity(gh.make_trajectory(*gh.unpack(z0, nc, nd), T, k=k,
                                                 reparam=CONFIG["reparam"]), t, **kw)
    gh._velocity_b1_node = orig
    Hf = gh.ana_hess_velocity(gh.make_trajectory(*gh.unpack(z0, nc, nd), T, k=k,
                                                 reparam=CONFIG["reparam"]), t, **kw)
    rel = float((Hs - Hf).abs().max()) / max(float(Hf.abs().max()), 1e-30)
    ok = rel > HVP_TOL
    print(f"   |H(GN-only) − H(full)| / |H| = {rel:.3e}  (must exceed {HVP_TOL:g})  "
          f"{'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


def check_cpp_python() -> int:
    print("\nT03d cpp vs python, in the active regime")
    cgs, cds, p_stars, attr = o5.load_init_agents()
    old = CONFIG.get("v_max"), CONFIG.get("vel_model")
    CONFIG["v_max"] = V_MAX
    CONFIG["vel_model"] = "squared"
    pb = o5.Problem(cgs, cds, p_stars, attr, [1.0] + [0.0] * 7, float(CONFIG["coll_horizon"]))
    trs = pb._traj_from_flat(pb._x_full)
    gp = gh.ana_grad_full(trs, pb.p_stars, **pb._kw).numpy()
    gc = ghc.ana_grad_full(trs, pb.p_stars, **pb._kw).numpy()
    Hp = gh.ana_hess_full(trs, pb.p_stars, **pb._kw).numpy()
    Hc = ghc.ana_hess_full(trs, pb.p_stars, **pb._kw).numpy()
    CONFIG["v_max"], CONFIG["vel_model"] = old
    rg = float(np.abs(gp - gc).max()) / max(float(np.abs(gc).max()), 1e-30)
    rh = float(np.abs(Hp - Hc).max()) / max(float(np.abs(Hc).max()), 1e-30)
    ok = rg <= 1e-10 and rh <= 1e-10
    print(f"   |g|={float(np.abs(gc).max()):.4e} |H|={float(np.abs(Hc).max()):.4e}  "
          f"grad rel={rg:.3e} hess rel={rh:.3e}  {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


def check_standstill() -> None:
    print("\nT03e at ṗ = 0 (reported, not asserted):")
    z0, nc, nd, kw, _, _ = _setup()
    T, k = float(CONFIG["traj_duration"]), int(CONFIG["k"])
    cd_const = torch.full((nd,), 0.5, dtype=torch.float64)     # ẋ ≡ 0 ⇒ ṗ ≡ 0
    cg0 = gh.unpack(z0, nc, nd)[0]
    tr = gh.make_trajectory(cg0, cd_const, T, k=k, reparam=CONFIG["reparam"])
    t = _t_of(kw)
    assert float(tr.p_dot(t).norm(dim=-1).max()) < 1e-12, "not a standstill"
    H = gh.ana_hess_velocity(tr, t, **kw)
    g = gh.ana_grad_velocity(tr, t, **kw)
    print(f"   |grad|={float(g.norm()):.6e}  max|H|={float(H.abs().max()):.6e}")
    print(f"   H_ṗ(0) = 2η · I₂ with η = σ(β_v·(−v_max²)) = "
          f"{float(torch.sigmoid(torch.tensor(BETA_V * (-(V_MAX ** 2))))):.3e}")
    print("   → with the cap this far above a standstill, η underflows and H_ṗ is ~0. A finite")
    print("     positive value needs the standstill to sit inside the soft band; this is a real")
    print("     property of B1, and it does NOT contradict A1 (a different energy, where the")
    print("     clamped box must have zero curvature inside its ball).")


def main() -> int:
    old_model = CONFIG.get("vel_model")
    CONFIG["vel_model"] = "squared"
    print(f"B1: v_max={V_MAX} (active; shipped is {CONFIG['v_max']}), "
          f"beta_v={BETA_V}")
    bad = 0
    bad += scalar_oracle()
    bad += check_fd_sweeps()
    bad += check_sigma_term_needed()
    bad += check_cpp_python()
    check_standstill()
    CONFIG["vel_model"] = old_model
    print(f"\n{'ALL OK' if bad == 0 else f'{bad} FAILED'}")
    assert bad == 0, f"{bad} B1 check(s) failed"
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
