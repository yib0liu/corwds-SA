"""Are the C++ free-block entry points correct, and what did the two rewrites buy?

Three equivalences, over several free-agent counts:
  flat  : energy/grad/hess_free_flat (flat arrays) vs *_free (Trajectory objects) -> bitwise
  coo   : hess_free_coo (triplets) assembled vs csc_matrix(dense[ix_]) -> same pattern
  cache : with pos_cache (frozen p(t_coll) reused) vs without -> bitwise, and the speedup
Timing for all, plus the dense n_free^2 that the COO path never allocates.

  python checks/test_free_entrypoints.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess_cpp as ghc  # noqa: E402
import optimizer5 as o5  # noqa: E402
from utils import CONFIG, unpack_batch_np  # noqa: E402


def timer(reps: int):
    def t_of(fn):
        fn()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t0) / reps
    return t_of


def main() -> None:
    cgs0, cds0, p_stars, attrs = o5.load_init_agents()
    weights = list(CONFIG["weights"])
    n = len(cgs0)
    rng = np.random.default_rng(0)
    bad = 0

    print(f"{'free':>5} {'n_free':>7} {'n':>6} {'trip':>8} {'nnz':>8} {'dens':>7} {'dense':>8} | "
          f"{'flat E/G/H (traj -> flat)':^34} | {'t_dense':>9} {'t_coo':>8} {'x':>5} | "
          f"{'grad: no cache -> cache':^30} | check")
    for nfree in (1, 3, 13, 20, 50, 100):
        free_a = sorted(rng.choice(n, min(nfree, n), replace=False).tolist())
        pb = o5.Problem(cgs0, cds0, p_stars, attrs, weights,
                        float(CONFIG["coll_horizon"]), free_agents=free_a)
        kw = pb._kw
        flat = pb.unmask(pb.mask(pb._x_full))
        trajs = pb._traj_from_flat(flat)
        cgs, cds = unpack_batch_np(flat, pb.n_cgs, pb.n_cds)
        args = (cgs, cds, pb._pxy, free_a)
        cache = pb._pos_cache

        # ---- pos_cache must not change a single bit, only the time ----
        e_c = ghc.energy_free_flat(*args, pos_cache=cache, **pb._meta, **kw)
        g_c = ghc.grad_free_flat(*args, pos_cache=cache, **pb._meta, **kw)
        h_c = ghc.hess_free_coo_flat(*args, pos_cache=cache, **pb._meta, **kw)
        h_n = ghc.hess_free_coo_flat(*args, **pb._meta, **kw)
        cache_ok = (e_c == ghc.energy_free_flat(*args, **pb._meta, **kw)
                    and np.array_equal(g_c, ghc.grad_free_flat(*args, **pb._meta, **kw))
                    and all(np.array_equal(a, b) for a, b in zip(h_c, h_n)))

        # ---- flat glue vs Trajectory glue: must be bitwise identical ----
        de = abs(ghc.energy_free(trajs, pb.p_stars, free_a, **kw)
                 - ghc.energy_free_flat(*args, **pb._meta, **kw))
        dg = float(np.max(np.abs(ghc.ana_grad_free(trajs, pb.p_stars, free_a, **kw).numpy()
                                 - ghc.grad_free_flat(*args, **pb._meta, **kw))))
        dh = float(np.max(np.abs(ghc.ana_hess_free(trajs, pb.p_stars, free_a, **kw).numpy()
                                 - ghc.hess_free_flat(*args, **pb._meta, **kw))))

        def dense_path():
            H = ghc.hess_free_flat(*args, **pb._meta, **kw)
            m = pb._pack_mask
            return scipy.sparse.csc_matrix(H[np.ix_(m, m)]), H.shape[0]

        def coo_path():
            rows, cols, vals, n_free = ghc.hess_free_coo_flat(*args, **pb._meta, **kw)
            r, c = pb._remap[rows], pb._remap[cols]
            keep = (r >= 0) & (c >= 0)
            A = scipy.sparse.coo_matrix(
                (vals[keep], (r[keep], c[keep])), shape=(pb._n_free,) * 2
            ).tocsc()
            A.eliminate_zeros()
            return A, n_free, len(vals)

        t_c = timer(10 if nfree < 50 else 3)
        t_nocache = t_c(lambda: ghc.grad_free_flat(*args, **pb._meta, **kw))
        t_cache = t_c(lambda: ghc.grad_free_flat(*args, pos_cache=cache, **pb._meta, **kw))

        ref, n_free = dense_path()
        got, n_free2, ntrip = coo_path()
        t_of = timer(10 if nfree < 50 else 3)
        t_dense, t_coo = t_of(dense_path), t_of(coo_path)
        t_traj = t_of(lambda: ghc.ana_hess_free(pb._traj_from_flat(flat), pb.p_stars, free_a, **kw))

        d = (got - ref).tocoo()
        scale = float(np.abs(ref.data).max()) if ref.data.size else 1.0
        rel = (float(np.abs(d.data).max()) if d.data.size else 0.0) / max(scale, 1e-300)
        # Pattern must match exactly; values may differ by duplicate summation order only.
        same_pat = (got.nnz == ref.nnz and np.array_equal(got.indices, ref.indices)
                    and np.array_equal(got.indptr, ref.indptr))
        ok = (de == 0.0 and dg == 0.0 and dh == 0.0 and rel < 1e-12 and same_pat
              and n_free == n_free2 and got.shape == ref.shape and cache_ok)
        bad += 0 if ok else 1
        nn = got.shape[0]
        print(f"{len(free_a):>5} {n_free:>7} {nn:>6} {ntrip:>8} {got.nnz:>8} "
              f"{got.nnz / max(nn * nn, 1):>6.2%} {n_free** 2 * 8 / 1e6:>7.1f}MB | "
              f"|Δ| E={de:g} G={dg:g} H={dh:g}, {t_traj * 1e3:7.1f}->{t_dense * 1e3:6.1f}ms | "
              f"{t_dense * 1e3:>8.2f}ms {t_coo * 1e3:>7.2f}ms {t_dense / max(t_coo, 1e-9):>4.2f} | "
              f"cache {t_nocache * 1e3:6.2f}->{t_cache * 1e3:6.2f}ms "
              f"{t_nocache / max(t_cache, 1e-9):4.2f}x {'=' if cache_ok else'DIFF'} | "
              f"rel={rel:.0e} |H|max={scale:.1e} {'OK' if ok else 'FAIL'}")

    print(f"\n{'ALL OK' if bad == 0 else f'{bad} MISMATCH'}")
    assert bad == 0, f"{bad} of 6 free-agent counts mismatched"


if __name__ == "__main__":
    main()
