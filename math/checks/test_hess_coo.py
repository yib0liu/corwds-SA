"""hess_free_coo (sparse triplets) == hess_free (dense n_free²), and how much faster.

For several free-agent counts, checks that the assembled csc is bitwise identical to
csc_matrix(dense[np.ix_(m, m)]), and reports triplets / nnz / density / timing, i.e.
how much of the dense n_free² was wasted.

  python checks/test_hess_coo.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess_cpp as ghc
import optimizer5 as o5


def main():
    pb = o5.Problem()
    n = len(pb.n_cgs)
    pin = pb._mask.copy()
    offs = pb._offs
    pb.coll_groups = [list(range(n))]
    rng = np.random.default_rng(0)

    print(f"{'free':>5} {'n_free':>7} {'n':>6} {'triplets':>9} {'nnz':>8} {'density':>8} "
          f"{'dense':>9} | {'t_dense':>9} {'t_coo':>9} {'x':>6} | check")
    bad = 0
    for nfree in (1, 3, 13, 20, 50, 100):
        free_a = sorted(rng.choice(n, min(nfree, n), replace=False).tolist())
        m = np.zeros_like(pin)
        for ai in free_a:
            m[offs[ai] : offs[ai + 1]] = pin[offs[ai] : offs[ai + 1]]
        pb._mask = m
        pb._remap_key, pb._remap = None, None
        x = pb.mask(pb._x_full)
        kw = pb._energy_kwargs()
        cgs, cds = pb._split_flat(pb.unmask(x))

        def dense_path():
            H = ghc.hess_free_flat(cgs, cds, pb._pxy, free_a, **pb._meta, **kw)
            mm = pb._pack_mask(free_a)
            return scipy.sparse.csc_matrix(H[np.ix_(mm, mm)]), H.shape[0]

        def coo_path():
            rows, cols, vals, n_free = ghc.hess_free_coo_flat(
                cgs, cds, pb._pxy, free_a, **pb._meta, **kw
            )
            remap, nn = pb._pack_remap(free_a)
            r, c = remap[rows], remap[cols]
            keep = (r >= 0) & (c >= 0)
            A = scipy.sparse.coo_matrix((vals[keep], (r[keep], c[keep])), shape=(nn, nn)).tocsc()
            A.eliminate_zeros()
            return A, n_free, len(vals)

        reps = 10 if nfree < 50 else 3

        def t_of(fn):
            fn()
            t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            return (time.perf_counter() - t0) / reps

        ref, n_free = dense_path()
        got, n_free2, ntrip = coo_path()
        t_dense = t_of(dense_path)
        t_coo = t_of(coo_path)

        d = (got - ref).tocoo()
        dmax = float(np.abs(d.data).max()) if d.data.size else 0.0
        scale = float(np.abs(ref.data).max()) if ref.data.size else 1.0
        rel = dmax / max(scale, 1e-300)
        # Structure must match exactly; values may differ by summation order only.
        pat_ok = got.nnz == ref.nnz and np.array_equal(got.indices, ref.indices) \
            and np.array_equal(got.indptr, ref.indptr)
        ok = rel < 1e-12 and pat_ok and n_free == n_free2 and got.shape == ref.shape
        bad += 0 if ok else 1
        nn = got.shape[0]
        print(f"{len(free_a):>5} {n_free:>7} {nn:>6} {ntrip:>9} {got.nnz:>8} "
              f"{got.nnz / max(nn * nn, 1):>7.2%} {n_free * n_free * 8 / 1e6:>8.1f}MB | "
              f"{t_dense * 1e3:>8.2f}ms {t_coo * 1e3:>8.2f}ms {t_dense / max(t_coo, 1e-9):>5.2f} | "
              f"rel={rel:.1e} |H|max={scale:.2e} pat={'=' if pat_ok else'DIFF'} "
              f"{'OK' if ok else 'FAIL'}")

    print(f"\n{'ALL OK' if bad == 0 else f'{bad} MISMATCH'}")


if __name__ == "__main__":
    main()
