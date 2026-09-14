"""Every energy term: autograd vs analytical vs cpp, as a real pass/fail exit code.

`optimizer5.verify_terms` does the work; this is its standalone entry point, and it forces
`verify_grad_hess` on (config.yml ships it false, so a run would otherwise skip and report
"nothing failed" without having checked anything).

    python checks/test_deriv_terms.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import optimizer5 as o5  # noqa: E402
from utils import CONFIG  # noqa: E402


def main() -> int:
    CONFIG["verify_grad_hess"] = True
    cgs, cds, p_stars, attr = o5.load_init_agents()
    pb = o5.Problem(cgs, cds, p_stars, attr, list(CONFIG["weights"]),
                    float(CONFIG["coll_horizon"]))
    bad = o5.verify_terms(pb)
    print(f"\n{'ALL OK' if bad == 0 else f'{bad} TERM(S) FAILED'}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
