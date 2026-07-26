"""Smoke: coupled agent count and free DOF (no Newton)."""
from optimizer2 import Problem, _coupled_agents

problem = Problem()
coupled, n_edges = _coupled_agents(problem)
problem.set_block("joint")
problem.set_agents(None)
free_all = int(problem.mask(problem._x_full).size)
problem.set_agents(coupled if len(coupled) >= 2 else None)
free_c = int(problem.mask(problem._x_full).size) if len(coupled) >= 2 else 0
print(
    f"n_agents={len(problem.trajs)} edges={n_edges} "
    f"coupled={len(coupled)} free_all={free_all} free_coupled={free_c}\n"
    f"agents={coupled}"
)
