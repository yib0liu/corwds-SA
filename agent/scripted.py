"""No-LLM scripted runtime using the exact same ConstraintCompiler for --no_llm / --attract parity."""

from __future__ import annotations

from typing import Any

from .compiler import ConstraintCompiler
from .protocol import CommitmentLedger
from .schemas import (
    AgentPrivateState,
    AgentSystemConfig,
    CurrentIntent,
    OptimizerRequest,
    SimStepObservation,
)


class ScriptedRuntime:
    """Deterministic no-LLM policy reproducing sim/run_world.py's --no_llm / --attract behavior."""

    def __init__(
        self,
        *,
        goals: list[str],
        anchors: dict[str, list[float]],
        config: AgentSystemConfig,
        scripted_attract: list[list[Any]] | None = None,
    ) -> None:
        self.config = config
        self.anchors = anchors
        self.scripted_attract = [
            [list(ids), [float(t0), float(t1)]] for ids, (t0, t1) in (scripted_attract or [])
        ]
        self.ledger = CommitmentLedger(config)
        self.compiler = ConstraintCompiler(anchors, config)
        self.states = [
            AgentPrivateState(agent_id=i, current_intent=CurrentIntent(type="GO", anchor=g))
            for i, g in enumerate(goals)
        ]

    def step(self, obs: SimStepObservation) -> OptimizerRequest:
        raw_step = min(self.config.window, max(0.0, self.config.sim_time - obs.elapsed), obs.horizon)
        tsf = max(1, int(round(raw_step * self.config.sim_fps)))
        time_step = tsf / float(self.config.sim_fps)
        return self.compiler.compile(
            ledger=self.ledger,
            states=self.states,
            obs=obs,
            time_step=time_step,
            scripted_attract=self.scripted_attract,
        )
