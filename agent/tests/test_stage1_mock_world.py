"""Stage 1 Mock-World Test with local llm/Qwen3-4B (GPU Slurm job).

Runs the full decentralized AgentRuntime on `sim/files/mini` with synthetic colliding/crossing
trajectories (no optimizer5 needed) and verifies:
- Batched Qwen3-4B generation (enable_thinking=False)
- Valid JSON / repair rates
- Independent per-agent decisions (no joint narrator)
- Refusal / acceptance calibration & call latency profiling

Submit via Slurm: `sbatch slurms/agent_stage1_qwen3.sh`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent import AgentRuntime, AgentSystemConfig, SimStepObservation  # noqa: E402


def make_crossing_pos(starts: np.ndarray, targets: np.ndarray, horizon: float = 10.0, fps: int = 60, speed: float = 1.4) -> np.ndarray:
    n_t = int(round(horizon * fps)) + 1
    t = np.linspace(0.0, horizon, n_t)[:, None, None]
    delta = targets - starts
    dist = np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1e-6)
    vel = delta / dist * speed
    pos = starts[None, :, :] + t * vel[None, :, :]
    return pos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(REPO_ROOT / "llm" / "Qwen3-4B"))
    ap.add_argument("--scenario", default=str(REPO_ROOT / "sim" / "files" / "mini"))
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--thinking", action="store_true")
    args = ap.parse_args()

    cfg = AgentSystemConfig(
        model_path=args.model,
        backend="transformers",
        enable_thinking=bool(args.thinking),
        max_rounds_per_boundary=5,
        seed=42,
    )
    log_dir = Path(args.out_dir) if args.out_dir else None
    rt = AgentRuntime.from_scenario_dir(
        Path(args.scenario),
        cfg,
        repo_root=REPO_ROOT,
        log_dir=log_dir,
    )

    # Place Bob (0) and Alice (1) walking head-on to cross within ~2s; Carol (2) nearby hurried
    starts = np.array([[13.0, 15.0], [17.0, 15.3], [14.5, 16.5]], dtype=np.float64)
    targets = np.array([[27.0, 15.0], [3.0, 15.0], [27.0, 21.0]], dtype=np.float64)

    elapsed = 0.0
    prev_step = 0.0
    t_start = time.perf_counter()

    for it in range(args.steps):
        pos = make_crossing_pos(starts, targets, horizon=cfg.opt_ahead, fps=cfg.sim_fps)
        obs = SimStepObservation(
            pos=pos,
            reach=[False, False, False],
            info={},
            elapsed=elapsed,
            iteration=it,
            horizon=cfg.opt_ahead,
            prev_time_step=prev_step,
        )
        t0 = time.perf_counter()
        req = rt.step(obs)
        dt = time.perf_counter() - t0
        print(
            f"[stage1][iter={it} t={elapsed:.2f}s] wall={dt:.2f}s "
            f"time_step={req.time_step:.2f}s goals={req.goals} "
            f"attract={req.attraction} dialogs={len(req.dialog_exports)}"
        )
        # Advance synthetic positions to handoff frame
        handoff_fr = min(pos.shape[0] - 1, int(round(req.time_step * cfg.sim_fps)))
        starts = pos[handoff_fr].copy()
        targets = req.ends.copy()
        prev_step = req.time_step
        elapsed += req.time_step

    total_wall = time.perf_counter() - t_start
    summary = {
        "total_wall_s": round(total_wall, 2),
        "llm_calls": rt.backend.total_calls,
        "llm_batches": rt.backend.total_batches,
        "prompt_tokens": rt.backend.total_prompt_tokens,
        "completion_tokens": rt.backend.total_completion_tokens,
        "llm_wall_s": round(rt.backend.total_wall_s, 2),
        "agent_stats": rt.stats,
    }
    print("\n[stage1] summary:", json.dumps(summary, indent=2))
    rt.close()

    # Basic Stage 1 exit gate: at least 1 valid non-fallback decision
    valid_decisions = rt.stats["total_decisions"] - rt.stats["fallback_noops"]
    if valid_decisions <= 0:
        print("STAGE 1 FAIL: zero valid LLM decisions")
        return 1
    print("STAGE 1 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
