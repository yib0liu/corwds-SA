# Decentralized Social–Physical Agent System (`agent/`)

Decentralized, personality-conditioned LLM agent layer for `corwds-SA`. Each agent owns an isolated identity, private state, and memory store, coordinates with peers through a unanimous consent-gated `CommitmentLedger`, and compiles decisions strictly into the fixed trajectory optimizer interface (`ends`, `attraction`, `time_step`).

---

## 1. Framework & Module Map

```text
Optimizer (pos, reach, info)
   │
   ├──► perception.py ──► CPA encounters (t_cpa, d_cpa), crowding, realization diagnostics
   │
   ▼
scheduler.py ──► boundary events, pair hysteresis, alternating talk turns, fair commit order
   │
   ▼
context.py + memory.py ──► isolated, prefix-cached, priority-budgeted per-agent prompts
   │
   ▼
llm_backend.py ──► cross-group batched inference (Qwen3 / any HF CausalLM / vLLM / Mock)
   │
   ▼
decision.py ──► JSON schema, authority, visibility, duplicate-SAY guard + 1-shot repair
   │
   ▼
protocol.py ──► unanimous CommitmentLedger (conversations, go_together, rendezvous, fission)
   │
   ▼
compiler.py ──► temporal exclusivity + kinematic feasibility guard
   │
   └──► OptimizerRequest (ends, attraction, time_step) ──► Optimizer
```

| File | Responsibility |
|---|---|
| `runtime.py` | Top-level `AgentRuntime.step(obs) -> OptimizerRequest` + transactional commits |
| `schemas.py` | All dataclasses (`AgentSystemConfig`, `AgentIdentity`, `AgentPrivateState`, ledger records, `OptimizerRequest`) |
| `population.py` | Loads `agents.json`, `anchors.json`, `env.txt`, `scenario_spec.json` into frozen identities & initial states |
| `perception.py` | Continuous CPA encounters from planned `pos (T, N, 2)`, anchor crowding trends, and post-solve `check_realization()` |
| `scheduler.py` | Boundary events, encounter hysteresis, alternating conversation turn-taking, seeded fair commit order, event-driven `time_step` |
| `memory.py` | Isolated 4-store `AgentMemoryStore` (working, social, provenance-tracked spatial beliefs, episodic) with deterministic budgeted retrieval |
| `context.py` | Prefix-cache-friendly prompt assembly (`You (Agent i)` vs. `<PEER_SPEECH>` delimiting) |
| `prompts.py` | Static system prompt, Big Five behavioral anchor legend, and per-decision-type action menus |
| `llm_backend.py` | `QwenTransformersBackend`, `VLLMBackend`, and `MockLLMBackend` |
| `decision.py` | Schema/authority/visibility/duplicate-utterance validation, 1-shot repair, and `CONTINUE` fallback |
| `protocol.py` | Consent-gated `CommitmentLedger` + deterministic `replay()` |
| `compiler.py` | `resolve_ends()` (ring-offset) + conflict-free `ConstraintCompiler` |
| `world_events.py` | Timed exogenous scenario events with perceptual radius filtering |
| `scripted.py` | Drop-in `ScriptedRuntime` for `--no_llm` / `--attract` regression parity |
| `viz_demo.py` | Closed-loop `AgentRuntime` + `fake_optimizer.py` annotated GIF renderer |

---

## 2. How the Trajectory Optimizer Uses It

The optimizer (`math/optimizer5.py`) and its energy weights are **unchanged**. At each re-plan boundary in `sim/run_world.py`, pass the current solver output into `AgentRuntime.step(obs)`:

```python
from pathlib import Path
from agent import AgentRuntime, AgentSystemConfig, SimStepObservation

cfg = AgentSystemConfig(
    sim_time=35.0,
    opt_ahead=10.0,
    window=5.0,
    model_path="llm/Qwen3-4B",
    backend="transformers",  # or "vllm" / "mock"
)
runtime = AgentRuntime.from_scenario_dir(Path("agent/scenes/uni_club_day"), cfg)

# Inside the re-plan loop:
obs = SimStepObservation(
    pos=pos,                 # (T, N, 2) float64 planned trajectory over [0, horizon]
    reach=reach,             # list[bool] length N
    info=info,               # optimizer info dict
    elapsed=elapsed,         # global simulation time (s)
    iteration=it,
    horizon=horizon,         # active horizon <= opt_ahead
    prev_time_step=prev_dt,  # step flown in previous iteration (for realization checks)
)
req = runtime.step(obs)

# Feed directly into optimizer5:
ends = req.ends              # (N, 2) ring-offset goal endpoints
attract = req.attraction     # [[[ids], [t0, t1]], ...] conflict-free, local [0, horizon]
time_step = req.time_step    # quantized event-driven execution step in [min_step, window]
```

- **Global-to-local projection:** Conversations and commitments live in global time `[T0, T1]` inside `CommitmentLedger` and are projected onto `[0, horizon]` at every re-plan (`go_together` is automatically re-issued every step until arrival or `LEAVE`).
- **Physical feedback loop:** On the next `step(obs)`, `check_realization()` checks whether the flown trajectory actually satisfied each active window (`realized`, `partial_proximity`, `missed_unreachable`, `separated_en_route`, `arrived_desynced`) and wakes affected agents with `REALIZATION_FAILURE` if not.
- **No-LLM / scripted mode:** Use `ScriptedRuntime` (`agent/scripted.py`) with the exact same `step(obs) -> OptimizerRequest` signature.

---

## 3. Agent States, Memory & Protocol

### State Layers (`schemas.py`)
1. **Frozen Identity (`AgentIdentity`)** — immutable during a run:
   - `agent_id`, `name`, `role` (`visitor`, `booth_host`, `hurried_commuter`, `presenter`, etc.)
   - `traits`: Big Five `BigFiveTraits(openness, conscientiousness, extraversion, agreeableness, negative_emotionality)` $\in [0, 1]^5$
   - `values`, anchor-keyed `interests` (`dict[anchor, float]`), `background`, `communication_style`
2. **Private Dynamic State (`AgentPrivateState`)** — versioned, LLM-patched only:
   - `version` (optimistic concurrency check)
   - `subjective`: `mood`, `energy` $[0,1]$, `social_desire` $[0,1]$
   - `agenda`: list of `AgendaItem(anchor, priority, status)` (`active|maybe|done|dropped`)
   - `current_intent`: `GO(anchor)` | `STAY` | `DWELL(seconds)` | `WAIT_FOR(ids, anchor, timeout)`
   - `relationships`: directed per-partner `{affinity, trust, familiarity, note}`
   - `spatial_beliefs`: provenance-tracked `{subject, claim, provenance, observed_at, confidence}`
3. **Shared Physical Truth (`CommitmentLedger`)** — auditable multi-agent records:
   - `InvitationRecord` (`pending` → `committed` | `expired` | `failed_physical`)
   - `ConversationRecord` (alternating turns, global `[t0_global, t1_global]` from word count $\times$ `per_word`)
   - `CommitmentRecord` (`go_together` | `rendezvous`, revision-exact unanimous consent, clean fission via `LEAVE`)

### Four Isolated Memory Stores (`memory.py`)
Retrieved per prompt in strict priority order under `prompt_char_budget` (6000 chars):
1. **Working memory** (never trimmed): pending invitations, active conversation transcript, pending proposals, active commitments.
2. **Social memory**: per-partner episode history (`partner_index`) + directed relationship.
3. **Spatial–social beliefs**: prioritized by active agenda anchors; `direct_observation` supersedes older hearsay (`told_by:<id>`).
4. **Episodic log & summaries**: append-only timestamped log (active-conversation utterances deduplicated out during `talk_turn`).

### Decision Types & Actions (`prompts.py`, `decision.py`)
- **Decision menus:** `encounter`, `invitation_reply`, `talk_turn`, `proposal_reply`, `arrival`, `realization_recovery`, `review`.
- **Self motion actions:** `CONTINUE`, `GO(anchor)`, `STAY`, `DWELL(seconds)`, `WAIT_FOR(ids, anchor, timeout)`.
- **Protocol ops:** `INVITE_TALK`, `ACCEPT_INVITE`, `REJECT_INVITE`, `SAY`, `PASS`, `LEAVE_TALK`, `PROPOSE(go_together|rendezvous)`, `ACCEPT`, `REJECT`, `COUNTER`, `LEAVE`.

---

## 4. How to Replace the LLM Model

Any local HuggingFace `AutoModelForCausalLM` or vLLM-supported model works out of the box (no code edits needed).

### Option A: CLI Override
Pass `--model` (local directory or Hugging Face model ID) and `--backend` (`transformers` | `vllm` | `mock`):
```bash
python agent/viz_demo.py \
  --scenario agent/scenes/uni_club_day \
  --model /path/to/local/model_dir \
  --backend vllm \
  --sim_time 35.0 \
  --out_dir outputs/scene_uni_club_day \
  --out_gif outputs/scene_uni_club_day/demo.gif
```
Add `--thinking` to enable Qwen3 thinking mode (`enable_thinking=True`).

### Option B: Python Config (`AgentSystemConfig`)
```python
cfg = AgentSystemConfig(
    model_path="llm/Qwen3-8B",   # relative to repo_root or absolute path
    backend="vllm",              # "transformers" | "vllm" | "mock"
    enable_thinking=False,       # True enables Qwen3 <think>...</think> reasoning
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.15,     # mitigates verbatim echo in small models
    max_new_tokens=512,
    seed=42,
)
```

### Adding a Custom Backend
Subclass `LLMBackend` in `agent/llm_backend.py`, implement `generate_batch(batch_messages, json_schema=None) -> (list[str], BatchGenerationStats)`, and register it in `build_backend()`.

---

## 5. How to Use the Scenes (`agent/scenes/`)

Four ready-to-run 10-agent benchmark scenes live in `agent/scenes/` (see `agent/scenes/README.md` for full details):
- `agent/scenes/uni_club_day/` — Campus club fair with booth hosts, hurried/skeptical visitors, and coffee-cart + music-jam events.
- `agent/scenes/conference_poster/` — Academic poster hall with presenters, skeptical critic, recruiter, hurried area chair, and live demo + keynote PA.
- `agent/scenes/train_station/` — Concourse information-cascade scene (localized platform 1 → 2 gate change at departure board + final boarding PA).
- `agent/scenes/outdoor_music_festival/` — Multi-stage festival with separated friend crews, secret-set rumor, and headliner PA.

Each scene directory contains all 6 files needed by both `AgentRuntime` and `world/run.py`:
`map.txt`, `world_config.json`, `anchors.json`, `agents.json`, `env.txt`, `scenario_spec.json`.

**Run a scene from the repository root:**
```bash
python agent/viz_demo.py \
  --scenario agent/scenes/train_station \
  --model llm/Qwen3-4B \
  --backend transformers \
  --sim_time 32.0 \
  --out_dir outputs/scene_train_station \
  --out_gif outputs/scene_train_station/demo.gif
```

---

## 6. Testing & Logs

- **Stage 0 contract tests (CPU, no LLM/GPU):** `python -m unittest -v agent/tests/test_stage0_contracts.py` (verifies authority/visibility, unanimous consent + counter-revisions, horizon carry-over, kinematic feasibility, belief provenance, realization diagnostics, deterministic ledger replay, and scripted parity).
- **Closed-loop GIF demo:** `python agent/viz_demo.py --scenario agent/scenes/uni_club_day --model llm/Qwen3-4B --backend transformers --out_dir outputs/demo --out_gif outputs/demo/demo.gif` (use `--backend mock` for a fast CPU dry run).
- **Log streams (`RunLogger`):** Each run writes append-only JSONL files under `<out_dir>/logs/`: `run_manifest.json`, `events.jsonl`, `decisions.jsonl`, `messages.jsonl`, `beliefs.jsonl`, `ledger.jsonl`, `realization.jsonl`, `compiled_requests.jsonl`, and `state_snapshots.jsonl`.
