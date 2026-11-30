# Benchmark Scenes for the Decentralized Social–Physical Agent System

This directory contains four complete, self-contained crowd scenarios designed to showcase and evaluate the decentralized agent architecture (`agent/runtime.py`, `agent/population.py`, `agent/viz_demo.py`, and `sim/run_world.py`).

Each scene includes **10 agents** with contrasting Big Five trait profiles, anchor-keyed interests, prior social ties, and two exogenous world events—one **localized** (testing peer-to-peer belief propagation and information cascades) and one **global PA announcement** (testing crowd-wide redistribution vs. goal persistence).

---

## Directory Structure

```text
agent/scenes/
├── README.md
├── uni_club_day/
│   ├── map.txt              # 30x30 occupancy grid (0=free, 1=booths/walls/planters)
│   ├── world_config.json    # WorldConfig + trajopt solver parameters
│   ├── anchors.json         # 7 booths + central coffee cart
│   ├── agents.json          # 10 collision-free starts, initial goals, personas
│   ├── env.txt              # Natural-language scene description
│   └── scenario_spec.json   # Big Five traits, roles, social graph, world events
├── conference_poster/
│   ├── map.txt              # 32x28 occupancy grid (poster boards, pillars, espresso bar)
│   ├── world_config.json
│   ├── anchors.json         # 4 posters, demo table, espresso bar, exit
│   ├── agents.json
│   ├── env.txt
│   └── scenario_spec.json
├── train_station/
│   ├── map.txt              # 35x26 occupancy grid (platform barrier, kiosk/coffee alcoves)
│   ├── world_config.json
│   ├── anchors.json         # 2 platforms, departure board, kiosk, coffee, benches
│   ├── agents.json
│   ├── env.txt
│   └── scenario_spec.json
└── outdoor_music_festival/
    ├── map.txt              # 37x30 occupancy grid (stage backdrops, sound towers, perimeter)
    ├── world_config.json
    ├── anchors.json         # 3 stages, food, water, merch, chill lawn
    ├── agents.json
    ├── env.txt
    └── scenario_spec.json
```

---

## Scene Summaries

| Scene | Agents | Anchors | Primary Social–Physical Behaviors Tested | World Events |
|---|---|---|---|---|
| **`uni_club_day`** | 10 | `photography club`, `robotics club`, `music club`, `gaming club`, `film society`, `outdoor club`, `free coffee cart` | Booth recruiting (`booth_host`), interest-driven exploration, tired/hurried refusal calibration (`Sarah`, `Devon`, `Hannah`), friend regrouping (`Alex`–`Chris`). | `t=12s` localized pastries at `free coffee cart` ($r=8.5\text{m}$); `t=22s` global PA jam at `music club`. |
| **`conference_poster`** | 10 | `crowd sim poster`, `gaussian splatting poster`, `llm agents poster`, `robot manipulation poster`, `demo table`, `espresso bar`, `hall exit` | Presenter–visitor technical Q&A, skeptical critique (`Claire`, low Agreeableness), hurried area chair (`Elena`), recruiter networking (`Omar`), co-author meetup (`Lucas`–`Rachel`). | `t=10s` localized live demo at `demo table` ($r=8.5\text{m}$); `t=24s` global PA award talk at `hall exit`. |
| **`train_station`** | 10 | `platform 1`, `platform 2`, `departure board`, `ticket kiosk`, `coffee stand`, `waiting benches`, `north entrance` | **Information cascade**: gate change observed only near `departure board` spreads via `Victor`/`Sofia` to commuters heading to `platform 1`; high-urgency refusal (`Marcus`); friend rendezvous (`Liam`–`Maya`); tired commuter (`Gabe`). | `t=10s` localized gate change `platform 1` $\to$ `platform 2` ($r=9.5\text{m}$); `t=21s` global PA final boarding call at `platform 2`. |
| **`outdoor_music_festival`** | 10 | `main stage`, `indie tent`, `electronic dome`, `food trucks`, `water refill`, `merch booth`, `chill lawn` | Multi-stage crowd splitting, secret-set rumor diffusion, separated friend crews (`Elena`–`Jordan`, `Kai`–`Lina`), dehydrated/low-energy avoidance (`Noah`), picky audiophile (`Dante`, low Agreeableness). | `t=12s` localized surprise guest set at `indie tent` ($r=10.5\text{m}$); `t=23s` global PA headliner at `main stage`. |

---

## Schema Compatibility

Every scene folder is directly loadable by `agent.population.load_scenario_bundle(scenario_dir)` and `AgentRuntime.from_scenario_dir(scenario_dir, config)`:

- **`anchors.json`**: `dict[str, [x, y]]` of 2D anchor coordinates in meters.
- **`agents.json`**: list of `{start: [x, y], goal: "<anchor>", fixed: false, personality: "..."}` (compatible with both `AgentRuntime` and legacy `sim/run_world.py`).
- **`env.txt`**: static environment description injected into the shared prefix-cached system prompt.
- **`scenario_spec.json`**: optional extended metadata (`anchor_meta`, `world_events`, `prior_social_graph`, `agent_overrides` with Big Five traits, roles, values, anchor-keyed interests, communication styles, and initial mood/energy/social desire).

---

## Running a Scene

From the repository root, run `agent/viz_demo.py` on any scene directory (a GPU is recommended for `--backend transformers` or `vllm`; use `--backend mock` for a quick CPU dry run):

```bash
python agent/viz_demo.py \
  --scenario agent/scenes/uni_club_day \
  --model llm/Qwen3-4B \
  --backend transformers \
  --sim_time 35.0 \
  --out_dir outputs/scene_uni_club_day \
  --out_gif outputs/scene_uni_club_day/demo.gif
```

Replace `uni_club_day` with `conference_poster`, `train_station`, or `outdoor_music_festival` (recommended `sim_time`: `32–36s`), and set `--model` to your local model path or Hugging Face model ID.
