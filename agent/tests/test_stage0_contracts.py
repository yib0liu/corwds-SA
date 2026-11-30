"""Stage 0 Contract Tests (Section 15A) — no GPU / no optimizer required.

Run via Slurm: `sbatch slurms/agent_stage0.sh`
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent import (  # noqa: E402
    AgentRuntime,
    AgentSystemConfig,
    CommitmentLedger,
    MockLLMBackend,
    ScriptedRuntime,
    SimStepObservation,
    WorldEvent,
    resolve_ends,
)
from agent.decision import validate_decision  # noqa: E402
from agent.memory import AgentMemoryStore  # noqa: E402
from agent.perception import check_realization  # noqa: E402
from agent.population import build_population  # noqa: E402
from agent.schemas import AgentObservation, SpatialBelief  # noqa: E402


ANCHORS = {
    "entrance": [3.0, 15.0],
    "exit": [27.0, 15.0],
    "cafe": [27.0, 21.0],
    "bench": [3.0, 9.0],
}

AGENTS_RAW = [
    {"start": [10.0, 15.0], "goal": "exit", "personality": "Name is Bob. Friendly commuter."},
    {"start": [11.0, 15.0], "goal": "entrance", "personality": "Name is Alice. Curious and chatty."},
    {"start": [12.0, 15.2], "goal": "cafe", "personality": "Name is Carol. Hurried commuter."},
]


def _linear_pos(starts: np.ndarray, vels: np.ndarray, horizon: float = 10.0, fps: int = 60) -> np.ndarray:
    n_t = int(round(horizon * fps)) + 1
    t = np.linspace(0.0, horizon, n_t)[:, None, None]
    return starts[None, :, :] + t * vels[None, :, :]


class TestStage0Contracts(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = AgentSystemConfig(backend="mock", seed=123)
        self.identities, self.states = build_population(AGENTS_RAW, ANCHORS)

    def test_01_authority_and_visibility_validation(self) -> None:
        obs = AgentObservation(
            agent_id=0,
            elapsed=0.0,
            remaining_time=50.0,
            since_last_decision=0.0,
            position=(10.0, 15.0),
            current_goal="exit",
            goal_dist=17.0,
            goal_eta=9.4,
            reached_goal=False,
        )
        # Wrong agent_id -> rejected
        bad_auth = json.dumps({"agent_id": 1, "base_version": 0, "actions": [{"type": "CONTINUE"}]})
        dec, err = validate_decision(
            bad_auth,
            agent_id=0,
            expected_version=0,
            decision_type="review",
            observation=obs,
            visible_agent_ids={1},
            valid_anchors=set(ANCHORS),
            config=self.cfg,
        )
        self.assertIsNone(dec)
        self.assertIn("Authority violation", err or "")

        # Relationship update for unseen agent 2 -> rejected
        bad_vis = json.dumps(
            {
                "agent_id": 0,
                "base_version": 0,
                "state_patch": {"relationships": {"2": {"affinity": 0.9}}},
                "actions": [{"type": "CONTINUE"}],
            }
        )
        dec2, err2 = validate_decision(
            bad_vis,
            agent_id=0,
            expected_version=0,
            decision_type="review",
            observation=obs,
            visible_agent_ids={1},
            valid_anchors=set(ANCHORS),
            config=self.cfg,
        )
        self.assertIsNone(dec2)
        self.assertIn("unseen agent 2", err2 or "")

    def test_02_unanimous_consent_and_counter_revision(self) -> None:
        led = CommitmentLedger(self.cfg)
        comm = led.create_proposal(
            proposer_id=0,
            activity="go_together",
            anchor="cafe",
            participants=[0, 1, 2],
            elapsed=2.0,
        )
        assert comm is not None
        self.assertEqual(comm.status, "pending")
        self.assertFalse(comm.has_unanimous_consent())

        # Partial acceptance (only agent 1 accepts) -> must NOT activate
        led.respond_proposal(commit_id=comm.commit_id, agent_id=1, op_type="ACCEPT", elapsed=2.0, revision_id=1)
        self.assertEqual(comm.status, "pending")
        self.assertFalse(comm.has_unanimous_consent())

        # Agent 2 counters with bench -> revision 2, clears old consents!
        led.respond_proposal(
            commit_id=comm.commit_id,
            agent_id=2,
            op_type="COUNTER",
            elapsed=2.0,
            new_anchor="bench",
        )
        self.assertEqual(comm.revision_id, 2)
        self.assertEqual(comm.anchor, "bench")
        self.assertEqual(comm.status, "pending")

        # Stale revision 1 acceptance ignored
        led.respond_proposal(commit_id=comm.commit_id, agent_id=0, op_type="ACCEPT", elapsed=2.0, revision_id=1)
        self.assertEqual(comm.status, "pending")

        # Exact revision 2 unanimous acceptance -> committed!
        led.respond_proposal(commit_id=comm.commit_id, agent_id=0, op_type="ACCEPT", elapsed=2.0, revision_id=2)
        led.respond_proposal(commit_id=comm.commit_id, agent_id=1, op_type="ACCEPT", elapsed=2.0, revision_id=2)
        self.assertEqual(comm.status, "committed")
        self.assertTrue(comm.has_unanimous_consent())

    def test_03_horizon_carryover_and_go_together_reissue(self) -> None:
        # Agent 0 invites Agent 1; Agent 1 accepts; they say long lines spanning > window and agree to go_together
        def handler(msgs: list[dict[str, str]], _idx: int) -> dict:
            user = msgs[1]["content"]
            ctx = json.loads(user.split("Your Private Context:\n", 1)[1])
            aid = ctx["identity"]["agent_id"]
            ver = ctx["private_state"]["version"]
            if "Decision type: ENCOUNTER" in user and aid == 0:
                return {
                    "agent_id": 0,
                    "base_version": ver,
                    "decision_type": "encounter",
                    "actions": [{"type": "CONTINUE"}],
                    "protocol_ops": [{"type": "INVITE_TALK", "participants": [0, 1]}],
                    "messages": [{"to": [1], "text": "Hey Alice want to grab coffee together right now?"}],
                    "next_review_after_seconds": 30,
                    "decision_summary": "Invited Alice.",
                }
            if "Decision type: INVITATION_REPLY" in user and aid == 1:
                inv_id = ctx["working_memory"]["pending_invitations"][0]["invite_id"]
                return {
                    "agent_id": 1,
                    "base_version": ver,
                    "decision_type": "invitation_reply",
                    "actions": [{"type": "CONTINUE"}],
                    "protocol_ops": [{"type": "ACCEPT_INVITE", "invite_id": inv_id}],
                    "next_review_after_seconds": 30,
                    "decision_summary": "Accepted Bob's invite.",
                }
            if "Decision type: TALK_TURN" in user:
                conv = ctx["working_memory"]["active_conversations"][0]
                cid = conv["conv_id"]
                if aid == 0 and len(conv["transcript"]) == 1:
                    return {
                        "agent_id": 0,
                        "base_version": ver,
                        "decision_type": "talk_turn",
                        "actions": [{"type": "CONTINUE"}],
                        "protocol_ops": [
                            {"type": "SAY", "conv_id": cid, "text": "The cafe is open and quiet let us walk over together today."},
                            {"type": "PROPOSE", "activity": "go_together", "anchor": "cafe", "participants": [0, 1]},
                        ],
                        "next_review_after_seconds": 30,
                        "decision_summary": "Proposed cafe.",
                    }
                if aid == 1 and ctx["working_memory"]["pending_proposals"]:
                    prop = ctx["working_memory"]["pending_proposals"][0]
                    return {
                        "agent_id": 1,
                        "base_version": ver,
                        "decision_type": "talk_turn",
                        "actions": [{"type": "CONTINUE"}],
                        "protocol_ops": [
                            {"type": "PASS", "conv_id": cid},
                            {"type": "ACCEPT", "commit_id": prop["commit_id"], "revision_id": prop["revision_id"]},
                        ],
                        "next_review_after_seconds": 30,
                        "decision_summary": "Accepted cafe go_together.",
                    }
                return {
                    "agent_id": aid,
                    "base_version": ver,
                    "decision_type": "talk_turn",
                    "actions": [{"type": "CONTINUE"}],
                    "protocol_ops": [{"type": "PASS", "conv_id": cid}],
                    "next_review_after_seconds": 30,
                    "decision_summary": "Passed.",
                }
            if "Decision type: PROPOSAL_REPLY" in user and aid == 1 and ctx["working_memory"]["pending_proposals"]:
                prop = ctx["working_memory"]["pending_proposals"][0]
                return {
                    "agent_id": 1,
                    "base_version": ver,
                    "decision_type": "proposal_reply",
                    "actions": [{"type": "CONTINUE"}],
                    "protocol_ops": [
                        {"type": "ACCEPT", "commit_id": prop["commit_id"], "revision_id": prop["revision_id"]},
                    ],
                    "next_review_after_seconds": 30,
                    "decision_summary": "Accepted cafe proposal.",
                }
            return {
                "agent_id": aid,
                "base_version": ver,
                "decision_type": "review",
                "actions": [{"type": "CONTINUE"}],
                "protocol_ops": [],
                "next_review_after_seconds": 30,
                "decision_summary": "Continue.",
            }

        with tempfile.TemporaryDirectory() as tmp:
            be = MockLLMBackend(self.cfg, handler=handler)
            rt = AgentRuntime(
                identities=self.identities,
                states=self.states,
                anchors=ANCHORS,
                environment="Test plaza",
                config=self.cfg,
                backend=be,
                log_dir=Path(tmp),
            )
            starts = np.array([[10.0, 15.0], [10.8, 15.0], [25.0, 21.0]], dtype=np.float64)
            vels = np.array([[0.1, 0.0], [-0.1, 0.0], [0.0, 0.0]], dtype=np.float64)
            pos = _linear_pos(starts, vels)

            try:
                req0 = rt.step(SimStepObservation(pos=pos, reach=[False, False, False], info={}, elapsed=0.0, iteration=0, horizon=10.0))
                self.assertEqual(req0.goals[0], "cafe")
                self.assertEqual(req0.goals[1], "cafe")
                self.assertGreaterEqual(len(req0.attraction), 1)
                # Every attraction must have consent provenance
                self.assertEqual(len(req0.attraction), len(req0.provenance))

                # Second step: go_together commitment must be RE-ISSUED (fixing gap 2)
                req1 = rt.step(
                    SimStepObservation(
                        pos=pos,
                        reach=[False, False, False],
                        info={},
                        elapsed=req0.time_step,
                        iteration=1,
                        horizon=10.0,
                        prev_time_step=req0.time_step,
                    )
                )
                self.assertEqual(req1.goals[0], "cafe")
                self.assertEqual(req1.goals[1], "cafe")
                kinds = [p["kind"] for p in req1.provenance]
                self.assertIn("go_together", kinds)
            finally:
                rt.close()

            # Verify JSONL streams were created
            self.assertTrue((Path(tmp) / "run_manifest.json").is_file())
            self.assertTrue((Path(tmp) / "ledger.jsonl").is_file())
            self.assertTrue((Path(tmp) / "decisions.jsonl").is_file())

    def test_04_kinematic_feasibility_guard(self) -> None:
        led = CommitmentLedger(self.cfg)
        inv = led.create_invitation(proposer_id=0, participants=[0, 1], elapsed=0.0, opening_message="Hi")
        assert inv is not None
        # Agents 25m apart -> t_meet = 25/1.8 = 13.9s > opt_ahead (10s) -> rejected!
        far_pos = np.array([[0.0, 0.0], [25.0, 0.0], [10.0, 10.0]], dtype=np.float64)
        conv = led.respond_invitation(
            invite_id=inv.invite_id, agent_id=1, decision="accept", elapsed=0.0, positions=far_pos
        )
        self.assertIsNone(conv)
        self.assertEqual(inv.status, "failed_physical")
        evs = led.drain_new_events()
        self.assertTrue(any(e.event_type == "REALIZATION_FAILURE" for e in evs))

    def test_05_belief_provenance_precedence(self) -> None:
        mem = AgentMemoryStore(0, self.cfg)
        self.assertTrue(
            mem.upsert_belief(
                SpatialBelief(
                    subject="cafe",
                    claim="empty",
                    provenance="direct_observation",
                    observed_at=10.0,
                    confidence=0.95,
                )
            )
        )
        # Older hearsay must NOT overwrite newer direct observation
        self.assertFalse(
            mem.upsert_belief(
                SpatialBelief(
                    subject="cafe",
                    claim="packed",
                    provenance="told_by:1",
                    observed_at=8.0,
                    confidence=0.6,
                )
            )
        )
        self.assertEqual(mem.beliefs["cafe"].claim, "empty")

    def test_06_physical_realization_diagnostics(self) -> None:
        led = CommitmentLedger(self.cfg)
        inv = led.create_invitation(proposer_id=0, participants=[0, 1], elapsed=0.0, opening_message="Hello there")
        assert inv is not None
        close_pos = np.array([[5.0, 5.0], [5.5, 5.0], [20.0, 20.0]], dtype=np.float64)
        conv = led.respond_invitation(
            invite_id=inv.invite_id, agent_id=1, decision="accept", elapsed=0.0, positions=close_pos
        )
        assert conv is not None
        conv.t0_global = 0.5
        conv.t1_global = 2.0

        # Case A: actually stayed far apart -> missed_unreachable
        far_traj = _linear_pos(
            np.array([[0.0, 0.0], [8.0, 0.0], [20.0, 20.0]]),
            np.zeros((3, 2)),
            horizon=5.0,
        )
        outcomes = check_realization(
            obs=SimStepObservation(pos=far_traj, reach=[False, False, False], info={}, elapsed=3.0, iteration=1, horizon=10.0, prev_time_step=3.0),
            prev_pos=far_traj,
            prev_elapsed=0.0,
            ledger=led,
            config=self.cfg,
        )
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0].status, "missed_unreachable")
        self.assertEqual(conv.status, "failed_physical")

    def test_07_ledger_replay_determinism(self) -> None:
        led = CommitmentLedger(self.cfg)
        inv = led.create_invitation(proposer_id=0, participants=[0, 1], elapsed=1.0, opening_message="Hi")
        assert inv is not None
        close_pos = np.array([[5.0, 5.0], [5.4, 5.0], [20.0, 20.0]], dtype=np.float64)
        conv = led.respond_invitation(invite_id=inv.invite_id, agent_id=1, decision="accept", elapsed=1.0, positions=close_pos)
        assert conv is not None
        led.record_talk_action(conv_id=conv.conv_id, agent_id=1, op_type="SAY", elapsed=1.0, text="Hey Bob!")
        comm = led.create_proposal(proposer_id=0, activity="rendezvous", anchor="cafe", participants=[0, 1], elapsed=1.0, t_meet_global=20.0)
        assert comm is not None
        led.respond_proposal(commit_id=comm.commit_id, agent_id=1, op_type="ACCEPT", elapsed=1.0, revision_id=1)

        replayed = CommitmentLedger.replay(led.event_log, self.cfg)
        self.assertEqual(set(replayed.conversations.keys()), set(led.conversations.keys()))
        self.assertEqual(set(replayed.commitments.keys()), set(led.commitments.keys()))
        self.assertEqual(replayed.commitments[comm.commit_id].status, "committed")
        self.assertAlmostEqual(
            replayed.conversations[conv.conv_id].t1_global,
            led.conversations[conv.conv_id].t1_global,
            places=3,
        )

    def test_08_scripted_regression_parity(self) -> None:
        goals = ["cafe", "cafe", "exit"]
        scripted = ScriptedRuntime(
            goals=goals,
            anchors=ANCHORS,
            config=self.cfg,
            scripted_attract=[[[0, 1], [1.0, 4.0]]],
        )
        pos = _linear_pos(np.array([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]), np.zeros((3, 2)))
        req = scripted.step(SimStepObservation(pos=pos, reach=[False, False, False], info={}, elapsed=0.0, iteration=0, horizon=10.0))
        expected_ends = resolve_ends(goals, ANCHORS, pos[0], sep=self.cfg.end_sep)
        np.testing.assert_allclose(req.ends, expected_ends, atol=1e-12)
        self.assertEqual(req.attraction, [[[0, 1], [1.0, 4.0]]])
        self.assertAlmostEqual(req.time_step, 5.0, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
