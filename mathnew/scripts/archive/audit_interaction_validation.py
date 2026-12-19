"""Audit the retained 20/50-agent random interaction study.

Run: python -m mathnew.scripts.audit_interaction_validation
Checks all original fixtures, 48 staged solves and 24 final experiment animations.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import numpy as np

root = Path(__file__).resolve().parents[2]
from mathnew import _cpp
from mathnew._cpp import energy
from mathnew.src import attraction
from mathnew.scripts.audit_iteration_energy import TermEvaluator
from mathnew.scripts.result_layout import artifact_path

seeds = (20261231, 20270101, 20270102)


def load(path):
    return json.loads(path.read_text())


def saved_file(directory, name, stage=None):
    if stage is None:
        return artifact_path(directory, name)
    group = "checks" if "audit" in name else "history"
    return directory / group / f"stage_{stage}_{name}"


def current_evaluation(directory, x, stage=None):
    m = load(saved_file(directory, "initialization.json", stage))
    with np.load(saved_file(directory, "curves.npz", stage)) as data:
        ev = TermEvaluator(
            m["settings"],
            m["weights"],
            data["targets"],
            centers=data["centers"],
            geometry=m["geometry"],
            wall_enabled=m["wall_enabled"],
            pair_weight=m["pair_weight"],
            pair_settings=m["pair_settings"],
            attraction_weight=m.get("attraction_weight", 0.0),
            attraction_settings=m.get("attraction_settings"),
        )
    e, g, _ = energy.joint_energy(
        np.ascontiguousarray(x),
        ev.targets,
        ev.weights,
        sdf=ev.field,
        derivative_order=1,
        **ev.cfg,
    )
    v, j, _ = energy.pair_collision_energy(
        np.ascontiguousarray(x), derivative_order=1, **ev.pair_settings
    )
    e += ev.pair_weight * v
    g += ev.pair_weight * j
    if ev.attraction_weight:
        v, j, _ = attraction.evaluate(x, derivative_order=1, **ev.attraction_settings)
        e += ev.attraction_weight * v
        g += ev.attraction_weight * j
    return float(e), float(np.linalg.norm(g.reshape(x.shape)[:, ev.free]))


def audit():
    rows = []
    missing = []
    for count in (20, 50):
        baseline = root / f"mathnew/results/pair{count}_random_validation"
        full = root / f"mathnew/results/attraction{count}_random_validation"
        maps = []
        for seed in seeds:
            fixtures = {
                mode: baseline / "inputs" / str(seed) / f"{mode}.npz"
                for mode in ("mixed", "walking")
            }
            with np.load(fixtures["mixed"]) as a, np.load(fixtures["walking"]) as b:
                np.testing.assert_array_equal(
                    a["initial"][:, :30], b["initial"][:, :30]
                )
                np.testing.assert_array_equal(a["targets"], b["targets"])
                assert not np.array_equal(a["initial"][:, 30:], b["initial"][:, 30:])
            with np.load(baseline / f"{seed}_mixed" / "curves.npz") as data:
                maps.append(data["centers"].copy())
            for mode in ("mixed", "walking"):
                with np.load(fixtures[mode]) as f:
                    initial = f["initial"].copy()
                    targets = f["targets"].copy()
                assert initial.shape == (count, 37)
                base = baseline / f"{seed}_{mode}"
                case = full / f"{seed}_{mode}"
                directories = [(base, None), (case, 0), (case, 1), (case, None)]
                previous = None
                active = set()
                stage_rows = []
                for stage, (directory, stored_stage) in enumerate(directories):
                    if not (saved_file(directory, "results.json", stored_stage)).exists():
                        missing.append(str(directory.relative_to(root)))
                        break
                    d = load(saved_file(directory, "results.json", stored_stage))
                    audit = load(saved_file(directory, "iteration_energy_audit.json", stored_stage))
                    assert d["solver_params"]["grad_norm_tol"] == 1e-6
                    assert d["solver_params"]["rel_grad_norm_tol"] == 1e-10
                    assert (
                        d["settings"]["t1"] == 40.0
                        and d["settings"]["n_g"] == 15
                        and d["settings"]["n_d"] == 7
                    )
                    assert d["settings"]["k_g"] == 5 and d["pair_weight"] == 1.0
                    assert d["weights"] == [1.0, 100.0, 1.0, 1.0]
                    assert (
                        d.get("attraction_weight", 0.0)
                        == [0.0, 0.0001, 0.001, 0.01][stage]
                    )
                    assert d.get("continued_from") is None and not d.get("block_polish")
                    with np.load(saved_file(directory, "curves.npz", stored_stage)) as data:
                        np.testing.assert_array_equal(data["initial"], initial)
                        np.testing.assert_array_equal(data["targets"], targets)
                        final = data["final"].copy()
                        np.testing.assert_array_equal(
                            final[:, [0, 1, 30]], initial[:, [0, 1, 30]]
                        )
                        if previous is not None and "optimization_start" in data:
                            np.testing.assert_array_equal(
                                data["optimization_start"], previous
                            )
                    with np.load(saved_file(directory, "accepted_iterates.npz", stored_stage)) as data:
                        assert (
                            len(data["parameters"])
                            == audit["snapshots"]
                            == d["accepted_iterate_snapshots"]
                        )
                        if previous is not None:
                            np.testing.assert_array_equal(
                                data["parameters"][0].reshape(initial.shape), previous
                            )
                    assert audit["sampled_wall_feasibility"]["status"] == "passed"
                    assert audit["pair_feasibility"]["minimum_recorded_distance"] > 0.6
                    active.update(
                        name
                        for name, value in audit["terms"].items()
                        if value["strict_positive_in_any_recorded_state"]
                    )
                    value, norm = current_evaluation(directory, final, stored_stage)
                    _, reference = current_evaluation(directory, initial, stored_stage)
                    expected = d["history"][-1]
                    np.testing.assert_allclose(
                        value, expected["value"], rtol=2e-12, atol=2e-10
                    )
                    np.testing.assert_allclose(
                        norm, expected["gradient_norm"], rtol=2e-8, atol=1e-11
                    )
                    saved_reference = (
                        d.get("reference_gradient_norm") or d["initial_gradient_norm"]
                    )
                    np.testing.assert_allclose(
                        reference, saved_reference, rtol=2e-12, atol=1e-10
                    )
                    assert norm <= 1e-6 or norm / reference <= 1e-10
                    # Requested experiments are the collision baseline and the final
                    # complete objective. Earlier attraction weights are numerical stages.
                    duration = None
                    if stage in (0, 3):
                        for name in (
                            f"paths_{count}.png",
                            f"motion_{count}.gif",
                            f"motion_{count}.mp4",
                        ):
                            assert artifact_path(directory, name).stat().st_size > 0
                        duration = float(
                            subprocess.check_output(
                                [
                                    "ffprobe",
                                    "-v",
                                    "error",
                                    "-show_entries",
                                    "format=duration",
                                    "-of",
                                    "default=noprint_wrappers=1:nokey=1",
                                    str(artifact_path(directory, f"motion_{count}.mp4")),
                                ]
                            )
                        )
                        assert abs(duration - 40.0) < 0.01
                    stage_rows.append(
                        dict(
                            directory=str(directory.relative_to(root)),
                            stored_stage=stored_stage,
                            status=d["status"],
                            gradient=norm,
                            reference_gradient=reference,
                            relative_gradient=norm / reference,
                            value=value,
                            audited_states=audit["snapshots"],
                            minimum_audited_pair_distance=audit["pair_feasibility"][
                                "minimum_recorded_distance"
                            ],
                            animation_duration=duration,
                        )
                    )
                    previous = final
                    print("verified", count, seed, mode, stage, flush=True)
                rows.append(
                    dict(
                        agents=count,
                        seed=seed,
                        mode=mode,
                        stages=stage_rows,
                        complete=len(stage_rows) == 4,
                        activated_terms=sorted(active),
                    )
                )
                if len(stage_rows) == 4:
                    assert len(active) == 9
        assert all(
            not np.array_equal(a, b) for i, a in enumerate(maps) for b in maps[i + 1 :]
        )

    result = dict(
        expected_pipelines=12,
        verified_pipelines=sum(r["complete"] for r in rows),
        expected_stage_solves=48,
        verified_stage_solves=sum(len(r["stages"]) for r in rows),
        cpp_sha256=hashlib.sha256(Path(_cpp.__file__).read_bytes()).hexdigest(),
        original_inputs_fixed_controls_and_references_preserved=True,
        scope="Sampled objectives and their recorded accepted states; no continuous-time speed or collision guarantee.",
        complete=not missing and len(rows) == 12,
        missing=missing,
        cases=rows,
    )
    out = root / "mathnew/results/attraction_validation/completion_audit.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "verified pipelines",
        result["verified_pipelines"],
        "/",
        result["expected_pipelines"],
    )
    return result


if __name__ == "__main__":
    raise SystemExit(0 if audit()["complete"] else 1)
