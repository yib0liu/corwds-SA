from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from motionmatching_py.core import MotionMatcher, MotionMatchingController


def make_forward_query(dt, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Generate a simple time-dependent local forward query.

    These are future displacements in the character-local frame, not world positions.
    We ramp from standstill into a cruising speed so the query changes over time
    instead of asking for the exact same canned forward walk every step.
    """
    t = float(dt)

    # Approximate 20/40/60-frame future samples.
    horizons = np.array([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)

    # Ramp into a steady forward speed.
    t_ramp = 1.5
    cruise_speed = 64.0 * float(scale)
    accel = cruise_speed / t_ramp

    if t < t_ramp:
        v_now = accel * t
        positions_z = v_now * horizons + 0.5 * accel * horizons * horizons
    else:
        positions_z = cruise_speed * horizons

    # Tiny lateral sway so the query evolves over time without changing motion class.
    sway_amp = 1.5 * float(scale)
    positions_x = sway_amp * np.sin(2.0 * np.pi * 0.5 * (t + horizons))

    positions = np.column_stack([positions_x, positions_z]).astype(np.float64)

    # Use local trajectory tangents as directions.
    vel_x = sway_amp * 2.0 * np.pi * 0.5 * np.cos(2.0 * np.pi * 0.5 * (t + horizons))
    if t < t_ramp:
        vel_z = np.full_like(horizons, v_now + accel * horizons)
    else:
        vel_z = np.full_like(horizons, cruise_speed)

    directions = np.column_stack([vel_x, vel_z]).astype(np.float64)
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    return positions, directions


def _restore_packed_feature(packed: np.ndarray, zero_x: bool, zero_y: bool, zero_z: bool) -> np.ndarray:
    value = np.zeros(3, dtype=np.float64)
    src = 0
    for dst, zeroed in enumerate((zero_x, zero_y, zero_z)):
        if not zeroed:
            value[dst] = packed[src]
            src += 1
    return value


def _database_query_for_frame(matcher: MotionMatcher, frame_index: int) -> tuple[np.ndarray, np.ndarray | None]:
    raw = matcher.features[frame_index].copy()
    raw[:matcher.pose_feature_offset] = (
        raw[:matcher.pose_feature_offset] * matcher.feature_std[:matcher.pose_feature_offset]
        + matcher.feature_mean[:matcher.pose_feature_offset]
    )

    positions: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    offset = 0
    for feat in matcher.config.trajectory_features:
        dim = 3 - int(feat.zero_x) - int(feat.zero_y) - int(feat.zero_z)
        for _ in feat.frames_prediction:
            value = _restore_packed_feature(raw[offset:offset + dim], feat.zero_x, feat.zero_y, feat.zero_z)
            if feat.feature_type == 0:
                positions.append(value)
            elif feat.feature_type == 1:
                directions.append(value)
            else:
                raise NotImplementedError("Offline validation only supports built-in trajectory features")
            offset += dim

    if offset != matcher.pose_feature_offset:
        raise AssertionError(f"Trajectory offset mismatch: {offset} != {matcher.pose_feature_offset}")
    if not positions:
        raise AssertionError("No position trajectory features found")

    return np.asarray(positions, dtype=np.float64), (
        np.asarray(directions, dtype=np.float64) if directions else None
    )


def _validate_asset_layout(matcher: MotionMatcher) -> None:
    if len(matcher.config.trajectory_features) != 2:
        raise AssertionError(f"Expected 2 trajectory features, got {len(matcher.config.trajectory_features)}")
    pos_feat, dir_feat = matcher.config.trajectory_features
    if pos_feat.name != "FuturePosition" or pos_feat.feature_type != 0:
        raise AssertionError(f"Unexpected first trajectory feature: {pos_feat}")
    if dir_feat.name != "FutureDirection" or dir_feat.feature_type != 1:
        raise AssertionError(f"Unexpected second trajectory feature: {dir_feat}")
    if pos_feat.frames_prediction != [20, 40, 60] or dir_feat.frames_prediction != [20, 40, 60]:
        raise AssertionError(f"Unexpected prediction frames: {pos_feat.frames_prediction}, {dir_feat.frames_prediction}")
    if (pos_feat.zero_x, pos_feat.zero_y, pos_feat.zero_z) != (False, True, False):
        raise AssertionError(f"Unexpected position zero flags: {pos_feat}")
    if (dir_feat.zero_x, dir_feat.zero_y, dir_feat.zero_z) != (False, True, False):
        raise AssertionError(f"Unexpected direction zero flags: {dir_feat}")
    if len(matcher.config.pose_features) != 5:
        raise AssertionError(f"Expected 5 pose features, got {len(matcher.config.pose_features)}")
    if matcher.feature_size != 27 or matcher.pose_feature_offset != 12:
        raise AssertionError(
            f"Unexpected feature shape: size={matcher.feature_size}, pose_offset={matcher.pose_feature_offset}"
        )
    if len(matcher.poses) != 18120:
        raise AssertionError(f"Unexpected pose count: {len(matcher.poses)}")
    if int(matcher.valid.sum()) != 18060:
        raise AssertionError(f"Unexpected valid feature count: {int(matcher.valid.sum())}")
    if not np.isclose(matcher.animation.frame_time, 1.0 / 60.0, atol=1e-6):
        raise AssertionError(f"Unexpected frame time: {matcher.animation.frame_time}")


def _validate_database_self_query(matcher: MotionMatcher, samples: int = 256, atol: float = 1e-7) -> tuple[float, float, int]:
    valid_frames = np.flatnonzero(matcher.valid)
    if samples <= 0:
        raise ValueError("samples must be > 0")
    sample_count = min(int(samples), len(valid_frames))
    sample_positions = np.linspace(0, len(valid_frames) - 1, num=sample_count, dtype=np.int64)
    frames = valid_frames[sample_positions]

    max_feature_error = 0.0
    max_self_cost = 0.0
    exact_frame_hits = 0
    for frame in frames:
        query_positions, query_directions = _database_query_for_frame(matcher, int(frame))
        query = matcher.make_query(query_positions, query_directions, int(frame))

        self_diff = matcher.features[frame] - query
        feature_error = float(np.max(np.abs(self_diff)))
        self_cost = float(np.sum(self_diff * self_diff))
        max_feature_error = max(max_feature_error, feature_error)
        max_self_cost = max(max_self_cost, self_cost)

        costs = np.sum((matcher.features[matcher.valid] - query[None, :]) ** 2, axis=1)
        best_frame = int(valid_frames[int(np.argmin(costs))])
        best_cost = float(np.min(costs))
        if best_frame == int(frame):
            exact_frame_hits += 1
        if feature_error > atol or self_cost > atol or best_cost > atol:
            raise AssertionError(
                f"Self-query failed at frame {int(frame)}: "
                f"feature_error={feature_error:.3e}, self_cost={self_cost:.3e}, "
                f"best_frame={best_frame}, best_cost={best_cost:.3e}"
            )

    return max_feature_error, max_self_cost, exact_frame_hits


def _validate_controller_continuity(
    matcher: MotionMatcher,
    steps: int,
    fps: float,
    scale: float,
    requery_every: int,
    pose_weight: float,
    continuity_ratio: float,
    ignore_surrounding_frames: int,
) -> tuple[int, int]:
    controller = MotionMatchingController(
        matcher,
        requery_every=requery_every,
        pose_weight=pose_weight,
        output_fps=fps,
        advance_best_frame=True,
        continuity_ratio=continuity_ratio,
        ignore_surrounding_frames=ignore_surrounding_frames,
    )
    controller.reset(0)

    valid_frames = np.flatnonzero(matcher.valid)
    weights = controller._weights()
    prev_playback = None
    near_current_continuations = 0
    large_switches = 0

    for step_idx in range(int(steps)):
        query_positions, query_directions = make_forward_query(step_idx / fps, scale=scale)
        current_before = int(controller.state.current_frame)
        will_requery = (
            controller.state.matched_start_frame < 0
            or (controller.requery_every > 0 and controller.state.frames_since_requery >= controller.requery_every)
        )
        raw_best_frame = None
        if will_requery:
            query = matcher.make_query(query_positions, query_directions, current_before)
            costs = np.sum(weights[None, :] * (matcher.features[matcher.valid] - query[None, :]) ** 2, axis=1)
            raw_best_frame = int(valid_frames[int(np.argmin(costs))])

        out = controller.step(query_positions, query_directions)
        if prev_playback is not None:
            dplay = out.playback_frame - prev_playback
            if not out.requery and dplay != controller.db_frame_step:
                raise AssertionError(
                    f"Playback did not advance by DB step at step {step_idx}: "
                    f"dplay={dplay}, db_step={controller.db_frame_step}"
                )
            if out.requery and raw_best_frame is not None:
                delta = raw_best_frame - current_before
                if abs(delta) <= ignore_surrounding_frames:
                    near_current_continuations += 1
                    if dplay != controller.db_frame_step:
                        raise AssertionError(
                            f"Near-current match was not continued at step {step_idx}: "
                            f"raw_best={raw_best_frame}, current={current_before}, dplay={dplay}"
                        )
                elif abs(dplay) > ignore_surrounding_frames:
                    large_switches += 1
        prev_playback = out.playback_frame

    return near_current_continuations, large_switches


def run_offline_validation(args: argparse.Namespace) -> None:
    matcher = MotionMatcher.from_unity_repo(
        args.repo_root,
        bvh_scale=args.bvh_scale,
        use_cache=not args.no_cache,
        cache_dir=args.cache_dir,
        verbose=not args.no_cache,
    )

    _validate_asset_layout(matcher)
    print("[asset] ok")

    max_feature_error, max_self_cost, exact_frame_hits = _validate_database_self_query(
        matcher,
        samples=args.validate_samples,
    )
    print(
        "[self-query] ok "
        f"samples={min(args.validate_samples, int(matcher.valid.sum()))} "
        f"max_feature_error={max_feature_error:.3e} "
        f"max_self_cost={max_self_cost:.3e} "
        f"exact_frame_hits={exact_frame_hits}"
    )

    near_current_continuations, large_switches = _validate_controller_continuity(
        matcher,
        steps=args.validate_steps,
        fps=args.fps,
        scale=args.scale,
        requery_every=args.requery_every,
        pose_weight=args.pose_weight,
        continuity_ratio=args.continuity_ratio,
        ignore_surrounding_frames=args.ignore_surrounding_frames,
    )
    print(
        "[continuity] ok "
        f"steps={args.validate_steps} "
        f"near_current_continuations={near_current_continuations} "
        f"large_switches={large_switches}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--bvh-scale", type=float, default=1.0)
    parser.add_argument("--requery-every", type=int, default=10)
    parser.add_argument("--pose-weight", type=float, default=1.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--continuity-ratio", type=float, default=1.15)
    parser.add_argument("--ignore-surrounding-frames", type=int, default=20)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--validate-samples", type=int, default=256)
    parser.add_argument("--validate-steps", type=int, default=45)
    parser.add_argument("--no-cache", action="store_true", help="Disable the matcher database cache")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for matcher cache files")
    args = parser.parse_args()

    if args.validate:
        run_offline_validation(args)
        return

    controller = MotionMatchingController.from_unity_repo(
        args.repo_root,
        bvh_scale=args.bvh_scale,
        requery_every=args.requery_every,
        pose_weight=args.pose_weight,
        output_fps=args.fps,
        advance_best_frame=True,
        continuity_ratio=args.continuity_ratio,
        ignore_surrounding_frames=args.ignore_surrounding_frames,
        use_cache=not args.no_cache,
        cache_dir=args.cache_dir,
        verbose=not args.no_cache,
    )
    controller.reset(0)

    prev_playback = None

    for step_idx in range(args.steps):
        query_positions, query_directions = make_forward_query(step_idx / args.fps, scale=args.scale)
        out = controller.step(query_positions, query_directions)
        pose = out.result
        root = pose.root_position
        delta = 0 if prev_playback is None else (out.playback_frame - prev_playback)
        print(
            f"step={step_idx:02d} "
            f"requery={out.requery} "
            f"matched={out.matched_frame:5d} "
            f"playback={out.playback_frame:5d} "
            f"dplay={delta:3d} "
            f"cost={out.search_cost:9.6f} "
            f"anim_root=({root[0]:8.4f}, {root[1]:8.4f}, {root[2]:8.4f})"
        )
        prev_playback = out.playback_frame


if __name__ == "__main__":
    main()
