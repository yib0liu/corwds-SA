from .core import (
    ControllerResult,
    ControllerState,
    MotionMatcher,
    MotionMatchingController,
    PoseVector,
    SearchResult,
)


def load_matcher(
    repo_root,
    *,
    bvh_scale=0.01,
    use_cache=True,
    cache_dir=None,
    verbose=False,
):
    """Load the Unity sample database from a MotionMatching repo checkout."""
    return MotionMatcher.from_unity_repo(
        repo_root,
        bvh_scale=bvh_scale,
        use_cache=use_cache,
        cache_dir=cache_dir,
        verbose=verbose,
    )


def load_controller(
    repo_root,
    *,
    bvh_scale=0.01,
    requery_every=10,
    pose_weight=1.0,
    output_fps=30.0,
    advance_best_frame=True,
    continuity_ratio=1.15,
    ignore_surrounding_frames=20,
    use_cache=True,
    cache_dir=None,
    verbose=False,
):
    """Load the sample database and return the stateful rollout controller."""
    return MotionMatchingController.from_unity_repo(
        repo_root,
        bvh_scale=bvh_scale,
        requery_every=requery_every,
        pose_weight=pose_weight,
        output_fps=output_fps,
        advance_best_frame=advance_best_frame,
        continuity_ratio=continuity_ratio,
        ignore_surrounding_frames=ignore_surrounding_frames,
        use_cache=use_cache,
        cache_dir=cache_dir,
        verbose=verbose,
    )


def match_trajectory(
    repo_root,
    trajectory_positions,
    trajectory_directions=None,
    *,
    current_frame=None,
    weights=None,
    allowed_tags=None,
    bvh_scale=0.01,
    use_cache=True,
    cache_dir=None,
):
    """One-function stateless match against the sample JLPM22 dataset.

    `trajectory_positions` and `trajectory_directions` are future samples in
    Unity coordinates. Use [K, 2] arrays for ground-plane [x, z] samples, or
    [K, 3] arrays for full [x, y, z] samples.
    """
    matcher = load_matcher(
        repo_root,
        bvh_scale=bvh_scale,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )
    return matcher.search(
        trajectory_positions=trajectory_positions,
        trajectory_directions=trajectory_directions,
        current_frame=current_frame,
        weights=weights,
        allowed_tags=allowed_tags,
    )


__all__ = [
    'ControllerResult',
    'ControllerState',
    'MotionMatcher',
    'MotionMatchingController',
    'PoseVector',
    'SearchResult',
    'load_controller',
    'load_matcher',
    'match_trajectory',
]
