from .core import MotionMatcher, SearchResult


def load_matcher(repo_root):
    """Load the Unity sample database from a MotionMatching repo checkout."""
    return MotionMatcher.from_unity_repo(repo_root)


def match_trajectory(repo_root, trajectory_positions, trajectory_directions=None,
                     current_frame=None, weights=None, allowed_tags=None):
    """One-function interface for the sample JLPM22 dataset.

    Parameters
    ----------
    repo_root:
        Path to the unpacked `MotionMatching-main` repo.
    trajectory_positions:
        Future trajectory samples, shape [K,2] or [K,3].
    trajectory_directions:
        Optional future facing directions, shape [K,2] or [K,3].
    current_frame:
        Optional current database frame. If omitted, the matcher uses its default start frame.
    weights:
        Optional per-feature weights.
    allowed_tags:
        Optional list of animation tags restricting the search.
    """
    matcher = MotionMatcher.from_unity_repo(repo_root)
    return matcher.step(
        trajectory_positions=trajectory_positions,
        trajectory_directions=trajectory_directions,
        current_frame=current_frame,
        weights=weights,
        allowed_tags=allowed_tags,
    )


__all__ = ['MotionMatcher', 'SearchResult', 'load_matcher', 'match_trajectory']
