from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from numba import njit

from .bvh import BVHAnimation, load_bvh
from .math3d import normalize, quat_rotate
from .unity_assets import MMConfig, parse_animation_tags_asset, parse_mmdata_asset


_CACHE_VERSION = 1


@dataclass
class PoseVector:
    joint_local_positions: np.ndarray
    joint_local_rotations: np.ndarray
    left_foot_contact: bool
    right_foot_contact: bool


@dataclass
class SearchResult:
    frame_index: int
    cost: float
    root_position: np.ndarray
    root_rotation: np.ndarray
    joint_local_positions: np.ndarray
    joint_local_rotations: np.ndarray
    world_positions: np.ndarray
    world_rotations: np.ndarray

@dataclass
class ControllerState:
    current_frame: int
    matched_start_frame: int
    frames_since_requery: int


@dataclass
class ControllerResult:
    requery: bool
    matched_frame: int
    playback_frame: int
    search_cost: float
    result: SearchResult

class MotionMatcher:
    def default_weights(self) -> np.ndarray:
        """Approximate the Unity feature weighting using weights stored in the config.

        When the Unity asset exposes per-feature weights, use them. Otherwise fall back
        to 1.0. This is much closer to the Unity controller than forcing pose weights
        near zero, which makes the search keep jumping back to the same clip start.
        """
        weights = np.ones(self.feature_size, dtype=np.float64)
        offset = 0
        for feat in self.config.trajectory_features:
            dim = 3 - int(feat.zero_x) - int(feat.zero_y) - int(feat.zero_z)
            base_w = float(
                getattr(feat, "weight", getattr(feat, "feature_weight", getattr(feat, "cost_weight", 1.0)))
            )
            for _ in feat.frames_prediction:
                weights[offset:offset + dim] = base_w
                offset += dim
        for feat in self.config.pose_features:
            base_w = float(
                getattr(feat, "weight", getattr(feat, "feature_weight", getattr(feat, "cost_weight", 1.0)))
            )
            weights[offset:offset + 3] = base_w
            offset += 3
        return weights

    def __init__(
        self,
        config: MMConfig,
        animation: BVHAnimation,
        poses: List[PoseVector],
        features: np.ndarray,
        valid: np.ndarray,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        all_world_positions: np.ndarray,
        all_world_rotations: np.ndarray,
        raw_main_future_positions: np.ndarray,
        tags: Optional[Dict[str, List[tuple[int, int]]]] = None,
    ):
        self.config = config
        self.animation = animation
        self.poses = poses
        self.features = features
        self.valid = valid
        self.feature_mean = feature_mean
        self.feature_std = feature_std
        self.all_world_positions = all_world_positions
        self.all_world_rotations = all_world_rotations
        self.raw_main_future_positions = raw_main_future_positions
        self.tags = tags or {}
        self.current_frame = int(np.argmax(valid)) if np.any(valid) else 0
        self.feature_size = features.shape[1]
        self.pose_feature_offset = self._trajectory_feature_size()
        self.joint_index_by_name = {j.name: j.index for j in animation.joints}

    @property
    def trajectory_position_count(self) -> int:
        return sum(
            len(feat.frames_prediction)
            for feat in self.config.trajectory_features
            if feat.feature_type == 0
        )

    @property
    def trajectory_direction_count(self) -> int:
        return sum(
            len(feat.frames_prediction)
            for feat in self.config.trajectory_features
            if feat.feature_type == 1
        )

    @classmethod
    def from_unity_repo(
        cls,
        repo_root: str | Path,
        bvh_scale: float = 0.01,
        use_cache: bool = False,
        cache_dir: str | Path | None = None,
        verbose: bool = False,
    ) -> 'MotionMatcher':
        repo_root = Path(repo_root)
        mm_asset = repo_root / 'com.jlpm.motionmatching' / 'Samples~' / 'Examples' / 'Animations' / 'MMData' / 'JLData.asset'
        anim_asset = repo_root / 'com.jlpm.motionmatching' / 'Samples~' / 'Examples' / 'Animations' / 'AnimationData' / 'jl_motionMatching.asset'
        bvh_file = repo_root / 'com.jlpm.motionmatching' / 'Samples~' / 'Examples' / 'Animations' / 'BVH' / 'jl_motionMatching_hd.txt'

        metadata = _cache_metadata(repo_root, bvh_scale, mm_asset, anim_asset, bvh_file)
        cache_path = _cache_path(repo_root, metadata, cache_dir)
        if use_cache and cache_path.exists():
            try:
                with cache_path.open('rb') as f:
                    payload = pickle.load(f)
                if payload.get('metadata') == metadata:
                    matcher = payload['matcher']
                    if verbose:
                        print(f"loaded matcher cache: {cache_path}", flush=True)
                    return matcher
            except Exception as exc:
                if verbose:
                    print(f"ignoring unreadable matcher cache {cache_path}: {exc}", flush=True)

        config = parse_mmdata_asset(mm_asset)
        tags = parse_animation_tags_asset(anim_asset)
        animation = load_bvh(bvh_file, scale=float(bvh_scale))
        poses, all_world_positions, all_world_rotations = _extract_poses_and_fk(animation, config)
        features, valid, mean, std, raw_main_future_positions = _extract_and_normalize_features(
            animation, poses, config, all_world_positions, all_world_rotations
        )
        matcher = cls(
            config,
            animation,
            poses,
            features,
            valid,
            mean,
            std,
            all_world_positions,
            all_world_rotations,
            raw_main_future_positions,
            tags=tags,
        )
        if use_cache:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = cache_path.with_suffix(cache_path.suffix + '.tmp')
                with tmp_path.open('wb') as f:
                    pickle.dump({'metadata': metadata, 'matcher': matcher}, f, protocol=pickle.HIGHEST_PROTOCOL)
                tmp_path.replace(cache_path)
                if verbose:
                    print(f"wrote matcher cache: {cache_path}", flush=True)
            except Exception as exc:
                if verbose:
                    print(f"failed to write matcher cache {cache_path}: {exc}", flush=True)
        return matcher

    def reset(self, frame_index: int = 0) -> None:
        self.current_frame = int(frame_index)

    def step(
        self,
        trajectory_positions: np.ndarray,
        trajectory_directions: Optional[np.ndarray] = None,
        current_frame: Optional[int] = None,
        weights: Optional[np.ndarray] = None,
        allowed_tags: Optional[List[str]] = None,
    ) -> SearchResult:
        if current_frame is not None:
            self.current_frame = int(current_frame)
        query = self.make_query(trajectory_positions, trajectory_directions, self.current_frame)
        if weights is None:
            weights = np.ones(self.feature_size, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)

        mask = self.valid.copy()
        if allowed_tags:
            tag_mask = np.zeros_like(mask, dtype=bool)
            for tag in allowed_tags:
                for start, end in self.tags.get(tag, []):
                    tag_mask[start:end + 1] = True
            mask &= tag_mask
        if not np.any(mask):
            raise ValueError('No valid frames match the supplied constraints')

        diffs = self.features[mask] - query[None, :]
        costs = np.sum(weights[None, :] * diffs * diffs, axis=1)
        rel = int(np.argmin(costs))
        frame_index = int(np.flatnonzero(mask)[rel])
        self.current_frame = frame_index
        return self.get_pose_result(frame_index, float(costs[rel]))

    def search(
        self,
        trajectory_positions: np.ndarray,
        trajectory_directions: Optional[np.ndarray] = None,
        current_frame: Optional[int] = None,
        weights: Optional[np.ndarray] = None,
        allowed_tags: Optional[List[str]] = None,
    ) -> SearchResult:
        """Run one stateless nearest-neighbor query without changing current_frame."""
        previous_frame = int(self.current_frame)
        try:
            return self.step(
                trajectory_positions=trajectory_positions,
                trajectory_directions=trajectory_directions,
                current_frame=previous_frame if current_frame is None else int(current_frame),
                weights=weights,
                allowed_tags=allowed_tags,
            )
        finally:
            self.current_frame = previous_frame

    def search_many(
        self,
        trajectory_positions: np.ndarray,
        trajectory_directions: Optional[np.ndarray] = None,
        current_frames: Optional[np.ndarray] = None,
        weights: Optional[np.ndarray] = None,
        allowed_tags: Optional[List[str]] = None,
    ) -> List[SearchResult]:
        """Run stateless queries for one or more trajectories.

        `trajectory_positions` may be [K, 2/3] for one query or [B, K, 2/3]
        for a batch. `trajectory_directions` may be omitted, one [K, 2/3]
        array broadcast to the batch, or one [B, K, 2/3] array.
        """
        positions = np.asarray(trajectory_positions, dtype=np.float64)
        if positions.ndim == 2:
            positions = positions[None, ...]
        if positions.ndim != 3:
            raise ValueError('trajectory_positions must have shape [K,2/3] or [B,K,2/3]')

        directions = None
        if trajectory_directions is not None:
            directions = np.asarray(trajectory_directions, dtype=np.float64)
            if directions.ndim == 2:
                directions = np.broadcast_to(directions[None, ...], (positions.shape[0],) + directions.shape)
            elif directions.ndim == 3 and directions.shape[0] == 1 and positions.shape[0] > 1:
                directions = np.broadcast_to(directions, (positions.shape[0],) + directions.shape[1:])
            elif directions.ndim != 3:
                raise ValueError('trajectory_directions must have shape [K,2/3] or [B,K,2/3]')
            if directions.shape[0] != positions.shape[0]:
                raise ValueError('trajectory_directions batch size must match trajectory_positions')

        if current_frames is None:
            frames = np.full(positions.shape[0], int(self.current_frame), dtype=np.int64)
        else:
            frames = np.asarray(current_frames, dtype=np.int64)
            if frames.ndim == 0:
                frames = np.full(positions.shape[0], int(frames), dtype=np.int64)
            elif frames.shape != (positions.shape[0],):
                raise ValueError('current_frames must be scalar or have shape [B]')

        return [
            self.search(
                positions[i],
                None if directions is None else directions[i],
                current_frame=int(frames[i]),
                weights=weights,
                allowed_tags=allowed_tags,
            )
            for i in range(positions.shape[0])
        ]

    def make_query(
        self,
        trajectory_positions: np.ndarray,
        trajectory_directions: Optional[np.ndarray],
        current_frame: int,
    ) -> np.ndarray:
        traj_pos = np.asarray(trajectory_positions, dtype=np.float64)
        if traj_pos.ndim != 2 or traj_pos.shape[1] not in (2, 3):
            raise ValueError('trajectory_positions must have shape [K,2] or [K,3]')
        if traj_pos.shape[1] == 2:
            traj_pos = np.column_stack([traj_pos[:, 0], np.zeros(len(traj_pos)), traj_pos[:, 1]])

        if trajectory_directions is None:
            traj_dir = np.gradient(traj_pos, axis=0)
        else:
            traj_dir = np.asarray(trajectory_directions, dtype=np.float64)
            if traj_dir.ndim != 2 or traj_dir.shape[1] not in (2, 3):
                raise ValueError('trajectory_directions must have shape [K,2] or [K,3]')
            if traj_dir.shape[1] == 2:
                traj_dir = np.column_stack([traj_dir[:, 0], np.zeros(len(traj_dir)), traj_dir[:, 1]])
        traj_dir = normalize(traj_dir)

        # Unity starts from the normalized current feature vector, overwrites only
        # the raw trajectory terms, then normalizes the trajectory slice. Pose terms
        # must stay in their already-normalized form.
        query = self.features[current_frame].copy()
        offset = 0
        pos_i = 0
        dir_i = 0
        for feat in self.config.trajectory_features:
            if feat.feature_type == 0:
                for _ in feat.frames_prediction:
                    packed = _apply_zero_flags(traj_pos[pos_i], feat.zero_x, feat.zero_y, feat.zero_z)
                    query[offset:offset + len(packed)] = packed
                    offset += len(packed)
                    pos_i += 1
            elif feat.feature_type == 1:
                for _ in feat.frames_prediction:
                    local3 = normalize(_restore_then_zero(traj_dir[dir_i], feat.zero_x, feat.zero_y, feat.zero_z))
                    packed = _apply_zero_flags(local3, feat.zero_x, feat.zero_y, feat.zero_z)
                    query[offset:offset + len(packed)] = packed
                    offset += len(packed)
                    dir_i += 1
            else:
                raise NotImplementedError('Custom trajectory features are not implemented in this Python port')
        query[:self.pose_feature_offset] = (
            query[:self.pose_feature_offset] - self.feature_mean[:self.pose_feature_offset]
        ) / self.feature_std[:self.pose_feature_offset]
        return query

    def get_pose_result(self, frame_index: int, cost: float = 0.0) -> SearchResult:
        pose = self.poses[frame_index]
        return SearchResult(
            frame_index=frame_index,
            cost=cost,
            root_position=pose.joint_local_positions.copy()[0],
            root_rotation=pose.joint_local_rotations.copy()[0],
            joint_local_positions=pose.joint_local_positions.copy(),
            joint_local_rotations=pose.joint_local_rotations.copy(),
            world_positions=self.all_world_positions[frame_index].copy(),
            world_rotations=self.all_world_rotations[frame_index].copy(),
        )

    def joint_index(self, joint_name: str, include_simulation_bone: bool = False) -> int:
        idx = self.joint_index_by_name[joint_name]
        return idx if include_simulation_bone else idx + 1

    def _trajectory_feature_size(self) -> int:
        total = 0
        for feat in self.config.trajectory_features:
            size = 3 - int(feat.zero_x) - int(feat.zero_y) - int(feat.zero_z)
            total += len(feat.frames_prediction) * size
        return total


class MotionMatchingController:
    """
    Black-box motion matching controller similar to the Unity controller.

    Handles:
    - periodic motion matching search
    - advancing frames from the matched pose
    - exposing poses for simulation / rendering
    """

    def __init__(
        self,
        matcher: MotionMatcher,
        requery_every: int = 10,
        pose_weight: float = 1.0,
        output_fps: float = 30.0,
        advance_best_frame: bool = True,
        continuity_ratio: float = 1.15,
        ignore_surrounding_frames: int = 20,
    ):
        self.matcher = matcher
        self.requery_every = int(requery_every)
        self.pose_weight = float(pose_weight)
        self.output_fps = float(output_fps)
        self.advance_best_frame = bool(advance_best_frame)

        self.continuity_ratio = float(continuity_ratio)
        self.ignore_surrounding_frames = int(ignore_surrounding_frames)

        self.db_frame_step = max(
            1,
            int(round((1.0 / self.output_fps) / float(self.matcher.animation.frame_time))),
        )

        self.state = ControllerState(
            current_frame=int(self.matcher.current_frame),
            matched_start_frame=int(self.matcher.current_frame),
            frames_since_requery=0,
        )

    @classmethod
    def from_unity_repo(
        cls,
        repo_root: str | Path,
        bvh_scale: float = 1.0,
        requery_every: int = 10,
        pose_weight: float = 1.0,
        output_fps: float = 30.0,
        advance_best_frame: bool = True,
        continuity_ratio: float = 1.15,
        ignore_surrounding_frames: int = 20,
        use_cache: bool = False,
        cache_dir: str | Path | None = None,
        verbose: bool = False,
    ) -> "MotionMatchingController":

        matcher = MotionMatcher.from_unity_repo(
            repo_root,
            bvh_scale=bvh_scale,
            use_cache=use_cache,
            cache_dir=cache_dir,
            verbose=verbose,
        )

        return cls(
            matcher,
            requery_every=requery_every,
            pose_weight=pose_weight,
            output_fps=output_fps,
            advance_best_frame=advance_best_frame,
            continuity_ratio=continuity_ratio,
            ignore_surrounding_frames=ignore_surrounding_frames,
        )

    def _weights(self) -> np.ndarray:
        weights = self.matcher.default_weights().copy()
        weights[self.matcher.pose_feature_offset:] *= self.pose_weight
        return weights

    def reset(self, frame_index: int = 0) -> None:
        frame_index = int(frame_index)

        self.matcher.reset(frame_index)

        self.state = ControllerState(
            current_frame=frame_index,
            matched_start_frame=-1,
            frames_since_requery=0,
        )

    def step(
        self,
        trajectory_positions: np.ndarray,
        trajectory_directions: Optional[np.ndarray] = None,
        allowed_tags: Optional[List[str]] = None,
        force_requery: bool = False,
    ) -> ControllerResult:

        n_frames = len(self.matcher.poses)

        do_requery = (
            force_requery
            or self.state.matched_start_frame < 0
            or (self.requery_every > 0 and self.state.frames_since_requery >= self.requery_every)
        )

        search_cost = 0.0

        if do_requery:
            weights = self._weights()
            search = self.matcher.step(
                trajectory_positions,
                trajectory_directions,
                current_frame=self.state.current_frame,
                weights=weights,
                allowed_tags=allowed_tags,
            )

            best_frame = int(search.frame_index)
            matched_frame = best_frame
            if self.advance_best_frame:
                matched_frame = min(best_frame + self.db_frame_step, n_frames - 1)

            # Continuity heuristic: if simply continuing from the current playback frame
            # is almost as good as the newly searched frame, prefer continuity and avoid
            # snapping back to the start of the same clip every re-query.
            current_query = self.matcher.make_query(
                trajectory_positions,
                trajectory_directions,
                self.state.current_frame,
            )
            current_cost = np.inf
            if 0 <= self.state.current_frame < n_frames and self.matcher.valid[self.state.current_frame]:
                diff = self.matcher.features[self.state.current_frame] - current_query
                current_cost = float(np.sum(weights * diff * diff))

            is_near_current = (
                self.ignore_surrounding_frames >= 0
                and abs(best_frame - self.state.current_frame) <= self.ignore_surrounding_frames
            )
            if current_cost <= float(search.cost) * self.continuity_ratio or is_near_current:
                advance = self.db_frame_step if self.advance_best_frame else 0
                matched_frame = min(self.state.current_frame + advance, n_frames - 1)

            self.state.matched_start_frame = matched_frame
            self.state.frames_since_requery = 0
            search_cost = float(search.cost)

        else:
            self.state.frames_since_requery += 1

        playback_frame = min(
            self.state.matched_start_frame
            + self.db_frame_step * self.state.frames_since_requery,
            n_frames - 1,
        )

        self.state.current_frame = int(playback_frame)
        self.matcher.current_frame = int(playback_frame)

        result = self.matcher.get_pose_result(playback_frame, cost=search_cost)

        return ControllerResult(
            requery=bool(do_requery),
            matched_frame=int(self.state.matched_start_frame),
            playback_frame=int(playback_frame),
            search_cost=float(search_cost),
            result=result,
        )


def _file_signature(path: Path) -> dict:
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': int(stat.st_size),
        'mtime_ns': int(stat.st_mtime_ns),
    }


def _cache_metadata(repo_root: Path, bvh_scale: float, mm_asset: Path, anim_asset: Path, bvh_file: Path) -> dict:
    package_dir = Path(__file__).resolve().parent
    return {
        'cache_version': _CACHE_VERSION,
        'repo_root': str(repo_root.resolve()),
        'bvh_scale': float(bvh_scale),
        'inputs': {
            'mm_asset': _file_signature(mm_asset),
            'anim_asset': _file_signature(anim_asset),
            'bvh_file': _file_signature(bvh_file),
        },
        'sources': {
            'core': _file_signature(Path(__file__)),
            'bvh': _file_signature(package_dir / 'bvh.py'),
            'math3d': _file_signature(package_dir / 'math3d.py'),
            'unity_assets': _file_signature(package_dir / 'unity_assets.py'),
        },
    }


def _cache_path(repo_root: Path, metadata: dict, cache_dir: str | Path | None) -> Path:
    if cache_dir is None:
        cache_root = repo_root.resolve().parent / '.cache' / 'motionmatching_py'
    else:
        cache_root = Path(cache_dir)
    key = json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode('utf-8')
    digest = hashlib.sha256(key).hexdigest()[:20]
    return cache_root / f'matcher_{digest}.pkl'


# ---------- helpers ----------
def _apply_zero_flags(v: np.ndarray, zero_x: bool, zero_y: bool, zero_z: bool) -> np.ndarray:
    out = []
    if not zero_x:
        out.append(float(v[0]))
    if not zero_y:
        out.append(float(v[1]))
    if not zero_z:
        out.append(float(v[2]))
    return np.asarray(out, dtype=np.float64)


def _restore_then_zero(v: np.ndarray, zero_x: bool, zero_y: bool, zero_z: bool) -> np.ndarray:
    vv = np.asarray(v, dtype=np.float64).copy()
    if zero_x:
        vv[0] = 0.0
    if zero_y:
        vv[1] = 0.0
    if zero_z:
        vv[2] = 0.0
    return vv


@njit(cache=True)
def _quat_mul_numba(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64)


@njit(cache=True)
def _quat_conj_numba(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


@njit(cache=True)
def _quat_rotate_numba(q, v):
    vq = np.array([v[0], v[1], v[2], 0.0], dtype=np.float64)
    return _quat_mul_numba(_quat_mul_numba(q, vq), _quat_conj_numba(q))[:3]


@njit(cache=True)
def _extract_world_arrays_numba(root_motion, local_rotations, offsets, parent_indices, hips_forward_local):
    n_frames = root_motion.shape[0]
    n_joints = local_rotations.shape[1]
    local_pos = np.zeros((n_frames, n_joints + 1, 3), dtype=np.float64)
    local_rot = np.zeros((n_frames, n_joints + 1, 4), dtype=np.float64)
    world_pos = np.zeros((n_frames, n_joints + 1, 3), dtype=np.float64)
    world_rot = np.zeros((n_frames, n_joints + 1, 4), dtype=np.float64)
    for f in range(n_frames):
        local_pos[f, 0, 0] = root_motion[f, 0]
        local_pos[f, 0, 1] = 0.0
        local_pos[f, 0, 2] = root_motion[f, 2]
        hf = _quat_rotate_numba(local_rotations[f, 0], hips_forward_local)
        hf[1] = 0.0
        nrm = np.sqrt(hf[0] * hf[0] + hf[2] * hf[2])
        if nrm < 1e-12:
            hf = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            hf /= nrm
        yaw = np.arctan2(hf[0], hf[2])
        sy = np.sin(yaw * 0.5)
        cy = np.cos(yaw * 0.5)
        sb_rot = np.array([0.0, sy, 0.0, cy], dtype=np.float64)
        local_rot[f, 0] = sb_rot
        for j in range(n_joints):
            local_pos[f, j + 1] = offsets[j]
            local_rot[f, j + 1] = local_rotations[f, j]
        diff = root_motion[f] - local_pos[f, 0]
        local_pos[f, 1] = _quat_rotate_numba(_quat_conj_numba(sb_rot), diff)
        local_rot[f, 1] = _quat_mul_numba(_quat_conj_numba(sb_rot), local_rotations[f, 0])

        world_pos[f, 0] = local_pos[f, 0]
        world_rot[f, 0] = local_rot[f, 0]
        for j in range(1, n_joints + 1):
            p = parent_indices[j]
            world_pos[f, j] = world_pos[f, p] + _quat_rotate_numba(world_rot[f, p], local_pos[f, j])
            world_rot[f, j] = _quat_mul_numba(world_rot[f, p], local_rot[f, j])
    return local_pos, local_rot, world_pos, world_rot


def _extract_poses_and_fk(animation: BVHAnimation, config: MMConfig):
    offsets = np.stack([j.local_offset for j in animation.joints], axis=0).astype(np.float64)
    parent_indices = np.zeros(len(animation.joints) + 1, dtype=np.int64)
    parent_indices[0] = 0
    parent_indices[1] = 0
    for j, joint in enumerate(animation.joints[1:], start=2):
        parent_indices[j] = joint.parent_index + 1
    local_pos, local_rot, world_pos, world_rot = _extract_world_arrays_numba(
        animation.root_motion.astype(np.float64),
        animation.local_rotations.astype(np.float64),
        offsets,
        parent_indices,
        np.asarray(config.hips_forward_local_vector, dtype=np.float64),
    )
    poses = [PoseVector(local_pos[i], local_rot[i], False, False) for i in range(local_pos.shape[0])]
    left_toe_idx = next(i for i, j in enumerate(animation.joints) if j.name == 'LeftToe') + 1
    right_toe_idx = next(i for i, j in enumerate(animation.joints) if j.name == 'RightToe') + 1
    toe_vel = np.zeros((local_pos.shape[0], 2), dtype=np.float64)
    toe_vel[1:, 0] = np.linalg.norm(np.diff(world_pos[:, left_toe_idx], axis=0) / animation.frame_time, axis=1)
    toe_vel[1:, 1] = np.linalg.norm(np.diff(world_pos[:, right_toe_idx], axis=0) / animation.frame_time, axis=1)
    for i, pose in enumerate(poses):
        pose.left_foot_contact = bool(toe_vel[i, 0] < config.contact_velocity_threshold)
        pose.right_foot_contact = bool(toe_vel[i, 1] < config.contact_velocity_threshold)
    return poses, world_pos, world_rot


def _extract_and_normalize_features(animation: BVHAnimation, poses: List[PoseVector], config: MMConfig,
                                    world_positions: np.ndarray, world_rotations: np.ndarray):
    max_pred = max(max(f.frames_prediction) for f in config.trajectory_features)
    n = len(poses)
    traj_sizes = [3 - int(f.zero_x) - int(f.zero_y) - int(f.zero_z) for f in config.trajectory_features]
    feature_size = sum(len(f.frames_prediction) * s for f, s in zip(config.trajectory_features, traj_sizes)) + 3 * len(config.pose_features)
    raw_features = np.zeros((n, feature_size), dtype=np.float64)
    valid = np.ones(n, dtype=bool)
    valid[n - max_pred:] = False

    enum_to_joint = config.bone_enum_to_joint_name
    joint_indices = {joint.name: i + 1 for i, joint in enumerate(animation.joints)}
    local_forward_cache = {name: _joint_local_forward(config, name) for name in joint_indices}
    character_origins = world_positions[:, 0]
    character_fwds = np.stack([quat_rotate(poses[i].joint_local_rotations[0], np.array([0.0, 0.0, 1.0])) for i in range(n)], axis=0)
    yaws = np.arctan2(character_fwds[:, 0], character_fwds[:, 2])
    cos_y = np.cos(yaws)
    sin_y = np.sin(yaws)

    # Use the main trajectory position feature as the raw future positions exposed to debug code.
    main_pos_feat = None
    for feat in config.trajectory_features:
        if feat.feature_type == 0 and feat.is_main_position_feature:
            main_pos_feat = feat
            break
    if main_pos_feat is None:
        for feat in config.trajectory_features:
            if feat.feature_type == 0:
                main_pos_feat = feat
                break
    if main_pos_feat is None:
        raise ValueError('No position trajectory feature found in config')
    raw_main_future_positions = np.zeros((n, len(main_pos_feat.frames_prediction), 3), dtype=np.float64)

    def to_local_pos(world_p: np.ndarray, pose_idx: int) -> np.ndarray:
        d = world_p - character_origins[pose_idx]
        return np.array([
            cos_y[pose_idx] * d[0] - sin_y[pose_idx] * d[2],
            d[1],
            sin_y[pose_idx] * d[0] + cos_y[pose_idx] * d[2],
        ], dtype=np.float64)

    def to_local_dir(world_d: np.ndarray, pose_idx: int) -> np.ndarray:
        return np.array([
            cos_y[pose_idx] * world_d[0] - sin_y[pose_idx] * world_d[2],
            world_d[1],
            sin_y[pose_idx] * world_d[0] + cos_y[pose_idx] * world_d[2],
        ], dtype=np.float64)

    for pose_idx in range(n):
        if not valid[pose_idx]:
            continue
        next_pose_idx = min(pose_idx + 1, n - 1)
        write = 0
        main_pos_i = 0
        for feat in config.trajectory_features:
            joint_idx = 0 if feat.simulation_bone else joint_indices[enum_to_joint[feat.bone_enum]]
            for pred in feat.frames_prediction:
                fidx = pose_idx + pred
                if feat.feature_type == 0:
                    local = to_local_pos(world_positions[fidx, joint_idx], pose_idx)
                    if feat is main_pos_feat:
                        raw_main_future_positions[pose_idx, main_pos_i] = local
                        main_pos_i += 1
                    packed = _apply_zero_flags(local, feat.zero_x, feat.zero_y, feat.zero_z)
                elif feat.feature_type == 1:
                    lf = np.array([0.0, 0.0, 1.0]) if feat.simulation_bone else local_forward_cache[enum_to_joint[feat.bone_enum]]
                    world_dir = quat_rotate(world_rotations[fidx, joint_idx], lf)
                    local = normalize(_restore_then_zero(to_local_dir(world_dir, pose_idx), feat.zero_x, feat.zero_y, feat.zero_z))
                    packed = _apply_zero_flags(local, feat.zero_x, feat.zero_y, feat.zero_z)
                else:
                    raise NotImplementedError('Custom features are not implemented in this Python port')
                raw_features[pose_idx, write:write + len(packed)] = packed
                write += len(packed)
        for pose_feat in config.pose_features:
            joint_idx = joint_indices[enum_to_joint[pose_feat.bone_enum]]
            pos0 = world_positions[pose_idx, joint_idx]
            if pose_feat.feature_type == 0:
                local = to_local_pos(pos0, pose_idx)
            elif pose_feat.feature_type == 1:
                pos1 = world_positions[next_pose_idx, joint_idx]
                local = (to_local_pos(pos1, pose_idx) - to_local_pos(pos0, pose_idx)) / animation.frame_time
            else:
                raise NotImplementedError(f'Unsupported pose feature type {pose_feat.feature_type}')
            raw_features[pose_idx, write:write + 3] = local
            write += 3

    mean = np.mean(raw_features[valid], axis=0)
    variance = np.mean((raw_features[valid] - mean[None, :]) ** 2, axis=0)
    std = np.ones(feature_size, dtype=np.float64)
    offset = 0
    for feat, dim in zip(config.trajectory_features, traj_sizes):
        nd = len(feat.frames_prediction) * dim
        s = float(np.mean(np.sqrt(variance[offset:offset + nd])))
        std[offset:offset + nd] = 1.0 if s <= 1e-8 else s
        offset += nd
    for _ in config.pose_features:
        s = float(np.mean(np.sqrt(variance[offset:offset + 3])))
        std[offset:offset + 3] = 1.0 if s <= 1e-8 else s
        offset += 3
    features = raw_features.copy()
    features[valid] = (features[valid] - mean[None, :]) / std[None, :]
    return features, valid, mean, std, raw_main_future_positions


def _joint_local_forward(config: MMConfig, joint_name: str) -> np.ndarray:
    if 'Left' in joint_name and any(s in joint_name for s in ('Shoulder', 'Elbow', 'Wrist', 'Hand', 'Collar', 'UpperArm', 'LowerArm')):
        return np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    if 'Right' in joint_name and any(s in joint_name for s in ('Shoulder', 'Elbow', 'Wrist', 'Hand', 'Collar', 'UpperArm', 'LowerArm')):
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return np.asarray(config.hips_forward_local_vector, dtype=np.float64)
