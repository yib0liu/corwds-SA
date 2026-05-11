from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

import numpy as np
import scipy.sparse
import polysolve

_TRAJOPT_DIR = Path(__file__).resolve().parent.parent / "trajopt"
if _TRAJOPT_DIR.is_dir() and str(_TRAJOPT_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAJOPT_DIR))
from sdf_utils import sdf_interpolation_torch  # noqa: E402
from utils import clog, plan_path  # noqa: E402


def _validate_compact_c1_control_count(n: int) -> None:
    assert n >= 4, "at least 4 control points are required"
    assert (n - 4) % 2 == 0, "expected 4 + 2*k control points for compact C1 cubics"


def poly_bezier_segments(control_points: torch.Tensor) -> torch.Tensor:
    """Expand compact C1 cubic Bezier controls into per-segment controls.

    The first curve uses four explicit controls ``a, b, c, d``. Each following
    curve starts at the previous endpoint, reflects the previous second handle
    through that endpoint to preserve C1 continuity, and consumes two more
    explicit controls: ``next_c, next_d``.

    For example, controls ``a, b, c, d, e, f`` become segments:

    - ``a, b, c, d``
    - ``d, d + (d - c), e, f``
    """

    n = control_points.shape[0]
    _validate_compact_c1_control_count(n)

    segments = [control_points[:4]]
    previous = control_points[:4]

    for i in range(4, n, 2):
        p0 = previous[3]
        p1 = p0 + (p0 - previous[2])
        p2 = control_points[i]
        p3 = control_points[i + 1]
        previous = torch.stack((p0, p1, p2, p3), dim=0)
        segments.append(previous)

    return torch.stack(segments, dim=0)


def evaluate_poly_bezier(
    control_points: torch.Tensor,
    num_samples: int,
    *,
    include_segments: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Evaluate a compact C1 poly-Bezier over the interval [0, 1].

    Args:
        control_points: Double tensor of shape ``(4 + 2*k, 2)``.
        num_samples: Number of points to sample over the full poly-curve.
        include_segments: When true, also return the expanded cubic controls
            with shape ``(num_segments, 4, 2)``.

    Returns:
        Sampled points with shape ``(num_samples, 2)``. If
        ``include_segments=True``, returns ``(points, segments)``.
    """

    u = torch.linspace(
        0.0,
        1.0,
        num_samples,
        dtype=control_points.dtype,
        device=control_points.device,
    )
    return evaluate_poly_bezier_at(
        control_points,
        u,
        include_segments=include_segments,
    )


def evaluate_poly_bezier_at(
    control_points: torch.Tensor,
    t: torch.Tensor,
    *,
    include_segments: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Evaluate a compact C1 poly-Bezier at normalized parameter values."""

    segments = poly_bezier_segments(control_points)
    num_segments = segments.shape[0]

    t = torch.as_tensor(
        t,
        dtype=control_points.dtype,
        device=control_points.device,
    )
    output_shape = t.shape
    u = torch.clamp(t.reshape(-1), 0.0, 1.0)

    scaled = u * num_segments
    segment_ids = torch.clamp(scaled.floor().to(torch.long), max=num_segments - 1)
    local_t = scaled - segment_ids.to(control_points.dtype)
    local_t = torch.where(u == 1, torch.ones_like(local_t), local_t)

    selected = segments[segment_ids]
    p0, p1, p2, p3 = selected.unbind(dim=1)

    one_minus_t = (1.0 - local_t).unsqueeze(1)
    local_t = local_t.unsqueeze(1)

    points = (
        one_minus_t.pow(3) * p0
        + 3.0 * one_minus_t.pow(2) * local_t * p1
        + 3.0 * one_minus_t * local_t.pow(2) * p2
        + local_t.pow(3) * p3
    )
    points = points.reshape(*output_shape, 2)

    return (points, segments) if include_segments else points


def evaluate_cubic_bezier_1d(
    control_values: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    control_values = control_values.reshape(-1)
    assert control_values.numel() == 4, "cubic Bezier needs 4 controls"
    t = torch.as_tensor(
        t,
        dtype=control_values.dtype,
        device=control_values.device,
    )
    output_shape = t.shape
    t = torch.clamp(t.reshape(-1), 0.0, 1.0)

    p0, p1, p2, p3 = control_values
    one_minus_t = 1.0 - t
    return (
        one_minus_t.pow(3) * p0
        + 3.0 * one_minus_t.pow(2) * t * p1
        + 3.0 * one_minus_t * t.pow(2) * p2
        + t.pow(3) * p3
    ).reshape(output_shape)


def evaluate_distance(control_values: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return evaluate_poly_bezier_1d_at(control_values, t)


def evaluate_poly_bezier_1d_at(
    control_values: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    control_values = control_values.reshape(-1)
    segments = poly_bezier_segments(control_values)
    num_segments = segments.shape[0]

    t = torch.as_tensor(t, dtype=control_values.dtype, device=control_values.device)
    output_shape = t.shape
    u = torch.clamp(t.reshape(-1), 0.0, 1.0)

    scaled = u * num_segments
    segment_ids = torch.clamp(scaled.floor().to(torch.long), max=num_segments - 1)
    local_t = scaled - segment_ids.to(control_values.dtype)
    local_t = torch.where(u == 1, torch.ones_like(local_t), local_t)

    selected = segments[segment_ids]
    p0, p1, p2, p3 = selected.unbind(dim=1)
    one_minus_t = 1.0 - local_t
    values = (
        one_minus_t.pow(3) * p0
        + 3.0 * one_minus_t.pow(2) * local_t * p1
        + 3.0 * one_minus_t * local_t.pow(2) * p2
        + local_t.pow(3) * p3
    )
    return values.reshape(output_shape)


def evaluate_distance_velocity(
    control_values: torch.Tensor,
    t: torch.Tensor,
    duration: float,
) -> torch.Tensor:
    control_values = control_values.reshape(-1)
    segments = poly_bezier_segments(control_values)
    num_segments = segments.shape[0]

    t = torch.as_tensor(t, dtype=control_values.dtype, device=control_values.device)
    output_shape = t.shape
    u = torch.clamp(t.reshape(-1), 0.0, 1.0)

    scaled = u * num_segments
    segment_ids = torch.clamp(scaled.floor().to(torch.long), max=num_segments - 1)
    local_t = scaled - segment_ids.to(control_values.dtype)
    local_t = torch.where(u == 1, torch.ones_like(local_t), local_t)

    selected = segments[segment_ids]
    p0, p1, p2, p3 = selected.unbind(dim=1)
    one_minus_t = 1.0 - local_t
    local_derivative = (
        3.0 * one_minus_t.pow(2) * (p1 - p0)
        + 6.0 * one_minus_t * local_t * (p2 - p1)
        + 3.0 * local_t.pow(2) * (p3 - p2)
    )
    return (num_segments * local_derivative / duration).reshape(output_shape)


def uniform_distance_controls(
    num_controls: int,
    total_distance: float,
    *,
    dtype=torch.float64,
    device=None,
) -> torch.Tensor:
    _validate_compact_c1_control_count(num_controls)

    num_segments = (num_controls - 2) // 2
    segment_distance = total_distance / num_segments
    values = [0.0, segment_distance / 3.0, 2.0 * segment_distance / 3.0, segment_distance]

    for segment_idx in range(1, num_segments):
        start = segment_idx * segment_distance
        values.extend(
            (
                start + 2.0 * segment_distance / 3.0,
                start + segment_distance,
            )
        )

    return torch.tensor(values, dtype=dtype, device=device)


def init_opt_controls(controls: torch.Tensor, full_control_strides: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    fixed_controls = torch.stack(
        [
            controls[start_idx : start_idx + 2]
            for start_idx in full_control_strides[:-1]
        ],
        dim=0,
    )
    free_controls = torch.cat(
        [
            controls[start_idx + 2 : stop_idx]
            for start_idx, stop_idx in zip(
                full_control_strides,
                full_control_strides[1:],
            )
        ],
        dim=0,
    )

    free_control_counts = [
        (stop_idx - start_idx) - 2
        for start_idx, stop_idx in zip(
            full_control_strides,
            full_control_strides[1:],
        )
    ]
    control_strides = tuple(np.cumsum([0] + free_control_counts).tolist())

    return fixed_controls, free_controls, control_strides


def init_opt_distance_controls(num_distance_controls: list[int], walk_speed_min: float, walk_speed_max: float, duration: float) -> tuple[torch.Tensor, tuple[int, ...]]:
    distance_control_strides = tuple(np.cumsum([0] + num_distance_controls).tolist())
    initial_distance_controls = torch.cat(
        [
            uniform_distance_controls(
                num_controls,
                (walk_speed_min + walk_speed_max) / 2.0 * duration,
                dtype=torch.float64,
            )
            for num_controls in num_distance_controls
        ],
        dim=0,
    )

    return initial_distance_controls, distance_control_strides


def arclength_table(
    control_points: torch.Tensor,
    num_samples: int,
) -> torch.Tensor:
    assert num_samples >= 2, "num_samples must be at least 2"

    sample_u = torch.linspace(
        0.0,
        1.0,
        num_samples,
        dtype=control_points.dtype,
        device=control_points.device,
    )
    sample_points = evaluate_poly_bezier_at(control_points, sample_u)
    edge_lengths = torch.linalg.norm(sample_points[1:] - sample_points[:-1], dim=1)
    cumulative_lengths = torch.cat(
        (edge_lengths.new_zeros(1), edge_lengths.cumsum(dim=0)),
        dim=0,
    )
    assert cumulative_lengths[-1] > 0.0, "curve length must be positive"
    return cumulative_lengths


def arclength_to_u(lengths: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
    u = torch.linspace(
        0.0,
        1.0,
        lengths.numel(),
        dtype=lengths.dtype,
        device=lengths.device,
    )
    return evaluate_table(lengths, u, distance)


def evaluate_table(
    x_table: torch.Tensor,
    y_table: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    output_shape = x.shape
    x = torch.clamp(x.reshape(-1), x_table[0], x_table[-1])

    upper = torch.searchsorted(x_table, x, right=False)
    upper = torch.clamp(upper, min=1, max=x_table.numel() - 1)
    lower = upper - 1

    x0 = x_table[lower]
    x1 = x_table[upper]
    y0 = y_table[lower]
    y1 = y_table[upper]
    alpha = torch.where(
        x1 > x0,
        (x - x0) / (x1 - x0),
        torch.zeros_like(x),
    )
    return (y0 + alpha * (y1 - y0)).reshape(output_shape)


def squared_polyline_length(points: torch.Tensor) -> torch.Tensor:
    edges = points[1:] - points[:-1]
    return edges.square().sum()


class Test(polysolve.Problem):
    def __init__(
        self,
        start,
        target,
        control_strides,
        distance_control_strides,
        num_samples: int = 300,
        target_weight: float | list[float] | tuple[float, ...] | torch.Tensor = 1.0,
        walk_speed_min: float = 0.0,
        walk_speed_max: float = 1.0,
        walk_speed_weight: float = 1.0,
        walk_speed_sample_count: int = 50,
        arc_length_num_samples: int = 1000,
        temporal_sample_count: int = 50,
        duration: float = 5.0,
        agent_r: float = 0.0,
        d_mutual: float = 0.0,
        d_attract: float = 1.0,
        smooth_hinge_beta: float = 10.0,
        collision_weight: float = 0.0,
        attraction_weight: float = 0.0,
        attract_windows: list[tuple[tuple[int, ...], float, float | None]] | None = None,

        sdf: torch.Tensor | np.ndarray | None = None,
        d_wall: float = 0.1,
        wall_barrier_x0: float = 0.05,
        wall_weight: float = 1.0,
        sdf_world_size: float = 30.0,
    ):
        """Optimize one or more compact C1 poly-Beziers.

        Args:
            start: Fixed leading control points per curve. Shape ``(num_curves, 2)``
                fixes only the start point. Shape ``(num_curves, k, 2)`` fixes
                the first ``k`` controls.
            target: One endpoint target per curve, shape ``(num_curves, 2)``.
            control_strides: Cumulative offsets into ``x.reshape(-1, 2)``. For
                example, ``(0, 5, 14)`` means curve 0 has 5 free controls and
                curve 1 has 9 free controls. Each fixed start is prepended.
            distance_control_strides: Cumulative offsets into the distance parameters
                appended after the flattened curve controls in ``x``.
            num_samples: Number of samples per curve for the length energy.
            target_weight: Scalar target weight, or one weight per curve.
            temporal_sample_count: Number of shared normalized-time samples for
                collision penalties (and time density reference for attract windows).
            attract_windows: Optional list of ``(agent_ids, t0, t1)`` with **physical**
                ``t0`` and ``t1`` in seconds. ``t1`` may be ``None`` or ``+inf`` meaning
                “through the end” (of the overlap with this solve). Times may extend
                beyond ``duration``; attraction uses ``[t0,t1] ∩ [0,duration]`` only.
            sdf: Optional vertex SDF (same as ``BezierTrajectoryProblem``); when
                set, adds ``optimize_single``-style ``clog(sdf - d_wall)`` on poly
                samples (pass ``None`` to disable).
        """

        super().__init__()
        self.fixed_controls = torch.as_tensor(start, dtype=torch.float64)
        if self.fixed_controls.ndim == 2:
            self.fixed_controls = self.fixed_controls[:, None, :]
        self.target = torch.as_tensor(target, dtype=torch.float64)

        self.grads = []
        self.loss = []

        assert self.fixed_controls.ndim == 3 and self.fixed_controls.shape[2] == 2, "start must have shape (num_curves, 2) or (num_curves, k, 2)"
        assert self.target.ndim == 2 and self.target.shape[1] == 2, "target must have shape (num_curves, 2)"
        assert self.fixed_controls.shape[0] == self.target.shape[0], "start and target must contain the same number of curves"

        self.num_curves = self.fixed_controls.shape[0]
        self.num_fixed_controls = self.fixed_controls.shape[1]
        assert self.num_curves >= 1, "Test expects at least one curve"

        self.control_strides = tuple(
            int(stride)
            for stride in torch.as_tensor(control_strides, dtype=torch.long)
            .reshape(-1)
            .tolist()
        )
        assert len(self.control_strides) == self.num_curves + 1, "control_strides must have num_curves + 1 entries"
        assert self.control_strides[0] == 0, "control_strides must start at 0"
        assert all(b > a for a, b in zip(self.control_strides, self.control_strides[1:])), "control_strides must be strictly increasing"
        for start_idx, stop_idx in zip(self.control_strides, self.control_strides[1:]):
            _validate_compact_c1_control_count(
                stop_idx - start_idx + self.num_fixed_controls
            )

        self.distance_control_strides = tuple(
            int(stride)
            for stride in torch.as_tensor(distance_control_strides, dtype=torch.long)
            .reshape(-1)
            .tolist()
        )
        assert len(self.distance_control_strides) == self.num_curves + 1, "distance_control_strides must have num_curves + 1 entries"
        assert self.distance_control_strides[0] == 0, "distance_control_strides must start at 0"
        assert all(
            b > a
            for a, b in zip(
                self.distance_control_strides,
                self.distance_control_strides[1:],
            )
        ), "distance_control_strides must be strictly increasing"
        assert all(
            b - a >= 4
            for a, b in zip(
                self.distance_control_strides,
                self.distance_control_strides[1:],
            )
        ), "each distance curve must have at least 4 controls"
        for start_idx, stop_idx in zip(
            self.distance_control_strides,
            self.distance_control_strides[1:],
        ):
            _validate_compact_c1_control_count(stop_idx - start_idx)

        self.num_samples = num_samples
        self.target_weight = torch.as_tensor(target_weight, dtype=torch.float64)
        self.walk_speed_min = float(walk_speed_min)
        self.walk_speed_max = float(walk_speed_max)
        self.walk_speed_weight = float(walk_speed_weight)
        self.walk_speed_sample_count = int(walk_speed_sample_count)
        self.arc_length_num_samples = int(arc_length_num_samples)
        self.temporal_sample_count = int(temporal_sample_count)
        self.duration = float(duration)
        self.agent_r = float(agent_r)
        self.d_mutual = float(d_mutual)
        self.d_attract = float(d_attract)
        self.smooth_hinge_beta = float(smooth_hinge_beta)
        self.collision_weight = float(collision_weight)
        self.attraction_weight = float(attraction_weight)
        self.attract_windows: list[tuple[tuple[int, ...], float, float | None]] = (
            list(attract_windows) if attract_windows else []
        )

        self.sdf = None if sdf is None else torch.as_tensor(np.asarray(sdf), dtype=torch.float64)
        self.d_wall = float(d_wall)
        self.wall_barrier_x0 = float(wall_barrier_x0)
        self.wall_weight = float(wall_weight)
        self.sdf_world_size = float(sdf_world_size)

        self.distance_sample_t = None
        self.arclengths = None

        assert self.walk_speed_min >= 0.0, "walk_speed_min must be non-negative"
        assert self.walk_speed_min <= self.walk_speed_max, "walk_speed_min must be <= walk_speed_max"
        assert self.walk_speed_sample_count >= 2, "walk_speed_sample_count must be at least 2"
        assert self.temporal_sample_count >= 2, "temporal_sample_count must be at least 2"
        assert self.duration > 0.0, "duration must be positive"

        assert self.target_weight.ndim <= 1, "target_weight must be a scalar or one value per curve"
        assert self.target_weight.ndim == 0 or self.target_weight.numel() == self.num_curves, "target_weight must be a scalar or one value per curve"

    def _split_x(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 1:
            x = x.reshape(-1)

        num_curve_values = 2 * self.control_strides[-1]
        num_distance_values = self.distance_control_strides[-1]
        expected = num_curve_values + num_distance_values
        assert x.numel() == expected, (
            f"x has {x.numel()} values, expected {expected}: "
            f"{num_curve_values} curve values and {num_distance_values} distance values"
        )
        return x[:num_curve_values], x[num_curve_values:]

    def control_curves_from_x(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Rebuild per-curve controls from a flattened free-control vector.

        ``control_strides`` slice ``x.reshape(-1, 2)`` directly. Each curve
        then gets its fixed leading controls prepended.
        """

        curve_x, _ = self._split_x(x)
        assert curve_x.numel() % 2 == 0, "x must contain flattened 2D free control points"
        free_control_points = curve_x.reshape(-1, 2)

        assert free_control_points.shape[0] == self.control_strides[-1], (
            "x does not match control_strides: expected "
            f"{self.control_strides[-1]} free control points, got "
            f"{free_control_points.shape[0]}"
        )

        fixed_controls = self.fixed_controls.to(dtype=curve_x.dtype, device=curve_x.device)
        return [
            torch.cat(
                (
                    fixed_controls[curve_idx],
                    free_control_points[start_idx:stop_idx],
                ),
                dim=0,
            )
            for curve_idx, (start_idx, stop_idx) in enumerate(
                zip(self.control_strides, self.control_strides[1:])
            )
        ]

    def distance_controls_from_x(self, x: torch.Tensor) -> list[torch.Tensor]:
        _, distance_x = self._split_x(x)
        return [
            distance_x[start_idx:stop_idx]
            for start_idx, stop_idx in zip(
                self.distance_control_strides,
                self.distance_control_strides[1:],
            )
        ]

    def _target_weight_for_curve(self, curve_idx: int, x: torch.Tensor) -> torch.Tensor:
        target_weight = self.target_weight.to(dtype=x.dtype, device=x.device)
        if target_weight.ndim == 0:
            return target_weight
        return target_weight[curve_idx]

    def update_arclength_tables(self, x) -> None:
        with torch.no_grad():
            xt = torch.as_tensor(x, dtype=torch.float64)
            curves = self.control_curves_from_x(xt)

            self.distance_sample_t = []
            self.arclengths = []
            for control_points in curves:
                t = torch.linspace(
                    0.0,
                    1.0,
                    self.walk_speed_sample_count,
                    dtype=control_points.dtype,
                    device=control_points.device,
                )
                lengths = arclength_table(
                    control_points,
                    self.arc_length_num_samples,
                )
                self.distance_sample_t.append(t.detach())
                self.arclengths.append(lengths.detach())

    def _walk_speed_energy(self, x: torch.Tensor) -> torch.Tensor:
        distance_controls = self.distance_controls_from_x(x)
        assert self.distance_sample_t is not None, "call update_arclength_tables before evaluating"

        energy = x.new_zeros(())
        for curve_idx, distance_control in enumerate(distance_controls):
            t = self.distance_sample_t[curve_idx].to(
                dtype=x.dtype,
                device=x.device,
            )
            velocity = evaluate_distance_velocity(distance_control, t, self.duration)
            energy = energy + distance_control[0].square()
            b = self.smooth_hinge_beta
            lower = (F.softplus(b * (self.walk_speed_min - velocity)) / b).square()
            upper = (F.softplus(b * (velocity - self.walk_speed_max)) / b).square()
            energy = energy + self.walk_speed_weight * (lower + upper).mean()

        return energy

    def distance_from_time(
        self,
        distance_control: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        time = torch.as_tensor(
            time,
            dtype=distance_control.dtype,
            device=distance_control.device,
        )
        return evaluate_distance(distance_control, time / self.duration)

    def temporal_positions_from_x(self, x: torch.Tensor) -> torch.Tensor:
        """Sample curve positions at shared normalized temporal samples.

        Returns a tensor with shape ``(temporal_sample_count, num_curves, 2)``.
        Each 1D cubic maps elapsed time to physical distance along its curve.
        """

        x = torch.as_tensor(x, dtype=torch.float64) if not torch.is_tensor(x) else x
        assert self.arclengths is not None, "call update_arclength_tables before evaluating"

        curves = self.control_curves_from_x(x)
        distance_controls = self.distance_controls_from_x(x)
        time = torch.linspace(
            0.0,
            self.duration,
            self.temporal_sample_count,
            dtype=x.dtype,
            device=x.device,
        )

        positions = []
        for curve_idx, control_points in enumerate(curves):
            distance_at_time = self.distance_from_time(
                distance_controls[curve_idx],
                time,
            )
            lengths = self.arclengths[curve_idx].to(dtype=x.dtype, device=x.device)
            u_at_time = arclength_to_u(lengths, distance_at_time)
            positions.append(evaluate_poly_bezier_at(control_points, u_at_time))

        return torch.stack(positions, dim=1)

    def temporal_positions_at_times(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """Positions at physical times ``time`` (seconds); shape ``(T, num_curves, 2)``."""

        x = torch.as_tensor(x, dtype=torch.float64) if not torch.is_tensor(x) else x
        assert self.arclengths is not None, "call update_arclength_tables before evaluating"

        curves = self.control_curves_from_x(x)
        distance_controls = self.distance_controls_from_x(x)
        time = torch.as_tensor(time, dtype=x.dtype, device=x.device).reshape(-1)

        positions = []
        for curve_idx, control_points in enumerate(curves):
            distance_at_time = self.distance_from_time(distance_controls[curve_idx], time)
            lengths = self.arclengths[curve_idx].to(dtype=x.dtype, device=x.device)
            u_at_time = arclength_to_u(lengths, distance_at_time)
            positions.append(evaluate_poly_bezier_at(control_points, u_at_time))

        return torch.stack(positions, dim=1)

    def _temporal_pairwise_d2(self, pos_tn: torch.Tensor) -> torch.Tensor:
        n = int(pos_tn.shape[1])
        if n < 2:
            return pos_tn.new_empty(0)
        i_idx, j_idx = torch.triu_indices(
            n,
            n,
            offset=1,
            device=pos_tn.device,
        )
        return (pos_tn[:, i_idx] - pos_tn[:, j_idx]).square().sum(dim=-1) + 1e-8

    def _collision_loss(self, d2: torch.Tensor) -> torch.Tensor:
        if d2.numel() == 0:
            return d2.sum()
        thres = self.d_mutual + 2.0 * self.agent_r
        b = self.smooth_hinge_beta
        deficit = F.softplus(b * (thres**2 - d2)) / b
        return deficit.sum() / d2.shape[0]

    def _attraction_loss(self, d2: torch.Tensor) -> torch.Tensor:
        if d2.numel() == 0:
            return d2.sum()
        thres = self.d_attract + 2.0 * self.agent_r
        b = self.smooth_hinge_beta
        excess = F.softplus(b * (d2 - thres**2)) / b
        return excess.sum() / d2.shape[0]

    def _attraction_hinge_mean(self, d2: torch.Tensor) -> torch.Tensor:
        """Same hinge as ``_attraction_loss``, mean over all elements (for window batches)."""
        if d2.numel() == 0:
            return d2.sum()
        thres = self.d_attract + 2.0 * self.agent_r
        b = self.smooth_hinge_beta
        excess = F.softplus(b * (d2 - thres**2)) / b
        return excess.mean()

    @staticmethod
    def _pairwise_d2_in_group(pos_tng: torch.Tensor) -> torch.Tensor:
        """``pos_tng`` (T, G, 2), G>=2 — upper-triangular pairwise d², shape (T, G*(G-1)//2)."""
        g = int(pos_tng.shape[1])
        if g < 2:
            return pos_tng.new_empty(pos_tng.shape[0], 0)
        i_idx, j_idx = torch.triu_indices(g, g, offset=1, device=pos_tng.device)
        return (pos_tng[:, i_idx] - pos_tng[:, j_idx]).square().sum(dim=-1) + 1e-8

    def _temporal_interaction_energy(self, x: torch.Tensor) -> torch.Tensor:
        if self.collision_weight == 0.0 and (
            self.attraction_weight == 0.0 or not self.attract_windows
        ):
            return x.new_zeros(())

        energy = x.new_zeros(())
        if self.collision_weight != 0.0:
            pos_tn = self.temporal_positions_from_x(x)
            d2_mutual = self._temporal_pairwise_d2(pos_tn)
            energy = energy + self.collision_weight * self._collision_loss(d2_mutual)
        if self.attraction_weight != 0.0 and self.attract_windows:
            dur = self.duration
            tcount = max(2, self.temporal_sample_count)
            for aids, t0_raw, t1_raw in self.attract_windows:
                t_lo = max(0.0, float(t0_raw))
                t_hi_open = float("inf") if t1_raw is None else float(t1_raw)
                t_hi = min(t_hi_open, dur)
                if t_hi <= t_lo + 1e-12:
                    continue
                span = t_hi - t_lo
                n_win = max(2, int(math.ceil(span / max(dur, 1e-12) * (tcount - 1))) + 1)
                tw = torch.linspace(
                    t_lo,
                    t_hi,
                    n_win,
                    dtype=x.dtype,
                    device=x.device,
                )
                pos_w = self.temporal_positions_at_times(x, tw)
                idx = torch.as_tensor(aids, dtype=torch.long, device=x.device)
                sub = pos_w.index_select(1, idx)
                d2_a = self._pairwise_d2_in_group(sub)
                energy = energy + self.attraction_weight * self._attraction_hinge_mean(d2_a)
        return energy

    def _eval(self, x):
        curves = self.control_curves_from_x(x)
        targets = self.target.to(dtype=x.dtype, device=x.device)

        energy = x.new_zeros(())
        sdf_dev = None if self.sdf is None else self.sdf.to(device=x.device, dtype=x.dtype)
        wall_on = sdf_dev is not None and float(self.wall_weight) != 0.0
        for curve_idx, control_points in enumerate(curves):
            samples = evaluate_poly_bezier(control_points, self.num_samples)
            length = squared_polyline_length(samples)

            target_en = (
                self._target_weight_for_curve(curve_idx, x)
                * (control_points[-1, :] - targets[curve_idx]).square().sum()
            )
            energy = energy + length + target_en
            if wall_on:
                d = sdf_interpolation_torch(
                    sdf_dev, samples, world_size=self.sdf_world_size
                )
                energy = energy + self.wall_weight * clog(
                    d - self.d_wall, x0=self.wall_barrier_x0
                ).mean()

        return (
            energy
            + self._walk_speed_energy(x)
            + self._temporal_interaction_energy(x)
        )

    def value(self, x):
        xt = torch.as_tensor(x, dtype=torch.float64)
        with torch.no_grad():
            return float(self._eval(xt).item())

    def gradient(self, x):
        xt = torch.as_tensor(x, dtype=torch.float64).clone().detach()
        xt.requires_grad_(True)

        value = self._eval(xt)
        (grad,) = torch.autograd.grad(value, xt)
        return grad.detach().cpu().numpy()

    def hessian(self, x):
        xt = torch.as_tensor(x, dtype=torch.float64).clone().detach()

        def eval_from_flat(flat_x):
            return self._eval(flat_x)

        hess = torch.autograd.functional.hessian(eval_from_flat, xt)
        return scipy.sparse.csc_matrix(hess.detach().cpu().numpy())

    def post_step(self, iter_num, solver_info, x, grad):
        self.grads.append(np.linalg.norm(grad))
        self.loss.append(self.value(x))


def eval_pos(problem: Test, param, t0, t1, fps):
    xt = torch.as_tensor(param, dtype=torch.float64)
    problem.update_arclength_tables(xt)
    curves = problem.control_curves_from_x(xt)
    dcs = problem.distance_controls_from_x(xt)
    n = max(2, int((float(t1) - float(t0)) * float(fps) + 1))
    t_eval = torch.linspace(float(t0), float(t1), n, dtype=torch.float64)
    pos = []
    for i, cp in enumerate(curves):
        dist = problem.distance_from_time(dcs[i], t_eval)
        L = problem.arclengths[i].to(dtype=xt.dtype, device=dist.device)
        u = arclength_to_u(L, dist)
        pos.append(evaluate_poly_bezier_at(cp.to(dist.device), u))
    return torch.stack(pos, dim=1)


def eval_pos_geo(problem: Test, param, t0, t1, fps):
    xt = torch.as_tensor(param, dtype=torch.float64)
    problem.update_arclength_tables(xt)
    curves = problem.control_curves_from_x(xt)
    n = max(2, int((float(t1) - float(t0)) * float(fps) + 1))
    u_eval = torch.linspace(float(t0), float(t1), n, dtype=torch.float64)
    pos = [
        evaluate_poly_bezier_at(cp, u_eval.to(cp.device))
        for cp in curves
    ]
    return torch.stack(pos, dim=1)


def split_bezier_cubic_2d(p0, p1, p2, p3, t):
    t = float(torch.as_tensor(t, dtype=p0.dtype, device=p0.device).clamp(0.0, 1.0))
    s = 1.0 - t
    q01 = s * p0 + t * p1
    q12 = s * p1 + t * p2
    q23 = s * p2 + t * p3
    q012 = s * q01 + t * q12
    q123 = s * q12 + t * q23
    q0123 = s * q012 + t * q123
    left = torch.stack((p0, q01, q012, q0123), dim=0)
    right = torch.stack((q0123, q123, q23, p3), dim=0)
    return left, right


def _seg_tau_from_u(cp, u_cut):
    segments = poly_bezier_segments(cp)
    ns = int(segments.shape[0])
    uc = float(np.clip(float(u_cut), 0.0, 1.0))
    scaled = uc * ns
    seg_idx = min(int(np.floor(scaled)), ns - 1)
    tau = float(scaled - seg_idx)
    if tau > 1.0 - 1e-14:
        if seg_idx < ns - 1:
            seg_idx += 1
            tau = 0.0
        else:
            tau = 1.0
    return segments, seg_idx, tau


def split_four(cp, u_cut):
    segments, seg_idx, tau = _seg_tau_from_u(cp, u_cut)
    p0, p1, p2, p3 = segments[seg_idx].unbind(0)
    _, right = split_bezier_cubic_2d(p0, p1, p2, p3, tau)
    return right


_U_AT_END_EPS = 1e-9


def leading_p01_from_last_segment_p2p3(cp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p2 = cp[-2]
    p3 = cp[-1]
    p0 = p3
    p1 = p3 + (p3 - p2)
    return p0, p1


def leading_p01_after_phys_cut(cp: torch.Tensor, u_cut: float) -> tuple[torch.Tensor, torch.Tensor]:
    uc = float(np.clip(float(u_cut), 0.0, 1.0))
    if uc >= 1.0 - _U_AT_END_EPS:
        return leading_p01_from_last_segment_p2p3(cp)
    four = split_four(cp, uc)
    return four[0], four[1]


def compact_tail_from_u(cp, u_cut):
    uc = float(np.clip(float(u_cut), 0.0, 1.0))
    if uc >= 1.0 - 1e-14:
        return cp[-4:].clone()
    segments, seg_idx, tau = _seg_tau_from_u(cp, u_cut)
    ns = int(segments.shape[0])
    p0, p1, p2, p3 = segments[seg_idx].unbind(0)
    _, right = split_bezier_cubic_2d(p0, p1, p2, p3, tau)
    rows = [right[0], right[1], right[2], right[3]]
    for k in range(seg_idx + 1, ns):
        rows.append(segments[k, 2])
        rows.append(segments[k, 3])
    return torch.stack(rows, dim=0)


def u_at_phys_time(problem, param, curve_idx, t_phys):
    xt = torch.as_tensor(param, dtype=torch.float64)
    problem.update_arclength_tables(xt)
    dc = problem.distance_controls_from_x(xt)[curve_idx]
    dist = problem.distance_from_time(dc, torch.tensor([float(t_phys)], dtype=torch.float64))
    L = problem.arclengths[curve_idx].to(dtype=dist.dtype, device=dist.device)
    u = arclength_to_u(L, dist.reshape(-1))
    return float(torch.clamp(u.reshape(-1)[0], 0.0, 1.0).item())


def build_controls_step(problem, param, last_ts, opt_horizon, tcfg, gridnp, starts, ends, goal_prev, goals, warm):
    xt = torch.as_tensor(param, dtype=torch.float64)
    problem.update_arclength_tables(xt)
    n = problem.num_curves
    nf = max(1, int(round(float(opt_horizon) / float(tcfg.u_seg))))
    ndc = [4 + 2 * (nf - 1)] * n
    chunks = []
    strides = [0]
    for i in range(n):
        cp_i = problem.control_curves_from_x(xt)[i]
        uu = u_at_phys_time(problem, param, i, last_ts)
        same = goal_prev[i] == goals[i]
        if warm and same:
            tail = compact_tail_from_u(cp_i, uu)
        else:
            p0t, p1t = leading_p01_after_phys_cut(cp_i, uu)
            p0v = p0t.detach().cpu().numpy()
            p1v = p1t.detach().cpu().numpy()
            waypoints = plan_path(gridnp, starts[i], ends[i], tcfg.wp_seg).astype(np.float64, copy=True)
            waypoints[0] = np.asarray(p0v, dtype=np.float64)
            waypoints[-1] = np.asarray(ends[i], dtype=np.float64)
            cp = []
            if len(waypoints) == 1:
                cp = [waypoints[0], waypoints[0], waypoints[0], waypoints[0]]
            else:
                cp.extend([p0v, p1v])
                for j in range(1, len(waypoints)):
                    p2 = waypoints[j] - 0.2 * (waypoints[j] - waypoints[j - 1])
                    p3 = waypoints[j]
                    cp.extend([p2, p3])
            tail = torch.as_tensor(np.asarray(cp, dtype=np.float64), dtype=torch.float64)
        chunks.append(tail)
        strides.append(strides[-1] + int(tail.shape[0]))
    return torch.cat(chunks, dim=0), tuple(strides), ndc


def pack_initial_opt_vector(
    controls,
    full_control_strides,
    num_distance_controls,
    walk_speed_min: float,
    walk_speed_max: float,
    duration: float,
) -> np.ndarray:
    """Flattened solver vector ``x0`` matching ``optimize`` / ``Test._split_x`` layout."""
    controls_t = torch.as_tensor(controls, dtype=torch.float64)
    fcs = tuple(int(x) for x in full_control_strides)
    _, free_controls, _ = init_opt_controls(controls_t, fcs)
    initial_distance_controls, _ = init_opt_distance_controls(
        list(num_distance_controls), walk_speed_min, walk_speed_max, duration
    )
    return np.concatenate(
        (
            free_controls.detach().cpu().numpy().reshape(-1),
            initial_distance_controls.numpy(),
        )
    ).astype(np.float64, copy=False)


def parse_attract_windows(
    raw,
    num_curves: int,
) -> list[tuple[tuple[int, ...], float, float | None]]:
    """Parse ``[[agent_ids], [t0, t1]], ...``. Times are **physical seconds** (any length).

    ``t1`` may be omitted / ``None`` / ``+inf`` in JSON → interpreted later as “open to
    end”. Intersection with ``[0, duration]`` happens only inside ``Test`` when evaluating.
    """

    if not raw:
        return []
    out: list[tuple[tuple[int, ...], float, float | None]] = []
    for ev in raw:
        try:
            agents, tr = ev[0], ev[1]
        except (IndexError, TypeError, ValueError):
            continue
        try:
            t0 = float(tr[0])
        except (IndexError, TypeError, ValueError):
            continue
        t1: float | None
        if len(tr) < 2 or tr[1] is None:
            t1 = None
        else:
            try:
                tv = float(tr[1])
            except (TypeError, ValueError):
                continue
            t1 = None if (math.isinf(tv) and tv > 0.0) else tv
        if t1 is not None and t1 <= t0 + 1e-12:
            continue
        try:
            aids = tuple(sorted({int(a) for a in agents}))
        except (TypeError, ValueError):
            continue
        aids = tuple(a for a in aids if 0 <= a < num_curves)
        if len(aids) < 2:
            continue
        out.append((aids, t0, t1))
    return out


def optimize(
    controls,
    full_control_strides,
    num_distance_controls,
    target,
    duration,
    walk_speed_min,
    walk_speed_max,
    cfg,
    sdf=None,
    attract_windows=None,
    outer_iters=3,
    **kw,
):
    controls_t = torch.as_tensor(controls, dtype=torch.float64)
    fcs = tuple(int(x) for x in full_control_strides)
    fixed_controls, free_controls, control_strides = init_opt_controls(controls_t, fcs)
    initial_distance_controls, distance_control_strides = init_opt_distance_controls(list(num_distance_controls), walk_speed_min, walk_speed_max, duration)
    x0 = np.concatenate(
        (free_controls.detach().cpu().numpy().reshape(-1), initial_distance_controls.numpy())
    ).astype(np.float64, copy=False)
    target_t = torch.as_tensor(target, dtype=torch.float64)
    attract_norm = parse_attract_windows(attract_windows, int(target_t.shape[0]))

    tw = float(cfg.weights[5])
    n_samples = int(cfg.bezier_eval_samples)
    t_samples = int(cfg.loss_fps)
    w_walk = 100.0
    ar_sp = 1000
    ws_sc = 50
    agent_r = float(cfg.agent_r)
    d_mutual = float(cfg.d_mutual)
    d_attract = float(cfg.d_attract)
    sh_beta = float(cfg.smooth_hinge_beta)
    w_col = float(cfg.weights[0])
    w_att = float(cfg.weights[4])
    # sol_opt = {
    #     "solver": "L-BFGS",
    #     "max_iterations": int(cfg.max_iter),
    #     "allow_out_of_iterations": True,
    #     "grad_norm_tol": 1e-4,
    # }
    # lin_opt = {}
    sol_opt =  {
                "solver": "Newton",
                "max_iterations": 300,
                "allow_out_of_iterations": True,
                "max_iterations": 10,
            }
    lin_opt = {"solver": "Eigen::SimplicialLDLT"}

    wall = {}
    if sdf is not None:
        wall = dict(
            sdf=sdf,
            d_wall=float(cfg.d_wall),
            wall_barrier_x0=float(cfg.wall_barrier_x0),
            wall_weight=float(cfg.wall_weight),
        )
    
    problem = Test(
        start=fixed_controls,
        target=target_t,
        control_strides=control_strides,
        distance_control_strides=distance_control_strides,
        target_weight=tw,
        walk_speed_min=walk_speed_min,
        walk_speed_max=walk_speed_max,
        walk_speed_weight=w_walk,
        walk_speed_sample_count=ws_sc,
        arc_length_num_samples=ar_sp,
        temporal_sample_count=t_samples,
        duration=duration,
        agent_r=agent_r,
        d_mutual=d_mutual,
        d_attract=d_attract,
        smooth_hinge_beta=sh_beta,
        collision_weight=w_col,
        attraction_weight=w_att,
        attract_windows=attract_norm,
        num_samples=n_samples,
        **wall,
        **kw,
    )
    x = x0
    result = None
    for _ in range(int(outer_iters)):
        problem.update_arclength_tables(x)
        x, result = polysolve.minimize(problem, x, sol_opt, lin_opt, log_level=polysolve.LogLevel.debug)
    
    xt = torch.as_tensor(x, dtype=torch.float64)
    problem.update_arclength_tables(xt)
    curves = problem.control_curves_from_x(xt)
    p2_last = torch.stack([c[-2] for c in curves]).detach().cpu().numpy()
    p3_last = torch.stack([c[-1] for c in curves]).detach().cpu().numpy()

    return problem, x, result, p2_last, p3_last


def plot(x):
    xt = torch.as_tensor(x, dtype=torch.float64)
    problem.update_arclength_tables(xt)

    optimized_curves = problem.control_curves_from_x(xt)
    distance_controls = problem.distance_controls_from_x(xt)
    time = torch.linspace(
        0.0,
        problem.duration,
        problem.temporal_sample_count,
        dtype=torch.float64,
    )

    plt.figure()
    plt.title("Curves")
    for curve_idx, optimized_controls in enumerate(optimized_curves):
        samples, expanded = evaluate_poly_bezier(
            optimized_controls,
            300,
            include_segments=True,
        )
        plt.plot(samples[:, 0], samples[:, 1], '-', label=f'Curve {curve_idx}')
        for segment in expanded:
            plt.plot(segment[:, 0], segment[:, 1], 'x--')

        distance_at_time = problem.distance_from_time(
            distance_controls[curve_idx],
            time,
        )
        u_at_time = arclength_to_u(problem.arclengths[curve_idx], distance_at_time)
        distance_samples = evaluate_poly_bezier_at(optimized_controls, u_at_time)
        plt.plot(
            distance_samples[:, 0],
            distance_samples[:, 1],
            'o',
            label=f'Distance samples {curve_idx}',
        )

    plt.gca().set_aspect("equal", adjustable="box")
    plt.legend()

    plt.figure()
    plt.title("Distance reparameterization")
    dense_time = torch.linspace(0.0, problem.duration, 200, dtype=torch.float64)
    for curve_idx, distance_control in enumerate(distance_controls):
        distance = problem.distance_from_time(distance_control, dense_time)
        distance_at_time = problem.distance_from_time(distance_control, time)
        plt.plot(dense_time, distance, '-', label=f'Curve {curve_idx}')
        plt.plot(time, distance_at_time, 'o')
    plt.plot(
        dense_time,
        problem.walk_speed_min * dense_time,
        'k--',
        alpha=0.4,
        label=f'{problem.walk_speed_min:g} unit/s',
    )
    if problem.walk_speed_max != problem.walk_speed_min:
        plt.plot(
            dense_time,
            problem.walk_speed_max * dense_time,
            'k--',
            alpha=0.4,
            label=f'{problem.walk_speed_max:g} unit/s',
        )
    plt.xlabel("Time")
    plt.ylabel("Arc length")
    plt.legend()
    plt.show()



if __name__ == "__main__":
    controls = torch.tensor(
        [
        [ 6.0000, 11.0000],
        [ 6.2000, 12.0000],
        [ 6.8000, 14.0000],
        [ 6.0000, 14.0000],
        [ 5.0000, 12.0000],
        [ 5.2000, 13.0000],
        [ 5.8000, 14.0000],
        [ 5.0000, 15.0000],
        [ 6.0000, 16.0000],
        [ 6.6000, 16.0000],
        [ 8.4000, 16.0000],
        [ 9.0000, 16.0000],
        [11.4000, 16.0000],
        [12.0000, 16.0000],
        [13.6000, 14.4000],
        [14.0000, 14.0000],
        [15.6000, 12.4000],
        [16.0000, 12.0000],
        [18.4000, 12.0000],
        [19.0000, 12.0000],
        [20.6000, 10.4000],
        [21.0000, 10.0000],
        [22.6000,  8.4000],
        [23.0000,  8.0000],
        [25.0000,  8.0000],
        [25.5000,  8.0000]
        ],
        dtype=torch.float64,
    )
    full_control_strides = (0, 4, 8, 26)

    num_distance_controls = [4, 4, 6]

    duration = 5.0
    walk_speed_min = 0.0
    walk_speed_max = 2.0


    fixed_controls, free_controls, control_strides = init_opt_controls(controls, full_control_strides)
    initial_distance_controls, distance_control_strides = init_opt_distance_controls(num_distance_controls, walk_speed_min, walk_speed_max, duration)


    x0 = np.concatenate(
        (
            free_controls.numpy().reshape(-1),
            initial_distance_controls.numpy(),
        )
    )

    problem = Test(
        start=fixed_controls,
        target=torch.tensor(
            [
                [25.5, 8.0],
                [25.5, 8.0],
                [25.5, 8.0]
            ],
            dtype=torch.float64,
        ),
        control_strides=control_strides,
        distance_control_strides=distance_control_strides,
        target_weight=10.0,
        walk_speed_min=walk_speed_min,
        walk_speed_max=walk_speed_max,
        walk_speed_weight=100.0,
        temporal_sample_count=40,
        duration=duration,
        agent_r=0.1,
        d_mutual=0.2,
        d_attract=4.0,
        smooth_hinge_beta=10.0,
        collision_weight=5.0,
        attraction_weight=1.0,
    )

    plot(x0)


    x = x0
    result = None
    for _ in range(3):
        problem.update_arclength_tables(x)
        x, result = polysolve.minimize(
            problem,
            x,
            {
                "solver": "Newton",
                # "solver": "L-BFGS",
                "max_iterations": 400,
                "allow_out_of_iterations": True,

            },
            {"solver": "Eigen::PardisoLDLT"},
            log_level=polysolve.LogLevel.debug,
        )

    print(x)
    print(result)

    plot(x)
