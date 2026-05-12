from __future__ import annotations
from random import random
from time import time
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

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


def split_cubic_bezier(control_points: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.as_tensor(t, dtype=control_points.dtype, device=control_points.device)
    p0, p1, p2, p3 = control_points.unbind(dim=0)

    p01 = (1.0 - t) * p0 + t * p1
    p12 = (1.0 - t) * p1 + t * p2
    p23 = (1.0 - t) * p2 + t * p3
    p012 = (1.0 - t) * p01 + t * p12
    p123 = (1.0 - t) * p12 + t * p23
    p0123 = (1.0 - t) * p012 + t * p123

    left = torch.stack((p0, p01, p012, p0123), dim=0)
    right = torch.stack((p0123, p123, p23, p3), dim=0)
    return left, right


def compact_controls_from_segments(segments: list[torch.Tensor]) -> torch.Tensor:
    assert len(segments) >= 1, "at least one segment is required"
    controls = [segments[0][0], segments[0][1], segments[0][2], segments[0][3]]
    for segment in segments[1:]:
        controls.extend((segment[2], segment[3]))
    return torch.stack(controls, dim=0)


def split_compact_poly_bezier(control_points: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    segments = poly_bezier_segments(control_points)
    num_segments = segments.shape[0]

    t = torch.as_tensor(t, dtype=control_points.dtype, device=control_points.device)
    t = torch.clamp(t.reshape(()), 0.0, 1.0)
    scaled = t * num_segments
    segment_idx = int(torch.clamp(scaled.floor().to(torch.long), max=num_segments - 1).item())
    local_t = scaled - torch.as_tensor(segment_idx, dtype=control_points.dtype, device=control_points.device)
    local_t = torch.where(t == 1, torch.ones_like(local_t), local_t)

    left_split, right_split = split_cubic_bezier(segments[segment_idx], local_t)
    left_segments = [segments[i] for i in range(segment_idx)] + [left_split]
    right_segments = [right_split] + [segments[i] for i in range(segment_idx + 1, num_segments)]

    return (
        compact_controls_from_segments(left_segments),
        compact_controls_from_segments(right_segments),
    )


def pack_control_curves(curves: list[torch.Tensor]) -> tuple[torch.Tensor, tuple[int, ...]]:
    control_strides = tuple(np.cumsum([0] + [curve.shape[0] for curve in curves]).tolist())
    return torch.cat(curves, dim=0), control_strides


def pack_distance_controls(distance_controls: list[torch.Tensor]) -> tuple[torch.Tensor, tuple[int, ...]]:
    distance_control_strides = tuple(
        np.cumsum([0] + [distance_control.numel() for distance_control in distance_controls]).tolist()
    )
    return torch.cat(distance_controls, dim=0), distance_control_strides


def advance_horizon(
    curves: list[torch.Tensor],
    distance_controls: list[torch.Tensor],
    advance_time: float,
    duration: float,
    walk_speed_min: float,
    walk_speed_max: float,
    *,
    arc_length_num_samples: int = 1000,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    assert advance_time > 0.0, "advance_time must be positive"
    # Allow `advance_time >= duration`: clamp tau into (0, 1] so the whole
    # current horizon is consumed (old_* == full curve, new_* degenerate at
    # the endpoint). Downstream lookups (evaluate_*, evaluate_table,
    # split_compact_poly_bezier) already clamp t/u into their valid ranges.
    tau = min(advance_time / duration, 1.0)
    average_speed = (walk_speed_min + walk_speed_max) / 2.0

    old_curves = []
    new_curves = []
    old_distance_controls = []
    new_distance_controls = []
    for curve, distance_control in zip(curves, distance_controls):
        lengths = arclength_table(curve, arc_length_num_samples)
        walked_distance = evaluate_distance(
            distance_control,
            torch.tensor(tau, dtype=distance_control.dtype, device=distance_control.device),
        )
        split_u = arclength_to_u(lengths, walked_distance)
        old_curve, new_curve = split_compact_poly_bezier(curve, split_u)

        old_distance_control, split_distance_control = split_compact_poly_bezier(
            distance_control,
            torch.tensor(tau, dtype=distance_control.dtype, device=distance_control.device),
        )
        new_distance_control = uniform_distance_controls(
            distance_control.numel(),
            average_speed * duration,
            dtype=distance_control.dtype,
            device=distance_control.device,
        )
        new_distance_control[1] = new_distance_control[0] + (
            split_distance_control[1] - split_distance_control[0]
        )

        old_curves.append(old_curve)
        new_curves.append(new_curve)
        old_distance_controls.append(old_distance_control)
        new_distance_controls.append(new_distance_control)

    return old_curves, new_curves, old_distance_controls, new_distance_controls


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

    # Mask the denominator BEFORE the division. `torch.where(cond, a/b, 0)`
    # still evaluates `a/b` for all entries during forward, and even though
    # `where` discards values where `b == 0`, autograd then sees `1/b^2 = inf`
    # in the masked branch and `where`'s grad becomes `0 * inf = NaN`. Using a
    # safe denominator first dodges the trap entirely.
    denom = torch.where(x1 > x0, x1 - x0, torch.ones_like(x1))
    alpha = torch.where(x1 > x0, (x - x0) / denom, torch.zeros_like(x))
    return (y0 + alpha * (y1 - y0)).reshape(output_shape)


def squared_polyline_length(points: torch.Tensor) -> torch.Tensor:
    edges = points[1:] - points[:-1]
    return edges.square().sum()


def evaluate_at_time(
    control_points: torch.Tensor,
    distance_control: torch.Tensor,
    time: torch.Tensor,
    duration: float,
    *,
    arc_length_num_samples: int = 1000,
) -> torch.Tensor:
    lengths = arclength_table(control_points, arc_length_num_samples)
    distance = evaluate_distance(distance_control, time / duration)
    u = arclength_to_u(lengths, distance)
    return evaluate_poly_bezier_at(control_points, u)


def time_samples(duration: float, dt: float) -> torch.Tensor:
    assert duration >= 0.0, "duration must be non-negative"
    assert dt > 0.0, "dt must be positive"
    sample_count = max(2, int(np.floor(duration / dt)) + 1)
    samples = torch.arange(sample_count, dtype=torch.float64) * dt
    if samples[-1] < duration:
        samples = torch.cat((samples, torch.tensor([duration], dtype=torch.float64)))
    else:
        samples[-1] = duration
    return samples


def local_time_samples(global_start: float, duration: float, dt: float) -> torch.Tensor:
    assert duration >= 0.0, "duration must be non-negative"
    assert dt > 0.0, "dt must be positive"
    global_end = global_start + duration
    first_sample = np.ceil(global_start / dt) * dt
    if first_sample > global_end:
        return torch.empty(0, dtype=torch.float64)

    global_samples = torch.arange(
        first_sample,
        global_end + 0.5 * dt,
        dt,
        dtype=torch.float64,
    )
    global_samples = global_samples[global_samples <= global_end + 1e-12]
    return global_samples - global_start


def history_color(curve_idx: int, history_idx: int):
    base = np.array(mcolors.to_rgb(f"C{curve_idx}"))
    mix = 0.25 if history_idx % 2 == 0 else 0.55
    return tuple((1.0 - mix) * base + mix * np.ones(3))


class Test(polysolve.Problem):
    def __init__(
        self,
        start,
        target,
        control_strides,
        distance_control_strides,
        weight_for_length: float,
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
        attract: list = [],
        record_component_grad_norms: bool = True,

        sdf: torch.Tensor | np.ndarray | None = None,
        d_wall: float = 0.1,
        wall_barrier_x0: float = 0.01,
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
                collision and attraction penalties.
        """

        super().__init__()
        
        self.sdf = torch.as_tensor(sdf, dtype=torch.float64)
        self.d_wall = float(d_wall)
        self.wall_barrier_x0 = float(wall_barrier_x0)
        self.wall_weight = float(wall_weight)
        self.sdf_world_size = float(sdf_world_size)

        self.fixed_controls = torch.as_tensor(start, dtype=torch.float64)
        if self.fixed_controls.ndim == 2:
            self.fixed_controls = self.fixed_controls[:, None, :]
        self.target = torch.as_tensor(target, dtype=torch.float64)

        self.grads = []
        self.loss = []


        self.weight_for_length_global = weight_for_length

        assert self.fixed_controls.ndim == 3 and self.fixed_controls.shape[2] == 2, "start must have shape (num_curves, 2) or (num_curves, k, 2)"
        assert self.target.ndim == 2 and self.target.shape[1] == 2, "target must have shape (num_curves, 2)"
        assert self.fixed_controls.shape[0] == self.target.shape[0], "start and target must contain the same number of curves"

        self.num_curves = self.fixed_controls.shape[0]
        self.num_fixed_controls = self.fixed_controls.shape[1]
        assert self.num_curves >= 2, "Test expects at least two curves"

        self.weight_for_length = torch.ones((self.num_curves,1), dtype=self.fixed_controls.dtype, device=self.fixed_controls.device)*self.weight_for_length_global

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
        self.record_component_grad_norms = bool(record_component_grad_norms)
        self.distance_sample_t = None
        self.arclengths = None
        self.attract = attract
        self.loss_history: dict[str, list[float]] = {
            "total": [],
            "length": [],
            "target": [],
            "walk_speed": [],
            "collision": [],
            "attraction": [],
            "wall": [],
            "grad_norm": [],
            "grad_norm_curve": [],
            "grad_norm_distance": [],
        }
        for _name in ("length", "target", "walk_speed", "collision", "attraction", "wall"):
            self.loss_history[f"grad_norm_curve_{_name}"] = []
            self.loss_history[f"grad_norm_distance_{_name}"] = []

        # assert self.walk_speed_min >= -0.1, "walk_speed_min must be >= -0.1"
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
            for cidx, control_points in enumerate(curves):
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

                square_norm = torch.linalg.vector_norm(control_points[-1] - control_points[0])**2
                self.weight_for_length[cidx] = self.weight_for_length_global/ max(square_norm, 1e-5)
                # self.weight_for_length[cidx] = self.weight_for_length_global/ max(self.arclengths[-1][-1]**2, 1e-5)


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
        distances_at_time = [
            self.distance_from_time(distance_control, time)
            for distance_control in distance_controls
        ]

        for curve_idx, control_points in enumerate(curves):
            lengths = self.arclengths[curve_idx].to(dtype=x.dtype, device=x.device)
            u_at_time = arclength_to_u(lengths, distances_at_time[curve_idx])

            positions.append(evaluate_poly_bezier_at(control_points, u_at_time))

        return torch.stack(positions, dim=1)

    def temporal_positions_from_x2(self, x: torch.Tensor, alist,t0,t1) -> torch.Tensor:
        """Sample curve positions at shared normalized temporal samples.

        Returns a tensor with shape ``(temporal_sample_count, num_curves, 2)``.
        Each 1D cubic maps elapsed time to physical distance along its curve.
        """

        x = torch.as_tensor(x, dtype=torch.float64) if not torch.is_tensor(x) else x
        assert self.arclengths is not None, "call update_arclength_tables before evaluating"

        curves = self.control_curves_from_x(x)
        distance_controls = self.distance_controls_from_x(x)
        time = torch.linspace(
            t0,
            t1,
            self.temporal_sample_count,
            dtype=x.dtype,
            device=x.device,
        )

        positions = []
        distances_at_time = [
            self.distance_from_time(distance_control, time)
            for distance_control in distance_controls
        ]

        for curve_idx, control_points in enumerate(curves):
            if curve_idx not in alist:
                continue
            lengths = self.arclengths[curve_idx].to(dtype=x.dtype, device=x.device)
            u_at_time = arclength_to_u(lengths, distances_at_time[curve_idx])

            positions.append(evaluate_poly_bezier_at(control_points, u_at_time))

        return torch.stack(positions, dim=1)

    def _temporal_pairwise_d2(self, pos_tn: torch.Tensor) -> torch.Tensor:
        i_idx, j_idx = torch.triu_indices(
            pos_tn.shape[1],
            pos_tn.shape[1],
            offset=1,
            device=pos_tn.device,
        )
        return (pos_tn[:, i_idx] - pos_tn[:, j_idx]).square().sum(dim=-1) + 1e-8

    def _collision_loss(self, d2: torch.Tensor) -> torch.Tensor:
        thres = self.d_mutual + 2.0 * self.agent_r
        b = self.smooth_hinge_beta
        deficit = F.softplus(b * (thres**2 - d2)) / b
        return deficit.sum() # / d2.shape[0]

    def d_triu_sq(self, pos_tn):
        """returns Upper-triangular pairwise squared distances, shape (T, N, N)."""

        N = pos_tn.shape[1]
        tri_mask = torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)
        diff = pos_tn.unsqueeze(2) - pos_tn.unsqueeze(1)  # (T, N, N, 2)
        d_sq = torch.sum(diff**2, dim=-1)
        m = tri_mask.unsqueeze(0).to(dtype=d_sq.dtype)
        return d_sq * m

    def _attraction_loss(self, pos_tn: torch.Tensor) -> torch.Tensor:
        zero = pos_tn.sum() * 0.0
        d_sq = self.d_triu_sq(pos_tn)
        thres = self.d_attract + 2 * self.agent_r
        b = self.smooth_hinge_beta
        excess = F.softplus(b * (d_sq - thres**2)) / b
        return zero + excess.sum() # / pos_tn.shape[0]
        # if d2.numel() == 0:
        #     return d2.sum()
        # thres = self.d_attract + 2.0 * self.agent_r
        # b = self.smooth_hinge_beta
        # excess = F.softplus(b * (d2 - thres**2)) / b
        # return excess.sum() # / d2.shape[0]

    def _temporal_interaction_energy(self, x: torch.Tensor) -> torch.Tensor:
        if self.collision_weight == 0.0 and self.attraction_weight == 0.0:
            return x.new_zeros(())

        energy = x.new_zeros(())
        if self.collision_weight != 0.0:
            pos_tn = self.temporal_positions_from_x(x)
            d2 = self._temporal_pairwise_d2(pos_tn)
            energy = energy + self.collision_weight * self._collision_loss(d2)
        
        att_energy=x.new_zeros(())
        if self.attraction_weight != 0.0:
            for att in self.attract:
                alist,(t0,t1)=att
                pos_tn = self.temporal_positions_from_x2(x, alist, t0,t1)
                # d2 = self._temporal_pairwise_d2(pos_tn)
                e = self._attraction_loss(pos_tn)
                att_energy = att_energy + e
            energy = energy + self.attraction_weight * att_energy
        return energy

    def _eval(self, x):
        curves = self.control_curves_from_x(x)
        targets = self.target.to(dtype=x.dtype, device=x.device)

        energy = x.new_zeros(())
        for curve_idx, control_points in enumerate(curves):
            samples = evaluate_poly_bezier(control_points, self.num_samples)
            length = squared_polyline_length(samples) * self.weight_for_length[curve_idx]

            target_en = (
                self._target_weight_for_curve(curve_idx, x)
                * (control_points[-1, :] - targets[curve_idx]).square().sum()
            ) * self.target_weight

            # wall collision
            d = sdf_interpolation_torch(self.sdf, samples, world_size=self.sdf_world_size)
            wall_energy = self.wall_weight * clog(d - self.d_wall, x0=self.wall_barrier_x0).mean()
            # clog(d - self.d0, x0=self.wall_barrier_x0).mean()   

            energy = energy + length  + target_en + wall_energy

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
        # return hess.detach().cpu().numpy()

    def max_step_size(self, x0, x1):
        p0 = torch.as_tensor(x0, dtype=torch.float64)
        p1 = torch.as_tensor(x1, dtype=torch.float64)

        def _samples(p):
            return torch.cat(
                [evaluate_poly_bezier(c, self.num_samples) for c in self.control_curves_from_x(p)],
                dim=0,
            )

        s0 = _samples(p0)
        num_checks = 5
        num_iters = 20
        alpha = 1.0

        with torch.no_grad():
            for _ in range(num_iters):
                s = _samples(alpha * p1 + (1 - alpha) * p0)
                hit = False
                for t in range(1, num_checks + 1):
                    w = t / num_checks
                    xt = w * s0 + (1 - w) * s
                    d = sdf_interpolation_torch(self.sdf, xt, world_size=self.sdf_world_size)
                    if torch.any(d <= 1e-5):
                        hit = True
                        alpha /= 2
                        break
                if not hit:
                    return alpha
        # Do not return exact zero: polysolve's CCD line search stalls if every
        # blend still clips the SDF gate; a tiny step keeps it alive (clog is
        # the actual wall penalty).
        return max(float(alpha), 1e-10)
        
    LOSS_TERMS = ("length", "target", "walk_speed", "collision", "attraction", "wall")

    def _eval_terms(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Mirror ``_eval`` but also return each scalar term (differentiable)."""
        curves = self.control_curves_from_x(x)
        targets = self.target.to(dtype=x.dtype, device=x.device)

        length_e = x.new_zeros(())
        target_e = x.new_zeros(())
        wall_e = x.new_zeros(())
        for curve_idx, control_points in enumerate(curves):
            samples = evaluate_poly_bezier(control_points, self.num_samples)
            length_e = length_e + squared_polyline_length(samples) * self.weight_for_length[curve_idx]
            target_e = target_e + (
                self._target_weight_for_curve(curve_idx, x)
                * (control_points[-1, :] - targets[curve_idx]).square().sum()
            )
            d = sdf_interpolation_torch(self.sdf, samples, world_size=self.sdf_world_size)
            wall_e = wall_e + self.wall_weight * clog(d - self.d_wall, x0=self.wall_barrier_x0).mean()
        walk_e = self._walk_speed_energy(x)

        pos_tn = self.temporal_positions_from_x(x)
        # Must depend on ``x`` for ``autograd.grad`` in ``post_step`` (not a leaf).
        z = x[:1].sum() * 0.0
        coll_e = (
            self.collision_weight * self._collision_loss(self._temporal_pairwise_d2(pos_tn))
            if self.collision_weight != 0.0 else z
        )
        if self.attraction_weight != 0.0 and len(self.attract) > 0:
            attr_acc = x.new_zeros(())
            for att in self.attract:
                alist, (t0, t1) = att
                pos_att = self.temporal_positions_from_x2(x, alist, t0, t1)
                attr_acc = attr_acc + self._attraction_loss(pos_att)
            attr_e = self.attraction_weight * attr_acc
        else:
            attr_e = z

        terms = {
            "length": length_e,
            "target": target_e,
            "walk_speed": walk_e,
            "collision": coll_e,
            "attraction": attr_e,
            "wall": wall_e,
        }
        return length_e + target_e + walk_e + coll_e + attr_e + wall_e, terms

    def post_step(self, iter_num, solver_info, x, grad):
        split = 2 * self.control_strides[-1]

        if self.record_component_grad_norms:
            xt = torch.as_tensor(x, dtype=torch.float64).reshape(-1).clone().detach().requires_grad_(True)
            total, terms = self._eval_terms(xt)
        else:
            with torch.no_grad():
                xt = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
                total, terms = self._eval_terms(xt)

        self.loss_history["total"].append(float(total.item()))
        for name in self.LOSS_TERMS:
            self.loss_history[name].append(float(terms[name].item()))

        g_full = np.asarray(grad, dtype=np.float64).reshape(-1)
        self.loss_history["grad_norm"].append(float(np.linalg.norm(g_full)))
        self.loss_history["grad_norm_curve"].append(float(np.linalg.norm(g_full[:split])))
        self.loss_history["grad_norm_distance"].append(float(np.linalg.norm(g_full[split:])))

        if self.record_component_grad_norms:
            for i, name in enumerate(self.LOSS_TERMS):
                L = terms[name]
                try:
                    if not L.requires_grad:
                        g = None
                    else:
                        (g,) = torch.autograd.grad(
                            L,
                            xt,
                            retain_graph=(i < len(self.LOSS_TERMS) - 1),
                            allow_unused=True,
                        )
                except RuntimeError:
                    g = None
                if g is None:
                    gc = gd = 0.0
                else:
                    gc = float(g[:split].norm().item())
                    gd = float(g[split:].norm().item())
                self.loss_history[f"grad_norm_curve_{name}"].append(gc)
                self.loss_history[f"grad_norm_distance_{name}"].append(gd)
        else:
            for name in self.LOSS_TERMS:
                self.loss_history[f"grad_norm_curve_{name}"].append(0.0)
                self.loss_history[f"grad_norm_distance_{name}"].append(0.0)


def plot(
    curves: list[torch.Tensor],
    distance_controls: list[torch.Tensor],
    *,
    duration: float,
    walk_speed_min: float,
    walk_speed_max: float,
    temporal_sample_dt: float,
    arc_length_num_samples: int = 1000,
    history_curves: list[list[torch.Tensor]] | None = None,
    history_distance_controls: list[list[torch.Tensor]] | None = None,
    history_durations: list[float] | None = None,
    show=True,
    save_path=None
):
    history_curves = [] if history_curves is None else history_curves
    history_distance_controls = [] if history_distance_controls is None else history_distance_controls
    history_durations = [] if history_durations is None else history_durations
    assert len(history_curves) == len(history_distance_controls) == len(history_durations)

    history_start_times = np.cumsum([0.0] + history_durations[:-1]).tolist()
    current_start_time = sum(history_durations)
    time = local_time_samples(current_start_time, duration, temporal_sample_dt)

    plt.figure()
    plt.title("Curves")
    for history_idx, (history_curve_set, history_distance_set, history_duration, history_start_time) in enumerate(
        zip(history_curves, history_distance_controls, history_durations, history_start_times)
    ):
        history_time = local_time_samples(
            history_start_time,
            history_duration,
            temporal_sample_dt,
        )
        for curve_idx, history_controls in enumerate(history_curve_set):
            if history_controls.shape[0] < 4:
                continue
            color = history_color(curve_idx, history_idx)
            samples = evaluate_poly_bezier(history_controls, 300)
            plt.plot(
                samples[:, 0],
                samples[:, 1],
                "-",
                color=color,
                alpha=0.75,
                label=f"History {curve_idx}" if history_idx == 0 else None,
            )
            if history_time.numel() == 0:
                continue
            distance_samples = evaluate_at_time(
                history_controls,
                history_distance_set[curve_idx],
                history_time,
                duration=history_duration,
                arc_length_num_samples=arc_length_num_samples,
            )
            plt.plot(distance_samples[:, 0], distance_samples[:, 1], "o", color=color, alpha=0.75)

    for curve_idx, optimized_controls in enumerate(curves):
        color = f"C{curve_idx}"
        samples, expanded = evaluate_poly_bezier(
            optimized_controls,
            300,
            include_segments=True,
        )
        plt.plot(samples[:, 0], samples[:, 1], '--', color=color, label=f'Current {curve_idx}')
        for segment in expanded:
            plt.plot(segment[:, 0], segment[:, 1], 'x:', color=color, alpha=0.7)

        distance_samples = evaluate_at_time(
            optimized_controls,
            distance_controls[curve_idx],
            time,
            duration=duration,
            arc_length_num_samples=arc_length_num_samples,
        )
        plt.plot(
            distance_samples[:, 0],
            distance_samples[:, 1],
            '*',
            color=color,
            label=f'Current samples {curve_idx}',
        )

    plt.gca().set_aspect("equal", adjustable="box")
    plt.legend()

    plt.figure()
    plt.title("Distance reparameterization")
    dense_time = torch.linspace(0.0, duration, 200, dtype=torch.float64)
    distance_offsets = [0.0 for _ in curves]
    for history_idx, (history_curve_set, history_distance_set, history_duration, history_start_time) in enumerate(
        zip(history_curves, history_distance_controls, history_durations, history_start_times)
    ):
        history_dense_time = torch.linspace(0.0, history_duration, 200, dtype=torch.float64)
        history_time = local_time_samples(
            history_start_time,
            history_duration,
            temporal_sample_dt,
        )
        for curve_idx, distance_control in enumerate(history_distance_set):
            color = history_color(curve_idx, history_idx)
            distance = evaluate_distance(distance_control, history_dense_time / history_duration)
            distance_at_time = evaluate_distance(distance_control, history_time / history_duration)
            plt.plot(
                history_start_time + history_dense_time,
                distance_offsets[curve_idx] + distance,
                "-",
                color=color,
                alpha=0.75,
            )
            plt.plot(
                history_start_time + history_time,
                distance_offsets[curve_idx] + distance_at_time,
                "o",
                color=color,
                alpha=0.75,
            )
            distance_offsets[curve_idx] += float(distance[-1])

    for curve_idx, distance_control in enumerate(distance_controls):
        color = f"C{curve_idx}"
        distance = evaluate_distance(distance_control, dense_time / duration)
        distance_at_time = evaluate_distance(distance_control, time / duration)
        plt.plot(
            current_start_time + dense_time,
            distance_offsets[curve_idx] + distance,
            '--',
            color=color,
            label=f'Current {curve_idx}',
        )
        plt.plot(
            current_start_time + time,
            distance_offsets[curve_idx] + distance_at_time,
            '*',
            color=color,
        )
    reference_time = torch.linspace(0.0, current_start_time + duration, 200, dtype=torch.float64)
    plt.plot(
        reference_time,
        walk_speed_min * reference_time,
        'k--',
        alpha=0.4,
        label=f'{walk_speed_min:g} unit/s',
    )
    if walk_speed_max != walk_speed_min:
        plt.plot(
            reference_time,
            walk_speed_max * reference_time,
            'k--',
            alpha=0.4,
            label=f'{walk_speed_max:g} unit/s',
        )
    plt.xlabel("Time")
    plt.ylabel("Arc length")
    plt.legend()
    if save_path is not None:
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
    if show:
        plt.show()


def opt_one(
    controls,
    full_control_strides,
    targets,
    initial_distance_controls,
    distance_control_strides,
    duration,
    walk_speed_min,
    walk_speed_max,
    attract,
    sdf,
    target_weight,
    walk_speed_weight,
    temporal_sample_count,
    agent_r,
    d_mutual,
    d_attract,
    smooth_hinge_beta,
    collision_weight,
    attraction_weight,
    d_wall,
    wall_barrier_x0,
    wall_weight,
    length_weight
):
    # attact: [[1,2],[t0,t1]]
    fixed_controls, free_controls, control_strides = init_opt_controls(controls, full_control_strides)

    x0 = np.concatenate(
        (
            free_controls.numpy().reshape(-1),
            initial_distance_controls.numpy(),
        )
    )

    print(
        f"[opt_one] duration={duration} walk_speed=[{walk_speed_min},{walk_speed_max}] "
        f"target_w={target_weight} walk_w={walk_speed_weight} "
        f"T_samples={temporal_sample_count} agent_r={agent_r} "
        f"d_mutual={d_mutual} d_attract={d_attract} beta={smooth_hinge_beta} "
        f"coll_w={collision_weight} attr_w={attraction_weight} "
        f"d_wall={d_wall} wall_x0={wall_barrier_x0} wall_w={wall_weight} "
        f"sdf={'None' if sdf is None else getattr(sdf, 'shape', type(sdf).__name__)} "
        f"attract={attract}"
    )
    problem = Test(
        start=fixed_controls,
        target=targets,
        control_strides=control_strides,
        weight_for_length=length_weight,
        distance_control_strides=distance_control_strides,
        walk_speed_min=walk_speed_min,
        walk_speed_max=walk_speed_max,
        duration=duration,
        attract=attract,
        target_weight=target_weight,
        walk_speed_weight=walk_speed_weight,
        temporal_sample_count=temporal_sample_count,
        agent_r=agent_r,
        d_mutual=d_mutual,
        d_attract=d_attract,
        smooth_hinge_beta=smooth_hinge_beta,
        collision_weight=collision_weight,
        attraction_weight=attraction_weight,
        sdf=sdf,
        d_wall=d_wall,
        wall_barrier_x0=wall_barrier_x0,
        wall_weight=wall_weight,
    )

    x = x0
    result = None
    start = time()
    max_range = 5
    for it in range(max_range):
        problem.update_arclength_tables(x)
        
        x_before = np.copy(x)
        try:
            x, result = polysolve.minimize(
                problem,
                x,
                {
                    "solver": "Newton",
                    # "solver": "DenseNewton",
                    # "solver": "L-BFGS",
                    "max_iterations": 5 if it < max_range - 1 else 100,
                    "allow_out_of_iterations": True,

                },
                {"solver": "Eigen::SimplicialLDLT"},
                # {"solver": "Eigen::PartialPivLU"},
                log_level=polysolve.LogLevel.debug,
            )
        except RuntimeError as e:
            # polysolve aborts (e.g. NaN/Inf gradient) instead of returning a flag.
            msg = str(e).lower()
            if "nan" in msg or "inf" in msg:
                print(
                    f"[test2.opt_one] polysolve stopped ({e!r}); "
                    f"keeping pre-step x (outer iter {it})."
                )
                x = x_before
                break
            raise
        print(result)
    end = time()
    print(f"Optimization took {end - start:.2f} seconds")

    xt = torch.as_tensor(x, dtype=torch.float64)
    optimized_curves = problem.control_curves_from_x(xt)
    optimized_distance_controls = problem.distance_controls_from_x(xt)

    return optimized_curves, optimized_distance_controls, result, problem


def plot_loss_curves(
    problem: "Test",
    *,
    save_path: str | None = None,
    show: bool = True,
    log_y: bool = True,
):
    """Plot ``problem.loss_history`` collected via the ``post_step`` hook.

    Top row : ``total`` + per-term losses (one line per ``Test.LOSS_TERMS``)
              plus the total ``grad_norm``.
    Grid    : one subplot per loss term in ``Test.LOSS_TERMS`` plus an
              ``overall`` panel; each subplot draws two lines:
              ``‖∇L_k‖`` over the curve (xy / geometry) block vs over the
              distance (u / walk-speed) block.
    """
    h = problem.loss_history
    if not h["total"]:
        return None

    terms = Test.LOSS_TERMS
    panels = list(terms) + ["overall"]
    n_cols = 3
    n_rows_grid = -(-len(panels) // n_cols)  # ceil

    fig = plt.figure(figsize=(4 * n_cols, 3.0 + 2.4 * n_rows_grid))
    gs = fig.add_gridspec(
        1 + n_rows_grid,
        n_cols,
        height_ratios=[1.6] + [1.0] * n_rows_grid,
    )

    ax_loss = fig.add_subplot(gs[0, :])
    for key in ("total",) + terms:
        ax_loss.plot(h[key], label=key, linewidth=2.0 if key == "total" else 1.25)
    ax_loss.plot(h["grad_norm"], label="grad_norm", color="k", linestyle="--", linewidth=1.0)
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("opt_one loss history")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8, ncol=3)
    if log_y:
        ax_loss.set_yscale("symlog", linthresh=1e-3)

    for i, name in enumerate(panels):
        r = 1 + i // n_cols
        c = i % n_cols
        ax = fig.add_subplot(gs[r, c])
        if name == "overall":
            gc_key, gd_key = "grad_norm_curve", "grad_norm_distance"
        else:
            gc_key, gd_key = f"grad_norm_curve_{name}", f"grad_norm_distance_{name}"
        ax.plot(h[gc_key], color="C0", linestyle="-",  linewidth=1.6, label="curve (xy)")
        ax.plot(h[gd_key], color="C1", linestyle="--", linewidth=1.6, label="distance (u)")
        ax.set_title(name)
        ax.set_ylabel("‖grad‖")
        ax.set_xlabel("Newton step")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
        if log_y:
            ax.set_yscale("symlog", linthresh=1e-8)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=100, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


if __name__ == "__main__":
    duration = 10.0
    walk_speed_min = -0.1
    walk_speed_max = 2.1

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
    initial_distance_controls, distance_control_strides = init_opt_distance_controls(num_distance_controls, walk_speed_min, walk_speed_max, duration)
    # print(initial_distance_controls)
    # print(distance_control_strides)
    targets = torch.tensor(
        [
            [25.5, 8.0],
            [25.5, 8.0],
            [25.5, 8.0]
        ],
        dtype=torch.float64,
    )


    t = 0.0
    old_control_points = []
    old_distance_control_points = []
    old_durations = []
    for i in range(10):
        optimized_curves, optimized_distance_controls, result, problem = opt_one(
            controls,
            full_control_strides,
            targets,
            initial_distance_controls,
            distance_control_strides,
            duration,
            walk_speed_min,
            walk_speed_max,
            []
        )
        advance_time = 9.0 #0.1 + random() * (duration - 0.2)
        old_curves, new_curves, old_distances, new_distances = advance_horizon(
            optimized_curves,
            optimized_distance_controls,
            advance_time,
            duration,
            walk_speed_min,
            walk_speed_max,
        )
        # print(new_curves)
        # print(new_distances)
        plot(
            new_curves,
            new_distances,
            duration=duration,
            walk_speed_min=walk_speed_min,
            walk_speed_max=walk_speed_max,
            temporal_sample_dt=0.5,
            history_curves=old_control_points + [old_curves],
            history_distance_controls=old_distance_control_points + [old_distances],
            history_durations=old_durations + [advance_time],
        )
        old_control_points.append(old_curves)
        old_distance_control_points.append(old_distances)
        old_durations.append(advance_time)

        controls, full_control_strides = pack_control_curves(new_curves)
        initial_distance_controls, distance_control_strides = pack_distance_controls(new_distances)
        t += advance_time
        print(f"advanced to t={t:.3f}")
