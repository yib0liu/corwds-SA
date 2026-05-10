from __future__ import annotations

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

import numpy as np
import scipy.sparse
import polysolve


def _validate_compact_c1_control_count(n: int) -> None:
    if n < 4:
        raise ValueError("at least 4 control points are required")
    if (n - 4) % 2 != 0:
        raise ValueError("expected 4 + 2*k control points for compact C1 cubics")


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


def evaluate_poly_bezier_arc_length(
    control_points: torch.Tensor,
    t: torch.Tensor,
    num_samples: int,
    *,
    include_segments: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Evaluate a compact C1 poly-Bezier with normalized arc-length values.

    ``t=0`` is the start of the full poly-Bezier and ``t=1`` is the end. The
    arc-length map is approximated by sampling the curve uniformly, inserting
    exact segment boundaries, measuring the cumulative polyline length, and
    linearly interpolating inside that table.
    """

    if num_samples < 2:
        raise ValueError("num_samples must be at least 2")

    segments = poly_bezier_segments(control_points)
    num_segments = segments.shape[0]
    sample_u = torch.linspace(
        0.0,
        1.0,
        num_samples,
        dtype=control_points.dtype,
        device=control_points.device,
    )
    segment_boundaries = torch.linspace(
        0.0,
        1.0,
        num_segments + 1,
        dtype=control_points.dtype,
        device=control_points.device,
    )
    sample_u = torch.unique(torch.cat((sample_u, segment_boundaries)), sorted=True)
    sample_points = evaluate_poly_bezier_at(control_points, sample_u)
    edge_lengths = torch.linalg.norm(sample_points[1:] - sample_points[:-1], dim=1)
    cumulative_lengths = torch.cat(
        (edge_lengths.new_zeros(1), edge_lengths.cumsum(dim=0)),
        dim=0,
    )
    keep = torch.cat(
        (
            torch.ones(1, dtype=torch.bool, device=control_points.device),
            cumulative_lengths[1:] > cumulative_lengths[:-1],
        ),
        dim=0,
    )
    sample_u = sample_u[keep]
    cumulative_lengths = cumulative_lengths[keep]

    t = torch.as_tensor(
        t,
        dtype=control_points.dtype,
        device=control_points.device,
    )
    output_shape = t.shape
    if cumulative_lengths.numel() == 1 or cumulative_lengths[-1] <= 0.0:
        return evaluate_poly_bezier_at(
            control_points,
            torch.zeros_like(t),
            include_segments=include_segments,
        )

    target_lengths = torch.clamp(t.reshape(-1), 0.0, 1.0) * cumulative_lengths[-1]

    upper = torch.searchsorted(cumulative_lengths, target_lengths, right=False)
    upper = torch.clamp(upper, min=1, max=sample_u.numel() - 1)
    lower = upper - 1

    length0 = cumulative_lengths[lower]
    length1 = cumulative_lengths[upper]
    u0 = sample_u[lower]
    u1 = sample_u[upper]
    alpha = torch.where(
        length1 > length0,
        (target_lengths - length0) / (length1 - length0),
        torch.zeros_like(target_lengths),
    )
    arc_length_u = (u0 + alpha * (u1 - u0)).reshape(output_shape)

    return evaluate_poly_bezier_at(
        control_points,
        arc_length_u,
        include_segments=include_segments,
    )


def evaluate_bezier_1d(control_values: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Evaluate a 1D Bezier with arbitrary degree at normalized values."""

    control_values = control_values.reshape(-1)
    t = torch.as_tensor(
        t,
        dtype=control_values.dtype,
        device=control_values.device,
    )
    output_shape = t.shape
    t = torch.clamp(t.reshape(-1), 0.0, 1.0)

    degree = control_values.numel() - 1
    if degree == 0:
        return control_values[0].expand(output_shape)

    i = torch.arange(
        degree + 1,
        dtype=control_values.dtype,
        device=control_values.device,
    )
    log_binomial = (
        torch.lgamma(torch.tensor(degree + 1.0, dtype=control_values.dtype, device=control_values.device))
        - torch.lgamma(i + 1.0)
        - torch.lgamma(degree - i + 1.0)
    )
    basis = (
        torch.exp(log_binomial).unsqueeze(0)
        * (1.0 - t).unsqueeze(1).pow(degree - i)
        * t.unsqueeze(1).pow(i)
    )
    return (basis @ control_values).reshape(output_shape)


def evaluate_speed_bezier(raw_speed_controls: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return F.softplus(evaluate_bezier_1d(raw_speed_controls, t))


def inverse_softplus(x: torch.Tensor | float) -> torch.Tensor:
    x = torch.as_tensor(x, dtype=torch.float64)
    return x + torch.log(-torch.expm1(-x))


def approximate_poly_bezier_length(
    control_points: torch.Tensor,
    num_samples: int,
) -> torch.Tensor:
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2")

    points = evaluate_poly_bezier(control_points, num_samples)
    return torch.linalg.norm(points[1:] - points[:-1], dim=1).sum()


def squared_polyline_length(points: torch.Tensor) -> torch.Tensor:
    """Squared polyline length energy for sampled curve points.

    This uses the common smooth discrete energy ``sum_i ||p[i + 1] - p[i]||^2``.
    """
    edges = points[1:] - points[:-1]
    return edges.square().sum()


class Test(polysolve.Problem):
    def __init__(
        self,
        start,
        target,
        control_strides=None,
        speed_control_strides=None,
        num_samples: int = 300,
        target_weight: float | list[float] | tuple[float, ...] | torch.Tensor = 1.0,
        speed_min: float = 0.1,
        speed_max: float = 10.0,
        speed_min_weight: float = 1.0,
        speed_max_weight: float = 1.0,
        speed_sample_count: int = 50,
        arc_length_num_samples: int = 1000,
    ):
        """Optimize one or more compact C1 poly-Beziers.

        Args:
            start: Fixed start point(s), shape ``(2,)`` or ``(num_curves, 2)``.
            target: One endpoint target per curve, shape ``(2,)`` or
                ``(num_curves, 2)``.
            control_strides: Cumulative offsets into ``x.reshape(-1, 2)``. For
                example, ``(0, 5, 14)`` means curve 0 has 5 free controls and
                curve 1 has 9 free controls. Each fixed start is prepended.
            speed_control_strides: Cumulative offsets into the speed parameters
                appended after the flattened curve controls in ``x``.
            num_samples: Number of samples per curve for the length energy.
            target_weight: Scalar target weight, or one weight per curve.
        """

        super().__init__()
        self.start = torch.as_tensor(start, dtype=torch.float64)
        self.target = torch.as_tensor(target, dtype=torch.float64)

        self.grads = []
        self.loss = []

        if self.start.ndim == 1:
            self.start = self.start.reshape(1, 2)
        if self.target.ndim == 1:
            self.target = self.target.reshape(1, 2)
        if self.start.ndim != 2 or self.start.shape[1] != 2:
            raise ValueError("start must have shape (2,) or (num_curves, 2)")
        if self.target.ndim != 2 or self.target.shape[1] != 2:
            raise ValueError("target must have shape (2,) or (num_curves, 2)")
        if self.start.shape[0] != self.target.shape[0]:
            raise ValueError("start and target must contain the same number of curves")

        self.num_curves = self.start.shape[0]
        self.control_strides = None
        if control_strides is not None:
            self.control_strides = tuple(
                int(stride)
                for stride in torch.as_tensor(control_strides, dtype=torch.long)
                .reshape(-1)
                .tolist()
            )

            if len(self.control_strides) != self.num_curves + 1:
                raise ValueError("control_strides must have num_curves + 1 entries")
            if self.control_strides[0] != 0:
                raise ValueError("control_strides must start at 0")
            if any(b <= a for a, b in zip(self.control_strides, self.control_strides[1:])):
                raise ValueError("control_strides must be strictly increasing")
            for start_idx, stop_idx in zip(self.control_strides, self.control_strides[1:]):
                _validate_compact_c1_control_count(stop_idx - start_idx + 1)
        elif self.num_curves != 1:
            raise ValueError("control_strides are required when optimizing multiple curves")

        self.speed_control_strides = None
        if speed_control_strides is not None:
            if self.control_strides is None:
                raise ValueError("control_strides are required when optimizing speed")
            self.speed_control_strides = tuple(
                int(stride)
                for stride in torch.as_tensor(speed_control_strides, dtype=torch.long)
                .reshape(-1)
                .tolist()
            )
            if len(self.speed_control_strides) != self.num_curves + 1:
                raise ValueError(
                    "speed_control_strides must have num_curves + 1 entries"
                )
            if self.speed_control_strides[0] != 0:
                raise ValueError("speed_control_strides must start at 0")
            if any(
                b <= a
                for a, b in zip(
                    self.speed_control_strides,
                    self.speed_control_strides[1:],
                )
            ):
                raise ValueError("speed_control_strides must be strictly increasing")

        self.num_samples = num_samples
        self.target_weight = torch.as_tensor(target_weight, dtype=torch.float64)
        self.speed_min = float(speed_min)
        self.speed_max = float(speed_max)
        self.speed_min_weight = float(speed_min_weight)
        self.speed_max_weight = float(speed_max_weight)
        self.speed_sample_count = int(speed_sample_count)
        self.arc_length_num_samples = int(arc_length_num_samples)
        self.lagged_speed_samples = None
        self.lagged_speed_weights = None

        if self.speed_min >= self.speed_max:
            raise ValueError("speed_min must be less than speed_max")
        if self.speed_sample_count < 2:
            raise ValueError("speed_sample_count must be at least 2")

        if self.target_weight.ndim > 1:
            raise ValueError("target_weight must be a scalar or one value per curve")
        if self.target_weight.ndim == 1 and self.target_weight.numel() != self.num_curves:
            raise ValueError("target_weight must be a scalar or one value per curve")

    def _control_points_from_x(self, x: torch.Tensor) -> torch.Tensor:
        curves = self.control_curves_from_x(x)
        if len(curves) != 1:
            raise ValueError("use control_curves_from_x for multiple curves")
        return curves[0]

    def _split_x(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if x.ndim != 1:
            x = x.reshape(-1)

        if self.speed_control_strides is None:
            return x, None

        num_curve_values = 2 * self.control_strides[-1]
        num_speed_values = self.speed_control_strides[-1]
        expected = num_curve_values + num_speed_values
        if x.numel() != expected:
            raise ValueError(
                f"x has {x.numel()} values, expected {expected}: "
                f"{num_curve_values} curve values and {num_speed_values} speed values"
            )
        return x[:num_curve_values], x[num_curve_values:]

    def control_curves_from_x(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Rebuild per-curve controls from a flattened free-control vector.

        ``control_strides`` slice ``x.reshape(-1, 2)`` directly. Each curve
        then gets its fixed start prepended.
        """

        curve_x, _ = self._split_x(x)
        if curve_x.numel() % 2 != 0:
            raise ValueError("x must contain flattened 2D free control points")
        free_control_points = curve_x.reshape(-1, 2)

        if self.control_strides is None:
            _validate_compact_c1_control_count(free_control_points.shape[0] + 1)
            start = self.start.to(dtype=curve_x.dtype, device=curve_x.device)
            return [torch.cat((start, free_control_points), dim=0)]

        if free_control_points.shape[0] != self.control_strides[-1]:
            raise ValueError(
                "x does not match control_strides: expected "
                f"{self.control_strides[-1]} free control points, got "
                f"{free_control_points.shape[0]}"
            )

        starts = self.start.to(dtype=curve_x.dtype, device=curve_x.device)
        return [
            torch.cat(
                (
                    starts[curve_idx : curve_idx + 1],
                    free_control_points[start_idx:stop_idx],
                ),
                dim=0,
            )
            for curve_idx, (start_idx, stop_idx) in enumerate(
                zip(self.control_strides, self.control_strides[1:])
            )
        ]

    def speed_controls_from_x(self, x: torch.Tensor) -> list[torch.Tensor]:
        _, speed_x = self._split_x(x)
        if self.speed_control_strides is None:
            return []

        return [
            speed_x[start_idx:stop_idx]
            for start_idx, stop_idx in zip(
                self.speed_control_strides,
                self.speed_control_strides[1:],
            )
        ]

    def _target_weight_for_curve(self, curve_idx: int, x: torch.Tensor) -> torch.Tensor:
        target_weight = self.target_weight.to(dtype=x.dtype, device=x.device)
        if target_weight.ndim == 0:
            return target_weight
        return target_weight[curve_idx]

    def update_lagged_arc_lengths(self, x) -> None:
        """Freeze arc-length quadrature weights for the current curve controls."""

        with torch.no_grad():
            xt = torch.as_tensor(x, dtype=torch.float64)
            curves = self.control_curves_from_x(xt)

            self.lagged_speed_samples = []
            self.lagged_speed_weights = []
            for control_points in curves:
                q = torch.linspace(
                    0.0,
                    1.0,
                    self.speed_sample_count,
                    dtype=control_points.dtype,
                    device=control_points.device,
                )
                length = approximate_poly_bezier_length(
                    control_points,
                    self.arc_length_num_samples,
                )
                weight = length / (self.speed_sample_count - 1)
                weights = torch.ones_like(q) * weight
                weights[0] *= 0.5
                weights[-1] *= 0.5

                self.lagged_speed_samples.append(q.detach())
                self.lagged_speed_weights.append(weights.detach())

    def _speed_range_energy(self, x: torch.Tensor) -> torch.Tensor:
        if self.speed_control_strides is None:
            return x.new_zeros(())

        speed_controls = self.speed_controls_from_x(x)
        if self.lagged_speed_samples is None or self.lagged_speed_weights is None:
            self.update_lagged_arc_lengths(x.detach())

        energy = x.new_zeros(())
        for curve_idx, raw_speed_controls in enumerate(speed_controls):
            q = self.lagged_speed_samples[curve_idx].to(
                dtype=x.dtype,
                device=x.device,
            )
            weights = self.lagged_speed_weights[curve_idx].to(
                dtype=x.dtype,
                device=x.device,
            )
            velocity = evaluate_speed_bezier(raw_speed_controls, q)
            lower = F.softplus(self.speed_min - velocity).square()
            upper = F.softplus(velocity - self.speed_max).square()
            energy = energy + self.speed_min_weight * (weights * lower).sum()
            energy = energy + self.speed_max_weight * (weights * upper).sum()

        return energy

    def _eval(self, x):
        curves = self.control_curves_from_x(x)
        targets = self.target.to(dtype=x.dtype, device=x.device)

        energy = x.new_zeros(())
        for curve_idx, control_points in enumerate(curves):
            samples = evaluate_poly_bezier(control_points, self.num_samples)
            length = squared_polyline_length(samples)

            target_en = (
                self._target_weight_for_curve(curve_idx, x)
                * (control_points[-1, :] - targets[curve_idx]).square().sum()
            )
            energy = energy + length + target_en

        return energy + self._speed_range_energy(x)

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


def plot(x):
    optimized_curves = problem.control_curves_from_x(
        torch.as_tensor(x, dtype=torch.float64)
    )

    t = torch.linspace(0.0, 1.0, 10, dtype=torch.float64)


    # Plot the results
    plt.figure()
    for curve_idx, optimized_controls in enumerate(optimized_curves):
        samples, expanded = evaluate_poly_bezier(
            optimized_controls,
            300,
            include_segments=True,
        )
        plt.plot(samples[:, 0], samples[:, 1], '-', label=f'Curve {curve_idx}')
        for segment in expanded:
            plt.plot(segment[:, 0], segment[:, 1], 'x--')

        samples = evaluate_poly_bezier_arc_length(optimized_controls, t, num_samples=1000)
        plt.plot(samples[:, 0], samples[:, 1], 'o', label=f'Arc-length samples {curve_idx}')

    plt.gca().set_aspect("equal", adjustable="box")
    plt.legend()
    plt.show()



if __name__ == "__main__":
    controls = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [2.0, 1.0],
            [3.0, 1.0],
            [4.0, -1.0],
            [0.0, 2.0],
            [0.5, 2.5],
            [1.0, 2.0],
            [2.0, 3.5],
            [2.0, 4.5],
            [2.0, 5.5],
            [2.0, 6.5],
            [2.0, 7.5],
            [2.0, 8.5],
            [2.0, 9.5],
        ],
        dtype=torch.float64,
    )
    # Cumulative offsets into the initial full control tensor.
    full_control_strides = (0, 6, 16)
    starts = controls[list(full_control_strides[:-1])]
    free_controls = torch.cat(
        [
            controls[start_idx + 1 : stop_idx]
            for start_idx, stop_idx in zip(
                full_control_strides,
                full_control_strides[1:],
            )
        ],
        dim=0,
    )
    # Cumulative offsets into `free_controls` / `x.reshape(-1, 2)`.
    control_strides = (0, 5, 14)
    # Cumulative offsets into speed controls appended after the curve controls.
    # This gives curve 0 four speed parameters and curve 1 six.
    speed_control_strides = (0, 4, 10)
    initial_speed_controls = inverse_softplus(
        torch.full((speed_control_strides[-1],), 1.0, dtype=torch.float64)
    )
    x0 = np.concatenate(
        (
            free_controls.numpy().reshape(-1),
            initial_speed_controls.numpy(),
        )
    )
    # samples, expanded = evaluate_poly_bezier(controls, 300, include_segments=True)
    # print(expanded)
    # print(samples)

    problem = Test(
        start=starts,
        target=torch.tensor(
            [
                [4.0, -5.0],
                [2.0, 5.0],
            ],
            dtype=torch.float64,
        ),
        control_strides=control_strides,
        speed_control_strides=speed_control_strides,
        target_weight=100.0,
        speed_min=0.25,
        speed_max=3.0,
        speed_min_weight=100.0,
        speed_max_weight=100.0,
    )

    plot(x0)


    x = x0
    result = None
    for _ in range(3):
        problem.update_lagged_arc_lengths(x)
        x, result = polysolve.minimize(
            problem,
            x,
            {
                "solver": "Newton",
                # "solver": "L-BFGS",
                "line_search": {"method": "Backtracking"},
                "max_iterations": 400,
                "allow_out_of_iterations": True,

            },
            {"solver": "Eigen::SimplicialLDLT"},
            log_level=polysolve.LogLevel.debug,
        )

    print(x)
    print(result)

    plot(x)


    # plt.figure()
    # plt.plot(problem.grads)
    # plt.yscale("log")
    # plt.xlabel("Iteration")
    # plt.ylabel("Gradient Norm")
    # plt.title("Gradient Norm over Iterations")
    # plt.show()


    # plt.figure()
    # plt.plot(problem.loss)
    # plt.yscale("log")
    # plt.xlabel("Iteration")
    # plt.ylabel("Loss")
    # plt.title("Loss over Iterations")
    # plt.show()
