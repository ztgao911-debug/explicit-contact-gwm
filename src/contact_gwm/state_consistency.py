"""A soft, train-calibrated trapezoid constraint for the unchanged joint model.

Future soft states are accepted only by the offline calibration function. The
training penalty receives predicted increments/current velocity and frozen
tolerances, never next-frame labels. Inference/state updates remain unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from .differentiable_rollout import DifferentiableContactRollout


def trapezoid_defect(delta_position, current_velocity, delta_velocity, dt=0.01):
    """dx - dt/2*(v_current+v_next), in metres; v_next=v_current+dv."""
    if abs(dt - 0.01) > 1e-12:
        raise ValueError("Keep the recorded 0.01 s interval")
    if (
        delta_position.shape != current_velocity.shape
        or delta_velocity.shape != current_velocity.shape
    ):
        raise ValueError("Keep aligned node/XYZ increment and velocity shapes")
    return delta_position - dt * current_velocity - (0.5 * dt) * delta_velocity


def calibrate_tolerance(defects, pinned, *, quantile=0.99, floor=1e-9, maximum=1e-4):
    """Central LABELS only; caller freezes the returned global XYZ tolerances."""
    values = np.asarray(defects, dtype=np.float64)
    pinned = np.asarray(pinned, dtype=bool)
    if values.ndim != 3 or values.shape[1:] != (len(pinned), 3) or not len(values):
        raise ValueError("Calibration must retain [pairs,node,XYZ] ordering")
    if not np.isfinite(values).all() or not np.any(~pinned):
        raise ValueError("Finite calibration and active nodes required")
    if not (0 < quantile < 1 and 0 < floor <= maximum):
        raise ValueError("Invalid predeclared quantile/floor/maximum")
    tolerance = np.maximum(
        np.quantile(np.abs(values[:, ~pinned]).reshape(-1, 3), quantile, axis=0), floor
    )
    return {
        "tolerance_xyz_m": tolerance.tolist(),
        "quantile": quantile,
        "numerical_floor_m": floor,
        "maximum_allowed_tolerance_m": maximum,
        "accepted": bool(np.all(tolerance <= maximum)),
        "calibration_pairs": len(values),
        "active_nodes": int((~pinned).sum()),
        "component_coverage": (np.abs(values[:, ~pinned]) <= tolerance).mean(axis=(0, 1)).tolist(),
    }


def consistency_loss(
    delta_position,
    current_velocity,
    delta_velocity,
    neighborhood,
    pinned,
    tolerance,
    *,
    dt=0.01,
    unit=0.001,
    neighborhood_weight=0.5,
):
    """Coordinate MSE outside the fixed true-integral approximation dead band."""
    if unit <= 0 or not 0 <= neighborhood_weight <= 1:
        raise ValueError("Positive units and convex regional weights required")
    defect = trapezoid_defect(delta_position, current_velocity, delta_velocity, dt)
    tolerance = torch.as_tensor(tolerance, dtype=defect.dtype, device=defect.device)
    if tolerance.shape != (3,) or torch.any(tolerance < 0) or not torch.isfinite(tolerance).all():
        raise ValueError("Frozen finite nonnegative XYZ tolerances required")
    squared = (torch.relu(defect.abs() - tolerance) / unit).square()
    active = ~pinned
    near = neighborhood & active
    a = squared[..., active, :].mean()
    b = (squared * near[..., None]).sum() / (3 * near.sum()).clamp_min(1)
    return (1 - neighborhood_weight) * a + neighborhood_weight * b


class ConsistencyRollout(DifferentiableContactRollout):
    """Observe attached intervals without changing current inputs or transitions."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.intervals = None

    @contextmanager
    def capture_intervals(self):
        if self.intervals is not None:
            raise RuntimeError("Interval capture cannot nest")
        self.intervals = []
        try:
            yield self.intervals
        finally:
            self.intervals = None

    def step(self, x, v, robots):
        px, pv = super().step(x, v, robots)
        if self.intervals is not None:
            x, v = self.constrain(x, v)
            self.intervals.append((px - x, v, pv - v))
        return px, pv
