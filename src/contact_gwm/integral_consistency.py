"""Label-defect-corrected cross supervision; the original state map is unchanged.

The central-only audit rejected a zero-defect endpoint trapezoid assumption.
Consequently native integral defects are supervision, never network features.
This matches signed defects, without imposing an inaccurate constant-a law.
"""

from __future__ import annotations

from .state_consistency import trapezoid_defect


def integral_consistency_loss(
    delta_position,
    current_velocity,
    delta_velocity,
    target_defect,
    neighborhood,
    pinned,
    *,
    dt=0.01,
    unit=0.001,
    neighborhood_weight=0.5,
):
    if target_defect.shape != delta_position.shape or target_defect.requires_grad:
        raise ValueError("Independent integral-defect labels must match predictions")
    if unit <= 0 or not 0 <= neighborhood_weight <= 1:
        raise ValueError("Preserve finite positive units and regional weights")
    error = (
        trapezoid_defect(delta_position, current_velocity, delta_velocity, dt) - target_defect
    ) / unit
    near = neighborhood & ~pinned
    squared = error.square()
    active = squared[..., ~pinned, :].mean()
    roi = (squared * near[..., None]).sum() / (3 * near.sum()).clamp_min(1)
    return (1 - neighborhood_weight) * active + neighborhood_weight * roi
