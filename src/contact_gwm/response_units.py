"""Central-only vector-RMS per-intervention units; only L_pair uses them."""

from __future__ import annotations

import torch

from .paired_contact_response import normalized_state_loss, predict_cache

TYPES = ("detach", "shift_left", "shift_right", "deeper", "faster_down")


def calibrate_response_units(dx, dv, type_ids, pinned):
    if dx.shape != dv.shape or dx.ndim != 3 or type_ids.shape != (len(dx),):
        raise ValueError("Aligned initial response labels/type IDs required")
    if not torch.isfinite(dx).all() or not torch.isfinite(dv).all():
        raise ValueError("Finite labels required; zero responses are retained")
    if torch.any((type_ids < 0) | (type_ids >= len(TYPES))):
        raise ValueError("Unknown central intervention type")
    active = ~pinned
    rows = []
    sx, sv = torch.empty(len(dx), dtype=torch.float64), torch.empty(len(dx), dtype=torch.float64)
    for k, name in enumerate(TYPES):
        mask = type_ids == k
        if not mask.any():
            raise ValueError(f"Missing central intervention {name}")
        x = float(dx[mask][:, active].double().square().sum(-1).mean().sqrt())
        v = float(dv[mask][:, active].double().square().sum(-1).mean().sqrt())
        sx[mask], sv[mask] = max(x, 1e-6), max(v, 1e-4)
        rows.append(
            {
                "type": name,
                "pairs": int(mask.sum()),
                "active_nodes": int(active.sum()),
                "raw_position_vector_rms_m": x,
                "raw_velocity_vector_rms_m_s": v,
                "position_unit_m": max(x, 1e-6),
                "velocity_unit_m_s": max(v, 1e-4),
                "position_floor_active": x < 1e-6,
                "velocity_floor_active": v < 1e-4,
            }
        )
    return {"position": sx, "velocity": sv, "type_ids": type_ids.clone()}, rows


def response_loss(model, cache, pairs, indices, settings, units=None):
    base = predict_cache(model, cache, pairs["base_index"][indices])
    changed = predict_cache(model, cache, pairs["variant_index"][indices])
    local = (
        settings
        if units is None
        else {
            **settings,
            "position_loss_unit_m": units["position"][indices, None, None].to(base.delta_position),
            "velocity_loss_unit_m_s": units["velocity"][indices, None, None].to(
                base.delta_velocity
            ),
        }
    )
    return normalized_state_loss(
        changed.delta_position - base.delta_position,
        changed.delta_velocity - base.delta_velocity,
        pairs["target_dx"][indices],
        pairs["target_dv"][indices],
        pairs["neighborhood"][indices],
        cache["pinned"],
        local,
    )
