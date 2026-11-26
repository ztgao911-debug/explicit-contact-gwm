from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
import torch
from test_contact_mechanism_audit import audit_scene as audit_scene
from test_contact_mechanism_audit import touching_robot

from contact_gwm.elastic_area import ElasticAreaMaterial
from contact_gwm.fair_conditioning import training_path
from contact_gwm.integral_consistency import integral_consistency_loss
from contact_gwm.repaired_contact_pipeline import RepairedContactConditions, RepairedJointPipeline
from contact_gwm.state_consistency import (
    ConsistencyRollout,
    calibrate_tolerance,
    consistency_loss,
    trapezoid_defect,
)


def test_instantaneous_endpoint_velocity_is_not_the_mean_velocity():
    v = torch.tensor([[[0.1, -0.2, 0.3]]], dtype=torch.float64)
    acceleration = torch.tensor([[[2.0, 3.0, -4.0]]], dtype=v.dtype)
    dv = acceleration * 0.01
    dx = v * 0.01 + 0.5 * acceleration * 0.01**2
    torch.testing.assert_close(trapezoid_defect(dx, v, dv), torch.zeros_like(v), atol=1e-18, rtol=0)
    assert not torch.allclose(dx / 0.01, v + dv)


def test_calibration_rejects_large_truth_defects_and_excludes_fixed_nodes():
    values = np.zeros((10, 2, 3))
    values[:, 0] = 100.0
    values[:, 1] = [2e-6, 3e-6, 4e-6]
    result = calibrate_tolerance(values, [True, False])
    assert result["accepted"]
    assert result["tolerance_xyz_m"] == pytest.approx([2e-6, 3e-6, 4e-6])
    values[:, 1, 2] = 0.0003
    assert not calibrate_tolerance(values, [True, False])["accepted"]


def test_rejected_zero_defect_penalty_cannot_silently_penalize_truth():
    dx = torch.tensor([[[0.0, 0.0, 0.0003]]])
    v, dv = torch.zeros_like(dx), torch.zeros_like(dx)
    pin, roi = torch.tensor([False]), torch.tensor([[True]])
    assert consistency_loss(dx, v, dv, roi, pin, [0.0001] * 3) > 0
    # Corrected supervision is exactly zero on true endpoints, even when the
    # endpoint trapezoid approximation itself is wrong by hundreds of um.
    loss = integral_consistency_loss(dx, v, dv, trapezoid_defect(dx, v, dv), roi, pin)
    assert loss == 0


def test_coupled_loss_has_finite_nonzero_gradients_for_both_output_heads():
    dx = torch.full((2, 3, 3), 0.001, requires_grad=True)
    dv = torch.zeros_like(dx, requires_grad=True)
    v = torch.zeros_like(dx)
    target = torch.zeros_like(dx)
    pinned = torch.tensor([True, False, False])
    near = torch.tensor([[False, True, True]]).expand(2, -1)
    loss = integral_consistency_loss(dx, v, dv, target, near, pinned)
    gx, gv = torch.autograd.grad(loss, (dx, dv))
    assert torch.isfinite(gx).all() and torch.isfinite(gv).all()
    assert gx[:, ~pinned].norm() > 0 and gv[:, ~pinned].norm() > 0
    assert not gx[:, pinned].any() and not gv[:, pinned].any()
    torch.testing.assert_close(gv, -0.005 * gx)


def test_corrected_loss_matches_the_signed_cross_error_formula():
    generator = torch.Generator().manual_seed(7)
    v = torch.randn((4, 5, 3), generator=generator)
    dx = torch.randn((4, 5, 3), generator=generator)
    dv = torch.randn((4, 5, 3), generator=generator)
    ex = torch.randn((4, 5, 3), generator=generator) * 0.001
    ev = torch.randn((4, 5, 3), generator=generator) * 0.1
    pin = torch.zeros(5, dtype=torch.bool)
    roi = torch.ones((4, 5), dtype=torch.bool)
    target = trapezoid_defect(dx, v, dv)
    actual = integral_consistency_loss(dx + ex, v, dv + ev, target, roi, pin)
    expected = ((ex - 0.005 * ev) / 0.001).square().mean()
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_observer_preserves_forward_pins_gradient_reload_and_future_isolation(
    audit_scene, tmp_path
):
    _, _, mesh, _, legacy, model = audit_scene
    conditions = RepairedContactConditions(legacy, mesh, 500.0, ElasticAreaMaterial(6e7), {})
    encoder = RepairedJointPipeline(legacy, model, conditions, "gaussian_geometry").encoder
    old = training_path("G", legacy, model, conditions, encoder)
    path = ConsistencyRollout(legacy, model, conditions, encoder, method="gaussian_geometry")
    x = legacy.rest[None].clone().requires_grad_(True)
    v = torch.zeros_like(x)
    v[:, ~legacy.pinned, 2] = 0.0003
    robots = [[touching_robot()]] * 3

    def forbidden(*args, **kwargs):
        raise AssertionError("No native geometry or force in either G arm")

    with patch.object(legacy.native, "query", forbidden):
        expected = old.rollout(x, v, robots)
        with path.capture_intervals() as observed:
            actual = path.rollout(x, v, robots)
        assert len(observed) == 3
        for a, b in zip(actual, expected, strict=True):
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
            assert torch.equal(a[0][0, legacy.pinned], legacy.rest[legacy.pinned])
            assert not a[1][:, legacy.pinned].any()
        loss = (actual[-1][0] - legacy.rest).square().sum() + actual[-1][1].square().sum()
        gx, gv = torch.autograd.grad(loss, actual[1])
        assert torch.isfinite(gx).all() and torch.isfinite(gv).all()
        assert gx.norm() > 0 and gv.norm() > 0
        # Prediction API has no future-label or defect argument.
        with pytest.raises(TypeError):
            path.rollout(x, v, robots, future_defects=torch.full_like(x, float("nan")))
        before = path.rollout(x, v, robots)[-1]
        target = torch.full_like(x, float("nan"))
        assert torch.isnan(
            integral_consistency_loss(
                *observed[0], target, torch.ones(x.shape[:-1], dtype=torch.bool), legacy.pinned
            )
        )
        after = path.rollout(x, v, robots)[-1]
        assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
        file = tmp_path / "weights.pt"
        torch.save(model.state_dict(), file)
        model.load_state_dict(torch.load(file, weights_only=True))
        restored = path.rollout(x, v, robots)[-1]
        assert all(torch.equal(a, b) for a, b in zip(before, restored, strict=True))
