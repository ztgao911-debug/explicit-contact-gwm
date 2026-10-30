from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from test_contact_mechanism_audit import audit_scene as audit_scene
from test_contact_mechanism_audit import touching_robot

from contact_gwm.elastic_area import ElasticAreaMaterial
from contact_gwm.repaired_contact_pipeline import RepairedContactConditions
from contact_gwm.structures import ContactForces, ContactGeometry
from contact_gwm.unified_dynamics import (
    AccelerationParts,
    UnifiedAccelerationDynamics,
    UnifiedPipeline,
    UnifiedRollout,
    conservative_nodal_load,
    extrapolate_tool,
)


def build(scene, variant="G0", model=None):
    _, _, mesh, _, legacy, _ = scene
    if model is None:
        torch.manual_seed(7)
        model = UnifiedAccelerationDynamics(legacy.rest, legacy.pinned, hidden_dim=8)
    conditions = RepairedContactConditions(legacy, mesh, 500.0, ElasticAreaMaterial(6e7), {})
    from contact_gwm.repaired_contact_pipeline import RepairedJointPipeline

    encoder = RepairedJointPipeline(legacy, scene[-1], conditions, "gaussian_geometry").encoder
    return UnifiedRollout(legacy, model, conditions, encoder, mesh, variant), conditions, encoder


def forbidden(*args, **kwargs):
    raise AssertionError("G/G0/RAW cannot query true contacts or forces")


def test_nodal_force_and_world_torque_conservation_and_translation():
    x = torch.tensor([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]], dtype=torch.float64)
    points = torch.tensor([[0.002, 0.003, 0.001]], dtype=x.dtype)
    force = torch.tensor([[0.01, -0.02, -1.0]], dtype=x.dtype)
    geometry = ContactGeometry(
        torch.tensor([0]),
        torch.tensor([0]),
        points,
        torch.tensor([[0.0, 0.0, -1.0]], dtype=x.dtype),
        torch.tensor([-0.001], dtype=x.dtype),
        torch.tensor([0.001], dtype=x.dtype),
        torch.zeros_like(points),
    )
    forces = ContactForces(
        force, torch.cross(points, force, dim=-1), force, torch.zeros_like(force)
    )
    triangles = torch.tensor([[0, 1, 2]])
    nodal, checks = conservative_nodal_load(x, triangles, geometry, forces)
    torch.testing.assert_close(nodal.sum(0), force.sum(0), atol=1e-14, rtol=1e-12)
    torch.testing.assert_close(
        torch.cross(x, nodal, dim=-1).sum(0),
        torch.cross(points, force, dim=-1).sum(0),
        atol=1e-14,
        rtol=1e-12,
    )
    assert checks["maximum_projection_distance_m"] == pytest.approx(0.001)
    from dataclasses import replace

    shift = torch.tensor([0.1, -0.2, 0.3], dtype=x.dtype)
    translated, _ = conservative_nodal_load(
        x + shift, triangles, replace(geometry, points=points + shift), forces
    )
    torch.testing.assert_close(nodal, translated, atol=1e-12, rtol=1e-10)


def test_G0_zero_initialization_is_CV_and_bottom_is_strict(audit_scene):
    path, _, _ = build(audit_scene)
    legacy = audit_scene[4]
    x, v = legacy.rest[None].clone(), torch.zeros_like(legacy.rest)[None]
    v[:, ~legacy.pinned, 2] = 0.0003
    with patch.object(legacy.native, "query", forbidden):
        px, pv = path.step(x, v, [touching_robot()])
    torch.testing.assert_close(px, x + 0.01 * v, atol=1e-17, rtol=0)
    assert torch.equal(pv, v)
    assert torch.equal(px[0, legacy.pinned], legacy.rest[legacy.pinned])
    assert not pv[:, legacy.pinned].any()


def test_G0_keeps_geometry_and_learnable_contact_but_no_physical_force(audit_scene):
    g, _, _ = build(audit_scene, "G")
    g0, _, _ = build(audit_scene)
    legacy = audit_scene[4]
    x, v = legacy.rest[None], torch.zeros_like(legacy.rest)[None]
    with patch.object(legacy.native, "query", forbidden):
        a = g.inputs(x, v, [touching_robot()])
        b = g0.inputs(x, v, [touching_robot()])
    assert a[3].abs().sum() > 0 and not b[3].any()
    assert torch.equal(a[1], b[1]) and b[1].max() > 0
    keep = torch.ones(36, dtype=torch.bool)
    keep[11:14] = False
    assert torch.equal(a[0][..., keep], b[0][..., keep])
    assert not b[0][..., 11:14].any()
    assert all(p.requires_grad for p in g0.model.contact_network.parameters())


def test_endpoint_velocity_is_not_position_secant(audit_scene):
    legacy = audit_scene[4]

    class ConstantAcceleration(torch.nn.Module):
        def forward(self, context, gates, features, velocity, physical):
            value = torch.ones_like(velocity)
            value[:, legacy.pinned] = 0
            return AccelerationParts(value, torch.zeros_like(value), physical)

    path, _, _ = build(audit_scene, "RAW", ConstantAcceleration())
    x, v = legacy.rest[None], torch.zeros_like(legacy.rest)[None]
    px, pv = path.step(x, v, [touching_robot()])
    active = ~legacy.pinned
    torch.testing.assert_close(pv[:, active], torch.full_like(pv[:, active], 0.01))
    torch.testing.assert_close(
        px[:, active] - x[:, active],
        torch.full_like(px[:, active], 0.00006),
        atol=1e-16,
        rtol=1e-10,
    )
    assert not torch.allclose((px[:, active] - x[:, active]) / 0.01, pv[:, active])


def test_attached_gradient_inference_reload_and_future_isolation(audit_scene, tmp_path):
    path, conditions, encoder = build(audit_scene)
    legacy, mesh = audit_scene[4], audit_scene[2]
    with torch.no_grad():
        path.model.internal_network[4].weight.normal_(0, 0.0001)
        path.model.contact_network[4].weight.normal_(0, 0.0001)
    x = legacy.rest[None].clone().requires_grad_(True)
    v = torch.zeros_like(x).requires_grad_(True)
    with patch.object(legacy.native, "query", forbidden):
        states = path.rollout(x, v, [[touching_robot()]] * 3)
    loss = states[-1][0].square().sum() + states[-1][1].square().sum()
    gx, gv = torch.autograd.grad(loss, states[1], retain_graph=True)
    assert torch.isfinite(gx).all() and gx.norm() > 0
    assert torch.isfinite(gv).all() and gv.norm() > 0
    loss.backward()
    assert not path.model.contact_network[0].weight.grad[:, 11:14].any()
    file = tmp_path / "weights.pt"
    torch.save(path.model.state_dict(), file)
    loaded = UnifiedAccelerationDynamics(legacy.rest, legacy.pinned, hidden_dim=8)
    loaded.load_state_dict(torch.load(file, weights_only=True))
    pipe = UnifiedPipeline(legacy, loaded, conditions, encoder, mesh, "G0")
    result = pipe.step(
        legacy.gaussian_state(x[0].detach().numpy(), v[0].detach().numpy()), touching_robot()
    )
    assert torch.equal(result.state.centers, states[1][0][0].detach())
    assert torch.equal(result.state.velocities, states[1][1][0].detach())
    with pytest.raises(TypeError):
        path.step(x, v, [touching_robot()], future_force=torch.ones(3))
    with pytest.raises(TypeError):
        path.step(x, v, [touching_robot()], next_soft_position=x)


def test_tool_substeps_use_only_current_kinematics(audit_scene):
    from dataclasses import replace

    robot = replace(
        touching_robot(),
        velocity=touching_robot().position * 0.1,
        target_velocity=touching_robot().position * 0.2,
    )
    result = extrapolate_tool(robot, 0.004)
    import numpy as np

    np.testing.assert_array_equal(result.position, robot.position + 0.004 * robot.velocity)
    np.testing.assert_array_equal(
        result.target_position, robot.target_position + 0.004 * robot.target_velocity
    )
    assert result.velocity is robot.velocity


def test_future_supervision_poison_changes_loss_but_never_rollout(audit_scene, monkeypatch):
    import time
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from unified_dynamics_training import window_loss

    path, _, _ = build(audit_scene)
    mesh, legacy = audit_scene[2], audit_scene[4]
    data = {
        "branch_positions": legacy.rest[None, None].expand(1, 21, -1, -1).clone(),
        "branch_velocities": torch.zeros(1, 21, len(legacy.rest), 3, dtype=torch.float64),
        "branch_robots": [[touching_robot()] * 21],
        "branch_roi": (~legacy.pinned)[None].float(),
        "branch_cache": {"pinned": legacy.pinned},
    }
    mesh = {
        **mesh,
        "tetra_tensor": torch.tensor(mesh["tetrahedra"]),
        "rest_volume_tensor": torch.tensor(mesh["rest_signed_tetra_volumes"]),
    }
    settings = {
        "position_loss_unit_m": 0.001,
        "velocity_loss_unit_m_s": 0.1,
        "neighborhood_weight": 0.5,
        "velocity_weight": 0.5,
    }
    predictions = []
    original = path.step

    def record(*args):
        x, v = original(*args)
        predictions.append((x.detach().clone(), v.detach().clone()))
        return x, v

    monkeypatch.setattr(path, "step", record)
    loss, _, _, _ = window_loss(
        path, data, torch.tensor([0]), torch.tensor([0.0]), settings, mesh, time.time() + 30
    )
    clean = predictions.copy()
    predictions.clear()
    poisoned = {
        **data,
        "branch_positions": data["branch_positions"].clone(),
        "branch_velocities": data["branch_velocities"].clone(),
    }
    poisoned["branch_positions"][:, 1:] = float("nan")
    poisoned["branch_velocities"][:, 1:] = float("nan")
    bad_loss, _, _, _ = window_loss(
        path, poisoned, torch.tensor([0]), torch.tensor([0.0]), settings, mesh, time.time() + 30
    )
    assert torch.isfinite(loss) and torch.isnan(bad_loss)
    assert len(clean) == len(predictions) == 3
    assert all(
        torch.equal(x, px) and torch.equal(v, pv)
        for (x, v), (px, pv) in zip(clean, predictions, strict=True)
    )
