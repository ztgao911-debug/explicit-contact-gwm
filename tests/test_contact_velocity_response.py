from __future__ import annotations

import copy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from test_contact_mechanism_audit import audit_scene as audit_scene
from test_contact_mechanism_audit import touching_robot

from contact_gwm.contact_velocity import (
    expand_original_model,
    local_velocity_channels,
    velocity_pipeline,
    velocity_training_path,
)
from contact_gwm.elastic_area import ElasticAreaMaterial
from contact_gwm.paired_contact_response import paired_loss
from contact_gwm.repaired_contact_pipeline import RepairedContactConditions, RepairedJointPipeline
from contact_gwm.response_units import calibrate_response_units, response_loss
from contact_gwm.structures import ContactGeometry, GaussianSet


def simple():
    x = torch.zeros((3, 3), dtype=torch.float64)
    x[:, 0] = torch.arange(3) * 0.001
    cloud = GaussianSet(
        x,
        torch.zeros_like(x),
        torch.tensor([[1.0, 0, 0, 0]]).double().expand(3, -1),
        torch.zeros((3, 1)).double(),
        torch.zeros((3, 10)).double(),
        torch.zeros_like(x),
    )
    contacts = ContactGeometry(
        torch.tensor([0]),
        torch.tensor([0]),
        x[[0]],
        x.new_tensor([[0, 0, -1]]),
        x.new_tensor([-0.001]),
        x.new_tensor([0.001]),
        x.new_zeros((1, 3)),
    )
    return cloud, contacts, torch.tensor([[0, 1, 2]]), x.new_tensor([[0.2, 0.3, 0.5]])


@pytest.mark.parametrize(
    "tool,expected",
    [
        ([0, 0, -0.01], [0.2, 0, 0, 0]),
        ([0, 0, 0.01], [-0.2, 0, 0, 0]),
        ([0.01, 0, 0], [0, 0.2, 0, 0]),
    ],
)
def test_velocity_order_units_and_signed_press_separation_slide(tool, expected):
    cloud, contact, tri, bary = simple()
    actual = local_velocity_channels(cloud, contact, tri, bary, cloud.centers.new_tensor(tool))
    torch.testing.assert_close(actual, cloud.centers.new_tensor(expected)[None].expand(3, -1))
    separated = replace(contact, signed_gaps=cloud.centers.new_tensor([0.01]))
    assert not local_velocity_channels(
        cloud, separated, tri, bary, cloud.centers.new_tensor(tool)
    ).any()


def test_material_velocity_barycentric_interpolation_and_attached_gradient():
    cloud, contacts, tri, bary = simple()
    velocity = cloud.velocities.clone()
    velocity[:, 2] = torch.tensor([0.01, 0.02, 0.04])
    velocity.requires_grad_(True)
    bary.requires_grad_(True)
    cloud = replace(cloud, velocities=velocity)
    output = local_velocity_channels(cloud, contacts, tri, bary, cloud.centers.new_zeros(3))
    assert float(output[0, 0].detach()) == pytest.approx(
        (0.2 * 0.01 + 0.3 * 0.02 + 0.5 * 0.04) / 0.05
    )
    grad_v, grad_b = torch.autograd.grad(output[0, 0], (velocity, bary), allow_unused=True)
    torch.testing.assert_close(grad_v[:, 2], cloud.centers.new_tensor([0.2, 0.3, 0.5]) / 0.05)
    assert grad_b is None
    empty = ContactGeometry.empty(cloud.device, cloud.dtype)
    assert not local_velocity_channels(
        cloud, empty, tri[:0], bary[:0], cloud.centers.new_zeros(3)
    ).any()


def test_response_units_use_vector_RMS_include_zeros_and_fixed_numerical_floors():
    dx, dv = torch.zeros((10, 2, 3)), torch.zeros((10, 2, 3))
    ids = torch.arange(5).repeat_interleave(2)
    dx[0, 1, 0] = 2e-6
    units, rows = calibrate_response_units(dx, dv, ids, torch.tensor([True, False]))
    assert units["position"][0] == pytest.approx(2e-6 / 2**0.5)
    assert units["position"][2] == pytest.approx(1e-6)
    assert torch.allclose(units["velocity"], torch.full((10,), 1e-4, dtype=torch.float64))
    assert all(r["pairs"] == 2 for r in rows)


def test_parameter_migration_initialization_and_spatial_columns(audit_scene):
    original = audit_scene[-1]
    before = torch.get_rng_state().clone()
    common = expand_original_model(original)
    assert torch.equal(before, torch.get_rng_state())
    old, new = original.contact_network[0], common.contact_network[0]
    assert torch.equal(old.weight[:, :36], new.weight[:, :36])
    assert torch.equal(old.weight[:, 36:], new.weight[:, 40:])
    assert not new.weight[:, 36:40].any()
    for k, value in original.state_dict().items():
        if k != "contact_network.0.weight":
            assert torch.equal(common.state_dict()[k], value)
    groups = [copy.deepcopy(common) for _ in range(4)]
    assert all(
        torch.equal(a, b)
        for g in groups
        for a, b in zip(g.parameters(), common.parameters(), strict=True)
    )


def test_pipeline_core_context_unchanged_AR_gradient_pins_reload_and_future_boundary(
    audit_scene, tmp_path
):
    _, _, mesh, _, legacy, original = audit_scene
    conditions = RepairedContactConditions(legacy, mesh, 500.0, ElasticAreaMaterial(6e7), {})
    oldpipe = RepairedJointPipeline(legacy, original, conditions, "gaussian_geometry")
    model = expand_original_model(original)
    full = velocity_pipeline(legacy, model, conditions, oldpipe.encoder, True)
    zero = velocity_pipeline(legacy, model, conditions, oldpipe.encoder, False)
    x = legacy.rest.clone()
    v = torch.zeros_like(x)
    v[~legacy.pinned, 2] = 0.0003
    state = legacy.gaussian_state(x.numpy(), v.numpy())

    def forbidden(*args, **kwargs):
        raise AssertionError("No true/native force or geometry allowed")

    with patch.object(legacy.native, "query", forbidden):
        ref = oldpipe.current_inputs(state, touching_robot())
        a, b = (
            full.current_inputs(state, touching_robot()),
            zero.current_inputs(state, touching_robot()),
        )
        assert torch.equal(ref.context, a.context[:, :36]) and torch.equal(
            a.context[:, :36], b.context[:, :36]
        )
        assert torch.equal(ref.gates, a.gates) and not b.context[:, 36:].any()
        assert torch.equal(a.contacts.points, ref.contacts.points)
        assert torch.equal(a.forces.forces, ref.forces.forces)
        path = velocity_training_path(legacy, model, conditions, oldpipe.encoder, True)
        outputs = path.rollout(
            x[None].requires_grad_(True), v[None].requires_grad_(True), [[touching_robot()]] * 3
        )
        gx, gv = torch.autograd.grad(
            outputs[-1][0].square().sum() + outputs[-1][1].square().sum(), outputs[1]
        )
        assert (
            torch.isfinite(gx).all()
            and torch.isfinite(gv).all()
            and gx.norm() > 0
            and gv.norm() > 0
        )
        with pytest.raises(TypeError):
            path.rollout(x[None], v[None], [[touching_robot()]], future_labels=torch.zeros_like(x))
        saved = tmp_path / "weights.pt"
        torch.save(model.state_dict(), saved)
        loaded = expand_original_model(original)
        loaded.load_state_dict(torch.load(saved, weights_only=True))
        restored = velocity_pipeline(legacy, loaded, conditions, oldpipe.encoder, True)
        p, q = state, state
        for _ in range(20):
            p, q = full.step(p, touching_robot()).state, restored.step(q, touching_robot()).state
            assert torch.equal(p.centers, q.centers) and torch.equal(p.velocities, q.velocities)
            assert torch.equal(p.centers[legacy.pinned], legacy.rest[legacy.pinned])
            assert not p.velocities[legacy.pinned].any()


def test_pair_unit_replacement_preserves_original_denominators_and_cache(audit_scene):
    model = audit_scene[-1]
    n = len(model.pinned_mask)
    cache = {
        "context": torch.randn((4, n, 36)),
        "gates": torch.ones(4, n),
        "features": torch.randn(4, n, 10),
        "velocity": torch.zeros(4, n, 3),
        "pinned": model.pinned_mask,
    }
    pairs = {
        "base_index": torch.tensor([0, 1]),
        "variant_index": torch.tensor([2, 3]),
        "target_dx": torch.randn(2, n, 3) * 0.001,
        "target_dv": torch.randn(2, n, 3) * 0.1,
        "neighborhood": (~model.pinned_mask)[None].expand(2, -1),
    }
    before = {k: v.clone() for k, v in cache.items()}
    settings = {
        "position_loss_unit_m": 0.001,
        "velocity_loss_unit_m_s": 0.1,
        "neighborhood_weight": 0.5,
        "velocity_weight": 0.5,
    }
    indices = torch.arange(2)
    expected = paired_loss(model, cache, pairs, indices, settings)
    units = {"position": torch.full((2,), 0.001), "velocity": torch.full((2,), 0.1)}
    actual = response_loss(model, cache, pairs, indices, settings, units)
    assert torch.equal(expected, actual)
    assert all(torch.equal(before[k], cache[k]) for k in cache)
