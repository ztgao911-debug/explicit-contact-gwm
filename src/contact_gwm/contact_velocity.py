"""Four material-contact velocity inputs; unchanged G geometry/force/state map."""

from __future__ import annotations

import copy
from dataclasses import replace

import torch
from torch import nn

from .contact_force import compute_contact_forces
from .differentiable_rollout import DifferentiableContactRollout
from .joint_state_dynamics import JointIncrement, JointStateDynamics
from .repaired_contact_pipeline import RepairedJointPipeline


def local_velocity_channels(
    state, contacts, triangles, barycentrics, tool_velocity, *, sigma=0.02, unit=0.05
):
    """[signed vn, world vt.xyz]/.05 using the OLD normalized spatial kernel.

    Geometry/barycentrics are detached. Material velocity interpolates attached
    current nodal v; closest-witness motion is never finite differenced.
    """
    if unit != 0.05 or sigma <= 0:
        raise ValueError("Preserve the original velocity unit and contact sigma")
    n = len(state.centers)
    active = contacts.signed_gaps.detach() <= 0
    if not len(active) or not active.any():
        return state.centers.new_zeros((n, 4))
    if triangles.shape != (len(active), 3) or barycentrics.shape != triangles.shape:
        raise ValueError("A material face and barycentrics are required for every candidate")
    bary = barycentrics.detach().to(state.velocities)
    normals = contacts.normals.detach().to(state.velocities)
    material = (state.velocities[triangles] * bary[..., None]).sum(1)
    relative = tool_velocity.detach().to(material)[None] - material
    normal = (relative * normals).sum(-1)
    tangent = relative - normal[:, None] * normals
    offsets = contacts.points.detach()[None] - state.centers[:, None]
    weight = torch.exp(-offsets.square().sum(-1) / (2 * sigma**2)) * active[None]
    weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
    return torch.cat(((weight @ normal)[:, None], weight @ tangent), -1) / unit


class VelocityConditions:
    """Expose the existing G query's material binding without changing candidates."""

    def __init__(self, original):
        self.original = original
        self.binding = None

    def condition(self, state, robot, method):
        if method != "gaussian_geometry":
            raise ValueError("This controlled experiment fixes G conditioning")
        old = self.original
        state = old.legacy.gaussian_state(state.centers.numpy(), state.velocities.numpy())
        tool_v = state.centers.new_tensor(robot.velocity)
        query = old.surface.query(
            state.centers,
            state.velocities,
            state.centers.new_tensor(robot.position),
            tool_v,
            old.legacy.config["sphere_radius_m"],
        )
        triangles = torch.as_tensor(old.mesh["surface_triangles"], device=state.device)[
            query.face_indices
        ]
        anchor = triangles.gather(1, query.face_weights.argmax(1)[:, None]).squeeze(1)
        contacts = replace(query.face_candidates, object_indices=anchor)
        forces = compute_contact_forces(
            contacts, old.legacy.center_of_mass(state), old.point_material
        )
        self.binding = triangles.detach(), query.face_weights.detach(), tool_v.detach()
        return contacts, forces


class VelocityEncoder:
    def __init__(self, original, conditions, enabled):
        self.original, self.conditions, self.enabled = original, conditions, enabled

    def encode_context(self, state, contacts, forces, action, material):
        context, gates = self.original.encode_context(state, contacts, forces, action, material)
        if self.enabled:
            if self.conditions.binding is None:
                raise RuntimeError("Current material binding was not queried")
            extra = local_velocity_channels(
                state, contacts, *self.conditions.binding, sigma=self.original.contact_sigma
            )
        else:
            extra = context.new_zeros((len(context), 4))
        return torch.cat((context, extra), -1), gates


class VelocityJointStateDynamics(JointStateDynamics):
    """Same two MLPs/six heads; contact input is 36+4+18 rather than 36+18."""

    def forward(self, context, gates, features, current_velocity):
        count = len(self.pinned_mask)
        if context.shape[-2:] != (count, 40) or features.shape[-2:] != (count, 10):
            raise ValueError("Preserve stable nodes and the declared 40 context channels")
        if gates.shape != context.shape[:-1] or current_velocity.shape != features.shape[:-1] + (
            3,
        ):
            raise ValueError("Incompatible current-state/gate shapes")
        spatial = self.rest_encoding.expand(*features.shape[:-1], 18)
        internal_input = torch.cat((features, spatial), -1)
        equilibrium = torch.cat((self.rest_features, self.rest_encoding), -1)
        raw = self.internal_network(internal_input) - self.internal_network(equilibrium)
        internal = torch.tanh(raw) * (1.0 if self.autonomous else gates[..., None])
        contact = (
            torch.tanh(self.contact_network(torch.cat((context, spatial), -1))) * gates[..., None]
        )

        def pin(value):
            return torch.where(self.pinned_mask[..., None], 0.0, value)

        ip, iv = (
            pin(internal[..., :3] * self.max_position_residual),
            pin(internal[..., 3:] * self.max_velocity_increment),
        )
        cp, cv = (
            pin(contact[..., :3] * self.max_position_residual),
            pin(contact[..., 3:] * self.max_velocity_increment),
        )
        return JointIncrement(pin(current_velocity * self.dt + ip + cp), iv + cv, ip, iv, cp, cv)


def expand_original_model(original):
    """Copy an already-generated original seed model; new columns are exactly zero."""
    model = copy.deepcopy(original)
    model.__class__ = VelocityJointStateDynamics
    old = original.contact_network[0]
    with torch.random.fork_rng(devices=[]):
        first = nn.Linear(58, old.out_features, device=old.weight.device, dtype=old.weight.dtype)
    with torch.no_grad():
        first.weight.zero_()
        first.weight[:, :36].copy_(old.weight[:, :36])
        first.weight[:, 40:58].copy_(old.weight[:, 36:54])
        first.bias.copy_(old.bias)
    model.contact_network[0] = first
    return model


def velocity_pipeline(legacy, model, original_conditions, encoder, enabled):
    conditions = VelocityConditions(original_conditions)
    pipeline = RepairedJointPipeline(legacy, model, conditions, "gaussian_geometry")
    pipeline.encoder = VelocityEncoder(encoder, conditions, enabled)
    return pipeline


def velocity_training_path(legacy, model, original_conditions, encoder, enabled):
    conditions = VelocityConditions(original_conditions)
    return DifferentiableContactRollout(
        legacy,
        model,
        conditions,
        VelocityEncoder(encoder, conditions, enabled),
        method="gaussian_geometry",
    )
