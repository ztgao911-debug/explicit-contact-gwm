"""Force-conditioned acceleration with one position/velocity integration path.

Only predicted current states and prescribed current tool kinematics are inputs.
Contact queries and load transfer stop gradients. They never reset the attached
soft state. The small-step integrator is an approximation, not native MuJoCo.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

from .continuous_contact_surface import triangle_closest_weights
from .differentiable_rollout import DifferentiableContactRollout
from .fair_conditioning import EmptyContactConditions, RawKinematicEncoder
from .force_input_ablation import GeometryOnlyConditions
from .joint_state_dynamics import CurrentJointInputs
from .pinned_contact_pipeline import StepResult
from .spatial_ablation import fixed_rest_encoding


@dataclass(frozen=True)
class AccelerationParts:
    internal: torch.Tensor
    learned_contact: torch.Tensor
    explicit_contact: torch.Tensor

    @property
    def total(self):
        return self.internal + self.learned_contact + self.explicit_contact


class UnifiedAccelerationDynamics(nn.Module):
    """Same hidden widths/inputs as the old model; 3 rather than 6 output channels.

    Both learned branches predict acceleration, bounded per component. The
    contact residual remains learnable in RAW/G0, avoiding a disabled control.
    Direct physical force is not bounded or multiplied by the neural gate.
    """

    def __init__(self, rest, pinned, hidden_dim=128, acceleration_cap_m_s2=160.0):
        super().__init__()
        self.cap = acceleration_cap_m_s2
        self.register_buffer("pinned_mask", pinned.bool().clone())
        self.register_buffer("rest_encoding", fixed_rest_encoding(rest.float()))
        features = torch.cat(
            (rest.float() / 0.03, torch.zeros(len(rest), 6), pinned[:, None].float()), dim=-1
        )
        self.register_buffer("rest_features", features)

        def network(dim):
            head = nn.Linear(hidden_dim, 3)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            return nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                head,
            )

        self.internal_network = network(28)
        self.contact_network = network(54)

    def forward(self, context, gates, features, velocity, contact_acceleration):
        if context.shape[-1] != 36 or features.shape[-1] != 10:
            raise ValueError("Preserve current feature definitions")
        if velocity.shape != contact_acceleration.shape or gates.shape != velocity.shape[:-1]:
            raise ValueError("Acceleration/state/gate shapes disagree")
        spatial = self.rest_encoding.expand(*features.shape[:-1], 18)
        rest = torch.cat((self.rest_features, self.rest_encoding), -1)
        internal = self.internal_network(torch.cat((features, spatial), -1))
        internal = torch.tanh(internal - self.internal_network(rest)) * self.cap
        contact = torch.tanh(self.contact_network(torch.cat((context, spatial), -1)))
        contact = contact * self.cap * gates[..., None]

        def constrain(value):
            return torch.where(self.pinned_mask[:, None], 0.0, value)

        return AccelerationParts(
            constrain(internal), constrain(contact), constrain(contact_acceleration)
        )


def conservative_nodal_load(positions, triangles, contacts, forces):
    """Transfer each world-space wrench to the nearest material triangle.

    Barycentric load preserves force. A zero-sum couple corrects the torque
    caused by moving the contact midpoint to its material triangle. This is an
    equivalent wrench transfer, NOT a claim to reconstruct true nodal traction.
    Fixed-node loads are retained here; the state update supplies support reaction.
    """
    load = torch.zeros_like(positions)
    active = contacts.signed_gaps <= 0
    ids = torch.nonzero(active).flatten()
    if not len(ids):
        return load, {
            "force_error_N": 0.0,
            "torque_error_Nm": 0.0,
            "maximum_projection_distance_m": 0.0,
        }
    points, force = contacts.points[ids], forces.forces[ids]
    count, faces = len(points), len(triangles)
    vertices = positions[triangles]
    repeated = vertices[None].expand(count, -1, -1, -1).reshape(-1, 3, 3)
    query = points[:, None].expand(-1, faces, -1).reshape(-1, 3)
    weights = triangle_closest_weights(repeated, query).reshape(count, faces, 3)
    projected = (vertices[None] * weights[..., None]).sum(-2)
    nearest = (projected - points[:, None]).square().sum(-1).argmin(-1)
    batch = torch.arange(count, device=positions.device)
    node_ids, bary = triangles[nearest], weights[batch, nearest]
    triangle, material_point = vertices[nearest], projected[batch, nearest]
    distributed = bary[..., None] * force[:, None]
    radius = triangle - triangle.mean(1, keepdim=True)
    eye = torch.eye(3, dtype=positions.dtype, device=positions.device)
    matrix = (
        (radius.square().sum(-1)[..., None, None] * eye)
        - radius[..., :, None] * radius[..., None, :]
    ).sum(1)
    missing_torque = torch.cross(points - material_point, force, dim=-1)
    omega = torch.linalg.solve(matrix, missing_torque[..., None]).squeeze(-1)
    distributed = distributed + torch.cross(omega[:, None].expand_as(radius), radius, dim=-1)
    load.index_add_(0, node_ids.flatten(), distributed.reshape(-1, 3))
    force_error = (load.sum(0) - force.sum(0)).norm()
    torque_error = (
        torch.cross(positions, load, dim=-1).sum(0) - torch.cross(points, force, dim=-1).sum(0)
    ).norm()
    if not torch.isfinite(load).all() or force_error > 1e-9 or torque_error > 1e-11:
        raise FloatingPointError("Nodal transfer failed world force/torque conservation")
    return load, {
        "force_error_N": float(force_error),
        "torque_error_Nm": float(torque_error),
        "maximum_projection_distance_m": float((points - material_point).norm(dim=-1).max()),
    }


def extrapolate_tool(robot, elapsed):
    """Known current velocities only; no future tool or soft endpoint is read."""
    return replace(
        robot,
        position=np.asarray(robot.position) + elapsed * np.asarray(robot.velocity),
        target_position=np.asarray(robot.target_position)
        + elapsed * np.asarray(robot.target_velocity),
    )


class UnifiedRollout(DifferentiableContactRollout):
    def __init__(self, legacy, model, conditions, encoder, mesh, variant, substeps=5):
        if variant not in ("RAW", "G", "G0", "M", "F") or substeps < 1:
            raise ValueError("Unknown conditioning or invalid substep count")
        method = {
            "RAW": "raw",
            "G": "gaussian_geometry",
            "G0": "gaussian_geometry",
            "M": "mujoco_force",
            "F": "analytic_force",
        }[variant]
        if variant == "RAW":
            conditions = EmptyContactConditions()
            encoder = RawKinematicEncoder(
                legacy.training_config["normalization"], legacy.config["sphere_radius_m"]
            )
        elif variant == "G0":
            conditions = GeometryOnlyConditions(conditions)
        super().__init__(legacy, model, conditions, encoder, method=method)
        self.variant, self.substeps = variant, substeps
        self.dt, self.h = 0.01, 0.01 / substeps
        self.triangles = torch.tensor(mesh["surface_triangles"], dtype=torch.long)
        mass = torch.tensor(mesh["node_masses"]).double()
        if torch.any(mass[~self.pinned] <= 0):
            raise ValueError("Active node masses must be positive")
        self.mass = torch.where(self.pinned, 1.0, mass)
        self.transfer_checks = {
            "force_error_N": 0.0,
            "torque_error_Nm": 0.0,
            "maximum_projection_distance_m": 0.0,
        }
        self.first_inputs = None

    def inputs(self, x, v, robots):
        features = self.state_features(x, v)
        contexts, gates, acceleration, current = [], [], [], []
        norm = self.legacy.training_config["normalization"]
        for i, robot in enumerate(robots):
            attached = replace(self.template, centers=x[i], velocities=v[i], features=features[i])
            with torch.no_grad():
                detached = replace(
                    attached,
                    centers=x[i].detach(),
                    velocities=v[i].detach(),
                    features=features[i].detach(),
                )
                contacts, forces = self.conditions.condition(detached, robot, self.method)
                self.query_count += 1
                load, diagnostics = conservative_nodal_load(
                    detached.centers, self.triangles, contacts, forces
                )
                for key, value in diagnostics.items():
                    self.transfer_checks[key] = max(self.transfer_checks[key], value)
                physical = torch.where(self.pinned[:, None], 0.0, load / self.mass[:, None])
            action = torch.cat(
                (
                    x.new_tensor(robot.target_position) / norm["action_position"],
                    x.new_tensor(robot.target_velocity) / norm["action_velocity"],
                    x.new_tensor(robot.position) / norm["action_position"],
                    x.new_tensor(robot.velocity) / norm["action_velocity"],
                )
            )
            context, gate = self.encoder.encode_context(
                attached, contacts, forces, action, self.legacy.material_features
            )
            contexts.append(context.float())
            gates.append(gate.float())
            acceleration.append(physical)
            current.append(
                CurrentJointInputs(
                    context.float(),
                    gate.float(),
                    features[i].float(),
                    v[i].float(),
                    contacts,
                    forces,
                )
            )
        context, gate = torch.stack(contexts), torch.stack(gates)
        self.last_features, self.last_context = features, context
        return context, gate, features.float(), torch.stack(acceleration), current

    def step(self, x, v, robots):
        if len(x) != len(robots):
            raise ValueError("One prescribed tool input per current soft state")
        x, v = self.constrain(x, v)
        for substep in range(self.substeps):
            tools = [extrapolate_tool(robot, substep * self.h) for robot in robots]
            context, gates, features, physical, current = self.inputs(x, v, tools)
            if substep == 0:
                self.first_inputs = current
            acceleration = self.model(context, gates, features, v, physical).total
            v = v + self.h * acceleration.double()
            x = x + self.h * v
            x, v = self.constrain(x, v)
            if not torch.isfinite(x).all() or not torch.isfinite(v).all():
                raise FloatingPointError("Non-finite integrated soft state")
        return x, v


class UnifiedPipeline:
    def __init__(self, legacy, model, conditions, encoder, mesh, variant, substeps=5):
        self.legacy, self.model = legacy, model
        self.path = UnifiedRollout(legacy, model, conditions, encoder, mesh, variant, substeps)

    @torch.no_grad()
    def step(self, state, robot):
        x, v = self.path.step(
            state.centers[None].double(), state.velocities[None].double(), [robot]
        )
        current = self.path.first_inputs[0]
        next_state = self.legacy.gaussian_state(x[0].numpy(), v[0].numpy())
        delta = next_state.centers - state.centers
        return StepResult(
            next_state,
            delta,
            delta - state.velocities * 0.01,
            current.gates,
            current.contacts,
            current.forces,
        )

    def rollout(self, initial, robot_inputs):
        state, results = initial, []
        for robot in robot_inputs:
            result = self.step(state, robot)
            results.append(result)
            state = result.state
        return results
