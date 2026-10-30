"""Triggered, zero-update diagnostics after the explicit-G integration failure."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from bounded_search_training import check_deadline
from run_unified_dynamics import load_case, new_model, new_path, read
from unified_dynamics_training import window_loss
from validate_contact_pipeline import write_csv, write_json

from contact_gwm.unified_dynamics import conservative_nodal_load

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "experiments/unified_dynamics/run_001"
OUTPUT = ROOT / "outputs/unified_dynamics/run_001"


def main():
    torch.set_num_threads(1)
    protocol = read(REPORT / "protocol.json")
    config = protocol["configuration"]
    deadline = read(REPORT / "budget.json")["deadline_epoch"]
    if (REPORT / "failure_diagnostic.json").exists():
        raise RuntimeError("Failure diagnostic already recorded; do not silently repeat")
    started = time.perf_counter()
    objects, data, _ = load_case(config)
    _, mesh, _, _, legacy, conditions, _, _ = objects
    directory = OUTPUT / "train/G/attempt_01"
    failure = read(directory / "result.json")
    assert failure["status"] == "algorithm_failure"
    checkpoint = torch.load(directory / "last_weights.pt", weights_only=False)
    model = new_model(mesh, config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval().requires_grad_(False)
    path = new_path(objects, model, config, "G")
    step = checkpoint["updates"]
    schedule = dict(np.load(OUTPUT / "schedule_7.npz"))
    branch_ids = torch.from_numpy(schedule["branch"][step])
    uniform = torch.from_numpy(schedule["window_uniform"][step])
    traces, original = [], path.inputs

    def record(x, v, robots):
        row = {
            "x": x.detach().numpy().copy(),
            "v": v.detach().numpy().copy(),
            "tool_position": np.array([r.position for r in robots]),
            "tool_velocity": np.array([r.velocity for r in robots]),
        }
        traces.append(row)
        return original(x, v, robots)

    path.inputs = record
    replay_error = None
    try:
        with torch.no_grad():
            window_loss(
                path,
                data,
                branch_ids,
                uniform,
                {**config["training"], "velocity_weight": 0.5},
                mesh,
                deadline,
            )
    except Exception as error:
        replay_error = {"exception": type(error).__name__, "message": str(error)}
    starts = (uniform * 18).long()
    batches = [
        {
            "batch_index": i,
            "case": int(case),
            "start": int(start),
            **data["branch_manifest"][int(case)],
        }
        for i, (case, start) in enumerate(zip(branch_ids, starts, strict=True))
    ]
    np.savez_compressed(
        OUTPUT / "failed_G_training_replay.npz",
        **{k: np.stack([r[k] for r in traces]) for k in traces[0]},
        branch_ids=branch_ids.numpy(),
        starts=starts.numpy(),
        node_ids=mesh["node_ids"],
    )
    write_csv(REPORT / "failed_G_batch_manifest.csv", batches)
    triangles = torch.tensor(mesh["surface_triangles"])
    mass = torch.tensor(mesh["node_masses"])
    mass = torch.where(legacy.pinned, 1.0, mass)
    rows = []
    # A fixed complete central audit; no left/right selection or fitting follows.
    for group, count in (("ordinary", 600), ("branches", 2160)):
        for index in range(count):
            check_deadline(deadline)
            if group == "ordinary":
                x, v = data["ordinary_x"][index], data["ordinary_v"][index]
                robot = data["ordinary_robots"][index]
                label = None
            else:
                case, frame = divmod(index, 20)
                x, v = data["branch_positions"][case, frame], data["branch_velocities"][case, frame]
                robot = data["branch_robots"][case][frame]
                label = data["branch_manifest"][case]
            state = legacy.gaussian_state(x.numpy(), v.numpy())
            for method in ("mujoco_force", "analytic_force", "gaussian_geometry"):
                with torch.no_grad():
                    contacts, forces = conditions.condition(state, robot, method)
                    load, checks = conservative_nodal_load(x, triangles, contacts, forces)
                    vn = (contacts.relative_velocities * contacts.normals).sum(-1)
                    force = forces.forces.sum(0)
                    rows.append(
                        {
                            "source": group,
                            "index": index,
                            "method": method,
                            "variant": label["variant"] if label else "ordinary",
                            "contacts": contacts.num_contacts,
                            "Fx_N": float(force[0]),
                            "Fy_N": float(force[1]),
                            "Fz_N": float(force[2]),
                            "force_norm_N": float(force.norm()),
                            "minimum_gap_m": float(contacts.signed_gaps.min())
                            if contacts.num_contacts
                            else None,
                            "min_normal_approach_velocity_m_s": float(vn.min())
                            if len(vn)
                            else None,
                            "max_normal_approach_velocity_m_s": float(vn.max())
                            if len(vn)
                            else None,
                            "maximum_active_nodal_acceleration_m_s2": float(
                                (load[~legacy.pinned] / mass[~legacy.pinned, None]).abs().max()
                            ),
                            **checks,
                        }
                    )
    write_csv(REPORT / "central_current_force_diagnostic.csv", rows)
    summary = []
    for group in ("ordinary", "branches"):
        reference = {
            r["index"]: r for r in rows if r["source"] == group and r["method"] == "mujoco_force"
        }
        for method in ("analytic_force", "gaussian_geometry"):
            values = [r for r in rows if r["source"] == group and r["method"] == method]
            error = [
                [r[k] - reference[r["index"]][k] for k in ("Fx_N", "Fy_N", "Fz_N")] for r in values
            ]
            zero = [r for r in values if reference[r["index"]]["force_norm_N"] <= 1e-8]
            worst = max(values, key=lambda r: r["maximum_active_nodal_acceleration_m_s2"])
            summary.append(
                {
                    "source": group,
                    "method": method,
                    "states": len(values),
                    "resultant_force_rmse_N": float(np.sqrt(np.mean(np.square(error).sum(-1)))),
                    "native_zero_force_states": len(zero),
                    "nonzero_analytic_when_native_zero_states": sum(
                        r["force_norm_N"] > 1e-8 for r in zero
                    ),
                    "maximum_force_on_native_zero_states_N": max(
                        (r["force_norm_N"] for r in zero), default=0.0
                    ),
                    "worst_nodal_acceleration_state": worst,
                }
            )
    write_json(
        REPORT / "failure_diagnostic.json",
        {
            "trigger": failure,
            "optimizer_updates_in_diagnostic": 0,
            "failed_model_completed_updates": step,
            "replayed_substep_inputs": len(traces),
            "replay_error": replay_error,
            "same_failure_reproduced": bool(
                replay_error and replay_error["message"] == failure["error"]
            ),
            "frozen_hyperparameters_unchanged": True,
            "central_only": True,
            "no_force_or_geometry_refit": True,
            "force_summary": summary,
            "elapsed_seconds": time.perf_counter() - started,
            "force_activation_is_not_geometric_contact_detection": True,
            "instantaneous_native_requery_is_reference_not_unseen_real_world_truth": True,
        },
    )
    print(
        json.dumps(
            {"step": step, "same_failure": replay_error, "summary": summary}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    sys.exit(main())
