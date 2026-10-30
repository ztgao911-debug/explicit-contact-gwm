"""Zero-training native-acceleration oracle at two predeclared resolutions.

Triggered by NEW_M's inverted left/110/deeper window. This neither retrains a
model nor selects a new model timestep. Both outcomes, including failure, stay.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch
from audit_contact_mechanism import external_inputs
from run_unified_dynamics import load_case, read
from validate_contact_pipeline import write_json

from contact_gwm.budget_evaluation import physical_state_checks
from contact_gwm.data.mujoco_soft import tetra_volumes
from contact_gwm.unified_dynamics import extrapolate_tool

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "experiments/unified_dynamics/run_001"
OUTPUT = ROOT / "outputs/unified_dynamics/run_001"


def main():
    torch.set_num_threads(1)
    if (REPORT / "integration_oracle.json").exists():
        raise RuntimeError("Fixed integration diagnostic already exists")
    config = read(REPORT / "protocol.json")["configuration"]
    deadline = read(REPORT / "budget.json")["deadline_epoch"]
    objects, _, _ = load_case(config)
    mesh, legacy = objects[1], objects[4]
    rows = list(
        csv.DictReader(
            (
                ROOT / "outputs/contact_response_training/run_001/validation_sample_manifest.csv"
            ).open()
        )
    )
    row = next(r for r in rows if r["frame"] == "110" and r["variant"] == "deeper")
    with np.load(ROOT / row["file"]) as z:
        arrays = dict(z)
    robots = external_inputs(arrays)
    native, rest, pinned = legacy.native, mesh["rest_positions_world"], mesh["pinned_mask"]
    mj, model, data = native.mj, native.model, native.data
    report, archive = [], {}
    for substeps in (5, 50):
        h = 0.01 / substeps
        started = time.perf_counter()
        x, v = arrays["position"][0].copy(), arrays["velocity"][0].copy()
        xs, vs, timestamps = [x.copy()], [v.copy()], [0.0]
        recorded_x, recorded_v = [x.copy()], [v.copy()]
        error = None
        for macro in range(20):
            for substep in range(substeps):
                if time.time() >= deadline:
                    raise TimeoutError("Original two-hour budget exhausted")
                robot = extrapolate_tool(robots[macro], substep * h)
                mj.mj_resetData(model, data)
                for node, (q, dof) in native.node_dofs.items():
                    data.qpos[q] = x[node] - rest[node]
                    data.qvel[dof] = v[node]
                data.qpos[native.robot_q] = robot.position
                data.qvel[native.robot_v] = robot.velocity
                data.ctrl[:] = robot.target_position
                mj.mj_forward(model, data)
                acceleration = np.zeros_like(x)
                for node, (_, dof) in native.node_dofs.items():
                    acceleration[node] = data.qacc[dof]
                v = v + h * acceleration
                x = x + h * v
                x[pinned] = rest[pinned]
                v[pinned] = 0
                xs.append(x.copy())
                vs.append(v.copy())
                timestamps.append((macro * substeps + substep + 1) * h)
                if not np.isfinite(x).all() or not np.isfinite(v).all():
                    error = "nonfinite"
                    break
                ratio = tetra_volumes(x, mesh["tetrahedra"]) / mesh["rest_signed_tetra_volumes"]
                if ratio.min() <= 0:
                    error = "inverted_substep_included_in_archive"
                    break
            if error:
                break
            recorded_x.append(x.copy())
            recorded_v.append(v.copy())
        px, pv = np.array(recorded_x), np.array(recorded_v)
        result = {
            "substeps_per_10ms": substeps,
            "h_s": h,
            "complete_steps": len(px) - 1,
            "error": error,
            "elapsed_seconds": time.perf_counter() - started,
            "macro_physics": physical_state_checks(px, pv, mesh, expected_steps=20),
            "all_substep_minimum_volume_ratio": float(
                (
                    tetra_volumes(np.array(xs), mesh["tetrahedra"])
                    / mesh["rest_signed_tetra_volumes"]
                ).min()
            ),
        }
        for horizon in (1, 5, 10, 20):
            if len(px) > horizon:
                mask = ~pinned
                result[f"position_{horizon}_um"] = float(
                    np.sqrt(
                        np.square(px[horizon, mask] - arrays["position"][horizon, mask])
                        .sum(-1)
                        .mean()
                    )
                    * 1e6
                )
                result[f"velocity_{horizon}_mm_s"] = float(
                    np.sqrt(
                        np.square(pv[horizon, mask] - arrays["velocity"][horizon, mask])
                        .sum(-1)
                        .mean()
                    )
                    * 1e3
                )
        for label, value in (
            ("substep_position", xs),
            ("substep_velocity", vs),
            ("time", timestamps),
            ("recorded_position", px),
            ("recorded_velocity", pv),
        ):
            archive[f"K{substeps}_{label}"] = np.array(value)
        report.append(result)
    archive["reference_position_scoring_only"] = arrays["position"]
    archive["reference_velocity_scoring_only"] = arrays["velocity"]
    np.savez_compressed(OUTPUT / "native_acceleration_oracle.npz", **archive)
    write_json(
        REPORT / "integration_oracle.json",
        {
            "trigger": "NEW_M inverted at left_deep110 deeper horizons18/19/20",
            "case": row,
            "optimizer_updates": 0,
            "resolutions_predeclared": [5, 50],
            "full_native_acceleration_includes_internal_and_contact": True,
            "neither_configuration_is_a_learned_model": True,
            "integrator": "semiimplicit Euler, differs from native implicitfast",
            "initial_soft_state_only_no_future_refill": True,
            "within_step_tool": "same current-x/v extrapolation as frozen model",
            "outcomes": report,
        },
    )
    print(report)


if __name__ == "__main__":
    main()
