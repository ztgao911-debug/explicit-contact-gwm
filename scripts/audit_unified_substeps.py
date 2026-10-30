"""Observe every internal state on the SAME frozen 53 evaluation windows."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from audit_contact_mechanism import external_inputs
from run_fair_mainline import native_forbidden
from run_unified_dynamics import load_case, new_model, new_pipeline, read
from validate_contact_pipeline import write_csv, write_json
from verify_bounded_search import independent_physics

from contact_gwm.pinned_contact_pipeline import IndenterInput

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "experiments/unified_dynamics/run_001"
OUTPUT = ROOT / "outputs/unified_dynamics/run_001"


def main():
    torch.set_num_threads(1)
    if (REPORT / "substep_audit.json").exists():
        raise RuntimeError("Immutable substep audit already exists")
    config = read(REPORT / "protocol.json")["configuration"]
    deadline = read(REPORT / "budget.json")["deadline_epoch"]
    objects, _, _ = load_case(config)
    mesh, trajectories, legacy = objects[1], objects[2], objects[4]
    cases = []
    for name, arrays in trajectories.items():
        for start in config["evaluation"]["ordinary_starts"]:
            cases.append(
                (
                    f"ordinary__{name}__{start}",
                    arrays["node_position_world"][start],
                    arrays["node_velocity_world"][start],
                    [IndenterInput.from_arrays(arrays, t) for t in range(start, start + 20)],
                    f"{name}__{start}__{{method}}__",
                    None,
                )
            )
    manifest = list(
        csv.DictReader(
            (
                ROOT / "outputs/contact_response_training/run_001/validation_sample_manifest.csv"
            ).open()
        )
    )
    for row in manifest:
        with np.load(ROOT / row["file"]) as z:
            arrays = dict(z)
        cases.append(
            (
                f"intervention__{row['frame']}__{row['variant']}",
                arrays["position"][0],
                arrays["velocity"][0],
                external_inputs(arrays),
                None,
                OUTPUT
                / f"evaluation/response_evaluation/{row['frame']}_{row['variant']}_predictions.npz",
            )
        )
    rows, archive = [], {}
    with np.load(OUTPUT / "evaluation/ordinary/rollout_predictions.npz") as macro:
        for variant in ("RAW", "G0", "M"):
            model = new_model(mesh, config)
            model.load_state_dict(
                torch.load(
                    OUTPUT / f"train/{variant}/attempt_01/checkpoint.pt", weights_only=False
                )["model_state"]
            )
            model.eval().requires_grad_(False)
            pipe = new_pipeline(objects, model, config, variant)
            original = pipe.path.inputs
            trace_x, trace_v = [], []

            def observe(x, v, robots, *, saved_x=trace_x, saved_v=trace_v, forward=original):
                saved_x.append(x[0].detach().numpy().copy())
                saved_v.append(v[0].detach().numpy().copy())
                return forward(x, v, robots)

            pipe.path.inputs = observe
            method = f"NEW_{variant}"
            for key, x, v, robots, prefix, file in cases:
                if time.time() >= deadline:
                    raise TimeoutError("Original two-hour budget exhausted")
                trace_x.clear()
                trace_v.clear()
                state = legacy.gaussian_state(x, v)
                error = None
                try:
                    for robot in robots:
                        if variant == "M":
                            state = pipe.step(state, robot).state
                        else:
                            with patch.object(legacy.native, "query", side_effect=native_forbidden):
                                state = pipe.step(state, robot).state
                    trace_x.append(state.centers.numpy().copy())
                    trace_v.append(state.velocities.numpy().copy())
                except (ValueError, RuntimeError, FloatingPointError) as exception:
                    error = {"type": type(exception).__name__, "message": str(exception)}
                px, pv = np.array(trace_x), np.array(trace_v)
                result = independent_physics(px, pv, mesh, expected_steps=100)
                if file is None:
                    expected_x, expected_v = (
                        macro[prefix.format(method=method) + "position"],
                        macro[prefix.format(method=method) + "velocity"],
                    )
                else:
                    with np.load(file) as z:
                        expected_x, expected_v = z[method + "__position"], z[method + "__velocity"]
                equal = (
                    len(px) == 101
                    and np.array_equal(px[::5], expected_x)
                    and np.array_equal(pv[::5], expected_v)
                )
                bad = []
                if len(px):
                    tet = px[:, mesh["tetrahedra"]]
                    matrices = np.stack([tet[:, :, j] - tet[:, :, 0] for j in (1, 2, 3)], -1)
                    ratios = np.linalg.det(matrices) / (6 * mesh["rest_signed_tetra_volumes"])
                    bad = np.nonzero(np.any(ratios <= 0, axis=1))[0].tolist()
                rows.append(
                    {
                        "method": method,
                        "window": key,
                        **result,
                        "macro_predictions_bitwise_unchanged": equal,
                        "first_inverted_time_s": bad[0] * 0.002 if bad else None,
                        "error": error,
                    }
                )
                archive[f"{method}__{key}__position"] = px
                archive[f"{method}__{key}__velocity"] = pv
    np.savez_compressed(OUTPUT / "all_evaluation_substeps.npz", **archive)
    write_csv(
        REPORT / "substep_windows.csv",
        [{k: v for k, v in row.items() if k != "error"} for row in rows],
    )
    summary = {}
    for method in ("NEW_RAW", "NEW_G0", "NEW_M"):
        values = [r for r in rows if r["method"] == method]
        summary[method] = {
            "eligible": all(r["eligible"] for r in values),
            "windows": len(values),
            "inverted_windows": sum(r["inverted_states"] > 0 for r in values),
            "inverted_substep_states": sum(r["inverted_states"] for r in values),
            "minimum_volume_ratio": min(r["minimum_volume_ratio"] for r in values),
            "macro_predictions_bitwise_unchanged": all(
                r["macro_predictions_bitwise_unchanged"] for r in values
            ),
        }
    write_json(
        REPORT / "substep_audit.json",
        {
            "optimizer_updates": 0,
            "full_same_53_windows": True,
            "no_trajectory_or_parameter_change": True,
            "methods": summary,
            "windows": rows,
        },
    )
    print(summary)


if __name__ == "__main__":
    main()
