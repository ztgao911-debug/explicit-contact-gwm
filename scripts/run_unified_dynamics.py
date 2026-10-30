"""Fixed seed-7 unified acceleration experiment; no search or additional data."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from ablate_neighbor_recovery import tensor_digest
from bounded_search_data import load_search_data, validation_windows
from bounded_search_evaluation import evaluate_trial
from bounded_search_training import check_deadline, make_schedules
from run_ab_training_force import pipeline as old_pipeline
from run_bounded_search import foundation, publish_metrics, source_files
from run_fair_mainline import native_forbidden
from train_contact_response import model_for
from unified_dynamics_training import train
from validate_contact_pipeline import hashes, write_csv, write_json

from contact_gwm.data.gaussian_pairs import file_sha256
from contact_gwm.pinned_contact_pipeline import IndenterInput
from contact_gwm.unified_dynamics import (
    UnifiedAccelerationDynamics,
    UnifiedPipeline,
    UnifiedRollout,
    conservative_nodal_load,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/unified_dynamics.yaml"
VARIANTS = ("RAW", "G", "G0", "M")


def read(path):
    return json.loads(path.read_text())


def load_case(config):
    objects = foundation(config)
    _, mesh, trajectories, _, _, _, _, _ = objects
    data = load_search_data(ROOT, trajectories, mesh)
    samples = read(ROOT / "outputs/contact_response_training/run_001/samples.json")
    records = [s for s in samples if s["split"] == "train"]
    data["ordinary_x"] = torch.stack(
        [
            torch.from_numpy(trajectories[s["trajectory"]]["node_position_world"][int(s["frame"])])
            for s in records
        ]
    )
    data["ordinary_v"] = torch.stack(
        [
            torch.from_numpy(trajectories[s["trajectory"]]["node_velocity_world"][int(s["frame"])])
            for s in records
        ]
    )
    data["ordinary_robots"] = [
        IndenterInput.from_arrays(trajectories[s["trajectory"]], int(s["frame"])) for s in records
    ]
    assert len(records) == 600
    return objects, data, validation_windows(trajectories, mesh, ROOT)


def new_model(mesh, config):
    torch.manual_seed(7)
    return UnifiedAccelerationDynamics(
        torch.tensor(mesh["rest_positions_world"]),
        torch.tensor(mesh["pinned_mask"]),
        acceleration_cap_m_s2=config["unified"]["acceleration_cap_m_s2"],
    )


def new_path(objects, model, config, variant):
    _, mesh, _, _, legacy, conditions, encoder, _ = objects
    return UnifiedRollout(
        legacy, model, conditions, encoder, mesh, variant, config["unified"]["substeps"]
    )


def new_pipeline(objects, model, config, variant):
    _, mesh, _, _, legacy, conditions, encoder, _ = objects
    return UnifiedPipeline(
        legacy, model, conditions, encoder, mesh, variant, config["unified"]["substeps"]
    )


def central_load_audit(objects, data, config, report, deadline):
    _, mesh, trajectories, _, legacy, conditions, _, _ = objects
    triangles = torch.tensor(mesh["surface_triangles"], dtype=torch.long)
    mass = torch.tensor(mesh["node_masses"]).double()
    mass = torch.where(legacy.pinned, 1.0, mass)
    records = []
    for variant, method in (("M", "mujoco_force"), ("G", "gaussian_geometry")):
        largest = 0.0
        for group in ("ordinary", "branches"):
            count = 600 if group == "ordinary" else 2160
            for i in range(count):
                check_deadline(deadline)
                if group == "ordinary":
                    x, v, robot = (
                        data["ordinary_x"][i],
                        data["ordinary_v"][i],
                        data["ordinary_robots"][i],
                    )
                    target = data["ordinary_train"]["target_dv"][i].double() / 0.01
                else:
                    b, t = divmod(i, 20)
                    x, v = data["branch_positions"][b, t], data["branch_velocities"][b, t]
                    robot = data["branch_robots"][b][t]
                    target = data["branch_cache"]["target_dv"][i].double() / 0.01
                with torch.no_grad():
                    state = legacy.gaussian_state(x.numpy(), v.numpy())
                    contacts, forces = conditions.condition(state, robot, method)
                    load, checks = conservative_nodal_load(
                        state.centers, triangles, contacts, forces
                    )
                    acceleration = torch.where(legacy.pinned[:, None], 0.0, load / mass[:, None])
                    required = float((target - acceleration)[~legacy.pinned].abs().max())
                    largest = max(largest, required)
                records.append(
                    {
                        "variant": variant,
                        "source": group,
                        "index": i,
                        "maximum_explicit_acceleration_m_s2": float(acceleration.abs().max()),
                        "maximum_mean_residual_acceleration_m_s2": required,
                        **checks,
                    }
                )
        print(f"Central-only {variant} required mean residual cap: {largest:.6g}", flush=True)
    maximum = max(r["maximum_mean_residual_acceleration_m_s2"] for r in records)
    cap = 160.0 * 2 ** max(0, math.ceil(math.log2(max(160.0, 1.25 * maximum) / 160.0)))
    write_csv(report / "central_nodal_load_audit.csv", records)
    # Endpoint-average acceleration is only a bound proxy; not an instantaneous label.
    audit = {
        "central_states_per_condition": 2760,
        "conditions": ["M", "G"],
        "maximum_required_mean_residual_m_s2": maximum,
        "rule": "max(160, 1.25*train_max) rounded UP by powers of two times 160",
        "resolved_acceleration_cap_m_s2": cap,
        "not_a_guarantee_on_unobserved_substep_acceleration": True,
        "left_labels_used_for_cap": False,
        "right_arrays_loaded": False,
    }
    write_json(report / "acceleration_cap_audit.json", audit)
    return cap


def preflight(objects, data, config, variant):
    model = new_model(objects[1], config)
    # Perturb only an expendable probe to exercise internal state derivatives.
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for network in (model.internal_network, model.contact_network):
            network[4].weight.copy_(torch.randn(network[4].weight.shape, generator=gen) * 1e-5)
    path = new_path(objects, model, config, variant)
    x = data["branch_positions"][6, 0][None].clone().requires_grad_(True)
    v = data["branch_velocities"][6, 0][None].clone().requires_grad_(True)
    states = path.rollout(x, v, [[data["branch_robots"][6][t]] for t in range(3)])
    loss = states[-1][0].square().sum() / 0.001**2 + states[-1][1].square().sum() / 0.1**2
    gx, gv = torch.autograd.grad(loss, states[1])
    assert torch.isfinite(gx).all() and torch.isfinite(gv).all() and gx.norm() > 0 and gv.norm() > 0
    pipeline = new_pipeline(objects, model, config, variant)
    forward = pipeline.step(
        objects[4].gaussian_state(x[0].detach().numpy(), v[0].detach().numpy()),
        data["branch_robots"][6][0],
    )
    assert torch.equal(states[1][0][0].detach(), forward.state.centers)
    assert torch.equal(states[1][1][0].detach(), forward.state.velocities)
    return {
        "terminal_to_first_position_gradient_norm": float(gx.norm()),
        "terminal_to_first_velocity_gradient_norm": float(gv.norm()),
        "train_inference_bitwise_equal": True,
        "optimizer_updates": 0,
    }


def prepare(config, report, output, deadline):
    objects, data, windows = load_case(config)
    parent = read(ROOT / "experiments/ab_training_force/run_001/protocol.json")
    for name, sha in parent["data_hashes"].items():
        assert file_sha256(ROOT / name) == sha, name
    for dependency in parent["conditioning_dependencies"].values():
        assert file_sha256(ROOT / dependency["path"]) == dependency["sha256"]
    config["unified"]["acceleration_cap_m_s2"] = central_load_audit(
        objects, data, config, report, deadline
    )
    probes = {}
    for variant in VARIANTS:
        guard = (
            contextlib.nullcontext()
            if variant == "M"
            else patch.object(objects[4].native, "query", side_effect=native_forbidden)
        )
        with guard:
            probes[variant] = preflight(objects, data, config, variant)
    models = {v: new_model(objects[1], config) for v in VARIANTS}
    counts = {v: sum(p.numel() for p in model.parameters()) for v, model in models.items()}
    initial = {v: tensor_digest(model.state_dict()) for v, model in models.items()}
    assert len(set(counts.values())) == len(set(initial.values())) == 1
    schedules = make_schedules(data, 7, 2000, 16)
    old = np.load(ROOT / "outputs/ab_training_force/run_001/schedule_7.npz")
    assert all(np.array_equal(old[k], value.numpy()) for k, value in schedules.items())
    np.savez_compressed(output / "schedule_7.npz", **{k: v.numpy() for k, v in schedules.items()})
    files = [p for p in source_files() if p.name != "report_unified_dynamics.py"] + [CONFIG]
    historical = [
        p for p in (ROOT / "experiments/ab_training_force/run_001").rglob("*") if p.is_file()
    ]
    protocol = {
        "configuration": config,
        "seed": 7,
        "variants": list(VARIANTS),
        "parameter_counts": counts,
        "old_parameter_count": 45324,
        "initial_weight_sha256": initial,
        "source_hashes": hashes(files),
        "data_hashes": parent["data_hashes"],
        "historical_report_hashes": hashes(historical),
        "old_weights": {
            v: str(
                Path(config["experiments"]["parent_output"])
                / f"train/seed_7/{v}/attempt_01/prefix_0500.pt"
            )
            for v in ("RAW", "G", "G0")
        },
        "schedule_matches_2000_update_parent": True,
        "selection": "Unchanged common 5-step joint score, interval50, includes0",
        "learning_budget": "500 matched-prefix updates; higher substep work recorded",
        "model_change": (
            "3 acceleration outputs per branch; mass-aware explicit load; no independent x head"
        ),
        "caps_change": (
            "Physical acceleration unbounded; learned cap derived from central-only nodal audit"
        ),
        "within_step_tool_assumption": config["unified"]["external_substep_motion"],
        "differentiation": config["unified"]["condition_gradient"],
        "M_training": "Separately trained native-condition diagnostic, NOT pure force substitution",
        "M_F_G_swaps": (
            "Same trained G weights; conditional distribution shift remains a limitation"
        ),
        "readiness": config["unified"]["readiness"],
        "independent_test_verified": False,
        "right_arrays_loaded": False,
        "reference_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    protocol["conditioning_dependency_snapshot"] = parent["conditioning_dependencies"]
    write_json(report / "protocol.json", protocol)
    write_json(report / "gradient_preflight.json", probes)
    write_json(report / "data_loader_checks.json", data["checks"])
    for file in files:
        target = output / "source_snapshot" / file.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
    print(
        f"Protocol frozen: {counts}, cap={config['unified']['acceleration_cap_m_s2']}", flush=True
    )


def verify(protocol):
    for name, sha in {**protocol["source_hashes"], **protocol["data_hashes"]}.items():
        if file_sha256(ROOT / name) != sha:
            raise ValueError(f"Frozen source/data changed: {name}")
    for dependency in protocol["conditioning_dependency_snapshot"].values():
        assert file_sha256(ROOT / dependency["path"]) == dependency["sha256"]


def worker(config, variant, report, output, deadline):
    directory = output / "train" / variant / "attempt_01"
    result = {"variant": variant, "status": "running", "attempt": 1}
    started = time.perf_counter()
    try:
        verify(read(report / "protocol.json"))
        objects, data, windows = load_case(config)
        model = new_model(objects[1], config)
        path = new_path(objects, model, config, variant)
        schedules = {
            k: torch.from_numpy(v) for k, v in dict(np.load(output / "schedule_7.npz")).items()
        }
        guard = (
            patch.object(objects[4].native, "query", wraps=objects[4].native.query)
            if variant == "M"
            else patch.object(objects[4].native, "query", side_effect=native_forbidden)
        )
        with guard as native:
            result["training"] = train(
                model, path, data, windows, objects[1], config, schedules, directory, deadline
            )
            result["native_queries"] = native.call_count
            loaded = new_model(objects[1], config)
            loaded.load_state_dict(
                torch.load(directory / "checkpoint.pt", weights_only=False)["model_state"]
            )
            loaded.eval().requires_grad_(False)
            first = data["branch_positions"][6, 0][None]
            velocity = data["branch_velocities"][6, 0][None]
            robots = [[data["branch_robots"][6][t]] for t in range(3)]
            a = path.rollout(first, velocity, robots)
            b = new_path(objects, loaded, config, variant).rollout(first, velocity, robots)
            assert all(
                torch.equal(ax, bx) and torch.equal(av, bv)
                for (ax, av), (bx, bv) in zip(a, b, strict=True)
            )
            result["reload_three_step_bitwise_equal"] = True
        result["status"] = "trained"
    except Exception as error:
        result.update(
            status="timeout" if isinstance(error, TimeoutError) else "algorithm_failure",
            exception=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
    result["elapsed_seconds"] = time.perf_counter() - started
    write_json(directory / "result.json", result)


def evaluate(config, report, output, ledger, deadline):
    objects, _, _ = load_case(config)
    base, mesh, trajectories, splits, legacy, conditions, encoder, _ = objects
    predictors, pipelines, native_counts = {}, {}, {}
    for row in ledger:
        if row["status"] != "trained":
            continue
        variant = row["variant"]
        model = new_model(mesh, config)
        model.load_state_dict(
            torch.load(output / f"train/{variant}/attempt_01/checkpoint.pt", weights_only=False)[
                "model_state"
            ]
        )
        model.eval().requires_grad_(False)
        pipelines[f"NEW_{variant}"] = new_pipeline(objects, model, config, variant)
        if variant == "G":
            pipelines["SWAP_M"] = new_pipeline(objects, model, config, "M")
            pipelines["SWAP_F"] = new_pipeline(objects, model, config, "F")
    for variant in ("RAW", "G", "G0"):
        model = model_for(mesh, config["model"], {}, 7)
        path = ROOT / read(report / "protocol.json")["old_weights"][variant]
        model.load_state_dict(torch.load(path, weights_only=False)["model_state"])
        model.eval().requires_grad_(False)
        pipelines[f"OLD_{variant}"] = old_pipeline(variant, legacy, model, conditions)

    def guarded(name, fn):
        def forward(state, robot):
            check_deadline(deadline)
            if name in ("NEW_M", "SWAP_M", "SWAP_F"):
                original = legacy.native.query

                def query(*args, **kwargs):
                    if name == "SWAP_F" and kwargs.get("with_force"):
                        raise AssertionError("F cannot query native force")
                    native_counts[name] = native_counts.get(name, 0) + 1
                    return original(*args, **kwargs)

                with patch.object(legacy.native, "query", side_effect=query):
                    return fn(state, robot)
            with patch.object(legacy.native, "query", side_effect=native_forbidden):
                return fn(state, robot)

        return forward

    for name, pipeline in pipelines.items():
        predictors[name] = guarded(name, pipeline.step)
    predictors["CV"] = guarded(
        "CV", lambda state, robot: legacy.step(state, robot, "constant_velocity")
    )
    summary = evaluate_trial(
        predictors, legacy, trajectories, splits, mesh, base, output / "evaluation"
    )
    publish_metrics(output / "evaluation", report / "evaluation")
    write_json(report / "evaluation_summary.json", summary)
    write_json(
        report / "input_permission_checks.json",
        {
            "evaluation_native_queries": native_counts,
            "G_RAW_G0_native_queries": 0,
            "right_arrays_loaded": False,
            "no_future_soft_inputs": True,
            "within_step_tool_uses_current_x_v_only": True,
        },
    )
    write_json(
        report / "load_transfer_checks.json",
        {name: p.path.transfer_checks for name, p in pipelines.items() if hasattr(p, "path")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=VARIANTS)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text())
    report, output = ROOT / config["report_directory"], ROOT / config["output_directory"]
    torch.set_num_threads(1)
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib"))
    deadline = read(report / "budget.json")["deadline_epoch"]
    if args.evaluate_only:
        protocol = read(report / "protocol.json")
        fix = read(report / "evaluation_technical_fix.json")
        assert fix["code_path"] == str(Path(__file__).resolve().relative_to(ROOT))
        assert file_sha256(Path(__file__)) == fix["fixed_source_sha256"]
        for name, expected in {**protocol["source_hashes"], **protocol["data_hashes"]}.items():
            if name == fix["code_path"]:
                assert expected == fix["original_source_sha256"]
            else:
                assert file_sha256(ROOT / name) == expected, name
        for name, expected in fix["training_artifact_sha256_before_fix"].items():
            assert file_sha256(ROOT / name) == expected
        config = protocol["configuration"]
        ledger = read(report / "training_ledger.json")
        evaluate(config, report, output, ledger, deadline)
        for name, expected in fix["training_artifact_sha256_before_fix"].items():
            assert file_sha256(ROOT / name) == expected
        write_json(
            report / "status.json",
            {
                "status": "completed",
                "trainings": len(ledger),
                "failures": [r for r in ledger if r["status"] != "trained"],
                "evaluation_technical_repairs": 1,
                "training_restarts": 0,
                "elapsed_since_budget_start_seconds": time.time()
                - read(report / "budget.json")["wall_start_epoch"],
                "independent_test_verified": False,
            },
        )
        return
    if args.worker:
        config = read(report / "protocol.json")["configuration"]
        worker(config, args.worker, report, output, deadline)
        return
    if (report / "protocol.json").exists():
        raise RuntimeError("Frozen experiment already exists; never silently overwrite or restart")
    prepare(config, report, output, deadline)
    config = read(report / "protocol.json")["configuration"]
    pending, active, ledger = list(VARIANTS), {}, []
    while pending or active:
        if time.time() >= deadline:
            for process, log, _, _ in active.values():
                process.terminate()
                log.close()
            write_json(
                report / "status.json",
                {"status": "timeout", "ledger": ledger, "pending": pending, "active": list(active)},
            )
            return
        while pending and len(active) < 2:
            variant = pending.pop(0)
            directory = output / f"train/{variant}/attempt_01"
            directory.mkdir(parents=True)
            log = (directory / "execution.log").open("w")
            proc = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__)), "--worker", variant],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            active[proc.pid] = proc, log, variant, directory
            print(f"Started {variant}, pid={proc.pid}", flush=True)
        for pid, (proc, log, variant, directory) in list(active.items()):
            if proc.poll() is None:
                continue
            log.close()
            del active[pid]
            row = (
                read(directory / "result.json")
                if (directory / "result.json").exists()
                else {
                    "variant": variant,
                    "status": "technical_failure",
                    "exit_code": proc.returncode,
                }
            )
            ledger.append(row)
            write_json(report / "training_ledger.json", ledger)
            publish_metrics(directory, report / "training" / variant)
            if (directory / "result.json").exists():
                shutil.copy2(
                    directory / "result.json", report / "training" / variant / "result.json"
                )
            print(f"Finished {variant}: {row['status']}", flush=True)
        if active:
            time.sleep(1)
    evaluate(config, report, output, ledger, deadline)
    verify(read(report / "protocol.json"))
    write_json(
        report / "status.json",
        {
            "status": "completed",
            "trainings": len(ledger),
            "failures": [r for r in ledger if r["status"] != "trained"],
            "elapsed_since_budget_start_seconds": time.time()
            - read(report / "budget.json")["wall_start_epoch"],
            "independent_test_verified": False,
        },
    )


if __name__ == "__main__":
    main()
