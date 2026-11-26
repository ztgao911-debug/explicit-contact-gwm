"""Four frozen CPU controls: G velocity inputs x response-unit normalization."""

from __future__ import annotations

import argparse
import json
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
from ablate_neighbor_recovery import tensor_digest
from bounded_search_data import validation_windows
from bounded_search_evaluation import evaluate_trial
from bounded_search_training import check_deadline
from contact_velocity_data import load_base, use_caches
from prepare_contact_velocity_response import CONFIG, configuration, prepare, read
from run_bounded_search import failure_status, guarded, publish_metrics, source_files
from run_fair_mainline import native_forbidden
from train_contact_response import model_for
from train_contact_velocity_response import train
from validate_contact_pipeline import hashes, write_json

from contact_gwm.contact_velocity import (
    expand_original_model,
    velocity_pipeline,
    velocity_training_path,
)
from contact_gwm.data.gaussian_pairs import file_sha256

ROOT = Path(__file__).resolve().parents[1]


def build(mesh, config, output):
    original = model_for(mesh, config["model"], {}, 7)
    model = expand_original_model(original)
    saved = torch.load(output / "common_initial_weights.pt", weights_only=False, map_location="cpu")
    model.load_state_dict(saved["model_state"], strict=True)
    return model


def verify(protocol):
    for category in ("source_hashes", "data_hashes", "prepared_artifact_hashes"):
        for name, digest in protocol[category].items():
            if file_sha256(ROOT / name) != digest:
                raise ValueError(f"Frozen {category} changed: {name}")


def preflight(objects, data, config, output):
    _, mesh, _, _, legacy, conditions, encoder, _ = objects
    model = build(mesh, config, output)
    path = velocity_training_path(legacy, model, conditions, encoder, True)
    case = next(
        i
        for i, row in enumerate(data["branch_manifest"])
        if row["variant"] == "base" and data["branch_cache"]["gates"][20 * i].max() > 0
    )
    x = data["branch_positions"][case, 0][None].clone().requires_grad_(True)
    v = data["branch_velocities"][case, 0][None].clone().requires_grad_(True)
    robots = [[data["branch_robots"][case][t]] for t in range(3)]
    states = [(x, v)]
    first_context = None
    for t, inputs in enumerate(robots):
        states.append(path.step(*states[-1], inputs))
        if t == 0:
            first_context = path.last_context
    loss = (states[-1][0] - data["branch_positions"][case, 3]).square().mean() / 0.001**2
    loss = loss + (states[-1][1] - data["branch_velocities"][case, 3]).square().mean() / 0.1**2
    gx, gv = torch.autograd.grad(loss, states[1], retain_graph=True)
    assert torch.isfinite(gx).all() and torch.isfinite(gv).all() and gx.norm() > 0 and gv.norm() > 0
    feature_grad = torch.autograd.grad(first_context[..., 36:40].sum(), v)[0]
    assert torch.isfinite(feature_grad).all() and feature_grad.norm() > 0
    pipe = velocity_pipeline(legacy, model, conditions, encoder, True)
    inference = pipe.step(
        legacy.gaussian_state(x[0].detach().numpy(), v[0].detach().numpy()), robots[0][0]
    ).state
    assert torch.equal(inference.centers, states[1][0][0].detach())
    assert torch.equal(inference.velocities, states[1][1][0].detach())
    return {
        "terminal_to_first_position_gradient_norm": float(gx.norm()),
        "terminal_to_first_velocity_gradient_norm": float(gv.norm()),
        "new_features_to_current_velocity_gradient_norm": float(feature_grad.norm()),
        "central_current_contact_case": case,
        "train_inference_bitwise_equal": True,
        "no_optimizer_steps": True,
    }


def freeze(spec, config, parent, report, output, deadline):
    prepared = prepare()
    objects, data = load_base(config, parent)
    _, mesh, _, _, legacy, _, _, _ = objects
    with patch.object(legacy.native, "query", side_effect=native_forbidden) as guard:
        probes = preflight(objects, data, config, output)
        assert guard.call_count == 0
    sources = [
        *source_files(),
        CONFIG,
        ROOT / spec["base_config"],
        ROOT / "tests/test_contact_velocity_response.py",
    ]
    old_reports = [
        p for p in (ROOT / "experiments").rglob("*") if p.is_file() and not p.is_relative_to(report)
    ]
    historical = hashes(old_reports)
    historical.update(hashes([ROOT / "README.md", ROOT / "docs/formula-audit.md"]))
    big = {}
    for folder in (
        "fair_mainline/run_001",
        "ab_training_force/run_001",
        "unified_dynamics/run_001",
        "position_velocity_consistency/run_002",
    ):
        file = ROOT / "experiments" / folder / "large_artifact_manifest.json"
        if file.exists():
            big.update(read(file)["ignored_large_artifacts"])
    for name, entry in big.items():
        assert file_sha256(ROOT / name) == entry["sha256"], name
    prepared_files = [
        output / "common_initial_weights.pt",
        output / "shared_schedule.npz",
        output / "response_units.npz",
        report / "response_units.json",
        report / "rules_before_diagnosis.json",
    ]
    prepared_files.extend(
        ROOT / s["path"] for group in prepared["cache_specs"].values() for s in group.values()
    )
    protocol = {
        "experiment_configuration": spec,
        "shared_configuration": config,
        "source_hashes": hashes(sources),
        "data_hashes": prepared["dependencies"],
        "prepared_artifact_hashes": hashes(prepared_files),
        "historical_report_hashes": historical,
        "historical_large_artifacts": big,
        "cache_specs": prepared["cache_specs"],
        "initial_parameter_sha256_all_arms": {
            arm: prepared["initial_state_sha256"] for arm in spec["arms"]
        },
        "parameter_count_each": 45836,
        "new_columns_initially_zero": [36, 37, 38, 39],
        "old_spatial_columns_moved_from_to": [[36, 54], [40, 58]],
        "inactive_new_input_weights_Base_R": 512,
        "same_nominal_not_same_effective_input_capacity": True,
        "frozen_before_any_new_left_evaluation": True,
        "diagnostic_done_before_training": prepared["diagnostic_status"],
        "checkpoint_selection": parent["checkpoint_selection"],
        "ranking": parent["ranking"],
        "initial_commit": (report / "reference_head.txt").read_text().strip(),
        "commit_at_freeze": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "workspace_before": (report / "workspace_before.txt").read_text(),
        "workspace_at_freeze": subprocess.check_output(["git", "status", "--short"], text=True),
        "input_permissions": (
            "current predicted soft x/v; prescribed current actual/command tool input; "
            "fixed geometry/normals/barycentrics; attached current material velocity; "
            "no future labels in forward"
        ),
        "no_consistency_no_new_force_no_new_state_update": True,
        "right_arrays_loaded": False,
        "independent_test_verified": False,
        "budget": read(report / "budget.json"),
    }
    write_json(report / "preflight.json", probes)
    write_json(report / "protocol.json", protocol)
    for name in protocol["source_hashes"]:
        target = output / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    for name in (
        "central_sample_manifest.csv",
        "validation_sample_manifest.csv",
        "train_pair_samples.csv",
        "samples.json",
    ):
        shutil.copy2(ROOT / "outputs/contact_response_training/run_001" / name, report / name)
    write_json(
        report / "effective_configuration.json",
        {
            "arms": spec["arms"],
            "seed": 7,
            "updates_each": 2000,
            "batch_size": 16,
            "horizon": 3,
            "model": config["model"],
            "training": config["training"],
            "velocity_channels": spec["velocity_channels"],
            "response_units": spec["response_units"],
            "parameter_count_each": 45836,
            "unused_inherited_AB_fields": [
                "experiments",
                "comparison.variants",
                "comparison.evaluation_methods",
            ],
            "consistency_loss_used": False,
        },
    )
    check_deadline(deadline)
    print("Frozen Base/V/R/VR protocol, common initialization, scales and batches", flush=True)


def worker(spec, config, parent, arm, report, output, deadline):
    directory = output / "train" / arm / "attempt_01"
    result = {
        "arm": arm,
        "seed": 7,
        "attempt": 1,
        "status": "running",
        "started_epoch": time.time(),
        "artifact_directory": str(directory.relative_to(ROOT)),
    }
    started = time.perf_counter()
    try:
        protocol = read(report / "protocol.json")
        verify(protocol)
        objects, source = load_base(config, parent)
        _, mesh, trajectories, _, legacy, conditions, encoder, _ = objects
        enabled = arm in spec["velocity_arms"]
        data = use_caches(source, protocol["cache_specs"], enabled)
        model = build(mesh, config, output)
        assert (
            tensor_digest(model.state_dict()) == protocol["initial_parameter_sha256_all_arms"][arm]
        )
        with np.load(output / "shared_schedule.npz", allow_pickle=False) as a:
            schedules = {k: torch.from_numpy(a[k].copy()) for k in a.files}
        with np.load(output / "response_units.npz", allow_pickle=False) as a:
            units = (
                {k: torch.from_numpy(a[k].copy()) for k in a.files}
                if arm in spec["normalized_response_arms"]
                else None
            )
        windows = validation_windows(trajectories, mesh, ROOT)
        with patch.object(legacy.native, "query", side_effect=native_forbidden) as guard:
            path = velocity_training_path(legacy, model, conditions, encoder, enabled)
            fitted = train(
                model, path, data, windows, mesh, config, schedules, units, directory, deadline, arm
            )
            torch.save(
                {"model_state": model.state_dict(), "arm": arm, "training": fitted},
                directory / "checkpoint.pt",
            )
            loaded = build(mesh, config, output)
            loaded.load_state_dict(
                torch.load(directory / "checkpoint.pt", weights_only=False)["model_state"]
            )
            pipes = [
                velocity_pipeline(legacy, m, conditions, encoder, enabled) for m in (model, loaded)
            ]
            array, begin = trajectories["center_deep"], 75
            states = [
                legacy.gaussian_state(
                    array["node_position_world"][begin], array["node_velocity_world"][begin]
                )
                for _ in pipes
            ]
            from contact_gwm.pinned_contact_pipeline import IndenterInput

            for t in range(begin, begin + 20):
                robot = IndenterInput.from_arrays(array, t)
                states = [p.step(s, robot).state for p, s in zip(pipes, states, strict=True)]
                assert torch.equal(states[0].centers, states[1].centers)
                assert torch.equal(states[0].velocities, states[1].velocities)
            assert guard.call_count == 0
        verify(protocol)
        result.update(
            status="trained",
            training=fitted,
            twenty_step_reload_bitwise_equal=True,
            actual_native_queries=0,
            torch_threads=torch.get_num_threads(),
        )
    except Exception as error:
        result.update(
            status=failure_status(error), error=str(error), traceback=traceback.format_exc()
        )
    result.update(elapsed_seconds=time.perf_counter() - started, completed_epoch=time.time())
    write_json(directory / "result.json", result)
    print(json.dumps(result), flush=True)


def evaluate(spec, config, parent, ledger, report, output, deadline):
    objects, _ = load_base(config, parent)
    base, mesh, trajectories, splits, legacy, conditions, encoder, _ = objects
    evaluations = []
    with patch.object(legacy.native, "query", side_effect=native_forbidden) as guard:
        for stage in spec["evaluation_stages"]:
            check_deadline(deadline)
            folder = output / "evaluation" / stage
            if (folder / "evaluation_summary.json").exists():
                assessment = read(folder / "evaluation_summary.json")
            else:
                predictors = {}
                for row in ledger:
                    if row["status"] != "trained":
                        continue
                    model = build(mesh, config, output)
                    file = (
                        ROOT
                        / row["artifact_directory"]
                        / ("selected_weights.pt" if stage == "selected" else "exact_2000.pt")
                    )
                    model.load_state_dict(
                        torch.load(file, weights_only=False)["model_state"], strict=True
                    )
                    model.eval().requires_grad_(False)
                    pipe = velocity_pipeline(
                        legacy, model, conditions, encoder, row["arm"] in spec["velocity_arms"]
                    )
                    predictors[row["arm"]] = guarded(pipe.step, deadline)
                predictors["CV"] = guarded(
                    lambda s, r: legacy.step(s, r, "constant_velocity"), deadline
                )
                assessment = evaluate_trial(
                    predictors, legacy, trajectories, splits, mesh, base, folder
                )
            publish_metrics(folder, report / "evaluation" / stage)
            evaluations.append(
                {"stage": stage, "status": "completed", "per_method": assessment["per_method"]}
            )
            write_json(report / "evaluation_ledger.json", evaluations)
            print(f"Completed {stage}, all available arms and CV", flush=True)
        write_json(
            report / "input_permission_checks.json",
            {
                "native_queries_evaluation": guard.call_count,
                "native_queries_training": sum(r.get("actual_native_queries", 0) for r in ledger),
                "right_arrays_loaded": False,
                "velocity_feature_gradient": (
                    "attached current node v; geometry/normals/barycentrics detached"
                ),
                "future_labels_only_supervision": True,
                "independent_test_verified": False,
            },
        )


def master(spec, config, parent, report, output, deadline, resume):
    if not (report / "protocol.json").exists():
        freeze(spec, config, parent, report, output, deadline)
    elif not resume:
        raise RuntimeError("Run frozen; use --resume for same budget, not a new training")
    verify(read(report / "protocol.json"))
    pending, ledger, active = [], [], {}
    for arm in spec["arms"]:
        directory = output / "train" / arm / "attempt_01"
        if (directory / "result.json").exists():
            ledger.append(read(directory / "result.json"))
        elif directory.exists():
            raise RuntimeError(f"Interrupted attempt requires explicit investigation: {directory}")
        else:
            pending.append(arm)
    try:
        while pending or active:
            check_deadline(deadline)
            while pending and len(active) < 2:
                arm = pending.pop(0)
                directory = output / "train" / arm / "attempt_01"
                directory.mkdir(parents=True)
                log = (directory / "execution.log").open("w")
                env = {
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "VECLIB_MAXIMUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                }
                process = subprocess.Popen(
                    [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", "--arm", arm],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
                active[process.pid] = process, log, arm, directory
                print(f"Started {arm}, pid={process.pid}", flush=True)
            for pid, (process, log, arm, directory) in list(active.items()):
                if process.poll() is None:
                    continue
                log.close()
                result = (
                    read(directory / "result.json")
                    if (directory / "result.json").exists()
                    else {
                        "arm": arm,
                        "status": "technical_failure",
                        "error": f"Worker exit {process.returncode}",
                        "artifact_directory": str(directory.relative_to(ROOT)),
                    }
                )
                ledger.append(result)
                publish_metrics(directory, report / "training" / arm)
                for name in ("result.json", "output_saturation.csv", "execution.log"):
                    if (directory / name).exists():
                        shutil.copy2(directory / name, report / "training" / arm / name)
                write_json(report / "training_ledger.json", ledger)
                del active[pid]
                print(f"Finished {arm}: {result['status']}", flush=True)
            if active:
                time.sleep(1)
    finally:
        for process, log, arm, directory in active.values():
            process.terminate()
            process.wait(timeout=15)
            log.close()
            result = {
                "arm": arm,
                "status": "timeout" if time.time() >= deadline else "technical_interruption",
                "artifact_directory": str(directory.relative_to(ROOT)),
                "completed_updates_unknown": True,
                "partial_logs_and_snapshots_preserved": True,
            }
            write_json(directory / "result.json", result)
            ledger.append(result)
        if ledger:
            write_json(report / "training_ledger.json", ledger)
    evaluate(spec, config, parent, ledger, report, output, deadline)
    write_json(
        report / "status.json",
        {
            "status": "completed",
            "trainings_started": len(ledger),
            "trainings_completed": sum(r["status"] == "trained" for r in ledger),
            "failures": [r for r in ledger if r["status"] != "trained"],
            "technical_retries": 0,
            "algorithm_retries": 0,
            "wall_elapsed_seconds": time.time() - read(report / "budget.json")["wall_start_epoch"],
            "initial_read_allowance_included_seconds": 180,
            "independent_test_verified": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--arm", choices=("Base", "V", "R", "VR"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec, config, parent = configuration()
    report, output = ROOT / spec["report_directory"], ROOT / spec["output_directory"]
    deadline = read(report / "budget.json")["deadline_epoch"]
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib"))
    if args.worker:
        worker(spec, config, parent, args.arm, report, output, deadline)
    else:
        try:
            master(spec, config, parent, report, output, deadline, args.resume)
        except Exception as error:
            write_json(
                report / "execution_interruption.json",
                {
                    "status": failure_status(error),
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                    "epoch": time.time(),
                    "budget_not_reset": True,
                },
            )
            raise


if __name__ == "__main__":
    main()
