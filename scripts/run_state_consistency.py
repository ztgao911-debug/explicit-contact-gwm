"""Two fixed G trainings: original supervision vs calibrated integral coupling."""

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
import yaml
from ablate_neighbor_recovery import tensor_digest
from bounded_search_data import _tensor_cache, load_search_data, validation_windows
from bounded_search_evaluation import evaluate_trial
from bounded_search_training import check_deadline, make_schedules, train_candidate
from run_bounded_search import failure_status, foundation, guarded, publish_metrics, source_files
from run_fair_mainline import native_forbidden, pipeline_for, preflight, reload_check
from state_consistency_training import train_consistent
from train_contact_response import model_for
from validate_contact_pipeline import hashes, write_json

from contact_gwm.data.gaussian_pairs import file_sha256
from contact_gwm.fair_conditioning import training_path
from contact_gwm.integral_consistency import integral_consistency_loss
from contact_gwm.state_consistency import ConsistencyRollout, trapezoid_defect

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/position_velocity_consistency_corrected.yaml"


def read(path):
    return json.loads(path.read_text())


def load_configuration(path):
    spec = yaml.safe_load(path.read_text())
    config = yaml.safe_load((ROOT / spec["base_config"]).read_text())
    config["report_directory"], config["output_directory"] = (
        spec["report_directory"],
        spec["output_directory"],
    )
    parent = read(ROOT / spec["parent_report"] / "protocol.json")
    for key in ("model", "training", "validation", "evaluation", "comparison"):
        if config[key] != parent["configuration"][key]:
            raise ValueError(f"Shared scientific settings changed: {key}")
    if (
        spec["arms"] != ["original", "consistent"]
        or spec["seed"] != 7
        or spec["condition"] != "G"
        or spec["updates"] != 2000
        or spec["maximum_trainings"] != 2
        or spec["consistency"]["weight"] != 1.0
    ):
        raise ValueError("Only the declared fixed two-arm comparison is supported")
    return spec, config, parent


def candidate(config, arm):
    return {
        "id": arm,
        "mode": "autoregressive",
        **{
            k: config["comparison"][k]
            for k in ("horizon", "learning_rate", "velocity_weight", "mesh_weight")
        },
    }


def load_case(spec, config, parent):
    objects = foundation(config)
    _, mesh, trajectories, _, _, _, _, _ = objects
    data = load_search_data(ROOT, trajectories, mesh)
    for name, count in (("ordinary_train", 600), ("branch_cache", 2160)):
        entry = parent["cache_specs"]["G"][name]
        file = ROOT / entry["path"]
        assert file_sha256(file) == entry["sha256"]
        cache = _tensor_cache(file, mesh, count)
        for key in ("features", "velocity", "target_dx", "target_dv", "neighborhood", "pinned"):
            assert torch.equal(cache[key], data[name][key])
        data[name] = cache
    return objects, data, validation_windows(trajectories, mesh, ROOT)


def verify(protocol):
    for name, digest in {
        **protocol["source_hashes"],
        **protocol["data_hashes"],
        **protocol["cache_hashes"],
    }.items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError(f"Frozen source/data/cache changed: {name}")


def prepare(spec, config, parent, config_path, report, output, deadline):
    calibration = read(ROOT / spec["central_calibration"])
    assert not calibration["accepted"] and calibration["optimizer_updates"] == 0
    assert not calibration["left_arrays_loaded"] and not calibration["right_arrays_loaded"]
    for name, digest in calibration["source_and_data_hashes"].items():
        assert file_sha256(ROOT / name) == digest, name
    for name, digest in parent["data_hashes"].items():
        assert file_sha256(ROOT / name) == digest, name
    for dependency in parent["conditioning_dependencies"].values():
        assert file_sha256(ROOT / dependency["path"]) == dependency["sha256"]
    objects, data, _ = load_case(spec, config, parent)
    _, mesh, _, _, legacy, conditions, encoder, _ = objects
    old_schedule = ROOT / "outputs/ab_training_force/run_001/schedule_7.npz"
    schedule = make_schedules(data, 7, 2000, 16)
    with np.load(old_schedule, allow_pickle=False) as saved:
        assert all(np.array_equal(value.numpy(), saved[key]) for key, value in schedule.items())
    shutil.copy2(old_schedule, output / "shared_schedule.npz")
    initial = {
        arm: tensor_digest(model_for(mesh, config["model"], {}, 7).state_dict())
        for arm in spec["arms"]
    }
    assert len(set(initial.values())) == 1
    assert initial["original"] == parent["initial_weight_sha256"]["7"]["G"]
    with patch.object(legacy.native, "query", side_effect=native_forbidden) as native:
        probes = preflight("G", objects, data, config["model"], deadline)
        model = model_for(mesh, config["model"], {}, 7)
        path = ConsistencyRollout(legacy, model, conditions, encoder, method="gaussian_geometry")
        x, v = data["branch_positions"][6, 0][None], data["branch_velocities"][6, 0][None]
        external = [[data["branch_robots"][6][t]] for t in range(3)]
        original = training_path("G", legacy, model, conditions, encoder).rollout(x, v, external)
        with path.capture_intervals() as intervals:
            observed = path.rollout(x, v, external)
        assert all(
            torch.equal(a, b)
            for left, right in zip(original, observed, strict=True)
            for a, b in zip(left, right, strict=True)
        )
        roi, pin = data["branch_roi"][6][None], data["branch_cache"]["pinned"]
        target = torch.full_like(intervals[0][0], 1e-5)
        coupled = integral_consistency_loss(*intervals[0], target, roi, pin)
        grads = torch.autograd.grad(
            coupled, (model.internal_network[4].weight, model.contact_network[4].weight)
        )
        assert all(torch.isfinite(g).all() and g[:3].norm() > 0 and g[3:].norm() > 0 for g in grads)
        cache = data["ordinary_train"]
        defect = trapezoid_defect(cache["target_dx"], cache["velocity"], cache["target_dv"])
        truth_loss = integral_consistency_loss(
            cache["target_dx"],
            cache["velocity"],
            cache["target_dv"],
            defect,
            cache["neighborhood"],
            pin,
        )
        assert truth_loss == 0
        probes.update(
            observer_forward_bitwise_equal=True,
            coupled_head_gradient_norms=[float(g.norm()) for g in grads],
            loss_on_true_endpoints_zero=True,
            native_queries=native.call_count,
        )
    old_reports = [
        ROOT / folder
        for folder in (
            "experiments/fair_mainline/run_001",
            "experiments/fair_mainline_multiseed/run_001",
            "experiments/ab_training_force/run_001",
            "experiments/unified_dynamics/run_001",
            "experiments/position_velocity_consistency/run_001",
        )
    ]
    history = hashes([p for folder in old_reports for p in folder.rglob("*") if p.is_file()])
    files = [
        *source_files(),
        config_path.resolve(),
        ROOT / spec["base_config"],
        ROOT / "tests/test_state_consistency.py",
    ]
    cache_hashes = {e["path"]: e["sha256"] for e in parent["cache_specs"]["G"].values()}
    protocol = {
        "experiment": (
            "unchanged_G_joint_state_map_with_or_without_"
            "label_defect_corrected_integral_cross_supervision"
        ),
        "experiment_configuration": spec,
        "shared_configuration": config,
        "source_hashes": hashes(files),
        "data_hashes": parent["data_hashes"],
        "cache_hashes": cache_hashes,
        "conditioning_dependencies": parent["conditioning_dependencies"],
        "historical_report_hashes": history,
        "parent_large_artifacts": read(
            ROOT / spec["parent_report"] / "large_artifact_manifest.json"
        )["ignored_large_artifacts"],
        "initial_weight_sha256": initial,
        "parameter_count_each": 45324,
        "shared_schedule_sha256": file_sha256(output / "shared_schedule.npz"),
        "central_calibration_sha256": file_sha256(ROOT / spec["central_calibration"]),
        "calibration_revision_before_any_training_or_validation_score": (
            "zero-defect global tolerance rejected; signed native defect used as LABEL only; "
            "no threshold relaxation"
        ),
        "consistency_formula": (
            "regional_CMSE((dx_hat-.01*v_current-.005*dv_hat)-native_defect)/(.001^2)"
        ),
        "additional_terms": (
            "ordinary plus mean over existing three AR intervals; "
            "paired response supervision unchanged"
        ),
        "only_arm_difference": (
            "unit-weight integral cross-supervision added to original total loss "
            "before existing x100 multiplier"
        ),
        "inference_and_model_structure_unchanged": True,
        "condition": (
            "same G geometry/point-force parameters and query policy; "
            "predicted-state-dependent values may diverge across AR models"
        ),
        "future_labels": (
            "native defect is supervision; forward receives only current predicted soft state "
            "and prescribed tool state"
        ),
        "checkpoint_selection": parent["checkpoint_selection"],
        "ranking": parent["ranking"],
        "acceptance": spec["acceptance"],
        "reference_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "right_arrays_loaded": False,
        "independent_test_verified": False,
    }
    write_json(report / "protocol.json", protocol)
    write_json(report / "preflight.json", probes)
    write_json(report / "data_loader_checks.json", data["checks"])
    write_json(
        report / "effective_configuration.json",
        {
            "seed": 7,
            "updates_each": 2000,
            "arms": spec["arms"],
            "condition": "G",
            "parameters_each": 45324,
            "training": config["training"],
            "comparison": config["comparison"],
            "consistency": spec["consistency"],
            "maximum_trainings": 2,
        },
    )
    shutil.copy2(config_path, report / "configuration.yaml")
    for name in protocol["source_hashes"]:
        file = ROOT / name
        target = output / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
    for name in ("central_sample_manifest.csv", "validation_sample_manifest.csv", "samples.json"):
        shutil.copy2(ROOT / "outputs/contact_response_training/run_001" / name, report / name)
    print("Frozen two same-initial-weight G trainings; only cross-supervision differs", flush=True)


def worker(spec, config, parent, arm, report, output, deadline):
    directory = output / "train" / arm / "attempt_01"
    result = {
        "arm": arm,
        "seed": 7,
        "status": "running",
        "artifact_directory": str(directory.relative_to(ROOT)),
        "started_epoch": time.time(),
    }
    started = time.perf_counter()
    try:
        protocol = read(report / "protocol.json")
        verify(protocol)
        assert file_sha256(output / "shared_schedule.npz") == protocol["shared_schedule_sha256"]
        objects, data, windows = load_case(spec, config, parent)
        _, mesh, _, _, legacy, conditions, encoder, _ = objects
        with np.load(output / "shared_schedule.npz", allow_pickle=False) as saved:
            schedules = {key: torch.from_numpy(saved[key].copy()) for key in saved.files}
        model = model_for(mesh, config["model"], {}, 7)
        assert tensor_digest(model.state_dict()) == protocol["initial_weight_sha256"][arm]
        with patch.object(legacy.native, "query", side_effect=native_forbidden) as native:
            settings = {**config["training"], "seed": 7}
            if arm == "original":
                trained = train_candidate(
                    model,
                    legacy,
                    conditions,
                    encoder,
                    data,
                    windows,
                    mesh,
                    candidate(config, arm),
                    settings,
                    schedules,
                    directory,
                    deadline,
                    path=training_path("G", legacy, model, conditions, encoder),
                )
            else:
                path = ConsistencyRollout(
                    legacy, model, conditions, encoder, method="gaussian_geometry"
                )
                trained = train_consistent(
                    model,
                    path,
                    data,
                    windows,
                    mesh,
                    candidate(config, arm),
                    settings,
                    schedules,
                    directory,
                    deadline,
                )
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "architecture": config["model"],
                    "arm": arm,
                    "training": trained,
                },
                directory / "checkpoint.pt",
            )
            _, reloaded = reload_check(
                "G", model, directory / "checkpoint.pt", objects, config["model"]
            )
            assert native.call_count == 0
        result.update(status="trained", training=trained, reload=reloaded, actual_native_queries=0)
    except Exception as error:
        result.update(
            status=failure_status(error), error=str(error), traceback=traceback.format_exc()
        )
    result.update(elapsed_seconds=time.perf_counter() - started, completed_epoch=time.time())
    write_json(directory / "result.json", result)
    print(json.dumps(result), flush=True)


def evaluate(spec, config, parent, ledger, report, output, deadline):
    objects, _, _ = load_case(spec, config, parent)
    base, mesh, trajectories, splits, legacy, conditions, _, _ = objects
    records, reloads = [], []
    with patch.object(legacy.native, "query", side_effect=native_forbidden) as native:
        for stage in spec["evaluation_stages"]:
            check_deadline(deadline)
            folder = output / "evaluation" / stage
            if (folder / "evaluation_summary.json").exists():
                assessment = read(folder / "evaluation_summary.json")
            else:
                predictors = {}
                for record in ledger:
                    if record["status"] != "trained":
                        continue
                    arm = record["arm"]
                    file = (
                        ROOT
                        / record["artifact_directory"]
                        / ("selected_weights.pt" if stage == "selected" else "exact_2000.pt")
                    )
                    model = model_for(mesh, config["model"], {}, 7)
                    model.load_state_dict(
                        torch.load(file, weights_only=False, map_location="cpu")["model_state"],
                        strict=True,
                    )
                    model.eval().requires_grad_(False)
                    # Both arms use the very same historical inference class.
                    predictors[arm] = guarded(
                        pipeline_for("G", legacy, model, conditions).step, deadline
                    )
                    reloads.append(
                        {
                            "stage": stage,
                            "arm": arm,
                            "weight_sha256": file_sha256(file),
                            "model_tensor_sha256": tensor_digest(model.state_dict()),
                            "same_inference_class": True,
                        }
                    )
                predictors["CV"] = guarded(
                    lambda state, robot: legacy.step(state, robot, "constant_velocity"), deadline
                )
                assessment = evaluate_trial(
                    predictors, legacy, trajectories, splits, mesh, base, folder
                )
            publish_metrics(folder, report / "evaluation" / stage)
            records.append(
                {"stage": stage, "status": "completed", "per_method": assessment["per_method"]}
            )
            write_json(report / "evaluation_ledger.json", records)
            print(f"Completed full {stage} evaluation", flush=True)
    write_json(report / "reload_evaluation_weights.json", reloads)
    write_json(
        report / "input_permission_checks.json",
        {
            "training_native_queries": sum(r.get("actual_native_queries", 0) for r in ledger),
            "evaluation_native_queries": native.call_count,
            "same_G_current_input_permissions": True,
            "future_native_defects_only_supervision": True,
            "right_arrays_loaded": False,
            "independent_test_verified": False,
        },
    )


def master(spec, config, parent, config_path, report, output, resume):
    report.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    budget_path = report / "budget.json"
    if not budget_path.exists():
        started = time.time()
        write_json(
            budget_path,
            {
                "wall_start_epoch": started,
                "deadline_epoch": started + spec["wall_clock_budget_seconds"],
                "budget_seconds": spec["wall_clock_budget_seconds"],
                "maximum_trainings": 2,
                "updates_each": 2000,
                "seed": 7,
            },
        )
    deadline = read(budget_path)["deadline_epoch"]
    check_deadline(deadline)
    if not (report / "protocol.json").exists():
        prepare(spec, config, parent, config_path, report, output, deadline)
    elif not resume:
        raise RuntimeError(
            "Existing run cannot be overwritten; use --resume only for the same budget"
        )
    verify(read(report / "protocol.json"))
    active, ledger = {}, []
    try:
        for arm in spec["arms"]:
            directory = output / "train" / arm / "attempt_01"
            if (directory / "result.json").exists():
                ledger.append(read(directory / "result.json"))
                continue
            directory.mkdir(parents=True, exist_ok=False)
            log = (directory / "execution.log").open("w")
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--config",
                    str(config_path),
                    "--worker",
                    "--arm",
                    arm,
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            active[process.pid] = process, log, arm, directory
            print(f"Started {arm}, pid={process.pid}", flush=True)
        while active:
            check_deadline(deadline)
            for pid, (process, log, arm, directory) in list(active.items()):
                if process.poll() is None:
                    continue
                log.close()
                record = (
                    read(directory / "result.json")
                    if (directory / "result.json").exists()
                    else {
                        "arm": arm,
                        "status": "technical_failure",
                        "error": f"Worker exit {process.returncode}",
                        "artifact_directory": str(directory.relative_to(ROOT)),
                    }
                )
                ledger.append(record)
                write_json(report / "training_ledger.json", ledger)
                publish_metrics(directory, report / "training" / arm)
                shutil.copy2(
                    directory / "execution.log", report / "training" / arm / "execution.log"
                )
                del active[pid]
                print(f"Finished {arm}: {record['status']}", flush=True)
            if active:
                time.sleep(1)
    finally:
        for process, log, _, _ in active.values():
            process.terminate()
            process.wait(timeout=15)
            log.close()
    evaluate(spec, config, parent, ledger, report, output, deadline)
    write_json(
        report / "status.json",
        {
            "status": "completed",
            "trainings_started": len(ledger),
            "trainings_completed": sum(r["status"] == "trained" for r in ledger),
            "failures": [r for r in ledger if r["status"] != "trained"],
            "wall_elapsed_seconds": time.time() - read(budget_path)["wall_start_epoch"],
            "independent_test_verified": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--arm", choices=("original", "consistent"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    spec, config, parent = load_configuration(args.config)
    report, output = ROOT / config["report_directory"], ROOT / config["output_directory"]
    torch.set_num_threads(1)
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib"))
    if args.worker:
        if args.arm is None:
            raise ValueError("An explicit arm is required")
        worker(
            spec,
            config,
            parent,
            args.arm,
            report,
            output,
            read(report / "budget.json")["deadline_epoch"],
        )
    else:
        master(spec, config, parent, args.config, report, output, args.resume)


if __name__ == "__main__":
    main()
