"""Central no-update diagnosis and immutable data/initialization preparation."""

from __future__ import annotations

import json
import os
import shutil
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from ablate_neighbor_recovery import tensor_digest
from bounded_search_training import check_deadline, make_schedules
from contact_velocity_data import central_units, load_base, make_caches
from contact_velocity_diagnostics import diagnose
from run_fair_mainline import native_forbidden
from train_contact_response import model_for
from validate_contact_pipeline import hashes, write_csv, write_json

from contact_gwm.contact_velocity import expand_original_model
from contact_gwm.data.gaussian_pairs import file_sha256

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/contact_velocity_response.yaml"


def read(path):
    return json.loads(path.read_text())


def configuration():
    spec = yaml.safe_load(CONFIG.read_text())
    config = yaml.safe_load((ROOT / spec["base_config"]).read_text())
    config["report_directory"], config["output_directory"] = (
        spec["report_directory"],
        spec["output_directory"],
    )
    parent = read(ROOT / spec["parent_report"] / "protocol.json")
    for key in ("model", "training", "validation", "evaluation", "comparison"):
        assert config[key] == parent["configuration"][key]
    assert spec["arms"] == ["Base", "V", "R", "VR"] and spec["maximum_trainings"] == 4
    assert spec["seed"] == 7 and spec["updates"] == 2000
    return spec, config, parent


def prepare():
    spec, config, parent = configuration()
    report, output = ROOT / spec["report_directory"], ROOT / spec["output_directory"]
    deadline = read(report / "budget.json")["deadline_epoch"]
    check_deadline(deadline)
    if (report / "preparation.json").exists():
        saved = read(report / "preparation.json")
        assert saved["configuration"] == spec
        for name, digest in saved["dependencies"].items():
            assert file_sha256(ROOT / name) == digest, name
        return saved
    if (report / "protocol.json").exists():
        raise RuntimeError("Preparation cannot replace a frozen protocol")
    write_json(report / "rules_before_diagnosis.json", spec)
    for name, digest in parent["data_hashes"].items():
        assert file_sha256(ROOT / name) == digest, name
    objects, data = load_base(config, parent)
    _, mesh, _, _, legacy, _, _, _ = objects
    units, scales, pair_rows = central_units(data)
    write_csv(report / "response_units.csv", scales)
    write_json(
        report / "response_units.json",
        {
            "rows": scales,
            "source": "all90 independent central initial pairs",
            "position_floor_m": 1e-6,
            "velocity_floor_m_s": 1e-4,
            "floors_are_numeric_settings_not_noise_measurements": True,
            "left_labels_used": False,
            "right_arrays_loaded": False,
        },
    )
    write_csv(report / "initial_pair_manifest.csv", pair_rows)
    np.savez_compressed(output / "response_units.npz", **{k: v.numpy() for k, v in units.items()})
    original = model_for(mesh, config["model"], {}, 7)
    common = expand_original_model(original)
    assert sum(p.numel() for p in common.parameters()) == 45836
    torch.save(
        {
            "model_state": common.state_dict(),
            "original_initial_sha256": tensor_digest(original.state_dict()),
            "common_initial_sha256": tensor_digest(common.state_dict()),
        },
        output / "common_initial_weights.pt",
    )
    schedules = make_schedules(data, 7, 2000, 16)
    source_schedule = ROOT / "outputs/ab_training_force/run_001/schedule_7.npz"
    with np.load(source_schedule, allow_pickle=False) as saved:
        assert all(np.array_equal(saved[k], v.numpy()) for k, v in schedules.items())
    shutil.copy2(source_schedule, output / "shared_schedule.npz")
    started = time.perf_counter()
    history_file = ROOT / spec["historical_checkpoint"]
    with patch.object(legacy.native, "query", side_effect=native_forbidden) as guard:
        if history_file.exists():
            history = model_for(mesh, config["model"], {}, 7)
            saved = torch.load(history_file, weights_only=False, map_location="cpu")
            assert saved["selected_step"] == 500
            history.load_state_dict(saved["model_state"], strict=True)
            diagnostic = diagnose(
                history,
                objects,
                data,
                units,
                pair_rows,
                {**config["training"], "velocity_weight": 0.5},
                report,
                deadline,
            )
            diagnostic.update(
                checkpoint_path=str(history_file.relative_to(ROOT)),
                checkpoint_sha256=file_sha256(history_file),
                selected_step=500,
            )
            write_json(report / "central_diagnostic_checks.json", diagnostic)
        else:
            diagnostic = {
                "status": "missing_historical_checkpoint",
                "path": str(history_file),
                "optimizer_steps": 0,
                "diagnostic_not_fabricated": True,
            }
            write_json(report / "central_diagnostic_checks.json", diagnostic)
        caches = output / "caches"
        caches.mkdir(exist_ok=True)
        specs = make_caches(objects, data, common, caches, deadline)
        assert guard.call_count == 0
    dependencies = dict(parent["data_hashes"])
    dependencies.update({e["path"]: e["sha256"] for e in parent["cache_specs"]["G"].values()})
    dependencies.update(
        {e["path"]: e["sha256"] for e in parent["conditioning_dependencies"].values()}
    )
    dependencies.update(
        hashes(
            [CONFIG, ROOT / spec["base_config"], history_file]
            if history_file.exists()
            else [CONFIG, ROOT / spec["base_config"]]
        )
    )
    prepared = {
        "configuration": spec,
        "dependencies": dependencies,
        "cache_specs": specs,
        "initial_state_sha256": tensor_digest(common.state_dict()),
        "original_initial_sha256": tensor_digest(original.state_dict()),
        "initial_file_sha256": file_sha256(output / "common_initial_weights.pt"),
        "shared_schedule_sha256": file_sha256(output / "shared_schedule.npz"),
        "response_units_sha256": file_sha256(output / "response_units.npz"),
        "diagnostic_status": diagnostic["status"],
        "native_queries": 0,
        "data_checks": data["checks"],
        "core36_gates_features_bitwise_equal_for_all2760_central_pairs": True,
        "elapsed_seconds_diagnostic_and_reencoding": time.perf_counter() - started,
    }
    write_json(report / "preparation.json", prepared)
    shutil.copy2(CONFIG, report / "configuration.yaml")
    print(
        json.dumps(
            {
                k: v
                for k, v in prepared.items()
                if k not in ("dependencies", "cache_specs", "configuration")
            },
            indent=2,
        ),
        flush=True,
    )
    return prepared


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    try:
        prepare()
    except Exception as error:
        report = ROOT / "experiments/contact_velocity_response/run_001"
        attempt = len(list(report.glob("preparation_failure_*.json"))) + 1
        write_json(
            report / f"preparation_failure_{attempt:02d}.json",
            {
                "error": str(error),
                "traceback": traceback.format_exc(),
                "optimizer_updates": 0,
                "epoch": time.time(),
                "budget_not_reset": True,
            },
        )
        raise


if __name__ == "__main__":
    main()
