"""Freeze a central-only estimate of endpoint integration approximation error."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from joint_state_evaluation import PHASES, _masks
from validate_contact_pipeline import hashes, write_csv, write_json

from contact_gwm.data.gaussian_pairs import file_sha256, read_npz
from contact_gwm.state_consistency import calibrate_tolerance

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/position_velocity_consistency.yaml"


def configuration(path=CONFIG):
    experiment = yaml.safe_load(Path(path).read_text())
    config = yaml.safe_load((ROOT / experiment["base_config"]).read_text())
    config["report_directory"] = experiment["report_directory"]
    config["output_directory"] = experiment["output_directory"]
    config["training"]["updates"] = experiment["updates"]
    config["training"]["milestone_updates"] = experiment["milestone_updates"]
    if (
        experiment["seed"] != 7
        or experiment["condition"] != "G"
        or experiment["arms"] != ["original", "consistent"]
        or experiment["maximum_trainings"] != 2
        or experiment["updates"] != 2000
        or experiment["consistency"]["weight"] != 1.0
    ):
        raise ValueError("Keep the declared two-arm, fixed-seed, no-search comparison")
    return experiment, config


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def current_contact(native, frame):
    a, b = native["contact_offsets"][frame : frame + 2]
    force = native["contact_force_on_block_world"][a:b]
    gap = native["contact_signed_distance"][a:b, 0]
    return bool(np.any((gap <= 0) & (np.linalg.norm(force, axis=-1) > 1e-8)))


def calibrate(path=CONFIG):
    experiment, config = configuration(path)
    report, output = ROOT / config["report_directory"], ROOT / config["output_directory"]
    report.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    target = report / "integration_calibration.json"
    if target.exists():
        saved = json.loads(target.read_text())
        if saved["experiment_configuration"] != experiment:
            raise ValueError("Do not change calibration rules after reading calibration results")
        for name, digest in saved["source_and_data_hashes"].items():
            if file_sha256(ROOT / name) != digest:
                raise ValueError(f"Frozen calibration dependency changed: {name}")
        return saved
    if (report / "protocol.json").exists():
        raise RuntimeError("Cannot calibrate after freezing/training")
    write_json(report / "calibration_rules_before_data.json", experiment)
    data_root = ROOT / config["data_directory"]
    shared = ROOT / "outputs/contact_response_training/run_001"
    files = [
        data_root / "mesh.npz",
        shared / "samples.json",
        shared / "central_sample_manifest.csv",
        shared / "train_branch_cache.npz",
        Path(path).resolve(),
        Path(__file__).resolve(),
        ROOT / "src/contact_gwm/state_consistency.py",
    ]
    mesh = read_npz(data_root / "mesh.npz")
    trajectories = {}
    for name in ("center_shallow", "center_deep"):
        file = data_root / f"{name}.npz"
        files.append(file)
        trajectories[name] = read_npz(file)
    samples = [
        s for s in json.loads((shared / "samples.json").read_text()) if s["split"] == "train"
    ]
    assert len(samples) == 600
    manifests = read_csv(shared / "central_sample_manifest.csv")
    assert len(manifests) == 108
    with np.load(shared / "train_branch_cache.npz", allow_pickle=False) as cache:
        branch_roi = cache["neighborhood"].copy()
    masks = {name: _masks(arrays, mesh, 0.02) for name, arrays in trajectories.items()}
    values, rows, groups = [], [], defaultdict(list)
    settings = experiment["consistency"]
    dt = settings["dt_s"]
    pin = mesh["pinned_mask"]

    def append(x, v, roi, contact, metadata):
        dx = x[1] - x[0]
        defects = {
            "left_endpoint": dx - dt * v[0],
            "right_endpoint": dx - dt * v[1],
            "trapezoid": dx - (0.5 * dt) * (v[0] + v[1]),
        }
        values.append(defects["trapezoid"])
        for method, defect in defects.items():
            for region, mask in (("active", ~pin), ("contact_neighborhood", roi)):
                e, target_dx = defect[mask], dx[mask]
                row = {
                    **metadata,
                    "current_contact": contact,
                    "method": method,
                    "region": region,
                    "node_count": int(mask.sum()),
                    "sse_m2": float(np.square(e).sum()),
                    "displacement_sse_m2": float(np.square(target_dx).sum()),
                    "vector_rmse_um": float(np.sqrt(np.square(e).sum(-1).mean()) * 1e6),
                    "max_abs_component_um": float(np.abs(e).max() * 1e6),
                }
                rows.append(row)
                for phase in (metadata["phase"], "all"):
                    for contact_group in ("contact" if contact else "no_contact", "all"):
                        groups[metadata["source"], method, region, phase, contact_group].append(row)

    for i, sample in enumerate(samples):
        name, frame = sample["trajectory"], int(sample["frame"])
        assert name in trajectories
        arrays = trajectories[name]
        append(
            arrays["node_position_world"][frame : frame + 2],
            arrays["node_velocity_world"][frame : frame + 2],
            masks[name][frame],
            current_contact(arrays, frame),
            {
                "source": "ordinary",
                "trajectory": name,
                "frame": frame,
                "case": i,
                "step": 0,
                "variant": "ordinary",
                "phase": PHASES[int(arrays["phase_id"][frame])],
                "phase_kind": "current_recorded",
            },
        )
    for case, record in enumerate(manifests):
        assert record["split"] == "train" and record["trajectory"] in trajectories
        file = ROOT / record["file"]
        assert file_sha256(file) == record["sha256"]
        files.append(file)
        arrays = read_npz(file)
        assert np.array_equal(arrays["node_ids"], mesh["node_ids"])
        for step in range(20):
            append(
                arrays["position"][step : step + 2],
                arrays["velocity"][step : step + 2],
                branch_roi[case * 20 + step],
                current_contact(arrays, step),
                {
                    "source": "branches",
                    "trajectory": record["trajectory"],
                    "frame": int(record["frame"]),
                    "case": case,
                    "step": step,
                    "variant": record["variant"],
                    "phase": PHASES[int(record["phase_id"])],
                    "phase_kind": "branch_initial_source_phase",
                },
            )
    defects = np.asarray(values)
    assert defects.shape == (2760, 140, 3)
    audit = calibrate_tolerance(
        defects,
        pin,
        quantile=settings["quantile"],
        floor=settings["numerical_floor_m"],
        maximum=settings["maximum_tolerance_m"],
    )
    summaries = []
    for key, selected in sorted(groups.items()):
        count = sum(r["node_count"] for r in selected)
        sse = sum(r["sse_m2"] for r in selected)
        dxsse = sum(r["displacement_sse_m2"] for r in selected)
        summaries.append(
            {
                **dict(
                    zip(("source", "method", "region", "phase", "contact_group"), key, strict=True)
                ),
                "pairs": len(selected),
                "node_count": count,
                "vector_rmse_um": float(np.sqrt(sse / count) * 1e6),
                "displacement_vector_rms_um": float(np.sqrt(dxsse / count) * 1e6),
                "error_over_displacement_rms": float(np.sqrt(sse / dxsse)) if dxsse else None,
                "max_abs_component_um": max(r["max_abs_component_um"] for r in selected),
            }
        )
    np.savez_compressed(
        output / "central_integration_defects.npz",
        trapezoid_defect_m=defects,
        pinned=pin,
        tolerance_xyz_m=np.asarray(audit["tolerance_xyz_m"]),
    )
    write_csv(report / "integration_calibration_per_pair.csv", rows)
    write_csv(report / "integration_calibration_by_group.csv", summaries)
    result = {
        **audit,
        "experiment_configuration": experiment,
        "source_and_data_hashes": hashes(files),
        "formula": "dx-dt/2*(v_current+v_next)",
        "reference": "native recorded displacement, not exact continuous-time physics",
        "labels_are_instantaneous_velocities": True,
        "ordinary_pairs": 600,
        "branch_pairs": 2160,
        "left_arrays_loaded": False,
        "right_arrays_loaded": False,
        "optimizer_updates": 0,
        "no_future_quantity_is_a_model_input": True,
        "no_replay_or_new_labels": True,
    }
    write_json(target, result)
    shutil.copy2(path, report / "configuration.yaml")
    print(
        json.dumps(result | {"source_and_data_hashes": f"{len(files)} dependencies"}, indent=2),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    result = calibrate(args.config)
    if not result["accepted"]:
        raise SystemExit(
            "Declared approximation tolerance exceeded; no training authorized by protocol"
        )


if __name__ == "__main__":
    main()
