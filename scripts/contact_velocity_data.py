"""Verified central labels, old G contexts, and fresh material-velocity caches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from bounded_search_data import _tensor_cache, load_search_data
from bounded_search_training import check_deadline
from run_bounded_search import foundation
from validate_contact_pipeline import write_json

from contact_gwm.contact_velocity import velocity_pipeline
from contact_gwm.data.gaussian_pairs import file_sha256
from contact_gwm.pinned_contact_pipeline import IndenterInput
from contact_gwm.response_units import TYPES, calibrate_response_units

ROOT = Path(__file__).resolve().parents[1]


def load_base(config, parent):
    objects = foundation(config)
    _, mesh, trajectories, _, _, _, _, _ = objects
    source = load_search_data(ROOT, trajectories, mesh)
    for name, count in (("ordinary_train", 600), ("branch_cache", 2160)):
        spec = parent["cache_specs"]["G"][name]
        assert file_sha256(ROOT / spec["path"]) == spec["sha256"]
        cache = _tensor_cache(ROOT / spec["path"], mesh, count)
        assert all(
            torch.equal(cache[k], source[name][k]) for k in cache if k not in ("context", "gates")
        )
        source[name] = cache
    return objects, source


def central_units(data):
    pairs, manifest = data["pairs"], data["branch_manifest"]
    ids, labels_x, labels_v, rows = [], [], [], []
    for i, (b, v) in enumerate(zip(pairs["base_index"], pairs["variant_index"], strict=True)):
        bi, vi = int(b) // 20, int(v) // 20
        record = manifest[vi]
        assert record["split"] == "train" and record["trajectory"] in (
            "center_shallow",
            "center_deep",
        )
        assert manifest[bi]["variant"] == "base"
        dx = data["branch_positions"][vi, 1] - data["branch_positions"][bi, 1]
        dv = data["branch_velocities"][vi, 1] - data["branch_velocities"][bi, 1]
        assert torch.equal(dx.float(), pairs["target_dx"][i])
        assert torch.equal(dv.float(), pairs["target_dv"][i])
        ids.append(TYPES.index(record["variant"]))
        labels_x.append(dx)
        labels_v.append(dv)
        rows.append(
            {
                "pair_index": i,
                "base_index": int(b),
                "variant_index": int(v),
                "trajectory": record["trajectory"],
                "frame": int(record["frame"]),
                "type": record["variant"],
            }
        )
    assert len(ids) == 90
    units, scales = calibrate_response_units(
        torch.stack(labels_x),
        torch.stack(labels_v),
        torch.tensor(ids),
        data["branch_cache"]["pinned"],
    )
    return units, scales, rows


@torch.no_grad()
def make_caches(objects, data, common, output, deadline):
    _, mesh, trajectories, _, legacy, conditions, encoder, _ = objects
    pipe = velocity_pipeline(legacy, common, conditions, encoder, True)
    samples = json.loads(
        (ROOT / "outputs/contact_response_training/run_001/samples.json").read_text()
    )
    ordinary = [s for s in samples if s["split"] == "train"]
    contexts = {}
    for name, count in (("ordinary_train", 600), ("branch_cache", 2160)):
        values = []
        for i in range(count):
            check_deadline(deadline)
            if name == "ordinary_train":
                s = ordinary[i]
                arrays, t = trajectories[s["trajectory"]], int(s["frame"])
                x, v, robot = (
                    arrays["node_position_world"][t],
                    arrays["node_velocity_world"][t],
                    IndenterInput.from_arrays(arrays, t),
                )
            else:
                case, t = divmod(i, 20)
                x, v, robot = (
                    data["branch_positions"][case, t].numpy(),
                    data["branch_velocities"][case, t].numpy(),
                    data["branch_robots"][case][t],
                )
            current = pipe.current_inputs(legacy.gaussian_state(x, v), robot)
            assert torch.equal(current.context[:, :36], data[name]["context"][i])
            assert torch.equal(current.gates, data[name]["gates"][i])
            assert torch.equal(current.features, data[name]["features"][i])
            values.append(current.context)
        full = torch.stack(values)
        zero = torch.cat((full[..., :36], torch.zeros_like(full[..., 36:40])), -1)
        for label, context in (("velocity", full), ("zero", zero)):
            file = output / f"{label}_{name}.npz"
            cache = {**data[name], "context": context}
            np.savez_compressed(file, **{k: value.numpy() for k, value in cache.items()})
            contexts.setdefault(label, {})[name] = {
                "path": str(file.relative_to(ROOT)),
                "sha256": file_sha256(file),
            }
    write_json(output / "cache_specs.json", contexts)
    return contexts


def use_caches(data, specs, enabled):
    result = dict(data)
    for name, spec in specs["velocity" if enabled else "zero"].items():
        file = ROOT / spec["path"]
        assert file_sha256(file) == spec["sha256"]
        with np.load(file, allow_pickle=False) as saved:
            cache = {k: torch.from_numpy(saved[k].copy()) for k in saved.files}
        assert cache["context"].shape == (*data[name]["context"].shape[:-1], 40)
        assert torch.equal(cache["context"][..., :36], data[name]["context"])
        for key in cache:
            if key != "context":
                assert torch.equal(cache[key], data[name][key])
        result[name] = cache
    return result
