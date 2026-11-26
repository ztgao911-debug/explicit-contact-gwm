"""Read-only independent checks on the completed four-arm experiment."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from ablate_neighbor_recovery import tensor_digest
from bounded_search_training import branch_window_loss
from contact_velocity_data import load_base, use_caches
from contact_velocity_diagnostics import rng_digest
from prepare_contact_velocity_response import configuration
from report_contact_velocity_response import metric_row, read, rows, save_json
from run_contact_velocity_response import build, verify
from run_fair_mainline import native_forbidden
from verify_bounded_search import independent_physics

from contact_gwm.contact_velocity import velocity_training_path
from contact_gwm.paired_contact_response import predict_cache
from contact_gwm.response_units import TYPES, response_loss

ROOT = Path(__file__).resolve().parents[1]
SPEC = configuration()[0]
REPORT = ROOT / SPEC["report_directory"]
OUTPUT = ROOT / SPEC["output_directory"]


def contact_scores(mesh):
    """Independent current-contact selection and node-SSE pooling from saved x/v."""
    records = []
    for stage in ("selected", "exact_2000"):
        folder = OUTPUT / "evaluation" / stage / "ordinary"
        metrics = rows(folder / "one_step_metrics.csv")
        with np.load(folder / "one_step_predictions.npz", allow_pickle=False) as saved:
            for method in ("Base", "V", "R", "VR", "CV"):
                for region in ("active", "contact_neighborhood"):
                    px, pv, count, frames = 0.0, 0.0, 0, 0
                    for name in ("left_shallow", "left_deep"):
                        file = ROOT / "data/mujoco_soft_pilot/pilot_001" / f"{name}.npz"
                        with np.load(file, allow_pickle=False) as truth:
                            for t in range(300):
                                a, b = truth["contact_offsets"][t : t + 2]
                                gap = truth["contact_signed_distance"][a:b, 0]
                                force = truth["contact_force_on_block_world"][a:b]
                                if not np.any((gap <= 0) & (np.linalg.norm(force, axis=1) > 1e-8)):
                                    continue
                                mask = (
                                    ~mesh["pinned_mask"].astype(bool)
                                    if region == "active"
                                    else saved[f"{name}__contact_neighborhood_mask"][t]
                                )
                                dx = (
                                    saved[f"{name}__{method}__next_position"][t]
                                    - truth["node_position_world"][t + 1]
                                )
                                dv = (
                                    saved[f"{name}__{method}__next_velocity"][t]
                                    - truth["node_velocity_world"][t + 1]
                                )
                                px += np.square(dx[mask]).sum()
                                pv += np.square(dv[mask]).sum()
                                count += int(mask.sum())
                                frames += 1
                    x, v = math.sqrt(px / count) * 1e6, math.sqrt(pv / count) * 1e3
                    expected = metric_row(metrics, method, region)
                    equal = bool(
                        np.isclose(x, float(expected["increment_rmse_um"]), rtol=1e-12)
                        and np.isclose(v, float(expected["velocity_rmse_mm_s"]), rtol=1e-12)
                        and frames == int(expected["frame_count"])
                    )
                    records.append(
                        {
                            "stage": stage,
                            "method": method,
                            "region": region,
                            "frames": frames,
                            "position_rmse_um": x,
                            "velocity_rmse_mm_s": v,
                            "matches": equal,
                        }
                    )
    assert all(r["matches"] for r in records)
    save_json(REPORT / "independent_contact_metrics.json", {"checks": records, "all_match": True})


def one_step_physics(mesh):
    """Check every saved one-step state as well as the existing rollout checks."""
    records = []
    for stage in ("selected", "exact_2000"):
        file = OUTPUT / "evaluation" / stage / "ordinary/one_step_predictions.npz"
        with np.load(file, allow_pickle=False) as saved:
            for key in saved.files:
                if not key.endswith("__next_position"):
                    continue
                name, method, _ = key.split("__")
                x = saved[key]
                v = saved[key.removesuffix("position") + "velocity"]
                result = independent_physics(x, v, mesh, expected_steps=len(x) - 1)
                records.append(
                    {
                        "stage": stage,
                        "trajectory": name,
                        "method": method,
                        "states_checked": len(x),
                        **result,
                    }
                )
    save_json(
        REPORT / "one_step_physical_checks.json",
        {
            "checks": records,
            "all_pass": all(r["eligible"] for r in records),
            "total_states_checked": sum(r["states_checked"] for r in records),
        },
    )
    assert all(r["eligible"] for r in records)


def check_units(data, units):
    """Native float64 labels, independent NumPy formula, all 90 central pairs."""
    pair, meta = data["pairs"], data["branch_manifest"]
    px, pv, kinds = [], [], []
    for b, v in zip(pair["base_index"], pair["variant_index"], strict=True):
        bi, vi = int(b) // 20, int(v) // 20
        assert meta[vi]["split"] == "train" and meta[vi]["trajectory"].startswith("center_")
        px.append((data["branch_positions"][vi, 1] - data["branch_positions"][bi, 1]).numpy())
        pv.append((data["branch_velocities"][vi, 1] - data["branch_velocities"][bi, 1]).numpy())
        kinds.append(meta[vi]["variant"])
    px, pv, kinds = np.asarray(px), np.asarray(pv), np.asarray(kinds)
    active, result = ~data["branch_cache"]["pinned"].numpy(), []
    for kind in TYPES:
        select = kinds == kind
        sx = max(np.sqrt(np.mean(np.sum(px[select][:, active] ** 2, axis=-1))), 1e-6)
        sv = max(np.sqrt(np.mean(np.sum(pv[select][:, active] ** 2, axis=-1))), 1e-4)
        good = bool(
            np.allclose(units["position"][select], sx, rtol=1e-14, atol=0)
            and np.allclose(units["velocity"][select], sv, rtol=1e-14, atol=0)
        )
        assert good
        result.append({"type": kind, "pairs": int(select.sum()), "matches": good})
    return result


def independent_pair_loss(model, data, units, settings):
    """Heterogeneous units preserve the original pooled regional denominator."""
    indices = torch.arange(90)
    with torch.no_grad():
        base = predict_cache(model, data["branch_cache"], data["pairs"]["base_index"])
        variant = predict_cache(model, data["branch_cache"], data["pairs"]["variant_index"])
        actual = response_loss(model, data["branch_cache"], data["pairs"], indices, settings, units)
        x = variant.delta_position - base.delta_position - data["pairs"]["target_dx"]
        v = variant.delta_velocity - base.delta_velocity - data["pairs"]["target_dv"]
        x = (x / units["position"][:, None, None].to(x)).numpy()
        v = (v / units["velocity"][:, None, None].to(v)).numpy()
    active = ~data["branch_cache"]["pinned"].numpy()
    roi = data["pairs"]["neighborhood"].numpy() & active[None]

    def cmse(error, mask):
        mask = np.broadcast_to(mask, error.shape[:-1])
        return np.square(error)[mask].sum(dtype=np.float64) / max(int(mask.sum()) * 3, 1)

    expected = 0.5 * (0.5 * cmse(x, active) + 0.5 * cmse(x, roi))
    expected += 0.5 * (0.5 * cmse(v, active) + 0.5 * cmse(v, roi))
    # Production float32 reductions and independent float64 accumulation differ by roundoff.
    equal = bool(np.isclose(float(actual), expected, rtol=2e-6, atol=1e-10))
    assert equal
    return {"production": float(actual), "independent": expected, "matches": equal}


def poisoned_labels(model, legacy, conditions, encoder, data, config, mesh, enabled):
    path = velocity_training_path(legacy, model, conditions, encoder, enabled)
    before, rng = tensor_digest(model.state_dict()), rng_digest()
    cache_before = tensor_digest(data["branch_cache"])
    settings = {**config["training"], "velocity_weight": 0.5}
    candidate = {"horizon": 3, "mode": "autoregressive", "mesh_weight": 0.001}
    captured = []
    original_step = path.step

    def capture(*args, **kwargs):
        state = original_step(*args, **kwargs)
        captured.append(tuple(v.detach().clone() for v in state))
        return state

    def run(current):
        with patch.object(path, "step", side_effect=capture):
            return branch_window_loss(
                model,
                path,
                current,
                torch.tensor([6]),
                torch.zeros(1),
                candidate,
                settings,
                mesh,
                math.inf,
            )[0]

    clean_loss = run(data)
    clean, captured = captured, []
    poisoned = dict(data)
    for key in ("branch_positions", "branch_velocities"):
        poisoned[key] = data[key].clone()
        poisoned[key][6, 1:4] = float("nan")
    bad_loss = run(poisoned)
    equal = all(
        torch.equal(a, b)
        for step_a, step_b in zip(clean, captured, strict=True)
        for a, b in zip(step_a, step_b, strict=True)
    )
    assert equal and torch.isfinite(clean_loss) and not torch.isfinite(bad_loss)
    assert before == tensor_digest(model.state_dict()) and rng == rng_digest()
    assert cache_before == tensor_digest(data["branch_cache"])
    return {
        "future_positions_and_velocities_poisoned_only_after_initialization": True,
        "all_three_predictions_bitwise_unchanged": equal,
        "supervised_loss_nonfinite_as_expected": True,
        "parameters_RNG_and_input_cache_unchanged": True,
        "optimizer_steps": 0,
    }


def main():
    torch.set_num_threads(1)
    spec, config, parent = configuration()
    protocol = read(REPORT / "protocol.json")
    verify(protocol)
    objects, source = load_base(config, parent)
    _, mesh, _, _, legacy, conditions, encoder, _ = objects
    contact_scores(mesh)
    one_step_physics(mesh)
    with np.load(OUTPUT / "response_units.npz", allow_pickle=False) as saved:
        units = {k: torch.from_numpy(saved[k].copy()) for k in saved.files}
    unit_checks = check_units(source, units)
    ledger = read(REPORT / "training_ledger.json")
    initial, poisons, pair_losses, unused, historical = [], [], [], [], []
    common = torch.load(OUTPUT / "common_initial_weights.pt", weights_only=False)["model_state"]
    with patch.object(legacy.native, "query", side_effect=native_forbidden) as guard:
        for item in ledger:
            arm, folder = item["arm"], ROOT / item["artifact_directory"]
            zero = torch.load(folder / "exact_0000.pt", weights_only=False)["model_state"]
            equal = all(torch.equal(v, common[k]) for k, v in zero.items())
            assert equal
            initial.append({"arm": arm, "common_initial_bitwise_equal": equal})
            data = use_caches(source, protocol["cache_specs"], arm in spec["velocity_arms"])
            model = build(mesh, config, OUTPUT)
            model.load_state_dict(
                torch.load(folder / "selected_weights.pt", weights_only=False)["model_state"]
            )
            model.eval()
            poisons.append(
                {
                    "arm": arm,
                    **poisoned_labels(
                        model,
                        legacy,
                        conditions,
                        encoder,
                        data,
                        config,
                        mesh,
                        arm in spec["velocity_arms"],
                    ),
                }
            )
            pair_losses.append(
                {
                    "arm": arm,
                    **independent_pair_loss(
                        model, data, units, {**config["training"], "velocity_weight": 0.5}
                    ),
                }
            )
            if arm in ("Base", "R"):
                for filename in ("selected_weights.pt", "exact_2000.pt"):
                    state = torch.load(folder / filename, weights_only=False)["model_state"]
                    remains_zero = not bool(state["contact_network.0.weight"][:, 36:40].any())
                    assert remains_zero
                    unused.append(
                        {
                            "arm": arm,
                            "checkpoint": filename,
                            "inactive_columns_remain_zero": remains_zero,
                        }
                    )
            if arm == "Base":
                for new, old in (
                    ("selected_weights.pt", "prefix_2000.pt"),
                    ("exact_2000.pt", "exact_2000.pt"),
                ):
                    state = copy.deepcopy(
                        torch.load(folder / new, weights_only=False)["model_state"]
                    )
                    state["contact_network.0.weight"] = torch.cat(
                        (
                            state["contact_network.0.weight"][:, :36],
                            state["contact_network.0.weight"][:, 40:58],
                        ),
                        1,
                    )
                    file = (
                        ROOT / "outputs/ab_training_force/run_001/train/seed_7/G/attempt_01" / old
                    )
                    native = torch.load(file, weights_only=False)["model_state"]
                    historical.append(
                        {
                            "new": new,
                            "historical": old,
                            "folded_parameters_bitwise_equal": all(
                                torch.equal(v, native[k]) for k, v in state.items()
                            ),
                        }
                    )
        assert guard.call_count == 0
    verify(protocol)
    save_json(
        REPORT / "additional_checks.json",
        {
            "all_initial_weights": initial,
            "central_only_scales_independent_NumPy": unit_checks,
            "heterogeneous_pair_units_independent_formula": pair_losses,
            "future_label_poisoning": poisons,
            "unused_input_columns": unused,
            "Base_vs_historical_G": historical,
            "frozen_source_data_caches_unchanged": True,
            "native_queries": guard.call_count,
            "right_arrays_loaded": False,
            "elapsed_at_check_end": time.time() - read(REPORT / "budget.json")["wall_start_epoch"],
        },
    )
    print("All additional checks passed; no optimizer steps, no new training.")


if __name__ == "__main__":
    main()
