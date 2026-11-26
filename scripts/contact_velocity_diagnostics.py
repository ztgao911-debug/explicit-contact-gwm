"""Central-only gradients/response/gate/saturation evidence, without updates."""

from __future__ import annotations

import hashlib
import pickle
import random

import numpy as np
import torch
from ablate_neighbor_recovery import tensor_digest
from bounded_search_training import branch_window_loss, check_deadline
from validate_contact_pipeline import write_csv, write_json

from contact_gwm.contact_audit import signed_response_metrics
from contact_gwm.fair_conditioning import training_path
from contact_gwm.paired_contact_response import absolute_loss, predict_cache
from contact_gwm.repaired_contact_pipeline import RepairedJointPipeline
from contact_gwm.response_units import TYPES, response_loss


def rng_digest():
    return hashlib.sha256(
        pickle.dumps((torch.get_rng_state().numpy(), np.random.get_state(), random.getstate()))
    ).hexdigest()


def grad_vector(loss, model):
    values = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
    return torch.cat(
        [
            (torch.zeros_like(p) if g is None else g).detach().double().flatten()
            for p, g in zip(model.parameters(), values, strict=True)
        ]
    )


def external_part(vector, model):
    chunks, offset = [], 0
    for name, p in model.named_parameters():
        if name.startswith("contact_network."):
            chunks.append(vector[offset : offset + p.numel()])
        offset += p.numel()
    return torch.cat(chunks)


def cosine(a, b):
    norm = float(a.norm() * b.norm())
    return float(a @ b) / norm if norm > 1e-30 else None


def distribution(value):
    a = np.asarray(value, dtype=float).reshape(-1)
    return {
        "count": len(a),
        "mean": float(a.mean()) if len(a) else None,
        "min": float(a.min()) if len(a) else None,
        "max": float(a.max()) if len(a) else None,
        "abs_q50": float(np.quantile(np.abs(a), 0.5)) if len(a) else None,
        "abs_q90": float(np.quantile(np.abs(a), 0.9)) if len(a) else None,
        "abs_q99": float(np.quantile(np.abs(a), 0.99)) if len(a) else None,
    }


def output_diagnostics(model, cache, indices, metadata):
    with torch.no_grad():
        spatial = model.rest_encoding.expand(len(indices), -1, -1)
        raw = model.contact_network(torch.cat((cache["context"][indices], spatial), -1))
        raw = raw[:, ~cache["pinned"]]
        bounded = raw.tanh()
        gates = cache["gates"][indices][:, ~cache["pinned"], None]
        rows = []
        for label, sl, cap in (
            ("position", slice(0, 3), model.max_position_residual),
            ("velocity", slice(3, 6), model.max_velocity_increment),
        ):
            y = bounded[..., sl]
            rows.append(
                {
                    **metadata,
                    "head": label,
                    **{
                        f"preactivation_{k}": v
                        for k, v in distribution(raw[..., sl].cpu().numpy()).items()
                    },
                    "tanh_abs_gt_095_fraction": float((y.abs() > 0.95).double().mean()),
                    "tanh_abs_gt_099_fraction": float((y.abs() > 0.99).double().mean()),
                    "gated_output_abs_rms_SI": float((y * gates * cap).square().mean().sqrt()),
                    "gated_output_abs_max_SI": float((y * gates * cap).abs().max()),
                }
            )
        return rows


def diagnose(model, objects, data, units, pair_rows, settings, output, deadline):
    _, mesh, _, _, legacy, conditions, encoder, _ = objects
    pipe = RepairedJointPipeline(legacy, model, conditions, "gaussian_geometry")
    path = training_path("G", legacy, model, conditions, encoder)
    model.eval().requires_grad_(True)
    before, rng_before = tensor_digest(model.state_dict()), rng_digest()
    all_ids = torch.arange(90)
    params = tuple(model.parameters())
    assert all(p.grad is None for p in params)
    response_rows, gradient_rows, saturation, gate_rows = [], [], [], []
    check_deadline(deadline)
    ordinary_gradient = grad_vector(
        100 * absolute_loss(model, data["ordinary_train"], torch.arange(600), settings), model
    )
    ar, grid, _ = branch_window_loss(
        model,
        path,
        data,
        torch.arange(108),
        torch.zeros(108),
        {"mode": "autoregressive", "horizon": 3, "mesh_weight": 0.001},
        settings,
        mesh,
        deadline,
    )
    ar_gradient = grad_vector(100 * (ar + 0.001 * grid), model)
    totals = {}
    for label, scales in (("original", None), ("normalized", units)):
        pair_gradient = grad_vector(
            100
            * response_loss(model, data["branch_cache"], data["pairs"], all_ids, settings, scales),
            model,
        )
        total = ordinary_gradient + ar_gradient + pair_gradient
        totals[label] = total
        for k, kind in enumerate(TYPES):
            selected = torch.nonzero(units["type_ids"] == k).flatten()
            loss = response_loss(
                model, data["branch_cache"], data["pairs"], selected, settings, scales
            )
            raw = float(loss.detach())
            gradient = external_part(grad_vector(100 * loss, model), model)
            total_external = external_part(total, model)
            contribution = gradient * len(selected) / 90
            gradient_rows.append(
                {
                    "normalization": label,
                    "type": kind,
                    "pairs": len(selected),
                    "raw_pair_loss": raw,
                    "loss_multiplier": 100,
                    "external_preclip_gradient_l2": float(gradient.norm()),
                    "equal_population_weighted_gradient_l2": float(contribution.norm()),
                    "total_all_parameter_gradient_l2": float(total.norm()),
                    "total_external_gradient_l2": float(total_external.norm()),
                    "cosine_with_total_external_gradient": cosine(gradient, total_external),
                    "cosine_with_total_all_gradient_zero_padded": float(gradient @ total_external)
                    / float(gradient.norm() * total.norm())
                    if gradient.norm() > 0 and total.norm() > 0
                    else None,
                    "weighted_norm_over_total_external_norm": float(
                        contribution.norm() / total_external.norm()
                    )
                    if total_external.norm() > 0
                    else None,
                }
            )
    with torch.no_grad():
        base = predict_cache(model, data["branch_cache"], data["pairs"]["base_index"])
        variant = predict_cache(model, data["branch_cache"], data["pairs"]["variant_index"])
        rx, rv = (
            variant.delta_position - base.delta_position,
            variant.delta_velocity - base.delta_velocity,
        )
        for i, meta in enumerate(pair_rows):
            for region, mask in (
                ("active", ~data["branch_cache"]["pinned"]),
                ("contact_neighborhood", data["pairs"]["neighborhood"][i]),
            ):
                row = {**meta, "region": region, "node_count": int(mask.sum())}
                for field, pred, target, mult in (
                    ("position", rx[i], data["pairs"]["target_dx"][i], 1e6),
                    ("velocity", rv[i], data["pairs"]["target_dv"][i], 1e3),
                ):
                    row.update(
                        {
                            f"{field}_{key}": value
                            for key, value in signed_response_metrics(
                                pred.numpy(), target.numpy(), mask.numpy(), mult
                            ).items()
                        }
                    )
                response_rows.append(row)
        for kind in ("all", *TYPES):
            selected = (
                all_ids
                if kind == "all"
                else torch.nonzero(units["type_ids"] == TYPES.index(kind)).flatten()
            )
            indices = data["pairs"]["variant_index"][selected]
            saturation.extend(
                output_diagnostics(
                    model,
                    data["branch_cache"],
                    indices,
                    {"type": kind, "checkpoint": "historical_G_selected500"},
                )
            )
        for case, record in enumerate(data["branch_manifest"]):
            state = legacy.gaussian_state(
                data["branch_positions"][case, 0].numpy(),
                data["branch_velocities"][case, 0].numpy(),
            )
            current = pipe.current_inputs(state, data["branch_robots"][case][0])
            keep = current.contacts.signed_gaps <= 0
            distance = (
                torch.cdist(state.centers, current.contacts.points[keep]).min(-1).values
                if keep.any()
                else None
            )
            for node in range(len(state.centers)):
                gate_rows.append(
                    {
                        "case": case,
                        "trajectory": record["trajectory"],
                        "frame": record["frame"],
                        "variant": record["variant"],
                        "node": node,
                        "fixed": bool(legacy.pinned[node]),
                        "gate": float(current.gates[node]),
                        "nearest_active_contact_distance_m": float(distance[node])
                        if distance is not None
                        else None,
                        "distance_over_sigma": float(distance[node] / 0.02)
                        if distance is not None
                        else None,
                        "contact_candidates": current.contacts.num_contacts,
                    }
                )
    after, rng_after = tensor_digest(model.state_dict()), rng_digest()
    assert before == after and rng_before == rng_after
    assert all(p.grad is None for p in params)
    write_csv(output / "central_response_per_pair.csv", response_rows)
    write_csv(output / "central_gradient_by_type.csv", gradient_rows)
    write_csv(output / "central_output_saturation.csv", saturation)
    write_csv(output / "central_gate_distances.csv", gate_rows)
    summary = []
    for kind in TYPES:
        for region in ("active", "contact_neighborhood"):
            rows = [r for r in response_rows if r["type"] == kind and r["region"] == region]
            count = sum(r["node_count"] for r in rows)
            row = {"type": kind, "region": region, "pairs": len(rows)}
            for field in ("position", "velocity"):
                for label in ("response_rmse", "reference_response_rms", "predicted_response_rms"):
                    row[f"{field}_{label}"] = (
                        sum(r["node_count"] * r[f"{field}_{label}"] ** 2 for r in rows) / count
                    ) ** 0.5
                cos = [
                    r[f"{field}_direction_cosine"]
                    for r in rows
                    if r[f"{field}_direction_cosine"] is not None
                ]
                amp = [
                    r[f"{field}_amplitude_ratio"]
                    for r in rows
                    if r[f"{field}_amplitude_ratio"] is not None
                ]
                row[f"{field}_negative_cosines"] = sum(c < 0 for c in cos)
                row[f"{field}_undefined_cosines"] = len(rows) - len(cos)
                row[f"{field}_minimum_cosine"] = min(cos) if cos else None
                row[f"{field}_mean_amplitude_ratio"] = float(np.mean(amp)) if amp else None
            summary.append(row)
    write_csv(output / "central_response_by_type.csv", summary)
    result = {
        "status": "completed",
        "historical_model_parameters_before": before,
        "historical_model_parameters_after": after,
        "rng_before": rng_before,
        "rng_after": rng_after,
        "parameters_unchanged": before == after,
        "rng_unchanged": rng_before == rng_after,
        "optimizer_steps": 0,
        "parameter_grad_buffers_untouched": True,
        "central_initial_pairs": 90,
        "central_types": list(TYPES),
        "gradient_total_reference": (
            "all600 ordinary + all90 pairs + all108 initial three-step AR windows "
            "+ .001 mesh; x100; external and all-parameter totals separately"
        ),
        "all_later_AR_start_offsets_included": False,
        "left_samples_used_in_diagnostic": False,
        "ordinary_gradient_l2": float(ordinary_gradient.norm()),
        "AR_gradient_l2": float(ar_gradient.norm()),
        "total_original_gradient_l2": float(totals["original"].norm()),
        "total_normalized_gradient_l2": float(totals["normalized"].norm()),
        "magnitude_alone_does_not_establish_gradient_dominance": True,
    }
    write_json(output / "central_diagnostic_checks.json", result)
    return result
