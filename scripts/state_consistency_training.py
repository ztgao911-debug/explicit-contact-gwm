"""The original joint trainer plus one calibrated integral-defect loss."""

from __future__ import annotations

import copy
import math
import time

import torch
from bounded_search_training import (
    AlgorithmFailure,
    branch_window_loss,
    check_deadline,
    fixed_validation,
    save_milestone,
)
from validate_contact_pipeline import write_csv, write_json

from contact_gwm.integral_consistency import integral_consistency_loss
from contact_gwm.paired_contact_response import absolute_loss, paired_loss, predict_cache
from contact_gwm.state_consistency import trapezoid_defect


def additional_loss(model, path, intervals, data, schedule, candidate, settings):
    """Future values occur exclusively as loss targets after all predictions."""
    cache, ids = data["ordinary_train"], schedule["ordinary"]
    prediction = predict_cache(model, cache, ids)
    target = trapezoid_defect(
        cache["target_dx"][ids], cache["velocity"][ids], cache["target_dv"][ids]
    )
    ordinary = integral_consistency_loss(
        prediction.delta_position,
        cache["velocity"][ids],
        prediction.delta_velocity,
        target,
        cache["neighborhood"][ids],
        cache["pinned"],
    )
    horizon = candidate["horizon"]
    starts = (schedule["window_uniform"] * (21 - horizon)).long()
    cases = schedule["branch"]
    if len(intervals) != horizon:
        raise RuntimeError("Every original AR interval must be observed exactly once")
    branch = ordinary.new_zeros(())
    for step, (dx, v, dv) in enumerate(intervals):
        t = starts + step
        x0, x1 = data["branch_positions"][cases, t], data["branch_positions"][cases, t + 1]
        v0, v1 = data["branch_velocities"][cases, t], data["branch_velocities"][cases, t + 1]
        target = trapezoid_defect(x1 - x0, v0, v1 - v0)
        branch = branch + integral_consistency_loss(
            dx, v, dv, target, data["branch_roi"][cases], cache["pinned"]
        )
    return ordinary + branch / horizon, ordinary, branch / horizon


def train_consistent(
    model, path, data, windows, mesh, candidate, settings, schedules, output, deadline
):
    settings = {**settings, "velocity_weight": candidate["velocity_weight"]}
    optimizer = torch.optim.Adam(model.parameters(), lr=candidate["learning_rate"])
    best_score, best_state, selected = math.inf, None, None
    curve, validation, updates = [], [], []
    started, initial_queries = time.perf_counter(), path.query_count
    completed = 0
    try:
        for step in range(settings["updates"] + 1):
            check_deadline(deadline)
            if step % settings["validation_interval"] == 0 or step == settings["updates"]:
                model.eval()
                scores, rows, failures = fixed_validation(path, windows, mesh, deadline)
                score = scores["joint_score"]
                if score is not None and score < best_score:
                    best_score, selected, best_state = (
                        score,
                        step,
                        copy.deepcopy(model.state_dict()),
                    )
                    torch.save(
                        {
                            "model_state": best_state,
                            "selected_step": selected,
                            "selection_score": score,
                        },
                        output / "selected_weights.pt",
                    )
                validation.append(
                    {"update": step, "scores": scores, "rows": rows, "failures": failures}
                )
                curve.append(
                    {
                        "update": step,
                        "validation_joint_score": score,
                        "validation_position_score": scores["position_score"],
                        "validation_velocity_score": scores["velocity_score"],
                        "selected_step_so_far": selected,
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                )
                write_json(output / "checkpoint_selection.json", validation)
                write_csv(output / "training_curve.csv", curve)
                print(f"consistent update {step}: val={score}, selected={selected}", flush=True)
            if step in settings["milestone_updates"]:
                save_milestone(output, step, model, best_state, selected, best_score)
            if step == settings["updates"]:
                break
            model.train()
            fraction = step / max(1, settings["updates"] - 1)
            rate = settings["minimum_learning_rate_fraction"] + (
                1 - settings["minimum_learning_rate_fraction"]
            ) * 0.5 * (1 + math.cos(math.pi * fraction))
            optimizer.param_groups[0]["lr"] = candidate["learning_rate"] * rate
            optimizer.zero_grad(set_to_none=True)
            schedule = {key: values[step] for key, values in schedules.items()}
            with path.capture_intervals() as intervals:
                branch, grid, details = branch_window_loss(
                    model,
                    path,
                    data,
                    schedule["branch"],
                    schedule["window_uniform"],
                    candidate,
                    settings,
                    mesh,
                    deadline,
                )
            ordinary = absolute_loss(model, data["ordinary_train"], schedule["ordinary"], settings)
            pair = paired_loss(
                model, data["branch_cache"], data["pairs"], schedule["pair"], settings
            )
            consistency, consistency_ordinary, consistency_branch = additional_loss(
                model, path, intervals, data, schedule, candidate, settings
            )
            base_loss = ordinary + branch + pair + candidate["mesh_weight"] * grid
            loss = base_loss + consistency
            if not torch.isfinite(loss):
                raise AlgorithmFailure("Non-finite calibrated consistency loss")
            (settings["loss_multiplier"] * loss).backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), settings["gradient_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise AlgorithmFailure("Non-finite consistency weights")
            completed = step + 1
            updates.append(
                {
                    "update": completed,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "ordinary_loss": float(ordinary.detach()),
                    "window_loss": float(branch.detach()),
                    "initial_pair_loss": float(pair.detach()),
                    "mesh_penalty": float(grid.detach()),
                    "consistency_loss": float(consistency.detach()),
                    "ordinary_consistency_loss": float(consistency_ordinary.detach()),
                    "window_consistency_loss": float(consistency_branch.detach()),
                    "base_loss": float(base_loss.detach()),
                    "full_loss": float(loss.detach()),
                    "gradient_norm": float(norm),
                    "elapsed_seconds": time.perf_counter() - started,
                    **details,
                }
            )
            if completed % settings["validation_interval"] == 0:
                write_csv(output / "training_updates.csv", updates)
    finally:
        write_csv(output / "training_updates.csv", updates)
        torch.save(
            {"model_state": model.state_dict(), "updates_completed": completed},
            output / "last_weights.pt",
        )
    if best_state is None:
        raise AlgorithmFailure("No complete finite common-validation checkpoint")
    model.load_state_dict(best_state, strict=True)
    model.eval().requires_grad_(False)
    result = {
        "candidate": candidate,
        "seed": settings["seed"],
        "updates_completed": completed,
        "selected_step": selected,
        "selection_score": best_score,
        "training_elapsed_seconds": time.perf_counter() - started,
        "native_queries_training_and_selection": path.query_count - initial_queries,
        "clipped_updates": sum(row["gradient_norm"] > settings["gradient_clip"] for row in updates),
        "finite_gradients": True,
        "additional_objective": "unit-weight ordinary plus mean AR integral-defect matching",
        "inference_update_unchanged": True,
    }
    write_json(output / "training_summary.json", result)
    return result
