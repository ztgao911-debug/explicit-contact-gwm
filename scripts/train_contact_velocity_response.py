"""Original joint objective; R changes only per-pair normalization units."""

from __future__ import annotations

import copy
import math
import time

import torch
from bounded_search_training import (
    branch_window_loss,
    check_deadline,
    fixed_validation,
    save_milestone,
)
from contact_velocity_diagnostics import output_diagnostics
from validate_contact_pipeline import write_csv, write_json

from contact_gwm.paired_contact_response import absolute_loss
from contact_gwm.response_units import response_loss


def train(model, path, data, windows, mesh, config, schedules, units, output, deadline, arm):
    settings = {**config["training"], "velocity_weight": 0.5, "seed": 7}
    candidate = {
        "id": arm,
        "horizon": 3,
        "mode": "autoregressive",
        "learning_rate": 0.0001,
        "velocity_weight": 0.5,
        "mesh_weight": 0.001,
    }
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    history, validation, updates, saturation = [], [], [], []
    best, selected, saved = math.inf, None, None
    completed, clipped = 0, 0
    started = time.perf_counter()
    try:
        for step in range(2001):
            check_deadline(deadline)
            if step % 50 == 0:
                model.eval()
                scores, rows, failures = fixed_validation(path, windows, mesh, deadline)
                score = scores["joint_score"]
                if score is not None and score < best:
                    best, selected, saved = score, step, copy.deepcopy(model.state_dict())
                    torch.save(
                        {"model_state": saved, "selected_step": selected, "selection_score": best},
                        output / "selected_weights.pt",
                    )
                validation.append(
                    {"update": step, "scores": scores, "rows": rows, "failures": failures}
                )
                history.append(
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
                write_csv(output / "training_curve.csv", history)
                saturation.extend(
                    output_diagnostics(
                        model,
                        data["branch_cache"],
                        torch.arange(0, 2160, 20),
                        {
                            "update": step,
                            "arm": arm,
                            "scope": "all108_factual_central_initial_states",
                        },
                    )
                )
                write_csv(output / "output_saturation.csv", saturation)
                if updates:
                    write_csv(output / "training_updates.csv", updates)
                print(f"{arm} update {step}: validation={score}, selected={selected}", flush=True)
            if step in (0, 200, 500, 1000, 2000):
                save_milestone(output, step, model, saved, selected, best)
            if step == 2000:
                break
            model.train()
            rate = 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * step / 1999))
            optimizer.param_groups[0]["lr"] = 0.0001 * rate
            optimizer.zero_grad(set_to_none=True)
            ar, grid, details = branch_window_loss(
                model,
                path,
                data,
                schedules["branch"][step],
                schedules["window_uniform"][step],
                candidate,
                settings,
                mesh,
                deadline,
            )
            ordinary = absolute_loss(
                model, data["ordinary_train"], schedules["ordinary"][step], settings
            )
            pair = response_loss(
                model, data["branch_cache"], data["pairs"], schedules["pair"][step], settings, units
            )
            loss = ordinary + ar + pair + 0.001 * grid
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite fixed four-arm loss")
            (100 * loss).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError("Non-finite model parameters")
            completed = step + 1
            clipped += int(norm > 1)
            updates.append(
                {
                    "update": completed,
                    "learning_rate": 0.0001 * rate,
                    "ordinary_loss": float(ordinary.detach()),
                    "AR_absolute_loss": float(ar.detach()),
                    "pair_loss": float(pair.detach()),
                    "mesh_penalty": float(grid.detach()),
                    "total_unmultiplied_loss": float(loss.detach()),
                    "preclip_gradient_l2_after_x100": float(norm),
                    "clipped": bool(norm > 1),
                    "elapsed_seconds": time.perf_counter() - started,
                    **details,
                }
            )
    finally:
        write_csv(output / "training_updates.csv", updates)
        torch.save(
            {"model_state": model.state_dict(), "updates_completed": completed},
            output / "last_weights.pt",
        )
    if saved is None:
        raise RuntimeError("No complete finite common validation checkpoint")
    model.load_state_dict(saved, strict=True)
    model.eval().requires_grad_(False)
    summary = {
        "arm": arm,
        "updates_completed": completed,
        "selected_step": selected,
        "selection_score": best,
        "elapsed_seconds": time.perf_counter() - started,
        "clipped_updates": clipped,
        "clipped_fraction": clipped / completed,
        "finite_gradients": True,
        "consistency_loss_used": False,
        "pair_normalized": units is not None,
        "conditioner_calls": path.query_count,
    }
    write_json(output / "training_summary.json", summary)
    return summary
