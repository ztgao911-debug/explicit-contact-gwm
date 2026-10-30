"""Dedicated macro-step losses through all attached integration substeps."""

from __future__ import annotations

import copy
import math
import time

import torch
from bounded_search_training import check_deadline, fixed_validation
from validate_contact_pipeline import write_csv, write_json

from contact_gwm.differentiable_rollout import signed_volume_ratios
from contact_gwm.paired_contact_response import normalized_state_loss


def ordinary_loss(path, data, indices, settings):
    current_x, current_v = data["ordinary_x"][indices], data["ordinary_v"][indices]
    x, v = path.step(current_x, current_v, [data["ordinary_robots"][int(i)] for i in indices])
    cache = data["ordinary_train"]
    return normalized_state_loss(
        x - current_x,
        v - current_v,
        cache["target_dx"][indices],
        cache["target_dv"][indices],
        cache["neighborhood"][indices],
        cache["pinned"],
        settings,
    )


def response_loss(path, data, indices, settings):
    pairs = data["pairs"]
    cases = torch.cat((pairs["base_index"][indices], pairs["variant_index"][indices])) // 20
    current_x, current_v = data["branch_positions"][cases, 0], data["branch_velocities"][cases, 0]
    x, v = path.step(current_x, current_v, [data["branch_robots"][int(i)][0] for i in cases])
    n = len(indices)
    return normalized_state_loss(
        x[n:] - x[:n],
        v[n:] - v[:n],
        pairs["target_dx"][indices],
        pairs["target_dv"][indices],
        pairs["neighborhood"][indices],
        data["branch_cache"]["pinned"],
        settings,
    )


def window_loss(path, data, branch_ids, uniform, settings, mesh, deadline):
    horizon = 3
    starts = (uniform * (21 - horizon)).long()
    time_ids = starts[:, None] + torch.arange(horizon + 1)
    # Future arrays remain scoring labels; path receives only index-zero states.
    target_x = data["branch_positions"][branch_ids[:, None], time_ids]
    target_v = data["branch_velocities"][branch_ids[:, None], time_ids]
    x, v = target_x[:, 0], target_v[:, 0]
    loss, grid = x.new_zeros(()), x.new_zeros(())
    minimum, inverted = math.inf, 0
    for t in range(horizon):
        check_deadline(deadline)
        robots = [
            data["branch_robots"][int(b)][int(s) + t]
            for b, s in zip(branch_ids, starts, strict=True)
        ]
        x, v = path.step(x, v, robots)
        loss = loss + normalized_state_loss(
            x,
            v,
            target_x[:, t + 1],
            target_v[:, t + 1],
            data["branch_roi"][branch_ids],
            data["branch_cache"]["pinned"],
            settings,
        )
        ratio = signed_volume_ratios(x, mesh["tetra_tensor"], mesh["rest_volume_tensor"])
        grid = grid + torch.relu(0.1 - ratio).square().mean()
        minimum = min(minimum, float(ratio.detach().min()))
        inverted += int(torch.any(ratio.detach() <= 0, dim=-1).sum())
    return loss / horizon, grid / horizon, minimum, inverted


def train(model, path, data, windows, mesh, config, schedules, directory, deadline):
    settings = {**config["training"], "velocity_weight": 0.5}
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    best, selected, state = math.inf, None, None
    history, selections, updates = [], [], []
    started = time.perf_counter()
    completed = 0
    try:
        for step in range(settings["updates"] + 1):
            check_deadline(deadline)
            if step % settings["validation_interval"] == 0 or step == settings["updates"]:
                model.eval()
                scores, rows, failures = fixed_validation(path, windows, mesh, deadline)
                selections.append(
                    {"update": step, "scores": scores, "rows": rows, "failures": failures}
                )
                score = scores["joint_score"]
                if score is not None and score < best:
                    best, selected, state = score, step, copy.deepcopy(model.state_dict())
                    torch.save(
                        {"model_state": state, "selected_step": step, "selection_score": score},
                        directory / "checkpoint.pt",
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
                write_json(directory / "checkpoint_selection.json", selections)
                write_csv(directory / "training_curve.csv", history)
                print(f"{path.variant} {step}: val={score}, selected={selected}", flush=True)
            if step == settings["updates"]:
                break
            model.train()
            # Exactly the first 500 updates of the old 2000-update LR trajectory.
            fraction = step / (config["unified"]["learning_rate_schedule_length"] - 1)
            rate = 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * fraction))
            optimizer.param_groups[0]["lr"] = 0.0001 * rate
            optimizer.zero_grad(set_to_none=True)
            branch, grid, minimum, inverted = window_loss(
                path,
                data,
                schedules["branch"][step],
                schedules["window_uniform"][step],
                settings,
                mesh,
                deadline,
            )
            ordinary = ordinary_loss(path, data, schedules["ordinary"][step], settings)
            response = response_loss(path, data, schedules["pair"][step], settings)
            loss = ordinary + branch + response + 0.001 * grid
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite unified training loss")
            (100.0 * loss).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError("Non-finite unified updated weights")
            completed = step + 1
            updates.append(
                {
                    "update": completed,
                    "learning_rate": 0.0001 * rate,
                    "ordinary_loss": float(ordinary.detach()),
                    "window_loss": float(branch.detach()),
                    "initial_pair_loss": float(response.detach()),
                    "mesh_penalty": float(grid.detach()),
                    "gradient_norm": float(norm),
                    "training_window_minimum_volume_ratio": minimum,
                    "training_inverted_state_observations": inverted,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
    finally:
        write_csv(directory / "training_updates.csv", updates)
        torch.save(
            {"model_state": model.state_dict(), "updates": completed}, directory / "last_weights.pt"
        )
    if state is None:
        raise RuntimeError("No complete finite validation checkpoint")
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    result = {
        "updates_completed": completed,
        "selected_step": selected,
        "selection_score": best,
        "training_elapsed_seconds": time.perf_counter() - started,
        "finite_gradients": True,
        "clipped_updates": sum(r["gradient_norm"] > 1 for r in updates),
        "current_condition_queries": path.query_count,
        "transfer_checks": path.transfer_checks,
    }
    write_json(directory / "training_summary.json", result)
    return result
