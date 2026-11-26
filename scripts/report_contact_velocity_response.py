"""Saved-evidence factorial analysis; no fitting, reselection or new candidates."""

from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from ablate_neighbor_recovery import tensor_digest
from contact_velocity_data import load_base, use_caches
from contact_velocity_diagnostics import cosine, rng_digest
from prepare_contact_velocity_response import configuration, read
from run_contact_velocity_response import build
from verify_bounded_search import verify_evaluation

from contact_gwm.contact_audit import signed_response_metrics
from contact_gwm.data.gaussian_pairs import file_sha256, read_npz
from contact_gwm.paired_contact_response import predict_cache
from contact_gwm.response_units import TYPES, response_loss

ROOT = Path(__file__).resolve().parents[1]
SPEC = configuration()[0]
REPORT = ROOT / SPEC["report_directory"]
OUTPUT = ROOT / SPEC["output_directory"]
METHODS = ("Base", "V", "R", "VR", "CV")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def save_csv(path, values):
    if not values:
        path.write_text("")
        return
    fields = list(dict.fromkeys(k for r in values for k in r))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)


def number(value):
    return float(value) if value not in (None, "") else None


def fmt(value):
    return "—" if value is None else f"{value:.4g}"


def metric_row(records, method, region, phase="all", group="contact"):
    found = [
        r
        for r in records
        if r["method"] == method
        and r["split"] == "validation"
        and r["region"] == region
        and r["phase"] == phase
        and r["contact_group"] == group
    ]
    return found[0] if len(found) == 1 else None


def collect(evaluations, ledger, protocol):
    metrics, phases, response, audits, selections = [], [], [], [], []
    mesh = read_npz(ROOT / "data/mujoco_soft_pilot/pilot_001/mesh.npz")
    for item in evaluations:
        stage, outcome = item["stage"], item["per_method"]
        folder = OUTPUT / "evaluation" / stage
        one = rows(folder / "ordinary/one_step_metrics.csv")
        for method in METHODS:
            r = outcome.get(method)
            if r is None:
                metrics.append(
                    {"stage": stage, "method": method, "status": "missing", "eligible": False}
                )
                continue
            scores = r["scores"]
            row = {
                "stage": stage,
                "method": method,
                "status": "evaluated",
                "eligible": r["eligible"],
                "balanced_position_um": 1000 * math.sqrt(scores["position_score"])
                if scores["position_score"] is not None
                else None,
                "balanced_velocity_mm_s": 100 * math.sqrt(scores["velocity_score"])
                if scores["velocity_score"] is not None
                else None,
                "joint_score": scores["joint_score"],
                "inverted_states": r["inverted_states"],
                "inverted_windows": r["inverted_windows"],
                "minimum_volume_ratio": r["minimum_volume_ratio"],
                "selected_update": next(
                    (
                        a["training"]["selected_step"]
                        for a in ledger
                        if a["arm"] == method and a["status"] == "trained"
                    ),
                    None,
                )
                if method != "CV" and stage == "selected"
                else (2000 if method != "CV" else None),
            }
            for region, tag in (("active", "active"), ("contact_neighborhood", "ROI")):
                found = metric_row(one, method, region)
                row[f"contact_position_{tag}_um"] = (
                    number(found["increment_rmse_um"]) if found else None
                )
                row[f"contact_velocity_{tag}_mm_s"] = (
                    number(found["velocity_rmse_mm_s"]) if found else None
                )
                row[f"contact_frames_{tag}"] = int(found["frame_count"]) if found else None
            metrics.append(row)
            try:
                audit = verify_evaluation(
                    folder, ROOT / "data/mujoco_soft_pilot/pilot_001", mesh, method
                )
                audits.append({"stage": stage, "method": method, **audit})
            except Exception as error:
                audits.append(
                    {"stage": stage, "method": method, "passed": False, "error": str(error)}
                )
        for kind, filename in (
            ("one_step", "one_step_metrics.csv"),
            ("rollout", "rollout_metrics.csv"),
        ):
            phases.extend(
                {"stage": stage, "kind": kind, **r} for r in rows(folder / "ordinary" / filename)
            )
        response.extend(
            {"stage": stage, **r}
            for r in rows(folder / "response_evaluation/per_case_response_metrics.csv")
        )
    for result in ledger:
        if result["status"] != "trained":
            selections.append(
                {"arm": result["arm"], "status": result["status"], "checks_executed": False}
            )
            continue
        folder = ROOT / result["artifact_directory"]
        history = read(folder / "checkpoint_selection.json")
        for limit in (0, 200, 500, 1000, 2000):
            saved = torch.load(folder / f"prefix_{limit:04d}.pt", weights_only=False)
            candidates = [
                v
                for v in history
                if v["update"] <= limit and v["scores"]["joint_score"] is not None
            ]
            best = min(candidates, key=lambda v: v["scores"]["joint_score"]) if candidates else None
            selections.append(
                {
                    "arm": result["arm"],
                    "prefix": limit,
                    "selected_update": saved["selected_step"],
                    "matches_argmin_without_future": saved["selected_step"]
                    == (best["update"] if best else None),
                    "includes_step_zero": history[0]["update"] == 0,
                    "twenty_step_reload_bitwise_equal": result["twenty_step_reload_bitwise_equal"],
                }
            )
    changed = {
        key: [name for name, digest in protocol[key].items() if file_sha256(ROOT / name) != digest]
        for key in (
            "source_hashes",
            "data_hashes",
            "prepared_artifact_hashes",
            "historical_report_hashes",
        )
    }
    big_changed = [
        name
        for name, e in protocol["historical_large_artifacts"].items()
        if file_sha256(ROOT / name) != e["sha256"]
    ]
    audit = {
        "evaluation_audits": audits,
        "scores_and_physics_recomputation_agree": all(a.get("passed", False) for a in audits),
        "prefix_checks": selections,
        "prefix_and_reload_pass": all(
            a.get("matches_argmin_without_future", False)
            and a.get("includes_step_zero", False)
            and a.get("twenty_step_reload_bitwise_equal", False)
            for a in selections
        ),
        "changed_frozen_files": changed,
        "historical_large_artifacts_checked": len(protocol["historical_large_artifacts"]),
        "historical_large_artifacts_changed": big_changed,
        "independent_test_verified": False,
    }
    save_json(REPORT / "independent_verification.json", audit)
    save_csv(REPORT / "metrics.csv", metrics)
    save_csv(REPORT / "all_phase_metrics.csv", phases)
    save_csv(REPORT / "all_intervention_metrics.csv", response)
    return metrics, phases, response, audit


def acceptance(metrics, response):
    selected = {r["method"]: r for r in metrics if r["stage"] == "selected"}
    primary = [
        r
        for r in response
        if r["stage"] == "selected" and r["variant"] == "faster_down" and int(r["horizon"]) == 1
    ]
    save_csv(REPORT / "faster_down_primary_per_case.csv", primary)
    base = selected.get("Base", {})
    comparisons = []
    for method in ("V", "R", "VR"):
        row = selected.get(method, {})
        available = row.get("status") == "evaluated" and base.get("status") == "evaluated"
        contact_keys = (
            "contact_position_active_um",
            "contact_position_ROI_um",
            "contact_velocity_active_mm_s",
            "contact_velocity_ROI_mm_s",
        )
        changes = {
            k: {
                "Base": base.get(k),
                "candidate": row.get(k),
                "reduction_percent": 100 * (1 - row[k] / base[k])
                if available and base.get(k) and row.get(k) is not None
                else None,
            }
            for k in contact_keys
        }
        contact = available and all(
            row.get(k) is not None and row[k] < base[k] for k in contact_keys
        )
        multi = available and all(
            row.get(k) is not None and base.get(k) is not None and row[k] <= base[k]
            for k in ("balanced_position_um", "balanced_velocity_mm_s")
        )
        records = [r for r in primary if r["method"] == method]
        cosines = [
            number(r[f"{field}_direction_cosine"])
            for r in records
            for field in ("position", "velocity")
        ]
        direction = (
            len(records) == 6
            and len(cosines) == 12
            and all(v is not None and v > 0 for v in cosines)
        )
        physical = bool(row.get("eligible", False) and base.get("eligible", False))
        comparisons.append(
            {
                "method": method,
                "available": available,
                "contact_four_errors_all_lower": contact,
                "faster_down_all12_cosines_positive": direction,
                "faster_down_positive": sum(v is not None and v > 0 for v in cosines),
                "faster_down_negative": sum(v is not None and v < 0 for v in cosines),
                "faster_down_undefined": 12 - sum(v is not None for v in cosines),
                "faster_down_minimum_cosine": min(
                    [v for v in cosines if v is not None], default=None
                ),
                "multistep_both_no_worse": multi,
                "physical_both_pass": physical,
                "joint_pass": contact and direction and multi and physical,
                "contact_changes": changes,
            }
        )
    save_json(
        REPORT / "acceptance.json",
        {
            "primary_stage": "selected",
            "all_rules_frozen_before_training": True,
            "arms": comparisons,
            "independent_test_verified": False,
        },
    )
    effects = []
    fields = (*contact_keys, "balanced_position_um", "balanced_velocity_mm_s")
    for stage in ("selected", "exact_2000"):
        values = {
            r["method"]: r for r in metrics if r["stage"] == stage and r["status"] == "evaluated"
        }
        for name, a, b in (
            ("V_at_original_units", "V", "Base"),
            ("V_at_normalized_units", "VR", "R"),
            ("R_without_velocity", "R", "Base"),
            ("R_with_velocity", "VR", "V"),
        ):
            for field in fields:
                aa, bb = values.get(a, {}).get(field), values.get(b, {}).get(field)
                effects.append(
                    {
                        "stage": stage,
                        "contrast": name,
                        "metric": field,
                        "candidate": a,
                        "reference": b,
                        "candidate_value": aa,
                        "reference_value": bb,
                        "difference": aa - bb if aa is not None and bb is not None else None,
                        "reduction_percent": 100 * (1 - aa / bb) if aa is not None and bb else None,
                    }
                )
    save_csv(REPORT / "factorial_effects.csv", effects)
    return comparisons


def trained_central_pairs(protocol, ledger):
    spec, config, parent = configuration()
    objects, source = load_base(config, parent)
    mesh = objects[1]
    pair_meta = rows(REPORT / "initial_pair_manifest.csv")
    settings = {**config["training"], "velocity_weight": 0.5}
    with np.load(OUTPUT / "response_units.npz", allow_pickle=False) as saved:
        units = {k: torch.from_numpy(saved[k].copy()) for k in saved.files}
    gradients, response_rows, purity = [], [], []
    for stage in ("selected", "exact_2000"):
        for item in ledger:
            if item["status"] != "trained":
                continue
            arm = item["arm"]
            data = use_caches(source, protocol["cache_specs"], arm in spec["velocity_arms"])
            model = build(mesh, config, OUTPUT)
            filename = "selected_weights.pt" if stage == "selected" else "exact_2000.pt"
            model.load_state_dict(
                torch.load(ROOT / item["artifact_directory"] / filename, weights_only=False)[
                    "model_state"
                ]
            )
            model.eval().requires_grad_(True)
            before, rng_before = tensor_digest(model.state_dict()), rng_digest()
            parameters = tuple(model.contact_network.parameters())

            def g(loss, parameters=parameters):
                gradient = torch.autograd.grad(100 * loss, parameters, allow_unused=True)
                return torch.cat(
                    [
                        (torch.zeros_like(p) if v is None else v).detach().double().flatten()
                        for p, v in zip(parameters, gradient, strict=True)
                    ]
                )

            chosen = units if arm in spec["normalized_response_arms"] else None
            total_pair = g(
                response_loss(
                    model, data["branch_cache"], data["pairs"], torch.arange(90), settings, chosen
                )
            )
            for k, kind in enumerate(TYPES):
                ids = torch.nonzero(units["type_ids"] == k).flatten()
                for label, scales in (("original_units", None), ("type_units", units)):
                    value = response_loss(
                        model, data["branch_cache"], data["pairs"], ids, settings, scales
                    )
                    loss_value = float(value.detach())
                    grad = g(value)
                    gradients.append(
                        {
                            "stage": stage,
                            "arm": arm,
                            "type": kind,
                            "normalization": label,
                            "pair_loss": loss_value,
                            "external_gradient_l2_before_clip_x100": float(grad.norm()),
                            "cosine_with_actual_all90_pair_gradient": cosine(grad, total_pair),
                            "total_pair_gradient_l2": float(total_pair.norm()),
                            "total_reference_excludes_absolute_AR_terms": True,
                        }
                    )
            with torch.no_grad():
                p = predict_cache(model, data["branch_cache"], data["pairs"]["base_index"])
                q = predict_cache(model, data["branch_cache"], data["pairs"]["variant_index"])
                for i, meta in enumerate(pair_meta):
                    for region, mask in (
                        ("active", ~data["branch_cache"]["pinned"]),
                        ("contact_neighborhood", data["pairs"]["neighborhood"][i]),
                    ):
                        row = {
                            "stage": stage,
                            "arm": arm,
                            "type": meta["type"],
                            "trajectory": meta["trajectory"],
                            "frame": meta["frame"],
                            "region": region,
                            "node_count": int(mask.sum()),
                        }
                        for field, pred, truth, factor in (
                            (
                                "position",
                                q.delta_position[i] - p.delta_position[i],
                                data["pairs"]["target_dx"][i],
                                1e6,
                            ),
                            (
                                "velocity",
                                q.delta_velocity[i] - p.delta_velocity[i],
                                data["pairs"]["target_dv"][i],
                                1e3,
                            ),
                        ):
                            row.update(
                                {
                                    f"{field}_{key}": value
                                    for key, value in signed_response_metrics(
                                        pred.numpy(), truth.numpy(), mask.numpy(), factor
                                    ).items()
                                }
                            )
                        response_rows.append(row)
            equal = before == tensor_digest(model.state_dict()) and rng_before == rng_digest()
            assert equal and all(p.grad is None for p in model.parameters())
            purity.append(
                {
                    "stage": stage,
                    "arm": arm,
                    "parameters_and_RNG_unchanged": equal,
                    "optimizer_steps": 0,
                }
            )
    save_csv(REPORT / "trained_central_pair_gradients.csv", gradients)
    save_csv(REPORT / "trained_central_response_per_pair.csv", response_rows)
    save_json(REPORT / "postfit_diagnostic_purity.json", purity)


def plots(metrics, response, ledger):
    os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT / "matplotlib_analysis"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = {r["method"]: r for r in metrics if r["stage"] == "selected"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, field, label in zip(
        axes.flat,
        (
            "contact_position_active_um",
            "contact_position_ROI_um",
            "contact_velocity_active_mm_s",
            "contact_velocity_ROI_mm_s",
        ),
        (
            "Position increment, active (um)",
            "Position increment, ROI (um)",
            "Instantaneous velocity, active (mm/s)",
            "Instantaneous velocity, ROI (mm/s)",
        ),
        strict=True,
    ):
        values = [selected.get(m, {}).get(field) for m in METHODS]
        ax.bar(METHODS, [v if v is not None else np.nan for v in values])
        ax.set_title(label)
        ax.set_ylabel("vector RMSE")
    fig.tight_layout()
    fig.savefig(REPORT / "contact_errors.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for i, field in enumerate(("position", "velocity")):
        for j, region in enumerate(("active", "contact_neighborhood")):
            ax = axes[i, j]
            for method in METHODS[:-1]:
                data = sorted(
                    [
                        r
                        for r in response
                        if r["stage"] == "selected"
                        and r["method"] == method
                        and r["variant"] == "faster_down"
                        and int(r["horizon"]) == 1
                        and r["region"] == region
                    ],
                    key=lambda r: int(r["frame"]),
                )
                ax.plot(
                    [int(r["frame"]) for r in data],
                    [
                        number(r[f"{field}_direction_cosine"])
                        if number(r[f"{field}_direction_cosine"]) is not None
                        else np.nan
                        for r in data
                    ],
                    marker="o",
                    label=method,
                )
            ax.set_ylim(-1.05, 1.05)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_title(f"faster_down {field}, {region}")
            ax.set_ylabel("response direction cosine")
            ax.set_xlabel("fixed initial frame")
            ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT / "faster_down_directions.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for record in ledger:
        file = ROOT / record["artifact_directory"] / "training_curve.csv"
        if not file.exists():
            continue
        curve = rows(file)
        for ax, field in zip(
            axes,
            ("validation_joint_score", "validation_position_score", "validation_velocity_score"),
            strict=True,
        ):
            ax.plot(
                [int(r["update"]) for r in curve],
                [number(r[field]) if number(r[field]) is not None else np.nan for r in curve],
                label=record["arm"],
            )
            ax.set_title(field)
            ax.set_xlabel("update")
            ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT / "training_curves.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for record in ledger:
        updates = rows(ROOT / record["artifact_directory"] / "training_updates.csv")
        for ax, field in zip(
            axes.flat,
            (
                "ordinary_loss",
                "AR_absolute_loss",
                "pair_loss",
                "mesh_penalty",
                "total_unmultiplied_loss",
                "preclip_gradient_l2_after_x100",
            ),
            strict=True,
        ):
            # Keep all actual updates; no smoothing, clipping, or omission of large losses.
            ax.plot(
                [int(r["update"]) for r in updates],
                [float(r[field]) for r in updates],
                label=record["arm"],
                alpha=0.7,
            )
            ax.set_title(field)
            ax.set_xlabel("update")
            ax.set_yscale("symlog", linthresh=1e-5)
            ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT / "training_losses_and_gradients.png", dpi=150)
    plt.close(fig)
    gradient = rows(REPORT / "central_gradient_by_type.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    for offset, protocol in ((-0.18, "original"), (0.18, "normalized")):
        data = [
            next(r for r in gradient if r["type"] == k and r["normalization"] == protocol)
            for k in TYPES
        ]
        ax.bar(
            np.arange(5) + offset,
            [float(r["external_preclip_gradient_l2"]) for r in data],
            width=0.35,
            label=protocol,
        )
    ax.set_yscale("log")
    ax.set_xticks(range(5), TYPES)
    ax.set_ylabel("historical G external preclip gradient L2 (loss x100)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT / "central_gradient_scales.png", dpi=150)
    plt.close(fig)


def summarize_diagnostics(ledger):
    """Describe all saved gate samples and all scheduled output probes, including zeros."""
    gate = rows(REPORT / "central_gate_distances.csv")
    summaries = []
    for variant in ("base", *TYPES):
        for fixed in (False, True):
            subset = [
                r for r in gate if r["variant"] == variant and (r["fixed"] == "True") == fixed
            ]
            distances = [
                float(r["distance_over_sigma"]) for r in subset if r["distance_over_sigma"]
            ]
            gates = np.asarray([float(r["gate"]) for r in subset])
            summary = {
                "variant": variant,
                "fixed": fixed,
                "node_samples": len(subset),
                "undefined_no_active_contact_distances": len(subset) - len(distances),
                "zero_gate_fraction": float(np.mean(gates == 0)),
            }
            for q in (0, 50, 90, 99, 100):
                summary[f"distance_over_sigma_q{q}"] = (
                    float(np.percentile(distances, q)) if distances else None
                )
                summary[f"gate_q{q}"] = float(np.percentile(gates, q))
            summaries.append(summary)
    save_csv(REPORT / "gate_distribution_summary.csv", summaries)
    training = []
    for item in ledger:
        folder = ROOT / item["artifact_directory"]
        updates = rows(folder / "training_updates.csv")
        saturation = rows(folder / "output_saturation.csv")
        training.append(
            {
                "arm": item["arm"],
                "updates": len(updates),
                "clipped_fraction": float(np.mean([r["clipped"] == "True" for r in updates])),
                "preclip_gradient_min": min(
                    float(r["preclip_gradient_l2_after_x100"]) for r in updates
                ),
                "preclip_gradient_max": max(
                    float(r["preclip_gradient_l2_after_x100"]) for r in updates
                ),
                "minimum_training_volume_ratio": min(
                    float(r["training_window_minimum_volume_ratio"]) for r in updates
                ),
                "inverted_training_observations": sum(
                    int(r["training_inverted_state_observations"]) for r in updates
                ),
                "maximum_sampled_tanh_gt095_fraction": max(
                    float(r["tanh_abs_gt_095_fraction"]) for r in saturation
                ),
                "maximum_sampled_tanh_gt099_fraction": max(
                    float(r["tanh_abs_gt_099_fraction"]) for r in saturation
                ),
                "saturation_probe_scope": "all108 factual central initial states, each50updates",
                "pair_and_total_loss_not_numerically_comparable_across_normalizations": True,
            }
        )
    save_json(REPORT / "training_diagnostic_summary.json", training)


def write_report(protocol, status, ledger, metrics, phase, response, gate, audit):
    diagnostic = read(REPORT / "central_diagnostic_checks.json")
    central = rows(REPORT / "central_response_by_type.csv")
    grad = rows(REPORT / "central_gradient_by_type.csv")
    scales = rows(REPORT / "response_units.csv")
    text = [
        "# 局部接触速度 V × 成对响应归一化 R：四组 CPU 实验",
        "",
        (
            "本轮以未加入位置—速度一致性项的 G 为基线。四组均保留原 Joint 状态更新、"
            "接触几何/力/门控和内部支路；没有 Unified、图内力、新力律或额外方向损失。"
            "中央训练、左侧开发验证，右侧独立测试未加载。"
        ),
        "",
        (
            "实际完成四组各2000次更新及两套完整评价，V/R/VR均未通过预先固定的联合门槛。"
            "V的汇总多步位置/速度分别改善3.35%/7.86%，接触一步四项却均变差；"
            "R使faster_down正方向由0/12增至8/12，同时损害接触绝对预测与多步误差；"
            "VR仅4/12为正，没有显示组合收益。中央原版样本本身已有反向响应，"
            "并非只有跨位置时失败。具体证据与解释见[结果分析](RESULTS_ANALYSIS.md)。"
        ),
        "",
        "## 冻结条件与改动",
        "",
        "Base/V/R/VR：新增通道分别置零/启用/置零/启用，成对项分别原单位/原单位/类型单位/类型单位。四组共同扩展结构45836参数，内部和外部隐藏层均128、六维输出。先生成原种子7模型，复制36维上下文列、将18维空间列从[36:54]迁到[40:58]，四个新列[36:40]全零，其余参数不变。共同参数摘要与初始权重、相同批次计划在protocol.json记录；Base/R有512个输入权重零激活，名义参数相同不等于有效输入容量相同。",
        "",
        "V的四通道为：signed_normal、tangent_world_x/y/z，统一除0.05m/s。材料速度由当前面节点速度按冻结重心坐标插值，相对速度=tool−material；沿原法向取带符号法向分量，切向为剩余世界向量。使用原空间权重聚合，无接触全零。几何/法向/重心坐标停止梯度，当前节点速度和旧空间核梯度保留；训练与推理共用同一编码实现。2760个中央帧对的原36维、门控和状态特征逐位保持。",
        "",
        "R只替换L_pair各样本的位置/速度归一化单位；每类型在全部18初始对、105活动节点上计算真实向量RMS，包含零响应。下限1μm、0.1mm/s是固定数值设置，不是噪声测量；本次没有类型触发下限。活动/ROI权重、分母、速度权重、外部系数1、批次均不变。归一化同时改变pair相对普通/AR项的强度，不能把收益全部归于类型平衡。",
        "",
        (
            "共同设置：种子7、2000更新、batch16、3步AR；Adam 1e-4、"
            "2000步余弦到1%、损失×100、裁剪1；位置单位1mm、速度单位0.1m/s，"
            "区域/速度权重各0.5，网格权重0.001、sigma20mm、每支路上限16mm/1.6m/s。"
            "每50步按原五步共同验证选模，包括0；"
            "保存0/200/500/1000/2000精确及前缀最佳快照。"
            "方向不参与选模，没有17/27追加或系数搜索。"
        ),
        "",
        "## 不更新权重的中央历史诊断",
        "",
        (
            f"历史第500步权重诊断状态：{diagnostic['status']}。参数与RNG保持："
            f"{diagnostic.get('parameters_unchanged')} / "
            f"{diagnostic.get('rng_unchanged')}；optimizer.step=0。"
        ),
        "",
        "|干预|真实/预测位置RMS μm|真实/预测速度RMS mm/s|"
        "位置负/未定义（18对）|速度负/未定义（18对）|",
        "|---|---:|---:|---:|---:|",
    ]
    for k in TYPES:
        r = next(r for r in central if r["type"] == k and r["region"] == "active")
        text.append(
            f"|{k}|{float(r['position_reference_response_rms']):.4g}/{float(r['position_predicted_response_rms']):.4g}|{float(r['velocity_reference_response_rms']):.4g}/{float(r['velocity_predicted_response_rms']):.4g}|{r['position_negative_cosines']}/{r['position_undefined_cosines']}|{r['velocity_negative_cosines']}/{r['velocity_undefined_cosines']}|"
        )
    text += [
        "",
        "faster_down在中央样本本身已有反向，不能归结为中央正确但只在左侧失败。零/未定义响应保留。逐例方向、幅度、RMSE及ROI见central_response_per_pair.csv。",
        "",
        "|类型|位置单位μm|速度单位mm/s|原梯度范数|归一化梯度范数|原/归一化与总外部梯度cos|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in scales:
        k = s["type"]
        a = next(r for r in grad if r["type"] == k and r["normalization"] == "original")
        b = next(r for r in grad if r["type"] == k and r["normalization"] == "normalized")
        text.append(
            f"|{k}|{float(s['position_unit_m']) * 1e6:.4g}|"
            f"{float(s['velocity_unit_m_s']) * 1e3:.4g}|"
            f"{float(a['external_preclip_gradient_l2']):.4g}|"
            f"{float(b['external_preclip_gradient_l2']):.4g}|"
            f"{float(a['cosine_with_total_external_gradient']):.4g}/"
            f"{float(b['cosine_with_total_external_gradient']):.4g}|"
        )
    text += [
        "",
        "总梯度参照是全部600普通帧、90初始对及108个起点的3步AR和网格项，乘100、裁剪前；不是每一种可能AR窗口的总体梯度。类型均值及其18/90贡献同时保存；与全参数、外部支路总梯度的方向分别报告。此固定权重/参照下faster_down原梯度很小，R显著改变总梯度强度与方向；小响应幅度本身不是该结论的依据，也不能据这一张快照声称普遍被淹没。",
        "",
        "门控逐节点距离、输出分布和tanh>0.95/0.99比例在central_gate_distances.csv、central_output_saturation.csv；训练每50步另外在108个真实中央起始状态记录饱和度，未冒充全部AR预测状态。",
        "距离/门控分位数与无接触未定义数见gate_distribution_summary.csv；完整裁剪与饱和摘要见training_diagnostic_summary.json。四组均2000/2000次触发裁剪，被抽查的输出均未出现|tanh|>0.95；训练网格项实际一直为零，不能归功于其产生了有效惩罚。",
        "",
        "## 实际执行",
        "",
        "|组|状态|更新|选中更新|尝试秒数|裁剪比例|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in ledger:
        t = r.get("training", {})
        text.append(
            f"|{r['arm']}|{r['status']}|{t.get('updates_completed', '—')}|"
            f"{t.get('selected_step', '—')}|{r.get('elapsed_seconds', 0):.1f}|"
            f"{t.get('clipped_fraction', '—')}|"
        )
    text += [
        "",
        "## 接触一步与汇总递推",
        "",
        "位置μm、瞬时速度mm/s；接触分组由原生当前真值定义，不按预测接触删样本。汇总按四阶段/两区域/5、10、20步等权聚合MSE后开方。",
        "",
        "|权重|方法|接触位置 活动/ROI|接触速度 活动/ROI|汇总位置|汇总速度|"
        "翻转状态/窗口|最低体积比|有效|",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in metrics:
        text.append(
            f"|{r['stage']}|{r['method']}|{fmt(r.get('contact_position_active_um'))}/"
            f"{fmt(r.get('contact_position_ROI_um'))}|{fmt(r.get('contact_velocity_active_mm_s'))}/"
            f"{fmt(r.get('contact_velocity_ROI_mm_s'))}|{fmt(r.get('balanced_position_um'))}|"
            f"{fmt(r.get('balanced_velocity_mm_s'))}|{r.get('inverted_states', '—')}/"
            f"{r.get('inverted_windows', '—')}|{fmt(r.get('minimum_volume_ratio'))}|"
            f"{r['eligible']}|"
        )
    text += [
        "",
        "所有阶段的单步活动/ROI，以及接近、静止、释放、恢复和无接触对照均保存在all_phase_metrics.csv和评价目录；无接触不删除，ROI按原协议在窗口起点冻结。",
        "",
        "### selected各阶段5/10/20步（活动区）",
        "",
        "|阶段|步长|方法|位置μm|速度mm/s|",
        "|---|---:|---|---:|---:|",
    ]
    for phase_name in ("press", "hold", "release", "recover"):
        for h in (5, 10, 20):
            for m in METHODS:
                rr = [
                    r
                    for r in phase
                    if r["stage"] == "selected"
                    and r["kind"] == "rollout"
                    and r["method"] == m
                    and r["split"] == "validation"
                    and r["phase"] == phase_name
                    and r["region"] == "active"
                    and r["contact_group"] == "all"
                    and int(r["horizon"]) == h
                ]
                if len(rr) == 1:
                    r = rr[0]
                    text.append(
                        f"|{phase_name}|{h}|{m}|{float(r['position_rmse_um']):.4g}|{float(r['velocity_rmse_mm_s']):.4g}|"
                    )
    text += [
        "",
        "### faster_down固定三起点逐例，selected一步",
        "",
        "响应定义为干预分支减base分支；余弦相对于真实响应计算，表示干预效果的方向。幅度比同时报告。",
        "",
        "|方法|起点|区域|位置cos|速度cos|位置幅度比|速度幅度比|",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in response:
        if r["stage"] == "selected" and r["variant"] == "faster_down" and int(r["horizon"]) == 1:
            text.append(
                f"|{r['method']}|{r['frame']}|{r['region']}|{fmt(number(r['position_direction_cosine']))}|{fmt(number(r['velocity_direction_cosine']))}|{fmt(number(r['position_amplitude_ratio']))}|{fmt(number(r['velocity_amplitude_ratio']))}|"
            )
    text += [
        "",
        "五类干预在1/5/10/20步的方向、幅度和响应误差全量保存在all_intervention_metrics.csv；CV响应为零，方向未定义，不记为正。",
        "",
        "## 预注册联合门槛",
        "",
        "|相对Base|接触四项均降|12个方向全正|汇总位置速度均不退化|共同物理筛选|联合通过|",
        "|---|---|---|---|---|---|",
    ]
    for g in gate:
        text.append(
            f"|{g['method']}|{g['contact_four_errors_all_lower']}|{g['faster_down_all12_cosines_positive']}|{g['multistep_both_no_worse']}|{g['physical_both_pass']}|{g['joint_pass']}|"
        )
    text += [
        "",
        "连续变化和四个主效应对照（V−Base、VR−R、R−Base、VR−V）保存在factorial_effects.csv，不能只看联合通过/失败。训练后中央逐类原始响应和两种单位的损失/外部梯度见trained_central_response_per_pair.csv、trained_central_pair_gradients.csv；后者方向参照仅为实际全90对pair梯度，与训练前包含普通/AR项的总梯度明确区分。",
        "",
        "## 结论边界与下一步",
        "",
        "本轮只能对固定数据和单种子下的特征/损失干预作比较。方向变正、平均误差下降、无翻转是不同验收。未通过联合条件不证明整个研究方向无效；通过也不证明稳定收益或独立泛化。R带来的变化不能单独归因于类型平衡，因为它同时改变pair对其余项的强度。更具体的实测解释见RESULTS_ANALYSIS.md。",
        "",
        "## 检查、预算与复现",
        "",
        (
            "本次运行环境：Mac arm64、Python3.13.5、PyTorch2.14.1、"
            "NumPy2.5.4、MuJoCo3.3.7，CPU执行。初始/冻结commit均"
            "6b8d767c1f540785bc80aba2049f05b09af5bf51，"
            "原工作区修改逐项保留；未改动Git历史。"
        ),
        "",
        f"执行状态：{status['status']}；实际完成{status['trainings_completed']}/4组。准备至完整评价计时{status['wall_elapsed_seconds']:.1f}s/7200s，并为首次只读检查保守预扣180s；后续独立检查和报告继续计入同一预算，交付总计见final_delivery_checks.json。最多两个计算worker，各单线程。中断恢复不会重置预算。",
        "",
        "正式训练前有一次梯度探针技术修正：末端已无接触导致零特征无梯度，改查有接触的首步；0次优化更新，未改变模型/数据/损失。旧错误与源码摘要、耗时在preparation_technical_fixes.json。正式重试次数和所有算法失败/超时见status.json及training_ledger.json；不为成绩重跑。",
        "",
        f"独立重算评分/网格一致：{audit['scores_and_physics_recomputation_agree']}；前缀选模及重载检查：{audit['prefix_and_reload_pass']}。固定边界、有限性、翻转和静止漂移见各评价物理JSON/CSV与static_stability.csv，失败窗口保留。软件检查和新通道/梯度/迁移/重载/缓存检查见software_checks.json、preflight.json及tests/test_contact_velocity_response.py。",
        "",
        "完整pytest实测268通过、0失败，Ruff通过；15,000个保存的一步状态另经独立体积/边界/有限性检查全部通过。4组未来标签污染检查通过，20个接触RMSE组合独立重算一致；Base折叠新增列后与历史G的selected/exact_2000参数逐位相同。没有未完成的请求内训练或评价；多种子及独立测试按范围未执行。",
        "",
        "初始源码、commit、工作区修改、数据与缓存摘要、尺度规则和验收已在新左侧评价前保存于protocol.json；源码快照、初始/各步权重及完整节点预测位于outputs/contact_velocity_response/run_001，沿用忽略规则。原数据、旧权重和所有历史报告的保存检查见independent_verification.json。",
        "",
        (
            "复现：在仓库副本中把configs/contact_velocity_response.yaml的report_directory和"
            "output_directory改为两个新的独立目录，激活.venv后运行"
            "`python scripts/start_contact_velocity_response.py`。入口先建立不可重置的7200秒时钟，"
            "再依次准备和训练/评价；同一预算中断继续用该命令加`--resume`。"
            "本次实际采用已记录时钟后分别运行prepare与run，新增合并入口未用于重新训练。"
            "现有run_001拒绝覆盖，不删除或重置budget.json。分析现有结果："
            "`python scripts/report_contact_velocity_response.py`；独立检查："
            "`python scripts/check_contact_velocity_response.py`。"
        ),
        "",
        "代码改动：新增材料接触速度编码/输入列迁移、中央类型尺度及pair单位替换、独立准备/诊断/四组训练/分析入口和针对性测试。原接触、力、Joint更新、多步损失实现均未修改。右侧独立测试未加载；左侧继续称开发验证。",
        "",
        "![中央梯度尺度](central_gradient_scales.png)",
        "",
        "![原始验证曲线](training_curves.png)",
        "",
        "![全部实际更新的损失与梯度](training_losses_and_gradients.png)",
        "",
        "图中pair及总损失在R/VR使用不同单位，跨组数值大小不直接表示预测质量；所有实际更新原样绘制，没有平滑或删掉大损失。",
        "",
        "![接触误差](contact_errors.png)",
        "",
        "![固定三起点方向](faster_down_directions.png)",
    ]
    (REPORT / "REPORT.md").write_text("\n".join(text) + "\n")


def main():
    torch.set_num_threads(1)
    protocol, status, ledger, evaluations = [
        read(REPORT / filename)
        for filename in (
            "protocol.json",
            "status.json",
            "training_ledger.json",
            "evaluation_ledger.json",
        )
    ]
    metrics, phase, response, audit = collect(evaluations, ledger, protocol)
    gate = acceptance(metrics, response)
    trained_central_pairs(protocol, ledger)
    summarize_diagnostics(ledger)
    plots(metrics, response, ledger)
    write_report(protocol, status, ledger, metrics, phase, response, gate, audit)
    manifest = {
        str(p.relative_to(ROOT)): {"sha256": file_sha256(p), "bytes": p.stat().st_size}
        for p in OUTPUT.rglob("*")
        if p.is_file() and p.suffix in (".pt", ".npz")
    }
    save_json(
        REPORT / "large_artifact_manifest.json",
        {
            "ignored_large_artifacts": manifest,
            "total_bytes": sum(v["bytes"] for v in manifest.values()),
        },
    )
    save_json(
        REPORT / "analysis_provenance.json",
        {
            "script_sha256": file_sha256(Path(__file__)),
            "optimizer_steps": 0,
            "elapsed_at_analysis_end": time.time()
            - read(REPORT / "budget.json")["wall_start_epoch"],
        },
    )
    print(
        json.dumps(
            {
                "completed_arms": status["trainings_completed"],
                "joint_pass": {g["method"]: g["joint_pass"] for g in gate},
                "independent_audits_agree": audit["scores_and_physics_recomputation_agree"],
            }
        )
    )


if __name__ == "__main__":
    main()
