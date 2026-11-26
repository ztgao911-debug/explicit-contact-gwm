"""Analyze the frozen two-arm experiment, including null or adverse results."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from verify_bounded_search import verify_evaluation

from contact_gwm.data.gaussian_pairs import file_sha256, read_npz

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "experiments/position_velocity_consistency/run_002"
OUTPUT = ROOT / "outputs/position_velocity_consistency/run_002"
METHODS = ("original", "consistent", "CV")


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def row_for(rows, method, region, *, phase="all", group="contact"):
    selected = [
        r
        for r in rows
        if r["method"] == method
        and r["split"] == "validation"
        and r["phase"] == phase
        and r["region"] == region
        and r["contact_group"] == group
    ]
    if len(selected) != 1:
        raise ValueError(f"Missing/duplicate common metric {method}/{region}/{phase}/{group}")
    return selected[0]


def summary_metrics(ledger, evaluations):
    result, phases, responses, audit = [], [], [], []
    mesh = read_npz(ROOT / "data/mujoco_soft_pilot/pilot_001/mesh.npz")
    for record in evaluations:
        stage = record["stage"]
        folder = OUTPUT / "evaluation" / stage
        one = csv_rows(folder / "ordinary/one_step_metrics.csv")
        for method in METHODS:
            outcome = record["per_method"].get(method)
            if outcome is None:
                continue
            scores = outcome["scores"]
            row = {
                "stage": stage,
                "method": method,
                "eligible": outcome["eligible"],
                "joint_score": scores["joint_score"],
                "balanced_position_um": 1000 * math.sqrt(scores["position_score"])
                if scores["position_score"] is not None
                else None,
                "balanced_velocity_mm_s": 100 * math.sqrt(scores["velocity_score"])
                if scores["velocity_score"] is not None
                else None,
                "inverted_states": outcome["inverted_states"],
                "inverted_windows": outcome["inverted_windows"],
                "minimum_volume_ratio": outcome["minimum_volume_ratio"],
                "selected_update": None
                if method == "CV"
                else next(
                    (
                        r["training"]["selected_step"]
                        for r in ledger
                        if r["arm"] == method and r["status"] == "trained"
                    ),
                    None,
                )
                if stage == "selected"
                else 2000,
            }
            for region, label in (("active", "active"), ("contact_neighborhood", "ROI")):
                item = row_for(one, method, region)
                row[f"contact_position_{label}_um"] = float(item["increment_rmse_um"])
                row[f"contact_velocity_{label}_mm_s"] = float(item["velocity_rmse_mm_s"])
                row[f"contact_pairs_{label}"] = int(item["frame_count"])
            result.append(row)
            try:
                checked = verify_evaluation(
                    folder, ROOT / "data/mujoco_soft_pilot/pilot_001", mesh, method
                )
                audit.append({"stage": stage, "method": method, **checked})
            except Exception as error:
                audit.append(
                    {"stage": stage, "method": method, "passed": False, "error": str(error)}
                )
        for kind, file in (
            ("one_step", "one_step_metrics.csv"),
            ("rollout", "rollout_metrics.csv"),
        ):
            for r in csv_rows(folder / "ordinary" / file):
                phases.append({"stage": stage, "kind": kind, **r})
        for r in csv_rows(folder / "response_evaluation/per_case_response_metrics.csv"):
            responses.append({"stage": stage, **r})
    write_csv(REPORT / "metrics.csv", result)
    write_csv(REPORT / "all_phase_metrics.csv", phases)
    write_csv(REPORT / "all_intervention_metrics.csv", responses)
    return result, phases, responses, audit


def defect_metrics():
    """Recompute predicted vs native defects, using future truth for scoring only."""
    source = ROOT / "data/mujoco_soft_pilot/pilot_001"
    mesh = read_npz(source / "mesh.npz")
    active = ~mesh["pinned_mask"]
    rows = []
    for stage in ("selected", "exact_2000"):
        folder = OUTPUT / "evaluation" / stage
        with np.load(folder / "ordinary/one_step_predictions.npz", allow_pickle=False) as saved:
            for name in (
                "center_shallow",
                "center_deep",
                "left_shallow",
                "left_deep",
                "no_contact",
            ):
                native = read_npz(source / f"{name}.npz")
                x, v = native["node_position_world"], native["node_velocity_world"]
                target = np.diff(x, axis=0) - 0.005 * (v[:-1] + v[1:])
                for method in METHODS:
                    pkey, vkey = (
                        f"{name}__{method}__next_position",
                        f"{name}__{method}__next_velocity",
                    )
                    if pkey not in saved:
                        continue
                    prediction = saved[pkey] - x[:-1] - 0.005 * (v[:-1] + saved[vkey])
                    for region in ("active", "contact_neighborhood"):
                        mask = (
                            np.broadcast_to(active, target.shape[:-1])
                            if region == "active"
                            else saved[f"{name}__contact_neighborhood_mask"][:-1]
                        )
                        error = prediction - target
                        for phase in (-1, 0, 1, 2, 3, 4):
                            phase_mask = (
                                np.ones(len(target), dtype=bool)
                                if phase == -1
                                else native["phase_id"][:-1] == phase
                            )
                            keep = mask & phase_mask[:, None]
                            if not keep.any():
                                continue
                            rows.append(
                                {
                                    "stage": stage,
                                    "method": method,
                                    "trajectory": name,
                                    "region": region,
                                    "phase_id": phase,
                                    "node_frames": int(keep.sum()),
                                    "native_defect_vector_rms_um": float(
                                        np.sqrt(np.square(target[keep]).sum(-1).mean()) * 1e6
                                    ),
                                    "predicted_defect_vector_rms_um": float(
                                        np.sqrt(np.square(prediction[keep]).sum(-1).mean()) * 1e6
                                    ),
                                    "defect_matching_vector_rmse_um": float(
                                        np.sqrt(np.square(error[keep]).sum(-1).mean()) * 1e6
                                    ),
                                }
                            )
    write_csv(REPORT / "integral_defect_metrics.csv", rows)
    pooled = []
    for stage in ("selected", "exact_2000"):
        for method in METHODS:
            for region in ("active", "contact_neighborhood"):
                selected = [
                    r
                    for r in rows
                    if r["stage"] == stage
                    and r["method"] == method
                    and r["region"] == region
                    and r["phase_id"] == -1
                    and r["trajectory"].startswith("left_")
                ]
                count = sum(r["node_frames"] for r in selected)
                if not count:
                    continue
                pooled.append(
                    {
                        "stage": stage,
                        "method": method,
                        "region": region,
                        "node_frames": count,
                        **{
                            key: math.sqrt(
                                sum(r["node_frames"] * r[key] ** 2 for r in selected) / count
                            )
                            for key in (
                                "native_defect_vector_rms_um",
                                "predicted_defect_vector_rms_um",
                                "defect_matching_vector_rmse_um",
                            )
                        },
                    }
                )
    write_csv(REPORT / "integral_defect_validation_summary.csv", pooled)
    return rows


def checks(protocol, ledger, audits):
    selections = []
    for r in ledger:
        if r["status"] != "trained":
            continue
        folder = ROOT / r["artifact_directory"]
        history = read(folder / "checkpoint_selection.json")
        available = [h for h in history if h["scores"]["joint_score"] is not None]
        best = min(available, key=lambda h: h["scores"]["joint_score"])
        saved = torch.load(folder / "selected_weights.pt", weights_only=False)
        selections.append(
            {
                "arm": r["arm"],
                "selected_update": saved["selected_step"],
                "matches_common_argmin": best["update"] == saved["selected_step"],
                "includes_step_zero": history[0]["update"] == 0,
                "reload_twenty_steps_bitwise_equal": r["reload"][
                    "twenty_step_position_velocity_bitwise_equal"
                ],
            }
        )
    historical_weights = []
    original = next(
        (r for r in ledger if r["arm"] == "original" and r["status"] == "trained"), None
    )
    if original:
        for new_name, old_name in (
            ("selected_weights.pt", "prefix_2000.pt"),
            ("exact_2000.pt", "exact_2000.pt"),
        ):
            new = torch.load(ROOT / original["artifact_directory"] / new_name, weights_only=False)[
                "model_state"
            ]
            old = torch.load(
                ROOT / "outputs/ab_training_force/run_001/train/seed_7/G/attempt_01" / old_name,
                weights_only=False,
            )["model_state"]
            historical_weights.append(
                {
                    "new": new_name,
                    "old": old_name,
                    "bitwise_equal": all(torch.equal(value, old[k]) for k, value in new.items()),
                }
            )
    changed = {
        key: [name for name, digest in protocol[key].items() if file_sha256(ROOT / name) != digest]
        for key in ("source_hashes", "data_hashes", "cache_hashes", "historical_report_hashes")
    }
    big_changed = [
        name
        for name, item in protocol["parent_large_artifacts"].items()
        if file_sha256(ROOT / name) != item["sha256"]
    ]
    first = {
        arm: csv_rows(OUTPUT / "train" / arm / "attempt_01/training_updates.csv")[0]
        for arm in ("original", "consistent")
    }
    first_components = {
        new: float(first["consistent"][new]) == float(first["original"][old])
        for new, old in (
            ("ordinary_loss", "last_ordinary_loss"),
            ("window_loss", "last_window_loss"),
            ("initial_pair_loss", "last_initial_pair_loss"),
            ("mesh_penalty", "last_mesh_penalty"),
        )
    }
    changed_conditions = [
        e["path"]
        for e in protocol["conditioning_dependencies"].values()
        if file_sha256(ROOT / e["path"]) != e["sha256"]
    ]
    result = {
        "evaluation_audits": audits,
        "all_evaluation_scores_and_physics_agree": all(r.get("passed", False) for r in audits),
        "selection_and_reload_checks": selections,
        "all_selection_and_reload_checks_pass": all(
            r["matches_common_argmin"]
            and r["includes_step_zero"]
            and r["reload_twenty_steps_bitwise_equal"]
            for r in selections
        ),
        "original_reproduces_historical_seed7": historical_weights,
        "first_update_original_loss_components_bitwise_equal": first_components,
        "conditioning_dependencies_changed": changed_conditions,
        "changed_frozen_files": changed,
        "historical_large_files_checked": len(protocol["parent_large_artifacts"]),
        "historical_large_files_changed": big_changed,
        "independent_test_verified": False,
    }
    write_json(REPORT / "independent_verification.json", result)
    return result


def acceptance(metrics, responses):
    summary = {r["method"]: r for r in metrics if r["stage"] == "selected"}
    if not {"original", "consistent"} <= summary.keys():
        result = {"passes_requested_evidence_gate": False, "reason": "missing trained arm"}
        write_json(REPORT / "acceptance.json", result)
        return result, []
    contact = []
    for field in ("position", "velocity"):
        for region in ("active", "ROI"):
            key = f"contact_{field}_{region}_" + ("um" if field == "position" else "mm_s")
            a, b = summary["original"][key], summary["consistent"][key]
            contact.append(
                {
                    "metric": key,
                    "original": a,
                    "consistent": b,
                    "reduction_percent": 100 * (1 - b / a),
                    "strictly_lower": b < a,
                }
            )
    faster = [
        r
        for r in responses
        if r["stage"] == "selected"
        and r["variant"] == "faster_down"
        and int(r["horizon"]) == 1
        and r["method"] in ("original", "consistent")
    ]
    directions = []
    for field in ("position", "velocity"):
        for region in ("active", "contact_neighborhood"):
            record = {"field": field, "region": region}
            for method in ("original", "consistent"):
                selected = [r for r in faster if r["method"] == method and r["region"] == region]
                assert len(selected) == 3
                cosines = [
                    float(r[f"{field}_direction_cosine"])
                    for r in selected
                    if r[f"{field}_direction_cosine"] != ""
                ]
                record[f"{method}_negative"] = sum(c < 0 for c in cosines)
                record[f"{method}_nonpositive"] = sum(c <= 0 for c in cosines)
                record[f"{method}_undefined"] = 3 - len(cosines)
                record[f"{method}_min_cosine"] = min(cosines) if cosines else None
                amplitudes = [
                    float(r[f"{field}_amplitude_ratio"])
                    for r in selected
                    if r[f"{field}_amplitude_ratio"] != ""
                ]
                record[f"{method}_mean_amplitude_ratio"] = (
                    float(np.mean(amplitudes)) if amplitudes else None
                )
            directions.append(record)
    fewer_negative = sum(r["consistent_negative"] for r in directions) < sum(
        r["original_negative"] for r in directions
    )
    no_worse_cells = all(
        r["consistent_nonpositive"] <= r["original_nonpositive"]
        and r["consistent_undefined"] <= r["original_undefined"]
        for r in directions
    )
    physical = all(summary[m]["eligible"] for m in ("original", "consistent"))
    contact_pass = all(r["strictly_lower"] for r in contact)
    result = {
        "primary_checkpoint": "same five-step joint validation including zero",
        "same_physical_gate_both_pass": physical,
        "all_four_contact_errors_strictly_lower": contact_pass,
        "faster_down_fewer_negative_cosines": fewer_negative,
        "faster_down_no_field_region_worsens_in_nonpositive_or_undefined": no_worse_cells,
        "direction_acceptance": fewer_negative and no_worse_cells,
        "passes_requested_evidence_gate": physical
        and contact_pass
        and fewer_negative
        and no_worse_cells,
        "contact_comparison": contact,
        "direction_comparison": directions,
        "one_seed_development_only": True,
        "independent_test_verified": False,
    }
    write_json(REPORT / "acceptance.json", result)
    write_csv(REPORT / "contact_comparison.csv", contact)
    write_csv(REPORT / "faster_down_direction_counts.csv", directions)
    write_csv(REPORT / "faster_down_primary_per_case.csv", faster)
    return result, directions


def plots(metrics, responses, ledger):
    os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT / "matplotlib_analysis"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, field in zip(
        axes.flat,
        (
            "contact_position_active_um",
            "contact_velocity_active_mm_s",
            "contact_position_ROI_um",
            "contact_velocity_ROI_mm_s",
        ),
        strict=True,
    ):
        for offset, stage in ((-0.18, "selected"), (0.18, "exact_2000")):
            values = [
                next(
                    (r[field] for r in metrics if r["stage"] == stage and r["method"] == method),
                    np.nan,
                )
                for method in METHODS
            ]
            ax.bar(np.arange(3) + offset, values, 0.35, label=stage)
        ax.set_xticks(range(3), METHODS)
        ax.set_title(field)
        ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT / "contact_errors.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for record in ledger:
        folder = ROOT / record["artifact_directory"]
        curve = csv_rows(folder / "training_curve.csv")
        for ax, field in zip(
            axes,
            ("validation_joint_score", "validation_position_score", "validation_velocity_score"),
            strict=True,
        ):
            ax.plot(
                [int(r["update"]) for r in curve],
                [float(r[field]) if r[field] else np.nan for r in curve],
                label=record["arm"],
            )
            ax.set_title(field)
            ax.set_xlabel("update")
            ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT / "training_curves.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for row, field in enumerate(("position", "velocity")):
        for col, region in enumerate(("active", "contact_neighborhood")):
            ax = axes[row, col]
            for method in ("original", "consistent"):
                selected = sorted(
                    [
                        r
                        for r in responses
                        if r["stage"] == "selected"
                        and r["variant"] == "faster_down"
                        and int(r["horizon"]) == 1
                        and r["method"] == method
                        and r["region"] == region
                    ],
                    key=lambda r: int(r["frame"]),
                )
                ax.plot(
                    [int(r["frame"]) for r in selected],
                    [
                        float(r[f"{field}_direction_cosine"])
                        if r[f"{field}_direction_cosine"]
                        else np.nan
                        for r in selected
                    ],
                    marker="o",
                    label=method,
                )
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_ylim(-1.05, 1.05)
            ax.set_title(f"faster_down {field}, {region}")
            ax.set_xlabel("fixed initial frame")
            ax.set_ylabel("signed response cosine")
            ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT / "faster_down_directions.png", dpi=150)
    plt.close(fig)
    calibration = csv_rows(
        ROOT
        / "experiments/position_velocity_consistency/run_001/integration_calibration_by_group.csv"
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, source in zip(axes, ("ordinary", "branches"), strict=True):
        names = ("left_endpoint", "right_endpoint", "trapezoid")
        selected = [
            next(
                r
                for r in calibration
                if r["source"] == source
                and r["method"] == name
                and r["region"] == "active"
                and r["phase"] == "all"
                and r["contact_group"] == "all"
            )
            for name in names
        ]
        ax.bar(range(3), [float(r["vector_rmse_um"]) for r in selected])
        ax.set_xticks(range(3), ("left v", "right v", "trapezoid"))
        ax.set_title(f"central {source}")
        ax.set_ylabel("native integral approximation error (um)")
    fig.tight_layout()
    fig.savefig(REPORT / "integration_calibration.png", dpi=150)
    plt.close(fig)


def report(protocol, status, ledger, metrics, gate, directions, audit):
    lines = [
        "# 原版与位置—速度一致性监督：固定种子对照",
        "",
        (
            "本轮只比较原版 G 与新增积分缺陷耦合监督的 G；"
            "两组网络、推理更新、接触条件和数据相同。不是 Unified 加速度结构实验。"
        ),
        "",
        "## 先校准积分近似",
        "",
        (
            "只用中央600普通帧对与108分支的2160帧对。"
            "以独立求解器保存的位移为积分参考，梯形近似的活动节点向量RMSE："
            "普通轨迹5.819 μm，干预分支134.666 μm；"
            "逐轴99%绝对缺陷约246.725/253.341/321.009 μm。"
            "初始零缺陷容差方案超过预设100 μm上限，按规则停止，0次训练；"
            "记录保留在run_001。"
        ),
        "",
        "因此在读取开发验证成绩、启动任何正式训练前，改为匹配真值积分缺陷；未放宽原阈值：",
        "",
        "```text",
        "d_native = (x_next_true-x_current_true) - dt/2*(v_current_true+v_next_true)",
        "d_pred   = dx_pred - dt*v_current - dt/2*dv_pred",
        "L_c      = regional_coordinate_MSE((d_pred-d_native)/0.001)",
        "L_new    = 100*(L_ordinary+L_AR+L_pair+0.001*L_mesh + L_c_ordinary+mean(L_c_AR))",
        "```",
        "",
        "dt=0.01s；活动区与ROI各0.5；一致性系数固定为1，不搜索。原始监督、速度权重0.5、网格项、损失×100、Adam、学习率1e-4及2000更新余弦调度、batch16、3步AR、每50步五步验证选模（包括0步）均保持。两组45324参数、相同种子7和初始权重、相同批次顺序。",
        "",
        (
            "真值缺陷只进入损失。普通当前状态正确时，新项等价于惩罚 "
            "`position_error - dt/2*velocity_error`；多步时匹配相邻误差的梯形关系。"
            "它是额外误差耦合监督，不是推理时硬约束，也不识别真实连续加速度。"
            "不能将其收益全部归于离散状态更新公式已被修复。"
        ),
        "",
        "G仍为既有拓扑辅助连续表面、同一纯弹性点力及同一编码器。AR按各自预测状态重算接触，条件查询停止梯度；后续真实软体状态/接触/力不回填。左侧为反复使用的开发验证，右侧未加载。",
        "",
        "## 实际训练与单步结果",
        "",
        "|组别|状态|实际更新|选中更新|单次尝试秒数|",
        "|---|---|---:|---:|---:|",
    ]
    for r in ledger:
        t = r.get("training", {})
        lines.append(
            f"|{r['arm']}|{r['status']}|{t.get('updates_completed', '—')}|"
            f"{t.get('selected_step', '—')}|{r['elapsed_seconds']:.1f}|"
        )
    lines += [
        "",
        "位置增量μm、瞬时速度mm/s；活动/ROI均报告。主结果使用共同验证选中的权重，exact_2000为预定补充。",
        "",
        "|权重|方法|接触位置 活动/ROI|接触速度 活动/ROI|汇总位置|汇总速度|翻转状态/窗口|有效|",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in metrics:
        lines.append(
            f"|{r['stage']}|{r['method']}|{r['contact_position_active_um']:.4g}/{r['contact_position_ROI_um']:.4g}|{r['contact_velocity_active_mm_s']:.4g}/{r['contact_velocity_ROI_mm_s']:.4g}|{r['balanced_position_um']:.4g}|{r['balanced_velocity_mm_s']:.4g}|{r['inverted_states']}/{r['inverted_windows']}|{r['eligible']}|"
        )
    lines += [
        "",
        "## 全部阶段与短时递推",
        "",
        "以下为selected、活动区；ROI、接近、无接触及全部5/10/20步在all_phase_metrics.csv和各评价目录完整保留。阶段按窗口起点分类，不通过移除无接触或失败窗口改善成绩。",
        "",
        "|阶段|步长|方法|位置μm|速度mm/s|",
        "|---|---:|---|---:|---:|",
    ]
    one_rows = csv_rows(REPORT / "evaluation/selected/ordinary/one_step_metrics.csv")
    contact_lines = [
        "",
        "接触帧的一步误差另按阶段拆开，位置μm、速度mm/s：",
        "",
        "|阶段|区域|方法|帧对数|位置增量|瞬时速度|",
        "|---|---|---|---:|---:|---:|",
    ]
    for phase in ("press", "hold", "release"):
        for region in ("active", "contact_neighborhood"):
            for method in METHODS:
                r = row_for(one_rows, method, region, phase=phase)
                contact_lines.append(
                    f"|{phase}|{region}|{method}|{r['frame_count']}|"
                    f"{float(r['increment_rmse_um']):.4g}|{float(r['velocity_rmse_mm_s']):.4g}|"
                )
    contact_lines += [
        "",
        "左侧恢复阶段没有满足有力接触标记的帧；恢复/无接触帧仍完整计入相应评价。",
        "",
    ]
    insert = lines.index("## 全部阶段与短时递推")
    lines[insert:insert] = contact_lines
    phase_rows = csv_rows(REPORT / "all_phase_metrics.csv")
    for phase in ("press", "hold", "release", "recover"):
        for h in (5, 10, 20):
            for method in METHODS:
                rows = [
                    r
                    for r in phase_rows
                    if r["stage"] == "selected"
                    and r["kind"] == "rollout"
                    and r["method"] == method
                    and r["split"] == "validation"
                    and r["phase"] == phase
                    and r["region"] == "active"
                    and r["contact_group"] == "all"
                    and int(r["horizon"]) == h
                ]
                if len(rows) == 1:
                    r = rows[0]
                    lines.append(
                        f"|{phase}|{h}|{method}|{float(r['position_rmse_um']):.4g}|{float(r['velocity_rmse_mm_s']):.4g}|"
                    )
    lines += [
        "",
        "## faster_down方向与幅度",
        "",
        "固定左深70/110/150起点，一步响应为干预减base，不是整体运动方向。",
        "",
        "|量|区域|原版负方向/3|一致性负方向/3|原版最低cos|一致性最低cos|原版/一致性平均幅度比|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in directions:
        lines.append(
            f"|{r['field']}|{r['region']}|{r['original_negative']}|{r['consistent_negative']}|{r['original_min_cosine']:.4g}|{r['consistent_min_cosine']:.4g}|{r['original_mean_amplitude_ratio']:.4g}/{r['consistent_mean_amplitude_ratio']:.4g}|"
        )
    lines += [
        "",
        "逐起点响应、全部五类干预和1/5/10/20步均保存在all_intervention_metrics.csv。CV响应为零、余弦未定义，不写成方向正确。单种子下的三个起点比较不代表跨种子稳定性。",
        "",
        "## 预先规定的判断与解释",
        "",
        (
            "接触活动/ROI的位移与速度四项均下降："
            f"**{gate.get('all_four_contact_errors_strictly_lower', False)}**。"
            "faster_down负方向减少且各量/区域非正和未定义数不恶化："
            f"**{gate.get('direction_acceptance', False)}**。两组共同物理筛选通过："
            f"**{gate.get('same_physical_gate_both_pass', False)}**。"
            f"请求的联合证据门槛通过：**{gate['passes_requested_evidence_gate']}**。"
        ),
        "",
    ]
    defect_rows = csv_rows(REPORT / "integral_defect_validation_summary.csv")
    dm = {
        r["method"]: float(r["defect_matching_vector_rmse_um"])
        for r in defect_rows
        if r["stage"] == "selected" and r["region"] == "active"
    }
    lines.append(
        f"所加项确实改善了目标量：左侧全部普通帧活动区的积分缺陷匹配RMSE"
        f"由{dm['original']:.4g}降至{dm['consistent']:.4g} μm，"
        f"CV为{dm['CV']:.4g} μm。"
        "这与真实接触帧的速度、干预响应方向是否改善是不同检验。"
    )
    lines.append("")
    lines.append(
        "在真实当前状态的一步监督中，归一化后新项为"
        "`CMSE(e_x/0.001 - 0.5*e_v/0.1)`；展开后既改变对角误差权重，"
        "也引入交叉项。本轮两组只能评估该耦合损失的整体作用，"
        "不能独立归因于交叉项或物理一致性。"
    )
    lines.append("")
    if gate["passes_requested_evidence_gate"]:
        lines.append(
            "本次固定种子开发验证支持额外位置—速度耦合监督具有作用，说明两项未共同学好可能是误差因素之一。但本轮同时属于新增损失的对照，未修改推理状态映射；不能据此断言旧公式物理错误、连续动力学已经正确，或跨位置/多种子改善成立。"
        )
    else:
        lines.append(
            "本轮未同时满足请求的证据门槛。即使积分缺陷误差或部分位置/速度指标改善，也不能宣称状态更新公式已被证实为主因，或约束已修复接触机制。不追加系数、种子或更长训练来追求通过。"
        )
    lines += [
        "",
        "校准发现10ms端点积分近似存在显著误差，这是实测。约束可能只改变误差权衡、模型仍受接触编码或状态表示限制，是解释与未验证假设，需要与结果分开。当前证据不唯一定位几何、力、内力或离散映射。",
        "",
        "## 检查、保存与复现",
        "",
        (
            f"本轮训练和完整评价墙钟{status['wall_elapsed_seconds']:.1f}秒，预算7200秒；"
            "两次正式尝试，校准拒绝未消耗优化更新。"
            "训练前的中央校准修订已记录，正式训练后未追加组别或系数搜索。"
            "失败/超时以training_ledger.json原样保留。评分/网格独立重算一致："
            f"{audit['all_evaluation_scores_and_physics_agree']}。选模与20步重载检查通过："
            f"{audit['all_selection_and_reload_checks_pass']}。"
        ),
        "",
        "原版同时与历史A/B种子7的selected、exact_2000张量逐位比较，见independent_verification.json；不同文件容器哈希不要求相同。历史报告、数据、G输入缓存及大文件保留检查也在该文件。权重、完整节点预测和初始/前缀快照位于outputs/position_velocity_consistency/run_002，按既有规则忽略；CSV/JSON/图随报告保存。",
        "",
        (
            "复现先运行 `python scripts/calibrate_state_consistency.py`（初版校准按设计拒绝），"
            "再运行 `python scripts/run_state_consistency.py`。本轮已冻结目录不可覆盖；"
            "新复现应修改副本输出目录。相同预算的中断恢复用 `--resume`，"
            "不会重置时间或重跑已完成训练。最后 "
            "`python scripts/report_state_consistency.py` 仅分析已有结果。"
        ),
        "",
        "相关测试、Ruff、未来标签隔离和梯度检查见software_checks.json、preflight.json及tests/test_state_consistency.py。本轮只做一个种子、小规模既有数据和开发验证；独立测试未验证。",
        "",
        "![真值积分近似校准](integration_calibration.png)",
        "",
        "![原始验证曲线](training_curves.png)",
        "",
        "![接触位移与瞬时速度](contact_errors.png)",
        "",
        "![加快下压响应方向](faster_down_directions.png)",
    ]
    (REPORT / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    protocol, ledger, evaluations, status = (
        read(REPORT / name)
        for name in (
            "protocol.json",
            "training_ledger.json",
            "evaluation_ledger.json",
            "status.json",
        )
    )
    metrics, _, responses, audits = summary_metrics(ledger, evaluations)
    defect_metrics()
    audit = checks(protocol, ledger, audits)
    gate, directions = acceptance(metrics, responses)
    plots(metrics, responses, ledger)
    report(protocol, status, ledger, metrics, gate, directions, audit)
    manifest = {
        str(p.relative_to(ROOT)): {"sha256": file_sha256(p), "bytes": p.stat().st_size}
        for p in OUTPUT.rglob("*")
        if p.is_file() and p.suffix in (".npz", ".pt")
    }
    write_json(
        REPORT / "large_artifact_manifest.json",
        {
            "ignored_large_artifacts": manifest,
            "total_bytes": sum(r["bytes"] for r in manifest.values()),
        },
    )
    write_json(
        REPORT / "analysis_provenance.json",
        {
            "script_sha256": file_sha256(Path(__file__)),
            "optimizer_updates_by_analysis": 0,
            "analysis_created_after_training_protocol": True,
        },
    )
    print(
        json.dumps(
            {
                "gate": gate,
                "audits_agree": audit["all_evaluation_scores_and_physics_agree"],
                "metrics": metrics,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
