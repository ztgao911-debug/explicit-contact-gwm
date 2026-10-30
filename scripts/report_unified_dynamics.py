"""Analyze the frozen unified-dynamics run; never optimize or refit parameters."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np
import torch
from report_ab_training_force import find_row, value
from report_fair_mainline import read_csv, read_json, save_csv, save_json
from run_unified_dynamics import load_case, new_model, new_pipeline
from verify_bounded_search import independent_physics, verify_evaluation

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "experiments/unified_dynamics/run_001"
OUTPUT = ROOT / "outputs/unified_dynamics/run_001"


def failure_routes(protocol, ledger):
    """Triggered central-only illustration, not an additional selected model."""
    destination = REPORT / "triggered_routes.json"
    if destination.exists():
        return read_json(destination)
    config = protocol["configuration"]
    objects, data, _ = load_case(config)
    mesh, legacy = objects[1], objects[4]
    weights = [("FAILED_G_LAST", OUTPUT / "train/G/attempt_01/last_weights.pt")]
    if any(r["variant"] == "M" and r["status"] == "trained" for r in ledger):
        weights.append(("TRAINED_M", OUTPUT / "train/M/attempt_01/checkpoint.pt"))
    records, predictions = [], {}
    for weight_name, file in weights:
        model = new_model(mesh, config)
        model.load_state_dict(torch.load(file, weights_only=False)["model_state"])
        model.eval().requires_grad_(False)
        for route in ("M", "F", "G"):
            pipe = new_pipeline(objects, model, config, route)
            for case in (84, 85):
                reference_x = data["branch_positions"][case].numpy()
                reference_v = data["branch_velocities"][case].numpy()
                state = legacy.gaussian_state(reference_x[0], reference_v[0])
                xs, vs, error = (
                    [state.centers.numpy().copy()],
                    [state.velocities.numpy().copy()],
                    None,
                )
                for robot in data["branch_robots"][case]:
                    try:
                        state = pipe.step(state, robot).state
                        xs.append(state.centers.numpy().copy())
                        vs.append(state.velocities.numpy().copy())
                    except (ValueError, RuntimeError, FloatingPointError) as exception:
                        error = {"type": type(exception).__name__, "message": str(exception)}
                        break
                x, v = np.array(xs), np.array(vs)
                key = f"{weight_name}__{route}__{case}"
                predictions[key + "__position"] = x
                predictions[key + "__velocity"] = v
                predictions[key + "__reference_position_scoring_only"] = reference_x
                predictions[key + "__reference_velocity_scoring_only"] = reference_v
                physics = independent_physics(x, v, mesh)
                record = {
                    "weight": weight_name,
                    "route": route,
                    "central_case": case,
                    "variant": data["branch_manifest"][case]["variant"],
                    "completed_steps": len(x) - 1,
                    "error": error,
                    **physics,
                }
                for h in (1, 5, 10, 20):
                    for region, mask in (
                        ("active", ~mesh["pinned_mask"]),
                        ("ROI", data["branch_roi"][case].numpy().astype(bool)),
                    ):
                        for label, predicted, reference, scale in (
                            ("position", x, reference_x, 1e6),
                            ("velocity", v, reference_v, 1e3),
                        ):
                            record[f"{label}_{h}_{region}"] = (
                                float(
                                    np.sqrt(
                                        np.square(predicted[h, mask] - reference[h, mask])
                                        .sum(-1)
                                        .mean()
                                    )
                                    * scale
                                )
                                if len(predicted) > h
                                else None
                            )
                records.append(record)
    np.savez_compressed(OUTPUT / "triggered_routes.npz", **predictions)
    save_csv(
        REPORT / "triggered_routes.csv",
        [{k: v for k, v in r.items() if k != "error"} for r in records],
    )
    result = {
        "trigger": "G failed after nine updates; no valid selected G checkpoint",
        "optimizer_updates": 0,
        "central_cases": [84, 85],
        "cases_selected_by_training_force_outlier_not_development_score": True,
        "not_full_development_MFG_evaluation": True,
        "records": records,
    }
    save_json(destination, result)
    return result


def analyze():
    torch.set_num_threads(1)
    protocol = read_json(REPORT / "protocol.json")
    status = read_json(REPORT / "status.json")
    ledger = read_json(REPORT / "training_ledger.json")
    if status["status"] != "completed":
        raise RuntimeError(
            "Training/evaluation incomplete; preserve failure and finish evaluation first"
        )
    summary = read_json(OUTPUT / "evaluation/evaluation_summary.json")["per_method"]
    one = read_csv(OUTPUT / "evaluation/ordinary/one_step_metrics.csv")
    roll = read_csv(OUTPUT / "evaluation/ordinary/rollout_metrics.csv")
    response = read_csv(OUTPUT / "evaluation/response_evaluation/per_case_response_metrics.csv")
    with np.load(ROOT / protocol["configuration"]["data_directory"] / "mesh.npz") as z:
        mesh = dict(z)
    metrics, audits = [], {}
    micro = read_json(REPORT / "substep_audit.json")["methods"]
    for name, outcome in summary.items():
        score = outcome["scores"]
        row = {
            "method": name,
            "recorded_frame_eligible": outcome["eligible"],
            "physical_eligible": outcome["eligible"]
            and micro.get(name, {"eligible": True})["eligible"],
            "balanced_position_um": 1000 * math.sqrt(score["position_score"])
            if score["position_score"] is not None
            else None,
            "balanced_velocity_mm_s": 100 * math.sqrt(score["velocity_score"])
            if score["velocity_score"] is not None
            else None,
            "joint_score": score["joint_score"],
            "inverted_states": outcome["inverted_states"],
            "inverted_windows": outcome["inverted_windows"],
            "minimum_volume_ratio": outcome["minimum_volume_ratio"],
            "substep_inverted_states": micro[name]["inverted_substep_states"]
            if name in micro
            else None,
        }
        for region, label in (("active", "active"), ("contact_neighborhood", "ROI")):
            contact = find_row(one, name, region, contact_group="contact")
            row[f"contact_position_{label}_um"] = value(contact, "increment_rmse_um")
            row[f"contact_velocity_{label}_mm_s"] = value(contact, "velocity_rmse_mm_s")
        metrics.append(row)
        audits[name] = verify_evaluation(
            OUTPUT / "evaluation", ROOT / protocol["configuration"]["data_directory"], mesh, name
        )
    failed = [r for r in ledger if r["status"] != "trained"]
    save_csv(REPORT / "metrics.csv", metrics)
    save_csv(REPORT / "faster_down.csv", [r for r in response if r["variant"] == "faster_down"])
    changed = {
        group: [
            name
            for name, sha in protocol[group].items()
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha
        ]
        for group in ("source_hashes", "data_hashes", "historical_report_hashes")
    }
    fix = read_json(REPORT / "evaluation_technical_fix.json")
    documented_fix_only = (
        changed["source_hashes"] == [fix["code_path"]]
        and not changed["data_hashes"]
        and not changed["historical_report_hashes"]
        and hashlib.sha256((ROOT / fix["code_path"]).read_bytes()).hexdigest()
        == fix["fixed_source_sha256"]
        and protocol["source_hashes"][fix["code_path"]] == fix["original_source_sha256"]
    )
    save_json(
        REPORT / "independent_verification.json",
        {
            "per_method": audits,
            "changed_frozen_files": changed,
            "only_documented_evaluation_dispatch_and_continuation_fix": documented_fix_only,
            "all_training_weights_unchanged_during_evaluation_fix": all(
                hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha
                for name, sha in fix["training_artifact_sha256_before_fix"].items()
            ),
            "all_available_scores_and_physics_match": all(r["passed"] for r in audits.values()),
            "failed_training_not_excluded": failed,
            "independent_test_verified": False,
        },
    )
    routes = failure_routes(protocol, ledger)
    diagnostics = read_json(REPORT / "failure_diagnostic.json")
    readiness = {
        "frozen_rule": protocol["readiness"],
        "passed": False,
        "blocking_reason": (
            "G produced no complete finite validation checkpoint and failed after 9 updates"
        ),
        "missing_model_not_scored_as_zero_error": True,
        "multi_seed_rechecks_started": 0,
        "independent_test_verified": False,
    }
    save_json(REPORT / "readiness.json", readiness)
    plots(metrics, roll, response)
    report(protocol, status, ledger, metrics, roll, response, diagnostics, routes, changed)
    save_json(
        REPORT / "analysis_provenance.json",
        {
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "post_run_analysis_only": True,
            "training_math_weights_and_protocol_not_modified_after_results": True,
            "evaluation_only_source_repair_record": "evaluation_technical_fix.json",
        },
    )
    print({"training_attempts": len(ledger), "failed": len(failed), "readiness_passed": False})


def plots(metrics, roll, response):
    os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT / "matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, key, label in zip(
        axes,
        ("balanced_position_um", "balanced_velocity_mm_s"),
        ("Balanced rollout position RMSE (um)", "Instantaneous velocity RMSE (mm/s)"),
        strict=True,
    ):
        bars = ax.bar(
            [r["method"] for r in metrics],
            [r[key] if r[key] is not None else np.nan for r in metrics],
            color=[
                "tab:red"
                if not r["physical_eligible"]
                else "tab:blue"
                if r["method"].startswith("NEW")
                else "tab:gray"
                for r in metrics
            ],
        )
        for bar, row in zip(bars, metrics, strict=True):
            if not row["physical_eligible"]:
                bar.set_hatch("//")
                ax.annotate(
                    "INVALID",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set(ylabel=label)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Seed 7; NEW_G training failed; hatched bar fails mesh validity")
    fig.savefig(REPORT / "position_velocity.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for variant in ("RAW", "G", "G0", "M"):
        file = OUTPUT / f"train/{variant}/attempt_01/training_curve.csv"
        if not file.exists():
            continue
        data = read_csv(file)
        valid = [r for r in data if r["validation_joint_score"] not in ("", None)]
        ax.plot(
            [int(r["update"]) for r in valid],
            [float(r["validation_joint_score"]) for r in valid],
            label=variant,
        )
    ax.set(xlabel="Optimizer updates", ylabel="Unchanged five-step validation score")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(REPORT / "training_curves.png", dpi=160)
    plt.close(fig)
    force_rows = read_csv(REPORT / "central_current_force_diagnostic.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, case, title in zip(
        axes, (84, 85), ("Unchanged tool branch", "Detach branch"), strict=True
    ):
        for method, label in (
            ("mujoco_force", "M native"),
            ("analytic_force", "F analytic"),
            ("gaussian_geometry", "G analytic"),
        ):
            group = [
                r
                for r in force_rows
                if r["source"] == "branches"
                and r["method"] == method
                and int(r["index"]) // 20 == case
            ]
            ax.plot(
                [0.01 * (int(r["index"]) % 20) for r in group],
                [float(r["force_norm_N"]) for r in group],
                marker=".",
                label=label,
            )
        ax.set(xlabel="Recorded time after intervention (s)", title=title)
        ax.grid(alpha=0.3)
    axes[0].set(ylabel="Current resultant contact force magnitude (N)")
    axes[1].legend()
    fig.suptitle("Identical factual soft states per sample; force diagnostic, not a rollout")
    fig.savefig(REPORT / "force_activation_example.png", dpi=160)
    plt.close(fig)
    from contact_gwm.data.mujoco_soft import tetra_volumes

    with np.load(ROOT / "data/mujoco_soft_pilot/pilot_001/mesh.npz") as z:
        mesh = dict(z)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    with np.load(OUTPUT / "native_acceleration_oracle.npz") as z:
        for count, color in ((5, "tab:red"), (50, "tab:blue")):
            ratio = tetra_volumes(z[f"K{count}_substep_position"], mesh["tetrahedra"])
            ratio = ratio / mesh["rest_signed_tetra_volumes"]
            ax.plot(
                z[f"K{count}_time"],
                ratio.min(-1),
                color=color,
                label=f"h={10 / count:g} ms",
                marker="." if count == 5 else None,
            )
    ax.axhline(0, color="black", linestyle="--", label="inversion threshold")
    ax.set(
        xlabel="Time from initialization (s)",
        ylabel="Minimum signed volume ratio",
        title="Native-acceleration diagnostic, not a learned model",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(REPORT / "integration_stability.png", dpi=160)
    plt.close(fig)


def fmt(value):
    return "—" if value is None else f"{value:.4g}"


def report(protocol, status, ledger, metrics, roll, response, diagnostics, routes, changed):
    cap = protocol["configuration"]["unified"]["acceleration_cap_m_s2"]
    oracle = read_json(REPORT / "integration_oracle.json")
    micro = read_json(REPORT / "substep_audit.json")["methods"]
    lines = [
        "# 统一位置—瞬时速度更新：种子7结构实验",
        "",
        "**实测：G完成9次更新后算法失败，未产生有效选模检查点；M在一个干预窗口发生翻转。"
        "原生完整加速度的附加检查也否定了该窗口2ms显式子步的稳定性。本轮未通过扩规模门槛。**",
        "",
        "本轮保留全部历史数据和权重；新建独立分支及目录。共四次训练尝试，未追加参数搜索或种子。",
        "",
        "## 方法与公平性边界",
        "",
        "RAW/G/G0/M使用相同两支路MLP、静止坐标编码和宽度128，每支路改为3个加速度输出。"
        "新模型44550参数，旧模型45324参数；没有宣称跨结构完全相同容量或初始权重。新四组初始权重相同。",
        "",
        "每个10ms记录步使用5个2ms半隐式Euler子步，`v_next=v+h*a; x_next=x+h*v_next`。"
        "位置和瞬时速度仍各自接受原生标签监督，没有用位移/时间替代端点速度。"
        "内部恢复支路始终存在，接触残差支路保持可学习；RAW/G0并未被禁用接触响应。",
        "",
        "G/M的显式接触力经最近面片重心分配及零合力力偶修正，保持接口给出的合力和作用点力矩，"
        "再除以各节点质量。该等效分配不代表真实节点应力；原接口未保留原生扭转接触偶矩。"
        "底部各子步位置设为rest、速度严格为0，载荷由固定边界承担，没有自由刚体更新。",
        "",
        "解析力、几何、归一化、数据及损失不变。加速度替代原来的独立位移/速度上限："
        f"中央M/G的2760个当前状态审计后统一取每支路{cap:g} m/s²，"
        "规则为25%余量、按160的2次幂向上取整。"
        "物理接触加速度本身不截断。此上限和新更新一起改变，故不能把所有数值变化仅归因于位置速度耦合。"
        "端点速度差/0.01只用于上限审计代理，不充当瞬时加速度标签。",
        "",
        "600普通帧对、108中央分支、90初始响应对；左侧开发验证、右侧不加载。"
        "每组最多500更新、batch16、三步AR、Adam1e-4，损失×100、裁剪1、速度权重0.5、网格权重0.001。"
        "抽样和学习率均匹配上一轮2000轨迹的前500次，旧对照读取对应prefix_500；"
        "新路径的每次更新计算量更高，并非等计算量对照。",
        "",
        "选模沿用同一五步联合验证分数，每50步评价、包括0；没有看到结果后改评分。"
        "每个宏步仅给当前压头位置、速度及指令，子步按当前速度线性外推；"
        "软体只在起点初始化，之后全部递推。接触查询和节点载荷传递停止梯度，状态特征和积分保持梯度。",
        "直接力驱动下，这省略了接触刚度对状态的导数；有限非零梯度不代表求导完整，优化影响尚未分离。",
        "",
        "## 实际运行",
        "",
        "| 组别 | 状态 | 已完成更新 | 选中更新 | 训练秒数 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in ledger:
        t = r.get("training", {})
        count = t.get("updates_completed")
        if count is None:
            count = torch.load(
                OUTPUT / f"train/{r['variant']}/attempt_01/last_weights.pt", weights_only=False
            )["updates"]
        lines.append(
            f"| {r['variant']} | {r['status']} | {count} | {t.get('selected_step', '—')} | "
            f"{r['elapsed_seconds']:.1f} |"
        )
    lines += [
        "",
        f"训练和完整评价自预算起点耗时{status['elapsed_since_budget_start_seconds']:.1f}秒；预算7200秒。"
        "G失败计入四次预算，没有技术修错重训或放宽条件。",
        "另有一次评价入口技术修复：原恒速基线方法名错误，首次评价尚未启动即终止。"
        "修复调用后仅用原权重继续评价，没有重训；原始/修正代码摘要及权重不变检查见evaluation_technical_fix.json。",
        "",
        "## 完整开发验证结果",
        "",
        "位置单位μm，速度mm/s；汇总按四阶段、两区域、5/10/20步等权聚合MSE后开方。"
        "G没有有效检查点，误差不填0、不参与排名。M是单独重训的原生接触对照，不能当作仅替换力的同权重比较。",
        "",
        "| 方法 | 汇总位置 | 汇总速度 | 接触一步位置 活动/ROI | 接触一步速度 活动/ROI | "
        "记录帧翻转状态/窗口 | 最小体积比 | 有效 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in metrics:
        lines.append(
            f"| {r['method']} | {fmt(r['balanced_position_um'])} | "
            f"{fmt(r['balanced_velocity_mm_s'])} | "
            f"{fmt(r['contact_position_active_um'])}/{fmt(r['contact_position_ROI_um'])} | "
            f"{fmt(r['contact_velocity_active_mm_s'])}/{fmt(r['contact_velocity_ROI_mm_s'])} | "
            f"{r['inverted_states']}/{r['inverted_windows']} | "
            f"{fmt(r['minimum_volume_ratio'])} | {r['physical_eligible']} |"
        )
    lines += [
        "",
        "进一步重放三个训练成功的新模型的相同53窗口，观察每个2ms内部状态；"
        "所有10ms记录帧预测与原评价逐位相同，不修改参数或轨迹。",
        "",
        "| 方法 | 子步翻转状态 | 翻转窗口 | 子步最小体积比 | 有效 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, r in micro.items():
        lines.append(
            f"| {name} | {r['inverted_substep_states']} | {r['inverted_windows']} | "
            f"{r['minimum_volume_ratio']:.6g} | {r['eligible']} |"
        )
    lines += [
        "",
        "### 20步活动区域，全部主要阶段",
        "",
        "| 阶段 | 方法 | 位置μm | 瞬时速度mm/s |",
        "| --- | --- | --- | --- |",
    ]
    for phase in ("press", "hold", "release", "recover"):
        for name in [r["method"] for r in metrics]:
            r = find_row(roll, name, phase=phase, horizon=20)
            lines.append(
                f"| {phase} | {name} | {fmt(value(r, 'position_rmse_um'))} | "
                f"{fmt(value(r, 'velocity_rmse_mm_s'))} |"
            )
    lines += [
        "",
        "### faster_down，一步活动区",
        "",
        "方向余弦为干预响应差值方向，不是整体运动方向；CV响应为0，方向未定义。",
        "",
        "| 方法 | 位置负方向/定义数 | 速度负方向/定义数 | 位置幅度比均值 | 速度幅度比均值 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in [r["method"] for r in metrics]:
        cases = [
            r
            for r in response
            if r["method"] == name
            and r["variant"] == "faster_down"
            and r["horizon"] == "1"
            and r["region"] == "active"
        ]
        fields = []
        for channel in ("position", "velocity"):
            cos = [
                float(r[f"{channel}_direction_cosine"])
                for r in cases
                if r[f"{channel}_direction_cosine"] not in ("", None)
            ]
            fields.append(f"{sum(v < 0 for v in cos)}/{sum(np.isfinite(cos))}")
        amp = [
            np.mean([float(r[f"{c}_amplitude_ratio"]) for r in cases])
            for c in ("position", "velocity")
        ]
        lines.append(f"| {name} | {fields[0]} | {fields[1]} | {amp[0]:.4g} | {amp[1]:.4g} |")
    lines += [
        "",
        "## G失败触发的独立诊断",
        "",
        "未改几何、力参数、子步、上限或训练预算。使用第9更新后的原权重与下一批固定样本，"
        "零次参数更新重现同一个异常。完整批次、子步状态保存在failed_G_training_replay.npz及failed_G_batch_manifest.csv。",
        "",
        "随后仅在全部中央当前状态上对比M/F/G力（600普通+2160分支）；结果不用于本轮重新标定。",
        "",
        "| 中央数据 | 方法 | 合力RMSE/N | 原生零力但解析非零/原生零力状态 | 此类最大解析力/N |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in diagnostics["force_summary"]:
        lines.append(
            f"| {r['source']} | {r['method']} | {r['resultant_force_rmse_N']:.6g} | "
            f"{r['nonzero_analytic_when_native_zero_states']}/{r['native_zero_force_states']} | "
            f"{r['maximum_force_on_native_zero_states_N']:.6g} |"
        )
    lines += [
        "",
        "代表状态是中央深按压125帧的detach分支第1帧：M原生求解力及原保存标签均为0，"
        "F/G却约5.99N、最大节点加速度约11631m/s²。F/G的几何和力近似一致，"
        "因此该例不能归因于高斯几何漏检，也不能将接触几何存在等同于必有正接触力。"
        "原生速度与内部自由加速度、接触柔度及约束耦合的作用尚未分离，不能直接断言只增加阻尼就能修好。",
        "",
        "M/F/G同权重补充递推使用冻结的失败G末端快照，以及单独训练M的选中快照，"
        "只展示预先识别的中央base/detach说明片段（案例84/85）；逐步误差和失败保存在triggered_routes.csv/json。"
        "它不代替完整左侧开发验证，也不将失败快照冒充有效选模权重。",
        "",
        "## M翻转触发的积分稳定性检查",
        "",
        "NEW_M在左侧110帧deeper干预的第18/19/20记录帧翻转。为区分积分与学习映射，"
        "只在该失败窗口运行两次零训练原生完整加速度诊断，步长事先固定为本轮2ms和原生0.2ms。"
        "每个子步从预测x/v重新调用原生求解器，包含内部弹性、阻尼和接触；软体无真值回填，压头假设与原实验一致。"
        "这使用完整求解器，不是学习模型成绩；半隐式Euler也不同于标签的implicitfast。",
        "",
        "| 子步/ms | 完成10ms步数 | 全部子步最小体积比 | 20步位置μm | 20步速度mm/s |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in oracle["outcomes"]:
        lines.append(
            f"| {r['h_s'] * 1000:g} | {r['complete_steps']} | "
            f"{r['all_substep_minimum_volume_ratio']:.6g} | "
            f"{fmt(r.get('position_20_um'))} | {fmt(r.get('velocity_20_mm_s'))} |"
        )
    lines += [
        "",
        "2ms在第二个记录帧内发生子步翻转，异常状态完整保存；0.2ms完成20步且该窗口有效。"
        "这一反例足以否定2ms在全部工况稳定的假设，但单窗口不能证明0.2ms在所有工况均足够。"
        "记录帧之外的翻转也不能忽略。证据见integration_oracle.json及native_acceleration_oracle.npz。",
        "设计上的不足是训练前只检查了有限梯度和边界，没有先用完整原生加速度验证2ms的积分稳定性；"
        "本轮已补齐该对照，不能继续沿用这一未经验证的步长假设。",
        "",
        "## 结论与下一项",
        "",
        "**实测：本轮统一更新未达到扩规模门槛，未启动多种子复核。**"
        "有限性、固定边界、独立重算与动力学准确性是不同检查；有效排名需同时满足完整物理筛选。"
        "所有阶段、静止对照、ROI、恢复有符号波形及失败窗口均保留在evaluation目录。",
        "",
        "**实测归纳：** NEW_RAW的汇总速度略优但位置变差；NEW_G0没有改善汇总位置与速度；"
        "NEW_M速度退化且不通过物理筛选；NEW_G训练失败。因此未找到可用于扩规模的新配置。",
        "",
        "**解释：** 旧方案把力作为归一化特征，可能掩盖严重的力幅值问题；"
        "本轮把它直接用于节点动力学后暴露了这一问题。该解释有当前力级证据，但"
        "不能把G的全部失败仅归因于力律：内部恢复模型、较粗子步、等效载荷和新上限也共同影响稳定性。",
        "",
        "**下一轮唯一优先项：** 先在原生接触M条件下建立足够稳定的统一更新基线，"
        "以原生时间分辨率或经过独立验证的稳定积分为参照，先覆盖固定窗口、再比较学习内力。"
        "本轮没有用更小步长重新训练，也未据诊断成绩追加配置。"
        "随后才处理已被中央反例揭示的解析力激活/幅值问题；仅修力律也不能消除已证实的积分风险。",
        "",
        "本轮仅一个种子、现有小数据和左侧开发验证；独立测试未验证，不能声称跨位置泛化或接触机制验证通过。",
        "",
        "## 复现与证据",
        "",
        "先运行`python scripts/prepare_unified_dynamics.py`准备新目录和预算，"
        "入口为`python scripts/run_unified_dynamics.py`；冻结目录拒绝覆盖。"
        "新复现需在独立副本中准备该配置的独立输出目录与新预算。"
        "训练完成后运行`python scripts/diagnose_unified_failure.py`（仅G确实失败时）及"
        "`python scripts/diagnose_unified_integration.py`、"
        "`python scripts/audit_unified_substeps.py`，"
        "最后运行`python scripts/report_unified_dynamics.py`。"
        "本轮评价入口修复后的继续命令为`python scripts/run_unified_dynamics.py --evaluate-only`，"
        "会核对修复前后代码摘要和全部训练权重，拒绝未记录的源码变化。数据与旧权重依赖记录在protocol.json，"
        "大权重与预测NPZ遵循忽略规则保存于outputs/unified_dynamics/run_001。",
        "",
        "实测软件检查：253项pytest通过，Ruff通过。覆盖合力/力矩、固定边界、零初始化、"
        "瞬时速度定义、重载、末端到首步的有限非零梯度及未来标签污染隔离。"
        "把后续监督位置/速度改为NaN只改变损失，三步预测逐位不变。"
        "三个训练成功模型的三步重载逐位一致；七组记录帧指标及网格独立重算一致，"
        "三个新模型的全部53窗口子步重放均保持原预测逐位不变。软件检查通过不代表M的物理筛选通过。",
        "",
        f"冻结代码、数据及历史报告变化列表：{changed}。检查与环境另见software_checks.json、environment.json。",
        "",
        "![位置与速度](position_velocity.png)",
        "",
        "![训练曲线](training_curves.png)",
        "",
        "![接触力激活反例](force_activation_example.png)",
        "",
        "![原生加速度下的积分稳定性](integration_stability.png)",
        "",
    ]
    (REPORT / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    analyze()
