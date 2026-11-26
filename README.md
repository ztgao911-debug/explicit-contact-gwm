# Explicit Contact-Driven Gaussian World Model

> 面向局部可变形物体的显式接触驱动 Gaussian 世界模型

本项目研究机器人与局部可变形物体交互过程中的三维未来状态预测。模型以
3D Gaussian 作为场景状态表示，从机器人与物体的 Gaussian 几何关系中解析
接触位置、接触法向、距离或穿透深度以及相对速度，再利用显式接触响应分别
驱动物体的整体近刚体运动和接触区域局部形变。

项目目前处于早期开发阶段，代码与实验结果将持续更新。

原始研究目标同时包含**接触机制验证**与**显式表示的实际收益**。
固定恢复片段的实验用于排障；当前主线与下一阶段验收见
[研究目标与验证协议](docs/research-objectives-and-validation.md)。

当前各版本公式及假设见[公式审查清单](docs/formula-audit.md)。
最新的[位置—速度一致性对照](experiments/position_velocity_consistency/run_002/REPORT.md)
保留原网络和更新，只增加真值积分缺陷校准后的耦合监督；接触位置有改善，
但ROI速度和加快下压响应方向未同时改善，尚未通过本轮联合证据门槛。

## 研究动机

现有视觉世界模型通常直接学习从当前状态和机器人动作到未来状态的映射：

$$
(\mathcal G_t,a_t)\longrightarrow \mathcal G_{t+1}.
$$

这种端到端预测方式容易将整体运动与局部形变混合在一起，也难以解释机器人
在什么位置接触物体、接触产生了多大的力，以及局部形变为什么发生。

本项目在状态转移过程中显式引入接触变量：

$$
(\mathcal G_t^{\mathrm{obj}},\mathcal G_t^{\mathrm{robot}})
\longrightarrow C_t^g
\longrightarrow (\mathbf f_t,\boldsymbol\tau_t)
\longrightarrow \mathcal G_{t+1},
$$

其中

$$
C_t^g=
\left\{
\mathbf p_{t,k},
\mathbf n_{t,k},
d_{t,k},
\mathbf v_{t,k}^{\mathrm{rel}}
\right\}_{k=1}^{K}
$$

表示接触点、接触法向、距离或穿透深度以及相对速度。

## 方法概览

模型的单步状态转移包含以下过程：

1. 将目标物体和机器人表示为两组 3D Gaussian；
2. 根据 Gaussian 几何关系解析显式接触变量；
3. 根据接触状态和材料参数计算接触力与力矩；
4. 由合力和合力矩预测物体整体平移与旋转；
5. 通过接触门控网络预测接触邻域的局部非刚性形变；
6. 在物体中心坐标系中组合局部形变与整体位姿；
7. 通过可微 Gaussian 渲染生成未来 RGB-D 观测；
8. 递归执行状态转移，实现未来多步预测。

整体建模思想为：

$$
\text{物体未来运动}
=
\text{整体近刚体运动}
+
\text{接触区域局部形变}.
$$

## 主要研究内容

### 1. Gaussian 几何接触解析

推理阶段不依赖仿真器提供的接触标签，而是从机器人 Gaussian 与物体
Gaussian 的相对位置和几何尺度中计算接触点、法向、距离与相对速度。

### 2. 显式接触响应

将接触力分解为法向弹性力、阻尼力和切向摩擦力，并根据接触位置计算作用于
物体质心的力矩。接触力用于连接机器人动作与物体状态变化。

### 3. 整体运动与局部形变解耦

接触产生的合力和合力矩驱动物体的整体近刚体运动；接触点、接触力、机器人
动作和材料属性共同驱动接触区域的局部形变。

### 4. 接触门控局部形变

第 $i$ 个 Gaussian 的局部门控权重由其中心与接触点之间的距离确定：

$$
w_i^t=
\max_k\exp\left(
-\frac{\|\mathbf c_i^t-\mathbf p_{t,k}\|^2}{2\sigma^2}
\right).
$$

靠近接触点的 Gaussian 获得较大的形变权重，远离接触区域的 Gaussian 主要
跟随物体整体运动。

### 5. 接触因果验证

除常规状态误差和渲染指标外，本项目计划通过以下反事实干预检验模型是否学习
到接触与形变之间的关系：

- 移除接触，局部形变应明显减弱；
- 移动接触点，主要形变区域应随之迁移；
- 缩放接触力，形变幅值应保持合理的单调变化；
- 释放物体，弹性材料应产生恢复过程。

## 仓库结构

```text
explicit-contact-gwm/
├── configs/                 # 训练与实验配置
├── scripts/                 # 数据处理、训练和评估入口
├── src/contact_gwm/
│   ├── structures.py        # Gaussian、刚体与接触状态
│   ├── math3d.py            # 四元数与坐标变换
│   ├── contact_geometry.py  # 显式接触几何解析
│   ├── contact_force.py     # 接触响应与整体运动
│   ├── deformation.py       # 接触门控局部形变
│   └── world_model.py       # 组合式 Gaussian 状态更新
└── tests/                   # 几何与物理模块测试
```

## 开发计划

- [x] 明确整体方法框架与状态变量
- [x] 实现 Gaussian 接触几何解析原型
- [x] 实现显式接触力与整体近刚体更新原型
- [x] 实现接触门控局部形变网络原型
- [x] 完成核心模块的单步组合与合成示例
- [ ] 构建 ManiSkill 仿真数据采集流程
- [ ] 使用仿真真值验证接触解析与接触力
- [ ] 建立物体中心 3D Gaussian 表示
- [ ] 接入可微 Gaussian 渲染器
- [ ] 完成单步预测与多步未来展开
- [ ] 加入非穿透、平滑与释放恢复约束
- [ ] 完成反事实实验和消融实验

## 数据与实验环境

计划首先在 ManiSkill 仿真环境中构建机器人操作局部可变形物体的数据集。训练
阶段可以使用仿真器输出的物体状态、接触点、法向和接触力作为监督；推理阶段
仅使用 RGB-D、机器人状态、动作、相机参数以及当前 Gaussian 状态。

## 安装

项目要求 Python 3.10 以上，建议使用 Python 3.10 或 3.11。
macOS / Apple Silicon 的 CPU 验证直接安装 PyTorch 即可，无需 CUDA。
本项目也已在 Apple M1、macOS 15.6.1、Python 3.13.5 上完成 CPU 验证，
环境版本、实测结果和复现步骤见 [CPU 验证记录](docs/cpu-validation.md)。
若后续在 NVIDIA GPU 上运行，再根据 CUDA 环境选择对应的 PyTorch。

```bash
git clone https://github.com/ztgao911-debug/explicit-contact-gwm.git
cd explicit-contact-gwm

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

运行合成接触示例：

```bash
python scripts/toy_rollout.py --device cpu
```

运行测试：

```bash
python -m pytest
```

ManiSkill 和可微 3D Gaussian Splatting 渲染器将在后续实验阶段接入。

## 可控合成实验

该脚本验证无接触静止、穿透深度与接触力的关系、接触门控与力矩的位置变化，
并在相同物理时长内比较不同时间步的多步运行结果。
绘图依赖为可选安装项，不影响原有 Toy 和测试。

```bash
source .venv/bin/activate
python -m pip install -e ".[dev,experiments]"
python scripts/synthetic_validation.py --device cpu
```

默认结果保存在 `outputs/synthetic_validation/`，包含 CSV 数据、JSON 检查结果和
四张 PNG 图；任意行为检查失败时脚本返回非零退出码。
默认进行 23 项合成检查，它们与原有 7 个 pytest 测试分别统计。
实测结果、每步含义及限制见 [合成验证记录](docs/synthetic-validation.md)。

## 独立 MuJoCo 软体试采

使用 MuJoCo 原生 CPU 的三维四面体弹性软块，底部固定，球形压头由位置伺服器驱动。
采集左 / 中 / 右 × 浅 / 深共六条按压轨迹及一条无接触对照，
每条包含接近、按压、保持、释放和恢复观察。
节点与接触标签直接来自独立求解器，配置见 `configs/mujoco_soft_pilot.yaml`。

```bash
source .venv/bin/activate
python -m pip install -e ".[dev,simulation]"
python scripts/collect_soft_pilot.py
python scripts/collect_soft_pilot.py --validate-only data/mujoco_soft_pilot/pilot_001
python -m pytest
```

默认输出 `data/mujoco_soft_pilot/pilot_001/`；已有目录会被拒绝覆盖，
再次试采可用 `--output-dir` 指定新目录。
数据、场景 XML、配置、求解器状态、检查报告和调试图保存在一起。
七条试采的实测结果与字段说明见 [MuJoCo 软体试采记录](docs/mujoco-soft-pilot.md)。

## Gaussian 局部形变首次训练

将 `pilot_001` 的中央浅 / 深按压轨迹连接到接触门控形变网络：每个节点对应一个
Gaussian，固定尺度与旋转，硬约束底部节点，只预测相邻 0.01 秒记录帧的中心增量。
本轮使用当前帧 MuJoCo 接触与力真值作为调试条件，拟合按压 / 保持帧对。

```bash
source .venv/bin/activate
python -m pip install -e ".[dev,experiments]"
python scripts/train_soft_local.py
python -m pytest
```

默认结果在 `outputs/soft_local_training/run_001/`，包含模型、损失、预测、误差及曲线。
已有目录不会被覆盖；重跑可指定 `--output-dir outputs/soft_local_training/run_002`。
数据目录保持只读。输入、初始化规则、基线比较和实际运行结果见
[首次 CPU 训练记录](docs/soft-local-training.md)。本轮成绩仅代表训练帧对上的一步拟合。

## 恒速残差与完整轨迹划分比较

在相同当前状态 / 接触真值条件下，比较静止、恒速、直接位移网络和恒速残差网络。
中央两条训练，左侧两条验证，右侧两条测试；网络按验证损失选定后再评估测试集。
原直接位移训练入口和 `outputs/soft_local_training/run_001/` 保留。

```bash
source .venv/bin/activate
python scripts/compare_soft_models.py
python scripts/compare_soft_models.py --evaluate-only outputs/soft_residual_comparison/run_001
python -m pytest
```

新增配置 `configs/compare_soft_residual.yaml` 继承原归一化、网络规模及帧筛选规则。
默认输出 `outputs/soft_residual_comparison/run_001/`；重跑时需指定其他 `--output-dir`。
本轮测试集上恒速基线优于残差网络，完整实测结果见
[恒速残差比较记录](docs/soft-residual-comparison.md)。本轮始终是提供真实当前状态的一步预测。

## 恒速残差诊断与小样本拟合

只使用中央训练轨迹、左侧验证轨迹，统计恒速残差的大小和空间分布，
再用固定 8 帧对检查原网络的拟合能力，并仅改变输出上限做一次对照。

```bash
source .venv/bin/activate
python scripts/diagnose_soft_residual.py
python scripts/diagnose_soft_residual.py \
  --config configs/diagnose_soft_residual_scaled.yaml \
  --output-dir outputs/soft_residual_diagnostics/run_002_output_scale \
  --compare-to outputs/soft_residual_diagnostics/run_001
python -m pytest
```

结果保存在独立的 `outputs/soft_residual_diagnostics/`，已有目录会拒绝覆盖。
本次两种设置均未达到小样本误差降低 50% 的诊断标准，仅缩小输出上限没有改善。
逐项实测结果、图表说明和新目录复现命令见
[恒速残差诊断记录](docs/soft-residual-diagnostics.md)。本轮成绩不能作为泛化结果。

## 单节点、单帧拟合与梯度检查

使用一帧中央深按压数据，检查单节点与整帧拟合、逐层梯度、数值差分，
并运行独立节点参数和 L-BFGS 两个诊断对照。原模型及历史输出均保留。

```bash
source .venv/bin/activate
python scripts/diagnose_soft_optimization.py
python scripts/diagnose_soft_optimization.py \
  --verify-only outputs/soft_optimization_diagnostics/run_001
python -m pytest
```

默认结果在 `outputs/soft_optimization_diagnostics/run_001/`，已有目录拒绝覆盖。
本轮单节点和独立节点对照可拟合，原共享 MLP 的单帧拟合仍未达到 90% 误差降幅标准。
梯度实测、各对照的用途及复现步骤见[优化诊断记录](docs/soft-optimization-diagnostics.md)。

## 单帧损失尺度对照

保持第 71 帧、原网络、Adam 和训练预算不变，只将原损失乘以 1、100、10000，
记录梯度裁剪和实际参数更新，并用公共物理误差比较结果。

```bash
source .venv/bin/activate
python scripts/diagnose_soft_loss_scale.py
python scripts/diagnose_soft_loss_scale.py \
  --verify-only outputs/soft_loss_scale_diagnostics/run_001
python -m pytest
```

默认输出 `outputs/soft_loss_scale_diagnostics/run_001/`，已有目录拒绝覆盖。
×100 在本帧有有限改善，×10000 更差；三组均未达到强拟合标准。
实测指标、逐层更新分析及复现步骤见[损失尺度对照记录](docs/soft-loss-scale-diagnostics.md)。

## 固定 8 帧对损失尺度复核

复用原固定中央样本，在相同 2000 步预算下比较损失 ×1、×100，
分别统计按压 / 保持和活动节点 / 接触邻域误差。

```bash
source .venv/bin/activate
python scripts/diagnose_soft_loss_scale.py \
  --config configs/diagnose_soft_eight_pair_loss_scale.yaml \
  --output-dir outputs/soft_eight_pair_loss_scale/run_001
python scripts/diagnose_soft_loss_scale.py \
  --verify-only outputs/soft_eight_pair_loss_scale/run_001
```

×100 的有限改善在这批拟合样本上保持，但仍未达到原小样本拟合标准。
完整实测与复现说明见[8 帧对复核记录](docs/soft-eight-pair-loss-scale.md)。

## 固定 8 帧对空间编码消融

在相同损失 ×100 和 2000 步预算下，比较原 MLP、追加固定静止坐标正弦 / 余弦编码的 MLP，
以及参数量接近的加宽原 MLP。频率固定为 0.5、1、2，不搜索频率或学习节点编号嵌入。

```bash
source .venv/bin/activate
python scripts/ablate_soft_spatial_encoding.py
python scripts/ablate_soft_spatial_encoding.py \
  --verify-only outputs/soft_spatial_encoding_ablation/run_001
```

默认输出 `outputs/soft_spatial_encoding_ablation/run_001/`，已有目录拒绝覆盖。
空间编码组本次总体拟合优于原模型和近参数量对照，但保持阶段活动节点误差退化，
三组均未达到小样本诊断标准；完整数据和限制见[空间编码消融记录](docs/soft-spatial-encoding-ablation.md)。

## 固定边界接触管线与短时预测

使用相同的既有局部网络，比较 MuJoCo 几何 + 原生力、MuJoCo 几何 + 解析力、
高斯几何 + 解析力，并与恒速基线比较。软块底部固定，不执行自由刚体积分。
5 / 10 / 20 步实验给定压头实际轨迹，软体位置、速度和接触只由预测状态递推。

```bash
source .venv/bin/activate
python scripts/validate_contact_pipeline.py
python -m pytest
ruff check .
```

依赖已有试采数据及空间编码 B 检查点，默认写入新的
`outputs/contact_pipeline_validation/run_NNN/`，不覆盖历史输出。
本轮管线已实际运行，但整体预测未超过恒速；高斯几何有漏检，现有接触门控也无法表示无接触恢复。
配置、完整指标、速度更新近似与唯一后续优先项见
[固定边界接触管线实验记录](docs/contact-pipeline-validation.md)。

## 自主恢复与位置—瞬时速度联合预测

新增在无接触时仍工作的内部支路，接触支路保留门控；同时监督位移和瞬时速度增量。
用同容量门控模型、冻结旧模型和恒速作对照，中央全阶段训练、左侧验证选模。

```bash
source .venv/bin/activate
python scripts/train_joint_state.py
```

默认保存到新的 `outputs/joint_state_recovery/run_NNN/`。
本次短时位置漂移明显减小，但振动被过度抑制，按压 / 保持指标存在退化；
完整实测、速度定义和限制见[自主恢复联合状态实验](docs/joint-state-recovery.md)。

## 自主恢复分支的邻域信息消融

比较原自主模型 A、追加固定网格邻居相对形变 / 速度均值的 B，以及近参数量对照 C。
接触分支保持一致，沿用全部阶段、原损失和验证选模规则。

```bash
source .venv/bin/activate
python scripts/ablate_neighbor_recovery.py
```

默认保存到新的 `outputs/neighbor_recovery_ablation/run_NNN/`，需要已有数据和上一轮自主模型结果。
本次邻域均值只改善部分指标，未稳定优于 A、C，也未恢复真实振动；
完整实测、容量匹配和复现说明见[邻域信息消融记录](docs/neighbor-recovery-ablation.md)。

## 固定恢复片段的一步 / 五步监督诊断

保持邻域模型 B，在预先固定的中央无接触片段上比较一步和五步联合位置 / 瞬时速度监督。
两组使用相同初始参数和监督端点，只检查训练片段内的可拟合性，不评价泛化。

```bash
source .venv/bin/activate
python scripts/diagnose_recovery_multistep.py
python scripts/analyze_recovery_multistep.py \
  --run-dir outputs/recovery_multistep_diagnostic/run_001
```

短时振动可以拟合，五步监督延缓了偏差，但 20 步速度仍明显放大。
完整协议、两区域指标和限制见[固定恢复片段诊断记录](docs/recovery-multistep-diagnostic.md)。

## 恢复片段的初始状态微扰诊断

冻结上述一步 / 五步模型，在相同初始状态施加固定位置或速度微扰，
与原生 MuJoCo 和恒速比较 20 步响应；不训练或更换权重。

```bash
source .venv/bin/activate
python scripts/diagnose_recovery_stability.py
```

默认保存到新的 `outputs/recovery_stability_diagnostic/run_NNN/`。
本次五步模型减轻了额外微扰放大，但仍远高于原生响应；
完整两区域指标、幅度依赖、信息边界和限制见[初始状态微扰记录](docs/recovery-stability-diagnostic.md)。
这些是固定训练片段的有限微扰结果，不是全局稳定性证明或泛化结果。

## 原生局部微扰响应监督对照

保持原 B 网络和固定恢复窗口，比较原五步训练与额外匹配 MuJoCo 正负微扰响应的训练。
两组从相同种子 7 参数开始，各更新 2000 次，以原五步状态损失选权重。

```bash
source .venv/bin/activate
python scripts/ablate_recovery_response.py
```

默认保存到新的 `outputs/recovery_response_ablation/run_NNN/`，增加的原生标签仅用于监督。
本次 20 步速度误差和微扰放大明显减轻，但单步拟合退化，探针振幅偏低；
完整正负结果及限制见[原生响应监督对照记录](docs/recovery-response-ablation.md)。
本轮仍是同一训练片段内的诊断，不评价泛化或全局稳定性。

## 较小响应权重与多步评价

预先固定一个较小响应权重 3e-5，只新增一次 2000 步训练，
复用原生标签和冻结的 0 / 1e-4 模型，统一比较 5 / 10 / 20 步预测、微扰响应和振动波形。

```bash
source .venv/bin/activate
python scripts/ablate_recovery_response_weight.py
```

默认写入新的 `outputs/recovery_response_weight_ablation/run_NNN/`。
本次较小权重改善了部分振幅与短时拟合，但后段速度误差和微扰放大反弹；
完整结果与限制见[权重与多步预测对照](docs/recovery-response-weight-ablation.md)。

## 冻结完整轨迹模型的接触机制审计

比较真实几何 / 真实力、真实几何 / 解析力、高斯几何 / 解析力，
以及删除接触输入和恒速对照；用独立 MuJoCo 生成相同软体初始状态下的 18 条压头干预轨迹。

```bash
source .venv/bin/activate
python scripts/audit_contact_mechanism.py
```

默认写入新的 `outputs/contact_mechanism_audit/run_NNN/`，模型权重冻结。
本次普通轨迹有有限收益，但高斯漏检严重，真实条件下的部分干预响应也不正确。
协议、完整正负结果和后续优先项见[接触机制审计记录](docs/contact-mechanism-audit.md)。

## 软块接触表面增密验证

保留原 140 个动力学节点与球形压头，增加只用于碰撞查询的表面 Gaussian 代理。

```bash
source .venv/bin/activate
python scripts/validate_contact_surface.py
```

默认写入新的 `outputs/contact_surface_validation/run_NNN/`，不依赖训练权重。
已实测左侧接触召回从 7.65% 提升到 93.99%，但释放仍漏检、部分法向指标退化。
完整协议、曲线与限制见[接触表面增密验证](docs/contact-surface-validation.md)。

## 临界接触距离与法向修正

新增初始拓扑辅助的连续接触面分支，保留原 Gaussian 球并集对照。

```bash
source .venv/bin/activate
python scripts/correct_contact_surface.py
```

左侧召回实测达到 100%，释放漏检消除，完整面片候选的法向与原生几何接近数值一致。
该分支依赖已知拓扑，不代表纯 Gaussian 表面解析已解决；力和状态预测尚未接入。
完整正负结果与复现说明见[临界距离与法向修正记录](docs/contact-surface-correction.md)。

## 接触候选聚合与速度口径审计

```bash
source .venv/bin/activate
python scripts/audit_contact_sampling.py
```

已实际检查材料点瞬时速度、重复候选、面积积分的密度依赖与微小边角漏采。
速度口径可统一；新面积积分尚未标定，固定积分仍有浅角点漏采。
结果、限制与复现见[候选聚合与速度口径检查](docs/contact-sampling-audit.md)。

## 微小接触区域的裁剪与自适应积分

```bash
source .venv/bin/activate
python scripts/validate_adaptive_contact_integration.py
```

已恢复固定积分漏掉的 3 个浅角点，完成全帧与独立参照检查。
面积 / 弹性检查通过，17 帧仍有阻尼局部标记；尚未标定面积力参数。
结果与开销见[裁剪自适应积分记录](docs/adaptive-contact-integration.md)。

## 中央轨迹弹性面积刚度标定

```bash
source .venv/bin/activate
python scripts/calibrate_elastic_area.py --config configs/calibrate_elastic_area.yaml
```

已仅用中央按压 / 保持 200 帧标定 `k_A ≈ 6.38e7 N/m³`，保存参数后验证左侧全阶段。
左侧法向合力 RMSE 为 0.08349 N，同协议点式为 0.07317 N；
面积模型按压较好，保持和释放较差，没有据此调整参数或接入状态预测。
结果、有效参数的含义与复现见[弹性面积刚度标定记录](docs/elastic-area-calibration.md)。

## 修正表面后的三路线主线验证

```bash
source .venv/bin/activate
python scripts/validate_repaired_contact.py --config configs/validate_repaired_contact.yaml
```

已冻结联合状态网络，实际完成 M / F / G 三路线、面积力等对照、单步、5 / 10 / 20 步及 18 条独立干预。
左侧修正表面接触召回 100%，20 步活动位置 RMSE 467.368 μm，接近原生几何解析分支；
保持阶段和干预响应仍失败，真实接触条件下的局部状态映射是下一优先项。
完整正负结果、面积输入适配与复现见[三路线主线实验](docs/repaired-contact-mainline.md)。

## 成对接触响应训练与多步评价

```bash
source .venv/bin/activate
python scripts/train_contact_response.py --config configs/train_contact_response.yaml
python scripts/analyze_contact_response.py --run outputs/contact_response_training/run_001
```

已实际采集中央 108 条分支轨迹，完成“有 / 无响应监督 × 原 / 中央推导输出上限”四组训练。
一步位置响应负方向计数从旧模型的 10/15 降至 3/15，但剩余速度干预仍错；
扩大上限的响应监督组多步速度放大并出现网格翻转，没有通过物理有效性检查。
完整结果、导出恢复记录与复现见[成对响应训练记录](docs/contact-response-training.md)。

## 引用

本项目仍在开发中。论文与引用信息将在正式发布后补充。

## License

This project is released under the MIT License.

