# 原版与位置—速度一致性监督：固定种子对照

本轮只比较原版 G 与新增积分缺陷耦合监督的 G；两组网络、推理更新、接触条件和数据相同。不是 Unified 加速度结构实验。

## 先校准积分近似

只用中央600普通帧对与108分支的2160帧对。以独立求解器保存的位移为积分参考，梯形近似的活动节点向量RMSE：普通轨迹5.819 μm，干预分支134.666 μm；逐轴99%绝对缺陷约246.725/253.341/321.009 μm。初始零缺陷容差方案超过预设100 μm上限，按规则停止，0次训练；记录保留在run_001。

因此在读取开发验证成绩、启动任何正式训练前，改为匹配真值积分缺陷；未放宽原阈值：

```text
d_native = (x_next_true-x_current_true) - dt/2*(v_current_true+v_next_true)
d_pred   = dx_pred - dt*v_current - dt/2*dv_pred
L_c      = regional_coordinate_MSE((d_pred-d_native)/0.001)
L_new    = 100*(L_ordinary+L_AR+L_pair+0.001*L_mesh + L_c_ordinary+mean(L_c_AR))
```

dt=0.01s；活动区与ROI各0.5；一致性系数固定为1，不搜索。原始监督、速度权重0.5、网格项、损失×100、Adam、学习率1e-4及2000更新余弦调度、batch16、3步AR、每50步五步验证选模（包括0步）均保持。两组45324参数、相同种子7和初始权重、相同批次顺序。

真值缺陷只进入损失。普通当前状态正确时，新项等价于惩罚 `position_error - dt/2*velocity_error`；多步时匹配相邻误差的梯形关系。它是额外误差耦合监督，不是推理时硬约束，也不识别真实连续加速度。不能将其收益全部归于离散状态更新公式已被修复。

G仍为既有拓扑辅助连续表面、同一纯弹性点力及同一编码器。AR按各自预测状态重算接触，条件查询停止梯度；后续真实软体状态/接触/力不回填。左侧为反复使用的开发验证，右侧未加载。

## 实际训练与单步结果

|组别|状态|实际更新|选中更新|单次尝试秒数|
|---|---|---:|---:|---:|
|original|trained|2000|500|300.2|
|consistent|trained|2000|500|322.3|

位置增量μm、瞬时速度mm/s；活动/ROI均报告。主结果使用共同验证选中的权重，exact_2000为预定补充。

|权重|方法|接触位置 活动/ROI|接触速度 活动/ROI|汇总位置|汇总速度|翻转状态/窗口|有效|
|---|---|---:|---:|---:|---:|---:|---|
|selected|original|103.7/159.9|11.26/18.05|364.5|11.89|0/0|True|
|selected|consistent|88.84/136.4|11.15/18.57|361|8.168|0/0|True|
|selected|CV|13.34/20.09|2.167/3.247|560|6.161|0/0|True|
|exact_2000|original|226.3/341.4|26.54/42.66|370.1|23.99|0/0|True|
|exact_2000|consistent|201.8/319.2|28.06/46.04|405|29.04|0/0|True|
|exact_2000|CV|13.34/20.09|2.167/3.247|560|6.161|0/0|True|


接触帧的一步误差另按阶段拆开，位置μm、速度mm/s：

|阶段|区域|方法|帧对数|位置增量|瞬时速度|
|---|---|---|---:|---:|---:|
|press|active|original|71|107.6|11.39|
|press|active|consistent|71|92.36|11.24|
|press|active|CV|71|5.969|1.104|
|press|contact_neighborhood|original|71|180.2|18.97|
|press|contact_neighborhood|consistent|71|152.3|19.45|
|press|contact_neighborhood|CV|71|7.025|1.253|
|hold|active|original|80|92.24|10.11|
|hold|active|consistent|80|79.15|9.777|
|hold|active|CV|80|1.657|0.3149|
|hold|contact_neighborhood|original|80|133.7|15.68|
|hold|contact_neighborhood|consistent|80|114.4|15.73|
|hold|contact_neighborhood|CV|80|1.621|0.3088|
|release|active|original|32|120.5|13.49|
|release|active|consistent|32|102.7|13.86|
|release|active|CV|32|30.51|4.889|
|release|contact_neighborhood|original|32|181.2|21.94|
|release|contact_neighborhood|consistent|32|156.7|23.49|
|release|contact_neighborhood|CV|32|47.95|7.707|

左侧恢复阶段没有满足有力接触标记的帧；恢复/无接触帧仍完整计入相应评价。

## 全部阶段与短时递推

以下为selected、活动区；ROI、接近、无接触及全部5/10/20步在all_phase_metrics.csv和各评价目录完整保留。阶段按窗口起点分类，不通过移除无接触或失败窗口改善成绩。

|阶段|步长|方法|位置μm|速度mm/s|
|---|---:|---|---:|---:|
|press|5|original|196.1|7.188|
|press|5|consistent|179.9|7.623|
|press|5|CV|59.09|1.18|
|press|10|original|316.2|9.667|
|press|10|consistent|277|10.17|
|press|10|CV|111|1.062|
|press|20|original|420.2|6.933|
|press|20|consistent|419.8|4.914|
|press|20|CV|230.5|1.765|
|hold|5|original|278.1|6.536|
|hold|5|consistent|270|5.508|
|hold|5|CV|17.33|0.3764|
|hold|10|original|379.1|15.57|
|hold|10|consistent|402.1|4.916|
|hold|10|CV|34.16|0.2719|
|hold|20|original|504.4|15.6|
|hold|20|consistent|519.3|4.554|
|hold|20|CV|69.73|0.3413|
|release|5|original|212.4|6.97|
|release|5|consistent|205.6|6.527|
|release|5|CV|197.7|6.514|
|release|10|original|265|8.972|
|release|10|consistent|252.8|7.577|
|release|10|CV|476.6|10.34|
|release|20|original|196.1|5.511|
|release|20|consistent|209|5.412|
|release|20|CV|1209|7.972|
|recover|5|original|27.22|2.893|
|recover|5|consistent|27.43|2.883|
|recover|5|CV|150.5|5.08|
|recover|10|original|19.5|2.936|
|recover|10|consistent|20.83|2.939|
|recover|10|CV|307.9|2.581|
|recover|20|original|22.12|2.544|
|recover|20|consistent|22.82|2.547|
|recover|20|CV|606.9|2.411|

## faster_down方向与幅度

固定左深70/110/150起点，一步响应为干预减base，不是整体运动方向。

|量|区域|原版负方向/3|一致性负方向/3|原版最低cos|一致性最低cos|原版/一致性平均幅度比|
|---|---|---:|---:|---:|---:|---:|
|position|active|3|3|-0.6793|-0.6084|2.605/1.722|
|position|contact_neighborhood|3|3|-0.7403|-0.6678|2.382/1.563|
|velocity|active|3|3|-0.5682|-0.6215|1.872/1.981|
|velocity|contact_neighborhood|3|3|-0.627|-0.6836|1.779/1.887|

逐起点响应、全部五类干预和1/5/10/20步均保存在all_intervention_metrics.csv。CV响应为零、余弦未定义，不写成方向正确。单种子下的三个起点比较不代表跨种子稳定性。

## 预先规定的判断与解释

接触活动/ROI的位移与速度四项均下降：**False**。faster_down负方向减少且各量/区域非正和未定义数不恶化：**False**。两组共同物理筛选通过：**True**。请求的联合证据门槛通过：**False**。

所加项确实改善了目标量：左侧全部普通帧活动区的积分缺陷匹配RMSE由39.34降至29.06 μm，CV为6.546 μm。这与真实接触帧的速度、干预响应方向是否改善是不同检验。

在真实当前状态的一步监督中，归一化后新项为`CMSE(e_x/0.001 - 0.5*e_v/0.1)`；展开后既改变对角误差权重，也引入交叉项。本轮两组只能评估该耦合损失的整体作用，不能独立归因于交叉项或物理一致性。

本轮未同时满足请求的证据门槛。即使积分缺陷误差或部分位置/速度指标改善，也不能宣称状态更新公式已被证实为主因，或约束已修复接触机制。不追加系数、种子或更长训练来追求通过。

校准发现10ms端点积分近似存在显著误差，这是实测。约束可能只改变误差权衡、模型仍受接触编码或状态表示限制，是解释与未验证假设，需要与结果分开。当前证据不唯一定位几何、力、内力或离散映射。

## 检查、保存与复现

本轮训练和完整评价墙钟367.8秒，预算7200秒；两次正式尝试，校准拒绝未消耗优化更新。训练前的中央校准修订已记录，正式训练后未追加组别或系数搜索。失败/超时以training_ledger.json原样保留。评分/网格独立重算一致：True。选模与20步重载检查通过：True。

原版同时与历史A/B种子7的selected、exact_2000张量逐位比较，见independent_verification.json；不同文件容器哈希不要求相同。历史报告、数据、G输入缓存及大文件保留检查也在该文件。权重、完整节点预测和初始/前缀快照位于outputs/position_velocity_consistency/run_002，按既有规则忽略；CSV/JSON/图随报告保存。

复现先运行 `python scripts/calibrate_state_consistency.py`（初版校准按设计拒绝），再运行 `python scripts/run_state_consistency.py`。本轮已冻结目录不可覆盖；新复现应修改副本输出目录。相同预算的中断恢复用 `--resume`，不会重置时间或重跑已完成训练。最后 `python scripts/report_state_consistency.py` 仅分析已有结果。

相关测试、Ruff、未来标签隔离和梯度检查见software_checks.json、preflight.json及tests/test_state_consistency.py。本轮只做一个种子、小规模既有数据和开发验证；独立测试未验证。

![真值积分近似校准](integration_calibration.png)

![原始验证曲线](training_curves.png)

![接触位移与瞬时速度](contact_errors.png)

![加快下压响应方向](faster_down_directions.png)
