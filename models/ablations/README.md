# 消融实验

[数据索引](../../README.md#data-index) · [逐种子结果](../common/index/experiments.csv)

表 5 和表 6 的改动按论文顺序排列。最后一项比较九档融合权重。

| 表 | 目录 | 改动 | 新增权重文件 |
|---|---|---|---:|
| 5 | [lstm_encoders](lstm_encoders/README.md) | 用三路 LSTM 替换编码器 | 72 |
| 5 | [without_tc_mrg](without_tc_mrg/README.md) | 关闭个人预测的 TC-MRG，保留 CP-GEP 的门控 | 72 |
| 5 | [without_cp_gep](without_cp_gep/README.md) | 移除 CP-GEP，保留个人预测作为基础预测 | 0 |
| 5 | [without_mafc](without_mafc/README.md) | 移除 MAFC 校正 | 0 |
| 5 | [without_pctm](without_pctm/README.md) | 移除 PCTM，直接输出校正后的点预测 | 0 |
| 6 | [single_scale](single_scale/README.md) | 改用参数量相近的单尺度编码器 | 72 |
| 6 | [without_clock](without_clock/README.md) | 去除日内时钟特征 | 72 |
| 6 | [lstm_fusion](lstm_fusion/README.md) | 用 LSTM 替换融合 MLP | 72 |
| 6 | [without_extra_history](without_extra_history/README.md) | 扩展头去除额外历史输入，仅适用 60 分钟 | 36 |
| 6 | [patient_specific_cp_gep](patient_specific_cp_gep/README.md) | CP-GEP 改为按患者独立训练 | 72 |
| 6 | [fixed_expert_weights](fixed_expert_weights/README.md) | 固定 CP-GEP 的专家混合权重 | 0 |
| 6 | [without_local_trends](without_local_trends/README.md) | 去除 MAFC 三路候选的局部趋势特征 | 108 |
| 6 | [shifted_residuals](shifted_residuals/README.md) | 保留近邻索引和距离，循环移位训练残差 200 次 | 0 |
| 6 | [without_residual_memory](without_residual_memory/README.md) | 移除 MAFC 的残差记忆 | 0 |
| 6 | [single_curve](single_curve/README.md) | 将 PCTM 的三条曲线改为单条曲线 | 3 |
| 6 | [fixed_curve_weights](fixed_curve_weights/README.md) | 固定 PCTM 内部三条曲线的混合权重 | 0 |
| 6 | [trajectory_weight_sweep](trajectory_weight_sweep/README.md) | 比较九档最终轨迹融合权重 | 0 |
