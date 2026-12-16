# MTAGF-Net

表 3 · 完整模型和仅个人预测共用个人网络及扩展头。仅个人预测省略 CP-GEP、MAFC 和 PCTM。

[实验配置](src/config.json) · [数据索引](../../README.md#data-index)

## 模型代码

| 模块 | 功能 |
|---|---|
| [个人预测](src/personal.py) | 输入标准化后的血糖、胰岛素和进餐历史及当前血糖，输出 30 分钟预测和可选的 98 维状态。 |
| [扩展头](src/extension.py) | 结合个人预测状态与历史特征，预测后续六个时间点。 |
| [CP-GEP](src/cp_gep.py) | 融合跨患者模型的三个专家预测。 |
| [MAFC](src/mafc.py) | 使用候选预测与历史误差校正结果。[校准系数](src/mafc_coefficients.json)已提供，残差记忆库需用获准的训练数据在本地构建。 |
| [PCTM](src/pctm.py) | 根据历史特征和参与者编号估计十二个时间点的轨迹。 |
| [双时距输出](src/dual_output.py) | 在 mg/dL 尺度上，取轨迹第 6 和第 12 个时间点与校正结果融合。 |

各模块的输入形状及消融变体见[合成输入测试](../common/check_models.py)。个人预测编码器使用的 [ModernTCN 模块](src/moderntcn_block.py)保留[原许可](src/MODERNTCN_LICENSE)。

## 各种子的 RMSE（mg/dL）

| 设置 | 时距（分钟） | 42 | 43 | 44 | 均值 |
|---|---:|---:|---:|---:|
| MTAGF-Net | 30 | 17.587 | 17.653 | 17.685 | 17.642 |
| MTAGF-Net | 60 | 29.542 | 29.480 | 29.534 | 29.518 |
| MTAGF-Net (personal only) | 30 | 18.601 | 18.619 | 18.786 | 18.669 |
| MTAGF-Net (personal only) | 60 | 31.028 | 31.128 | 31.215 | 31.123 |

## 权重清单

每份清单列出本实验所需模块及其相对路径。共用的模块沿用同一种子的主模型文件。

- [seed_42](weights/seed_42/) · [index.csv](weights/seed_42/index.csv) · 63 个文件
- [seed_43](weights/seed_43/) · [index.csv](weights/seed_43/index.csv) · 63 个文件
- [seed_44](weights/seed_44/) · [index.csv](weights/seed_44/index.csv) · 63 个文件
