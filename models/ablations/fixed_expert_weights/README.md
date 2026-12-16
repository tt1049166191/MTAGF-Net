# fixed_expert_weights

表 6 · 固定 CP-GEP 的专家混合权重。三个种子均沿用相应的主模型权重。

[实验配置](src/config.json) · [数据索引](../../../README.md#data-index)

## 各种子的 RMSE（mg/dL）

| 设置 | 时距（分钟） | 42 | 43 | 44 | 均值 |
|---|---:|---:|---:|---:|
| fixed_cp | 30 | 17.588 | 17.681 | 17.726 | 17.665 |
| fixed_cp | 60 | 29.551 | 29.502 | 29.529 | 29.528 |

## 权重清单

每份清单列出本实验所需模块及其相对路径。共用的模块沿用同一种子的主模型文件。

- [seed_42](weights/seed_42/index.csv) · 63 个文件
- [seed_43](weights/seed_43/index.csv) · 63 个文件
- [seed_44](weights/seed_44/index.csv) · 63 个文件
