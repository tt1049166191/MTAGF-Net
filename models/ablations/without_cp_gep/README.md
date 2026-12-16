# without_cp_gep

表 5 · 移除 CP-GEP，保留个人预测作为基础预测。三个种子均沿用相应的主模型权重。

[实验配置](src/config.json) · [数据索引](../../../README.md#data-index)

## 各种子的 RMSE（mg/dL）

| 设置 | 时距（分钟） | 42 | 43 | 44 | 均值 |
|---|---:|---:|---:|---:|
| cp_gep | 30 | 17.809 | 17.874 | 17.969 | 17.884 |
| cp_gep | 60 | 29.685 | 29.685 | 29.755 | 29.708 |

## 权重清单

每份清单列出本实验所需模块及其相对路径。共用的模块沿用同一种子的主模型文件。

- [seed_42](weights/seed_42/index.csv) · 61 个文件
- [seed_43](weights/seed_43/index.csv) · 61 个文件
- [seed_44](weights/seed_44/index.csv) · 61 个文件
