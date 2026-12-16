# fixed_curve_weights

表 6 · 固定 PCTM 内部三条曲线的混合权重。三个种子均沿用相应的主模型权重。

[实验配置](src/config.json) · [数据索引](../../../README.md#data-index)

## 各种子的 RMSE（mg/dL）

| 设置 | 时距（分钟） | 42 | 43 | 44 | 均值 |
|---|---:|---:|---:|---:|
| fixed_path | 30 | 17.581 | 17.650 | 17.699 | 17.643 |
| fixed_path | 60 | 29.532 | 29.471 | 29.562 | 29.522 |

## 权重清单

每份清单列出本实验所需模块及其相对路径。共用的模块沿用同一种子的主模型文件。

- [seed_42](weights/seed_42/index.csv) · 63 个文件
- [seed_43](weights/seed_43/index.csv) · 63 个文件
- [seed_44](weights/seed_44/index.csv) · 63 个文件
