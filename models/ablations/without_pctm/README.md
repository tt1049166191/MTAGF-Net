# without_pctm

表 5 · 移除 PCTM，直接输出校正后的点预测。三个种子均沿用相应的主模型权重。

[实验配置](src/config.json) · [数据索引](../../../README.md#data-index)

## 各种子的 RMSE（mg/dL）

| 设置 | 时距（分钟） | 42 | 43 | 44 | 均值 |
|---|---:|---:|---:|---:|
| pctm | 30 | 17.727 | 17.754 | 17.805 | 17.762 |
| pctm | 60 | 29.713 | 29.643 | 29.771 | 29.709 |

## 权重清单

每份清单列出本实验所需模块及其相对路径。共用的模块沿用同一种子的主模型文件。

- [seed_42](weights/seed_42/index.csv) · 62 个文件
- [seed_43](weights/seed_43/index.csv) · 62 个文件
- [seed_44](weights/seed_44/index.csv) · 62 个文件
