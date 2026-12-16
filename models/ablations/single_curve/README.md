# single_curve

表 6 · 将 PCTM 的三条曲线改为单条曲线。权重清单同时列出替换组件和沿用的主模型组件。

[实验配置](src/config.json) · [数据索引](../../../README.md#data-index)

## 各种子的 RMSE（mg/dL）

| 设置 | 时距（分钟） | 42 | 43 | 44 | 均值 |
|---|---:|---:|---:|---:|
| one_curve | 30 | 17.575 | 17.667 | 17.704 | 17.649 |
| one_curve | 60 | 29.508 | 29.509 | 29.592 | 29.536 |

## 权重清单

每份清单列出本实验所需模块及其相对路径。共用的模块沿用同一种子的主模型文件。

- [seed_42](weights/seed_42/) · [index.csv](weights/seed_42/index.csv) · 63 个文件
- [seed_43](weights/seed_43/) · [index.csv](weights/seed_43/index.csv) · 63 个文件
- [seed_44](weights/seed_44/) · [index.csv](weights/seed_44/index.csv) · 63 个文件
