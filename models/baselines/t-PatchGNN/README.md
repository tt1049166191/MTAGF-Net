# t-PatchGNN

表 4 · 按患者、预测时距和基础种子分别拟合。

[全部结果](results.csv) · [实验配置](src/config.json) · [数据索引](../../../README.md#data-index)

## 各种子的 RMSE（mg/dL）

| 设置 | 时距（分钟） | 42 | 43 | 44 | 均值 |
|---|---:|---:|---:|---:|
| t-PatchGNN | 30 | 20.783 | 21.109 | 20.730 | 20.874 |
| t-PatchGNN | 60 | 33.692 | 33.453 | 33.857 | 33.667 |

## 权重清单

每份清单列出本实验所需模块及其相对路径。共用的模块沿用同一种子的主模型文件。

- [seed_42](weights/seed_42/) · [index.csv](weights/seed_42/index.csv) · 24 个文件
- [seed_43](weights/seed_43/) · [index.csv](weights/seed_43/index.csv) · 24 个文件
- [seed_44](weights/seed_44/) · [index.csv](weights/seed_44/index.csv) · 24 个文件
