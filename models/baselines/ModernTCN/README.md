# ModernTCN

表 4 · 按患者、预测时距和基础种子分别拟合。

[全部结果](results.csv) · [实验配置](src/config.json) · [数据索引](../../../README.md#data-index)

## 各种子的 RMSE（mg/dL）

| 设置 | 时距（分钟） | 42 | 43 | 44 | 均值 |
|---|---:|---:|---:|---:|
| ModernTCN | 30 | 19.697 | 19.270 | 19.366 | 19.444 |
| ModernTCN | 60 | 32.065 | 32.085 | 32.577 | 32.242 |

## 权重清单

每份清单列出本实验所需模块及其相对路径。共用的模块沿用同一种子的主模型文件。

- [seed_42](weights/seed_42/) · [index.csv](weights/seed_42/index.csv) · 24 个文件
- [seed_43](weights/seed_43/) · [index.csv](weights/seed_43/index.csv) · 24 个文件
- [seed_44](weights/seed_44/) · [index.csv](weights/seed_44/index.csv) · 24 个文件
