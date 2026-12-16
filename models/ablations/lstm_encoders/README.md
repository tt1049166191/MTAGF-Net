# lstm_encoders

表 5 · 用三路 LSTM 替换编码器。权重清单同时列出替换组件和沿用的主模型组件。

[实验配置](src/config.json) · [数据索引](../../../README.md#data-index)

## 各种子的 RMSE（mg/dL）

| 设置 | 时距（分钟） | 42 | 43 | 44 | 均值 |
|---|---:|---:|---:|---:|
| lstm | 30 | 17.675 | 17.705 | 17.745 | 17.708 |
| lstm | 60 | 29.592 | 29.515 | 29.539 | 29.549 |

## 权重清单

每份清单列出本实验所需模块及其相对路径。共用的模块沿用同一种子的主模型文件。

- [seed_42](weights/seed_42/) · [index.csv](weights/seed_42/index.csv) · 63 个文件
- [seed_43](weights/seed_43/) · [index.csv](weights/seed_43/index.csv) · 63 个文件
- [seed_44](weights/seed_44/) · [index.csv](weights/seed_44/index.csv) · 63 个文件
