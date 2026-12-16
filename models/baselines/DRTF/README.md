# DRTF

表 3 · 按患者、预测时距和基础种子分别拟合。

[实验配置](src/config.json) · [数据索引](../../../README.md#data-index)

## 各种子的 RMSE（mg/dL）

| 设置 | 时距（分钟） | 42 | 43 | 44 | 均值 |
|---|---:|---:|---:|---:|
| DRTF | 30 | 19.219 | 19.287 | 18.966 | 19.157 |
| DRTF | 60 | 32.614 | 32.550 | 32.866 | 32.677 |

## 权重清单

每个时距目录含 12 份可直接加载的 `.pt` 文件，每位参与者一份。按种子和预测时距选择目录即可。全部 72 份权重共约 5.96 GB。

| 种子 | 30 分钟 | 60 分钟 | 文件索引 |
|---|---|---|---|
| 42 | [30min](weights/seed_42/30min/) | [60min](weights/seed_42/60min/) | [index.csv](weights/seed_42/index.csv) |
| 43 | [30min](weights/seed_43/30min/) | [60min](weights/seed_43/60min/) | [index.csv](weights/seed_43/index.csv) |
| 44 | [30min](weights/seed_44/30min/) | [60min](weights/seed_44/60min/) | [index.csv](weights/seed_44/index.csv) |
