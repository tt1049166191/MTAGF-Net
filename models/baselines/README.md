# 横向对比

[表 4 对比结果](../common/index/overall_summary.csv) · [逐种子与临床指标](../common/index/all_seeds.csv)

| 模型 | 权重文件数 |
|---|---:|
| [ACDL](ACDL/README.md) | 72 |
| [DRTF](DRTF/README.md) | 72 |
| [RBF-SVR](RBF-SVR/README.md) | 0 |
| [DRNN](DRNN/README.md) | 72 |
| [LSTM](LSTM/README.md) | 72 |
| [TCN](TCN/README.md) | 72 |
| [Patch Transformer](PatchTransformer/README.md) | 72 |
| [Persistence](Persistence/README.md) | 0 |
| [ModernTCN](ModernTCN/README.md) | 72 |
| [MTM](MTM/README.md) | 72 |
| [DuETT](DuETT/README.md) | 72 |
| [t-PatchGNN](t-PatchGNN/README.md) | 72 |
| [IMTS-Mixer](IMTS-Mixer/README.md) | 72 |

[五个适配基线的设置](settings.md) · [模型文件索引](../common/index/weights.csv)

RBF-SVR 用授权数据在本地拟合，三个种子共用同一拟合结果。持续性预测直接使用当前血糖值。
