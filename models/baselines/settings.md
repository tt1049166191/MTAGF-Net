# Adapted baselines in Table 3 / 表 3 中的适配基线

## Design / 设计

The five models below have approximately 200,000 trainable parameters each. Table 3 counts the networks used for 60-min predictions. Model names refer to local adaptations of the published architectures. We used one configuration per model and a common training schedule without model-specific searches. MTM and DuETT used supervised regression heads without pretraining.

下表五种基线的可训练参数量各约 20 万。表 3 按 60 分钟预测所用的网络统计参数量。五个模型均根据相应论文架构在本地实现，每个模型采用一种配置和统一训练策略，未分别搜索超参数。MTM 和 DuETT 改用监督回归头，未做预训练。

| Model / 模型 | Parameters / 可训练参数 | Configuration / 配置 |
|---|---:|---|
| ModernTCN | 199,606 | One stage, two blocks of width 35. Convolution kernels of length 13 and 3, stride 2 in the input projection. 单阶段，两个宽度为 35 的块。卷积核长度为 13 和 3，输入投影步长为 2。 |
| MTM | 192,081 | Three levels of width 56 with two masked pooling steps. The regression head uses pooled channel representations. 三级表示，宽度 56，两次掩码池化。回归头读取池化后的通道表示。 |
| DuETT | 199,407 | Two alternating event and time blocks, 12 features per observation. Bin presence replaces counts. A representation token feeds the regressor. 两层交替事件和时间注意力，每次观测嵌入 12 维。以格内记录有无代替次数，使用表示标记做回归。 |
| t-PatchGNN | 200,258 | Eight 30-minute patches, a four-head Transformer of width 40 and two-hop graph convolution. 8 个 30 分钟分片，宽度为 40 的四头 Transformer 和两跳图卷积。 |
| IMTS-Mixer | 204,223 | A per-channel encoder of width 208, two mixer blocks, channel mixing and a time-conditioned glucose readout. 逐通道编码宽度 208，两个混合块，通道混合后按指定时距读出血糖预测。 |

## Information available at the forecast origin / 预测起点的可用信息

Each window contains 48 five-minute bins. The seven time-varying inputs are glucose, two clock coordinates, a 5-min observation indicator, time since the last measurement, insulin dose and recorded carbohydrate intake. Six means summarise insulin delivery over 3, 6 and 24 hours and carbohydrate intake over 2, 4 and 6 hours. These summaries compress the longer histories that MTAGF-Net receives as sequences. Equal forecast origins and information cutoffs therefore allow different input representations.

每个窗口含 48 个 5 分钟时间格。七个动态输入为血糖、两个时钟坐标、近 5 分钟观测标记、距上次测量的时间、给药量和记录的碳水化合物摄入量。六个均值分别汇总过去 3、6、24 小时的给药量及过去 2、4、6 小时的碳水化合物摄入量。MTAGF-Net 对这些较长的给药与餐食历史使用序列输入。各方法的预测起点和信息截止时间一致，输入表示仍有差异。

ModernTCN uses a dense grid with the six means repeated across time. We disabled instance normalisation to preserve these time-invariant features. For the other four models we supply the summaries as static inputs. Only fresh CGM measurements count as observations. Insulin totals cover each bin, and a nonzero recorded carbohydrate amount marks a meal. The time inputs to t-PatchGNN and IMTS-Mixer account for CGM observation age within each bin. The only future query is the nominal horizon.

ModernTCN 使用稠密时间网格，将六个均值沿时间重复，关闭实例归一化以保留窗口内恒定的特征。其余四个模型将汇总量作为静态输入，只把距时间格结束不足 5 分钟的读数计作观测，逐格记录给药总量，以非零碳水化合物记录标记餐食。t-PatchGNN 和 IMTS-Mixer 根据距上次测量的时间还原格内血糖采样时刻。未来查询仅使用预先指定的预测时距。

## Fitting and evaluation / 训练与评价

For each patient, horizon and base seed (42, 43 or 44), we predicted the change from the current glucose reading. We used the last 10% of training windows for validation and excluded earlier fitting windows whose target intervals reached the validation period. We standardised inputs using the fitting subset, leaving the observation indicator and normalised elapsed time unchanged. Training used Adam, a maximum batch size of 128, a Huber threshold of 10 mg/dL, gradient clipping at norm 5 and cosine decay from 0.001 towards 0.00001 over 24 epochs. We selected the lowest validation RMSE within 16 epochs with a patience of five epochs. Each model was reinitialised and refitted for the selected number of epochs on all eligible training windows, with scaling recomputed on that set. We scored the test set after all 72 fits for each model were complete.

按患者、时距和基础种子（42、43、44）分别预测血糖相对当前读数的变化量。训练窗按时间排序，最后 10% 用于验证。选轮时剔除目标匹配区间延伸至验证期的训练窗。以当前拟合子集计算标准化参数，保留近 5 分钟观测标记和已归一化的距上次测量的时间。采用 Adam 优化器，批量上限 128，Huber 阈值 10 mg/dL，梯度范数裁剪上限 5，学习率由 0.001 按 24 轮余弦周期向 0.00001 衰减。最多训练 16 轮，验证 RMSE 连续 5 轮未改善即停止。按验证 RMSE 最低的轮数重新初始化模型，用全部合格训练窗重新计算标准化参数并训练。每个模型完成 72 次拟合后统一计算测试成绩。
