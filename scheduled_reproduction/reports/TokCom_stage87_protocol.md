# 阶段 87 · 演示代码与本地实验的可比范围

本页记录两档信噪比的对照条件。固定版本为 [TokenCom_Code 0422ed3](https://github.com/liqiao19/TokenCom_Code/tree/0422ed32dcde3347e0bb6697f343f7a9ff7b3214)。作者演示可以帮助核对实现。原文所有评测设置仍需另行确认。

## 错包定位

[演示程序](https://github.com/liqiao19/TokenCom_Code/blob/0422ed32dcde3347e0bb6697f343f7a9ff7b3214/TokCom_Demo.ipynb) 中的 `WirelessSimulation.simulate_transmission` 调用 CRC 校验，同时用发送与接收的令牌差异定位损坏数据包。供后续生成使用的错包信息依赖发送端参考。阶段 87 用相同接收序列、真实类别、随机种子和生成参数，只切换 CRC 掩码与这种离线掩码。原始发送令牌不作为模型输入。错包位置、真实类别的传输开销均未计入。

两个方案都保留每个包的四个位置。只错一个令牌也会触发整包生成，因此正确的令牌仍可能被改错。评估同时保留整帧残余错误率和掩码预测命中数，避免把语义接近误读为逐令牌恢复。

## 信道与样本

| 维度 | 演示或论文对齐目标 | 本轮实际做法 |
|---|---|---|
| 样本 | 原文 ImageNet100 的精确样本及排序仍待核对 | 固定 40 张 Imagenette 开发图，每类 4 张。仅使用开发集 |
| 分包 | 演示按固定跨距交织 | 神经网络对照沿用阶段 84、85 的按图置乱再跨距分包 |
| 16-QAM | 演示直接连续映射，每帧 1,632 个符号 | 神经网络对照按包补 2 位，每帧 1,664 个符号 |
| 重复测量 | 保留同一图像上的相关性 | 每张图在 6 dB 和 8 dB 下各有五次信道接收，每帧各用三个生成种子。首次接收只作参考 |
| 采样 | 对照固定模型配置 | 真实类别，最多 32 步，实际步数随掩码长度变化。两种掩码均重建所选包的全部位置 |

[信道布局分析](TokCom_stage87_layout.md) 单独核对分包和映射的影响。该分析不包含图像生成，不能把新布局下的信道错误率与旧布局下的图像分数拼成一组端到端结果。

## 评分

| 指标 | 演示实现 | 当前对照 |
|---|---|---|
| LPIPS | [作者函数第 35–44 行](https://github.com/liqiao19/TokenCom_Code/blob/0422ed32dcde3347e0bb6697f343f7a9ff7b3214/Performance_metrics.py#L35-L44) 将输入截断到 [0,1] 后调用损失函数，没有显式传入 `normalize`。本机 lpips 0.1.4 的默认值为 False | [阶段 79 评分函数](https://github.com/zhoujinyi8/tokencomm/blob/4667e16b7cee7d065e9353370806656e2e0771b5/scheduled_reproduction/experiment/tokencom_inspect/tokencom_reproduction/score_stage79.py) 使用 AlexNet，对截断后的输入显式传入 `normalize=True`。它和现有 CRC 组一致 |
| CLIP | [作者函数第 47–68 行](https://github.com/liqiao19/TokenCom_Code/blob/0422ed32dcde3347e0bb6697f343f7a9ff7b3214/Performance_metrics.py#L47-L68) 直接转 PIL 图像，函数中未先截断 | 先截断到 [0,1] 再转为 PIL，使用 ViT-B/32 特征余弦 |
| PSNR | [作者函数第 23–27 行](https://github.com/liqiao19/TokenCom_Code/blob/0422ed32dcde3347e0bb6697f343f7a9ff7b3214/Performance_metrics.py#L23-L27) 使用原始均方误差，峰值 1 | 使用未截断的解码图像和相同峰值 |
| TER | [作者生成回调](https://github.com/liqiao19/TokenCom_Code/blob/0422ed32dcde3347e0bb6697f343f7a9ff7b3214/Trainer/vit.py#L583-L593) 中的 `TER_af` 统计原掩码内预测正确的数量，再除以总位置数 | 同时报告上述量和实际残余 TER。后者对每图所有 256 个位置分别与发送令牌比较，包含漏检 |

这些差异限定了结论的适用范围。比较同帧两种定位方式时沿用已有的评分方式，可以减少同时改变的因素。跨论文比较前，需要在同一批解码图像上分别调用两套评分方式，还需核对作者使用的具体包版本及上游处理。
