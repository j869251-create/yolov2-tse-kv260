# Backbone TSE7xW YOLOv2 训练方法、超参和配置说明

更新时间：2026-05-01  
适用实验：`backbone_tse7xw_yolov2_v12_latest`  
主配置文件：`configs/coco2017_backbone_tse7xw_v12_latest.yaml`  
训练日志：`runs/backbone_tse7xw_yolov2_v12_latest/train.log`  
最佳权重：`runs/backbone_tse7xw_yolov2_v12_latest/best.pt`

本文档专门记录当前 YOLOv2 + TSE7xW 训练方案，包括：模型结构、初始化方式、数据集、损失函数、优化器、学习率、增强、多卡训练、混合精度、checkpoint 选择标准，以及每个设置背后的原因和参考文献/实现来源。

---

## 1. 实验目标和版本定位

### 1.1 目标

本实验训练的是面向 KV260 / FPGA 部署图的 **Backbone TSE7xW YOLOv2**：

```text
conv0..conv22
-> TSE(reduction=16, tile_h=7, tile_w=0/full width)
-> conv23
-> conv24
-> route layer16
-> route_conv(512->64)
-> reorg stride=2
-> concat
-> fuse_conv(1280->1024)
-> pred_conv(1024->425)
-> region decode: 5 anchors, 80 classes
```

**原因：**
- 原始 YOLOv2 是一个高效、部署友好的 one-stage detector，使用 anchor/dimension cluster、direct location prediction、multi-scale training 等设计提升检测效果和速度 [YOLOv2]。
- TSE7xW 是我们为了 FPGA/KV260 侧实现而定义的 tile squeeze-excitation 版本；训练图必须和板端图一致，否则训练得到的权重不能直接解释为板端 TSE 权重。
- TSE 的思想继承自 SE：通过 squeeze/excitation 建模通道依赖并重标定 feature response [SENet]；但这里把 global squeeze 改为 board-aligned tile squeeze，以匹配 HLS/runtime 的 tile 计算方式。

### 1.2 与历史版本关系

| 版本 | 结构 | 用途 | 结果/备注 |
|---|---|---|---|
| v10.2 | Backbone-SE YOLOv2 | 最新 SE 强基线 | best AP50 ≈ 0.4447 |
| v11 | Plain YOLOv2 | 无 SE/TSE ablation | best AP50 ≈ 0.4384 |
| v12 latest | Backbone-TSE7xW YOLOv2 | board-aligned TSE 训练 | best AP50 = 0.4450 @ epoch 6 |

**原因：**
- v11 是无 SE/TSE 的 plain YOLOv2 对照组，用于衡量 attention block 本身贡献。
- v10.2 是训练策略修正后的 Backbone-SE 最强 checkpoint。
- v12 latest 从 v10.2 warm-start 到 TSE，目的是隔离“SE -> tile-TSE”结构变化，而不是重新从随机权重或 Darknet 初始化开始训练。

**参考：**
- 迁移/微调比随机初始化更稳定，尤其在视觉网络中，已学习的卷积特征通常具有迁移性 [Yosinski2014]。
- SE 的通道重标定是当前 TSE 的方法来源 [SENet]。

---

## 2. 模型结构设置

### 2.1 Backbone：YOLOv2 / Darknet-19 风格主干

**配置：**

```yaml
model:
  num_classes: 80
  anchors:
    - [0.57273, 0.677385]
    - [1.87446, 2.06253]
    - [3.33843, 5.47434]
    - [7.88282, 3.52778]
    - [9.77052, 9.16828]
```

**实现：**
- `se_yolov2/model_backbone_tse.py`
- `BackboneTSEYoloV2`
- 输出 reshape 为：`(B, 5, 13, 13, 85)`
- `85 = 4 box + 1 objectness + 80 classes`

**原因：**
- 使用 YOLOv2 的 5 anchors / 80-class COCO 设置，保持和原始 COCO YOLOv2 config 一致，避免因类别数、anchor 单位、输出通道数不一致导致权重不可比。
- YOLOv2 论文中强调 dimension clusters / anchor priors 能让定位学习更稳定；我们沿用原始 anchor set 保持和 Darknet / 现有 FPGA flow 对齐 [YOLOv2]。

### 2.2 TSE 插入位置：layer 22 后

**配置：**

```yaml
model:
  insert_tse_after: [22]
```

**图结构：**

```text
layer22 -> TSE -> conv23 -> conv24 -> detection head
```

**原因：**
- layer 22 输出为 `1024 x 13 x 13`，是检测 head 前的高语义 feature；在这里插入注意力模块，可以直接调制进入后续 conv23/conv24 和 detection fusion 的语义特征。
- 只插一个 TSE block，参数和计算量可控，便于 FPGA/HLS 实现和 ablation。
- SE 论文表明，在卷积网络中插入轻量级 squeeze/excitation 模块可以通过通道关系重标定提升表征能力 [SENet]；我们用 tile squeeze 替代 global squeeze，是为了满足板端 streaming/tile 化约束。

### 2.3 TSE7xW tile pooling 设置

**配置：**

```yaml
model:
  tse_reduction: 16
  tse_tile_h: 7
  tse_tile_w: 0
```

**含义：**
- 输入 feature：`1024 x 13 x 13`
- `tile_h=7`
- `tile_w=0` 表示 full width，即 13 列
- 因此 13 行被切成两个 vertical tiles：

```text
Tile 1: 7 x 13
Tile 2: 6 x 13
```

**TSE 计算：**

```text
for each tile:
  pooled = mean(tile)
  gate = sigmoid(fc2(relu(fc1(pooled))))
  output[tile] = input[tile] * gate
```

**原因：**
- `reduction=16` 使 hidden channel 为 `1024 / 16 = 64`，这是 SE 常用的 bottleneck 思路，在表达力和参数量之间折中 [SENet]。
- tile-by-tile pooling 保留了板端 TSE 的空间分块语义，比简单 global average pooling 更贴近 HLS/runtime。
- `tile_w=full width` 让 TSE 只沿高度切成两块，减少控制复杂度，同时允许上/下区域拥有不同 channel gate；这是当前 KV260 `yolov2_tse7xw_streambuf_accel` 图的结构契约。

### 2.4 Route / Reorg / Fuse head

**结构：**

```text
route layer16 -> route_conv(512->64, 1x1)
reorg stride=2
concat with deep path
fuse_conv(1280->1024, 3x3)
pred_conv(1024->425, 1x1)
```

**原因：**
- YOLOv2 使用 passthrough/reorg 将较高分辨率的中层特征并入检测 head，有助于小目标和定位细节 [YOLOv2]。
- 保留 route/reorg/fuse 结构可以最大限度复用原始 YOLOv2 的检测 head 设计，并保证和现有 FPGA graph 对齐。

---

## 3. 初始化策略

### 3.1 从 v10.2 Backbone-SE best checkpoint warm-start

**配置：**

```yaml
train:
  init_from_darknet: false
  pretrained_ckpt: /home/binke/work/backbone_se_yolo/backbone_se_train_only_20260420/runs/backbone_se_yolov2_v10_2/best.pt
```

**日志确认：**

```text
loaded_pretrained_ckpt: .../backbone_se_yolov2_v10_2/best.pt
```

**原因：**
- v10.2 是已经训练好的 Backbone-SE 强基线，AP50 约 0.4447。
- v12 的 TSE fc 结构和 SE fc 结构同形：
  - `fc1: 64 x 1024 x 1 x 1`
  - `fc2: 1024 x 64 x 1 x 1`
- 因此可以把 v10.2 的 `se_map.*` / `fuse_se.*` 权重 remap 到 v12 的 `tse_map.*` / `fuse_tse.*`。
- 这样训练的目标变成“把 full-map SE 微调为 tile-wise TSE”，而不是从零训练整个检测器。

**参考：**
- 迁移学习/微调的经验和理论依据见 Yosinski et al.：预训练视觉特征在新任务/新设置中常常优于随机特征 [Yosinski2014]。
- SE/TSE 同构 fc bottleneck 来源于 SE 模块的 squeeze/excitation 设计 [SENet]。

### 3.2 为什么不随机初始化 TSE 或从 Darknet 原始权重开始

**当前选择：** 不从随机权重训，不直接从 Darknet 原始 YOLOv2 训。

**原因：**
- 从 Darknet 原始 YOLOv2 开始，会把实验变量混在一起：既在训练 detector，又在训练 attention/TSE，无法清楚判断 TSE tile 化是否损害已收敛 SE detector。
- 从 v10.2 SE warm-start，可以让 backbone/head 初始状态接近已知强基线，主要观察 tile TSE 结构本身是否保持性能。
- 实际结果支持这个判断：v12 best AP50=0.4450，和 v10.2 best AP50≈0.4447 基本持平。

---

## 4. 数据集和输入设置

### 4.1 数据集

**配置：**

```yaml
dataset:
  root: /drive1/datasets/coco2017_yolo_ready2
  train_images: images/train2017
  train_labels: labels/train2017
  val_images: images/val2017
  val_labels: labels/val2017
  image_size: 416
  num_classes: 80
```

**原因：**
- 使用 COCO 2017 / 80 类设置，与原始 YOLOv2 COCO variant 和我们的 class names 对齐。
- COCO 是检测领域标准 benchmark，包含复杂场景、多类别、多实例和大量尺度变化，适合验证 detector 的泛化能力 [COCO]。

### 4.2 输入尺寸：416

**配置：**

```yaml
dataset:
  image_size: 416
```

**原因：**
- 416 是 YOLOv2 常用输入尺寸，对应最后 grid 为 `13 x 13`。
- 当前 TSE7xW 的结构契约依赖 layer22 feature 为 `13 x 13`，因此 416 输入是板端图对齐的核心条件。
- 如果改成 544 或 608，TSE tile 数和 feature map 尺寸会变化，需要重新审查 HLS/runtime 对 tile 的支持。

---

## 5. 数据增强策略

### 5.1 Multi-scale training：开启

**配置：**

```yaml
augment:
  multi_scale: true
  multi_scale_interval: 10
```

**原因：**
- YOLOv2 原论文使用 multi-scale training，使模型适应不同输入分辨率，从而提升尺度鲁棒性 [YOLOv2]。
- 我们保留 multi-scale 是为了延续 v10.2 的成功 recipe，并增强 detector 对尺度变化的适应能力。

**注意：**
- 虽然训练中 multi-scale 会临时改变输入尺寸，但最终导出/板端部署仍以 416 / 13x13 为主。
- 如果未来严格要求所有训练 step 都和 board 形状完全一致，可以关掉 multi-scale；但这样可能降低尺度泛化能力。

### 5.2 Mosaic / Mixup：关闭

**配置：**

```yaml
augment:
  mosaic_prob: 0.0
  mixup_prob: 0.0
```

**原因：**
- YOLOv2 原始训练 recipe 并不依赖 YOLOv4/YOLOv5 后来的 mosaic/mixup 增强。
- 我们之前实验发现，当前 YOLOv2-style loss 和 COCO fine-tuning 下，关闭强增强能让训练更接近 Darknet/reference 行为，减少不必要的分布偏移。
- 对 FPGA 部署模型而言，保持训练样本分布更接近真实图像，有助于评估导出后的行为。

**参考：**
- YOLOv2 原始增强重点是 multi-scale，而不是 mosaic/mixup [YOLOv2]。

---

## 6. 损失函数设置

当前损失实现为 YOLOv2-style detection loss：

```text
total = 5 * box_loss + 5 * obj_loss + 1 * noobj_loss + cls_loss
```

配置：

```yaml
loss:
  lambda_coord: 5.0
  lambda_obj: 5.0
  lambda_noobj: 1.0
  use_ciou: false
  label_smoothing: 0.0
  ignore_thresh: 0.5
```

### 6.1 `lambda_coord = 5.0`

**原因：**
- YOLO 系列中 box coordinate loss 通常需要更高权重，以避免 objectness/class loss 主导训练。
- 这与 Darknet/YOLO 的设计习惯一致，强调定位误差的重要性 [YOLOv2][DarknetRegion]。

### 6.2 `lambda_obj = 5.0`

**原因：**
- v10 早期失败的关键之一是正样本 objectness 权重不足，导致模型 confidence 学习偏弱。
- 把 obj 权重提升到 5.0 后，正样本 objectness 梯度更强，AP50 明显提升；这是 v10.1/v10.2 的关键修正。
- 对 YOLOv2 这种 dense anchor detector，objectness 是候选框是否进入后处理/NMS 的关键，因此正样本 objectness 不能太弱。

**参考：**
- YOLOv2 region layer 中 objectness/no-objectness 是独立的核心训练分量 [DarknetRegion]。

### 6.3 `lambda_noobj = 1.0`

**原因：**
- 旧版本曾使用 `lambda_noobj=0.5` 作为没有 ignore-threshold 时的 workaround；但引入 Darknet-style ignore 后，继续降低 noobj 权重会削弱 false positive 抑制。
- v10.1/v10.2 的经验表明：`ignore_thresh=0.5` + `lambda_obj=5` + `lambda_noobj=1` 是当前最稳定组合。

**参考：**
- Darknet region layer 会对与任意 GT 高 IoU 的预测忽略 no-objectness 惩罚，避免惩罚合理但非最佳 anchor 的预测 [DarknetRegion]。

### 6.4 `ignore_thresh = 0.5`

**原因：**
- Dense anchor detector 中，一个 GT 附近可能有多个 anchor/cell 预测出合理框。如果只给最佳 anchor 正样本，其余高 IoU 预测不应被强行当作 background 压低。
- Darknet YOLOv2 的 region layer 会在预测框与 GT 的 best IoU 超过阈值时，把 no-objectness delta 置零；我们复现该思想，避免错误压低高 IoU 候选框 [DarknetRegion]。
- 当前阈值 0.5 与我们 AP50 主指标一致，便于将训练中的“合理重叠”与评估标准对齐。

### 6.5 `use_ciou = false`

**原因：**
- 当前训练目标刻意回到 YOLOv2/Darknet 更接近的 MSE-style box regression，而不是引入后来的 CIoU/GIoU 系列。
- 这样可以减少额外变量，让比较聚焦在 SE/TSE 结构差异，而不是 loss family 差异。

**参考：**
- YOLOv2 原始训练使用的是早期 YOLO/region loss 风格，而不是后续 YOLOv4/YOLOv5 中常见的 IoU-family regression loss [YOLOv2][DarknetRegion]。

### 6.6 `label_smoothing = 0.0`

**原因：**
- 当前目标是复现/逼近 YOLOv2 reference 行为，并和 v10.2 保持一致。
- 关闭 label smoothing 可以避免 class target 被额外软化，减少一个可能影响 AP50 对比的变量。

---

## 7. 优化器和学习率策略

### 7.1 优化器：SGD + momentum

**配置：**

```yaml
train:
  optimizer: sgd
  momentum: 0.9
  weight_decay: 0.0005
```

**原因：**
- 目标检测传统 recipe 中 SGD + momentum 是强基线，尤其对于 CNN detector 和 COCO 训练较稳定。
- 我们早期 Adam/AdamW 版本没有突破；切回更接近 Darknet/reference 的 SGD recipe 后，配合正确 loss 权重取得明显提升。
- Momentum 能在 noisy mini-batch gradient 下提供更稳定的优化方向，经典深度学习训练中也反复验证其重要性 [Sutskever2013]。

### 7.2 三组学习率：backbone/head/TSE 同为 `1e-4`

**配置：**

```yaml
train:
  lr: 1.0e-04
  backbone_lr: 1.0e-04
  head_lr: 1.0e-04
  se_lr: 1.0e-04
```

**原因：**
- 因为从 v10.2 best checkpoint warm-start，模型已经接近收敛；此时不需要 v10.2 初始训练阶段的 `1e-3` 大学习率。
- TSE 是对 SE 的结构变体，fc 参数同形 remap 后只需小幅适配 tile pooling，因此统一使用较低 LR 更稳。
- 若使用大 LR，可能破坏已收敛 detector 的 backbone/head 表征。

**参考：**
- 迁移学习/微调通常使用较小学习率，以保留预训练特征并适应新结构或新任务 [Yosinski2014]。

### 7.3 学习率调度：multi-step decay

**配置：**

```yaml
train:
  scheduler: multistep
  lr_milestones: [25, 40]
  lr_gamma: 0.1
  warmup_epochs: 1
  epochs: 50
```

**实际 LR：**

```text
epoch 1-24: 1e-4
epoch 25-39: 1e-5
epoch 40+: 1e-6
```

**原因：**
- v12 不是从头训练，而是从 v10.2 best 进行结构微调；50 epoch 足够观察 TSE 是否保持性能。
- 前 25 epoch 给 TSE 适配时间，后续降低 LR 进行细调。
- Warmup 用于避免刚开始训练时梯度/BN/optimizer 状态变化过猛，尤其在多 GPU / effective batch 较大时有稳定作用 [Goyal2017]。

### 7.4 早停策略：best AP50 已在 epoch 6 饱和

**实际结果：**

```text
best epoch = 6
best AP50 = 0.4450
p50 = 0.3206
r50 = 0.5005
```

训练在 epoch 41 被手动停止，因为后续 AP50 没有超过 epoch 6。

**原因：**
- 从 v10.2 warm-start 后，模型初始性能已接近最优；训练的主要作用是让 TSE tile gate 轻微适配。
- epoch 6 达到 best 后，继续训练更多 epoch 只是在 AP50 0.43~0.44 之间波动，收益不明显。
- 对该类 warm-start architecture adaptation，最佳 checkpoint 不一定出现在最后 epoch，因此必须使用 `selection_metric=ap50` 保存 best。

---

## 8. Batch size、多卡训练和 DDP

### 8.1 训练卡数和 batch

**启动脚本：** `RUN_V12_LATEST_3GPU.sh`

```bash
export CUDA_VISIBLE_DEVICES=5,6,7
/drive1/venvs/yolo/bin/torchrun --standalone --nproc_per_node=3 \
  train_backbone_tse.py \
  --config configs/coco2017_backbone_tse7xw_v12_latest.yaml
```

**日志：**

```text
training: world_size=3 epochs=1..50 batch_per_gpu=32 effective_batch=96
```

**原因：**
- 使用 3 张空闲 RTX 3090（GPU 5/6/7）并行训练，不打扰已有 GPU4 上的服务/任务。
- PyTorch 官方文档建议 DDP 采用 one GPU per process 的方式，通常比单进程 DataParallel 更高效 [PyTorchDDP][PyTorchAMP]。
- effective batch = `32 * 3 = 96`，在显存和吞吐之间折中。

### 8.2 DistributedSampler

**实现：**
- `DistributedSampler(dataset, shuffle=True)`
- 每个 epoch 调 `train_sampler.set_epoch(epoch)`

**原因：**
- DDP 本身同步梯度，但不会自动切分数据；需要 DistributedSampler 保证每个 rank 看到不同数据 shard [PyTorchDDP]。
- 每个 epoch 设置 sampler epoch 可以让 shuffle 在各 rank 间一致且每轮变化。

---

## 9. 混合精度和梯度裁剪

### 9.1 Mixed precision：开启

**配置：**

```yaml
train:
  mixed_precision: true
```

**实现：**

```python
with torch.amp.autocast("cuda", enabled=True):
    ...
scaler = torch.amp.GradScaler("cuda", enabled=True)
```

**原因：**
- FP16/mixed precision 可降低显存占用并提升卷积/矩阵计算吞吐。
- 使用 GradScaler 可以缓解 FP16 梯度 underflow，保持训练稳定 [MixedPrecision][PyTorchAMP]。
- PyTorch AMP 文档推荐 autocast + GradScaler 组合；在 DDP one GPU per process 下可正常配合使用 [PyTorchAMP]。

### 9.2 Gradient clipping：`max_norm=10.0`

**配置：**

```yaml
train:
  grad_clip: 10.0
```

**原因：**
- object detection loss 包含 box/objectness/class 多项，且 multi-scale 输入会改变 grid 尺寸，梯度偶发波动较常见。
- 在 AMP 下，需要先 `scaler.unscale_(optimizer)` 再 clip，保证裁剪阈值作用在未缩放梯度上；这与 PyTorch AMP 文档建议一致 [PyTorchAMP]。
- `10.0` 是保守阈值，主要防止异常 batch 导致梯度爆炸，而不是强行限制正常更新。

---

## 10. EMA、checkpoint 和模型选择

### 10.1 EMA：`ema_decay=0.9999`

**配置：**

```yaml
train:
  ema_decay: 0.9999
```

**原因：**
- EMA 可以平滑训练过程中的参数噪声，常用于检测器训练中提升验证稳定性。
- 当前实现中 EMA 用于 rank0 的 validation/checkpoint 评估流程，减少单个 step 参数波动对 AP50 的影响。

### 10.2 Checkpoint 保存

**配置：**

```yaml
train:
  save_every: 5
  selection_metric: ap50
```

**保存文件：**

```text
best.pt
latest.pt
epoch_5.pt, epoch_10.pt, ..., epoch_40.pt
```

**原因：**
- 目标检测最终关心的是 AP，而不是训练 loss；因此使用 `ap50` 作为 best checkpoint 选择指标。
- `latest.pt` 用于恢复训练，`best.pt` 用于导出和对比。
- 每 5 epoch 存一个快照，方便回看和复现实验轨迹。

**参考：**
- COCO/AP 是检测任务标准评估方式；COCO 数据集/benchmark 使 object detection 评估标准化 [COCO]。

---

## 11. 推理/评估设置

**配置：**

```yaml
infer:
  conf_threshold: 0.25
  nms_threshold: 0.45
```

**原因：**
- `conf_threshold=0.25` 是 YOLO 系列常用推理阈值，保留足够候选框进入 NMS。
- `nms_threshold=0.45` 用于去除高度重叠重复框，符合 YOLOv2 常见后处理习惯。
- AP50 评估以 IoU=0.50 为核心指标，和当前训练中 `ignore_thresh=0.5` 形成一致语义。

---

## 12. 当前 V12 实验结果

训练启动后在 epoch 41 手动停止，原因是 epoch 6 已经达到饱和性能。

| 指标 | 数值 |
|---|---:|
| best epoch | 6 |
| best AP50 | 0.4450 |
| best p50 | 0.3206 |
| best r50 | 0.5005 |
| stop epoch | 41 |
| epoch 41 AP50 | 0.4397 |

**解释：**
- v12 best AP50=0.4450，与 v10.2 SE best≈0.4447 基本持平。
- 这说明显式 tile-by-tile TSE7xW 结构没有明显损失 SE 基线性能。
- v11 plain baseline≈0.4384，因此 attention/TSE 相对 plain YOLOv2 仍有小幅收益。

---

## 13. 我们当前推荐的标准训练 recipe

如果要复现当前 V12 结果，推荐固定如下：

```yaml
architecture: backbone_tse7xw

model:
  insert_tse_after: [22]
  tse_reduction: 16
  tse_tile_h: 7
  tse_tile_w: 0

train:
  init_from_darknet: false
  pretrained_ckpt: /home/binke/work/backbone_se_yolo/backbone_se_train_only_20260420/runs/backbone_se_yolov2_v10_2/best.pt
  optimizer: sgd
  momentum: 0.9
  scheduler: multistep
  lr_milestones: [25, 40]
  lr_gamma: 0.1
  warmup_epochs: 1
  epochs: 50
  batch_size: 32
  world_size: 3
  effective_batch: 96
  lr: 1.0e-04
  backbone_lr: 1.0e-04
  head_lr: 1.0e-04
  se_lr: 1.0e-04
  weight_decay: 0.0005
  mixed_precision: true
  ema_decay: 0.9999
  grad_clip: 10.0
  selection_metric: ap50

loss:
  lambda_coord: 5.0
  lambda_obj: 5.0
  lambda_noobj: 1.0
  ignore_thresh: 0.5
  use_ciou: false
  label_smoothing: 0.0

augment:
  mosaic_prob: 0.0
  mixup_prob: 0.0
  multi_scale: true
```

**核心原则：**
1. **结构必须和板端一致**：TSE after layer22, `tile_h=7`, `tile_w=0`。
2. **初始化必须从 v10.2 SE best warm-start**：这样比较的是 SE -> TSE 的结构差异。
3. **loss 必须使用 v10.2 修正 recipe**：`lambda_obj=5`, `lambda_noobj=1`, `ignore_thresh=0.5`。
4. **best 选择 AP50，不选 val_loss**：检测任务最终指标是 AP；当前实验中 val_loss 与 AP50 并不完全同步。
5. **epoch 不必盲目跑满**：warm-start adaptation 可能很早饱和；当前 v12 在 epoch 6 达到 best。

---

## 14. 参考文献与实现来源

- [YOLOv2] Joseph Redmon, Ali Farhadi. **YOLO9000: Better, Faster, Stronger**. CVPR 2017 / arXiv:1612.08242. https://arxiv.org/abs/1612.08242
- [SENet] Jie Hu, Li Shen, Gang Sun. **Squeeze-and-Excitation Networks**. CVPR 2018 / arXiv:1709.01507. https://arxiv.org/abs/1709.01507
- [COCO] Tsung-Yi Lin et al. **Microsoft COCO: Common Objects in Context**. ECCV 2014 / arXiv:1405.0312. https://arxiv.org/abs/1405.0312
- [DarknetRegion] Darknet YOLOv2 `region_layer.c`, including no-object ignore behavior when prediction/GT IoU exceeds threshold. https://raw.githubusercontent.com/pjreddie/darknet/master/src/region_layer.c
- [Yosinski2014] Jason Yosinski et al. **How transferable are features in deep neural networks?** NeurIPS 2014. https://arxiv.org/abs/1411.1792
- [Sutskever2013] Ilya Sutskever et al. **On the importance of initialization and momentum in deep learning**. ICML 2013. https://proceedings.mlr.press/v28/sutskever13.html
- [Goyal2017] Priya Goyal et al. **Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour**. arXiv:1706.02677. https://arxiv.org/abs/1706.02677
- [MixedPrecision] Paulius Micikevicius et al. **Mixed Precision Training**. ICLR 2018 / arXiv:1710.03740. https://arxiv.org/abs/1710.03740
- [PyTorchAMP] PyTorch documentation. **Automatic Mixed Precision examples**. https://docs.pytorch.org/docs/stable/notes/amp_examples.html
- [PyTorchDDP] PyTorch documentation. **DistributedDataParallel**. https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html

---

## 15. 本地文件索引

- V12 项目目录：`/home/binke/work/backbone_se_yolo/se-yolov2-tse7xw_v12_20260429`
- 主训练配置：`configs/coco2017_backbone_tse7xw_v12_latest.yaml`
- 启动脚本：`RUN_V12_LATEST_3GPU.sh`
- 模型结构：`se_yolov2/model_backbone_tse.py`
- 训练入口：`train_backbone_tse.py`
- 损失函数：`se_yolov2/loss.py`
- 训练日志：`runs/backbone_tse7xw_yolov2_v12_latest/train.log`
- 最佳权重：`runs/backbone_tse7xw_yolov2_v12_latest/best.pt`
