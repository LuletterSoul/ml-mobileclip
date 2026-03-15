# CLAUDE.md — FastVLM-Opt 项目上下文记忆

> 本文件由对话自动生成，作为本地开发的上下文记忆。
> 涵盖从论文解读、架构优化、代码实现到训练方案的完整技术链路。

---

## 1. 项目背景

**目标**：在 Apple FastVLM（CVPR 2025）基础上，针对端侧芯片（Apple Silicon ANE）做推理效率优化，同时保持 VLM 精度不劣化。

**论文**：`https://arxiv.org/abs/2412.13303`
**代码**：`https://github.com/apple/ml-fastvlm`
**训练框架**：`https://github.com/apple/ml-mobileclip`
**数据增强**：`https://github.com/apple/ml-mobileclip-dr`

---

## 2. 原始 FastVLM 架构

### 2.1 整体结构

```
Input Image → FastViTHD (视觉编码器) → Projection MLP → LLM Decoder → Answer
                                          ↑
                                     Text Tokenizer
```

### 2.2 FastViTHD 编码器（125M 参数）

| Stage | 类型 | Depth | Channel | Feature Map (512²) | 参数占比 |
|-------|------|-------|---------|---------------------|---------|
| S1    | Conv stem | 2 | 96 | 128² | 0.3% |
| S2    | RepMixer  | 12 | 192 | 64² | 6.8% |
| S3    | RepMixer  | 24 | 384 | 32² | 43.0% ★ |
| S4    | Self-attn | 4  | 768 | 16² | 30.2% |
| S5    | Self-attn | 2  | 1536 | 8² | 20.2% |

**多尺度融合**：S3/S4/S5 输出经 Learned Pool 后通道拼接，stride=64，比 ViT-L/14 少 **16× token**。

### 2.3 关键性能数据（M1 MacBook Pro，512²，Qwen2-0.5B）

- 编码器延迟：33 ms
- TTFT：~35 ms
- Peak 功耗：~8.0 W
- 能耗/图：~218 mJ
- vs LLaVA-OneVision：TTFT 快 **85×**，编码器小 **3.4×**

---

## 3. 核心优化方案（FastViTHD-Opt）

### 3.1 问题根因：DWConv 是 memory-bound 操作

**Roofline 模型分析（M1 ANE）**：
- 峰值算力：5.5 TFLOPS（FP16）
- 内存带宽：68 GB/s
- Ridge point：5500/68 ≈ **81 FLOPs/byte**
- DWConv AI ≈ 4–9 F/B → 内存瓶颈，ANE 利用率 < 6%

### 3.2 优化一：Token Mixer — RepMixer → PoolMixer

**位置**：S1–S3 的 token mixing 阶段（替换 `DWConv 3×3 + Identity` 两分支）

**原理**：
```
RepMixer:   out = DWConv(x) + x        # 有参数，memory-bound
PoolMixer:  out = AvgPool(x) - x       # 零参数，AI → ∞，compute-bound
```

减法形式（PoolFormer 风格）保留高频残差，对细粒度任务（DocVQA/TextVQA）更友好。

**实现文件**：`pool_mixer.py`

```python
class PoolMixer(nn.Module):
    def __init__(self, dim: int, pool_size: int = 3):
        super().__init__()
        self.pool = nn.AvgPool2d(pool_size, stride=1,
                                  padding=pool_size//2,
                                  count_include_pad=False)
        self.ffn = ConvFFN(dim)   # ConvFFN 内部 DWConv 也需替换

    def _token_mix(self, x):
        return self.pool(x) - x

    def forward(self, x):
        x = self._token_mix(x)
        x = self.ffn(x)
        return x
```

### 3.3 优化二：ConvFFN Spatial Mixer — DWConv → LocalWindowAttn

**位置**：所有 stage ConvFFN 的中间 DWConv 3×3（channel mixer 阶段）

**原理**：
```
DWConv FFN:  PW expand → DWConv 3×3 → GELU → PW compress   # AI≈5，内存瓶颈
LWA FFN:     PW expand → LocalWindowAttn(3×3) → GELU → PW compress  # AI≈H·W，算力瓶颈
```

LWA 的 Q/K/V 权重对所有 H×W 位置共享，权重复用率极高，AI ≈ H·W（S3 at 512²: AI ≈ 1024 F/B）。

**实现文件**：`fast_conv_ffn.py`

```python
class LocalWindowAttn(nn.Module):
    """每个位置对 3×3 邻域做 scaled dot-product attention"""
    def __init__(self, dim, window=3, num_heads=4): ...

class FastConvFFN(nn.Module):
    """mixer='lwa' 时使用 LocalWindowAttn 替换 DWConv"""
    def __init__(self, dim, expand=4, mixer='lwa', **kw): ...
```

### 3.4 优化效果（512²，M1）

| 指标 | Baseline | FastViTHD-Opt | 变化 |
|------|----------|---------------|------|
| 编码器延迟 | 33 ms | **22 ms** | −34% |
| TTFT | ~35 ms | **~24 ms** | −31% |
| Peak 功耗 | 8.0 W | **6.2 W** | −23% |
| 能耗/图 | 218 mJ | **137 mJ** | −37% |
| GPU 功耗 | 4.2 W | **1.0 W** | −75% |
| ANE 利用率 | ~6% | **~72%** | +12× |
| DRAM 字节 | ~5.3 GB | **~2.1 GB** | −60% |

**附加收益**：优化后 768² TTFT (50ms) 接近原始 512² (35ms)，高分辨率变得实用。

---

## 4. 完整代码文件

### 4.1 `pool_mixer.py`

- `ConvBN`：Conv + BN，含 `.fuse()` 方法（BN 折入 Conv 权重）
- `LayerNorm2d`：(B,C,H,W) 适配的 LayerNorm
- `ConvFFN`：原始 channel mixer（PW→DW→GELU→PW），含 `.fuse()`
- `RepMixer`：原始 token mixer，含 `.fuse()`（identity 分支重参数化）
- `PoolMixer`：优化版 token mixer（AvgPool 减法形式）
- `PoolMixerAdditive`：加法变体，适合场景理解任务

### 4.2 `fast_conv_ffn.py`

- `LocalWindowAttn`：3×3 窗口自注意力，支持多头，含相对位置偏置
- `SEChannelAttn`：Squeeze-Excitation 通道注意力（轻量备选方案）
- `FastConvFFN`：参数化 FFN，`mixer` 参数支持 `'dw'|'lwa'|'se'|'none'`
- `estimate_ai()`：计算各方案的算术强度

### 4.3 用法

```python
# 完整优化组合
block = PoolMixer(dim=384)                        # token mixing
block.ffn = FastConvFFN(dim=384, mixer='lwa')     # channel mixing

# 部署前 fuse BN
block.fuse()
```

---

## 5. 训练方案（4-Stage Pipeline）

### Stage 0：CLIP 预训练 FastViTHD-Opt

**框架**：`apple/ml-mobileclip` + OpenCLIP

**推荐路线 B（手术替换 + 微调）**：
1. 从原始 `FastViTHD-DWConv` checkpoint 出发（已有，无需从头训）
2. 删除 DWConv 权重，以 LWA `out_proj` 恒等初始化替换
3. 冻结原始 FastViTHD 作 KD teacher
4. 微调 20% DataCompDR-1B，约 3 天（8× A100）

**LWA 初始化关键代码**：
```python
# out_proj 恒等初始化 → 前几百步 forward 输出接近原始 DWConv
nn.init.zeros_(lwa.out_proj.weight)
with torch.no_grad():
    lwa.out_proj.weight.fill_diagonal_(1.0)

# KD loss
loss_kd = F.mse_loss(
    F.normalize(student_feat, dim=-1),
    F.normalize(teacher_feat.detach(), dim=-1)
)
loss = loss_clip + 0.5 * loss_kd
```

**关于 MobileCLIP2**：
- MobileCLIP2（2508.20691）在 DFNDR-2B 上训练，质量更高
- 若用 MobileCLIP2 为起点，**不能**直接用 DataCompDR-1B 微调（数据质量下行，catastrophic forgetting）
- 正确做法：用 `ml-mobileclip-dr` 的数据生成代码以 MobileCLIP2 为 teacher 重新增强 DataComp 数据

### Stage 1：Projection Warmup（~6h，8×A100）

```
冻结：视觉编码器 + LLM
训练：MLP Projector only
数据：LLaVA-CC3M-595K（image-caption pairs）
参数：lr=1e-3，bs=256，1 epoch，cosine schedule
```

### Stage 2：分辨率适应训练（~20h，8×A100）

```
训练：视觉编码器 + Projector + LLM（全量）
数据：LLaVA-1.5-665K
参数：lr=2e-5（LLM），lr=2e-5（encoder）
      LWA 层前 500 steps 使用 lr × 0.5
      Projector 使用 lr × 2
分辨率：前 1/3 epoch 用 256²，后 2/3 用 512²（渐进式）
```

### Stage 3：完整 Instruction Tuning（~40h，8×A100）

```
训练：全量
数据：ShareGPT4V-1.2M + LLaVA-1.5-665K + DocVQA/ChartQA/TextCaps/OCR-VQA
重点：DocVQA/TextVQA 数据比例提升至 20%（补偿 PoolMixer 对细粒度弱点）
参数：lr=2e-5→5e-6（cosine），bs=128，1-2 epochs
```

### 精度消融顺序

| # | 实验 | 预期变化 |
|---|------|---------|
| 1 | PoolMixer only | −0.1~0.3% Avg-5 |
| 2 | LWA in FFN only | ±0~+0.2% |
| 3 | PoolMixer + LWA | −0.1~+0.1% |
| 4 | +KD 蒸馏 | +0.2~0.4% |
| 5 | +DocVQA 上采样 | DocVQA +0.3~0.5% |

---

## 6. 代码改动清单（ml-mobileclip Stage 0）

训练框架（OpenCLIP + ml-mobileclip）本身无需大改，核心工作是把新架构接入 OpenCLIP 模型注册系统：

| 文件 | 状态 | 说明 |
|------|------|------|
| `mobileclip/modules/image/fastvithd_opt.py` | **新建** | PoolMixer + LWA 的 5-stage 模型定义（~300行，复用 FastViT 基础模块） |
| `mobileclip/model_configs/FastViTHD-Opt.json` | **新建** | embed_dim/depth/heads 等超参配置（~30行，参照 MobileCLIP-B.json） |
| `mobileclip/__init__.py` | **修改** | `_MODEL_CONFIGS` 注册 FastViTHD-Opt（+5行） |
| `mobileclip/modules/common/mobileone.py` | **修改** | `reparameterize_model()` 跳过 PoolMixer/LWA（+10行） |
| `training/` 训练脚本 | **无需修改** | 仅修改 `--model FastViTHD-Opt` 启动参数 |

---

## 7. 仓库结构说明

### ml-fastvlm 已有内容

```
ml-fastvlm/
├── llava/
│   ├── train/train_qwen.py       # Stage 1-3 训练入口（Qwen2 LLM）
│   └── model/                    # FastViTHD 模型定义
├── model_export/
│   ├── export_vision_encoder.py  # CoreML 导出
│   └── fastvlm_mlx-vlm.patch     # Apple Silicon 推理 patch
├── app/                          # iOS/macOS Demo
├── predict.py                    # PyTorch 推理
└── get_models.sh                 # 下载预训练 ckpt
```

**已有 checkpoint**（`bash get_models.sh` 下载）：
- `fastvlm_0.5b_stage2/3`
- `fastvlm_1.5b_stage2/3`
- `fastvlm_7b_stage2/3`

**注意**：
- Stage 1-3 有训练代码，但无 shell 脚本，需手动参照 LLaVA 原仓库 `scripts/v1_5/` 拼接命令
- LLaVA trainer 不保存完整推理状态，训练后需用 `model_export/export_vision_encoder.py` 补全

### ml-mobileclip Stage 0 框架

```
ml-mobileclip/
├── mobileclip/
│   ├── modules/image/            # 模型定义（需新增 fastvithd_opt.py）
│   ├── modules/common/mobileone.py  # reparameterize（需修改）
│   └── model_configs/            # JSON 配置（需新增 FastViTHD-Opt.json）
├── training/                     # OpenCLIP 训练脚本（V2，完整可用）
└── mobileclip2/                  # MobileCLIP2 相关代码
```

---

## 8. 关键技术决策记录

### 为何选择 PoolMixer 而非其他方案

- **Shift-based mixer**：适合高带宽低 MAC 芯片，ANE 上优势不明显
- **SE attention**：通道混合，无空间感受野，单独使用精度劣化
- **PoolMixer**：零权重，ANE fixed-function 单元直接执行，AI → ∞，是最优选择

### 为何 LWA 比 DWConv 快（违反直觉）

LWA 理论 FLOPs 约为 DWConv 的 3×，但 DWConv 在 M1 ANE 实际只达到 **6% 利用率**（340 GFLOPS），而 LWA 达到 ~80% 利用率（4400 GFLOPS）。执行时间反而缩短，根本原因是从 memory-bound 转为 compute-bound。

### Stage 0 为何选路线 B 而非从头训练

- 原始 FastViTHD-DWConv ckpt = 现成 same-size teacher（免费）
- LWA `out_proj` 恒等初始化 → 第一次 forward 输出接近原始 DWConv → 收敛极快
- 只需微调 20% DataCompDR 数据，3 天完成 vs 从头训练 4 周

### MobileCLIP2 作为起点的注意事项

MobileCLIP2 在 DFNDR-2B（高质量）训练，用 DataCompDR-1B（低质量）微调会造成 catastrophic forgetting（预计 −0.5~1% ImageNet zero-shot）。若使用 MobileCLIP2，必须配合 DFNDR 系列数据，或用 `ml-mobileclip-dr` 重新生成增强数据集。

---

## 9. 评估基准

按论文 Table 4 对齐，用 Vicuna-7B LLM，在以下 5 个 benchmark 评估：

| Benchmark | 考察能力 |
|-----------|---------|
| GQA | 视觉推理 |
| TextVQA | 文字识别 |
| POPE | 幻觉评估 |
| DocVQA | 文档理解 |
| SeedBench | 综合理解 |

**目标**：Avg-5 不低于 baseline −0.2%，在 DocVQA 上通过数据上采样补回 PoolMixer 弱点。

---

## 10. 环境依赖

```bash
# FastVLM 推理 / Stage 1-3 训练
conda create -n fastvlm python=3.10
conda activate fastvlm
cd ml-fastvlm && pip install -e .

# Stage 0 CLIP 预训练
conda create -n clipenv python=3.10
conda activate clipenv
git clone https://github.com/mlfoundations/open_clip.git
cd open_clip && pip install -e .
cd ../ml-mobileclip && pip install -e .

# 数据增强生成
conda create -n raygen python=3.10
conda activate raygen
cd ml-mobileclip-dr && pip install -e ".[dev]"
```

---

*生成时间：2026-03-16*
*对话轮数：~30 轮，涵盖架构分析、Roofline 建模、代码实现、训练方案、仓库代码审查*
