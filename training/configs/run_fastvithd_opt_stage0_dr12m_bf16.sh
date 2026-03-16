#!/bin/bash
# =============================================================================
# FastViTHD-Opt Stage 0: CLIP pre-training with KD (DataCompDR-12M-BFloat16)
#
# Route B: Surgery replacement + finetune on DataCompDR-12M-BFloat16
# Teacher: frozen MobileCLIP2-S3 (fastvit_mci3, i.e. original FastViTHD)
# Student: FastViTHD-Opt (fastvithd_opt, PoolMixer + LWA)
#
# DataCompDR-12M-BFloat16 vs 12M:
#   - 相同的 12M 样本，DR embedding 用 BFloat16 存储，体积约减半
#   - 精度损失可忽略，适合磁盘空间有限或快速消融实验
#
# Expected: ~6–8h on 8× A100 (single node)
# =============================================================================

num_gpus=8
num_nodes=1
global_batch_size=8192
# DataCompDR-12M: 30 epochs × 12M ≈ 360M seen samples
num_seen_samples=$((30*1000*global_batch_size))
exp_name="fastvithd_opt_stage0_dr12m_bf16_$(date +%Y-%m-%d_%H-%M-%S)"
num_checkpoints=20  # checkpoint every ~18M samples
# DataCompDR-12M-BFloat16: 1024 shards
data="DataCompDR-12M-BFloat16/shards/{00000000..00001023}.tar"

torchrun --nproc_per_node $num_gpus --nnodes $num_nodes --node_rank ${ROLE_RANK:-0} \
    --max_restarts=0 \
    --rdzv_backend c10d \
    --rdzv_endpoint "${MASTER_ADDR:-localhost}:${MASTER_PORT:-29500}" \
    --rdzv_conf "timeout=3000,read_timeout=10000" \
    -m src.open_clip_train.main \
    --save-frequency 1 \
    --ddp-static-graph \
    --local-loss \
    --gather-with-grad \
    --grad-checkpointing \
    --train-data "$data" \
    --train-num-samples $((num_seen_samples / num_checkpoints)) \
    --warmup 1000 \
    --dataset-type webdataset \
    --precision amp \
    --workers 4 \
    --model FastViTHD-Opt \
    --batch-size $((global_batch_size / num_nodes / num_gpus)) \
    --epochs $num_checkpoints \
    --lr 1.e-3 \
    --name $exp_name \
    --seed 0 \
    --accum-freq 1 \
    --log-every-n-steps 20 \
    --beta2 0.95 \
    --wd 0.2 \
    --dataset-resampled \
    --save-most-recent \
    --resume latest \
    --grad-clip-norm 1.0 \
    --imagenet-val "./imagenet_validation" \
    --zeroshot-frequency 1 \
    --report-to wandb \
    --wandb-project-name fastvlm-opt \
    --dataset-reinforcement \
    --dataset-reinforcement-config configs/datacompdr12m.json \
    --distill-logit-scale 100 \
    --distill-loss-weights 0.25 0.75 \
    --distill-teacher-dimension 768 768 \
    --distill-average-after-softmax \
    --distill-model "hf-hub:apple/MobileCLIP-S3,hf-hub:apple/MobileCLIP-S3" \
    --distill-pretrained "N/A,N/A"
