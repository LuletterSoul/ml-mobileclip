#!/bin/bash
# =============================================================================
# FastViTHD-Opt Stage 0: CLIP pre-training with KD from original FastViTHD
#
# Route B: Surgery replacement + finetune on 20% DataCompDR-1B
# Teacher: frozen MobileCLIP2-S3 (fastvit_mci3, i.e. original FastViTHD)
# Student: FastViTHD-Opt (fastvithd_opt, PoolMixer + LWA)
#
# Expected: ~3 days on 8× A100
# =============================================================================

num_gpus=8
num_nodes=1
global_batch_size=$((2**13))  # 8192
# 20% of DataCompDR-1B ≈ 13B seen samples (at 200 epochs × 65k shards)
num_seen_samples=$((40*1000*global_batch_size))
exp_name="fastvithd_opt_stage0_kd_$(date +%Y-%m-%d_%H-%M-%S)"
num_checkpoints=20
# 20% of DataCompDR-1B shards (first ~13k of 65k)
data="DataCompDR-1B/{00..12}/{00000000..00000999}.tar"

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
    --resume latest \
    --grad-clip-norm 1.0 \
    --imagenet-val "./imagenet_validation" \
    --zeroshot-frequency 1 \
    --report-to wandb \
    --wandb-project-name fastvlm-opt \
    --dataset-reinforcement \
    --dataset-reinforcement-config configs/datacompdr1b.json \
    --distill-logit-scale 100 \
    --distill-loss-weights 0.25 0.75 \
    --distill-teacher-dimension 768 768 \
    --distill-average-after-softmax \
    --distill-model "hf-hub:apple/MobileCLIP-S3,hf-hub:apple/MobileCLIP-S3" \
    --distill-pretrained "N/A,N/A"
    # -----------------------------------------------------------------------
    # Notes:
    #   --distill-model uses original FastViTHD (MobileCLIP-S3) as KD teacher
    #   --distill-loss-weights 0.25 0.75 = 25% CLIP loss + 75% KD loss
    #
    # For feature-level KD (Section 5 Route B enhancement), add:
    #   loss_kd = F.mse_loss(
    #       F.normalize(student_feat, dim=-1),
    #       F.normalize(teacher_feat.detach(), dim=-1))
    #   loss = loss_clip + 0.5 * loss_kd
    # This requires patching OpenCLIP's training loop (not included here).
    # -----------------------------------------------------------------------
