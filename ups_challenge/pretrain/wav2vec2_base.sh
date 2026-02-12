#!/bin/bash

#   - 95M params ≈ 1.5 GB VRAM with fp16
#   - Effective batch size = 8 × 4 = 32
#   - Each optimisation step ≈ 1.5-2 s
#   - 10 000 steps × ~1.7 s ≈ 4.7 hours
#   - NOTE: wav2vec2-base uses group norm (not layer norm), which is
#     suboptimal for pretraining but still functional.

python training/pretrain.py \
    --model_name_or_path facebook/wav2vec2-base \
    --output_dir ./output/pretrain-base \
    --batch_size 8 \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing \
    --fp16 \
    --learning_rate 5e-5 \
    --num_warmup_steps 500 \
    --max_train_steps 10000 \
    --max_duration_in_seconds 5.0 \
    --eval_steps 1000 \
    --saving_steps 2000 \
    --logging_steps 50 \
    --seed 42
