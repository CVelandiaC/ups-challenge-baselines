#!/bin/bash

#   - 300M params ≈ 4-5 GB VRAM with fp16 + gradient checkpointing
#   - Effective batch size = 4 × 8 = 32
#   - Each optimisation step ≈ 10-12 s (network-I/O bound)
#   - 1 500 steps × ~11 s ≈ 4.6 hours
#   - Eval every 300 steps (~55 min), checkpoint every 500 steps
#   - Cosine scheduler decays LR smoothly over the run
#   - XLS-R uses stable layer norm


python3 ups_challenge/pretrain/pretrain.py \
    --model_name_or_path facebook/wav2vec2-xls-r-300m \
    --output_dir ./output/pretrain-xls-r-300m \
    --batch_size 4 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing \
    --fp16 \
    --learning_rate 5e-5 \
    --weight_decay 0.01 \
    --lr_scheduler_type cosine \
    --num_warmup_steps 200 \
    --max_train_steps 1500 \
    --max_duration_in_seconds 5.0 \
    --max_eval_samples 200 \
    --eval_steps 300 \
    --saving_steps 500 \
    --logging_steps 10 \
    --seed 42