#!/usr/bin/env bash
# Шаг 2 — дообучение bge-reranker-v2-m3 на 8×H100.
# Запуск:  bash scripts/02_train_reranker.sh [train_data.jsonl] [output_dir]
set -euo pipefail

TRAIN_DATA="${1:-train_data.jsonl}"
OUTPUT_DIR="${2:-./bge-reranker-ft}"
MODEL="${MODEL:-BAAI/bge-reranker-v2-m3}"
NGPU="${NGPU:-8}"

echo "Обучение: $MODEL  ←  $TRAIN_DATA  →  $OUTPUT_DIR  ($NGPU GPU)"

torchrun --nproc_per_node "$NGPU" \
  -m FlagEmbedding.finetune.reranker.encoder_only.base \
  --model_name_or_path "$MODEL" \
  --train_data "$TRAIN_DATA" \
  --cache_path ./cache/data \
  --output_dir "$OUTPUT_DIR" \
  --learning_rate 6e-5 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 4 \
  --train_group_size 8 \
  --query_max_len 128 \
  --passage_max_len 512 \
  --pad_to_multiple_of 8 \
  --bf16 \
  --dataloader_drop_last True \
  --logging_steps 20 \
  --save_steps 500 \
  --warmup_ratio 0.1 \
  --gradient_checkpointing \
  --overwrite_output_dir

echo "✅ Готово: $OUTPUT_DIR"
