#!/usr/bin/env bash
# Шаг 4Б (план Б) — дообучение энкодера bge-m3 через FlagEmbedding.
# Альтернатива jina-clip-v2, когда ST-обучение jina упёрлось в dependency hell.
# Тот же тулинг, что шаг 2 (реранкер): без кастомной CLIP-возни, чистый DDP.
#
# Данные — тот же train_data_clean.jsonl {query, pos, neg}.
# Запуск:  bash pipelines/training/encoder/04b_train_encoder_bge.sh [train_data_clean.jsonl] [output_dir]
set -euo pipefail

TRAIN_DATA="${1:-artifacts/training/reranker/v1/train_data_clean.jsonl}"
OUTPUT_DIR="${2:-./bge-m3-ft}"
MODEL="${MODEL:-BAAI/bge-m3}"
NGPU="${NGPU:-8}"

echo "Дообучение энкодера: $MODEL  ←  $TRAIN_DATA  →  $OUTPUT_DIR  ($NGPU GPU)"

torchrun --nproc_per_node "$NGPU" \
  -m FlagEmbedding.finetune.embedder.encoder_only.m3 \
  --model_name_or_path "$MODEL" \
  --train_data "$TRAIN_DATA" \
  --cache_path ./cache/data \
  --output_dir "$OUTPUT_DIR" \
  --learning_rate 1e-5 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 4 \
  --train_group_size 8 \
  --query_max_len 128 \
  --passage_max_len 512 \
  --pad_to_multiple_of 8 \
  --normalize_embeddings True \
  --temperature 0.02 \
  --sentence_pooling_method cls \
  --bf16 \
  --dataloader_drop_last True \
  --logging_steps 20 \
  --save_steps 500 \
  --warmup_ratio 0.1 \
  --overwrite_output_dir

echo "✅ Готово: $OUTPUT_DIR"
echo "Дальше: переиндексация — но для bge-m3 нужен свой энкодер в reindex (не jina)."
