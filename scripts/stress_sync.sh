#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════
# Перенос стресс-прогона мак ↔ кластер. Ничего не считает — только rsync (модели на маке не нужны).
#
#   bash scripts/stress_sync.sh to   user@host [~/vk-job]   # код ветки + артефакты → кластер
#   bash scripts/stress_sync.sh from user@host [~/vk-job]   # результаты → мак
#   DRY=1 bash scripts/stress_sync.sh to user@host           # показать, что поедет, без копирования
#
# to:   код — РОВНО файлы ветки (git ls-files), без venv/кэшей/симлинков worktree;
#       артефакты вне git — явным списком, симлинки разыменовываются (-L):
#         vectorized_output/{faiss_text.index, faiss_photo_mean.index, places_metadata.csv, bm25_cache.pkl}
#         judge_files/judge_cache_goldcrit_llama_cot.jsonl, outputs_results/gold_queries.jsonl
#       Код на кластере станет кодом этой ветки (= main + «что + где» и стресс-набор).
# from: results/stress_runs/, judge_files/judge_stress_llama_cot_bytext.jsonl (+ .cot.jsonl),
#       results/problem_clusters.json, results/problem_clusters_numbers.md
# ═══════════════════════════════════════════════════════════════════════════
set -euo pipefail

DIR="${1:-}"; HOST="${2:-}"; REMOTE="${3:-vk-job}"   # путь на кластере относительно $HOME
[[ "$DIR" == "to" || "$DIR" == "from" ]] && [[ -n "$HOST" ]] || {
  echo "использование: bash scripts/stress_sync.sh to|from user@host [папка на кластере, по умолчанию vk-job]" >&2
  exit 2; }
# «user@host:/путь/» тоже принимаем: путь — родитель папки проекта (иначе rsync создаст «/путь/:vk-job»)
if [[ "$HOST" == *:* ]]; then
  P="${HOST#*:}"; HOST="${HOST%%:*}"
  [[ -n "$P" ]] && REMOTE="${P%/}/$REMOTE"
fi
[[ "$REMOTE" == /* ]] && CD="$REMOTE" || CD="~/$REMOTE"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
RS=(rsync -avP)
[[ "${DRY:-0}" == "1" ]] && RS+=(--dry-run)

if [[ "$DIR" == "to" ]]; then
  LIST="$(mktemp)"; trap 'rm -f "$LIST"' EXIT
  # ноутбуки (64 из 72 МБ) и заброшенный React-фронт кластеру не нужны
  git -C "$HERE" ls-files | grep -vE '^(notebookes|frontend-react)/|\.ipynb$' > "$LIST"
  echo "── код ветки: $(wc -l < "$LIST") файлов → $HOST:$REMOTE/"
  "${RS[@]}" --files-from="$LIST" "$HERE/" "$HOST:$REMOTE/"
  echo "── артефакты вне git"
  ART=(vectorized_output/faiss_text.index vectorized_output/faiss_photo_mean.index
       vectorized_output/places_metadata.csv vectorized_output/bm25_cache.pkl
       judge_files/judge_cache_goldcrit_llama_cot.jsonl outputs_results/gold_queries.jsonl)
  SRC=()
  for f in "${ART[@]}"; do
    [[ -s "$HERE/$f" ]] || { echo "[FATAL] нет $HERE/$f" >&2; exit 1; }
    SRC+=("$HERE/./$f")                       # «/./» — граница пути для --relative
  done
  "${RS[@]}" -L --relative "${SRC[@]}" "$HOST:$REMOTE/"
  echo "готово. На кластере: cd $CD && SMOKE=1 sbatch scripts/stress_a100.sbatch (пробный), затем sbatch scripts/stress_a100.sbatch"
else
  mkdir -p "$HERE/results/stress_runs" "$HERE/judge_files"
  "${RS[@]}" "$HOST:$REMOTE/results/stress_runs/" "$HERE/results/stress_runs/"
  "${RS[@]}" "$HOST:$REMOTE/judge_files/judge_stress_llama_cot_bytext.jsonl*" "$HERE/judge_files/"
  # по одному удалённому файлу на вызов: rsync 2.6.9 из macOS не принимает два «host:файл» подряд
  for f in problem_clusters.json problem_clusters_numbers.md; do
    "${RS[@]}" "$HOST:$REMOTE/results/$f" "$HERE/results/" \
      || echo "  [нет] results/$f на кластере — соберётся локально: python scripts/stress_report.py"
  done
  echo "готово: результаты в $HERE/results/ и $HERE/judge_files/"
fi
