#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════
# Перенос мак ↔ кластер. Ничего не считает — только rsync (модели на маке не нужны).
#
#   bash tools/cluster_sync.sh to   user@host [place-recommendation]   # код + нужные данные → кластер
#   bash tools/cluster_sync.sh from user@host [place-recommendation]   # прогоны (artifacts/evaluation/runs) → мак
#   DRY=1 bash tools/cluster_sync.sh to user@host                       # показать, что поедет, без копирования
#
# to:   код — РОВНО файлы репозитория (git ls-files) без ноутбуков, + CODE_VERSION.json (коммит, флаг правок,
#       хеш diff): на кластере нет .git, по нему штамп эксперимента узнаёт версию кода.
#       Данные под DVC — явным списком DATA ниже, пока не настроено хранилище DVC (тогда на кластере: dvc pull).
#       Симлинки разыменовываются (-L).
# from: artifacts/evaluation/runs/ (выходы прогонов по EXP_ID) и кэш стресс-судьи (он дописывается прогонами).
# ═══════════════════════════════════════════════════════════════════════════
set -euo pipefail

DIR="${1:-}"; HOST="${2:-}"; REMOTE="${3:-place-recommendation}"   # путь на кластере относительно $HOME
[[ "$DIR" == "to" || "$DIR" == "from" ]] && [[ -n "$HOST" ]] || {
  echo "использование: bash tools/cluster_sync.sh to|from user@host [папка на кластере, по умолчанию place-recommendation]" >&2
  exit 2; }
# «user@host:/путь/» тоже принимаем: путь — родитель папки проекта (иначе rsync создаст «/путь/:папка»)
if [[ "$HOST" == *:* ]]; then
  P="${HOST#*:}"; HOST="${HOST%%:*}"
  [[ -n "$P" ]] && REMOTE="${P%/}/$REMOTE"
fi
[[ "$REMOTE" == /* ]] && CD="$REMOTE" || CD="~/$REMOTE"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
RS=(rsync -avP)
[[ "${DRY:-0}" == "1" ]] && RS+=(--dry-run)

# данные под DVC: то, без чего не поднимается сервис (tools/service_data.txt — тот же список для dvc pull),
# плюс входы gold-оценки и стресс-набора
DATA=($(grep -v "^#" "$HERE/tools/service_data.txt") data/gold/gold_set/gold_pool_full100.jsonl
      data/gold/stress/stress_queries.jsonl)

if [[ "$DIR" == "to" ]]; then
  TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
  git -C "$HERE" ls-files | grep -vE '\.ipynb$' > "$TMP/files"
  python3 - "$HERE" > "$TMP/CODE_VERSION.json" <<'PY'
import datetime, hashlib, json, subprocess, sys
root = sys.argv[1]
git = lambda *a: subprocess.run(["git", "-C", root, *a], capture_output=True, text=True).stdout
diff = git("diff", "HEAD", "--binary")
print(json.dumps({
    "git_commit": git("rev-parse", "HEAD").strip(),
    "git_dirty": bool(git("status", "--porcelain").strip()),
    "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
    "untracked": git("ls-files", "--others", "--exclude-standard").splitlines(),
    "synced_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
}, ensure_ascii=False, indent=1))
PY
  echo "── код: $(wc -l < "$TMP/files") файлов → $HOST:$REMOTE/ ($(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["git_commit"][:10], "dirty" if d["git_dirty"] else "clean")' "$TMP/CODE_VERSION.json"))"
  "${RS[@]}" --files-from="$TMP/files" "$HERE/" "$HOST:$REMOTE/"
  "${RS[@]}" "$TMP/CODE_VERSION.json" "$HOST:$REMOTE/CODE_VERSION.json"
  echo "── данные под DVC (пока нет хранилища DVC — rsync явным списком)"
  SRC=()
  for f in "${DATA[@]}"; do
    [[ -s "$HERE/$f" ]] || { echo "[FATAL] нет $HERE/$f (dvc pull?)" >&2; exit 1; }
    SRC+=("$HERE/./$f")                       # «/./» — граница пути для --relative
  done
  "${RS[@]}" -L --relative "${SRC[@]}" "$HOST:$REMOTE/"
  echo "готово. На кластере: cd $CD && SMOKE=1 sbatch pipelines/evaluation/stress/stress_a100.sbatch (пробный)"
else
  mkdir -p "$HERE/artifacts/evaluation/runs" "$HERE/artifacts/evaluation/judge/stress/labels"
  "${RS[@]}" "$HOST:$REMOTE/artifacts/evaluation/runs/" "$HERE/artifacts/evaluation/runs/"
  # по одному удалённому файлу на вызов: rsync 2.6.9 из macOS не принимает два «host:файл» подряд
  for f in llama-3.3-70b-awq_cot.bytext.jsonl llama-3.3-70b-awq_cot.reasoning.jsonl; do
    "${RS[@]}" "$HOST:$REMOTE/artifacts/evaluation/judge/stress/labels/$f" "$HERE/artifacts/evaluation/judge/stress/labels/" \
      || echo "  [нет] $f на кластере"
  done
  echo "готово: прогоны в $HERE/artifacts/evaluation/runs/ — дальше python -m tools.experiments finalize --id <EXP>"
fi
