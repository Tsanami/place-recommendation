#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════
# colab_pack.sh — пакет для демо на Colab, пока у репо нет удалённого адреса и хранилища DVC:
# два архива, которые кладутся в MyDrive/place-recommendation на Google Drive.
#   place-recommendation-code.tar.gz — код из КОММИТА (git archive HEAD) + CODE_VERSION.json (какой коммит);
#   service_data.tar.gz              — данные сервиса по списку tools/service_data.txt (~70 МБ).
# Незакоммиченные правки в архив кода НЕ попадают — скрипт предупреждает. Рецепт Colab —
# docs/methodology/reproducibility.md, раздел «Colab».
#
#   bash tools/colab_pack.sh ~/Documents/place-recommendation-colab
# ═══════════════════════════════════════════════════════════════════════════
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:?папка назначения: bash tools/colab_pack.sh ~/Documents/place-recommendation-colab}"
CODE=place-recommendation-code.tar.gz
DATA=service_data.tar.gz
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
for f in "$CODE" "$DATA"; do
  if [[ -e "$OUT/$f" ]]; then echo "уже есть $OUT/$f — удали его или выбери другую папку" >&2; exit 1; fi
done
if [[ -n "$(git -C "$HERE" status --porcelain)" ]]; then
  echo "⚠ в рабочей копии есть незакоммиченные правки — в архив кода попадёт только коммит $(git -C "$HERE" rev-parse --short HEAD)"
fi

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
python3 - "$HERE" > "$TMP/CODE_VERSION.json" <<'PY'
import datetime, hashlib, json, subprocess, sys
root = sys.argv[1]
git = lambda *a: subprocess.run(["git", "-C", root, *a], capture_output=True, text=True, check=True).stdout
print(json.dumps({
    "git_commit": git("rev-parse", "HEAD").strip(),
    "git_dirty": False,                         # архив — ровно коммит, без правок рабочей копии
    "diff_sha256": hashlib.sha256(b"").hexdigest(),
    "untracked": [],
    "synced_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "source": "git archive HEAD → Google Drive → Colab (tools/colab_pack.sh)",
}, ensure_ascii=False, indent=1))
PY
git -C "$HERE" archive --format=tar.gz --prefix=place-recommendation/ --add-file="$TMP/CODE_VERSION.json" \
    -o "$OUT/$CODE" HEAD

# данные: пути от корня репо; без служебных файлов macOS (._*), иначе они всплывут в Colab
TAR_OPTS=()
if tar --version 2>/dev/null | grep -q bsdtar; then TAR_OPTS=(--no-mac-metadata); fi
( cd "$HERE" && COPYFILE_DISABLE=1 tar ${TAR_OPTS[@]+"${TAR_OPTS[@]}"} -czf "$OUT/$DATA" $(grep -v '^#' tools/service_data.txt) )

echo "── готово: $OUT"
ls -lh "$OUT/$CODE" "$OUT/$DATA"
echo "дальше: оба файла → MyDrive/place-recommendation; ячейки Colab — docs/methodology/reproducibility.md"
