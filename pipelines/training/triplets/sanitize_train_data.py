"""
Санитайзер обучающих данных реранкера
======================================
Чинит проблемы, найденные в EDA:
  1. Коллизии по названию: neg с тем же title, что pos (сетевые места,
     дубли «Смотровая площадка») — убираем такие neg. Если негативов
     осталось <2, запись выкидываем целиком.
  2. Нерусские/мусорные запросы (иероглифы, латиница-каша) — удаляем.
  3. Длина запроса вне [2..10] слов — удаляем (1-словные неинформативны,
     слишком длинные не похожи на реальные).

Запуск:
    python sanitize_train_data.py --input train_data.jsonl --output train_data_clean.jsonl
"""
import re
import json
import argparse
import logging
from place_search.core.paths import REPO_ROOT

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

_title_re = re.compile(r"Название:\s*([^\n]+)")
_cjk_re = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]")          # китайский/японский
_cyr_re = re.compile(r"[а-яё]", re.IGNORECASE)


def get_title(doc):
    m = _title_re.search(doc or "")
    return m.group(1).strip().lower() if m else None


def is_russian_query(q, min_cyr_ratio=0.5):
    """True, если запрос преимущественно русский и без иероглифов."""
    if _cjk_re.search(q):
        return False
    letters = [c for c in q if c.isalpha()]
    if not letters:
        return False
    cyr = sum(1 for c in letters if _cyr_re.match(c))
    return cyr / len(letters) >= min_cyr_ratio


def sanitize(records, min_words=2, max_words=10, min_neg=2):
    out = []
    stats = {"collisions_removed": 0, "dropped_lowneg": 0,
             "dropped_nonru": 0, "dropped_length": 0, "kept": 0}

    for r in records:
        q = r["query"]
        nw = len(q.split())

        # Фильтр длины
        if nw < min_words or nw > max_words:
            stats["dropped_length"] += 1
            continue
        # Фильтр языка
        if not is_russian_query(q):
            stats["dropped_nonru"] += 1
            continue

        # Фильтр коллизий по названию
        pos_title = get_title(r["pos"][0])
        clean_neg = []
        for neg in r["neg"]:
            if pos_title and get_title(neg) == pos_title:
                stats["collisions_removed"] += 1
                continue
            clean_neg.append(neg)

        if len(clean_neg) < min_neg:
            stats["dropped_lowneg"] += 1
            continue

        out.append({"query": q, "pos": r["pos"], "neg": clean_neg})
        stats["kept"] += 1

    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(REPO_ROOT / "artifacts/training/reranker/v1/train_data.jsonl"))
    ap.add_argument("--output", default="train_data_clean.jsonl")
    ap.add_argument("--min-words", type=int, default=2)
    ap.add_argument("--max-words", type=int, default=10)
    ap.add_argument("--min-neg", type=int, default=2)
    args = ap.parse_args()

    records = [json.loads(l) for l in open(args.input, encoding="utf-8")]
    log.info("Загружено: %d записей", len(records))

    clean, stats = sanitize(records, args.min_words, args.max_words, args.min_neg)

    with open(args.output, "w", encoding="utf-8") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    log.info("─" * 50)
    log.info("Удалено neg-коллизий по названию: %d", stats["collisions_removed"])
    log.info("Выброшено записей (мало негативов): %d", stats["dropped_lowneg"])
    log.info("Выброшено записей (нерусский/мусор): %d", stats["dropped_nonru"])
    log.info("Выброшено записей (длина): %d", stats["dropped_length"])
    log.info("Осталось: %d записей", stats["kept"])
    avg_neg = sum(len(r["neg"]) for r in clean) / len(clean) if clean else 0
    log.info("Среднее негативов на запись: %.1f", avg_neg)
    log.info("✅ Сохранено: %s", args.output)


if __name__ == "__main__":
    main()