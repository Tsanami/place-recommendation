"""
Мерж и дедуп нескольких выгрузок Apify в один чистый датасет
=============================================================
Одно место попадает под несколько запросов (кафе → и «кофейни», и
«завтраки»). Перед векторизацией дубли надо убрать по placeId.

Запуск:
    python merge_dedup_datasets.py --input-dir ./apify_exports --output places_merged.csv
Как реально собран корпус (2026-06, проверено по колонке _source_file):
    python pipelines/data/cleaning/merge_dedup_datasets.py --input data/processed/places_clean.csv \
        --output data/processed/places.csv
    python merge_dedup_datasets.py --input "dataset_*.csv" --output places_merged.csv
    python merge_dedup_datasets.py --input-dir . --output merged.csv --cap-per-query 500
"""
import argparse
import glob
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

DEDUP_KEY = "placeId"     # заполнен 100%, уникален — надёжный ключ
URL_COL   = "url"
QUERY_COL = "query"
CAT_COL   = "categories/0"


def normalize_url(u) -> str:
    if not isinstance(u, str):
        return ""
    return u.strip().split("?")[0].rstrip("/")


def load_all(paths: list) -> pd.DataFrame:
    frames = []
    for p in paths:
        try:
            df = pd.read_csv(p, low_memory=False)
            df["_source_file"] = Path(p).name
            frames.append(df)
            log.info("  + %s: %d строк", Path(p).name, len(df))
        except Exception as e:
            log.warning("  ! пропускаю %s: %s", p, e)
    if not frames:
        raise SystemExit("Не найдено ни одного читаемого CSV")
    # outer concat — колонки могут чуть отличаться между выгрузками
    return pd.concat(frames, ignore_index=True, sort=False)


def cap_per_query(df: pd.DataFrame, cap: int) -> pd.DataFrame:
    """Ограничиваем число мест на поисковый запрос — баланс категорий."""
    if QUERY_COL not in df.columns:
        log.warning("Нет колонки '%s' — пропускаю балансировку", QUERY_COL)
        return df
    before = len(df)
    df = df.groupby(QUERY_COL, group_keys=False).head(cap)
    log.info("Балансировка (cap=%d/запрос): %d → %d", cap, before, len(df))
    return df


def dedup(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)

    # Основной ключ — placeId
    if DEDUP_KEY in df.columns and df[DEDUP_KEY].notna().any():
        # Сохраняем, по каким запросам нашлось место (полезно как фича)
        if QUERY_COL in df.columns:
            found_by = (df.groupby(DEDUP_KEY)[QUERY_COL]
                          .apply(lambda s: "; ".join(sorted(set(s.dropna().astype(str))))))
        df = df.drop_duplicates(subset=[DEDUP_KEY], keep="first")
        df = df.copy()
        if QUERY_COL in df.columns:
            df["found_by_queries"] = df[DEDUP_KEY].map(found_by)
        log.info("Дедуп по %s: %d → %d (убрано %d дублей)",
                 DEDUP_KEY, before, len(df), before - len(df))
    else:
        # fallback: по нормализованному url
        df["_url_key"] = df[URL_COL].apply(normalize_url)
        df = df.drop_duplicates(subset=["_url_key"], keep="first")
        log.info("Дедуп по url: %d → %d", before, len(df))

    return df.reset_index(drop=True)


def report(df: pd.DataFrame):
    log.info("─" * 50)
    log.info("ИТОГО: %d уникальных мест", len(df))
    if CAT_COL in df.columns:
        log.info("Топ-15 категорий:")
        for cat, n in df[CAT_COL].value_counts().head(15).items():
            log.info("   %5d  %s", n, cat)
        log.info("Всего уникальных категорий: %d", df[CAT_COL].nunique())
    if QUERY_COL in df.columns:
        log.info("Мест по запросам:")
        for q, n in df[QUERY_COL].value_counts().items():
            log.info("   %5d  %s", n, q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", help="Папка с CSV-выгрузками")
    ap.add_argument("--input", help="Glob-шаблон, напр. 'dataset_*.csv'")
    ap.add_argument("--output", default="places_merged.csv")
    ap.add_argument("--cap-per-query", type=int, default=None,
                    help="Макс. мест на один поисковый запрос (баланс категорий)")
    args = ap.parse_args()

    if args.input_dir:
        paths = sorted(glob.glob(str(Path(args.input_dir) / "*.csv")))
    elif args.input:
        paths = sorted(glob.glob(args.input))
    else:
        raise SystemExit("Укажи --input-dir или --input")

    log.info("Найдено файлов: %d", len(paths))
    df = load_all(paths)
    log.info("Всего строк до дедупа: %d", len(df))

    if args.cap_per_query:
        df = cap_per_query(df, args.cap_per_query)

    df = dedup(df)
    report(df)

    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    log.info("✅ Сохранено: %s", args.output)


if __name__ == "__main__":
    main()
