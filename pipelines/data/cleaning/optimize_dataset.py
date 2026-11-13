"""
Оптимизация датасета: JSON или «плоский» CSV → компактный CSV/Parquet
=====================================================================
Проблема: экспорт Яндекс-мест раздувается двумя путями:
  - JSON: вложенные списки (features, videos, workingHours...)
  - CSV:  те же списки «развёрнуты» в колонки field/0/sub, field/1/sub...
          → 900-1400 колонок, CSV «не помещается».
Решение: оставляем ~19 нужных для рекомендаций полей, вложенное/списочное
схлопываем в одну строку. Формат входа определяется автоматически.

Запуск:
    python optimize_dataset.py --input items.json --output places_clean.csv
    python optimize_dataset.py --input "dataset_*.csv" --output places_clean.csv
    python optimize_dataset.py --input "*.json" --output places_clean.parquet --format parquet
    # как собран корпус (2026-06-05, проверено побайтно): 6 CSV + items.json
    python pipelines/data/cleaning/optimize_dataset.py --input "data/raw/apify/*.csv" data/raw/apify/items.json \
        --output data/processed/places_clean.csv
    # можно смешивать json и csv в одном glob — склеит и дедупнёт
"""
import argparse
import glob
import json
import logging
import re
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def join_list(items, limit=None, sep="; "):
    """Список строк -> одна строка, без пустот."""
    if not items:
        return ""
    if limit:
        items = items[:limit]
    return sep.join(str(x) for x in items if x not in (None, "", "nan"))


def clean_val(v):
    """Нормализуем значение: NaN/None -> None, чистим неразрывные пробелы."""
    if v is None:
        return None
    if isinstance(v, float) and pd.isna(v):
        return None
    if isinstance(v, str):
        v = v.replace("\xa0", " ").strip()
        return v or None
    return v


# ════════════════════════════════════════════════════════════════
# Источник 1: JSON с вложенной структурой
# ════════════════════════════════════════════════════════════════
def flatten_json_place(d: dict) -> dict:
    loc   = d.get("location") or {}
    metro = d.get("metroDetails") or []
    stops = d.get("stopDetails") or []
    return {
        "placeId":      clean_val(d.get("placeId")),
        "url":          clean_val(d.get("url")),
        "query":        clean_val(d.get("query")),
        "title":        clean_val(d.get("title")),
        "categories":   join_list(d.get("categories")),
        "neurosummary": clean_val(d.get("neurosummary")),
        "features":     join_list(d.get("features")),
        "totalScore":   clean_val(d.get("totalScore")),
        "reviewsCount": clean_val(d.get("reviewsCount")),
        "ratingCount":  clean_val(d.get("ratingCount")),
        "photosCount":  clean_val(d.get("photosCount")),
        "address":      clean_val(d.get("address")),
        "lat":          clean_val(loc.get("lat")),
        "lng":          clean_val(loc.get("lng")),
        "metro":        join_list([f"{clean_val(m.get('name'))} ({clean_val(m.get('distance'))})"
                                   for m in metro[:3] if m.get("name")]),
        "stops":        join_list([f"{clean_val(s.get('name'))} ({clean_val(s.get('distance'))})"
                                   for s in stops[:3] if s.get("name")]),
        "workingHoursText": clean_val(d.get("workingHoursText")),
        "isOpenNow":    clean_val(d.get("isOpenNow")),
        "phone":        clean_val(d.get("phone")),
    }


# ════════════════════════════════════════════════════════════════
# Источник 2: «плоский» CSV (колонки field/0/sub, field/1/sub...)
# ════════════════════════════════════════════════════════════════
def _collect_indexed(row, prefix: str) -> list:
    """
    Собирает список из плоских колонок вида 'prefix0', 'prefix1', ...
    (например 'categories/0','categories/1') в порядке индекса.
    """
    items = []
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    cols = []
    for c in row.index:
        m = pat.match(c)
        if m:
            cols.append((int(m.group(1)), c))
    for _, c in sorted(cols):
        v = clean_val(row[c])
        if v is not None:
            items.append(v)
    return items


def _collect_indexed_pair(row, prefix: str, sub_a: str, sub_b: str) -> list:
    """
    Собирает 'prefix0/sub_a (prefix0/sub_b)' для metro/stops:
    metroDetails/0/name + metroDetails/0/distance -> 'Чистые пруды (600 м)'.
    """
    out = []
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)/{re.escape(sub_a)}$")
    idxs = sorted(int(pat.match(c).group(1)) for c in row.index if pat.match(c))
    for i in idxs[:3]:
        name = clean_val(row.get(f"{prefix}{i}/{sub_a}"))
        dist = clean_val(row.get(f"{prefix}{i}/{sub_b}"))
        if name:
            out.append(f"{name} ({dist})" if dist else str(name))
    return out


def flatten_csv_row(row: pd.Series) -> dict:
    def g(col):
        return clean_val(row[col]) if col in row.index else None
    return {
        "placeId":      g("placeId"),
        "url":          g("url"),
        "query":        g("query"),
        "title":        g("title"),
        "categories":   join_list(_collect_indexed(row, "categories/")),
        "neurosummary": g("neurosummary"),
        "features":     join_list(_collect_indexed(row, "features/")),
        "totalScore":   g("totalScore"),
        "reviewsCount": g("reviewsCount"),
        "ratingCount":  g("ratingCount"),
        "photosCount":  g("photosCount"),
        "address":      g("address"),
        "lat":          g("location/lat"),
        "lng":          g("location/lng"),
        "metro":        join_list(_collect_indexed_pair(row, "metroDetails/", "name", "distance")),
        "stops":        join_list(_collect_indexed_pair(row, "stopDetails/", "name", "distance")),
        "workingHoursText": g("workingHoursText"),
        "isOpenNow":    g("isOpenNow"),
        "phone":        g("phone"),
    }


# ════════════════════════════════════════════════════════════════
# Загрузка с автоопределением формата
# ════════════════════════════════════════════════════════════════
def process_file(path: str) -> list:
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = [data]
        log.info("  + %s (JSON): %d записей", Path(path).name, len(data))
        return [flatten_json_place(d) for d in data]
    elif suffix in (".csv", ".tsv"):
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(path, low_memory=False, sep=sep)
        log.info("  + %s (CSV, %d колонок): %d строк", Path(path).name, df.shape[1], len(df))
        return [flatten_csv_row(row) for _, row in df.iterrows()]
    else:
        log.warning("  ! пропускаю %s — неизвестный формат", path)
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, nargs="+",
                    help="JSON/CSV файлы или glob-шаблоны (можно несколько и смешивать)")
    ap.add_argument("--output", default="places_clean.csv")
    ap.add_argument("--format", choices=["csv", "parquet"], default="csv")
    ap.add_argument("--no-dedup", action="store_true", help="не убирать дубли по placeId")
    args = ap.parse_args()

    paths = sorted({p for pat in args.input for p in glob.glob(pat)})
    if not paths:
        raise SystemExit(f"Не найдено файлов по шаблону: {' '.join(args.input)}")
    log.info("Файлов на вход: %d", len(paths))

    rows = []
    for p in paths:
        rows.extend(process_file(p))
    log.info("Всего записей: %d", len(rows))

    df = pd.DataFrame(rows)
    log.info("Колонок после оптимизации: %d (было бы ~900-1400 в плоском виде)", df.shape[1])

    if not args.no_dedup and "placeId" in df.columns:
        before = len(df)
        df = df[df["placeId"].notna()]
        df = df.drop_duplicates(subset=["placeId"], keep="first").reset_index(drop=True)
        if before != len(df):
            log.info("Дедуп по placeId: %d → %d", before, len(df))

    if args.format == "parquet":
        out = args.output if args.output.endswith(".parquet") else args.output + ".parquet"
        df.to_parquet(out, index=False)
    else:
        out = args.output
        df.to_csv(out, index=False, encoding="utf-8-sig")

    size_mb = Path(out).stat().st_size / 1e6
    log.info("✅ Сохранено: %s (%.1f MB, %d строк × %d колонок)",
             out, size_mb, len(df), df.shape[1])

    if "categories" in df.columns:
        top = df["categories"].str.split("; ").str[0].value_counts().head(10)
        log.info("Топ категорий:")
        for cat, n in top.items():
            log.info("   %4d  %s", n, cat)


if __name__ == "__main__":
    main()