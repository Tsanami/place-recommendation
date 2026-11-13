"""
Сборка итогового датасета мест с text_block и photo_urls.

Запуск:
    python make_full_dataset.py \
        --places data/processed/places.csv \
        --extra  data/raw/reviews_scraper/extra_photos_reviews.csv \
        --output ../data/processed/places_merged.csv \
        --max-photos 5
"""
import json
import re
import sys
import argparse
import logging
from pathlib import Path

import pandas as pd

from place_search.documents.place_cards import format_text_block                    # формат text_block объявлен там
from place_search.core.paths import REPO_ROOT



# ════════════════════════════════════════════════════════════════
# Мерж
# ════════════════════════════════════════════════════════════════
def normalize_url(u):
    return u.strip().split("?")[0].rstrip("/") if isinstance(u, str) else ""


def merge(places_csv, extra_csv, max_photos):
    places = pd.read_csv(places_csv, low_memory=False)
    extra  = pd.read_csv(extra_csv,  low_memory=False)

    places["_k"] = places["url"].apply(normalize_url)
    extra["_k"]  = extra["url"].apply(normalize_url)

    keep = ["_k", "reviews_json", "photos_json", "reviews_count", "photos_count"] \
           + [f"photo_{i}_url" for i in range(1, max_photos + 1)]
    keep = [c for c in keep if c in extra.columns]

    df = places.merge(extra[keep], on="_k", how="left").drop(columns=["_k"])
    df = df.reset_index(drop=True)
    df["place_id"] = df.index

    return df


# ════════════════════════════════════════════════════════════════
# text_block
# ════════════════════════════════════════════════════════════════
def _clean(t):
    if not isinstance(t, str):
        return ""
    return re.sub(r"\s+", " ", t.replace("\\n", " ").replace("\n", " ")).strip()


def build_text_block(row):
    """Секции места из строки выгрузки → text_block. Порядок секций (от важного к второстепенному:
    хвост обрезается по лимиту первым) и разделители — в place_search.documents.place_cards.format_text_block."""
    def text(col):                       # колонка есть → чистый текст (даже пустой), нет → секции нет
        return _clean(row[col]) if pd.notna(row.get(col)) else None

    rating = None
    if pd.notna(row.get("totalScore")):
        rc = f" ({int(row['reviewsCount'])} отзывов)" if pd.notna(row.get("reviewsCount")) else ""
        rating = f"{row['totalScore']}{rc}"
    reviews = None
    if pd.notna(row.get("reviews_json")):
        try:
            rv = json.loads(row["reviews_json"])
            reviews = [t for t in (_clean(r.get("text", "")) for r in rv if r.get("text")) if t]
        except Exception:
            pass
    return format_text_block({
        "Название": text("title"), "Категории": text("categories"), "Рейтинг": rating,
        "Описание": text("neurosummary"), "Особенности": text("features"), "Отзывы": reviews,
        "Метро": text("metro"), "Адрес": text("address"),
    })


# ════════════════════════════════════════════════════════════════
# photo_urls
# ════════════════════════════════════════════════════════════════
def extract_photo_urls(row, max_photos):
    urls = []
    if pd.notna(row.get("photos_json")):
        try:
            urls = json.loads(row["photos_json"])
        except Exception:
            pass
    # Запасной вариант: отдельные колонки photo_N_url
    if not urls:
        for i in range(1, max_photos + 1):
            v = row.get(f"photo_{i}_url")
            if isinstance(v, str) and v.startswith("http"):
                urls.append(v)
    valid = [u for u in urls if isinstance(u, str) and u.startswith("http")]
    return valid[:max_photos]


# ════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--places",     default=str(REPO_ROOT / "data/processed/places.csv"))
    ap.add_argument("--extra",      default=str(REPO_ROOT / "data/raw/reviews_scraper/extra_photos_reviews.csv"))
    ap.add_argument("--output",     default="places_full.csv",
                    help="архивная версия — data/processed/places_full_v4.csv (её не перезаписываем)")
    ap.add_argument("--max-photos", type=int, default=5)
    args = ap.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    df = merge(args.places, args.extra, args.max_photos)

    df["text_block"] = df.apply(build_text_block, axis=1)

    # Храним как JSON-строку — списки не поддерживаются CSV напрямую
    df["photo_urls"] = df.apply(
        lambda row: json.dumps(extract_photo_urls(row, args.max_photos), ensure_ascii=False),
        axis=1,
    )


    df.to_csv(args.output, index=False, encoding="utf-8-sig")

    print("\nПример text_block:")
    print(df["text_block"].iloc[0][:400])
    print("\nПример photo_urls:", df["photo_urls"].iloc[0])


if __name__ == "__main__":
    main()
