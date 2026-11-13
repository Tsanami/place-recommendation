# -*- coding: utf-8 -*-
"""
merge_reviews.py — места + отзывы/фото → data/processed/places_merged.csv (pid = номер строки).
============================================================================================
Вынесено из ноутбука векторизации (pipelines/data/indexing/baseline.ipynb, ячейка 5) — там этот шаг
и выполнялся 2026-06-09 в Colab. place_id = номер строки результата: на нём держатся FAISS, BM25, все
оценки судей и триплеты, поэтому порядок строк менять нельзя.

Воспроизводимость (проверено): содержимое совпадает с архивом, но 9 значений totalScore pandas в Colab
форматировал иначе (3.4000000953674316 против 3.400000095367432) → побайтно файл не совпадает, и шаг
в dvc.yaml заморожен (frozen): архивная версия — та, по которой построен индекс.

Запуск:
    python pipelines/data/indexing/merge_reviews.py --output /tmp/places_merged.csv
"""
import argparse

import pandas as pd

from place_search.core.paths import REPO_ROOT

MAX_PHOTOS_PER_PLACE = 5


def normalize_url(u):
    return u.strip().split("?")[0].rstrip("/") if isinstance(u, str) else ""


def merge(places_csv, extra_csv):
    places = pd.read_csv(places_csv, low_memory=False)
    extra = pd.read_csv(extra_csv, low_memory=False)
    places["_k"] = places["url"].apply(normalize_url)
    extra["_k"] = extra["url"].apply(normalize_url)
    cols = ["_k", "reviews_json", "photos_json", "reviews_count", "photos_count"] \
        + [f"photo_{i}_url" for i in range(1, MAX_PHOTOS_PER_PLACE + 1)]
    df = places.merge(extra[[c for c in cols if c in extra.columns]], on="_k", how="left")
    df = df.drop(columns=["_k"]).reset_index(drop=True)
    df["place_id"] = df.index
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--places", default=str(REPO_ROOT / "data/processed/places.csv"))
    ap.add_argument("--extra", default=str(REPO_ROOT / "data/raw/reviews_scraper/extra_photos_reviews.csv"))
    ap.add_argument("--output", required=True, help="архив data/processed/places_merged.csv не перезаписываем")
    args = ap.parse_args()
    df = merge(args.places, args.extra)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"{len(df)} мест, с отзывами: {df['reviews_json'].notna().sum()} → {args.output}")


if __name__ == "__main__":
    main()
