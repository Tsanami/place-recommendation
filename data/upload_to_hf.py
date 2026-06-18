"""
Загрузка датасета на HuggingFace Hub в формате datasets.

Запуск:
    python upload_to_hf.py --username YOUR_USERNAME
    python upload_to_hf.py --username YOUR_USERNAME --private   # приватный репо
    python upload_to_hf.py --username YOUR_USERNAME --test 50   # тест на 50 строках
"""
import argparse
import json
import logging
import pandas as pd
from pathlib import Path
from datasets import Dataset, DatasetDict

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

PLACES_CSV = "places.csv"
EXTRA_CSV  = "extra_photos_reviews.csv"
REPO_NAME  = "moscow-places-7k"


def normalize_url(u):
    return u.strip().split("?")[0].rstrip("/") if isinstance(u, str) else ""


def build_df() -> pd.DataFrame:
    places = pd.read_csv(PLACES_CSV, low_memory=False)
    extra  = pd.read_csv(EXTRA_CSV, low_memory=False)
    places["_k"] = places["url"].apply(normalize_url)
    extra["_k"]  = extra["url"].apply(normalize_url)
    ec = ["_k", "reviews_json", "photos_json", "reviews_count", "photos_count"] \
         + [f"photo_{i}_url" for i in range(1, 6)]
    df = places.merge(extra[[c for c in ec if c in extra.columns]], on="_k", how="left")
    drop = [c for c in ["_k", "_source_file"] if c in df.columns]
    return df.drop(columns=drop).reset_index(drop=True)


def parse_reviews(s) -> list:
    """JSON-строка → список dict {author, rating, date, text}. Пусто → []."""
    if not isinstance(s, str) or not s.strip():
        return []
    try:
        rv = json.loads(s)
        return [
            {
                "author": str(r.get("author") or ""),
                "rating": str(r.get("rating") or ""),
                "date":   str(r.get("date")   or ""),
                "text":   str(r.get("text")   or ""),
            }
            for r in rv if isinstance(r, dict)
        ]
    except Exception:
        return []


def parse_photos(s) -> list:
    """JSON-строка → список URL-строк. Пусто → []."""
    if not isinstance(s, str) or not s.strip():
        return []
    try:
        ph = json.loads(s)
        return [str(u) for u in ph if u]
    except Exception:
        return []


def to_hf_dataset(df: pd.DataFrame) -> Dataset:
    # Разворачиваем JSON-поля в нативные типы
    df["reviews"] = df["reviews_json"].apply(parse_reviews)
    df["photos"]  = df["photos_json"].apply(parse_photos)
    df = df.drop(columns=["reviews_json", "photos_json"])

    # Нормализуем типы
    df["placeId"]      = df["placeId"].astype(str)
    df["totalScore"]   = pd.to_numeric(df["totalScore"],   errors="coerce").astype("float32")
    df["reviewsCount"] = pd.to_numeric(df["reviewsCount"], errors="coerce").fillna(0).astype("int32")
    df["ratingCount"]  = pd.to_numeric(df["ratingCount"],  errors="coerce").fillna(0).astype("int32")
    df["photosCount"]  = pd.to_numeric(df["photosCount"],  errors="coerce").fillna(0).astype("int32")
    df["reviews_count"]= pd.to_numeric(df["reviews_count"],errors="coerce").fillna(0).astype("int32")
    df["photos_count"] = pd.to_numeric(df["photos_count"], errors="coerce").fillna(0).astype("int32")
    df["isOpenNow"]    = df["isOpenNow"].astype(str)

    # Строковые поля: NaN → ""
    str_cols = ["url","query","found_by_queries","title","categories","neurosummary",
                "features","address","metro","stops","workingHoursText","phone",
                "photo_1_url","photo_2_url","photo_3_url","photo_4_url","photo_5_url"]
    for c in str_cols:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)

    # Не передаём features= явно: pandas выводит List[struct] для reviews/photos,
    # что является правильным arrow-типом. Явный Sequence(dict) транспонирует
    # данные в struct[List] и вызывает TypeError при cast.
    return Dataset.from_pandas(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--username", required=True, help="HuggingFace username")
    ap.add_argument("--private",  action="store_true", help="Приватный репозиторий")
    ap.add_argument("--test",     type=int, default=None, help="Протестировать на N строках")
    ap.add_argument("--token",    default=None, help="HF токен (или huggingface-cli login)")
    args = ap.parse_args()

    repo_id = f"{args.username}/{REPO_NAME}"

    log.info("Строю датасет...")
    df = build_df()
    if args.test:
        df = df.head(args.test)
        log.info("Тест-режим: %d строк", len(df))

    hf_ds = to_hf_dataset(df)
    log.info("Dataset: %d строк, %d колонок", len(hf_ds), len(hf_ds.column_names))
    log.info("Колонки: %s", hf_ds.column_names)

    # Для HF лучше обернуть в DatasetDict с сплитом "train"
    ds_dict = DatasetDict({"train": hf_ds})

    log.info("Загружаю на %s ...", repo_id)
    ds_dict.push_to_hub(
        repo_id,
        private=args.private,
        token=args.token,
        commit_message="Initial upload: 7192 Moscow places with reviews and photos",
    )
    log.info("✅ Готово: https://huggingface.co/datasets/%s", repo_id)

    # Инструкция по использованию
    print(f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Датасет загружен: https://huggingface.co/datasets/{repo_id}

Использование:
    from datasets import load_dataset
    ds = load_dataset("{repo_id}")
    row = ds["train"][0]

    print(row["title"])             # Табера
    print(row["categories"])        # Кофейня; магазин кофе
    print(row["reviews"][0]["text"])# первый отзыв без json.loads
    print(row["photos"][0])         # первый URL фото
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")


if __name__ == "__main__":
    main()