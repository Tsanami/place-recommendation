# -*- coding: utf-8 -*-
"""
build_place_maps.py — компактные карты места для сервиса: pid → 5 фото и pid → координаты.
==========================================================================================
Сервис не тащит 75-мегабайтную таблицу корпуса ради картинок и расстояния: ему нужны две маленькие
карты (src/place_search/service/resources.py). Раньше их собирали руками, скрипта не было (в git они
приехали готовыми). Этот скрипт воспроизводит их побайтно из data/processed/places_merged.csv —
pid там уже есть (place_id = номер строки сборки 2026-06-09, тот же, что у FAISS и всех оценок).

Выход:
  data/reference/photo_map.csv — place_id, photo_1_url … photo_5_url
  data/reference/geo_map.csv   — place_id, lat, lng

Запуск:
    python pipelines/data/enrichment/build_place_maps.py
    python pipelines/data/enrichment/build_place_maps.py --out-dir /tmp/maps   # проверить, не трогая данные
"""
import argparse
from pathlib import Path

import pandas as pd

from place_search.core.paths import REPO_ROOT

PHOTO_COLS = ["place_id"] + [f"photo_{i}_url" for i in range(1, 6)]
GEO_COLS = ["place_id", "lat", "lng"]


def build(merged_csv):
    df = pd.read_csv(merged_csv, low_memory=False)
    return df[PHOTO_COLS], df[GEO_COLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=str(REPO_ROOT / "data/processed/places_merged.csv"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "data/reference"))
    args = ap.parse_args()
    photo, geo = build(args.merged)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    photo.to_csv(out / "photo_map.csv", index=False)
    geo.to_csv(out / "geo_map.csv", index=False)
    print(f"photo_map: {len(photo)} мест, geo_map: {len(geo)} мест → {out}")


if __name__ == "__main__":
    main()
