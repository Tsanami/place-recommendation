# -*- coding: utf-8 -*-
"""
build_aspects_hours_map.py — карта pid→{часы, аспекты} для Варианта 1 обогащения карточки.
============================================================================================
Достаёт из СЫРЫХ выгрузок Apify (data/raw/apify/*.csv) два сигнала, которых нет в
свёрнутом text_block, и НЕ требует нового скрейпа:
  • workingHoursText — часы работы («ежедневно, круглосуточно») — для temporal-запросов;
  • reviewAspects — агрегированные аспекты с тональностью (name + positive/negative по ВСЕМ
    отзывам) — ложатся на модификаторы-удобства gold_criteria (дети, вид, животные, парковка…).

Джойн сырьё→финал по `url` (place_id в финале — это индекс строки, в сырце — Yandex placeId,
не совпадают; стабильный ключ = url). Выход: data/reference/aspects_hours_map.csv (place_id, hours, aspects),
где aspects — УЖЕ отрендеренная компактная строка «name (+P/−N); …» (топ по обсуждаемости).

Карта подхватывается на лету модулем src/place_search/documents/place_cards (документы для реранкера и для судьи)
→ БЕЗ переиндексации: документ для индекса (FAISS/BM25) не меняется, пул ретривера тот же.

Запуск:
    python pipelines/data/enrichment/build_aspects_hours_map.py \
        --raw-glob "data/raw/apify/*.csv" \
        --meta artifacts/indexes/jina-clip-v2/places_metadata.csv \
        --out data/reference/aspects_hours_map.csv
"""
import argparse, glob, re, csv
import pandas as pd
from place_search.core.paths import REPO_ROOT

ASPECT_TOPK = 10        # сколько аспектов оставить (по обсуждаемости count)
ASPECT_MAX_CHARS = 400  # кап на строку аспектов (чтобы не вытеснять отзывы из окна 1500)


def render_aspects(aspects, topk=ASPECT_TOPK, max_chars=ASPECT_MAX_CHARS):
    """aspects = [(name, count, positive, negative)] → «name (+P/−N); …» топ по count."""
    if not aspects:
        return ""
    a = sorted(aspects, key=lambda x: -x[1])[:topk]
    s = "; ".join(f"{n} (+{p}/−{ng})" for n, c, p, ng in a)
    return s[:max_chars].rstrip(" ;,") + ("…" if len(s) > max_chars else "")


def build_url_extra(raw_glob):
    """url → {hours, aspects_rendered} из сырых CSV Apify."""
    url2 = {}
    for f in glob.glob(raw_glob):
        df = pd.read_csv(f, low_memory=False)
        if "url" not in df.columns:
            continue
        asp_idx = sorted({int(m.group(1)) for c in df.columns
                          if (m := re.match(r"reviewAspects/(\d+)/name$", c))})
        for _, r in df.iterrows():
            url = r.get("url")
            if not isinstance(url, str) or not url:
                continue
            if url in url2:                      # первое вхождение побеждает (дедуп между файлами)
                continue
            hours = r.get("workingHoursText")
            hours = str(hours).strip() if pd.notna(hours) else ""
            aspects = []
            for i in asp_idx:
                nm = r.get(f"reviewAspects/{i}/name")
                if pd.notna(nm):
                    cnt = r.get(f"reviewAspects/{i}/count") or 0
                    pos = r.get(f"reviewAspects/{i}/positive") or 0
                    neg = r.get(f"reviewAspects/{i}/negative") or 0
                    aspects.append((str(nm).strip(), int(cnt or 0), int(pos or 0), int(neg or 0)))
            url2[url] = {"hours": hours, "aspects": render_aspects(aspects)}
    return url2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-glob", default=str(REPO_ROOT / "data/raw/apify/*.csv"))
    ap.add_argument("--meta", default=str(REPO_ROOT / "artifacts/indexes/jina-clip-v2/places_metadata.csv"))
    ap.add_argument("--out", default=str(REPO_ROOT / "data/reference/aspects_hours_map.csv"))
    args = ap.parse_args()

    url2 = build_url_extra(args.raw_glob)
    print(f"сырьё: {len(url2)} мест с url (часы/аспекты)")

    meta = pd.read_csv(args.meta)
    if "url" not in meta.columns or "place_id" not in meta.columns:
        raise SystemExit("в метаданных нет url/place_id — нечем джойнить")

    n_h, n_a, n_any = 0, 0, 0
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")   # LF явно: файл побайтно воспроизводим (git с autocrlf=input хранит LF)
        w.writerow(["place_id", "hours", "aspects"])
        for _, row in meta.iterrows():
            url = row.get("url")
            ex = url2.get(url) if isinstance(url, str) else None
            if not ex:
                continue
            hours, aspects = ex["hours"], ex["aspects"]
            if not hours and not aspects:
                continue
            w.writerow([int(row["place_id"]), hours, aspects])
            n_any += 1
            n_h += bool(hours)
            n_a += bool(aspects)

    total = len(meta)
    print(f"записано {n_any}/{total} мест → {args.out}")
    print(f"  с часами: {n_h} ({n_h/total:.0%}), с аспектами: {n_a} ({n_a/total:.0%})")


if __name__ == "__main__":
    main()
