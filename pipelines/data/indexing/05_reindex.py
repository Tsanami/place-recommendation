#!/usr/bin/env python3
"""
Шаг 5 — переиндексация корпуса дообученным энкодером.
ОБЯЗАТЕЛЕН после 04_train_encoder.py: FAISS-индекс надо пересобрать,
иначе поиск идёт по старым эмбеддингам.

Перекодирует text_block всех мест дообученной моделью → новый faiss_text.index.
Кладёт в отдельную папку (--out-dir), чтобы не затереть оригинал.

Запуск:
    python pipelines/data/indexing/05_reindex.py --model ./jina-clip-ft --out-dir artifacts/indexes/jina-clip-ft

После: правишь configs/pipeline.yaml (artifacts_dir + model_name на дообученные) и гоняешь
pipelines/evaluation/gold/07_eval_gold.py БЕЗ --pool-file (живой ретривер) — сравниваешь recall@100 и финал.
Новый ретривер = новый пул: при покрытии <100% метрики занижены — доразметь пул
(06 --full-pool → судья) и только потом сравнивай.
"""
import sys, json, argparse, logging
from pathlib import Path

import numpy as np
import pandas as pd
from place_search.documents.place_cards import PlaceCards
from place_search.core.paths import REPO_ROOT

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--model", required=True, help="путь к дообученному энкодеру")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts/indexes/jina-clip-ft"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--encoder", choices=["jina", "bge"], default="jina",
                    help="тип энкодера: jina (SentenceTransformer) или bge (FlagEmbedding/ST)")
    args = ap.parse_args()

    import yaml, faiss, torch
    from sentence_transformers import SentenceTransformer

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    src = Path(cfg["artifacts_dir"])
    out = Path(args.out_dir); out.mkdir(exist_ok=True)

    # Метаданные и тексты — из исходной папки
    meta = pd.read_csv(src / "places_metadata.csv")
    pids = meta["place_id"].values.astype(np.int64)
    cards = PlaceCards(meta)                               # индексу карта Часы/Аспекты не нужна
    texts = [cards.document(int(p), "index") for p in pids]
    log.info("Перекодирую %d мест моделью %s (тип=%s)", len(texts), args.model, args.encoder)

    if args.encoder == "bge":
        # bge-m3 — обычный ST-совместимый энкодер, без trust_remote_code-плясок
        model = SentenceTransformer(args.model)
    else:
        model = SentenceTransformer(args.model, trust_remote_code=True,
                                    model_kwargs={"use_flash_attn": False})
    model.max_seq_length = args.max_len

    emb = model.encode(texts, batch_size=args.batch, show_progress_bar=True,
                       normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    log.info("Эмбеддинги: %s", emb.shape)

    # Новый текстовый FAISS-индекс (cosine через IP на нормированных)
    index = faiss.IndexIDMap(faiss.IndexFlatIP(emb.shape[1]))
    index.add_with_ids(np.ascontiguousarray(emb), pids)
    faiss.write_index(index, str(out / "faiss_text.index"))

    # Метаданные копируем; фото-индекс берём старый (текстовая башня менялась,
    # но фото-эмбеддинги от старой модели — перемерь фото-ветку отдельно)
    meta.to_csv(out / "places_metadata.csv", index=False)
    if (src / "merged.csv").exists():
        pd.read_csv(src / "merged.csv", low_memory=False).to_csv(out / "merged.csv", index=False)
    photo_src = src / "faiss_photo_mean.index"
    if photo_src.exists():
        import shutil; shutil.copy(photo_src, out / "faiss_photo_mean.index")
        log.warning("Фото-индекс скопирован от старой модели — text→image мог сместиться, перемерь")

    log.info("✅ Новый индекс: %s/faiss_text.index", out)
    log.info("Дальше: artifacts_dir=%s и model_name=%s в конфиг, затем 07_eval_gold.py без --pool-file "
             "(при покрытии <100%% — доразметить новый пул)",
             args.out_dir, args.model)


if __name__ == "__main__":
    main()
