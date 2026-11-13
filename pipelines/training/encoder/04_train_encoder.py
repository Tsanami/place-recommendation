#!/usr/bin/env python3
"""
Шаг 4 — дообучение би-энкодера jina-clip-v2 (Этап 2, семантический поиск).
Контрастивный лосс (MultipleNegativesRankingLoss) на тех же триплетах.

ВАЖНО: после обучения корпус надо ПЕРЕИНДЕКСИРОВАТЬ (pipelines/data/indexing/05_reindex.py),
иначе FAISS-индекс останется от старой модели.

Запуск (под tmux, 8×H100 — но ST использует 1 GPU по умолчанию):
    python pipelines/training/encoder/04_train_encoder.py \
        --train artifacts/training/reranker/v1/train_data_clean.jsonl \
        --output ./jina-clip-ft \
        --epochs 1 --max-neg 3

Дообучается ТОЛЬКО текстовая башня (запросы и места — текст). Визуальная
башня не трогается, но text→image выравнивание может сместиться — после
обучения перемерь и фото-ветку.
"""
import sys, json, argparse, logging
from pathlib import Path
from place_search.core.paths import REPO_ROOT

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def load_triplets(path, max_neg=3):
    """{query, pos:[t], neg:[t...]} -> строки (anchor, positive, negative)."""
    rows = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("pos") or not r.get("neg"):
            continue
        anchor, positive = r["query"], r["pos"][0]
        for neg in r["neg"][:max_neg]:
            if neg and neg != positive:
                rows.append({"anchor": anchor, "positive": positive, "negative": neg})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(REPO_ROOT / "artifacts/training/reranker/v1/train_data_clean.jsonl"))
    ap.add_argument("--output", default="./jina-clip-ft")
    ap.add_argument("--base-model", default="jinaai/jina-clip-v2")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-neg", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=512)
    args = ap.parse_args()

    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)

    # ── Данные ──
    rows = load_triplets(args.train, args.max_neg)
    log.info("Триплетов для обучения: %d", len(rows))
    train_ds = Dataset.from_list(rows)

    # ── Модель (текстовая башня jina-clip-v2) ──
    log.info("Загружаю %s ...", args.base_model)
    model = SentenceTransformer(
        args.base_model, trust_remote_code=True,
        )

    model.max_seq_length = args.max_len

    # ── Контрастивный лосс: in-batch + явные хард-негативы ──
    loss = losses.MultipleNegativesRankingLoss(model)

    targs = SentenceTransformerTrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        bf16=True,
        logging_steps=20,
        save_strategy="epoch",
        report_to=[],
        dataloader_drop_last=True,        # MNRL чувствителен к неполным батчам
    )

    trainer = SentenceTransformerTrainer(
        model=model, args=targs, train_dataset=train_ds, loss=loss,
    )
    log.info("Старт обучения (lr=%.0e, epochs=%d, batch=%d)...",
             args.lr, args.epochs, args.batch_size)
    trainer.train()

    model.save_pretrained(args.output)
    log.info("✅ Дообученный энкодер сохранён: %s", args.output)
    log.info("⚠️  Дальше ОБЯЗАТЕЛЬНО: python pipelines/data/indexing/05_reindex.py --model %s", args.output)


if __name__ == "__main__":
    main()
