#!/usr/bin/env python3
"""
Шаг 1 — генерация обучающих данных для реранкера (Qwen на 8×H100).
Запуск:
    python scripts/01_build_train_data.py --config configs/pipeline.yaml \
        --out train_data.jsonl
"""
import sys, json, argparse, logging, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.artifacts import load_context
from src import retrieval as R

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def build_prompt(row, k=2):
    parts = [f"Название: {row.get('title','')}", f"Категории: {row.get('categories','')}"]
    if str(row.get("neurosummary", "")).strip():
        parts.append(f"Описание: {str(row['neurosummary'])[:600]}")
    if str(row.get("features", "")).strip():
        parts.append(f"Особенности: {row['features']}")
    return ("Ты помогаешь собрать обучающий набор для поиска мест.\n\n"
            + "\n".join(parts) +
            f"\n\nПридумай {k} коротких поисковых запроса (3-8 слов), которыми реальный "
            "человек искал бы ИМЕННО такое место. Без названия места, естественный русский, "
            "не копируй описание дословно.\nВерни ТОЛЬКО JSON-массив строк."
            'Пример: ["уютная кофейня поработать с ноутбуком", "где выпить спешелти кофе"]')

def parse_queries(text):
    import re
    if not text:
        return []
    t = re.sub(r"^```(?:json)?\s*", "", text.strip())
    t = re.sub(r"\s*```$", "", t).strip()
    try:
        arr = json.loads(t)
        return [str(q).strip() for q in arr if str(q).strip()] if isinstance(arr, list) else []
    except Exception:
        import re as _re
        return [m.strip() for m in _re.findall(r'"([^"]{6,120})"', t)]


def valid(q, row, max_words=12):
    if not q or len(q) < 8 or len(q.split()) > max_words:
        return False
    ql = q.lower()
    title = str(row.get("title", "")).strip().lower()
    if title and len(title) > 2 and title in ql:
        return False
    tb = str(row.get("text_block", "")).lower()
    return not (tb and ql in tb)


def load_qwen(model_name):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model_name, gpu_memory_utilization=0.90,
              max_model_len=4096, trust_remote_code=True, tensor_parallel_size=8)
    sp = SamplingParams(max_tokens=300, temperature=0.7, top_p=0.9)
    return llm, sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--out", default="train_data.jsonl")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    ctx = load_context(args.config)
    cfg = ctx.cfg
    df = ctx.meta.copy()
    if "neurosummary" not in df.columns or "features" not in df.columns:
        log.warning("В метаданных нет neurosummary/features — берём из merged.csv")
        import pandas as pd
        merged = pd.read_csv(Path(cfg["artifacts_dir"]) / "merged.csv", low_memory=False)
        df = df.merge(merged[["place_id", "neurosummary", "features"]], on="place_id", how="left")

    # Исключаем eval-места
    eval_set = json.load(open(cfg["eval_path"], encoding="utf-8"))
    eval_pids = {e["relevant_pid"] for e in eval_set}
    train_df = df[~df["place_id"].isin(eval_pids)]
    log.info("train-пул: %d мест (eval исключено: %d)", len(train_df), len(eval_pids))

    rng = random.Random(42)
    sample = train_df.sample(min(cfg["n_train_places"], len(train_df)), random_state=42)

    llm, sp = load_qwen(cfg["qwen_model"])
    rows = list(sample.to_dict("records"))

    written, seen = 0, set()
    with open(args.out, "w", encoding="utf-8") as f:
        for bs in range(0, len(rows), args.batch):
            batch = rows[bs:bs + args.batch]
            msgs = [[{"role": "user", "content": build_prompt(r, cfg["per_place"] + 1)}] for r in batch]
            outs = llm.chat(msgs, sp, use_tqdm=False)
            for r, o in zip(batch, outs):
                pid = int(r["place_id"])
                queries = parse_queries(o.outputs[0].text if o.outputs else "")
                added = 0
                for q in queries:
                    if added >= cfg["per_place"] or q.lower() in seen or not valid(q, r):
                        continue
                    pool = R.rank_for_query(ctx, q, "all", k=cfg["neg_pool"])
                    band = [p for p in pool[cfg["neg_skip_top"]:cfg["neg_band_end"]] if p != pid]
                    neg = [R.doc_text(ctx, p) for p in band[:cfg["n_neg"]]]
                    neg = [n for n in neg if n]
                    if len(neg) < 2:
                        continue
                    pos = R.doc_text(ctx, pid)
                    if not pos:
                        continue
                    seen.add(q.lower())
                    f.write(json.dumps({"query": q, "pos": [pos], "neg": neg}, ensure_ascii=False) + "\n")
                    written += 1
                    added += 1
            log.info("обработано %d/%d мест, примеров: %d", bs + len(batch), len(rows), written)

    log.info("✅ %d обучающих примеров → %s", written, args.out)


if __name__ == "__main__":
    main()
