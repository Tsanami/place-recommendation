# -*- coding: utf-8 -*-
"""Этап 3.4/3.5: данные, результаты, неотслеживаемое → новая раскладка.

git_mv — файл уже в git копии (переносим с историей); copy — из исходного проекта клоном APFS (cp -c,
без лишнего места) + сверка md5. Исходный проект только читается. Карта → research/reports/migration_data_map.csv."""
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

NEW = Path.cwd()
OLD = Path("/Users/ildarkhamaganov/Documents/vk-job")
assert NEW.name == "place-recommendation" and OLD.exists()
IDX = "artifacts/indexes/jina-clip-v2"
E = lambda cat, slug: f"research/experiments/{cat}/{slug}/results"
EXP = {6: E("retrieval", "EXP-006-rrf-sweep"), 1: E("retrieval", "EXP-001-encoder-choice"),
       7: E("evaluation", "EXP-007-llm-judge-evalllm"), 13: E("evaluation", "EXP-013-calibration-anchor-v1"),
       18: E("evaluation", "EXP-018-calibration-rich-qwen"), 19: E("evaluation", "EXP-019-calibration-rich-llama"),
       21: E("evaluation", "EXP-021-anchor-audit"), 23: E("reranking", "EXP-023-ablation-raw-doc"),
       24: E("reranking", "EXP-024-ablation-prod-doc"), 26: E("evaluation", "EXP-026-stress-set")}

M = []   # (old_rel, new_rel, method, note)
def mv(o, n, note=""): M.append((o, n, "git_mv", note))
def cp(o, n, note=""): M.append((o, n, "copy", note))

# ── отслеживаемые в git копии ──
for f in ("aspects_hours_map.csv", "photo_map.csv", "geo_map.csv", "gazetteer.json"):
    mv(f"data/{f}", f"data/reference/{f}")
mv("data/metro_hh.json", "data/raw/external/metro_hh.json", "снимок api.hh.ru/metro/1")
mv("data/gold_queries.txt", "data/gold/gold_set/gold_queries.txt")
mv("data/stress_queries.jsonl", "data/gold/stress/stress_queries.jsonl")
for f in ("calib_200.jsonl", "calib_200_key.jsonl", "calib_200_rich.jsonl", "human_labels.jsonl", "human_labels_rich.jsonl"):
    mv(f"data/{f}", f"data/gold/calibration/{f}")
mv("results/calib_kappa.json", f"{EXP[13]}/calib_kappa.json", "пересчёт 2026-09-14 (d3ac325): тонкий якорь vs Groq-70B, κ 0.485")
for f in ("problem_clusters.json", "problem_clusters.md", "problem_clusters_numbers.md"):
    mv(f"results/{f}", f"{EXP[26]}/{f}")

# ── сырьё ──
for f in sorted((OLD / "data/apify_exports").glob("dataset_yandex-maps-places-scraper*.csv")):
    cp(f"data/apify_exports/{f.name}", f"data/raw/apify/{f.name}")
cp("data/apify_exports/items.json", "data/raw/apify/items.json")
for f in ("dataset_spb_places_for_birthday.json", "dataset_spb_tents.json"):
    cp(f"data/apify_exports/{f}", f"data/raw/apify/spb/{f}", "Петербург, в корпус не вошли")
cp("data/extra_photos_reviews.csv", "data/raw/reviews_scraper/extra_photos_reviews.csv", "Playwright-скрейпер отзывов/фото")
cp("results.csv", "data/raw/reviews_scraper/results_pilot_2026-06-04.csv", "пилотный прогон скрейпера (1250 мест)")
# ── обработанный корпус ──
for f in ("places_clean.csv", "places.csv", "places_full_v4.csv"):
    cp(f"data/{f}", f"data/processed/{f}")
cp("vectorized_output/merged.csv", "data/processed/places_merged.csv", "== data/places_merged.csv (md5)")
# ── gold / калибровка / legacy ──
cp("data/human_labels_rich_audited.jsonl", "data/gold/calibration/human_labels_rich_audited.jsonl", "НЕЗАМЕНИМО: аудит якоря (κ 0.756)")
cp("data/eval_llm.json", "data/gold/legacy/eval_llm.json", "160 запросов, single-relevant")
cp("outputs_results/gold_queries.jsonl", "data/gold/gold_set/gold_queries.jsonl", "qid ↔ текст")
cp("gold_pool_full100.jsonl", "data/gold/gold_set/gold_pool_full100.jsonl", "67×100 = 6700 пар")
for f in ("gold_pool.jsonl", "gold_pool_v2_20cand.jsonl", "gold_pool_v3_new.jsonl", "gold_pool_full_goldcrit.jsonl", "gold_pool_qwen.jsonl"):
    cp(f"outputs_results/{f}", f"data/gold/gold_set/legacy_pools/{f}")
for f in ("gold_pool_v3_rr.jsonl", "gold_pool_glm_qwen_v3.jsonl"):
    cp(f, f"data/gold/gold_set/legacy_pools/{f}")
# ── индекс ──
for f in ("faiss_text.index", "faiss_photo_mean.index", "places_metadata.csv", "bm25_cache.pkl", "manifest.json",
          "text_embeddings.npy", "photo_mean_embeddings.npy", "has_photo_mask.npy", "per_photo_embeddings.npy",
          "faiss_per_photo.index", "photo_index_map.csv"):
    cp(f"vectorized_output/{f}", f"{IDX}/{f}")
# ── обучение ──
for f in ("train_data.jsonl", "train_data_clean.jsonl"):
    cp(f"reranker_training/v1/{f}", f"artifacts/training/reranker/v1/{f}")
for f in ("train_bm25gold.jsonl", "train_bm25gold_debug.jsonl", "train_llm03_glm.jsonl", "train_llm03_qwen72b.jsonl",
          "train_llm03_qwen72b_debug.jsonl"):
    cp(f"reranker_training/v2/{f}", f"artifacts/training/reranker/v2/{f}")
cp("reranker_training/v2/train_llm03_debug.jsonl", "artifacts/training/reranker/v2/train_llm03_glm_debug.jsonl",
   "переименован: это debug-файл GLM (4606 запросов = train_llm03_glm)")
cp("reranker_training/v2/train_llm03.jsonl", "artifacts/training/reranker/pilot/train_llm03_llama31-8b_50q.jsonl",
   "переименован: смоук-пилот на 50 запросах (судья llama-3.1-8b)")
for f in ("train_llm03_glm.jsonl", "train_llm03_glm_debug.jsonl", "train_llm03_qwen72b.jsonl", "train_llm03_qwen72b_debug.jsonl"):
    cp(f"reranker_training/v3/{f}", f"artifacts/training/reranker/v3/{f}")
J, TJ = "judge_files", "artifacts/training/judge"
cp(f"{J}/judge_tasks.jsonl", f"{TJ}/tasks_train_thin.jsonl", "139 290 пар (4643 запроса × 30), документ thin")
cp(f"{J}/judge_cache_glm.jsonl", f"{TJ}/labels/glm-4.5-flash.jsonl", "→ арки v2-glm, v3-glm")
cp(f"{J}/judge_cache_qwen72b.jsonl", f"{TJ}/labels/qwen2.5-72b-awq.jsonl", "→ арки v2-qwen, v3-qwen")
for f in ("judge_cache_train__llama_3_1_8b_instant.jsonl", "judge_cache_train__llama_3_3_70b_versatile.jsonl",
          "judge_cache_train__qwen_qwen3_6_27b.jsonl"):
    cp(f"{J}/{f}", f"{TJ}/labels/pilot/{f}", "пилоты выбора судьи (Groq)")
# ── оценки судей (eval) ──
G, C, S = ("artifacts/evaluation/judge/gold", "artifacts/evaluation/judge/calibration", "artifacts/evaluation/judge/stress")
cp(f"{J}/judge_tasks_gold.jsonl", f"{G}/tasks_full100.jsonl", "задачи судьи для пула 67×100, документ judge")
cp(f"{J}/judge_cache_goldcrit_llama_cot.jsonl", f"{G}/labels/llama-3.3-70b-awq_cot.jsonl", "ОСНОВНЫЕ gold-оценки (q=qid)")
cp(f"{J}/judge_gold_llama_cot_bytext.jsonl", f"{G}/labels/llama-3.3-70b-awq_cot.bytext.jsonl", "те же оценки, q=текст")
cp(f"{J}/judge_gold_llama_cot_bytext.jsonl.cot.jsonl", f"{G}/labels/llama-3.3-70b-awq_cot.reasoning.jsonl", "рассуждения CoT")
cp(f"{J}/judge_gold_qwen72b_cot_bytext.jsonl", f"{G}/labels/qwen2.5-72b-awq_cot.bytext.jsonl")
cp(f"{J}/judge_cache_goldcrit_qwen72b.jsonl", f"{G}/labels/qwen2.5-72b-awq_nocot.jsonl", "без CoT, 7395 пар (6700 + 695 старых)")
cp(f"{J}/judge_gold_qwen72b_bytext.jsonl", f"{G}/labels/qwen2.5-72b-awq_nocot.bytext.subset.jsonl", "подмножество (2190) строкой выше, q=текст")
cp(f"{J}/judge_cache.jsonl", f"{G}/labels/llama-3.3-70b-versatile-groq.jsonl", "Groq, ранняя рубрика, документ thin; база calib_200_key")
cp(f"{J}/judge_tasks_calib200.jsonl", f"{C}/tasks_calib200.jsonl", "brief побайтно = что видел человек")
cp(f"{J}/judge_cache_calib200_cot.jsonl", f"{C}/labels/qwen2.5-72b-awq_cot.jsonl")
cp(f"{J}/judge_calib200_cot_bytext.jsonl.cot.jsonl", f"{C}/labels/qwen2.5-72b-awq_cot.reasoning.jsonl")
cp(f"{J}/judge_cache_calib200_llama_cot.jsonl", f"{C}/labels/llama-3.3-70b-awq_cot.jsonl")
cp(f"{J}/judge_calib200_llama_cot_bytext.jsonl.cot.jsonl", f"{C}/labels/llama-3.3-70b-awq_cot.reasoning.jsonl")
cp(f"{J}/judge_stress_llama_cot_bytext.jsonl", f"{S}/labels/llama-3.3-70b-awq_cot.bytext.jsonl")
cp(f"{J}/judge_stress_llama_cot_bytext.jsonl.cot.jsonl", f"{S}/labels/llama-3.3-70b-awq_cot.reasoning.jsonl")
cp("outputs_results/judge_cache_llama70b.jsonl", "artifacts/evaluation/judge/legacy_evalllm/labels/llama-3.3-70b-versatile-groq.jsonl")
cp("outputs_results/judge_cache_full_llama8b.jsonl", "artifacts/evaluation/judge/legacy_evalllm/labels/llama-3.1-8b-instant-groq.jsonl")
# ── тяжёлые выходы экспериментов ──
for f in ("run1.jsonl", "run2.jsonl", "run3.jsonl", "perm.jsonl"):
    cp(f"stability_4459/{f}", f"artifacts/evaluation/runs/EXP-017/{f}", "задача Slurm 4459")
    cp(f"stability_4459/{f}.cot.jsonl", f"artifacts/evaluation/runs/EXP-017/{f[:-6]}.reasoning.jsonl")
for f in ("run_off.jsonl", "run_on.jsonl", "judge_tasks_stress.jsonl", "judge_tasks_stress.jsonl.meta.json", "judge_queries_stress.jsonl"):
    cp(f"results/stress_runs/{f}", f"artifacts/evaluation/runs/EXP-026/{f}")
# ── мелкие результаты → папки экспериментов (git) ──
for arm in ("frozen", "v1", "v2-bm25gold", "v2-glm", "v2-qwen", "v3-glm", "v3-qwen"):
    cp(f"results/ablation_prod_{arm}.json", f"{EXP[24]}/ablation_prod_{arm}.json")
for arm in ("v1", "v2-bm25gold", "v2-glm", "v2-qwen", "v3-glm", "v3-qwen"):
    cp(f"results/ablation_raw_{arm}.json", f"{EXP[23]}/ablation_raw_{arm}.json")
cp("results/ablation_prod.md", f"{EXP[24]}/ablation_prod.md")
cp("results/ablation_raw.md", f"{EXP[23]}/ablation_raw.md", "строка frozen — только тут (json на кластере)")
cp("results/calib_kappa_cot_bytext.json", f"{EXP[18]}/calib_kappa_cot_bytext.json.EMPTY",
   "НЕВЕРНЫЙ ПРОГОН: n=0 (кэш q=текст подан в скрипт, ждущий q=qid)")
cp("results/calib_kappa_rich_cot.json", f"{EXP[18]}/calib_kappa_rich_cot.json")
cp("results/calib_kappa_rich_llama_cot.json", f"{EXP[19]}/calib_kappa_rich_llama_cot.json")
cp("results/calib_kappa_rich_llama_cot_audited.json", f"{EXP[21]}/calib_kappa_rich_llama_cot_audited.json")
cp("results/calib_kappa_rich_qwen_cot_audited.json", f"{EXP[21]}/calib_kappa_rich_qwen_cot_audited.json.INVALID",
   "НЕВЕРНО: посчитан на НЕаудированных метках (mean_human 2.015); на аудированных κ Qwen = 0.477")
cp("rrf_sweep.json", f"{EXP[6]}/rrf_sweep.json")
cp("outputs_results/result.json", f"{EXP[1]}/result.json")
cp("outputs_results/experiments_log.csv", f"{EXP[1]}/experiments_log.csv")
for f in ("judge_results_llama70b.json", "judge_results_llama8b.json"):
    cp(f"outputs_results/{f}", f"{EXP[7]}/{f}")
# ── ноутбуки, документы, прочее неотслеживаемое ──
cp("notebookes/baseline.ipynb", "research/notebooks/baseline_with_outputs.ipynb", "оригинал с выходами (в git — без выходов)")
cp("notebookes/danya_pro_analysis.ipynb", "research/notebooks/danya_pro_analysis.ipynb", "был неотслеживаемым")
cp("CLAUDE.md", "docs/history/CLAUDE_2026-10-22.md", "дословно")
cp("README.md", "docs/history/README_2026-10-02.md", "дословно, устарел")
cp("docs/architecture_review.md", "docs/history/architecture_review_2026-10-21.md")
cp("docs/old/CLAUDE_CODE_TASKS.md", "docs/history/CLAUDE_CODE_TASKS.md")
cp("docs/old/CLAUDE_CODE_TASKS_hard_negatives.md", "docs/history/CLAUDE_CODE_TASKS_hard_negatives.md")
cp("docs/old/calibration_plan.md", "docs/methodology/calibration_plan.md", "пред-регистрация калибровки; на него ссылаются скрипты")
cp("docs/why_index_frozen.md", "docs/architecture/why_index_frozen.md")
cp("frontend-html/README.md", "apps/web/README.md")
cp("frontend-html/fixtures.json", "apps/web/fixtures.json", "УСТАРЕЛ: собран до карты Часы/Аспекты в git")
for f in sorted((OLD / "papers").glob("*.pdf")):
    cp(f"papers/{f.name}", f"docs/references/papers/{f.name}")
cp(".env", ".env", "секреты: только локально, вне git и DVC")


def md5(p, buf=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(buf), b""):
            h.update(b)
    return h.hexdigest()


rows, n_mv, n_cp = [], 0, 0
for o, n, how, note in M:
    dst = NEW / n
    dst.parent.mkdir(parents=True, exist_ok=True)
    if how == "git_mv":
        src_new = NEW / o
        assert src_new.exists(), f"нет в копии: {o}"
        subprocess.run(["git", "mv", o, n], check=True)
        h_old, h_new = md5(OLD / o), md5(dst)
        n_mv += 1
    else:
        src = OLD / o
        assert src.exists(), f"нет в исходном проекте: {o}"
        assert not dst.exists(), f"уже есть: {n}"
        subprocess.run(["cp", "-c", str(src), str(dst)], check=True)   # клон APFS: без лишнего места
        h_old, h_new = md5(src), md5(dst)
        n_cp += 1
    assert h_old == h_new, f"md5 не совпал: {o} → {n}"
    rows.append({"old_path": o, "new_path": n, "method": how, "bytes": dst.stat().st_size, "md5": h_new, "note": note})

out = NEW / "research/reports/migration_data_map.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
tot = sum(r["bytes"] for r in rows)
print(f"git mv: {n_mv}, скопировано: {n_cp}, всего {len(rows)} файлов, {tot/2**30:.2f} ГБ; md5 совпали у всех → {out.relative_to(NEW)}")
