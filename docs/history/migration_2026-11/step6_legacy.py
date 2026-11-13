# -*- coding: utf-8 -*-
"""Этап 6: прошлые эксперименты (E01–E27 из аудита) → research/experiments/<категория>/EXP-XXX-*/ + реестр.
Ничего не выдумываем: числа — из файлов результатов (путь в metrics.json → source) или из заметок
(docs/history/CLAUDE_2026-10-22.md) с пометкой; неизвестное — 'unknown'/'legacy'."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path.cwd()
assert ROOT.name == "place-recommendation"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from tools.experiments import registry                              # noqa: E402
from tools.experiments.manifest import config_hash, inputs_info     # noqa: E402

NOTES = "docs/history/CLAUDE_2026-10-22.md"
LEG = "не фиксировалась (legacy: эксперимент проведён до введения протокола; формулировка не восстанавливается)"
MODELS = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))
RR = {k: v["revision"] for k, v in MODELS["rerankers"].items()}
JINA = MODELS["encoders"]["jina-clip-v2"]["revision"]
ARMS = ["frozen", "v1", "v2-bm25gold", "v2-glm", "v2-qwen", "v3-glm", "v3-qwen"]
HEAD_NOTE = ("SHA подтверждены: головы веток HF не двигались после 2026-08-04 (даты — configs/models.yaml)")


def sha(short):
    return subprocess.run(["git", "rev-parse", short], capture_output=True, text=True, check=True).stdout.strip()


def J(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def pick(m, keys=("success@1", "map@10", "mrr@10", "precision@10", "ndcg_bin@10", "ndcg_graded@10", "recall@100")):
    return {k: round(m[k], 4) for k in keys if k in m}


R = lambda cat, slug: f"research/experiments/{cat}/{slug}/results"
ABL = {doc: {arm: pick(J(f"{R('reranking', f'EXP-0{n}-ablation-{doc}-doc')}/ablation_{doc}_{arm}.json")["metrics"])
             for arm in ARMS if (ROOT / f"{R('reranking', f'EXP-0{n}-ablation-{doc}-doc')}/ablation_{doc}_{arm}.json").exists()}
       for doc, n in (("prod", 24), ("raw", 23))}
# frozen на документе raw — JSON остался на кластере, строка есть в ablation_raw.md
ABL["raw"]["frozen"] = {"success@1": 0.8209, "map@10": 0.7766, "mrr@10": 0.8984, "precision@10": 0.8328,
                        "ndcg_bin@10": 0.8457, "ndcg_graded@10": 0.7267, "recall@100": 1.0}


def kappa(path):
    k = J(path)["kappa"]
    return {s: {"kappa": k[s]["kappa"], "binary_kappa": k[s].get("binary_kappa"), "ci95": k[s].get("ci95"),
                "mean_judge": k[s].get("mean_judge"), "mean_human": k[s].get("mean_human"), "n": k[s].get("n")}
            for s in k}


def grade_dist(path):
    from collections import Counter
    c = Counter(json.loads(l)["g"] for l in open(ROOT / path, encoding="utf-8") if l.strip())
    n = sum(c.values())
    return {"pairs": n, **{f"share_g{g}": round(c[g] / n, 4) for g in sorted(c)}}


def lines(path):
    return sum(1 for l in open(ROOT / path, encoding="utf-8") if l.strip())


# ── восстановленные из истории git файлы результатов ──
def from_history(commit, path, dest):
    d = ROOT / dest
    d.parent.mkdir(parents=True, exist_ok=True)
    d.write_bytes(subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, check=True).stdout)


from_history("f78d2f0", "results/calib_kappa.json", f"{R('evaluation', 'EXP-013-calibration-anchor-v1')}/calib_kappa_2026-08-03.json")
from_history("b81efce", "results/calib_kappa.json", f"{R('evaluation', 'EXP-014-calibration-qwen-nocot')}/calib_kappa_2026-09-04.json")

GOLD = ["data/gold/gold_set/gold_queries.jsonl", "data/gold/gold_set/gold_pool_full100.jsonl"]
LLAMA_GOLD = "artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.jsonl"
CAL = ["data/gold/calibration/calib_200_key.jsonl"]

E = []   # описания экспериментов


def add(**kw):
    E.append(kw)


add(id="EXP-001", slug="encoder-choice", cat="retrieval", legacy="E01", date="2026-06-10",
    q="Какой текстовый энкодер лучше находит место по запросу: jina-clip-v2, bge-m3 или multilingual-e5-large?",
    hyp=LEG, mot="Выбор энкодера для семантической ветки ретрива; у jina — мультиязычность, контекст 8192 и общее пространство с фото.",
    base="multilingual-e5-large (e5-large)", data="«Отзыв как запрос»: 300 запросов; корпус — data/processed/places_merged.csv (7192 места).",
    meth="Для каждого запроса — одно релевантное место (то, из чьего отзыва взят запрос); recall@1/5/10, mrr@10, nDCG@10.",
    setup="research/notebooks/vlms_comparison.ipynb (ячейки 5–8), research/legacy_code/utils/eval_vlm.py, Colab; журнал — results_utils.log_experiment.",
    metr="nDCG@10 — главная; recall@k и mrr@10 — вспомогательные (один релевантный документ).",
    res="nDCG@10: jina-clip-v2 0.2859, bge-m3 0.2535, e5-large 0.2283 (results/result.json). В выводе ноутбука: e5 с префиксом query — 0.261.",
    anal="jina лидирует по всем метрикам; разрыв с bge-m3 — 0.03 nDCG@10.",
    concl="В прод взят jina-clip-v2 (его же векторами построен индекс).",
    lim="«Отзыв как запрос» протекает (отзыв дословно лежит в корпусе) — абсолюты завышены, сравнение энкодеров между собой — по относительному порядку; один релевантный на запрос; версии кода и данных не записаны.",
    repro="Невоспроизводимо командой: ноутбук импортирует модули, которых нет в репо (encoders_no_st). Код — research/notebooks/vlms_comparison.ipynb, research/legacy_code/utils/.",
    metrics={"variants": J(f"{R('retrieval', 'EXP-001-encoder-choice')}/result.json")},
    source={"variants": "results/result.json (= results/experiments_log.csv)"},
    inputs=["data/processed/places_merged.csv"], encoder="jina-clip-v2", reranker=None, hardware="Colab (GPU)",
    notes="числа — из файла; протекание отзыв→корпус")

add(id="EXP-002", slug="retrieval-modalities", cat="retrieval", legacy="E02", date="2026-06-17",
    q="Что даёт каждая ветка ретрива (текст, фото, BM25) и их слияние RRF?",
    hyp=LEG, mot="Понять вклад веток перед слиянием и выбрать способ оценки.",
    base="текстовая ветка (jina)", data="(а) «отзыв как запрос»; (б) data/gold/legacy/eval_llm.json — 160 коротких запросов, сгенерированных LLM, по одному релевантному месту.",
    meth="Ранги каждой ветки и RRF-слияния → recall@k, mrr@10, nDCG@10.",
    setup="research/notebooks/vlms_comparison.ipynb (ячейки 16–19), research/legacy_code/utils/eval_modalities.py.",
    metr="nDCG@10, recall@100 (потолок для реранкера).",
    res="На «отзыве как запросе» BM25 recall@1 = 0.973 — протекание. На eval_llm: nDCG@10 текст 0.203, BM25 0.314, всё (RRF) 0.264; recall@100 RRF 0.80.",
    anal="Высокий BM25 на «отзыве как запросе» — артефакт дословного совпадения, а не качество.",
    concl="Отказ от «отзыва как запроса» → held-out и LLM-набор eval_llm; в проде — RRF всех веток.",
    lim="Числа — только из вывода ноутбука (12-строчный журнал в Colab не скачан); один релевантный на запрос.",
    repro="Невоспроизводимо командой (ноутбук на глобалях Colab). Код — research/notebooks/vlms_comparison.ipynb.",
    metrics={"variants": {"text": {"ndcg@10": 0.203}, "bm25": {"ndcg@10": 0.314}, "all_rrf": {"ndcg@10": 0.264, "recall@100": 0.80}},
             "review_as_query": {"bm25_recall@1": 0.973}},
    source={"variants": "вывод research/notebooks/vlms_comparison.ipynb (ячейки 16–19)"},
    inputs=["data/gold/legacy/eval_llm.json", "artifacts/indexes/jina-clip-v2/places_metadata.csv"], encoder="jina-clip-v2", reranker=None,
    hardware="Colab (GPU)", notes="числа только в выводе ноутбука")

add(id="EXP-003", slug="frozen-reranker-evalllm", cat="reranking", legacy="E03", date="2026-06 (конец)",
    q="Насколько cross-encoder bge-reranker-v2-m3 без дообучения улучшает выдачу ретривера?",
    hyp=LEG, mot="Решить, нужен ли этап реранка.", base="ретривер (RRF всех веток) без реранка",
    data="data/gold/legacy/eval_llm.json (160 запросов, один релевантный).", meth="Реранк пула ретривера → recall@1/10/100, mrr@10, nDCG@10.",
    setup="pipelines/data/indexing/baseline.ipynb (ячейки 33–34 в оригинале с выходами: research/notebooks/baseline_with_outputs.ipynb).",
    metr="nDCG@10 — главная.", res="nDCG@10: ретривер 0.2643 → +bge (frozen) 0.4262; recall@10 0.4188 → 0.5750; recall@100 0.8000 → 0.8250.",
    anal="Реранк почти удваивает recall@1 (0.1437 → 0.2875).", concl="Каскад retrieve → rerank оставлен.",
    lim="Один релевантный на запрос (метрики занижены, разрешение — 1 запрос из 160); версии не записаны.",
    repro="Ячейки ноутбука; часть функций (make_doc_fn, evaluate_rerank) из кода удалена — нужен код из истории git.",
    metrics={"variants": {"retriever": {"recall@1": 0.1437, "recall@10": 0.4188, "recall@100": 0.8000, "mrr@10": 0.2171, "ndcg@10": 0.2643},
                          "frozen": {"recall@1": 0.2875, "recall@10": 0.5750, "recall@100": 0.8250, "mrr@10": 0.3792, "ndcg@10": 0.4262}}},
    source={"variants": f"{NOTES} (таблица «Статус»); вывод ноутбука"},
    inputs=["data/gold/legacy/eval_llm.json"], encoder="jina-clip-v2", reranker="frozen", hardware="Colab (GPU)",
    notes="числа из заметок и вывода ноутбука")

add(id="EXP-004", slug="reranker-ft-v1", cat="reranking", legacy="E04", date="2026-06…07",
    q="Даёт ли дообучение реранкера (арка v1) прирост поверх готового?", hyp=LEG,
    mot="Проверить, окупается ли дообучение на собственных данных.", base="EXP-003:frozen",
    data="Обучение: artifacts/training/reranker/v1/train_data_clean.jsonl (4652 триплета, запросы сгенерированы Qwen2.5-72B). Оценка: eval_llm.json.",
    meth="FlagEmbedding, групповой softmax-CE (1 pos + 7 neg).",
    setup="8×H100: bf16, эфф. батч 32, passage 512 (research/legacy_code/02_train_reranker.sh). Kaggle T4: fp32, эфф. батч 16, passage 256, lr 6e-5, 2 эпохи.",
    metr="nDCG@10 на eval_llm.", res="nDCG@10: H100 0.494; Kaggle T4 0.4667 против frozen 0.4262 (+9.5%); recall@10 0.6438, recall@100 0.8375, mrr@10 0.4106 (T4).",
    anal="Прирост согласован по метрикам, но eval одно-релевантный.", concl="Позже на gold (EXP-024) v1 — худшая арка: вывод «+9.5%» не подтвердился.",
    lim="Веса H100 потеряны (сервер забрали); на T4 fp16 расходился (loss 2.079 = ln 8) → fp32; версии данных и кода не записаны.",
    repro="Kaggle-рецепт описан в docs/history; обучение — pipelines/training/reranker/train_reranker_a100.sbatch (рецепт A100), модель v1 — HF Tsanami/bge-reranker-msk-ft@731797e0.",
    metrics={"variants": {"v1_kaggle_t4": {"recall@1": 0.3000, "recall@10": 0.6438, "recall@100": 0.8375, "mrr@10": 0.4106, "ndcg@10": 0.4667},
                          "v1_h100": {"ndcg@10": 0.494}, "frozen": {"ndcg@10": 0.4262}}},
    source={"variants": f"{NOTES} (таблица «Статус»)"},
    inputs=["artifacts/training/reranker/v1/train_data_clean.jsonl", "data/gold/legacy/eval_llm.json"], encoder="jina-clip-v2", reranker="v1",
    hardware="8×H100 (потерян) и Kaggle T4", notes="числа только в заметках; веса H100 утеряны")

add(id="EXP-005", slug="encoder-finetuning", cat="retrieval", legacy="E05", date="2026-06-22…07-05",
    q="Даёт ли дообучение би-энкодера (jina, bge-m3) прирост end-to-end?", hyp=LEG,
    mot="Ретривер задаёт потолок реранкера (recall@100).", base="frozen jina-clip-v2",
    data="artifacts/training/reranker/v1/train_data_clean.jsonl.", meth="Дообучение энкодера, переиндексация, сравнение end-to-end.",
    setup="pipelines/training/encoder/04_train_encoder.py, 04b_train_encoder_bge.sh, pipelines/data/indexing/05_reindex.py (ветка git exp/encoders_finetuning).",
    metr="recall@100 ретривера и итог после реранка.", res="Чисел не сохранилось. Вывод в заметках: «frozen ≡ дообученный end-to-end, recall@100 не двигался».",
    anal="Реранкер пересчитывает пул заново, поэтому выигрыш энкодера не доходит до выдачи.", concl="В прод — frozen jina-clip-v2.",
    lim="Невоспроизводимо: чисел нет, веса утеряны.", repro="Невоспроизводимо (нет чисел и весов); код — pipelines/training/encoder/.",
    metrics={"metrics": {"numbers": "не сохранились"}}, source={"metrics": f"{NOTES} — только вывод"},
    inputs=[], encoder="jina-clip-v2", reranker=None, hardware="8×H100 (потерян)", notes="чисел нет")

r = J(f"{R('retrieval', 'EXP-006-rrf-sweep')}/rrf_sweep.json")
best = max(r["results"], key=lambda x: x["recall@100"])
add(id="EXP-006", slug="rrf-sweep", cat="retrieval", legacy="E06", date="2026-07-05",
    q="Двигают ли веса веток, константа и глубина RRF потолок ретривера (recall@100)?", hyp=LEG,
    mot="Перед тюнингом реранкера проверить, не теряет ли кандидатов слияние.", base="веса {semantic 1, fulltext 1, photo 0.4}, пул 100",
    data="data/gold/legacy/eval_llm.json (160 запросов).", meth="Сетка из 189 конфигураций → recall@10/100/150/200, nDCG@10.",
    setup="09_rrf_sweep.py (удалён в ed5553a, есть в истории git; ветка exp/sweep_rrf).", metr="recall@100 — потолок реранкера.",
    res=f"recall@100 по сетке: {min(x['recall@100'] for x in r['results'])}–{best['recall@100']}; лучшая — semantic 1, fulltext 1, photo 0.5, c=30, глубина 200 (nDCG@10 {best['ndcg@10']}); база — 0.80.",
    anal="Лучшая конфигурация выше базы на 0.006 (≈1 запрос из 160) — в пределах шума; плохие конфигурации теряют до 0.14. В заметках диапазон записан неверно (0.775–0.806).",
    concl="Веса RRF — не рычаг; разумный дефолт c=30, photo 0.5 (в configs/pipeline.yaml так и остался photo 0.4 — рекомендация не применена).",
    lim="Один релевантный на запрос; код удалён из рабочего дерева.", repro="git show ed5553a^:scripts/09_rrf_sweep.py; входы — индекс и eval_llm.json.",
    metrics={"metrics": {"n_configs": len(r["results"]), "min_recall@100": min(x["recall@100"] for x in r["results"]),
                         "max_recall@100": best["recall@100"], "base_recall@100": r["base"]["metrics"]["recall@100"]},
             "best_config": {k: best[k] for k in ("retrieval_k", "w_sem", "w_ft", "w_photo", "rrf_c")}},
    source={"metrics": "results/rrf_sweep.json"}, inputs=["data/gold/legacy/eval_llm.json"], encoder="jina-clip-v2", reranker=None,
    hardware="мак (MPS/CPU)", commit_hint="ed5553a^", notes="диапазон в заметках неверен, исправлен по файлу")

j70, j8 = J(f"{R('evaluation', 'EXP-007-llm-judge-evalllm')}/judge_results_llama70b.json"), J(f"{R('evaluation', 'EXP-007-llm-judge-evalllm')}/judge_results_llama8b.json")
add(id="EXP-007", slug="llm-judge-evalllm", cat="evaluation", legacy="E07", date="2026-07-06…07",
    q="Кто лучше по оценкам LLM-судьи (graded nDCG@5) на eval_llm: готовый или дообученный реранкер? Пригоден ли судья 8b?", hyp=LEG,
    mot="Один релевантный на запрос занижает метрики; судья оценивает весь топ.", base="frozen bge-reranker-v2-m3",
    data="data/gold/legacy/eval_llm.json (160 запросов), топ-5 каждого реранкера.", meth="Groq-судья ставит 0–3 каждой паре; graded nDCG@5.",
    setup="08_llm_judge.py в режиме eval_llm (режим удалён 2026-09-28, есть в истории git).", metr="graded nDCG@5.",
    res=f"70B: frozen {j70['graded_ndcg']['frozen']} против ft {j70['graded_ndcg']['ft']} (70 побед / 70 поражений / 20 ничьих); 8B: frozen {j8['graded_ndcg']['frozen']} против ft {j8['graded_ndcg']['ft']}.",
    anal="Победы и поражения поровну: разницы нет. Знаковый тест в заметках — p = 0.53; пересчёт по 70/70/20 даёт p ≈ 1.0.",
    concl="На eval_llm дообучение не лучше готового; вердикт 8b («frozen сильно лучше») на 70b не воспроизвёлся.",
    lim="Какая ревизия «ft» — не записано (вероятно v1, коммит 731797e0); топ-5 — малая глубина.",
    repro="git show 55c60b0^:scripts/08_llm_judge.py (режим eval_llm); кэши — artifacts/evaluation/judge/legacy_evalllm/.",
    metrics={"variants": {"llama70b_frozen": {"graded_ndcg@5": j70["graded_ndcg"]["frozen"]}, "llama70b_ft": {"graded_ndcg@5": j70["graded_ndcg"]["ft"]},
                          "llama8b_frozen": {"graded_ndcg@5": j8["graded_ndcg"]["frozen"]}, "llama8b_ft": {"graded_ndcg@5": j8["graded_ndcg"]["ft"]}}},
    source={"variants": "results/judge_results_llama{70b,8b}.json"},
    inputs=["data/gold/legacy/eval_llm.json", "artifacts/evaluation/judge/legacy_evalllm/labels/llama-3.3-70b-versatile-groq.jsonl",
            "artifacts/evaluation/judge/legacy_evalllm/labels/llama-3.1-8b-instant-groq.jsonl"], encoder="jina-clip-v2", reranker="frozen",
    hardware="Groq API", notes="p знакового теста в заметках неверен")

add(id="EXP-008", slug="judge-8b-vs-70b", cat="evaluation", legacy="E08", date="2026-07-07",
    q="Можно ли судить дешёвой llama-3.1-8b вместо 70b?", hyp=LEG, mot="Суточный лимит Groq на 70b — главная стенка разметки.",
    base="llama-3.3-70b (эталон)", data="Пары eval_llm, оценённые обоими судьями (artifacts/evaluation/judge/legacy_evalllm/labels/).",
    meth="Квадратичная κ между судьями, распределение оценок.", setup="pipelines/evaluation/calibration/calibrate_judge.py (вывод только на экран).",
    metr="quadratic κ, доля оценок 0/3.", res="κ(8b, 70b) = 0.36; 76% оценок 8b — 0 или 3 (середина шкалы разрушена); 8% заведомо релевантных pid обнулены.",
    anal="8b не различает 1 и 2 — для graded-метрик непригодна.", concl="Судья — минимум 70b-класс; согласие судей мерить до доверия вердикту.",
    lim="Числа — только в заметках (скрипт печатал на экран); пересчёт из кэшей — в плане (EXP-008, повторный прогон).",
    repro="python pipelines/evaluation/calibration/calibrate_judge.py --ref <70b> --cand <8b> (кэши в artifacts/evaluation/judge/legacy_evalllm/labels/).",
    metrics={"metrics": {"quadratic_kappa": 0.36, "share_extreme_8b": 0.76}}, source={"metrics": NOTES},
    inputs=["artifacts/evaluation/judge/legacy_evalllm/labels/llama-3.3-70b-versatile-groq.jsonl",
            "artifacts/evaluation/judge/legacy_evalllm/labels/llama-3.1-8b-instant-groq.jsonl"], encoder=None, reranker=None,
    hardware="мак (CPU)", notes="числа только в заметках; пересчитываемо")

TR = "artifacts/training/reranker"
counts = {n: lines(f"{TR}/{p}") for n, p in (("v1_clean", "v1/train_data_clean.jsonl"), ("v1_raw", "v1/train_data.jsonl"),
                                             ("v2_bm25gold", "v2/train_bm25gold.jsonl"), ("v2_glm", "v2/train_llm03_glm.jsonl"),
                                             ("v2_qwen", "v2/train_llm03_qwen72b.jsonl"), ("v3_glm", "v3/train_llm03_glm.jsonl"),
                                             ("v3_qwen", "v3/train_llm03_qwen72b.jsonl"))}
add(id="EXP-009", slug="train-negatives", cat="data", legacy="E09", date="2026-06-19…08-04",
    q="Из чего собирать негативы для обучения реранкера: оценки LLM-судьи, BM25+Gold, добор случайными или низкоранговыми кандидатами?", hyp=LEG,
    mot="Негативы определяют, чему учится реранкер; добор не из реального кандидатогенератора даёт сдвиг распределения на инференсе (требование руководителя).",
    base="v1: негативы из исходной генерации (Qwen2.5-72B)", data="Запросы train_data_clean (не пересекаются с eval/gold); кандидаты — ретривер топ-30; оценки — GLM-4.5-Flash и Qwen2.5-72B.",
    meth="pos = оценка 3; hard neg = оценка ≤ 1 по рангу ретривера; добор — v2: случайные из корпуса, v3: низкоранговые нули ретривера (ранги 31–100); BM25+Gold — 4 BM25 + 3 позитива других запросов.",
    setup="pipelines/training/triplets/{01_build_train_data,01b_neg_bm25_gold,build_triplets}.py, sanitize_train_data.py; ноутбук research/notebooks/EDA_traindata.ipynb.",
    metr="число триплетов, доля добора, коллизии pos/neg.",
    res=f"Триплетов: v1 {counts['v1_raw']} → после чистки {counts['v1_clean']} (коллизии pos/neg 27%); v2-bm25gold {counts['v2_bm25gold']}; v2/v3-glm {counts['v2_glm']}; v2/v3-qwen {counts['v2_qwen']}. Добор случайными в v2 — до 81% у qwen (баг); в v3 у qwen ~60/40 (разметка/добор).",
    anal="Случайный добор — off-distribution; v3 исправляет это добором из хвоста того же кандидатогенератора.",
    concl="Рецепт v3 (candgen-only) — текущий; влияние на качество — EXP-023/024.",
    lim="Доли добора — из заметок (пересчитываются из *_debug.jsonl — в плане); код v2-добора и v3 до 2026-10 не сохранился → триплеты v2/v3 не пересобрать из текущего кода.",
    repro="Триплеты — artifacts/training/reranker/; оценки судей — artifacts/training/judge/labels/.",
    metrics={"metrics": {f"triplets_{k}": v for k, v in counts.items()}}, source={"metrics": "подсчёт строк файлов artifacts/training/reranker/ (2026-11-13)"},
    inputs=[f"{TR}/v1", f"{TR}/v2", f"{TR}/v3"], encoder="jina-clip-v2", reranker=None, hardware="Groq / Z.ai API, A100 (Qwen)",
    notes="доли добора — из заметок")

add(id="EXP-010", slug="reranker-arms-training", cat="reranking", legacy="E10", date="2026-07-22…08-04",
    q="Обучить арки абляции источников негативов единым рецептом.", hyp=LEG, mot="Чтобы различие арок было только в данных.",
    base="v1 (Kaggle-рецепт)", data="Триплеты EXP-009 (artifacts/training/reranker/v2, v3).",
    meth="FlagEmbedding; групповой softmax-CE, train_group_size 8.",
    setup="pipelines/training/reranker/train_reranker_a100.sbatch: A100 bf16, passage 512, батч 8 × накопление 4 = 32, lr 6e-5, 2 эпохи, seed 42.",
    metr="(обучение; качество — EXP-012/016/023/024)", res="Модели на HF Tsanami/bge-reranker-msk-ft: " + "; ".join(f"{a} → {RR[a][:10]}" for a in ARMS[2:]) + ".",
    anal="—", concl="Пять арок для абляции.", lim="Ни в одну ревизию не записан train_data_meta.json (сайдкар появился 2026-09-28); сообщение коммита везде «v2-llm03».",
    repro="TRAIN_DATA=<триплеты> OUTPUT_DIR=… HF_REVISION=<арка> sbatch pipelines/training/reranker/train_reranker_a100.sbatch",
    metrics={"variants": {a: {"train_triplets": counts.get(f"{a.replace('-', '_').replace('v2_qwen', 'v2_qwen')}", None)} for a in []} or
             {"v2-bm25gold": {"train_triplets": counts["v2_bm25gold"]}, "v2-glm": {"train_triplets": counts["v2_glm"]},
              "v2-qwen": {"train_triplets": counts["v2_qwen"]}, "v3-glm": {"train_triplets": counts["v3_glm"]}, "v3-qwen": {"train_triplets": counts["v3_qwen"]}}},
    source={"variants": "подсчёт строк триплетов"}, inputs=[f"{TR}/v2", f"{TR}/v3"], encoder=None, reranker="v3-glm", hardware="Slurm A100 80GB",
    reranker_revisions={a: RR[a] for a in ARMS[2:]}, notes=HEAD_NOTE)

add(id="EXP-011", slug="gold-v1-20cand", cat="evaluation", legacy="E11", date="2026-07-22",
    q="Можно ли собрать gold-набор для сравнения реранкеров разметкой LLM, без ручной (решение руководителя)?", hyp=LEG,
    mot="eval_llm (один релевантный) не различает реранкеры.", base="eval_llm.json",
    data="67 запросов (24 широких / 29 узких / 14 трудных) × 20 кандидатов = 1340 пар (data/gold/gold_set/legacy_pools/gold_pool_v2_20cand.jsonl).",
    meth="Пул из ретриверов и реранкеров; Groq llama-3.3-70b ставит 0–3 по рубрике configs/evaluation/gold_criteria.md (ранняя версия).",
    setup="pipelines/evaluation/gold/06_build_gold_pool.py, pipelines/evaluation/judge/08_llm_judge.py (мультиаккаунт Groq).",
    metr="распределение оценок (живая середина = судья различает).",
    res="Доли оценок в кэше судьи: " + ", ".join(f"{k[-1]}: {v:.0%}" for k, v in grade_dist("artifacts/evaluation/judge/gold/labels/llama-3.3-70b-versatile-groq.jsonl").items() if k.startswith("share")) + " (в заметках для 1340 пар: 20/16/30/34%).",
    anal="Середина шкалы живая (в отличие от 8b) — судья дискриминирует.", concl="Gold на LLM-разметке принят; позже расширен до полного пула (EXP-015).",
    lim="Пул 20 на запрос → покрытие новых арок неполное (EXP-012); кэш судьи содержит больше пар, чем пул v2 (2029).",
    repro="06 → gold_pool_to_tasks → 08 (Groq).",
    metrics={"metrics": grade_dist("artifacts/evaluation/judge/gold/labels/llama-3.3-70b-versatile-groq.jsonl")},
    source={"metrics": "подсчёт по artifacts/evaluation/judge/gold/labels/llama-3.3-70b-versatile-groq.jsonl"},
    inputs=["data/gold/gold_set/legacy_pools/gold_pool_v2_20cand.jsonl", "artifacts/evaluation/judge/gold/labels/llama-3.3-70b-versatile-groq.jsonl"],
    encoder="jina-clip-v2", reranker=None, hardware="Groq API", notes="")

add(id="EXP-012", slug="gold-ablation-groq", cat="reranking", legacy="E12", date="2026-07…08",
    q="Какие источники негативов лучше (первая абляция на gold с судьёй Groq-70B)?", hyp=LEG, mot="Первое сравнение арок на gold.", base="frozen",
    data="Gold (67 запросов), объединённый пул ~300 мест (до среза пула), тонкая карточка места.", meth="MAP@10 по оценкам судьи.",
    setup="старый 07_eval_gold.py.", metr="MAP@10.", res="MAP@10: v2-glm 0.810, v2-qwen 0.780, frozen 0.672, v2-bm25gold 0.528, v1 0.485.",
    anal="Покрытие оценками 52–78% → непокрытые места считались нерелевантными, метрики занижены неравномерно.",
    concl="Устарело: заменено EXP-016/023/024 (полный пул, 100% покрытие).", lim="Несравнимо с поздними таблицами; файлов результатов нет.",
    repro="Невоспроизводимо в исходном виде (код до среза пула).", metrics={"variants": {"v2-glm": {"map@10": 0.810}, "v2-qwen": {"map@10": 0.780},
    "frozen": {"map@10": 0.672}, "v2-bm25gold": {"map@10": 0.528}, "v1": {"map@10": 0.485}}}, source={"variants": f"{NOTES} («СТАРАЯ таблица»)"},
    inputs=[], encoder="jina-clip-v2", reranker="v2-glm", hardware="мак/кластер", reranker_revisions={a: RR[a] for a in ARMS}, notes="числа только в заметках; покрытие < 100%")

k13 = kappa(f"{R('evaluation', 'EXP-013-calibration-anchor-v1')}/calib_kappa.json")
add(id="EXP-013", slug="calibration-anchor-v1", cat="evaluation", legacy="E13", date="2026-08-03 (пересчёт 2026-09-14)",
    q="Насколько LLM-судья (Groq llama-3.3-70b) согласуется с человеком?", hyp="Согласие достаточное для доверия судье: quadratic κ ≥ 0.6 (порог из пред-регистрации docs/methodology/calibration_plan.md).",
    mot="Gold размечает только LLM — нужен якорь доверия.", base="человек (якорь)",
    data="200 пар (страт A — 120 случайных, страт B — 80 пограничных g∈{1,2}), тонкая карточка; data/gold/calibration/{calib_200,calib_200_key,human_labels}.jsonl.",
    meth="Слепая ручная разметка (annotate_calib.py), κ с бутстрап-ДИ по запросам.", setup="select_calib_pairs.py → annotate_calib.py → calc_calib_kappa.py.",
    metr="quadratic κ (главная), binary κ при пороге g≥2.", res=f"κ (все 200) = {k13['all_200']['kappa']} [95% ДИ {k13['all_200']['ci95'][0]}; {k13['all_200']['ci95'][1]}], binary κ {k13['all_200']['binary_kappa']}; страт A {k13['stratum_A_headline']['kappa']}, страт B {k13['stratum_B_boundary']['kappa']}.",
    anal="κ ниже порога 0.6; на пограничных парах согласие слабое.", concl="Судье в абсолюте не доверять; дальше — выравнивание материала (EXP-018) и выбор судьи (EXP-019).",
    lim="Материал судьи и человека тогда не совпадал (рубрики/карточки); файл перезаписывался — оригинал 2026-08-03 восстановлен из истории git.",
    repro="python pipelines/evaluation/calibration/calc_calib_kappa.py --human data/gold/calibration/human_labels.jsonl --cache artifacts/evaluation/judge/gold/labels/llama-3.3-70b-versatile-groq.jsonl --out …",
    metrics={"variants": k13}, source={"variants": "results/calib_kappa.json (оригинал 2026-08-03 — results/calib_kappa_2026-08-03.json)"},
    inputs=CAL + ["data/gold/calibration/human_labels.jsonl", "artifacts/evaluation/judge/gold/labels/llama-3.3-70b-versatile-groq.jsonl"],
    encoder=None, reranker=None, hardware="мак (CPU)", commit="c269e7c", seed=42, notes="")

k14 = kappa(f"{R('evaluation', 'EXP-014-calibration-qwen-nocot')}/calib_kappa_2026-09-04.json")
add(id="EXP-014", slug="calibration-qwen-nocot", cat="evaluation", legacy="E14", date="2026-09-04",
    q="Ближе ли к человеку локальный Qwen2.5-72B (без CoT), чем Groq-70B?", hyp=LEG, mot="Локальный судья на A100 снимает лимиты API.", base="EXP-013",
    data="Тот же якорь (200 пар).", meth="κ судьи Qwen2.5-72B-AWQ (без CoT) с человеком.", setup="calc_calib_kappa.py.", metr="quadratic κ.",
    res=f"κ (все 200) = {k14['all_200']['kappa']}; страт A {k14['stratum_A_headline']['kappa']}, страт B {k14['stratum_B_boundary']['kappa']}.",
    anal="Не лучше Groq-70B.", concl="Нужны выравнивание материала и CoT (EXP-018) или другой судья (EXP-019).",
    lim="Результат существовал только в истории git (файл потом перезаписан) — восстановлен оттуда побайтно.",
    repro="git show b81efce:results/calib_kappa.json; судья — artifacts/evaluation/judge/gold/labels/qwen2.5-72b-awq_nocot.jsonl.",
    metrics={"variants": k14}, source={"variants": "results/calib_kappa_2026-09-04.json (из истории git, коммит b81efce)"},
    inputs=CAL + ["data/gold/calibration/human_labels.jsonl", "artifacts/evaluation/judge/gold/labels/qwen2.5-72b-awq_nocot.jsonl"],
    encoder=None, reranker=None, hardware="мак (CPU)", commit="0d9c5d0", seed=42, notes="восстановлен из истории git")

add(id="EXP-015", slug="gold-full-pool", cat="evaluation", legacy="E15", date="2026-09-04",
    q="Как дать любой арке 100% покрытие оценками, не пересуживая её топ?", hyp="Реранкер переупорядочивает, а не ищет → достаточно разметить полный пул замороженного ретривера.",
    mot="Неполное покрытие занижало метрики (EXP-012).", base="пул 20 на запрос (EXP-011)",
    data="rank_for_query(all, k=100) для 67 запросов → data/gold/gold_set/gold_pool_full100.jsonl.", meth="06 --full-pool --pool-depth 100 --max-per-query 100.",
    setup="pipelines/evaluation/gold/06_build_gold_pool.py (мак, MPS, секунды).", metr="число пар, покрытие.",
    res=f"{lines('data/gold/gold_set/gold_pool_full100.jsonl')} пар (67 × 100); recall@100 = 1.0 у всех арок.", anal="Покрытие любой арки — 100% без пересуда.",
    concl="Полный пул — основа всех поздних таблиц.", lim="Пул задаёт замороженный ретривер; смена ретривера = новый пул и пересуд.",
    repro="python pipelines/evaluation/gold/06_build_gold_pool.py --full-pool --pool-depth 100 --max-per-query 100",
    metrics={"metrics": {"pairs": lines("data/gold/gold_set/gold_pool_full100.jsonl"), "queries": 67, "depth": 100}},
    source={"metrics": "подсчёт data/gold/gold_set/gold_pool_full100.jsonl"}, inputs=GOLD, encoder="jina-clip-v2", reranker=None,
    hardware="мак (MPS)", notes="")

add(id="EXP-016", slug="ablation-qwen-judge", cat="reranking", legacy="E16", date="2026-09-04…14",
    q="Абляция арок на полном пуле с судьёй Qwen2.5-72B (CoT).", hyp=LEG, mot="Первая абляция при 100% покрытии.", base="frozen",
    data="Полный пул (EXP-015), оценки Qwen2.5-72B-AWQ CoT.", meth="07_eval_gold.py по каждой арке.", setup="Slurm A100.", metr="MAP@10, prec@10.",
    res="MAP@10: v3-glm 0.8915, v2-glm 0.8873, v2-qwen 0.8755, v3-qwen 0.8750, frozen 0.8714, v1 0.7058; prec@10 ≈ 0.91 у всех.",
    anal="Судья мягкий (EXP-018): различия смазаны, mrr/success завышены; порядок арок в целом устоял.",
    concl="Заменено таблицей на судье Llama (EXP-024).", lim="Файлы результатов не сохранились (те же имена перезаписаны прогоном на Llama); числа — из заметок.",
    repro="07 на кластере с оценками qwen2.5-72b-awq_cot (q=текст → нужен ремап в qid).",
    metrics={"variants": {"v3-glm": {"map@10": 0.8915}, "v2-glm": {"map@10": 0.8873}, "v2-qwen": {"map@10": 0.8755}, "v3-qwen": {"map@10": 0.8750},
                          "frozen": {"map@10": 0.8714}, "v1": {"map@10": 0.7058}}}, source={"variants": f"{NOTES} («СТАРАЯ таблица на Qwen72B-CoT»)"},
    inputs=GOLD + ["artifacts/evaluation/judge/gold/labels/qwen2.5-72b-awq_cot.bytext.jsonl"], encoder="jina-clip-v2", reranker="v3-glm",
    hardware="Slurm A100 80GB", reranker_revisions={a: RR[a] for a in ARMS}, notes="числа только в заметках; " + HEAD_NOTE)

add(id="EXP-017", slug="judge-stability", cat="evaluation", legacy="E17", date="2026-09-14",
    q="Из чего складывается шум судьи: дрожь декодинга или порядок карточек в промпте?", hyp=LEG,
    mot="Зазоры арок ≤ 0.02 MAP — нужно понять, шум ли это.", base="повтор того же прогона",
    data="Срез 10 запросов × 20 мест (200 пар) из задач gold; базовый порядок и перестановка.", meth="3 прогона temp=0 (Fleiss κ) + прогон с перестановкой (совпадение, κ).",
    setup="make_stability_subset.py → judge_stability_a100.sbatch (задача Slurm 4459) → judge_agreement.py.", metr="Fleiss κ, точное совпадение, бинарное совпадение при g≥2.",
    res="3× temp=0: Fleiss κ = 1.0 (декодинг детерминирован); перестановка: точное совпадение 0.735, бинарное (g≥2) 0.945.",
    anal="Шум — на оси 2↔3 (graded), бинарная граница {0,1}|{2,3} устойчива.", concl="Верить бинарным метрикам; graded-зазоры — со звёздочкой; чистый graded — chunk = 1.",
    lim="Модель судьи не записана (по умолчанию скрипта — Qwen2.5-72B); числа — из вывода на экран (пересчёт — в плане); входные срезы остались на кластере.",
    repro="python pipelines/evaluation/calibration/judge_agreement.py --runs artifacts/evaluation/runs/EXP-017/run{1,2,3}.jsonl --perm artifacts/evaluation/runs/EXP-017/perm.jsonl",
    metrics={"metrics": {"fleiss_kappa_repeat": 1.0, "perm_exact": 0.735, "perm_binary_g2": 0.945}}, source={"metrics": NOTES},
    inputs=["artifacts/evaluation/runs/EXP-017"], encoder=None, reranker=None, hardware="Slurm A100 80GB", notes="числа только в заметках; пересчитываемо")

k18 = kappa(f"{R('evaluation', 'EXP-018-calibration-rich-qwen')}/calib_kappa_rich_cot.json")
add(id="EXP-018", slug="calibration-rich-qwen", cat="evaluation", legacy="E18", date="2026-09-14",
    q="Поднимает ли согласие с человеком выровненный материал (обогащённая карточка, та же рубрика) и CoT у Qwen2.5-72B?",
    hyp="Прежнее низкое согласие — артефакт разного материала у судьи и человека.", mot="Отделить шум судьи от конфаунда материала.", base="EXP-014",
    data="Обогащённый якорь data/gold/calibration/calib_200_rich.jsonl + human_labels_rich.jsonl; судья видит побайтно то же (tasks_calib200.jsonl).",
    meth="Qwen2.5-72B-AWQ CoT на тех же brief; κ.", setup="judge_gold_qwen72b_a100.sbatch (TASKS=калибровка) → calc_calib_kappa.py.", metr="quadratic κ, binary κ, сдвиг.",
    res=f"κ = {k18['all_200']['kappa']} [{k18['all_200']['ci95'][0]}; {k18['all_200']['ci95'][1]}], binary κ {k18['all_200']['binary_kappa']}; судья мягче на {k18['all_200']['mean_judge'] - k18['all_200']['mean_human']:+.2f} балла.",
    anal="Выравнивание κ не подняло — гипотеза о конфаунде опровергнута; судья систематически завышает.", concl="Дело в судье, а не в материале → EXP-019.",
    lim="Файл calib_kappa_cot_bytext.json — пустой прогон (n = 0: кэш с q=текст подан скрипту, ждущему q=qid), оставлен с суффиксом .EMPTY.",
    repro="calc_calib_kappa.py --human data/gold/calibration/human_labels_rich.jsonl --cache artifacts/evaluation/judge/calibration/labels/qwen2.5-72b-awq_cot.jsonl --out …",
    metrics={"variants": k18}, source={"variants": "results/calib_kappa_rich_cot.json"},
    inputs=CAL + ["data/gold/calibration/human_labels_rich.jsonl", "artifacts/evaluation/judge/calibration/labels/qwen2.5-72b-awq_cot.jsonl"],
    encoder=None, reranker=None, hardware="Slurm A100 80GB (судья), мак (κ)", commit="d3ac325", seed=42, notes="гипотеза опровергнута")

k19 = kappa(f"{R('evaluation', 'EXP-019-calibration-rich-llama')}/calib_kappa_rich_llama_cot.json")
add(id="EXP-019", slug="calibration-rich-llama", cat="evaluation", legacy="E19", date="2026-09-15",
    q="Ближе ли к человеку Llama-3.3-70B, чем Qwen2.5-72B, при том же протоколе?", hyp=LEG, mot="Выбор основного судьи.", base="EXP-018 (Qwen CoT)",
    data="Тот же обогащённый якорь.", meth="Llama-3.3-70B-AWQ CoT, те же рубрика/карточка/чанк.", setup="judge_local_kaggle.py --model casperhansen/llama-3.3-70b-instruct-awq.",
    metr="quadratic κ, binary κ, κ на узких запросах, совпадение судей.",
    res=f"κ = {k19['all_200']['kappa']} [{k19['all_200']['ci95'][0]}; {k19['all_200']['ci95'][1]}] против 0.466 у Qwen; binary κ {k19['all_200']['binary_kappa']}; сдвиг {k19['all_200']['mean_judge'] - k19['all_200']['mean_human']:+.2f}. Qwen и Llama совпадают в 62% пар.",
    anal="Больше параметров ≠ лучше судья (оба AWQ — не квантизация); выбор судьи не безразличен.", concl="Llama-3.3-70B — основной судья.",
    lim="Совпадение судей 62% — из заметок (пересчёт — в плане).",
    repro="calc_calib_kappa.py --human data/gold/calibration/human_labels_rich.jsonl --cache artifacts/evaluation/judge/calibration/labels/llama-3.3-70b-awq_cot.jsonl --out …",
    metrics={"variants": k19, "inter_judge": {"qwen_vs_llama_exact": 0.62}}, source={"variants": "results/calib_kappa_rich_llama_cot.json", "inter_judge": NOTES},
    inputs=CAL + ["data/gold/calibration/human_labels_rich.jsonl", "artifacts/evaluation/judge/calibration/labels/llama-3.3-70b-awq_cot.jsonl"],
    encoder=None, reranker=None, hardware="Slurm A100 80GB (судья), мак (κ)", commit="d3ac325", seed=42, notes="")

add(id="EXP-020", slug="cot-gate", cat="evaluation", legacy="E20", date="2026-09",
    q="Улучшит ли согласие правило «если в рассуждении судьи подтип молчит — оценка не выше 1»?", hyp="Судья видит, что подтип не подтверждён, но не снижает балл.",
    mot="Судья завышает.", base="EXP-019", data="Калибровочный якорь + рассуждения CoT.", meth="Пересчёт κ с правилом (в лоб и только когда подтип есть в запросе).",
    setup="разовые вычисления, кода нет.", metr="quadratic/binary κ.", res="В лоб: κ 0.47 → 0.26; с проверкой подтипа: binary κ Llama 0.51 → 0.56 (≈5 пар).",
    anal="«Подтип молчит» вакуумно верно для 151 из 200 запросов без подтипа; реальная ошибка — 23 «галлюцинации-подтверждения».",
    concl="Правило не внедрять; нужен few-shot или сильнее модель.", lim="Невоспроизводимо: код не сохранился; числа из заметок.",
    repro="Невоспроизводимо (кода нет).", metrics={"variants": {"gate_naive": {"quadratic_kappa": 0.26}, "no_gate": {"quadratic_kappa": 0.47},
    "gate_guarded_llama": {"binary_kappa": 0.56}, "no_gate_llama": {"binary_kappa": 0.51}}}, source={"variants": NOTES},
    inputs=CAL, encoder=None, reranker=None, hardware="мак (CPU)", notes="кода нет")

k21 = kappa(f"{R('evaluation', 'EXP-021-anchor-audit')}/calib_kappa_rich_llama_cot_audited.json")
add(id="EXP-021", slug="anchor-audit", cat="evaluation", legacy="E21", date="2026-09-15",
    q="Сколько расхождений Llama с человеком — ошибки разметки якоря, а не судьи?", hyp=LEG, mot="Шумный якорь занижает κ.", base="EXP-019",
    data="25 спорных пар (18 «чел.1 → Llama 2», 7 «чел.3 → Llama 1»), разобранных по карточке против рубрики → data/gold/calibration/human_labels_rich_audited.jsonl (12 правок).",
    meth="Пересчёт κ на исправленном якоре.", setup="интерактивный разбор (артефакт, не в репо) → calc_calib_kappa.py.", metr="quadratic κ, κ на пограничном страте с 95% ДИ.",
    res=f"κ Llama (все 200) = {k21['all_200']['kappa']} [{k21['all_200']['ci95'][0]}; {k21['all_200']['ci95'][1]}]; пограничный страт {k21['stratum_B_boundary']['kappa']} [{k21['stratum_B_boundary']['ci95'][0]}; {k21['stratum_B_boundary']['ci95'][1]}]. κ Qwen на исправленном якоре — 0.477 (не 0.466: файл «qwen audited» посчитан на неисправленных метках).",
    anal="Точка пограничного страта выше 0.6, но ДИ пересекает 0.6 — вывод пограничный.", concl="Закрыть развилку можно только БОЛЬШИМ якорем (больше запросов), не правками меток.",
    lim="Правились только ячейки расхождения → κ = оптимистичная верхняя граница; инструмент разбора не в репо; файл .INVALID оставлен как есть.",
    repro="calc_calib_kappa.py --human data/gold/calibration/human_labels_rich_audited.jsonl --cache artifacts/evaluation/judge/calibration/labels/llama-3.3-70b-awq_cot.jsonl --out …",
    metrics={"variants": k21, "qwen_on_audited": {"quadratic_kappa": 0.477}},
    source={"variants": "results/calib_kappa_rich_llama_cot_audited.json", "qwen_on_audited": "пересчёт аудита (план: EXP-021, повторный прогон)"},
    inputs=CAL + ["data/gold/calibration/human_labels_rich_audited.jsonl", "artifacts/evaluation/judge/calibration/labels/llama-3.3-70b-awq_cot.jsonl"],
    encoder=None, reranker=None, hardware="мак (CPU)", commit="d3ac325", seed=42, notes="верхняя граница κ; .INVALID — неверный файл")

add(id="EXP-022", slug="gold-rejudge-llama", cat="evaluation", legacy="E22", date="2026-09-15",
    q="Переразметить полный gold-пул лучшим судьёй (Llama-3.3-70B, CoT).", hyp=LEG, mot="Судья Llama ближе к человеку (EXP-019).", base="оценки Qwen CoT",
    data="data/gold/gold_set/gold_pool_full100.jsonl → задачи artifacts/evaluation/judge/gold/tasks_full100.jsonl (документ judge, 2000 симв.).",
    meth="CoT, chunk 8, max_tokens 3000, ремап текст → qid.", setup="judge_gold_qwen72b_a100.sbatch с MODEL=casperhansen/llama-3.3-70b-instruct-awq.", metr="распределение оценок, покрытие.",
    res="Распределение оценок: " + ", ".join(f"{k[-1]}: {v:.0%}" for k, v in grade_dist(LLAMA_GOLD).items() if k.startswith("share")) + f" ({grade_dist(LLAMA_GOLD)['pairs']} пар).",
    anal="Покрытие пула — 100%.", concl="Основные gold-оценки проекта (их же показывает демка).", lim="Модель записана только в имени файла (сайдкар .meta.json появился позже).",
    repro="MODEL=casperhansen/llama-3.3-70b-instruct-awq EXP_ID=… sbatch pipelines/evaluation/judge/judge_gold_qwen72b_a100.sbatch",
    metrics={"metrics": grade_dist(LLAMA_GOLD)}, source={"metrics": f"подсчёт по {LLAMA_GOLD}"},
    inputs=GOLD + ["artifacts/evaluation/judge/gold/tasks_full100.jsonl", LLAMA_GOLD], encoder=None, reranker=None, hardware="Slurm A100 80GB", notes="")

for n, doc, date in ((23, "raw", "2026-09-23"), (24, "prod", "2026-09-23")):
    v = ABL[doc]
    ft = max((a for a in v if a != "frozen"), key=lambda a: v[a]["success@1"])
    add(id=f"EXP-0{n}", slug=f"ablation-{doc}-doc", cat="reranking", legacy=f"E{n}", date=date,
        q=("Абляция источников негативов на документе обучения арок (сырой text_block)" if doc == "raw" else
           "Абляция источников негативов на документе прода (compact text_block + Часы/Аспекты) — главный результат"),
        hyp=LEG, mot="Сравнить арки на откалиброванном судье и при 100% покрытии.", base="frozen (bge-reranker-v2-m3 без дообучения)",
        data="Полный пул 67 × 100 (EXP-015), оценки Llama-3.3-70B CoT (EXP-022); документ " + doc + ".",
        meth="07_eval_gold.py --pool-file … --doc " + ("raw" if doc == "raw" else "prod (сейчас называется reranker)") + "; бинарная релевантность g ≥ 2.",
        setup="pipelines/evaluation/gold/eval_gold_a100.sbatch (" + ("DOC=raw" if doc == "raw" else "по умолчанию") + "), Slurm A100.",
        metr="success@1 и mrr@10 (первая позиция), MAP@10, prec@10, nDCG_bin@10 — главные; graded nDCG@10 — вторичная.",
        res=f"success@1: frozen {v['frozen']['success@1']}, лучшая дообученная ({ft}) {v[ft]['success@1']}; MAP@10: frozen {v['frozen']['map@10']}, v2-glm {v['v2-glm']['map@10']}, v1 {v['v1']['map@10']}.",
        anal=("Дообучение даёт прирост на первой позиции (+9 запросов) и небольшой — по глубине." if doc == "raw" else
              "На документе прода преимущество дообучения почти исчезло: +4 запроса на success@1 (из 67), по MAP +0.003 (шум), по prec@10 frozen лучше."),
        concl=("" if doc == "raw" else "Порядок: {v2-glm ≈ v2-qwen ≈ frozen} > {v3-*} > v2-bm25gold > v1; LLM-негативы надёжно лучше BM25+Gold (+0.12 MAP). ") +
              "Честный ответ о пользе дообучения — после переобучения на документе прода (train = eval = прод).",
        lim="Нет оценок по запросам (per_query появился в 07 позже) → парный тест невозможен без перепрогона; файлы не записывают судью и коммит; +4 из 67 не значимо (Мак-Немар 4:0 → p = 0.125)." +
            (" JSON frozen остался на кластере — строка взята из ablation_raw.md." if doc == "raw" else ""),
        repro=f"EXP_ID=… DOC={'raw' if doc == 'raw' else 'reranker'} sbatch pipelines/evaluation/gold/eval_gold_a100.sbatch",
        metrics={"variants": v, "primary": "success@1"},
        source={"variants": f"results/ablation_{doc}_<арка>.json" + (" + ablation_raw.md (frozen)" if doc == "raw" else "")},
        inputs=GOLD + [LLAMA_GOLD, "data/reference/aspects_hours_map.csv"], encoder=None, reranker="v2-glm",
        hardware="Slurm A100 80GB", params={"doc": doc, "judge": "llama-3.3-70b-awq_cot", "pool": "gold_pool_full100", "rel_threshold": 2},
        reranker_revisions={a: RR[a] for a in ARMS}, notes=HEAD_NOTE)

diff = {}
for m in ("success@1", "map@10", "precision@10", "ndcg_bin@10"):
    for doc in ("raw", "prod"):
        v = ABL[doc]
        best = max(v[a][m] for a in v if a != "frozen")
        diff.setdefault(doc, {})[f"best_ft_minus_frozen_{m}"] = round(best - v["frozen"][m], 4)
add(id="EXP-025", slug="document-effect", cat="reranking", legacy="E25", date="2026-09-23",
    q="Как документ места (сырой text_block против прод-карточки) меняет вывод о пользе дообучения?",
    hyp=LEG, mot="Арки учились на сыром документе, а прод кормит их обогащённым — train/inference skew.", base="EXP-023 (raw)",
    data="EXP-023 и EXP-024: один пул и один судья, отличается только документ.", meth="Разности «лучшая дообученная − frozen» по метрикам на каждом документе.",
    setup="вычисление из файлов EXP-023/024.", metr="success@1, MAP@10, prec@10, nDCG_bin@10.",
    res=f"raw: success@1 {diff['raw']['best_ft_minus_frozen_success@1']:+}, MAP {diff['raw']['best_ft_minus_frozen_map@10']:+}; prod: success@1 {diff['prod']['best_ft_minus_frozen_success@1']:+}, MAP {diff['prod']['best_ft_minus_frozen_map@10']:+}, prec@10 {diff['prod']['best_ft_minus_frozen_precision@10']:+}.",
    anal="Прод-карточка помогла всем, но frozen — больше всех (+5 запросов на success@1).", concl="Мерить и обучать надо на одном документе.",
    lim="Наследует ограничения EXP-023/024 (нет per_query).", repro="python -m tools.experiments compare EXP-023 EXP-024 --baseline EXP-024:frozen",
    metrics={"variants": diff}, source={"variants": "вычислено из results/ EXP-023 и EXP-024"}, inputs=GOLD + [LLAMA_GOLD], encoder=None, reranker=None,
    hardware="мак (CPU)", notes="")

pc = J(f"{R('evaluation', 'EXP-026-stress-set')}/problem_clusters.json")
add(id="EXP-026", slug="stress-set", cat="evaluation", legacy="E26", date="2026-10-13…14",
    q="На каких трудных сценариях (отрицание, место, часы, условия…) поиск ломается сильнее всего?", hyp=LEG,
    mot="Средние метрики gold не показывают, где именно система ошибается; это же — проверка ограничений для темы ВКР.", base="контрольные запросы (близнецы gold)",
    data=f"data/gold/stress/stress_queries.jsonl: {len(pc['per_query'])} запросов, {len(pc['clusters'])} сценариев; арка v3-glm; разбор «что + где» выключен и включён.",
    meth="Прогон демки (stress_run) → недостающие пары судье (Llama CoT) → проверки без судьи (часы, расстояние, отрицание) → отчёт по сценариям с бутстрапом.",
    setup="pipelines/evaluation/stress/stress_a100.sbatch (A100); отчёт — stress_report.py; страница — apps/web/report.html.",
    metr="prec@10, success@1 по сценарию, парные разности к контролю, проверки без судьи; дрейф судьи на 100 повторных парах.",
    res=f"Самые тяжёлые сценарии: {', '.join(x if isinstance(x, str) else str(x) for x in pc['ranking'][:5])}. Дрейф судьи: точное совпадение {pc['drift']['exact']}, бинарное {pc['drift']['binary']}.",
    anal="Подробно — results/problem_clusters.md и problem_clusters_numbers.md.", concl="Топ-5 проблемных сценариев → задачи (отрицание, место, часы, условия, редкое «что»).",
    lim="Одна арка (v3-glm); судья на стресс-набор — тот же Llama; модель записана текстом.",
    repro="EXP_ID=… sbatch pipelines/evaluation/stress/stress_a100.sbatch",
    metrics={"metrics": {"queries": len(pc["per_query"]), "scenarios": len(pc["clusters"]), "judge_drift_exact": pc["drift"]["exact"],
                         "judge_drift_binary": pc["drift"]["binary"]}, "top_scenarios": pc["ranking"][:5]},
    source={"metrics": "results/problem_clusters.json"},
    inputs=["data/gold/stress/stress_queries.jsonl", "artifacts/evaluation/runs/EXP-026", "artifacts/evaluation/judge/stress/labels/llama-3.3-70b-awq_cot.bytext.jsonl", LLAMA_GOLD],
    encoder="jina-clip-v2", reranker="v3-glm", hardware="Slurm A100 80GB", seed=42, notes="")

add(id="EXP-027", slug="stress-reanalysis", cat="evaluation", legacy="E27", date="2026-10-19…26",
    q="Подтверждаются ли выводы стресс-отчёта независимым пересчётом?", hyp=LEG, mot="Проверить отчёт EXP-026 руками.", base="EXP-026",
    data="research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters.json.", meth="pandas: метрики по сценариям, бутстрап разности к контролю, сравнение судьи с проверками без судьи.",
    setup="research/notebooks/danya_pro_analysis.ipynb (локальный venv).", metr="как в EXP-026.",
    res="Уровни тяжести сценариев совпали с отчётом 18 из 18.", anal="Отчёт воспроизводится независимо.", concl="Выводы EXP-026 подтверждены.",
    lim="Автор ноутбука по репо не установлен; ноутбук был вне git.", repro="Открыть research/notebooks/danya_pro_analysis.ipynb.",
    metrics={"metrics": {"scenarios_matched": 18, "scenarios_total": 18}}, source={"metrics": "вывод research/notebooks/danya_pro_analysis.ipynb"},
    inputs=[f"{R('evaluation', 'EXP-026-stress-set')}/problem_clusters.json"], encoder=None, reranker=None, hardware="мак (CPU)", notes="автор не установлен")


# ───────────────────────── запись ─────────────────────────
SECTIONS = [("Исследовательский вопрос", "Research question", "q"), ("Гипотеза", "Hypothesis", "hyp"), ("Мотивация", "Motivation", "mot"),
            ("Бейзлайн", "Baseline", "base"), ("Данные", "Dataset", "data"), ("Методология", "Methodology", "meth"),
            ("Постановка эксперимента", "Experimental setup", "setup"), ("Метрики", "Metrics", "metr"), ("Результаты", "Results", "res"),
            ("Анализ", "Analysis", "anal"), ("Вывод", "Conclusion", "concl"), ("Ограничения", "Limitations", "lim"),
            ("Как воспроизвести", "Reproduction instructions", "repro")]
rows = registry.load(ROOT)
for e in E:
    if any(r["experiment_id"] == e["id"] for r in rows):
        sys.exit(f"{e['id']} уже в реестре")
    row = {"experiment_id": e["id"], "name": e["slug"], "category": e["cat"]}
    d = registry.exp_dir(ROOT, row)
    d.mkdir(parents=True, exist_ok=True)
    rel = d.relative_to(ROOT).as_posix()
    head = (f"# {e['id']} — {e['slug']} (legacy {e['legacy']})\n\n"
            f"> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок "
            f"({NOTES}) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.\n\n"
            f"| Поле | Значение |\n|---|---|\n| Дата | {e['date']} |\n| Категория | {e['cat']} |\n| Статус | archived (legacy) |\n"
            f"| Файлы результатов | `results/` |\n\n")
    body = "".join(f"## {i}. {ru} ({en})\n{e[k] or '—'}\n\n" for i, (ru, en, k) in enumerate(SECTIONS, 1))
    (d / "README.md").write_text(head + body, encoding="utf-8")
    cfg = {"experiment_id": e["id"], "name": e["slug"], "category": e["cat"], "research_question": e["q"], "hypothesis": e["hyp"],
           "baseline": e["base"], "seed": e.get("seed", "unknown"), "command": "legacy: см. README → «Как воспроизвести»",
           "inputs": e["inputs"], "models": {"encoder": e.get("encoder"), "reranker": e.get("reranker")}, "params": e.get("params", {}),
           "outputs": {"metrics": None, "variants": {}, "per_query": None, "artifacts": []}, "legacy": {"id": e["legacy"], "date": e["date"]}}
    (d / "config.yaml").write_text("# Легаси-конфиг: только то, что известно (параметры старых прогонов не восстанавливались).\n" +
                                   yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    inputs, _ = inputs_info(ROOT, e["inputs"])
    commit = sha(e["commit"]) if e.get("commit") else "unknown"
    enc_rev = JINA if e.get("encoder") == "jina-clip-v2" else "n/a"
    rr = e.get("reranker")
    man = {"experiment_id": e["id"], "git_commit": commit, "git_dirty": "unknown", "dataset_version": "legacy",
           "encoder_name": "jinaai/jina-clip-v2" if enc_rev != "n/a" else "n/a", "encoder_revision": enc_rev,
           "reranker_name": ("Tsanami/bge-reranker-msk-ft (несколько арок, см. reranker_revisions)" if e.get("reranker_revisions")
                             else (MODELS["rerankers"][rr]["repo"] + (f"@{MODELS['rerankers'][rr].get('ref')}" if MODELS["rerankers"][rr].get("ref") else "")) if rr else "n/a"),
           "reranker_revision": ("legacy" if e.get("reranker_revisions") else (RR[rr] if rr else "n/a")),
           "config_hash": config_hash(cfg), "random_seed": e.get("seed", "unknown"), "python_version": "unknown",
           "dependencies_hash": "unknown", "hardware": e.get("hardware", "unknown"), "command": "legacy", "started_at": e["date"],
           "completed_at": e["date"], "legacy": True, "legacy_id": e["legacy"],
           "reranker_revisions": e.get("reranker_revisions"), "model_revision_evidence": HEAD_NOTE if (rr or e.get("encoder")) else None,
           "inputs": inputs, "dataset_version_note": "md5 — архивных копий входов (data/, artifacts/); что именно эти версии "
                                                     "использовались в прогоне, подтверждено только датами файлов"}
    if e.get("commit_hint"):
        man["code_in_history"] = e["commit_hint"]
    (d / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    metrics = {**e["metrics"], "source": e["source"], "legacy": True}
    (d / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    model_rev = []
    if enc_rev != "n/a":
        model_rev.append(f"encoder=jinaai/jina-clip-v2@{enc_rev[:12]}")
    if e.get("reranker_revisions"):
        model_rev.append("reranker=" + ", ".join(f"{a}@{s[:12]}" for a, s in e["reranker_revisions"].items()))
    elif rr:
        model_rev.append(f"reranker={rr}@{RR[rr][:12]}")
    rows.append({"experiment_id": e["id"], "name": e["slug"], "category": e["cat"], "research_question": e["q"],
                 "hypothesis": e["hyp"], "baseline": e["base"], "status": "archived", "created_at": e["date"],
                 "completed_at": e["date"], "git_commit": commit, "dataset_version": "legacy", "model_revision": "; ".join(model_rev) or "n/a",
                 "config_path": f"{rel}/config.yaml", "metrics_path": f"{rel}/metrics.json", "report_path": f"{rel}/README.md",
                 "artifacts_path": ";".join(p for p in e["inputs"] if p.startswith("artifacts/evaluation/runs")),
                 "archive_status": "local_only", "legacy_id": e["legacy"], "notes": e.get("notes", "")})
registry.save(ROOT, rows)
print(f"перенесено экспериментов: {len(E)}; реестр: {len(rows)} строк")
