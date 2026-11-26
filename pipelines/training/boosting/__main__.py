"""Подготовка признаков, обучение CatBoost и сравнение на одном пуле gold."""
import argparse
from collections import defaultdict
import hashlib
import json
import logging
import math
from pathlib import Path
import random
import statistics
import tempfile
import time
import unicodedata

import numpy as np

from place_search.core.paths import repo_path, resolve
from place_search.core.revisions import SHA_RE, pin
from place_search.ranking_metrics import mean_over_queries, query_metrics
from place_search.reranking import boosting

LOG = logging.getLogger(__name__)
DEFAULT_GOLD = "data/gold/gold_set/gold_queries.jsonl"
DEFAULT_GOLD_POOL = "data/gold/gold_set/gold_pool_full100.jsonl"
DEFAULT_STRESS = "data/gold/stress/stress_queries.jsonl"
DEFAULT_LEGACY = "data/gold/legacy/eval_llm.json"
PROVENANCE_KEY = "place_search_training"
METRICS = {"success@1": "success1", "map@10": "map", "precision@10": "prec"}
DEFAULT_SEED = 42


def _jsonl(path):
    with resolve(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _input_info(path):
    path = resolve(path)
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def _prepare_output(path):
    path = Path(path)
    if path.exists():
        raise ValueError(f"Выход уже существует: {path}")
    return path


def _write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        path.hardlink_to(stream.name)


def _query_hash(query):
    norm = unicodedata.normalize("NFKC", query).casefold().replace("ё", "е")
    norm = " ".join(norm.split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _query_map(path, id_field):
    queries = {}
    for row in _jsonl(path):
        qid = str(row[id_field])
        query = row["query"].strip()
        if not query or queries.setdefault(qid, query) != query:
            raise ValueError(f"Пустой или неоднозначный запрос qid={qid}")
    if not queries:
        raise ValueError(f"Нет запросов в {path}")
    return queries


def _grade_maps(path):
    grades = defaultdict(dict)
    for row in _jsonl(path):
        qid, pid, grade = str(row["q"]), int(row["pid"]), row["g"]
        if type(grade) is not int or not 0 <= grade <= 3:
            raise ValueError(f"Недопустимая оценка для qid={qid}, pid={pid}: {grade}")
        if grades[qid].setdefault(pid, grade) != grade:
            raise ValueError(f"Конфликт оценок для qid={qid}, pid={pid}")
    return grades


def _ensure_disjoint(queries, other_ids, other_hashes):
    overlap = [qid for qid, text in queries.items() if qid in other_ids or _query_hash(text) in other_hashes]
    if overlap:
        raise ValueError(f"Найдено общих запросов обучения и проверки: {len(overlap)} "
                         "(проверены ID и нормализованный текст)")


def _holdouts(args):
    gold = _query_map(args.gold_queries, "qid")
    stress = list(_jsonl(args.stress_queries))
    legacy = json.loads(resolve(args.legacy_queries).read_text(encoding="utf-8"))
    ids = set(gold) | {str(row["qid"]) for row in stress}
    texts = list(gold.values()) + [row["query"] for row in legacy]
    texts.extend(row[key] for row in stress for key in ("query", "judge_query") if row.get(key))
    return ids, {_query_hash(text) for text in texts}


def _reference_pools(path):
    pools = defaultdict(dict)
    for row in _jsonl(path):
        qid, pid = str(row["qid"]), int(row["pid"])
        if pid in pools[qid]:
            raise ValueError(f"Повтор места в эталонном пуле qid={qid}, pid={pid}")
        pools[qid][pid] = None
    return pools


def _check_pool(qid, pool, expected, grade_map):
    pids = set(pool)
    expected = set(expected)
    if len(pids) != len(pool) or pids != expected:
        raise ValueError(f"Пул gold qid={qid} отличается от эталона: "
                         f"эталон={len(expected)}, кандидаты={len(pool)}, общих={len(pids & expected)}")
    if missing := pids - grade_map.keys():
        raise ValueError(f"В пуле gold qid={qid} без оценок {len(missing)} мест")


def prepare(args):
    from place_search.artifacts import load_context
    from place_search.retrieval.hybrid import rank_with_branches
    from place_search.reranking.cross_encoder import load_reranker, make_rerank_scorer

    out = _prepare_output(args.out)
    is_gold = args.tasks is None
    fixed_gold_pool = args.fixed_gold_pool
    if fixed_gold_pool and not is_gold:
        raise ValueError("--fixed-gold-pool применяется только с --queries")
    query_path = args.queries if is_gold else args.tasks
    queries = _query_map(query_path, "qid" if is_gold else "query")
    grades = _grade_maps(args.grades)
    excluded = 0
    refs = None
    if is_gold:
        if args.max_queries is not None:
            raise ValueError("--max-queries применяется только к набору обучения")
        expected = _query_map(args.gold_queries, "qid")
        if queries != expected:
            raise ValueError("--queries и --gold-queries должны описывать один набор gold")
        if missing := set(queries) - set(grades):
            raise ValueError(f"Нет оценок для {len(missing)} запросов gold")
        refs = _reference_pools(args.gold_pool)
        if set(refs) != set(queries):
            raise ValueError("Эталонный пул описывает другой набор gold-запросов")
        for qid, pids in refs.items():
            _check_pool(qid, pids, pids, grades[qid])
    else:
        ids, hashes = _holdouts(args)
        n_queries = len(queries)
        queries = {qid: query for qid, query in queries.items()
                   if qid not in ids and _query_hash(query) not in hashes}
        excluded = n_queries - len(queries)
        if excluded:
            LOG.info("Исключено пересечений с контрольными наборами: %d", excluded)
        if args.max_queries is not None and args.max_queries < len(queries):
            sample = random.Random(args.seed).sample(sorted(queries), args.max_queries)
            queries = {qid: queries[qid] for qid in sample}
    contexts = {"queries": _input_info(query_path), "grades": _input_info(args.grades),
                "config": _input_info(args.config)}
    if is_gold:
        contexts["gold_pool"] = _input_info(args.gold_pool)
    else:
        contexts.update(gold_queries=_input_info(args.gold_queries),
                        stress_queries=_input_info(args.stress_queries),
                        legacy_queries=_input_info(args.legacy_queries))
    cross_encoder_id = pin(args.cross_encoder) if args.cross_encoder else None
    if cross_encoder_id and not SHA_RE.fullmatch(cross_encoder_id.partition("@")[2]):
        raise ValueError("Для --cross-encoder укажите закреплённую в configs/models.yaml арку или HF ID с SHA")
    ctx = load_context(args.config)
    pool_size = args.pool_size if args.pool_size is not None else ctx.cfg["pool_size"]
    if fixed_gold_pool and any(len(pool) != pool_size for pool in refs.values()):
        raise ValueError(f"Глубина эталонного пула не совпадает с --pool-size={pool_size}")
    scorer = (make_rerank_scorer(*load_reranker(cross_encoder_id),
                                max_length=boosting.CROSS_ENCODER_MAX_LENGTH)
              if cross_encoder_id else None)
    groups = []
    for qid, query in queries.items():
        started = time.perf_counter()
        pool, branches = rank_with_branches(ctx, query, k=pool_size)
        retrieval_ms = (time.perf_counter() - started) * 1000
        live_pool_overlap = None
        if refs is not None:
            live_pool_overlap = len(refs[qid].keys() & set(pool))
            if fixed_gold_pool:
                pool = list(refs[qid])
            _check_pool(qid, pool, refs[qid], grades[qid])
        if not pool:
            if is_gold:
                raise ValueError(f"Пустой пул gold для qid={qid}")
            continue
        started = time.perf_counter()
        features = boosting.feature_rows(ctx, query, pool, branches)
        features_ms = (time.perf_counter() - started) * 1000
        scores, cross_encoder_ms = None, None
        if scorer is not None:
            started = time.perf_counter()
            scores = scorer(query, [ctx.cards.document(pid, boosting.DOCUMENT) for pid in pool]).tolist()
            cross_encoder_ms = (time.perf_counter() - started) * 1000
            if len(scores) != len(pool) or not all(math.isfinite(score) for score in scores):
                raise ValueError(f"Некорректные скоры кросс-энкодера для qid={qid}")
        groups.append({
            "qid": qid, "query": query, "pool": pool,
            "grades": {pid: grades[qid][pid] for pid in pool if pid in grades[qid]},
            "features": [[x if math.isfinite(x) else None for x in row] for row in features],
            "cross_encoder_scores": scores, "retrieval_ms": retrieval_ms,
            "features_ms": features_ms, "cross_encoder_ms": cross_encoder_ms,
            "live_pool_overlap": live_pool_overlap,
        })
        if len(groups) % 100 == 0:
            LOG.info("Подготовлено запросов: %d / %d", len(groups), len(queries))
    if not groups:
        raise ValueError("Ретривер не вернул ни одного непустого пула")
    _write_json(out, {
        "kind": "gold" if is_gold else "training",
        "schema_version": boosting.SCHEMA_VERSION,
        "base_features": boosting.BASE_FEATURES,
        "cross_encoder_id": cross_encoder_id, "pool_size": pool_size,
        "pool_source": "fixed_gold" if fixed_gold_pool else "live_retriever",
        "sampling": None if is_gold else {"excluded_holdouts": excluded, "seed": args.seed,
                                             "max_queries": args.max_queries},
        "inputs": contexts, "groups": groups,
    })
    LOG.info("Сохранено запросов: %d → %s", len(groups), out)


def _dataset(path, kind):
    dataset = json.loads(resolve(path).read_text(encoding="utf-8"))
    if (dataset.get("kind") != kind or dataset.get("schema_version") != boosting.SCHEMA_VERSION
            or tuple(dataset.get("base_features", ())) != boosting.BASE_FEATURES):
        raise ValueError(f"Ожидался набор {kind} с текущей схемой признаков: {path}")
    if not dataset["groups"] or len(_group_queries(dataset)) != len(dataset["groups"]):
        raise ValueError(f"Нет запросов или повторяется qid в {path}")
    return dataset


def _group_queries(dataset):
    return {row["qid"]: row["query"] for row in dataset["groups"]}


def _rows(group, variant):
    rows = np.asarray(group["features"], dtype=float)
    if rows.shape != (len(group["pool"]), len(boosting.BASE_FEATURES)):
        raise ValueError(f"Размер матрицы признаков не совпадает с пулом qid={group['qid']}")
    if variant == "a":
        scores = np.asarray(group["cross_encoder_scores"], dtype=float)
        if scores.shape != (len(rows),) or not np.isfinite(scores).all():
            raise ValueError(f"Нет корректных скоров кросс-энкодера для qid={group['qid']}")
        return np.column_stack((rows, scores))
    return rows


def _eligible_groups(dataset):
    usable = []
    for row in dataset["groups"]:
        judged = [(i, row["grades"][str(pid)]) for i, pid in enumerate(row["pool"])
                  if str(pid) in row["grades"]]
        if len({grade for _, grade in judged}) >= 2:
            usable.append((row, judged))
    return usable


def _split(groups, seed, validation_fraction):
    hashes = sorted({_query_hash(row["query"]) for row, _ in groups})
    if len(hashes) < 2:
        raise ValueError("Для train/validation нужны минимум два разных запроса с разными оценками внутри пула")
    random.Random(seed).shuffle(hashes)
    n_validation = min(len(hashes) - 1, max(1, round(len(hashes) * validation_fraction)))
    validation = set(hashes[:n_validation])
    train, val = [], []
    for row, judged in groups:
        target = val if _query_hash(row["query"]) in validation else train
        target.append((row, judged))
    return train, val


def _pool(groups, variant):
    from catboost import Pool

    data, grades, gids = [], [], []
    for gid, (row, judged) in enumerate(groups):
        rows = _rows(row, variant)
        data.extend(rows[i] for i, _ in judged)
        grades.extend(grade for _, grade in judged)
        gids.extend([gid] * len(judged))
    return Pool(data=np.asarray(data), label=grades, group_id=gids,
                feature_names=list(boosting.feature_names(variant)), thread_count=1)


def train(args):
    from catboost import CatBoostRanker

    out = _prepare_output(args.out)
    dataset = _dataset(args.dataset, "training")
    _ensure_disjoint(_group_queries(dataset), *_holdouts(args))
    encoder = dataset["cross_encoder_id"] if args.variant == "a" else None
    metadata = boosting.model_metadata(args.variant, encoder)
    groups = _eligible_groups(dataset)
    train_groups, val_groups = _split(groups, args.seed, args.validation_fraction)
    metadata[PROVENANCE_KEY] = json.dumps({
        "data": _input_info(args.dataset),
        "pool_size": dataset["pool_size"],
        "seed": args.seed, "validation_fraction": args.validation_fraction,
        "n_train_queries": len(train_groups), "n_validation_queries": len(val_groups),
        "qids": sorted(row["qid"] for row, _ in groups),
        "query_hashes": sorted({_query_hash(row["query"]) for row, _ in groups}),
    })
    model = CatBoostRanker(
        loss_function="YetiRank", eval_metric="NDCG:top=10",
        iterations=args.iterations, depth=args.depth, learning_rate=args.learning_rate,
        random_seed=args.seed, thread_count=args.threads, task_type="CPU",
        metadata=metadata, allow_writing_files=False, verbose=False,
    )
    model.fit(_pool(train_groups, args.variant), eval_set=_pool(val_groups, args.variant),
              use_best_model=True)
    with tempfile.NamedTemporaryFile(dir=out.parent) as stream:
        model.save_model(stream.name, format="cbm")
        out.hardlink_to(stream.name)
    LOG.info("Сохранено %s: train=%d, validation=%d, деревьев=%d",
             out, len(train_groups), len(val_groups), model.tree_count_)


def _rank(pool, scores):
    return [pool[i] for i in np.argsort(-np.asarray(scores), kind="stable")]


def _model_check(model, dataset):
    metadata = model.model.get_metadata()
    if PROVENANCE_KEY not in metadata:
        raise ValueError("В модели отсутствуют сведения о запросах обучения и валидации")
    provenance = json.loads(metadata[PROVENANCE_KEY])
    _ensure_disjoint(_group_queries(dataset), set(provenance["qids"]), set(provenance["query_hashes"]))
    if dataset["pool_size"] != provenance["pool_size"]:
        raise ValueError("Глубина ретрива при обучении и на gold должна совпадать")


def evaluate(args):
    from tools.experiments.compare import paired

    out = _prepare_output(args.out)
    dataset = _dataset(args.dataset, "gold")
    if _group_queries(dataset) != _query_map(args.gold_queries, "qid"):
        raise ValueError("Подготовленный набор не совпадает с переданным перечнем gold-запросов")
    refs = _reference_pools(args.gold_pool)
    if set(refs) != set(_group_queries(dataset)):
        raise ValueError("Эталонный пул описывает другой набор gold-запросов")
    for group in dataset["groups"]:
        qid = group["qid"]
        _check_pool(qid, group["pool"], refs[qid], {int(pid): g for pid, g in group["grades"].items()})
    a = boosting.load_model(resolve(args.model_a), "a")
    b = boosting.load_model(resolve(args.model_b), "b")
    if a.cross_encoder_id != dataset["cross_encoder_id"]:
        raise ValueError("Кросс-энкодер в артефакте A и в наборе gold различается")
    for model in (a, b):
        _model_check(model, dataset)
        model.predict(_rows(dataset["groups"][0], model.variant))  # прогрев вне замеров

    results, metric_rows = defaultdict(dict), defaultdict(list)
    for group in dataset["groups"]:
        qid, pool = group["qid"], group["pool"]
        grades = {int(pid): grade for pid, grade in group["grades"].items()}
        a_ms_start = time.perf_counter()
        a_scores = a.predict(_rows(group, "a"))
        a_rank = _rank(pool, a_scores)
        a_ms = (time.perf_counter() - a_ms_start) * 1000
        b_ms_start = time.perf_counter()
        b_scores = b.predict(_rows(group, "b"))
        b_rank = _rank(pool, b_scores)
        b_ms = (time.perf_counter() - b_ms_start) * 1000
        started = time.perf_counter()
        ce_rank = [pool[i] for i in np.argsort(-np.asarray(group["cross_encoder_scores"]))]
        ce_sort_ms = (time.perf_counter() - started) * 1000
        ce_ms = group["cross_encoder_ms"]
        feat_ms = group["features_ms"]
        timings = {
            "retriever": (pool, 0.0), "cross_encoder": (ce_rank, ce_ms + ce_sort_ms),
            "catboost_a": (a_rank, ce_ms + feat_ms + a_ms), "catboost_b": (b_rank, feat_ms + b_ms),
        }
        for name, (ranked, rerank_ms) in timings.items():
            values = query_metrics(ranked, grades, k=10)
            if values is None:
                raise ValueError(f"Нет оценок gold для qid={qid}")
            metric_rows[name].append(values)
            results[name][qid] = {
                **{key: values[source] for key, source in METRICS.items()},
                "judged": values["judged"], "depth": values["depth"],
                "coverage_top10": values["coverage"],
                "retrieval_ms": group["retrieval_ms"], "rerank_ms": rerank_ms,
                "search_ms": group["retrieval_ms"] + rerank_ms,
            }

    variants = {}
    for name, by_query in results.items():
        rows = list(by_query.values())
        aggregated = mean_over_queries(metric_rows[name], keys=METRICS.values())
        summary = {metric: aggregated[source] for metric, source in METRICS.items()}
        summary["coverage_top10"] = aggregated["coverage"]
        for metric in ("retrieval_ms", "rerank_ms", "search_ms"):
            values = sorted(row[metric] for row in rows)
            summary[f"{metric}_p50"] = statistics.median(values)
            summary[f"{metric}_p95"] = values[math.ceil(0.95 * len(values)) - 1]
        variants[name] = summary
    paired_vs_ce = {
        name: {metric: paired(results["cross_encoder"], rows, metric) for metric in METRICS}
        for name, rows in results.items() if name != "cross_encoder"
    }
    _write_json(out, {
        "variants": variants, "per_query": results, "n_queries": len(dataset["groups"]),
        "pool_size": dataset["pool_size"], "cross_encoder_id": a.cross_encoder_id,
        "doc": boosting.DOCUMENT, "paired_vs_cross_encoder": paired_vs_ce,
        "pool_source": dataset.get("pool_source", "live_retriever"),
        "live_pool_overlap": {group["qid"]: group["live_pool_overlap"] for group in dataset["groups"]
                              if group.get("live_pool_overlap") is not None},
        "inputs": {"dataset": _input_info(args.dataset), "model_a": _input_info(args.model_a),
                   "model_b": _input_info(args.model_b), "gold_pool": _input_info(args.gold_pool)},
    })
    LOG.info("Сохранено сравнение четырёх вариантов на %d запросах → %s", len(dataset["groups"]), out)


def _positive(value):
    num = int(value)
    if num <= 0:
        raise argparse.ArgumentTypeError("Ожидается положительное целое")
    return num


def _fraction(value):
    num = float(value)
    if not 0 < num < 1:
        raise argparse.ArgumentTypeError("Ожидается число между 0 и 1")
    return num


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("prepare", help="Ретрив и признаки для обучения или gold")
    queries = prep.add_mutually_exclusive_group(required=True)
    queries.add_argument("--tasks", help="Задачи обучения JSONL {query,pid,rank}")
    queries.add_argument("--queries", help="Gold JSONL {qid,query}")
    prep.add_argument("--grades", required=True, help="Кэш оценок JSONL {q,pid,g}")
    prep.add_argument("--config", default=str(repo_path("configs/pipeline.yaml")))
    prep.add_argument("--pool-size", type=_positive)
    prep.add_argument("--fixed-gold-pool", action="store_true",
                      help="Оценивать на сохранённых gold-кандидатах в их исходном порядке")
    prep.add_argument("--max-queries", type=_positive, help="Размер случайной подвыборки train")
    prep.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prep.add_argument("--cross-encoder", help="HF ID из configs/models.yaml или HF ID с SHA")
    prep.set_defaults(run=prepare)

    fit = commands.add_parser("train", help="Обучение одной арки с валидацией по запросам")
    fit.add_argument("--dataset", required=True)
    fit.add_argument("--variant", choices=("a", "b"), required=True)
    fit.add_argument("--seed", type=int, default=DEFAULT_SEED)
    fit.add_argument("--validation-fraction", type=_fraction, default=0.2)
    fit.add_argument("--iterations", type=_positive, default=400)
    fit.add_argument("--depth", type=_positive, default=6)
    fit.add_argument("--learning-rate", type=_fraction, default=0.05)
    fit.add_argument("--threads", type=_positive, default=4)
    fit.set_defaults(run=train)

    check = commands.add_parser("evaluate", help="Оценка четырёх вариантов на gold")
    check.add_argument("--dataset", required=True)
    check.add_argument("--model-a", required=True)
    check.add_argument("--model-b", required=True)
    check.set_defaults(run=evaluate)

    for command in (prep, fit, check):
        command.add_argument("--gold-queries", default=str(repo_path(DEFAULT_GOLD)),
                             help="Список независимых gold-запросов для проверки пересечений")
        command.add_argument("--out", required=True)
    for command in (prep, fit):
        command.add_argument("--stress-queries", default=str(repo_path(DEFAULT_STRESS)))
        command.add_argument("--legacy-queries", default=str(repo_path(DEFAULT_LEGACY)))
    for command in (prep, check):
        command.add_argument("--gold-pool", default=str(repo_path(DEFAULT_GOLD_POOL)))
    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, FileExistsError) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
