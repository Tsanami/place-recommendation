"""Общие числовые признаки и загрузка артефактов CatBoost для двух режимов."""
import json
import math
import re
from dataclasses import dataclass

import numpy as np

from place_search.retrieval.hybrid import weighted_rrf

SCHEMA_VERSION = 1
DOCUMENT = "reranker"
CROSS_ENCODER_MAX_LENGTH = 512
BRANCHES = ("semantic", "photo", "fulltext")
BASE_FEATURES = (
    "retriever_rank", "rrf_score", "semantic_rank", "photo_rank", "fulltext_rank",
    "rating", "log_reviews", "has_metro", "title_overlap", "category_overlap",
)
_METADATA_KEY = "place_search_ranking"
_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


def feature_names(variant):
    if variant == "a":
        return BASE_FEATURES + ("cross_encoder_score",)
    if variant == "b":
        return BASE_FEATURES
    raise ValueError(f"Неизвестный режим CatBoost: {variant}")


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _words(value):
    return set(_TOKEN_PATTERN.findall(value.casefold().replace("ё", "е"))) if isinstance(value, str) else set()


def feature_rows(ctx, query, pool, branches, cross_encoder_scores=None):
    """Строки признаков в порядке пула. Отсутствующие числа кодируются NaN."""
    if cross_encoder_scores is not None and len(cross_encoder_scores) != len(pool):
        raise ValueError("Число скоров кросс-энкодера не совпало с размером пула")
    ranks = {
        name: {pid: i for i, pid in enumerate(branches.get(name, ()), start=1)}
        for name in BRANCHES
    }
    rrf = {pid: score for pid, score, _ in weighted_rrf(branches, ctx.cfg["rrf_weights"])}
    words = _words(query)
    rows = []
    for i, pid in enumerate(pool):
        try:
            meta = ctx.meta_by_pid.loc[pid]
        except KeyError:
            meta = {}
        reviews = _number(meta.get("reviewsCount"))
        metro = meta.get("metro")
        row = [float(i + 1), rrf.get(pid, math.nan)]
        row.extend(float(ranks[name].get(pid, math.nan)) for name in BRANCHES)
        row.extend([
            _number(meta.get("totalScore")), math.log1p(reviews) if reviews >= 0 else math.nan,
            float(isinstance(metro, str) and bool(metro.strip())),
            len(words & _words(meta.get("title"))) / max(1, len(words)),
            len(words & _words(meta.get("categories"))) / max(1, len(words)),
        ])
        if cross_encoder_scores is not None:
            value = _number(cross_encoder_scores[i])
            if not math.isfinite(value):
                raise ValueError(f"Некорректный скор кросс-энкодера для pid={pid}")
            row.append(value)
        rows.append(row)
    return rows


def model_metadata(variant, cross_encoder_id=None):
    """Метаданные в самом CBM связывают модель, признаки и кросс-энкодер."""
    if bool(cross_encoder_id) != (variant == "a"):
        raise ValueError("Для режима A требуется ID кросс-энкодера, для B поле должно быть пустым")
    return {_METADATA_KEY: json.dumps({
        "schema_version": SCHEMA_VERSION,
        "variant": variant,
        "features": feature_names(variant),
        "cross_encoder_id": cross_encoder_id,
        "document": DOCUMENT if cross_encoder_id else None,
        "cross_encoder_max_length": CROSS_ENCODER_MAX_LENGTH if cross_encoder_id else None,
    })}


@dataclass(frozen=True)
class BoostingModel:
    model: object
    variant: str
    cross_encoder_id: str | None

    def predict(self, rows):
        if len(rows) == 0:
            return np.empty(0, dtype=float)
        matrix = np.asarray(rows, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != len(feature_names(self.variant)):
            raise ValueError("Строки признаков несовместимы со схемой CatBoost")
        scores = np.asarray(self.model.predict(matrix, thread_count=1), dtype=float)
        if scores.shape != (len(rows),) or not np.isfinite(scores).all():
            raise ValueError("CatBoost вернул некорректные скоры")
        return scores


def load_model(path, variant):
    """Ленивая загрузка CatBoost. Несовместимый артефакт отклоняется при загрузке."""
    from catboost import CatBoostRanker

    model = CatBoostRanker()
    model.load_model(str(path), format="cbm")
    try:
        metadata = json.loads(model.get_metadata().get(_METADATA_KEY, "{}"))
        cross_encoder_id = metadata.get("cross_encoder_id")
        expected = json.loads(model_metadata(variant, cross_encoder_id)[_METADATA_KEY])
        if metadata == expected and tuple(model.feature_names_) == feature_names(variant):
            return BoostingModel(model, variant, cross_encoder_id)
    except (TypeError, AttributeError, ValueError):
        pass
    raise ValueError(f"Несовместимая схема или режим артефакта CatBoost: {path}")
