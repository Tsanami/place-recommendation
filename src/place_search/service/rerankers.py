# -*- coding: utf-8 -*-
"""Арки реранкера: список для выбора, ленивая потокобезопасная загрузка и кэш."""
import logging
import os
import threading
from pathlib import Path

log = logging.getLogger(__name__)

RERANK_MAX_LEN = 512        # полный контекст (как в проде/eval). Можно снизить до 256 ради скорости,
                            # но это режет качество — держим 512. Документ места — ctx.cards (reranker).

# реранкеры для выбора (метка UI → HF-id[@revision]); фрозен + ветки абляции.
# Метки КОРОТКИЕ — иначе в узком дропдауне каретка налезает на текст (описание — в info).
RERANKERS_UI = {
    "v3-glm":   "Tsanami/bge-reranker-msk-ft@v3-glm",     # первый = дефолт (лучший на gold)
    "v3-qwen":  "Tsanami/bge-reranker-msk-ft@v3-qwen",
    "frozen":   "BAAI/bge-reranker-v2-m3",
}
RERANKER_INFO = "v3-glm — лучший на gold (MAP@10 0.89) · v3-qwen — на qwen-негативах · frozen — база"
_CACHE = {}          # кэш загруженных реранкеров: hf_id -> (tok, model, scorer)
_LOCK = threading.Lock()   # чтобы фон-догрев и запрос не грузили один реранкер дважды
BOOST_MODES = {"catboost-ce": "a", "catboost-fast": "b"}
_BOOST_CACHE = {}
_BOOST_LOCK = threading.Lock()


def boost_path(label):
    variant = BOOST_MODES.get(label)
    if variant:
        path = os.environ.get(f"PLACE_SEARCH_CATBOOST_{variant.upper()}")
        if path:
            return Path(path).expanduser()
    return None


def get_boost_model(label, path):
    """Файл задаёт оператор сервиса. В /search клиент выбирает только метку."""
    from place_search.reranking.boosting import load_model

    key = (label, path)
    if key in _BOOST_CACHE:
        return _BOOST_CACHE[key]
    with _BOOST_LOCK:
        if key not in _BOOST_CACHE:
            _BOOST_CACHE[key] = load_model(path, BOOST_MODES[label])
        return _BOOST_CACHE[key]


def encoder_for_boost(model):
    """Используем уже прогретую арку, только если её ревизия совпадает с обучением."""
    from place_search.core.revisions import pin

    if model.cross_encoder_id:
        for ref in RERANKERS_UI.values():
            if pin(ref) == model.cross_encoder_id:
                return ref
    return model.cross_encoder_id


def get_reranker(hf_id):
    """Кэшированная загрузка реранкера по HF-id[@revision] (потокобезопасно)."""
    hit = _CACHE.get(hf_id)
    if hit is not None:      # загруженная арка не ждёт замок, пока фон-догрев грузит ДРУГУЮ
        return hit           # (на старте Colab это минуты): в кэш кладём только готовую модель
    with _LOCK:
        if hf_id not in _CACHE:
            from place_search.reranking.cross_encoder import load_reranker, make_rerank_scorer
            log.info("Гружу реранкер %s ...", hf_id)
            tok, model = load_reranker(hf_id)
            scorer = make_rerank_scorer(tok, model, max_length=RERANK_MAX_LEN)  # 256 ток → быстрее
            try:
                scorer("прогрев", ["прогрев"])   # первый forward = cudnn-автотюн/аллокация → делаем заранее
            except Exception:
                pass
            _CACHE[hf_id] = (tok, model, scorer)
    return _CACHE[hf_id]


def is_loaded(hf_id):
    """Арка уже в памяти (иначе первый запрос к ней — скачивание и загрузка, этап model_load)."""
    return hf_id in _CACHE


def loaded():
    """HF-id прогретых арок и метки подключённых моделей CatBoost."""
    return list(_CACHE) + [label for label in BOOST_MODES if (label, boost_path(label)) in _BOOST_CACHE]


def listing():
    """Для /rerankers: метки арок (первая — дефолт), подсказка и какие уже загружены."""
    labels = list(RERANKERS_UI)
    labels.extend(label for label in BOOST_MODES if boost_path(label))
    info = RERANKER_INFO
    if "catboost-ce" in labels:
        info += " · catboost-ce — бустинг поверх кросс-энкодера"
    if "catboost-fast" in labels:
        info += " · catboost-fast — бустинг без кросс-энкодера"
    return {"rerankers": labels, "default": labels[0], "info": info, "loaded": loaded()}
