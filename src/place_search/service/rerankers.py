# -*- coding: utf-8 -*-
"""Арки реранкера: список для выбора, ленивая потокобезопасная загрузка и кэш."""
import logging
import threading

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
    """HF-id прогретых арок — в /health и /rerankers."""
    return list(_CACHE)


def listing():
    """Для /rerankers: метки арок (первая — дефолт), подсказка и какие уже загружены."""
    labels = list(RERANKERS_UI)
    return {"rerankers": labels, "default": labels[0], "info": RERANKER_INFO, "loaded": loaded()}
