"""
Загрузка артефактов с диска в единый Context
=============================================
Убирает зависимость от глобалей ноутбука: модель, FAISS-индексы, метаданные
и BM25 грузятся с диска в один объект, который передаётся в ретривер/реранкер.

Используется всеми скриптами:
    from place_search.artifacts import load_context
    ctx = load_context("configs/pipeline.yaml")
"""
import re
import json
import pickle
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Callable

import numpy as np
import pandas as pd

from place_search.core.paths import repo_path, resolve
from place_search.documents.place_cards import PlaceCards, load_extra_map, DEFAULT_EXTRA_MAP

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════
# BM25-токенизация (русский, лемматизация)
# ════════════════════════════════════════════════════════════════
_STOPWORDS = set("и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между это the a an and or of to in for is are was on at by with this that".split())
_token_re = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)


def _make_tokenizer():
    import pymorphy3
    morph = pymorphy3.MorphAnalyzer()
    cache = {}

    def lemma(t):
        if t in cache:
            return cache[t]
        r = morph.parse(t)[0].normal_form if re.search(r"[а-яё]", t) else t
        cache[t] = r
        return r

    def tokenize(text):
        if not isinstance(text, str):
            return []
        out = []
        for t in _token_re.findall(text.lower()):
            if t in _STOPWORDS or len(t) < 2:
                continue
            l = lemma(t)
            if l not in _STOPWORDS:
                out.append(l)
        return out
    return tokenize


# ════════════════════════════════════════════════════════════════
# Context — всё состояние пайплайна
# ════════════════════════════════════════════════════════════════
@dataclass
class Context:
    cfg: dict
    device: str
    model: object
    text_index: object
    photo_mean_index: Optional[object]
    meta: pd.DataFrame
    meta_by_pid: pd.DataFrame
    bm25: object
    pid_list: list
    tokenize: Callable
    cards: PlaceCards          # карточки мест и их документы (src/place_search/documents/place_cards.py)


# ключи конфига с путями: в pipeline.yaml они от корня репо → после загрузки абсолютные
CONFIG_PATH_KEYS = ("artifacts_dir", "place_extra_map", "eval_path")


def _load_config(path):
    import yaml
    with open(resolve(path), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k in CONFIG_PATH_KEYS:
        if cfg.get(k):
            cfg[k] = str(repo_path(cfg[k]))
    return cfg


def load_context(config_path="configs/pipeline.yaml", with_bm25=True, with_model=True):
    """Грузит модель, FAISS-индексы, метаданные и BM25 в один Context.
    with_model=False — не грузить jina (для чисто BM25/метаданных задач: быстрее, без GPU)."""
    import torch
    import faiss
    from transformers import AutoModel

    # На macOS faiss-cpu (pip-wheel) и torch несут разные копии libomp.dylib —
    # KMP_DUPLICATE_LIB_OK (см. скрипт запуска) разрешает их сосуществование.
    # faiss здесь не узкое место (Flat-индекс на 7k векторов) — держим его в 1 поток
    # для надёжности почти бесплатно. torch НЕ ограничиваем — иначе bge-reranker
    # (560M, CPU) становится в десятки раз медленнее на полном eval.
    faiss.omp_set_num_threads(1)

    cfg = _load_config(config_path)
    adir = Path(cfg["artifacts_dir"])
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"      # Apple Silicon GPU — критично для скорости на M-чипах
    else:
        device = "cpu"
    log.info("Загрузка артефактов из %s (device=%s)", adir, device)

    # ── Модель ──
    model = None
    if with_model:
        # jina-clip remote-код при импорте тянет transformers...clip.clip_loss, убранный в новых
        # версиях transformers → ImportError (одна из причин пина 4.44). Возвращаем символ: на
        # ИНФЕРЕНСЕ он НЕ вызывается (только на обучении), тело неважно. Гард hasattr → на старом
        # transformers не трогаем (там clip_loss настоящий). NB: не факт, что снимает ОТДЕЛЬНЫЙ
        # meta-tensor crash 5.x — проверить end-to-end (encode_text/encode_image) до снятия пина.
        import transformers.models.clip.modeling_clip as _mc
        if not hasattr(_mc, "clip_loss"):
            def _clip_loss(similarity):
                lp_t = torch.diagonal(torch.nn.functional.log_softmax(similarity, dim=-1))
                lp_i = torch.diagonal(torch.nn.functional.log_softmax(similarity, dim=0))
                return -(lp_t + lp_i) / 2.0
            _mc.clip_loss = _clip_loss
            log.info("Шим transformers.clip_loss установлен (новый transformers без clip_loss)")
        from place_search.core.revisions import encoder_kwargs          # revision + code_revision из configs/models.yaml
        model = AutoModel.from_pretrained(cfg["model_name"], trust_remote_code=True,
                                          **encoder_kwargs(cfg["model_name"])).to(device).eval()
        if device == "cuda":
            model = model.half()
        log.info("Модель %s загружена", cfg["model_name"])
        # Прогрев: jina-clip-v2 инициализирует CLIP-токенизатор лениво при первом encode_text.
        # Вызываем здесь, пока реранкер ещё не загружен, чтобы избежать SIGSEGV на macOS.
        model.encode_text(["warmup"], max_length=16)
    else:
        log.info("Модель НЕ загружается (with_model=False) — доступны BM25/метаданные")

    # ── FAISS-индексы ──
    text_index = faiss.read_index(str(adir / "faiss_text.index"))
    log.info("FAISS текст: %d векторов", text_index.ntotal)
    photo_path = adir / "faiss_photo_mean.index"
    photo_mean_index = faiss.read_index(str(photo_path)) if photo_path.exists() else None
    if photo_mean_index is not None:
        log.info("FAISS фото-среднее: %d векторов", photo_mean_index.ntotal)

    # ── Метаданные ──
    meta = pd.read_csv(adir / "places_metadata.csv")
    meta_by_pid = meta.set_index("place_id")
    pid_list = meta["place_id"].tolist()
    log.info("Метаданные: %d мест", len(meta))
    extra_path = cfg.get("place_extra_map", DEFAULT_EXTRA_MAP)
    cards = PlaceCards(meta, load_extra_map(extra_path), extra_source=extra_path)

    # ── BM25 (кэшируется в pickle) ──
    bm25, tokenize = None, _make_tokenizer()
    if with_bm25:
        from rank_bm25 import BM25Okapi
        cache = adir / "bm25_cache.pkl"
        if cache.exists():
            with open(cache, "rb") as f:
                bm25 = pickle.load(f)
            log.info("BM25 загружен из кэша")
        else:
            log.info("Строю BM25 (лемматизация, ~1-2 мин)...")
            tok_corpus = [tokenize(cards.document(p, "index")) for p in pid_list]
            bm25 = BM25Okapi(tok_corpus)
            with open(cache, "wb") as f:
                pickle.dump(bm25, f)
            log.info("BM25 построен и сохранён в кэш")

    return Context(cfg=cfg, device=device, model=model,
                   text_index=text_index, photo_mean_index=photo_mean_index,
                   meta=meta, meta_by_pid=meta_by_pid, bm25=bm25,
                   pid_list=pid_list, tokenize=tokenize, cards=cards)
