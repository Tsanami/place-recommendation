# -*- coding: utf-8 -*-
"""
app_demo.py — живой Gradio-демо каскада retrieve→rerank «Рекомендация мест».

Показывает работу пайплайна на вводимом запросе:
  запрос → ретривер (jina + BM25 + фото, слияние RRF) → реранкер (bge cross-encoder) → топ.
Две колонки бок о бок: топ ретривера vs топ после реранкера, с бейджем «↑ поднят с #N»
(с какой глубины реранкер вытащил место — главный смысл каскада) и источником (sem/bm25/photo).

Запуск на Colab (GPU, публичная ссылка на 72ч):
    !pip -q install gradio
    # (репо склонирован, артефакты vectorized_output/ на месте, configs/pipeline.yaml есть)
    !python app_demo.py            # поднимет share-ссылку https://xxated.gradio.live

Локально (Mac/MPS, медленно):
    python app_demo.py --no-share  # http://localhost:7860

Переиспользует src.artifacts / src.retrieval / rerank_stage3 — та же логика, что в проде.
"""
import os, sys, html, json, argparse, logging
from pathlib import Path

# ловушки macOS (на Colab/cuda безвредно): двойной libomp faiss+torch → SIGSEGV
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("demo")

# ─────────────────────────── параметры ───────────────────────────
CONFIG = "configs/pipeline.yaml"
DEFAULT_POOL = 100          # ПРОД-глубина: реранкер переупорядочивает весь пул 100 — как в eval (07)
                            # и в generate_candidates. Было 50 ради скорости UI на CPU/MPS.
DEFAULT_TOPN = 100          # отдаём фронту ВСЮ переранжированную глубину: он листает её сам
                            # (по 10 на страницу) и своей пагинацией показывает скрытых фильтром.
GRADIO_TOPN = 10            # ...но встроенный Gradio-UI рисует две колонки карточек HTML-ом —
                            # 100 штук там нечитаемы, поэтому у его слайдера свой дефолт.
RERANK_MAX_LEN = 512        # полный контекст (как в проде/eval). Можно снизить до 256 ради скорости,
                            # но это режет качество — держим 512. Документ места — CTX.cards (reranker).

# реранкеры для выбора (метка UI → HF-id[@revision]); фрозен + ветки абляции.
# Метки КОРОТКИЕ — иначе в узком дропдауне каретка налезает на текст (описание — в info).
RERANKERS_UI = {
    "v3-glm":   "Tsanami/bge-reranker-msk-ft@v3-glm",     # первый = дефолт (лучший на gold)
    "v3-qwen":  "Tsanami/bge-reranker-msk-ft@v3-qwen",
    "frozen":   "BAAI/bge-reranker-v2-m3",
}
RERANKER_INFO = "v3-glm — лучший на gold (MAP@10 0.89) · v3-qwen — на qwen-негативах · frozen — база"

EXAMPLES = [   # ДОСЛОВНО из gold (broad / narrow / corner) — иначе оценки судьи не приклеятся
    "кафешки где можно поработать с ноутбуком",                     # g018 broad
    "ресторан для свидания с панорамным видом на ночной город",     # g047 narrow
    "куда сходить с девушкой на свидание",                          # gold
    "бары с разливным пивом и настолками у метро",                  # g026 narrow
    "тихие набережные где можно посидеть с книгой",                 # g023 broad
    "где крутят самую годную шавуху",                               # сленг — corner
    "догфрендли кофейня пускают с большой собакой",                 # corner
]

# ── оценки судьи для режима «метрика в моменте» (только gold-запросы, 67 шт.) ──
# Первый существующий кэш побеждает. Формат {q, pid, g}; q = ТЕКСТ запроса (bytext)
# ИЛИ qid (финальный кэш) — оба понимаем. Llama выше Qwen: судья ближе к человеку (κ 0.69 vs 0.47).
JUDGE_CACHES = [
    "judge_files/judge_cache_goldcrit_llama_cot.jsonl",   # Llama-3.3-70B CoT (появится после пересуда)
    "judge_files/judge_gold_llama_cot_bytext.jsonl",
    "judge_files/judge_gold_qwen72b_cot_bytext.jsonl",    # Qwen72B CoT full-pool (текущий)
    "judge_gold_qwen72b_cot_bytext.jsonl",
]
GOLD_QUERIES = "outputs_results/gold_queries.jsonl"       # qid↔текст (для кэшей с q=qid)

# ── метрики судьи: ФИКСИРОВАННАЯ глубина (Шаг 4) ──
# Метрики считаем всегда @METRICS_K, независимо от того, сколько карточек показано
# (было @N показанных: при top_n=30 «prec@30» несравним ни с 07_eval_gold, ни между экранами).
# 10 = как в scripts/07_eval_gold.py (ks=(1,5,10), map@10, mrr@10, ndcg@10).
METRICS_K = 10

# ── «Почему подходит»: фрагменты, зависящие от ЗАПРОСА (Шаг 1) ──
# 0-2 КОРОТКИХ куска ИЗ ДАННЫХ МЕСТА (дословно, без генерации): положительные аспекты,
# предложения отзывов, фичи из «Особенностей». Скоринг = косинус jina(запрос, фрагмент)
# + бонус за пересечение лемм (pymorphy3 через ctx.tokenize). Ничего не прошло порог → why=[]
# (пусто лучше, чем нерелевантно — фронт просто не рисует блок).
WHY_MIN_SCORE = 0.46          # порог итогового скора; подобран scripts/why_tune.py (см. таблицу в отчёте)
WHY_LEMMA_BONUS = 0.02        # прибавка за КАЖДУЮ общую лемму запроса и фрагмента
WHY_LEMMA_BONUS_MAX = 3       # ...но не более чем за N лемм (иначе длинный фрагмент выигрывает формально)
WHY_MAX_FRAGMENTS = 2         # сколько фрагментов показываем на карточке
WHY_MAX_TAG_FRAGMENTS = 1     # из них не больше одного «тега» (аспект/фича): у коротких строк косинус
                              # систематически выше, чем у предложений, — иначе они вытесняют отзывы
WHY_MAX_CHARS = 90            # длина фрагмента в выдаче (режем по границе слова, добавляем «…»)
WHY_CAND_PER_PLACE = 10       # кандидатов на место → кодируем; латентность ≈ 27 мс/фрагмент на MPS
WHY_MIN_FRAG_CHARS = 20       # предложение короче — не информативно («Очень вкусно.»). 20, а не 25:
                              # «Очень вкусная шаурма!» = 21 символ, и это лучший возможный фрагмент
WHY_MAX_FRAG_CHARS = 220      # длиннее — это абзац, а не фрагмент
WHY_SENT_POOL = 60            # сколько предложений отзывов держать в кандидатах места (до отбора)
WHY_ENC_MAX_LEN = 64          # max_length кодировщика для фрагментов (хватает на 220 символов)
WHY_ENC_BATCH = 32            # батч jina. На MPS каждый forward материализует LoRA-эмбеддинги (~1 ГБ,
                              # ~0.8 с) → батч крупнее = заметно быстрее, но 64 ловит OOM; при OOM
                              # _encode_fragments сам откатывается на половинный батч
WHY_ENC_CHUNK = 64            # сколько текстов кодировать за один вызов encode_text НА MPS; между
                              # вызовами чистим кэш — иначе временные LoRA-тензоры копятся в OOM.
                              # На cuda/cpu ограничение не нужно: вся выдача уходит ОДНИМ вызовом
WHY_EMB_CACHE_MAX = 20000     # кэш эмбеддингов {текст фрагмента: вектор}, FIFO (повторные запросы — бесплатно)
WHY_FRAG_CACHE_MAX = 20000    # кэш разобранных кандидатов {pid: [...]} — text_block статичен
WHY_DEDUP_JACCARD = 0.6       # пересечение лемм выше → считаем фрагменты дублями
WHY_ASPECT_MAX = 2            # аспектов в кандидаты (их мало и они короткие — не занимаем ими слоты)
WHY_FEATURE_MAX = 2           # фич в кандидаты; остальные слоты — предложениям отзывов (там сигнал)
WHY_ASPECT_MIN_POS = 5        # аспект «положительный», если ≥5 плюсов ...
WHY_ASPECT_POS_RATIO = 3.0    # ... и плюсов ≥3× больше минусов (иначе аспект спорный — не показываем)
WHY_MAX_PIDS = 30             # мест в одном запросе /why: фронт шлёт страницу (10), больше — обрезаем

# ── Саммари карточки (Шаг 2) ──
SUMMARY_MAX_CHARS = 300       # сколько символов саммари отдаём фронту (режем по границе предложения/слова)
SUMMARY_MIN_REVIEW_CHARS = 60 # отзыв короче — не саммари
SUMMARY_REVIEW_SCAN = 5       # сколько первых отзывов рассматривать как кандидатов в саммари
SUMMARY_MIN_NEURO_CHARS = 20  # «Описание» короче — считаем пустым и уходим в отзыв

# ── Гео (Шаг 3) ──
MOSCOW_CENTER = (55.7558, 37.6173)   # для dist_center_km: подсветить выбросы за городом

# ── Запросы «что + где» («шаурма у покровки») — src/geo_intent.py ──
# Место из запроса распознаётся по справочнику; поиск и реранкер получают «что», выдача — места
# района (R_max от якорей места), порядок = скор реранкера × множитель близости. Параметры радиуса
# и затухания — в src/geo_intent.py (одни на демку, тесты и отчёт по стресс-набору).
GAZETTEER = "data/gazetteer.json"    # data/build_gazetteer.py; едет с репо (исключение в .gitignore)
GEO_PLAUSIBLE_TOP = 200              # глобальный топ по «что»: мало его мест в районе → район шире
GEO_POINTS_MAX = 50                  # якорей места в ответе (для карты); у длинной улицы их до 50

# ─────────────────────── ленивая загрузка ────────────────────────
import threading
PHOTOS_CSV = "data/photo_map.csv"        # компактная карта pid → 5 фото (~3МБ, едет с репо;
                                         # собрана из places_full_v4.csv, который 132МБ и в git не идёт)
GEO_CSV = "data/geo_map.csv"             # компактная карта pid → (lat,lng), ~0.2МБ, для расстояния
CTX = None
_PHOTOS = None           # pid -> список URL фото (ленивая загрузка в boot)
_GEO = None              # pid -> (lat, lng)
_GEO_ARR = None          # (pids, lats, lngs) — массивы из _GEO для векторного расстояния до якорей
_GAZ = None              # справочник мест (src.geo_intent.Gazetteer) для разбора «что + где»
_GAZ_STATUS = "not_loaded"   # ok | missing | error: … — в /health (иначе гео молча выключено)
_RERANKERS = {}          # кэш загруженных реранкеров: hf_id -> (tok, model, scorer)
_RR_LOCK = threading.Lock()   # чтобы фон-догрев и запрос не грузили один реранкер дважды


def boot():
    """Однократная загрузка контекста (jina+FAISS+BM25+карточки мест). Идемпотентно.
    Само-восстановление после hot-reload: importlib.reload обнуляет модульные глобали
    (_PHOTOS, _GEO), а модели дороги — CTX/реранкеры восстанавливают вручную, остальное чиним тут."""
    global CTX
    if CTX is not None:
        if getattr(CTX, "cards", None) is None:  # CTX создан кодом ДО src/place_cards (reload через обновление)
            from src.place_cards import PlaceCards
            CTX.cards = PlaceCards.from_config(CTX.cfg)
        _load_photos()                           # idempotent: перезагрузит карту, если reload её обнулил
        _load_geo()
        _load_gaz()
        return
    from src.artifacts import load_context
    log.info("Гружу контекст (jina + FAISS + BM25)...")
    CTX = load_context(CONFIG)
    dev = getattr(CTX, "device", "?")
    log.info("Контекст готов: %d мест | device=%s.", len(CTX.meta_by_pid), dev)
    if str(dev) != "cuda":
        log.warning("device=%s (не cuda!) — запросы будут медленными, риск 504 на share-ссылке. "
                    "На Colab: Runtime → Change runtime type → GPU.", dev)
    _load_photos()
    _load_geo()
    _load_gaz()


def _load_gaz():
    """Справочник мест для «что + где». Мягко, но ГРОМКО: нет файла → гео-разбор выключен,
    причина в /health (урок карты Часы/Аспекты: файл не ехал с репо, и всё молча считалось без него)."""
    global _GAZ, _GAZ_STATUS
    if _GAZ is not None:
        return
    if not os.path.exists(GAZETTEER):
        _GAZ_STATUS = "missing"
        log.warning("ГЕО-РАЗБОР ВЫКЛЮЧЕН: нет %s (CWD=%s) — «шаурма у покровки» ищется как раньше, "
                    "без района. Собрать: python data/build_gazetteer.py", GAZETTEER, os.getcwd())
        return
    try:
        from src.geo_intent import load_gazetteer
        _GAZ = load_gazetteer(os.path.abspath(GAZETTEER))
        _GAZ_STATUS = "ok"
        log.info("Справочник мест: %d локаций, %d названий (%s)",
                 len(_GAZ.locations), sum(len(v) for v in _GAZ.index.values()), GAZETTEER)
    except Exception as e:
        _GAZ_STATUS = f"error: {type(e).__name__}: {e}"
        log.warning("ГЕО-РАЗБОР ВЫКЛЮЧЕН: справочник %s не загрузился: %s", GAZETTEER, e)


def _geo_intent(query):
    """Разбор «что + где» → GeoIntent | None. Справочник не загружен или разбор упал → None
    (поиск идёт как раньше, причина — в /health), поиск не роняем."""
    if _GAZ is None:
        return None
    try:
        from src.geo_intent import parse_geo
        return parse_geo(query, _GAZ)
    except Exception as e:
        log.warning("гео-разбор упал на «%s»: %s: %s — ищу без района", query, type(e).__name__, e)
        return None


def geo_status():
    """Для /health: работает ли разбор «что + где» и почему нет."""
    return {"available": _GAZ is not None, "reason": _GAZ_STATUS,
            "locations": len(_GAZ.locations) if _GAZ is not None else 0}


def _geo_dists(points):
    """{pid: км до ближайшего якоря места из запроса} для всех мест с координатами."""
    global _GEO_ARR
    from src.geo_intent import min_dist_km
    if _GEO_ARR is None or len(_GEO_ARR[0]) != len(_GEO or {}):
        items = sorted((_GEO or {}).items())
        _GEO_ARR = (np.array([p for p, _ in items], dtype=np.int64),
                    np.array([ll[0] for _, ll in items], dtype=np.float64),
                    np.array([ll[1] for _, ll in items], dtype=np.float64))
    pids, lats, lngs = _GEO_ARR
    if not len(pids):
        return {}
    d = min_dist_km(lats, lngs, points)
    return {int(p): float(x) for p, x in zip(pids, d)}


def _load_photos():
    """pid → список URL фото (photo_1..5_url) из PHOTOS_CSV (get-altay грузятся в <img> без
    Referer; get-vh = видео, пропускаем). Мягко: нет файла → карточки без картинок."""
    global _PHOTOS
    if _PHOTOS is not None:
        return
    _PHOTOS = {}
    try:
        import re as _re
        import pandas as pd
        want = _re.compile(r"^(place_id|photo_[1-5]_url)$")
        df = pd.read_csv(PHOTOS_CSV, usecols=lambda c: bool(want.match(c)))
        cols = sorted(c for c in df.columns if c != "place_id")
        for row in df[["place_id"] + cols].itertuples(index=False):
            pid, urls = row[0], []
            for u in row[1:]:
                u = str(u)
                if u.startswith("http") and "get-vh" not in u:
                    urls.append(u)
            if urls:
                _PHOTOS[int(pid)] = urls
        log.info("Фото-карта: %d мест (до 5 фото) из %s", len(_PHOTOS), PHOTOS_CSV)
    except Exception as e:
        log.warning("Фото не загружены (%s): %s — карточки без картинок", PHOTOS_CSV, e)


def _load_geo():
    """pid → (lat, lng) из GEO_CSV — для расстояния до пользователя. Мягко: нет файла → без гео."""
    global _GEO
    if _GEO is not None:
        return
    _GEO = {}
    try:
        import pandas as pd
        df = pd.read_csv(GEO_CSV, usecols=["place_id", "lat", "lng"])
        for pid, lat, lng in df.itertuples(index=False):
            try:
                lat, lng = float(lat), float(lng)
            except (ValueError, TypeError):
                continue
            if lat == lat and lng == lng:            # не NaN
                _GEO[int(pid)] = (round(lat, 6), round(lng, 6))
        log.info("Гео-карта: %d мест из %s", len(_GEO), GEO_CSV)
    except Exception as e:
        log.warning("Гео не загружено (%s): %s — карточки без расстояния", GEO_CSV, e)


_JUDGE = None            # норм. текст запроса -> {pid: g} (лениво из JUDGE_CACHES)
_JUDGE_SRC = None        # имя файла-источника (показываем в UI — чтобы знать, чей судья)
_JUDGE_STATUS = "not_loaded"   # ok | no_cache | no_query_map | error — почему режим недоступен


def _norm_q(q):
    return " ".join(str(q).lower().split())


def _looks_like_qid(k):
    """'g000' — это qid из кэша, а не текст запроса (значит ремап qid→текст не сработал)."""
    return len(k) > 1 and k[0] == "g" and k[1:].isdigit()


def _load_judge():
    """Оценки судьи gold full-pool → {норм. текст запроса: {pid: g}}.

    Мягко: нет кэша / нет карты qid→текст → режим недоступен, ПРИЧИНА в _JUDGE_STATUS
    (её отдаём в /health и на фронт — иначе сбой выглядит как «запрос не из gold»).
    НЕУДАЧУ НЕ КЭШИРУЕМ (_JUDGE остаётся None): файл, положенный уже после старта бэкенда,
    подхватится на следующем запросе без рестарта процесса."""
    global _JUDGE, _JUDGE_SRC, _JUDGE_STATUS
    if _JUDGE:                                   # успешная загрузка кэшируется, пустая — нет
        return _JUDGE
    try:
        qid2text = {}
        if os.path.exists(GOLD_QUERIES):
            for ln in open(GOLD_QUERIES, encoding="utf-8"):
                if ln.strip():
                    r = json.loads(ln)
                    qid2text[r["qid"]] = r["query"]
        path = next((p for p in JUDGE_CACHES if os.path.exists(p)), None)
        if path is None:
            _JUDGE_STATUS = "no_cache"
            log.warning("Оценки судьи ВЫКЛЮЧЕНЫ: не найден ни один кэш. Искал %s | CWD=%s",
                        JUDGE_CACHES, os.getcwd())
            return {}
        m = {}
        for ln in open(path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            text = qid2text.get(r["q"], r["q"])          # q=qid → текст; иначе уже текст
            m.setdefault(_norm_q(text), {})[int(r["pid"])] = int(r["g"])
        # Ловушка (наступали на Colab): кэш ключуется по qid (g000…), а GOLD_QUERIES рядом нет →
        # ключами карты остаются qid, запрос пользователя не сопоставляется НИКОГДА,
        # и внешне это неотличимо от «запрос не из gold-набора». Ловим явно.
        if m and all(_looks_like_qid(k) for k in m):
            _JUDGE_STATUS = "no_query_map"
            log.warning("Оценки судьи ВЫКЛЮЧЕНЫ: кэш %s ключуется по qid, а %s не найден "
                        "(CWD=%s) — qid→текст не сопоставить", path, GOLD_QUERIES, os.getcwd())
            return {}
        _JUDGE, _JUDGE_SRC, _JUDGE_STATUS = m, os.path.basename(path), "ok"
        log.info("Оценки судьи: %d запросов, источник %s", len(_JUDGE), path)
    except Exception as e:
        _JUDGE_STATUS = "error"
        log.warning("Оценки судьи не загружены: %s", e)
        return {}
    return _JUDGE


def judge_status():
    """Статус режима оценок для /health и UI: доступен ли, почему нет, сколько запросов покрыто."""
    m = _load_judge()
    return {"available": bool(m), "reason": _JUDGE_STATUS,
            "source": _JUDGE_SRC, "n_queries": len(m)}


def _judge_metrics(items, pool_grades, shown):
    """Метрики «в моменте» по выдаче — src.ranking_metrics (те же формулы, что у 07 и у JS-двойника
    фронта), ФИКСИРОВАННАЯ глубина METRICS_K, а не «сколько показано». items уже обрезаны до METRICS_K.
    Значения не округлены — округляет фронт; R = 0 → бинарные метрики null («—»)."""
    from src.ranking_metrics import query_metrics
    if not items:
        return None
    m = query_metrics([it["pid"] for it in items], pool_grades, k=METRICS_K)
    if m is not None:
        m["shown"] = shown                       # карточек В ВЫДАЧЕ (метрики всё равно @METRICS_K)
    return m


# ─────────────── «Почему подходит» + саммари: разбор данных места ───────────────
# Всё ниже работает НА ЛЕТУ из карточки места (CTX.cards: отзывы, особенности, аспекты) —
# переиндексации нет. Дословность: показываем ТОЛЬКО куски исходного текста места.
import re

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
# фразы явного негатива: такой фрагмент не «почему подходит», даже если он близок к запросу
_NEG_RE = re.compile(
    r"(ужасн|отвратительн|омерзительн|хамств|хамл|хамит|невкусн|не вкусн|не рекоменд|"
    r"разочарова|обман|грязн|в грязи|антисанитар|испорчен|отрави|тошнот|никогда больше|"
    r"больше не приду|не советую|ужас|кошмар|отврат|дорого и невкусно|зря потрат|убог|"
    r"не хватает|минус|жаль|развод)", re.I)
# русский грустный смайл «(((» / «все желтое(» — негатив без единого «негативного» слова.
# Ловим НЕПАРНУЮ открывающую скобку (у парной «(текст)» пара есть).
_SAD_SMILE_RE = re.compile(r"\((?=[^)]*$)")
# фича-отрицание: «доставка еды: нет по умолчанию», «вход на коляске: недоступно»
_FEAT_NEG_RE = re.compile(r":\s*(нет|недоступн|отсутств|не предоставл|запрещ|не специализ)", re.I)
# фичи-пустышки (ничего не объясняют в выдаче)
_FEAT_SKIP_RE = re.compile(r"^(кухня|способ оплаты|цены|акции|тип оплаты)\s*:\s*$", re.I)

_WHY_FRAGS = {}          # pid -> [{text, source, ...}] — статичные кандидаты места (разбор text_block)
_WHY_EMB = {}            # текст фрагмента -> np.ndarray(1024) нормированный (FIFO, WHY_EMB_CACHE_MAX)
_LEMMA_CACHE = {}        # текст -> frozenset лемм (ctx.tokenize дорогой на длинных строках)
_ENC_LOCK = threading.Lock()   # jina — один проход за раз: ретрив идёт в потоке /search/stream, а
                               # «почему подходит» — отдельными /why из threadpool; параллельные forward'ы
                               # на MPS копят LoRA-тензоры до OOM / exit 133. Заодно бережёт кэш _WHY_EMB


def _lemmas(text):
    """Леммы строки через ctx.tokenize (pymorphy3 + выброс стоп-слов) с кэшем."""
    key = text[:200]
    v = _LEMMA_CACHE.get(key)
    if v is None:
        v = frozenset(CTX.tokenize(text)) if CTX is not None else frozenset()
        if len(_LEMMA_CACHE) < 50000:
            _LEMMA_CACHE[key] = v
    return v


def _positive_aspects(card):
    """Аспекты места с ПОЛОЖИТЕЛЬНОЙ тональностью → [(имя, плюсы, минусы)], по убыванию плюсов.
    Источник — агрегат по всем отзывам (card.aspects). Негативные не берём НИКОГДА:
    «почему подходит» из «Персонал (+3/−40)» — ложь, даже если косинус высокий."""
    out = []
    for name, pos, neg in card.aspects:
        if not name or pos < WHY_ASPECT_MIN_POS:
            continue
        if pos < WHY_ASPECT_POS_RATIO * max(neg, 1):
            continue                                  # спорный аспект (минусов заметно) — пропускаем
        out.append((name, pos, neg))
    out.sort(key=lambda t: -t[1])
    return out


def _feature_items(features):
    """Особенности места → список фич-строк (дословно), без отрицаний и пустышек.
    Дедуп по префиксу до ':' — иначе тег-суп Яндекса («тип заведения: X» ×30) съедает все слоты."""
    out, seen = [], set()
    for it in features:
        if len(it) < 4 or _FEAT_SKIP_RE.match(it) or _FEAT_NEG_RE.search(it):
            continue
        key = it.split(":", 1)[0].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def _review_sentences(reviews):
    """Отзывы места → [(текст, № отзыва, № предложения в отзыве)] дословно. Внутри отзыва
    режем по .!?… Отбрасываем слишком короткие/длинные и явно негативные.
    Номера нужны для round-robin отбора кандидатов (см. _pick_candidates)."""
    out = []
    for ri, rev in enumerate(reviews):
        si = 0
        for s in _SENT_SPLIT_RE.split(rev):
            s = " ".join(s.split()).strip(" -—·")
            if not (WHY_MIN_FRAG_CHARS <= len(s) <= WHY_MAX_FRAG_CHARS):
                continue
            if not re.search(r"[а-яё]", s, re.I) or _NEG_RE.search(s) or _SAD_SMILE_RE.search(s):
                continue
            out.append((s, ri, si))
            si += 1
    return out


def _place_fragments(pid):
    """Все кандидаты-фрагменты места (статичны → кэшируем): положительные аспекты, фичи,
    предложения отзывов. Ничего не генерируем — только куски исходных данных."""
    pid = int(pid)
    cached = _WHY_FRAGS.get(pid)
    if cached is not None:
        return cached
    card = CTX.cards.card(pid)
    if card is None:
        return []
    frs = [{"text": n, "source": "aspect", "pos": p, "neg": ng}
           for n, p, ng in _positive_aspects(card)[:WHY_ASPECT_MAX]]
    frs += [{"text": f, "source": "feature"} for f in _feature_items(card.features)[:WHY_FEATURE_MAX]]
    frs += [{"text": t, "source": "review", "ri": ri, "si": si}
            for t, ri, si in _review_sentences(card.reviews)[:WHY_SENT_POOL]]
    if len(_WHY_FRAGS) < WHY_FRAG_CACHE_MAX:
        _WHY_FRAGS[pid] = frs
    return frs


def _pick_candidates(frs, q_lem):
    """До WHY_CAND_PER_PLACE кандидатов на место (ограничитель латентности: кодируем только их).

    Порядок: (1) пересечение лемм с запросом — дешёвый признак «про то же»;
    (2) при равенстве — ROUND-ROBIN по отзывам (первые предложения ВСЕХ отзывов, потом вторые…).
    Round-robin важен: у места до 10 отзывов по 5-15 предложений, а слотов 6 — если брать подряд,
    все они уйдут в первый отзыв, и тематическое попадание из остальных мы просто не закодируем
    (наступали: «Очень вкусная шаурма!» лежала в 1-м отзыве, а слоты съели его же соседние фразы).
    Аспекты/фичи проходят всегда — их мало (≤2+2) и они короткие."""
    head = [f for f in frs if f["source"] != "review"]
    sents = [f for f in frs if f["source"] == "review"]
    slots = max(WHY_CAND_PER_PLACE - len(head), 0)
    ranked = sorted(sents, key=lambda f: (-len(q_lem & _lemmas(f["text"])),
                                          f.get("si", 0), f.get("ri", 0)))[:slots]
    return (head + ranked)[:WHY_CAND_PER_PLACE]


def _encode_fragments(texts):
    """Эмбеддинги фрагментов ОДНИМ вызовом (нормированы, как encode_query) + FIFO-кэш по тексту.
    Кэш важен: text_block статичен, поэтому повторный запрос по тем же местам — бесплатный.
    На MPS накладные ~0.8 с НА БАТЧ (jina-clip материализует LoRA-эмбеддинги) → чем меньше
    батчей, тем быстрее; при OOM откатываемся на половинный батч, а не падаем."""
    new = [t for t in dict.fromkeys(texts) if t not in _WHY_EMB]
    if not new:
        return _WHY_EMB
    import torch
    chunk = WHY_ENC_CHUNK if str(getattr(CTX, "device", "")) == "mps" else len(new)
    for i in range(0, len(new), chunk):
        part = new[i:i + chunk]
        batch = WHY_ENC_BATCH
        while True:
            try:
                with torch.no_grad():
                    vecs = CTX.model.encode_text(part, max_length=WHY_ENC_MAX_LEN, batch_size=batch,
                                                 show_progress_bar=False)  # normalize_embeddings=True
                break
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() or batch <= 4:
                    raise
                batch //= 2
                log.warning("why: OOM кодировщика → батч %d", batch)
                _mps_gc()
        for t, v in zip(part, np.asarray(vecs, dtype=np.float32)):
            if len(_WHY_EMB) >= WHY_EMB_CACHE_MAX:
                _WHY_EMB.pop(next(iter(_WHY_EMB)))              # FIFO: dict хранит порядок вставки
            _WHY_EMB[t] = v
        _mps_gc()
    return _WHY_EMB


def _mps_gc():
    """Освободить кэш MPS: jina-clip материализует LoRA-веса (~1 ГБ) на каждый forward,
    на серии запросов это копится и валит процесс в OOM. На cuda/cpu — no-op."""
    if str(getattr(CTX, "device", "")) == "mps":
        import gc
        import torch
        gc.collect()
        torch.mps.empty_cache()


def _cut_fragment(text, max_chars=None):
    """Обрезка по границе слова (не рвём слово пополам) с «…»."""
    max_chars = max_chars or WHY_MAX_CHARS
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rstrip()
    sp = cut.rfind(" ")
    if sp > max_chars * 0.5:
        cut = cut[:sp]
    return cut.rstrip(" ,;:-—") + "…"


def _why_scored(query, pids, q_vec=None):
    """{pid: [(score, cos, фрагмент), ...]} — все кандидаты со скорами, по убыванию.
    score = косинус jina(запрос, фрагмент) + WHY_LEMMA_BONUS × (общие леммы, не больше MAX).
    Кодирование — ОДНИМ батчем на всю выдачу (иначе на MPS ~0.9 с накладных на каждый вызов)."""
    q_lem = _lemmas(query)
    cands = {int(p): _pick_candidates(_place_fragments(p), q_lem) for p in pids}
    texts = [f["text"] for v in cands.values() for f in v]
    if not texts:
        return {}
    if q_vec is None:
        # запрос кодируем ТЕМ ЖЕ батчем, что и фрагменты: отдельный encode_query стоит ещё ~0.8 с
        # на MPS (та же LoRA-материализация). max_length только усекает → вектор тот же, что в FAISS.
        emb = _encode_fragments([query] + texts)
        qv = emb[query]
    else:
        emb = _encode_fragments(texts)
        qv = np.asarray(q_vec).reshape(-1)
    out = {}
    for pid, frs in cands.items():
        scored = []
        for f in frs:
            v = emb.get(f["text"])
            if v is None:
                continue
            cos = float(np.dot(qv, v))
            hits = min(len(q_lem & _lemmas(f["text"])), WHY_LEMMA_BONUS_MAX)
            scored.append((cos + WHY_LEMMA_BONUS * hits, cos, f))
        scored.sort(key=lambda t: -t[0])
        out[pid] = scored
    return out


def _why_select(scored, min_score=None, max_frags=None):
    """Порог → кап «тегов» → дедуп близких → обрезка. Возвращает (why, why_meta).
    Ничего не прошло порог → ([], []) — фронт просто не рисует блок (пусто лучше, чем мимо)."""
    min_score = WHY_MIN_SCORE if min_score is None else min_score
    max_frags = max_frags or WHY_MAX_FRAGMENTS
    why, meta, taken, tags = [], [], [], 0
    for sc, cos, f in scored:
        if sc < min_score:
            break                                    # список отсортирован — дальше только хуже
        is_tag = f["source"] != "review"
        if is_tag and tags >= WHY_MAX_TAG_FRAGMENTS:
            continue
        lem = _lemmas(f["text"])
        if any(lem and prev and len(lem & prev) / len(lem | prev) >= WHY_DEDUP_JACCARD
               for prev in taken):
            continue                                 # почти тот же текст (сетевые отзывы-близнецы)
        txt = _cut_fragment(clean_summary_text(f["text"]))   # показываем без эмодзи/«)))» (кодировали сырой)
        if not txt:
            continue                                 # фрагмент был из одних эмодзи — бюджет не тратим
        taken.append(lem)
        tags += int(is_tag)
        why.append(txt)
        meta.append({"text": txt, "source": f["source"], "score": round(sc, 3)})
        if len(why) >= max_frags:
            break
    return why, meta


def _attach_why(query, items, q_vec=None):
    """Проставляет items[i]['why'] (0-2 строки) и ['why_meta'] (источник+скор — для dev-сайдбара)."""
    if not items:
        return
    scored = _why_scored(query, [it["pid"] for it in items], q_vec=q_vec)
    for it in items:
        why, meta = _why_select(scored.get(int(it["pid"]), []))
        it["why"] = why
        it["why_meta"] = meta


def _attach_why_safe(query, items):
    """_attach_why под _ENC_LOCK и без падения поиска: сбой кодировщика (на MPS ловили OOM) →
    why=[] у всех карточек. Возвращает затраченные миллисекунды (timing_ms.why)."""
    import time
    t = time.perf_counter()
    with _ENC_LOCK:
        try:
            _attach_why(query, items)
        except Exception as e:
            log.warning("why отключён для этого запроса: %s: %s", type(e).__name__, e)
            for it in items:
                it["why"], it["why_meta"] = [], []
    return round((time.perf_counter() - t) * 1000)


def why_data(query, pids):
    """«Почему подходит» отдельной порцией (POST /why): фронт рисует выдачу без why и догружает
    блоки по странице. Отбор зависит только от запроса и места (не от арки и не от соседей
    по выдаче), поэтому фрагменты те же, что дал бы cascade_data(why=True).
    → {query, items:[{pid, why, why_meta}] в порядке pids без дублей, timing_ms:{why}}."""
    boot()
    query = (query or "").strip()
    if not query:
        return {"error": "empty_query"}
    items = [{"pid": p} for p in dict.fromkeys(int(p) for p in pids)][:WHY_MAX_PIDS]
    ms = _attach_why_safe(query, items)
    return {"query": query, "items": items, "timing_ms": {"why": ms}}


# ─────────────── саммари карточки: neurosummary или чистый отзыв ───────────────
# Эмодзи по юникод-диапазонам. НЕ трогаем ₽ (U+20BD), № (U+2116), «» (U+00AB/BB), — (U+2014),
# … (U+2026) — они лежат в соседних блоках, поэтому диапазоны выбраны точечно.
_EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"     # эмодзи/пиктограммы/лица/флаги
    "\u2600-\u27BF"             # ☀ ★ ✂ ✅ ❤ ✈ (misc symbols + dingbats)
    "\u2B00-\u2BFF"             # ⬛ ⭐ ⬇
    "\uFE00-\uFE0F"             # селекторы вариаций (VS1-VS16)
    "\u200D\u20E3\u3030\u303D"  # ZWJ, keycap, волнистое тире
    "]+")
_PUNCT_RUNS = [(re.compile(r"!{2,}"), "!"), (re.compile(r"\?{2,}"), "?"),
               (re.compile(r"\.{3,}"), "…"), (re.compile(r"[,;]{2,}"), ","),
               (re.compile(r"-{3,}"), "—")]


def _drop_smiley_parens(text):
    """Убирает непарные скобки — это русские смайлы «)))», «кофе прекрасен)», «(((».
    Парные «(на 2 этаже)» сохраняются целиком."""
    keep = [True] * len(text)
    stack = []
    for i, ch in enumerate(text):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if stack:
                stack.pop()
            else:
                keep[i] = False          # закрывающая без пары → смайл
    for i in stack:                      # открывающие без пары → тоже смайл
        keep[i] = False
    return "".join(c for c, k in zip(text, keep) if k)


def clean_summary_text(text):
    """Чистка саммари: эмодзи, смайлы-скобки, повторы пунктуации, склейка пробелов.
    Кириллица, ₽/№/«»/—/… не страдают (см. диапазоны _EMOJI_RE)."""
    t = _EMOJI_RE.sub(" ", str(text or ""))
    t = _drop_smiley_parens(t)
    for rx, rep in _PUNCT_RUNS:
        t = rx.sub(rep, t)
    t = re.sub(r"\s+([,.!?;:…])", r"\1", " ".join(t.split()))   # « ,» → «,» после выкидывания эмодзи
    return t.strip(" \t\n-—·,;:")


def _cut_summary(text, max_chars=None):
    """Режем саммари по границе ПРЕДЛОЖЕНИЯ, если она рядом, иначе по слову."""
    max_chars = max_chars or SUMMARY_MAX_CHARS
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    end = max(head.rfind("."), head.rfind("!"), head.rfind("?"), head.rfind("…"))
    if end > max_chars * 0.6:
        return head[:end + 1].strip()
    return _cut_fragment(text, max_chars)


_SUMMARY_CACHE = {}      # pid -> (summary, kind); text_block статичен → считаем один раз


def _summary(pid):
    """(summary, kind): neurosummary (секция «Описание») → kind='neuro';
    иначе лучший отзыв → kind='review'; нет ни того, ни другого → ('', None).
    Чистятся ОБА варианта: в этом датасете neurosummary местами сам является сырым отзывом
    с эмодзи (Apify кладёт в поле что нашёл) — иначе «!!!» и «🔥» доезжают до карточки."""
    pid = int(pid)
    if pid in _SUMMARY_CACHE:
        return _SUMMARY_CACHE[pid]
    card = CTX.cards.card(pid)
    if card is None:
        return "", None
    neuro = clean_summary_text(card.description)
    if len(neuro) >= SUMMARY_MIN_NEURO_CHARS:
        out = (_cut_summary(neuro), "neuro")
    else:
        best = _best_review(card.reviews)
        out = (_cut_summary(best), "review") if best else ("", None)
    if len(_SUMMARY_CACHE) < WHY_FRAG_CACHE_MAX:
        _SUMMARY_CACHE[pid] = out
    return out


def _best_review(reviews):
    """Лучший отзыв из первых SUMMARY_REVIEW_SCAN (порядок Яндекса ≈ по полезности):
    первый достаточно длинный и без явного негатива; иначе самый длинный из просмотренных."""
    revs = reviews[:SUMMARY_REVIEW_SCAN]
    cleaned = [clean_summary_text(r) for r in revs]
    for c in cleaned:
        if len(c) >= SUMMARY_MIN_REVIEW_CHARS and not _NEG_RE.search(c):
            return c
    return max(cleaned, key=len) if cleaned else ""


# ─────────────── драфт-фильтрация (этап 1: UI-контролы, без LLM) ───────────────
# Пост-фильтр ПО ПУЛУ после реранка: recall ретривера не трогаем, скрытое не исчезает,
# а уходит в filtered_out с причинами (фронт листает его своей пагинацией). Правило рубрики
# «молчит ≠ опровергнуто»: нет данных по фильтруемому полю → место НЕ скрываем, помечаем
# filter_unknown. Капа на filtered_out НЕТ — размер ограничен самим пулом (pool_size).


def _haversine_km(lat1, lng1, lat2, lng2):
    """Одна формула на демку и разбор «что + где» — src.geo_intent.haversine_km."""
    from src.geo_intent import haversine_km
    return haversine_km(lat1, lng1, lat2, lng2)


def _filter_eval(item, f):
    """Оценка карточки против активных фильтров.
    → (ok, reasons, unknown): ok=False только при ЯВНОМ нарушении; отсутствие данных → unknown."""
    reasons, unknown = [], []
    cat = (f.get("category") or "").strip().lower()
    if cat:
        cats = str(item.get("categories") or "").lower()
        if not cats:
            unknown.append("категория неизвестна")
        elif cat not in cats:                       # подстрока по полю категорий («кофейня» ловит «кафе; кофейня»)
            reasons.append(f"не «{f['category']}»")
    mr = f.get("min_rating")
    if mr:
        r = item.get("rating")
        if r is None:
            unknown.append("рейтинг неизвестен")
        elif r < float(mr):
            reasons.append(f"рейтинг {r} < {mr}")
    dist = f.get("max_dist_km")
    if dist and f.get("user_lat") is not None and f.get("user_lng") is not None:
        lat, lng = item.get("lat"), item.get("lng")
        if lat is None or lng is None:
            unknown.append("гео неизвестно")
        else:
            km = _haversine_km(float(f["user_lat"]), float(f["user_lng"]), lat, lng)
            if km > float(dist):
                reasons.append(f"{km:.1f} км > {dist} км")
    return (not reasons), reasons, unknown


def _norm_filters(filters):
    """Валидация фильтров из запроса → dict только с активными полями (или None)."""
    if not isinstance(filters, dict):
        return None
    f = {}
    if str(filters.get("category") or "").strip():
        f["category"] = str(filters["category"]).strip()
    for k in ("min_rating", "max_dist_km", "user_lat", "user_lng"):
        v = filters.get(k)
        if v is None or v == "":
            continue
        try:
            f[k] = float(v)
        except (TypeError, ValueError):
            pass
    if "max_dist_km" in f and ("user_lat" not in f or "user_lng" not in f):
        f.pop("max_dist_km")                        # радиус без координат пользователя не имеет смысла
    return f or None


_CATEGORIES = None       # топ категорий корпуса (для дропдауна фильтра), лениво


def top_categories(n=40):
    """[{name, count}] — самые частые категории корпуса (поле categories = «Кафе; кофейня»)."""
    global _CATEGORIES
    if _CATEGORIES is None:
        from collections import Counter
        boot()
        c = Counter()
        for cats in CTX.meta_by_pid.get("categories", []):
            for t in str(cats or "").split(";"):
                t = t.strip().lower()
                if t:
                    c[t] += 1
        _CATEGORIES = [{"name": k, "count": v} for k, v in c.most_common(200)]
    return _CATEGORIES[:n]


def get_reranker(hf_id):
    """Кэшированная загрузка реранкера по HF-id[@revision] (потокобезопасно)."""
    hit = _RERANKERS.get(hf_id)
    if hit is not None:      # загруженная арка не ждёт замок, пока фон-догрев грузит ДРУГУЮ
        return hit           # (на старте Colab это минуты): в кэш кладём только готовую модель
    with _RR_LOCK:
        if hf_id not in _RERANKERS:
            from rerank_stage3 import load_reranker, make_rerank_scorer
            log.info("Гружу реранкер %s ...", hf_id)
            tok, model = load_reranker(hf_id)
            scorer = make_rerank_scorer(tok, model, max_length=RERANK_MAX_LEN)  # 256 ток → быстрее
            try:
                scorer("прогрев", ["прогрев"])   # первый forward = cudnn-автотюн/аллокация → делаем заранее
            except Exception:
                pass
            _RERANKERS[hf_id] = (tok, model, scorer)
    return _RERANKERS[hf_id]


# ─────────────────────────── рендер ──────────────────────────────
def _meta(pid):
    try:
        r = CTX.meta_by_pid.loc[pid]
    except KeyError:
        return None
    return r


def _snippet(pid, n=180):
    """Начало «Описания» места, СЫРОЙ текст (экранируем в HTML-рендере). Нет описания → ""."""
    card = CTX.cards.card(pid)
    tb = " ".join(card.description.split()) if card is not None else ""
    return tb[:n] + ("…" if len(tb) > n else "")


def _card_dict(pid):
    """Структурная карточка места (для JSON-API и как основа HTML). Всё JSON-сериализуемо."""
    r = _meta(pid)
    if r is None:
        return {"pid": int(pid), "title": None}
    rc = r.get("reviewsCount")
    try:
        rc = int(rc)
    except (ValueError, TypeError):
        rc = None
    score = r.get("totalScore")
    try:
        score = round(float(score), 2)
        if score != score:          # NaN (float(NaN) НЕ бросает) → иначе JSONResponse(allow_nan=False) даёт 500
            score = None
    except (ValueError, TypeError):
        score = None
    lat, lng = ((_GEO or {}).get(int(pid)) or (None, None))
    summary, summary_kind = _summary(pid)
    return {
        "pid": int(pid),
        "title": str(r.get("title", "") or ""),
        "categories": str(r.get("categories", "") or ""),
        "rating": score,
        "reviews_count": rc,
        "metro": str(r.get("metro", "") or "").split(";")[0].strip(),
        "address": str(r.get("address", "") or "").strip(),
        "url": str(r.get("url", "") or ""),
        "photos": (_PHOTOS or {}).get(int(pid), []),          # список URL (карусель)
        "photo": ((_PHOTOS or {}).get(int(pid)) or [""])[0],  # первое (обратная совместимость)
        "lat": lat,                                           # широта (55.x для Москвы), float|None
        "lng": lng,                                           # долгота (37.x), исходное имя поля
        "lon": lng,                                           # алиас lng — для карт, где поле зовётся lon
        "dist_center_km": (None if lat is None else
                           round(_haversine_km(MOSCOW_CENTER[0], MOSCOW_CENTER[1], lat, lng), 1)),
        "snippet": _snippet(pid),                             # СЫРОЕ начало «Описания» (для дебага)
        "summary": summary,                                   # чистое описание места (см. summary_kind)
        "summary_kind": summary_kind,                          # neuro | review | None
    }


def _title_key(pid):
    """Ключ дедупа сетевых дублей (один текст/название, разные pid) → diversity в выдаче."""
    r = _meta(pid)
    if r is None:
        return f"pid{pid}"
    return " ".join(str(r.get("title", "")).lower().split()) or f"pid{pid}"


def _card_html(pid, pos, badge="", src_tags="", why=()):
    """HTML одной карточки места (заголовок-ссылка на Яндекс.Карты, категории, рейтинг, сниппет,
    «почему подходит» — фрагменты под запрос)."""
    r = _meta(pid)
    if r is None:
        return f'<div class="card"><b>#{pos}</b> pid={pid} (нет метаданных)</div>'
    title = html.escape(str(r.get("title", "—")))
    cats = html.escape(str(r.get("categories", "")))
    url = str(r.get("url", "") or "")
    score = r.get("totalScore", ""); rc = r.get("reviewsCount", "")
    rating = f'★ {score} · {int(rc)} отз.' if str(rc).replace(".", "").isdigit() else ""
    metro = html.escape(str(r.get("metro", "") or "").split(";")[0])
    title_html = f'<a href="{html.escape(url)}" target="_blank">{title}</a>' if url else title
    why_html = "".join(f'<div class="why">✓ {html.escape(w)}</div>' for w in (why or ()))
    return f"""<div class="card">
      <div class="row1"><span class="pos">#{pos}</span> <span class="title">{title_html}</span> {badge}</div>
      <div class="cats">{cats}</div>
      <div class="meta">{rating}{" · " + metro if metro else ""} {src_tags}</div>
      <div class="snip">{html.escape(_snippet(pid))}</div>
      {why_html}
    </div>"""


CSS = """
<style>
.wrap{display:flex;gap:16px;flex-wrap:wrap}
.col{flex:1;min-width:320px}
.col h3{margin:0 0 8px;font-size:15px}
.card{border:1px solid var(--border-color-primary,#3334);border-radius:10px;padding:10px 12px;margin-bottom:8px}
.row1{display:flex;align-items:center;gap:8px;font-size:15px}
.pos{opacity:.5;font-variant-numeric:tabular-nums}
.title a{text-decoration:none;font-weight:600}
.cats{font-size:12px;opacity:.7;margin:2px 0}
.meta{font-size:12px;opacity:.75}
.snip{font-size:12.5px;opacity:.85;margin-top:4px;line-height:1.35}
.up{color:#16a34a;font-weight:600;font-size:12px}
.down{color:#dc2626;font-size:12px}
.same{opacity:.5;font-size:12px}
.tag{font-size:11px;padding:1px 5px;border-radius:6px;border:1px solid #8884;margin-left:3px;opacity:.8}
.hero{outline:2px solid #16a34a55}
.g{font-size:11px;font-weight:700;padding:1px 6px;border-radius:6px;margin-left:3px}
.g0{color:#dc2626;background:#dc262622}
.g1{color:#d97706;background:#d9770622}
.g2{color:#0d9488;background:#0d948822}
.g3{color:#16a34a;background:#16a34a22}
.gq{color:#888;background:#8883;font-weight:500}
.why{font-size:12px;opacity:.9;margin-top:3px;color:#0d9488}
.jm{font-size:12px;opacity:.85;margin:-4px 0 8px}
.jm b{color:#0d9488}
</style>
"""


def cascade_data(query, reranker_label, pool_size, top_n, dedup=True, with_sources=False,
                 sort_by="relevance", judge=False, filters=None, why=True, on_stage=None, geo=False):
    """СТРУКТУРНЫЙ каскад (общий источник для Gradio HTML и FastAPI JSON).
    Возвращает {query, reranker, pool_size, retriever:[...], reranked:[...]} или {error:...}.
    retriever[i]: {rank, sources:[sem|bm25|photo], ...card}. reranked[i]: {rank, retriever_rank,
    delta, score, ...card}. delta>0 = реранкер поднял место с глубины (главный смысл каскада).

    sort_by: relevance|rating|reviews — принцип ранжирования ВЫДАЧИ (правой колонки).
      Применяется к топ-N шортлисту ПО РЕЛЕВАНТНОСТИ (не ко всему пулу!) — иначе «по рейтингу»
      вытащит нерелевантные, но высокорейтинговые места. Релевантность остаётся видимой (score/delta).
    judge=True: приклеить оценки судьи (gold full-pool) к карточкам + метрики ВСЕГДА @METRICS_K
      (10, как в 07_eval_gold), а не «@сколько показано»; шортлист ради этого расширяется до 10.
      Работает только если запрос ДОСЛОВНО из gold (67 шт.); иначе judge.matched=False.
    filters: драфт-фильтрация (этап 1) — {category, min_rating, max_dist_km, user_lat, user_lng}.
      ПОСТ-фильтр по пулу в порядке реранка: прошедшие добирают топ-N (бэкфилл из глубины),
      скрытые → filtered_out с причинами (прозрачность: фильтр ничего не «испаряет»);
      нет данных по полю → НЕ скрываем, помечаем filter_unknown («молчит ≠ опровергнуто»).
    why=True: приклеить к КАЖДОЙ карточке выдачи 0-2 дословных фрагмента из данных места,
      объясняющих связь с ЗАПРОСОМ (поле why, см. _attach_why). Считается по ФИНАЛЬНОЙ выдаче
      (после фильтра и сортировки) — только по ней, retriever/filtered_out не трогаем.
    on_stage(name, info): колбэк НАЧАЛА этапа — для поэтапной выдачи (/search/stream, лоадер фронта).
      name: model_load (только если арка ещё не загружена; info={reranker}) | retrieval
      (info={where} при гео) | rerank (info={n} — размер пула) | why (info={n}, только при why=True).
      На результат не влияет.
    geo=True: разбор «что + где» (src/geo_intent.py). Место нашлось → поиск и реранкер получают
      «что» (rerank_query в ответе; по нему же «почему подходит» и /why), пул — топ по «что»
      ВНУТРИ района (R_max от якорей места; мало кандидатов — район шире), порядок = скор
      реранкера × множитель близости (ближе — выше среди одинаково подходящих). В ответ — блок geo
      и dist_geo_km/geo_mult на карточках. Места нет / справочник не загружен → путь прежний.
      По умолчанию выключено: скрипты (dump_fixtures, why_tune, Gradio) ведут себя как раньше;
      API включает (SearchReq.geo=True)."""
    import time
    boot()
    from src import retrieval as R
    query = (query or "").strip()
    if not query:
        return {"error": "empty_query"}
    pool_size, top_n = int(pool_size), int(top_n)
    if reranker_label not in RERANKERS_UI:
        return {"error": f"unknown_reranker: {reranker_label}"}

    def stage(name, **info):
        if on_stage is not None:
            on_stage(name, info)

    # прогрев реранкера ВНЕ таймингов каскада: первый раз это скачивание ~2ГБ с HF (десятки секунд).
    # Иначе загрузка попадала в «rerank» и давала спайки до 50с.
    hf_id = RERANKERS_UI[reranker_label]
    if hf_id not in _RERANKERS:
        stage("model_load", reranker=reranker_label)
    tL = time.perf_counter()
    _, _, scorer = get_reranker(hf_id)
    load_ms = round((time.perf_counter() - tL) * 1000)

    # ── «что + где»: место из запроса (без моделей, миллисекунды) ──
    gi = _geo_intent(query) if geo else None
    rq = query                             # текст для поиска, реранкера и «почему подходит»
    geo_block, dist_by_pid, area_r0 = None, None, None
    if gi is not None:
        what_ok = bool(gi.what) and bool(CTX.tokenize(gi.what))
        rq = gi.what if what_ok else query  # «что на Патриках»: «что» пустое → ищем исходным текстом
        geo_block = dict(gi.to_dict(), what=rq, status="ok",
                         points=[list(p) for p in gi.points[:GEO_POINTS_MAX]])
        # место задано в запросе — радиус «рядом со мной» (от координат пользователя) не применяем:
        # «шаурма у покровки» из дома в Бутово иначе скрыла бы всю выдачу у Покровки
        if isinstance(filters, dict) and filters.get("max_dist_km"):
            filters = {k: v for k, v in filters.items() if k != "max_dist_km"}
            geo_block["user_radius_ignored"] = True

    # ── ретрив (замеряем латентность) ── прод-верно: [:pool_size] (rank_for_query(all) даёт ~3×k)
    stage("retrieval", **({"where": gi.where} if gi is not None else {}))
    t0 = time.perf_counter()
    sem = bm = ph = frozenset()
    if gi is None:
        with _ENC_LOCK:                    # jina кодирует запрос — один проход за раз (см. _ENC_LOCK)
            pool = R.rank_for_query(CTX, query, mode="all", k=pool_size)[:pool_size]
        if not pool:
            return {"error": "empty_pool"}
        if with_sources:                   # 3 доп. поиска (для тегов источников) — вариант B их не показывает
            with _ENC_LOCK:
                sem = set(R.semantic_search(CTX, query, pool_size))
                bm  = set(R.fulltext_search(CTX, query, pool_size))
                ph  = set(R.photo_search(CTX, query, pool_size))
    else:
        from src.geo_intent import choose_area
        with _ENC_LOCK:                    # ветки на всю глубину: район выбирается после ранжирования
            full = R.full_rankings(CTX, rq)
        weights = CTX.cfg["rrf_weights"]
        plausible, _ = R.fuse(full, weights, k=GEO_PLAUSIBLE_TOP)
        dist_all = _geo_dists(gi.points)
        area_r0, rmax, steps, inside = choose_area(dist_all, gi.r0_km,
                                                   plausible=plausible[:GEO_PLAUSIBLE_TOP])
        if inside:
            pool, branches = R.fuse(full, weights, k=pool_size, allowed=inside)
            geo_block.update(r0_km=round(area_r0, 2), rmax_km=round(rmax, 2), expanded=steps,
                             n_in_area=len(inside))
        else:                              # вокруг места нет мест корпуса → обычный поиск по «что»
            pool, branches = R.fuse(full, weights, k=pool_size)
            geo_block.update(status="empty_area", rmax_km=round(rmax, 2), expanded=steps, n_in_area=0)
            area_r0 = None
        pool = pool[:pool_size]
        dist_by_pid = {p: dist_all.get(p) for p in pool}
        if with_sources:
            sem, bm, ph = (set(branches.get(n, ())) for n in ("semantic", "fulltext", "photo"))
    if not pool:
        return {"error": "empty_pool"}
    retr_rank = {pid: i for i, pid in enumerate(pool)}
    t1 = time.perf_counter()

    def srcs(pid):
        return [s for s, grp in (("sem", sem), ("bm25", bm), ("photo", ph)) if pid in grp]

    # ── реранк (замеряем латентность; модель уже прогрета выше) ──
    stage("rerank", n=len(pool))
    scores = scorer(rq, [CTX.cards.document(pid, "reranker") for pid in pool])
    geo_mult = None
    if area_r0 is not None:                # гео: скор × близость, при равенстве ближе выше
        from src.geo_intent import geo_order
        dists = [dist_by_pid.get(p) if dist_by_pid.get(p) is not None else 1e9 for p in pool]
        order, mult = geo_order(scores, dists, area_r0)
        geo_mult = {pid: float(mult[i]) for i, pid in enumerate(pool)}
    else:
        order = list(np.argsort(-scores))
    t2 = time.perf_counter()

    rr_pos = {pool[idx]: p for p, idx in enumerate(order)}   # pid → позиция в ПОЛНОМ реранке (0-based)
    score_by_pid = {pid: float(scores[i]) for i, pid in enumerate(pool)}

    # при judge=True шортлист расширяем до METRICS_K: метрики всегда @10, даже если показываем 5
    limit = max(top_n, METRICS_K) if judge else top_n

    def collect(pids_in_order, extra):
        """Дедуп сетевых дублей по названию (diversity), затем топ-limit; rank — позиция в выдаче."""
        out, seen = [], set()
        for pid in pids_in_order:
            k = _title_key(pid) if dedup else pid
            if k in seen:
                continue
            seen.add(k)
            out.append(dict(_card_dict(pid), rank=len(out) + 1, **extra(pid)))
            if len(out) >= limit:
                break
        return out

    retriever = collect(pool, lambda pid: {"sources": srcs(pid)})
    def _safe(x):                       # nan/inf → 0.0 (JSONResponse allow_nan=False иначе 500)
        x = round(float(x), 2)
        return x if x == x and abs(x) != float("inf") else 0.0
    def _extra_re(pid):
        x = {"retriever_rank": retr_rank[pid] + 1,
             "delta": retr_rank[pid] - rr_pos[pid],      # по ПОЛНЫМ позициям
             "score": _safe(score_by_pid[pid])}          # скор реранкера (без множителя близости)
        if dist_by_pid is not None and dist_by_pid.get(pid) is not None:
            x["dist_geo_km"] = round(dist_by_pid[pid], 2)  # до ближайшего якоря места из запроса
        if geo_mult is not None:
            x["geo_mult"] = round(geo_mult[pid], 3)
        return x

    f = _norm_filters(filters)
    filtered_out, filter_stats = [], None
    if f is None:
        reranked = collect((pool[idx] for idx in order), _extra_re)
    else:
        # Фильтр-проход по ПОЛНОМУ реранк-порядку. Пул досматривается ДО КОНЦА (без break):
        # требование «показывать всё, что отсекла фильтрация» — иначе в filtered_out попадало бы
        # только отброшенное ВЫШЕ последнего показанного, а число «Скрыто: N» отвечало бы на
        # «сколько отсёк по пути», а не «сколько отсёк из пула». Размер ограничен самим пулом (100).
        reranked, seen = [], set()
        n_passed = n_unknown = n_dedup = 0
        for idx in order:
            pid = pool[idx]
            k = _title_key(pid) if dedup else pid
            if k in seen:
                n_dedup += 1                            # отброшено дедупом по названию, НЕ фильтром
                continue
            seen.add(k)
            item = dict(_card_dict(pid), **_extra_re(pid))
            ok, reasons, unknown = _filter_eval(item, f)
            if ok:
                n_passed += 1
                if unknown:
                    n_unknown += 1
                    item["filter_unknown"] = unknown
                if len(reranked) < limit:               # сверх лимита — только считаем, в выдачу не кладём
                    item["rank"] = len(reranked) + 1
                    reranked.append(item)
            else:
                item["rank"] = rr_pos[pid] + 1          # где стояло бы без фильтра (позиция реранка)
                item["filter_reasons"] = reasons
                filtered_out.append(item)
        filter_stats = {"scanned": n_passed + len(filtered_out), "passed": n_passed,
                        "shown": len(reranked), "hidden": len(filtered_out),
                        "kept_unknown": n_unknown,      # оставлены с пометкой («молчит ≠ опровергнуто»)
                        "dedup_skipped": n_dedup}

    # ── сортировка выдачи: пересортировка топ-N шортлиста (релевантность уже отобрала кандидатов)
    if sort_by == "rating":            # None → в конец; tie-break по числу отзывов
        reranked.sort(key=lambda it: (it["rating"] is None, -(it["rating"] or 0),
                                      -(it["reviews_count"] or 0)))
    elif sort_by == "reviews":
        reranked.sort(key=lambda it: (it["reviews_count"] is None, -(it["reviews_count"] or 0)))
    if sort_by != "relevance":
        for i, it in enumerate(reranked):
            it["rank"] = i + 1         # rank = позиция в ВЫДАЧЕ; релевантность видна в score/delta

    # ── оценки судьи считаем по расширенному шортлисту (@METRICS_K), показываем — top_n ──
    metrics_items_r, metrics_items_q = reranked[:METRICS_K], retriever[:METRICS_K]
    reranked, retriever = reranked[:top_n], retriever[:top_n]

    # ── «почему подходит»: фрагменты под запрос (только по финальной выдаче)
    why_ms = 0
    if why:
        stage("why", n=len(reranked))
        why_ms = _attach_why_safe(rq, reranked)      # по «что» (гео); кодировщик не роняет поиск

    # ── оценки судьи (метрика в моменте): только для дословных gold-запросов
    judge_block = None
    if judge:
        grades = _load_judge().get(_norm_q(query))
        if grades is not None:
            # оценку вешаем и на ПОКАЗАННЫЕ карточки (их может быть больше METRICS_K), и на те,
            # по которым считаются метрики, и на скрытые фильтром (видно, если спрятали g=3)
            for it in retriever + reranked + metrics_items_q + metrics_items_r + filtered_out:
                it["judge_g"] = grades.get(it["pid"])
            judge_block = {"matched": True, "source": _JUDGE_SRC, "reason": "ok", "k": METRICS_K,
                           "metrics": {
                               "retriever": _judge_metrics(metrics_items_q, grades, shown=len(retriever)),
                               "reranked": _judge_metrics(metrics_items_r, grades, shown=len(reranked))},
                           # оценки всего пула: по ним офлайн-фронт пересчитывает метрики после
                           # фильтров/сортировки теми же формулами (frontend-html/ranking_metrics.js)
                           "pool_grades": {str(p): g for p, g in grades.items()}}
        else:
            # причина важнее факта: «кэша нет» и «запрос не из gold» лечатся по-разному
            judge_block = {"matched": False, "source": _JUDGE_SRC,
                           "reason": "not_gold" if _JUDGE_STATUS == "ok" else _JUDGE_STATUS}

    timing_ms = {"retrieval": round((t1 - t0) * 1000),
                 "rerank": round((t2 - t1) * 1000),
                 "why": why_ms,
                 "total": round((time.perf_counter() - t0) * 1000),
                 "model_load": load_ms}   # >0 только при холодной арке (скачивание/загрузка)
    out = {"query": query, "reranker": reranker_label, "pool_size": pool_size,
           "dedup": bool(dedup), "sort_by": sort_by, "metrics_k": METRICS_K,
           "timing_ms": timing_ms,
           "retriever": retriever, "reranked": reranked}
    if f is not None:
        out["filters"] = f
        out["filtered_out"] = filtered_out
        out["filter_stats"] = filter_stats   # честная арифметика: сколько просмотрено/прошло/скрыто
    if judge_block is not None:
        out["judge"] = judge_block
    if geo_block is not None:
        out["geo"] = geo_block               # место из запроса: где искали и какой радиус
        out["rerank_query"] = rq             # «что»: по нему ищут поиск, реранкер и /why
    return out


SORT_UI = {"релевантность": "relevance", "рейтинг": "rating", "кол-во отзывов": "reviews"}


def run_cascade(query, reranker_label, pool_size, top_n,
                sort_label="релевантность", judge_on=False):
    """Gradio-обёртка: рендерит HTML из cascade_data()."""
    hf_id = RERANKERS_UI.get(reranker_label)
    if hf_id and hf_id not in _RERANKERS:
        try:
            import gradio as gr
            gr.Info(f"Первая загрузка реранкера «{reranker_label}» с HF (~1-2 мин)…")
        except Exception:
            pass
    d = cascade_data(query, reranker_label, pool_size, top_n,
                     sort_by=SORT_UI.get(sort_label, "relevance"), judge=bool(judge_on))
    if "error" in d:
        msg = {"empty_query": "Введите запрос.", "empty_pool": "Ретривер ничего не вернул."}.get(
            d["error"], d["error"])
        return CSS + f"<p>{html.escape(msg)}</p>"

    def tags(sources):
        icon = {"sem": "🧠 sem", "bm25": "🔤 bm25", "photo": "🖼 photo"}
        return "".join(f'<span class="tag">{icon[s]}</span>' for s in sources)

    jd = d.get("judge") or {}
    matched = jd.get("matched") is True

    def gchip(c):
        """Чип оценки судьи (только когда режим вкл. и запрос из gold)."""
        if not matched:
            return ""
        g = c.get("judge_g")
        if g is None:
            return '<span class="g gq">судья ?</span>'   # пара вне размеченного пула (см. подсказку)
        return f'<span class="g g{g}">судья {g}</span>'

    def mline(m):
        if not m:
            return ""
        # метрики ВСЕГДА @METRICS_K (не «@сколько показано») — подпись должна это отражать
        return (f'<div class="jm">судья: prec@{m["k"]} <b>{m["prec"]:.2f}</b>'
                f' · nDCG@{m["k"]} {m["ndcg_bin"]:.2f} · ср. оценка {m["mean_g"]}'
                f' · плохих (g≤1): {m["bad"]} · оценено {m["judged"]}/{m["k"]}'
                f' · показано {m["shown"]}</div>')

    left = (mline((jd.get("metrics") or {}).get("retriever")) if matched else "")
    left += "".join(_card_html(c["pid"], c["rank"], badge=gchip(c), src_tags=tags(c["sources"]))
                    for c in d["retriever"])
    right = (mline((jd.get("metrics") or {}).get("reranked")) if matched else "")
    for c in d["reranked"]:
        delta = c["delta"]
        if delta > 0:
            badge = f'<span class="up">↑ поднят с #{c["retriever_rank"]}</span>'
        elif delta < 0:
            badge = f'<span class="down">↓ с #{c["retriever_rank"]}</span>'
        else:
            badge = '<span class="same">= без сдвига</span>'
        badge += f' <span class="tag">score {c["score"]:.2f}</span>' + gchip(c)
        hero = ' hero' if delta >= 5 else ''
        right += _card_html(c["pid"], c["rank"], badge=badge, why=c.get("why")).replace(
            'class="card"', f'class="card{hero}"', 1)

    sort_note = "" if d["sort_by"] == "relevance" else f' · сортировка: {html.escape(sort_label)}'
    notes = []
    if judge_on and not matched:
        notes.append("Оценок судьи нет: запрос не из gold-набора (67 шт.) — возьми пример ниже "
                     "(они дословно из gold)." if jd else
                     "Оценки судьи недоступны: judge-кэш не найден (см. JUDGE_CACHES).")
    if matched:
        notes.append(f"Оценки судьи 0-3 из {html.escape(str(jd.get('source')))} (gold full-pool). "
                     "«судья ?» = пара вне размеченного пула (пул судился на глубине 100 — "
                     "поставь глубину 100 для полного покрытия).")
    notes_html = "".join(f'<p style="font-size:12px;opacity:.7;margin-top:6px">{n}</p>' for n in notes)

    return CSS + f"""
    <div class="wrap">
      <div class="col"><h3>1️⃣ Ретривер · RRF(jina+BM25+фото) · пул {d['pool_size']}</h3>{left}</div>
      <div class="col"><h3>2️⃣ После реранкера · {html.escape(reranker_label)}{sort_note}</h3>{right}</div>
    </div>
    {notes_html}
    <p style="font-size:12px;opacity:.6;margin-top:10px">
      Бейдж «↑ поднят с #N» — с какой позиции ретривера реранкер вытащил место в топ (зелёная рамка = подъём ≥5).
      Теги 🧠/🔤/🖼 — какие источники нашли место до слияния RRF.</p>
    """


def build_ui():
    import gradio as gr
    # правый отступ у дропдауна, чтобы каретка ▼ не налезала на текст выбранной модели
    ui_css = ("[class*='dropdown'] input,[class*='dropdown'] .single-select,"
              "[class*='dropdown'] .wrap-inner{padding-right:2.4rem !important;}")
    with gr.Blocks(title="Демо: рекомендация мест (retrieve→rerank)",
                   theme=gr.themes.Soft(), css=ui_css) as demo:
        gr.Markdown(
            "## 🗺️ Рекомендация мест Москвы — демо каскада\n"
            "Запрос на естественном языке → **ретривер** (jina-clip + BM25 + фото, слияние RRF) "
            "→ **реранкер** (bge cross-encoder)."
        )
        with gr.Row():
            q = gr.Textbox(label="Запрос", placeholder="напр. уютная кофейня поработать с ноутбуком",
                           scale=4, autofocus=True)
            btn = gr.Button("Искать", variant="primary", scale=1)
        with gr.Row():
            rr = gr.Dropdown(list(RERANKERS_UI), value=list(RERANKERS_UI)[0], label="Реранкер",
                             info=RERANKER_INFO, scale=2)
            pool = gr.Slider(30, 200, DEFAULT_POOL, step=10, label="Глубина пула ретривера", scale=1)
            topn = gr.Slider(5, 20, GRADIO_TOPN, step=1, label="Показать топ-N", scale=1)
        with gr.Row():
            sort = gr.Radio(list(SORT_UI), value=list(SORT_UI)[0], label="Сортировка выдачи",
                            info="рейтинг/отзывы пересортируют топ-N по релевантности (не весь пул)",
                            scale=2)
            judge = gr.Checkbox(value=False, label="Оценки судьи (gold)",
                                info="для примеров из gold: оценка 0-3 на карточке + prec@N — дебаг плохих кандидатов",
                                scale=1)
        gr.Examples(EXAMPLES, inputs=q, label="Примеры (дословно из gold: broad / narrow / corner)")
        out = gr.HTML()
        inputs = [q, rr, pool, topn, sort, judge]
        btn.click(run_cascade, inputs, out)
        q.submit(run_cascade, inputs, out)
        sort.change(run_cascade, inputs, out)     # смена принципа ранжирования — сразу пересчёт
        judge.change(run_cascade, inputs, out)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-share", action="store_true", help="не поднимать публичную share-ссылку")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    boot()                                            # контекст + дефолтный реранкер
    default = RERANKERS_UI[list(RERANKERS_UI)[0]]
    get_reranker(default)                             # ТОЛЬКО дефолт → ссылка поднимется быстро

    def _warm():                                      # остальные догреваем в ФОНЕ, ссылка уже живёт
        for label in list(RERANKERS_UI)[1:]:
            try:
                get_reranker(RERANKERS_UI[label])
                log.info("Фон-догрев: %s готов", label)
            except Exception as e:
                log.warning("Фон-догрев %s не удался: %s (загрузится лениво)", label, e)
    threading.Thread(target=_warm, daemon=True).start()

    demo = build_ui()
    # queue() ОБЯЗАТЕЛЕН: без него долгий запрос упирается в ~60с таймаут шлюза .gradio.live → 504.
    demo.queue(max_size=32, default_concurrency_limit=2)
    log.info("Запускаю UI — дождись строки 'Running on public URL', ссылка живёт только пока жив процесс.")
    demo.launch(share=not args.no_share, server_port=args.port, show_error=True)


if __name__ == "__main__":
    main()
