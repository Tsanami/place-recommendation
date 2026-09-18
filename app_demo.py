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
DEFAULT_POOL = 50           # демо-дефолт: реранк 50 док (≈2× быстрее 100, топ-10 почти не меняется).
                            # NB: в eval (07) прод-глубина = 100; это только UI-скорость.
DEFAULT_TOPN = 10
RERANK_MAX_LEN = 512        # полный контекст (как в проде/eval). Можно снизить до 256 ради скорости,
                            # но это режет качество — держим 512.
DEMO_DOC_CHARS = 1500       # полный текст документа реранкеру (как в проде).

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

# ─────────────────────── ленивая загрузка ────────────────────────
import threading
PHOTOS_CSV = "data/photo_map.csv"        # компактная карта pid → 5 фото (~3МБ, едет с репо;
                                         # собрана из places_full_v4.csv, который 132МБ и в git не идёт)
GEO_CSV = "data/geo_map.csv"             # компактная карта pid → (lat,lng), ~0.2МБ, для расстояния
CTX = None
DOC_FN = None
_PHOTOS = None           # pid -> список URL фото (ленивая загрузка в boot)
_GEO = None              # pid -> (lat, lng)
_RERANKERS = {}          # кэш загруженных реранкеров: hf_id -> (tok, model, scorer)
_RR_LOCK = threading.Lock()   # чтобы фон-догрев и запрос не грузили один реранкер дважды


def boot():
    """Однократная загрузка контекста (jina+FAISS+BM25) и doc_fn. Идемпотентно.
    Само-восстановление после hot-reload: importlib.reload обнуляет модульные глобали
    (DOC_FN, _PHOTOS), а модели дороги — CTX/реранкеры восстанавливают вручную, остальное чиним тут."""
    global CTX, DOC_FN
    if CTX is not None:
        if DOC_FN is None:                       # сброшен reload'ом → пересобрать (дёшево, без моделей)
            from rerank_stage3 import make_doc_fn
            DOC_FN = make_doc_fn(CTX.meta_by_pid, max_chars=DEMO_DOC_CHARS)
        _load_photos()                           # idempotent: перезагрузит карту, если reload её обнулил
        _load_geo()
        return
    from src.artifacts import load_context
    from rerank_stage3 import make_doc_fn
    log.info("Гружу контекст (jina + FAISS + BM25)...")
    CTX = load_context(CONFIG)
    DOC_FN = make_doc_fn(CTX.meta_by_pid, max_chars=DEMO_DOC_CHARS)   # короче → быстрее реранк (демо)
    dev = getattr(CTX, "device", "?")
    log.info("Контекст готов: %d мест | device=%s.", len(CTX.meta_by_pid), dev)
    if str(dev) != "cuda":
        log.warning("device=%s (не cuda!) — запросы будут медленными, риск 504 на share-ссылке. "
                    "На Colab: Runtime → Change runtime type → GPU.", dev)
    _load_photos()
    _load_geo()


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


def _judge_metrics(items, thr=2, all_grades=None):
    """Метрики «в моменте» по показанному списку (те же, что в 07_eval_gold):
    prec@N, бинарный nDCG@N (relevant = g≥thr), graded nDCG@N, MAP@N, success@1, mrr,
    ср. оценка, число плохих. Плюс recall@N — от ВСЕХ релевантных в размеченном пуле
    (all_grades = {pid: g} по всему пулу 100) — видно «нашли 8 из 34 релевантных».
    Считаем ТОЛЬКО по оценённым (непокрытое ≠ 0 в UI — coverage показываем честно)."""
    import math
    gs = [it["judge_g"] for it in items if it.get("judge_g") is not None]
    if not gs:
        return None
    n = len(gs)
    rel = [g >= thr for g in gs]

    def dcg(vals):
        return sum(v / math.log2(i + 2) for i, v in enumerate(vals))

    ndcg_bin = dcg([1.0 if r else 0.0 for r in rel]) / (dcg([1.0] * n) or 1)
    ndcg_gr = dcg([(2 ** g - 1) / 7 for g in gs]) / (dcg([(2 ** g - 1) / 7
                  for g in sorted(gs, reverse=True)]) or 1)
    hits = 0
    ap = 0.0
    for i, r in enumerate(rel):
        if r:
            hits += 1
            ap += hits / (i + 1)
    m = {"prec": round(sum(rel) / n, 3),
         "ndcg_bin": round(ndcg_bin, 3),
         "ndcg_graded": round(ndcg_gr, 3),
         "map": round(ap / max(hits, 1), 3) if hits else 0.0,
         "mrr": round(next((1 / (i + 1) for i, r in enumerate(rel) if r), 0.0), 3),
         "success1": int(bool(rel and rel[0])),
         "mean_g": round(sum(gs) / n, 2),
         "bad": sum(g <= 1 for g in gs),          # плохие кандидаты в топе — сигнал для дебага
         "perfect": sum(g == 3 for g in gs),      # идеальные попадания
         "judged": n, "shown": len(items)}
    if all_grades:                                 # потолок: сколько релевантных ВСЕГО в пуле
        total_rel = sum(1 for g in all_grades.values() if g >= thr)
        m["total_rel"] = total_rel
        m["recall"] = round(sum(rel) / total_rel, 3) if total_rel else None
        m["pool_judged"] = len(all_grades)
    return m


# ─────────────── драфт-фильтрация (этап 1: UI-контролы, без LLM) ───────────────
# Пост-фильтр ПО ПУЛУ после реранка: recall ретривера не трогаем, скрытое не исчезает,
# а уходит в filtered_out с причинами. Правило рубрики «молчит ≠ опровергнуто»:
# нет данных по фильтруемому полю → место НЕ скрываем, помечаем filter_unknown.
FILTERED_OUT_CAP = 20     # сколько скрытых карточек вернуть фронту (для секции «Скрыто фильтром»)


def _haversine_km(lat1, lng1, lat2, lng2):
    import math
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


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
    """Короткое описание из text_block (блок 'Описание:'), СЫРОЙ текст (экранируем в HTML-рендере)."""
    r = _meta(pid)
    if r is None:
        return ""
    tb = str(r.get("text_block", ""))
    marker = "Описание:"
    if marker in tb:
        tb = tb.split(marker, 1)[1]
    tb = " ".join(tb.split())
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
        "lat": ((_GEO or {}).get(int(pid)) or (None, None))[0],   # для расстояния (фронт считает haversine)
        "lng": ((_GEO or {}).get(int(pid)) or (None, None))[1],
        "snippet": _snippet(pid),
    }


def _title_key(pid):
    """Ключ дедупа сетевых дублей (один текст/название, разные pid) → diversity в выдаче."""
    r = _meta(pid)
    if r is None:
        return f"pid{pid}"
    return " ".join(str(r.get("title", "")).lower().split()) or f"pid{pid}"


def _card_html(pid, pos, badge="", src_tags=""):
    """HTML одной карточки места (заголовок-ссылка на Яндекс.Карты, категории, рейтинг, сниппет)."""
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
    return f"""<div class="card">
      <div class="row1"><span class="pos">#{pos}</span> <span class="title">{title_html}</span> {badge}</div>
      <div class="cats">{cats}</div>
      <div class="meta">{rating}{" · " + metro if metro else ""} {src_tags}</div>
      <div class="snip">{html.escape(_snippet(pid))}</div>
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
.jm{font-size:12px;opacity:.85;margin:-4px 0 8px}
.jm b{color:#0d9488}
</style>
"""


def cascade_data(query, reranker_label, pool_size, top_n, dedup=True, with_sources=False,
                 sort_by="relevance", judge=False, filters=None):
    """СТРУКТУРНЫЙ каскад (общий источник для Gradio HTML и FastAPI JSON).
    Возвращает {query, reranker, pool_size, retriever:[...], reranked:[...]} или {error:...}.
    retriever[i]: {rank, sources:[sem|bm25|photo], ...card}. reranked[i]: {rank, retriever_rank,
    delta, score, ...card}. delta>0 = реранкер поднял место с глубины (главный смысл каскада).

    sort_by: relevance|rating|reviews — принцип ранжирования ВЫДАЧИ (правой колонки).
      Применяется к топ-N шортлисту ПО РЕЛЕВАНТНОСТИ (не ко всему пулу!) — иначе «по рейтингу»
      вытащит нерелевантные, но высокорейтинговые места. Релевантность остаётся видимой (score/delta).
    judge=True: приклеить оценки судьи (gold full-pool) к карточкам + метрики prec@N/ср.оценка.
      Работает только если запрос ДОСЛОВНО из gold (67 шт.); иначе judge.matched=False.
    filters: драфт-фильтрация (этап 1) — {category, min_rating, max_dist_km, user_lat, user_lng}.
      ПОСТ-фильтр по пулу в порядке реранка: прошедшие добирают топ-N (бэкфилл из глубины),
      скрытые → filtered_out с причинами (прозрачность: фильтр ничего не «испаряет»);
      нет данных по полю → НЕ скрываем, помечаем filter_unknown («молчит ≠ опровергнуто»)."""
    import time
    boot()
    from src import retrieval as R
    query = (query or "").strip()
    if not query:
        return {"error": "empty_query"}
    pool_size, top_n = int(pool_size), int(top_n)
    if reranker_label not in RERANKERS_UI:
        return {"error": f"unknown_reranker: {reranker_label}"}

    # прогрев реранкера ВНЕ таймингов каскада: первый раз это скачивание ~2ГБ с HF (десятки секунд).
    # Иначе загрузка попадала в «rerank» и давала спайки до 50с.
    tL = time.perf_counter()
    _, _, scorer = get_reranker(RERANKERS_UI[reranker_label])
    load_ms = round((time.perf_counter() - tL) * 1000)

    # ── ретрив (замеряем латентность) ── прод-верно: [:pool_size] (rank_for_query(all) даёт ~3×k)
    t0 = time.perf_counter()
    pool = R.rank_for_query(CTX, query, mode="all", k=pool_size)[:pool_size]
    if not pool:
        return {"error": "empty_pool"}
    retr_rank = {pid: i for i, pid in enumerate(pool)}
    sem = bm = ph = frozenset()
    if with_sources:                       # 3 доп. поиска (для тегов источников) — вариант B их не показывает
        sem = set(R.semantic_search(CTX, query, pool_size))
        bm  = set(R.fulltext_search(CTX, query, pool_size))
        ph  = set(R.photo_search(CTX, query, pool_size))
    t1 = time.perf_counter()

    def srcs(pid):
        return [s for s, grp in (("sem", sem), ("bm25", bm), ("photo", ph)) if pid in grp]

    # ── реранк (замеряем латентность; модель уже прогрета выше) ──
    scores = scorer(query, [DOC_FN(pid) for pid in pool])
    order = list(np.argsort(-scores))
    t2 = time.perf_counter()

    rr_pos = {pool[idx]: p for p, idx in enumerate(order)}   # pid → позиция в ПОЛНОМ реранке (0-based)
    score_by_pid = {pid: float(scores[i]) for i, pid in enumerate(pool)}

    def collect(pids_in_order, extra):
        """Дедуп сетевых дублей по названию (diversity), затем топ-N; rank — позиция в выдаче."""
        out, seen = [], set()
        for pid in pids_in_order:
            k = _title_key(pid) if dedup else pid
            if k in seen:
                continue
            seen.add(k)
            out.append(dict(_card_dict(pid), rank=len(out) + 1, **extra(pid)))
            if len(out) >= top_n:
                break
        return out

    retriever = collect(pool, lambda pid: {"sources": srcs(pid)})
    def _safe(x):                       # nan/inf → 0.0 (JSONResponse allow_nan=False иначе 500)
        x = round(float(x), 2)
        return x if x == x and abs(x) != float("inf") else 0.0
    def _extra_re(pid):
        return {"retriever_rank": retr_rank[pid] + 1,
                "delta": retr_rank[pid] - rr_pos[pid],   # по ПОЛНЫМ позициям
                "score": _safe(score_by_pid[pid])}

    f = _norm_filters(filters)
    filtered_out = []
    if f is None:
        reranked = collect((pool[idx] for idx in order), _extra_re)
    else:
        # фильтр-проход по ПОЛНОМУ реранк-порядку: прошедшие → топ-N (бэкфилл из глубины пула),
        # явно нарушившие → filtered_out (кап), нет данных → пропускаем с пометкой
        reranked, seen = [], set()
        for idx in order:
            pid = pool[idx]
            k = _title_key(pid) if dedup else pid
            if k in seen:
                continue
            seen.add(k)
            item = dict(_card_dict(pid), **_extra_re(pid))
            ok, reasons, unknown = _filter_eval(item, f)
            if ok:
                if unknown:
                    item["filter_unknown"] = unknown
                item["rank"] = len(reranked) + 1
                reranked.append(item)
                if len(reranked) >= top_n:
                    break
            elif len(filtered_out) < FILTERED_OUT_CAP:
                item["rank"] = rr_pos[pid] + 1          # где стояло бы без фильтра (позиция реранка)
                item["filter_reasons"] = reasons
                filtered_out.append(item)

    # ── сортировка выдачи: пересортировка топ-N шортлиста (релевантность уже отобрала кандидатов)
    if sort_by == "rating":            # None → в конец; tie-break по числу отзывов
        reranked.sort(key=lambda it: (it["rating"] is None, -(it["rating"] or 0),
                                      -(it["reviews_count"] or 0)))
    elif sort_by == "reviews":
        reranked.sort(key=lambda it: (it["reviews_count"] is None, -(it["reviews_count"] or 0)))
    if sort_by != "relevance":
        for i, it in enumerate(reranked):
            it["rank"] = i + 1         # rank = позиция в ВЫДАЧЕ; релевантность видна в score/delta

    # ── оценки судьи (метрика в моменте): только для дословных gold-запросов
    judge_block = None
    if judge:
        grades = _load_judge().get(_norm_q(query))
        if grades is not None:
            for it in retriever:
                it["judge_g"] = grades.get(it["pid"])
            for it in reranked:
                it["judge_g"] = grades.get(it["pid"])
            for it in filtered_out:                     # видно, если фильтр скрыл релевантное (g=3!)
                it["judge_g"] = grades.get(it["pid"])
            judge_block = {"matched": True, "source": _JUDGE_SRC, "reason": "ok",
                           "metrics": {"retriever": _judge_metrics(retriever, all_grades=grades),
                                       "reranked": _judge_metrics(reranked, all_grades=grades)}}
        else:
            # причина важнее факта: «кэша нет» и «запрос не из gold» лечатся по-разному
            judge_block = {"matched": False, "source": _JUDGE_SRC,
                           "reason": "not_gold" if _JUDGE_STATUS == "ok" else _JUDGE_STATUS}

    timing_ms = {"retrieval": round((t1 - t0) * 1000),
                 "rerank": round((t2 - t1) * 1000),
                 "total": round((time.perf_counter() - t0) * 1000),
                 "model_load": load_ms}   # >0 только при холодной арке (скачивание/загрузка)
    out = {"query": query, "reranker": reranker_label, "pool_size": pool_size,
           "dedup": bool(dedup), "sort_by": sort_by, "timing_ms": timing_ms,
           "retriever": retriever, "reranked": reranked}
    if f is not None:
        out["filters"] = f
        out["filtered_out"] = filtered_out
    if judge_block is not None:
        out["judge"] = judge_block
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
        return (f'<div class="jm">судья: prec@{m["shown"]} <b>{m["prec"]:.2f}</b>'
                f' · ср. оценка {m["mean_g"]} · плохих (g≤1): {m["bad"]}'
                f' · оценено {m["judged"]}/{m["shown"]}</div>')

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
        right += _card_html(c["pid"], c["rank"], badge=badge).replace(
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
            topn = gr.Slider(5, 20, DEFAULT_TOPN, step=1, label="Показать топ-N", scale=1)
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
