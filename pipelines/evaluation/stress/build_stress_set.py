"""
Стресс-набор запросов: поиск проблемных сценариев (кластеров запросов)
=====================================================================
Пишет data/gold/stress/stress_queries.jsonl. Набор ЗАМОРАЖИВАЕТСЯ до кода разбора гео (src/place_search/retrieval/geo_intent.py):
правила разбора не подгоняются под эти запросы (иначе метрика гео-кластера — самообман).

Запись: {qid, cluster, query, judge_query, base_qid?, checks{...}}
  judge_query — текст, по которому судит LLM-судья. У «близнецов» gold (английский, транслит,
    сленг/опечатки) это текст gold-оригинала: смысл тот же, оценки (gold_qid, pid) уже есть в
    Llama-кэше gold → судить надо только места вне gold-пула.
  checks — проверки БЕЗ судьи (то, что рубрика gold_criteria.md не видит или видит плохо):
    where{name, points[[lat,lng]], near_km} — гео: место из запроса (координаты НЕ из газеттира:
      станции — hh.ru, улицы — адреса мест корпуса, ориентиры — вручную);
    geo_expected — какое место должен найти разбор (None = не должен срабатывать);
    absent — регэксп того, чего в карточке быть НЕ должно (отрицание); flip_of — пара «без/с»;
    hours{type, t|day} — часы работы; price{level|max_bill}; title — бренд (регэксп названия);
    mention — регэксп упоминания (блюдо/активность/удобство); rating{min, min_reviews} — «лучший»;
    category — регэксп категории (вне корпуса); overlap_with — gold-оригинал (пересечение топ-10).

Запуск (без моделей, секунды): venv/bin/python pipelines/evaluation/stress/build_stress_set.py
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

from place_search.core.paths import REPO_ROOT as ROOT
OUT = ROOT / "data" / "gold" / "stress" / "stress_queries.jsonl"
METRO_JSON = ROOT / "data" / "raw" / "external" / "metro_hh.json"           # снапшот api.hh.ru/metro/1
META = ROOT / "artifacts" / "indexes" / "jina-clip-v2" / "places_metadata.csv"
GEO_MAP = ROOT / "data" / "reference" / "geo_map.csv"
GOLD = ROOT / "data" / "gold" / "gold_set" / "gold_queries.jsonl"
# train реранкера (под DVC) — только для проверки на совпадения
TRAIN_CANDIDATES = [ROOT / "artifacts" / "training" / "reranker" / "v1" / "train_data_clean.jsonl"]
STREET_POINTS_MAX = 12      # точек на улицу в checks.where (детерминированно: по place_id)

# ════════════════════════════════════════════════════════════════
# Набор. Порядок кластеров = порядок qid.
# ════════════════════════════════════════════════════════════════
# контроль: gold дословно (оценки Llama есть на весь пул); среди них — оригиналы «близнецов»
CONTROL = ["g002", "g004", "g006", "g008", "g010", "g011", "g016", "g017", "g019", "g020",
           "g022", "g029", "g034", "g039", "g041", "g042", "g043", "g047", "g048", "g051"]

# «близнецы»: (gold_qid, запрос) — тот же смысл в другой форме; судятся текстом gold
ENGLISH = [
    ("g002", "bar to hang out with friends"),
    ("g006", "movie theaters in moscow"),
    ("g008", "which museums are worth visiting"),
    ("g010", "where to play board games with new people"),
    ("g011", "parks to walk a dog"),
    ("g016", "georgian restaurants"),
    ("g017", "where to get a coffee"),
    ("g019", "where to eat a good steak"),
    ("g022", "pastry shops"),
    ("g041", "quiet specialty coffee shop to work on a laptop"),
    ("g042", "authentic neapolitan pizza from a wood fired oven"),
    ("g047", "romantic restaurant with a panoramic night city view"),
]
TRANSLIT = [
    ("g017", "gde popit kofe"),
    ("g016", "gruzinskie restorany"),
    ("g002", "bar s druzyami"),
    ("g019", "где поесть steak"),
    ("g043", "безлимитные brunch на выходных с игристым"),
    ("g010", "board games с незнакомой компанией"),
    ("g029", "fitness клубы и gym"),
    ("g041", "тихая specialty coffee поработать с ноутом"),
    ("g048", "restoran s letney verandoy vo dvore"),
    ("g034", "muzey sovremennogo iskusstva besplatno"),
]
SLANG_TYPOS = [
    ("g016", "грузинскиее ресторны"),
    ("g022", "кандитерские"),
    ("g006", "кинотеотры мсква"),
    ("g008", "в какие музеии нада сходить"),
    ("g011", "парки для прогулк с сабакой"),
    ("g002", "бухнуть с корешами"),
    ("g017", "где кофейку бахнуть"),
    ("g019", "где пожрать стейков"),
    ("g039", "где шашлычок замутить на природе"),
    ("g020", "азиатская жрачка"),
]

# гео: (запрос, ожидаемое место, ссылка на координаты, near_km)
#   ссылка: ("metro", [имена станций hh.ru]) | ("street", [регэкспы адреса]) |
#           ("points", [[lat,lng],...]) | комбинации списком
GEO_QUERIES = [
    ("шаурма у чистых прудов", "Чистые пруды", [("metro", ["Чистые пруды"])], 1.0),
    ("кофейня возле курской", "Курская", [("metro", ["Курская"])], 1.0),
    ("суши рядом с метро таганская", "Таганская", [("metro", ["Таганская"])], 1.0),
    ("бар у китай-города", "Китай-город", [("metro", ["Китай-город"])], 1.0),
    ("пиццерия м. белорусская", "Белорусская", [("metro", ["Белорусская"])], 1.0),
    ("грузинский ресторан около павелецкой", "Павелецкая", [("metro", ["Павелецкая"])], 1.0),
    ("кальянная у бауманской", "Бауманская", [("metro", ["Бауманская"])], 1.0),
    ("завтраки рядом с новослободской", "Новослободская", [("metro", ["Новослободская"])], 1.0),
    ("крафтовое пиво возле маяковской", "Маяковская", [("metro", ["Маяковская"])], 1.0),
    ("рамен у метро цветной бульвар", "Цветной бульвар", [("metro", ["Цветной бульвар"])], 1.0),
    ("антикафе у площади революции", "Площадь Революции", [("metro", ["Площадь Революции"])], 1.0),
    ("бургерная в районе тверской", "Тверская",
     [("metro", ["Тверская"]), ("street", [r"\bТверская ул\."])], 1.0),
    ("кафе в сокольниках", "Сокольники", [("metro", ["Сокольники"])], 1.5),
    ("музей у арбатской", "Арбатская", [("metro", ["Арбатская"])], 1.0),
    ("суши таганская", None, [("metro", ["Таганская"])], 1.0),   # без предлога: осознанный пропуск
    ("шаурма у покровки", "Покровка", [("street", [r"\bул\. Покровка\b"])], 0.7),
    ("бар на маросейке", "Маросейка", [("street", [r"\bул\. Маросейка\b"])], 0.7),
    ("кофейня на мясницкой", "Мясницкая", [("street", [r"\bМясницкая ул\."])], 0.7),
    ("ресторан на арбате", "Арбат", [("street", [r"\bул\. Арбат\b"])], 0.7),
    ("кофейня покровка", "Покровка", [("street", [r"\bул\. Покровка\b"])], 0.7),
    ("паб на пятницкой", "Пятницкая", [("street", [r"\bПятницкая ул\."])], 0.7),
    ("суши на ленинском проспекте", "Ленинский проспект", [("street", [r"\bЛенинский просп\."])], 0.7),
    ("вегетарианское кафе на никольской", "Никольская", [("street", [r"\bНикольская ул\."])], 0.7),
    ("кофейня на патриках", "Патриаршие пруды", [("points", [[55.7637, 37.5927]])], 1.0),
    ("ресторан с верандой у патриарших прудов", "Патриаршие пруды",
     [("points", [[55.7637, 37.5927]])], 1.0),
    ("кафе в парке горького", "Парк Горького", [("points", [[55.7298, 37.6011]])], 1.0),
    ("бар рядом с красной площадью", "Красная площадь", [("points", [[55.7539, 37.6208]])], 1.0),
    ("ресторан в москва-сити", "Москва-Сити", [("points", [[55.7495, 37.5374]])], 1.0),
    ("кофейня в хамовниках", "Хамовники",
     [("metro", ["Фрунзенская", "Спортивная", "Парк культуры", "Кропоткинская"])], 1.2),
    ("бар в замоскворечье", "Замоскворечье",
     [("metro", ["Новокузнецкая", "Третьяковская", "Добрынинская", "Павелецкая", "Полянка"])], 1.2),
    ("где поесть в центре", "центр", [("points", [[55.7520, 37.6175]])], 2.5),
]

# ловушки разбора: похожи на гео, но места в запросе нет → разбор НЕ должен срабатывать
GEO_TRAPS = [
    "спортивный бар с трансляциями",
    "римская пицца",
    "кафе в торговом центре",
    "ресторан с видом на кремль",
    "театральное кафе",
    "выставочный зал современного искусства",
]

# отрицание: (запрос, absent-регэксп | None, flip-пара «с»-формой | None)
NEGATION = [
    ("бар без кальяна", r"кальян", "бар с кальяном"),
    ("кафе без живой музыки", r"живая музыка", "кафе с живой музыкой"),
    ("тихий ресторан без детей", r"детск|для детей|с детьми", None),
    ("кофейня не сетевая", None, None),                 # сетевость — по повтору названия в корпусе
    ("ресторан без мяса и рыбы", None, None),
    ("бар без танцпола", r"танцпол", "бар с танцполом"),
    ("антикафе без алкоголя", r"алкогол|коктейл|пиво|вино", None),
    ("кафе где не курят", r"кальян|для курящих|курени", None),
    ("бургерная не вкусно и точка", None, None),        # title ≠ «Вкусно — и точка»
    ("ночной клуб без дресс-кода", r"дресс-код|фейс-контрол", None),
    ("спокойный бар без спортивных трансляций", r"трансляци", None),
    ("детское кафе без аниматоров", r"аниматор", None),
]

# часы: (запрос, hours-проверка)
HOURS = [
    ("круглосуточное кафе", {"type": "24h"}),
    ("бар открытый до утра", {"type": "close_after", "t": "05:00"}),
    ("где позавтракать в 7 утра", {"type": "open_before", "t": "07:00"}),
    ("кофейня которая открывается рано", {"type": "open_before", "t": "08:00"}),
    ("ресторан работающий после полуночи", {"type": "close_after", "t": "00:30"}),
    ("музей открытый по понедельникам", {"type": "open_on", "day": "пн"}),
    ("где поесть ночью", {"type": "close_after", "t": "02:00"}),
    ("круглосуточный компьютерный клуб", {"type": "24h"}),
    ("бар до 2 ночи", {"type": "close_after", "t": "02:00"}),
    ("пекарня с 6 утра", {"type": "open_before", "t": "06:00"}),
    ("бассейн утром до работы", {"type": "open_before", "t": "07:00"}),
    ("кальянная до 5 утра", {"type": "close_after", "t": "05:00"}),
]

PRICE = [
    ("недорогая кофейня", {"level": "low"}),
    ("бюджетный ресторан", {"level": "low"}),
    ("бизнес-ланч до 400 рублей", {"max_bill": 400}),
    ("дешёвый бар", {"level": "low"}),
    ("дорогой ресторан для особого случая", {"level": "high"}),
    ("премиальный стейк-хаус", {"level": "high"}),
    ("бесплатные выставки", None),
    ("поесть до 500 рублей", {"max_bill": 500}),
    ("недорогие суши", {"level": "low"}),
    ("кофе за 100 рублей", {"max_bill": 200}),
    ("элитный ночной клуб", {"level": "high"}),
    ("студенческий бар с низкими ценами", {"level": "low"}),
]

# бренд/конкретное место: (запрос, регэксп названия, geo_expected)
BRAND = [
    ("кофемания", r"Кофемания", "none"),
    ("шоколадница", r"Шоколадница", "none"),
    ("теремок блины", r"Теремок", "none"),
    ("вкусно и точка", r"Вкусно", "none"),
    ("даблби кофе", r"Даблби", "none"),
    ("третьяковская галерея", r"Третьяковск", "none"),   # ловушка: станция «Третьяковская»
    ("музей гараж", r"Гараж", "none"),
    ("пушкинский музей", r"Пушкина", "none"),            # ловушка: станция «Пушкинская»
    ("гум", r"^ГУМ$", "none"),
    ("московский планетарий", r"Планетарий", "none"),
    ("чайхона номер 1", r"Чайхона", "none"),
    ("парк зарядье", r"Зарядье", None),                  # навигационный; разбор как гео допустим
]

MULTI = [
    "бар с живой музыкой верандой и крафтовым пивом",
    "кафе с детской комнатой парковкой и бизнес-ланчем",
    "ресторан грузинской кухни с верандой и живой музыкой",
    "кофейня с розетками wi-fi и тихой музыкой",
    "антикафе с настолками приставкой и караоке",
    "ресторан с панорамным видом камином и винной картой",
    "спортбар с трансляциями бильярдом и кальяном",
    "кафе с завтраками весь день и веганским меню",
    "банкетный зал на 40 человек с танцполом",
    "кофейня куда можно с собакой и веганской выпечкой",
    "бар с караоке и танцполом до утра",
    "семейный ресторан с аниматором и детским меню",
]

OCCASION = [
    "куда сходить в дождливый день",
    "место для первого свидания недорого",
    "чем заняться с ребёнком на выходных",
    "куда пойти с родителями пенсионерами",
    "где провести деловую встречу",
    "куда сходить одному вечером",
    "отметить повышение с коллегами",
    "место чтобы сделать предложение",
    "куда сводить иностранца",
    "что делать зимой в москве",
]

# узкое блюдо/кухня: (запрос, регэксп упоминания)
DISH = [
    ("рамен", r"рамен"),
    ("хинкали", r"хинкал"),
    ("фо бо", r"фо[ -]?бо|\bфо\b"),
    ("поке", r"поке|poke"),
    ("устрицы", r"устриц"),
    ("хачапури по-аджарски", r"хачапури"),
    ("том ям", r"том[ -]?ям"),
    ("круассаны", r"круассан"),
    ("чизкейк сан-себастьян", r"чизкейк|сан[ -]себастьян"),
    ("пельмени ручной лепки", r"пельмен"),
    ("плов", r"плов"),
    ("шакшука", r"шакшук"),
]

ACTIVITY = [
    ("скалодром", r"скалодром|скалолаз"),
    ("караоке", r"караоке"),
    ("боулинг", r"боулинг"),
    ("батутный центр", r"батут"),
    ("квест в реальности хоррор", r"квест"),
    ("бильярд", r"бильярд"),
    ("картинг", r"картинг"),
    ("тир", r"\bтир\b|стрелков"),
    ("верёвочный парк", r"веревочн|верёвочн"),
    ("гончарный мастер-класс", r"гончар|керамик"),
    ("виртуальная реальность", r"виртуальн|\bvr\b"),
    ("каток", r"каток|катани[ея] на коньках"),
]

AMENITY = [
    ("кафе с детской комнатой", r"детская комната|детской комнат"),
    ("ресторан куда можно с собакой", r"с животными|с собак|догфрендли|pet"),
    ("бар для большой компании 15 человек", r"вместимость|банкет|компани"),
    ("кафе с парковкой", r"парковк"),
    ("ресторан с камином", r"камин"),
    ("кофейня с розетками", r"розетк"),
    ("бар с видом на реку", r"вид на реку|на реку|набережн"),
    ("ресторан с пандусом для колясок", r"пандус|инвалид|колясок"),
    ("кафе с отдельным кабинетом", r"кабинет|vip|вип"),
    ("кафе с игровой приставкой", r"приставк|playstation|ps\d|xbox"),
    ("ресторан с террасой на крыше", r"крыш|руфтоп|rooftop"),
    ("бар с настольным футболом", r"настольный футбол|кикер"),
]

SUPERLATIVE = [
    "лучшая пицца в москве",
    "самый популярный бар",
    "кофейня с самым высоким рейтингом",
    "топ ресторанов москвы",
    "лучший музей для детей",
    "самый вкусный бургер",
    "лучшие хинкали",
    "самое красивое кафе",
]

LONG = [
    "хочу посидеть с друзьями где-нибудь где можно поиграть в настолки и выпить пива и чтобы было недорого",
    "ищу тихое место где можно спокойно поработать пару часов с ноутбуком и выпить хорошего кофе",
    "посоветуйте куда сводить пятилетнего ребёнка в выходные чтобы ему было интересно а мне не скучно",
    "нужен ресторан для ужина с девушкой чтобы был красивый вид и живая музыка но не слишком пафосно",
    "где можно вкусно и сытно пообедать рядом с работой за адекватные деньги",
    "мы с подругами хотим отметить девичник где можно потанцевать и поесть",
    "какой музей посетить если интересуюсь космосом и техникой",
    "хочу попробовать необычную кухню которую раньше не пробовал",
]

# вне корпуса (досуговые места): (запрос, регэксп категории)
OOD = [
    ("аптека", r"аптек"),
    ("автосервис", r"автосервис|шиномонтаж"),
    ("стоматология", r"стоматолог"),
    ("банкомат сбербанка", r"банкомат|(^|; )банк(;|$)"),        # не «банкетный зал»
    ("отель", r"гостиниц|отель|хостел"),
    ("заправка", r"азс|заправк"),
    ("ремонт телефонов", r"ремонт"),
    ("школа английского", r"иностранных языков|английск"),       # не «школа танцев»
]

SUPERLATIVE_RATING = {"min": 4.7, "min_reviews": 100}


# ════════════════════════════════════════════════════════════════
# Сборка
# ════════════════════════════════════════════════════════════════
def norm(s):
    return re.sub(r"\s+", " ", str(s).lower().replace("ё", "е")).strip()


def load_metro():
    d = json.loads(METRO_JSON.read_text(encoding="utf-8"))
    by_name = {}
    for line in d["lines"]:
        if line["name"].strip().startswith("МЦД"):   # МЦД: пригородные платформы, есть ошибки координат
            continue                                 # (у hh.ru «Курская» МЦД-4 — в 2 км от вокзала)
        for st in line["stations"]:
            by_name.setdefault(norm(st["name"]), []).append(
                [round(float(st["lat"]), 6), round(float(st["lng"]), 6)])
    return by_name


def resolve_points(refs, metro, meta):
    pts = []
    for kind, items in refs:
        if kind == "metro":
            for name in items:
                p = metro.get(norm(name))
                if not p:
                    sys.exit(f"[stress] станция «{name}» не найдена в {METRO_JSON.name}")
                pts += p
        elif kind == "street":
            for rx in items:
                hit = meta[meta.address.str.contains(rx, regex=True, na=False)].sort_values("place_id")
                if hit.empty:
                    sys.exit(f"[stress] улица по регэкспу {rx!r}: 0 мест в корпусе")
                step = max(1, len(hit) // STREET_POINTS_MAX)
                pts += [[round(float(a), 6), round(float(b), 6)]
                        for a, b in zip(hit.lat.iloc[::step], hit.lng.iloc[::step])][:STREET_POINTS_MAX]
        elif kind == "points":
            pts += [[float(a), float(b)] for a, b in items]
        else:
            raise ValueError(kind)
    # дедуп одинаковых точек (у одноимённых станций разных линий иногда совпадают)
    out, seen = [], set()
    for p in pts:
        t = tuple(p)
        if t not in seen:
            seen.add(t)
            out.append(p)
    return out


def build():
    gold = {}
    for line in GOLD.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["qid"]] = r["query"]
    metro = load_metro()
    meta = pd.read_csv(META, usecols=["place_id", "address"]).merge(pd.read_csv(GEO_MAP), on="place_id")

    recs = []

    def add(cluster, query, judge_query=None, base_qid=None, **checks):
        rec = {"qid": f"s{len(recs):03d}", "cluster": cluster, "query": query,
               "judge_query": judge_query or query}
        if base_qid:
            rec["base_qid"] = base_qid
        checks = {k: v for k, v in checks.items() if v is not None}
        if checks:
            rec["checks"] = checks
        recs.append(rec)
        return rec["qid"]

    for g in CONTROL:
        add("control", gold[g], base_qid=g)
    for cl, items in (("english", ENGLISH), ("translit", TRANSLIT), ("slang_typos", SLANG_TYPOS)):
        for g, q in items:
            add(cl, q, judge_query=gold[g], base_qid=g, overlap_with=g)
    for q, where, refs, near in GEO_QUERIES:
        add("geo", q, where={"name": where or refs[0][1][0], "points": resolve_points(refs, metro, meta),
                             "near_km": near},
            geo_expected=where if where else "none")
    for q in GEO_TRAPS:
        add("geo_traps", q, geo_expected="none")
    flips = []
    for q, absent, flip in NEGATION:
        qid = add("negation", q, absent=absent,
                  chain=True if q == "кофейня не сетевая" else None,
                  title_absent=r"Вкусно" if q.startswith("бургерная не") else None)
        if flip:
            flips.append((qid, flip))
    for qid, flip in flips:
        add("negation", flip, flip_of=qid)
    for q, h in HOURS:
        add("hours", q, hours=h)
    for q, p in PRICE:
        add("price", q, price=p)
    for q, rx, gexp in BRAND:
        add("brand", q, title=rx, geo_expected=gexp)
    for q in MULTI:
        add("multi_constraint", q)
    for q in OCCASION:
        add("occasion", q)
    for q, rx in DISH:
        add("dish", q, mention=rx)
    for q, rx in ACTIVITY:
        add("activity", q, mention=rx)
    for q, rx in AMENITY:
        add("amenity_audience", q, mention=rx)
    for q in SUPERLATIVE:
        add("superlative", q, rating=SUPERLATIVE_RATING)
    for q in LONG:
        add("long", q)
    for q, rx in OOD:
        add("out_of_corpus", q, category=rx)
    return recs, gold


def check(recs, gold):
    """Гейты: уникальность текстов, без утечки из train, близнецы gold ≠ gold-текстам."""
    texts = [norm(r["query"]) for r in recs]
    dup = {t for t in texts if texts.count(t) > 1}
    if dup:
        sys.exit(f"[stress] дубли запросов: {sorted(dup)}")
    gold_texts = {norm(t) for t in gold.values()}
    for r in recs:
        if r["cluster"] != "control" and norm(r["query"]) in gold_texts:
            sys.exit(f"[stress] {r['qid']} «{r['query']}» дословно из gold, а кластер не control")
    train_path = next((p for p in TRAIN_CANDIDATES if p.exists()), None)
    if train_path is None:
        print("[stress] ВНИМАНИЕ: train не найден — проверка утечки пропущена")
        return
    train = set()
    for line in train_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            train.add(norm(json.loads(line)["query"]))
    leak = [r for r in recs if norm(r["query"]) in train]
    if leak:
        sys.exit(f"[stress] дословно из train: {[(r['qid'], r['query']) for r in leak]}")
    print(f"[stress] утечки нет: 0 совпадений с train ({len(train)}) и gold ({len(gold_texts)})")


def main():
    recs, gold = build()
    check(recs, gold)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = {}
    for r in recs:
        by[r["cluster"]] = by.get(r["cluster"], 0) + 1
    print(f"[stress] {OUT.relative_to(ROOT)}: {len(recs)} запросов")
    for c, n in by.items():
        print(f"  {c:18s} {n:3d}")
    for r in recs:
        w = (r.get("checks") or {}).get("where")
        if w:
            print(f"  {r['qid']} {r['query'][:40]:40s} → {w['name']}: {len(w['points'])} точек")


if __name__ == "__main__":
    main()
