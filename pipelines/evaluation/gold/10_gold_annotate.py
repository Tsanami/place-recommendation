# -*- coding: utf-8 -*-
"""
10_gold_annotate.py — терминальная разметка gold-набора.

Логика:
  1. Читает запросы (gold_queries.jsonl) и мультирежимный пул (gold_pool.jsonl).
  2. Детерминированно (seed) выбирает блайнд-квоту запросов, стратифицированно.
  3. Порядок разметки: сначала блайнд-запросы (pre-labels СКРЫТЫ), потом остальные
     (pre-labels судьи показаны как черновик). Пары внутри запроса перемешаны (seed),
     ранг/режим/скор разметчику НЕ показываются.
  4. Каждая оценка немедленно пишется в gold_labels.jsonl (resume при перезапуске).
  5. По команде `stats` / по завершении: каппа Коэна (судья vs человек) общая,
     по блайнд- и подсказанной частям, доля несогласия, матрица несогласия.

Форматы входа (jsonl, по строке на запись):
  gold_queries.jsonl : {"qid": "g001", "query": "текст", "strata": "broad|narrow|corner"}
  gold_pool.jsonl    : {"qid": "g001", "pid": 123, ... служебные поля игнорируются ...}
  --meta             : places_metadata.csv — человек видит ДОКУМЕНТ ДЛЯ СУДЬИ этого места
                       (src/place_search/documents/place_cards), ровно тот текст, что видит LLM-судья → κ чистая
  judge_cache.jsonl  : {"q": "g001", "pid": 123, "g": 2}   # формат кэша 08_llm_judge.py

Выход:
  gold_labels.jsonl  : {"qid", "pid", "label", "prelabel_shown", "blind", "ts"}

Клавиши: 0/1/2/3 — оценка; ? — критерии шкалы; k — карточка ещё раз;
         s — отложить пару в конец очереди; stats — статистика; q — выход (с resume).
"""

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from place_search.core.paths import REPO_ROOT


# ---------------------- параметры по умолчанию ----------------------
SEED = 42                 # блайнд-квота и перемешивание пар — детерминированы
BLIND_FRACTION = 0.20     # доля запросов в блайнд-квоте (стратифицированно)
CRITERIA_FILE = str(REPO_ROOT / "configs/evaluation/gold_criteria.md")  # файл с критериями шкалы (показывается по '?')

CRITERIA_FALLBACK = """
Шкала (зафиксируй свою версию в gold_criteria.md ДО разметки!):
  3 — именно то, что просили; пошёл бы сюда
  2 — подходит, но с оговоркой (не все условия / хуже по духу)
  1 — по касательной: категория та, суть запроса не выполнена
  0 — нерелевантно
Оцениваем ТОЛЬКО по тексту карточки. Своё знание города не привлекать.
"""


# ---------------------- I/O ----------------------
def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                sys.exit(f"Ошибка JSON в {path}, строка {i}: {e}")
    return out


def append_jsonl(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


# ---------------------- блайнд-квота ----------------------
def pick_blind(queries, fraction, seed, blind_file):
    """Стратифицированный детерминированный выбор блайнд-запросов.
    Список сохраняется в файл при первом запуске и далее читается оттуда,
    чтобы квота не поехала при изменении списка запросов."""
    p = Path(blind_file)
    if p.exists():
        blind = set(json.loads(p.read_text(encoding="utf-8")))
        return blind
    rng = random.Random(seed)
    by_strata = defaultdict(list)
    for q in queries:
        by_strata[q.get("strata", "unknown")].append(q["qid"])
    blind = set()
    for strata, qids in sorted(by_strata.items()):
        qids = sorted(qids)
        rng.shuffle(qids)
        n = max(1, round(len(qids) * fraction))
        blind.update(qids[:n])
    p.write_text(json.dumps(sorted(blind), ensure_ascii=False, indent=1),
                 encoding="utf-8")
    print(f"[i] Блайнд-квота выбрана и сохранена в {blind_file}: "
          f"{len(blind)} запросов из {len(queries)}")
    return blind


# ---------------------- показ карточки ----------------------
def render_card(query, brief, prelabel, progress):
    """brief — документ для судьи (src/place_search/documents/place_cards): человек видит ровно то, что LLM-судья."""
    lines = []
    lines.append("=" * 72)
    lines.append(f"[{progress}]  ЗАПРОС: {query}")
    lines.append("-" * 72)
    lines.append(str(brief).strip() or "— (нет данных о месте)")
    if prelabel is not None:
        lines.append("-" * 72)
        lines.append(f"Черновик судьи: {prelabel}   (можешь не соглашаться)")
    lines.append("-" * 72)
    lines.append("Оценка 0-3 | ? критерии | k карточка | s отложить | stats | q выход")
    return "\n".join(lines)


# ---------------------- каппа ----------------------
def cohen_kappa(pairs):
    """pairs: список (судья, человек). Возвращает (каппа, точное совпадение, n)."""
    n = len(pairs)
    if n == 0:
        return None, None, 0
    agree = sum(a == b for a, b in pairs)
    po = agree / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe = sum(ca[g] * cb[g] for g in range(4)) / n ** 2
    kappa = (po - pe) / (1 - pe) if pe < 1 else None
    return kappa, po, n


def print_stats(labels, judge):
    """labels: {(qid,pid): rec}; judge: {(qid,pid): g}"""
    print("\n" + "=" * 72)
    print("СТАТИСТИКА")
    done = list(labels.values())
    print(f"Размечено пар: {len(done)}; "
          f"распределение меток: {dict(Counter(r['label'] for r in done))}")
    for part, flag in [("БЛАЙНД", True), ("С ПОДСКАЗКОЙ", False)]:
        pairs = [(judge[(r['qid'], r['pid'])], r["label"])
                 for r in done
                 if r["blind"] == flag and (r["qid"], r["pid"]) in judge]
        kappa, po, n = cohen_kappa(pairs)
        if n == 0:
            print(f"{part}: нет пар с оценкой судьи (для блайнда судью гонят ПОСЛЕ разметки)")
            continue
        dis = 1 - po
        print(f"{part}: n={n}, каппа={kappa:.3f}, точное совпадение={po:.1%}, "
              f"несогласие={dis:.1%}")
        mat = Counter(pairs)
        print("  матрица (судья → человек):")
        print("        чел:0   1   2   3")
        for gj in range(4):
            print(f"  суд:{gj} ", [mat.get((gj, gh), 0) for gh in range(4)])
    both = [(judge[k], v["label"]) for k, v in labels.items() if k in judge]
    kappa, po, n = cohen_kappa(both)
    if n:
        print(f"ИТОГО (обе части): n={n}, каппа={kappa:.3f}, совпадение={po:.1%}")
        if kappa is not None and kappa < 0.6:
            print("  [!] каппа < 0.6 — судье в абсолюте пока не верить")
    print("=" * 72 + "\n")


# ---------------------- main ----------------------
def main():
    ap = argparse.ArgumentParser(description="Ручная разметка gold-набора")
    ap.add_argument("--queries", default=str(REPO_ROOT / "data/gold/gold_set/gold_queries.jsonl"))
    ap.add_argument("--pool", default=str(REPO_ROOT / "data/gold/gold_set/legacy_pools/gold_pool.jsonl"))
    ap.add_argument("--meta", default=str(REPO_ROOT / "artifacts/indexes/jina-clip-v2/places_metadata.csv"),
                    help="метаданные мест: из них строится документ для судьи (его и видит человек)")
    ap.add_argument("--judge-cache", default=str(REPO_ROOT / "artifacts/evaluation/judge/gold/labels/llama-3.3-70b-versatile-groq.jsonl"),
                    help="кэш 08_llm_judge.py; допускается отсутствие файла")
    ap.add_argument("--out", default="gold_labels.jsonl")
    ap.add_argument("--blind-file", default="gold_blind_qids.json")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--blind-fraction", type=float, default=BLIND_FRACTION)
    ap.add_argument("--stats-only", action="store_true",
                    help="только показать статистику и выйти")
    args = ap.parse_args()

    queries = read_jsonl(args.queries)
    qtext = {q["qid"]: q["query"] for q in queries}
    pool = read_jsonl(args.pool)

    # валидация пула
    bad = [r for r in pool if r["qid"] not in qtext]
    if bad:
        sys.exit(f"[!] В пуле {len(bad)} записей с qid, которых нет в запросах "
                 f"(пример: {bad[0]['qid']}). Проверь входные файлы.")
    from place_search.documents.place_cards import PlaceCards
    cards = PlaceCards.from_csv(args.meta)
    no_meta = sum(1 for r in pool if int(r["pid"]) not in cards)
    if no_meta:
        print(f"[!] У {no_meta} записей пула нет места в метаданных — они будут пропущены")
        pool = [r for r in pool if int(r["pid"]) in cards]

    # pre-labels судьи (может не быть)
    judge = {}
    if Path(args.judge_cache).exists():
        for r in read_jsonl(args.judge_cache):
            judge[(str(r["q"]), r["pid"])] = r["g"]
        print(f"[i] Загружен кэш судьи: {len(judge)} пар")
    else:
        print(f"[i] Кэша судьи нет ({args.judge_cache}) — размечаем без pre-labels")

    # уже размеченное (resume)
    labels = {}
    if Path(args.out).exists():
        for r in read_jsonl(args.out):
            labels[(r["qid"], r["pid"])] = r  # последняя запись побеждает
        print(f"[i] Resume: уже размечено {len(labels)} пар")

    blind = pick_blind(queries, args.blind_fraction, args.seed, args.blind_file)

    if args.stats_only:
        print_stats(labels, judge)
        return

    # очередь: блайнд-запросы первыми; пары внутри запроса перемешаны
    rng = random.Random(args.seed)
    by_qid = defaultdict(list)
    for r in pool:
        by_qid[r["qid"]].append(r)
    qorder = sorted(blind & set(by_qid)) + sorted(set(by_qid) - blind)
    queue = []
    for qid in qorder:
        items = sorted(by_qid[qid], key=lambda r: r["pid"])
        rng.shuffle(items)
        queue.extend(items)
    queue = [r for r in queue if (r["qid"], r["pid"]) not in labels]

    total = len(pool)
    print(f"[i] Всего пар: {total}; осталось: {len(queue)}; "
          f"блайнд-запросов: {len(blind & set(by_qid))}")
    criteria = (Path(CRITERIA_FILE).read_text(encoding="utf-8")
                if Path(CRITERIA_FILE).exists() else CRITERIA_FALLBACK)

    i = 0
    while i < len(queue):
        rec = queue[i]
        qid, pid = rec["qid"], rec["pid"]
        is_blind = qid in blind
        prelabel = None if is_blind else judge.get((qid, pid))
        progress = f"{total - len(queue) + i + 1}/{total}" + (" БЛАЙНД" if is_blind else "")
        print("\n" + render_card(qtext[qid], cards.document(rec["pid"], "judge"), prelabel, progress))

        while True:
            ans = input("> ").strip().lower()
            if ans in ("0", "1", "2", "3"):
                append_jsonl(args.out, {
                    "qid": qid, "pid": pid, "label": int(ans),
                    "prelabel_shown": prelabel, "blind": is_blind,
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                })
                labels[(qid, pid)] = {"qid": qid, "pid": pid, "label": int(ans),
                                      "blind": is_blind}
                i += 1
                break
            elif ans == "?":
                print(criteria)
            elif ans == "k":
                print(render_card(qtext[qid], cards.document(rec["pid"], "judge"), prelabel, progress))
            elif ans == "s":
                queue.append(queue.pop(i))  # в конец очереди
                print("[i] Пара отложена в конец")
                break
            elif ans == "stats":
                print_stats(labels, judge)
            elif ans == "q":
                print(f"[i] Выход. Размечено {len(labels)}/{total}. "
                      f"Продолжение — просто перезапусти скрипт.")
                return
            else:
                print("0-3, ?, k, s, stats или q")

    print("\n[✓] Все пары размечены!")
    print_stats(labels, judge)
    print("Дальше: 1) прогнать судью на блайнд-парах и пересчитать статистику "
          "(--stats-only); 2) заморозить gold_labels.jsonl (git/HF).")


if __name__ == "__main__":
    main()
