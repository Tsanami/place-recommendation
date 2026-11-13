# -*- coding: utf-8 -*-
"""
annotate_calib.py — СЛЕПАЯ разметка калибровочного якоря (адаптация 10_gold_annotate.py).

Отличия от 10_gold_annotate (критичны для валидности κ):
  • Показываем ТОЛЬКО {query, карточка}. НЕ показываем: ранг, режим, скор, метку llama, СТРАТУ.
    (метка/страта физически лежат в отдельном key-файле, сюда не подаются.)
  • Порядок пар рандомизирован (seed) — из последовательности не считывается ранг ретривера.
  • Материал = ДОКУМЕНТ ДЛЯ СУДЬИ (src/place_search/documents/place_cards) — ровно то, что видит LLM-судья:
      - поле brief из файла (calib_200_rich.jsonl, select_calib_pairs.py) показываем как есть;
      - нет brief (старый calib_200.jsonl) → документ для судьи строится по pid из --meta.
    Чтобы κ была ЧИСТОЙ, человек и судья должны видеть ОДНО (CONTEXT.md: «документ для судьи»).
  • В начале — критерии из gold_criteria.md (та же инструкция, что у LLM).
  • Инкрементальная запись + resume: перезапуск продолжает с непройденных.

Вход:   data/gold/calibration/calib_200_rich.jsonl {qid,pid,query,brief}  (или любой {qid,pid,query} + --meta)
Выход:  data/gold/calibration/human_labels.jsonl {qid, pid, label, ts}   (по строке на пару, сразу на диск)

Обогащённая переразметка (для чистой κ после пересуда на богатой карточке):
    python pipelines/evaluation/calibration/annotate_calib.py --in data/gold/calibration/calib_200_rich.jsonl --out data/gold/calibration/human_labels_rich.jsonl

Клавиши: 0/1/2/3 — оценка; ? — критерии; k — карточка ещё раз; s — отложить в конец;
         stats — сколько сделано; q — выход (resume при перезапуске).

Офлайн: без API/GPU. Язык — русский.
"""
import argparse, json, random, sys, time
from collections import Counter
from pathlib import Path
from place_search.core.paths import REPO_ROOT


# ---------------------- параметры (шапка) ----------------------
IN_FILE   = str(REPO_ROOT / "data/gold/calibration/calib_200.jsonl")
OUT_FILE  = str(REPO_ROOT / "data/gold/calibration/human_labels.jsonl")
SEED      = 42                       # порядок предъявления пар
CRITERIA_FILE = str(REPO_ROOT / "configs/evaluation/gold_criteria.md")
META_FILE = str(REPO_ROOT / "artifacts/indexes/jina-clip-v2/places_metadata.csv")   # для пар без brief (документ по pid)

CRITERIA_FALLBACK = """
Шкала 0-3 (см. gold_criteria.md):
  3 — именно то, что просили; пошёл бы сюда
  2 — подходит с оговоркой
  1 — по касательной: категория та, суть запроса не выполнена
  0 — нерелевантно
Оцениваем ТОЛЬКО по тексту карточки; знание города не привлекать.
"""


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


def render_card(query, brief, progress):
    """БЕЗ pre-label, БЕЗ страты, БЕЗ ранга/режима/скора. brief — документ для судьи:
    РОВНО то, что видит LLM-судья."""
    lines = ["=" * 72, f"[{progress}]  ЗАПРОС: {query}", "-" * 72]
    lines.append("ДОКУМЕНТ (как видит судья):")
    lines.append(str(brief).strip() or "— (нет данных о месте)")
    lines.append("-" * 72)
    lines.append("Оценка 0-3 | ? критерии | k карточка | s отложить | stats | q выход")
    return "\n".join(lines)


def print_stats(labels, total):
    done = list(labels.values())
    print("\n" + "=" * 72)
    print(f"Размечено: {len(done)}/{total}; "
          f"распределение меток: {dict(sorted(Counter(done).items()))}")
    print("=" * 72 + "\n")


def main():
    ap = argparse.ArgumentParser(description="Слепая разметка калибровочного якоря (0-3)")
    ap.add_argument("--in", dest="inp", default=IN_FILE)
    ap.add_argument("--out", default=OUT_FILE)
    ap.add_argument("--meta", default=META_FILE, help="метаданные мест — для пар без поля brief")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()

    cards = None                                 # PlaceCards — лениво, только если у пары нет brief
    def brief_of(rec):
        nonlocal cards
        if rec.get("brief"):
            return rec["brief"]
        if cards is None:
            from place_search.documents.place_cards import PlaceCards
            cards = PlaceCards.from_csv(args.meta)
        return cards.document(rec["pid"], "judge")

    pool = read_jsonl(args.inp)
    # защита от утечки: во входном файле не должно быть метки судьи/страты
    leaked = [r for r in pool if "llm_label" in r or "stratum" in r or "g" in r]
    if leaked:
        sys.exit(f"[!] Во входном файле {args.inp} есть служебные поля (llm_label/stratum/g) — "
                 f"это якорение. Пересобери отбором select_calib_pairs.py.")

    total = len(pool)
    labels = {}
    if Path(args.out).exists():
        for r in read_jsonl(args.out):
            labels[(r["qid"], int(r["pid"]))] = int(r["label"])   # последняя запись побеждает
        print(f"[i] Resume: уже размечено {len(labels)}/{total}")

    if args.stats_only:
        print_stats(labels, total)
        return

    # порядок предъявления рандомизирован (детерминированно по seed)
    rng = random.Random(args.seed)
    order = sorted(pool, key=lambda r: (r["qid"], r["pid"]))
    rng.shuffle(order)
    queue = [r for r in order if (r["qid"], int(r["pid"])) not in labels]
    print(f"[i] Всего пар: {total}; осталось: {len(queue)}")

    criteria = (Path(CRITERIA_FILE).read_text(encoding="utf-8")
                if Path(CRITERIA_FILE).exists() else CRITERIA_FALLBACK)
    print("\n" + "─" * 72)
    print("КРИТЕРИИ РАЗМЕТКИ (та же инструкция, что у LLM-судьи):")
    print(criteria)
    print("─" * 72)
    input("Enter — начать разметку… ")

    i = 0
    while i < len(queue):
        rec = queue[i]
        qid, pid = rec["qid"], int(rec["pid"])
        progress = f"{len(labels) + 1}/{total}"
        print("\n" + render_card(rec["query"], brief_of(rec), progress))
        while True:
            ans = input("> ").strip().lower()
            if ans in ("0", "1", "2", "3"):
                append_jsonl(args.out, {"qid": qid, "pid": pid, "label": int(ans),
                                        "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
                labels[(qid, pid)] = int(ans)
                i += 1
                break
            elif ans == "?":
                print(criteria)
            elif ans == "k":
                print(render_card(rec["query"], brief_of(rec), progress))
            elif ans == "s":
                queue.append(queue.pop(i))
                print("[i] Отложено в конец")
                break
            elif ans == "stats":
                print_stats(labels, total)
            elif ans == "q":
                print(f"[i] Выход. Размечено {len(labels)}/{total}. Перезапуск продолжит с этого места.")
                return
            else:
                print("0-3, ?, k, s, stats или q")

    print("\n[✓] Все пары размечены!")
    print_stats(labels, total)
    print("Дальше: python pipelines/evaluation/calibration/calc_calib_kappa.py")


if __name__ == "__main__":
    main()
