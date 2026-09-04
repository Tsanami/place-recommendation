# -*- coding: utf-8 -*-
"""
annotate_calib.py — СЛЕПАЯ разметка калибровочного якоря (адаптация 10_gold_annotate.py).

Отличия от 10_gold_annotate (критичны для валидности κ):
  • Показываем ТОЛЬКО {query, карточка}. НЕ показываем: ранг, режим, скор, метку llama, СТРАТУ.
    (метка/страта физически лежат в отдельном key-файле, сюда не подаются.)
  • Порядок пар рандомизирован (seed) — из последовательности не считывается ранг ретривера.
  • Материал карточки = ровно то, что видит LLM-судья:
      - ОБОГАЩЁННЫЙ режим (calib_200_rich.jsonl, поле brief=text_block[:1500]) — как реранкер;
      - ТОНКИЙ режим (calib_200.jsonl, только card: neuro 400 + 2 отзыва) — старый.
    Чтобы κ была ЧИСТОЙ, человек и судья должны видеть ОДНО. Пересуживаем на обогащённой карточке
    → размечать надо тоже обогащённую (calib_200_rich.jsonl → human_labels_rich.jsonl).
  • В начале — критерии из gold_criteria.md (та же инструкция, что у LLM).
  • Инкрементальная запись + resume: перезапуск продолжает с непройденных.

Вход:   data/calib_200.jsonl {qid,pid,query,card}  ИЛИ  data/calib_200_rich.jsonl (+brief)
Выход:  data/human_labels.jsonl {qid, pid, label, ts}   (по строке на пару, сразу на диск)

Обогащённая переразметка (для чистой κ после пересуда на богатой карточке):
    python scripts/annotate_calib.py --in data/calib_200_rich.jsonl --out data/human_labels_rich.jsonl

Клавиши: 0/1/2/3 — оценка; ? — критерии; k — карточка ещё раз; s — отложить в конец;
         stats — сколько сделано; q — выход (resume при перезапуске).

Офлайн: без API/GPU. Язык — русский.
"""
import argparse, json, random, sys, time
from collections import Counter
from pathlib import Path

# ---------------------- параметры (шапка) ----------------------
IN_FILE   = "data/calib_200.jsonl"
OUT_FILE  = "data/human_labels.jsonl"
SEED      = 42                       # порядок предъявления пар
CRITERIA_FILE = "gold_criteria.md"
MAX_REVIEWS_SHOWN = 2                # карточка уже усечена до 2 отзывов при отборе
REVIEW_CHARS = 200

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


def render_card(query, card, progress, brief=None):
    """БЕЗ pre-label, БЕЗ страты, БЕЗ ранга/режима/скора.
    Если задан brief (text_block[:1500] из calib_200_rich.jsonl) — показываем ЕГО:
    это РОВНО то, что видит и LLM-судья, и реранкер (обогащённая карточка). Иначе —
    тонкие поля из card (старый режим calib_200.jsonl: neuro + 2 отзыва)."""
    lines = ["=" * 72, f"[{progress}]  ЗАПРОС: {query}", "-" * 72]
    if brief:
        lines.append("КАРТОЧКА (как видит модель):")
        lines.append(str(brief).strip())
    else:
        lines.append(f"Название:   {card.get('title', '—') or '—'}")
        cats = card.get("categories") or []
        if isinstance(cats, str):
            cats = [cats]
        lines.append(f"Категории:  {', '.join(cats) if cats else '—'}")
        ns = (card.get("neurosummary") or "").strip()
        lines.append(f"Описание:   {ns if ns else '— (нет neurosummary)'}")
        reviews = card.get("reviews") or []
        if reviews:
            lines.append("Отзывы:")
            for r in reviews[:MAX_REVIEWS_SHOWN]:
                r = " ".join(str(r).split())
                if len(r) > REVIEW_CHARS:
                    r = r[:REVIEW_CHARS] + "…"
                lines.append(f"  • {r}")
        else:
            lines.append("Отзывы:     — (нет отзывов)")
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
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()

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
        print("\n" + render_card(rec["query"], rec.get("card") or {}, progress, rec.get("brief")))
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
                print(render_card(rec["query"], rec.get("card") or {}, progress, rec.get("brief")))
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
    print("Дальше: python scripts/calc_calib_kappa.py")


if __name__ == "__main__":
    main()
