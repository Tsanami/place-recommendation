# 2. Ретрив

## 2.1 Выбор энкодера (EXP-001)
```bash
python -m tools.experiments compare EXP-001 --baseline EXP-001:e5-large --metrics ndcg@10,recall@10,mrr@10
```
_Оговорка: «отзыв как запрос» протекает (EXP-002) — интерпретировать только относительный порядок._

## 2.2 Вклад веток и слияние RRF (EXP-002, EXP-006)
```bash
python -m tools.experiments compare EXP-002 --baseline EXP-002:text --metrics ndcg@10,recall@100
```
- Свип RRF: `metrics.json` EXP-006 (min / max / база recall@100, лучшая конфигурация). Вывод: веса RRF — не рычаг.

## 2.3 Дообучение энкодера (EXP-005)
_Отрицательный результат без чисел (веса утеряны) — упомянуть как ограничение, не как результат._

## Вывод раздела
_заполнить_
