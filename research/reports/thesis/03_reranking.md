# 3. Реранкинг и дообучение

## 3.1 Нужен ли реранкер (EXP-003)
```bash
python -m tools.experiments compare EXP-003 --baseline EXP-003:retriever --metrics ndcg@10,recall@10,recall@100
```

## 3.2 Абляция источников негативов (EXP-024 — главный результат; EXP-023)
```bash
python -m tools.experiments compare EXP-024 --baseline EXP-024:frozen \
    --metrics success@1,mrr@10,map@10,precision@10,ndcg_bin@10,ndcg_graded@10
```
- Обучение арок — EXP-010 (рецепт, SHA моделей), данные — EXP-009.
- Значимость: у EXP-024 нет оценок по запросам → перезапустить 07 по протоколу (`per_query`) и дать Мак-Немара
  для success@1 и бутстрап для MAP. _Без этого «+4 запроса из 67» — не результат._

## 3.3 Эффект документа (EXP-025)
```bash
python -m tools.experiments compare EXP-024 EXP-023 --baseline EXP-024:frozen --metrics success@1,map@10,precision@10
```
_compare пометит несопоставимость постановки (doc: prod ↔ raw) — это и есть предмет раздела._

## Вывод раздела
_заполнить: что даёт дообучение на документе прода; что нужно для честного ответа (train = eval = прод)._
