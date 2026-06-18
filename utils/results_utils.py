"""
Работа с результатами compare_models
=====================================
- таблица (markdown для отчёта/HF/руководителю)
- график сравнения (matplotlib, инлайн в Colab)
- накопительный журнал экспериментов (CSV, копится между запусками)

Использование:
    from results_utils import log_experiment, to_markdown, plot_comparison
    results = compare_models(df, evalset, {...})   # из eval_vlm
    print(to_markdown(results))
    plot_comparison(results)
    log_experiment(results, note="jina vs e5 vs bge, eval=300 review-as-query")
"""
import datetime
from pathlib import Path
import pandas as pd


def results_to_df(results: dict) -> pd.DataFrame:
    """{'модель': {'recall@1': .., ...}} -> DataFrame (строки=модели)."""
    return pd.DataFrame(results).T


def to_markdown(results: dict, sort_by="ndcg@10") -> str:
    """Markdown-таблица, отсортированная по метрике (для отчёта)."""
    df = results_to_df(results)
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False)
    df = df.round(4)
    # лучший в каждой колонке помечаем **жирным**
    md = df.reset_index().rename(columns={"index": "модель"})
    return md.to_markdown(index=False)


def log_experiment(results: dict, log_path="experiments_log.csv", note=""):
    """
    Добавляет результаты в накопительный журнал — чтобы не терять, что пробовал.
    Каждый конфиг = строка с датой и заметкой. Журнал растёт между сессиями.
    """
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    rows = []
    for model_name, metrics in results.items():
        row = {"datetime": ts, "model": model_name, "note": note}
        row.update(metrics)
        rows.append(row)
    new = pd.DataFrame(rows)

    if Path(log_path).exists():
        old = pd.read_csv(log_path)
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(log_path, index=False, encoding="utf-8-sig")
    print(f"✅ Записано {len(rows)} строк в {log_path} (всего: {len(new)})")
    return new


def plot_comparison(results: dict, metrics=None, figsize=(11, 5)):
    """Группированный bar-chart: метрики по X, модели — цветные столбцы."""
    import matplotlib.pyplot as plt
    import numpy as np

    df = results_to_df(results)
    if metrics is None:
        metrics = list(df.columns)
    df = df[metrics]

    models = df.index.tolist()
    x = np.arange(len(metrics))
    width = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=figsize)
    for i, m in enumerate(models):
        vals = df.loc[m].values
        bars = ax.bar(x + i*width, vals, width, label=m)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)

    ax.set_xticks(x + width*(len(models)-1)/2)
    ax.set_xticklabels(metrics, rotation=15)
    ax.set_ylabel("значение метрики")
    ax.set_title("Сравнение энкодеров (выше = лучше)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


def best_model(results: dict, by="ndcg@10") -> str:
    """Имя лучшей модели по выбранной метрике."""
    df = results_to_df(results)
    return df[by].idxmax()


# ── Самопроверка на синтетическом результате ─────────────────────
if __name__ == "__main__":
    demo = {
        "jina-clip-v2":   {"recall@1": 0.31, "recall@5": 0.58, "recall@10": 0.69, "mrr@10": 0.42, "ndcg@10": 0.48},
        "e5-large":       {"recall@1": 0.28, "recall@5": 0.55, "recall@10": 0.67, "mrr@10": 0.39, "ndcg@10": 0.45},
        "bge-m3":         {"recall@1": 0.33, "recall@5": 0.61, "recall@10": 0.72, "mrr@10": 0.45, "ndcg@10": 0.51},
    }
    print("Markdown-таблица:\n")
    print(to_markdown(demo))
    print(f"\nЛучшая модель по ndcg@10: {best_model(demo)}")