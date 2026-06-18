"""
log_to_json.py — превращает строку log_text (печать обучения) в файлы
logs/history_<name>.json в ТОМ ЖЕ формате, что пишет save_run_log для ELSA.
После этого графики и итоговая таблица собираются из logs/*.json без regex-костылей.
"""
import os, re, json

# ВАЖНО: VRAM в печатном логе нет — берём из твоей FINAL COMPARISON TABLE.
# Если каких-то нет, поставь None (тогда столбец VRAM для них просто пропустится).
VRAM_MB = {
    "softmax": 184.9,
    "linear":  221.1,
    "mhla":    499.8,
    "zeros":   2765.7,
}

LOG_DIR = "logs"

# регэкспы под формат строк лога
RE_HEAD  = re.compile(r"Training with:\s*(\w+)")
RE_EPOCH = re.compile(
    r"Epoch\s+(\d+)/\d+\s*\|\s*Time:\s*([\d.]+)s\s*\|\s*"
    r"Train Loss:\s*([\d.]+)\s*\|\s*Val Loss:\s*([\d.]+)\s*\|\s*"
    r"Val F1:\s*([\d.]+)\s*\|\s*Val UAR:\s*([\d.]+)"
)
RE_TEST  = re.compile(r"Emo mF1:\s*([\d.]+)\s*\|\s*Emo UAR:\s*([\d.]+)")


def parse_log(log_text):
    """Разбираем лог -> dict {name: record}."""
    runs = {}
    cur = None
    for line in log_text.splitlines():
        h = RE_HEAD.search(line)
        if h:
            cur = h.group(1)
            runs[cur] = {"epoch": [], "epoch_time": [], "train_loss": [],
                         "val_loss": [], "val_f1": [], "val_uar": [],
                         "test_f1": None, "test_uar": None}
            continue
        if cur is None:
            continue
        e = RE_EPOCH.search(line)
        if e:
            ep, t, tr, vl, f1, uar = e.groups()
            r = runs[cur]
            r["epoch"].append(int(ep))
            r["epoch_time"].append(float(t))
            r["train_loss"].append(float(tr))
            r["val_loss"].append(float(vl))
            r["val_f1"].append(float(f1))
            r["val_uar"].append(float(uar))
            continue
        tm = RE_TEST.search(line)
        if tm:
            runs[cur]["test_f1"] = float(tm.group(1))
            runs[cur]["test_uar"] = float(tm.group(2))
    return runs


def to_record(name, r):
    """Собираем JSON-запись в формате save_run_log."""
    return {
        "attn_type": name,
        "history": {
            "epoch":      r["epoch"],
            "train_loss": r["train_loss"],
            "val_loss":   r["val_loss"],
            "val_f1":     r["val_f1"],
            "val_uar":    r["val_uar"],
            "epoch_time": r["epoch_time"],
        },
        "test": {
            "f1":   r["test_f1"],
            "uar":  r["test_uar"],
            "loss": None,   # в печатном логе нет
            "acc":  None,
        },
        "summary": {
            "Best Val F1":   max(r["val_f1"]),
            "Best Val UAR":  max(r["val_uar"]),
            "Min Val Loss":  min(r["val_loss"]),
            "Avg Time (s)":  sum(r["epoch_time"]) / len(r["epoch_time"]),
            "Peak VRAM (MB)": VRAM_MB.get(name),  # None если неизвестно
        },
    }


def convert(log_text, log_dir=LOG_DIR):
    os.makedirs(log_dir, exist_ok=True)
    runs = parse_log(log_text)
    for name, r in runs.items():
        if not r["epoch"]:
            print(f"  ⚠ {name}: эпохи не распознаны, пропуск")
            continue
        rec = to_record(name, r)
        path = os.path.join(log_dir, f"history_{name}.json")
        with open(path, "w") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        s = rec["summary"]
        print(f"  ✓ {name:<8} эпох={len(r['epoch'])}  "
              f"BestF1={s['Best Val F1']:.4f}  "
              f"VRAM={s['Peak VRAM (MB)']}  -> {path}")
    return runs


if __name__ == "__main__":
    import sys
    # для теста читаем log_text из файла, переданного аргументом
    text = open(sys.argv[1]).read() if len(sys.argv) > 1 else ""
    convert(text)
