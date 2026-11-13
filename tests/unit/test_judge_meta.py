# -*- coding: utf-8 -*-
"""Сайдкар <кэш>.meta.json у судей: кэш оценок копится между прогонами, но дописывать его можно только при тех же
настройках, от которых зависит смысл оценки (модель, рубрика, CoT, температура, документ). Для всех трёх бэкендов."""
import json

import pytest

from pipelines.evaluation.judge import judge_core, judge_glm_zai, judge_local_kaggle

BACKENDS = [judge_core, judge_local_kaggle, judge_glm_zai]


@pytest.mark.parametrize("mod", BACKENDS, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_cache_resume_only_with_same_judge_settings(mod, tmp_path):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text('{"query": "q", "pid": 1, "brief": "b"}\n', encoding="utf-8")
    (tmp_path / "tasks.jsonl.meta.json").write_text('{"doc": "judge"}', encoding="utf-8")
    out = tmp_path / "labels.jsonl"
    s1 = mod.judge_settings("llama", "рубрика", True, 0.0, 8, 3000, tasks)
    assert s1["doc"] == "judge" and s1["criteria_md5"]
    mp = mod.judge_meta_start(out, s1, tasks, 1)
    out.write_text('{"q": "q", "pid": 1, "g": 3}\n', encoding="utf-8")          # кэш накоплен
    mod.judge_meta_finish(mp, 1)
    # тот же судья, другой chunk — можно (предупреждение), запуск дописан в историю
    mod.judge_meta_start(out, {**s1, "chunk": 15}, tasks, 1)
    assert len(json.loads(mp.read_text(encoding="utf-8"))["runs"]) == 2
    # CoT ↔ без CoT или другая рубрика — смешивать нельзя
    with pytest.raises(SystemExit, match="cot"):
        mod.judge_meta_start(out, {**s1, "cot": False}, tasks, 1)
    with pytest.raises(SystemExit, match="criteria_md5"):
        mod.judge_meta_start(out, mod.judge_settings("llama", "другая рубрика", True, 0.0, 8, 3000, tasks), tasks, 1)
    mod.judge_meta_start(out, {**s1, "cot": False}, tasks, 1, allow_mixed=True)     # осознанно — можно
