# -*- coding: utf-8 -*-
"""Неизменяемые версии моделей (configs/models.yaml): имя ветки HF → SHA коммита.

pin("Tsanami/bge-reranker-msk-ft@v3-glm") → "Tsanami/bge-reranker-msk-ft@85b0f62f…": загрузчик берёт ровно ту
версию, на которой получены результаты, даже если ветку потом переобучат. Неизвестная модель или уже SHA —
возвращаются как есть. PLACE_SEARCH_PIN_MODELS=0 — аварийно выключить подстановку."""
import functools
import logging
import os
import re

import yaml

from place_search.core.paths import CONFIGS_DIR

log = logging.getLogger(__name__)
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def enabled():
    return os.environ.get("PLACE_SEARCH_PIN_MODELS", "1") != "0"


@functools.lru_cache(maxsize=1)
def models():
    p = CONFIGS_DIR / "models.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}


def pin(hf_id):
    """«repo[@ветка|тег]» → «repo@SHA» из configs/models.yaml; иначе — как было."""
    if not enabled() or not hf_id:
        return hf_id
    repo, _, ref = hf_id.partition("@")
    if SHA_RE.match(ref):
        return hf_id
    for m in (models().get("rerankers") or {}).values():
        if m["repo"] == repo and (m.get("ref") or "main") == (ref or "main"):
            return f"{repo}@{m['revision']}"
    log.warning("Версия модели %s не закреплена в configs/models.yaml — грузится по имени ветки", hf_id)
    return hf_id


def encoder_kwargs(model_name):
    """{revision, code_revision} для from_pretrained энкодера; {} — если не закреплён или подстановка выключена."""
    if not enabled():
        return {}
    for m in (models().get("encoders") or {}).values():
        if m["repo"] == model_name:
            kw = {"revision": m["revision"]}
            if m.get("code_revision"):
                kw["code_revision"] = m["code_revision"]
            return kw
    log.warning("Версия энкодера %s не закреплена в configs/models.yaml", model_name)
    return {}
