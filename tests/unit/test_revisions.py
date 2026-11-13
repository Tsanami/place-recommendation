# -*- coding: utf-8 -*-
"""Неизменяемые версии моделей: имя ветки HF → SHA коммита из configs/models.yaml (place_search.core.revisions)."""
import re

from place_search.core import revisions
from place_search.service import rerankers

SHA = re.compile(r"^[0-9a-f]{40}$")


def test_every_ui_reranker_is_pinned():
    for label, hf_id in rerankers.RERANKERS_UI.items():
        repo, _, sha = revisions.pin(hf_id).partition("@")
        assert repo == hf_id.partition("@")[0] and SHA.match(sha), (label, hf_id)


def test_ablation_arms_and_encoder_pinned():
    for arm in ("v1", "v2-bm25gold", "v2-glm", "v2-qwen", "v3-glm", "v3-qwen"):
        assert SHA.match(revisions.pin(f"Tsanami/bge-reranker-msk-ft@{arm}").partition("@")[2]), arm
    kw = revisions.encoder_kwargs("jinaai/jina-clip-v2")
    assert SHA.match(kw["revision"]) and SHA.match(kw["code_revision"])


def test_sha_and_unknown_pass_through(monkeypatch):
    sha = "f" * 40
    assert revisions.pin(f"org/x@{sha}") == f"org/x@{sha}"
    assert revisions.pin("org/unknown@branch") == "org/unknown@branch"
    monkeypatch.setenv("PLACE_SEARCH_PIN_MODELS", "0")
    assert revisions.pin("Tsanami/bge-reranker-msk-ft@v3-glm") == "Tsanami/bge-reranker-msk-ft@v3-glm"
    assert revisions.encoder_kwargs("jinaai/jina-clip-v2") == {}
