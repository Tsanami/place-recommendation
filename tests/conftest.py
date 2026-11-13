# -*- coding: utf-8 -*-
"""Политика пропусков тестов: пропуск допустим ТОЛЬКО по документированной причине (ALLOWED_SKIPS,
пояснения — tests/README.md). Любой другой пропуск валит прогон, а тест-снимок сервиса (сеть безопасности
рефакторинга) нельзя пропустить никогда: без fastapi/httpx/pymorphy3 он раньше молча пропускался."""
import re

import pytest

ALLOWED_SKIPS = {
    r"^dvc CLI не установлен": "архивация (dvc push/pull, восстановление в чистой копии) проверяется только при "
                               "установленном dvc: uv tool install 'dvc[ssh]'",
    r"^node не установлен": "JS-двойник метрик (apps/web/ranking_metrics.js) проверяется только через node",
}
NEVER_SKIP = ("test_service_snapshot",)
_skips = []


def _reason(report):
    lr = report.longrepr
    text = lr[2] if isinstance(lr, tuple) and len(lr) == 3 else str(lr)
    return text.removeprefix("Skipped: ")


def pytest_runtest_logreport(report):
    if report.skipped:
        _skips.append((report.nodeid, _reason(report)))


def _bad():
    return [(n, r) for n, r in _skips
            if any(x in n for x in NEVER_SKIP) or not any(re.search(p, r) for p in ALLOWED_SKIPS)]


def pytest_terminal_summary(terminalreporter):
    if _skips:
        terminalreporter.section("пропуски")
        for n, r in _skips:
            ok = (n, r) not in _bad()
            terminalreporter.write_line(f"{'разрешён' if ok else 'НЕ РАЗРЕШЁН'}: {n} — {r}")


def pytest_sessionfinish(session, exitstatus):
    if _bad() and session.exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
