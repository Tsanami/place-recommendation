"""Учёт экспериментов: реестр (research/experiment_registry.csv), шаблон папки, manifest и CLI.

    python -m tools.experiments create   --name hybrid-rrf --category retrieval
    python -m tools.experiments run      --id EXP-028 [--allow-dirty] [-- команда]
    python -m tools.experiments finalize --id EXP-028
    python -m tools.experiments validate --id EXP-028 | --all  [--restore-check]
    python -m tools.experiments compare  EXP-023 EXP-024 --baseline EXP-024:frozen
    python -m tools.experiments list

Протокол — docs/methodology/experimental_protocol.md."""
