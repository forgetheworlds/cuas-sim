---
name: venv-only
description: All Python commands execute inside the project-local .venv; never install into global Python.
alwaysApply: true
---
- Use `.venv/bin/python`, `.venv/bin/pytest`, `.venv/bin/sim`, or `uv pip install --python .venv ...`.
- Never run `pip install` / `uv pip install --system` against the system interpreter.
- New dependencies go into `pyproject.toml` first, then are installed into `.venv`.
