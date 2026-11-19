---
trigger: always_on
description: Enforce running all Python tools and installs strictly inside .venv
---

# Venv-Only Rule

- Execute every Python invocation (`python`, `pytest`, `ruff`, `lint-imports`, `sim`) exclusively through `/Users/muadhsambul/.gemini/antigravity/scratch/cuas-sim/.venv/bin/...`.
- Never use system `python`, system `python3`, or global `pip`.
- Install or update dependencies strictly via `uv pip install --python /Users/muadhsambul/.gemini/antigravity/scratch/cuas-sim/.venv/bin/python ...`.
