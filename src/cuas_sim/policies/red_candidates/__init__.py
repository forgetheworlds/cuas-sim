"""Writable Red candidate policies for AI red-teaming (SPEC §6.4).

Every module in this package is imported on package import so ``@register_policy`` decorators
run; the strategy agent may add new modules here without touching read-only kernel code.
"""

import importlib
import pkgutil

for _m in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_m.name}")
