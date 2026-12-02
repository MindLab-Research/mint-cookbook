"""Instore domain synthesis package.

This domain generates synthetic tasks for in-store service scenarios including:
- Comprehensive services (到综): fitness, beauty, classes, activities
- Dining services (到餐): restaurants, cafes
- Reservation + purchase dual ledger
- Cancel / modify reservation flows
- Partial / full unpaid intent

Key differences from delivery / OTA:
- Sub_type uses built-in axes (CATEGORY_SPECS) instead of independent injection sampling
- LLM calls are hard-reject only (any failure raises and the task is skipped)
- Shops are anchored on real Gaode POIs (shop_name + address + lng/lat) and
  product catalogs are LLM-generated, mirroring the reference benchmark's
  shop world (real chains/landmarks, not LLM-fabricated names)
- 5 feasibility rules: reservation time window, inventory closure, state closure,
  shop mode consistency, time causality

Directory structure (aligned with delivery / OTA):
- synthesis/ - blueprint.py, shop_generator.py, task.py (合成逻辑)
- quality/ - feasibility.py (质检逻辑)
- orchestrator.py - 编排入口
"""

from __future__ import annotations

from .orchestrator import InstoreSynthConfig, run_instore_synthesis
from .quality.feasibility import check_instore_feasibility
from .synthesis.blueprint import InstoreBlueprintSynthesisError


__all__ = [
    "InstoreSynthConfig",
    "run_instore_synthesis",
    "check_instore_feasibility",
    "InstoreBlueprintSynthesisError",
]
