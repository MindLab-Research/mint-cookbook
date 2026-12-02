"""OTA (Online Travel Agency) domain synthesis package.

This domain generates synthetic tasks for travel planning scenarios including:
- Flight and train booking
- Hotel reservations
- Attraction tickets
- Cross-product itinerary coordination

Key differences from delivery domain:
- Sub_type uses built-in axes (CATEGORY_SPECS) instead of injection sampling
- LLM calls are hard-reject only (any failure raises and the task is skipped)
- Lighter profile enrichment (city center coordinates, no heavy POI)
- 4 feasibility rules focused on schema-level consistency

Directory structure (aligned with delivery):
- synthesis/ - blueprint.py, task.py (合成逻辑)
- quality/ - feasibility.py (质检逻辑)
- orchestrator.py - 编排入口
"""

from .orchestrator import OTASynthConfig, run_ota_synthesis
from .quality.feasibility import ota_feasibility_check
from .synthesis.blueprint import OTABlueprintSynthesisError


__all__ = [
    "OTASynthConfig",
    "run_ota_synthesis",
    "ota_feasibility_check",
    "OTABlueprintSynthesisError",
]
