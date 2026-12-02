"""Synthesis subpackage for OTA domain."""

from .blueprint import CATEGORY_SPECS, OTABlueprintSynthesisError, get_category_spec
from .task import (
    build_ota_task_with_phrasing,
    design_ota_blueprint_with_phrasing,
)

__all__ = [
    "CATEGORY_SPECS",
    "OTABlueprintSynthesisError",
    "get_category_spec",
    "build_ota_task_with_phrasing",
    "design_ota_blueprint_with_phrasing",
]
