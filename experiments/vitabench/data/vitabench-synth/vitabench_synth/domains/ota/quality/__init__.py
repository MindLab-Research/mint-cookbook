"""Quality checks for OTA domain."""

from .feasibility import ota_feasibility_check
from .history import build_ota_history

__all__ = ["ota_feasibility_check", "build_ota_history"]
