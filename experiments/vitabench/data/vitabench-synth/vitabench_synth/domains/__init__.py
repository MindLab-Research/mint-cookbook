"""Domain-specific VitaBench synthesis implementations."""

# Import domains to trigger registration
from . import delivery  # noqa: F401

try:
    from . import ota  # noqa: F401
except ImportError:
    pass  # OTA domain is optional
