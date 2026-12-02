"""Delivery-domain synthetic task generation implementation.

The CLI (`cli/run_synth.py`) dispatches by ``--domain`` directly to
``run_delivery_synthesis``; this package exposes the orchestrator entrypoint
and config.
"""

from __future__ import annotations

from .orchestrator import DeliverySynthConfig, run_delivery_synthesis


__all__ = ["DeliverySynthConfig", "run_delivery_synthesis"]
