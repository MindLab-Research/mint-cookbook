"""Observability: append-only run artifacts (``run``), opt-in multi-backend sinks (``sinks``), the timeline
(``trace``) and metrics (``metrics``).

Strictly one way: training code hands data to these modules and never reads anything back. Turning the
writer off, or swapping it, changes no datum and no optimizer step.
"""

from .metrics import TRAIN_INFER_MISMATCH_KEYS, compute_train_infer_mismatch
from .run import (
    OutputExistsError,
    RunWriter,
    is_secret_key,
    metric_line,
    redact,
    redact_argv,
    redact_text,
    scrub,
)
from .sinks import ObsSink, TensorBoardSink, WandbSink
from .trace import Tracer, TraceRecorder, export_chrome_trace, load_chrome_trace

__all__ = [
    "ObsSink",
    "OutputExistsError",
    "RunWriter",
    "TRAIN_INFER_MISMATCH_KEYS",
    "TensorBoardSink",
    "TraceRecorder",
    "Tracer",
    "WandbSink",
    "compute_train_infer_mismatch",
    "export_chrome_trace",
    "is_secret_key",
    "load_chrome_trace",
    "metric_line",
    "redact",
    "redact_argv",
    "redact_text",
    "scrub",
]
