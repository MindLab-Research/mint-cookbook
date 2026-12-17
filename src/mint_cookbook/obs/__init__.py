"""Observability: append-only run artifacts (``run``), the timeline (``trace``) and metrics (``metrics``).

Strictly one way: training code hands data to these modules and never reads anything back. Turning the
writer off, or swapping it, changes no datum and no optimizer step.
"""

from .metrics import TRAIN_INFER_MISMATCH_KEYS, compute_train_infer_mismatch
from .run import OutputExistsError, RunWriter, metric_line, redact, scrub
from .trace import Tracer, TraceRecorder, export_chrome_trace, load_chrome_trace

__all__ = ["OutputExistsError", "RunWriter", "TRAIN_INFER_MISMATCH_KEYS", "TraceRecorder", "Tracer",
           "compute_train_infer_mismatch", "export_chrome_trace", "load_chrome_trace", "metric_line",
           "redact", "scrub"]
