"""Scoring: metric families, Observer comparisons, and run serialization."""

from inverted_qualia.scoring.comparison import (
    compare_observers,
    report_agreement,
    transfer_predictions,
)
from inverted_qualia.scoring.metrics import (
    AGREEMENT_METRICS,
    INVARIANT_METRICS,
    LABEL_AWARE_METRICS,
    score,
    summarize_scores,
)
from inverted_qualia.scoring.results import environment_info, save_run

__all__ = [
    "AGREEMENT_METRICS",
    "INVARIANT_METRICS",
    "LABEL_AWARE_METRICS",
    "compare_observers",
    "environment_info",
    "report_agreement",
    "save_run",
    "score",
    "summarize_scores",
    "transfer_predictions",
]
