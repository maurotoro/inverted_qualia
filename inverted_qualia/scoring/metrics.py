"""Scoring: the two metric families and the run summaries.

The two families answer different questions (experiments/live-runs.md):

- ``INVARIANT_METRICS``: is the subject internally consistent? (the metrics
  are invariant under any relabeling of the predictions)
- ``LABEL_AWARE_METRICS``: does the subject name colors like we do?

A subject can look consistent under one family and mismatched under the
other; that contrast is itself a result.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import sklearn.metrics as sk_metrics

INVARIANT_METRICS = ("v_measure_score", "adjusted_rand_score")
LABEL_AWARE_METRICS = ("f1_score", "accuracy_score")
AGREEMENT_METRICS = INVARIANT_METRICS + LABEL_AWARE_METRICS


def score(y_true, y_pred, metric: str) -> float:
    """Apply one sklearn metric; f1 defaults to the weighted average."""
    fn = getattr(sk_metrics, metric)
    kwargs = {"average": "weighted"} if metric == "f1_score" else {}
    return float(fn(y_true, y_pred, **kwargs))


def summarize_scores(scores: dict, bootstrap: int = 2000, rng_seed: int = 0) -> dict:
    """Mirror the score structure, replacing lists of numbers with summaries.

    Numbers pass through unchanged; every list (or array) of numbers becomes
    ``{n, mean, std, ci95}``, where ``ci95`` is a percentile bootstrap
    confidence interval. The summary has the same nesting as ``scores``, so
    any run shape is summarized uniformly.
    """
    rng = np.random.default_rng(rng_seed)
    return _summarize(scores, bootstrap, rng)


def _summarize(node: Any, bootstrap: int, rng: np.random.Generator) -> Any:
    if isinstance(node, dict):
        return {key: _summarize(value, bootstrap, rng) for key, value in node.items()}
    if isinstance(node, (list, tuple, np.ndarray)):
        arr = np.asarray(node, dtype=float)
        if arr.size == 0:
            return {"n": 0, "mean": None, "std": None, "ci95": None}
        summary = {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        }
        if bootstrap and arr.size > 1:
            index = rng.integers(0, arr.size, size=(bootstrap, arr.size))
            means = arr[index].mean(axis=1)
            lo, hi = np.percentile(means, [2.5, 97.5])
            summary["ci95"] = [float(lo), float(hi)]
        else:
            summary["ci95"] = [summary["mean"], summary["mean"]]
        return summary
    if isinstance(node, np.generic):
        return node.item()
    return node
