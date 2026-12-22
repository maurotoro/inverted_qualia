"""Serialize experiment runs into ``results/`` as JSON.

The writers back ``experiments/live-runs.md``: one JSON file per run holding
the run config, the full score arrays, a summary (mean, std, bootstrap 95%
CI) and the environment (package versions, git commit). The dashboard reads
these files directly (experiments/live-runs.md, section 7).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

_LIBS = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scikit-image",
    "matplotlib",
    "joblib",
    "tqdm",
)


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _git_commit() -> str | None:
    """The short hash of the current git commit, when the repo is reachable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def environment_info() -> dict[str, Any]:
    """Collect the environment of a run: versions, platform, commit, timestamp."""
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "inverted_qualia": _package_version("inverted-qualia"),
        "git_commit": _git_commit(),
        "libs": {name: _package_version(name) for name in _LIBS},
    }


def summarize_scores(scores: dict, bootstrap: int = 2000, rng_seed: int = 0) -> dict:
    """Mirror the score structure, replacing lists of numbers with summaries.

    Numbers pass through unchanged; every list (or array) of numbers becomes
    ``{n, mean, std, ci95}``, where ``ci95`` is a percentile bootstrap
    confidence interval. The summary has the same nesting as ``scores``, so
    any run shape -- R1 score arrays, R2a agreement matrices, R2b transfer
    tables -- is summarized uniformly.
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


def save_run(
    results_dir: Path | str,
    run_id: str,
    config: dict,
    scores: dict,
    name: str | None = None,
    bootstrap: int = 2000,
) -> Path:
    """Write one experiment run to ``results_dir`` as JSON.

    Args:
        results_dir: destination folder, created if missing.
        run_id: the run family, e.g. "R1" or "R2a" (experiments/live-runs.md).
        config: the run configuration (dataset, inversion, label_policy,
            discriminator, split_seed, n_iter, ...).
        scores: the scores; dicts nest freely, lists of numbers are
            summarized, numbers pass through.
        name: file slug; the file is ``{run_id}__{name}.json``, or
            ``{run_id}__{timestamp}`` when name is None.
        bootstrap: resamples for the confidence interval.

    Returns:
        The path of the written file.
    """
    payload = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config,
        "environment": environment_info(),
        "scores": scores,
        "summary": summarize_scores(scores, bootstrap=bootstrap),
    }
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    slug = name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = results_dir / f"{run_id}__{slug}.json"
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    os.replace(tmp, path)
    return path
