"""Comparisons between trained Observers: the undetectability tests.

All functions require trained Observers (see :mod:`inverted_qualia.training`)
and return plain dicts, ready for :func:`inverted_qualia.scoring.results.save_run`.
All naming happens in the perception space (CIELAB).
"""

from __future__ import annotations

import pandas as pd

from inverted_qualia.color_spaces import PERCEPTION_SPACE, SPACE_COLUMNS
from inverted_qualia.observers import Observer
from inverted_qualia.scoring.metrics import AGREEMENT_METRICS, score


def report_agreement(observers: list[Observer]) -> dict:
    """R2a -- behavioral agreement: same stimuli, same words?

    Every Observer names the shared test stimuli with its own learned naming
    model, and every ordered pair of label vectors is scored with
    AGREEMENT_METRICS: the pair "A|B" scores B's naming against A's as
    reference.

    Observers must be built on the same dataset with the same split seed --
    otherwise they are naming different stimuli -- and with distinct names.

    Returns:
        {"A|B": {metric: score}}.
    """
    namings: dict[str, pd.Series] = {}
    for observer in observers:
        if observer.name in namings:
            raise ValueError(
                f"Duplicate Observer name {observer.name!r}; build distinct Observers."
            )
        namings[observer.name] = observer.name_colors()
    agreement: dict[str, dict[str, float]] = {}
    for a_name in namings:
        for b_name in namings:
            if a_name == b_name:
                continue
            a_labels = namings[a_name]
            b_labels = namings[b_name]
            agreement[f"{a_name}|{b_name}"] = {
                metric: score(a_labels.values, b_labels.values, metric)
                for metric in AGREEMENT_METRICS
            }
    return agreement


def transfer_predictions(source: Observer, target: Observer) -> dict:
    """R2b -- representational transfer: the source's naming model on the target's experience.

    The source's fitted naming model is applied to the target's
    perception-space coordinates of the same test stimuli, and the readout is
    scored against the stimuli's true Color families.

    Both Observers must be trained, built on the same dataset, and share the
    split seed, so they hold the same test stimuli.

    Returns:
        {metric: score}.
    """
    if source.split_seed is None or source.split_seed != target.split_seed:
        raise ValueError(
            "transfer_predictions requires both Observers to share a split seed."
        )
    if not source.test.index.equals(target.test.index):
        raise ValueError(
            "Both Observers must hold the same test stimuli "
            "(same dataset and split seed)."
        )
    predictions = source.naming.predict(
        target.test.loc[:, SPACE_COLUMNS[PERCEPTION_SPACE]].values
    )
    y_true = target.test["color_family"].values
    return {metric: score(y_true, predictions, metric) for metric in AGREEMENT_METRICS}


def compare_observers(observers: list[Observer], metrics=AGREEMENT_METRICS) -> dict:
    """Self-performance of every trained Observer, per metric."""
    results = {}
    for observer in observers:
        y_true = observer.test["color_family"].values
        y_pred = observer.name_colors().values
        results[observer.name] = {metric: score(y_true, y_pred, metric) for metric in metrics}
    return results
