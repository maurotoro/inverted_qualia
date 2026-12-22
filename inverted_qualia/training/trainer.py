"""Training: give an Observer its naming models, scikit-style.

The Trainer owns the split -- a pure function of the stimuli and the seed, so
every Observer trained with the same seed holds the same test stimuli,
however different their experienced coordinates are -- and fits one fresh
Categorizer per Color space on the Observer's own spectrum: (own coordinates
of the train stimuli) → (the fixed, shared Color-family labels).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from inverted_qualia.color_spaces import SPACE_COLUMNS
from inverted_qualia.observers import Observer
from inverted_qualia.scoring.metrics import AGREEMENT_METRICS, score


def split_qualia(
    qualia: pd.DataFrame,
    prototypes: pd.DataFrame,
    seed: int | None = None,
    test_n: int = 25,
    train_frac: float = 0.9,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a Qualia space into train, test and eval frames.

    Pure function of the stimuli and the seed: two Observers whose Qualia
    spaces hold the same stimuli split identically for the same seed,
    however different their experienced coordinates are. The split is
    stratified by Color family; the Prototypes always join the train frame.

    Args:
        qualia: the Qualia space of one Observer.
        prototypes: the descriptive Prototypes (one row per Color family).
        seed: the split seed; None keeps the split random.
        test_n: test stimuli per Color family.
        train_frac: fraction of the remaining labeled stimuli used for train.

    Returns:
        The train, test and eval_set frames.
    """
    df_qualia = qualia.loc[~qualia.index.isin(prototypes.index), :]
    test = df_qualia.groupby("color_family").sample(n=test_n, random_state=seed)
    train = (
        df_qualia.loc[~df_qualia.index.isin(test.index), :]
        .query("~color_family.isnull()")
        .groupby("color_family")
        .sample(frac=train_frac, random_state=seed)
    )
    train = pd.concat([train, prototypes])
    eval_set = df_qualia.loc[
        ~df_qualia.index.isin(np.concatenate([train.index, test.index])), :
    ]
    return train, test, eval_set


def subsample_train(
    train: pd.DataFrame,
    prototypes: pd.DataFrame,
    train_size: int,
    seed: int | None = None,
) -> pd.DataFrame:
    """Stratified-subsample a train frame; the Prototypes are always kept."""
    body = train.loc[~train.index.isin(prototypes.index)]
    if len(body) <= train_size:
        return train
    sampled = body.groupby("color_family").sample(
        frac=train_size / len(body), random_state=seed,
    )
    return pd.concat([sampled, prototypes])


class Trainer:
    """Split an Observer's Qualia space and fit its naming models.

    Scikit-style lifecycle: ``Trainer(observer, split_seed).fit()``. A fresh
    Categorizer -- spawned from the Observer's template -- is fitted per
    Color space on the train stimuli of that space, against the fixed shared
    Color-family labels; the fitted models are stored on ``observer.naming``.
    """

    def __init__(self, observer: Observer, split_seed: int | None = None, train_size: int = 0) -> None:
        """
        Args:
            observer: the Observer to train, in place.
            split_seed: the split seed; Observers trained with the same seed
                and dataset hold the same test stimuli.
            train_size: stratified subsample of the train frame (0 keeps it
                full); useful for the satfaces dataset.
        """
        self.observer = observer
        self.split_seed = split_seed
        self.train_size = train_size

    def split(self) -> "Trainer":
        """Split the Qualia space and record the seed on the Observer."""
        train, test, eval_set = split_qualia(
            self.observer.qualia, self.observer.prototypes, seed=self.split_seed,
        )
        if self.train_size:
            train = subsample_train(
                train, self.observer.prototypes, self.train_size, seed=self.split_seed,
            )
        self.observer.train, self.observer.test, self.observer.eval_set = train, test, eval_set
        self.observer.split_seed = self.split_seed
        return self

    def fit(self) -> "Trainer":
        """Fit one fresh Categorizer per Color space on the Observer's own spectrum."""
        if self.observer.test is None:
            self.split()
        for space, cols in SPACE_COLUMNS.items():
            categorizer = self.observer.categorizer.spawn()
            categorizer.fit(
                self.observer.train.loc[:, cols].values,
                self.observer.train["color_family"].values,
            )
            self.observer.naming[space] = categorizer
        return self

    def predict(self, space: str) -> pd.Series:
        """Name the test stimuli with the naming model of one Color space."""
        predictions = self.observer.naming[space].predict(
            self.observer.test.loc[:, SPACE_COLUMNS[space]].values
        )
        return pd.Series(predictions, index=self.observer.test.index)

    def score(self, metrics=AGREEMENT_METRICS) -> dict[str, dict[str, float]]:
        """Score the naming of the test stimuli, per Color space and metric."""
        return {
            space: {
                metric: score(
                    self.observer.test["color_family"].values,
                    self.predict(space).values,
                    metric,
                )
                for metric in metrics
            }
            for space in SPACE_COLUMNS
        }


def train_observer(
    observer: Observer,
    split_seed: int | None = None,
    train_size: int = 0,
) -> Observer:
    """Split and fit an Observer in one call; return the trained Observer."""
    Trainer(observer, split_seed=split_seed, train_size=train_size).split().fit()
    return observer
