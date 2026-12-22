"""Categorizers: the learned naming models of an Observer.

One Categorizer per Color space: a supervised mapping from the experienced
coordinates of the train stimuli to their fixed, shared Color-family labels.
The interface is scikit-style (``fit(X, y)`` / ``predict(X)``); the
``deterministic`` class attribute says whether repeated trainings on the same
data produce identical models (LDA) or a distribution over them (the MLP and
the k-means variant).

``KMeansCategorizer`` is the clustering-era mechanism kept for comparison:
unsupervised clusters with the labels attached afterwards by majority vote
within each cluster -- the prototype anchoring of the old design, reduced to
its data-driven core.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class Categorizer:
    """Interface for the naming model of one Color space."""

    deterministic: bool = False

    def spawn(self) -> "Categorizer":
        """Return a fresh, unfitted Categorizer with this one's configuration."""
        raise NotImplementedError

    def fit(self, X, y) -> None:
        """Learn the mapping from coordinates to Color-family labels."""
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        """Return the Color-family label of each row of X."""
        raise NotImplementedError


class LDACategorizer(Categorizer):
    """Linear decision regions per Color family.

    Linear categorizers are exactly equivariant under affine Inversions of
    their coordinate space: the LDA learned on inverted data is the reflected
    plain LDA, so affine Inversions are undetectable to it within the inverted
    space itself. Deterministic: repeated trainings on the same data give
    identical models.
    """

    deterministic = True

    def __init__(self) -> None:
        self.model = LinearDiscriminantAnalysis()

    def spawn(self) -> "LDACategorizer":
        return LDACategorizer()

    def fit(self, X, y) -> None:
        self.model.fit(X, y)

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)


class MLPCategorizer(Categorizer):
    """A small neural network over standardized coordinates.

    Nonlinear decision regions: enough capacity to compensate for nonlinear
    Inversions, which is what makes categorizer capacity an experimental
    variable. Stochastic by default (``random_state=None``), so repeated
    trainings trace a Consistency distribution.
    """

    deterministic = False

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        max_iter: int = 400,
        random_state: int | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.random_state = random_state
        self.model = Pipeline([
            ("scale", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=hidden_layer_sizes,
                max_iter=max_iter,
                random_state=random_state,
            )),
        ])

    def spawn(self) -> "MLPCategorizer":
        return MLPCategorizer(self.hidden_layer_sizes, self.max_iter, self.random_state)

    def fit(self, X, y) -> None:
        self.model.fit(X, y)

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)


class KMeansCategorizer(Categorizer):
    """The clustering variant: unsupervised clusters, labels attached afterwards.

    Kept for comparison with the supervised categorizers (docs/adr/0002): the
    cluster boundaries are learned without the labels, and every cluster is
    then anchored to the majority Color family of its train members.
    """

    deterministic = False

    def __init__(self, n_clusters: int | None = None, n_init: int = 30) -> None:
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.model = None
        self.label_map: dict[int, str] = {}

    def spawn(self) -> "KMeansCategorizer":
        return KMeansCategorizer(self.n_clusters, self.n_init)

    def fit(self, X, y) -> None:
        y = np.asarray(y, dtype=object)
        k = self.n_clusters if self.n_clusters is not None else len(np.unique(y))
        self.model = KMeans(n_clusters=k, n_init=self.n_init)
        self.model.fit(X)
        assignments = self.model.predict(X)
        fallback = Counter(y).most_common(1)[0][0]
        self.label_map = {}
        for cluster in range(k):
            members = y[assignments == cluster]
            self.label_map[cluster] = (
                Counter(members).most_common(1)[0][0] if members.size else fallback
            )

    def predict(self, X) -> np.ndarray:
        clusters = self.model.predict(X)
        return np.array([self.label_map[cluster] for cluster in clusters], dtype=object)
