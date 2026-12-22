"""An Observer discriminates colors within its Qualia space.

An :class:`Observer` clusters the colors it experiences -- its Qualia space,
see ``GLOSSARY.md`` -- in each supported Color space (rgb, hsv, cie), and
anchors every cluster to a Color family through the Prototypes. An optional
Inversion transforms the Qualia space before clustering, modeling
inverted-qualia scenarios; a Discriminator swaps the clustering algorithm.

Domain language (Observer, Qualia space, Color family, Prototype, Inversion)
is defined in ``GLOSSARY.md``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, TextIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn.cluster as clst
import sklearn.manifold as skmanif
import sklearn.metrics as metrics
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment as linear_assignment
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, pairwise_distances_argmin
from tqdm.auto import tqdm

from inverted_qualia.color_spaces import (
    get_df_qualia,
    inv_hue,
    inv_sat,
    inv_val,
    rand_hue,
    scramble_qualia,
    scramble_within_family,
)


class Discriminator:
    """Interface for the algorithm an Observer uses to discriminate colors.

    Perception as discrimination: the Observer partitions the colors of its
    Qualia space into clusters. ``fit`` learns the partition; ``predict``
    must return cluster indices for new colors that are consistent with the
    partition learned by ``fit``.
    """

    def fit(self, X) -> None:
        """Learn the partition of the colors in X."""
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        """Return the cluster index of each color in X, consistent with fit."""
        raise NotImplementedError


class KMeansDiscriminator(Discriminator):
    """Discriminate colors with k-means clustering."""

    def __init__(self, n_clusters: int, n_init: int = 30) -> None:
        self.n_clusters = n_clusters
        self.model = clst.KMeans(n_clusters=n_clusters, n_init=n_init)

    def fit(self, X) -> None:
        self.model.fit(X)

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)


class DBSCANDiscriminator(Discriminator):
    """Discriminate colors with DBSCAN.

    Transductive: ``predict`` refits on the given data, so its cluster
    indices are only consistent with ``fit`` when both see the same colors.
    The Observer raises a ValueError when such a Discriminator cannot name
    new colors consistently.
    """

    def __init__(self, eps: float, min_samples: int) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self.model = clst.DBSCAN(eps=eps, min_samples=min_samples)

    def fit(self, X) -> None:
        self.model.fit(X)

    def predict(self, X) -> np.ndarray:
        return self.model.fit_predict(X)


class AgglomerativeDiscriminator(Discriminator):
    """Discriminate colors with agglomerative clustering.

    Transductive: ``predict`` refits on the given data, so its cluster
    indices are only consistent with ``fit`` when both see the same colors.
    The Observer raises a ValueError when such a Discriminator cannot name
    new colors consistently.
    """

    def __init__(self, n_clusters: int) -> None:
        self.n_clusters = n_clusters
        self.model = clst.AgglomerativeClustering(n_clusters=n_clusters)

    def fit(self, X) -> None:
        self.model.fit(X)

    def predict(self, X) -> np.ndarray:
        return self.model.fit_predict(X)


class Observer:
    """An agent that discriminates colors into Color families and can name new colors.

    One Observer has exactly one Qualia space: the colors of ``file`` as it
    experiences them, i.e. after ``inversion`` transformed them. It learns
    one clustering per Color space (rgb, hsv, cie), anchors every cluster to
    a Color family through the Prototypes, and scores how well the anchored
    clusters name held-out colors.
    """

    # Column groups of the Qualia space, one per Color space
    _labels = [[y for y in x] for x in ["rgb", "hsv", "cie"]]

    def __init__(
        self,
        file: TextIO | Path | str,
        inversion: Callable | None = None,
        discriminator: Discriminator | None = None,
        label_policy: str = "relearned",
        split_seed: int | None = None,
        alias: str | None = None,
    ) -> None:
        """
        Args:
            file: file with the color data (rgb.txt or satfaces.txt format).
            inversion: an Inversion of the Qualia space; any callable taking
                and returning a DataFrame. Defaults to no inversion.
            discriminator: the clustering algorithm to discriminate with.
                Defaults to k-means with as many clusters as Prototypes.
            label_policy: how the Observer anchors its clusters to Color
                families. "relearned" (default) derives the Prototypes from
                the Observer's own experienced colors: naming learned on top
                of the Inversion -- the possibly-undetectable branch.
                "fixed" keeps the plain Prototypes: the Observer inherits our
                naming and reports the family its inverted experience
                resembles -- the detectable branch. The scrambling control
                (scramble_qualia) always keeps the plain Prototypes.
            split_seed: seed for the train/test/eval split. Observers built
                with the same seed and dataset share their test stimuli,
                which is what the cross-prediction experiment requires
                (experiments/live-runs.md). None keeps the split random.
            alias: display name overriding the derived one; lets a second
                plain Observer enter an agreement matrix as its own entry
                (the behavioral noise floor).
        """
        if inversion is not None and not callable(inversion):
            raise TypeError(
                f"The inversion must be callable, got {type(inversion).__name__}."
            )
        if label_policy not in {"relearned", "fixed"}:
            raise ValueError(
                f"The label policy must be 'relearned' or 'fixed', got {label_policy!r}."
            )
        self.inversion = inversion
        self.inv_name = getattr(inversion, "__name__", None) if inversion else None
        self.discriminator = discriminator
        self.label_policy = label_policy
        self.split_seed = split_seed
        self.alias = alias
        self.qualia, self.prototypes = self.set_qualia(file, inversion)
        self.set_classification_frames()

    @property
    def name(self) -> str:
        """Identify the Observer by its Inversion, Discriminator and label policy."""
        if self.alias:
            return self.alias
        base = self.inv_name or "plain"
        if self.discriminator is not None:
            base = f"{base}:{type(self.discriminator).__name__}"
        if self.label_policy == "fixed":
            base = f"{base}:fixed"
        return base

    @property
    def rgb(self) -> pd.DataFrame:
        """The RGB coordinates of the Qualia space."""
        return self.qualia.loc[:, self._labels[0]]

    @property
    def hsv(self) -> pd.DataFrame:
        """The HSV coordinates of the Qualia space."""
        return self.qualia.loc[:, self._labels[1]]

    @property
    def cie(self) -> pd.DataFrame:
        """The CIELAB coordinates of the Qualia space."""
        return self.qualia.loc[:, self._labels[2]]

    def set_qualia(
        self,
        file: TextIO | Path | str,
        inversion: Callable | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load the Qualia space, apply the Inversion, and set the Prototypes.

        The Prototypes follow the label policy: "relearned" derives them from
        the Observer's own experienced colors, after the Inversion; "fixed"
        keeps the plain Prototypes, derived before the Inversion. The
        scrambling control demands the plain Prototypes regardless (ADR-0001).

        Args:
            file: file with the color data.
            inversion: an Inversion of the Qualia space.

        Returns:
            The Qualia space and the Prototypes, one per Color family.

        Raises:
            ValueError: If the file format is not recognized.
        """
        if not isinstance(file, Path):
            file = Path(file)
        df_qualia = get_df_qualia(file)
        anchor_plain = (
            self.label_policy == "fixed"
            or getattr(inversion, "anchor_with_plain_prototypes", False)
        )
        if not anchor_plain and inversion is not None:
            df_qualia = inversion(df_qualia)
        df_prototype = self._derive_prototypes(file, df_qualia)
        if anchor_plain and inversion is not None:
            df_qualia = inversion(df_qualia)
        return df_qualia, df_prototype

    def _derive_prototypes(
        self,
        file: Path,
        df_qualia: pd.DataFrame,
    ) -> pd.DataFrame:
        """Derive the Prototypes, one per Color family.

        For the rgb dataset the Prototype of a family is the color named
        after it; for the satfaces dataset it is the median of the family's
        colors.
        """
        if "rgb" in file.name:
            return df_qualia.loc[df_qualia.loc[:, "color_family"].dropna().unique(), :]
        if "satfaces" in file.name:
            cols = [l for ls in self._labels for l in ls] + ["color_family"]
            df_prototype = (
                df_qualia.loc[:, cols].groupby("color_family").median()
            )
            # groupby drops the key from the columns; restore it so the
            # Prototype rows carry their Color family when they join train
            df_prototype["color_family"] = df_prototype.index
            return df_prototype
        raise ValueError("Is not possible to set a Prototype DataFrame.")

    def set_classification_frames(self) -> None:
        """Split the Qualia space into train, test and eval_set frames.

        The Prototypes always join the train frame: they anchor the clusters.
        The split depends only on the stimuli and their Color families -- not
        on the experienced values -- so Observers built with the same
        ``split_seed`` hold the same test stimuli, however different their
        Qualia spaces are.
        """
        df_prototype = self.prototypes
        df_qualia = self.qualia
        df_qualia = df_qualia.loc[~df_qualia.index.isin(df_prototype.index), :]
        df_test = df_qualia.groupby("color_family").sample(
            n=25, random_state=self.split_seed,
        )
        df_train = (
            df_qualia.loc[~df_qualia.index.isin(df_test.index), :]
            .query("~color_family.isnull()")
            .groupby("color_family")
            .sample(frac=.90, random_state=self.split_seed)
        )
        df_train = pd.concat([df_train, df_prototype])
        df_eval = df_qualia.loc[
            ~df_qualia.index.isin(np.concatenate([df_train.index, df_test.index])), :
        ]
        self.train = df_train
        self.test = df_test
        self.eval_set = df_eval

    def plot_qualia_3d(self, subsamp: int = 300) -> tuple[plt.Figure, np.ndarray]:
        """Plot a sample of the Qualia space in 3D, one panel per Color space."""
        labels = self._labels
        df_qualia = self.qualia.dropna(subset="color_family").sample(n=subsamp)
        df_rgb = df_qualia.loc[:, ["r", "g", "b"]]
        axlabs = ["xlabel", "ylabel", "zlabel"]
        fig, axs = plt.subplots(
            nrows=1,
            ncols=3,
            figsize=[16, 5],
            subplot_kw=dict(projection="3d"),
        )
        for ax, lab in zip(axs.ravel(), labels):
            df = df_qualia.loc[:, lab]
            ax.scatter3D(*df.values.T, c=df_rgb.values, edgecolors=df_rgb.values)
            _ = ax.set(
                **{
                    x: r"$\bf{" + f"{l.upper()}" + "}$"
                    for x, l in zip(axlabs, lab)
                })
        return fig, axs

    def plot_qualia_2d(self) -> tuple[plt.Figure, np.ndarray]:
        """Plot the Qualia space in 2D PCA projections, one panel per Color space."""
        df_qualia = self.qualia.dropna(subset="color_family")
        labels = self._labels
        df_rgb = df_qualia.loc[:, ["r", "g", "b"]]
        fig, axs = plt.subplots(ncols=3, nrows=1, figsize=[16, 5])
        for lab, ax in zip(labels, axs.ravel()):
            df = df_qualia.loc[:, lab]
            pca = PCA(n_components=2)
            dim_red = pca.fit_transform(df.values)
            ax.scatter(*dim_red.T, c=df_rgb.values,
                       edgecolors=df_qualia.loc[:, "color_family"].values)
        return fig, axs.ravel()

    def manifold_cluster(self, show: bool = False) -> None:
        """Learn a 2D Isomap manifold per Color space and cluster on it.

        Sets the ``manifolds``, ``clustering`` and ``clust_labels`` attributes,
        one entry per Color space keyed by ``"rgb"``, ``"hsv"`` and ``"cie"``.
        """
        labels = self._labels
        if show:
            fig, axs = plt.subplots(nrows=2, ncols=3, figsize=[16, 5])
        manifolds, clustering, clust_labels = dict(), dict(), dict()
        for label in labels:
            df_qualia = self.qualia.dropna(subset="color_family").loc[:, label]
            df_qualia_l = self.qualia.dropna(
                subset="color_family").loc[:, "color_family"]
            df_prototypes = (
                pd.concat([df_qualia, df_qualia_l], axis=1)
                .groupby("color_family")
                .median()
            )
            manif_ = skmanif.Isomap(n_neighbors=25, n_components=2, metric="euclidean")
            learn_s = manif_.fit_transform(df_qualia.values)
            proto_manif = manif_.transform(df_prototypes.values)
            clust_ = clst.KMeans(
                n_clusters=df_prototypes.shape[0],
                n_init=30,
            )
            preds = clust_.fit_predict(learn_s)
            pred_labels = df_qualia_l.unique()[preds]
            idx_2_ids = self.map_clst_to_labels(
                df_qualia_l.values, pred_labels,
                df_prototypes.index.values,
                ret_labels=0,
            )
            manifolds["".join(label)] = manif_
            clustering["".join(label)] = clust_
            clust_labels["".join(label)] = df_prototypes.iloc[idx_2_ids, :].index.values.tolist()
            if show:
                ax = axs[0, list(map("".join, labels)).index("".join(label))]
                c = self.qualia.loc[df_qualia.index, ["r", "g", "b"]].values
                edgecolors = [
                    f"xkcd:{c}" for c in self.qualia.loc[df_qualia.index, "color_family"].values
                ]
                _ = ax.scatter(*learn_s[:, :2].T, c=c, edgecolors=edgecolors)
        if show:
            plt.close(fig)
        self.manifolds = manifolds
        self.clustering = clustering
        self.clust_labels = clust_labels

    def show_samples(self) -> None:
        """Plot the clustered colors on the learned manifolds."""
        labels = self._labels
        fig, axs = plt.subplots(nrows=2, ncols=3, figsize=[16, 5])
        for label, ax in zip(labels, axs.ravel()):
            df_qualia = self.qualia.dropna(subset="color_family").loc[:, label]
            c = self.qualia.loc[df_qualia.index, ["r", "g", "b"]].values
            learn_s = self.manifolds["".join(label)].embedding_
            edgecolors = [
                f"xkcd:{c}" for c in self.qualia.loc[df_qualia.index, "color_family"].values
            ]
            _ = ax.scatter(*learn_s[:, :2].T, c=c, edgecolors=edgecolors)
        plt.close(fig)

    @staticmethod
    def map_clst_to_labels(true_labels, pred_labels, names, ret_labels=False):
        """Match predicted cluster indices to family names via a cost matrix."""
        cm = metrics.confusion_matrix(true_labels, pred_labels)
        cm = (-cm + np.max(cm))
        indexes = linear_assignment(cm)[1]
        if ret_labels:
            return [names[x] for x in indexes]
        return indexes

    def _fit_on_train(self, label: list[str]) -> tuple[Callable, np.ndarray]:
        """Fit the naming model on the train split of one Color space.

        Returns a predictor mapping coordinate arrays to cluster indices,
        consistent with the fit, and one center per cluster. With the default
        k-means the centers are the fitted cluster centers; with an injected
        Discriminator they are recovered as the mean of the train colors
        assigned to each cluster.
        """
        train = self.train.loc[:, label]
        if self.discriminator is not None:
            self.discriminator.fit(train.values)
            train_clusters = self.discriminator.predict(train.values)
            known = np.unique(train_clusters)
            centers = np.vstack([
                train.values[train_clusters == cluster].mean(axis=0)
                for cluster in known
            ])

            def predict(X: np.ndarray) -> np.ndarray:
                preds = self.discriminator.predict(X)
                if not np.isin(np.unique(preds), known).all():
                    raise ValueError(
                        "The Discriminator produced cluster indices that it "
                        "did not produce on the train colors; transductive "
                        "discriminators (DBSCAN, Agglomerative) cannot name "
                        "new colors consistently."
                    )
                return preds

            return predict, centers
        clust = clst.KMeans(
            n_clusters=self.prototypes.shape[0],
            n_init=self.prototypes.shape[0],
        )
        clust.fit(train.values)
        return clust.predict, clust.cluster_centers_

    def _discriminate(self, label: list[str]) -> tuple[pd.Index, np.ndarray]:
        """Discriminate the test colors of one Color space.

        Every cluster is anchored to a Color family through the Prototypes:
        the family of the nearest Prototype to the cluster center.

        Returns:
            The anchored family labels, in cluster order, and the predicted
            cluster index of every test color.
        """
        predict, centers = self._fit_on_train(label)
        prototypes = self.prototypes.loc[:, label]
        idx_2_ids = pairwise_distances_argmin(centers, prototypes.values)
        clust_labels = prototypes.iloc[idx_2_ids].index
        predictions = predict(self.test.loc[:, label].values)
        return clust_labels, predictions

    def name_colors(self) -> dict[str, pd.Series]:
        """Name the test stimuli with the Observer's own learned policy.

        Returns:
            One Series of predicted Color families per Color space, keyed by
            "rgb", "hsv" and "cie", indexed by the test stimuli. Observers
            built with the same split_seed name the same stimuli, so their
            Series compare row by row.
        """
        names = {}
        for label in self._labels:
            clust_labels, predictions = self._discriminate(label)
            names["".join(label)] = pd.Series(
                clust_labels[predictions].values,
                index=self.test.index,
            )
        return names

    def cluster_perception(
        self,
        show: bool = False,
        score_metric: str = "v_measure_score",
    ) -> list[float]:
        """Discriminate each Color space and score the naming of held-out colors.

        Every cluster is anchored to a Color family through the Prototypes:
        the family of the nearest Prototype to the cluster center. With an
        injected Discriminator the centers are recovered as the mean of the
        train colors assigned to each cluster.

        Args:
            show: plot the train, test and eval_set projections per space.
            score_metric: any sklearn.metrics scorer; scored between the true
                Color families and the anchored cluster labels.

        Returns:
            One score per Color space, in rgb, hsv, cie order.
        """
        kwargs_metric = dict(average="weighted") if score_metric == "f1_score" else dict()
        acc_metric = getattr(metrics, score_metric)
        scores = []
        for label in self._labels:
            clust_labels, predictions = self._discriminate(label)
            test_l = self.test.loc[:, "color_family"]
            score = acc_metric(
                test_l.values,
                clust_labels[predictions].values,
                **kwargs_metric,
            )
            scores.append(score)
            if show:
                train = self.train.loc[:, label]
                train_l = self.train.loc[:, "color_family"]
                test = self.test.loc[:, label]
                eval_df = self.eval_set.dropna().loc[:, label]
                eval_l = self.eval_set.dropna().loc[:, "color_family"]
                fig, axs = plt.subplots(3, 1)
                _ = fig.suptitle("".join(label))
                pca = PCA(n_components=2)
                dim_red = pca.fit_transform(train)
                _ = axs[0].scatter(*dim_red.T, c=train_l)
                _ = axs[0].set_title("train")
                _ = axs[1].scatter(*pca.transform(test).T,
                                   c=clust_labels[predictions])
                _ = axs[1].set_title("test")
                _ = axs[2].scatter(*pca.transform(eval_df).T, c=eval_l)
                _ = axs[2].set_title("eval")
                plt.close(fig)
        return scores

    def plot_2d_prototypes(self) -> tuple[plt.Figure, np.ndarray]:
        """Plot one swatch per Prototype, titled by its Color family."""
        ncols = int(np.ceil(np.sqrt(self.prototypes.shape[0])))
        nrows = int(np.floor(np.sqrt(self.prototypes.shape[0])))
        fig, axs = plt.subplots(ncols=ncols, nrows=nrows)
        df_rgbs = self.prototypes.loc[:, ["r", "g", "b"]]
        for ax, (c_n, df) in zip(axs.ravel(), df_rgbs.iterrows()):
            ax.set_facecolor(df.values)
            ax.set_title(c_n)
            ax.set(xticks=[], yticks=[])
        return fig, axs.ravel()

    def test_classification(
        self,
        score_metric: str = "v_measure_score",
        n_iter: int = 10,
        n_jobs: int = -1,
    ) -> list[list[float]]:
        """Repeat the discrimination ``n_iter`` times and return all scores.

        The repetition measures the Consistency of the Observer: how much
        its clusterings agree across runs of the same task.

        Args:
            score_metric: any sklearn.metrics scorer.
            n_iter: number of repetitions.
            n_jobs: joblib workers; large frames are pickled per worker, so
                lower this when memory pressure appears.
        """
        return Parallel(n_jobs=n_jobs)(
            delayed(self.cluster_perception)(score_metric=score_metric)
            for _ in tqdm(range(n_iter))
        )


def compare_observers(
    observers: list[Observer],
    score_metric: str = "v_measure_score",
    n_iter: int = 10,
) -> dict[str, float]:
    """Score every Observer and return the mean score per Observer name."""
    results = {}
    for observer in observers:
        scores = observer.test_classification(score_metric=score_metric, n_iter=n_iter)
        results[observer.name] = float(np.mean(scores))
    return results


# Metrics for comparing Observers, in the two families of experiments/live-runs.md:
# permutation-invariant (is the subject internally consistent?) and label-aware
# (does the subject name colors like we do?).
AGREEMENT_METRICS = (
    "v_measure_score",
    "adjusted_rand_score",
    "f1_score",
    "accuracy_score",
)


def report_agreement(
    observers: list[Observer],
) -> dict[str, dict[str, dict[str, float]]]:
    """Score how much the Observers agree on the naming of the same stimuli.

    The behavioral undetectability test (R2a in experiments/live-runs.md):
    every Observer names the shared test stimuli with its own learned policy
    (see Observer.name_colors), and every ordered pair of label vectors is
    scored with AGREEMENT_METRICS. The pair "A|B" scores B's naming against
    A's as reference.

    Observers must be built on the same dataset with the same split_seed --
    otherwise they are naming different stimuli -- and with distinct names.

    Returns:
        {space: {"A|B": {metric: score}}}.
    """
    namings: dict[str, dict[str, pd.Series]] = {}
    for observer in observers:
        if observer.name in namings:
            raise ValueError(
                f"Duplicate Observer name {observer.name!r}; build distinct Observers."
            )
        namings[observer.name] = observer.name_colors()
    agreement: dict[str, dict[str, dict[str, float]]] = {}
    for label in Observer._labels:
        space = "".join(label)
        per_pair: dict[str, dict[str, float]] = {}
        for a_name in namings:
            for b_name in namings:
                if a_name == b_name:
                    continue
                a_labels = namings[a_name][space]
                b_labels = namings[b_name][space]
                scores = {}
                for metric in AGREEMENT_METRICS:
                    fn = getattr(metrics, metric)
                    kwargs = dict(average="weighted") if metric == "f1_score" else {}
                    scores[metric] = float(fn(a_labels.values, b_labels.values, **kwargs))
                per_pair[f"{a_name}|{b_name}"] = scores
        agreement[space] = per_pair
    return agreement


def transfer_predictions(
    source: Observer,
    target: Observer,
) -> dict[str, dict[str, float]]:
    """Apply the source Observer's learned naming to the target's experience.

    The representational undetectability test (R2b in experiments/live-runs.md):
    the source's naming model is fitted on its own train split of each Color
    space, applied to the target's coordinates of the same test stimuli, and
    the readout is scored against the stimuli's true Color families with
    AGREEMENT_METRICS.

    Both Observers must be built on the same dataset with the same
    split_seed, so they hold the same test stimuli.

    Returns:
        {space: {metric: score}}.
    """
    if source.split_seed is None or source.split_seed != target.split_seed:
        raise ValueError(
            "transfer_predictions requires both Observers to share a split_seed."
        )
    if not source.test.index.equals(target.test.index):
        raise ValueError(
            "Both Observers must hold the same test stimuli "
            "(same dataset and split_seed)."
        )
    transfer: dict[str, dict[str, float]] = {}
    for label in source._labels:
        predict, centers = source._fit_on_train(label)
        prototypes = source.prototypes.loc[:, label]
        idx_2_ids = pairwise_distances_argmin(centers, prototypes.values)
        clust_labels = prototypes.iloc[idx_2_ids].index
        predictions = predict(target.test.loc[:, label].values)
        test_l = target.test.loc[:, "color_family"]
        scores = {}
        for metric in AGREEMENT_METRICS:
            fn = getattr(metrics, metric)
            kwargs = dict(average="weighted") if metric == "f1_score" else {}
            scores[metric] = float(fn(test_l.values, clust_labels[predictions].values, **kwargs))
        transfer["".join(label)] = scores
    return transfer


if __name__ == "__main__":
    file_color = Path("assets/rgb.txt")
    observer = Observer(file_color)
    observer_ih = Observer(file_color, inversion=inv_hue)
    score_metric = "f1_score"
    print("plain:", observer.cluster_perception(score_metric=score_metric))
    print("inv_hue:", observer_ih.cluster_perception(score_metric=score_metric))
