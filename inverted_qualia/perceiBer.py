"""A Perceiver reads the colors, and has a qualia mapping

The subject needs to be able to cluster the colors by some algorithm and have a way
to tell something about new colors.
"""

import numpy as np
import pandas as pd
from datetime import datetime
import sklearn.cluster as clst
import sklearn.metrics as metrics
import sklearn.manifold as skmanif
import matplotlib.pyplot as plt
from typing import Union, Callable, TextIO
from sklearn import svm
from pathlib import Path
from tqdm.auto import tqdm
from scipy.optimize import linear_sum_assignment as linear_assignment
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, pairwise_distances_argmin, accuracy_score
from inverted_qualia.color_spaces import (
    get_df_qualia, inv_sat, inv_val, inv_hue, rand_hue, rand_all
)
from joblib import Parallel, delayed

class PerceiverFunction:
    """An interface for perceiver functions."""
    
    def fit(self, X):
        """Fit the perceiver function to the data."""
        raise NotImplementedError
    
    def predict(self, X):
        """Predict the clusters for the data."""
        raise NotImplementedError

class KMeansPerceiver(PerceiverFunction):
    """A perceiver function using KMeans clustering."""
    
    def __init__(self, n_clusters):
        self.n_clusters = n_clusters
        self.model = clst.KMeans(n_clusters=n_clusters, n_init=30)
    
    def fit(self, X):
        self.model.fit(X)
    
    def predict(self, X):
        return self.model.predict(X)

class DBSCANPerceiver(PerceiverFunction):
    """A perceiver function using DBSCAN clustering."""
    
    def __init__(self, eps, min_samples):
        self.eps = eps
        self.min_samples = min_samples
        self.model = clst.DBSCAN(eps=eps, min_samples=min_samples)
    
    def fit(self, X):
        self.model.fit(X)
    
    def predict(self, X):
        return self.model.fit_predict(X)

class AgglomerativePerceiver(PerceiverFunction):
    """A perceiver function using Agglomerative Clustering."""
    
    def __init__(self, n_clusters):
        self.n_clusters = n_clusters
        self.model = clst.AgglomerativeClustering(n_clusters=n_clusters)
    
    def fit(self, X):
        self.model.fit(X)
    
    def predict(self, X):
        return self.model.fit_predict(X)

class Perceiver():
    """A class that processes color data, applies inversions, and performs clustering to model and analyze color perception."""
    
    # Available inversions
    _inversions = [inv_sat, inv_val, inv_hue, rand_hue, rand_all]
    # Color space labels
    _labels = labs = [[y for y in x] for x in ['rgb', 'hsv', 'cie']]
    # classifier state
    _learned = False

    def __init__(
        self,
        file: TextIO | Path | str,
        inversion: Callable | None = None,
        perceiver_function: PerceiverFunction | None = None,
    ) -> None:
        """Initialize the Perceiver with a file containing color data, an optional inversion function, and a perceiver function.

        Args:
            file (TextIO | Path | str): The file containing color data.
            inversion (Callable | None, optional): A function to invert the color data. Defaults to None.
            perceiver_function (PerceiverFunction | None, optional): A custom perceiver function. Defaults to None.
        """
        self.inversion = inversion
        if self.inversion in self._inversions:
            self.inv_name = self.inversion.__name__
        self.qualia, self.prototypes = self.set_qualia(file, inversion)
        self.perceiver_function = perceiver_function
        self.set_classification_frames()

    @property
    def rgb(self) -> pd.DataFrame:
        """Return the RGB values of the qualia space.

        Returns:
            pd.DataFrame: The RGB values.
        """
        return self.qualia.loc[:, self._labels[0]]

    @property
    def hsv(self) -> pd.DataFrame:
        """Return the HSV values of the qualia space.

        Returns:
            pd.DataFrame: The HSV values.
        """
        return self.qualia.loc[:, self._labels[1]]

    @property
    def cie(self) -> pd.DataFrame:
        """Return the CIElab values of the qualia space.

        Returns:
            pd.DataFrame: The CIElab values.
        """
        return self.qualia.loc[:, self._labels[2]]

    def set_qualia(
        self,
        file: TextIO | Path | str,
        inversion: Callable | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Set the qualia dataframe and apply an inversion if specified.

        Args:
            file (TextIO | Path | str): The file containing color data.
            inversion (Callable | None, optional): A function to invert the color data. Defaults to None.

        Returns:
            tuple[pd.DataFrame, pd.DataFrame]: The qualia dataframe and prototypes.
        """
        if not isinstance(file, Path):
            file = Path(file)
        df_qualia = get_df_qualia(file)
        if inversion is None:
            pass
        elif inversion in self._inversions:
            df_qualia = inversion(df_qualia)
        else:
            raise NotImplementedError('The requested inversion is not implemented.')
        if "rgb" in file.name:
            df_prototype = (
                df_qualia.loc[df_qualia.loc[:, 'color_family'].dropna().unique(), :]
            )
        elif 'satfaces' in file.name:
            cols = [l for ls in self._labels for l in ls] + ['color_family']
            df_prototype = (
                df_qualia.loc[:, cols].groupby('color_family').median()
            )
        else:
            raise ValueError('is not possible to set a prototype DataFrame.')
        return df_qualia, df_prototype

    def plot_qualia_3d(self, subsamp = 300) -> tuple[plt.Figure, np.ndarray]:
        """Plot the qualia space in 3D.

        Args:
            subsamp (int, optional): The number of samples to plot. Defaults to 300.

        Returns:
            tuple[plt.Figure, np.ndarray]: The figure and axes objects.
        """
        labels = self._labels
        df_qualia = self.qualia.dropna(subset='color_family').sample(n=subsamp)
        prototypes = self.prototypes
        df_rgb = df_qualia.loc[:, ['r', 'g', 'b']]
        axlabs = ['xlabel', 'ylabel', 'zlabel']
        fig, axs = plt.subplots(
            nrows=1,
            ncols=3,
            figsize=[16, 5],
            subplot_kw=dict(projection='3d'),
        )
        for ax, lab in zip(axs.ravel(), labels):
            df = df_qualia.loc[:, lab]
            c = df_rgb.values
            edgecolors = df_rgb.values
            ax.scatter3D(*df.values.T, c=c, edgecolors=edgecolors)
            _ = ax.set(
                **{
                    x: r'$\bf{' + f'{l.upper()}' + '}$'
                    for x, l in zip(axlabs, lab)
                })
        return (fig, axs)

    def plot_qualia_2d(self) -> tuple[plt.Figure, np.ndarray]:
        """Plot the qualia space in 2D.

        Returns:
            tuple[plt.Figure, np.ndarray]: The figure and axes objects.
        """
        df_qualia = self.qualia.dropna(subset='color_family')
        labels = self._labels
        df_rgb = df_qualia.loc[:, ['r', 'g', 'b']]/255
        nrows = np.ceil(df_rgb.shape[0] / 10).astype(int)
        fig, axs = plt.subplots(ncols=3, nrows=1, figsize=[16, 5])
        for lab, ax in zip(labels, axs.ravel()):
            df = df_qualia.loc[:, lab]
            pca = PCA(n_components=2)
            c = df_rgb.values
            edgecolors = df_qualia.loc[:, 'color_family'].values
            dim_red = pca.fit_transform(df.values)
            ax.scatter(*dim_red.T, c=c, edgecolors=edgecolors)
        return fig, axs.ravel()

    def manifold_cluster(self, show: bool = False):
        """Perform manifold learning and clustering on the color data.

        Args:
            show (bool, optional): Whether to show the plots. Defaults to False.
        """
        n_colors = self.prototypes.shape[0]
        ret = []
        if show:
            fig, axs = plt.subplots(nrows=2, ncols=3, figsize=[16, 5])
        labels = self._labels
        manifolds, clustering, clust_labels = dict(), dict(), dict()
        for x, label in enumerate(labels):
            df_qualia = self.qualia.dropna(subset='color_family').loc[:, label]
            df_qualia_l = self.qualia.dropna(subset='color_family').loc[:, 'color_family']
            df_prototypes = (
                pd.concat([df_qualia, df_qualia_l],axis=1)
                .groupby('color_family')
                .median()
            )
            manif_ = skmanif.Isomap(n_neighbors=25, n_components=2, metric='euclidean')
            learn_s = manif_.fit_transform(df_qualia.values)
            proto_manif = manif_.transform(df_prototypes.values)
            clust_ = clst.KMeans(n_clusters=df_prototypes.shape[0], n_init=30)
            preds = clust_.fit_predict(learn_s)
            pred_labels = df_qualia_l.unique()[preds]
            idx_2_ids = self.map_clst_to_labels(
                df_qualia_l.values, pred_labels,
                df_prototypes.index.values,
                ret_labels=0
            )
            dm = pairwise_distances(
                clust_.cluster_centers_,
                proto_manif,
            )
            manifolds["".join(label)] = manif_
            clustering["".join(label)] = clust_
            clust_labels["".join(label)] = df_prototypes.iloc[idx_2_ids, :].index.values.tolist()
            if show:
                ax = axs[0, x]
                c = observer.qualia.loc[df_qualia.index, ['r', 'g', 'b']].values
                edgecolors = [
                    f"xkcd:{c}" for c in observer.qualia.loc[df_qualia.index,'color_family'].values
                ]
                _ = ax.scatter(*learn_s[:, :2].T, c=c, edgecolors=edgecolors)
        self.manifolds = manifolds
        self.clustering = clustering
        self.clust_labels = clust_labels

    def show_samples(self):
        """Show samples of the clustered color data."""
        manifolds = self.manifolds
        clustering = self.clustering
        clust_labels = self.clust_labels
        labels = self._labels
        fig, axs = plt.subplots(nrows=2, ncols=3, figsize=[16, 5])
        for x, label in enumerate(labels):
            ax = axs[0, x]
            df_qualia = self.qualia.dropna(subset='color_family').loc[:, label]
            c = self.qualia.loc[df_qualia.index, ['r', 'g', 'b']].values
            learn_s = manifolds[label]
            edgecolors = [
                f"xkcd:{c}" for c in self.qualia.loc[df_qualia.index,'color_family'].values
            ]
            _ = ax.scatter(*learn_s[:, :2].T, c=c, edgecolors=edgecolors)

    @staticmethod
    def map_clst_to_labels(true_labels, pred_labels, names, ret_labels=False):
        """Map predicted labels to true labels based on a confusion matrix.

        Args:
            true_labels (array-like): The true labels.
            pred_labels (array-like): The predicted labels.
            names (array-like): The names corresponding to the labels.
            ret_labels (bool, optional): Whether to return the mapped labels. Defaults to False.

        Returns:
            array-like: The mapped labels or indexes.
        """
        cm = metrics.confusion_matrix(true_labels, pred_labels)
        cm = (-cm + np.max(cm))
        indexes = linear_assignment(cm)[1]
        if ret_labels:
            ret = [names[x] for x in indexes]
        else:
            ret = indexes
        return ret

    def cluster_perception(self, show=False, score_metric="v_measure_score"):
        """Cluster the color data and evaluate the clustering performance.

        Args:
            show (bool, optional): Whether to show the plots. Defaults to False.
            score_metric (str, optional): The metric to use for evaluation. Defaults to "v_measure_score".

        Returns:
            list: The evaluation scores.
        """
        n_colors = self.prototypes.shape[0]
        if score_metric in {'f1_score'}:
            kwargs_metric = dict(average='weighted')
        else:
            kwargs_metric = dict()
        acc_metric = getattr(metrics, score_metric)
        ret = []
        for label in self._labels:
            train = self.train.loc[:, label]
            train_l = self.train.loc[:, 'color_family']
            test = self.test.loc[:, label]
            test_l = self.test.loc[:, 'color_family']
            df_eval = self.eval.dropna().loc[:, label]
            df_eval_l = self.eval.dropna().loc[:, 'color_family']
            prototypes = self.prototypes.loc[:, label]
            if self.perceiver_function is not None:
                self.perceiver_function.fit(train.values)
                predictions = self.perceiver_function.predict(test.values)
            else:
                clust = clst.KMeans(n_clusters=n_colors, n_init=n_colors)
                _ = clust.fit(train.values)
                idx_2_ids = pairwise_distances_argmin(
                    clust.cluster_centers_,
                    prototypes.values,
                )
                dm = pairwise_distances(
                    clust.cluster_centers_,
                    prototypes,
                )
                clust_labels = prototypes.iloc[idx_2_ids].index
                predictions = clust.predict(test.values)
            score = acc_metric(
                test_l.values,
                clust_labels[predictions].values,
                **kwargs_metric
                )
            ret.append(score)
            if show:
                fig, axs = plt.subplots(3, 1)
                _ = fig.suptitle("".join(label))
                pca = PCA(n_components=2)
                dim_red = pca.fit_transform(train)
                _ = axs[0].scatter(*dim_red.T, c=train_l)
                _ = axs[0].set_title('train')
                _ = axs[1].scatter(*pca.transform(test).T,
                                c=                clust_labels[predictions])
                _ = axs[1].set_title('test')
                _ = axs[2].scatter(*pca.transform(df_eval).T,
                                c=df_eval_l)
                _ = axs[2].set_title('eval')
        return ret

    def plot_2d_prototypes(self) -> list[plt.Figure, np.ndarray]:
        """Plot the 2D prototypes.

        Returns:
            list[plt.Figure, np.ndarray]: The figure and axes objects.
        """
        ncols, nrows = [
            func(np.sqrt(self.prototypes.shape[0])).astype(int)
            for func in [np.ceil, np.floor]
        ]
        fig, axs = plt.subplots(
            ncols=ncols,
            nrows=nrows,
        )
        df_rgbs = self.prototypes.loc[:, ['r', 'g', 'b']]
        for ax, (c_n, df) in zip(axs.ravel(), df_rgbs.iterrows()):
            ax.set_facecolor(df.values)
            ax.set_title(c_n)
            ax.set(xticks=[], yticks=[])
        return fig, axs.ravel()

    def set_classification_frames(self):
        """Set the dataframes for training and testing."""
        df_prototype = self.prototypes
        df_qualia = self.qualia
        df_qualia = df_qualia.loc[~df_qualia.index.isin(df_prototype.index), :]
        df_test = df_qualia.groupby('color_family').sample(n=25)
        df_train = (
            df_qualia.loc[~df_qualia.index.isin(df_test.index), :]
            .query('~color_family.isnull()')
            .groupby('color_family')
            .sample(frac=.90)
        )
        df_train = pd.concat([df_train, df_prototype])
        df_eval =  df_qualia.loc[~df_qualia.index.isin(np.concatenate([df_train.index, df_test.index])), :]
        self.train = df_train
        self.test = df_test
        self.eval = df_eval

    def test_classification(self, score_metric="v_measure_score", n_iter=10):
        """Test the classification performance over multiple iterations.

        Args:
            score_metric (str, optional): The metric to use for evaluation. Defaults to "v_measure_score".
            n_iter (int, optional): The number of iterations. Defaults to 10.

        Returns:
            list: The evaluation scores.
        """
        ret = Parallel(n_jobs=-1)(
            delayed(self.cluster_perception)(score_metric=score_metric)
            for _ in tqdm(range(n_iter))
        )
        return ret

    def compare_perceivers(self, perceivers: list['Perceiver'], score_metric="v_measure_score"):
        """Compare how different perceivers cluster the data.

        Args:
            perceivers (list[Perceiver]): A list of Perceiver objects with different perceiver functions.
            score_metric (str, optional): The metric to use for evaluation. Defaults to "v_measure_score".

        Returns:
            dict: A dictionary with perceiver names as keys and their evaluation scores as values.
        """
        results = {}
        for perceiver in perceivers:
            scores = perceiver.test_classification(score_metric=score_metric)
            avg_score = np.mean(scores)
            results[perceiver.__class__.__name__] = avg_score
        return results


def compare_qualia_spaces(observers: list[Perceiver]):
    dfs_train = [obs.train for obs in observers]
    common_ixs = observer[0]
    pass


if __name__ == "__main__":
    file_color = Path("assets/satfaces.txt")
    now = datetime.now()
    observer = Perceiver(file_color)
    obs_load = datetime.now()
    observer_ih = Perceiver(file_color, inv_hue)
    # observer_is = Perceiver(file_color, inv_sat)
    # observer_iv = Perceiver(file_color, rand_hue)
    # Some tests in scoring
    score_metric = "f1_score"
    scores = observer.test_classification(score_metric)
    scores_ih = observer_ih.test_classification(score_metric)
    # scores_is = observer_is.test_classification()
    # scores_iv = observer_iv.test_classification()

    # Compare different perceivers
    kmeans_perceiver = KMeansPerceiver(n_clusters=10)
    dbscan_perceiver = DBSCANPerceiver(eps=0.5, min_samples=5)
    agglomerative_perceiver = AgglomerativePerceiver(n_clusters=10)

    observer_kmeans = Perceiver(file_color, perceiver_function=kmeans_perceiver)
    observer_dbscan = Perceiver(file_color, perceiver_function=dbscan_perceiver)
    observer_agglomerative = Perceiver(file_color, perceiver_function=agglomerative_perceiver)

    perceivers = [observer_kmeans, observer_dbscan, observer_agglomerative]
    comparison_results = observer.compare_perceivers(perceivers, score_metric)

    print("Comparison Results:", comparison_results)
