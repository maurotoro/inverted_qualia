"""The Observer: the modelled subject of the experiment.

An Observer is a subject with one Qualia space: the colors it experiences
(the dataset frame, transformed by its Inversion when it has one), the fixed
shared labels attached to each stimulus, and -- once trained -- its learned
naming model: a Categorizer over the perception space (CIELAB). The Observer
holds state; the behavior lives in :mod:`inverted_qualia.training` (training)
and :mod:`inverted_qualia.scoring` (evaluation).

Space roles (see :mod:`inverted_qualia.color_spaces`): Inversions are
expressed on the manipulation space (HSV); the Observer's discrimination and
learning happen in the perception space (CIELAB); rgb is the datasets'
storage format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, TextIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from inverted_qualia.color_spaces import PERCEPTION_SPACE, SPACE_COLUMNS
from inverted_qualia.data import derive_prototypes, get_df_qualia
from inverted_qualia.observers.categorizers import Categorizer, LDACategorizer


class Observer:
    """The modelled subject: an agent that learns to name the colors it experiences.

    Args:
        file: file with the color data (rgb.txt or satfaces.txt format).
        inversion: an Inversion of the Qualia space; any callable taking and
            returning a DataFrame. Defaults to no inversion.
        categorizer: the naming-model template; the Trainer spawns one
            categorizer for the perception space from it. Defaults to LDA.
        alias: display name overriding the derived one; lets a second plain
            Observer enter an agreement matrix as its own entry (the
            behavioral noise floor).
    """

    def __init__(
        self,
        file: TextIO | Path | str,
        inversion: Callable | None = None,
        categorizer: Categorizer | None = None,
        alias: str | None = None,
    ) -> None:
        if inversion is not None and not callable(inversion):
            raise TypeError(
                f"The inversion must be callable, got {type(inversion).__name__}."
            )
        self.file = Path(file)
        self.inversion = inversion
        self.inv_name = getattr(inversion, "__name__", None) if inversion else None
        self.categorizer = categorizer if categorizer is not None else LDACategorizer()
        self.alias = alias
        self.split_seed: int | None = None  # recorded by the Trainer
        self.qualia, self.prototypes = self._load()
        self.naming: Categorizer | None = None  # fitted by the Trainer
        self.train: pd.DataFrame | None = None
        self.test: pd.DataFrame | None = None
        self.eval_set: pd.DataFrame | None = None

    def _load(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        qualia = get_df_qualia(self.file)
        if self.inversion is not None:
            qualia = self.inversion(qualia)
        return qualia, derive_prototypes(qualia, self.file)

    @property
    def name(self) -> str:
        """Identify the Observer by its Inversion and categorizer kind."""
        if self.alias:
            return self.alias
        base = self.inv_name or "plain"
        kind = type(self.categorizer).__name__.removesuffix("Categorizer")
        return f"{base}:{kind}"

    @property
    def is_trained(self) -> bool:
        """Whether the Trainer has split this Observer and fitted its naming."""
        return self.test is not None and self.naming is not None

    def name_colors(self) -> pd.Series:
        """Name the test stimuli with the learned naming model.

        The Observer perceives in the perception space (CIELAB): the
        predictions are the categorizer's labels for the CIELAB coordinates
        of the test stimuli, as the Observer experiences them.

        Returns:
            One Series of predicted Color families, indexed by the test
            stimuli. Observers trained with the same split seed name the
            same stimuli, so their Series compare row by row.

        Raises:
            RuntimeError: If the Observer has not been trained yet.
        """
        if not self.is_trained:
            raise RuntimeError(
                "The Observer has not been trained yet; use a Trainer "
                "(inverted_qualia.training) before naming colors."
            )
        cols = SPACE_COLUMNS[PERCEPTION_SPACE]
        predictions = self.naming.predict(self.test.loc[:, cols].values)
        return pd.Series(predictions, index=self.test.index)

    def plot_qualia_3d(self, subsamp: int = 300) -> tuple[plt.Figure, np.ndarray]:
        """Plot a sample of the Qualia space in 3D, one panel per Color space."""
        df_qualia = self.qualia.dropna(subset="color_family").sample(n=subsamp)
        df_rgb = df_qualia.loc[:, ["r", "g", "b"]]
        axlabs = ["xlabel", "ylabel", "zlabel"]
        fig, axs = plt.subplots(
            nrows=1,
            ncols=3,
            figsize=[16, 5],
            subplot_kw=dict(projection='3d'),
        )
        for ax, lab in zip(axs.ravel(), SPACE_COLUMNS.values()):
            df = df_qualia.loc[:, lab]
            ax.scatter3D(*df.values.T, c=df_rgb.values, edgecolors=df_rgb.values)
            _ = ax.set(
                **{
                    x: r'$\bf{' + f'{l.upper()}' + '}$'
                    for x, l in zip(axlabs, lab)
                })
        return fig, axs

    def plot_qualia_2d(self) -> tuple[plt.Figure, np.ndarray]:
        """Plot the Qualia space in 2D PCA projections, one panel per Color space."""
        df_qualia = self.qualia.dropna(subset="color_family")
        df_rgb = df_qualia.loc[:, ["r", "g", "b"]]
        fig, axs = plt.subplots(ncols=3, nrows=1, figsize=[16, 5])
        for lab, ax in zip(SPACE_COLUMNS.values(), axs.ravel()):
            df = df_qualia.loc[:, lab]
            pca = PCA(n_components=2)
            dim_red = pca.fit_transform(df.values)
            ax.scatter(*dim_red.T, c=df_rgb.values,
                       edgecolors=df_qualia.loc[:, "color_family"].values)
        return fig, axs.ravel()

    def plot_2d_prototypes(self) -> tuple[plt.Figure, np.ndarray]:
        """Plot one swatch per Prototype, titled by its Color family (descriptive)."""
        ncols = int(np.ceil(np.sqrt(self.prototypes.shape[0])))
        nrows = int(np.floor(np.sqrt(self.prototypes.shape[0])))
        fig, axs = plt.subplots(ncols=ncols, nrows=nrows)
        df_rgbs = self.prototypes.loc[:, ["r", "g", "b"]]
        for ax, (c_n, df) in zip(axs.ravel(), df_rgbs.iterrows()):
            ax.set_facecolor(df.values)
            ax.set_title(c_n)
            ax.set(xticks=[], yticks=[])
        return fig, axs.ravel()
