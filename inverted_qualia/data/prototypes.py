"""Derive the Prototypes: the representative color of each Color family.

Prototypes are descriptive: they play no role in naming (the categorizers are
supervised). They are used for plots and as the family reference points of
each dataset.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from inverted_qualia.color_spaces import SPACE_COLUMNS


def derive_prototypes(qualia: pd.DataFrame, file: Path | str) -> pd.DataFrame:
    """One Prototype per Color family, derived from the Qualia space.

    For the rgb dataset the Prototype of a family is the color named after
    it; for the satfaces dataset it is the per-family median (which keeps its
    ``color_family`` column, so Prototype rows carry their family when they
    join the train frame).

    Raises:
        ValueError: If the file name is not recognized.
    """
    if not isinstance(file, Path):
        file = Path(file)
    if "rgb" in file.name:
        return qualia.loc[qualia["color_family"].dropna().unique(), :]
    if "satfaces" in file.name:
        cols = [c for space in SPACE_COLUMNS.values() for c in space] + ["color_family"]
        prototypes = qualia.loc[:, cols].groupby("color_family").median()
        # groupby drops the key from the columns; restore it
        prototypes["color_family"] = prototypes.index
        return prototypes
    raise ValueError("Is not possible to derive Prototypes from this file name.")
