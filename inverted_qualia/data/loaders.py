"""Dataset loading: the two XKCD color-survey files as Qualia-space frames.

Both loaders return one row per stimulus with the nine color-coordinate
columns of the three Color spaces (rgb, hsv, cie) plus the labeling columns
(``color_family`` and, for the rgb dataset, ``light_family``). The color-space
conversions live in :mod:`inverted_qualia.color_spaces`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TextIO, Union

import numpy as np
import pandas as pd

from inverted_qualia.color_spaces import get_hsv_and_cie_from_rgb


def get_df_qualia(file: TextIO | Path | str) -> pd.DataFrame:
    """Read a color-data file and return its Qualia space as a DataFrame.

    Dispatches on the file name: names containing "rgb" are read as the
    color-name survey (one row per Color name), names containing "satfaces"
    as the saturation-faces sample set.

    Raises:
        ValueError: If the file name is not recognized.
    """
    if not isinstance(file, Path):
        file = Path(file)
    if "rgb" in file.name:
        return read_csv_rgb(file)
    if "satfaces" in file.name:
        return read_csv_satfaces(file)
    raise ValueError("Cannot load a Qualia space from this file name.")


def read_csv_satfaces(file: TextIO | Path | str) -> pd.DataFrame:
    """Read the satfaces dataset: RGB samples labeled by color name."""
    data = pd.read_csv(
        file,
        skiprows=1,
        sep=']',
        names=['rgb', 'name'],
        usecols=['rgb', 'name'],
        engine='c',
    )
    f_str = lambda x: np.array(x.split(' ')).astype(int).tolist()
    # Quickly, just ravel the values, reshape and turn to dataframe
    rgb = pd.DataFrame(
        np.concatenate(
            data.loc[:, 'rgb'].str.replace(",", "").str.replace('[', "").apply(f_str)
        ).reshape([-1, 3]),
        columns=['r', 'g', 'b'],
        dtype=np.float32,

    )/255
    hsv, cie = get_hsv_and_cie_from_rgb(rgb)
    # just add them together
    ret = pd.concat([
        data.loc[:, 'name'],
        # Color space columns
        rgb.astype(np.float32), hsv.astype(np.float32), cie.astype(np.float32),
        # The family columns
        data.loc[:, 'name'].str.strip().rename('color_family'),
    ], axis=1)
    # remove the values with less than 100 elements
    df_q_names = ret.groupby('name').size()
    ret = ret[ret.name.isin(
        df_q_names[df_q_names > 100].index)]
    return ret


def read_csv_rgb(file: TextIO | Path | str) -> pd.DataFrame:
    """Read the rgb dataset: the color-name survey, one row per Color name."""
    # Load file as csv, somehow the file has an extra tab at the end
    data = pd.read_csv(
        file,
        skiprows=1,
        sep='\t',
        names=['name', 'hexa_rgb'],
        usecols=['name', 'hexa_rgb'],
    )  # type: ignore
    # RGB columns
    rgb = (
        # remove the # from the hexa val
        data.loc[:, 'hexa_rgb'].str.replace('#', '')
        # turn the string into 3 values within 0-255
        .apply(lambda x: np.array([int(x[i:i+2], 16) for i in [0, 2, 4]])/255)
    ).apply(pd.Series, index=['r', 'g', 'b']).astype(np.float32)
    hsv, cie = get_hsv_and_cie_from_rgb(rgb)

    # Now get colors family and light family if there any
    # Keep first color if more than one, and same for light
    names = data.loc[:, 'name'].str.split(r'[\s,\/]').apply(pd.Series)
    # The dropna() keeps the ragged-split padding (NaN under pandas 3) out of
    # np.unique, which cannot sort float nan against str.
    lab, cnts = np.unique(names.stack().dropna().values.ravel(), return_counts=1)
    # Keep labels that appear more than 20 times: lab[cnts>20]
    #   this list:
    #       ['blue', 'bright', 'brown', 'dark', 'green', 'grey', 'light',
    #        'orange', 'pale', 'pink', 'purple', 'red', 'yellow']
    # use the color names to make a color family column
    col_fam = ['blue', 'brown', 'green', 'grey', 'orange',
               'pink', 'purple', 'red', 'yellow']
    col_col = (
        # Get all names in the color list
        names[names.isin(col_fam)]
        # drop rows and cols without values
        .dropna(how='all', axis=0).dropna(how='all', axis=1)
        # Fill with first appearance, and keep that
        .bfill(axis=1).loc[:, 0]
    ).rename('color_family')
    light_fam = ['bright', 'dark', 'light', 'pale']
    light_col = (
        # Get all names in the color list
        names[names.isin(light_fam)]
        # drop rows and cols without values
        .dropna(how='all', axis=0).dropna(how='all', axis=1)
        # Fill with first appearance, and keep that
        .bfill(axis=1).loc[:, 0]
    ).rename('light_family')
    # Concat them all
    ret = pd.concat(
        [
            data.loc[:, 'name'],
            # Color space columns
            rgb.astype(np.float32), hsv.astype(np.float32), cie.astype(np.float32),
            # The family columns
            col_col, light_col
        ],
        axis=1
    ).dropna(subset="color_family").set_index('name')
    return ret
