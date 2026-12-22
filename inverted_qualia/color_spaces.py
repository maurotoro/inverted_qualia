'''Color spaces as dataframes

Map colors into DataFrames
'''
from numpy.typing import NDArray
from pathlib import Path

from dataclasses import dataclass
from typing import TextIO, Union, Callable
import numpy as np
import pandas as pd
from pandas import IndexSlice as idx
from skimage.color import rgb2hsv, rgb2lab, hsv2rgb, rgb2rgbcie, rgb2xyz

@dataclass
class Color:
    name: str
    hex_rgb: str

    def __post_init__(self):
        """
        Initialize color values after object creation.
        """
        self.set_values()

    def __repr__(self) -> str:
        return f"Color(name={self.name!r}, hex_rgb={self.hex_rgb!r})"

    def set_values(self) -> None:
        """
        Set RGB, HSV, and CIELAB values based on the hex_rgb attribute.
        """
        self._rgb = np.array([int(self.values[i:i+2], 16) for i in [0, 2, 4]])/255
        self._hsv = rgb2hsv(self._rgb)
        self._lab = rgb2lab(self._rgb)

    @property
    def values(self) -> str:
        """
        Return the hexadecimal RGB value without the '#' prefix.
        """
        return self.hex_rgb.replace("#", "")

    @property
    def rgb(self) -> NDArray:
        """
        Return the color in RGB space as a NumPy array.
        """
        return self._rgb

    @property
    def hsv(self) -> NDArray:
        """
        Return the color in HSV space as a NumPy array.
        """
        return self._hsv

    @property
    def lab(self) -> NDArray:
        """
        Return the color in CIELAB space as a NumPy array.
        """
        return self._lab

    def patch(self, size: list[int] = [120, 120, 1]) -> NDArray:
        """
        Create a small patch of the color in RGB.

        Args:
            size (list[int]): The size of the patch.

        Returns:
            NDArray: The patch as a NumPy array.
        """
        return np.tile(self.rgb, size)

def get_df_qualia(file: TextIO | Path | str) -> pd.DataFrame:
    """
    Read a CSV file containing color data and return a DataFrame.

    Args:
        file (TextIO | Path | str): The file to read.

    Returns:
        pd.DataFrame: The DataFrame containing color data.

    Raises:
        ValueError: If the file is not recognized.
    """
    if not isinstance(file, Path):
        file = Path(file)
    if 'rgb' in file.name:
        return read_csv_rgb(file)
    elif 'satfaces' in file.name:
        return read_csv_satfaces(file)
    else:
        raise ValueError('Cannot set a prototype DataFrame.')

def get_hsv_and_cie_from_rgb(
    rgb: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    assert len(rgb.columns.symmetric_difference(["r", "g", "b"])) == 0, f"The rgb dataframe does not have columns ('r', 'g', 'b')."
    # HSV columns
    hsv = pd.DataFrame(rgb2hsv(rgb.values), columns=["h","s","v"], dtype=np.float32) # type: ignore
    # CIElab columns
    cie = pd.DataFrame(rgb2lab(rgb.values, illuminant='D65', observer='2'), columns=["c","i","e"], dtype=np.float32)
    cie = (cie - cie.min(axis=0))/(cie.max(axis=0) - cie.min(axis=0))
    # cie = pd.DataFrame(rgb2rgbcie(rgb.values), columns=["c","i","e"], dtype=np.float32)
    # cie = pd.DataFrame(rgb2xyz(rgb.values), columns=["c","i","e"], dtype=np.float32) # type: ignore
    return hsv, cie

# Continue with the rest of the functions...
def read_csv_satfaces(file: TextIO | Path | str) -> pd.DataFrame:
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
    # Load file as csv, somehow the file has an extra tab at the end
    data = pd.read_csv(
        file,
        skiprows=1,
        sep='\t',
        names=['name', 'hexa_rgb'],
        usecols=['name', 'hexa_rgb'],
    ) # type: ignore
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
        .dropna(how='all',axis=0).dropna(how='all', axis=1)
        # Fill with first appearance, and keep that
        .bfill(axis=1).loc[:, 0]
    ).rename('color_family')
    light_fam = ['bright', 'dark', 'light', 'pale']
    light_col = (
        # Get all names in the color list
        names[names.isin(light_fam)]
        # drop rows and cols without values
        .dropna(how='all',axis=0).dropna(how='all', axis=1)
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


def invert_rgb_cie_from_inverted_hsv(df_inv: pd.DataFrame) -> pd.DataFrame:
    rgb, hsv, cie = ['r','g','b'],['h','s','v'],['c','i','e']
    assert df_inv.columns.intersection(rgb+hsv+cie).shape[0] == 9, \
        f"The hsv_inv dataframe does not have all expeceted color-space columns: ({rgb!r}, {hsv!r}, {cie!r})"

    df_inv.loc[:, rgb] = hsv2rgb(df_inv.loc[:, hsv])
    zie = rgb2lab(df_inv.loc[:, rgb], illuminant='D65', observer='2')
    df_inv.loc[:, cie] = (zie - zie.min(axis=0))/(zie.max(axis=0) - zie.min(axis=0))
    return df_inv


def inv_sat(df_qual: pd.DataFrame) -> pd.DataFrame:
    # return color DataFrame with inverted qualia by saturation on HSV space
    df_inv = df_qual.copy()
    df_inv.loc[:, 's'] = np.abs(df_inv.loc[:, 's'] - 1).values
    df_inv = invert_rgb_cie_from_inverted_hsv(df_inv)
    return df_inv


def inv_val(df_qual: pd.DataFrame) -> pd.DataFrame:
    df_inv = df_qual.copy()
    # A function to invert data by luminosity
    df_inv.loc[:, 'v'] = np.abs(df_inv.loc[:, 'v'] - 1).values
    df_inv = invert_rgb_cie_from_inverted_hsv(df_inv)
    return df_inv


def inv_hue(df_qual: pd.DataFrame) -> pd.DataFrame:
    df_inv = df_qual.copy()
    # A function that inverts the hues, R2L
    df_inv.loc[:, 'h'] = np.abs(df_inv.loc[:, 'h'] - 1).values
    df_inv = invert_rgb_cie_from_inverted_hsv(df_inv)
    return df_inv


def rand_hue(df_qual: pd.DataFrame) -> pd.DataFrame:
    df_inv = df_qual.copy()
    # A function to randomize hues
    df_inv.loc[:, 'h'] = df_inv.loc[:, 'h'].sample(frac=1., replace=0).values
    df_inv = invert_rgb_cie_from_inverted_hsv(df_inv)
    return df_inv


# Value columns of the qualia space: the color coordinates in all spaces
_VALUE_COLS = ["r", "g", "b", "h", "s", "v", "c", "i", "e"]


def scramble_qualia(df_qual: pd.DataFrame) -> pd.DataFrame:
    """Scramble the experienced colors across all stimuli (control Inversion).

    The color values move as a whole to another stimulus, so the Observer
    experiences a random color for each stimulus but keeps assigning the
    standard labels. Per ADR-0001 this control Observer is anchored with the
    plain Prototypes: set_qualia derives them before scrambling.
    """
    df_inv = df_qual.copy()
    df_inv.loc[:, _VALUE_COLS] = df_inv.loc[:, _VALUE_COLS].sample(frac=1.0).values
    return df_inv


# ADR-0001: the scrambling control is anchored with the plain Prototypes
scramble_qualia.anchor_with_plain_prototypes = True


def scramble_within_family(df_qual: pd.DataFrame) -> pd.DataFrame:
    """Scramble the experienced colors within each Color family (candidate Inversion).

    Each stimulus experiences a random color of its own Color family: the
    family structure of the Qualia space survives the scramble, and the
    Observer stays anchored with its own Prototypes (ADR-0001). Rows without
    a Color family keep their colors.
    """
    df_inv = df_qual.copy()
    for _, ix in df_qual.groupby("color_family").groups.items():
        df_inv.loc[ix, _VALUE_COLS] = df_qual.loc[ix, _VALUE_COLS].sample(frac=1.0).values
    return df_inv
