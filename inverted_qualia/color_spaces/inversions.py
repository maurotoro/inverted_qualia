"""Inversions: transforms of a Qualia space that model inverted-experience scenarios.

Every Inversion is a pure function from a Qualia-space DataFrame to a new
Qualia-space DataFrame; the labeling columns travel untouched with each
stimulus. Two families:

- Channel reflections (``inv_hue``, ``inv_sat``, ``inv_val``): affine maps on
  the HSV coordinates, with the rgb and CIELAB columns re-derived from the
  inverted HSV. The induced maps into rgb and CIELAB are nonlinear.
- Scrambles and shuffles (``scramble_qualia``, ``scramble_within_family``,
  ``rand_hue``): the two scrambles are the bookend controls of the experiment
  design (docs/adr/0002) -- the global scramble destroys the
  (coordinate → label) pairing, the within-family scramble preserves it
  exactly -- and ``rand_hue`` sits in between as an unsystematic but coherent
  hue reassignment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.color import hsv2rgb, rgb2lab

# The nine value columns of a Qualia space: the color coordinates in all spaces
_VALUE_COLS = ["r", "g", "b", "h", "s", "v", "c", "i", "e"]


def _rederive_rgb_cie_from_hsv(df_inv: pd.DataFrame) -> pd.DataFrame:
    """Recompute the rgb and CIELAB columns from the (already inverted) HSV."""
    rgb, hsv, cie = ["r", "g", "b"], ["h", "s", "v"], ["c", "i", "e"]
    assert df_inv.columns.intersection(rgb + hsv + cie).size == 9, (
        f"The inverted frame does not have all expected color-space columns "
        f"({rgb!r}, {hsv!r}, {cie!r})"
    )
    df_inv.loc[:, rgb] = hsv2rgb(df_inv.loc[:, hsv])
    lab = rgb2lab(df_inv.loc[:, rgb], illuminant='D65', observer='2')
    df_inv.loc[:, cie] = (lab - lab.min(axis=0)) / (lab.max(axis=0) - lab.min(axis=0))
    return df_inv


def inv_sat(df_qual: pd.DataFrame) -> pd.DataFrame:
    """Reflect the saturation channel (s → 1 − s): an affine Inversion on HSV."""
    df_inv = df_qual.copy()
    df_inv.loc[:, 's'] = np.abs(df_inv.loc[:, 's'] - 1).values
    return _rederive_rgb_cie_from_hsv(df_inv)


def inv_val(df_qual: pd.DataFrame) -> pd.DataFrame:
    """Reflect the value channel (v → 1 − v): an affine Inversion on HSV."""
    df_inv = df_qual.copy()
    df_inv.loc[:, 'v'] = np.abs(df_inv.loc[:, 'v'] - 1).values
    return _rederive_rgb_cie_from_hsv(df_inv)


def inv_hue(df_qual: pd.DataFrame) -> pd.DataFrame:
    """Reflect the hue channel (h → 1 − h): an orientation-reversing Inversion on HSV.

    The reflection fixes the red/cyan axis and swaps the green-ish and
    blue-ish regions: family order around the hue wheel is reversed.
    """
    df_inv = df_qual.copy()
    df_inv.loc[:, 'h'] = np.abs(df_inv.loc[:, 'h'] - 1).values
    return _rederive_rgb_cie_from_hsv(df_inv)


def shift_hue(df_qual: pd.DataFrame, amount: float = 0.5) -> pd.DataFrame:
    """Rotate the hue wheel by ``amount`` of a full turn (h → h + amount, mod 1).

    Unlike the reflection, a rotation preserves family order around the hue
    wheel: every Color family lands on the family ``amount`` further along.
    With ``amount = 0.5`` every hue maps to its complement (red ↔ cyan,
    green ↔ magenta, blue ↔ yellow); ``amount = 0`` is the identity.
    """
    df_inv = df_qual.copy()
    df_inv.loc[:, 'h'] = (df_inv.loc[:, 'h'] + amount) % 1.0
    return _rederive_rgb_cie_from_hsv(df_inv)


def rand_hue(df_qual: pd.DataFrame) -> pd.DataFrame:
    """Reassign hues across stimuli at random: unsystematic but coherent colors."""
    df_inv = df_qual.copy()
    df_inv.loc[:, 'h'] = df_inv.loc[:, 'h'].sample(frac=1., replace=0).values
    return _rederive_rgb_cie_from_hsv(df_inv)


def scramble_qualia(df_qual: pd.DataFrame) -> pd.DataFrame:
    """Scramble the experienced colors across all stimuli (the control Inversion).

    The color values move as a whole to another stimulus, so the Observer
    experiences a random color for each stimulus but keeps assigning the
    standard labels: the (coordinate → label) pairing is destroyed, and any
    Categorizer trained on it learns chance-level naming.
    """
    df_inv = df_qual.copy()
    df_inv.loc[:, _VALUE_COLS] = df_inv.loc[:, _VALUE_COLS].sample(frac=1.0).values
    return df_inv


def scramble_within_family(df_qual: pd.DataFrame) -> pd.DataFrame:
    """Scramble the experienced colors within each Color family (the bookend Inversion).

    Each stimulus experiences a random color of its own Color family: the
    (coordinate → label) pairing is preserved exactly, so training on it is
    the same problem as training on the plain spectrum, for any Categorizer.
    Rows without a Color family keep their colors.
    """
    df_inv = df_qual.copy()
    for _, ix in df_qual.groupby("color_family").groups.items():
        df_inv.loc[ix, _VALUE_COLS] = df_qual.loc[ix, _VALUE_COLS].sample(frac=1.0).values
    return df_inv
