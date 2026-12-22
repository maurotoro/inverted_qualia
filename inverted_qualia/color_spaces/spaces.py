"""Color spaces as coordinate systems, and the conversions between them.

The three Color spaces of the project: RGB (the paint-like space of the
datasets), HSV (hue, saturation, value) and CIELAB (perceptual, D65
illuminant, 2 degree observer, min-max normalized within a dataset).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from skimage.color import rgb2hsv, rgb2lab
from dataclasses import dataclass

SPACE_COLUMNS = {
    "rgb": ["r", "g", "b"],
    "hsv": ["h", "s", "v"],
    "cie": ["c", "i", "e"],
}

# The two functional spaces of the experiment: Inversions are expressed on the
# manipulation space; the Observer's discrimination and learning happen in the
# perception space (perceptually uniform). rgb is the datasets' storage format.
MANIPULATION_SPACE = "hsv"
PERCEPTION_SPACE = "cie"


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


def get_hsv_and_cie_from_rgb(
    rgb: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert a frame with columns (r, g, b) into HSV and CIELAB frames."""
    assert len(rgb.columns.symmetric_difference(["r", "g", "b"])) == 0, f"The rgb dataframe does not have columns ('r', 'g', 'b')."
    # HSV columns
    hsv = pd.DataFrame(rgb2hsv(rgb.values), columns=["h","s","v"], dtype=np.float32)  # type: ignore
    # CIELAB columns
    cie = pd.DataFrame(rgb2lab(rgb.values, illuminant='D65', observer='2'), columns=["c","i","e"], dtype=np.float32)
    cie = (cie - cie.min(axis=0))/(cie.max(axis=0) - cie.min(axis=0))
    return hsv, cie
