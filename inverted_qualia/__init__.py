"""Inverted qualia: a pythonic take on some philosophy."""

from inverted_qualia.color_spaces import (
    Color,
    get_df_qualia,
    inv_hue,
    inv_sat,
    inv_val,
    rand_all,
    rand_hue,
)
from inverted_qualia.observer import (
    AgglomerativeDiscriminator,
    DBSCANDiscriminator,
    Discriminator,
    KMeansDiscriminator,
    Observer,
)

__all__ = [
    "AgglomerativeDiscriminator",
    "Color",
    "DBSCANDiscriminator",
    "Discriminator",
    "KMeansDiscriminator",
    "Observer",
    "get_df_qualia",
    "inv_hue",
    "inv_sat",
    "inv_val",
    "rand_all",
    "rand_hue",
]
