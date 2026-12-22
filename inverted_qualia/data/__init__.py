"""Load the datasets: the two XKCD color-survey files as Qualia-space frames."""

from inverted_qualia.data.loaders import (
    get_df_qualia,
    read_csv_rgb,
    read_csv_satfaces,
)
from inverted_qualia.data.prototypes import derive_prototypes

__all__ = [
    "derive_prototypes",
    "get_df_qualia",
    "read_csv_rgb",
    "read_csv_satfaces",
]
