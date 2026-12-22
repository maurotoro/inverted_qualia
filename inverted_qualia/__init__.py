"""Inverted qualia: a pythonic take on some philosophy."""

from inverted_qualia.color_spaces import (
    Color,
    get_df_qualia,
    inv_hue,
    inv_sat,
    inv_val,
    rand_hue,
    scramble_qualia,
    scramble_within_family,
)
from inverted_qualia.observer import (
    AGREEMENT_METRICS,
    AgglomerativeDiscriminator,
    DBSCANDiscriminator,
    Discriminator,
    KMeansDiscriminator,
    Observer,
    report_agreement,
    transfer_predictions,
)
from inverted_qualia.results import environment_info, save_run, summarize_scores

__all__ = [
    "AGREEMENT_METRICS",
    "AgglomerativeDiscriminator",
    "Color",
    "DBSCANDiscriminator",
    "Discriminator",
    "KMeansDiscriminator",
    "Observer",
    "environment_info",
    "get_df_qualia",
    "inv_hue",
    "inv_sat",
    "inv_val",
    "rand_hue",
    "report_agreement",
    "save_run",
    "scramble_qualia",
    "scramble_within_family",
    "summarize_scores",
    "transfer_predictions",
]
