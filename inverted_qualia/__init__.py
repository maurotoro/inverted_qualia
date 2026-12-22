"""Inverted qualia: a pythonic take on some philosophy.

Pipeline stages: load (data) → transform (color_spaces) → train (training on
observers) → score and compare (scoring) → record (scoring.results).
"""

from inverted_qualia.color_spaces import (
    MANIPULATION_SPACE,
    PERCEPTION_SPACE,
    SPACE_COLUMNS,
    Color,
    get_hsv_and_cie_from_rgb,
    inv_hue,
    inv_sat,
    inv_val,
    rand_hue,
    scramble_qualia,
    scramble_within_family,
    shift_hue,
)
from inverted_qualia.data import (
    derive_prototypes,
    get_df_qualia,
    read_csv_rgb,
    read_csv_satfaces,
)
from inverted_qualia.observers import (
    Categorizer,
    KMeansCategorizer,
    LDACategorizer,
    MLPCategorizer,
    Observer,
)
from inverted_qualia.scoring import (
    AGREEMENT_METRICS,
    INVARIANT_METRICS,
    LABEL_AWARE_METRICS,
    compare_observers,
    environment_info,
    report_agreement,
    save_run,
    score,
    summarize_scores,
    transfer_predictions,
)
from inverted_qualia.training import Trainer, split_qualia, subsample_train, train_observer

__all__ = [
    "AGREEMENT_METRICS",
    "INVARIANT_METRICS",
    "LABEL_AWARE_METRICS",
    "MANIPULATION_SPACE",
    "PERCEPTION_SPACE",
    "SPACE_COLUMNS",
    "Categorizer",
    "Color",
    "KMeansCategorizer",
    "LDACategorizer",
    "MLPCategorizer",
    "Observer",
    "Trainer",
    "compare_observers",
    "derive_prototypes",
    "environment_info",
    "get_df_qualia",
    "get_hsv_and_cie_from_rgb",
    "inv_hue",
    "inv_sat",
    "inv_val",
    "rand_hue",
    "read_csv_rgb",
    "read_csv_satfaces",
    "report_agreement",
    "save_run",
    "scramble_qualia",
    "scramble_within_family",
    "shift_hue",
    "score",
    "split_qualia",
    "subsample_train",
    "summarize_scores",
    "train_observer",
    "transfer_predictions",
]
