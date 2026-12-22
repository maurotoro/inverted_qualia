"""Shared setup for the live-run scripts (experiments/live-runs.md).

The Observer matrix: one Observer per (categorizer, Inversion) — the capacity
axis crossed with the transformation taxonomy. All scripts share one split
seed, write into the same results folder, and use the same metric set.
"""

from __future__ import annotations

from pathlib import Path

from inverted_qualia import (
    KMeansCategorizer,
    LDACategorizer,
    MLPCategorizer,
    Observer,
    Trainer,
    inv_hue,
    inv_sat,
    inv_val,
    rand_hue,
    scramble_qualia,
    scramble_within_family,
    shift_hue,
)

# One seed per experiment, recorded in every results file
SEED = 20261222
DATASETS = {
    "rgb": Path("assets/rgb.txt"),
    "satfaces": Path("assets/satfaces.txt"),
}
SPACE_COLUMNS = {
    "rgb": ["r", "g", "b"],
    "hsv": ["h", "s", "v"],
    "cie": ["c", "i", "e"],
}

# The capacity axis: simple linear observer, neural observer, and the
# clustering-era mechanism kept for comparison (docs/adr/0002).
CATEGORIZERS = {
    "LDA": LDACategorizer,
    "MLP": MLPCategorizer,
    "KMeans": KMeansCategorizer,
}

# The Inversion taxonomy: reflection, rotation, reassignment, and the two
# scramble bookends. No inversion is the plain Observer.
INVERSIONS = {
    "plain": None,
    "inv_hue": inv_hue,
    "inv_sat": inv_sat,
    "inv_val": inv_val,
    "shift_hue": shift_hue,
    "rand_hue": rand_hue,
    "scramble_qualia": scramble_qualia,
    "scramble_within_family": scramble_within_family,
}

# Inversion parameters, recorded in every run config
INVERSION_PARAMS = {"shift_hue": {"amount": 0.5}}


def build_observers(
    dataset: str,
    seed: int = SEED,
    only: list[str] | None = None,
    categorizers: tuple[str, ...] = ("LDA", "MLP", "KMeans"),
    train_size: int = 0,
) -> list[Observer]:
    """Build and train the Observer matrix for one dataset.

    Args:
        dataset: "rgb" or "satfaces".
        seed: the experiment's split seed; all Observers share it.
        only: keep only the Observers whose name contains one of these
            substrings, e.g. ["plain", "inv_hue", "scramble"].
        categorizers: which naming-model kinds to include.
        train_size: stratified train subsample passed to the Trainer.

    Returns:
        The trained Observers, grouped by categorizer then Inversion.
    """
    observers = []
    for cat_name in categorizers:
        for inv_name, inversion in INVERSIONS.items():
            observer = Observer(
                DATASETS[dataset],
                inversion=inversion,
                categorizer=CATEGORIZERS[cat_name](),
            )
            if only and not any(pattern in observer.name for pattern in only):
                continue
            Trainer(observer, split_seed=seed, train_size=train_size).fit()
            observers.append(observer)
    return observers
