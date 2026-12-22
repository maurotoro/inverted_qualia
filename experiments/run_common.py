"""Shared setup for the live-run scripts (experiments/live-runs.md).

All scripts build the same Observer matrix (section 2) with one shared split
seed, write into the same results folder, and use the same metric set.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from inverted_qualia import (
    Observer,
    inv_hue,
    inv_sat,
    inv_val,
    rand_hue,
    scramble_qualia,
    scramble_within_family,
)

# One seed per experiment, recorded in every results file
SEED = 20261222
SPACES = ("rgb", "hsv", "cie")
DATASETS = {
    "rgb": Path("assets/rgb.txt"),
    "satfaces": Path("assets/satfaces.txt"),
}
SPACE_COLUMNS = {
    "rgb": ["r", "g", "b"],
    "hsv": ["h", "s", "v"],
    "cie": ["c", "i", "e"],
}

# The Observer matrix of live-runs.md section 2: (Inversion, label_policy).
# The scrambling control is built with label_policy="fixed": its marker keeps
# the plain Prototypes anyway (ADR-0001), and the name then says so.
OBSERVER_SPECS = (
    (None, "relearned"),
    (inv_hue, "relearned"), (inv_hue, "fixed"),
    (inv_sat, "relearned"), (inv_sat, "fixed"),
    (inv_val, "relearned"), (inv_val, "fixed"),
    (rand_hue, "relearned"), (rand_hue, "fixed"),
    (scramble_qualia, "fixed"),
    (scramble_within_family, "relearned"),
)


def build_observers(
    dataset: str,
    seed: int = SEED,
    only: list[str] | None = None,
) -> list[Observer]:
    """Build the Observer matrix for one dataset, sharing one split seed.

    Args:
        dataset: "rgb" or "satfaces".
        seed: the experiment's split seed; all Observers share it.
        only: keep only the Observers whose name contains one of these
            substrings, e.g. ["plain", "inv_hue", "scramble"].

    Returns:
        The Observers, in the order of OBSERVER_SPECS.
    """
    file = DATASETS[dataset]
    observers = [
        Observer(file, inversion=inversion, label_policy=policy, split_seed=seed)
        for inversion, policy in OBSERVER_SPECS
    ]
    if only:
        observers = [o for o in observers if any(p in o.name for p in only)]
    return observers


def subsample_train(observer: Observer, train_size: int, seed: int = SEED) -> None:
    """Stratified-subsample the Observer's train frame; Prototypes always kept.

    Used for the satfaces runs: the full train frame is ~176k rows and the
    repeated clusterings of R1 are the expensive part (live-runs.md, section 4).
    """
    prototypes = observer.prototypes
    body = observer.train.loc[~observer.train.index.isin(prototypes.index)]
    if len(body) <= train_size:
        return
    sampled = body.groupby("color_family").sample(
        frac=train_size / len(body), random_state=seed,
    )
    observer.train = pd.concat([sampled, prototypes])
