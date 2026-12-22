"""Training: give an Observer its naming models, scikit-style."""

from inverted_qualia.training.trainer import Trainer, split_qualia, subsample_train, train_observer

__all__ = [
    "Trainer",
    "split_qualia",
    "subsample_train",
    "train_observer",
]
