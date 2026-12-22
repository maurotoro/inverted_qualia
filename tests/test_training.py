"""TEST-003/004: the training package — split identity, lifecycle, Trainer API."""

import numpy as np
import pandas as pd
import pytest

import inverted_qualia as iq
from tests.conftest import RGB


def test_split_identity_across_observers():
    """Same seed + same stimuli ⇒ identical splits, whatever the experience."""
    plain = iq.Observer(RGB)
    inverted = iq.Observer(RGB, inversion=iq.inv_hue)
    ta, te, ev = iq.split_qualia(plain.qualia, plain.prototypes, seed=42)
    tb, te2, ev2 = iq.split_qualia(inverted.qualia, inverted.prototypes, seed=42)
    assert te.index.equals(te2.index)
    assert ta.index.equals(tb.index)
    assert ev.index.equals(ev2.index)


def test_split_is_deterministic(rgb_qualia):
    prototypes = iq.derive_prototypes(rgb_qualia, RGB)
    a = iq.split_qualia(rgb_qualia, prototypes, seed=42)
    b = iq.split_qualia(rgb_qualia, prototypes, seed=42)
    for frame_a, frame_b in zip(a, b):
        assert frame_a.index.equals(frame_b.index)


def test_prototypes_always_in_train(rgb_qualia):
    prototypes = iq.derive_prototypes(rgb_qualia, RGB)
    train, test, _ = iq.split_qualia(rgb_qualia, prototypes, seed=42)
    assert set(prototypes.index) <= set(train.index)
    assert not prototypes.index.isin(test.index).any()


def test_trainer_lifecycle():
    observer = iq.Observer(RGB)
    with pytest.raises(RuntimeError):
        observer.name_colors()
    assert not observer.is_trained

    trainer = iq.Trainer(observer, split_seed=42).fit()
    assert observer.is_trained and observer.split_seed == 42
    assert trainer.observer is observer
    assert observer.naming is not None and observer.naming.deterministic is True

    names = observer.name_colors()
    assert isinstance(names, pd.Series)
    assert names.index.equals(observer.test.index)
    assert set(names.unique()) <= set(observer.qualia["color_family"].dropna().unique())


def test_trainer_score_shape():
    observer = iq.train_observer(iq.Observer(RGB), split_seed=42)
    scores = iq.Trainer(observer).score()
    assert set(scores) == set(iq.AGREEMENT_METRICS)
    assert 0.0 <= scores["accuracy_score"] <= 1.0


def test_train_size_keeps_prototypes(rgb_qualia):
    observer = iq.Trainer(iq.Observer(RGB), split_seed=42, train_size=100).fit().observer
    body = observer.train.loc[~observer.train.index.isin(observer.prototypes.index)]
    # per-family rounding can overshoot the target by up to one row per family
    assert len(body) <= 100 + rgb_qualia["color_family"].nunique()
    assert set(observer.prototypes.index) <= set(observer.train.index)


def test_train_observer_convenience():
    observer = iq.train_observer(iq.Observer(RGB), split_seed=7)
    assert observer.is_trained and observer.split_seed == 7
