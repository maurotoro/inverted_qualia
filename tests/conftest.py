"""Shared fixtures: session-scoped datasets and a trained-Observer factory."""

import pytest

import inverted_qualia as iq

RGB = "assets/rgb.txt"
SATFACES = "assets/satfaces.txt"


@pytest.fixture(scope="session")
def rgb_qualia():
    return iq.get_df_qualia(RGB)


@pytest.fixture(scope="session")
def satfaces_qualia():
    return iq.get_df_qualia(SATFACES)


@pytest.fixture(scope="session")
def make_observer():
    """Factory: build + train a fresh Observer on the rgb dataset per call."""

    def _make(inversion=None, categorizer=None, alias=None, seed=42, train_size=0):
        observer = iq.Observer(
            RGB, inversion=inversion, categorizer=categorizer, alias=alias,
        )
        iq.Trainer(observer, split_seed=seed, train_size=train_size).fit()
        return observer

    return _make
