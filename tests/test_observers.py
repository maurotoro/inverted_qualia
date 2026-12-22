"""TEST-005/006/007: the observers package — determinism, space roles, the gates."""

import pytest

import inverted_qualia as iq
from tests.conftest import RGB


def test_name_property():
    assert iq.Observer(RGB).name == "plain:LDA"
    assert iq.Observer(RGB, inversion=iq.inv_hue).name == "inv_hue:LDA"
    assert iq.Observer(RGB, categorizer=iq.MLPCategorizer()).name == "plain:MLP"
    assert iq.Observer(RGB, alias="plain_twin").name == "plain_twin"


def test_observer_learns_in_the_perception_space(make_observer):
    observer = make_observer()
    n_features = observer.naming.model.n_features_in_
    assert n_features == len(iq.SPACE_COLUMNS[iq.PERCEPTION_SPACE]) == 3


def test_lda_determinism(make_observer):
    a, b = make_observer(), make_observer()
    assert (a.name_colors().values == b.name_colors().values).all()
    assert a.naming.deterministic is True


def test_mlp_and_kmeans_are_stochastic_variants(make_observer):
    mlp = make_observer(categorizer=iq.MLPCategorizer(max_iter=150))
    kmeans = make_observer(categorizer=iq.KMeansCategorizer())
    assert mlp.naming.deterministic is False
    assert kmeans.naming.deterministic is False
    acc_mlp = iq.Trainer(mlp).score()["accuracy_score"]
    acc_km = iq.Trainer(kmeans).score()["accuracy_score"]
    assert 0.2 < acc_mlp < 0.95, acc_mlp
    assert 0.1 < acc_km < 0.8, acc_km


def test_scramble_control_is_detected(make_observer):
    """The gate: the global scramble must look like chance (1/9 ≈ 0.111)."""
    control = make_observer(inversion=iq.scramble_qualia)
    accuracy = iq.Trainer(control).score()["accuracy_score"]
    assert accuracy < 0.2, accuracy


def test_within_family_accuracy_parity(make_observer):
    """The bookend, refined: accuracy parity holds; naming drifts (decoupling)."""
    plain = make_observer()
    scrambled = make_observer(inversion=iq.scramble_within_family)
    acc_plain = iq.Trainer(plain).score()["accuracy_score"]
    acc_scrambled = iq.Trainer(scrambled).score()["accuracy_score"]
    assert abs(acc_plain - acc_scrambled) <= 0.05, (acc_plain, acc_scrambled)
    agreement = float(
        (plain.name_colors().values == scrambled.name_colors().values).mean()
    )
    assert agreement < 0.9  # the training-sample decoupling signature (measured ~0.6)


def test_hue_inversion_naming_stays_near_plain(make_observer):
    """Measured, loosely gated: hue inversion is nearly invisible to naming in CIE."""
    plain = make_observer()
    inverted = make_observer(inversion=iq.inv_hue)
    agreement = float(
        (plain.name_colors().values == inverted.name_colors().values).mean()
    )
    assert agreement > 0.7  # measured 0.893; the exact equivariance shortcut is retired
    gap = (iq.Trainer(plain).score()["accuracy_score"]
           - iq.Trainer(inverted).score()["accuracy_score"])
    assert abs(gap) <= 0.05, gap
