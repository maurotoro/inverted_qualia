"""TEST-008: the scoring package — families, guards, summaries, the R2b dissociation."""

import json

import pandas as pd
import pytest

import inverted_qualia as iq
from tests.conftest import RGB


def test_metric_families():
    assert iq.INVARIANT_METRICS == ("v_measure_score", "adjusted_rand_score")
    assert iq.LABEL_AWARE_METRICS == ("f1_score", "accuracy_score")
    assert iq.AGREEMENT_METRICS == iq.INVARIANT_METRICS + iq.LABEL_AWARE_METRICS


def test_score_perfect_agreement():
    y = ["red", "blue", "green", "red"]
    for metric in iq.AGREEMENT_METRICS:
        assert iq.score(y, y, metric) == pytest.approx(1.0)


def test_report_agreement_structure_and_symmetry(make_observer):
    plain = make_observer()
    twin = make_observer(alias="plain_twin")
    agreement = iq.report_agreement([plain, twin])
    assert set(agreement) == {"plain:LDA|plain_twin", "plain_twin|plain:LDA"}
    for metric in ("v_measure_score", "adjusted_rand_score"):
        assert (agreement["plain:LDA|plain_twin"][metric]
                == agreement["plain_twin|plain:LDA"][metric])  # invariant metrics are symmetric


def test_report_agreement_rejects_duplicate_names(make_observer):
    a, b = make_observer(), make_observer()
    with pytest.raises(ValueError, match="Duplicate"):
        iq.report_agreement([a, b])


def test_transfer_guards(make_observer):
    trained = make_observer()
    untrained = iq.Observer(RGB)
    with pytest.raises(ValueError, match="split seed"):
        iq.transfer_predictions(untrained, trained)
    other_seed = make_observer(seed=43)
    with pytest.raises(ValueError, match="split seed"):
        iq.transfer_predictions(trained, other_seed)


def test_transfer_dissociation(make_observer):
    """R2b regression: the plain decoder reads the hue-inverted experience poorly.

    Measured: transfer accuracy 0.196 against a 0.618 floor, with 'red' as the
    fixed point of the hue reflection and green<->blue swapped.
    """
    plain = make_observer()
    twin = make_observer(alias="plain_twin")
    inverted = make_observer(inversion=iq.inv_hue)

    floor = iq.transfer_predictions(plain, twin)["accuracy_score"]
    readout = iq.transfer_predictions(plain, inverted)["accuracy_score"]
    assert readout < floor - 0.2, (floor, readout)

    cols = iq.SPACE_COLUMNS[iq.PERCEPTION_SPACE]
    decoded = pd.Series(
        plain.naming.predict(inverted.test.loc[:, cols].values),
        index=inverted.test.index,
    )
    true = inverted.test["color_family"]
    assert (decoded[true == "red"] == "red").mean() >= 0.6      # the reflection's fixed point
    assert (decoded[true == "green"] == "blue").mean() >= 0.6   # the swap
    assert (decoded[true == "blue"] == "green").mean() >= 0.6


def test_summarize_scores_deterministic_with_ci():
    scores = {"hsv": {"accuracy_score": [0.5, 0.52, 0.48]}}
    first = iq.summarize_scores(scores)
    assert first == iq.summarize_scores(scores)
    summary = first["hsv"]["accuracy_score"]
    assert summary["n"] == 3
    assert summary["ci95"][0] <= summary["mean"] <= summary["ci95"][1]


def test_save_run_roundtrip(tmp_path):
    path = iq.save_run(tmp_path, "R1", {"dataset": "rgb"}, {"accuracy_score": [0.5, 0.6]})
    payload = json.loads(path.read_text())
    assert payload["run_id"] == "R1"
    assert payload["environment"]["git_commit"]
    assert payload["summary"]["accuracy_score"]["mean"] == pytest.approx(0.55)
    assert payload["summary"]["accuracy_score"]["ci95"][0] <= 0.55 <= payload["summary"]["accuracy_score"]["ci95"][1]


def test_compare_observers_shape(make_observer):
    plain = make_observer()
    inverted = make_observer(inversion=iq.inv_hue)
    results = iq.compare_observers([plain, inverted])
    assert set(results) == {"plain:LDA", "inv_hue:LDA"}
    assert set(results["plain:LDA"]) == set(iq.AGREEMENT_METRICS)
