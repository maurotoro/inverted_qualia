"""TEST-002: the color_spaces package — space roles, conversions, Inversions."""

import numpy as np
import pytest
from skimage.color import rgb2hsv

import inverted_qualia as iq

VALUE_COLS = ["r", "g", "b", "h", "s", "v", "c", "i", "e"]

# A hermetic frame for the transform tests: loaded once per module, never
# mutated (the transforms are pure, and this keeps the tests independent of
# any shared fixture state).
FRAME = iq.get_df_qualia("assets/rgb.txt")


def pairs(frame):
    """The multiset of (coordinate tuple, Color family) pairs of a Qualia space."""
    coordinates = frame[VALUE_COLS].values.round(6)
    families = frame["color_family"].fillna("")
    return sorted(zip(map(tuple, coordinates), families))


def test_space_roles():
    assert iq.PERCEPTION_SPACE == "cie"
    assert iq.MANIPULATION_SPACE == "hsv"
    assert iq.SPACE_COLUMNS["cie"] == ["c", "i", "e"]


def test_color_dataclass():
    color = iq.Color("red", "#ff0000")
    assert np.allclose(color.rgb, [1, 0, 0])
    assert color.hsv.shape == (3,) and color.lab.shape == (3,)
    assert color.patch().shape == (120, 120, 3)


def test_channel_reflections_coherent_and_in_range():
    for inversion in (iq.inv_hue, iq.inv_sat, iq.inv_val):
        out = inversion(FRAME)
        cols = ["r", "g", "b", "h", "s", "v"]
        assert ((out[cols] >= 0) & (out[cols] <= 1)).all().all(), inversion.__name__
        recomputed = rgb2hsv(out[["r", "g", "b"]].values)
        # The hsv -> rgb -> hsv round trip is only well-conditioned away from
        # the degenerate corners: hue is undefined for greys (s ~ 0) and for
        # black (v ~ 0), where any hue is the same color.
        well_defined = out["v"].values > 0.05
        dh = np.abs(recomputed[well_defined, 0] - out["h"].values[well_defined])
        dh = np.minimum(dh, 1 - dh)  # hue is cyclical: 0.0 and 1.0 are the same color
        chromatic = out["s"].values[well_defined] > 0.05
        assert np.allclose(dh[chromatic], 0, atol=1e-4), (
            f"{inversion.__name__} broke hue coherence")
        assert np.allclose(recomputed[well_defined, 1:], out[["s", "v"]].values[well_defined], atol=1e-5), (
            f"{inversion.__name__} broke saturation/value coherence")


def test_inv_hue_reflects_hue_only():
    out = iq.inv_hue(FRAME)
    assert np.allclose(out["h"], 1 - FRAME["h"], atol=1e-6)
    assert np.allclose(out["s"], FRAME["s"])
    assert np.allclose(out["v"], FRAME["v"])
    changed = (out["r"].values != FRAME["r"].values).mean()
    assert changed > 0.3, f"the reflection should move chromatic rows ({changed:.2f})"


def test_rand_hue_permutes_hue():
    out = iq.rand_hue(FRAME)
    assert sorted(out["h"].round(6)) == sorted(FRAME["h"].round(6))
    assert np.allclose(out["s"], FRAME["s"]) and np.allclose(out["v"], FRAME["v"])
    assert not np.allclose(out["h"].values, FRAME["h"].values)


def test_shift_hue_rotates_by_amount():
    out = iq.shift_hue(FRAME, amount=0.5)
    expected = (FRAME["h"] + 0.5) % 1.0
    assert np.allclose(out["h"], expected, atol=1e-6)
    assert np.allclose(out["s"], FRAME["s"]) and np.allclose(out["v"], FRAME["v"])
    # a rotation is a bijection of the circle: the linear-sorted multiset does
    # NOT survive the wraparound, but shifting back restores the multiset
    back = (out["h"] - 0.5) % 1.0
    assert np.allclose(sorted(back.values), sorted(FRAME["h"].values), atol=1e-6)


def test_shift_hue_zero_is_identity():
    out = iq.shift_hue(FRAME, amount=0.0)
    for col in ["r", "g", "b", "h", "s", "v"]:
        assert np.allclose(out[col], FRAME[col], atol=1e-6), col


def test_shift_hue_changes_pairing():
    """A rotation moves values across families, so the pairing changes."""
    out = iq.shift_hue(FRAME, amount=0.5)
    assert pairs(out) != pairs(FRAME)


def test_scramble_within_family_preserves_pairing():
    """The bookend property: the (coordinate → label) pairing is unchanged."""
    out = iq.scramble_within_family(FRAME)
    assert pairs(out) == pairs(FRAME)


def test_scramble_within_family_preserves_family_pools():
    out = iq.scramble_within_family(FRAME)
    for family, ix in FRAME.groupby("color_family").groups.items():
        before = np.sort(FRAME.loc[ix, ["r", "g", "b"]].values, axis=0)
        after = np.sort(out.loc[ix, ["r", "g", "b"]].values, axis=0)
        assert np.allclose(before, after), family


def test_scramble_qualia_destroys_pairing_keeps_multiset():
    out = iq.scramble_qualia(FRAME)
    assert pairs(out) != pairs(FRAME)
    assert sorted(map(tuple, out[["r", "g", "b"]].values.round(6))) == \
           sorted(map(tuple, FRAME[["r", "g", "b"]].values.round(6)))
