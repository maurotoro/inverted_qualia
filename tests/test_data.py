"""TEST-001: the data package — loaders and Prototypes."""

import pytest

import inverted_qualia as iq

RGB_FAMILIES = ["blue", "brown", "green", "grey", "orange",
                "pink", "purple", "red", "yellow"]
RGB_COLUMNS = ["r", "g", "b", "h", "s", "v", "c", "i", "e",
               "color_family", "light_family"]


def test_rgb_shape_columns_and_families(rgb_qualia):
    assert rgb_qualia.shape[0] == 573
    assert list(rgb_qualia.columns) == RGB_COLUMNS
    assert rgb_qualia.index.name == "name"
    assert sorted(rgb_qualia["color_family"].dropna().unique()) == RGB_FAMILIES


def test_rgb_coordinates_in_unit_range(rgb_qualia):
    cols = ["r", "g", "b", "h", "s", "v"]
    in_range = (rgb_qualia[cols] >= 0) & (rgb_qualia[cols] <= 1)
    assert in_range.all().all()


def test_satfaces_families_and_sample_filter(satfaces_qualia):
    df = satfaces_qualia
    assert df["color_family"].nunique() == 22
    counts = df.groupby("name").size()
    assert (counts > 100).all(), "the >100-samples filter is not applied"
    assert df.shape[0] == 196493  # 196608 raw lines, minus filter and skipped head


def test_get_df_qualia_dispatch_rejects_unknown(tmp_path):
    unknown = tmp_path / "mystery.txt"
    unknown.write_text("nothing\n")
    with pytest.raises(ValueError):
        iq.get_df_qualia(unknown)


def test_prototypes_rgb(rgb_qualia):
    prototypes = iq.derive_prototypes(rgb_qualia, "assets/rgb.txt")
    assert prototypes.shape[0] == 9
    assert sorted(prototypes.index) == RGB_FAMILIES  # the color named after the family
    assert prototypes["color_family"].notna().all()


def test_prototypes_satfaces(satfaces_qualia):
    prototypes = iq.derive_prototypes(satfaces_qualia, "assets/satfaces.txt")
    assert prototypes.shape[0] == 22
    assert prototypes.index.tolist() == sorted(satfaces_qualia["color_family"].unique())
    assert prototypes["color_family"].notna().all()
