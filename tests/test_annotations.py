"""Tests for Oxford-IIIT Pet annotation parsing."""

import pytest

from edgebench.data.annotations import read_annotations


def test_read_annotations(tmp_path):
    path = tmp_path / "trainval.txt"
    path.write_text("# sample\nAbyssinian_1 1 1 1\nbeagle_2 13 2 1\n", encoding="utf-8")
    records = read_annotations(path)
    assert len(records) == 2
    assert records[0].image_id == "Abyssinian_1"
    assert records[0].class_index == 0
    assert records[1].species_id == 2


@pytest.mark.parametrize(
    "content",
    ["", "cat_1 1 1", "cat_1 x 1 1", "cat_1 38 1 1", "cat_1 1 3 1", "cat_1 1 1 1\ncat_1 1 1 1"],
)
def test_invalid_annotations_are_rejected(tmp_path, content):
    path = tmp_path / "test.txt"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        read_annotations(path)
