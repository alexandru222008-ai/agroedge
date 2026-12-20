import pytest
from agroedge.prepare_data import split_counts


def test_split_counts_are_non_empty_for_minimum_class_size():
    assert split_counts(3) == (1, 1, 1)


def test_split_counts_for_normal_class_size():
    train, val, test = split_counts(100)
    assert (train, val, test) == (70, 15, 15)


def test_split_counts_reject_too_few_images():
    with pytest.raises(ValueError):
        split_counts(2)


def test_split_counts_reject_invalid_fractions():
    with pytest.raises(ValueError):
        split_counts(10, 0.8, 0.2)
