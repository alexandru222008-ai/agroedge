import pytest
from agroedge.metrics import bootstrap_macro_f1


def test_bootstrap_ci_is_reproducible_and_contains_point_estimate():
    y = [0, 0, 1, 1, 2, 2, 0, 1, 2]
    p = [0, 0, 1, 2, 2, 2, 0, 1, 1]
    a = bootstrap_macro_f1(y, p, n_bootstrap=200, seed=7)
    b = bootstrap_macro_f1(y, p, n_bootstrap=200, seed=7)
    assert a == b
    assert a["lower_95"] <= a["estimate"] <= a["upper_95"]
    assert a["resamples"] == 200


def test_bootstrap_rejects_empty_input():
    with pytest.raises(ValueError):
        bootstrap_macro_f1([], [], n_bootstrap=200)


def test_bootstrap_requires_enough_resamples():
    with pytest.raises(ValueError):
        bootstrap_macro_f1([0, 1], [0, 1], n_bootstrap=10)
