import pytest

from agroedge.economics import Scenario, calculate


def test_scenario_uses_project_economic_calculator():
    result = calculate(Scenario(
        area_ha=10,
        blanket_fraction=1.0,
        treated_fraction=0.20,
        cost_per_ha=500,
        scouting_cost=300,
    ))
    assert result["baseline_cost"] == 5000
    assert result["targeted_treatment_cost"] == 1000
    assert result["gross_difference"] == 4000
    assert result["net_saving"] == 3700


def test_negative_area_is_rejected():
    with pytest.raises(ValueError):
        calculate(Scenario(-1, 1.0, 0.2, 10))


def test_treatment_fraction_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        calculate(Scenario(1, 1.1, 0.2, 10))
