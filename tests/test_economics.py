import pytest
from agroedge.economics import Scenario, calculate
def test_scenario_accounts_for_scouting_cost():
    r=calculate(Scenario(10,1.0,0.25,100,scouting_cost=80))
    assert r["baseline_cost"]==1000 and r["targeted_treatment_cost"]==250 and r["net_saving"]==670
def test_invalid_fraction_rejected():
    with pytest.raises(ValueError): calculate(Scenario(1,1.2,0.2,100))
def test_negative_cost_rejected():
    with pytest.raises(ValueError): calculate(Scenario(1,1,0.2,-1))
