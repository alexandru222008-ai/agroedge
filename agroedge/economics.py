"""Transparent scenario arithmetic; not a pesticide recommendation."""
from dataclasses import dataclass
@dataclass(frozen=True)
class Scenario:
    area_ha: float
    blanket_fraction: float
    treated_fraction: float
    cost_per_ha: float
    scouting_cost: float = 0.0
    other_cost: float = 0.0
def calculate(s: Scenario) -> dict:
    vals=(s.area_ha,s.blanket_fraction,s.treated_fraction,s.cost_per_ha,s.scouting_cost,s.other_cost)
    if any(v < 0 for v in vals): raise ValueError("Inputs must be non-negative.")
    if s.area_ha <= 0: raise ValueError("Area must be positive.")
    if not 0 <= s.blanket_fraction <= 1 or not 0 <= s.treated_fraction <= 1:
        raise ValueError("Treatment fractions must be between 0 and 1.")
    baseline=s.area_ha*s.blanket_fraction*s.cost_per_ha
    treatment=s.area_ha*s.treated_fraction*s.cost_per_ha
    incremental=s.scouting_cost+s.other_cost
    net=baseline-treatment-incremental
    return {"baseline_cost":round(baseline,2),"targeted_treatment_cost":round(treatment,2),
      "incremental_cost":round(incremental,2),"gross_difference":round(baseline-treatment,2),
      "net_saving":round(net,2),"saving_percent":round(net/baseline*100,2) if baseline else None,
      "roi_percent":round(net/incremental*100,2) if incremental else None,
      "warning":"Scenario arithmetic only; not proof of safe treatment reduction or measured savings."}
