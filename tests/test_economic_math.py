def scenario(area, affected_pct, blanket_pct, cost_per_ha):
    if area < 0 or cost_per_ha < 0 or not 0 <= affected_pct <= 100 or not 0 <= blanket_pct <= 100:
        raise ValueError("Invalid scenario inputs")
    target = area * affected_pct / 100
    blanket = area * blanket_pct / 100
    return target, blanket, max(0, (blanket-target)*cost_per_ha)

def test_example_math():
    target, blanket, saving = scenario(10, 20, 100, 500)
    assert target == 2
    assert blanket == 10
    assert saving == 4000

def test_reject_negative_area():
    try: scenario(-1, 10, 100, 10)
    except ValueError: return
    assert False, "negative area should be rejected"
