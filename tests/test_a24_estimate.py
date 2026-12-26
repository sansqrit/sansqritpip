"""Resource estimates, shot budgets and the business case, against hand calculation and simulation."""
import math

import numpy as np
import pytest

import sansqrit as sq
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.estimate_a24 import COSTS, business_case, estimate_resources, logical_counts, shot_budget
from sansqrit.quantum import Parameter


def test_logical_counts_by_hand():
    c = sq.CircuitIR(3, 1).h(0).t(0).append("Tdg", [1]).ccx(0, 1, 2).rz(math.pi / 4, 0).rz(math.pi / 2, 0).rz(0.3, 1).cp(0.7, 0, 1).append("RZZ", [0, 1], [0.2]).measure(0, 0)
    n = logical_counts(c)
    assert (n["t_gates"], n["rotations"], n["qubits"], n["measurements"]) == (1 + 1 + 7 + 1, 1 + 3 + 1, 3, 1)
    assert logical_counts(sq.CircuitIR(2).h(0).cx(0, 1).append("ECR", [0, 1]))["t_gates"] == 0
    assert logical_counts(sq.CircuitIR(1).append("U3", [0], [0.0, 0.3, 0.4]))["rotations"] == 1
    assert logical_counts(sq.CircuitIR(1).unitary(np.diag([1, np.exp(0.25j * math.pi)]), [0]))["t_gates"] == 1
    with pytest.raises(ValidationError):
        logical_counts(sq.CircuitIR(1).rx(Parameter("a"), 0))


def test_physical_estimate_by_hand():
    c = sq.CircuitIR(2)
    for _ in range(50):
        c.t(0).cx(0, 1)
    r = estimate_resources(c, physical_error=(1e-3,) * 3, cycle_seconds=(1e-6,) * 3, failure_budget=0.01)
    x = r["physical"]["nominal"]
    tiles = 2 * 2 + 4 + 1
    d = next(d for d in range(3, 99, 2) if tiles * 50 * d * 0.1 * 0.1 ** ((d + 1) / 2) <= 0.005)
    assert (x["tiles"], x["code_distance"], x["data_qubits"], x["t_gates"]) == (tiles, d, tiles * 2 * d * d, 50)
    assert x["seconds_per_shot"] == pytest.approx(50 * d * 1e-6) and x["physical_qubits"] == x["data_qubits"] + x["factory_qubits"] and x["factory_qubits"] > 0
    assert r["logical"]["error_per_rotation"] is None and r["range"]["t_gates"] == [50, 50]


def test_the_range_orders_and_names_its_assumptions():
    c = sq.CircuitIR(4).h(0)
    for q in range(3):
        c.rz(0.1 + q, q).cx(q, q + 1)
    r = estimate_resources(c, precision=0.01)
    low, mid, high = (r["physical"][k] for k in ("low", "nominal", "high"))
    for k in ("physical_qubits", "seconds", "code_distance", "t_gates"):
        assert low[k] <= mid[k] <= high[k]
    share = 1e-3 / 3
    assert mid["t_gates"] == math.ceil(9 * math.log2(1 / share)) and high["t_gates"] == math.ceil(3 * (10 + 4 * math.log2(1 / share)))
    assert r["shots"] == r["shot_budget"]["shots"] == math.ceil(2 * math.log(40) / 1e-4) and mid["seconds"] == mid["seconds_per_shot"] * r["shots"]
    assert any("Selinger" in a for a in r["assumptions"]) and any("not measurements" in a for a in r["assumptions"])
    smaller = estimate_resources(c, failure_budget=1e-6)
    assert smaller["physical"]["nominal"]["code_distance"] > mid["code_distance"]


def test_bad_settings():
    c = sq.CircuitIR(1).t(0)
    for bad in ({"physical_error": (1e-3, 1e-3, 2e-2)}, {"physical_error": (2e-3, 1e-3, 3e-3)}, {"failure_budget": 0}, {"synthesis_error": 2}, {"cycle_seconds": (0, 1, 1)}, {"shots": 0}):
        with pytest.raises(ValidationError):
            estimate_resources(c, **bad)
    with pytest.raises(ResourceLimitExceeded):
        estimate_resources(c, physical_error=(1e-3, 1e-3, 9.9e-3))


@pytest.mark.parametrize("p,variance", [(0.5, None), (0.97, 4 * 0.97 * 0.03)])
def test_shot_budgets_keep_their_promise(p, variance):
    """Results of +1 or -1: over many repeated experiments the error exceeds the precision more rarely than allowed."""
    b = shot_budget(0.05, variance=variance, failure_probability=0.1)
    means = 2 * np.random.default_rng(1).binomial(b["shots"], p, size=20000) / b["shots"] - 1
    assert np.mean(np.abs(means - (2 * p - 1)) > 0.05) <= 0.1
    assert b["rule"] == ("Hoeffding" if variance is None else "Bernstein") and b["shots"] <= shot_budget(0.05, failure_probability=0.1)["shots"]


def test_shot_budget_settings():
    for bad in ({"precision": 0}, {"precision": 0.1, "value_range": (1, 1)}, {"precision": 0.1, "variance": 1.5}, {"precision": 0.1, "failure_probability": 1}):
        with pytest.raises(ValidationError):
            shot_budget(**bad)


ZERO = dict.fromkeys([*COSTS["one_time"], *COSTS["per_year"], "benefit_per_year"], 0)
OLD = {**ZERO, "licences": 40, "staff": 60, "error_losses": 50}
NEW = {**ZERO, "implementation": 80, "training": 20, "licences": 50, "staff": 30, "error_losses": 10}


def test_business_case_by_hand():
    r = business_case(OLD, NEW, years=3, discount_rate=0.1)
    assert r["net_advantage"] == pytest.approx(-100 + 60 / 1.1 + 60 / 1.21 + 60 / 1.331)
    assert r["payback_years"] == pytest.approx(100 / 60) and r["total_cost"] == {"incumbent": 450, "candidate": 370} and r["verdict"] == "candidate"
    assert business_case(OLD, NEW, years=1)["verdict"] == "incumbent" and business_case(OLD, NEW, years=1)["payback_years"] is None
    assert business_case(OLD, OLD)["verdict"] == "equal"


def test_uncertain_costs_can_leave_the_decision_open():
    r = business_case(OLD, NEW, uncertainty={"implementation": (60, 200), "error_losses": (5, 12)})
    assert r["verdict"].startswith("undecided") and r["net_advantage_range"][0] < 0 < r["net_advantage_range"][1]
    assert r["drivers"][0]["item"] == "implementation" and r["drivers"][0]["decides"] and not r["drivers"][1]["decides"]
    assert business_case(OLD, NEW, uncertainty={"implementation": (60, 90)})["verdict"] == "candidate"


def test_no_cost_can_be_left_out():
    with pytest.raises(ValidationError, match="candidate: missing training"):
        business_case(OLD, {k: v for k, v in NEW.items() if k != "training"})
    for bad in ({**NEW, "hidden": 1}, {**NEW, "staff": -1}, {**NEW, "staff": float("nan")}, {**NEW, "staff": True}):
        with pytest.raises(ValidationError):
            business_case(OLD, bad)
    with pytest.raises(ValidationError):
        business_case(OLD, NEW, uncertainty={"staff": (40, 50)})
