"""Shadow prices against the effect of really changing a limit."""
import numpy as np
import pytest

import sansqrit as sq
from sansqrit.problem.ir import ProblemIR
from sansqrit.solvers.highs import solve_highs


def problem(sense, shift=None):
    p = ProblemIR("diet", sense=sense)
    for v, top in (("a", 9), ("b", 8), ("c", 7)):
        p.add_variable(v, ub=top)
    s = 1 if sense == "min" else -1
    p.set_objective({"a": 2.0 * s, "b": 3.0 * s, "c": 1.5 * s})
    for name, coeffs, kind, rhs in (("energy", {"a": 1, "b": 2, "c": 1}, ">=", 14), ("fat", {"a": 1, "c": 2}, "<=", 13), ("total", {"a": 1, "b": 1, "c": 1}, "==", 11)):
        p.add_constraint(name, coeffs, kind, rhs + (1e-4 if name == shift else 0))
    return p


@pytest.mark.parametrize("sense", ["min", "max"])
def test_prices_are_the_effect_of_one_unit_more(sense):
    """Up to 2.0.0a24 the price of an at-least rule had the wrong sign."""
    base = solve_highs(problem(sense))
    effect = {n: (solve_highs(problem(sense, n)).objective - base.objective) / 1e-4 for n in ("energy", "fat", "total")}
    assert {n: base.duals[n] for n in effect} == pytest.approx(effect, abs=1e-5)
    assert abs(effect["energy"]) > 0.1  # the rule in question matters here
    assert (effect["energy"] > 0) == (sense == "min")


def test_the_registered_function_reports_the_same_prices():
    r = sq.run("optimization.linear_program", problem=problem("min"))
    assert r.solution["duals"] == pytest.approx(solve_highs(problem("min")).duals) and r.solution["duals"]["energy"] > 0
    assert np.isfinite(list(r.solution["duals"].values())).all()
