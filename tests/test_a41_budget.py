"""V2-130: every approximate mode gives a budget; the bounds are compared with exact values."""
import math

import numpy as np
import pytest
from a41_circuits import random_circuit
from scipy.linalg import expm

from sansqrit.budget_a41 import MODES, WITHOUT_RULE, Budget, error_budget, error_dashboard, trotter_bound
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.hierarchical import HierarchicalTensorEngine
from sansqrit.mps import MPSEngine
from sansqrit.planner_a31 import ENGINES, execute
from sansqrit.quantum.advanced import trotter_evolution
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.observables import PauliSum
from sansqrit.stabilizer_train_a40 import StabilizerTrain
from sansqrit.structures_a29 import Train


def test_every_approximate_engine_of_the_package_has_a_rule():
    approximate = {e.name for e in ENGINES.values() if not e.exact}
    assert approximate == {"train", "mps", "hierarchical", "noise"} and approximate <= set(MODES)


@pytest.mark.parametrize("seed", range(5))
def test_truncation_bound_covers_the_true_distance(seed):
    c = random_circuit(6, 60, seed, "H T Rz Rx CNOT CNOT".split())
    short = Train.from_circuit(c, max_bond=3, tolerance=0.0)
    b = error_budget(short)
    exact = c.statevector()
    got = short.to_dense()
    assert b.complete and b.terms[0].kind == "proven" and np.linalg.norm(got - exact) <= b.known_bound + 1e-9
    assert error_budget(StabilizerTrain.from_circuit(c, max_bond=2)).mode == "train"


@pytest.mark.parametrize("order", (1, 2))
@pytest.mark.parametrize("seed", range(6))
def test_trotter_bound_is_above_the_exact_error(order, seed):
    r = np.random.default_rng(seed)
    labels = {"".join(r.choice(list("IXYZ"), 3)): float(r.normal()) for _ in range(6)}
    h = PauliSum.from_list(list(labels.items()))
    for steps in (1, 4, 16):
        u = trotter_evolution(h, 0.7, steps=steps, order=order).unitary_matrix()
        exact = expm(-0.7j * h.to_matrix())
        phase = np.vdot(u, exact)
        error = np.linalg.norm(exact - u * phase / abs(phase), 2)
        b = error_budget("trotter", hamiltonian=h, time=0.7, steps=steps, order=order)
        assert b.complete and error <= b.known_bound + 1e-9


def test_sampling_bound_holds_in_repeated_runs():
    p = np.array([0.5, 0.2, 0.2, 0.1])
    r, fails = np.random.default_rng(1), 0
    for _ in range(300):
        counts = r.multinomial(200, p)
        b = error_budget("sampling", {format(k, "02b"): int(v) for k, v in enumerate(counts)})
        fails += 0.5 * np.abs(counts / 200 - p).sum() > b.known_bound
    assert fails <= 15 and b.confidence == pytest.approx(0.95)
    assert error_budget("sampling", shots=100, bits=200).known_bound == 1.0
    assert error_budget("sampling", shots=10**6, quantity="expectation").known_bound < 0.01
    assert not error_budget("sampling", shots=100, bits=2, origin="device").complete


def test_planner_answers():
    c = random_circuit(4, 30, 2, measure=True)
    b = error_budget(execute(c, "counts", shots=500, seed=1, engine="train", allow_approximate=True))
    assert {t.name for t in b.terms} >= {"sampling"} and b.complete and b.quantity.startswith("total variation")
    answer = execute(random_circuit(4, 30, 2), "expectation", observable={0: "Z"}, engine="dense")
    assert error_budget(answer).terms == () and error_budget(answer).known_bound == 0.0


def test_engines_that_record_no_bound_say_unknown():
    exact = MPSEngine(4)
    exact.apply("H", 0)
    exact.apply("CNOT", 0, 1)
    assert error_budget(exact).complete and error_budget(exact).known_bound == 0.0
    cut = MPSEngine(4, max_bond_dim=1)
    cut.apply("H", 0)
    cut.apply("CNOT", 0, 1)
    b = error_budget(cut)
    assert cut.dropped_cuts == 1 and cut.dropped_weight == pytest.approx(0.5) and not b.complete and "1 cuts" in b.unknown[0]
    assert error_budget(HierarchicalTensorEngine(12)).complete
    assert not error_budget(HierarchicalTensorEngine(12, max_bond_dim=2)).complete


def test_other_modes_surface_bound_and_unknown():
    cases = [("noise", ({"counts": {"0": 60, "1": 40}},), False), ("noise", ({"probabilities": [1.0]},), False),
             ("extrapolation", ({"standard_error": 0.01},), False), ("cancellation", ({"cancelled_error": 0.02},), False),
             ("cutting", ({"conservative_error_radius": 0.1, "confidence": 0.95},), True), ("synthesis", ([0.001, 0.002],), True)]
    for mode, args, complete in cases:
        b = error_budget(mode, *args)
        assert b.mode == mode and b.complete is complete and (b.terms or b.unknown), mode
    for name in WITHOUT_RULE:
        b = error_budget(name)
        assert not b.complete and not b.terms
    assert error_budget("synthesis", [0.001, 0.002]).known_bound == pytest.approx(0.003)


def test_low_rank_forms():
    from sansqrit.lowrank_a35 import CrossTrain, TreeTensor
    tree = TreeTensor.of(np.random.default_rng(0).random((4, 4, 4)), tolerance=0.1)
    assert error_budget(tree).complete and error_budget(tree).known_bound == tree.error_bound
    cross = CrossTrain((), 0.01, 5, True)
    assert not error_budget(cross).complete


def test_dashboard_shows_unknown_and_escapes():
    budgets = [error_budget("extrapolation", {"standard_error": 0.01}), error_budget("synthesis", [0.001]), Budget("<m>", "q", (), ("<script>",))]
    text = error_dashboard(budgets)
    assert "UNKNOWN" in text and "+ unknown" in text and "INCOMPLETE" in text and "complete" in text
    page = error_dashboard(budgets, format="html")
    assert "&lt;script&gt;" in page and "<script>" not in page and "UNKNOWN" in page
    assert budgets[0].to_dict()["complete"] is False


def test_wrong_inputs_and_limits():
    for args, options in ((("nothing",), {}), ((3,), {}), (("sampling",), {"shots": 0, "bits": 1}), (("sampling",), {"shots": 10}),
                          (("sampling",), {"shots": 10, "bits": 1, "delta": 0}), (("sampling",), {"shots": 10, "bits": 1, "origin": "x"}),
                          (("sampling", {}), {}), (("synthesis", [-1.0]), {}), (("extrapolation", {"standard_error": math.nan}), {})):
        with pytest.raises(ValidationError):
            error_budget(*args, **options)
    with pytest.raises(ValidationError):
        error_dashboard([])
    with pytest.raises(ValidationError):
        error_dashboard([Budget("a", "b")], format="pdf")
    h = PauliSum.from_list([("X", 1.0), ("Z", 1.0)])
    with pytest.raises(ValidationError):
        trotter_bound(h, 1.0, order=3)
    with pytest.raises(ResourceLimitExceeded):
        trotter_bound(h, 1.0, max_terms=1)
    assert trotter_bound(PauliSum.from_list([("ZZ", 1.0), ("ZI", 1.0)]), 1.0) == 0.0
