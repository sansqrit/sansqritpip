"""Error cancellation against density matrices computed here, and the policy on both sides of each limit."""
import math
from itertools import product

import numpy as np
import pytest

from sansqrit.cancel_a33 import MitigationPolicy, cancel_errors, cancellation_cost, depolarizing, inverse_weights
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.observables import PauliSum
from sansqrit.quantum.simulator import apply_matrix, instruction_matrix

P = {"I": np.eye(2, dtype=complex), "X": np.array([[0, 1], [1, 0]], complex), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0 + 0j, -1])}
ONE, TWO = {"X": 0.01, "Y": 0.005, "Z": 0.03}, {"XI": 0.02, "ZZ": 0.03, "YX": 0.01, "IZ": 0.015}
ERRORS = {"H": ONE, "Rx": ONE, "CNOT": TWO}


def circuit():
    c = CircuitIR(3)
    for q in range(3):
        c.append("H", [q])
    return c.append("CNOT", [2, 0]).append("Rx", [0], [0.7]).append("CNOT", [0, 1]).append("Rx", [1], [1.9]).append("CNOT", [1, 2]).append("Rx", [2], [-0.4])


def density(c, *channels):
    """Density matrix with the given Pauli channels (possibly with negative weights) after every gate."""
    n = c.n_qubits
    whole = lambda m, qs: np.stack([apply_matrix(col, n, m, qs) for col in np.eye(2**n, dtype=complex)], axis=1)
    rho = np.zeros((2**n, 2**n), complex)
    rho[0, 0] = 1
    for i in c:
        u = whole(instruction_matrix(i), tuple(i.qubits))
        rho = u @ rho @ u.conj().T
        for channel in channels:
            weights, new = channel[i.name], 0
            for word, w in weights.items():
                m = np.eye(2**n)
                for ch, q in zip(word, i.qubits):
                    m = whole(P[ch], (q,)) @ m
                new = new + w * m @ rho @ m.conj().T
            rho = new
    return rho


def loudest(c):
    """The Pauli word with the largest noiseless mean: a zero mean would hide every error."""
    rho = density(c)
    means = {w: np.trace(PauliSum(3, {w: 1.0}).to_matrix() @ rho).real for w in map("".join, product("IXYZ", repeat=3)) if w != "III"}
    word = max(means, key=lambda w: abs(means[w]))
    assert abs(means[word]) > 0.5
    return PauliSum(3, {word: 1.0})


def full(errors):
    return {k: {**v, "I" * len(next(iter(v))): 1 - sum(v.values())} for k, v in errors.items()}


def test_the_weights_undo_the_noise_exactly():
    for errors, k in ((ONE, 1), (TWO, 2)):
        q = inverse_weights(errors, k)
        p = {**errors, "I" * k: 1 - sum(errors.values())}
        assert sum(q.values()) == pytest.approx(1) and min(q.values()) < 0
        for word in product("IXYZ", repeat=k):  # every observable: shrunk by the noise, restored by the weights
            commute = lambda a: (-1) ** sum(x != "I" and y != "I" and x != y for x, y in zip(a, word))
            assert sum(v * commute(a) for a, v in p.items()) * sum(v * commute(a) for a, v in q.items()) == pytest.approx(1)
    one = inverse_weights({"X": 0.1}, 1)
    assert one == pytest.approx({"I": 0.9 / 0.8, "X": -0.1 / 0.8}) and cancellation_cost(CircuitIR(1).h(0).h(0), {"H": {"X": 0.1}}) == pytest.approx(1.25**2)
    c = circuit()
    ideal = density(c)
    undone = density(c, full(ERRORS), {"H": inverse_weights(ONE, 1), "Rx": inverse_weights(ONE, 1), "CNOT": inverse_weights(TWO, 2)})
    assert np.allclose(undone, ideal) and not np.allclose(density(c, full(ERRORS)), ideal, atol=0.02)


def test_the_simulated_estimate_has_no_bias_and_shows_its_price():
    c, o = circuit(), PauliSum(3, {"ZZI": 1.0, "IXY": -0.5, "XIX": 0.8})
    m, pulls = o.to_matrix(), []
    noisy, ideal = np.trace(m @ density(c, full(ERRORS))).real, np.trace(m @ density(c)).real
    assert abs(noisy - ideal) > 0.05
    for seed in range(4):
        r = cancel_errors(c, o, ERRORS, samples=60_000, seed=seed)
        assert r["ideal"] == pytest.approx(ideal) and abs(r["raw"] - noisy) < 4.5 * r["raw_error"] and abs(r["raw"] - ideal) > 6 * r["raw_error"]
        assert 1.5 < r["variance_growth"] < 1.3 * r["cost"] ** 2
        pulls.append((r["cancelled"] - ideal) / r["cancelled_error"])
    assert max(map(abs, pulls)) < 4 and r["cost"] == pytest.approx(cancellation_cost(c, ERRORS))


def test_wrong_noise_data_leave_a_bias_of_the_expected_size():
    c = circuit()
    o = loudest(c)
    real = {k: {w: 2 * p for w, p in v.items()} for k, v in ERRORS.items()}  # twice as strong as believed
    left = np.trace(o.to_matrix() @ density(c, full(real), {"H": inverse_weights(ONE, 1), "Rx": inverse_weights(ONE, 1), "CNOT": inverse_weights(TWO, 2)})).real
    r = cancel_errors(c, o, ERRORS, true=real, samples=150_000, seed=3)
    assert abs(r["cancelled"] - left) < 4.5 * r["cancelled_error"] and abs(left - r["ideal"]) > 5 * r["cancelled_error"]
    assert abs(left - r["ideal"]) < abs(r["raw"] - r["ideal"])  # still better than nothing in this case


def test_the_policy_decides_by_its_limits():
    c = circuit()
    weak, some = depolarizing(c, 1e-6, 1e-5), depolarizing(c, 0.002, 0.01)
    p = MitigationPolicy(max_growth=2.0, max_age_hours=12)
    decide = lambda errors=some, policy=p, **k: policy.decide(c, errors, **{"shots": 100_000, "target": 0.02, "age_hours": 1, **k})
    assert decide(weak)["use"] == "none"
    r = decide()
    assert r["use"] == "cancellation" and r["growth"] == pytest.approx(cancellation_cost(c, some) ** 2) and r["damage"] == pytest.approx(1 - 0.998**6 * 0.99**3)
    # the promise holds in simulation
    s = cancel_errors(c, loudest(c), some, samples=100_000, seed=1)
    assert s["cancelled_error"] <= 1.05 * r["predicted_error"] and abs(s["cancelled"] - s["ideal"]) < 0.02 < abs(s["raw"] - s["ideal"])
    old = decide(age_hours=13)
    assert old["use"] == "extrapolation" and "13 hours old" in old["reason"] and old["predicted_error"] is None
    strict = MitigationPolicy(allowed=("none", "cancellation"), max_growth=1.01)
    assert decide(policy=strict)["use"] == "refuse" and "multiplies the shots" in decide(policy=strict)["reason"]
    few = decide(policy=MitigationPolicy(allowed=("cancellation",)), shots=100)
    assert few["use"] == "refuse" and "needs" in few["reason"]
    heavy = decide(depolarizing(c, 0.1, 0.3))
    assert heavy["use"] == "refuse" and "too many runs" in heavy["reason"]
    assert MitigationPolicy.from_json(p.to_json()) == p


def test_wrong_input_is_refused():
    c, o = circuit(), PauliSum(3, {"ZZI": 1.0})
    for f in (lambda: inverse_weights({"XX": 0.1}, 1), lambda: inverse_weights({"X": 0.7, "Z": 0.6}, 1), lambda: inverse_weights({"X": 0.5}, 1), lambda: cancel_errors(c, o, ERRORS, samples=1), lambda: cancel_errors(c, PauliSum(2, {"ZZ": 1.0}), ERRORS),
              lambda: MitigationPolicy(allowed=("magic",)), lambda: MitigationPolicy(max_growth=0.5), lambda: MitigationPolicy.from_json("{}"), lambda: MitigationPolicy().decide(c, ERRORS, shots=0, target=1, age_hours=0)):
        with pytest.raises(ValidationError):
            f()
    with pytest.raises(FeatureNotAvailableError):
        cancel_errors(CircuitIR(3, 1).h(0).measure(0, 0), o, ERRORS)
    with pytest.raises(ResourceLimitExceeded):
        cancel_errors(CircuitIR(11).h(0), PauliSum(11, {"Z" * 11: 1.0}), ERRORS)
    assert math.isinf(MitigationPolicy().decide(CircuitIR(1).h(0), {"H": {"X": 0.5}}, shots=100, target=0.1, age_hours=0)["growth"])
