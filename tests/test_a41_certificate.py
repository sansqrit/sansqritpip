"""AR-214: compiled circuits with a checkable list of steps."""
import copy
import json

import numpy as np
import pytest
from a41_circuits import random_circuit

from sansqrit.certificate_a41 import check_certificate, compile_with_proof
from sansqrit.errors import ResourceLimitExceeded, UnboundParameterError, ValidationError, VerificationError
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.parameters import Parameter


@pytest.mark.parametrize("seed", range(8))
def test_result_is_equal_and_the_certificate_holds_after_json(seed):
    c = random_circuit(4, 80, seed)
    cert = compile_with_proof(c)
    out = CircuitIR.from_dict(cert["result"])
    assert np.abs(out.unitary_matrix() - c.unitary_matrix()).max() < 1e-8
    report = cert["report"]
    assert report["after"]["gates"] < report["before"]["gates"] and report["steps"] == len(cert["steps"]) > 0
    assert report["compile_seconds"] > 0 and 0 <= report["error_bound"] < 1e-9
    checked = check_certificate(json.loads(json.dumps(cert)), source=c)
    assert checked["valid"] and checked["largest_window_qubits"] <= 3


def test_wide_circuit_is_checked_without_its_matrix():
    n = 200
    c = CircuitIR(n)
    for q in range(n - 1):
        c.h(q).cx(q, q + 1).cx(q, q + 1).h(q).t(q).t(q)
    cert = compile_with_proof(c)
    assert cert["report"]["after"]["gates"] == n - 1 and check_certificate(cert, source=c)["valid"]


def test_measurements_and_conditions_stay():
    c = CircuitIR(2, 1).h(0).h(0).h(0).measure(0, 0)
    c.append("X", [1], condition=(0, 1))
    c.append("X", [1])
    out = CircuitIR.from_dict(compile_with_proof(c)["result"])
    assert [i.name for i in out] == ["H", "measure", "X", "X"]


def _cert():
    c = CircuitIR(2).h(0).t(1).h(0).cx(0, 1).t(1)
    return c, compile_with_proof(c)


def _digest_again(cert, part):
    from sansqrit.certificate_a41 import _digest
    cert[part + "_digest"] = _digest(CircuitIR.from_dict(cert[part]))


def test_changes_are_noticed():
    c, good = _cert()
    assert check_certificate(good, source=c)["valid"]
    changes = []
    bad = copy.deepcopy(good)
    bad["result"]["instructions"].pop()
    changes.append(bad)  # digest
    bad = copy.deepcopy(bad)
    _digest_again(bad, "result")
    changes.append(bad)  # the steps do not give this result
    bad = copy.deepcopy(good)
    bad["steps"][-1]["insert"] = [["X", [0], []]]
    changes.append(bad)
    bad = copy.deepcopy(good)
    bad["steps"].pop()
    changes.append(bad)
    for key, value in (("at", 99), ("at", -1), ("remove", 0), ("insert", [["H", [5], []]]), ("insert", [["measure", [0], []]]),
                       ("insert", [["Rz", [0], [float("nan")]]]), ("insert", [["nothing", [0], []]]), ("insert", "H")):
        bad = copy.deepcopy(good)
        bad["steps"][0][key] = value
        changes.append(bad)
    bad = copy.deepcopy(good)
    bad["result"]["global_phase"] = 0.5
    _digest_again(bad, "result")
    changes.append(bad)
    for wrong in changes:
        with pytest.raises(VerificationError):
            check_certificate(wrong)
    with pytest.raises(VerificationError):
        check_certificate(good, source=CircuitIR(2).h(0))


def test_wrong_inputs_and_limits():
    for wrong in (None, {}, {"schema": "other"}):
        with pytest.raises(ValidationError):
            check_certificate(wrong)
    with pytest.raises(VerificationError):
        check_certificate({"schema": "sansqrit.rewrite-certificate/1"})
    with pytest.raises(ResourceLimitExceeded):
        check_certificate(_cert()[1], max_steps=1)
    with pytest.raises(ResourceLimitExceeded):
        compile_with_proof(CircuitIR(1).h(0).h(0), max_steps=0)
    with pytest.raises(ValidationError):
        compile_with_proof(CircuitIR(1), max_steps=-1)
    with pytest.raises(UnboundParameterError):
        compile_with_proof(CircuitIR(1).rz(Parameter("a"), 0))
