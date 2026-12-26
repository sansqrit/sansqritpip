"""Braket: local runs are real; the cloud path is only ever exercised against a stand-in."""
import os
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

import sansqrit as sq
from sansqrit import interop
from sansqrit.braket_a23 import braket_ticket, run_braket
from sansqrit.errors import FeatureNotAvailableError, SecurityError, ValidationError

ARN = "arn:aws:braket:::device/quantum-simulator/amazon/sv1"
needs_braket = pytest.mark.skipif(find_spec("braket") is None, reason="needs the Amazon Braket SDK")


def bell():
    return sq.CircuitIR(3, 3).h(0).cx(0, 1).x(2).measure([0, 1, 2], [1, 2, 0])


@needs_braket
def test_local_end_to_end():
    exact = run_braket(bell(), shots=0)["probabilities"]
    assert exact == pytest.approx({"001": 0.5, "111": 0.5})
    counts = run_braket(bell(), shots=2000)["counts"]
    assert set(counts) == {"001", "111"} and sum(counts.values()) == 2000 and abs(counts["001"] - 1000) < 200


@pytest.fixture
def cloud(monkeypatch):
    """A stand-in for braket.aws that records submissions and answers in Braket's bit order (qubit 0 first)."""
    sent = []

    class AwsDevice:
        def __init__(self, arn):
            self.arn = arn

        def run(self, program, *args, **options):
            sent.append((self.arn, program, args, options))
            return SimpleNamespace(id="task-1", result=lambda: SimpleNamespace(measurement_counts={"011": 6, "110": 4}))
    real = interop._need
    monkeypatch.setattr(interop, "_need", lambda module, *a: SimpleNamespace(AwsDevice=AwsDevice) if module == "braket.aws" else real(module, *a))
    return sent


@needs_braket
def test_cloud_needs_the_exact_ticket(cloud):
    with pytest.raises(SecurityError, match="nothing was submitted.*paid task.*100 shots") as e:
        run_braket(bell(), device=ARN, shots=100)
    ticket = braket_ticket(bell(), ARN, 100)
    assert ticket in str(e.value) and cloud == []
    for change in ({"shots": 101}, {"device": ARN + "x"}, {"confirm": True}, {"confirm": "yes"}):
        with pytest.raises(SecurityError):
            run_braket(bell(), **{"device": ARN, "shots": 100, "confirm": ticket, **change})
    with pytest.raises(SecurityError):
        run_braket(sq.CircuitIR(1).h(0), device=ARN, shots=100, confirm=ticket)
    assert cloud == []
    out = run_braket(bell(), device=ARN, shots=100, confirm=ticket, s3_folder=("bucket", "prefix"))
    assert len(cloud) == 1 and cloud[0][0] == ARN and cloud[0][2] == (("bucket", "prefix"),) and cloud[0][3] == {"shots": 100}
    assert out["counts"] == {"101": 6, "110": 4} and out["scope"] == "cloud task" and out["task"] == "task-1"


@needs_braket
def test_unsupported_circuits_are_refused_before_a_ticket(cloud):
    with pytest.raises(FeatureNotAvailableError):
        run_braket(sq.CircuitIR(1, 1).h(0).measure(0, 0).h(0), device=ARN)
    assert cloud == []


@pytest.mark.skipif(not (os.environ.get("SANSQRIT_BRAKET_SMOKE_ARN") and os.environ.get("SANSQRIT_BRAKET_SMOKE_TICKET")),
                    reason="starts a paid AWS task; set SANSQRIT_BRAKET_SMOKE_ARN and SANSQRIT_BRAKET_SMOKE_TICKET to run it")
def test_cloud_smoke():
    counts = run_braket(bell(), device=os.environ["SANSQRIT_BRAKET_SMOKE_ARN"], shots=100, confirm=os.environ["SANSQRIT_BRAKET_SMOKE_TICKET"])["counts"]
    assert sum(counts.values()) == 100


def test_bad_devices():
    for device in ("sv1", "arn:aws:s3:::bucket", None, ""):
        with pytest.raises(ValidationError, match="ARN"):
            run_braket(bell(), device=device)
    with pytest.raises(ValidationError, match="no confirmation"):
        run_braket(bell(), confirm="x")
