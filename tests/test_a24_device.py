"""Device records against closed forms and Qiskit Aer; backend filtering."""
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
import math

import numpy as np
import pytest

import sansqrit as sq
from sansqrit.device_a24 import BackendOffer, CalibrationWarning, DeviceRecord, choose_backend, emulate_device, local_offers
from sansqrit.device_profile import DeviceProfile
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.provider_contracts import ProviderCapability

NOW = datetime(2026, 12, 23, 12, tzinfo=timezone.utc)
BASIS = ("I", "X", "SX", "Rz", "CNOT", "H")


def record(n=3, errors=None, readout=(0.0, 0.0), t1=1e-4, t2=8e-5, measured=None, **durations):
    d = {"I": 1e-6, "X": 5e-8, "SX": 5e-8, "Rz": 1e-9, "CNOT": 4e-7, "H": 5e-8, **durations}
    p = DeviceProfile("test-line", n, BASIS, tuple((q, q + 1) for q in range(n - 1)), d, (t1,) * n, (t2,) * n, errors or {}, measured is None, measured)
    return DeviceRecord("example", "1.2", p, (tuple(readout),) * n)


def test_relaxation_follows_the_closed_forms():
    one = emulate_device(sq.CircuitIR(1).x(0).append("I", [0]), record(1, X=1e-12), compile=False)
    assert one["probabilities"]["1"] == pytest.approx(math.exp(-1e-6 / 1e-4), abs=1e-7)
    plus = emulate_device(sq.CircuitIR(1).h(0).append("I", [0]), record(1, H=1e-12), compile=False)
    assert abs(plus["density_matrix"][0, 1]) == pytest.approx(0.5 * math.exp(-1e-6 / 8e-5), abs=1e-7)


def test_idle_qubits_relax_while_others_work():
    c = sq.CircuitIR(2).x(0).append("I", [1]).append("I", [1]).cx(1, 0)
    quiet = emulate_device(c, record(2, X=1e-12, CNOT=1e-12, I=1e-5), compile=False)
    # Qubit 0 is flipped as late as possible, so it hardly waits; flipped first and kept waiting by a barrier it decays.
    wait = emulate_device(sq.CircuitIR(2).x(0).barrier().append("I", [1]).append("I", [1]), record(2, X=1e-12, I=1e-5), compile=False)
    assert quiet["probabilities"]["01"] == pytest.approx(1, abs=1e-6)
    assert wait["probabilities"]["01"] == pytest.approx(math.exp(-2e-5 / 1e-4), abs=1e-6)


@pytest.mark.parametrize("name,qubits,error", [("X", (0,), 2e-3), ("CNOT", (0, 1), 1.5e-2), ("CNOT", (0, 1), 0.0)])
def test_gate_channels_are_complete_and_have_the_stated_error(name, qubits, error):
    r = record(2, errors={name: error})
    ks = r.gate_channel(name, qubits)
    d = 1 << len(qubits)
    assert np.allclose(sum(k.conj().T @ k for k in ks), np.eye(d), atol=1e-10)
    infidelity = 1 - (sum(abs(np.trace(k)) ** 2 for k in ks) / d + 1) / (d + 1)
    floor = 1 - (sum(abs(np.trace(k)) ** 2 for k in record(2).gate_channel(name, qubits)) / d + 1) / (d + 1)
    assert infidelity == pytest.approx(max(error, floor), abs=1e-9) and floor > 0  # relaxation alone sets a lower limit


def test_readout_errors_and_measurement_order():
    r = emulate_device(sq.CircuitIR(2, 2).x(0).measure([0, 1], [1, 0]), record(2, readout=(0.02, 0.1), X=1e-12), compile=False)
    p = r["probabilities"]
    assert p == pytest.approx({"10": 0.9 * 0.98, "11": 0.9 * 0.02, "00": 0.1 * 0.98, "01": 0.1 * 0.02}, abs=1e-7)
    assert r["calibration"] == "synthetic" and "synthetic" in r["scope"]


@pytest.mark.skipif(find_spec("qiskit_aer") is None, reason="needs Qiskit Aer")
def test_the_same_noise_in_aer():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Kraus
    from qiskit_aer import AerSimulator
    r = record(3, errors={"H": 1e-3, "CNOT": 1e-2, "X": 5e-4})
    c = sq.CircuitIR(3).h(0).cx(0, 1).cx(1, 2).x(0)
    from sansqrit.device_profile import thermal_relaxation
    from sansqrit.routing_a22 import timeline
    qc = QuantumCircuit(3)
    for s in timeline(c, r.profile.durations_seconds)["segments"]:
        q = tuple(s.qubits)
        if s.kind == "idle":
            qc.append(Kraus(thermal_relaxation(s.duration, 1e-4, 8e-5)), q)
            continue
        getattr(qc, {"H": "h", "X": "x", "CNOT": "cx"}[s.instruction.name])(*q)
        qc.append(Kraus(r.gate_channel(s.instruction.name, q)), q[::-1])  # Qiskit lists the least significant qubit first
    qc.save_density_matrix()
    want = np.asarray(AerSimulator(method="density_matrix").run(qc).result().data()["density_matrix"])
    assert np.allclose(emulate_device(c, r, compile=False)["density_matrix"], want, atol=1e-9)


def test_calibration_age():
    old = record(2, measured=(NOW - timedelta(hours=30)).isoformat())
    c = sq.CircuitIR(1).x(0)
    with pytest.raises(ValidationError, match="30.0 hours old; the limit is 24.0"):
        emulate_device(c, old, now=NOW)
    with pytest.warns(CalibrationWarning, match="30.0 hours old"):
        out = emulate_device(c, old, now=NOW, on_stale="warn")
    assert out["calibration"] == "measured" and out["calibration_age_seconds"] == 30 * 3600 and "not a device run" in out["scope"]
    assert old.check_age(max_age_seconds=31 * 3600, now=NOW) == 30 * 3600 and record().check_age(max_age_seconds=0, now=NOW) is None
    with pytest.raises(ValidationError, match="future"):
        old.check_age(max_age_seconds=1e9, now=NOW - timedelta(days=9), on_stale="warn")


def test_records_round_trip_and_changes_are_noticed():
    r = record(2, errors={"X": 1e-3}, readout=(0.01, 0.02), measured=NOW.isoformat())
    m = r.manifest()
    assert DeviceRecord.from_manifest(m) == r and m["kind"] == "measured"
    relabelled = record(2).manifest()
    relabelled["kind"] = "measured"
    for bad in (relabelled, {**m, "version": "9"}, {**m, "extra": 1}, {k: v for k, v in m.items() if k != "profile"}):
        with pytest.raises(ValidationError):
            DeviceRecord.from_manifest(bad)
    with pytest.raises(ValidationError):
        DeviceRecord("", "1", r.profile, r.readout)
    with pytest.raises(ValidationError):
        DeviceRecord("a", "1", r.profile, ((0.1, 1.2),) * 2)


def test_what_the_emulator_refuses():
    r = record(3)
    with pytest.raises(FeatureNotAvailableError):
        emulate_device(sq.CircuitIR(1, 1).h(0).measure(0, 0).h(0), r)
    with pytest.raises(ResourceLimitExceeded):
        emulate_device(sq.CircuitIR(4), r)
    with pytest.raises(ValidationError, match="not a gate"):
        emulate_device(sq.CircuitIR(1).t(0), r, compile=False)
    far = emulate_device(sq.CircuitIR(3).h(0).cx(0, 2), r)  # compiled: routed along the line
    assert sum(far["probabilities"].values()) == pytest.approx(1) and far["probabilities"]["000"] > 0.45 and far["probabilities"]["101"] > 0.45


def offer(name="cloud", task=0.3, shot=0.001, queue=60.0, qubits=20, **k):
    cap = ProviderCapability(name, "1", qubits, 1000, 10000, ("H", "CNOT", "X"), local=False)
    return BackendOffer("example", cap, task, shot, queue_seconds=queue, observed_at=k.pop("at", NOW.isoformat()), source="test", **k)


def test_choosing_a_backend_gives_every_reason():
    c = sq.CircuitIR(3).h(0).cx(0, 1).cx(1, 2)
    offers = [offer("cheap", 0.1), offer("dear", 9.0), offer("small", qubits=2), offer("busy", queue=7200.0), offer("unpriced", None, None), offer("silent", queue=None),
              offer("euro", currency="EUR"), offer("old", at=(NOW - timedelta(days=3)).isoformat()), *local_offers()]
    r = choose_backend(c, offers, shots=100, max_cost=1.0, max_wait_seconds=600, now=NOW)
    assert [x["backend"] for x in r["accepted"]] == ["statevector-reference", "weighted-dd", "cheap"] and r["accepted"][-1]["cost"] == pytest.approx(0.2)
    why = {x["backend"]: " ".join(x["reasons"]) for x in r["rejected"]}
    for name, text in {"dear": "costs 9.1", "small": "envelope", "busy": "queue of 7200", "unpriced": "price is unknown", "silent": "queue is unknown", "euro": "EUR", "old": "72.0 hours old"}.items():
        assert text in why[name]
    assert [x["backend"] for x in choose_backend(c, offers, now=NOW)["accepted"]] == ["statevector-reference", "weighted-dd"]  # nothing paid by default
    assert "unsupported gate T" in choose_backend(sq.CircuitIR(1).t(0), [offer()], max_cost=None, now=NOW)["rejected"][0]["reasons"][0]


def test_a_device_offer_is_checked_after_compiling_for_it():
    cap = ProviderCapability("line", "1", 3, 1000, 10000, BASIS, local=False)
    stale = (NOW - timedelta(days=2)).isoformat()
    offers = [BackendOffer("example", cap, 0.0, 0.0, queue_seconds=1.0, observed_at=NOW.isoformat(), device=d) for d in (record(3), record(3, measured=stale))]
    r = choose_backend(sq.CircuitIR(3).cz(0, 2), offers, now=NOW)
    assert len(r["accepted"]) == 1 and "calibration is 48.0 hours old" in r["rejected"][0]["reasons"][0]
    assert offers[0].manifest()["device"]["kind"] == "synthetic"
    with pytest.raises(ValidationError, match="observed"):
        BackendOffer("example", cap, 1.0, 0.0)
