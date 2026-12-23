"""Calibrations: reading, gaps, age, history, repeated runs, and a model against measurements."""
import copy
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from sansqrit.calibration_a34 import Calibration, CalibrationBook, Reading, compare_constraints, expired, from_braket, from_ibm, from_rows, negotiate_native, require_fresh, to_record, twin_report
from sansqrit.device_a24 import DeviceRecord, emulate_device
from sansqrit.device_profile import DeviceProfile
from sansqrit.devices_a32 import require_device
from sansqrit.errors import ValidationError
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.simulator import circuit_unitary

DAY = "2026-12-01T08:00:00+00:00"


def ibm():
    """Layout of the service, invented values."""
    q = lambda t1, t2, a, b: [{"date": DAY, "name": "T1", "unit": "us", "value": t1}, {"date": DAY, "name": "T2", "unit": "µs", "value": t2}, {"date": DAY, "name": "prob_meas0_prep1", "unit": "", "value": b}, {"date": DAY, "name": "prob_meas1_prep0", "unit": "", "value": a}]
    g = lambda name, wires, error, ns: {"gate": name, "qubits": wires, "name": name + "_".join(map(str, wires)), "parameters": [{"date": DAY, "name": "gate_error", "unit": "", "value": error}, {"date": DAY, "name": "gate_length", "unit": "ns", "value": ns}]}
    gates = [g(n, [k], e, t) for k in range(3) for n, e, t in (("id", 3e-4, 32), ("rz", 0, 0), ("sx", 3e-4, 32), ("x", 3e-4, 32))]
    return {"backend_name": "ibm_invented", "backend_version": "1.0", "last_update_date": DAY, "qubits": [q(200, 150, 0.01, 0.02), q(100, 250, 0.02, 0.03), q(150, 90, 0.01, 0.01)],
            "gates": [*gates, *(g("cz", w, e, 68) for w, e in (([0, 1], 4e-3), ([1, 0], 4e-3), ([1, 2], 6e-3), ([2, 1], 6e-3))), g("reset", [0], 0, 1000)], "general": []}


def braket():
    one = lambda t1, f, r: {"T1": {"value": t1, "standardError": 1.0, "unit": "us"}, "T2": {"value": 20.0, "standardError": None, "unit": "us"},
                            "oneQubitFidelity": [{"fidelityType": {"name": "RANDOMIZED_BENCHMARKING"}, "fidelity": f + 0.0005}, {"fidelityType": {"name": "SIMULTANEOUS_RANDOMIZED_BENCHMARKING"}, "fidelity": f, "standardError": 1e-4}, {"fidelityType": {"name": "READOUT"}, "fidelity": r}]}
    two = lambda name, f: {"gateName": name, "fidelity": f, "standardError": 0.001, "fidelityType": {"name": "INTERLEAVED_RANDOMIZED_BENCHMARKING"}}
    return {"braketSchemaHeader": {"name": "braket.device_schema.standardized_gate_model_qpu_device_properties", "version": "1"}, "oneQubitProperties": {"1": one(30.0, 0.999, 0.97), "2": one(25.0, 0.998, 0.95), "5": one(28.0, 0.9985, 0.96)},
            "twoQubitProperties": {"1-2": {"twoQubitGateFidelity": [two("CZ", 0.99), two("XY", 0.98)]}, "2-5": {"twoQubitGateFidelity": [two("CZ", 0.985)]}}}


def ghz(n):
    c = CircuitIR(n)
    c.h(0)
    for q in range(1, n):
        c.cx(q - 1, q)
    return c


# ------------------------------------------------------------------ reading
def test_layout_of_ibm():
    cal, notes = from_ibm(ibm())
    assert cal.qubits == 3 and cal.get("t1", 0).value == pytest.approx(200e-6) and cal.get("t2", 1).value == pytest.approx(250e-6) and cal.get("reads_1_for_0", 1).value == 0.02 and cal.get("gate_time:CZ", 0, 1).value == pytest.approx(68e-9)
    assert notes == ["ignored: reset"] and cal.gates()["CZ"] == [(0, 1), (1, 0), (1, 2), (2, 1)]
    again = Calibration.from_dict(json.loads(json.dumps(cal.to_dict())))
    assert again.digest == cal.digest and again.values == cal.values
    changed = cal.to_dict()
    changed["values"][0][2] *= 1.1
    with pytest.raises(ValidationError, match="changed"):
        Calibration.from_dict(changed)
    d = ibm()
    d["qubits"][2].pop(0)
    d["gates"][-2]["parameters"][0]["value"] = 1
    d["gates"][0]["parameters"].pop(0)
    cal, notes = from_ibm(d)
    assert "missing: t1 of qubit 2" in notes and any("gate error of I on 0" in x for x in notes) and "broken gates left out: cz2_1" in notes and (2, 1) not in cal.gates()["CZ"]


def test_layout_of_amazon():
    cal, notes = from_braket(braket(), "invented", at=DAY)
    assert cal.qubits == 3 and cal.get("gate_error:U3", 0).value == pytest.approx(1e-3) and cal.get("gate_error:U3", 0).error == 1e-4 and cal.get("t1", 2) == Reading(pytest.approx(28e-6), pytest.approx(1e-6), DAY)
    assert cal.gates()["CZ"] == [(0, 1), (1, 2)] and "numbered again: 0 was 1, 1 was 2, 2 was 5" in notes and "ignored: XY" in notes and any("given only together" in x for x in notes) and any("gate time of CZ" in x for x in notes)
    with pytest.raises(ValidationError, match="gate time"):
        to_record(cal, [0, 1])
    record, assumed = to_record(cal, [0, 1], fill={"gate_time:CZ": 6e-8, "gate_time:U3": 4e-8})
    assert record.readout[0] == (pytest.approx(0.03),) * 2 and any("given by the caller" in x for x in assumed) and any("both reading errors are equal" in x for x in assumed)


def test_official_descriptions_accept_the_fixture():
    schema = pytest.importorskip("braket.device_schema.standardized_gate_model_qpu_device_properties_v1")
    d = json.loads(schema.StandardizedGateModelQpuDeviceProperties.parse_raw(json.dumps(braket())).json())
    a, b = from_braket(d, "x", at=DAY)[0], from_braket(braket(), "x", at=DAY)[0]
    assert a.values == b.values


def test_real_calibrations_of_many_machines():
    root = Path(pytest.importorskip("qiskit_ibm_runtime").__file__).parent / "fake_provider" / "backends"
    files, gaps, used, unreadable = sorted(root.glob("*/props_*.json")), 0, 0, 0
    assert len(files) > 40
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        cal, notes = from_ibm(d)
        assert cal.qubits == len(d["qubits"]) and Calibration.from_dict(json.loads(json.dumps(cal.to_dict()))).digest == cal.digest
        for q, rows in enumerate(d["qubits"]):
            assert (cal.get("t1", q) is None) == all(x["name"] != "T1" for x in rows)
        gaps += any(x.startswith("missing: t1") for x in notes)
        unreadable += any("cannot be read" in x for x in notes)
        bad = {int(q) for x in notes for q in re.findall(r"^(?:missing: (?:t1|t2|reading errors) of )?qubit (\d+)", x)}
        pair = next((w for g in ("CZ", "ECR", "CNOT") for w in cal.gates().get(g, ()) if not bad & set(w)), None)
        if pair:
            record, _ = to_record(cal, pair)
            r = emulate_device(ghz(2), record, now=datetime.fromisoformat(cal.at))
            # the loss is at most the sum of all errors that this machine states for these two qubits
            read = sum(max(x) for x in record.readout)
            gates = 1.5 * sum(e * (1 if g in ("CZ", "ECR", "CNOT") else 12) for g, e in record.profile.gate_errors.items() if g in record.profile.basis)
            waiting = r["duration_seconds"] * sum(1 / x for x in (*record.profile.t1_seconds, *record.profile.t2_seconds))
            loss = 1 - r["probabilities"]["00"] - r["probabilities"]["11"]
            assert 0 < loss < read + gates + waiting
            assert loss > 0.3 * min(sum(x) for x in record.readout)
            used += 1
    assert gaps > 0 and used > 40 and unreadable > 0  # Cusco had a qubit that always gave the wrong answer


def test_tables():
    rows = [{"quantity": "t1", "qubits": "0", "value": "120", "unit": "us", "error": "4", "at": DAY}, {"quantity": "gate_error:CZ", "qubits": "0-1", "value": 0.004, "unit": ""}]
    cal, notes = from_rows(rows, "table")
    assert cal.get("t1", 0) == Reading(pytest.approx(120e-6), pytest.approx(4e-6), DAY) and cal.qubits == 2 and cal.at == DAY and "missing: t1 of qubit 1" in notes
    for bad, text in (({"quantity": "t1", "qubits": "1", "value": 1, "unit": "years"}, "unit"), ({"quantity": "colour", "qubits": "0", "value": 1}, "not a calibration value"), ({"quantity": "gate_error:CZ", "qubits": "0-1", "value": 0.1}, "twice"), ({"quantity": "reads_1_for_0", "qubits": "0", "value": 1.2}, "impossible")):
        with pytest.raises(ValidationError, match=text):
            from_rows([*rows, bad], "table")


def test_constraints_of_two_devices():
    a, b = from_ibm(ibm())[0], from_braket(braket(), "b", at=DAY)[0]
    r = compare_constraints(a, b)
    assert r["gates_only_first"] == ["I", "Rz", "SX", "X"] and r["gates_only_second"] == ["U3"] and ("CZ", (1, 0)) in r["only_first"] and r["second_over_first"]["t1"]["median"] == pytest.approx(28 / 150, rel=0.35) and r["second_over_first"]["gate_error:CZ"]["values"] == 2
    same = compare_constraints(a, a)
    assert same["only_first"] == same["only_second"] == [] and all(v["low"] == v["high"] == 1 for v in same["second_over_first"].values())


# ------------------------------------------------------------------ age and history
def test_old_values_are_refused():
    cal, now = from_ibm(ibm())[0], datetime.fromisoformat(DAY) + timedelta(hours=30)
    limits = {"t1": 86400, "gate_error": 3600 * 48}
    old = expired(cal, limits, now=now)
    assert len(old) == 3 and all("t1 on" in x and "30.0 hours" in x for x in old) and expired(cal, {"": 1e6}, now=now) == []
    with pytest.raises(ValidationError, match="not usable"):
        require_fresh(cal, limits, now=now)
    require_fresh(cal, limits, now=now - timedelta(hours=8))
    d = ibm()
    d["qubits"][2][0]["date"] = (now - timedelta(hours=1)).isoformat()
    require_fresh(from_ibm(d)[0], limits, qubits=[2], now=now)  # measured again
    d["qubits"][2][0]["date"] = (now + timedelta(hours=1)).isoformat()
    assert any("future" in x for x in expired(from_ibm(d)[0], limits, now=now))
    no_time = Calibration("x", "1", 1, {("t1", (0,)): Reading(1e-4)})
    assert expired(no_time, limits, now=now) == ["t1 on 0 has no time"]


def test_history_shows_drift_with_its_uncertainty(tmp_path):
    rng, book = np.random.default_rng(1), CalibrationBook(tmp_path / "book")
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    for k in range(30):
        at = (start + timedelta(hours=k)).isoformat()
        values = {("t1", (0,)): Reading(float(1e-4 + rng.normal(0, 8e-6) + rng.normal(0, 3e-6)), 3e-6, at), ("t1", (1,)): Reading(float(1e-4 + rng.normal(0, 3e-6)), 3e-6, at), ("t2", (0,)): Reading(1e-4 + 1e-6 * (k % 3), None, at)}
        digest = book.add(Calibration("dev", "1", 2, values, at=at))
        assert book.add(book.get(digest)) == digest
    assert len(book.all()) == 30 and [x["at"] for x in book.history("t1", (0,))] == sorted(x["at"] for x in book.history("t1", (0,)))
    moving, still, unknown = book.change("t1", (0,)), book.change("t1", (1,)), book.change("t2", (0,))
    assert moving["low"] < 8e-6 < moving["high"] and moving["low"] > 3e-6 and moving["chance_without_drift"] < 1e-6
    assert still["low"] == 0 and still["chance_without_drift"] > 0.01 and still["high"] < 5e-6
    assert unknown["spread"] is None and "cannot be separated" in unknown["note"]


def test_the_range_of_the_drift_is_right_as_often_as_it_says(tmp_path):
    rng, inside = np.random.default_rng(2), 0
    book = CalibrationBook(tmp_path)
    for _ in range(300):
        book.history = lambda *a, **k: [{"value": float(1 + rng.normal(0, 0.05) + rng.normal(0, e)), "error": e} for e in rng.uniform(0.02, 0.06, 12)]
        r = book.change("t1", (0,))
        inside += r["low"] <= 0.05 <= r["high"]
    assert 0.91 <= inside / 300 <= 0.985


def test_an_old_run_can_be_repeated(tmp_path):
    book = CalibrationBook(tmp_path)
    old = book.add(from_ibm(ibm())[0])
    name = book.run(ghz(3), old, [0, 1, 2], shots=2000, seed=5)
    d = ibm()
    d["last_update_date"] = "2026-12-20T08:00:00+00:00"
    d["qubits"][0][0]["value"] = 20
    d["gates"][-4]["parameters"][0]["value"] = 0.08
    new = book.add(from_ibm(d)[0])
    r = CalibrationBook(tmp_path).replay(name)
    assert r["same"] and sum(r["counts"].values()) == 2000 and r["calibration"] == old and r["at"] == DAY
    other = book.replay(book.run(ghz(3), new, [0, 1, 2], shots=2000, seed=5))
    assert other["same"] and other["counts"] != r["counts"]
    path = tmp_path / "runs" / f"{name}.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**body, "seed": 6}), encoding="utf-8")
    with pytest.raises(ValidationError, match="changed"):
        book.replay(name)
    file = tmp_path / f"{old}.json"
    file.write_text(file.read_text(encoding="utf-8").replace("ibm_invented", "ibm_renamed"), encoding="utf-8")
    with pytest.raises(ValidationError, match="changed"):
        book.get(old)


# ------------------------------------------------------------------ model against measurement
def measured(record, circuits, shots, seed, spoil=0.0):
    rng, out = np.random.default_rng(seed), {}
    for name, c in circuits.items():
        p = emulate_device(c, record)["probabilities"]
        keys, q = list(p), np.array(list(p.values()))
        q = (1 - spoil) * q / q.sum() + spoil / len(q)
        out[name] = dict(zip(keys, rng.multinomial(shots, q).tolist()))
    return out


def test_model_and_measurement():
    p = DeviceProfile("model", 3, ("Rz", "SX", "X", "CZ"), ((0, 1), (1, 2)), {"Rz": 1e-9, "SX": 3e-8, "X": 3e-8, "CZ": 7e-8}, (1e-4,) * 3, (8e-5,) * 3, gate_errors={"CZ": 5e-3})
    record, circuits = DeviceRecord("test", "1", p, ((0.01, 0.02),) * 3), {f"ghz{n}": ghz(n) for n in (2, 3)}
    alarms = sum(bool(twin_report(record, circuits, measured(record, circuits, 1000, k), seed=k)["differs"]) for k in range(40))
    assert alarms <= 3  # the same model: rarely an alarm
    far = twin_report(record, circuits, measured(record, circuits, 4000, 1, spoil=0.1))
    assert far["differs"] == ["ghz2", "ghz3"] and "differs" in far["conclusion"] and far["circuits"][1]["without_chance"] == pytest.approx(far["circuits"][1]["distance"] - far["circuits"][1]["by_chance"])
    few = twin_report(record, circuits, measured(record, circuits, 20, 2, spoil=0.1))
    assert not few["differs"] and "does not prove" in few["conclusion"] and few["circuits"][0]["by_chance"] > 5 * far["circuits"][0]["by_chance"]
    with pytest.raises(ValidationError, match="cannot test"):
        twin_report(record, circuits, measured(record, circuits, 10, 0), used_before=["ghz2"])
    with pytest.raises(ValidationError, match="same names"):
        twin_report(record, circuits, {})
    impossible = twin_report(record, {"i": CircuitIR(1).x(0)}, {"i": {"1": 5, "x": 1}})
    assert impossible["differs"] == ["i"]


def test_wrong_input_is_refused(tmp_path):
    cal, book = from_ibm(ibm())[0], CalibrationBook(tmp_path)
    broken = copy.deepcopy(ibm())
    broken["qubits"][0][0]["value"] = math.nan
    for f in (lambda: from_ibm({}), lambda: from_ibm(broken), lambda: from_braket({}, "x"), lambda: from_rows([], "x"), lambda: Calibration("x", "1", 0, {}), lambda: to_record(cal, [0, 0]), lambda: to_record(cal, [7]), lambda: book.get("../x"), lambda: book.replay("0" * 64),
              lambda: book.change("t1", (0,)), lambda: expired(cal, {"t1": -1}), lambda: expired(cal, {}, now=datetime(2026, 1, 1))):
        with pytest.raises(ValidationError):
            f()


def test_what_each_device_can_do():
    """Workload: 24 random circuits of three qubits on two devices with different native gates. Threshold: every answer that is not a refusal passes the device check and equals the circuit up to 1e-9."""
    now = datetime.fromisoformat(DAY) + timedelta(hours=1)
    fill = {"gate_time:CZ": 6e-8, "gate_time:U3": 4e-8}
    devices = {"a": (from_ibm(ibm())[0], [0, 1, 2]), "b": (from_braket(braket(), "b", at=DAY)[0], [0, 1, 2])}
    rng, kinds = np.random.default_rng(4), set()
    for k in range(24):
        c = CircuitIR(3)
        for _ in range(8):
            a, b = rng.choice(3, 2, replace=False).tolist()
            [lambda: c.h(a), lambda: c.rz(float(rng.uniform(-3, 3)), a), lambda: c.cx(a, b), lambda: c.sx(a), lambda: c.cz(a, b)][rng.integers(5)]()
        for name, r in negotiate_native(c, devices, fill=fill, now=now, limits={"": 7200}).items():
            kinds.add((name, r["answer"]))
            assert r["answer"] != "refused" and set(x.name for x in r["circuit"] if x.is_gate) <= set(r["native_gates"]) and 0 < r["estimated_error"] < 0.5
            record = to_record(devices[name][0], devices[name][1], fill=fill)[0]
            require_device(r["circuit"], record.profile)
            again = CircuitIR.from_dict(json.loads(json.dumps(r["circuit"].to_dict())))
            u, v = circuit_unitary(c), circuit_unitary(again)  # equal on every input, after a round trip through the file format
            assert abs(np.trace(u.conj().T @ v)) / 8 == pytest.approx(1, abs=1e-9)
    assert ("a", "translated") in kinds and ("b", "translated") in kinds
    native = CircuitIR(3).sx(0).cz(0, 1).rz(0.3, 1)
    r = negotiate_native(native, devices, fill=fill)
    assert r["a"]["answer"] == "as_written" and r["a"]["circuit"] is native and r["b"]["answer"] == "translated" and r["b"]["changes"]
    # the estimate: product of the stated fidelities
    keep = (1 - 3e-4) * (1 - 5e-3) * 0.985 * 0.975 * 0.99
    assert r["a"]["estimated_error"] == pytest.approx(1 - keep, abs=1e-9)
    refused = negotiate_native(native, devices, limits={"": 60}, now=now)
    assert "not usable" in refused["a"]["reasons"][0] and any("missing" in x for x in refused["b"]["reasons"]) and "circuit" not in refused["a"]
    assert "above" in negotiate_native(native, devices, fill=fill, max_error=0.01)["a"]["reasons"][0]
    assert negotiate_native(CircuitIR(4).h(3), devices, fill=fill)["a"]["answer"] == "refused"


# ------------------------------------------------------------------ the release
def test_version_and_rows():
    import importlib

    import sansqrit as sq
    from sansqrit import catalog
    from sansqrit.catalog.status_a34 import CHANGES
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a34" and len(CHANGES) == 40
    assert all(rows[k]["status"] == v[0] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            assert getattr(importlib.import_module("sansqrit." + module), name)
    for name in ("NoiseLab", "CalibrationBook", "repeater", "distribute", "process_tomography"):
        assert callable(getattr(sq, name))
