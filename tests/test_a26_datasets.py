"""Data sets, time series, scenarios, encodings, job limits and the onboarding funnel."""
import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from sansqrit.datasets_a26 import SYNTHETIC, DatasetRegistry, Funnel, JobLimits, ScenarioSet, TimeSeries, choose_encoding, plan_job
from sansqrit.errors import BudgetExceededError, ResourceLimitExceeded, SecurityError, ValidationError
from sansqrit.quantum import CircuitIR

META = dict(license="CC-BY-4.0", source="https://example.com/data")


# ------------------------------------------------------------------ data sets
def test_licence_version_splits_and_digest_are_recorded(tmp_path):
    reg = DatasetRegistry(tmp_path)
    rows = [{"id": i, "who": i // 4, "v": i * 0.5} for i in range(200)]
    m = reg.add("orders", "1.0", rows, splits={"train": 0.7, "validation": 0.1, "test": 0.2}, group="who", **META)
    assert m["license"] == "CC-BY-4.0" and m["version"] == "1.0" and len(m["digest"]) == 64 and m["columns"] == ["id", "v", "who"]
    parts = {k: reg.load("orders", "1.0", split=k) for k in m["splits"]}
    assert sorted(r["id"] for p in parts.values() for r in p) == list(range(200)) and reg.load("orders", "1.0") == rows
    whos = [{r["who"] for r in p} for p in parts.values()]
    assert not whos[0] & whos[1] and not whos[0] & whos[2] and not whos[1] & whos[2]
    assert abs(len(parts["train"]) - 140) <= 4 and abs(len(parts["test"]) - 40) <= 4
    assert reg.add("orders", "1.0", rows, splits={"train": 0.7, "validation": 0.1, "test": 0.2}, group="who", **META) == m  # the same again is fine
    for change in (dict(rows=rows[:-1]), dict(license="MIT"), dict(seed=1)):
        k = {**META, "splits": {"train": 0.7, "validation": 0.1, "test": 0.2}, "group": "who", **change}
        with pytest.raises(ValidationError, match="new version"):
            reg.add("orders", "1.0", k.pop("rows", rows), **k)
    assert [x["name"] for x in reg.list()] == ["orders"] and not list(tmp_path.glob("*.tmp"))


def test_changed_files_are_refused(tmp_path):
    reg = DatasetRegistry(tmp_path)
    m = reg.add("a", "1", [{"x": 1}, {"x": 2}], splits={"train": [0], "test": [1]}, **META)
    f = tmp_path / "a@1.json"
    good = f.read_text(encoding="utf-8")
    for old, new in (('"x":2', '"x":3'), ("CC-BY-4.0", "CC0-1.0"), ('"test":[1]', '"test":[0]'), ('{"meta"', '["meta"')):
        assert old in good
        f.write_text(good.replace(old, new), encoding="utf-8")
        with pytest.raises(SecurityError):
            reg.load("a", "1")
    f.write_text(good, encoding="utf-8")
    assert reg.load("a", "1", split="test") == [{"x": 2}]
    f.rename(tmp_path / "a@2.json")
    with pytest.raises(SecurityError):
        reg.load("a", "2")
    assert reg.add("a", "3", [{"x": 1}, {"x": 2}], expected_digest=m["digest"], **META)["digest"] == m["digest"]
    with pytest.raises(SecurityError):
        reg.add("a", "4", [{"x": 1}], expected_digest=m["digest"], **META)


def test_leaking_and_incomplete_data_sets_are_refused(tmp_path):
    reg = DatasetRegistry(tmp_path)
    rows = [{"x": 1}, {"x": 1}, {"x": 2}]
    for k in (dict(splits={"train": [0], "test": [1, 2]}), dict(splits={"train": [0, 1], "test": [1, 2]}), dict(splits={"train": [0, 1]}), dict(splits={"train": 0.5, "test": 0.4}), dict(splits={"train": 0.5, "test": [1]}),
              dict(license=" "), dict(source=""), dict(group="y"), dict(splits={"a": 0.98, "b": 0.01, "c": 0.01})):
        with pytest.raises(ValidationError):
            reg.add("a", "1", rows, **{**META, **k})
    for name, version, data in (("../a", "1", rows), ("a", "..", rows), ("A", "1", rows), ("a", "1", []), ("a", "1", [{"x": math.nan}])):
        with pytest.raises(ValidationError):
            reg.add(name, version, data, **META)
    split = reg.add("a", "1", rows * 20, splits={"train": 0.6, "test": 0.4}, **META)["splits"]
    assert sum(split.values()) == 60 and {r["x"] for r in reg.load("a", "1", split="train")}.isdisjoint(r["x"] for r in reg.load("a", "1", split="test"))


def test_synthetic_sets_are_reproducible_and_marked(tmp_path):
    a, b = DatasetRegistry(tmp_path / "a"), DatasetRegistry(tmp_path / "b")
    known = {"demand": "9580a1ddadb905f6", "customers": "ac81058630dc10a3", "parity": "a67812ca7826c541"}  # the same on every platform
    assert set(SYNTHETIC) == set(known)
    for kind in SYNTHETIC:
        x, y = (r.add_synthetic(kind, "1", rows=300, seed=5, splits={"train": 0.5, "test": 0.5}) for r in (a, b))
        assert x == y and x["digest"].startswith(known[kind]) and "not real data" in x["source"] and x["generator"] == {"kind": kind, "rows": 300, "seed": 5}
        assert a.add_synthetic(kind, "2", rows=300, seed=6)["digest"] != x["digest"]
    rows = a.load("parity", "1")
    assert 0.9 < sum(r["label"] == r["b0"] ^ r["b2"] ^ r["b5"] for r in rows) / 300 < 1
    with pytest.raises(ValidationError):
        a.add_synthetic("other", "1", rows=5, seed=1)


# ------------------------------------------------------------------ time series
def series(n=8, start="2025-03-30T00:00:00+01:00", minutes=15, unit="kw", skip=()):
    t0 = datetime.fromisoformat(start)
    return TimeSeries.from_rows([{"t": (t0 + timedelta(minutes=minutes * k)).isoformat(), "p": float(k)} for k in range(n) if k not in skip], time="t", value="p", unit=unit)


def test_times_units_and_intervals_are_preserved():
    s = series()
    assert s.interval() == timedelta(minutes=15) and s.gaps() == [] and s.to_rows()[1] == {"time": "2025-03-30T00:15:00+01:00", "value": 1.0, "unit": "kw"}
    assert TimeSeries.from_rows(s.to_rows(), time="time", value="value", unit="kw") == s
    assert s.convert("w").values[3] == 3000 and s.convert("w").times == s.times
    with pytest.raises(ValidationError):
        s.convert("km")
    assert series(skip=(3, 4)).gaps() == [("2025-03-30T00:45:00+01:00", "2025-03-30T01:00:00+01:00")]
    mixed = [{"t": "2025-10-26T02:30:00+02:00", "p": 1}, {"t": "2025-10-26T02:30:00+01:00", "p": 2}]  # the repeated hour in autumn
    assert TimeSeries.from_rows(mixed, time="t", value="p", unit="kw").interval() == timedelta(hours=1)
    assert TimeSeries.from_rows([{"t": "2025-01-01T00:00:00Z", "p": 1}], time="t", value="p", unit="kw").times[0].tzinfo is not None
    for rows in ([{"t": "2025-01-01T00:00:00", "p": 1}], [{"t": "yesterday", "p": 1}], [{"p": 1}], mixed[::-1], [mixed[0]] * 2, [{"t": mixed[0]["t"], "p": math.nan}], [{"t": mixed[0]["t"], "p": "1"}], []):
        with pytest.raises(ValidationError):
            TimeSeries.from_rows(rows, time="t", value="p", unit="kw")
    odd = TimeSeries.from_rows([{"t": f"2025-01-01T00:{m:02d}:00+00:00", "p": 1} for m in (0, 10, 20, 27)], time="t", value="p", unit="kw")
    with pytest.raises(ValidationError, match="interval"):
        odd.interval()


def test_joining_intervals_keeps_amounts_and_shows_missing_ones():
    s = series(12)
    total, mean = s.resample(timedelta(hours=1), how="sum"), s.resample(timedelta(hours=1), how="mean")
    assert total.values == (6.0, 22.0, 38.0) and mean.values == (1.5, 5.5, 9.5) and total.times[1].isoformat() == "2025-03-30T01:00:00+01:00" and total.unit == "kw"
    assert series(12, skip=(5,)).resample(timedelta(hours=1), how="sum").values == (6.0, None, 38.0)
    assert series(12, skip=(4, 5, 6, 7)).resample(timedelta(hours=1), how="sum").values == (6.0, None, 38.0)
    shifted = series(6, start="2025-03-30T00:30:00+01:00").resample(timedelta(hours=1), how="sum")
    assert shifted.values == (None, 14.0) and shifted.times[0].minute == 0
    for step, how in ((timedelta(minutes=20), "sum"), (timedelta(minutes=5), "sum"), (timedelta(hours=1), "max")):
        with pytest.raises(ValidationError):
            s.resample(step, how=how)


def test_scenarios_keep_weights_and_reach_a_decision():
    a, b = series(3), TimeSeries(series(3).times, (2.0, None, 4.0), "kw")
    s = ScenarioSet({"low": a, "high": b}, {"low": 0.25, "high": 0.75})
    assert s.expected().values == (1.5, None, 3.5) and s.expected().unit == "kw"
    assert ScenarioSet.from_json(s.to_json()) == s
    r = ScenarioSet({"low": a, "high": TimeSeries(a.times, (5.0, 5.0, 5.0), "kw")}, {"low": 0.25, "high": 0.75}).run(
        "optimization.knapsack", lambda x: {"values": [v + 1 for v in x.values], "weights": [1, 1, 1], "capacity": 2})
    assert r["objective"] == {"low": 5.0, "high": 12.0} and r["expected"] == 0.25 * 5 + 0.75 * 12 and r["lowest"] == "low" and r["weight"] == {"low": 0.25, "high": 0.75}
    for ser, w in (({"a": a}, {"a": 0.9}), ({"a": a}, {"b": 1.0}), ({"a": a, "b": series(4)}, {"a": 0.5, "b": 0.5}), ({"a": a, "b": series(3, unit="w")}, {"a": 0.5, "b": 0.5}), ({"a": a, "b": b}, {"a": 1.5, "b": -0.5}), ({}, {})):
        with pytest.raises(ValidationError):
            ScenarioSet(ser, w)
    d = json.loads(s.to_json())
    d["series"]["low"][0]["unit"] = "w"
    for text in (json.dumps(d), "[]", "{", '{"weights": {}, "series": {}}'):
        with pytest.raises(ValidationError):
            ScenarioSet.from_json(text)


# ------------------------------------------------------------------ encodings and limits
def test_encodings_report_measured_costs():
    r = choose_encoding([0.1, 0.5, 2.0, 3.0, 1.0])
    o = r["options"]
    assert r["choice"] == "angle" and o["angle"]["qubits"] == 5 and o["angle"]["two_qubit_gates"] == 0 and "zeros and ones" in r["refused"]["basis"]
    assert o["amplitude"]["qubits"] == 3 and o["amplitude"]["two_qubit_gates"] > 0 and "3 zeros" in o["amplitude"]["note"]
    state = o["amplitude"]["circuit"].statevector()
    v = np.array([0.1, 0.5, 2.0, 3.0, 1.0, 0, 0, 0])
    assert abs(np.vdot(v / np.linalg.norm(v), state)) == pytest.approx(1)
    from sansqrit.synthesis_a22 import lower_to_cnot
    assert lower_to_cnot(o["amplitude"]["circuit"]).count_ops()["CNOT"] == o["amplitude"]["two_qubit_gates"]
    b = choose_encoding([1, 0, 1, 1])
    assert b["options"]["basis"]["circuit"].probabilities() == pytest.approx(CircuitIR(4).x(0).x(2).x(3).probabilities()) and b["choice"] == "basis"
    wide = choose_encoding(np.linspace(0, 1, 64), max_qubits=10)
    assert wide["choice"] == "amplitude" and wide["options"]["amplitude"]["qubits"] == 6 and "64 qubits" in wide["refused"]["angle"]


def test_unsupported_shapes_and_values_are_refused():
    for bad in ([[1, 2], [3, 4]], [], 5, ["a"], [math.nan], [math.inf], [1 + 1j], np.zeros((2, 0)), [None]):
        with pytest.raises(ValidationError):
            choose_encoding(bad)
    r = choose_encoding([-1.0, 4.0])
    assert set(r["options"]) == {"amplitude"} and "outside" in r["refused"]["angle"]
    with pytest.raises(ValidationError, match="no encoding fits") as e:
        choose_encoding([-1.0, 4.0], keep_scale=True)
    assert set(e.value.details) == {"basis", "angle", "amplitude"}
    assert "direction" in choose_encoding([0.0, 0.0])["refused"]["amplitude"]
    with pytest.raises(ValidationError, match="two-qubit gates"):
        choose_encoding(np.linspace(-1, 1, 32), max_two_qubit_gates=3)
    with pytest.raises(ValidationError):
        choose_encoding(np.ones(5000), max_qubits=20)


def test_jobs_beyond_the_limits_do_not_start():
    c = CircuitIR(3).h(0).cx(0, 1).ccx(0, 1, 2)
    need = plan_job(c, JobLimits())
    assert need["qubits"] == 3 and need["two_qubit_gates"] == 7 and need["shots"] == 1000 and need["memory_bytes"] == 16 * 8 and need["price"] == 0
    assert plan_job(c, JobLimits(**need)) == need  # exactly at the limit is allowed
    for k, n in need.items():
        if n:
            with pytest.raises(ResourceLimitExceeded, match=k.split("_")[0]):
                plan_job(c, JobLimits(**{k: n - 1}))
    with pytest.raises(ResourceLimitExceeded) as e:
        plan_job(c, JobLimits(two_qubit_gates=1, shots=1, depth=1))
    assert set(e.value.details["exceeded"]) == {"two_qubit_gates", "shots", "depth"}
    with pytest.raises(ResourceLimitExceeded):
        plan_job(CircuitIR(60).h(0).t(0), JobLimits(memory_bytes=1 << 34))
    from sansqrit.preflight import list_tariffs
    t = next(t for t in list_tariffs() if t.get("per_shot") and t.get("per_task"))
    where = dict(provider=t["provider"], device=t["device"], shots=100)
    price = plan_job(c, JobLimits(), **where)["price"]
    assert price == pytest.approx(t["per_task"] + 100 * t["per_shot"])
    with pytest.raises(BudgetExceededError):
        plan_job(c, JobLimits(price=price / 2), **where)
    from sansqrit.quantum import Parameter
    for bad in (dict(shots=0), dict(shots=1.5), dict(tasks=0)):
        with pytest.raises(ValidationError):
            plan_job(c, JobLimits(), **bad)
    with pytest.raises(ValidationError):
        plan_job(CircuitIR(1).rx(Parameter("a"), 0), JobLimits())


# ------------------------------------------------------------------ funnel
def test_the_funnel_holds_no_payload_and_needs_agreement(tmp_path):
    f = Funnel(tmp_path / "funnel.json", ["installed", "first_run", "own_data"])
    assert f.reached(None, "installed") is False and f.reached("guess", "installed") is False and not (tmp_path / "funnel.json").exists()
    users = [f.agree() for _ in range(12)]
    for k, u in enumerate(users):
        f.reached(u, "installed")
        if k < 7:
            f.reached(u, "first_run")
        if k < 3 or k == 11:
            f.reached(u, "own_data")
    for payload in ("customer 4711", "first_run ", "ana@example.com", 5):
        with pytest.raises(ValidationError) as e:
            f.reached(users[0], payload)
        assert str(payload) not in str(e.value)
    assert f.export() == {"steps": {"installed": 12, "first_run": 7, "own_data": "fewer than 5"}, "agreed": 12}
    assert f.export(smallest=1)["steps"]["own_data"] == 3  # the one who skipped a step does not count
    stored = json.loads((tmp_path / "funnel.json").read_text())
    assert all(set(u) <= {"installed", "first_run", "own_data"} and all(len(v) == 10 for v in u.values()) for u in stored["users"].values())
    f.withdraw(users[0])
    assert users[0] not in (tmp_path / "funnel.json").read_text() and f.reached(users[0], "installed") is False and f.export()["agreed"] == 11
    with pytest.raises(ValidationError):
        Funnel(tmp_path / "x", ["Order 5"])
