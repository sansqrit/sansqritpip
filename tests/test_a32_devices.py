"""Alpha 32: device limits, agreement before sending, the queue of a device, replay on several backends, corrected averages, drift."""
import json
import math
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import sansqrit as sq
from sansqrit.device_a24 import DeviceRecord, emulate_device
from sansqrit.device_profile import DeviceProfile
from sansqrit.errors import FeatureNotAvailableError, JobStateError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.provider_contracts import ProviderCapability

BASIS = ("I", "X", "SX", "Rz", "CNOT", "H", "Sdg")
C = sq.CircuitIR


def profile(n=4, links=None, directed=False, errors=None, t1=1e-3):
    d = {"I": 1e-6, "X": 5e-8, "SX": 5e-8, "Rz": 1e-9, "CNOT": 4e-7, "H": 5e-8, "Sdg": 1e-9}
    return DeviceProfile("line", n, BASIS, tuple(links or [(q, q + 1) for q in range(n - 1)]), d, (t1,) * n, (t1,) * n, errors or {}, directed=directed)


def record(n=4, readout=(0.0, 0.0), **options):
    return DeviceRecord("example", "1", profile(n, **options), (tuple(readout),) * n)


@pytest.fixture
def clean_registry():
    yield
    from sansqrit.registry import REGISTRY
    REGISTRY._entries.pop("devices.emulate", None)  # other tests count the registered functions


# ------------------------------------------------------------------ limits of a device
def test_an_invalid_gate_fails_with_a_route_and_the_routed_circuit_runs():
    from sansqrit.devices_a32 import device_findings, require_device, route_for
    c = C(4).h(0).cx(0, 3)
    with pytest.raises(ValidationError) as e:
        require_device(c, profile())
    assert "instruction 1 (CNOT q0, q3): q0 and q3 are not neighbours" in str(e.value) and e.value.remediation.startswith("Move q0 next to q3 with SWAP q0, q1 and SWAP q1, q2")
    found = e.value.details["findings"]
    assert [f["index"] for f in found] == [1] and found[0]["path"] == [0, 1, 2, 3]
    # the suggested moves are right: after them the gate is allowed and does the same
    moved = C(4).h(0).swap(0, 1).swap(1, 2).cx(2, 3).swap(1, 2).swap(0, 1)
    assert np.allclose(moved.statevector(), c.statevector())
    routed = route_for(c, profile())
    assert device_findings(routed, profile()) == []
    assert np.allclose(abs(np.vdot(routed.statevector(), c.statevector())), 1)
    run = emulate_device(routed, record(), compile=False)  # refuses anything the device does not have
    assert run["probabilities"]["0000"] + run["probabilities"]["1001"] > 0.99


def test_findings_cover_gates_direction_size_and_missing_links():
    from sansqrit.devices_a32 import device_findings
    text = lambda c, p: [f["problem"] for f in device_findings(c, p)]
    assert text(C(2).t(0), profile()) == ["T is not a gate of line"]
    assert text(C(2).cx(1, 0), profile(directed=True)) == ["the link works from q0 to q1 only"] and text(C(2).cx(0, 1), profile(directed=True)) == [] == text(C(2).cx(1, 0), profile())
    assert text(C(4).cx(0, 3), profile(links=[(0, 1), (2, 3)])) == ["q0 and q3 are not connected at all"]
    assert text(C(5).x(4), profile()) == ["the circuit has 5 qubits and line has 4", "the device has no such qubit"]
    assert text(C(3).append("Toffoli", [0, 1, 2]), profile()) == ["Toffoli is not a gate of line"]
    turned = C(2).h(0).h(1).cx(0, 1).h(0).h(1)
    assert np.allclose(turned.unitary_matrix(), C(2).cx(1, 0).unitary_matrix())  # the advice for a link with a direction


# ------------------------------------------------------------------ agree before sending
def targets(sent):
    from sansqrit.devices_a32 import RunTarget
    small = ProviderCapability("small", "1", 2, 100, 100, ("H", "CNOT"))
    large = ProviderCapability("large", "1", 5, 1000, 10_000, ("H", "CNOT", "T"), dynamic=True)
    return [RunTarget(c.name, c, lambda x, shots, name=c.name: sent.append((name, x, shots)) or f"{name}-1") for c in (small, large)]


def test_unsupported_work_is_refused_before_anything_is_sent():
    from sansqrit.devices_a32 import negotiate, send_to_first, unmet_needs
    sent = []
    every = C(6, 1).reset(1).append("Rx", [0], [sq.Parameter("a")]).append("Toffoli", [0, 1, 2]).append("unitary", [3], matrix=np.eye(2)).measure([0], [0])
    assert unmet_needs(every, targets(sent)[0].capability, shots=200) == [
        "6 qubits, the limit is 2", "200 shots, the limit is 100", "parameters without a value", "a reset", "a gate given as a matrix", "the gates Rx, Toffoli"]
    middle = C(2, 1).h(0).measure([0], [0]).append("CNOT", [0, 1], condition=(0, 1))
    assert "a measurement in the middle" in unmet_needs(middle, targets(sent)[0].capability, shots=1) and "a gate that depends on a measured bit" in unmet_needs(middle, targets(sent)[0].capability, shots=1)
    with pytest.raises(FeatureNotAvailableError) as e:
        send_to_first(every, targets(sent), shots=200)
    assert set(e.value.details["refused"]) == {"small", "large"} and "small: needs 6 qubits" in str(e.value) and sent == []
    a = negotiate(C(3).h(0), targets(sent), shots=50)
    assert list(a["accepted"]) == ["large"] and a["refused"] == {"small": ["3 qubits, the limit is 2"]} and sent == []
    r = send_to_first(C(3).h(0), targets(sent), shots=50)
    assert r["target"] == "large" and r["answer"] == "large-1" and [(n, s) for n, _, s in sent] == [("large", 50)]


def test_a_target_that_fails_while_sending_is_not_replaced_by_another():
    from sansqrit.devices_a32 import RunTarget, negotiate, send_to_first
    sent = []

    def broken(x, shots):
        raise ConnectionError("lost")
    small, large = targets(sent)
    with pytest.raises(ConnectionError):
        send_to_first(C(1).h(0), [RunTarget("small", small.capability, broken), large], shots=50)
    assert sent == []  # the first one may have received the job

    def refuse(c):
        raise ValidationError("no room for this circuit")
    assert negotiate(C(1).h(0), [RunTarget("small", small.capability, broken, refuse)], shots=50)["refused"] == {"small": ["no room for this circuit"]}
    with pytest.raises(ValidationError):
        negotiate(C(1), [small, small])


# ------------------------------------------------------------------ one job on several backends
def test_a_packed_job_gives_the_same_distribution_on_two_engines():
    from sansqrit.devices_a32 import pack_job, replay_job
    c = C(4).h(0).cx(0, 1).ry(0.7, 2).cx(1, 3).append("CRz", [2, 3], [0.4]).h(3)
    job = json.loads(json.dumps(pack_job(c, shots=4000, seed=3, name="four")))
    r = replay_job(job, ["dense", "diagram"])
    assert r["agree"] and set(r["counts"]) == {"dense", "diagram"} and r["refused"] == {}
    p = c.probabilities()
    for counts in r["counts"].values():
        assert sum(abs(counts.get(k, 0) / 4000 - v) for k, v in p.items()) / 2 < 0.03
    assert replay_job(job, ["dense", "diagram"]) == r  # the same seed, the same counts
    broken = {**job, "shots": 5000}
    with pytest.raises(ValidationError, match="changed after packing"):
        replay_job(broken, ["dense"])
    alone = replay_job(job, ["dense", "stabilizer"])
    assert not alone["agree"] and "stabilizer" in alone["refused"]  # one backend proves nothing
    with pytest.raises(ValidationError):
        replay_job(job, ["dense", "abacus"])


def test_replay_notices_a_backend_that_is_wrong(monkeypatch):
    from sansqrit import devices_a32 as d
    job = d.pack_job(C(2).h(0).cx(0, 1), shots=4000)
    right = d.REPLAY_BACKENDS["dense"]
    monkeypatch.setitem(d.REPLAY_BACKENDS, "diagram", lambda c, shots, seed: right(C(2, 2).h(0).ry(0.2, 0).cx(0, 1).measure([0, 1], [0, 1]), shots, seed + 1))
    assert not d.replay_job(job, ["dense", "diagram"])["agree"]
    monkeypatch.setitem(d.REPLAY_BACKENDS, "diagram", lambda c, shots, seed: {"00": shots - 1})
    with pytest.raises(VerificationError):
        d.replay_job(job, ["dense", "diagram"])


@pytest.mark.parametrize("other, module", [("aer", "qiskit_aer"), ("cirq", "cirq"), ("braket", "braket")])
def test_replay_with_other_packages(other, module):
    pytest.importorskip(module)
    from sansqrit.devices_a32 import pack_job, replay_job
    c = C(3).h(0).ry(0.7, 1).cx(0, 2).append("CRz", [1, 2], [0.4]).h(2).sdg(1).h(1)
    r = replay_job(pack_job(c, shots=5000, seed=1), ["dense", other])
    assert r["agree"] and r["refused"] == {}


# ------------------------------------------------------------------ the queue of a device
def test_jobs_run_in_order_and_every_state_follows_the_rules(tmp_path, clean_registry):
    from sansqrit.devices_a32 import DeviceQueue, check_history
    device = record(2, readout=(0.02, 0.05), errors={"CNOT": 0.01})
    with DeviceQueue(tmp_path / "q.db", device) as q:
        a, b, c = (q.submit(C(2).h(0).cx(0, 1), shots=1000, seed=k, key=f"job {k}") for k in range(3))
        assert q.submit(C(2).h(0).cx(0, 1), shots=1000, seed=0, key="job 0") == a
        assert [q.status(j)["place"] for j in (a, b, c)] == [1, 2, 3]
        q.cancel(b)
        assert q.status(b)["state"] == "cancelled" and q.status(c)["place"] == 2
        q.pause()
        assert q.work_one() is None and q.status(a)["state"] == "queued"
        q.resume()
        assert q.work() == 2
        assert [[h["state"] for h in q.status(j)["history"]] for j in (a, b, c)] == [["queued", "running", "done"], ["queued", "cancelled"], ["queued", "running", "done"]]
        r = q.result(a)
        assert sum(x["count"] for x in r["results"]) == 1000 and r["scope"] == "model of a synthetic device"
        with pytest.raises(JobStateError):
            q.result(b)
        with pytest.raises(JobStateError):
            q.cancel(a)
        with pytest.raises(ValidationError):
            q.submit(C(3).h(2))
    with pytest.raises(ValidationError, match="another device"):
        DeviceQueue(tmp_path / "q.db", record(2))
    for wrong in (["running"], ["queued", "done"], ["queued", "running", "done", "running"], ["queued", "cancelled", "running"]):
        with pytest.raises(JobStateError):
            check_history(wrong)


def test_cancelling_a_running_job_leaves_no_process(tmp_path, clean_registry):
    from sansqrit.devices_a32 import DeviceQueue
    slow = C(8)
    for k in range(400):
        slow.h(k % 8).cx(k % 7, k % 7 + 1)
    with DeviceQueue(tmp_path / "q.db", record(8, errors={"CNOT": 0.01})) as q:
        job, after = q.submit(slow), q.submit(C(1).x(0), shots=10)
        worker = threading.Thread(target=q.work_one)
        worker.start()
        end = time.monotonic() + 30
        while q.status(job)["state"] != "running" or q._queue.child is None:
            assert time.monotonic() < end
            time.sleep(0.02)
        process = q._queue.child
        assert process.poll() is None and q.work_one() is None  # the device is busy, so a second worker gets nothing
        q.cancel(job)
        worker.join(30)
        assert not worker.is_alive() and process.poll() is not None  # it has ended and was collected
        listing = subprocess.run(["tasklist", "/FI", f"PID eq {process.pid}", "/NH"] if sys.platform == "win32" else ["ps", "-p", str(process.pid), "-o", "pid="], capture_output=True, text=True).stdout
        assert str(process.pid) not in listing.split()
        assert [h["state"] for h in q.status(job)["history"]] == ["queued", "running", "cancelled"]
        assert q.work() == 1 and q.result(after)["results"][-1]["count"] == 10


def test_a_device_run_reports_intervals_that_hold():
    from sansqrit.devices_a32 import device_run
    device, hits, total = record(2, readout=(0.03, 0.06), errors={"CNOT": 0.02, "H": 0.001}), 0, 0
    for seed in range(40):
        for row in device_run(C(2).h(0).cx(0, 1), device, shots=500, seed=seed)["results"]:
            hits += row["interval"][0] <= row["model"] <= row["interval"][1]
            total += 1
    assert hits / total > 0.9  # nominal 95 percent
    r = device_run(C(2, 1).h(0).cx(0, 1).measure([1], [0]), device, shots=500)
    assert [x["bits"] for x in r["results"]] == ["0", "1"] and [x["perfect"] for x in r["results"]] == pytest.approx([0.5, 0.5])
    assert r == device_run(C(2, 1).h(0).cx(0, 1).measure([1], [0]), device, shots=500) and len(r["sha256"]) == 64


# ------------------------------------------------------------------ corrected averages
def test_folding_keeps_the_circuit_and_its_gates_survive_a_compiler():
    from sansqrit.suppress_a32 import fold_pairs
    c = C(3).h(0).cx(0, 1).append("RZZ", [1, 2], [0.3]).append("iSWAP", [0, 2]).x(1)
    f = fold_pairs(c, 3)
    assert np.allclose(f.unitary_matrix(), c.unitary_matrix())
    pairs = lambda x: sum(i.is_gate and len(i.qubits) > 1 for i in x)
    assert pairs(f) == 9 and fold_pairs(c, 1).instructions == c.instructions
    line = C(2).h(0).cx(0, 1)
    assert pairs(profile(2).compile(fold_pairs(line, 5)).circuit) == 5
    for bad in (0, 2, 17):
        with pytest.raises(ValidationError):
            fold_pairs(c, bad)


def test_raw_and_corrected_averages_with_their_shots():
    from sansqrit.suppress_a32 import corrected_averages, model_runner
    device = record(3, readout=(0.03, 0.08), errors={"CNOT": 0.02})
    c = C(3).h(0).cx(0, 1).cx(1, 2)
    wanted = {"ZZ": {0: "Z", 1: "Z"}, "XXX": {0: "X", 1: "X", 2: "X"}, "Z": {2: "Z"}}
    r = corrected_averages(c, wanted, model_runner(device, seed=1), shots=20_000, scales=(1, 3, 5), degree=2)
    truth = {"ZZ": 1.0, "XXX": 1.0, "Z": 0.0}
    assert r["shots"] == {"raw": 40_000, "readout calibration": 40_000, "repeated gates": 80_000, "total": 160_000}
    for name, t in truth.items():
        a = r["averages"][name]
        assert set(a) == {"raw", "readout", "corrected"} and a["raw"]["error"] < a["corrected"]["error"]
        if t:
            assert abs(a["corrected"]["value"] - t) < abs(a["readout"]["value"] - t) < abs(a["raw"]["value"] - t)
            assert abs(a["corrected"]["value"] - t) < 5 * a["corrected"]["error"] + 0.01
    rates = np.array(r["readout_rates"])
    assert np.abs(rates - [0.03, 0.08]).max() < 0.01
    # the raw value is the one of the model without any correction
    p = emulate_device(c, device, compile=False)["probabilities"]
    zz = sum(v * (-1) ** (int(k[-1]) + int(k[-2])) for k, v in p.items())
    assert abs(r["averages"]["ZZ"]["raw"]["value"] - zz) < 5 * r["averages"]["ZZ"]["raw"]["error"]


def test_standard_errors_match_repeated_runs():
    from sansqrit.suppress_a32 import corrected_averages, model_runner
    device, c = record(2, readout=(0.02, 0.05), errors={"CNOT": 0.02}), C(2).h(0).cx(0, 1)
    runs = [corrected_averages(c, {"XX": {0: "X", 1: "X"}}, model_runner(device, seed=s), shots=1000, resamples=60, seed=s)["averages"]["XX"] for s in range(60)]
    for part in ("raw", "readout", "corrected"):
        seen, told = np.std([r[part]["value"] for r in runs], ddof=1), np.mean([r[part]["error"] for r in runs])
        assert 0.7 < seen / told < 1.4


def test_wrong_answers_of_a_runner_and_wrong_input_are_refused():
    from sansqrit.suppress_a32 import corrected_averages, ibm_runner
    zz, c = {"ZZ": {0: "Z", 1: "Z"}}, C(2).h(0).cx(0, 1)
    for run in (lambda cs, shots: [], lambda cs, shots: [{"00": shots - 1}] * len(cs), lambda cs, shots: [{"0": shots}] * len(cs)):
        with pytest.raises(VerificationError):
            corrected_averages(c, zz, run, shots=100)
    good = lambda cs, shots: [{"00": shots}] * len(cs)
    with pytest.raises(ValidationError, match="too poor"):
        corrected_averages(c, zz, good, shots=100)  # the calibration says every qubit always reads 0
    for bad in ({"scales": (3, 5)}, {"scales": (1, 2)}, {"scales": (1, 3), "degree": 2}, {"resamples": 1}):
        with pytest.raises(ValidationError):
            corrected_averages(c, zz, good, shots=100, readout=False, **bad)
    for o in ({}, {"a": {}}, {"a": {5: "Z"}}, {"a": {0: "Q"}}):
        with pytest.raises(ValidationError):
            corrected_averages(c, o, good, shots=100)
    with pytest.raises(ValidationError):
        corrected_averages(C(1, 1).measure([0], [0]), {"Z": {0: "Z"}}, good, shots=100)

    class Never:
        def submit(self, *a, **k):
            raise AssertionError("sent")
    with pytest.raises(ResourceLimitExceeded):
        ibm_runner(Never(), "ibm_x", max_shots_total=500)([c] * 6, 100)


# ------------------------------------------------------------------ drift
def test_the_loss_of_phase_follows_the_formula_and_converges():
    from sansqrit.drift_a32 import ramsey_decay
    times = [1e-5, 1e-4, 5e-4, 2e-3]
    r = ramsey_decay(3000.0, 4e-4, times, samples=40_000, seed=2)
    for got, error, want in zip(r["coherence"], r["error"], r["formula"]):
        assert abs(got - want) < 5 * error + 1e-9
    for rho in r["density"]:
        assert np.trace(rho).real == pytest.approx(1) and np.linalg.eigvalsh(rho).min() > -1e-12
    # short times: a fixed offset, exp(-(sigma t)^2 / 2); long times: exponential with rate sigma^2 tau
    assert r["formula"][0] == pytest.approx(math.exp(-(3000 * 1e-5) ** 2 / 2), rel=1e-4)
    long = ramsey_decay(100.0, 1e-4, [0.5, 1.0], samples=10)["formula"]
    assert math.log(long[0] / long[1]) == pytest.approx(100.0 ** 2 * 1e-4 * 0.5, rel=1e-9)
    # four times the samples, half the error; and many short steps give the same as one long step
    errors = [np.mean([abs(ramsey_decay(3000.0, 4e-4, [5e-4], samples=k, seed=s)["coherence"][0] - r["formula"][2]) for s in range(60)]) for k in (500, 2000, 8000)]
    assert 1.4 < errors[0] / errors[1] < 2.9 and 1.4 < errors[1] / errors[2] < 2.9
    fine = ramsey_decay(3000.0, 4e-4, list(np.linspace(5e-6, 5e-4, 100)), samples=40_000, seed=5)
    assert abs(fine["coherence"][-1] - r["formula"][2]) < 5 * fine["error"][-1]


def test_steps_of_any_length_have_the_right_covariance():
    from sansqrit.drift_a32 import drift_paths
    for step in (1e-6, 1e-3, 0.7, 20.0):  # in units of the memory; the first uses the series
        x, area = drift_paths(1.0, 1.0, [step], samples=200_000, start=0.0, seed=1)
        e = math.exp(-step)
        want = (1 - e * e, 2 * step - 3 + 4 * e - e * e if step > 1e-3 else 2 / 3 * step ** 3, (1 - e) ** 2)
        got = (x.var(), area.var(), np.mean(x * area))
        assert got == pytest.approx(want, rel=0.02)


def test_error_after_a_calibration_and_when_to_repeat_it():
    from sansqrit.drift_a32 import pulse_error_after, recalibrate_after
    r = pulse_error_after(0.05, 3600.0, 21, [60.0, 600.0, 3600.0, 36_000.0], samples=20_000, seed=3)
    for got, error, want in zip(r["wrong"], r["error"], r["formula"]):
        assert abs(got - want) < 5 * error
    assert r["wrong"] == sorted(r["wrong"]) and r["norm"] < 1e-12
    even = pulse_error_after(0.05, 3600.0, 20, [600.0], samples=20_000)
    assert abs(even["wrong"][0] - even["formula"][0]) < 5 * even["error"][0]
    limit = r["formula"][1]
    assert recalibrate_after(0.05, 3600.0, 21, limit) == pytest.approx(600.0, rel=1e-9)
    assert recalibrate_after(0.001, 3600.0, 1, 0.1) == math.inf == recalibrate_after(0.0, 3600.0, 1, 0.1)
    for bad in (lambda: pulse_error_after(0.1, -1.0, 1, [1.0]), lambda: pulse_error_after(0.1, 1.0, 0, [1.0]), lambda: pulse_error_after(0.1, 1.0, 1, [2.0, 1.0]), lambda: recalibrate_after(0.1, 1.0, 1, 0.6)):
        with pytest.raises(ValidationError):
            bad()


# ------------------------------------------------------------------ the device lab
def test_controls_of_the_lab_change_the_device_and_the_result():
    from sansqrit.devices_a32 import device_run
    from sansqrit.lab_a32 import CONTROLS, lab_circuit, lab_device
    perfect = {"one_qubit_error": 0, "two_qubit_error": 0, "reads_1_for_0": 0, "reads_0_for_1": 0, "t1_us": 1e6, "t2_us": 2e6}
    model = lambda circuit, **device: {x["bits"]: x["model"] for x in device_run(lab_circuit(circuit, 3), lab_device({**perfect, **device}), shots=10)["results"]}
    assert model({"preset": "fourier"})["001"] > 0.999 and model({"preset": "ghz"})["111"] == pytest.approx(0.5, abs=1e-3)
    assert model({"preset": "fourier"}, links="all")["001"] > 0.999
    for name, worse in {"one_qubit_error": 0.02, "two_qubit_error": 0.05, "reads_1_for_0": 0.1, "reads_0_for_1": 0.1, "t1_us": 20, "t2_us": 20}.items():
        more = {"t2_us": 2} if name == "t1_us" else {}
        assert model({"preset": "fourier"}, **{name: worse, **more})["001"] < 0.95
    # waiting: the chance to read 0 is (1 + exp(-t/T2)) / 2
    assert model({"preset": "wait", "wait_us": 50}, t2_us=100)["000"] == pytest.approx((1 + math.exp(-0.5)) / 2, abs=1e-3)
    assert set(CONTROLS) == {"t1_us", "t2_us", "one_qubit_error", "two_qubit_error", "reads_1_for_0", "reads_0_for_1"}
    for bad in ({"qubits": 9}, {"qubits": 2.0}, {"links": "star"}, {"t1_us": 1, "t2_us": 3}, {"two_qubit_error": "0.1"}, {"two_qubit_error": float("nan")}, {"colour": 1}, []):
        with pytest.raises(ValidationError):
            lab_device(bad)
    for bad in ({}, {"preset": "teleport"}, {"preset": "wait", "wait_us": 201}, {"preset": "ghz", "more": 1}):
        with pytest.raises(ValidationError):
            lab_circuit(bad, 2)


def test_the_page_starts_runs_that_stay_with_their_uncertainty(tmp_path, clean_registry, monkeypatch):
    import urllib.error
    import urllib.request
    monkeypatch.setenv("SANSQRIT_HOME", str(tmp_path / "account"))
    from sansqrit.registry import REGISTRY
    from sansqrit.service_a30 import CompileServer

    def call(server, method, path, body=None, token=None):
        r = urllib.request.Request(server.url + path, method=method, data=None if body is None else json.dumps(body).encode(), headers={"Authorization": f"Bearer {token or server.token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=30) as a:
                return a.status, json.loads(a.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def finished(server, job):
        end = time.monotonic() + 60
        while True:
            _, r = call(server, "GET", f"/v1/lab/runs/{job}")
            if r["state"] not in {"queued", "running"}:
                return r
            assert time.monotonic() < end
            time.sleep(0.1)
    order = {"device": {"qubits": 3, "two_qubit_error": 0.02}, "circuit": {"preset": "ghz"}, "shots": 3000, "seed": 4}
    try:
        with CompileServer(tmp_path / "home") as server:
            with urllib.request.urlopen(server.url + "/lab", timeout=30) as page:
                text = page.read().decode()
                assert "Device lab" in text and "/lab.js" in text
            assert call(server, "GET", "/v1/lab/runs", token="x" * 32)[0] == 401
            status, r = call(server, "POST", "/v1/lab/runs", order)
            assert status == 202 and r["circuit"] == "ghz"
            done = finished(server, r["job"])
            assert done["state"] == "done" and [h["state"] for h in done["history"]] == ["queued", "running", "done"]
            result = done["result"]
            assert sum(x["count"] for x in result["results"]) == 3000 and all(x["interval"][0] <= x["share"] <= x["interval"][1] for x in result["results"])
            assert result["device"]["profile"]["gate_errors"]["CNOT"] == 0.02 and result["seed"] == 4 and result["scope"] == "model of a synthetic device"
            # a compiled program runs too
            job = call(server, "POST", "/v1/compile", {"file": "one.sq", "source": "simulate(2) {\n    q = quantum_register(2)\n    c = classical_register(2)\n    X(q[0])\n    measure(q[0], c[0])\n    measure(q[1], c[1])\n}\n"})[1]["job"]
            while call(server, "GET", f"/v1/jobs/{job}")[1]["state"] in {"waiting", "running"}:
                time.sleep(0.1)
            version = call(server, "GET", f"/v1/jobs/{job}")[1]
            assert version["state"] == "done", version
            own = finished(server, call(server, "POST", "/v1/lab/runs", {**order, "circuit": {"file": "one.sq", "version": version["version"]}})[1]["job"])
            assert max(own["result"]["results"], key=lambda x: x["count"])["bits"].endswith("01")
            for bad in ({**order, "shots": 0}, {**order, "device": {"qubits": 20}}, {"device": {}}, {**order, "circuit": {"file": "none.sq"}}, []):
                assert call(server, "POST", "/v1/lab/runs", bad)[0] == 400
            assert call(server, "POST", "/v1/lab/runs", {**order, "circuit": {"file": "none.sq", "version": 1}})[0] == 404 == call(server, "GET", "/v1/lab/runs/q_0")[0]
            assert call(server, "DELETE", f"/v1/lab/runs/{r['job']}")[0] == 409
            first = r["job"]
        with CompileServer(tmp_path / "home") as server:  # after a restart
            assert first in [x["job"] for x in call(server, "GET", "/v1/lab/runs")[1]["runs"]]
            assert call(server, "GET", f"/v1/lab/runs/{first}")[1]["result"] == result
    finally:
        REGISTRY._entries.pop("compiler.compile_program", None)


# ------------------------------------------------------------------ the release
def test_version_and_rows():
    import importlib

    import sansqrit as sq
    from sansqrit import catalog
    from sansqrit.catalog.status_a32 import CHANGES
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a32" and {k for k, v in CHANGES.items() if v[0] == "partial"} == {"V2-151", "CG-017", "REV-021"} and len(CHANGES) == 9
    assert all(rows[k]["status"] == v[0] and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            assert getattr(importlib.import_module("sansqrit." + module), name)
    for name in ("IBMQuantum", "to_ibm", "device_findings", "replay_job", "corrected_averages"):
        assert callable(getattr(sq, name))
