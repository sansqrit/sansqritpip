"""The noise workbench must recover what was put into a model, with honest ranges, from saved inputs."""
import json
import math

import numpy as np
import pytest

from sansqrit.device_a24 import DeviceRecord, emulate_device
from sansqrit.device_profile import DeviceProfile
from sansqrit.errors import ValidationError
from sansqrit.noise_lab_a34 import NoiseLab, analyse, benchmarking_experiment, decay_experiment, fit_counts, interleaved_error, readout_experiment
from sansqrit.quantum.simulator import apply_matrix, instruction_matrix

T1, T2 = 90e-6, 60e-6


def device(**errors):
    p = DeviceProfile("model", 2, ("I", "X", "SX", "Rz", "CZ"), ((0, 1),), {"I": 1e-6, "X": 4e-8, "SX": 4e-8, "Rz": 1e-9, "CZ": 1e-7}, (T1, 2 * T1), (T2, 1.5 * T2), gate_errors=errors)
    return DeviceRecord("test", "1", p, ((0.02, 0.05), (0.01, 0.03)))


def runner(record, seed=0):
    rng = np.random.default_rng(seed)

    def run(circuits, shots):
        out = []
        for c in circuits:
            p = emulate_device(c, record, compile=False)["probabilities"]
            keys, q = list(p), np.array(list(p.values()))
            out.append(dict(zip(keys, rng.multinomial(shots, q / q.sum()).tolist())))
        return out
    return run


def test_known_times_and_reading_errors_are_recovered(tmp_path):
    lab, run = NoiseLab(tmp_path / "noise"), runner(device(), 1)
    waits = [0, 10, 25, 45, 70, 110, 160, 230]
    a = lab.measure("t1", decay_experiment("t1", waits, gate_time=1e-6), run, shots=4000, source="model")
    b = lab.measure("echo", decay_experiment("echo", [w - w % 2 for w in waits], gate_time=1e-6), run, shots=4000)
    c = lab.measure("ramsey", decay_experiment("ramsey", range(0, 160, 5), gate_time=1e-6, turns_per_second=2e4), run, shots=2000)
    r = lab.measure("reading", readout_experiment(2), run, shots=20_000)
    assert a["t1"]["low"] < T1 < a["t1"]["high"] and b["t2_echo"]["low"] < T2 < b["t2_echo"]["high"] and c["t2_star"]["low"] < T2 < c["t2_star"]["high"]
    assert abs(c["offset_hz"]["value"]) < 300 and all(0.3 < x["misfit"] < 2.5 for x in (a, b, c)) and a["t1"]["high"] / a["t1"]["low"] < 1.3
    for q, (up, down) in enumerate(device().readout):
        assert r[f"reads_1_for_0[{q}]"]["low"] < up < r[f"reads_1_for_0[{q}]"]["high"] and r[f"reads_0_for_1[{q}]"]["low"] < down + 1e-3 and down < r[f"reads_0_for_1[{q}]"]["high"]
    # results come from the files alone
    again = NoiseLab(tmp_path / "noise")
    assert again.names() == ["echo", "ramsey", "reading", "t1"] and again.result("t1") == a and [x["name"] for x in again.report()] == again.names()
    saved = again.load("t1")
    assert len(saved["circuits"]) == len(saved["counts"]) == 8 and saved["source"] == "model" and a["shots"] == 32_000
    with pytest.raises(ValidationError, match="not overwritten"):
        lab.measure("t1", readout_experiment(), run, shots=10)
    path = tmp_path / "noise" / "t1.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body["counts"][0] = {"0": 4000}
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValidationError, match="changed"):
        again.result("t1")


def test_ranges_contain_the_truth_as_often_as_they_say():
    e = decay_experiment("t1", [0, 20, 40, 80, 120, 200], gate_time=1e-6)
    t = np.array(e["settings"]["waits"]) * 1e-6
    p, rng, inside = 0.03 + 0.92 * np.exp(-t / T1), np.random.default_rng(2), 0
    for _ in range(120):
        r = analyse(e, [{"1": int(k), "0": 500 - int(k)} for k in rng.binomial(500, p)], 500)
        inside += r["t1"]["low"] <= T1 <= r["t1"]["high"]
    assert 108 <= inside  # 114 are expected
    # a wrong model is visible: two times instead of one
    q = 0.03 + 0.46 * np.exp(-t / 15e-6) + 0.46 * np.exp(-t / 300e-6)
    assert analyse(e, [{"1": int(k), "0": 20_000 - int(k)} for k in 20_000 * q], 20_000)["misfit"] > 5


def noisy_cliffords(p, qubits, extra=None, reading=0.0, seed=0):
    """Depolarizing noise after every random operation (at the barriers), exactly as benchmarking assumes."""
    rng, d = np.random.default_rng(seed), 2**qubits

    def run(circuits, shots):
        out = []
        for c in circuits:
            v, keep, between = np.eye(d, dtype=complex)[0], 1.0, 0
            for x in c:
                if x.name == "barrier":
                    odd = extra is not None and between % 2 == 1
                    keep *= extra if odd else p
                    between += 1
                elif x.is_gate:
                    v = apply_matrix(v, qubits, instruction_matrix(x), x.qubits)
            assert abs(v[0]) == pytest.approx(1, abs=1e-9)  # the whole row does nothing
            zero = keep * p + (1 - keep * p) / d
            k = int(rng.binomial(shots, zero * (1 - reading) + (1 - zero) * reading))
            out.append({"0" * qubits: k, "1" * qubits: shots - k})
        return out
    return run


@pytest.mark.parametrize("qubits, p, lengths", [(1, 0.996, (1, 20, 60, 120, 200)), (2, 0.97, (1, 5, 12, 25, 45))])
def test_benchmarking_recovers_the_error(tmp_path, qubits, p, lengths):
    e = benchmarking_experiment(lengths, 12, qubits=qubits, seed=3)
    r = NoiseLab(tmp_path).measure("rb", e, noisy_cliffords(p, qubits, reading=0.04, seed=4), shots=2000)
    true = (1 - p) * (1 - 1 / 2**qubits)
    assert r["error_per_clifford"]["low"] < true < r["error_per_clifford"]["high"] and r["error_per_clifford"]["value"] == pytest.approx(true, rel=0.12) and len(e["circuits"]) == 12 * len(lengths)


def test_one_gate_between_the_others():
    p, q, lengths = 0.99, 0.985, (1, 5, 12, 25, 45, 80)
    a = benchmarking_experiment(lengths, 15, qubits=2, seed=5)
    b = benchmarking_experiment(lengths, 15, qubits=2, gate="CZ", seed=6)
    ref, mixed = analyse(a, noisy_cliffords(p, 2, seed=7)(a["circuits"], 3000), 3000), analyse(b, noisy_cliffords(p, 2, extra=q, seed=8)(b["circuits"], 3000), 3000)
    r, true = interleaved_error(ref, mixed, 2), 0.75 * (1 - q)
    assert r["high"] < r["at_most"] and r["value"] == pytest.approx(true, rel=0.25) and r["low"] - 1e-3 < true < r["high"] + 1e-3
    # how often the range contains the truth, with counts drawn from the same decays
    rng, inside, m = np.random.default_rng(9), 0, np.repeat(lengths, 15)
    for _ in range(60):
        fits = []
        for e, decay in ((a, p), (b, p * q)):
            k = rng.binomial(3000, 0.25 + 0.75 * decay**m)
            fits.append(analyse(e, [{"00": int(x), "11": 3000 - int(x)} for x in k], 3000))
        r = interleaved_error(*fits, 2)
        inside += r["low"] < true < r["high"]
    assert inside >= 52  # 57 are expected


def test_a_device_model_end_to_end():
    """Gate errors of the model, seen by benchmarking with native gates: X, SX and Rz all have the same known error."""
    e = benchmarking_experiment((1, 30, 80, 160), 6, seed=9)
    # every operation becomes Rz SX Rz SX Rz, so the error per operation is known from the channels
    from sansqrit.quantum.circuit_ir import CircuitIR
    from sansqrit.quantum.information import pauli_transfer
    record = device(SX=2e-3)
    t = pauli_transfer(record.gate_channel("SX", (0,)))[1]
    per_gate = (1 - (np.trace(t) - 1) / 3) / 2
    out = []
    for c in e["circuits"]:
        native, u = CircuitIR(1, 1), np.eye(2, dtype=complex)

        def flush(u):
            a, b, g = _zyz(u)
            native.rz(g, 0).sx(0).rz(b + math.pi, 0).sx(0).rz(a + math.pi, 0)
        for x in c:
            if x.name == "barrier":
                flush(u)
                u = np.eye(2, dtype=complex)
            elif x.is_gate:
                u = instruction_matrix(x) @ u
        flush(u)
        out.append(native.measure(0, 0))
    r = analyse(e, runner(record, 10)(out, 3000), 3000)
    assert r["error_per_clifford"]["value"] == pytest.approx(2 * per_gate, rel=0.1) and per_gate == pytest.approx(2e-3, rel=0.2)


def _zyz(u):
    u = u / np.sqrt(np.linalg.det(u))
    b = 2 * math.atan2(abs(u[1, 0]), abs(u[0, 0]))
    plus, minus = (2 * np.angle(u[1, 1]) if abs(u[1, 1]) > 1e-9 else 0.0), (2 * np.angle(u[1, 0]) if abs(u[1, 0]) > 1e-9 else 0.0)
    return (plus + minus) / 2, b, (plus - minus) / 2


def test_wrong_input_is_refused(tmp_path):
    lab = NoiseLab(tmp_path)
    e = readout_experiment()
    for f in (lambda: decay_experiment("t1", [1, 2], gate_time=1), lambda: decay_experiment("echo", [0, 1, 2, 3], gate_time=1), lambda: decay_experiment("x", range(9), gate_time=1), lambda: benchmarking_experiment([1, 2]),
              lambda: lab.measure("../x", e, None, shots=1), lambda: lab.load("none"), lambda: lab.measure("a", e, lambda c, s: [], shots=5), lambda: lab.measure("a", e, lambda c, s: [{"0": 1}] * 2, shots=5),
              lambda: fit_counts(lambda q, x: x, [1], [1], 1, [1], [0], [1], names=["a"]), lambda: analyse({"kind": "?"}, [], 1)):
        with pytest.raises(ValidationError):
            f()
    assert lab.names() == []
