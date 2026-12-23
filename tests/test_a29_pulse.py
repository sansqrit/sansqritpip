"""OpenQASM 3 for Amazon Braket and for pulse calibrations, checked by the Braket simulator and the OpenPulse reference parser."""
import importlib.util
import math
from dataclasses import replace

import numpy as np
import pytest

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, UnboundParameterError, ValidationError
from sansqrit.pulse_a29 import (BRAKET_SIMULATOR, BraketProfile, Calibration, Frame, Linear, PulseProfile, PulseSet, Step, Waveform, check_braket_qasm,
                                from_openpulse, run_braket_qasm, to_braket_qasm, to_openpulse)
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET, CircuitIR, Parameter

BRAKET = pytest.mark.skipif(importlib.util.find_spec("braket") is None, reason="needs the Braket SDK")
PARSER = pytest.mark.skipif(importlib.util.find_spec("openpulse") is None, reason="needs openpulse")
SMALL = BraketProfile("small device", frozenset({"ry", "rz", "cnot", "i"}), 5, global_phase=False)
REFUSED = (ValidationError, FeatureNotAvailableError, ResourceLimitExceeded)


def every_gate():
    rng, c = np.random.default_rng(3), CircuitIR(4, global_phase=0.7)
    for g, (k, p) in INSTRUCTION_SET.items():
        c.append(g, rng.permutation(4)[:k or 4].tolist(), rng.uniform(-3, 3, p).tolist())
    return c


# ------------------------------------------------------------------------- Braket
def test_text_stays_inside_the_profile():
    report = check_braket_qasm(to_braket_qasm(every_gate()))
    assert set(report["gates"]) <= BRAKET_SIMULATOR.operations and report["qubits"] == 4
    assert set(check_braket_qasm(to_braket_qasm(every_gate(), profile=SMALL), SMALL)["gates"]) <= SMALL.operations
    with pytest.raises(ResourceLimitExceeded):
        to_braket_qasm(CircuitIR(6).h(0), profile=SMALL)
    with pytest.raises(FeatureNotAvailableError, match="condition"):
        to_braket_qasm(CircuitIR(1, 1).measure(0, 0).x(0, condition=(0, 1)))
    with pytest.raises(FeatureNotAvailableError, match="follows"):
        to_braket_qasm(CircuitIR(1, 1).measure(0, 0).x(0))
    with pytest.raises(UnboundParameterError):
        to_braket_qasm(CircuitIR(1).rx(Parameter("a"), 0))
    with pytest.raises(FeatureNotAvailableError, match="ry, rz or cnot"):
        to_braket_qasm(CircuitIR(1).h(0), profile=replace(SMALL, operations=frozenset({"h"})))


CHANGES = [("cnot", "cx"), ("cnot q[0], q[2]", "cnot q[0], q[0]"), ("i q[1]", "i q[7]"), ("ry(1.1)", "ry"), ("ry(1.1)", "ry(1e999)"), ("OPENQASM 3.0;", "OPENQASM 2.0;"),
           ("bit[4] b;", "bit[4] b; if (b[0]) x q[0];"), ("qubit[3]", "qubit[300]"), ("measure q[2];", "measure q[2]; x q[2];"), ("measure q[2];", "measure q[0];"),
           ("bit[4] b;", "bit[4] b; reset q[0];"), ("bit[4] b;", "bit[4] b;\n#pragma braket noise bit_flip(0.1) q[0]\n;"), ("bit[4] b;", "bit[4] b; include \"stdgates.inc\";"),
           ("measure q[2];", "measure q[2]")]


@pytest.mark.parametrize("old, new", CHANGES)
def test_nothing_outside_the_profile_reaches_a_simulator_or_device(old, new, monkeypatch):
    text = to_braket_qasm(CircuitIR(3, 4).ry(1.1, 0).cx(0, 2).measure([0, 2], [3, 0]))
    assert text.count(old) >= 1
    with pytest.raises(REFUSED):
        check_braket_qasm(text.replace(old, new, 1))
    if importlib.util.find_spec("braket") is not None:
        from braket.devices import LocalSimulator
        monkeypatch.setattr(LocalSimulator, "run", lambda *a, **k: pytest.fail("the program was submitted"))
        with pytest.raises(REFUSED):
            run_braket_qasm(text.replace(old, new, 1))


def test_devices_that_measure_everything_or_nothing():
    text = to_braket_qasm(CircuitIR(3, 4).ry(1.1, 0).cx(0, 2).measure([0, 2], [3, 0]))
    with pytest.raises(FeatureNotAvailableError, match="all qubits"):
        check_braket_qasm(text, replace(BRAKET_SIMULATOR, all_measured=True))
    with pytest.raises(FeatureNotAvailableError, match="no global phase"):
        check_braket_qasm("OPENQASM 3.0; qubit[1] q; gphase(0.5); h q[0];", replace(BRAKET_SIMULATOR, global_phase=False))


@BRAKET
def test_the_braket_simulator_gets_the_same_state():
    from braket.devices import LocalSimulator
    from braket.ir.openqasm import Program
    own = BraketProfile.from_device(LocalSimulator())
    assert own.operations - {"unitary"} == BRAKET_SIMULATOR.operations and own.qubits == BRAKET_SIMULATOR.qubits
    c = every_gate()
    for profile in (own, replace(SMALL, global_phase=True)):
        r = LocalSimulator().run(Program(source=to_braket_qasm(c, profile=profile) + "#pragma braket result state_vector\n"), shots=0).result()
        v = np.asarray(r.values[0]).reshape((2,) * 4).transpose().reshape(-1)
        assert np.abs(v - c.statevector()).max() < 1e-10


@BRAKET
def test_counts_use_the_bits_of_the_circuit():
    counts = run_braket_qasm(to_braket_qasm(CircuitIR(3, 4).ry(1.1, 0).cx(0, 2).measure([0, 2], [3, 0])), shots=20_000)
    assert set(counts) == {"0000", "1001"} and abs(counts["1001"] / 20_000 - math.sin(0.55) ** 2) < 0.015


# ------------------------------------------------------------------------- pulses
def device():
    waves = {"g": Waveform("gaussian", 160, 0.5, (40.0,)), "d": Waveform("drag", 160, 0.4 - 0.1j, (40.0, 1.5)), "sq": Waveform("gaussian_square", 640, 0.3, (512.0, 16.0)),
             "c": Waveform("constant", 1600, 0.2), "raw": Waveform.sampled(0.1 * np.exp(-1j * np.arange(16)))}
    frames = {"f0": Frame("d0", 5.1e9), "f1": Frame("d1", 5.0e9, -0.25), "u0": Frame("d0", 5.0e9), "r0": Frame("m0", 7e9), "r1": Frame("m1", 7.1e9)}

    def turn(q, *names):
        return Calibration("Rz", (q,), tuple(Step("shift_phase", (n,), Linear("theta", -1.0)) for n in names), ("theta",))
    both = ("f0", "f1", "u0")
    cals = (Calibration("SX", (0,), (Step("play", ("f0",), "d"),)), Calibration("SX", (1,), (Step("play", ("f1",), "g"),)),
            Calibration("X", (0,), (Step("play", ("f0",), "g"), Step("delay", ("f0",), 32), Step("play", ("f0",), "raw"))), turn(0, "f0"), turn(1, "f1", "u0"),
            Calibration("CNOT", (0, 1), (Step("barrier", both), Step("play", ("u0",), "sq"), Step("shift_phase", ("f0",), -math.pi / 2), Step("barrier", both))),
            *(Calibration("measure", (q,), (Step("play", (f"r{q}",), "c"), Step("capture", (f"r{q}",), "c"))) for q in (0, 1)))
    return PulseSet(frames, waves, cals)


def program():
    c = CircuitIR(2, 2)
    c.append("SX", [0])
    c.rz(0.7, 0)
    c.append("SX", [0])
    c.rz(-0.2, 1)
    c.cx(0, 1)
    c.barrier(0, 1)
    c.measure(0, 0)
    c.measure(1, 1)
    return c


def test_waveforms():
    g = device().waveforms["g"].samples()
    assert len(g) == 160 and np.allclose(g, g[::-1]) and abs(g.max()) <= 0.5
    d = Waveform("drag", 400, 1.0, (40.0, 2.0)).samples()
    assert np.allclose(d.imag[1:-1], 2.0 * np.gradient(d.real)[1:-1], atol=2e-4)  # the second part is beta times the slope of the first
    s = device().waveforms["sq"].samples()
    assert np.allclose(s[64:-64], 0.3) and abs(s[0]) < 0.001
    for bad in (lambda: Waveform("triangle", 16), lambda: Waveform("gaussian", 16, 1.0, (0.0,)), lambda: Waveform("gaussian_square", 16, 1.0, (32.0, 1.0)), lambda: Waveform("constant", 0),
                lambda: Waveform("constant", 16, math.nan), lambda: Waveform.sampled([])):
        with pytest.raises(ValidationError):
            bad()


def test_timeline():
    events = [(e.start, e.duration, e.port, e.operation, round(e.phase, 9)) for e in device().timeline(program())]
    assert events == [(0, 160, "d0", "play", 0.0), (160, 160, "d0", "play", -0.7), (320, 640, "d0", "play", 0.2), (960, 1600, "m0", "play", 0.0), (960, 1600, "m1", "play", 0.0),
                      (2560, 1600, "m0", "capture", 0.0), (2560, 1600, "m1", "capture", 0.0)]


@pytest.mark.parametrize("change, match", [(dict(granularity=64), "duration"), (dict(amplitude=0.3), "reaches"), (dict(ports=frozenset({"d0"})), "no port"), (dict(frequencies=(0, 6e9)), "frequency"),
                                           (dict(operations=frozenset({"play"})), "no instruction"), (dict(minimum=32), "duration")])
def test_a_device_that_cannot_do_it_refuses(change, match):
    s = device()
    assert s.check(PulseProfile(ports=frozenset({"d0", "d1", "m0", "m1"})))["calibrations"] == 8
    with pytest.raises(FeatureNotAvailableError, match=match):
        to_openpulse(program(), s, profile=PulseProfile(**change))


def test_missing_and_wrong_calibrations():
    s = device()
    for c in (CircuitIR(2).h(0), CircuitIR(2).cx(1, 0)):
        with pytest.raises(FeatureNotAvailableError, match="no calibration"):
            to_openpulse(c, s)
    play = Step("play", ("f0",), "g")
    for bad in (Calibration("SX", (0,), (Step("play", ("nope",), "g"),)), Calibration("SX", (0,), (Step("play", ("f0",), "nope"),)), Calibration("SX", (0, 1), (play,)), Calibration("Rz", (0,), (play,)),
                Calibration("measure", (0,), (play,)), Calibration("SX", (0,), (Step("shift_phase", ("f0",), Linear("x")),)), Calibration("SX", (0,), (Step("warp", ("f0",), 1.0),)),
                Calibration("ECR", (0, 1), (play,))):
        with pytest.raises((ValidationError, FeatureNotAvailableError)):
            PulseSet(s.frames, s.waveforms, (bad,))
    with pytest.raises(ValidationError, match="twice"):
        PulseSet(s.frames, s.waveforms, (s.calibrations[0], s.calibrations[0]))
    with pytest.raises(ValidationError):
        PulseSet({"play": Frame("d0", 5e9)}, {}, ())


@PARSER
@pytest.mark.parametrize("keyword", ["port", "extern port"])
def test_the_reference_parser_reads_the_same_calibrations(keyword):
    s, c = from_openpulse(to_openpulse(program(), device(), port_keyword=keyword))
    assert s == device() and [(i.name, i.qubits, i.params, i.clbits) for i in c] == [(i.name, i.qubits, i.params, i.clbits) for i in program()]
    assert s.timeline(c) == device().timeline(program())


@PARSER
def test_waveforms_may_stand_inside_a_play_and_angles_may_be_calculated():
    text = to_openpulse(program(), device()).replace("play(f1, g)", "play(f1, constant(0.1, 32dt))").replace("-1.0 * theta + 0.0", "-(theta / 2) - pi / 4", 1)
    s, _ = from_openpulse(text)
    assert s.waveforms[s.find("SX", (1,)).steps[0].value] == Waveform("constant", 32, 0.1)
    v = s.find("Rz", (0,)).steps[0].value
    assert (v.factor, v.offset) == pytest.approx((-0.5, -math.pi / 4))


@PARSER
@pytest.mark.parametrize("old, new", [("160dt", "160ns"), ("160dt", "160.5dt"), ("play(f1, g)", "play(f9, g)"), ("play(f1, g)", "while (true) { play(f1, g); }"), ("play(f1, g)", "warp(f1, g)"),
                                      ("defcal sx $1", "defcal foo $1"), ("play(f1, g)", "play(f1 g)"), ("sx $0;\nrz", "h $0;\nrz"), ("sx $0;\nrz", "ctrl @ x $0, $1;\nrz"), ("gaussian(complex", "sech(complex"),
                                      ("-1.0 * theta", "theta * theta"), ("angle[64] theta) $0", "pi) $0"), ("return capture_v2(r0, c)", "play(r0, c)"), ("waveform g", "waveform f0")])
def test_other_calibrations_are_refused(old, new):
    text = to_openpulse(program(), device())
    assert old in text
    with pytest.raises((ValidationError, FeatureNotAvailableError)):
        from_openpulse(text.replace(old, new, 1))


def test_the_parser_is_named_when_it_is_missing():
    if importlib.util.find_spec("openpulse") is None:
        with pytest.raises(FeatureNotAvailableError, match=r"sansqrit\[openpulse\]"):
            from_openpulse("OPENQASM 3.0;")
