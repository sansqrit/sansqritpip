"""CMP-056, CMP-093 and CMP-121."""
import numpy as np
import pytest

from sansqrit.atoms_a33 import AtomLimits, MoveProfile, independent_set_program
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.lowering_a43 import check_quilt, lower_analog, lower_to_waveforms, route_moves, to_quilt
from sansqrit.pulse_a29 import Calibration, Frame, Linear, PulseProfile, PulseSet, Step, Waveform
from sansqrit.quantum.circuit_ir import CircuitIR

PROFILE = PulseProfile()


def pulses():
    frames = {"d0": Frame("p0", 5.0e9), "d1": Frame("p1", 5.1e9), "c01": Frame("p2", 4.0e9), "r0": Frame("p3", 7e9)}
    waves = {"x": Waveform("gaussian", 32, 0.5, (8.0,)), "flat": Waveform("constant", 64, 0.3), "read": Waveform("constant", 160, 0.2)}
    cals = (Calibration("X", (0,), (Step("play", ("d0",), "x"),)), Calibration("X", (1,), (Step("play", ("d1",), "x"),)),
            Calibration("Rz", (0,), (Step("shift_phase", ("d0",), Linear("t", -1.0)),), ("t",)),
            Calibration("CZ", (0, 1), (Step("barrier", ("d0", "d1", "c01")), Step("play", ("c01",), "flat"), Step("delay", ("d0",), 64))),
            Calibration("measure", (0,), (Step("capture", ("r0",), "read"),)))
    return PulseSet(frames, waves, cals)


def circuit():
    c = CircuitIR(2, 1).x(0).x(1).rz(0.5, 0).cz(0, 1).x(0)
    return c.measure(0, 0)


def test_routing_shortens_travel_and_keeps_the_circuit():
    profile = MoveProfile(2, 3, validated=True)
    c = CircuitIR(4).h(0).cx(0, 3).cz(1, 2).cz(0, 3).rz(0.4, 2).cx(3, 0)
    out = route_moves(c, profile)
    assert out["moves_checked"] and out["travel_um"] <= out["default_travel_um"] and sorted(set(out["placement"].values())) == sorted(out["placement"].values())
    far = CircuitIR(6).cz(0, 5).cz(0, 5).cz(0, 5)
    better = route_moves(far, profile)
    assert better["travel_um"] < better["default_travel_um"] / 2
    with pytest.raises(FeatureNotAvailableError, match="validated"):
        route_moves(c, MoveProfile(2, 3))
    with pytest.raises(FeatureNotAvailableError):
        route_moves(c, object())
    with pytest.raises(FeatureNotAvailableError):
        route_moves(CircuitIR(3).ccx(0, 1, 2), profile)
    with pytest.raises(ValidationError):
        route_moves(c, profile, rounds=99)


def test_waveforms_follow_the_timeline_and_the_limits():
    out = lower_to_waveforms(circuit(), pulses(), PROFILE)
    assert out["samples"] == 32 + 64 + 32 + 160 and out["peak"] == pytest.approx(0.5, abs=1e-2)
    first = out["frames"]["d0"][:32]
    assert np.allclose(first, pulses().waveforms["x"].samples())
    # the second X on qubit 0 comes after Rz: its phase is shifted by -0.5
    second = next(e for e in out["schedule"] if e["frame"] == "d0" and e["start"] > 0)
    assert second["phase"] == pytest.approx(-0.5)
    assert np.allclose(out["frames"]["d0"][second["start"]:second["start"] + 32], first * np.exp(-0.5j))
    with pytest.raises(VerificationError, match="jumps"):
        lower_to_waveforms(circuit(), pulses(), PROFILE, max_slew=0.05)
    with pytest.raises(FeatureNotAvailableError):
        lower_to_waveforms(circuit(), pulses(), PulseProfile(amplitude=0.4))
    with pytest.raises(FeatureNotAvailableError):
        lower_to_waveforms(circuit(), pulses(), None)
    with pytest.raises(FeatureNotAvailableError):
        lower_to_waveforms(CircuitIR(2).h(0), pulses(), PROFILE)
    with pytest.raises(ResourceLimitExceeded):
        lower_to_waveforms(circuit(), pulses(), PROFILE, max_samples=10)


def test_two_frames_on_one_port_must_not_add_above_the_limit():
    frames = {"a": Frame("p", 5e9), "b": Frame("p", 5e9)}
    waves = {"w": Waveform("constant", 32, 0.7)}
    ps = PulseSet(frames, waves, (Calibration("X", (0,), (Step("play", ("a",), "w"),)), Calibration("X", (1,), (Step("play", ("b",), "w"),))))
    with pytest.raises(VerificationError, match="port"):
        lower_to_waveforms(CircuitIR(2).x(0).x(1), ps, PROFILE)


def test_analog_programs_are_sampled_only_when_allowed():
    program = independent_set_program([(0, 0), (6, 0), (12, 0)], duration=2.0)
    out = lower_analog(program, AtomLimits(), dt=0.01)
    assert len(out["t_us"]) == 201 and out["t_us"][-1] == pytest.approx(2.0) and out["atoms"] == 3
    assert out["amplitude"][0] == pytest.approx(0) and out["amplitude"].max() > 1
    with pytest.raises(VerificationError):
        lower_analog(independent_set_program([(0, 0), (1, 0)], duration=2.0), AtomLimits(), dt=0.01)
    with pytest.raises(ValidationError):
        lower_analog(program, AtomLimits(), dt=0)
    with pytest.raises(FeatureNotAvailableError):
        lower_analog(program, None)


def test_quilt_is_accepted_by_pyquil():
    text = to_quilt(circuit(), pulses(), PROFILE)
    assert 'DEFFRAME 0 "d0"' in text and 'DEFFRAME 0 1 "c01"' in text and "DEFCAL RZ(%t) 0:" in text and "MEASURE 0 ro[0]" in text
    with pytest.raises(FeatureNotAvailableError):
        to_quilt(circuit(), pulses(), None)
    with pytest.raises(FeatureNotAvailableError):
        to_quilt(CircuitIR(2).h(0), pulses(), PROFILE)
    pytest.importorskip("pyquil")
    report = check_quilt(text)
    assert report["frames"] == 4 and report["waveforms"] == 3 and report["pulses"] >= 3
    with pytest.raises(VerificationError):
        check_quilt("DEFCAL (")
    with pytest.raises(VerificationError, match="not defined"):
        check_quilt(text.replace("NONBLOCKING PULSE 0 \"d0\" x", "NONBLOCKING PULSE 0 \"d0\" y", 1))
