"""Lowering to hardware forms, always against a declared profile and checked before anything is written
(CMP-056 moves, CMP-093 waveforms, CMP-121 Quil-T).

    route_moves(circuit, profile)                  # place qubits on the grid so that atoms travel less, then check the moves
    lower_to_waveforms(circuit, pulses, profile)   # samples per frame: amplitude, overlap and slew limits are checked
    lower_analog(program, limits, dt=0.004)        # sampled drive of a neutral-atom program
    to_quilt(circuit, pulses, profile)             # Quil-T text of the calibrated gates of the circuit
    check_quilt(text)                              # needs pyquil

Nothing here talks to a device or runs a pulse. The limits are those you declare; they do not show that a real machine
accepts the result, or that a calibration does what its gate promises.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .atoms_a33 import AtomLimits, AtomProgram, MoveProfile, check_moves, compile_moves
from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from .pulse_a29 import Linear, PulseProfile, PulseSet, _calibrated
from .quantum.circuit_ir import CircuitIR

__all__ = ["check_quilt", "lower_analog", "lower_to_waveforms", "route_moves", "to_quilt"]


# ---------------------------------------------------------------- moves
def _travel(steps) -> float:
    total = 0.0
    for s in steps:
        for m in s.get("moves", ()):
            total += float(np.hypot(m["to"][0] - m["from"][0], m["to"][1] - m["from"][1]))
    return total


def route_moves(circuit: CircuitIR, profile: MoveProfile, *, rounds: int = 4) -> dict[str, Any]:
    """Choose a site for every qubit (pairwise swaps while the travel falls), compile and verify the moves."""
    if not isinstance(profile, MoveProfile):
        raise FeatureNotAvailableError("only a MoveProfile is supported")
    sites = profile.rows * profile.columns
    if type(rounds) is not int or not 0 <= rounds <= 20:
        raise ValidationError("rounds lies between 0 and 20")
    default = compile_moves(circuit, profile)  # refuses unvalidated profiles and unsupported gates
    if sites > 256:
        raise ResourceLimitExceeded("placement is searched on at most 256 sites")
    n = circuit.n_qubits

    def placed(place: list[int]) -> CircuitIR:
        c = CircuitIR(sites)
        for i in circuit:
            if i.name != "barrier":
                c.append(i.name, [place[q] for q in i.qubits], i.params)
        return c

    best_place, best_steps, best = list(range(n)), default, _travel(default)
    for _ in range(rounds):
        improved = False
        for q in range(n):
            for s in range(sites):
                trial = list(best_place)
                if s in trial:
                    trial[trial.index(s)] = trial[q]
                trial[q] = s
                if trial == best_place:
                    continue
                steps = compile_moves(placed(trial), profile)
                if (_travel(steps), len(steps)) < (best - 1e-9, len(best_steps) + 1):
                    best_place, best_steps, best, improved = trial, steps, _travel(steps), True
        if not improved:
            break
    replayed = check_moves(best_steps, sites, profile)
    wanted = placed(best_place)
    if n <= 10 and sites <= 12:
        a, b = replayed.statevector(), wanted.statevector()
        if abs(abs(np.vdot(a, b)) - 1) > 1e-8:
            raise VerificationError("the moves do not carry out the circuit")
    return {"placement": {q: best_place[q] for q in range(n)}, "steps": best_steps, "travel_um": best, "default_travel_um": _travel(default),
            "moves_checked": True}


# ---------------------------------------------------------------- waveforms
def lower_to_waveforms(circuit: CircuitIR, pulses: PulseSet, profile: PulseProfile, *, max_slew: float | None = None,
                       max_samples: int = 2_000_000) -> dict[str, Any]:
    """Sample every frame's drive (complex envelope) over the whole circuit and check it against the profile."""
    if not isinstance(profile, PulseProfile):
        raise FeatureNotAvailableError("name the profile of the electronics; nothing is exported without one")
    pulses.check(profile)
    events = pulses.timeline(circuit)
    length = max((e.start + e.duration for e in events), default=0)
    if length * max(1, len(pulses.frames)) > max_samples:
        raise ResourceLimitExceeded(f"more than {max_samples} samples")
    frames = {name: np.zeros(length, complex) for name in pulses.frames}
    used = {name: np.zeros(length, bool) for name in pulses.frames}
    schedule = []
    for e in events:
        span = slice(e.start, e.start + e.duration)
        if used[e.frame][span].any():
            raise VerificationError(f"two pulses overlap on frame {e.frame}")
        used[e.frame][span] = True
        if e.operation == "play":
            frames[e.frame][span] = pulses.waveforms[e.waveform].samples() * np.exp(1j * e.phase)
        schedule.append({"frame": e.frame, "port": e.port, "start": e.start, "duration": e.duration, "operation": e.operation,
                         "waveform": e.waveform, "frequency": e.frequency, "phase": e.phase})
    ports: dict[str, np.ndarray] = {}
    for name, f in pulses.frames.items():
        ports[f.port] = ports.get(f.port, 0) + np.abs(frames[name])
    peak = max((float(p.max()) for p in ports.values() if p.size), default=0.0)
    if peak > profile.amplitude * (1 + 1e-12):
        raise VerificationError(f"the sum of the pulses on a port reaches {peak:.4g}, more than {profile.amplitude}")
    slew = max((float(np.abs(np.diff(np.concatenate([[0], w, [0]]))).max()) for w in frames.values()), default=0.0)
    if max_slew is not None and slew > max_slew:
        raise VerificationError(f"a drive jumps by {slew:.4g} between samples, more than {max_slew}")
    return {"profile": profile.name, "dt": profile.dt, "samples": length, "frames": frames, "schedule": schedule, "peak": peak, "largest_step": slew}


def lower_analog(program: AtomProgram, limits: AtomLimits, *, dt: float = 0.004, max_samples: int = 1_000_000) -> dict[str, Any]:
    """Amplitude, detuning and phase of a neutral-atom program on a time grid (microseconds); the program must pass its limits."""
    if not isinstance(program, AtomProgram) or not isinstance(limits, AtomLimits):
        raise FeatureNotAvailableError("an AtomProgram and the AtomLimits of the machine are needed")
    problems = program.problems(limits)
    if problems:
        raise VerificationError("the machine cannot run this program: " + "; ".join(problems))
    if not dt > 0 or program.duration / dt > max_samples:
        raise ValidationError("dt is positive and gives at most one million samples")
    times = np.arange(int(round(program.duration / dt)) + 1) * dt
    times[-1] = program.duration
    values = np.array([program.light(float(t)) for t in times])
    return {"t_us": times, "amplitude": values[:, 0], "detuning": values[:, 1], "phase": values[:, 2], "atoms": program.atoms}


# ---------------------------------------------------------------- Quil-T
_QUIL = {"I": "I", "X": "X", "Y": "Y", "Z": "Z", "H": "H", "S": "S", "T": "T", "Rx": "RX", "Ry": "RY", "Rz": "RZ", "Phase": "PHASE",
         "CNOT": "CNOT", "CZ": "CZ", "SWAP": "SWAP", "iSWAP": "ISWAP", "CP": "CPHASE", "Toffoli": "CCNOT"}


def _number(x) -> str:
    return format(float(x), ".17g")


def _value(z: complex) -> str:
    z = complex(z)
    return f"{_number(z.real)}{'+' if z.imag >= 0 else '-'}{_number(abs(z.imag))}*i"


def to_quilt(circuit: CircuitIR, pulses: PulseSet, profile: PulseProfile) -> str:
    """Frames, waveforms (as samples), one DEFCAL per calibration used by the circuit, then the circuit."""
    if not isinstance(profile, PulseProfile):
        raise FeatureNotAvailableError("name the profile of the electronics; nothing is exported without one")
    pulses.check(profile)
    c = _calibrated(circuit, pulses)
    needed = []
    for i in c:
        if i.name == "barrier":
            continue
        for wires in ([(q,) for q in i.qubits] if i.name == "measure" else [i.qubits]):
            k = pulses.find(i.name, wires)
            if k not in needed:
                needed.append(k)
    owners: dict[str, set[int]] = {}
    for k in pulses.calibrations:
        for s in k.steps:
            for f in s.frames:
                owners.setdefault(f, set(k.qubits)).intersection_update(k.qubits)
    everyone = {name: set() for name in owners}
    for k in pulses.calibrations:
        for s in k.steps:
            for f in s.frames:
                everyone[f] |= set(k.qubits)
    of_frame = {f: " ".join(map(str, sorted(owners[f] or everyone[f]))) + f' "{f}"' for f in owners}
    used_frames = sorted({f for k in needed for s in k.steps for f in s.frames})
    lines = [f"DECLARE ro BIT[{c.n_clbits}]"] if c.n_clbits else []
    for f in used_frames:
        lines += [f"DEFFRAME {of_frame[f]}:", f"    SAMPLE-RATE: {_number(1 / profile.dt)}", f"    INITIAL-FREQUENCY: {_number(pulses.frames[f].frequency)}"]
    for name in sorted({s.value for k in needed for s in k.steps if s.operation in ("play", "capture")}):
        lines += [f"DEFWAVEFORM {name}:", "    " + ", ".join(map(_value, pulses.waveforms[name].samples()))]
    for k in needed:
        parameters = f"({', '.join('%' + p for p in k.parameters)})" if k.parameters else ""
        if k.gate == "measure":
            lines.append(f"DEFCAL MEASURE {k.qubits[0]} addr:")
        else:
            if k.gate not in _QUIL:
                raise FeatureNotAvailableError(f"the gate {k.gate} has no name in Quil")
            lines.append(f"DEFCAL {_QUIL[k.gate]}{parameters} {' '.join(map(str, k.qubits))}:")
        for s in k.steps:
            frame = of_frame[s.frames[0]]
            if s.operation == "play":
                lines.append(f"    NONBLOCKING PULSE {frame} {s.value}")
            elif s.operation == "capture":
                lines.append(f"    NONBLOCKING CAPTURE {frame} {s.value} addr")
            elif s.operation == "delay":
                lines.append(f"    DELAY {frame} {_number(s.value * profile.dt)}")
            elif s.operation == "barrier":
                lines.append("    FENCE " + " ".join(map(str, k.qubits)))
            elif s.operation in ("shift_phase", "set_phase", "shift_frequency", "set_frequency"):
                v = s.value
                text = f"{_number(v.factor)}*%{v.parameter}+{_number(v.offset)}" if isinstance(v, Linear) else _number(v)
                lines.append(f"    {s.operation.upper().replace('_', '-')} {frame} {text}")
            else:
                raise FeatureNotAvailableError(f"{s.operation} is outside the written subset of Quil-T")
    for i in c:
        if i.name == "barrier":
            lines.append("FENCE " + " ".join(map(str, i.qubits or range(c.n_qubits))))
        elif i.name == "measure":
            lines += [f"MEASURE {q} ro[{b}]" for q, b in zip(i.qubits, i.clbits)]
        else:
            angles = i.numeric_params()
            text = f"({','.join(map(_number, angles))})" if angles else ""
            lines.append(f"{_QUIL[i.name]}{text} {' '.join(map(str, i.qubits))}")
    return "\n".join(lines) + "\n"


def check_quilt(text: str) -> dict[str, Any]:
    """Parse with pyQuil and check that every pulse names a defined frame and waveform."""
    try:
        from pyquil import Program
    except ImportError:
        raise FeatureNotAvailableError("this check needs pyquil") from None
    try:
        program = Program(text)
    except Exception as e:  # the parser raises its own error types
        raise VerificationError(f"pyQuil does not accept the text: {e}") from e
    frames = {f.name for f in program.frames}
    waveforms = set(program.waveforms)
    pulses = 0
    for calibration in list(program.calibrations) + list(program.measure_calibrations):
        for instruction in calibration.instrs:
            frame = getattr(instruction, "frame", None)
            if frame is not None:
                if frame not in program.frames:
                    raise VerificationError(f"the frame {frame} is not defined")
            waveform = getattr(instruction, "waveform", None) or getattr(instruction, "waveform_name", None)
            if waveform is not None:
                pulses += 1
                if getattr(waveform, "name", waveform) not in waveforms:
                    raise VerificationError("a pulse names a waveform that is not defined")
    return {"accepted": True, "frames": len(frames), "waveforms": len(waveforms), "calibrations": len(program.calibrations), "pulses": pulses}
