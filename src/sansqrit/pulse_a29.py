"""OpenQASM 3 for two readers with rules of their own: Amazon Braket, and pulse calibrations (OpenPulse).

Both parts write a small part of the language and check it before anything is sent. Whatever lies outside raises an error that names
it. Calibrations describe pulses; this module neither measures a device nor says whether a pulse does what its gate promises.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, UnboundParameterError, ValidationError
from .quantum.circuit_ir import INSTRUCTION_SET, CircuitIR

__all__ = ["BRAKET_SIMULATOR", "BraketProfile", "Calibration", "Frame", "Linear", "PulseEvent", "PulseProfile", "PulseSet", "Step",
           "Waveform", "check_braket_qasm", "from_openpulse", "run_braket_qasm", "to_braket_qasm", "to_openpulse"]

_MAX_TEXT = 16 << 20


# ------------------------------------------------------------------------- Amazon Braket
@dataclass(frozen=True)
class BraketProfile:
    """What a Braket device accepts. ``from_device`` reads it from the device's own description."""

    name: str
    operations: frozenset[str]
    qubits: int
    global_phase: bool = True
    all_measured: bool = False
    contiguous: bool = False

    @classmethod
    def from_device(cls, device) -> "BraketProfile":
        """From ``device.properties`` of the Braket SDK, for example of ``LocalSimulator()``. Nothing is run."""
        p = device.properties
        try:
            action = next(v for k, v in p.action.items() if str(getattr(k, "value", k)) == "braket.ir.openqasm.program")
            ops = {str(o) for o in action.supportedOperations}
            count = int(p.paradigm.qubitCount)
        except (AttributeError, StopIteration, TypeError) as e:
            raise FeatureNotAvailableError("this device does not describe an OpenQASM 3 interface for gates") from e
        flag = lambda name: bool(getattr(action, name, False))  # noqa: E731
        return cls(str(getattr(device, "name", "device")), frozenset(o.lower() for o in ops), count, "GPhase" in ops,
                   flag("requiresAllQubitsMeasurement"), flag("requiresContiguousQubitIndices"))


BRAKET_SIMULATOR = BraketProfile("local simulator", frozenset(
    "ccnot cnot cphaseshift cphaseshift00 cphaseshift01 cphaseshift10 cswap cv cy cz ecr gphase gpi gpi2 h i iswap ms phaseshift prx "
    "pswap rx ry rz s si swap t ti u v vi x xx xy y yy z zz".split()), 26)
_QUBITS = {**dict.fromkeys("gpi gpi2 h i phaseshift prx rx ry rz s si t ti v vi x y z".split(), 1), "ccnot": 3, "cswap": 3}
_ANGLES = {**dict.fromkeys("cphaseshift cphaseshift00 cphaseshift01 cphaseshift10 gpi gpi2 phaseshift pswap rx ry rz xx xy yy zz".split(), 1), "prx": 2, "ms": 3}
_FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_CALL = re.compile(rf"([a-z]\w*)(?:\(({_FLOAT}(?:\s*,\s*{_FLOAT})*)\))?\s+(q\[\d+\](?:\s*,\s*q\[\d+\])*)")


def _bound(circuit) -> CircuitIR:
    from .interop import as_ir
    c = as_ir(circuit)
    if not c.is_bound():
        raise UnboundParameterError("give every parameter a value before exporting")
    return c


def to_braket_qasm(circuit, *, profile: BraketProfile = BRAKET_SIMULATOR) -> str:
    """OpenQASM 3 in Braket's gate names, for gates followed by measurements. Gates that the device lacks are rewritten exactly."""
    from .interop import _BRAKET
    from .qir_a29 import lower_gates
    c = _bound(circuit)
    if c.n_qubits > profile.qubits:
        raise ResourceLimitExceeded(f"{profile.name} has {profile.qubits} qubits, the circuit needs {c.n_qubits}")
    have = {k for k, v in _BRAKET.items() if v in profile.operations}
    if not {"Ry", "Rz", "CNOT"} <= have:
        raise FeatureNotAvailableError(f"{profile.name} lacks ry, rz or cnot, which are needed to rewrite other gates")
    for k, i in enumerate(c):
        if i.condition is not None or i.name == "reset":
            raise FeatureNotAvailableError(f"instruction {k} ({i.name}) needs a condition or a reset, which this profile does not have")
    low = lower_gates(c, have)
    lines, measured, bits = [], {}, set()
    for i in low:
        if i.name == "barrier":
            continue
        if i.name == "measure":
            for q, b in zip(i.qubits, i.clbits):
                if q in measured or b in bits:
                    raise FeatureNotAvailableError("a qubit or bit is measured twice, which this profile does not have")
                measured[q] = b
                bits.add(b)
            continue
        if measured.keys() & set(i.qubits):
            raise FeatureNotAvailableError("a gate follows the measurement of its qubit, which this profile does not have")
        angles = i.numeric_params()
        lines.append(f"{_BRAKET[i.name]}{'(' + ', '.join(repr(float(a)) for a in angles) + ')' if angles else ''} {', '.join(f'q[{q}]' for q in i.qubits)};")
    head = ["OPENQASM 3.0;"] + ([f"bit[{c.n_clbits}] b;"] if measured else []) + [f"qubit[{c.n_qubits}] q;"]
    if profile.global_phase and low.global_phase:
        lines.insert(0, f"gphase({float(low.global_phase)!r});")
    # the device may only know the qubits that it sees, so every one is mentioned
    seen = {q for i in low if i.is_gate for q in i.qubits} | set(measured)
    lines += [f"i q[{q}];" for q in range(c.n_qubits) if q not in seen]
    text = "\n".join(head + lines + [f"b[{b}] = measure q[{q}];" for q, b in measured.items()]) + "\n"
    check_braket_qasm(text, profile)
    return text


def check_braket_qasm(text: str, profile: BraketProfile = BRAKET_SIMULATOR) -> dict[str, Any]:
    """Check a program against the profile without sending it. Every statement must be one that ``to_braket_qasm`` can write."""
    if not isinstance(text, str) or len(text) > _MAX_TEXT:
        raise ValidationError("expected OpenQASM text of at most 16 MB")
    clean = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)
    parts = [re.sub(r"\s+", " ", x).strip() for x in clean.split(";")]
    if parts.pop() != "":
        raise ValidationError("the last statement has no semicolon")
    if not parts or parts[0] not in {"OPENQASM 3.0", "OPENQASM 3"}:
        raise ValidationError("the program must start with OPENQASM 3.0;")
    qubits = bits = None
    measured: dict[int, int] = {}
    gates: Counter = Counter()
    used: set[int] = set()
    for k, s in enumerate(parts[1:], 2):
        where = f"statement {k} ({s[:60]})"
        if m := re.fullmatch(r"(qubit|bit)\[(\d{1,9})\] ([qb])", s):
            kind, n, name = m[1], int(m[2]), m[3]
            if (kind == "qubit") != (name == "q") or (qubits if kind == "qubit" else bits) is not None or n < 1:
                raise ValidationError(f"{where}: expected one register q of qubits and at most one register b of bits")
            if kind == "qubit":
                qubits = n
            else:
                bits = n
        elif m := re.fullmatch(r"b\[(\d{1,9})\] = measure q\[(\d{1,9})\]", s):
            b, q = int(m[1]), int(m[2])
            if bits is None or qubits is None or b >= bits or q >= qubits:
                raise ValidationError(f"{where}: unknown qubit or bit")
            if q in measured or b in measured.values():
                raise FeatureNotAvailableError(f"{where}: measured twice")
            measured[q] = b
        elif m := re.fullmatch(rf"gphase\(({_FLOAT})\)", s):
            if not profile.global_phase:
                raise FeatureNotAvailableError(f"{where}: {profile.name} has no global phase")
        elif m := _CALL.fullmatch(s):
            name, wires = m[1], [int(x) for x in re.findall(r"\d+", m[3])]
            if name not in profile.operations or name in {"u", "gphase", "unitary"}:
                raise FeatureNotAvailableError(f"{where}: {profile.name} has no gate {name}")
            angles = len(m[2].split(",")) if m[2] else 0
            if angles != _ANGLES.get(name, 0) or len(wires) != _QUBITS.get(name, 2) or len(set(wires)) != len(wires):
                raise ValidationError(f"{where}: wrong number of angles or qubits")
            if qubits is None or max(wires) >= qubits:
                raise ValidationError(f"{where}: unknown qubit")
            if any(not math.isfinite(float(a)) for a in (m[2] or "0").split(",")):
                raise ValidationError(f"{where}: an angle is not finite")
            if measured.keys() & set(wires):
                raise FeatureNotAvailableError(f"{where}: a gate follows the measurement of its qubit")
            gates[name] += 1
            used |= set(wires)
        else:
            raise FeatureNotAvailableError(f"{where} is outside the profile")
    if qubits is None:
        raise ValidationError("the program declares no qubits")
    if qubits > profile.qubits:
        raise ResourceLimitExceeded(f"{profile.name} has {profile.qubits} qubits, the program needs {qubits}")
    if profile.all_measured and measured and len(measured) != qubits:
        raise FeatureNotAvailableError(f"{profile.name} measures all qubits or none")
    if profile.contiguous and len(used | set(measured)) != qubits:
        raise FeatureNotAvailableError(f"{profile.name} needs every qubit to be used")
    return {"profile": profile.name, "qubits": qubits, "measured": len(measured), "gates": dict(sorted(gates.items()))}


def run_braket_qasm(text: str, *, shots: int = 1000) -> dict[str, int]:
    """Check the text, then run it with Braket's simulator on this computer. Bit 0 is on the right. For devices use ``run_braket``, which asks first."""
    try:
        from braket.devices import LocalSimulator
        from braket.ir.openqasm import Program
    except ImportError as e:
        raise FeatureNotAvailableError("running Braket programs needs the Braket SDK: pip install sansqrit[braket]") from e
    if type(shots) is not int or not 1 <= shots <= 1 << 24:
        raise ValidationError("shots must be between 1 and 2^24")
    device = LocalSimulator()
    if not check_braket_qasm(text, BraketProfile.from_device(device))["measured"]:
        raise ValidationError("the program measures nothing")
    clean = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)
    to_bit = {int(q): int(b) for b, q in re.findall(r"b\[(\d+)\]\s*=\s*measure\s+q\[(\d+)\]", clean)}
    width = int(re.search(r"bit\[(\d+)\]\s*b\s*;", re.sub(r"qubit\[", "", clean))[1])
    result = device.run(Program(source=text), shots=shots).result()
    out: Counter = Counter()
    places = [width - 1 - to_bit[int(q)] for q in result.measured_qubits]
    for row in np.asarray(result.measurements):
        key = ["0"] * width
        for at, v in zip(places, row):
            key[at] = str(int(v))
        out["".join(key)] += 1
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------- pulses
_SHAPES = {"constant": 0, "gaussian": 1, "gaussian_square": 2, "drag": 2}  # number of values after amplitude and duration
_SIGNATURES = {"constant": "complex[float[64]], duration", "gaussian": "complex[float[64]], duration, duration",
               "gaussian_square": "complex[float[64]], duration, duration, duration", "drag": "complex[float[64]], duration, duration, float[64]"}
_PHASES = {"shift_phase", "set_phase", "shift_frequency", "set_frequency"}
_STD = {"X": "x", "Y": "y", "Z": "z", "H": "h", "S": "s", "Sdg": "sdg", "T": "t", "Tdg": "tdg", "SX": "sx", "Rx": "rx", "Ry": "ry", "Rz": "rz",
        "Phase": "p", "CNOT": "cx", "CZ": "cz", "CY": "cy", "SWAP": "swap"}
_STD_BACK = {v: k for k, v in _STD.items()}
_NAME = re.compile(r"[A-Za-z_]\w{0,60}")
_KEYWORDS = set("port frame waveform cal defcal extern newframe play delay barrier box if else for while in return measure reset const let gate def bit qubit int uint "
                "float angle bool complex duration stretch array input output include pi tau euler im dt ns us ms s capture_v1 capture_v2 capture_v3".split()) | _PHASES | set(_SHAPES)


def _identifier(name: str) -> str:
    if not isinstance(name, str) or not _NAME.fullmatch(name) or name in _KEYWORDS:
        raise ValidationError(f"{name!r} cannot be used as a name")
    return name


def _real(x, what="a value") -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) or not math.isfinite(x):
        raise ValidationError(f"{what} must be a finite number")
    return float(x)


def _length(x, least=1) -> int:
    if type(x) is not int or not least <= x <= 1 << 30:
        raise ValidationError("a duration is a whole number of samples")
    return x


@dataclass(frozen=True)
class Waveform:
    """An envelope. Durations and widths count samples (``dt``)."""

    shape: str
    duration: int
    amplitude: complex = 1.0
    values: tuple[float, ...] = ()
    points: tuple[complex, ...] = ()

    def __post_init__(self):
        _length(self.duration)
        if self.shape == "samples":
            if len(self.points) != self.duration or not np.isfinite(np.asarray(self.points, complex)).all() or self.values:
                raise ValidationError("a sampled waveform needs one finite number per sample")
            return
        if self.shape not in _SHAPES or len(self.values) != _SHAPES[self.shape] or self.points:
            raise ValidationError(f"unknown waveform {self.shape!r}, or a wrong number of values")
        if not np.isfinite(complex(self.amplitude)) or any(not math.isfinite(v) for v in self.values):
            raise ValidationError("a waveform needs finite numbers")
        if self.shape != "constant" and self.values[-1 if self.shape == "gaussian_square" else 0] <= 0:
            raise ValidationError("sigma must be positive")
        if self.shape == "gaussian_square" and not 0 <= self.values[0] <= self.duration:
            raise ValidationError("the flat part must fit into the waveform")

    @classmethod
    def sampled(cls, points: Iterable[complex]) -> "Waveform":
        points = tuple(complex(p) for p in points)
        return cls("samples", len(points), 1.0, (), points)

    def samples(self) -> np.ndarray:
        """The envelope at the middle of every sample."""
        if self.shape == "samples":
            return np.array(self.points, complex)
        if self.duration > 1 << 24:
            raise ResourceLimitExceeded("the waveform has more than 2^24 samples")
        t = np.arange(self.duration) + 0.5 - self.duration / 2
        if self.shape == "constant":
            e = np.ones(self.duration)
        elif self.shape == "gaussian_square":
            width, sigma = self.values
            e = np.exp(-0.5 * (np.maximum(np.abs(t) - width / 2, 0) / sigma) ** 2)
        else:
            e = np.exp(-0.5 * (t / self.values[0]) ** 2)
            if self.shape == "drag":
                e = e * (1 - 1j * self.values[1] * t / self.values[0] ** 2)
        return complex(self.amplitude) * e


@dataclass(frozen=True)
class Frame:
    port: str
    frequency: float
    phase: float = 0.0


@dataclass(frozen=True)
class Linear:
    """``factor * parameter + offset`` for a gate with an angle."""

    parameter: str
    factor: float = 1.0
    offset: float = 0.0


@dataclass(frozen=True)
class Step:
    """One instruction of a calibration: play, capture, delay, barrier, shift_phase, set_phase, shift_frequency or set_frequency.

    ``value`` is the name of a waveform for play and capture, a number of samples for delay and a number or ``Linear`` otherwise.
    """

    operation: str
    frames: tuple[str, ...]
    value: Any = None


@dataclass(frozen=True)
class Calibration:
    """The pulses of one gate on given physical qubits. ``gate`` is a Sansqrit gate name or ``measure``."""

    gate: str
    qubits: tuple[int, ...]
    steps: tuple[Step, ...]
    parameters: tuple[str, ...] = ()


@dataclass(frozen=True)
class PulseProfile:
    """Limits of the control electronics. Take them from the maker of the device; the defaults are an example."""

    name: str = "example"
    dt: float = 1e-9
    ports: frozenset[str] | None = None
    granularity: int = 16
    minimum: int = 16
    maximum: int = 1 << 20
    amplitude: float = 1.0
    frequencies: tuple[float, float] = (0.0, 20e9)
    operations: frozenset[str] = frozenset({"play", "capture", "delay", "barrier"} | _PHASES)


@dataclass(frozen=True)
class PulseEvent:
    """A played or captured waveform: start in samples, frequency in Hz and phase in radians at the start."""

    start: int
    duration: int
    port: str
    frame: str
    operation: str
    waveform: str
    frequency: float
    phase: float


@dataclass(frozen=True)
class PulseSet:
    """Frames, waveforms and calibrations of a device."""

    frames: Mapping[str, Frame]
    waveforms: Mapping[str, Waveform]
    calibrations: tuple[Calibration, ...]

    def __post_init__(self):
        for name, f in self.frames.items():
            _identifier(name), _identifier(f.port), _real(f.frequency, "a frequency"), _real(f.phase, "a phase")
        names = [*self.frames, *self.waveforms, *{f.port for f in self.frames.values()}]
        for name in self.waveforms:
            _identifier(name)
        if len(set(names)) != len(names):
            raise ValidationError("ports, frames and waveforms need different names")
        seen = set()
        for c in self.calibrations:
            where = f"calibration of {c.gate} on {c.qubits}"
            if c.gate != "measure" and c.gate not in _STD:
                raise FeatureNotAvailableError(f"{where}: this gate is not in the standard library of OpenQASM 3")
            count, angles = (1, 0) if c.gate == "measure" else INSTRUCTION_SET[c.gate]
            if len(c.qubits) != count or len(set(c.qubits)) != count or any(type(q) is not int or not 0 <= q < 10_000 for q in c.qubits) or len(c.parameters) != angles:
                raise ValidationError(f"{where}: wrong qubits or parameters")
            if (c.gate, c.qubits) in seen:
                raise ValidationError(f"{where} is given twice")
            seen.add((c.gate, c.qubits))
            if any(_identifier(p) in names for p in c.parameters):
                raise ValidationError(f"{where}: a parameter has the name of something else")
            captures = 0
            for s in c.steps:
                if not s.frames or any(f not in self.frames for f in s.frames) or (s.operation not in {"delay", "barrier"} and len(s.frames) != 1):
                    raise ValidationError(f"{where}: {s.operation} names an unknown or no frame")
                if s.operation in {"play", "capture"}:
                    captures += s.operation == "capture"
                    if s.value not in self.waveforms:
                        raise ValidationError(f"{where}: unknown waveform {s.value!r}")
                elif s.operation == "delay":
                    _length(s.value, 0)
                elif s.operation in _PHASES:
                    if isinstance(s.value, Linear):
                        if s.value.parameter not in c.parameters:
                            raise ValidationError(f"{where}: unknown parameter {s.value.parameter!r}")
                        _real(s.value.factor), _real(s.value.offset)
                    else:
                        _real(s.value)
                elif s.operation != "barrier":
                    raise FeatureNotAvailableError(f"{where}: there is no instruction {s.operation!r}")
            if captures != (c.gate == "measure") or (captures and c.steps[-1].operation != "capture"):
                raise ValidationError(f"{where}: a measurement ends with its one capture, and gates have none")

    def check(self, profile: PulseProfile) -> dict[str, Any]:
        """Check names, amplitudes, durations and frequencies against the electronics. The first violation raises an error."""
        low, high = profile.frequencies
        for name, f in self.frames.items():
            if profile.ports is not None and f.port not in profile.ports:
                raise FeatureNotAvailableError(f"{profile.name} has no port {f.port}")
            if not low <= f.frequency <= high:
                raise FeatureNotAvailableError(f"the frequency of frame {name} is out of range for {profile.name}")
        peak = 0.0
        for name, w in self.waveforms.items():
            if not profile.minimum <= w.duration <= profile.maximum or w.duration % profile.granularity:
                raise FeatureNotAvailableError(f"waveform {name}: a duration of {w.duration} samples does not suit {profile.name}")
            top = float(np.abs(w.samples()).max())
            peak = max(peak, top)
            if top > profile.amplitude * (1 + 1e-12):
                raise FeatureNotAvailableError(f"waveform {name} reaches {top:.4g}, more than {profile.name} can output")
        for c in self.calibrations:
            for s in c.steps:
                if s.operation not in profile.operations:
                    raise FeatureNotAvailableError(f"{profile.name} has no instruction {s.operation}")
                if s.operation == "delay" and s.value % profile.granularity:
                    raise FeatureNotAvailableError(f"a delay of {s.value} samples does not suit {profile.name}")
                if s.operation == "set_frequency" and (isinstance(s.value, Linear) or not low <= s.value <= high):
                    raise FeatureNotAvailableError(f"a frequency in the calibration of {c.gate} is out of range or depends on an angle")
        return {"profile": profile.name, "frames": len(self.frames), "waveforms": len(self.waveforms), "calibrations": len(self.calibrations), "peak_amplitude": peak}

    def find(self, gate: str, qubits) -> Calibration:
        for c in self.calibrations:
            if c.gate == gate and c.qubits == tuple(qubits):
                return c
        raise FeatureNotAvailableError(f"there is no calibration of {gate} on {tuple(qubits)}")

    def timeline(self, circuit) -> list[PulseEvent]:
        """When each pulse of a circuit starts. A gate waits until all frames that its qubits use are free; barriers wait likewise."""
        c = _calibrated(circuit, self)
        of_qubit: dict[int, set[str]] = {}
        for k in self.calibrations:
            if len(k.qubits) == 1:
                of_qubit.setdefault(k.qubits[0], set()).update(f for s in k.steps for f in s.frames)
        clock = dict.fromkeys(self.frames, 0)
        frequency = {n: f.frequency for n, f in self.frames.items()}
        phase = {n: f.phase for n, f in self.frames.items()}
        out = []

        def align(frames):
            t = max((clock[f] for f in frames), default=0)
            for f in frames:
                clock[f] = t
        for i in c:
            if i.name == "barrier":
                align({f for q in (i.qubits or range(c.n_qubits)) for f in of_qubit.get(q, ())})
                continue
            for q in i.qubits if i.name == "measure" else [None]:
                wires = (q,) if q is not None else i.qubits
                k = self.find(i.name, wires)
                align({f for s in k.steps for f in s.frames} | {f for w in wires for f in of_qubit.get(w, ())})
                values = dict(zip(k.parameters, i.numeric_params()))
                for s in k.steps:
                    v = s.value.factor * values[s.value.parameter] + s.value.offset if isinstance(s.value, Linear) else s.value
                    f = s.frames[0]
                    if s.operation in {"play", "capture"}:
                        n = self.waveforms[v].duration
                        out.append(PulseEvent(clock[f], n, self.frames[f].port, f, s.operation, v, frequency[f], math.remainder(phase[f], 2 * math.pi)))
                        clock[f] += n
                    elif s.operation == "delay":
                        for g in s.frames:
                            clock[g] += v
                    elif s.operation == "barrier":
                        align(s.frames)
                    elif s.operation == "shift_phase":
                        phase[f] += v
                    elif s.operation == "set_phase":
                        phase[f] = v
                    elif s.operation == "shift_frequency":
                        frequency[f] += v
                    else:
                        frequency[f] = v
        return sorted(out, key=lambda e: (e.start, e.frame))

    def to_text(self) -> str:
        """The calibrations as OpenQASM 3 with OpenPulse blocks."""
        return "\n".join(self._lines("port")) + "\n"

    def _lines(self, port: str) -> list[str]:
        lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', 'defcalgrammar "openpulse";', "cal {"]
        lines += [f"  extern {s}({_SIGNATURES[s]}) -> waveform;" for s in sorted({w.shape for w in self.waveforms.values()} - {"samples"})]
        lines += [f"  {port} {p};" for p in sorted({f.port for f in self.frames.values()})]
        lines += [f"  frame {n} = newframe({f.port}, {f.frequency!r}, {f.phase!r});" for n, f in self.frames.items()]
        for n, w in self.waveforms.items():
            if w.shape == "samples":
                body = "{" + ", ".join(map(_complex, w.points)) + "}"
            else:
                a, d = _complex(w.amplitude), f"{w.duration}dt"
                v = [f"{x!r}dt" for x in w.values]
                if w.shape == "drag":
                    v[1] = repr(float(w.values[1]))
                body = f"{w.shape}({', '.join([a, d, *v])})"
            lines.append(f"  waveform {n} = {body};")
        lines.append("}")
        for c in self.calibrations:
            arguments = f"({', '.join(f'angle[64] {p}' for p in c.parameters)})" if c.parameters else ""
            name = "measure" if c.gate == "measure" else _STD[c.gate]
            lines.append(f"defcal {name}{arguments} {', '.join(f'${q}' for q in c.qubits)}{' -> bit' if c.gate == 'measure' else ''} {{")
            for s in c.steps:
                f = ", ".join(s.frames)
                if s.operation == "play":
                    lines.append(f"  play({f}, {s.value});")
                elif s.operation == "capture":
                    lines.append(f"  return capture_v2({f}, {s.value});")
                elif s.operation == "delay":
                    lines.append(f"  delay[{s.value}dt] {f};")
                elif s.operation == "barrier":
                    lines.append(f"  barrier {f};")
                else:
                    v = s.value
                    text = f"{v.factor!r} * {v.parameter} + {_signed(v.offset)}" if isinstance(v, Linear) else repr(float(v))
                    lines.append(f"  {s.operation}({f}, {text});")
            lines.append("}")
        return lines


def _signed(x: float) -> str:
    return repr(float(x)) if x >= 0 else f"({float(x)!r})"


def _complex(z) -> str:
    z = complex(z)
    return f"{z.real!r} + {_signed(z.imag)} * 1.0im"


def _calibrated(circuit, pulses: PulseSet) -> CircuitIR:
    c = _bound(circuit)
    done = set()
    for k, i in enumerate(c):
        if i.name == "barrier":
            continue
        if i.condition is not None or i.name == "reset":
            raise FeatureNotAvailableError(f"instruction {k} ({i.name}): conditions and resets have no calibration here")
        for q in [(q,) for q in i.qubits] if i.name == "measure" else [i.qubits]:
            try:
                pulses.find(i.name, q)
            except FeatureNotAvailableError as e:
                raise FeatureNotAvailableError(f"instruction {k}: {e}; rewrite the circuit into calibrated gates first") from None
        if done & set(i.qubits):
            raise FeatureNotAvailableError(f"instruction {k} ({i.name}) follows the measurement of its qubit")
        if i.name == "measure":
            done |= set(i.qubits)
    return c


def to_openpulse(circuit, pulses: PulseSet, *, profile: PulseProfile | None = None, port_keyword: str = "port") -> str:
    """A circuit on physical qubits together with its calibrations. A gate without a calibration is refused.

    The specification declares ports with ``extern port``, its reference parser reads ``port``; choose with ``port_keyword``.
    The global phase of the circuit has no pulse and is left out.
    """
    if port_keyword not in {"port", "extern port"}:
        raise ValidationError("port_keyword must be 'port' or 'extern port'")
    if profile is not None:
        pulses.check(profile)
    c = _calibrated(circuit, pulses)
    lines = pulses._lines(port_keyword)
    if c.n_clbits:
        lines.insert(3, f"bit[{c.n_clbits}] b;")
    for i in c:
        if i.name == "barrier":
            lines.append("barrier " + ", ".join(f"${q}" for q in (i.qubits or range(c.n_qubits))) + ";")
        elif i.name == "measure":
            lines += [f"b[{b}] = measure ${q};" for q, b in zip(i.qubits, i.clbits)]
        else:
            angles = i.numeric_params()
            lines.append(f"{_STD[i.name]}{'(' + ', '.join(repr(float(a)) for a in angles) + ')' if angles else ''} {', '.join(f'${q}' for q in i.qubits)};")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------- reading
def from_openpulse(text: str) -> tuple[PulseSet, CircuitIR]:
    """Read calibrations and circuit with the reference parser (``pip install sansqrit[openpulse]``). Other language parts are refused."""
    try:
        import openpulse
        from openpulse import ast as A
    except ImportError as e:
        raise FeatureNotAvailableError("reading calibrations needs the reference parser: pip install sansqrit[openpulse]") from e
    if not isinstance(text, str) or len(text) > _MAX_TEXT:
        raise ValidationError("expected OpenQASM text of at most 16 MB")
    try:
        tree = openpulse.parse(re.sub(r"\bextern\s+port\b", "port", text))
    except Exception as e:  # the parser raises several kinds of errors of its own
        raise ValidationError(f"this is not valid OpenQASM 3 with OpenPulse: {str(e)[:200]}") from e

    def refuse(node, why="is outside the supported part"):
        line = getattr(getattr(node, "span", None), "start_line", None)
        raise FeatureNotAvailableError(f"{type(node).__name__}{f' in line {line}' if line else ''} {why}")

    def value(e, names=()):
        """A number, or (factor, parameter, offset) for an expression with a gate parameter."""
        kind = type(e).__name__
        if kind in {"FloatLiteral", "IntegerLiteral"}:
            return e.value
        if kind == "ImaginaryLiteral":
            return 1j * e.value
        if kind == "Identifier":
            if e.name in names:
                return Linear(e.name)
            if e.name in {"pi", "\u03c0"}:
                return math.pi
            refuse(e, f"names an unknown value {e.name}")
        if kind == "UnaryExpression" and e.op.name == "-":
            v = value(e.expression, names)
            return Linear(v.parameter, -v.factor, -v.offset) if isinstance(v, Linear) else -v
        if kind == "BinaryExpression" and e.op.name in "+-*/":
            a, b, op = value(e.lhs, names), value(e.rhs, names), e.op.name
            if op == "-":
                b, op = Linear(b.parameter, -b.factor, -b.offset) if isinstance(b, Linear) else -b, "+"
            if op == "/":
                if isinstance(b, Linear) or b == 0:
                    refuse(e)
                b, op = 1 / b, "*"
            if isinstance(a, Linear) and isinstance(b, Linear):
                refuse(e)
            if isinstance(b, Linear):
                a, b = b, a
            if isinstance(a, Linear):
                return replace(a, offset=a.offset + b) if op == "+" else Linear(a.parameter, a.factor * b, a.offset * b)
            return a + b if op == "+" else a * b
        refuse(e)

    def real(e, names=()):
        v = value(e, names)
        if isinstance(v, complex):
            refuse(e, "must be a real number")
        return v if isinstance(v, Linear) else float(v)

    def duration(e, whole=True):
        if type(e).__name__ != "DurationLiteral" or e.unit.name != "dt":
            refuse(e, "must be a duration in dt")
        if whole and e.value != int(e.value):
            refuse(e, "must be a whole number of samples")
        return int(e.value) if whole else float(e.value)

    def index(e) -> int:
        name = getattr(e, "name", None)
        if not isinstance(name, str) or not re.fullmatch(r"\$\d{1,4}", name):
            refuse(e, "must be a physical qubit such as $0")
        return int(name[1:])

    def waveform(e) -> Waveform:
        if isinstance(e, A.ArrayLiteral):
            return Waveform.sampled(value(x) for x in e.values)
        if not isinstance(e, A.FunctionCall) or e.name.name not in _SHAPES or len(e.arguments) != _SHAPES[e.name.name] + 2:
            refuse(e, "is not a supported waveform")
        shape, args = e.name.name, e.arguments
        rest = [duration(x, False) for x in args[2:]] if shape != "drag" else [duration(args[2], False), real(args[3])]
        return Waveform(shape, duration(args[1]), complex(value(args[0])), tuple(rest))
    ports, frames, waveforms, calibrations = set(), {}, {}, []

    def block(body):
        for s in body:
            if isinstance(s, A.ExternDeclaration):
                if s.name.name not in _SHAPES:
                    refuse(s, f"declares the unknown function {s.name.name}")
                continue
            if not isinstance(s, A.ClassicalDeclaration):
                refuse(s)
            name, kind = s.identifier.name, type(s.type).__name__
            if name in ports or name in frames or name in waveforms:
                refuse(s, f"declares {name} twice")
            if kind == "PortType" and s.init_expression is None:
                ports.add(name)
            elif kind == "FrameType" and isinstance(s.init_expression, A.FunctionCall) and s.init_expression.name.name == "newframe" and len(s.init_expression.arguments) == 3:
                p, f, a = s.init_expression.arguments
                if getattr(p, "name", None) not in ports:
                    refuse(s, "uses an unknown port")
                frames[name] = Frame(p.name, real(f), real(a))
            elif kind == "WaveformType" and s.init_expression is not None:
                waveforms[name] = waveform(s.init_expression)
            else:
                refuse(s)

    def named(e) -> str:
        """A waveform in a play: its name, or a new name for one that is written out."""
        if isinstance(e, A.Identifier):
            return e.name
        w = waveform(e)
        for n, v in waveforms.items():
            if v == w:
                return n
        k = 0
        while f"w{k}" in waveforms or f"w{k}" in frames or f"w{k}" in ports:
            k += 1
        waveforms[f"w{k}"] = w
        return f"w{k}"

    def calibration(d):
        gate = d.name.name if d.name.name == "measure" else _STD_BACK.get(d.name.name)
        if gate is None:
            refuse(d, f"calibrates the unknown gate {d.name.name}")
        names = []
        for a in d.arguments:
            if type(a).__name__ != "ClassicalArgument" or type(a.type).__name__ not in {"AngleType", "FloatType"}:
                refuse(a, "is not a free angle; calibrations for one fixed value are not supported")
            names.append(a.name.name)
        steps = []
        for s in d.body:
            call = getattr(s, "expression", None)
            if isinstance(s, A.QuantumBarrier):
                steps.append(Step("barrier", tuple(q.name for q in s.qubits)))
            elif isinstance(s, A.DelayInstruction):
                steps.append(Step("delay", tuple(q.name for q in s.qubits), duration(s.duration)))
            elif isinstance(s, A.ReturnStatement) and isinstance(call, A.FunctionCall) and call.name.name == "capture_v2" and len(call.arguments) == 2:
                steps.append(Step("capture", (call.arguments[0].name,), named(call.arguments[1])))
            elif isinstance(s, A.ExpressionStatement) and isinstance(call, A.FunctionCall) and len(call.arguments) == 2 and isinstance(call.arguments[0], A.Identifier):
                op, f, v = call.name.name, call.arguments[0].name, call.arguments[1]
                if op == "play":
                    steps.append(Step("play", (f,), named(v)))
                elif op in _PHASES:
                    steps.append(Step(op, (f,), real(v, names)))
                else:
                    refuse(s, f"calls the unknown function {op}")
            else:
                refuse(s)
        calibrations.append(Calibration(gate, tuple(index(q) for q in d.qubits), tuple(steps), tuple(names)))
    bits, body, top = 0, [], -1
    for s in tree.statements:
        if isinstance(s, A.CalibrationGrammarDeclaration):
            if s.name != "openpulse":
                refuse(s)
        elif isinstance(s, A.Include):
            if s.filename != "stdgates.inc":
                refuse(s)
        elif isinstance(s, A.CalibrationStatement):
            block(s.body)
        elif isinstance(s, A.CalibrationDefinition):
            calibration(s)
        elif isinstance(s, A.ClassicalDeclaration) and isinstance(s.type, A.BitType) and s.init_expression is None and not bits:
            register = s.identifier.name
            bits = 1 if s.type.size is None else int(value(s.type.size))
        elif isinstance(s, A.QuantumGate) and not s.modifiers and s.name.name in _STD_BACK:
            body.append((_STD_BACK[s.name.name], tuple(index(q) for q in s.qubits), [real(a) for a in s.arguments], ()))
        elif isinstance(s, A.QuantumBarrier):
            body.append(("barrier", tuple(index(q) for q in s.qubits), [], ()))
        elif isinstance(s, A.QuantumMeasurementStatement) and s.target is not None and bits:
            t = s.target
            name = t.name if isinstance(t, A.Identifier) else t.name.name
            at = 0 if isinstance(t, A.Identifier) else value(t.indices[0][0]) if len(t.indices) == 1 and isinstance(t.indices[0], list) and len(t.indices[0]) == 1 else refuse(s)
            if name != register or type(at) is not int or (isinstance(t, A.Identifier) and bits != 1):
                refuse(s, "writes to an unknown bit")
            body.append(("measure", (index(s.measure.qubit),), [], (at,)))
        else:
            refuse(s)
    pulses = PulseSet(frames, waveforms, tuple(calibrations))
    top = max([q for _, qs, _, _ in body for q in qs] + [q for c in calibrations for q in c.qubits], default=0)
    c = CircuitIR(top + 1, bits)
    for name, qubits, angles, cbits in body:
        c.append(name, qubits, angles, clbits=cbits)
    return pulses, _calibrated(c, pulses)
