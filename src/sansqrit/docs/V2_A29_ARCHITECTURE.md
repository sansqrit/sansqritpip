# Alpha 29: other compilers and compressed states

This release closes 20 roadmap rows (7 partial, 13 not available before). 488 rows of the A20 backlog remain open: 174 partial, 286 not available and 28 outside the package.

Everything ran on one computer. No cloud service, device or GPU was used. The [measured results](STRUCTURE_RESULTS.md) show where a compressed form is worse than a plain array.

| module | what it does |
|---|---|
| `qir_a29` | write, check, read and exactly run QIR in the base and adaptive profiles |
| `mlir_a29` | MLIR text in the `qc` dialect, and through MQT's compiler to QIR |
| `bridges_a29` | pytket, PyZX, MQT QCEC and Q# |
| `pulse_a29` | OpenQASM 3 for Amazon Braket, and pulse calibrations (OpenPulse) |
| `structures_a29` | tensor trains, decision diagrams that reorder themselves, measured comparison of forms |
| `sampler_a29` | stored tableaus and bulk sampling of Clifford circuits with noise |

## Which package does what?

Writing QIR, MLIR, Q# and OpenQASM needs no other package. Reading, checking or running them with the original tools does:

| install | gives |
|---|---|
| `sansqrit[qir]` | LLVM's verifier and bitcode |
| `sansqrit[pytket]`, `sansqrit[pyzx]` | circuits of these packages |
| `sansqrit[qcec]` | equivalence checking of wide circuits |
| `sansqrit[qsharp]` | Microsoft's compiler and simulators for Q# and QIR |
| `sansqrit[openpulse]` | the reference parser for calibrations |
| `sansqrit[mlir]` | MQT's MLIR compiler |

`qcec` needs version 3 of MQT Core and `mlir` version 4, so these two belong in separate environments. Most of these packages need Python 3.11 or newer. The Q# package sends usage statistics to Microsoft by default. Sansqrit switches that off for its own calls unless you have set `QDK_PYTHON_TELEMETRY` or `QSHARP_PYTHON_TELEMETRY`; if your program imports `qsharp` before that, set the variable to `none` yourself.

## QIR

```python
from sansqrit.controlflow_a23 import Program, bit
from sansqrit.qir_a29 import check_qir, from_qir, to_qir

p = Program(2, 2)
p.h(0)
p.measure(0, 0)
with p.if_(bit(0)):
    p.x(1)
p.measure(1, 1)
text = to_qir(p, profile="adaptive")
print(check_qir(text)["profile"], from_qir(text).probabilities())
```

The base profile holds gates followed by measurements; a branch raises an error there. The reader accepts typed and opaque pointers and the names that other compilers use. It refuses loops, integer arithmetic and qubits that are allocated while running.

## Simplify and check

```python
from sansqrit.bridges_a29 import check_equivalence, zx_simplify
from sansqrit.quantum import CircuitIR

c = CircuitIR(3).h(0).t(0).cx(0, 1).t(1).cx(0, 1).t(0).cx(1, 2).tdg(2).cx(1, 2)
z = zx_simplify(c)
print(z.regions[0]["before"]["non_clifford"], z.regions[0]["after"]["non_clifford"])
print(check_equivalence(c, z.circuit).status)
```

`zx_simplify` returns a stretch unchanged when neither matrices nor MQT QCEC can confirm the result. `check_equivalence` answers "equivalent", "not equivalent", "probably equivalent" or "timeout". It does not look at the global phase.

## Braket text and pulses

```python
from sansqrit.pulse_a29 import check_braket_qasm, to_braket_qasm
from sansqrit.quantum import CircuitIR

text = to_braket_qasm(CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1]))
print(check_braket_qasm(text)["gates"])
```

`BraketProfile.from_device` takes the profile from a device's own description. `run_braket_qasm` uses the simulator on this computer only.

```python
from sansqrit.pulse_a29 import Calibration, Frame, Linear, PulseProfile, PulseSet, Step, Waveform, to_openpulse
from sansqrit.quantum import CircuitIR

pulses = PulseSet(
    frames={"drive": Frame("d0", 5.1e9)},
    waveforms={"half": Waveform("gaussian", 160, 0.25, (40.0,))},
    calibrations=(
        Calibration("SX", (0,), (Step("play", ("drive",), "half"),)),
        Calibration("Rz", (0,), (Step("shift_phase", ("drive",), Linear("angle_z", -1.0)),), ("angle_z",)),
    ))
c = CircuitIR(1).append("SX", [0]).rz(0.4, 0).append("SX", [0])
print([(e.start, e.phase) for e in pulses.timeline(c)])
print(to_openpulse(c, pulses, profile=PulseProfile()).count("defcal "))
```

The numbers above are invented. Limits and calibrations must come from the maker of the device; nothing here measures whether a pulse does what its gate promises.

## Compressed states

```python
from sansqrit.quantum import CircuitIR
from sansqrit.structures_a29 import Train, circuit_diagram

c = CircuitIR(12)
for k in range(6):
    c.h(k).rz(0.1 + k, k).cx(k, k + 6).ry(0.3 * k + 0.2, k + 6)
fixed, live = circuit_diagram(c, reorder=False), circuit_diagram(c)
print(live.node_count < fixed.node_count, abs(live.entry(77) - fixed.entry(77)) < 1e-10)

field = Train.from_terms(100, [(-1.0, {k: "Z", k + 1: "Z"}) for k in range(99)])
state = Train.from_circuit(CircuitIR(100).x(3))
print(round(field.expectation(state).real), field.report()["max_bond"])
```

A tensor train that was shortened says in `error` how far it can be from the exact object. `exact=True` raises an error instead.

`compare_forms` measures a matrix of yours as a dense array, in rows, as a diagram and as a train, and says for how many products each form pays:

```python
import numpy as np
from sansqrit.matrix_engine import SparseMatrix
from sansqrit.structures_a29 import compare_forms

r = compare_forms(SparseMatrix.from_dense(np.eye(64, dtype=complex)), repeats=1)
print(sorted(r.rows), r.choose(1000)["form"] in r.rows, r.break_even("csr") is None or r.break_even("csr")[0] >= 0)
```

## Clifford circuits with noise

```python
from sansqrit.quantum import CircuitIR
from sansqrit.sampler_a29 import PauliNoise, StabilizerState, frame_sample

c = CircuitIR(5, 5).x(1).cx(0, 3).cx(1, 4).cx(1, 3).cx(2, 4).measure([3, 4], [0, 1])
print(frame_sample(c, 100).counts())
noisy = frame_sample(c, 100_000, noise=PauliNoise(two=0.01, readout=0.01), seed=1)
print(noisy.parity([0, 1]).mean() < 0.1)

ghz = CircuitIR(200).h(0)
for k in range(199):
    ghz.cx(k, k + 1)
s = StabilizerState.from_circuit(ghz)
print(s.expectation({0: "Z", 199: "Z"}), StabilizerState.from_bytes(s.to_bytes()) == s)
```

## Limits

- Our decision diagrams are written in Python and much slower than MQT DDSIM. Use them for exact small results and for reordering; use DDSIM for speed.
- Weights in reordered diagrams are rounded to steps of 2.3e-13. Without that, equal parts of a diagram would be stored twice.
- `frame_sample` allows only X, Y and Z to wait for a measured bit. Stim is faster for larger circuits; this sampler needs no other package and follows Sansqrit's bit order.
- Quil and CUDA-Q (rows CMP-120 and CMP-126) have no packages for Python 3.14 on Windows and are still open.
