# Sansqrit 2.0.0a21 — external SDK checks and corrections

**Release date:** 22 December 2026. Engineering alpha on top of A20. It closes 16 formerly partial roadmap rows and
fixes bugs in inherited code. 319 rows remain partial, 501 are not available and 28 belong outside the package:
848 of the 864 rows open at A20 are still open. The roadmap is not complete.

## What was compared with what

| Area | Module | Compared with |
|---|---|---|
| Qiskit import and export, OpenQASM 2 and 3, QPY | `interop`, `quantum.qasm_io` | Qiskit 2.6.3 operators; Qiskit's own QASM readers |
| Aer and noisy density matrices | `sdk_a21.run_aer`, `aer_density` | Aer 0.18.4 and the exact Sansqrit channel simulator |
| Qiskit V2 primitives | `qiskit_primitives_a21` | `StatevectorEstimator`, exact ground energy |
| Cirq and qsim | `sdk_a21.run_cirq`, `cirq_sweep`, `cirq_density` | Cirq 1.8.0, qsim 0.22.1 (CPU) |
| PennyLane export and device | `interop.to_pennylane_qnode`, `pennylane_a21` | PennyLane 0.45.1, finite differences |
| Braket export and local run | `sdk_a21.run_braket_local` | `LocalSimulator` from amazon-braket-sdk 1.128.2 |
| Stim circuits and detector models | `sdk_a21.to_stim`, `qec_a21` | Stim 1.16.0 generated d=3 memories |
| Matching decoder | `qec.PyMatchingSurfaceDecoder`, `qec_a21` | every error of weight up to (d-1)/2 at d=3 and d=5 |
| Backend checks, SBOM, SQL | `capability_a21`, `supply_chain_a21`, `sql_a21` | direct tests |

No cloud service, GPU, distributed cluster or quantum computer was used.

## Examples

```python
import sansqrit as sq
from sansqrit.quantum import CircuitIR

c = CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1])
print(c.to_qasm3())
```

With `pip install "sansqrit[aer]"`:

```python
from sansqrit.sdk_a21 import run_aer
print(run_aer(c, shots=1000, seed=1)["counts"])
```

As a PennyLane device, with `pip install "sansqrit[pennylane]"`:

```python
import pennylane as qml
dev = qml.device("sansqrit.statevector", wires=1)

@qml.qnode(dev, diff_method="parameter-shift")
def f(x):
    qml.RY(x, wires=0)
    return qml.expval(qml.Z(0))
```

## Behaviour changes

- `surface_code(d)` now has all d²−1 stabilizers. It lacked the weight-2 boundary checks (4 of 8 were missing at
  d=3), so it needs more ancillas than before and syndromes have a different length.
- Rebuilt decoders: `SurfaceCodeDecoder` finds a minimum-weight correction within a stated search bound, and
  `PyMatchingSurfaceDecoder` no longer hides errors from the matching library.
- OpenQASM 3 output uses only `stdgates.inc` names. `rzz`, `rxx` and `sx` variants were rejected by Qiskit's reader.
  Conditions are written `== true` or `== false`. Gates without an exact form are refused, not written as comments.
- `Circuit.run` refuses an unsupported gate or unknown backend before it starts.
- The Cirq check used reversed bitstrings, the Braket check could report a pass without comparing anything, and
  Stim results were not compared. All three now compare.
- SQLite files are closed after use. On Windows they stayed locked and could not be deleted or replaced.

## Limits

- Conversions to matrices stop at 8 wires. Loops, delays, else branches and classical expressions are refused on import.
- The PennyLane device offers parameter-shift gradients only.
- The SBOM is an inventory of installed requirements, not a vulnerability scan. The credential scan matches patterns.
- `sql_a21` supports SQLite only.
- Rows built between Alpha 3 and Alpha 20 are checked for being used by a test, not reviewed one by one in this release.
