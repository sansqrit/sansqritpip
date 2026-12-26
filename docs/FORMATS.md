# Circuit formats

What each format can carry. "yes" means Sansqrit writes the construct and reads it back unchanged, "write" means it is written
only, and "no" means the export stops with an error instead of leaving something out. The table is compared with the real
exporters by `tests/test_a23_formats.py`; the same data is available from `format_support()`.

| Construct | sqir | sq | qasm2 | qasm3 | qiskit | qpy | qiskit-py | cirq | cirq-py | braket | pennylane | stim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Clifford gates | yes | yes | yes | yes | yes | yes | write | write | write | write | write | write |
| rotations and Toffoli | yes | yes | yes | yes | yes | yes | write | write | write | write | write | no |
| ECR, iSWAP and MS | yes | yes | no | no | yes | yes | no | write | no | write | write | no |
| free parameters | yes | yes | no | yes | write | write | no | write | no | no | write | no |
| four or more controls | yes | yes | no | yes | yes | yes | no | write | no | write | write | no |
| custom unitary | yes | yes | no | no | yes | yes | no | write | no | write | write | no |
| measurement at the end | yes | yes | yes | yes | yes | yes | write | write | write | write | no | write |
| measurement in the middle | yes | yes | yes | yes | yes | yes | write | write | write | no | no | write |
| reset | yes | yes | yes | yes | yes | yes | write | write | write | no | no | write |
| condition on one bit | yes | yes | yes | yes | yes | yes | write | write | write | no | no | write |
| global phase | yes | yes | no | no | yes | yes | no | write | no | write | write | write |
| barrier | yes | yes | yes | yes | yes | yes | write | write | write | write | write | write |

The columns `qiskit`, `qpy`, `qiskit-py`, `cirq`, `cirq-py`, `braket`, `pennylane` and `stim` need that package installed.
QIR, Quil and OpenPulse have no complete exporter. `compile_program` handles loops and branches, see
[the Alpha 23 guide](V2_A23_ARCHITECTURE.md).

## Look up a format

```python
import sansqrit as sq

print(sq.format_support("qasm3")["constructs"]["free parameters"])
```

## Sansqrit JSON and the Sansqrit language

Both keep every construct. Use them for storage.

```python
import sansqrit as sq
from sansqrit.compiler import decompile, export_circuit

c = sq.CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1])
for name in ("sqir", "sq"):
    assert decompile(export_circuit(c, name)).to_dict() == c.to_dict()
```

## OpenQASM 2 and 3

OpenQASM 2 has no free parameters, and neither version carries a custom unitary or a global phase. To write a circuit with a
custom unitary, synthesize it into gates first with `synthesize_unitary`. Custom `gate` definitions are refused when reading.

```python
import numpy as np
import sansqrit as sq
from sansqrit.compiler import decompile, export_circuit

c = sq.CircuitIR(3).h(0).rz(0.3, 0).ccx(0, 1, 2)
for name in ("qasm2", "qasm3"):
    text = export_circuit(c, name)
    print(text)
    assert np.allclose(decompile(text).unitary_matrix(), c.unitary_matrix())
```

## Qiskit

`to_qiskit` keeps free parameters, but a Qiskit circuit with free parameters must be bound before it is read back.

```python
import sansqrit as sq
from sansqrit.interop import from_qiskit, to_qiskit

c = sq.CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1])
qc = to_qiskit(c)
print(qc)
print(from_qiskit(qc).to_dict() == c.to_dict())
```

QPY is Qiskit's own file format. `version` writes a file for an older Qiskit.

```python
import sansqrit as sq
from sansqrit.compiler_exports import load_qpy, qpy_bytes

data = qpy_bytes(sq.CircuitIR(2).h(0).cx(0, 1))
print(len(data), load_qpy(data)[0].n_qubits)
```

Python source for Qiskit can be written without Qiskit:

```python
import sansqrit as sq
from sansqrit.compiler import export_circuit

print(export_circuit(sq.CircuitIR(2).h(0).cx(0, 1), "qiskit-py"))
```

## Cirq

```python
import sansqrit as sq
from sansqrit.interop import to_cirq

print(to_cirq(sq.CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1])))
```

Python source for Cirq can be written without Cirq. To run it, install `cirq-core` and `ply`, or `sansqrit[cirq]`. Cirq's reader has no barrier, so barriers are left out and a comment says so.

```python
import sansqrit as sq
from sansqrit.compiler import export_circuit

print(export_circuit(sq.CircuitIR(2).h(0).barrier().cx(0, 1), "cirq-py"))
```

## Amazon Braket

Only bound circuits with measurement at the end can be written.

```python
import sansqrit as sq
from sansqrit.interop import to_braket

c = sq.CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1])
print(to_braket(c))
print(sq.run_braket(c, shots=100)["counts"])
```

`run_braket` uses the local simulator. With the ARN of a cloud device it submits nothing: it raises an error that names the
device, the shots and a ticket. Only a second call with `confirm=<ticket>` starts that task, which AWS charges for. The cloud
path has been tested with a stand-in, not with AWS.

## PennyLane

`apply_to_pennylane` returns a function that applies the gates. Add the measurement in your QNode.

```python
import pennylane as qml
import sansqrit as sq
from sansqrit.interop import apply_to_pennylane

gates = apply_to_pennylane(sq.CircuitIR(2).h(0).cx(0, 1))


@qml.qnode(qml.device("default.qubit", wires=2))
def bell():
    gates()
    return qml.probs(wires=[0, 1])


print(bell())
```

## Stim

Clifford circuits only. Stim does not track the global phase.

```python
import stim
import sansqrit as sq
from sansqrit.sdk_a21 import run_stim, to_stim

c = sq.CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1])
print(to_stim(c))
print(run_stim(c, shots=100)["counts"])
```
