# Alpha 47: folded matrices, safer defaults, IBM records

## Folded matrices

A folded matrix is a tree of quadrants. Equal quadrants, up to a common factor, are stored once, and the product of two blocks is
computed once. It lives in `weighted_dd` and is reached through `MatrixEngine`.

```python
import numpy as np
from sansqrit import MatrixEngine
from sansqrit.quantum.circuit_ir import CircuitIR

engine = MatrixEngine()
ten = engine.fold(np.ones((10, 10), int))                 # any shape; whole numbers are kept exact
assert engine.multiply(ten, ten).entry(9, 9) == 10

huge = engine.folds(exact=True).uniform(100)              # 2**100 rows, every entry 1, never expanded
square = engine.multiply(huge, huge)
assert square.entry(0, 0) == 2 ** 100
assert square.block(459, 997, 10).node_count == 90        # a view; nothing is computed

later = engine.deferred(ten, ten, ten)                    # not computed until asked
assert later.entry(0, 0) == 100

bell = engine.fold_circuit(CircuitIR(2).h(0).cx(0, 1), exact=True)
assert bell.shape == (4, 4)
```

What `MatrixEngine` does with each kind of operand:

| Operands | Result |
|---|---|
| two `SparseMatrix` in `multiply` | `SparseMatrix`, as before |
| one or two folded matrices | folded; `multiply_adaptive` reports `"folded"` |
| `multiply_adaptive(method="auto")` when every other method would refuse | folded, if both operands fold to far fewer blocks than entries; else the same refusal |

Exact numbers are fractions times roots of unity. Folding is exact for whole numbers, fractions, `Cyclo` values and Clifford+T
circuits. Rounded decimals use complex128; there, rounding can keep equal blocks apart, so a circuit followed by its inverse does
not fold back to the identity. Exact and rounded matrices are not combined.

### When it helps and when it does not

Measured on a 4-core laptop. These are timings of these inputs, not a promise for others.

| Input | Folded | Ordinary |
|---|---|---|
| GHZ state, 100 qubits | 0.65 s | does not fit |
| QFT of the zero state, 60 qubits | 10.6 s | does not fit |
| random real 64 x 64 product | 6 s, 45 MB | under 1 ms, 192 KB |
| Clifford+T state, 14 qubits | 30 s | 0.04 s |

A general matrix of 2^n rows has 4^n independent numbers, which nothing stores exactly in less. Exact numbers are much slower than
rounded ones. Exact matrices are not written to files; rounded ones are, with their shape.

## Changes you may notice

- A plugin written in Python does not load unless the manager is made with `unsandboxed_python=True`. Sandboxed WebAssembly
  plugins are unchanged.
- A matrix token holds only a fingerprint: `to_token(matrix, store=...)`. Tokens that carried the numbers are refused.
- Every record of the job store and queue carries its tenant, including in files made by earlier versions.
- Decision diagram products are remembered between calls, within `max_cached` records.

## IBM records

`ibm_a47` saves what a device looked like (`snapshot`, `capability_manifest`), reads the quantum seconds of a job (`used`) and runs
a circuit with and without error suppression (`compare_suppression`). It has been tested against a local stand-in only; it has not
been run on IBM hardware.
