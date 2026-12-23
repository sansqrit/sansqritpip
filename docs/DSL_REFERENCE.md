# Sansqrit language reference

Sansqrit source files use the `.sq` extension. A program is translated to Python and runs with the Sansqrit built-ins.
Every block on this page is a complete program and is run by `tools/check_docs.py`.

The language guard refuses imports, internal names and evaluation built-ins, but it is not a process sandbox. Run programs
you did not write with `sansqrit run program.sq --isolated`.

## Program shape

```sansqrit
simulate(2) {
    let q = quantum_register(2)
    H(q[0])
    CNOT(q[0], q[1])
    print(measure_all(q, shots=1000))
}
```

A block may also stand on one line, with `;` between statements:

```sansqrit
simulate(2) { H(0); CNOT(0, 1); print(probabilities()) }
```

## Engine selection

```sansqrit
simulate(8, engine="sparse") { H(0) }
simulate(8, engine="sharded", n_shards=4, workers=2) { H(0) }
simulate(8, engine="threaded", workers=4) { H(0) }
```

## Variables and literals

```sansqrit
let x = 1
const EPS = 1e-9
x += 1
x -= 1
x *= 2
x /= 2

let values = [true, false, None, 1, 1.5, "text", [1, 2, 3], {"key": "value"}, (1, 2)]
print(x, EPS, values)
```

`null` is another spelling of `None`. Build text with f-strings or `str()`; `str.format` is refused.

## Functions

```sansqrit
fn square(x) {
    return x * x
}

let cube = fn(x) => x * x * x
print(square(3), cube(3))
```

## Pipelines

`a |> f` passes `a` to `f`. The pipe binds more loosely than any other operator.

```sansqrit
let xs = [1, 2, 3, 4]
let ys = xs |> map(fn(x) => x * x)
let zs = ys |> filter(fn(x) => x > 4)
let total = zs |> sum
let folded = xs |> reduce(fn(a, b) => a + b)
print(ys, zs, total, folded)
```

## Control flow

```sansqrit
let x = 3
if x > 0 {
    print("positive")
} else if x == 0 {
    print("zero")
} else {
    print("negative")
}

for i in range(10) {
    print(i)
}

let error = 1.0
while error > 1e-6 {
    error = error / 2
}
```

## Quantum register

```sansqrit
simulate(5) {
    let q = quantum_register(5)
    X(q[0])
    Z(q[4])
    print(measure_all(q, shots=10))
}
```

Qubits are little-endian internally: `q[0]` is the least-significant bit. Displayed bitstrings put the most significant bit first,
so the program above prints `00001`.

## Gates

### Single-qubit

```sansqrit
simulate(1) {
    let q = quantum_register(1)
    I(q[0]); X(q[0]); Y(q[0]); Z(q[0]); H(q[0])
    S(q[0]); Sdg(q[0]); T(q[0]); Tdg(q[0])
    SX(q[0]); SXdg(q[0])
    Rx(q[0], PI / 2); Ry(q[0], PI / 2); Rz(q[0], PI / 2)
    Phase(q[0], PI / 4); U1(q[0], PI / 4)
    U2(q[0], 0.1, 0.2); U3(q[0], 0.1, 0.2, 0.3)
}
```

### Two-qubit

```sansqrit
simulate(2) {
    let q = quantum_register(2)
    CNOT(q[0], q[1]); CX(q[0], q[1])
    CZ(q[0], q[1]); CY(q[0], q[1]); CH(q[0], q[1])
    CSX(q[0], q[1]); SWAP(q[0], q[1]); iSWAP(q[0], q[1])
    SqrtSWAP(q[0], q[1]); fSWAP(q[0], q[1]); DCX(q[0], q[1])
    CRx(q[0], q[1], PI/3); CRy(q[0], q[1], PI/3); CRz(q[0], q[1], PI/3)
    CP(q[0], q[1], PI/3); CU(q[0], q[1], 0.1, 0.2, 0.3)
    RXX(q[0], q[1], PI/4); RYY(q[0], q[1], PI/4); RZZ(q[0], q[1], PI/4)
    RZX(q[0], q[1], PI/4); ECR(q[0], q[1]); MS(q[0], q[1])
}
```

### Three and more qubits

```sansqrit
simulate(5) {
    let q = quantum_register(5)
    Toffoli(q[0], q[1], q[2]); CCX(q[0], q[1], q[2])
    Fredkin(q[0], q[1], q[2]); CSWAP(q[0], q[1], q[2])
    CCZ(q[0], q[1], q[2])
    MCX(q[0], q[1], q[2], q[3])
    MCZ(q[0], q[1], q[2])
    C3X(q[0], q[1], q[2], q[3])
    C4X(q[0], q[1], q[2], q[3], q[4])
}
```

## Circuit helpers

```sansqrit
simulate(3) {
    let q = quantum_register(3)
    H_all()
    Rx_all(PI / 4)
    Ry_all(PI / 4)
    Rz_all(PI / 4)
    qft(q)
    iqft(q)
}
```

## Measurement

```sansqrit
simulate(2, seed=7) {
    let q = quantum_register(2)
    H(q[0])
    CNOT(q[0], q[1])
    print(probabilities(q))
    print(expectation_z(q[0]), expectation_zz(q[0], q[1]))
    print(engine_nnz(), shards())
    print(measure_all(q, shots=1000))
    print(measure(q[0]))
}
```

## Algorithms

Several of these are teaching models, formulas or classical shortcuts and print a warning that names the circuit-level
replacement. `sansqrit.algorithms.ALGORITHM_MATURITY` lists every label.

```sansqrit
print(grover_search(3, 5, shots=512))
print(grover_search_multi(4, [3, 12], shots=512))
print(shor_factor(15))
print(vqe_h2(0.735, max_iter=32))
print(qaoa_maxcut(4, [(0,1), (1,2), (2,3), (3,0)], p=1, shots=256))
print(quantum_phase_estimation(0.3125, 5, shots=256))
print(hhl_solve([[2, 0], [0, 4]], [2, 8]))
print(bernstein_vazirani("101101"))
print(simon_algorithm("101"))
print(deutsch_jozsa(4, "balanced"))
print(quantum_counting(6, 7, 5))
print(teleport(1))
print(superdense_coding(1, 0))
print(bb84_qkd(24, eavesdropper=false))
print(amplitude_estimation(0.37, 5))
print(variational_classifier([0.1, 0.5, 1.2], layers=3))
```

## Files

Paths must lie inside `SANSQRIT_WORKSPACE` (default: the current folder).

```sansqrit
write_file("out.txt", "hello")
let text = read_file("out.txt")
write_json("data.json", {"shots": 1000})
let obj = read_json("data.json")
write_csv("data.csv", [{"gate": "H", "q": 0}])
let rows = read_csv("data.csv")
print(text, obj, rows)
```

## Other engines

```sansqrit
simulate(1000, engine="stabilizer") { H(0); CNOT(0, 999) }
simulate(64, engine="mps", max_bond_dim=128, cutoff=1e-12) { H(0) }
simulate(3, engine="density") { H(0); noise_depolarize(0, 0.01) }
```

Select the dense GPU engine with `engine="gpu"` in `simulate(...)`. It needs CuPy and a CUDA device and raises an error without them;
it never falls back to the processor. No GPU was available to this project, so this engine has only been tested up to that error.

Additional functions:

- `noise_depolarize(q, p)`
- `noise_bit_flip(q, p)`
- `noise_phase_flip(q, p)`
- `noise_amplitude_damping(q, gamma)`
- `engine_nnz()` for the sparse nonzero count; the stabilizer and MPS engines may return `-1` because they store no basis amplitudes.

Hybrid and cluster runs use the Python API. This needs two workers, started with `sansqrit worker --port 8765` and
`sansqrit worker --port 8766`:

```python
from sansqrit import Circuit
from sansqrit.cluster import DistributedSparseEngine

Circuit(150).H(0).CNOT(0, 149).run(backend="hybrid")
DistributedSparseEngine.from_addresses(150, ["127.0.0.1:8765", "127.0.0.1:8766"])
```
