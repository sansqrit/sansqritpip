# Sansqrit 2.0.0a8 — computational research extension

Alpha 8 extends Alpha 7 rather than replacing its compiler, data, business-model and matrix-engine APIs.

## Architecture

```mermaid
flowchart TD
 A[Legacy circuit, SQIR, QASM] --> B[Typed CircuitIR and binding]
 B --> C[Compiler passes]
 C --> P[Optional numeric phase polynomial]
 P --> R[Existing lowering, routing, export, verification]
 R --> E[Emulator]
 B --> E
 E --> S[Existing sparse, dense, MPS, DD, factor backends]
 E --> T[Selected-amplitude tensor network]
 T --> M[MatrixEngine exact-byte block cache]
 T --> K[Greedy edge-based contraction]
 E --> L[Backward local observable cone]
 L --> D[Bounded dense reference]
 B --> N[Local CPTP trajectory reference]
 B --> X[Two-way Schmidt cut reference]
 Q[Toric CSS checks] --> W[Graph matching and Wilson interval]
 F[Mixed-radix state] --> G[Qudit and Fock unitary operators]
```

## Tensor execution and matrix reuse

Each wire segment has a unique index, each gate has input and output legs, and each boundary is a two-entry basis vector. The scheduler uses a heap of adjacent pairs ranked by output rank and estimated multiplications. Contract shared indices using NumPy. Disconnected scalar factors multiply in complex128. Repeated small matrices are interned through the existing MatrixEngine immutable exact-byte block cache. Cached values do not eliminate all tensor arithmetic. No exponential formula table is stored.

```python
import sansqrit as sq
from sansqrit.quantum import CircuitIR
c = CircuitIR(500)
for q in range(500):
    c.h(q)
for q in range(499):
    c.cz(q, q+1)
result = sq.Emulator().amplitude(c, 0)
print(result.amplitude, result.peak_tensor_elements)
print(sq.Emulator().expectation(CircuitIR(500).h(499), {499: "X"}))
```

The basis bit order is little endian, as in CircuitIR. The selected amplitude includes global phase. The local expectation reduces backward gate support and uses the dense reference only on active wires. Measurement, reset and conditional circuits are refused in these methods. Tensor count and individual intermediate limits are not a total memory/RSS guarantee. Hard contraction graphs can still cause exponential growth and refusal. Floating-point underflow and cancellation remain possible. The selected output is not an entire statevector, and the algorithm does not provide general 500-qubit shot sampling.

Two-qubit operator Schmidt decomposition is available separately; cut_amplitude expands cross-partition gates into product terms, evolves bounded branch vectors and sums their amplitudes. Branch count can grow exponentially in cuts. Hardware quasiprobability reconstruction, sampling, observable cutting and shot-error analysis are not implemented.

## Compiler

```python
c = CircuitIR(2).cx(0,1).rz(.1,1).rz(.2,1).rz(.3,1).cx(0,1)
artifact = sq.compile_circuit(c, phase_polynomial=True, verify=True)
print(artifact.verification)
```

The phase polynomial tracks XOR parity rows and numeric phase coefficients. Rz contributes an explicit global phase correction. The resynthesis computes and uncomputes each parity, then emits the invertible linear map by GF(2) elimination. It retains the original circuit unless operation count decreases and does not optimize across barriers. Explicit opt-in rejects unsupported gates and symbolic parameters rather than changing them silently. Existing basis validation and external export rules still apply. The cost model reports additive user weights, gates and wire depth, not calibrated wall time or feed-forward latency.

## Error correction

```python
from sansqrit.qec_a8 import toric_code, graph_matching, toric_experiment
checks = toric_code(3)
result = toric_experiment(3, .06, trials=100, seed=22)
```

Periodic square-lattice CSS code has 2d² physical qubits, two logical qubits. Graph columns must have exactly two endpoints. BFS shortest paths followed by exact subset dynamic programming match defects with unit edge weights; default cap 16 defects, maximum 20. Impossible or over-budget syndromes fail explicitly. Monte Carlo samples independent X faults with perfect syndrome and tests residual membership in the X stabilizer span. Wilson intervals quantify binomial uncertainty. This is not a fault-tolerant repeated-measurement decoder, threshold certification or production MWPM engine.

## Noise and coherent evolution

```python
from sansqrit.dynamics_a8 import trajectories, thermal_channel
result = trajectories(CircuitIR(1).x(0), {0: thermal_channel(.3)}, shots=1000, seed=2)
```

Local post-gate Kraus channels are validated for completeness. Sample a branch with norm-squared probability and renormalize. Estimate computational probabilities from the average trajectory distribution; optional bounded Hermitian expectation includes standard error. No general correlated or continuously monitored noise. piecewise_evolution applies ordered matrix exponentials for Hermitian segments; spin_echo is an ideal two-free-interval echo with instantaneous X pulses.

## Qudits and photonic reference

```python
from sansqrit.qudit_a8 import QuditState, shift, fourier, beamsplitter
q = QuditState([2,3,4]).apply(shift(3), [1]).apply(fourier(4), [2])
photons = QuditState([4,4]).apply(shift(4), [0]).apply(beamsplitter(4,.7853981633974483), [0,1])
```

First subsystem is most significant in this separate mixed-radix API. Local unitary dimension max 256; default state budget 2^20 complex elements. Fock operators use finite truncated matrices, beamsplitter cutoff 2–16, squeezing cutoff 2–128. The population at any highest retained level is a warning diagnostic only; cutoff convergence must be studied separately. Backends are not yet unified with vendor compiler or business function registry.

## Next release priorities

- Tensor path caching and calibrated total memory/work estimates; broader topology and observable benchmarks.
- Weighted boundary-aware matching, repeated noisy syndrome and threshold finite-size scaling.
- Dynamic/control-flow compiler and rigorous SDK conformance, richer phase synthesis.
- Tensor-based trajectory methods, calibrated pulse and correlated noise.
- Typed qudit/photonic IR, continuous variable convergence, hardware export.
- External hardware, GPU and distributed verification, production security and supply-chain CI.
- Existing business reference models still need real data, domain validation and measured classical-vs-quantum comparisons.
