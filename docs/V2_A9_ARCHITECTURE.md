# Sansqrit Alpha 9 — Matrix Intelligence and Research Platform
Version 2.0.0a9. Incremental extension of the Alpha 8 package, with all previous industry registry entries retained.

## Execution architecture

```mermaid
flowchart TD
 A[Business data and typed circuit] --> B[Binding and compiler]
 B --> C[Opt-in compression presets / ZX-inspired rules / phase polynomial]
 C --> D[Existing routing and target validation / exact verification]
 D --> E[Emulator]
 E --> F[Existing statevector, sparse, DD, MPS and factor pathways]
 E --> G[Planned selected-amplitude network]
 G --> H[Topology signature / SQLite PlanStore]
 H --> I[CPU pair contraction / exact operand expression cache]
 H --> J[Optional CuPy GPU execution]
 G --> K[Fixed-index slicing / process or caller executor]
 L[Matrix expression DAG] --> M[Identity / permutation / diagonal / product / adjoint / Kronecker]
 M --> N[Bounded evaluation / matrix-free vector application]
 O[QEC] --> P[Weighted graph matching / adaptive toric trials / logical repetition compiler]
 Q[Control] --> R[GRAPE / piecewise unitary / DRAG / noise analysis]
 S[QML] --> T[ShotExecutor / parameter shift / statistics / geometry / Born distributions]
 T --> U[Caller-supplied hardware sampler]
 V[Interop] --> W[Quil and Q# export / optional SDK conformance]
 X[Commercial comparison] --> Y[Exact classical vs QAOA simulator / holdout kernels]
```

## 1. Persistent tensor and matrix execution

```python
import sansqrit as sq
from sansqrit.quantum import CircuitIR
from sansqrit.tensor_a9 import PlanStore, ExpressionCache, sliced_amplitude
c = CircuitIR(100)
for i in range(100): c.h(i)
for i in range(99): c.cz(i,i+1)
store = PlanStore("plans.sqlite", max_entries=128)
result = sq.Emulator().planned_amplitude(c, 0, store=store, cache=ExpressionCache())
print(result.amplitude)
if __name__ == "__main__":  # worker processes import the script again
    r = sliced_amplitude(c, 0, workers=2)
```

Topology digest includes wire count and ordered gate support, not gate values, allowing angle sweeps to reuse an exact path. The persisted plan records version, steps, input count, peak single and live elements, estimated arithmetic. Plan lookup enforces version and limits, and execution rechecks each step and edge. Cache eviction is bounded by entry count. The numeric expression cache keys full operand bytes and contraction axes, returns immutable cached arrays and has an approximate byte accounting budget including operands and outputs. It does not replace numerical calculation on cache misses. The matrix expression module provides frozen nodes, deterministic content digests, bounded materialization and within-evaluation common-subexpression reuse. Identity/permutation/diagonal operations apply to vectors without constructing full matrices. Width catalog is mathematical metadata only, not 500-qubit formula enumeration.

The process executor partitions a closed tensor network by fixing selected internal indices, executes each slice independently, sums complex amplitudes with global phase. It also batches independent output indices. Caller executors can implement cross-node map; no multi-node transport or cluster speedup has been validated. CUDA backend uses CuPy tensordot when installed, explicitly refuses absent dependency, and does not silently fall back. GPU hardware not available for testing. Estimates count live elements, not process RSS, library workspace or device allocator memory. Contraction width and slice count can grow exponentially.

## 2. Compiler

```python
# All gates must be bound; compression is opt-in.
a = CircuitIR(1).h(0).z(0).h(0)
compiled = sq.compile_circuit(a, compression_preset=2, verify=True)
```

Presets 0 (no new rewrites), 1 (ZX-inspired circuit identities), 2 (also diagonal phase regions), 3 (also same-support unitary blocks). Candidate retained only if instruction count strictly decreases; max rounds bounded. General ZX graph extraction, KAK, arbitrary Clifford+T synthesis and target-basis lowering of generic unitary blocks are not included in this extension. Existing target validation remains in force. Additional utilities provide exact small injection placement cost with pinned/reserved sites, permutation synthesis, quantized ASAP timings, measurement dependencies and conflict serialization. Pareto frontier exposes gate count, wire depth and user weights. Seeded differential test generator tests all columns on small circuits and serializes failing source. PauliFrame provides exact one/two-wire Pauli-preserving propagation; unsupported images fail explicitly.

## 3. QEC and logical operations

```python
from sansqrit.qec_a9 import adaptive_toric, repetition_encode
result = adaptive_toric(3, .04, min_trials=30, max_trials=300, target_halfwidth=.05)
encoded = repetition_encode(CircuitIR(2).x(0).cx(0,1), distance=3)
```

Positive edge weights, Dijkstra shortest paths, exact subset matching on graphlike two-endpoint syndrome checks; default 18 defects, hard cap 20. Adaptive toric experiments use independent X errors, perfect syndrome and weights log((1-p)/p). Wilson intervals are descriptive after optional stopping, not anytime-valid confidence sequences. DecoderRegistry checks returned corrections against syndrome. Repetition reference lowers logical X and CNOT transversally and logical Z on a representative wire, with majority/minimum-weight syndrome decoding. It is a bit-flip code only and not universally fault-tolerant. Logical H/T, extraction gadgets, circuit noise and surface-code scheduling remain unimplemented.

## 4. Control and noise

```python
import numpy as np
from sansqrit.control_a9 import grape
X = np.array([[0,1],[1,0]], complex)
r = grape(np.zeros((2,2)), [X], np.ones((4,1))*.2, .5, X)
```

GRAPE differentiates ordered piecewise exponential products using SciPy Frechet derivatives. L-BFGS-B minimizes phase-invariant process infidelity subject to amplitude bounds. Inputs are dimension <=16, control elements <=4096. Time units and Hamiltonian energy units must be consistent with hbar=1. Finite differences check gradients. DRAG provides Gaussian and derivative quadratures, without calibrated leakage models. Coherent rotation, symmetric telegraph samples, periodogram and piecewise toggle filter integrals offer research primitives. No experimental device calibration.

## 5. QML and hardware contract

```python
from sansqrit.qml_a9 import local_executor, parameter_shift
executor = local_executor()
r = parameter_shift(executor, lambda t: CircuitIR(1).ry(float(t[0]),0), [.5], qubits=[0],shots=4096)
```

ShotExecutor validates a ProviderCapability, circuit, shot budget and complete binary counts. A caller can supply a hardware submission callable; qiskit_sampler_executor adapts a caller-supplied sampler object. No credentials or hardware operations occur during package import or tests. External jobs may cost money; caller controls authorization. Parameter shift assumes each parameter occurs once with unit coefficient in a Pauli rotation. It reports independent-batch sampling standard errors, circuits and total shots. Additional metrics cover seeded gradient variance, finite-difference quantum geometry, tangent Gram matrix, entangling capability, Born probabilities, KL/TV coverage and feature drift. These are research tools, not certified training models.

## 6. Interoperability and benchmarks

Quil and Q# source profiles reject unsupported instructions; no external Quil/Q# compiler was available. SDK inventory and Qiskit/Cirq independent statevector fixture runner explicitly report skipped if missing. Optional adapter behavior is not represented as verified hardware execution. External conformance requires pinned dependencies and separate CI.

MaxCut benchmark uses bounded exact enumeration vs existing QAOA simulation, with actual seed, shot count, objective and timings. Kernel benchmark uses disjoint train/test with classical RBF and quantum fidelity-kernel reference. No experimental quantum advantage, financial guidance, or industry certification is inferred. The sample is synthetic and tiny. Other research APIs cover exact Hadamard tests, Bell witness with independent measurement batches, QUBO-Ising conversion, adiabatic evolution, fermion operators, commuting grouping and dynamic teleportation.

## 7. Roadmap interpretation

The accompanying 100-row register lists original acceptance criteria, code entry points, new status and specific limitations. These are 100 distinct roadmap entries progressed, not 100 independently completed production features; some requirements overlap across documents. "Available" means the scoped acceptance is met by local reference tests. "Partial" means code is runnable but acceptance evidence or broader integration remains outstanding. No placeholder APIs are counted as working. Optional SDK/GPU hardware requirements remain open. All previous statuses and original acceptance criteria are retained apart from the 100 explicit updates.
