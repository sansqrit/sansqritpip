# Sansqrit 2.0.0a5 — Structured simulation, storage and workflow expansion

Engineering alpha, built from the Alpha 4 source distribution. All existing modules are retained. The catalog remains the authoritative scope register, with partial rows explicitly distinguished from implemented and unimplemented rows.

## Execution architecture

```mermaid
flowchart TD
 SDK[Python SDK / one-line decision API / CLI / DSL] --> IR[Typed CircuitIR / ProblemIR]
 IR --> CP[Compiler passes: cancellation, synthesis, routing, target validation]
 CP --> EXP[SQIR / QASM / optional vendor source or QPY]
 CP --> EM[Emulator dispatcher]
 EM --> CORE[Matrix Intelligence Core: patterns, reusable formulas, block cache]
 CORE --> F[Independent entangled factors / bounded dense blocks]
 CORE --> S[Sparse coordinates / dense kernels]
 EM --> M[Existing MPS / stabilizer / trajectory reference]
 CORE --> C[SMX5 exact scalar IDs and wide-coordinate codec]
 C --> STORE[Existing MatrixStore / FormulaStore]
 SDK --> R[Quantum information / noise / derivative / protocol reference interfaces]
 R --> EM
 SDK --> D[Local SQLite batches / replayable transforms / event windows]
 D --> B[Domain LP/MILP or small binary Pareto/robust reference]
 B --> V[Constraint verification / evidence passport]
```

## Core additions

- `FactorState` starts from a product of one-wire vectors and merges only components touched by a multi-wire gate. Wire SWAP permutes identities, not values. Internal gates use MatrixEngine's local dense block application. Per-block qubit and modeled memory limits are checked before allocating; factors are not split again after merging. Auto mode retains the prior product backend, attempts factor execution on wide static circuits and falls back to sparse/dense according to existing guards. It does not simulate arbitrary wide entanglement. The exact descriptor means no intentional numerical truncation, not symbolic exact arithmetic.
- `matrix_codec` stores fixed-width unsigned positions (up to 500-bit), exact little-endian complex128 bytes or dictionary IDs, compressed with zlib, with SHA-256 integrity. It selects the smaller uncompressed coefficient representation, and explicitly rejects nonfinite values. SparseMatrix omits explicit numeric zero; the standalone scalar dictionary preserves signed zeros. This is a portable binary representation, not a QR image, quantum memory, encryption or weighted-DD multiplication. Decoding validates size and entry limits and integrity. Multiplication decodes, uses the existing matrix planner, and re-encodes. No claim of compression directly accelerating multiplication.
- `AmplitudeDAG` interns identical binary subtrees and exact amplitude bytes. A 500-wire uniform state has 501 nodes. It supports selected amplitudes, norm and sampling. It is unweighted and does not support general DD gate transformations; arbitrary dense preparation is bounded.
- `tensor_tools` supplies TT-SVD and reconstruction with a discarded Frobenius error bound, matrix-free Kronecker products and selected entries on 500 factors. TT-SVD needs bounded explicit input; it is not a distributed tensor contraction engine.

```python
import sansqrit as sq
c = sq.CircuitIR(500)
for i in range(0, 500, 2):
    c.h(i).cx(i,i+1)
result = sq.Emulator().run(c, shots=20, seed=1)
print(result.metadata)
f = sq.FactorState.from_circuit(c)
print(f.amplitude(0))
from sansqrit.matrix_codec import encode_matrix, decode_matrix
a = sq.SparseMatrix.from_dense([[1,0],[0,1]])
print(decode_matrix(encode_matrix(a)).entries)
```

## Compiler and execution

Default compiler rewrites now cancel inverse gates across disjoint-wire gates without crossing nonunitary/classical/label fences. The opt-in `compress_single_qubit` pass uses MatrixEngine for consecutive single-wire chains and preserves the global phase. `linear_map` and `synthesize_linear` use GF(2) reversible Gaussian elimination, no minimum count guarantee. Reset-only and classical-condition-only circuits take the trajectory path rather than an invalid static probability path. Source exporters `artifact.export("qiskit-py")`, `"cirq-py"` embed the strict QASM2 representation; `"qpy"` requires optional Qiskit. Generated source has internal round-trip verification, not target-SDK runtime validation.

`DeviceProfile` accepts named canonical gates, coupling, durations in seconds, T1/T2 constraints, optional error rates, synthetic status, measurement timestamp and direction. Calibration age is checked on request; compilation uses the first logical-width physical wires, not a layout optimizer. Thermal relaxation is a standalone zero-temperature amplitude damping/dephasing model, not a device twin.

## Quantum research

`sansqrit.quantum` adds partial trace, von Neumann entropy, mutual information, concurrence, negativity, state/process fidelity, Schmidt SVD, Pauli product/commutator, Kraus/Choi/PTM conversions, POVM probabilities, bounded dense Lindblad evolution, adjoint/parameter-shift dispatch, Hessian/Jacobian and regularized natural-gradient reference. Density dimension is limited to 256, Lindblad and Kraus channel dimension to 16, PTM to three wires, derivatives to 12 wires and 64 parameters. The API uses exact dense numerical references, not finite-shot experimental tomography. Also truth-table Deutsch-Jozsa, ancilla-free modular constant addition, ideal coherent entanglement swapping, and repetition-code independent bit-flip experiments with Wilson 95% intervals. These are scoped reference implementations.

## Data and commercial layer

Read-only SQLite snapshot batches, parameter binding, bounded results and query-only authorizer; no external database connectors. `TransformPlan` serializes a restricted operation sequence; no eval or user code. `EventWindows` provides bounded in-memory IDs, deterministic tumbling windows and explicit watermarks; late events and ID collisions refuse. It is not a durable CDC or message broker. `ml_tools` provides chronological/group/random splits, train-only serializable standardization, Nyström approximation and bounded amplitude state preparation.

Five additional runnable one-line models:
- `agriculture.crop_planning` (continuous area allocations, water and labor)
- `mobility.charging_coordination` (slot energy scheduling, availability and site cap)
- `health.clinical_trial_site_allocation` (integer enrollment and opening costs)
- `aerospace.aircraft_cargo_loading` (aggregate mass and volume only)
- `technology.advertising_allocation` (linear expected returns and bounded spend)

These are deterministic classical planning references, not validated domain decisions, quantum advantage, cargo airworthiness or clinical eligibility recommendations. They reuse existing ProblemIR/HiGHS plus independent constraint checking. Robust binary optimization, Pareto and repair use a bounded exact enumerative reference (not large-scale commercial solver). The generated Python run code now parses JSON data safely and includes request options.

## Release gates

New tests live in tests/test_a5_development.py, alongside the Alpha 3 and 4 suites. The package retains historical optional-dependency and acceptance tests. A direct-dependency SBOM and SHA-256 checksums are generated by tools/release_inventory.py; this is not complete transitive/license/security audit. No hardware providers were contacted, no package published, and no Git repository changed.
