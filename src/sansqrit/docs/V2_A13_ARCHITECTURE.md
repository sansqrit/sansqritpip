# Sansqrit 2.0.0a13 — bounded cache, planning and decision optimization
21 December 2026. Alpha continuation, not production certification.

## Execution architecture
```mermaid
flowchart TD
  A[Sansqrit source / CircuitIR] --> B[Typed compiler]
  B --> C[Version and target keyed immutable LRU]
  B --> D[Dependency and support analysis]
  D --> E[Matrix Intelligence Core]
  E --> F[Selected formula SQLite LRU]
  E --> G[Boolean support chain DP]
  F --> H[Rebind numeric coefficients]
  G --> I[Sparse numerical kernels]
  C --> J[Explicit emulator backend]
  K[TSPLIB / SDF / CSV / SQL] --> L[ProblemIR]
  L --> M[Robust finite scenario MILP / sampled Pareto]
  L --> N[Exact bounded QUBO and local QAOA comparator]
  M --> O[Original constraint verification]
  N --> O
```

## Matrix engine
The selected formula SQLite store persists coordinate and slot-pair plans (not numerical outputs).
The key includes shapes, support, precision, format and requested coordinates. Hit validation checks
checksum, unique valid slots and exact term coverage; changed numeric values rebind if support matches.
Logical payload byte budget / LRU does not cap all SQLite disk usage or process RSS.
A 2^500-by-2^500 sparse shape with only known entries is not a full matrix simulation.
```python
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix
from sansqrit.matrix_a13 import SelectedFormulaStore
N=1<<500
a=SparseMatrix.from_entries((N,N),{(N-1,9):2})
b=SparseMatrix.from_entries((N,N),{(9,N-1):3})
cache=SelectedFormulaStore("plans.sqlite")
plan=MatrixEngine().selected_cached(a,b,[(N-1,N-1)],cache)
assert plan.evaluate(a,b)[(N-1,N-1)]==6
```
Boolean support chain DP accounts for candidate products before numerical execution.
It ignores cancellations and cannot predict optimal wall time. Its work and resident support
are explicitly bounded. Persistent validation can cost more than recomputing very small plans.

## Compiler
```python
from sansqrit.compiler import compile_circuit
from sansqrit.compiler_a13 import CompileCache, dependency_report
from sansqrit.quantum.circuit_ir import CircuitIR
c=CircuitIR(2).h(0).cx(0,1)
cache=CompileCache()
a=compile_circuit(c,cache=cache,verify=True)
b=compile_circuit(c,cache=cache,verify=True)
assert cache.stats()["hits"]==1
```
Cache uses complete bound IR and target, options and release identity. Artifacts are serialized
and reconstructed; modifying returned objects cannot change cached results. Custom passes and
custom matrix engines are excluded. No cross-binding mapped-structure reuse yet.
Conservative dependency report respects quantum and classical read/write hazards.
Support report bounds amplitude support from gate column branching and interaction components;
sparse gates do not imply sparse states.

## Science and commercial layers
- product_prepare: O(n) local rotations and phase, up to 500 qubits.
- householder_prepare: bounded dense reference exact preparation of normalized vectors,
  one custom unitary, not hardware-ready decomposition.
- shot_allocation: fixed integer shots based on supplied independent pilot variances.
- common_decision: finite hard-linear shared-decision robust or expected-value HiGHS model.
  No stochastic recourse.
- epsilon_frontier: verified sampled two-objective epsilon constraints; not full frontier.
- compare_binary: hard binary constraints normalized into bounded exact rational rows;
  redundant rows removed, slack count guarded, exact QUBO checked against original
  independent enumeration and MILP. Local QAOA optional, never hardware claim.
- parse_tsplib: explicit full matrix TSP/ATSP only.
- parse_sdf_v2000: neutral single molecule geometry/bonds only, no integral calculation.

## Evidence
See release evidence JSON and tests. User-code sandbox, external provider conformance,
distributed GPU and physical quantum hardware acceptance are still pending.
