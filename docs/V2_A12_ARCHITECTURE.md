# Sansqrit 2.0.0a12 — incremental architecture
21 December 2026. This is an alpha release, not the completed V2 roadmap.

## Flow
```mermaid
flowchart TD
 A[Legacy static .sq / typed CircuitIR / SQIR / supported QASM] --> B[Safe AST lowering or strict importer]
 B --> C[Typed Circuit IR]
 C --> D[Opt-in GF2 linear rewrite and existing compiler passes]
 D --> E[Static backend capability preflight]
 E --> F[Matrix Intelligence Core: block, expression and selected-coordinate plans]
 F --> G[Explicit emulator backend]
 G --> H[Seeded experiment result + SHA-256 SQLite record]
 I[Local CSV / XLSX / Parquet / SQLite / DIMACS] --> J[ProblemIR and schema mapping]
 J --> K[Existing solver and bounded Pareto / scenario / override algorithms]
 K --> L[Original constraint verification and synthetic classical references]
```

## New APIs
```python
from sansqrit.compiler import compile_circuit
from sansqrit.emulator import Emulator
from sansqrit.backend_a12 import ExperimentStore
source = """simulate(3, engine="sparse") {
 q = quantum_register(3)
 H(q[0])
 for i in range(2) {
   CNOT(q[i], q[i+1])
 }
}"""
artifact = compile_circuit(source, linear_reversible=True, verify=True)
e = Emulator()
print(e.preflight(artifact.circuit, backend="dense", shots=100))
store = ExperimentStore("experiments.sqlite")
key = store.record(e, artifact.circuit, backend="sparse", shots=100, seed=4)
assert store.replay(key)["matches"]
```
Native AST accepts one simulate block, static qubit/classical declarations, parameters,
qubit-first gates, bounded static integer loops/conditions, single-bit dynamic gate branches.
Runtime calls, arbitrary imports, functions, printing, unbounded loops, and writes are refused.
The legacy trusted DSL interpreter remains separate; do not use it on untrusted input.
Definition graphs via compiler_a12.lower_definitions expand numeric named steps with cycle,
arity and operation checks. Existing InstructionRegistry handles registered numeric/symbolic
templates; nested symbolic forwarding and conditional composites are not supported.

## Matrix core
```python
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix
N = 1 << 500
a = SparseMatrix.from_entries((N,N), {(N-1,9):2})
b = SparseMatrix.from_entries((N,N), {(9,N-1):3})
plan = MatrixEngine().selected_plan(a,b,[(N-1,N-1)])
assert plan.evaluate(a,b)[(N-1,N-1)] == 6
```
The plan binds exact coordinate patterns to numeric slot pairs. It does NOT enumerate a
2^500 statevector or matrix. New numeric values must preserve the structural pattern;
otherwise replan. Existing FormulaStore and ExpressionStore persist bounded plans/DAGs.
The new SelectedPlan is in-memory only. Matrix-chain DP uses dense scalar-operation cost,
not sparse fill-in optimum. Matrix multiply remains numerical complex128 arithmetic.
No generic 500-qubit simulation guarantee.

## Commercial
business_a12.grouped_split separates exact duplicates and group components; caller must
supply feature keys without labels. Near duplicates and temporal leakage need extra checks.
pareto_exact, scenario_exact and repair_override enumerate bounded integer domains; they are
reference solvers and do not support scalable general stochastic recourse. business_kpi is
a simple undiscounted scenario calculator. Local DIMACS input does not silently discard edges.
Forty-two industry rows have new seeded synthetic reference cases, not commercially observed data.

## Verification and scope
tools/validate_a12.py produces workload-level evidence; exact checks use local mathematical
oracles. The backend preflight is an optional API, not a promise every operation will succeed.
GPU, distributed workers, hardware accounts, Qiskit/Aer, QEC vendor decoders and other
external SDKs are not newly validated. No hosted sandbox, commercial quantum advantage,
production certification or public registry release is claimed.
