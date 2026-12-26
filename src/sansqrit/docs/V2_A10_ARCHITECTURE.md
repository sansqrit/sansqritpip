# Sansqrit V2 Alpha 10 — partial-feature closure and verification
Version 2.0.0a10 | 21 December 2026

## Intent
Cumulative upgrade of Alpha 9. Focus 100 existing partial roadmap entries (66 industry models, 34 technical entries), not new placeholders. All original roadmap IDs and acceptance criteria preserved. The 100-row register reports scoped acceptance outcomes. No claim of universal quantum advantage.

## New modules
- matrix_a10: immutable versioned JSON expression DAG, content-addressed SQLite persistence, known-node validation, SHA-256 checksum, symbolic matrix parameter dependencies, bounded selected coordinate recursion and trace.
- compiler_a10: replayable pass records, exact SQIR source/target fingerprints, pre/post analyses, bounded fixed-point cycle detection, semantic equivalence and portable artifact manifest, placement maps and strict schedule duration validation.
- ml_a10: train-only median-imputation and standardization graph, temporal group separation, positive eigenspace kernel projection fit on training data only, exact and binomial-sampled fidelity, classification/regression metrics, drift alerts, adaptive Z shot estimator, ordered gradient batch.
- industry_a10: all 66 scoped business LP/MILP fixtures benchmarked against bounded exact integer enumeration or residual LP via HiGHS dual simplex. Optional existing QAOA path where binary and <=10 total qubits including slack; unsupported instances labelled. Pure integer enumeration is separate from production MILP optimization; residual LP and production solver share the HiGHS family. Synthetic inputs, not external industry validation.

## Usage
```python
import sansqrit as sq
from sansqrit.matrix_a9 import identity, kron, diagonal
from sansqrit.matrix_a10 import ExpressionStore, selected
e = kron(identity(2**499), diagonal([1,-1]))
db = ExpressionStore("expressions.sqlite")
key = db.put(e)
print(selected(db.get(key), [(0,0), (2**500-1,2**500-1)]))
```
The mathematical descriptor is massive, but only selected entries of a factorizable instance are evaluated. A generic huge inner product is explicitly refused. No 500-qubit dense matrix or all amplitude table is produced. Expression store byte cap counts serialized content, not SQLite overhead or process RSS. Parameter binder caches dependent subtrees by content. Persistence supports existing bounded matrix operations and validated parameter nodes; arbitrary callable code is not serialized.

```python
from sansqrit.compiler_a10 import replayable_passes, replay
from sansqrit.compiler_passes import CompilerPass
from sansqrit.compiler_a9 import zx_local
from sansqrit.quantum import CircuitIR
p = CompilerPass("zx", zx_local)
out, records = replayable_passes(CircuitIR(1).h(0).z(0).h(0), [p])
assert replay(records[0], p).to_json() == out.to_json()
```
Passes are trusted local Python, not sandboxed plugins. Artifact checksums detect corruption; a trusted source/signature is needed for authenticity. Semantic checker bounded to 8 wires for unitary and smaller instrumentation caps for dynamics inherited from Alpha 7. Source export does not imply external physical execution.

```python
from sansqrit.ml_a10 import PreprocessingGraph, KernelPSD
p=PreprocessingGraph().fit([[1,2],[3,4],[999,999]],train_indices=[0,1])
print(p.transform([[999,999]]))
```
Fit never uses held-out inputs. Temporal group split refuses crossing groups or equal boundary timestamps; no silent row dropping. KernelPSD projects cross rows using the training positive eigenvectors. Binomial kernel probability sampling is a mathematical reference, not hardware shot evaluation.

```python
from sansqrit.industry_a10 import benchmark_catalog
r=benchmark_catalog(names=["finance.settlement_netting"],compare_quantum=True)
print(r)
```
Default catalog is synthetic. No real patient, trading, operational, or regulated decisions; no provider submission. Reports include constraint counts, objective comparison, input digest, timings and explicit quantum comparator feasibility/refusal.

## Architecture diagram
```mermaid
flowchart TD
 U[User / business dataset] --> R[Function registry and typed request]
 R --> P[ProblemIR / solver and original constraint checks]
 P --> B[Independent bounded reference harness]
 P --> Q[Optional small binary QUBO / QAOA simulation]
 C[Typed CircuitIR] --> M[Pass manager and replayable artifact records]
 M --> V[Exact unitary/instrument verification]
 M --> E[Emulator / existing tensor, DD, sparse, MPS and dense engines]
 E --> T[Persistent topology contraction plans]
 E --> X[Matrix expression DAG and selected coordinates]
 X --> S[Versioned SQLite expression store]
 X --> D[Dependency-local parameter binding]
 L[ML dataset] --> F[Train-only preprocessing and split]
 F --> K[Train eigenspace / fidelity kernel / metrics]
 K --> H[ShotExecutor / caller-authorized provider]
```

## Release boundaries
Full remaining roadmap is delivered as machine-readable CSV/JSON. Model acceptance requires public/held-out domain data, named comparator, domain constraints and measured uncertainty. Hardware execution, GPU, provider SDKs, real multi-node execution and production security remain open. No publication or repository push.
