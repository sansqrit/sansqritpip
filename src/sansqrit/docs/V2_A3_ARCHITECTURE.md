# Sansqrit V2 Alpha 3 — Architecture and implementation guide

Release: 2.0.0a3 | Engineering alpha, not production certification.

The package evolves the supplied 2.0.0a2 source, retaining the legacy DSL, typed
CircuitIR, algorithms, optimizers, QEC, decision registry, solver adapters and
catalog. The master product specification remains the requirements authority;
this guide describes what actually executes in alpha 3. The supplied alpha 2
report lists 1,102 unavailable rows of 1,393 total rows (including architecture
gaps). Alpha 3 promotes 20 rows to available or partial with scoped evidence.
It does not purport to implement all research, hardware, or industry roadmaps.

## Architecture

```mermaid
flowchart TD
    U[Python SDK / CLI / legacy DSL] --> IN[CircuitIR / SQIR / OpenQASM]
    U --> D[CSV / Excel / tables / caller-owned event iterator]
    D --> P[Schema + snapshot + trusted mapper]
    P --> R[Decision registry / ProblemIR / QUBO]
    R --> S[Classical or hybrid solver adapters]
    IN --> C[Typed compiler: rewrite / route / basis / optional block fusion]
    C --> X[SQIR / QASM 2 / QASM 3 / optional SDK adapters]
    C --> E[Resource-aware emulator]
    C --> M[Matrix Intelligence Core]
    E --> M
    M --> L[Structural formula plans / block and transition caches]
    M --> CAS[Versioned byte dictionary / SQLite CAS]
    M --> SP[Sparse local kernels]
    M --> DN[Dense BLAS local kernels]
    E --> ST[Clifford tableau adapter]
    E --> TN[MPS adapter with truncation disclosure]
    E --> REF[Independent dense reference / dynamic trajectories]
    SP --> OUT[Counts / amplitudes / norms / cache statistics]
    DN --> OUT
    ST --> OUT
    TN --> OUT
    REF --> OUT
    S --> EV[Decision evidence passport]
    OUT --> QML[Kernel experiment / user workflows]
    EV --> JOB[Existing job and artifact stores]
    X --> IN
```

This diagram distinguishes supported execution paths from existing optional
adapters. The CAS is a user-selected durable matrix store, not automatically
enabled for every gate. It is intentionally separate from the runtime hot cache.
The architecture uses NumPy/SciPy as base dependencies. No vendor API calls or
remote submissions are performed by the new compiler/emulator.

## API contracts and examples

Install the built wheel with Python 3.10+ and NumPy >=1.26, SciPy >=1.11.
Run `python -m sansqrit --version`. The alpha is installed locally using pip;
the files have not been uploaded to PyPI.

### Matrix intelligence
```python
import sansqrit as sq
a = sq.SparseMatrix.from_dense([[1,2],[3,4]])
b = sq.SparseMatrix.from_dense([[5,6],[7,8]])
engine = sq.MatrixEngine()
plan = engine.plan(a,b)
print(plan.formulas())  # each result position lists contributing A/B slots
print(plan.evaluate(a,b).to_dense())
print(engine.multiply(a,b).to_dense())  # structural cache hit
store = sq.MatrixStore("matrix.sqlite")
matrix_id = store.put(a)
assert store.get(matrix_id) == a
```

- COO coordinates and dimensions are unbounded Python integers, up to practical
  memory and serialization limits. A matrix of shape (2**500, 2**500) may have
  two active entries; it is not a dense matrix.
- Sparse shared-index join uses only reachable products. It records each term as
  four integers: output row, output column, and input A/B value slot indices.
  The plan key includes operand shapes and ordered coordinate supports.
  Numeric values are always rebound, so changing PQC angles cannot reuse stale
  numeric coefficients. Zero/cancellation changes can produce a new pattern.
- Bound matrix block interning uses shape and complete canonical little-endian
  complex128 bytes. Blocks are immutable; equality is not based only on hashes.
  A separate transition recipe uses the exact nonzero pattern and fresh values.
- Cache sizes are bounded by plans, terms, block count and block entries. They are
  structural/entry budgets, not exact resident RAM measurements. Stats count hits
  and misses. The engine uses locks to protect shared caches; delta metrics may
  include another thread's work when concurrently sharing the same object.
- Dense local application moves target axes then multiplies the bounded block
  using NumPy/BLAS. Sparse application reads local basis bits, applies the
  transition recipe and accumulates output without building a global operator.
- SQLite CAS encodes canonical sorted coordinates and unique scalar bytes as
  dictionaries, compresses with zlib, and uses SHA-256 of the uncompressed
  versioned representation. It compares full bytes on a repeated ID and verifies
  digests on reads. Payload limits are not database file quota or encryption.
  Storage is lossless for finite complex128 values and nonzero coordinates
  (explicit zero and its sign are not retained). Identity is exact byte equality,
  not approximate floating-point equality. No QR image encoding is used.
- Complexity depends on active supports and join fan-out. The formula avoids
  repeated symbolic join work, not the numerical arithmetic for unseen data.
  If no reuse exists or blocks are tiny, lookup costs can exceed native BLAS.

### Compiler and decompiler
```python
from sansqrit import CircuitIR, CompilerTarget, compile_circuit, decompile
c = CircuitIR(3).h(0).cx(0,2).rz(.1,2)
target = CompilerTarget(coupling=((0,1),(1,2)),
                        basis=frozenset({"H","CNOT","Rz"}))
artifact = compile_circuit(c,target=target,verify=True)
print(artifact.passes)
print(artifact.export("qasm3"))
restored = decompile(artifact.export("sqir"))
print(artifact.run(shots=100,seed=5))
```

Stages: validate and optional parameter binding; adjacent inverse cancellation
and same-axis rotation merging; shortest-path SWAP routing on undirected graph
with original layout restored at each gate; supported basis lowering; optional
one-/two-wire bound block fusion through symbolic matrix multiplication; exact
small-circuit verification when requested. The fixed pass sequence emits counts
and depth per stage. Conditional routed gates restore the mapping before the
next instruction. Exact verification is scoped to bound gate-only circuits with
at most eight qubits, including global phase. For dynamic circuits, validation is
behavioral; exact equivalence via the unitary oracle is refused.

SQIR JSON preserves typed data, custom unitary matrices and global phase.
OpenQASM 2/3 support the existing strict subsets, not arbitrary language
constructs; unsupported operations or semantically lossy exports fail. Fused
custom matrices cannot be emitted in QASM without decomposition. Optional
Qiskit, Cirq, Braket, PennyLane adapters delegate to the existing gate-only
interop layer and are not tested without those SDKs. Decompilation means parsing
supported interchange, not recovering unique original source from a unitary.

CLI:
```text
sansqrit compile-ir input.qasm --format sqir --verify -o output.json --trace trace.json
sansqrit emulate-ir output.json --backend auto --shots 100 --seed 5
```

### Emulator
```python
from sansqrit.quantum import ghz_circuit, Sampler
r = sq.Emulator().run(ghz_circuit(500),backend="sparse",shots=16,
                     return_amplitudes=True,seed=7)
print(r.metadata["support"])  # two nonzero amplitudes
print(Sampler("matrix",seed=4).run(CircuitIR(1).h(0),shots=32))
```

Auto starts with sparse local kernels and can restart in dense mode if the
support/operation guard is reached and the conservative memory preflight allows
it. It never silently selects approximate MPS. Explicit `dense`, `sparse`,
`mps`, `stabilizer` options are available. MPS supports one-/two-qubit gates
and reports approximation, cutoff, pre-sampling norm and maximum bond; it does
not certify truncation error. Stabilizer uses the legacy Clifford tableau.
Dynamic circuit execution uses independent dense trajectory sampling; sparse,
MPS and stabilizer dynamic execution is not provided. Exact means no intentional
truncation, not exact floating point or absence of shot uncertainty. Dense
reference remains independent of the matrix engine for numerical comparison.

A 500-qubit GHZ state retains two amplitudes. A 500-qubit arbitrary dense state
would require 16 × 2**500 bytes for one complex128 state array; sparse support may
grow exponentially even with sparse gates. The package refuses excessive dense
allocation, does not guarantee universal 500-qubit simulation and makes no claim
of quantum hardware advantage.

### Data / one-line workflows
```python
rows = [{"value":6,"weight":3},{"value":5,"weight":2}]
result = sq.run_pipeline("optimization.knapsack",rows,
    mapper=lambda x:{"values":[r["value"] for r in x],
                     "weights":[r["weight"] for r in x],"capacity":3})
print(result.result.summary())
for batch in sq.iter_batches(iter(rows),batch_size=1):
    print(batch.sequence,batch.snapshot)
```

Table sources use the existing CSV, TSV, JSON, Excel, Parquet and DataFrame
loaders (optional extras where required). Row budget is checked after loading,
not a streaming file cap. Event batches are pull-driven, bounded and can be fed
by a user-owned connector (e.g. a Kafka consumer). No built-in Kafka connector,
durable offsets, exactly-once guarantee, or latency SLA. A trusted mapper builds
registered decision inputs; schema validation is optional. Decision execution
keeps existing solver and evidence policies; no quantum advantage is implied.

### Quantum ML
```python
report = sq.kernel_experiment([[0],[1],[2],[3],[4],[5]],
                              [0,0,0,1,1,1],seed=0)
print(report.quantum_accuracy,report.classical_accuracy)
```

The new workflow creates a stratified train/test split, learns normalization on
train only, builds a ZZ feature map, uses MatrixEngine dense execution for
fidelity kernels and compares with an RBF kernel ridge classifier. It reports
confusion matrices, predictions, indices and settings. Intended for bounded
educational comparisons, not production ML or superiority claims. Existing
VQE, QAOA, VQC, kernels and textbook algorithms are retained.

## Release gates and outstanding work

- Full historical regression suite, optional vendor SDK differential parity,
  GPU/multi-node resource tests and security audit remain release gates.
- Directed/topology-calibrated mapping, lookahead, full gate decomposition,
  pass plugins, pulse / QIR and hardware execution remain future work.
- Distributed matrix block cache, byte-accurate budgets, cross-process
  transaction/concurrency tests, optimizer cost model and large empirical
  benchmarks remain future work.
- Remaining 1,082 unavailable catalog rows are explicit gaps; 20 promoted
  entries include partial status where the original acceptance is broader.
- Most industry workflows still require domain modeling, validation,
  user-specific data, hardware access, pilots and commercial acceptance.
- Advanced quantum research and QML backlogs remain tracked in the catalog
  rather than being implemented by stubs. Unsupported features still raise
  meaningful errors. No external sites, Git repository or PyPI modified.

Run the new offline tests:
```text
PYTHONPATH=src python -m unittest discover -s tests -p test_a3_architecture.py -v
```
For the full historical suite, install the project's dev and applicable optional
extras and run pytest in a clean environment. Historical a2 test counts are not
a3 results.
