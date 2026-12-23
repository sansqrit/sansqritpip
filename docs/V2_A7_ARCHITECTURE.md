# Sansqrit 2.0.0a7 — Expanded compiler, matrix intelligence and industry registry

Alpha 7 extends the exact delivered Alpha 6 source distribution. This development release implements all previously unavailable *industry registry names* as bounded and runnable reference functions. The larger product roadmap is still incomplete and each domain's acceptance requirements are retained.

## Architecture

```mermaid
flowchart TD
  SDK[Python SDK / CLI / local workbook] --> IR[Typed CircuitIR and ProblemIR]
  IR --> C[Compiler passes / symbolic template cache]
  C --> I[Register-keyed Choi instrument equivalence]
  C --> E[Export SQIR / QASM / SVG / existing vendor adapters]
  C --> D[Emulator and explicit capability preflight]
  D --> M[Matrix Intelligence Core]
  M --> L[Exact-byte block and expression cache]
  L --> P[Scalar-palette pair lookup / coefficient rebinding]
  L --> N[Native C++ or NumPy binder]
  M --> W[Weighted DD / factor / sparse / dense / MPS]
  SDK --> A[Bounded HHL / Shor / ADAPT / QSP / LCU]
  SDK --> Q[QEC and information reference methods]
  SDK --> B[113 callable decisions and research functions]
  B --> H[HiGHS LP/MILP and exact QUBO reference]
  B --> R[QML kernel / VQE / amplitude simulation]
  H --> V[Original constraint verification]
  R --> V
  V --> T[Evidence passport / local event stores and reports]
```

## Matrix Engine: exact-byte scalar pair reuse

Alpha 7 builds on weighted DD compression, sparse formula plans, block caching and the optional C++ binder. The new PaletteFormula maps identical 16-byte complex128 representations to scalar IDs and computes one numerical product per distinct (left scalar ID, right scalar ID). It gathers the corresponding product into each formula term and accumulates outputs in the original plan order. Changed palette values may be bound directly, or caller-supplied slot vectors may be checked against the original equivalence classes before binding. If a previously shared identity splits, the plan refuses and must be rebuilt. SHA-256 fingerprints cover structure; no approximate equality or arbitrary answer lookup. Shapes/slot buffers are bounded. This does not change the exponential worst-case size of quantum states.

```python
import numpy as np
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix
a = SparseMatrix.from_dense([[1, 2], [2, 1]])
plan = MatrixEngine().plan(a, a)
values = [v for _, _, v in a.entries]
palette = plan.prepare_palette(values, values)
coords, result = palette.bind()
print(palette.stats(), coords, result)
```

Synthetic 48×48 repeated-value matrices: 110,592 formula terms, 16 distinct products, 2,304 output slots. Same exact result as NumPy binding. 0.248 ms median prepared palette binding, 0.645 ms median NumPy binding, 0.334 ms identity-checked slot binding, approximately 131 ms single measured preparation. This excludes initial structural plan generation, dense output conversion and peak memory. It is not automatic selection, a general constant-time multiplication or a speedup over the optional C++ binder. See benchmark JSON and source. Prior Alpha 6 structured 500-qubit cluster demonstration remains in the historical report.

## Compiler and emulator
- Exact dynamic instrument verification for bounded circuits (default ≤4 qubits). Enumerate measurement/reset branches and assemble quantum-map Choi matrices by classical register. Compare entire instrument, not just output counts. Phase is irrelevant for a channel and preserved separately in gate-only exact unitary verification.
- Local typed custom composite library: explicit trusted registration, wire mapping, parameter binding, inverse. No arbitrary dynamic code execution or external plugin auto-loading.
- Bounded thread-safe symbolic compiler template cache; serialize each compiled artifact and return a fresh deserialized circuit. Template digest includes input IR, parameter identities, target basis/coupling/direction and options. Distinct same-name symbols cannot be bound ambiguously using a string.
- Ancilla-free multi-controlled X/Z decomposition using parity phases; exact on tested 3–6 wire gates. Exponential cost and work refusal; not a scalable arbitrary multi-control algorithm.
- SVG schematic export; round-trip audit for SQIR and supported QASM subsets. Explicit local capability manifests and resource preflight. Optional vendor SDKs, hardware calibration, pulse control and distributed scheduling remain separately gated.

## Algorithms and error correction
HHL exact-grid positive Hermitian two/four-dimensional circuit, explicit controlled exponentials and phase-estimation reciprocal rotation with postselection; example fidelity ≈1 and success probability 0.15625 for a two-dimensional non-diagonal system. Shor demonstration factors 15 from modular-permutation QPE and continued fractions/GCD. ADAPT-VQE exact Pauli commutator gradients and local optimization; fixed-phase QSP response, LCU PREP/SELECT/PREP† block construction, classical orthogonal Krylov/Ritz and generalized overlap subspace reference.

QEC adds small CSS hypergraph-product construction, rank/commutation, restricted erasure syndrome solve with ambiguity flag and classical binary sum-product belief propagation. Information layer adds exact Renyi/relative/conditional entropy, Holevo information, QFI, logarithmic negativity, Helstrom discrimination, CHSH, phase damping and graph state generation. These are bounded research building blocks, not fault-tolerant hardware implementation.

## Commercial functions
All previously unavailable IND-001..110 registry entries have callable scoped implementations after this release (113 total callable registry entries including generic functions). Forty new LP/MILP registrations use domain-specific mathematical templates such as net settlement, resource precedence scheduling, network flow, fixed-charge transport, inventory scenarios, thermal cooling, linear inverse fits, exact small quadratic placement, candidate selection and material balance. Many related industries share mathematically identical formulations with distinct limitations and explicit caller inputs rather than duplicating solvers.

Thirty further registrations execute small educational quantum/classical comparisons on caller features or Hamiltonians: fidelity kernel ridge vs RBF kernel, VQE vs exact diagonalization, bounded amplitude expectation vs exact mean/MC. Eight specialized research workflows include scenario VaR, chain ladder, reaction-barrier reference, VQD, independent-link network, cryptographic metadata inventory, local OpenSSL ML-KEM smoke test and BB84 teaching QBER. None certify industrial modeling assumptions. The former high-stakes domain names are educational models using caller-supplied synthetic data; do not use them for patient care, actual design certification, automated finance decisions or security controls.

Optional compare_quantum=True for eligible all-binary integer-coefficient IndustryModel instances, limited to ten qubits including slack. HiGHS remains primary; exact QUBO decode verified against original constraints and primary objective. QAOA sampled feasibility and objective reported separately; mixed/continuous or oversized problems are refused. Tested on synthetic simultaneous settlement.

## Workbook usability
The local Excel request template uses strict literal JSON cells. Formulas are not executed; workbook macros/external links and extreme expansion refused. No native Excel add-in or hosted execution. Python runtime and openpyxl extra still required.
```sh
sansqrit workbook template request.xlsx --function optimization.knapsack
```
Fill the "JSON value" column in Excel and save. A list is written as `[6, 5, 4]`; a plain number may be typed as usual. The same step from Python:
```python
import openpyxl

book = openpyxl.load_workbook("request.xlsx")
answers = {"values": "[6, 5, 4]", "weights": "[3, 2, 2]", "capacity": 4}
for row in book["Request"].iter_rows(min_row=3):
    if row[0].value in answers:
        row[1].value = answers[row[0].value]
book.save("request.xlsx")
```
Then plan and run:
```sh
sansqrit workbook plan request.xlsx
sansqrit workbook run request.xlsx
```
 Dry-run is default in Python run_workbook.

## Scope tracking and validation
244 available, 408 partially implemented, 713 unavailable and 28 outside-package roadmap entries (1,393 total). 119 status transitions since Alpha 6, including 118 previously unavailable rows receiving bounded implementations or partial scope. Callable industry names do not mean completion of all acceptance criteria. See full catalog JSON and remaining rows; all prior statuses and acceptance criteria preserved with scoped notes. Detailed model cards, educational sample inputs, test logs and benchmark included. The package remains engineering alpha; do not publish or deploy as production-certified.
