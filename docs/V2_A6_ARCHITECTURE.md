# Sansqrit 2.0.0a6 — Architecture and engineering scope

## Purpose

Alpha 6 extends Alpha 5 rather than replacing it. The principal goal is to reduce unnecessary numerical work and preserve repeated structure in quantum matrices, with explicit limits, reproducible correctness checks and a simple business-facing API. This is a development alpha, not a production-certified platform.

## End-to-end deployment and data flow

```mermaid
flowchart TD
    U[Python SDK / DSL / CLI / decision functions] --> IR[Typed IR and validation]
    IR --> CP[Compiler and symbolic passes]
    CP --> EX[Existing SQIR / QASM / vendor export adapters]
    CP --> R[Resource-aware emulator dispatcher]
    R --> M[Matrix Intelligence Core]
    M --> F[Pattern / matrix-block / expression-level caches]
    F --> P[Formula plans and coefficient binding]
    P --> N[NumPy binder or optional C++ binder]
    M --> W[Weighted decision diagram: unique table and contraction memo]
    W --> K[Bounded compressed matrix multiplication and sampling]
    W --> S[SDD6 binary codec and integrity digest]
    M --> T[Sparse / dense / factor / MPS / stabilizer and existing backends]
    R --> G[Optional CuPy terminal backend]
    U --> Q[Chemistry / QEC / QML / optimization reference algorithms]
    Q --> IR
    U --> B[Data adapters and SQLite event log]
    B --> D[Registered decision models]
    D --> V[Classical feasibility / evidence verification]
    R --> V
    V --> O[Results / diagnostics / benchmark records]
```

## Matrix Intelligence Core

The original lookup idea is implemented in complementary forms: reuse coordinate patterns, reusable expression plans, normalized scalar identities, repeated blocks, bounded caches and weighted submatrix DAGs. The core does not precompute a table of numerical values or enumerate all formulas up to 500 qubits. Values can be arbitrary complex numbers, and most general dense matrices do not compress. The ordinary triple loop of matrix multiplication still has a cost; deduplication and symbolic structure reduce actual work only when repeated patterns exist.

Alpha 6 adds weighted four-child nodes with normalized complex edges; a unique table identifies identical submatrix structures. Matrix addition and multiplication recurse on block boundaries with operation-local memoization. A node budget and work budget refuse excessive growth. Selected entries and terminal samples are computed from the compressed structure without constructing a full statevector. The portable SDD6 format uses topologically encoded shared nodes, complex weights, zlib and a SHA-256 integrity digest. It does not implement steganography, QR encoding, a universal constant-size representation, or authenticated encryption. Floating-point roundoff remains; no intentional tolerance-based compression of coefficients occurs. The earlier SMX5, sparse and formula storage mechanisms are retained.

```python
from sansqrit.weighted_dd import DDManager, encode_dd, decode_dd
d = DDManager()
i = d.identity(500)
product = i @ i
assert product.entry((1 << 500)-1, (1 << 500)-1) == 1
blob = encode_dd(product)
assert decode_dd(blob).entry(0, 0) == 1
```

The measured 500-qubit identity product uses 500 reachable nodes, 2,651 serialized bytes. A connected, full-basis-support 500-qubit linear cluster state uses 999 reachable nodes and 5,634 serialized bytes; selected amplitudes agree with its analytical formula. These are structured cases, not a promise to simulate arbitrary 500-qubit states. Serialized bytes exclude Python object overhead, intermediate nodes and peak RSS. An unstructured random 16x16 matrix took more storage and much longer to multiply in the DD implementation than NumPy on this host. The DD path is explicit.

```python
import sansqrit as sq
c = sq.CircuitIR(2).h(0).cx(0,1)
r = sq.Emulator().run(c, backend="dd", shots=128, seed=7)
print(r.counts)
```

### Native acceleration

FormulaPlan.bind_values supports method="numpy", "cpp" and "auto". The C++ CPython extension accelerates binding finite complex coefficients to a reusable sparse expression plan. It is not a general BLAS replacement, a full compiler JIT or GPU kernel. A microbenchmark of 9,128 terms found a median 0.03135 ms native vs 0.07739 ms NumPy (59.5% lower binding latency), excluding plan generation and output reconstruction. Portable Python uses NumPy fallback; explicit unavailable C++ requests fail clearly. Native Linux x86-64 CPython 3.12 wheel is experimental. Other platforms can use the portable wheel; building native from source requires a compatible C++ toolchain and SANSQRIT_BUILD_NATIVE=1.

## Compiler, emulator and algorithms

- Symbolic lowering of CRX/CRY/CRZ, CP and CU into supported primitives; restricted single-measurement deferral; instruction-level target lint and logical metrics. Existing exporters remain separately optional. Full hardware-calibrated mapping, pulse scheduling and external SDK parity are not certified.
- Local weighted-DD circuit execution, selected Heisenberg Pauli propagation and optional bounded CuPy typed terminal sampler. No GPU hardware was available to validate the latter; unsupported/no-device calls refuse. Existing statevector, factorized, MPS, noise and stabilizer paths are retained.
- Chemistry: Jordan-Wigner, particle-sector FCI, Hubbard terms, XYZ parsing, active-space validation, caller-supplied integral RHF, one-/two-body terms. Small reference workloads only; no ab initio integral engine or chemistry accuracy certification.
- Advanced algorithms: bounded variational quantum deflation, Hermitian block encoding, classical imaginary-time reference, symmetry postselection and sampled maximum likelihood amplitude estimation. Not a fault-tolerant advantage demonstration.
- QEC: small Shor, Steane and five-qubit codes, single-qubit-error recovery, syndrome rounds, detectors, independent noise trials and illustrative resource scaling. No general fault-tolerant decoder or hardware logical operation guarantee.
- Quantum ML: projected features/kernels, centered kernel alignment, held-out comparison to fixed classical ridge, adaptive bounded IID shot estimates. Not a large-scale QML advantage claim.
- Numerical tools: Tucker HOSVD, FFT Toeplitz/circulant product, stochastic binary reference search and bounded large-neighborhood search.

## Business and enterprise layer

The Python decision registry exposes pre-built functions by name, with inputs, validation and solver provenance. Alpha 6 adds seven runnable classical reference models: energy.unit_commitment; retail.promotion_planning; agriculture.irrigation_scheduling; finance.collateral_allocation; logistics.network_design; aerospace.maintenance_planning; security.pqc_migration_planning. These are simplified mathematical models, not certified domain algorithms. There are 35 runnable registered decision models; 78 unavailable entries refuse execution. Existing CSV/Excel and other data adapters remain.

```python
import sansqrit as sq
r = sq.run("optimization.knapsack", values=[6,5,4], weights=[3,2,2], capacity=4)
print(r.summary())
```

Three author-selected synthetic models show a median 67% fewer source lines than explicit SciPy implementations, excluding imports and setup; not a formal usability study. Local SQLite durable events support idempotency, transactionally stored reducer checkpoints, replay and CDC upserts/tombstones. Local spawn process execution uses deterministic seed ordering. Connector registry, bounded file snapshots, release readiness and HMAC-authenticated manifests supplement existing controls. These are not live distributed production streaming, third-party integration or exactly-once external actions.

## Verification and remaining scope

Run the scoped Alpha 3–6 regression suites, benchmark_a6.py, check_a6_benchmark.py and education_a6.py from source. The educational notebook contains verified code cells executed through Python; Jupyter CI is pending. The release kit includes machine-readable catalog statuses, status deltas, remaining rows, measured benchmarks and test logs. Catalog availability describes bounded implemented behavior, not certification of all acceptance criteria. Partial entries have outstanding work; unimplemented and external entries remain openly marked.

Prior architecture guides in docs/V2_A3_ARCHITECTURE.md, docs/V2_A4_DEVELOPMENT.md and docs/V2_A5_ARCHITECTURE.md describe retained components.
